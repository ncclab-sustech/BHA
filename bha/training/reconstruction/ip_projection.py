#!/usr/bin/env python3
"""
Fine-tune IP-Adapter image_proj (ip_proj) on THINGS training images.

Why prior-predicted embeddings, not real CLIP-H:
  At inference, ip_proj receives the bridge prior's approximation of the real
  CLIP-H embedding — not the real embedding.  Fine-tuning on the same
  distribution directly closes the exposure-bias gap.

Phase A — Cache prior-predicted embeddings (run once, then reused):
  EEG train data → trained encoder → trained bridge prior
    → predicted image embeddings  [16540, 1024]  (cached .pt file)

  Granularity: image-level (not concept-level).
    THINGS-EEG2 has 1654 concepts × 10 images × 4 EEG repetitions = 66160 trials.
    Phase A groups trials by the IMAGE they were elicited by (not by concept),
    averaging only the 4 repetitions of each image condition.  This yields
    16540 independent EEG embeddings — one per training image.
    The bridge prior is then run on all 16540, yielding 16540 predicted embeddings.

  Why image-level instead of concept-level:
    Concept-level averaging collapses 10 distinct images into one centroid,
    so ip_proj is fine-tuned to map a single "blurry" concept prediction to a
    concept-mean CLIP target.  Image-level averaging preserves intra-concept
    diversity: each of the 16540 predicted embeddings is paired 1:1 with its
    own image's CLIP feature, giving ip_proj a richer training signal and
    sharper image-level reconstruction targets.

Phase B — Fine-tune ip_proj.  Two modes selectable via --ft_loss_mode:

  ddpm (default)
    predicted_embed [B, 1024]
      → trainable ip_proj  [B, num_tokens, ip_attn_dim]
      → frozen SDXL-Turbo UNet cross-attention
      → MSE(predicted_noise, actual_noise)  over real training images
    Requires image loading + UNet forward.  Resolution-dependent.
    Slow but uses the exact training objective ip_proj was designed for.

  token_align  ← recommended
    predicted_embed [B, 1024]
      → trainable ip_proj  → pred_tokens  [B, num_tokens, ip_attn_dim]
    real_clip_embed [B, 1024]  (from precomputed features_train.pt)
      → frozen ip_proj_ref → real_tokens  [B, num_tokens, ip_attn_dim]
    loss = MSE(pred_tokens, real_tokens)
    No UNet, no VAE, no image loading.  Resolution-independent.
    Batch sizes of 512–2048 run on any GPU.  Converges in minutes.

The UNet's to_k_ip input dimension (ip_attn_dim) is auto-detected from the
safetensors file so the ip_proj output is always shape-compatible.
"""

import os
import sys
import argparse
import random
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

from bha.data.things_eeg2 import EEGDataset
from bha.models.encoders.encoder_factory import build_encoder
from bha.models.priors import build_prior
from bha.training.pretrain import load_prior_checkpoint
from bha.models.encoders.atms import extract_id_from_string

VISUAL_CHANNEL_INDICES = list(range(46, 63))


# ─────────────────────────────────────────────────────────────────────────────
# IP Projection Model
# ─────────────────────────────────────────────────────────────────────────────

class IPProjectionModel(nn.Module):
    """
    CLIP-ViT-H embedding (1024) → IP tokens [num_tokens, ip_attn_dim].

    Matches ip-adapter_sdxl_vit-h image_proj architecture:
        Linear(embed_dim, num_tokens * ip_attn_dim) + reshape + LayerNorm
    """

    def __init__(self, embed_dim: int = 1024,
                 num_tokens: int = 4,
                 ip_attn_dim: int = 2048):
        super().__init__()
        self.num_tokens  = num_tokens
        self.ip_attn_dim = ip_attn_dim
        self.proj = nn.Linear(embed_dim, num_tokens * ip_attn_dim)
        self.norm = nn.LayerNorm(ip_attn_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, embed_dim)  →  (B, num_tokens, ip_attn_dim)"""
        b = x.shape[0]
        return self.norm(self.proj(x).view(b, self.num_tokens, self.ip_attn_dim))

    @classmethod
    def from_safetensors(cls, path: str, ip_attn_dim: int,
                         device: str = "cpu") -> "IPProjectionModel":
        """
        Load weights from ip-adapter_sdxl_vit-h.safetensors.

        ip_attn_dim must match the UNet's to_k_ip input dimension
        (auto-detected by get_ip_attn_dim() before calling this).
        If ip_attn_dim == safetensors cross_attn_dim: load weights directly.
        Otherwise: initialise randomly (weights will be trained from scratch).
        """
        import safetensors.torch as sf
        state = sf.load_file(path, device="cpu")
        ip_keys = {k: v for k, v in state.items() if k.startswith("image_proj.")}
        proj_w = ip_keys["image_proj.proj.weight"]  # [n_tokens*cross_dim, 1024]
        norm_w = ip_keys["image_proj.norm.weight"]  # [cross_dim]

        embed_dim  = proj_w.shape[1]
        file_attn_dim  = norm_w.shape[0]
        file_num_tokens = proj_w.shape[0] // file_attn_dim

        module = cls(embed_dim, file_num_tokens, ip_attn_dim)

        if ip_attn_dim == file_attn_dim:
            module.load_state_dict({
                "proj.weight": ip_keys["image_proj.proj.weight"].float(),
                "proj.bias":   ip_keys["image_proj.proj.bias"].float(),
                "norm.weight": ip_keys["image_proj.norm.weight"].float(),
                "norm.bias":   ip_keys["image_proj.norm.bias"].float(),
            })
            print(f"  [ip_proj] Loaded weights from safetensors "
                  f"({embed_dim}→{file_num_tokens}×{ip_attn_dim})")
        else:
            # Reinit — dimension mismatch (e.g. file has 2048-dim but UNet uses 1024-dim)
            module = cls(embed_dim,
                         num_tokens=max(1, ip_attn_dim // 512),
                         ip_attn_dim=ip_attn_dim)
            nn.init.xavier_uniform_(module.proj.weight)
            nn.init.zeros_(module.proj.bias)
            nn.init.ones_(module.norm.weight)
            nn.init.zeros_(module.norm.bias)
            print(f"  [ip_proj] Dimension mismatch (file={file_attn_dim}, "
                  f"UNet={ip_attn_dim}) — random init "
                  f"({embed_dim}→{module.num_tokens}×{ip_attn_dim})")

        return module.to(device)

    def save(self, path: str) -> None:
        torch.save({
            "state_dict":  self.state_dict(),
            "embed_dim":   self.proj.in_features,
            "num_tokens":  self.num_tokens,
            "ip_attn_dim": self.ip_attn_dim,
        }, path)
        print(f"  [ip_proj] Saved → {path}")

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "IPProjectionModel":
        ckpt = torch.load(path, map_location="cpu")
        m = cls(ckpt["embed_dim"], ckpt["num_tokens"], ckpt["ip_attn_dim"])
        m.load_state_dict(ckpt["state_dict"])
        return m.to(device)


# ─────────────────────────────────────────────────────────────────────────────
# IP-Adapter Cross-Attention Adapter (UNet-side to_k_ip / to_v_ip)
# ─────────────────────────────────────────────────────────────────────────────

class IPAttnProcessor2_0(nn.Module):
    """Attention processor with trainable IP-Adapter K/V projections.

    Installs on cross-attention (attn2) blocks only.  Standard text
    cross-attention runs first, then an IP branch projects ip_hidden_states
    through learned to_k_ip / to_v_ip and adds the result (scaled).
    """

    def __init__(self, hidden_size: int, cross_attention_dim: int,
                 scale: float = 1.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.cross_attention_dim = cross_attention_dim
        self.scale = scale
        self.to_k_ip = nn.Linear(cross_attention_dim, hidden_size, bias=False)
        self.to_v_ip = nn.Linear(cross_attention_dim, hidden_size, bias=False)

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, temb=None,
                 ip_hidden_states=None, *args, **kwargs):
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(
                batch_size, channel, height * width).transpose(1, 2)

        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None
            else encoder_hidden_states.shape)

        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(
                attention_mask, sequence_length, batch_size)
            attention_mask = attention_mask.view(
                batch_size, attn.heads, -1, attention_mask.shape[-1])

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(
                hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(
                encoder_hidden_states)

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads

        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        hidden_states = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask,
            dropout_p=0.0, is_causal=False)
        hidden_states = hidden_states.transpose(1, 2).reshape(
            batch_size, -1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)

        if ip_hidden_states is not None:
            ip_hidden_states = ip_hidden_states.to(dtype=self.to_k_ip.weight.dtype)
            ip_key = self.to_k_ip(ip_hidden_states)
            ip_value = self.to_v_ip(ip_hidden_states)
            ip_key = ip_key.view(
                batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            ip_value = ip_value.view(
                batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            ip_key = ip_key.to(dtype=query.dtype)
            ip_value = ip_value.to(dtype=query.dtype)
            ip_out = F.scaled_dot_product_attention(
                query, ip_key, ip_value, attn_mask=None,
                dropout_p=0.0, is_causal=False)
            ip_out = ip_out.transpose(1, 2).reshape(
                batch_size, -1, attn.heads * head_dim)
            ip_out = ip_out.to(query.dtype)
            hidden_states = hidden_states + self.scale * ip_out

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(
                batch_size, channel, height, width)
        if attn.residual_connection:
            hidden_states = hidden_states + residual
        hidden_states = hidden_states / attn.rescale_output_factor

        return hidden_states


class IPAttnAdapterModel(nn.Module):
    """Collection of IPAttnProcessor2_0 for all cross-attn layers in the UNet.

    Loads pretrained to_k_ip / to_v_ip from the IP-Adapter safetensors file,
    then binds to the UNet to replace its default attention processors on
    cross-attention blocks.
    """

    def __init__(self):
        super().__init__()
        self.processors = nn.ModuleDict()
        self._attn_processor_keys = []

    @classmethod
    def from_safetensors(cls, path: str, unet, scale: float = 1.0,
                         device: str = "cpu") -> "IPAttnAdapterModel":
        import safetensors.torch as sf
        state = sf.load_file(path, device="cpu")
        cross_attn_dim = state["image_proj.norm.weight"].shape[0]

        model = cls()
        attn_keys = list(unet.attn_processors.keys())
        model._attn_processor_keys = attn_keys
        block_out = unet.config.block_out_channels

        n_loaded = 0
        for index, name in enumerate(attn_keys):
            if name.endswith("attn1.processor"):
                continue
            if name.startswith("mid_block"):
                hidden_size = block_out[-1]
            elif name.startswith("up_blocks"):
                block_id = int(name[len("up_blocks.")])
                hidden_size = list(reversed(block_out))[block_id]
            elif name.startswith("down_blocks"):
                block_id = int(name[len("down_blocks.")])
                hidden_size = block_out[block_id]
            else:
                continue

            proc = IPAttnProcessor2_0(hidden_size, cross_attn_dim, scale=scale)
            k_key = f"ip_adapter.{index}.to_k_ip.weight"
            v_key = f"ip_adapter.{index}.to_v_ip.weight"
            if k_key in state and v_key in state:
                proc.to_k_ip.load_state_dict({"weight": state[k_key]})
                proc.to_v_ip.load_state_dict({"weight": state[v_key]})
                n_loaded += 1
            model.processors[str(index)] = proc

        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"  [attn_adapter] {len(model.processors)} cross-attn processors, "
              f"{n_loaded} loaded from safetensors ({n_params:.2f}M params)")
        return model.to(device)

    def bind_unet(self, unet):
        """Replace UNet cross-attn processors with our IP-Adapter processors."""
        procs = dict(unet.attn_processors)
        for index, name in enumerate(procs.keys()):
            if str(index) in self.processors:
                procs[name] = self.processors[str(index)]
        unet.set_attn_processor(procs)

    def unbind_unet(self, unet):
        from diffusers.models.attention_processor import AttnProcessor2_0
        unet.set_attn_processor(AttnProcessor2_0())

    def save(self, path: str) -> None:
        torch.save({
            "state_dict": self.state_dict(),
            "attn_processor_keys": self._attn_processor_keys,
        }, path)
        print(f"  [attn_adapter] Saved → {path}")

    @classmethod
    def load(cls, path: str, scale: float = 1.0,
             device: str = "cpu") -> "IPAttnAdapterModel":
        ckpt = torch.load(path, map_location="cpu")
        model = cls()
        model._attn_processor_keys = ckpt.get("attn_processor_keys", [])
        state = ckpt["state_dict"]
        proc_indices = sorted(set(
            k.split(".")[1] for k in state if k.startswith("processors.")))
        for idx in proc_indices:
            k_w = state[f"processors.{idx}.to_k_ip.weight"]
            hidden_size, cross_dim = k_w.shape
            proc = IPAttnProcessor2_0(hidden_size, cross_dim, scale=scale)
            model.processors[idx] = proc
        model.load_state_dict(state)
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"  [attn_adapter] Loaded {len(model.processors)} processors "
              f"({n_params:.2f}M params)")
        return model.to(device)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class THINGSFinetuneDataset(Dataset):
    """(prior_predicted_embed, training_image) pairs for ip_proj fine-tuning."""

    def __init__(self, predicted_embeds: torch.Tensor,
                 image_paths: list,
                 image_size: int = 512):
        assert len(predicted_embeds) == len(image_paths), (
            f"Embed count {len(predicted_embeds)} ≠ path count {len(image_paths)}")
        self.embeds = predicted_embeds.float()
        self.paths  = image_paths
        self.transform = transforms.Compose([
            transforms.Resize(image_size,
                              interpolation=transforms.InterpolationMode.LANCZOS),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),   # → [-1, 1]
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        embed = self.embeds[idx]                       # (1024,)
        img   = Image.open(self.paths[idx]).convert("RGB")
        return embed, self.transform(img)              # (1024,), (3, H, W)


# ─────────────────────────────────────────────────────────────────────────────
# Helper: collect training image paths in EEGDataset label order
# ─────────────────────────────────────────────────────────────────────────────

def _collect_training_image_paths(img_dir: str) -> list:
    """
    Return all training image file paths sorted by (folder, filename).
    This matches the ordering of img_features in ViT-H-14_features_train.pt
    and the label indices assigned by EEGDataset.
    """
    paths = []
    for folder in sorted(os.listdir(img_dir)):
        fp = os.path.join(img_dir, folder)
        if not os.path.isdir(fp):
            continue
        for fname in sorted(os.listdir(fp)):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                paths.append(os.path.join(fp, fname))
    return paths


# ─────────────────────────────────────────────────────────────────────────────
# Helper: inspect UNet ip_adapter attention dimension
# ─────────────────────────────────────────────────────────────────────────────

def get_ip_attn_dim(unet) -> int:
    """Return input_dim of the first to_k_ip Linear found in the UNet.

    In newer diffusers (≥ 0.26), to_k_ip is a ModuleList (one Linear per
    IP-Adapter slot); earlier versions store it directly as a Linear.
    Both cases are handled below.
    """
    for name, module in unet.named_modules():
        if hasattr(module, "to_k_ip"):
            layer = module.to_k_ip
            if isinstance(layer, nn.ModuleList):
                layer = layer[0]   # take the first (and typically only) head
            dim = layer.in_features
            print(f"  [ip_adapter] to_k_ip input dim = {dim}  (at {name})")
            return dim
    raise RuntimeError(
        "No to_k_ip found in UNet. "
        "Make sure pipe.load_ip_adapter() ran successfully.")


# ─────────────────────────────────────────────────────────────────────────────
# Phase A: cache prior-predicted embeddings
# ─────────────────────────────────────────────────────────────────────────────

def phase_a_cache_embeddings(args, device: torch.device):
    """
    EEG train data → encoder → bridge prior → predicted embeddings (image-level).

    Granularity: image-level — 16540 independent pairs, not 1654 concept means.
      THINGS-EEG2 has 1654 concepts × 10 images × 4 EEG repetitions = 66160 trials.
      EEGDataset labels are concept-level (0–1653), but the image presented on
      each trial is uniquely identified by dataset_position // 4  (img_index
      0–16539, matching EEGDataset.__getitem__'s own img_index formula).
      We group the 4 repetitions by this image-level index and average only those
      4 trials, yielding 16540 per-image EEG embeddings.  The bridge prior then
      maps each to a predicted CLIP embedding, giving 16540 image-specific
      predicted embeddings for fine-tuning ip_proj.

    Cache file: prior_predicted_embeds_{subject}_img16k.pt
      Contains 16540 entries.  An old concept-level cache (1654 entries) is
      automatically invalidated by the size check and recomputed.

    Results are cached to disk; subsequent runs load from cache.
    """
    os.makedirs(args.output_dir, exist_ok=True)
    # Suffix _img16k distinguishes image-level cache from old concept-level files.
    cache_path = os.path.join(args.output_dir,
                              f"prior_predicted_embeds_{args.subject}_img16k.pt")
    image_paths = _collect_training_image_paths(args.img_directory_training)
    n_images    = len(image_paths)   # e.g. 16540
    print(f"[Phase A] Training images found: {n_images}  (image-level granularity)")

    if os.path.exists(cache_path) and not args.force_recache:
        print(f"[Phase A] Loading cached embeddings from {cache_path}")
        data = torch.load(cache_path, map_location="cpu")
        predicted_embeds = data["predicted_embeds"]
        if len(predicted_embeds) == n_images:
            print(f"  Cache OK: {len(predicted_embeds)} image-level embeddings")
            return predicted_embeds, image_paths
        print(f"  [WARN] Cache size {len(predicted_embeds)} ≠ {n_images}. Recomputing.")

    # ── Load encoder ──────────────────────────────────────────────────────
    print(f"[Phase A] Loading encoder ({args.model_arch}) from {args.encoder_path}")
    channel_indices = VISUAL_CHANNEL_INDICES if args.use_visual_channels else None
    num_channels    = 17 if args.use_visual_channels else 63

    encoder = build_encoder(
        args.model_arch, num_channels=num_channels,
        use_film=args.use_film, film_hidden=args.film_hidden,
        use_hypernetwork=args.use_hypernetwork, hypernet_rank=args.hypernet_rank,
        hypernet_hidden=args.hypernet_hidden, hypernet_scale=args.hypernet_scale,
    )
    encoder.load_state_dict(torch.load(args.encoder_path, map_location=device))
    encoder.to(device).eval()

    # ── Load bridge prior ─────────────────────────────────────────────────
    print(f"[Phase A] Loading bridge prior ({args.prior_arch}) from {args.prior_path}")
    prior_kwargs = dict(
        interval=args.bridge_interval, beta_max=args.bridge_beta_max,
        ot_ode=args.bridge_ot_ode,    x1_noise_std=args.x1_noise_std,
        bidirectional=False, cycle_weight=0.0, cycle_steps=10, backward_weight=0.1,
    )
    pipe = build_prior(
        args.prior_type, prior_arch=args.prior_arch,
        use_ema=args.use_ema, ema_decay=args.ema_decay,
        cond_dim=1024, dropout=args.prior_dropout,
        device=device, **prior_kwargs,
    )
    load_prior_checkpoint(pipe, args.prior_path, args.prior_type, device)

    # ── Extract EEG embeddings for all training trials ────────────────────
    subject_id = extract_id_from_string(args.subject)
    dataset    = EEGDataset(args.data_path, subjects=[args.subject], train=True)
    n_total    = len(dataset)   # 1654 * 10 * 4 = 66160 for THINGS-EEG2
    loader     = DataLoader(dataset, batch_size=args.encode_batch_size,
                            shuffle=False, num_workers=args.num_workers)

    all_embeds_list = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="EEG encoding"):
            eeg_data, _labels = batch[0], batch[1]
            eeg_data = eeg_data.to(device)
            if channel_indices is not None:
                eeg_data = eeg_data[:, channel_indices, :]
            sids = torch.full((len(eeg_data),), subject_id,
                              dtype=torch.long, device=device)
            all_embeds_list.append(encoder(eeg_data, sids).cpu())

    all_embeds = torch.cat(all_embeds_list, 0)   # [N_total, embed_dim]
    embed_dim  = all_embeds.shape[1]
    del encoder, all_embeds_list
    torch.cuda.empty_cache()
    print(f"  {n_total} EEG trials encoded  (embed_dim={embed_dim})")

    # ── Average per image-level condition (4 reps → 1 embedding per image) ──
    # EEGDataset iterates with shuffle=False, so dataset position p corresponds
    # to img_index = (p % n_per_sub_block) // 4, matching __getitem__'s formula.
    # For a single-subject dataset n_per_sub_block == n_total.
    n_per_sub_block = n_total  # single subject only in Phase A
    img_indices     = torch.arange(n_total) % n_per_sub_block // 4
    # img_indices[0..3]=0, [4..7]=1, …, [66156..66159]=16539

    cond_sum    = torch.zeros(n_images, embed_dim)
    cond_counts = torch.zeros(n_images)
    cond_sum.scatter_add_(
        0,
        img_indices.unsqueeze(1).expand(-1, embed_dim),
        all_embeds,
    )
    cond_counts.scatter_add_(0, img_indices, torch.ones(n_total))

    cond_embeds = cond_sum / cond_counts.unsqueeze(1).clamp(min=1)
    # → [16540, embed_dim] — one per training image

    n_covered = int((cond_counts > 0).sum().item())
    print(f"  Averaged to {n_covered} image-level EEG embeddings "
          f"({n_total // n_images:.0f} reps/image on average)")

    del all_embeds, cond_sum, cond_counts
    torch.cuda.empty_cache()

    # ── Run bridge prior on all 16540 image-level embeddings ─────────────
    n_conditions = n_images   # 16540
    print(f"  Running bridge prior on {n_conditions} image-level conditions "
          f"(steps={args.prior_inference_steps}, batch={args.prior_batch_size}) ...")
    all_predicted = []
    with torch.no_grad():
        for start in tqdm(range(0, n_conditions, args.prior_batch_size),
                          desc="Prior inference"):
            batch = cond_embeds[start:start + args.prior_batch_size].to(device)
            pred  = pipe.generate(c_embeds=batch,
                                  num_inference_steps=args.prior_inference_steps,
                                  guidance_scale=0.0)
            all_predicted.append(pred.cpu())

    predicted_embeds = torch.cat(all_predicted, 0)   # [16540, embed_dim]
    del pipe, cond_embeds
    torch.cuda.empty_cache()

    torch.save({"predicted_embeds": predicted_embeds,
                "image_paths":      image_paths}, cache_path)
    print(f"[Phase A] Cached {len(predicted_embeds)} image-level predicted embeddings "
          f"→ {cache_path}")
    return predicted_embeds, image_paths


# ─────────────────────────────────────────────────────────────────────────────
# Phase B helpers
# ─────────────────────────────────────────────────────────────────────────────

def _ip_attn_dim_from_safetensors(path: str) -> int:
    """Read ip_attn_dim from the safetensors file without loading SDXL."""
    import safetensors.torch as sf
    state = sf.load_file(path, device="cpu")
    norm_w = state.get("image_proj.norm.weight")
    if norm_w is None:
        raise KeyError(f"image_proj.norm.weight not found in {path}")
    dim = norm_w.shape[0]
    print(f"  [ip_proj] ip_attn_dim from safetensors: {dim}")
    return dim


def _load_img_features_train(args) -> torch.Tensor:
    """
    Load precomputed CLIP-H training image features [N, 1024].

    Search order:
    1. --img_features_train_path  (explicit file path)
    2. --features_dir              (auto-detect *train*.pt inside the directory)
    """
    def _extract(raw):
        """Handle both raw tensor and dict with 'img_features' key."""
        if isinstance(raw, dict):
            return raw["img_features"].float()
        return raw.float()

    # Explicit path wins
    explicit = getattr(args, "img_features_train_path", None)
    if explicit:
        print(f"  [features] Loading from {explicit}")
        return _extract(torch.load(explicit, map_location="cpu"))

    # Auto-detect from features_dir
    feat_dir = getattr(args, "features_dir", None)
    if feat_dir and os.path.isdir(feat_dir):
        candidates = sorted(
            f for f in os.listdir(feat_dir)
            if "train" in f.lower() and f.endswith(".pt")
        )
        if candidates:
            path = os.path.join(feat_dir, candidates[0])
            print(f"  [features] Auto-detected: {path}")
            return _extract(torch.load(path, map_location="cpu"))

    raise FileNotFoundError(
        "Training image features not found. "
        "Provide --img_features_train_path <file> or --features_dir <dir>."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Phase B: Joint ip_proj + attn_adapter fine-tuning (DDPM, clean features)
# ─────────────────────────────────────────────────────────────────────────────

def _cache_text_conditioning(pipe, device, dtype):
    """Cache empty-prompt SDXL text embeddings (computed once, reused each step)."""
    tok_kw = dict(return_tensors="pt", padding="max_length", truncation=True)
    with torch.no_grad():
        ids1 = pipe.tokenizer(
            [""], max_length=pipe.tokenizer.model_max_length, **tok_kw
        ).input_ids.to(device)
        ids2 = pipe.tokenizer_2(
            [""], max_length=pipe.tokenizer_2.model_max_length, **tok_kw
        ).input_ids.to(device)
        out1 = pipe.text_encoder(ids1, output_hidden_states=True)
        out2 = pipe.text_encoder_2(ids2, output_hidden_states=True)
        pe1  = out1.hidden_states[-2].to(dtype)   # [1, 77, 768]
        pe2  = out2.hidden_states[-2].to(dtype)   # [1, 77, 1280]
        pool = out2[0].to(dtype)                  # [1, 1280]
        pe   = torch.cat([pe1, pe2], dim=-1)      # [1, 77, 2048]
    return pe, pool


def phase_b_ddpm(args, device: torch.device) -> tuple:
    """Phase B: Fine-tune ip_proj + attn_adapter with clean image features.

    Uses real CLIP-H training image features (not bridge-predicted) paired with
    real training images.  Both ip_proj and attn_adapter (UNet-side to_k_ip /
    to_v_ip) are jointly trained with DDPM noise-prediction loss, following the
    Brain-HIVE approach.  UNet backbone and VAE are frozen.

    IP dropout (drop_prob) randomly zeros out embeddings during training so the
    UNet doesn't over-rely on the IP signal — matching Brain-HIVE's scheme.

    Returns (ip_proj_best_path, attn_adapter_best_path).
    """
    from diffusers import StableDiffusionXLPipeline, DDPMScheduler

    # ── Load clean CLIP-H image features + training image paths ──────────
    img_features = _load_img_features_train(args).float()   # [N, 1024]
    image_paths  = _collect_training_image_paths(args.img_directory_training)
    n_features, n_images = len(img_features), len(image_paths)
    n = min(n_features, n_images)
    if n_features != n_images:
        print(f"  [WARN] {n_features} features, {n_images} images — using first {n}")
        img_features = img_features[:n]
        image_paths  = image_paths[:n]
    print(f"  [Phase B] {n} clean image feature + image pairs")

    # ── Load SDXL-Turbo (without load_ip_adapter — we bind our own) ──────
    print("[Phase B] Loading SDXL-Turbo...")
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/sdxl-turbo", torch_dtype=torch.float16, variant="fp16",
    ).to(device)
    unet, vae = pipe.unet, pipe.vae

    # ── Build trainable ip_proj + attn_adapter from pretrained weights ────
    ip_attn_dim = _ip_attn_dim_from_safetensors(args.ip_adapter_path)
    ip_proj = IPProjectionModel.from_safetensors(
        args.ip_adapter_path, ip_attn_dim=ip_attn_dim, device=str(device))
    attn_adapter = IPAttnAdapterModel.from_safetensors(
        args.ip_adapter_path, unet, scale=1.0, device=str(device))

    # Bind custom processors to UNet cross-attn blocks
    attn_adapter.bind_unet(unet)

    # Freeze UNet backbone + VAE, then re-enable grad on our modules
    unet.requires_grad_(False)
    vae.requires_grad_(False)
    ip_proj.train().requires_grad_(True)
    attn_adapter.train().requires_grad_(True)
    vae.to(torch.float32)   # fp32 VAE avoids NaN from fp16 group-norm

    n_proj = sum(p.numel() for p in ip_proj.parameters()) / 1e6
    n_attn = sum(p.numel() for p in attn_adapter.parameters()) / 1e6
    print(f"  ip_proj:      {ip_proj.proj.in_features} → "
          f"{ip_proj.num_tokens}×{ip_proj.ip_attn_dim}  ({n_proj:.2f}M)")
    print(f"  attn_adapter: {n_attn:.2f}M")
    print(f"  Total trainable: {n_proj + n_attn:.2f}M")

    # ── Cache empty-prompt text conditioning ──────────────────────────────
    print("  Caching empty-prompt text conditioning...")
    prompt_embeds, pooled_embeds = _cache_text_conditioning(
        pipe, device, torch.float16)
    del pipe.tokenizer, pipe.tokenizer_2, pipe.text_encoder, pipe.text_encoder_2
    torch.cuda.empty_cache()

    img_size     = args.image_size
    add_time_ids = torch.tensor(
        [[img_size, img_size, 0, 0, img_size, img_size]],
        dtype=torch.float16, device=device)

    # ── Dataset / DataLoader / Scheduler ─────────────────────────────────
    dataset   = THINGSFinetuneDataset(img_features, image_paths, img_size)
    loader    = DataLoader(dataset, batch_size=args.ft_batch_size,
                           shuffle=True, num_workers=args.num_workers,
                           pin_memory=True, drop_last=True)
    scheduler = DDPMScheduler.from_pretrained(
        "stabilityai/sdxl-turbo", subfolder="scheduler")
    T         = scheduler.config.num_train_timesteps
    vae_scale = vae.config.scaling_factor

    # ── Optimizer / LR schedule / GradScaler ─────────────────────────────
    trainable_params = list(ip_proj.parameters()) + list(attn_adapter.parameters())
    optimizer  = torch.optim.AdamW(trainable_params, lr=args.ft_lr,
                                   weight_decay=1e-2)
    scaler     = torch.cuda.amp.GradScaler()
    total_steps = args.ft_epochs * len(loader)
    from diffusers.optimization import get_cosine_schedule_with_warmup
    lr_sched = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=min(200, total_steps // 10),
        num_training_steps=total_steps)

    drop_prob  = getattr(args, "drop_prob", 0.1)
    best_loss  = float("inf")
    ip_best    = os.path.join(args.output_dir, "ip_proj_best.pt")
    ip_final   = os.path.join(args.output_dir, "ip_proj_final.pt")
    attn_best  = os.path.join(args.output_dir, "attn_adapter_best.pt")
    attn_final = os.path.join(args.output_dir, "attn_adapter_final.pt")

    print(f"[Phase B] {args.ft_epochs} epochs × {len(loader)} steps = "
          f"{total_steps} total  (lr={args.ft_lr}, bs={args.ft_batch_size}, "
          f"res={img_size}, drop_prob={drop_prob})")

    for epoch in range(args.ft_epochs):
        ip_proj.train(); attn_adapter.train()
        epoch_loss, valid_steps = 0.0, 0

        for embed, image in tqdm(loader,
                                 desc=f"Epoch {epoch+1}/{args.ft_epochs}",
                                 leave=False):
            B     = embed.shape[0]
            embed = embed.to(device, dtype=torch.float32)
            image = image.to(device, dtype=torch.float16)

            with torch.no_grad():
                latent = vae.encode(image.float()).latent_dist.sample() * vae_scale
                latent = latent.to(torch.float16)

            t     = torch.randint(0, T, (B,), device=device, dtype=torch.long)
            noise = torch.randn_like(latent)
            noisy = scheduler.add_noise(latent, noise, t)

            # IP dropout: with probability drop_prob, zero the embedding
            if drop_prob > 0:
                drop_mask = torch.rand(B, device=device) < drop_prob
                embed = embed.clone()
                embed[drop_mask] = 0.0

            ip_tokens = ip_proj(embed)            # (B, T_ip, dim) fp32
            ip_fp16   = ip_tokens.to(torch.float16)

            pe   = prompt_embeds.expand(B, -1, -1)
            ppe  = pooled_embeds.expand(B, -1)
            atids = add_time_ids.expand(B, -1)

            noise_pred = unet(
                noisy, t,
                encoder_hidden_states=pe,
                added_cond_kwargs={"text_embeds": ppe, "time_ids": atids},
                cross_attention_kwargs={"ip_hidden_states": ip_fp16},
            ).sample

            loss = F.mse_loss(noise_pred.float(), noise.float())
            if not torch.isfinite(loss):
                optimizer.zero_grad()
                continue

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            lr_sched.step()
            epoch_loss += loss.item()
            valid_steps += 1

        if valid_steps == 0:
            print(f"  Epoch {epoch+1:3d}/{args.ft_epochs}: all steps NaN/Inf")
            continue
        epoch_loss /= valid_steps
        print(f"  Epoch {epoch+1:3d}/{args.ft_epochs}: "
              f"loss={epoch_loss:.6f}  lr={lr_sched.get_last_lr()[0]:.2e}")

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            ip_proj.save(ip_best)
            attn_adapter.save(attn_best)

    ip_proj.save(ip_final)
    attn_adapter.save(attn_final)
    attn_adapter.unbind_unet(unet)
    print(f"[Phase B] Done.  ip_proj={ip_best}  attn_adapter={attn_best}")
    return ip_best, attn_best


# ─────────────────────────────────────────────────────────────────────────────
# Phase C: Brain-signal fine-tuning of bridge prior (+ optional encoder)
# ─────────────────────────────────────────────────────────────────────────────

def phase_c_brain_finetune(args, ip_proj_path: str,
                           device: torch.device) -> tuple:
    """Phase C: Freeze ip_proj, fine-tune bridge prior (+ optionally encoder).

    The fine-tuned ip_proj from Phase B defines a "target token space".
    This phase trains the bridge prior (and optionally encoder) so that the
    prior's predictions, when projected through the frozen ip_proj, land in
    the correct region of that token space.

    Training uses the bridge prior's differentiable single-step prediction:
        1. EEG → encoder → condition_embed
        2. Sample random bridge timestep; create xt from (real_clip, cond)
        3. Bridge network predicts:  pred = network(xt, t, cond)
        4. Convert to x0:  pred_x0 = xt − σ_fwd(t) · pred
        5. Denormalize pred_x0 back to CLIP space
        6. Loss = MSE( ip_proj(pred_x0), ip_proj(real_clip) )  [token_align]
           or full DDPM loss through UNet                       [ddpm]

    Modes (--phase_c_train_mode):
        prior_only         — freeze encoder, train bridge prior only
        encoder_and_prior  — train both encoder and bridge prior

    Returns (updated_prior_path, updated_encoder_path_or_None).
    """
    # ── Load frozen ip_proj ──────────────────────────────────────────────
    ip_proj = IPProjectionModel.load(ip_proj_path, device=str(device))
    ip_proj.eval().requires_grad_(False)
    print(f"  [Phase C] Frozen ip_proj: {ip_proj.proj.in_features} → "
          f"{ip_proj.num_tokens}×{ip_proj.ip_attn_dim}")

    # ── Load real CLIP-H image features ──────────────────────────────────
    img_features = _load_img_features_train(args).float()
    n_images = len(img_features)
    print(f"  [Phase C] {n_images} clean CLIP-H image features loaded")

    # ── Load encoder ─────────────────────────────────────────────────────
    channel_indices = VISUAL_CHANNEL_INDICES if args.use_visual_channels else None
    num_channels    = 17 if args.use_visual_channels else 63
    encoder = build_encoder(
        args.model_arch, num_channels=num_channels,
        use_film=args.use_film, film_hidden=args.film_hidden,
        use_hypernetwork=args.use_hypernetwork, hypernet_rank=args.hypernet_rank,
        hypernet_hidden=args.hypernet_hidden, hypernet_scale=args.hypernet_scale,
    )
    encoder.load_state_dict(torch.load(args.encoder_path, map_location=device))
    encoder.to(device)

    train_encoder = (args.phase_c_train_mode == "encoder_and_prior")
    if train_encoder:
        encoder.train()
        print(f"  [Phase C] Encoder: TRAINABLE ({args.model_arch})")
    else:
        encoder.eval().requires_grad_(False)
        print(f"  [Phase C] Encoder: frozen ({args.model_arch})")

    # ── Load bridge prior ────────────────────────────────────────────────
    prior_kwargs = dict(
        interval=args.bridge_interval, beta_max=args.bridge_beta_max,
        ot_ode=args.bridge_ot_ode, x1_noise_std=args.x1_noise_std,
        bidirectional=False, cycle_weight=0.0, cycle_steps=10,
        backward_weight=0.1,
    )
    pipe = build_prior(
        args.prior_type, prior_arch=args.prior_arch,
        use_ema=args.use_ema, ema_decay=args.ema_decay,
        cond_dim=1024, dropout=args.prior_dropout,
        device=device, **prior_kwargs,
    )
    load_prior_checkpoint(pipe, args.prior_path, args.prior_type, device)
    pipe.diffusion_prior.train()
    print(f"  [Phase C] Bridge prior: TRAINABLE ({args.prior_arch})")

    # ── Create EEG dataset ───────────────────────────────────────────────
    subject_id = extract_id_from_string(args.subject)
    dataset    = EEGDataset(args.data_path, subjects=[args.subject], train=True)
    n_total    = len(dataset)
    loader     = DataLoader(dataset, batch_size=args.phase_c_batch_size,
                            shuffle=True, num_workers=args.num_workers,
                            drop_last=True)

    # Pre-build mapping: trial_index → image_index → CLIP feature
    # EEGDataset label is concept-level (0–1653).  Image index within a
    # concept comes from the trial position.  We need the per-image CLIP
    # feature for each trial.
    n_per_sub = n_total
    trial_to_img = torch.arange(n_total) % n_per_sub // 4  # → [0..16539]

    # ── Optimizer ────────────────────────────────────────────────────────
    trainable = list(pipe.diffusion_prior.parameters())
    if train_encoder:
        trainable += list(encoder.parameters())

    optimizer  = torch.optim.AdamW(trainable, lr=args.phase_c_lr,
                                   weight_decay=1e-2)
    total_steps = args.phase_c_epochs * len(loader)
    from diffusers.optimization import get_cosine_schedule_with_warmup
    lr_sched = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=min(100, total_steps // 10),
        num_training_steps=total_steps)

    best_loss = float("inf")
    prior_best = os.path.join(args.output_dir, "prior_phase_c_best.pth")
    enc_best   = os.path.join(args.output_dir, "encoder_phase_c_best.pth") \
                 if train_encoder else None

    print(f"[Phase C] {args.phase_c_epochs} epochs × {len(loader)} steps = "
          f"{total_steps} total  (lr={args.phase_c_lr}, "
          f"mode={args.phase_c_train_mode})")

    global_step = 0
    for epoch in range(args.phase_c_epochs):
        epoch_loss, valid_steps = 0.0, 0
        pipe.diffusion_prior.train()
        if train_encoder:
            encoder.train()

        for batch in tqdm(
                loader, desc=f"Phase C {epoch+1}/{args.phase_c_epochs}",
                leave=False):
            eeg_data, labels = batch[0], batch[1]
            B = eeg_data.shape[0]
            eeg_data = eeg_data.to(device)
            if channel_indices is not None:
                eeg_data = eeg_data[:, channel_indices, :]
            sids = torch.full((B,), subject_id,
                              dtype=torch.long, device=device)

            # Current trial indices within the DataLoader
            # (DataLoader shuffles, so we must get per-sample img indices)
            # labels are concept-level; we use a simpler approach:
            # pick random matching CLIP features by label
            labels_np = labels.numpy()

            # Encoder forward (with or without grad)
            if train_encoder:
                cond_embed = encoder(eeg_data, sids)          # (B, 1024)
            else:
                with torch.no_grad():
                    cond_embed = encoder(eeg_data, sids)

            # Get matching real CLIP features for each sample.
            # labels[i] is concept index (0–1653); each concept has 10 images.
            # Pick a random image from the concept for the target.
            clip_indices = []
            for lbl in labels_np:
                base = int(lbl) * 10
                offset = random.randint(0, 9)
                clip_indices.append(min(base + offset, n_images - 1))
            real_clip = img_features[clip_indices].to(device)  # (B, 1024)

            # ── Bridge prior differentiable single-step ──────────────
            # Normalize embeddings to the bridge's internal space
            x0 = pipe._normalize_x0(real_clip)
            x1 = pipe._normalize_x1(cond_embed)
            c  = x1  # condition = EEG embed (same as source in bridge)

            step = torch.randint(
                0, pipe.interval, (B,), device=device)
            xt = pipe.diffusion.q_sample(step, x0, x1, ot_ode=pipe.ot_ode)

            t = pipe.noise_levels[step]
            pred = pipe.diffusion_prior(xt, t, c)

            # Original bridge loss: MSE(pred, label)
            label = pipe._compute_label(step, x0, xt)
            bridge_loss = F.mse_loss(pred, label)

            # Convert to pred_x0 and denormalize for ip_proj
            pred_x0 = pipe._compute_pred_x0(step, xt, pred)
            pred_x0_denorm = pipe._denormalize_x0(pred_x0)

            # Token-space alignment loss through frozen ip_proj
            pred_tokens = ip_proj(pred_x0_denorm)
            with torch.no_grad():
                target_tokens = ip_proj(real_clip)
            ip_loss = F.mse_loss(pred_tokens, target_tokens)

            loss = bridge_loss + args.phase_c_ip_weight * ip_loss

            if not torch.isfinite(loss):
                optimizer.zero_grad()
                continue

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            lr_sched.step()

            epoch_loss += loss.item()
            valid_steps += 1
            global_step += 1

        if valid_steps == 0:
            print(f"  Epoch {epoch+1}: all steps NaN/Inf")
            continue

        epoch_loss /= valid_steps
        print(f"  Epoch {epoch+1:3d}/{args.phase_c_epochs}: "
              f"loss={epoch_loss:.6f}  "
              f"(bridge={bridge_loss.item():.6f}  "
              f"ip_token={ip_loss.item():.6f})  "
              f"lr={lr_sched.get_last_lr()[0]:.2e}")

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(pipe.diffusion_prior.state_dict(), prior_best)
            print(f"    ★ Saved prior → {prior_best}")
            if train_encoder:
                torch.save(encoder.state_dict(), enc_best)
                print(f"    ★ Saved encoder → {enc_best}")

    print(f"[Phase C] Done.  prior={prior_best}")
    if train_encoder:
        print(f"  encoder={enc_best}")
    return prior_best, enc_best


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Fine-tune IP-Adapter (ip_proj + attn_adapter) on THINGS")

    # ── Standalone mode: only Phase B (clean features), no brain data ────
    p.add_argument("--standalone", action="store_true",
                   help="Standalone adapter training — Phase B only, no encoder/prior.")

    # ── Encoder / prior (needed for Phase A cache and Phase C) ───────────
    p.add_argument("--encoder_path",   type=str, default=None)
    p.add_argument("--prior_path",     type=str, default=None)
    p.add_argument("--prior_type",     type=str, default="bridge")
    p.add_argument("--prior_arch",     type=str, default="hybrid")
    p.add_argument("--data_path",      type=str, default=None)
    p.add_argument("--img_directory_training", type=str, required=True)
    p.add_argument("--subject",        type=str, default="sub-08")
    p.add_argument("--use_ema",        action="store_true")
    p.add_argument("--ema_decay",      type=float, default=0.999)
    p.add_argument("--prior_dropout",  type=float, default=0.1)
    p.add_argument("--bridge_interval",        type=int,   default=1000)
    p.add_argument("--bridge_beta_max",        type=float, default=20.0)
    p.add_argument("--bridge_ot_ode",          action="store_true")
    p.add_argument("--x1_noise_std",           type=float, default=0.0)
    p.add_argument("--prior_inference_steps",  type=int,   default=50)
    p.add_argument("--prior_batch_size",       type=int,   default=512)
    p.add_argument("--encode_batch_size",      type=int,   default=512)
    p.add_argument("--use_visual_channels",    action="store_true")
    p.add_argument("--model_arch",     type=str, default="atms")
    p.add_argument("--use_film",       action="store_true")
    p.add_argument("--film_hidden",    type=int, default=128)
    p.add_argument("--use_hypernetwork", action="store_true")
    p.add_argument("--hypernet_rank",  type=int, default=4)
    p.add_argument("--hypernet_hidden", type=int, default=256)
    p.add_argument("--hypernet_scale", type=float, default=1.0)
    p.add_argument("--force_recache",  action="store_true")

    # ── Phase B: ip_proj + attn_adapter on clean features ────────────────
    p.add_argument("--ip_adapter_path", type=str, required=True,
                   help="Path to ip-adapter_sdxl_vit-h.safetensors")
    p.add_argument("--ft_epochs",       type=int,   default=2)
    p.add_argument("--ft_lr",           type=float, default=1e-5)
    p.add_argument("--ft_batch_size",   type=int,   default=4)
    p.add_argument("--image_size",      type=int,   default=512)
    p.add_argument("--drop_prob",       type=float, default=0.1,
                   help="IP embedding dropout probability (default 0.1).")
    p.add_argument("--img_features_train_path", type=str, default=None)
    p.add_argument("--features_dir",    type=str, default=None)

    # ── Phase C: brain-signal fine-tuning (optional) ─────────────────────
    p.add_argument("--run_phase_c",     action="store_true",
                   help="Run Phase C after Phase B.")
    p.add_argument("--phase_c_train_mode", type=str, default="prior_only",
                   choices=["prior_only", "encoder_and_prior"],
                   help="What to train in Phase C.")
    p.add_argument("--phase_c_epochs",  type=int,   default=5)
    p.add_argument("--phase_c_lr",      type=float, default=1e-5)
    p.add_argument("--phase_c_batch_size", type=int, default=256)
    p.add_argument("--phase_c_ip_weight",  type=float, default=1.0,
                   help="Weight of IP token-align loss relative to bridge loss.")

    # ── Misc ─────────────────────────────────────────────────────────────
    p.add_argument("--output_dir",  type=str, required=True)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--gpu",         type=str, default="cuda:0")
    p.add_argument("--seed",        type=int, default=42)

    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.gpu if torch.cuda.is_available() else "cpu")

    # ── Validate arguments ────────────────────────────────────────────────
    if not args.standalone:
        if not args.encoder_path:
            p.error("--encoder_path is required unless --standalone is set.")
        if not args.prior_path:
            p.error("--prior_path is required unless --standalone is set.")
        if not args.data_path:
            p.error("--data_path is required unless --standalone is set.")

    # ── Banner ───────────────────────────────────────────────────────────
    print("=" * 62)
    if args.standalone:
        print("  BHA  —  Standalone IP-Adapter Training (Phase B only)")
    else:
        print("  BHA  —  IP-Adapter Fine-tuning (ip_proj + attn_adapter)")
    print("=" * 62)
    if not args.standalone:
        print(f"  Subject:        {args.subject}")
    print(f"  IP-Adapter:     {args.ip_adapter_path}")
    print(f"  Phase B:        {args.ft_epochs} epochs, lr={args.ft_lr}, "
          f"bs={args.ft_batch_size}, drop={args.drop_prob}")
    if not args.standalone and args.run_phase_c:
        print(f"  Phase C:        {args.phase_c_epochs} epochs, lr={args.phase_c_lr}, "
              f"mode={args.phase_c_train_mode}, ip_w={args.phase_c_ip_weight}")
    elif not args.standalone:
        print(f"  Phase C:        disabled")
    print(f"  Output:         {args.output_dir}")
    print("=" * 62)

    # ── Phase B: clean features → ip_proj + attn_adapter ─────────────────
    ip_proj_path, attn_adapter_path = phase_b_ddpm(args, device)

    # ── Phase C (optional, not in standalone mode) ───────────────────────
    prior_c_path, encoder_c_path = None, None
    if args.run_phase_c and not args.standalone:
        print("\n" + "=" * 62)
        print("  Phase C: Brain-signal fine-tuning")
        print("=" * 62)
        prior_c_path, encoder_c_path = phase_c_brain_finetune(
            args, ip_proj_path, device)
    elif args.run_phase_c and args.standalone:
        print("[INFO] Phase C skipped in standalone mode.")

    # ── Write marker files for the caller ──────────────────────────────
    marker = os.environ.get("_BHA_IP_PROJ_MARKER", "")
    if marker:
        with open(marker, "w") as f:
            lines = [ip_proj_path, attn_adapter_path]
            if prior_c_path:
                lines.append(prior_c_path)
            if encoder_c_path:
                lines.append(encoder_c_path)
            f.write("\n".join(lines))

    print(f"\n[Done] ip_proj:      {ip_proj_path}")
    print(f"       attn_adapter: {attn_adapter_path}")
    if prior_c_path:
        print(f"       prior(C):    {prior_c_path}")
    if encoder_c_path:
        print(f"       encoder(C):  {encoder_c_path}")


if __name__ == "__main__":
    main()
