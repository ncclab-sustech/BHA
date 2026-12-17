"""
BHA: Unified training script for ATMS EEG encoder + Prior.

Supports two prior types:
  --prior_type diffusion   Standard DDPM prior (noise → target)
  --prior_type bridge      Latent Schrödinger Bridge (EEG → target)

Training strategy (two-phase):
  Phase 1 (first encoder_only_ratio epochs): train ATMS encoder only
  Phase 2 (remaining epochs):
    --encoder_finetuning OFF (default): freeze encoder, train prior only
    --encoder_finetuning ON:  jointly train encoder + prior

All paths are passed via command-line arguments (see bha.pipelines.retrieval).
"""

from bha.checkpoint_io import load_checkpoint
import os
import sys
import csv
import random
import datetime
import argparse
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset, Dataset
from tqdm import tqdm

from bha.data.things_eeg2 import EEGDataset
from bha.data.things_meg import MEGDataset
from bha.data import dataset_switch
from bha.data import nsd as nsd_mode
from bha.data import tvsd as tvsd_mode
from bha.models.encoders.atms import extract_id_from_string
from bha.models.encoders.encoder_factory import build_encoder
from bha.models.priors import (
    build_prior, build_cascade_bridge, EmbeddingDataset, CascadeEmbeddingDataset,
    BRIDGE_PRIOR_TYPES, BRIDGE_PRIOR_UNAVAILABLE,
)
from bha.models.priors.network import EMA as EncoderEMA


class IPTokenProjection(nn.Module):
    """Frozen IP-Adapter image_proj: CLIP-ViT embedding → IP-Adapter tokens.

    Maps (B, embed_dim) → (B, num_tokens, cross_attn_dim) via:
        Linear(embed_dim, num_tokens * cross_attn_dim) + reshape + LayerNorm

    Weights are loaded directly from the IP-Adapter safetensors file
    (``image_proj.*`` keys).  For ip-adapter_sdxl_vit-h.safetensors:
        embed_dim=1024, num_tokens=4, cross_attn_dim=2048

    All parameters are frozen; the module is kept in eval mode.
    """

    def __init__(self, embed_dim: int, num_tokens: int, cross_attn_dim: int):
        super().__init__()
        self.num_tokens = num_tokens
        self.proj = nn.Linear(embed_dim, num_tokens * cross_attn_dim)
        self.norm = nn.LayerNorm(cross_attn_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        x = self.proj(x)
        x = x.view(b, self.num_tokens, -1)
        return self.norm(x)

    @classmethod
    def from_safetensors(cls, path: str, device: str = "cpu") -> "IPTokenProjection":
        """Load from ip-adapter_sdxl_vit-h.safetensors (image_proj.* keys)."""
        try:
            import safetensors.torch as sf
            state = sf.load_file(path, device="cpu")
        except ImportError:
            raise ImportError(
                "safetensors is required for IP token feature matching. "
                "Install with: pip install safetensors"
            )
        ip_keys = {k: v for k, v in state.items() if k.startswith("image_proj.")}
        if not ip_keys:
            raise ValueError(
                f"No 'image_proj.*' keys found in {path}. "
                f"Available keys (first 10): {list(state.keys())[:10]}"
            )
        proj_w = ip_keys.get("image_proj.proj.weight")
        norm_w = ip_keys.get("image_proj.norm.weight")
        if proj_w is None or norm_w is None:
            raise ValueError(
                "Expected 'image_proj.proj.weight' and 'image_proj.norm.weight'. "
                f"Found: {list(ip_keys.keys())}"
            )
        embed_dim = proj_w.shape[1]
        cross_attn_dim = norm_w.shape[0]
        num_tokens = proj_w.shape[0] // cross_attn_dim
        module = cls(embed_dim, num_tokens, cross_attn_dim)
        module.load_state_dict({
            "proj.weight": ip_keys["image_proj.proj.weight"].float(),
            "proj.bias":   ip_keys["image_proj.proj.bias"].float(),
            "norm.weight": ip_keys["image_proj.norm.weight"].float(),
            "norm.bias":   ip_keys["image_proj.norm.bias"].float(),
        })
        module.to(device)
        module.eval()
        for p in module.parameters():
            p.requires_grad_(False)
        print(
            f"[IPTokenProjection] Loaded from {path}\n"
            f"  embed_dim={embed_dim}, num_tokens={num_tokens}, "
            f"cross_attn_dim={cross_attn_dim}"
        )
        return module


@torch.no_grad()
def generate_diffusion_outputs(pipe, eeg_embeds, device,
                                batch_size=256, num_steps=50, guidance_scale=1.5):
    """
    Run a frozen diffusion prior on all EEG embeddings to obtain coarse
    image CLIP embeddings.  Used once to pre-compute the training dataset
    for the cascade bridge refinement stage.

    Args:
        pipe:          DiffusionPriorPipe (frozen, eval mode)
        eeg_embeds:    (N, D) EEG embeddings on CPU
        device:        torch device for inference
        batch_size:    inference batch size
        num_steps:     DDPM denoising steps (can be fewer than eval for speed)
        guidance_scale: CFG weight (0 = unconditional)

    Returns:
        (N, D) coarse image CLIP embeddings on CPU
    """
    pipe.diffusion_prior.eval()
    outputs = []
    n = len(eeg_embeds)
    for start in tqdm(range(0, n, batch_size),
                      desc="  [Cascade] Generating diffusion outputs",
                      leave=False):
        batch = eeg_embeds[start:start + batch_size].to(device)
        out = pipe.generate(
            c_embeds=batch,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
        )
        outputs.append(out.cpu())
    return torch.cat(outputs, dim=0)


def save_cascade_checkpoint(cascade_pipe, path):
    """Save cascade bridge checkpoint (bridge network + unified CLIP normalization + EMA)."""
    ckpt = {"state_dict": cascade_pipe.diffusion_prior.state_dict()}
    norm = cascade_pipe.get_normalization()
    for k, v in norm.items():
        ckpt[k] = v.cpu() if v is not None else None
    if cascade_pipe._ema is not None:
        ckpt["ema_state"] = cascade_pipe._ema.state_dict()
    torch.save(ckpt, path)


def load_cascade_checkpoint(cascade_pipe, path, device):
    """Load cascade bridge checkpoint (unified CLIP normalization)."""
    ckpt = load_checkpoint(path, map_location=device)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        cascade_pipe.diffusion_prior.load_state_dict(ckpt["state_dict"])
        if ckpt.get("mean_clip") is not None and ckpt.get("std_clip") is not None:
            cascade_pipe.set_normalization(
                mean_clip=ckpt["mean_clip"], std_clip=ckpt["std_clip"],
                mean_c=ckpt.get("mean_c"),   std_c=ckpt.get("std_c"),
            )
        if ckpt.get("ema_state") is not None and cascade_pipe._ema is not None:
            cascade_pipe._ema.load_state_dict(ckpt["ema_state"], device=device)
    else:
        cascade_pipe.diffusion_prior.load_state_dict(ckpt)


def save_prior_checkpoint(pipe, path, prior_type, ip_proj_meta=None):
    """Save prior checkpoint, bundling normalization stats and EMA.

    Args:
        ip_proj_meta: optional dict with 'num_tokens' and 'cross_attn_dim'
            when prior_align_image_proj is used.
    """
    ckpt = {"state_dict": pipe.diffusion_prior.state_dict()}
    if prior_type in ("bridge", "diffusion"):
        norm = pipe.get_normalization()
        if prior_type == "bridge":
            ckpt.update({
                "mean_x0": norm["mean_x0"].cpu() if norm["mean_x0"] is not None else None,
                "std_x0":  norm["std_x0"].cpu()  if norm["std_x0"]  is not None else None,
                "mean_x1": norm["mean_x1"].cpu() if norm["mean_x1"] is not None else None,
                "std_x1":  norm["std_x1"].cpu()  if norm["std_x1"]  is not None else None,
            })
        else:  # diffusion
            ckpt.update({
                "mean_x0": norm["mean_x0"].cpu() if norm["mean_x0"] is not None else None,
                "std_x0":  norm["std_x0"].cpu()  if norm["std_x0"]  is not None else None,
                "mean_c":  norm["mean_c"].cpu()  if norm["mean_c"]  is not None else None,
                "std_c":   norm["std_c"].cpu()   if norm["std_c"]   is not None else None,
            })
    if pipe._ema is not None:
        ckpt["ema_state"] = pipe._ema.state_dict()
    if ip_proj_meta is not None:
        ckpt["ip_proj_meta"] = ip_proj_meta
    torch.save(ckpt, path)


def load_prior_checkpoint(pipe, path, prior_type, device):
    """Load prior checkpoint, restoring normalization stats, and EMA."""
    ckpt = load_checkpoint(path, map_location=device)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        pipe.diffusion_prior.load_state_dict(ckpt["state_dict"])
        if prior_type == "bridge":
            if ckpt.get("mean_x0") is not None:
                pipe.set_normalization(
                    ckpt["mean_x0"], ckpt["std_x0"],
                    ckpt["mean_x1"], ckpt["std_x1"],
                )
            elif ckpt.get("embed_mean") is not None:
                pipe.set_normalization(
                    ckpt["embed_mean"], ckpt["embed_std"],
                    ckpt["embed_mean"], ckpt["embed_std"],
                )
        elif prior_type == "diffusion":
            if ckpt.get("mean_x0") is not None:
                pipe.set_normalization(
                    ckpt["mean_x0"], ckpt["std_x0"],
                    ckpt.get("mean_c"), ckpt.get("std_c"),
                )
        if ckpt.get("ema_state") is not None and pipe._ema is not None:
            pipe._ema.load_state_dict(ckpt["ema_state"], device=device)
    else:
        pipe.diffusion_prior.load_state_dict(ckpt)

# 17 posterior visual-area channels (P / PO / O) — indices 46–62 in the
# standard 63-channel ordering used by THINGS-EEG2.
VISUAL_CHANNEL_INDICES = list(range(46, 63))
NUM_VISUAL_CHANNELS = len(VISUAL_CHANNEL_INDICES)  # 17


# ─────────────────────────────────────────────────────────────────────────────
# Data split
# ─────────────────────────────────────────────────────────────────────────────
def validation_split_seed(training_seed):
    """Seed of the train/validation image split.

    The final protocol fixes the split across training seeds by exporting
    ``VALIDATION_SPLIT_SEED`` (42); without it the split follows the training seed.
    """
    return int(os.environ.get('VALIDATION_SPLIT_SEED', training_seed))


def stratified_condition_split(n_classes=1654, conditions_per_class=10,
                               trials_per_condition=4, val_ratio=0.1, seed=42):
    """
    Split training indices by *condition* within each class.

    Data layout per subject (66160 total):
        class 0: [cond0_t0 cond0_t1 cond0_t2 cond0_t3  cond1_t0 ... cond9_t3]
        class 1: [...]
    Each class occupies conditions_per_class * trials_per_condition = 40 indices.
    Returns train_indices, val_indices (sorted).
    """
    rng = np.random.RandomState(seed)
    total_per_class = conditions_per_class * trials_per_condition
    n_val_conds = max(1, int(round(conditions_per_class * val_ratio)))

    train_indices, val_indices = [], []
    for cls in range(n_classes):
        base = cls * total_per_class
        conds = list(range(conditions_per_class))
        rng.shuffle(conds)
        val_conds = set(conds[:n_val_conds])
        for c in range(conditions_per_class):
            for t in range(trials_per_condition):
                idx = base + c * trials_per_condition + t
                if c in val_conds:
                    val_indices.append(idx)
                else:
                    train_indices.append(idx)

    train_indices.sort()
    val_indices.sort()
    return train_indices, val_indices


# ─────────────────────────────────────────────────────────────────────────────
# Cross-repetition consistency helpers
# ─────────────────────────────────────────────────────────────────────────────

class IndexedSubset(Dataset):
    """Subset that also yields the global dataset index alongside each item.

    The DataLoader batch becomes an 8-tuple:
        (eeg_data, labels, text, text_features, img, img_features, img_index, global_idx)
    Used by the consistency loss to look up same-condition partner trials without
    modifying EEGDataset or breaking any other DataLoader in the pipeline.
    """

    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, local_idx):
        global_idx = self.indices[local_idx]
        return self.dataset[global_idx] + (global_idx,)


def _build_partner_map(train_indices):
    """Return mapping  global_idx → [partner_global_indices].

    In THINGS-EEG2, 4 trials of the same condition (same stimulus image) share
    a condition block: global indices [ci*4, ci*4+1, ci*4+2, ci*4+3].
    stratified_condition_split always moves a full condition block to val, so
    every trial in train_indices has all three partners also in train_indices.
    """
    cond_buckets = defaultdict(list)
    for gidx in train_indices:
        cond_buckets[gidx // 4].append(gidx)
    return {
        gidx: [j for j in cond_buckets[gidx // 4] if j != gidx]
        for gidx in train_indices
    }


def _consistency_loss(feat_a: torch.Tensor, feat_b: torch.Tensor,
                      temp: float = 0.07) -> torch.Tensor:
    """Symmetric InfoNCE (SimCLR-style) between same-condition EEG pair embeddings.

    feat_a[i] and feat_b[i] are embeddings of two independently drawn trials
    (or trial-averages) from the *same* stimulus condition — they form a positive
    pair.  All cross pairs (feat_a[i], feat_b[j≠i]) are negatives.

    Unlike plain cosine distance this loss:
    - cannot collapse to a trivial constant solution
    - is calibrated by temperature `temp` (lower = harder negatives)
    - is directionally equivalent to the CLIP alignment objective

    Args:
        feat_a, feat_b : [N, D] float tensors on the same device
        temp           : softmax temperature (default matches CLIP's 0.07)
    Returns:
        scalar loss
    """
    fa = torch.nn.functional.normalize(feat_a, dim=-1)
    fb = torch.nn.functional.normalize(feat_b, dim=-1)
    N  = fa.shape[0]
    labels = torch.arange(N, device=fa.device)

    logits_ab = fa @ fb.T / temp   # [N, N]
    logits_ba = fb @ fa.T / temp   # [N, N]

    loss = (torch.nn.functional.cross_entropy(logits_ab, labels)
            + torch.nn.functional.cross_entropy(logits_ba, labels)) / 2
    return loss


def _cosine_pair_consistency(
    feat_a: torch.Tensor, feat_b: torch.Tensor
) -> torch.Tensor:
    """Match two views of the same EEG without constraining feature norms."""
    return (
        1.0
        - torch.nn.functional.cosine_similarity(feat_a, feat_b, dim=-1)
    ).mean()


def _cross_subject_same_image_consistency(
    features: torch.Tensor,
    image_ids: torch.Tensor,
    subject_ids: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Cosine loss for same-image EEG pairs recorded from different subjects."""
    image_ids = image_ids.to(device=features.device, dtype=torch.long)
    subject_ids = subject_ids.to(device=features.device, dtype=torch.long)
    positive = image_ids[:, None].eq(image_ids[None, :])
    positive &= subject_ids[:, None].ne(subject_ids[None, :])
    positive = torch.triu(positive, diagonal=1)
    pair_count = int(positive.sum().item())
    if pair_count == 0:
        return features.sum() * 0.0, 0
    normalized = torch.nn.functional.normalize(features, dim=-1)
    cosine = normalized @ normalized.T
    return (1.0 - cosine[positive]).mean(), pair_count


# ─────────────────────────────────────────────────────────────────────────────
# Encoder training helpers
# ─────────────────────────────────────────────────────────────────────────────

def _mmd_rbf(x, y, sigma=1.0):
    """
    Batch Maximum Mean Discrepancy (MMD) with a single RBF kernel.

    Measures the kernel-space distance between the distributions of x and y.
    A value of 0 means the two batches are indistinguishable by the kernel.

    Args:
        x, y: (N, D) float tensors on the same device
        sigma: RBF bandwidth; larger σ → smoother, less sensitive to detail
    Returns:
        scalar MMD² estimate (non-negative)
    """
    xx = x @ x.T
    yy = y @ y.T
    xy = x @ y.T
    rx = xx.diagonal().unsqueeze(1)   # (N, 1)
    ry = yy.diagonal().unsqueeze(1)
    K_xx = torch.exp(-(rx + rx.T - 2 * xx) / (2 * sigma ** 2))
    K_yy = torch.exp(-(ry + ry.T - 2 * yy) / (2 * sigma ** 2))
    K_xy = torch.exp(-(rx + ry.T - 2 * xy) / (2 * sigma ** 2))
    return K_xx.mean() + K_yy.mean() - 2 * K_xy.mean()


def _rsa_loss(eeg_features: torch.Tensor, img_features: torch.Tensor,
              sample_size: int = 0) -> torch.Tensor:
    """Representational Similarity Analysis (RSA) loss.

    Encourages the pairwise similarity structure (geometry) of EEG embeddings
    to match that of image embeddings.  This is a differentiable proxy for the
    offline RSA metric: higher Pearson correlation between modality-specific
    representational similarity matrices → better manifold alignment.

    Pipeline:
        1. L2-normalise both feature sets
        2. Build N×N cosine-similarity matrices  S_eeg, S_img
        3. Extract upper-triangle vectors (unique pairs, excl. diagonal)
        4. Loss = 1 − Pearson(upper(S_eeg), upper(S_img))

    When sample_size > 0 and N > sample_size, a random subset is drawn each
    call to keep cost at O(sample_size²) instead of O(N²).

    Args:
        eeg_features: [N, D]  EEG embeddings  (requires grad)
        img_features: [N, D]  image embeddings (typically frozen / detached)
        sample_size:  subsample count; 0 = use full batch.
    Returns:
        scalar loss in [0, 2]  (0 = perfect positive correlation)
    """
    N = eeg_features.shape[0]
    if N < 3:
        return eeg_features.sum() * 0.0

    if 0 < sample_size < N:
        idx = torch.randperm(N, device=eeg_features.device)[:sample_size]
        eeg_features = eeg_features[idx]
        img_features = img_features[idx]
        N = sample_size

    eeg_n = nn.functional.normalize(eeg_features, dim=-1)
    img_n = nn.functional.normalize(img_features, dim=-1)

    sim_eeg = eeg_n @ eeg_n.T                       # [N, N]
    sim_img = img_n @ img_n.T                        # [N, N]

    triu = torch.triu_indices(N, N, offset=1, device=eeg_features.device)
    v_eeg = sim_eeg[triu[0], triu[1]]                # [N*(N-1)/2]
    v_img = sim_img[triu[0], triu[1]]

    v_eeg_c = v_eeg - v_eeg.mean()
    v_img_c = v_img - v_img.mean()

    pearson_r = (v_eeg_c * v_img_c).sum() / (
        torch.sqrt((v_eeg_c ** 2).sum() * (v_img_c ** 2).sum()) + 1e-8)

    return 1.0 - pearson_r


def _half_normalize(x, half_dim: int = 1024):
    """L2-normalise each half of a 2*half_dim vector independently."""
    a = nn.functional.normalize(x[..., :half_dim], dim=-1)
    b = nn.functional.normalize(x[..., half_dim:], dim=-1)
    return torch.cat([a, b], dim=-1)


# ─────────────────────────────────────────────────────────────────────────────
# Fusion projector pre-training (Strategy A: Source-Dropout Self-Contrastive)
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def _collect_all_vision_features(
    img_features_per_class,
    img_extra_cls_per_class: dict,
    img_extra_cls_all: dict,
    fusion_components: set,
    proj_cls_key: str = '_proj_cls_intermediate',
    device: str = 'cpu',
):
    """Gather per-class vision features into aligned tensors for pre-training.

    Returns:
        cls_feats: (N, cls_dim)  — CLS or intermediate proj_cls features
        source_feats: dict[str, (N, dim)] — one tensor per active fusion source
    """
    N = img_features_per_class.shape[0]
    if proj_cls_key in img_extra_cls_per_class:
        cls_feats = img_extra_cls_per_class[proj_cls_key].float()
    else:
        cls_feats = img_features_per_class.float()

    source_feats = {}
    for sn in fusion_components:
        if sn in ('pure_cls', 'concat_vae', 'proj_cls', 'patch', 'vae'):
            continue
        feats = img_extra_cls_per_class.get(sn)
        if feats is not None:
            source_feats[sn] = feats.float()
    return cls_feats, source_feats


def pretrain_fusion_projector(
    patch_proj: nn.Module,
    cls_feats: torch.Tensor,
    source_feats: dict,
    fusion_components: set,
    device: torch.device,
    epochs: int = 150,
    batch_size: int = 1024,
    lr: float = 1e-3,
    source_drop_prob: float = 0.4,
    temperature_init: float = 0.07,
):
    """Pre-train vision fusion projector with source-dropout self-contrastive loss.

    For each mini-batch of images, two augmented "views" are created by randomly
    masking different subsets of vision sources.  A symmetric CLIP contrastive
    loss encourages same-image views to be close, different-image views to be far.
    This produces a discriminative fused representation without involving EEG.

    Args:
        patch_proj: the fusion projector module (will be modified in-place).
        cls_feats: (N, cls_dim) CLS features for all training classes.
        source_feats: {source_name: (N, dim)} per-source features.
        fusion_components: set of active fusion component names.
        device: target device.
        epochs: number of pre-training epochs.
        batch_size: contrastive batch size.
        lr: AdamW learning rate.
        source_drop_prob: per-source independent dropout probability.
        temperature_init: initial log(1/t) for the learnable temperature.
    """
    from bha.losses.contrastive import ClipLoss

    N = cls_feats.shape[0]
    source_keys = [k for k in source_feats if k in fusion_components]
    n_sources = len(source_keys) + 1  # +1 for CLS branch

    logit_scale = nn.Parameter(
        torch.ones([], device=device) * np.log(1.0 / temperature_init)
    )
    clip_loss_fn = ClipLoss()

    all_params = list(patch_proj.parameters()) + [logit_scale]
    optimizer = AdamW(all_params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    cls_feats = cls_feats.to(device)
    source_feats_d = {k: v.to(device) for k, v in source_feats.items() if k in source_keys}

    patch_proj.train()

    print(f"\n{'='*60}")
    print(f"  Fusion Projector Pre-training (Strategy A)")
    print(f"  Source-Dropout Self-Contrastive Learning")
    print(f"{'='*60}")
    print(f"  Sources:    CLS + {source_keys}")
    print(f"  N classes:  {N}")
    print(f"  Epochs:     {epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  LR:         {lr}")
    print(f"  Drop prob:  {source_drop_prob}")
    print(f"  Temp init:  {temperature_init}")
    print(f"{'='*60}\n")

    indices = torch.arange(N, device=device)
    best_loss = float('inf')
    best_state = None

    for epoch in range(epochs):
        perm = torch.randperm(N, device=device)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            idx = perm[start:end]
            B = idx.shape[0]
            if B < 4:
                continue

            cls_b = cls_feats[idx]
            src_b = {k: v[idx] for k, v in source_feats_d.items()}

            # Generate two independent dropout masks (per source, per view)
            def _make_dropout_view():
                mask = {}
                for k in source_keys:
                    mask[k] = (torch.rand(1, device=device) > source_drop_prob).float()
                cls_mask = (torch.rand(1, device=device) > source_drop_prob).float()
                # Ensure at least one source survives
                alive = cls_mask.item() + sum(m.item() for m in mask.values())
                if alive < 0.5:
                    # Revive a random source
                    choices = ['_cls'] + source_keys
                    revive = choices[torch.randint(len(choices), (1,)).item()]
                    if revive == '_cls':
                        cls_mask = torch.ones(1, device=device)
                    else:
                        mask[revive] = torch.ones(1, device=device)
                return cls_mask, mask

            cls_m1, src_m1 = _make_dropout_view()
            cls_m2, src_m2 = _make_dropout_view()

            kwargs_v1 = {k: src_b[k] * src_m1[k] for k in source_keys}
            kwargs_v2 = {k: src_b[k] * src_m2[k] for k in source_keys}

            fused_v1 = patch_proj(cls_b * cls_m1, **kwargs_v1)
            fused_v2 = patch_proj(cls_b * cls_m2, **kwargs_v2)

            loss = clip_loss_fn(fused_v1, fused_v2, logit_scale.exp())

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)

        if avg_loss < best_loss:
            best_loss = avg_loss
            best_state = {k: v.clone() for k, v in patch_proj.state_dict().items()}

        if (epoch + 1) % 10 == 0 or epoch == 0:
            temp = logit_scale.exp().item()
            print(f"  [FusionPretrain] Epoch {epoch+1:3d}/{epochs} "
                  f"| loss={avg_loss:.4f} | best={best_loss:.4f} | temp={temp:.2f}")

    # Restore best weights
    if best_state is not None:
        patch_proj.load_state_dict(best_state)
    print(f"  [FusionPretrain] Done. Best loss: {best_loss:.4f}\n")

    return patch_proj


def compute_loss(eeg_model, eeg_features, img_features, loss_type, loss_alpha,
                 loss_clip_weight=0.10, loss_mse_weight=0.90,
                 loss_norm_mse_weight=0.0, loss_cosine_weight=0.0,
                 loss_mmd_weight=0.0, loss_mmd_sigma=1.0,
                 loss_rsa_weight=0.0, rsa_sample_size=0,
                 concat_half_norm: bool = False,
                 enc_ip_token_weight=0.0, enc_ip_proj=None,
                 enc_ip_clip_weight=0.0,
                 labels=None, grouped_clip_weight=1.0,
                 grouped_loss_mode='logsumexp'):
    """
    Compute encoder alignment loss.

    loss_type='mse_clip'      — alpha*MSE*10 + (1-alpha)*CLIP*10  (original ATM)
    loss_type='symmetric_clip'— pure symmetric CLIP loss            (UBP-style)
    loss_type='grouped_clip'  — paired/class multi-positive CLIP blend
    loss_type='direct_align_proj' — EEG encoder (8192-d) directly targets
        flatten(frozen_ip_proj(img_features)):
          mse_w  * MSE(eeg_8192, target_8192)
        + clip_w * SymCLIP(L2norm(eeg_8192), L2norm(target_8192))
    loss_type='custom'        — weighted sum of any active terms:
        clip_w     * CLIP
      + mse_w      * MSE(eeg, img)
      + norm_w     * MSE(L2_norm(eeg), L2_norm(img))         [direction-only alignment]
      + cos_w      * (1 - cosine_similarity(eeg, img))        [absolute angle penalty]
      + mmd_w      * MMD_RBF(eeg, img, sigma)                 [distribution matching]
      + rsa_w      * RSA(eeg, img)                             [representational geometry]
      + ip_w       * MSE(ip_proj(eeg), ip_proj(img))          [IP-Adapter token alignment]
      + ip_clip_w  * SymCLIP(L2_norm(flat(ip_proj(eeg))),
                             L2_norm(flat(ip_proj(img))))     [IP token symmetric CLIP]

    For any mode that includes a CLIP contrastive term, both feature vectors are
    L2-normalised before entering ClipLoss so that the dot product equals cosine
    similarity and logit_scale acts as a pure temperature.  Non-CLIP terms
    (MSE, MMD, RSA, …) continue to operate on the raw, un-normalised features.
    """
    logit_scale = eeg_model.get_logit_scale()

    # direct_align_proj: encoder outputs 8192-d, target is flatten(ip_proj(1024-d CLIP))
    if loss_type == 'direct_align_proj':
        assert enc_ip_proj is not None, (
            "direct_align_proj requires enc_ip_proj (frozen IP-Adapter image_proj)")
        with torch.no_grad():
            target_tokens = enc_ip_proj(img_features)         # (B, T, D)
        b = target_tokens.shape[0]
        target_flat = target_tokens.view(b, -1)               # (B, T*D=8192)
        total = eeg_features.sum() * 0.0
        if loss_mse_weight > 0:
            total = total + loss_mse_weight * nn.functional.mse_loss(
                eeg_features, target_flat)
        if loss_clip_weight > 0:
            eeg_n = nn.functional.normalize(eeg_features, dim=-1)
            tgt_n = nn.functional.normalize(target_flat, dim=-1)
            total = total + loss_clip_weight * eeg_model.loss_func(
                eeg_n, tgt_n, logit_scale)
        return total, logit_scale

    # concat_vae mode: per-half L2-normalisation so each 1024-d subspace
    # is independently unit-normed before the contrastive dot-product.
    if concat_half_norm:
        eeg_n = _half_normalize(eeg_features)
        img_n = _half_normalize(img_features)
    else:
        eeg_n = nn.functional.normalize(eeg_features, dim=-1)
        img_n = nn.functional.normalize(img_features, dim=-1)
    clip_loss = eeg_model.loss_func(eeg_n, img_n, logit_scale)

    if loss_type == 'symmetric_clip':
        return clip_loss, logit_scale

    if loss_type == 'grouped_clip':
        if labels is None:
            raise ValueError("grouped_clip requires one class label per batch row")
        if not 0.0 <= float(grouped_clip_weight) <= 1.0:
            raise ValueError("grouped_clip_weight must be in [0,1]")
        from bha.data.meg_grouped_contrast import (
            grouped_prototype_clip_loss,
            multipositive_symmetric_clip_loss,
        )
        if grouped_loss_mode == 'prototype':
            grouped_loss = grouped_prototype_clip_loss(
                eeg_features, img_features, labels, logit_scale
            )
        else:
            grouped_loss = multipositive_symmetric_clip_loss(
                eeg_features,
                img_features,
                labels,
                logit_scale,
                positive_mode=grouped_loss_mode,
            )
        weight = float(grouped_clip_weight)
        return (1.0 - weight) * clip_loss + weight * grouped_loss, logit_scale

    if loss_type == 'mse_clip':
        mse = nn.functional.mse_loss(eeg_features, img_features)
        combined = loss_alpha * mse * 10 + (1 - loss_alpha) * clip_loss * 10
        return combined, logit_scale

    # 'custom': composable weighted sum — only active terms enter the graph
    total = eeg_features.sum() * 0.0  # zero scalar on correct device, with grad
    if loss_clip_weight > 0:
        total = total + loss_clip_weight * clip_loss
    if loss_mse_weight > 0:
        total = total + loss_mse_weight * nn.functional.mse_loss(eeg_features, img_features)
    if loss_norm_mse_weight > 0:
        total = total + loss_norm_mse_weight * nn.functional.mse_loss(eeg_n, img_n)
    if loss_cosine_weight > 0:
        cos_sim = nn.functional.cosine_similarity(eeg_features, img_features, dim=-1).mean()
        total = total + loss_cosine_weight * (1.0 - cos_sim)
    if loss_mmd_weight > 0:
        total = total + loss_mmd_weight * _mmd_rbf(eeg_features, img_features, loss_mmd_sigma)
    if loss_rsa_weight > 0:
        total = total + loss_rsa_weight * _rsa_loss(eeg_features, img_features, rsa_sample_size)
    if enc_ip_token_weight > 0 and enc_ip_proj is not None:
        with torch.no_grad():
            target_tokens = enc_ip_proj(img_features)
        pred_tokens = enc_ip_proj(eeg_features)
        total = total + enc_ip_token_weight * nn.functional.mse_loss(pred_tokens, target_tokens)
    if enc_ip_clip_weight > 0 and enc_ip_proj is not None:
        with torch.no_grad():
            tgt_tok = enc_ip_proj(img_features)                          # (B, T, D)
        pred_tok = enc_ip_proj(eeg_features)                             # (B, T, D)
        # flatten → (B, T*D=8192) then L2-normalise each row
        b = pred_tok.shape[0]
        pred_flat = nn.functional.normalize(pred_tok.view(b, -1), dim=-1)
        tgt_flat  = nn.functional.normalize(tgt_tok.view(b, -1),  dim=-1)
        total = total + enc_ip_clip_weight * eeg_model.loss_func(pred_flat, tgt_flat, logit_scale)
    return total, logit_scale


def train_encoder_epoch(sub, eeg_model, dataloader, optimizer, device,
                        img_features_per_class, loss_type='mse_clip',
                        loss_alpha=0.90, channel_indices=None, loss_kwargs=None,
                        consistency_weight=0.0, consistency_temp=0.07,
                        partner_map=None, full_dataset=None, encoder_ema=None,
                        snr_distill_weight=0.0, lora_pairs=None,
                        enc_dino_weight=0.0, enc_dino_proj=None,
                        dino_feats_per_class=None,
                        patch_proj=None,
                        img_patch_features_per_class=None,
                        img_patch_features_all=None,
                        img_vae_features_per_class=None,
                        img_vae_features_all=None,
                        img_extra_cls_per_class=None,
                        img_extra_cls_all=None,
                        fusion_type='patch',
                        time_window=None,
                        img_proj=None,
                        micro_batch_size=0,
                        use_batch_subject_ids=False,
                        disable_subject_token=False,
                        subject_token_keep_prob=1.0,
                        brainvit_shared_retrieval_weight=0.0,
                        brainvit_shared_private_weight=0.0,
                        brainvit_cross_subject_weight=0.0,
                        grouped_signal_average_weight=0.0,
                        grouped_main_examples_per_group=4,
                        grouped_signal_average_examples=0,
                        eeg_concept_average_batcher=None,
                        eeg_concept_average_examples=0,
                        eeg_concept_average_classes=64,
                        eeg_concept_average_weight=0.0,
                        img_features_all=None):
    """Train encoder for one epoch.

    When consistency_weight > 0 and partner_map / full_dataset are provided,
    each batch also fetches a same-condition partner trial and computes the
    cross-repetition InfoNCE consistency loss.  The main and partner EEG are
    processed in a single combined forward pass to avoid duplicate overhead.

    When snr_distill_weight > 0 and encoder_ema is set, each batch additionally
    computes an SNR-aware self-distillation loss:
        teacher: EMA encoder applied to the condition's 4-trial mean (high SNR)
        student: main encoder on the current noisy trial/mix  (low SNR)
        loss:    MSE(student_embed, teacher_embed.detach())
    This forces the encoder to produce the same embedding regardless of
    per-trial noise, closing the train (few-trial) → test (80-trial) SNR gap.
    Requires encoder_ema, full_dataset with _cond_sums, and IndexedSubset
    (global_indices in batch).

    When enc_dino_weight > 0 and enc_dino_proj / dino_feats_per_class are
    provided, each batch computes an encoder-level DINOv2 alignment loss:
        loss = -cosine_sim(enc_dino_proj(eeg_features), dino_cls[labels])
    Forces the encoder to extract richer features from EEG that capture
    DINOv2's structural/textural information alongside CLIP semantics.
    The projector is a training-only auxiliary head (discarded at inference).

    The dataloader is expected to yield 7-element batches (from IndexedSubset)
    when consistency or snr_distill is active, or 6-element batches otherwise.
    """
    _uses_subject_montage = bool(
        getattr(eeg_model, "supports_subject_montage", False)
    )
    if _uses_subject_montage:
        eeg_model.set_subject_conditioning_enabled(
            not disable_subject_token
        )
    eeg_model.train()
    if enc_dino_proj is not None:
        enc_dino_proj.train()
    if patch_proj is not None and any(p.requires_grad for p in patch_proj.parameters()):
        patch_proj.train()
    if img_proj is not None:
        img_proj.train()
    img_features_per_class = img_features_per_class.to(device).float()

    from bha.models.encoders.atms import parse_fusion_components
    _fusion_comps = parse_fusion_components(fusion_type)
    _is_concat = 'concat_vae' in _fusion_comps
    _is_direct_align = (loss_type == 'direct_align_proj')
    if img_extra_cls_per_class is None:
        img_extra_cls_per_class = {}
    if img_extra_cls_all is None:
        img_extra_cls_all = {}

    # Pre-compute enhanced class-level features for in-epoch accuracy tracking.
    # direct_align_proj: gallery stays as-is; accuracy is skipped at scoring time.
    if _is_direct_align:
        img_features_per_class_acc = img_features_per_class  # placeholder
    elif _is_concat and img_vae_features_per_class is not None:
        with torch.no_grad():
            _cls_n = nn.functional.normalize(img_features_per_class, dim=-1)
            _vae_n = nn.functional.normalize(
                img_vae_features_per_class.to(device).float(), dim=-1)
            img_features_per_class_acc = torch.cat([_cls_n, _vae_n], dim=-1)
    elif patch_proj is not None:
        with torch.no_grad():
            _fwd_kwargs = {}
            if 'patch' in _fusion_comps and img_patch_features_per_class is not None:
                _fwd_kwargs['patch'] = img_patch_features_per_class.to(device).float()
            if 'vae' in _fusion_comps and img_vae_features_per_class is not None:
                _fwd_kwargs['vae'] = img_vae_features_per_class.to(device).float()
            for _sn, _feats in img_extra_cls_per_class.items():
                if _sn in _fusion_comps:
                    _fwd_kwargs[_sn] = _feats.to(device).float()
            _cls_pc = img_features_per_class
            if '_proj_cls_intermediate' in img_extra_cls_per_class:
                _cls_pc = img_extra_cls_per_class['_proj_cls_intermediate'].to(device).float()
            img_features_per_class_acc = patch_proj(
                _cls_pc, **_fwd_kwargs)
    elif img_proj is not None:
        with torch.no_grad():
            img_features_per_class_acc = img_proj(img_features_per_class)
    else:
        img_features_per_class_acc = img_features_per_class

    total_loss, correct, total = 0, 0, 0
    total_c_loss, n_c_batches = 0.0, 0
    total_d_loss, n_d_batches = 0.0, 0  # distillation tracking
    total_enc_dino_loss, n_enc_dino_batches = 0.0, 0
    total_shared_loss, n_shared_batches = 0.0, 0
    total_shared_private_loss = 0.0
    total_cross_subject_loss, n_cross_subject_batches = 0.0, 0
    total_cross_subject_pairs = 0
    total_group_average_loss, n_group_average_batches = 0.0, 0
    total_eeg_concept_average_loss, n_eeg_concept_average_batches = 0.0, 0
    use_brainvit_dual_path = any(
        weight > 0.0
        for weight in (
            brainvit_shared_retrieval_weight,
            brainvit_shared_private_weight,
            brainvit_cross_subject_weight,
        )
    )
    if use_brainvit_dual_path and micro_batch_size > 0:
        raise ValueError(
            "BrainViT shared/private dual-path loss is incompatible with GradCache"
        )

    use_consistency = (
        consistency_weight > 0.0
        and partner_map is not None
        and full_dataset is not None
    )

    for batch_idx, batch in enumerate(dataloader):
        # With --use_batch_subject_ids, EEGDataset appends a zero-based subject
        # id. IndexedSubset then appends the global index after that.
        batch_subject_ids = None
        if use_batch_subject_ids and len(batch) == 9:
            eeg_data, labels, text, text_features, img, img_features, img_indices, batch_subject_ids, global_indices = batch
        elif use_batch_subject_ids and len(batch) == 8:
            eeg_data, labels, text, text_features, img, img_features, img_indices, batch_subject_ids = batch
            global_indices = None
        elif len(batch) == 8:
            eeg_data, labels, text, text_features, img, img_features, img_indices, global_indices = batch
        elif len(batch) == 7:
            eeg_data, labels, text, text_features, img, img_features, img_indices = batch
            global_indices = None
        else:
            eeg_data, labels, text, text_features, img, img_features = batch
            img_indices = None
            global_indices = None

        eeg_data = eeg_data.to(device)
        if channel_indices is not None:
            eeg_data = eeg_data[:, channel_indices, :]
        if time_window is not None:
            eeg_data = eeg_data[..., time_window[0]:time_window[1]]
        img_features = img_features.to(device).float()
        labels = labels.to(device)

        optimizer.zero_grad()
        batch_size = eeg_data.size(0)
        if _uses_subject_montage:
            eeg_model.set_subject_conditioning_enabled(
                not disable_subject_token
            )
        if disable_subject_token and not _uses_subject_montage:
            subject_ids = None
        elif batch_subject_ids is not None:
            subject_ids = batch_subject_ids.to(device=device, dtype=torch.long)
        else:
            subject_id = extract_id_from_string(sub)
            if _uses_subject_montage:
                subject_id -= 1
            subject_ids = torch.full((batch_size,), subject_id, dtype=torch.long, device=device)
        if (
            subject_ids is not None
            and subject_token_keep_prob < 1.0
            and torch.rand((), device=device) >= subject_token_keep_prob
        ):
            if _uses_subject_montage:
                eeg_model.set_subject_conditioning_enabled(False)
            else:
                subject_ids = None

        # In the controlled MEG K-average grid the sampler may return up to
        # 12 observations per concept, but the primary retrieval objective is
        # deliberately fixed at K=4.  Select those rows before BrainViT so the
        # encoder activation footprint is invariant to auxiliary K.  The
        # remaining observations are consumed only after raw-signal averaging
        # in the auxiliary branch below.
        explicit_group_average = grouped_signal_average_examples > 0
        signal_group_ids = labels
        main_mask = torch.ones_like(labels, dtype=torch.bool)
        if explicit_group_average:
            from bha.data.meg_grouped_contrast import (
                first_k_per_group_mask,
                subject_class_group_ids,
            )
            if use_brainvit_dual_path or use_consistency:
                raise ValueError(
                    'Explicit grouped signal K is incompatible with '
                    'shared/private or consistency training paths'
                )
            if snr_distill_weight > 0.0 or enc_dino_weight > 0.0:
                raise ValueError(
                    'Explicit grouped signal K is incompatible with SNR/DINO '
                    'encoder auxiliaries'
                )
            if batch_subject_ids is not None:
                signal_group_ids = subject_class_group_ids(
                    labels, batch_subject_ids.to(device=labels.device)
                )
            main_mask = first_k_per_group_mask(
                signal_group_ids, grouped_main_examples_per_group
            )

        # ── GradCache path: micro-batch encoder, full-batch contrastive loss ──
        _use_gradcache = (micro_batch_size > 0 and batch_size > micro_batch_size)
        if _use_gradcache:
            mbs = micro_batch_size

            # Phase 1 — collect encoder features without storing activations
            _gc_feats = []
            with torch.no_grad():
                for _gi in range(0, batch_size, mbs):
                    _ge = min(_gi + mbs, batch_size)
                    _gx = eeg_data[_gi:_ge]
                    _gids = None if subject_ids is None else subject_ids[_gi:_ge]
                    _gf = eeg_model(_gx, _gids, lora_pairs=lora_pairs).float()
                    _gc_feats.append(_gf)
            all_eeg = torch.cat(_gc_feats, dim=0)          # [N, D]
            del _gc_feats
            all_eeg.requires_grad_(True)

            # Compute img_target (same logic as original path)
            _has_patch_all = img_patch_features_all is not None
            _has_vae_all   = img_vae_features_all is not None
            if _is_direct_align:
                img_target = img_features
            elif _is_concat and _has_vae_all:
                _idx = img_indices if img_indices is not None else labels.cpu()
                _cls_n = nn.functional.normalize(img_features, dim=-1)
                _vae_n = nn.functional.normalize(
                    img_vae_features_all[_idx].to(device).float(), dim=-1)
                img_target = torch.cat([_cls_n, _vae_n], dim=-1)
            elif patch_proj is not None:
                _idx = img_indices if img_indices is not None else labels.cpu()
                _fwd_kwargs_b = {}
                if 'patch' in _fusion_comps and _has_patch_all:
                    _fwd_kwargs_b['patch'] = img_patch_features_all[_idx].to(device).float()
                if 'vae' in _fusion_comps and _has_vae_all:
                    _fwd_kwargs_b['vae'] = img_vae_features_all[_idx].to(device).float()
                for _sn, _ext_all in img_extra_cls_all.items():
                    if _sn in _fusion_comps:
                        _fwd_kwargs_b[_sn] = _ext_all[_idx].to(device).float()
                _cls_in = img_features
                if '_proj_cls_intermediate' in img_extra_cls_all:
                    _cls_in = img_extra_cls_all['_proj_cls_intermediate'][_idx].to(device).float()
                img_target = patch_proj(_cls_in, **_fwd_kwargs_b)
            elif img_proj is not None:
                img_target = img_proj(img_features)
            else:
                img_target = img_features

            # Phase 2 — compute loss on full features; backward sets grads for
            # logit_scale / projectors AND feature-level gradients in all_eeg.grad
            loss, logit_scale = compute_loss(eeg_model, all_eeg, img_target,
                                             loss_type, loss_alpha,
                                             concat_half_norm=_is_concat,
                                             labels=labels,
                                             **(loss_kwargs or {}))
            if (enc_dino_weight > 0 and enc_dino_proj is not None
                    and dino_feats_per_class is not None):
                _dt = dino_feats_per_class[labels.cpu()].to(device)
                _dz = nn.functional.normalize(_dt, dim=-1)
                _dp = nn.functional.normalize(enc_dino_proj(all_eeg), dim=-1)
                _edl = -(_dp * _dz).sum(dim=-1).mean()
                loss = loss + enc_dino_weight * _edl
                total_enc_dino_loss += _edl.item()
                n_enc_dino_batches += 1

            loss.backward()
            feat_grads = all_eeg.grad.detach().clone()
            # keep all_eeg data (detached) for accuracy tracking
            _gc_eeg_for_acc = all_eeg.detach()
            del all_eeg

            # Phase 3 — re-forward each micro-batch through encoder, backward
            # using cached feature grads.  Encoder parameter grads accumulate;
            # logit_scale / projector grads are already set from Phase 2.
            for _gi in range(0, batch_size, mbs):
                _ge = min(_gi + mbs, batch_size)
                _gx = eeg_data[_gi:_ge]
                _gids = None if subject_ids is None else subject_ids[_gi:_ge]
                _gf = eeg_model(_gx, _gids, lora_pairs=lora_pairs).float()
                _gf.backward(feat_grads[_gi:_ge])

            optimizer.step()
            if encoder_ema is not None:
                encoder_ema.update(eeg_model)
            total_loss += loss.item()

            if not _is_direct_align:
                logits = logit_scale * _gc_eeg_for_acc @ img_features_per_class_acc.T
                predicted = torch.argmax(logits, dim=1)
                correct += (predicted == labels).sum().item()
            total += batch_size
            del feat_grads, _gc_eeg_for_acc
            continue

        # ── Fetch partner EEG and run a combined forward pass ─────────────────
        # Partner trials share the same condition (stimulus image) but are
        # independently drawn, so they have different noise realisations.
        # Processing main + partner in one call avoids a second model.forward().
        do_consistency = (
            use_consistency
            and global_indices is not None
            and not use_brainvit_dual_path
        )
        shared_features = None
        if explicit_group_average:
            main_subject_ids = (
                None if subject_ids is None else subject_ids[main_mask]
            )
            eeg_features = eeg_model(
                eeg_data[main_mask],
                main_subject_ids,
                lora_pairs=lora_pairs,
            ).float()
        elif use_brainvit_dual_path:
            if subject_ids is None:
                raise RuntimeError(
                    "BrainViT private path requires known zero-based subject IDs "
                    "for every training batch"
                )
            if not hasattr(eeg_model, 'forward_shared_private'):
                raise TypeError(
                    "Configured shared/private losses but the encoder has no "
                    "forward_shared_private method"
                )
            eeg_features, shared_features = eeg_model.forward_shared_private(
                eeg_data, subject_ids
            )
            eeg_features = eeg_features.float()
            shared_features = shared_features.float()
        elif do_consistency:
            partner_eeg_list = []
            for gidx in global_indices.tolist():
                partners = partner_map.get(gidx, [])
                # Fallback: use the sample itself (degenerate — should rarely happen)
                pidx = random.choice(partners) if partners else gidx
                # full_dataset[pidx] goes through __getitem__ with all augmentations
                partner_eeg_list.append(full_dataset[pidx][0])   # [C, T]

            partner_eeg = torch.stack(partner_eeg_list).to(device)
            if channel_indices is not None:
                partner_eeg = partner_eeg[:, channel_indices, :]
            if time_window is not None:
                partner_eeg = partner_eeg[..., time_window[0]:time_window[1]]

            # Single forward pass for [main | partner] — saves one full forward
            combined = torch.cat([eeg_data, partner_eeg], dim=0)       # [2N, C, T]
            combined_ids = (None if subject_ids is None
                            else subject_ids.repeat(2))                  # [2N]
            all_feats = eeg_model(combined, combined_ids, lora_pairs=lora_pairs).float()
            eeg_features  = all_feats[:batch_size]   # main embeddings
            partner_feats = all_feats[batch_size:]   # partner embeddings
        else:
            eeg_features = eeg_model(eeg_data, subject_ids, lora_pairs=lora_pairs).float()

        # ── Main CLIP/MSE alignment loss ──────────────────────────────────────
        _has_patch_all = img_patch_features_all is not None
        _has_vae_all   = img_vae_features_all is not None
        if _is_direct_align:
            img_target = img_features
        elif _is_concat and _has_vae_all:
            _idx = img_indices if img_indices is not None else labels.cpu()
            _cls_n = nn.functional.normalize(img_features, dim=-1)
            _vae_n = nn.functional.normalize(
                img_vae_features_all[_idx].to(device).float(), dim=-1)
            img_target = torch.cat([_cls_n, _vae_n], dim=-1)
        elif patch_proj is not None:
            _idx = img_indices if img_indices is not None else labels.cpu()
            _fwd_kwargs_b = {}
            if 'patch' in _fusion_comps and _has_patch_all:
                _fwd_kwargs_b['patch'] = img_patch_features_all[_idx].to(device).float()
            if 'vae' in _fusion_comps and _has_vae_all:
                _fwd_kwargs_b['vae'] = img_vae_features_all[_idx].to(device).float()
            for _sn, _ext_all in img_extra_cls_all.items():
                if _sn in _fusion_comps:
                    _fwd_kwargs_b[_sn] = _ext_all[_idx].to(device).float()
            _cls_in = img_features
            if '_proj_cls_intermediate' in img_extra_cls_all:
                _cls_in = img_extra_cls_all['_proj_cls_intermediate'][_idx].to(device).float()
            img_target = patch_proj(_cls_in, **_fwd_kwargs_b)
        elif img_proj is not None:
            img_target = img_proj(img_features)
        else:
            img_target = img_features

        main_eeg_features = eeg_features
        main_img_target = img_target
        main_labels = labels
        if not explicit_group_average and batch_subject_ids is not None:
            from bha.data.meg_grouped_contrast import subject_class_group_ids
            signal_group_ids = subject_class_group_ids(
                labels, batch_subject_ids.to(device=labels.device)
            )
        if explicit_group_average:
            main_eeg_features = eeg_features
            main_img_target = img_target[main_mask]
            main_labels = labels[main_mask]

        loss, logit_scale = compute_loss(eeg_model, main_eeg_features, main_img_target,
                                         loss_type, loss_alpha,
                                         concat_half_norm=_is_concat,
                                         labels=main_labels,
                                         **(loss_kwargs or {}))

        if eeg_concept_average_weight > 0.0:
            if eeg_concept_average_batcher is None or img_features_all is None:
                raise RuntimeError(
                    'EEG concept averaging requires its batcher and all image features'
                )
            concept_batch = eeg_concept_average_batcher.sample(
                examples_per_concept=eeg_concept_average_examples,
                classes_per_batch=eeg_concept_average_classes,
            )
            concept_eeg = concept_batch.signals.to(device)
            if channel_indices is not None:
                concept_eeg = concept_eeg[:, channel_indices, :]
            if time_window is not None:
                concept_eeg = concept_eeg[..., time_window[0]:time_window[1]]
            concept_labels = concept_batch.labels.to(device)
            concept_subject_ids = concept_batch.subject_ids.to(device)
            flat_image_indices = concept_batch.image_indices.flatten()
            concept_img_features = img_features_all.index_select(
                0, flat_image_indices
            ).to(device).float()

            if _is_direct_align:
                flat_concept_target = concept_img_features
            elif _is_concat and _has_vae_all:
                concept_cls = nn.functional.normalize(
                    concept_img_features, dim=-1
                )
                concept_vae = nn.functional.normalize(
                    img_vae_features_all.index_select(
                        0, flat_image_indices
                    ).to(device).float(),
                    dim=-1,
                )
                flat_concept_target = torch.cat(
                    [concept_cls, concept_vae], dim=-1
                )
            elif patch_proj is not None:
                concept_kwargs = {}
                if 'patch' in _fusion_comps and _has_patch_all:
                    concept_kwargs['patch'] = img_patch_features_all.index_select(
                        0, flat_image_indices
                    ).to(device).float()
                if 'vae' in _fusion_comps and _has_vae_all:
                    concept_kwargs['vae'] = img_vae_features_all.index_select(
                        0, flat_image_indices
                    ).to(device).float()
                for source_name, source_features in img_extra_cls_all.items():
                    if source_name in _fusion_comps:
                        concept_kwargs[source_name] = source_features.index_select(
                            0, flat_image_indices
                        ).to(device).float()
                concept_cls_input = concept_img_features
                if '_proj_cls_intermediate' in img_extra_cls_all:
                    concept_cls_input = img_extra_cls_all[
                        '_proj_cls_intermediate'
                    ].index_select(0, flat_image_indices).to(device).float()
                flat_concept_target = patch_proj(
                    concept_cls_input, **concept_kwargs
                )
            elif img_proj is not None:
                flat_concept_target = img_proj(concept_img_features)
            else:
                flat_concept_target = concept_img_features

            concept_target = flat_concept_target.view(
                eeg_concept_average_classes,
                eeg_concept_average_examples,
                -1,
            ).mean(dim=1)
            concept_features = eeg_model(
                concept_eeg,
                concept_subject_ids,
                lora_pairs=lora_pairs,
            ).float()
            concept_loss, _ = compute_loss(
                eeg_model,
                concept_features,
                concept_target,
                'symmetric_clip',
                loss_alpha,
                concat_half_norm=_is_concat,
                labels=concept_labels,
            )
            loss = loss + eeg_concept_average_weight * concept_loss
            total_eeg_concept_average_loss += concept_loss.item()
            n_eeg_concept_average_batches += 1

        if grouped_signal_average_weight > 0.0:
            if loss_type != 'grouped_clip':
                raise ValueError(
                    'Signal averaging is supported only with grouped_clip batches'
                )
            from bha.data.meg_grouped_contrast import grouped_mean, subject_class_group_ids

            average_mask = torch.ones_like(labels, dtype=torch.bool)
            if grouped_signal_average_examples > 0:
                from bha.data.meg_grouped_contrast import first_k_per_group_mask
                average_mask = first_k_per_group_mask(
                    signal_group_ids, grouped_signal_average_examples
                )
            average_group_ids = signal_group_ids[average_mask]
            average_labels = labels[average_mask]
            average_eeg_data = eeg_data[average_mask]
            average_img_target = img_target[average_mask]
            average_subject_ids = (
                None if subject_ids is None else subject_ids[average_mask]
            )
            averaged_eeg, unique_labels, inverse, counts = grouped_mean(
                average_eeg_data, average_group_ids
            )
            averaged_target, target_labels, _, target_counts = grouped_mean(
                average_img_target, average_group_ids
            )
            if not torch.equal(unique_labels, target_labels) or not torch.equal(
                counts, target_counts
            ):
                raise RuntimeError('Grouped EEG/target partitions disagree')
            averaged_semantic_labels = labels.new_empty(unique_labels.numel())
            if average_subject_ids is None:
                averaged_subject_ids = None
            else:
                averaged_subject_ids = average_subject_ids.new_empty(unique_labels.numel())
            for group_index in range(unique_labels.numel()):
                group_semantic_labels = average_labels[inverse == group_index]
                if not torch.equal(
                    group_semantic_labels,
                    group_semantic_labels[:1].expand_as(group_semantic_labels),
                ):
                    raise RuntimeError(
                        'Signal-average group mixed semantic classes'
                    )
                averaged_semantic_labels[group_index] = group_semantic_labels[0]
                if average_subject_ids is not None:
                    group_subject_ids = average_subject_ids[inverse == group_index]
                    if not torch.equal(
                        group_subject_ids,
                        group_subject_ids[:1].expand_as(group_subject_ids),
                    ):
                        raise ValueError(
                            'Signal averaging cannot mix subjects within a class'
                        )
                    averaged_subject_ids[group_index] = group_subject_ids[0]
            averaged_features = eeg_model(
                averaged_eeg,
                averaged_subject_ids,
                lora_pairs=lora_pairs,
            ).float()
            averaged_loss, _ = compute_loss(
                eeg_model,
                averaged_features,
                averaged_target,
                'grouped_clip',
                loss_alpha,
                concat_half_norm=_is_concat,
                labels=averaged_semantic_labels,
                grouped_clip_weight=1.0,
                grouped_loss_mode=(loss_kwargs or {}).get(
                    'grouped_loss_mode', 'logsumexp'
                ),
            )
            loss = loss + grouped_signal_average_weight * averaged_loss
            total_group_average_loss += averaged_loss.item()
            n_group_average_batches += 1

        if shared_features is not None:
            if brainvit_shared_retrieval_weight > 0.0:
                shared_loss, _ = compute_loss(
                    eeg_model,
                    shared_features,
                    img_target,
                    loss_type,
                    loss_alpha,
                    concat_half_norm=_is_concat,
                    labels=labels,
                    **(loss_kwargs or {}),
                )
                loss = loss + brainvit_shared_retrieval_weight * shared_loss
                total_shared_loss += shared_loss.item()
                n_shared_batches += 1
            if brainvit_shared_private_weight > 0.0:
                shared_private_loss = _cosine_pair_consistency(
                    eeg_features, shared_features
                )
                loss = (
                    loss
                    + brainvit_shared_private_weight * shared_private_loss
                )
                total_shared_private_loss += shared_private_loss.item()
            if brainvit_cross_subject_weight > 0.0:
                if img_indices is None or batch_subject_ids is None:
                    raise RuntimeError(
                        "Cross-subject consistency requires image indices and "
                        "batch subject IDs"
                    )
                cross_subject_loss, pair_count = (
                    _cross_subject_same_image_consistency(
                        shared_features,
                        img_indices,
                        batch_subject_ids,
                    )
                )
                if pair_count > 0:
                    loss = (
                        loss
                        + brainvit_cross_subject_weight * cross_subject_loss
                    )
                    total_cross_subject_loss += cross_subject_loss.item()
                    n_cross_subject_batches += 1
                    total_cross_subject_pairs += pair_count

        # ── Cross-repetition consistency loss (optional) ──────────────────────
        if do_consistency:
            c_loss = _consistency_loss(eeg_features, partner_feats,
                                       temp=consistency_temp)
            loss = loss + consistency_weight * c_loss
            total_c_loss += c_loss.item()
            n_c_batches  += 1

        # ── SNR-aware self-distillation (optional) ────────────────────────────
        # Teacher: EMA encoder on condition's 4-trial mean (high SNR)
        # Student: main encoder on the current noisy trial(s) (low SNR)
        # The teacher forward is detached — gradients only flow through student.
        do_snr_distill = (
            snr_distill_weight > 0.0
            and encoder_ema is not None
            and full_dataset is not None
            and global_indices is not None
            and getattr(full_dataset, '_cond_sums', None) is not None
        )
        if do_snr_distill:
            T = full_dataset.trials_per_condition   # 4 for THINGS-EEG2
            eeg_avg = torch.stack([
                full_dataset._cond_sums[gidx.item() // T].float() / T
                for gidx in global_indices
            ]).to(device)                                    # [N, C_full, T_len]
            if channel_indices is not None:
                eeg_avg = eeg_avg[:, channel_indices, :]
            if time_window is not None:
                eeg_avg = eeg_avg[..., time_window[0]:time_window[1]]

            # Temporarily swap live weights → EMA weights for teacher forward
            _distill_bk = encoder_ema.store_and_apply(eeg_model)
            eeg_model.eval()
            with torch.no_grad():
                teacher_feats = eeg_model(eeg_avg, subject_ids, lora_pairs=lora_pairs).float()
            eeg_model.train()
            EncoderEMA.restore(eeg_model, _distill_bk)

            d_loss = nn.functional.mse_loss(eeg_features, teacher_feats)
            loss = loss + snr_distill_weight * d_loss
            total_d_loss += d_loss.item()
            n_d_batches  += 1

        # ── Encoder-level DINOv2 multi-task alignment (optional) ───────────
        # Projects encoder output through an auxiliary MLP and aligns with
        # precomputed DINOv2 CLS features via cosine similarity.
        # Enriches the encoder's learned representation with structural/
        # textural cues from DINOv2, while the main CLIP loss preserves
        # semantic alignment.  The projector is discarded at inference.
        if (enc_dino_weight > 0 and enc_dino_proj is not None
                and dino_feats_per_class is not None):
            dino_targets = dino_feats_per_class[labels.cpu()].to(device)
            dino_z = nn.functional.normalize(dino_targets, dim=-1)
            eeg_dino_proj = nn.functional.normalize(enc_dino_proj(eeg_features), dim=-1)
            enc_dino_loss = -(eeg_dino_proj * dino_z).sum(dim=-1).mean()
            loss = loss + enc_dino_weight * enc_dino_loss
            total_enc_dino_loss += enc_dino_loss.item()
            n_enc_dino_batches  += 1

        loss.backward()
        optimizer.step()
        if encoder_ema is not None:
            encoder_ema.update(eeg_model)
        total_loss += loss.item()

        if not _is_direct_align:
            accuracy_features = (
                main_eeg_features if explicit_group_average else eeg_features
            )
            accuracy_labels = main_labels if explicit_group_average else labels
            logits = (
                logit_scale
                * accuracy_features
                @ img_features_per_class_acc.T
            )
            predicted = torch.argmax(logits, dim=1)
            correct += (predicted == accuracy_labels).sum().item()
        total += (
            main_eeg_features.shape[0]
            if explicit_group_average else batch_size
        )

    if n_c_batches > 0:
        avg_c = total_c_loss / n_c_batches
        print(f"  [consistency] avg InfoNCE loss this epoch: {avg_c:.4f}", flush=True)
    if n_d_batches > 0:
        avg_d = total_d_loss / n_d_batches
        print(f"  [snr_distill] avg MSE loss  this epoch: {avg_d:.6f}", flush=True)
    if n_enc_dino_batches > 0:
        avg_ed = total_enc_dino_loss / n_enc_dino_batches
        print(f"  [enc_dino]    avg cosine loss this epoch: {avg_ed:.4f}", flush=True)
    if n_shared_batches > 0:
        print(
            "  [shared_path] avg retrieval="
            f"{total_shared_loss / n_shared_batches:.4f}, "
            "private/shared cosine="
            f"{total_shared_private_loss / n_shared_batches:.4f}",
            flush=True,
        )
    if n_cross_subject_batches > 0:
        print(
            "  [cross_subject] avg cosine loss="
            f"{total_cross_subject_loss / n_cross_subject_batches:.4f}, "
            f"pairs={total_cross_subject_pairs}",
            flush=True,
        )
    if n_group_average_batches > 0:
        print(
            "  [group_signal_average] avg symmetric CLIP="
            f"{total_group_average_loss / n_group_average_batches:.4f}",
            flush=True,
        )
    if n_eeg_concept_average_batches > 0:
        print(
            '  [eeg_concept_average] avg symmetric CLIP='
            f'{total_eeg_concept_average_loss / n_eeg_concept_average_batches:.4f}',
            flush=True,
        )

    return total_loss / (batch_idx + 1), correct / total


def extract_features_ordered(sub, eeg_model, dataloader, device,
                             channel_indices=None, lora_pairs=None,
                             dino_feats_per_class=None, time_window=None,
                             patch_proj=None,
                             img_patch_features_per_class=None,
                             img_patch_features_all=None,
                             img_vae_features_per_class=None,
                             img_vae_features_all=None,
                             img_extra_cls_all=None,
                             fusion_type='patch',
                             use_batch_subject_ids=False,
                             disable_subject_token=False):
    """Extract EEG and image CLIP features in dataset order.

    Returns:
        (eeg_feats, img_feats, dino_feats)  — dino_feats is None when
        dino_feats_per_class is not provided.
        img_feats are fusion-enhanced when patch_proj is supplied, otherwise raw.
    """
    from bha.models.encoders.atms import parse_fusion_components
    _fusion_comps = parse_fusion_components(fusion_type)
    _is_concat = 'concat_vae' in _fusion_comps
    if img_extra_cls_all is None:
        img_extra_cls_all = {}

    _uses_subject_montage = bool(
        getattr(eeg_model, "supports_subject_montage", False)
    )
    if _uses_subject_montage:
        eeg_model.set_subject_conditioning_enabled(
            not disable_subject_token
        )
    eeg_model.eval()
    if patch_proj is not None:
        patch_proj.eval()
    _has_patch_all = img_patch_features_all is not None
    _has_vae_all   = img_vae_features_all is not None
    eeg_list, img_list, dino_list = [], [], []
    with torch.no_grad():
        for batch in dataloader:
            batch_subject_ids = batch[-1] if use_batch_subject_ids else None
            if len(batch) >= 7:
                eeg_data, labels, text, text_features, img, img_features, img_indices = batch[:7]
            else:
                eeg_data, labels, text, text_features, img, img_features = batch[:6]
                img_indices = None
            eeg_data = eeg_data.to(device)
            if channel_indices is not None:
                eeg_data = eeg_data[:, channel_indices, :]
            if time_window is not None:
                eeg_data = eeg_data[..., time_window[0]:time_window[1]]
            batch_size = eeg_data.size(0)
            if disable_subject_token and not _uses_subject_montage:
                subject_ids = None
            elif batch_subject_ids is not None:
                subject_ids = batch_subject_ids.to(device=device, dtype=torch.long)
            else:
                subject_id = extract_id_from_string(sub)
                if _uses_subject_montage:
                    subject_id -= 1
                subject_ids = torch.full((batch_size,), subject_id, dtype=torch.long, device=device)
            eeg_feat = eeg_model(eeg_data, subject_ids, lora_pairs=lora_pairs)
            eeg_list.append(eeg_feat.detach().cpu())

            if _is_concat and _has_vae_all:
                _idx = img_indices if img_indices is not None else labels.cpu()
                _cls_n = nn.functional.normalize(img_features.to(device).float(), dim=-1)
                _vae_n = nn.functional.normalize(
                    img_vae_features_all[_idx].to(device).float(), dim=-1)
                img_list.append(torch.cat([_cls_n, _vae_n], dim=-1).detach().cpu())
            elif patch_proj is not None:
                _idx = img_indices if img_indices is not None else labels.cpu()
                _fwd = {}
                if 'patch' in _fusion_comps and _has_patch_all:
                    _fwd['patch'] = img_patch_features_all[_idx].to(device).float()
                if 'vae' in _fusion_comps and _has_vae_all:
                    _fwd['vae'] = img_vae_features_all[_idx].to(device).float()
                for _sn, _ext_all in img_extra_cls_all.items():
                    if _sn in _fusion_comps:
                        _fwd[_sn] = _ext_all[_idx].to(device).float()
                _cls_in = img_features.to(device).float()
                if '_proj_cls_intermediate' in img_extra_cls_all:
                    _cls_in = img_extra_cls_all['_proj_cls_intermediate'][_idx].to(device).float()
                img_enhanced = patch_proj(_cls_in, **_fwd)
                img_list.append(img_enhanced.detach().cpu())
            else:
                img_list.append(img_features.cpu())

            if dino_feats_per_class is not None:
                dino_list.append(dino_feats_per_class[labels.cpu()])
    dino_feats = torch.cat(dino_list, 0) if dino_list else None
    return torch.cat(eeg_list, 0), torch.cat(img_list, 0), dino_feats


@torch.no_grad()
def evaluate_val(sub, eeg_model, dataloader, device, img_features_per_class,
                 k=200, loss_type='mse_clip', loss_alpha=0.99,
                 channel_indices=None, loss_kwargs=None, lora_pairs=None,
                 patch_proj=None,
                 img_patch_features_per_class=None,
                 img_patch_features_all=None,
                 img_vae_features_per_class=None,
                 img_vae_features_all=None,
                 img_extra_cls_per_class=None,
                 img_extra_cls_all=None,
                 fusion_type='patch',
                 time_window=None,
                 img_proj=None,
                 use_batch_subject_ids=False,
                 disable_subject_token=False,
                 signal_average_k=0):
    """Evaluate on validation set.

    Accuracy metric: k-way retrieval — for each EEG sample, the correct image
    class must beat k-1 randomly sampled negatives.  Fully vectorised: no
    per-sample Python loop, so GPU utilisation stays high even with large val sets
    (e.g. 59544 samples in 9-subject LOSO).  Features are accumulated on CPU and
    scored in small GPU chunks to stay within GPU memory budget.

    When patch_proj / img_patch_features_per_class are provided the gallery and
    per-batch image targets are enhanced with the same projection used during
    training, keeping the val-loss and k-way accuracy consistent with the
    training objective and preventing premature early-stopping.
    """
    _uses_subject_montage = bool(
        getattr(eeg_model, "supports_subject_montage", False)
    )
    if _uses_subject_montage:
        eeg_model.set_subject_conditioning_enabled(
            not disable_subject_token
        )
    eeg_model.eval()
    if patch_proj is not None:
        patch_proj.eval()
    if img_proj is not None:
        img_proj.eval()

    from bha.models.encoders.atms import parse_fusion_components
    _fusion_comps = parse_fusion_components(fusion_type)
    _is_concat = 'concat_vae' in _fusion_comps
    if img_extra_cls_per_class is None:
        img_extra_cls_per_class = {}
    if img_extra_cls_all is None:
        img_extra_cls_all = {}

    _is_direct_align = (loss_type == 'direct_align_proj')

    # Build (optionally enhanced) gallery for k-way accuracy scoring.
    # Skipped in direct_align_proj mode (encoder dim ≠ gallery dim).
    _img_pc = img_features_per_class.to(device).float()
    if _is_direct_align:
        img_pool = _img_pc  # placeholder; not used for retrieval
    elif _is_concat and img_vae_features_per_class is not None:
        _cls_n = nn.functional.normalize(_img_pc, dim=-1)
        _vae_n = nn.functional.normalize(
            img_vae_features_per_class.to(device).float(), dim=-1)
        img_pool = torch.cat([_cls_n, _vae_n], dim=-1)
    elif patch_proj is not None:
        _fwd_g = {}
        if 'patch' in _fusion_comps and img_patch_features_per_class is not None:
            _fwd_g['patch'] = img_patch_features_per_class.to(device).float()
        if 'vae' in _fusion_comps and img_vae_features_per_class is not None:
            _fwd_g['vae'] = img_vae_features_per_class.to(device).float()
        for _sn, _feats in img_extra_cls_per_class.items():
            if _sn in _fusion_comps:
                _fwd_g[_sn] = _feats.to(device).float()
        _cls_gallery = _img_pc
        if '_proj_cls_intermediate' in img_extra_cls_per_class:
            _cls_gallery = img_extra_cls_per_class['_proj_cls_intermediate'].to(device).float()
        img_pool = patch_proj(_cls_gallery, **_fwd_g)
    elif img_proj is not None:
        img_pool = img_proj(_img_pc)
    else:
        img_pool = _img_pc
    n_pool   = img_pool.size(0)
    k_neg    = min(k - 1, n_pool - 1)
    subject_id = extract_id_from_string(sub)
    if _uses_subject_montage:
        subject_id -= 1

    total_loss, batch_count = 0, 0
    logit_scale_val = None
    eeg_list, label_list = [], []

    _has_patch_all = img_patch_features_all is not None
    _has_vae_all   = img_vae_features_all is not None

    for batch in dataloader:
        batch_subject_ids = batch[-1] if use_batch_subject_ids else None
        if len(batch) >= 7:
            eeg_data, labels, text, text_features, img, img_features, img_indices = batch[:7]
        else:
            eeg_data, labels, text, text_features, img, img_features = batch[:6]
            img_indices = None
        eeg_data = eeg_data.to(device)
        if channel_indices is not None:
            eeg_data = eeg_data[:, channel_indices, :]
        if time_window is not None:
            eeg_data = eeg_data[..., time_window[0]:time_window[1]]
        img_features = img_features.to(device).float()
        labels       = labels.to(device)
        batch_size   = eeg_data.size(0)

        if disable_subject_token and not _uses_subject_montage:
            subject_ids = None
        elif batch_subject_ids is not None:
            subject_ids = batch_subject_ids.to(device=device, dtype=torch.long)
        else:
            subject_ids = torch.full((batch_size,), subject_id, dtype=torch.long, device=device)
        # direct_align_proj: keep raw 1024-d CLIP features; compute_loss
        # internally projects through enc_ip_proj to build the 8192-d target.
        if _is_direct_align:
            img_target = img_features
        elif _is_concat and _has_vae_all:
            _idx = img_indices if img_indices is not None else labels.cpu()
            _cls_n = nn.functional.normalize(img_features, dim=-1)
            _vae_n = nn.functional.normalize(
                img_vae_features_all[_idx].to(device).float(), dim=-1)
            img_target = torch.cat([_cls_n, _vae_n], dim=-1)
        elif patch_proj is not None:
            _idx = img_indices if img_indices is not None else labels.cpu()
            _fwd_v = {}
            if 'patch' in _fusion_comps and _has_patch_all:
                _fwd_v['patch'] = img_patch_features_all[_idx].to(device).float()
            if 'vae' in _fusion_comps and _has_vae_all:
                _fwd_v['vae'] = img_vae_features_all[_idx].to(device).float()
            for _sn, _ext_all in img_extra_cls_all.items():
                if _sn in _fusion_comps:
                    _fwd_v[_sn] = _ext_all[_idx].to(device).float()
            _cls_in = img_features
            if '_proj_cls_intermediate' in img_extra_cls_all:
                _cls_in = img_extra_cls_all['_proj_cls_intermediate'][_idx].to(device).float()
            img_target = patch_proj(_cls_in, **_fwd_v)
        elif img_proj is not None:
            img_target = img_proj(img_features)
        else:
            img_target = img_features

        # Match THINGS-MEG's concept-average evaluation unit without leaking
        # test data: average the held-out validation observations in signal
        # space and average their distinct-image targets over the same group.
        if signal_average_k > 0:
            from bha.data.meg_grouped_contrast import grouped_mean, subject_class_group_ids

            group_ids = labels
            if subject_ids is not None:
                group_ids = subject_class_group_ids(labels, subject_ids)
            averaged_eeg, unique_groups, inverse, counts = grouped_mean(
                eeg_data, group_ids
            )
            averaged_target, target_groups, _, target_counts = grouped_mean(
                img_target, group_ids
            )
            if not torch.equal(unique_groups, target_groups) or not torch.equal(
                counts, target_counts
            ):
                raise RuntimeError('Validation MEG/target partitions disagree')
            if not torch.all(counts == int(signal_average_k)):
                raise RuntimeError(
                    'Validation signal-average groups were split or malformed: '
                    f'expected K={signal_average_k}, observed counts='
                    f'{sorted(set(int(v) for v in counts.tolist()))}'
                )

            averaged_labels = labels.new_empty(unique_groups.numel())
            averaged_subject_ids = (
                None if subject_ids is None
                else subject_ids.new_empty(unique_groups.numel())
            )
            for group_index in range(unique_groups.numel()):
                member_mask = inverse == group_index
                group_labels = labels[member_mask]
                if not torch.equal(
                    group_labels, group_labels[:1].expand_as(group_labels)
                ):
                    raise RuntimeError('Validation average mixed semantic classes')
                averaged_labels[group_index] = group_labels[0]
                if subject_ids is not None:
                    group_subjects = subject_ids[member_mask]
                    if not torch.equal(
                        group_subjects,
                        group_subjects[:1].expand_as(group_subjects),
                    ):
                        raise RuntimeError('Validation average mixed subjects')
                    averaged_subject_ids[group_index] = group_subjects[0]

            eeg_data = averaged_eeg
            img_target = averaged_target
            labels = averaged_labels
            subject_ids = averaged_subject_ids

        eeg_features = eeg_model(eeg_data, subject_ids, lora_pairs=lora_pairs)

        loss, logit_scale = compute_loss(eeg_model, eeg_features, img_target,
                                         loss_type, loss_alpha,
                                         concat_half_norm=_is_concat,
                                         labels=labels,
                                         **(loss_kwargs or {}))
        total_loss += loss.item()
        batch_count += 1
        logit_scale_val = logit_scale   # model parameter — constant, grab once

        # Accumulate on CPU to avoid holding activations on GPU across batches
        eeg_list.append(eeg_features.cpu())
        label_list.append(labels.cpu())

    # direct_align_proj: encoder dim (8192) ≠ gallery dim (1024), skip retrieval
    if _is_direct_align:
        return total_loss / batch_count, 0.0

    # ── Vectorised k-way accuracy (replaces the per-sample Python loop) ──────
    # Process in chunks to cap intermediate GPU memory.
    # Peak memory per chunk: chunk × n_pool × 4 bytes
    # e.g. chunk=4096, n_pool=1654, fp32 → 27 MB per chunk.
    all_eeg    = torch.cat(eeg_list,   dim=0)   # (val_size, D) on CPU
    all_labels = torch.cat(label_list, dim=0)   # (val_size,)   on CPU
    _CHUNK     = 4096
    correct_count, total_count = 0, 0

    for s in range(0, all_eeg.size(0), _CHUNK):
        chunk_eeg = all_eeg[s : s + _CHUNK].to(device)         # (c, D)
        chunk_lbl = all_labels[s : s + _CHUNK].to(device)      # (c,)
        c = chunk_eeg.size(0)

        # Full-pool logits for this chunk — one GEMM, high GPU utilisation
        chunk_logits = logit_scale_val * (chunk_eeg @ img_pool.T)  # (c, n_pool)

        # Correct-class logit for each query
        correct_l = chunk_logits[torch.arange(c, device=device), chunk_lbl]  # (c,)

        # Vectorised negative sampling — no Python loop
        rand_negs = torch.randint(0, n_pool, (c, k_neg), device=device)     # (c, k-1)
        collision = rand_negs == chunk_lbl.unsqueeze(1)
        rand_negs = torch.where(collision,
                                (chunk_lbl.unsqueeze(1) + 1) % n_pool,
                                rand_negs)
        neg_l = chunk_logits.gather(1, rand_negs)                            # (c, k-1)

        # Query is correct iff its logit exceeds every sampled negative
        correct_count += (correct_l.unsqueeze(1) > neg_l).all(dim=1).sum().item()
        total_count   += c

    return total_loss / batch_count, correct_count / total_count


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2: HyperNetwork episodic training
# ─────────────────────────────────────────────────────────────────────────────

def train_hypernet_epoch(
    eeg_model, data_tensor, labels_tensor,
    per_subj_train_indices, img_features_all,
    optimizer, device,
    subject_id=0, samples_per_block=None,
    support_k=16, query_batch=64,
    channel_indices=None, time_window=None,
    episodes_per_epoch=100,
):
    """Stage 2: Train HyperNetwork for one epoch with episodic sampling.

    Each episode:
      1. Pick a random subject from the training pool
      2. Sample ``support_k`` trials as a support set → HyperNet → LoRA pairs
      3. Sample ``query_batch`` non-overlapping trials as queries
      4. Forward queries through the frozen base encoder + LoRA → embeddings
      5. Symmetric contrastive loss vs CLIP image features

    The base encoder (encoder + enc_eeg + proj_eeg weights) is frozen;
    only the HyperNetwork parameters receive gradients.

    Returns:
        (avg_loss, avg_acc)
    """
    eeg_model.train()
    n_subjects = len(per_subj_train_indices)
    img_all = img_features_all.to(device).float()
    _stride = max(1, img_all.shape[0] // 1654)
    img_pc  = img_all[::_stride]                                # (1654, D) for accuracy

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for _ in range(episodes_per_epoch):
        s = random.randint(0, n_subjects - 1)
        subj_idx = per_subj_train_indices[s]
        n_avail = subj_idx.shape[0]

        _sk = min(support_k, n_avail // 2)
        if _sk == 0 or n_avail < 2:
            continue
        _qb = min(query_batch, n_avail - _sk)
        n_draw = _sk + _qb

        perm = torch.randperm(n_avail)[:n_draw]
        sup_idx = subj_idx[perm[:_sk]]
        qry_idx = subj_idx[perm[_sk:n_draw]]

        sup_eeg = data_tensor[sup_idx]
        if channel_indices is not None:
            sup_eeg = sup_eeg[:, channel_indices, :]
        if time_window is not None:
            sup_eeg = sup_eeg[..., time_window[0]:time_window[1]]
        sup_eeg = sup_eeg.unsqueeze(0).to(device)          # (1, k, C, T)

        qry_eeg = data_tensor[qry_idx]
        if channel_indices is not None:
            qry_eeg = qry_eeg[:, channel_indices, :]
        if time_window is not None:
            qry_eeg = qry_eeg[..., time_window[0]:time_window[1]]
        qry_eeg = qry_eeg.to(device)
        qry_labels = labels_tensor[qry_idx].to(device)
        qry_img_idx = (qry_idx % samples_per_block).to(device)

        _sup_ids = torch.full((1,), subject_id, dtype=torch.long, device=device)
        lora_pairs = eeg_model.hypernet(sup_eeg, _sup_ids)
        B = qry_eeg.shape[0]
        lora_exp = [(A.expand(B, -1, -1), Bm.expand(B, -1, -1))
                    for A, Bm in lora_pairs]

        _qry_ids = torch.full((B,), subject_id, dtype=torch.long, device=device)
        with torch.no_grad():
            x_enc = eeg_model.encoder(qry_eeg, None, _qry_ids)
            eeg_emb = eeg_model.enc_eeg(x_enc)
        eeg_features = eeg_model.proj_eeg(eeg_emb, lora_pairs=lora_exp).float()

        logit_scale = eeg_model.get_logit_scale()
        eeg_n = nn.functional.normalize(eeg_features, dim=-1)
        img_n = nn.functional.normalize(img_all[qry_img_idx], dim=-1)
        loss = eeg_model.loss_func(eeg_n, img_n, logit_scale)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        with torch.no_grad():
            logits = logit_scale * eeg_n @ nn.functional.normalize(img_pc, dim=-1).T
            total_correct += (logits.argmax(dim=1) == qry_labels).sum().item()
            total_samples += B

    return total_loss / max(episodes_per_epoch, 1), \
           total_correct / max(total_samples, 1)


@torch.no_grad()
def evaluate_hypernet_val(
    eeg_model, data_tensor, labels_tensor,
    per_subj_train_indices, per_subj_val_indices,
    img_features_all, device,
    subject_id=0, samples_per_block=None,
    support_k=16, channel_indices=None, time_window=None,
    seed=0,
):
    """Stage 2 validation: evaluate HyperNetwork-adapted encoder.

    For each subject:
      1. Deterministically sample ``support_k`` from its training split
      2. Generate LoRA pairs
      3. Encode all of its validation trials with LoRA
      4. Compute contrastive loss (per-subject batch) and 200-way accuracy
    Average results across subjects.

    Returns:
        (avg_loss, avg_acc)
    """
    eeg_model.eval()
    img_all = img_features_all.to(device).float()
    _stride = max(1, img_all.shape[0] // 1654)
    img_pc  = img_all[::_stride]                                # (1654, D)
    img_pc_n = nn.functional.normalize(img_pc, dim=-1)
    n_pool = img_pc.size(0)
    k_neg = min(199, n_pool - 1)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    n_loss_batches = 0
    _CHUNK = 512

    for s in range(len(per_subj_val_indices)):
        val_idx = per_subj_val_indices[s]
        train_idx = per_subj_train_indices[s]
        if val_idx.shape[0] == 0:
            continue

        rng = torch.Generator()
        rng.manual_seed(seed + s)
        sup_perm = torch.randperm(train_idx.shape[0], generator=rng)[:support_k]
        sup_data_idx = train_idx[sup_perm]

        sup_eeg = data_tensor[sup_data_idx]
        if channel_indices is not None:
            sup_eeg = sup_eeg[:, channel_indices, :]
        if time_window is not None:
            sup_eeg = sup_eeg[..., time_window[0]:time_window[1]]
        sup_eeg = sup_eeg.unsqueeze(0).to(device)

        _sup_ids = torch.full((1,), subject_id, dtype=torch.long, device=device)
        lora_pairs = eeg_model.hypernet(sup_eeg, _sup_ids)

        val_eeg_all = data_tensor[val_idx]
        if channel_indices is not None:
            val_eeg_all = val_eeg_all[:, channel_indices, :]
        if time_window is not None:
            val_eeg_all = val_eeg_all[..., time_window[0]:time_window[1]]
        val_labels_all = labels_tensor[val_idx]
        val_img_idx_all = val_idx % samples_per_block
        B_val = val_eeg_all.shape[0]

        logit_scale = eeg_model.get_logit_scale()

        subj_feats_list = []
        subj_img_idx_list = []
        subj_labels_list = []

        for ci in range(0, B_val, _CHUNK):
            chunk_eeg = val_eeg_all[ci:ci + _CHUNK].to(device)
            Bc = chunk_eeg.shape[0]

            lp_exp = [(A.expand(Bc, -1, -1), Bm.expand(Bc, -1, -1))
                      for A, Bm in lora_pairs]

            _qry_ids = torch.full((Bc,), subject_id, dtype=torch.long, device=device)
            x_enc = eeg_model.encoder(chunk_eeg, None, _qry_ids)
            eeg_emb = eeg_model.enc_eeg(x_enc)
            feats = eeg_model.proj_eeg(eeg_emb, lora_pairs=lp_exp).float()
            subj_feats_list.append(feats.cpu())
            subj_img_idx_list.append(val_img_idx_all[ci:ci + _CHUNK])
            subj_labels_list.append(val_labels_all[ci:ci + _CHUNK])

        subj_feats = torch.cat(subj_feats_list, dim=0).to(device)
        subj_img_idx = torch.cat(subj_img_idx_list, dim=0).to(device)
        subj_labels = torch.cat(subj_labels_list, dim=0).to(device)

        feats_n = nn.functional.normalize(subj_feats, dim=-1)
        img_n = nn.functional.normalize(img_all[subj_img_idx], dim=-1)
        subj_loss = eeg_model.loss_func(feats_n, img_n, logit_scale)
        total_loss += subj_loss.item()
        n_loss_batches += 1

        full_logits = logit_scale * feats_n @ img_pc_n.T
        correct_l = full_logits[torch.arange(subj_feats.size(0), device=device),
                                subj_labels]
        rand_negs = torch.randint(0, n_pool, (subj_feats.size(0), k_neg),
                                  device=device)
        collision = rand_negs == subj_labels.unsqueeze(1)
        rand_negs = torch.where(collision,
                                (subj_labels.unsqueeze(1) + 1) % n_pool,
                                rand_negs)
        neg_l = full_logits.gather(1, rand_negs)
        total_correct += (correct_l.unsqueeze(1) > neg_l).all(dim=1).sum().item()
        total_samples += subj_feats.size(0)

    return total_loss / max(n_loss_batches, 1), \
           total_correct / max(total_samples, 1)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description='BHA: ATMS + Prior Training')

    # Data & output paths
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./outputs/benchmark')
    parser.add_argument('--model_save_dir', type=str, default='./models/benchmark')
    parser.add_argument('--features_dir', type=str, default='./variables')
    parser.add_argument('--img_directory_training', type=str, default=None,
                        help='Path to training images directory (class subfolders).')
    parser.add_argument('--img_directory_test', type=str, default=None,
                        help='Path to test images directory (class subfolders).')
    parser.add_argument('--features_path', type=str, default=None,
                        help='Path to pre-extracted OpenCLIP features directory.')
    parser.add_argument('--subject', type=str, default='sub-08')
    parser.add_argument('--train_subjects', type=str, default=None,
                        help='Comma-separated list of subjects to use for LOSO training '
                             '(e.g. "sub-01,sub-02,...,sub-09"). When set, --subject is the '
                             'held-out test subject used only for checkpoint/output naming. '
                             'Omit to train on --subject alone (standard within-subject mode).')
    parser.add_argument('--inner_val_subject', type=str, default='',
                        help='Optional nested-LOSO validation subject removed from '
                             '--train_subjects. Validation then uses this entirely unseen '
                             'subject with subject token disabled.')
    parser.add_argument('--use_batch_subject_ids', action='store_true',
                        help='Tag every EEG sample with its true zero-based subject id. '
                             'Required for valid multi-subject ATMS training.')
    parser.add_argument('--disable_subject_token', action='store_true',
                        help='Do not append an ATMS subject token. Use this for strict '
                             'LOSO where the held-out subject has no trained embedding.')
    parser.add_argument('--train_subject_token_keep_prob', type=float, default=1.0,
                        help='Batch-level probability of retaining true subject tokens '
                             'during training; validation is controlled separately.')
    parser.add_argument('--eval_disable_subject_token', action='store_true',
                        help='Disable the subject token only for validation/model selection.')

    # Training schedule
    parser.add_argument('--total_epochs', type=int, default=200)
    parser.add_argument('--encoder_only_ratio', type=float, default=0.25)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--clip_chunk_size', type=int, default=0,
                        help='Row chunk size for memory-efficient ChunkedClipLoss. '
                             '0 = auto (use chunked when batch_size >= 8192, '
                             'chunk_size = batch_size // 4). '
                             'Set explicitly (e.g. 4096) to force chunked regardless '
                             'of batch_size. Set -1 to always use the standard full '
                             'N×N ClipLoss.')
    parser.add_argument('--micro_batch_size', type=int, default=0,
                        help='GradCache micro-batch size for large-batch contrastive '
                             'training. When set (>0) and batch_size > micro_batch_size, '
                             'the encoder is forwarded in micro-batches to save VRAM '
                             'while the contrastive loss still sees the full batch of '
                             'negatives. Requires 2x encoder forward passes per step. '
                             '0 = disabled (default). Try 512 or 1024 for bs>=8192.')
    parser.add_argument('--lr_encoder', type=float, default=3e-4)
    parser.add_argument('--lr_prior', type=float, default=1e-3)
    parser.add_argument('--prior_epochs_per_step', type=int, default=1)
    parser.add_argument('--prior_batch_size', type=int, default=1024)
    parser.add_argument('--prior_dropout', type=float, default=0.1)
    parser.add_argument('--gpu', type=str, default='cuda:0')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save_interval', type=int, default=10)
    parser.add_argument('--val_ratio', type=float, default=0.1)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--num_workers', type=int, default=4,
                        help='DataLoader worker processes for parallel __getitem__ (default 4). '
                             'Set to 0 to disable multiprocessing (useful for debugging). '
                             'On Linux the workers use fork-based shared memory so the large '
                             'EEG tensor is NOT duplicated across workers.')
    parser.add_argument('--encoder_finetuning', action='store_true')

    # ── Encoder architecture ──
    parser.add_argument('--model_arch', type=str, default='atms',
                        choices=['atms', 'atms_legacy', 'atms_subject_all', 'atms_v2', 'atms_v2_subject_all', 'brainvit', 'brainvit_patch2d', 'dha', 'time_separate_decoding', 'shallownet', 'deepnet', 'eegnet', 'tsconv',
                                 'projlayer', 'convnext', 'convlstm', 'tcn', 'seanet'],
                        help='EEG encoder architecture')
    parser.add_argument('--brainvit_k', type=int, default=16,
                        help='Number of learned cross-attention queries in BrainViT.')
    parser.add_argument('--brainvit_readout', type=str,
                        default='sensor_atms_canonical',
                        choices=['flatten', 'spatiotemporal_conv', 'siglip_probe',
                                 'sensor_attention_pool', 'sensor_probe',
                                 'sensor_resampler', 'sensor_atmsv2_conv',
                                 'sensor_mlp_mixer',
                                 'sensor_mlp_mixer_resampler',
                                 'sensor_deepset_multistat',
                                 'sensor_rbf_anchor',
                                 'sensor_fourier_basis',
                                 'sensor_graph_rbf',
                                 'sensor_graph_fourier',
                                 'sensor_hybrid_anchor_stats',
                                 'sensor_physical_anchor_query',
                                 'sensor_topomap_conv',
                                 'sensor_atms_canonical',
                                 'sensor_atms_temporal_only',
                                 'sensor_atms_spatial_only',
                                 'sensor_atms_anchor_residual',
                                 'sensor_atms_topomap_residual'],
                        help='BrainViT K-latent readout: historical flatten projection '
                             'residual spatiotemporal Conv2d + flatten projection, or '
                             'a direct sensor-token pooling diagnostic.')
    parser.add_argument(
        '--brainvit_electrode_position_encoding',
        type=str,
        default='learned_id_plus_montage_rope_2d',
        choices=[
            'learned_id',
            'montage_rope_2d',
            'learned_id_plus_montage_rope_2d',
        ],
        help=(
            'Channel position mechanism: learned absolute electrode-ID table '
            'or subject-indexed NEMAR THINGS-EEG2 montage (x,y) 2-D RoPE '
            'in Q/K.'
        ),
    )
    parser.add_argument(
        '--brainvit_temporal_position_encoding',
        type=str,
        default='dct_init',
        choices=[
            'learned_linear',
            'sincos_init',
            'dct_init',
            'fixed_sincos',
            'fixed_dct',
        ],
        help=(
            'Full-wave absolute-time basis used by BrainViT Linear(T,D). '
            'The default is a learnable DCT-II initialisation; learned_linear '
            'reproduces the historical random initialisation.'
        ),
    )
    parser.add_argument('--brainvit_transformer_layers', type=int, default=1,
                        help='Number of channel-Transformer encoder layers in BrainViT.')
    parser.add_argument('--brainvit_model_dim', type=int, default=250,
                        help='BrainViT channel-token hidden width (default 250).')
    parser.add_argument('--brainvit_ff_dim', type=int, default=0,
                        help='BrainViT Transformer FFN width. 0 selects max(256, model_dim).')
    parser.add_argument('--brainvit_transformer_heads', type=int, default=4,
                        help='BrainViT channel self-attention head count.')
    parser.add_argument('--brainvit_private_rank', type=int, default=0,
                        help='Per-subject low-rank residual rank after each Transformer layer and output; 0 disables.')
    parser.add_argument('--brainvit_private_scale', type=float, default=1.0,
                        help='Scale numerator for subject-private low-rank residuals.')
    parser.add_argument('--brainvit_shared_retrieval_weight', type=float, default=0.0,
                        help='Additional retrieval loss weight on the strict no-subject shared path.')
    parser.add_argument('--brainvit_shared_private_weight', type=float, default=0.0,
                        help='Cosine consistency weight between private and shared embeddings of the same EEG.')
    parser.add_argument('--brainvit_cross_subject_weight', type=float, default=0.0,
                        help='Same-image, different-subject cosine consistency weight on shared embeddings.')
    parser.add_argument('--brainvit_train_visual_probability', type=float,
                        default=0.5,
                        help='Probability that a 63-channel BrainViT training '
                             'batch is reduced to the canonical 17-channel '
                             'posterior subset. Use 0 for all-63 training.')
    parser.add_argument('--brainvit_patch_size_t', type=int, default=5,
                        help='Temporal width of each BrainViTPatch2D (1,T) patch.')
    parser.add_argument('--brainvit_patch_signal_gain', type=float, default=4.0,
                        help='Learnable initial gain on the bias-free patch signal branch.')
    parser.add_argument('--brainvit_temporal_summary_queries', type=int, default=4,
                        help='Per-electrode learned temporal summaries before global K-query readout.')
    parser.add_argument(
        '--brainvit_patch_position_encoding', type=str,
        default='absolute_ids_plus_rope3d',
        choices=['absolute_ids', 'absolute_ids_plus_rope3d'],
        help='Use only learned absolute electrode/time-patch IDs, or add 3-D RoPE.',
    )
    parser.add_argument(
        '--brainvit_patch_axial_order', type=str,
        default='temporal_then_spatial',
        choices=[
            'temporal_then_spatial',
            'spatial_then_temporal',
            'parallel_gated',
        ],
        help=(
            'Composition of channel/spatial and time-token attention. '
            'parallel_gated computes both from the same input and applies '
            'a learned token-wise feature gate before query readout.'
        ),
    )
    parser.add_argument('--brainvit_spatial_rope_source', type=str,
                        default='captrak', choices=['captrak', 'grid'],
                        help='Spatial x/y coordinates used by BrainViTPatch2D '
                             '3-D (x,y,t) RoPE.')
    parser.add_argument('--brainvit_patch_dropout', type=float, default=0.25,
                        help='Token/attention dropout for BrainViTPatch2D.')
    parser.add_argument(
        '--brainvit_patch_precision', type=str, default='bf16',
        choices=['bf16', 'fp32'],
        help='Internal patch-Transformer precision for BrainViTPatch2D.',
    )
    parser.add_argument('--bottleneck_dim', type=int, default=1024,
                        help='EEG encoder compression dimension. Default 1024.')
    parser.add_argument('--info_bottleneck', action='store_true',
                        help='Enable information-bottleneck encoder mode. '
                             'The encoder head becomes Linear(input,dim)→Linear(dim,1024)→LayerNorm(1024). '
                             'The residual MLP is omitted; the encoder always outputs 1024-dim. '
                             'Use with --bottleneck_dim to vary the compression level.')

    # ── DHA: 2-D channel-time patch transformer ──
    parser.add_argument('--dha_patch_size', type=int, nargs='+', default=[1, 10],
                        metavar='PATCH',
                        help='DHA C×T patch size. Supply two values for a '
                             'rectangular patch (default: 1 10); one value '
                             'retains legacy square-patch behavior.')
    parser.add_argument('--dha_patch_embedding', type=str, default='conv2d',
                        choices=['conv2d', 'channel_linear', 'mantis',
                                 'mantis_wide', 'mantis_lite'],
                        help='DHA token generator: direct 2-D Conv patchify or '
                             'one full-waveform token per channel, or explicit '
                             'wide/lite Mantis-style '
                             'signal/difference/statistics branches. The legacy '
                             '"mantis" value aliases mantis_wide.')
    parser.add_argument('--dha_mantis_kernel_size', type=int, default=41,
                        help='Odd temporal convolution kernel for the DHA '
                             'Mantis-style token generator.')
    parser.add_argument('--dha_mantis_scalar_dim', type=int, default=32,
                        help='Per-statistic multi-scale scalar embedding width '
                             'for the DHA Mantis-style token generator.')
    parser.add_argument('--dha_mantis_branch_dim', type=int, default=256,
                        help='Full-resolution convolutional branch width for '
                             'mantis_lite (default: 256, matching Mantis). '
                             'Ignored by mantis_wide, whose branch width equals '
                             '--dha_embed_dim.')
    parser.add_argument('--dha_embed_dim', type=int, default=1280,
                        help='DHA patch-token and CLS dimension before the '
                             '1024-D visual projection (must be divisible by 4).')
    parser.add_argument('--dha_depth', type=int, default=4,
                        help='Number of DHA relative-position transformer blocks.')
    parser.add_argument('--dha_num_heads', type=int, default=8,
                        help='Number of DHA attention heads.')
    parser.add_argument('--dha_mlp_ratio', type=float, default=4.0,
                        help='DHA transformer MLP expansion ratio.')
    parser.add_argument('--dha_dropout', type=float, default=0.2,
                        help='DHA token/MLP/projection dropout.')
    parser.add_argument('--dha_attention_dropout', type=float, default=0.1,
                        help='DHA attention-probability dropout.')
    parser.add_argument('--dha_local_mixer', action='store_true',
                        help='Apply multi-scale depthwise 2-D mixing on the patch '
                             'grid before prepending CLS.')
    parser.add_argument('--dha_local_mixer_ratio', type=float, default=0.25,
                        help='Pointwise bottleneck ratio in the DHA local mixer '
                             '(default: 0.25).')
    parser.add_argument('--dha_gated_pool', action='store_true',
                        help='Read out CLS plus a gated mean-pooled patch residual.')
    parser.add_argument(
        '--dha_concat_pool',
        action='store_true',
        default=os.environ.get('DHA_CONCAT_POOL', 'false').lower()
        in {'1', 'true', 'yes', 'on'},
        help='Concatenate CLS with patch-mean or post-convolution features '
             'before the retrieval projection.',
    )
    parser.add_argument(
        '--dha_post_bha_conv',
        action='store_true',
        default=os.environ.get('DHA_POST_BHA_CONV', 'false').lower()
        in {'1', 'true', 'yes', 'on'},
        help='Apply a BHA-style multiscale temporal and local/global spatial '
             'convolutional readout after the DHA Transformer.',
    )
    parser.add_argument(
        '--dha_post_spatial_only',
        action='store_true',
        default=os.environ.get('DHA_POST_SPATIAL_ONLY', 'false').lower()
        in {'1', 'true', 'yes', 'on'},
        help='Apply a pointwise projection followed by local/global spatial-only '
             'convolutions after the DHA Transformer; no temporal convolution.',
    )

    # ── TimeSeparateDecoding: independent time-point visual heads ──
    parser.add_argument('--tsd_spatial_dim', type=int, default=32,
                        help='Width of the shared per-time spatial encoder.')
    parser.add_argument('--tsd_spatial_kernel_size', type=int, default=5,
                        help='Odd channel-axis convolution kernel size.')
    parser.add_argument('--tsd_dropout', type=float, default=0.2,
                        help='Spatial feature dropout.')
    parser.add_argument('--tsd_time_chunk_size', type=int, default=25,
                        help='Number of independent time points processed per chunk.')

    # ── Brain encoder fusion ──
    parser.add_argument('--brain_encoders', type=str, default='',
                        help='Comma-separated arch:checkpoint_path pairs for multi-encoder '
                             'fusion (e.g. "atms_v2:path1.pth,tsconv:path2.pth"). '
                             'When set, all listed encoders are loaded frozen and their '
                             'outputs are fused through a trainable projection module. '
                             'Only the fusion parameters are optimised.')
    parser.add_argument('--brain_fusion_arch', type=str, default='sum',
                        choices=['sum', 'gated', 'attention', 'concat_mlp', 'bilinear'],
                        help='Brain encoder fusion strategy (default: sum).')
    parser.add_argument('--brain_fusion_proj_depth', type=int, default=1,
                        help='Per-encoder projector depth in brain fusion (1 or 2).')
    parser.add_argument('--brain_fusion_refine_depth', type=int, default=1,
                        help='Post-fusion residual MLP depth in brain fusion.')
    parser.add_argument('--brain_fusion_save_tag', type=str, default='brain_fusion',
                        help='Directory tag for brain fusion checkpoints '
                             '(replaces model_arch in save path).')
    parser.add_argument('--brain_fusion_unfreeze', action='store_true',
                        help='Unfreeze all pre-trained brain encoders and '
                             'fine-tune them end-to-end with the fusion projector.')

    # ── FiLM subject adaptation (atms / atms_v2 only) ──
    parser.add_argument('--use_film', action='store_true',
                        help='Wrap the ATMS / ATMS_v2 encoder with FiLM subject-adaptation gates. '
                             'Two gates are inserted: (1) after the iTransformer output '
                             '[B, C, d_model], per-channel scale+shift; (2) after Proj_eeg '
                             '[B, 1024], feature-wise scale+shift.  Both are conditioned on '
                             'per-channel (mean, std) of the raw EEG — no content leakage. '
                             'Init: γ=1, β=0 → identity at epoch 0.  Adds ~330K params. '
                             'Ignored for non-ATMS architectures.')
    parser.add_argument('--film_hidden', type=int, default=128,
                        help='Hidden width of the FiLM generator MLP (default 128). '
                             'Only used when --use_film is set.  Increase to 256 for '
                             'richer subject representations; decrease to 64 to reduce '
                             'overfitting on small LOSO training sets.')

    # ── HyperNetwork subject adaptation (atms / atms_v2 only) ──
    parser.add_argument('--use_hypernetwork', action='store_true',
                        help='Enable HyperNetwork-based subject adaptation. '
                             'A HyperNetwork generates per-subject LoRA (A, B) '
                             'matrices for Proj_eeg projection layers. '
                             'Mutually exclusive with --use_film. '
                             'Ignored for non-ATMS architectures.')
    parser.add_argument('--hypernet_rank', type=int, default=4,
                        help='LoRA rank r (default 4; try 4–8). '
                             'Only used when --use_hypernetwork is set.')
    parser.add_argument('--hypernet_hidden', type=int, default=256,
                        help='HyperNetwork hidden dim (default 256). '
                             'Only used when --use_hypernetwork is set.')
    parser.add_argument('--hypernet_scale', type=float, default=1.0,
                        help='LoRA scaling factor α (default 1.0 = α/r with α=r). '
                             'Only used when --use_hypernetwork is set.')
    parser.add_argument('--hypernet_support_k', type=int, default=16,
                        help='Number of support trials for HyperNetwork (default 16).')
    parser.add_argument('--hypernet_epochs', type=int, default=200,
                        help='Max epochs for Stage 2 HyperNetwork training (default 200).')
    parser.add_argument('--hypernet_lr', type=float, default=1e-3,
                        help='Learning rate for Stage 2 HyperNetwork training (default 1e-3).')
    parser.add_argument('--hypernet_patience', type=int, default=0,
                        help='Early-stop patience for Stage 2.  0 = reuse --patience.')
    parser.add_argument('--hypernet_query_batch', type=int, default=0,
                        help='Query batch size per subject in Stage 2 (0 = reuse --batch_size).')
    parser.add_argument('--hypernet_raw_data_path', type=str, default='',
                        help='Path to raw (non-whitened) EEG data for HyperNetwork '
                             'support-set statistics. If empty, DATA_PATH is used.')
    parser.add_argument('--force_hypernet', action='store_true',
                        help='Force re-run Stage 2 even if hypernet/best.pth exists.')

    # ── Prior type / architecture selection ──
    parser.add_argument('--prior_type', type=str, default='diffusion',
                        choices=['diffusion', 'bridge', 'cascade_bridge'],
                        help='Prior type. Only "diffusion" (DDPM) can be trained in this release; '
                             '"bridge" and "cascade_bridge" are accepted so that encoder-only runs '
                             '(--encoder_only_ratio 1.0) keep the arguments of the original runs, '
                             'and stop with an explanation if a prior would be built.')
    parser.add_argument('--prior_arch', type=str, default='mlp_small',
                        choices=['mlp_small', 'mlp_wide', 'concat', 'dit', 'crossattn', 'hybrid'],
                        help='Prior network architecture')
    parser.add_argument('--use_ema', action='store_true',
                        help='Enable EMA for prior (improves sampling quality)')
    parser.add_argument('--ema_decay', type=float, default=0.999,
                        help='EMA decay factor')
    parser.add_argument('--encoder_ema', action='store_true',
                        help='Enable EMA for encoder weights. EMA shadow is updated every '
                             'optimizer.step; validation and best-checkpoint selection use '
                             'EMA weights, not the live weights. Smooths training curves '
                             'and typically improves peak val_acc by 0.5–1%%.')
    parser.add_argument('--encoder_ema_decay', type=float, default=0.999,
                        help='EMA decay for encoder (default 0.999 ≈ half-life of ~700 steps). '
                             'Increase to 0.9995 for longer runs (≥200 encoder epochs).')
    parser.add_argument('--snr_distill_weight', type=float, default=0.0,
                        help='Weight for SNR-aware self-distillation loss (default 0.0 = off). '
                             'Requires --encoder_ema and --mix_avg_repetitions. '
                             'Each batch: MSE(student_embed[noisy_trial], '
                             'teacher_embed[4-trial_mean].detach()) is added to the main loss. '
                             'Teacher uses the EMA encoder on the condition\'s full 4-trial mean '
                             '(high SNR), student is the live encoder on the augmented input. '
                             'Recommended range: 0.1–0.5.')

    # Bridge-specific hyperparameters
    parser.add_argument('--bridge_interval', type=int, default=1000,
                        help='Number of bridge timesteps (bridge only)')
    parser.add_argument('--bridge_beta_max', type=float, default=20.0,
                        help='Maximum beta for bridge schedule (bridge only, default 20.0)')
    parser.add_argument('--bridge_ot_ode', action='store_true',
                        help='Use deterministic OT path instead of stochastic bridge')
    parser.add_argument('--x1_noise_std', type=float, default=0.0,
                        help='Gaussian noise std added to bridge source x1 to decouple '
                             'it from condition c (0=off, try 0.1-0.5, bridge only)')
    parser.add_argument('--bidirectional', action='store_true',
                        help='Train bridge in both directions (EEG↔Image) with shared network')
    parser.add_argument('--cycle_weight', type=float, default=0.0,
                        help='Weight for cycle consistency loss (0=off, try 0.1, bridge only)')
    parser.add_argument('--cycle_steps', type=int, default=10,
                        help='Number of bridge steps for cycle consistency sampling (default 10)')
    parser.add_argument('--backward_weight', type=float, default=0.1,
                        help='Weight for backward (Image→EEG) loss when bidirectional=True '
                             '(default 0.1 — keeps backward as a soft regularizer, '
                             'not an equal co-objective that would compete with forward)')
    parser.add_argument('--bridge_distill_steps', type=int, default=0,
                        help='Self-distillation: number of EXTRA supervised timesteps sampled '
                             'per (x0, x1) pair in each training step. distill_steps+1 total '
                             'timesteps are batched into a single forward pass, supervising all '
                             'intermediate bridge levels against ground-truth x0. '
                             '0 = disabled (default). Try 1–3; memory scales by K+1.')
    parser.add_argument('--bridge_time_weight_gamma', type=float, default=0.0,
                        help='Time-decayed loss weight exponent. Per-sample weight: '
                             'w(t) = (t/T)^gamma, normalized to mean=1. Assigns more weight '
                             'to high-t (EEG source) timesteps per UNSB insight, preventing '
                             'over-translation. 0.0 = uniform weights (default). '
                             'Try 0.5–2.0; gamma=1 is linear ramp.')
    parser.add_argument('--bridge_contrast_weight', type=float, default=0.0,
                        help='Weight for embedding-level InfoNCE contrastive loss on bridge '
                             'output. Symmetric InfoNCE between denormalized pred_x0 (image '
                             'CLIP space) and the paired EEG embedding, enforcing semantic '
                             'alignment beyond MSE regression. '
                             '0.0 = disabled (default). Try 0.01–0.1.')
    parser.add_argument('--bridge_contrast_temp', type=float, default=0.07,
                        help='Temperature for bridge output InfoNCE loss '
                             '(default 0.07, matching CLIP training temperature). '
                             'Only used when bridge_contrast_weight > 0.')
    parser.add_argument('--ip_token_weight', type=float, default=0.0,
                        help='Weight for IP-Adapter token feature matching loss (Feature 4). '
                             'Projects bridge pred_x0 through the frozen IP-Adapter image_proj '
                             'and minimizes MSE with real IP tokens — aligns the bridge output '
                             'with IP-Adapter internal representation without UNet forward pass. '
                             '0.0 = disabled (default). Try 0.1–0.5. '
                             'Requires --ip_adapter_path.')
    parser.add_argument('--ip_adapter_path', type=str, default='',
                        help='Path to ip-adapter_sdxl_vit-h.safetensors. '
                             'Required when --ip_token_weight > 0. '
                             'The image_proj weights (image_proj.proj.*, image_proj.norm.*) '
                             'are extracted and frozen during bridge training.')
    parser.add_argument('--prior_align_image_proj', action='store_true',
                        help='Train bridge prior in IP-Adapter token space instead of the '
                             'projected OpenCLIP global image-feature space. Image features are projected through the '
                             'frozen image_proj and flattened to (num_tokens × cross_attn_dim) '
                             'before bridge training. At inference the bridge output is '
                             'reshaped back to (num_tokens, cross_attn_dim) and fed directly '
                             'to SDXL, bypassing the built-in image_proj. '
                             'Requires --ip_adapter_path. '
                             'For SDXL ViT-H: embed_dim changes from 1024 to 8192 (4×2048).')

    # Feature 6: encoder-level multi-task DINOv2 alignment
    parser.add_argument('--enc_dino_weight', type=float, default=0.0,
                        help='Weight for encoder-level DINOv2 cosine alignment. '
                             'Projects encoder output through an auxiliary MLP and aligns '
                             'with precomputed DINOv2 CLS features via cosine similarity. '
                             'Forces the encoder to extract richer features from EEG that '
                             'capture structural/textural cues (DINOv2) alongside CLIP '
                             'semantics. The projector is discarded at inference. '
                             '0.0 = disabled (default). Try 0.05–0.3. '
                             'Requires --dino_features_path.')

    # ── Direct alignment to frozen vision features (ALIGN_TYPE mode) ──
    parser.add_argument('--align_features_train', type=str, default='',
                        help='Path to frozen vision model CLS features for training '
                             'images (.pt file with key "cls_features"). When set, '
                             'these REPLACE the CLIP ViT-H-14 CLS features as the '
                             'alignment target. The encoder output dim (bottleneck_dim) '
                             'must match the feature dimension. No fusion projector is '
                             'used — the encoder aligns directly to frozen features.')
    parser.add_argument('--align_features_test', type=str, default='',
                        help='Path to frozen vision model CLS features for test '
                             'images (.pt file with key "cls_features"). Must match '
                             'the same model/layer as --align_features_train.')

    # Patch token config
    parser.add_argument('--patch_enhance', action='store_true',
                        help='Load ViT patch tokens from dataset (set by shell based on FUSION_TYPE).')
    parser.add_argument('--patch_pool_mode', type=str, default='mean',
                        choices=['mean', 'multi_stat', 'full_seq'],
                        help='Patch token pooling mode.')
    parser.add_argument('--patch_token_dim', type=int, default=1280,
                        help='Dimension of patch tokens (default 1280 for ViT-H/14).')
    parser.add_argument('--fusion_hidden', '--patch_enhance_hidden',
                        type=int, default=1024, dest='fusion_hidden',
                        help='Hidden width of the fusion projector MLP.')
    parser.add_argument('--fine_tuned_proj_path', type=str, default='',
                        help='Path to a pre-trained fusion projector state_dict. '
                             'When set, projector is frozen during training.')

    # VAE latent config
    parser.add_argument('--vae_enhance', action='store_true',
                        help='Load VAE latent features from dataset (set by shell based on FUSION_TYPE).')
    parser.add_argument('--vae_features_path', type=str, default='',
                        help='Directory or file path for pre-extracted VAE latents.')
    parser.add_argument('--vae_dim', type=int, default=16384,
                        help='Flattened VAE latent dimension.')

    # Fusion type — comma-separated components for free combination
    parser.add_argument('--fusion_type', type=str, default='pure_cls',
                        help='Comma-separated fusion components. '
                             'Components: pure_cls, proj_cls, patch, vae, '
                             'evaclip, internvl, unilip, concat_vae. '
                             'Examples: "vae", "vae,evaclip", "patch,internvl,unilip".')
    parser.add_argument('--fusion_arch', type=str, default='sum',
                        choices=['sum', 'gated', 'attention', 'concat_mlp', 'bilinear'],
                        help='Fusion architecture: '
                             'sum (equal-weight L2+sum), '
                             'gated (learned sigmoid per-dim gates), '
                             'attention (multi-head self-attention across sources), '
                             'concat_mlp (concatenation + deep MLP), '
                             'bilinear (pairwise Hadamard products).')
    parser.add_argument('--proj_depth', type=int, default=1,
                        help='Per-source projector depth. '
                             '1=Linear (default), 2=Linear+GELU+Linear.')
    parser.add_argument('--refine_depth', type=int, default=1,
                        help='Post-fusion residual MLP stack depth. '
                             '1=single block (default), 2+=deeper refinement.')

    # ── Brain post-train: decouple vision fusion head and brain encoder ──
    parser.add_argument('--brain_post_train', action='store_true',
                        help='After joint training of encoder + vision fusion head, '
                             'freeze the trained fusion head and continue training '
                             'only the brain encoder.  This avoids bias from '
                             'simultaneously training both components.')
    parser.add_argument('--brain_post_train_epochs', type=int, default=200,
                        help='Number of extra epochs for brain-encoder-only '
                             'post-training (default 200).  Only used when '
                             '--brain_post_train is set.')
    parser.add_argument('--brain_post_train_lr', type=float, default=0.0,
                        help='Learning rate for brain post-training phase.  '
                             '0 = reuse --lr_encoder (default).')
    parser.add_argument('--brain_post_train_patience', type=int, default=0,
                        help='Early-stopping patience for brain post-training.  '
                             '0 = reuse --patience (default).')

    # ── Fusion projector pre-training (Strategy A) ─────────────────────────
    parser.add_argument('--fusion_pretrain', action='store_true',
                        help='Pre-train the vision fusion projector BEFORE '
                             'encoder training using source-dropout self-contrastive '
                             'loss.  The pre-trained projector is then frozen and the '
                             'EEG encoder trains against fixed fused targets.')
    parser.add_argument('--fusion_pretrain_epochs', type=int, default=150,
                        help='Epochs for fusion projector pre-training (default 150).')
    parser.add_argument('--fusion_pretrain_lr', type=float, default=1e-3,
                        help='Learning rate for fusion pre-training (default 1e-3).')
    parser.add_argument('--fusion_pretrain_drop', type=float, default=0.4,
                        help='Per-source dropout probability during fusion '
                             'pre-training (default 0.4).')
    parser.add_argument('--fusion_pretrain_batch', type=int, default=0,
                        help='Batch size for fusion pre-training.  '
                             '0 = reuse --batch_size (default).')

    # Shallow Alignment: intermediate ViT-H-14 layer features for proj_cls
    parser.add_argument('--cls_dim', type=int, default=1024,
                        help='Dimension of CLS features fed to the fusion '
                             'projector cls_proj. Default 1024 (final CLIP CLS). '
                             'Set to 1280 when using intermediate ViT-H-14 layers '
                             '(Shallow Alignment).')
    parser.add_argument('--proj_cls_features_train', type=str, default='',
                        help='Path to intermediate ViT-H-14 features for training '
                             'images (Shallow Alignment). When set, these replace '
                             'the default CLIP CLS as cls_tokens in the fusion '
                             'projector.')
    parser.add_argument('--proj_cls_features_test', type=str, default='',
                        help='Path to intermediate ViT-H-14 features for test images.')

    # Extra vision model CLS features (comma-separated components)
    parser.add_argument('--evaclip_enhance', action='store_true')
    parser.add_argument('--evaclip_features_train', type=str, default='')
    parser.add_argument('--evaclip_features_test', type=str, default='')
    parser.add_argument('--evaclip_dim', type=int, default=1024)
    parser.add_argument('--internvl_enhance', action='store_true')
    parser.add_argument('--internvl_features_train', type=str, default='')
    parser.add_argument('--internvl_features_test', type=str, default='')
    parser.add_argument('--internvl_dim', type=int, default=1024)
    parser.add_argument('--unilip_enhance', action='store_true')
    parser.add_argument('--unilip_features_train', type=str, default='')
    parser.add_argument('--unilip_features_test', type=str, default='')
    parser.add_argument('--unilip_dim', type=int, default=1024)
    parser.add_argument('--dinov3_enhance', action='store_true')
    parser.add_argument('--dinov3_features_train', type=str, default='')
    parser.add_argument('--dinov3_features_test', type=str, default='')
    parser.add_argument('--dinov3_dim', type=int, default=768)
    # REPA-style vision model features (auto-extracted from pretrained weights)
    # + THINGS-EEG parquet embeddings (auto-converted from parquet on first use)
    _repa_defaults = {'dinov1b': 768, 'dinov2b': 768, 'dinov2l': 1024,
                      'dinov2g': 1536, 'clip_hf': 1024, 'ijepa': 1280,
                      'mae': 1024, 'mocov3b': 768, 'clipl': 768, 'mocov3l': 1024,
                      'rn50': 1024, 'synclr': 768, 'clipb32': 512,
                      'dfn': 768, 'pecore': 1280, 'siglip2': 1536,
                      'evaclip_e': 1024, 'internvit6b': 3200}
    for _rn, _rd in _repa_defaults.items():
        parser.add_argument(f'--{_rn}_enhance', action='store_true')
        parser.add_argument(f'--{_rn}_features_train', type=str, default='')
        parser.add_argument(f'--{_rn}_features_test', type=str, default='')
        parser.add_argument(f'--{_rn}_dim', type=int, default=_rd)

    # Feature 5: cross-domain representation alignment (REPA-style, embedding space)
    parser.add_argument('--dino_weight', type=float, default=0.0,
                        help='Feature 5a: weight for output-level DINOv2 cosine alignment. '
                             'Projects bridge pred_x0 via a 2-layer MLP and aligns with '
                             'precomputed DINOv2 CLS features via cosine similarity. '
                             'DINOv2 CLS captures richer local structure than CLIP CLS. '
                             '0.0 = disabled (default). Try 0.05–0.2. '
                             'Requires --dino_features_path and transformer prior_arch.')
    parser.add_argument('--dino_mid_weight', type=float, default=0.0,
                        help='Feature 5b: weight for mid-layer DINOv2 cosine alignment. '
                             'Aligns the penultimate transformer block hidden state '
                             '(mean-pooled over tokens) with DINOv2 CLS features. '
                             '0.0 = disabled (default). Try 0.02–0.1. '
                             'Requires --dino_features_path and transformer prior_arch '
                             '(dit, crossattn, hybrid).')
    parser.add_argument('--dino_features_path', type=str, default='',
                        help='Path to precomputed DINOv2 CLS features for training images. '
                             'Expected shape: (N_classes, dino_dim) as a .npy or .pt file. '
                             'For THINGS-EEG2: (1654, dino_dim). '
                             'Required when --dino_weight > 0 or --dino_mid_weight > 0. '
                             'Precompute with DINOv2 ViT-L/14 (dim=1024) or ViT-B/14 (dim=768).')
    parser.add_argument('--dino_dim', type=int, default=1024,
                        help='DINOv2 CLS feature dimension (default 1024 for ViT-L/14). '
                             'Use 768 for ViT-B/14, 1536 for ViT-G/14.')
    parser.add_argument('--dino_mid_depth', type=float, default=0.75,
                        help='Feature 5b: fractional depth for mid-layer hidden state capture. '
                             '0.75 = last 1/4 boundary (default, block[-2] for n_blocks=8). '
                             '0.5 = midpoint. Values in [0.0, 1.0].')

    # Loss configuration
    parser.add_argument('--loss_type', type=str, default='mse_clip',
                        choices=['mse_clip', 'symmetric_clip', 'grouped_clip',
                                 'custom', 'direct_align_proj'],
                        help='"mse_clip": alpha*MSE + (1-alpha)*CLIP (default); '
                             '"symmetric_clip": pure symmetric CLIP loss (UBP-style); '
                             '"grouped_clip": blend paired CLIP with class-level '
                             'multi-positive CLIP using K-by-R grouped batches; '
                             '"direct_align_proj": encoder→8192-d IP token space, '
                             'MSE+SymCLIP against flatten(frozen_ip_proj(CLIP)); '
                             '"custom": composable weighted sum (use --loss_*_weight flags)')
    parser.add_argument('--loss_alpha', type=float, default=0.90,
                        help='Weight for MSE term in mse_clip loss (default: 0.90)')
    parser.add_argument('--grouped_examples_per_class', type=int, default=4,
                        help='K examples drawn from each class in grouped_clip batches.')
    parser.add_argument('--grouped_classes_per_batch', type=int, default=64,
                        help='R distinct classes in each grouped_clip batch.')
    parser.add_argument('--grouped_clip_weight', type=float, default=1.0,
                        help='Blend weight for multi-positive class loss versus '
                             'paired symmetric CLIP in grouped_clip mode.')
    parser.add_argument('--grouped_loss_mode', type=str, default='logsumexp',
                        choices=['logsumexp', 'mean_logprob', 'prototype'],
                        help='Class-positive reduction used by grouped_clip.')
    parser.add_argument(
        '--grouped_signal_average_weight', type=float,
        default=float(os.environ.get('GROUPED_SIGNAL_AVERAGE_WEIGHT', '0.0')),
        help='Auxiliary symmetric-CLIP weight on encoder outputs of the K '
             'within-class MEG signals averaged before encoding.',
    )
    parser.add_argument(
        '--grouped_signal_average_examples', type=int,
        default=int(os.environ.get('GROUPED_SIGNAL_AVERAGE_EXAMPLES', '0')),
        help=(
            'Exact number of same-subject, same-concept MEG observations in '
            'the averaged auxiliary input. 0 uses every sampler row.'
        ),
    )
    parser.add_argument(
        '--grouped_rounds_per_epoch', type=int,
        default=int(os.environ.get('GROUPED_ROUNDS_PER_EPOCH', '0')),
        help=(
            'Override sampler rounds per epoch. Use 3 in a K-average grid to '
            'match the natural K=4 schedule for 12 images per concept.'
        ),
    )
    # Custom composable loss weights (only active when --loss_type custom)
    parser.add_argument('--loss_clip_weight', type=float, default=0.10,
                        help='[custom] Weight for symmetric CLIP loss (default: 0.10)')
    parser.add_argument('--loss_mse_weight', type=float, default=0.90,
                        help='[custom] Weight for raw MSE loss (default: 0.90)')
    parser.add_argument('--loss_norm_mse_weight', type=float, default=0.0,
                        help='[custom] Weight for L2-normalized MSE (directional alignment, default: 0)')
    parser.add_argument('--loss_cosine_weight', type=float, default=0.0,
                        help='[custom] Weight for cosine loss 1-cos_sim(eeg, img) (default: 0)')
    parser.add_argument('--loss_mmd_weight', type=float, default=0.0,
                        help='[custom] Weight for MMD distribution-matching loss (default: 0)')
    parser.add_argument('--loss_mmd_sigma', type=float, default=1.0,
                        help='[custom] RBF kernel bandwidth σ for MMD loss (default: 1.0)')
    parser.add_argument('--loss_rsa_weight', type=float, default=0.0,
                        help='[custom] Weight for RSA (Representational Similarity Analysis) '
                             'loss.  Minimises 1 − Pearson(RDM_eeg, RDM_img) where RDMs are '
                             'pairwise cosine-similarity matrices — forces the EEG embedding '
                             'geometry to mirror the image embedding geometry. '
                             '0.0 = disabled (default). Try 0.1–0.5.')
    parser.add_argument('--rsa_sample_size', type=int, default=0,
                        help='[custom] Subsample size for RSA loss to control O(N²) cost. '
                             '0 = use full batch (default). Recommended: 64–128 for large '
                             'batches.  Ignored when --loss_rsa_weight is 0.')
    parser.add_argument('--enc_ip_token_weight', type=float, default=0.0,
                        help='[custom] Weight for encoder-level IP-Adapter token alignment loss. '
                             'Projects both EEG and image features through the frozen IP-Adapter '
                             'image_proj and minimizes MSE in token space — directly optimizes '
                             'for the representation consumed by IP-Adapter. '
                             '0.0 = disabled (default). Try 0.1–0.5. '
                             'Requires --ip_adapter_path.')
    parser.add_argument('--enc_ip_clip_weight', type=float, default=0.0,
                        help='[custom] Weight for encoder-level symmetric CLIP loss in '
                             'IP-Adapter token space. Projects both EEG and image features '
                             'through the frozen IP-Adapter image_proj to 8192-d tokens, '
                             'flattens them, L2-normalises each row, then minimises the '
                             'symmetric InfoNCE (CLIP) loss — encourages angular alignment '
                             'in the token space that IP-Adapter actually consumes. '
                             '0.0 = disabled (default). Try 0.1–0.5. '
                             'Requires --ip_adapter_path. '
                             'Can be combined with --enc_ip_token_weight.')
    parser.add_argument('--use_softplus_temp', action='store_true',
                        help='Constrain logit_scale via Softplus to ensure positivity (UBP-style)')
    parser.add_argument('--fwd_weight', type=float, default=0.5,
                        help='Weight for EEG→Image direction in the contrastive loss. '
                             '0.5 = symmetric (default). '
                             '0.6–0.7 = bias towards EEG→Image retrieval.')

    # Cross-repetition consistency loss
    parser.add_argument('--consistency_weight', type=float, default=0.0,
                        help='Weight for the cross-repetition InfoNCE consistency loss. '
                             '0 disables it (default). Recommended range: 0.05–0.3')
    parser.add_argument('--consistency_temp', type=float, default=0.07,
                        help='Softmax temperature for the consistency InfoNCE loss (default: 0.07)')

    # Modality selection
    parser.add_argument('--modality', type=str, default='eeg',
                        choices=['eeg', 'meg'],
                        help='Brain signal modality: eeg (63ch, 250Hz THINGS-EEG2) '
                             'or meg (271ch, 200Hz THINGS-MEG)')

    # Channel selection
    parser.add_argument('--use_visual_channels', action='store_true',
                        help='Use only 17 posterior visual channels (P/PO/O) instead of all 63')
    parser.add_argument('--eeg_time_window', type=int, nargs=2, default=[0, 250],
                        metavar=('T_START', 'T_END'),
                        help='EEG time window [start, end) in samples (default: 0 250 = full 1 s). '
                             'Parametrizes what portion of the 250-sample recording (0–1000 ms) '
                             'is fed to the encoder.  e.g. --eeg_time_window 0 125 uses the '
                             'first 50%% (0–500 ms).  Adjusts encoder input size automatically '
                             'for all architectures.')

    # Data augmentation
    parser.add_argument('--mix_avg_repetitions', action='store_true',
                        help='Augment training data by averaging 2-4 repetitions of the same '
                             'condition on-the-fly, enhancing SNR and diversity')
    parser.add_argument('--fixed_avg_repetitions', action='store_true',
                        help='Average all four training repetitions once and collapse each '
                             'image to one EEG sample (16540 samples per EEG subject). '
                             'Mutually exclusive with mix_avg_repetitions and xsub_trial_pool.')
    parser.add_argument(
        '--avg_repetitions_k', type=int, default=0, choices=(0, 1, 2, 3, 4),
        help=(
            'Exact same-image EEG repetition count per training item while '
            'retaining the original four-items-per-image epoch size. '
            '0 keeps the legacy averaging behavior.'
        ),
    )
    parser.add_argument(
        '--validation_avg_repetitions_k', type=int, default=0,
        choices=(0, 1, 2, 3, 4),
        help=(
            'Exact repetition count used only on train-derived validation '
            'indices; use 4 to compare train-K candidates fairly.'
        ),
    )
    parser.add_argument(
        '--validation_signal_average_k', type=int, default=0,
        help=(
            'THINGS-MEG only: average exactly K same-subject, same-concept '
            'validation observations before encoding. The held-out condition '
            'count per concept must equal K.'
        ),
    )
    parser.add_argument(
        '--validation_holdout_concepts', action='store_true',
        help=(
            'Reserve val_ratio of complete concepts for validation, retaining '
            'all image conditions in every training concept. Used for '
            'leakage-free cross-image concept-average searches.'
        ),
    )
    parser.add_argument(
        '--eeg_concept_average_examples', type=int,
        default=int(os.environ.get('EEG_CONCEPT_AVERAGE_EXAMPLES', '0')),
        help='Exact raw EEG observations averaged per same-subject concept.',
    )
    parser.add_argument(
        '--eeg_concept_average_classes', type=int,
        default=int(os.environ.get('EEG_CONCEPT_AVERAGE_CLASSES', '64')),
        help='Distinct EEG concepts in each concept-average auxiliary batch.',
    )
    parser.add_argument(
        '--eeg_concept_average_weight', type=float,
        default=float(os.environ.get('EEG_CONCEPT_AVERAGE_WEIGHT', '0.0')),
        help='Auxiliary symmetric-CLIP weight on same-concept EEG averages.',
    )
    parser.add_argument('--mix_diverse_k', action='store_true',
                        help='When set, randomly sample k∈{2..T} (biased toward larger k) '
                             'for mix_avg_repetitions instead of always using all T trials. '
                             'Without this flag (default) k=T is forced every sample, '
                             'matching Brain-HIVE avg_trials=True: deterministic full-trial '
                             'average for maximum SNR. Only meaningful with --mix_avg_repetitions.')
    parser.add_argument('--mix_weight_dirichlet', action='store_true',
                        help='Use Dirichlet-sampled random weights instead of uniform average')
    parser.add_argument('--mix_include_single', action='store_true',
                        help='Include k=1 (original single trial) in the mix range')
    parser.add_argument('--mix_quality_weight', action='store_true',
                        help='Weight trials by cosine similarity to condition mean '
                             '(quality-aware averaging, bad trials get low weight)')
    parser.add_argument('--mix_robust_median', action='store_true',
                        help='Use pointwise median instead of mean for k>=3 '
                             '(robust to outlier trials)')
    parser.add_argument('--mix_coherence_avg', action='store_true',
                        help='Frequency-domain coherent averaging: ITC-weighted spectral mask '
                             'suppresses incoherent (noisy) frequencies while preserving '
                             'phase-locked ERP components. Applies to the uniform-average branch '
                             'of MixAvgReps; compatible with --mix_avg_repetitions.')

    # Cross-subject trial pooling (scheme B)
    parser.add_argument('--xsub_trial_pool', type=int, default=0,
                        help='Cross-subject trial pooling (scheme B). '
                             'Requires the dataset to be loaded with N>1 subjects '
                             '(set via --train_subjects in LOSO mode, or pass all '
                             'subjects via --train_subjects for within-subject xsub). '
                             'Enables per-subject per-channel z-score normalization of '
                             'all loaded training data, then for each sample draws k '
                             'trials uniformly at random from the cross-subject pool '
                             '(k ∈ [min(4,pool), xsub_trial_pool]) and returns their '
                             'mean as the EEG input. SNR gain ≈ √k vs √4 within-subject. '
                             '0 = disabled (default). '
                             'Typical value: 36 for 9-subject LOSO (9×4 trials) or '
                             '40 for all 10 subjects.')
    # Cross-condition SNR boost (soft blending)
    parser.add_argument('--xcond_boost_topn', type=int, default=0,
                        help='Cross-condition SNR boost: for each training condition, '
                             'find the top-N most visually similar conditions within the '
                             'same class (by image CLS cosine similarity), then softly '
                             'blend their trial averages into the current sample. '
                             'Target CLS is UNCHANGED (original image). '
                             '0 = disabled (default). Recommended: 2–4.')
    parser.add_argument('--xcond_blend_alpha', type=float, default=0.3,
                        help='Blend weight for cross-condition neighbor EEG. '
                             'x = (1-α)×self_avg + α×neighbor_avg. '
                             'Higher α = more denoising but more signal blurring. '
                             'Default: 0.3. Range: 0.1–0.5.')

    parser.add_argument('--augment_noise_std', type=float, default=0.0,
                        help='Gaussian noise std added to EEG (0=off, try 0.1-0.5)')
    parser.add_argument('--augment_channel_drop', type=float, default=0.0,
                        help='Probability of dropping each EEG channel (0=off, try 0.1-0.2)')
    parser.add_argument('--augment_time_shift', type=int, default=0,
                        help='Max random circular time shift in samples (0=off, try 5-15)')
    parser.add_argument('--augment_scale_range', type=float, default=0.0,
                        help='Random amplitude scaling range, e.g. 0.2 => scale in [0.8,1.2]')

    # Cascade bridge (Phase 3) hyperparameters
    parser.add_argument('--cascade_bridge_epochs', type=int, default=500,
                        help='Max training epochs for cascade bridge Phase 3 (default 500; '
                             'early stopping applies)')
    parser.add_argument('--cascade_prior_steps', type=int, default=50,
                        help='Diffusion denoising steps used when pre-computing training '
                             'data for cascade bridge (fewer steps = faster, default 50)')
    parser.add_argument('--cascade_bridge_guidance_scale', type=float, default=1.0,
                        help='CFG weight for bridge stage at inference (1.0 = no CFG, '
                             'stored on cascade pipe for evaluate.py)')
    parser.add_argument('--guidance_scale', type=float, default=1.5,
                        help='Diffusion prior CFG weight used when generating cascade '
                             'training data (should match eval guidance_scale)')

    # Resume from an interrupted run
    parser.add_argument('--resume_timestamp', type=str, default=None,
                        help='Resume from a previous run identified by its timestamp '
                             '(e.g. "04-14_14-40"). Skips Phase 1+2 if their checkpoints '
                             'already exist and jumps directly to the next incomplete phase.')

    # Pretrained encoder — skip Phase 1 entirely
    parser.add_argument('--pretrained_encoder_path', type=str, default=None,
                        help='Path to a pretrained EEG encoder checkpoint (best.pth from a '
                             'previous run).  When set, Phase 1 (encoder training) is skipped: '
                             'the checkpoint is loaded into the model, the encoder is frozen, '
                             'and training starts directly at Phase 2 (prior).  '
                             'encoder_only_ratio is ignored.  The checkpoint is copied to the '
                             'current run\'s encoder_save_dir so all downstream logic works '
                             'transparently.  Incompatible with --resume_timestamp.')
    parser.add_argument('--initial_encoder_path', type=str, default='',
                        help='Strict architecture-matched encoder state used only as '
                             'Phase-1 initialization. Normal encoder optimization and '
                             'early stopping still run.')

    dataset_switch.add_dataset_argument(parser)
    parser.add_argument('--nsd_train_subjects', type=str, default='',
                        help='--dataset nsd: comma-separated training subjects (default: all eight).')
    parser.add_argument('--nsd_absorb_val', type=str, default='',
                        help='--dataset nsd: subjects (or "all") whose validation images are '
                             'added to training (MindEye2 protocol, final fine-tuning).')
    parser.add_argument('--nsd_smoke_image_stride', type=int, default=0,
                        help='--dataset nsd, smoke tests: keep every k-th image.')
    parser.add_argument('--init_patch_proj', type=str, default='',
                        help='Initial weights of the trainable fused-target projector '
                             '(MindEye2 protocol: patch_proj.pth of the pretrained run).')
    parser.add_argument('--fixed_epochs', type=int, default=0,
                        help='Train exactly this many epochs and keep the last weights '
                             '(no validation selection); 0 = early stopping.')
    args = parser.parse_args()
    dataset_switch.apply_dataset(args.dataset, args.data_path)
    nsd_mode.absorb_validation(args.nsd_absorb_val)
    if not 0.0 <= args.train_subject_token_keep_prob <= 1.0:
        raise ValueError("--train_subject_token_keep_prob must lie in [0,1]")
    if args.brainvit_model_dim <= 0:
        raise ValueError("--brainvit_model_dim must be positive")
    if args.brainvit_ff_dim < 0:
        raise ValueError("--brainvit_ff_dim must be non-negative")
    if args.brainvit_private_rank < 0:
        raise ValueError("--brainvit_private_rank must be non-negative")
    if args.brainvit_patch_size_t <= 0:
        raise ValueError("--brainvit_patch_size_t must be positive")
    if args.brainvit_patch_signal_gain <= 0:
        raise ValueError("--brainvit_patch_signal_gain must be positive")
    if args.brainvit_temporal_summary_queries <= 0:
        raise ValueError("--brainvit_temporal_summary_queries must be positive")
    if not 0.0 <= args.brainvit_patch_dropout < 1.0:
        raise ValueError("--brainvit_patch_dropout must lie in [0,1)")
    for _name in (
        'brainvit_shared_retrieval_weight',
        'brainvit_shared_private_weight',
        'brainvit_cross_subject_weight',
    ):
        if getattr(args, _name) < 0:
            raise ValueError(f"--{_name} must be non-negative")
    if (
        (
            args.model_arch == 'brainvit_patch2d'
            or (
                args.model_arch == 'brainvit'
                and args.brainvit_electrode_position_encoding != 'learned_id'
            )
        )
        and not args.use_batch_subject_ids
    ):
        # Montage metadata is not learned subject conditioning.  Keep the
        # zero-based per-sample IDs available even when strict LOSO disables
        # the learned subject token/adapters.
        args.use_batch_subject_ids = True
        print(
            '[BrainViT montage] enabling --use_batch_subject_ids so every '
            'sample selects its corresponding NEMAR montage row'
        )
    _brainvit_dual_path = any(
        getattr(args, _name) > 0
        for _name in (
            'brainvit_shared_retrieval_weight',
            'brainvit_shared_private_weight',
            'brainvit_cross_subject_weight',
        )
    )
    if _brainvit_dual_path:
        if args.model_arch != 'brainvit' or args.brainvit_private_rank <= 0:
            raise ValueError(
                "BrainViT shared/private losses require --model_arch brainvit "
                "and --brainvit_private_rank > 0"
            )
        if not args.use_batch_subject_ids:
            raise ValueError(
                "BrainViT shared/private LOSO training requires "
                "--use_batch_subject_ids"
            )
        if args.micro_batch_size > 0:
            raise ValueError(
                "BrainViT shared/private dual-path training currently requires "
                "--micro_batch_size 0"
            )

    _is_meg = (args.modality == 'meg')

    # ── direct_align_proj auto-configuration ──────────────────────────────
    if args.loss_type == 'direct_align_proj':
        if not args.ip_adapter_path:
            raise ValueError(
                "--loss_type direct_align_proj requires --ip_adapter_path "
                "(frozen IP-Adapter image_proj is needed to build the 8192-d target).")
        if args.bottleneck_dim != 8192:
            print(f"[direct_align_proj] Overriding --bottleneck_dim "
                  f"{args.bottleneck_dim} → 8192 (must match IP token space 4×2048)")
            args.bottleneck_dim = 8192
        args.encoder_only_ratio = 1.0
        print("[direct_align_proj] encoder_only_ratio forced to 1.0 "
              "(no prior — encoder directly outputs IP tokens)")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.gpu if torch.cuda.is_available() else 'cpu')
    sub = args.subject  # test/eval subject; also used for save-path naming

    # ── LOSO vs within-subject ────────────────────────────────────────────────
    if args.train_subjects:
        train_subjects_list = [s.strip() for s in args.train_subjects.split(',') if s.strip()]
        loso_mode = True
    elif nsd_mode.is_nsd():
        # --dataset nsd: one model trained jointly on all eight NSD subjects
        # (MindEye2 setting); --subject only names the run directory.
        # --nsd_train_subjects restricts the optimisation subjects
        # (MindEye2 protocol: pretrain on seven, fine-tune on one).
        _me2_subj = args.nsd_train_subjects.strip()
        train_subjects_list = ([x.strip() for x in _me2_subj.split(',') if x.strip()]
                               if _me2_subj else nsd_mode.subject_names())
        print(f"[NSD] Stage-0 training subjects: {train_subjects_list}", flush=True)
        loso_mode = False
    else:
        train_subjects_list = [sub]
        loso_mode = False
    inner_val_subject = str(args.inner_val_subject).strip()
    if inner_val_subject:
        if not loso_mode:
            raise ValueError("--inner_val_subject requires --train_subjects")
        if inner_val_subject == sub:
            raise ValueError(
                "Inner validation subject must differ from the outer held-out subject"
            )
        if inner_val_subject not in train_subjects_list:
            raise ValueError(
                f"Inner validation subject {inner_val_subject} is not present in "
                f"--train_subjects={train_subjects_list}"
            )
        train_subjects_list = [
            subject for subject in train_subjects_list
            if subject != inner_val_subject
        ]
        print(
            "[Nested LOSO] outer test="
            f"{sub}, inner validation={inner_val_subject}, "
            f"optimization subjects={train_subjects_list}"
        )

    if args.pretrained_encoder_path and args.resume_timestamp:
        raise ValueError("--pretrained_encoder_path and --resume_timestamp are mutually exclusive.")
    if args.initial_encoder_path and (
        args.pretrained_encoder_path or args.resume_timestamp
    ):
        raise ValueError(
            "--initial_encoder_path cannot be combined with "
            "--pretrained_encoder_path or --resume_timestamp"
        )

    if args.resume_timestamp:
        current_time = args.resume_timestamp
        print(f"[RESUME] Using timestamp from previous run: {current_time}")
    else:
        current_time = datetime.datetime.now().strftime("%m-%d_%H-%M-%S")

    encoder_only_epochs = int(args.total_epochs * args.encoder_only_ratio)
    if args.pretrained_encoder_path:
        # Phase 1 is entirely skipped when a pretrained encoder is provided.
        encoder_only_epochs = 0
        print(f"[PRETRAINED ENCODER] Phase 1 skipped — will load encoder from: "
              f"{args.pretrained_encoder_path}")

    # ── Data ──────────────────────────────────────────────────────────────
    # Build extra_cls_features config for dataset
    _extra_cls_cfg = {}
    _extra_cls_keys = {
        'evaclip': 'embeddings', 'internvl': 'cls_features',
        'unilip': 'cls_features', 'dinov3': 'cls_features',
    }
    _all_extra_models = list(_extra_cls_keys.keys()) + [
        'dinov1b', 'dinov2b', 'dinov2l', 'dinov2g', 'clip_hf',
        'ijepa', 'mae', 'mocov3b', 'clipl', 'mocov3l',
        'rn50', 'synclr', 'clipb32',
        'dfn', 'pecore', 'siglip2',
        'evaclip_e', 'internvit6b',
    ]
    for _sn in _all_extra_models:
        if getattr(args, f'{_sn}_enhance', False):
            _extra_cls_cfg[_sn] = {
                'train_path': getattr(args, f'{_sn}_features_train', ''),
                'test_path': getattr(args, f'{_sn}_features_test', ''),
                'cls_key': _extra_cls_keys.get(_sn, 'cls_features'),
            }
            if _sn in ('unilip', 'dinov3'):
                _extra_cls_cfg[_sn]['cls_index'] = 0

    _DatasetClass = MEGDataset if _is_meg else EEGDataset
    if nsd_mode.is_nsd():
        _DatasetClass = nsd_mode.NSDDataset
    _img_path_kwargs = {}
    if args.img_directory_training:
        _img_path_kwargs['img_directory_training'] = args.img_directory_training
    if args.img_directory_test:
        _img_path_kwargs['img_directory_test'] = args.img_directory_test
    if args.features_path:
        _img_path_kwargs['features_path'] = args.features_path
    if args.fixed_avg_repetitions and _is_meg:
        raise ValueError("--fixed_avg_repetitions is only defined for THINGS-EEG")
    if args.fixed_avg_repetitions and args.mix_avg_repetitions:
        raise ValueError(
            "--fixed_avg_repetitions and --mix_avg_repetitions are mutually exclusive")
    if args.avg_repetitions_k and _is_meg:
        raise ValueError('--avg_repetitions_k is defined only for THINGS-EEG2')
    if args.avg_repetitions_k and (
        args.fixed_avg_repetitions or args.mix_avg_repetitions
    ):
        raise ValueError(
            '--avg_repetitions_k is mutually exclusive with legacy fixed/mix averaging'
        )
    if args.fixed_avg_repetitions and args.xsub_trial_pool > 0:
        raise ValueError(
            "--fixed_avg_repetitions and --xsub_trial_pool are mutually exclusive")

    _fixed_avg_kwargs = ({
        'fixed_avg_repetitions': args.fixed_avg_repetitions,
        'avg_repetitions_k': args.avg_repetitions_k,
    }
                         if not _is_meg else {})
    if (
        not _is_meg
        and args.model_arch in {'brainvit', 'brainvit_patch2d'}
        and (
            args.model_arch == 'brainvit_patch2d'
            or args.brainvit_electrode_position_encoding != 'learned_id'
        )
    ):
        from bha.data.eeg_montage import assert_things_eeg2_dataset_files

        assert_things_eeg2_dataset_files(
            args.data_path,
            train_subjects_list,
            splits=('training',),
        )
        _position_label = (
            f'3d_rope_{args.brainvit_spatial_rope_source}'
            if args.model_arch == 'brainvit_patch2d'
            else args.brainvit_electrode_position_encoding
        )
        print(
            f'[{_position_label}] PRELOAD PASS: '
            'every requested training file '
            'matches the subject-indexed 63-channel montage contract'
        )
    full_train_dataset = _DatasetClass(args.data_path, subjects=train_subjects_list, train=True,
                                        mix_avg_repetitions=args.mix_avg_repetitions,
                                        mix_diverse_k=args.mix_diverse_k,
                                        mix_weight_dirichlet=args.mix_weight_dirichlet,
                                        mix_include_single=args.mix_include_single,
                                        mix_quality_weight=args.mix_quality_weight,
                                        mix_robust_median=args.mix_robust_median,
                                        mix_coherence_avg=args.mix_coherence_avg,
                                        augment_noise_std=args.augment_noise_std,
                                        augment_channel_drop=args.augment_channel_drop,
                                        augment_time_shift=args.augment_time_shift,
                                        augment_scale_range=args.augment_scale_range,
                                        xsub_trial_pool=args.xsub_trial_pool,
                                        return_subject_id=args.use_batch_subject_ids,
                                        use_patch_enhance=args.patch_enhance,
                                        patch_pool_mode=args.patch_pool_mode,
                                        use_vae_enhance=args.vae_enhance,
                                        vae_features_path=args.vae_features_path,
                                        extra_cls_features=_extra_cls_cfg or None,
                                        **_fixed_avg_kwargs,
                                        **_img_path_kwargs)
    if (
        args.model_arch in {'brainvit', 'brainvit_patch2d'}
        and (
            args.model_arch == 'brainvit_patch2d'
            or args.brainvit_electrode_position_encoding != 'learned_id'
        )
    ):
        if _is_meg:
            if args.model_arch == 'brainvit_patch2d':
                raise ValueError(
                    'brainvit_patch2d montage metadata is currently audited '
                    'only for THINGS-EEG2; use model_arch=brainvit for THINGS-MEG'
                )
            from bha.data.meg_montage import assert_things_meg_channel_order
            assert_things_meg_channel_order(
                full_train_dataset.ch_names,
                context='BrainViT THINGS-MEG training dataset',
            )
        else:
            from bha.data.eeg_montage import assert_things_eeg2_channel_order
            assert_things_eeg2_channel_order(
                full_train_dataset.ch_names,
                context='BrainViT training dataset',
            )
        _position_label = (
            f'3d_rope_{args.brainvit_spatial_rope_source}'
            if args.model_arch == 'brainvit_patch2d'
            else args.brainvit_electrode_position_encoding
        )
        print(
            f'[{_position_label}] PASS: canonical '
            + ('271-channel MEG sensor order verified before model construction'
               if _is_meg else
               '63-channel order and posterior IDs 46:63 verified before model construction')
        )
    img_features_all = full_train_dataset.img_features

    # Modality-aware layout constants (used by feature reshaping, val split, etc.)
    if hasattr(full_train_dataset, 'conditions_per_class'):
        _N_COND_PER_CLASS = int(full_train_dataset.conditions_per_class)
        _TRIALS_PER_COND = int(full_train_dataset.trials_per_condition)
    elif _is_meg:
        _N_COND_PER_CLASS = 12   # unique images per class
        _TRIALS_PER_COND  = 1    # each image shown once
    else:
        _N_COND_PER_CLASS = 10   # unique images per class (EEG)
        _TRIALS_PER_COND  = 4    # 4 repetitions per image
    _N_CLASSES = int(getattr(full_train_dataset, 'n_cls', 1654))
    _SAMPLES_PER_CLASS = _N_COND_PER_CLASS * _TRIALS_PER_COND
    _N_COND_TOTAL = _N_CLASSES * _N_COND_PER_CLASS  # 16540 (EEG) or 19848 (MEG)
    _SPB = _N_CLASSES * _SAMPLES_PER_CLASS  # samples per subject block
    img_features_per_class = img_features_all[::_N_COND_PER_CLASS].clone()

    # ── ALIGN_TYPE: swap CLIP features with frozen vision model features ──
    _align_train_path = getattr(args, 'align_features_train', '') or ''
    if _align_train_path and os.path.isfile(_align_train_path):
        _align_raw = load_checkpoint(_align_train_path, map_location='cpu',
                                weights_only=False)
        _align_feats = (_align_raw['cls_features'] if isinstance(_align_raw, dict)
                        else _align_raw).float()
        _align_dim = _align_feats.shape[-1]

        # Intermediate ViT layers accumulate a large mean component that
        # drowns out discriminative signal (cosine-sim ≈ 1 for all pairs).
        # Center on train-set mean to restore separability; the contrastive
        # loss already L2-normalizes before computing logits.
        _align_train_mean = _align_feats.mean(dim=0, keepdim=True)
        _cos_before = torch.nn.functional.cosine_similarity(
            _align_feats[:200], _align_feats[200:400]).mean().item()
        _align_feats = _align_feats - _align_train_mean
        _cos_after = torch.nn.functional.cosine_similarity(
            _align_feats[:200], _align_feats[200:400]).mean().item()
        print(f"[ALIGN_TYPE] Centered (mean-subtracted): cos_sim {_cos_before:.4f} → {_cos_after:.4f}")

        # Save train mean so evaluate_retrieval can apply the same transform
        _mean_path = _align_train_path.replace('.pt', '_mean.pt')
        torch.save(_align_train_mean, _mean_path)

        if _align_feats.shape[0] == _N_CLASSES:
            img_features_per_class = _align_feats.clone()
            img_features_all = _align_feats.unsqueeze(1).expand(
                -1, _N_COND_PER_CLASS, -1).reshape(-1, _align_dim)
        elif _align_feats.shape[0] == _N_COND_TOTAL:
            img_features_all = _align_feats
            img_features_per_class = _align_feats.view(
                _N_CLASSES, _N_COND_PER_CLASS, -1).mean(dim=1)
        else:
            raise RuntimeError(
                f"[ALIGN_TYPE] align_features_train has {_align_feats.shape[0]} entries, "
                f"expected {_N_CLASSES} or {_N_COND_TOTAL}")
        full_train_dataset.img_features = img_features_all
        print(f"[ALIGN_TYPE] Replaced CLIP features with: {_align_train_path}")
        print(f"  Shape: {img_features_all.shape}  dim={_align_dim}")
        print(f"  Gallery: {img_features_per_class.shape}")
        if args.bottleneck_dim != _align_dim:
            print(f"  [WARN] bottleneck_dim={args.bottleneck_dim} != align_dim={_align_dim}")
        del _align_raw, _align_feats

    # Patch token features (optional — populated when --patch_enhance is set)
    # _all: per-image (16540) for loss — each condition's features used independently.
    # _per_class: per-class average (1654) for accuracy logit gallery.
    img_patch_features_all = None
    img_patch_features_per_class = None
    if args.patch_enhance:
        _raw_patch = getattr(full_train_dataset, 'img_patch_features', None)
        if _raw_patch is not None:
            img_patch_features_all = _raw_patch
            if _raw_patch.ndim == 3:
                s, d = _raw_patch.shape[1], _raw_patch.shape[2]
                img_patch_features_per_class = (
                    _raw_patch.view(_N_CLASSES, _N_COND_PER_CLASS, s, d).mean(dim=1))
            else:
                img_patch_features_per_class = (
                    _raw_patch.view(_N_CLASSES, _N_COND_PER_CLASS, -1).mean(dim=1))
            print(f"[PatchEnhance] Per-image patch features: "
                  f"{img_patch_features_all.shape}  (mode={args.patch_pool_mode})")
            print(f"[PatchEnhance] Per-class patch features (acc gallery): "
                  f"{img_patch_features_per_class.shape}")
        else:
            print("[WARN] --patch_enhance set but img_patch_features not in dataset. "
                  "Disabling patch enhance.")
            args.patch_enhance = False

    # VAE latent features (optional — populated when --vae_enhance is set)
    # _all: per-image (16540) for loss — extracted independently for all 10 conditions.
    # _per_class: per-class average (1654) for accuracy logit gallery.
    img_vae_features_all = None
    img_vae_features_per_class = None
    if args.vae_enhance:
        _raw_vae = getattr(full_train_dataset, 'img_vae_features', None)
        if _raw_vae is not None:
            if _raw_vae.shape[0] != _N_COND_TOTAL:
                raise RuntimeError(
                    f"[VAEEnhance] Cached VAE latents have {_raw_vae.shape[0]} entries "
                    f"but {_N_COND_TOTAL} expected ({_N_CLASSES} classes × "
                    f"{_N_COND_PER_CLASS} conditions).\n"
                    f"  Please delete the cached file and re-run:\n"
                    f"    rm {args.vae_features_path}/sdxl_vae_latents_train.pt"
                )
            img_vae_features_all = _raw_vae
            img_vae_features_per_class = (
                _raw_vae.view(_N_CLASSES, _N_COND_PER_CLASS, -1).mean(dim=1))
            print(f"[VAEEnhance] Per-image VAE features: "
                  f"{img_vae_features_all.shape}")
            print(f"[VAEEnhance] Per-class VAE features (acc gallery): "
                  f"{img_vae_features_per_class.shape}")
        else:
            print("[WARN] --vae_enhance set but img_vae_features not in dataset. "
                  "Disabling VAE enhance.")
            args.vae_enhance = False

    # Extra CLS features (EVA-CLIP, InternVL, UniLIP, etc.)
    # _all: per-image (16540) for loss.  _per_class: per-class avg (1654) for gallery.
    img_extra_cls_all = {}
    img_extra_cls_per_class = {}
    _dataset_extra = getattr(full_train_dataset, 'img_extra_cls', {})
    for _sn, _raw_ext in _dataset_extra.items():
        if _raw_ext.shape[0] == _N_COND_TOTAL:
            img_extra_cls_all[_sn] = _raw_ext
            img_extra_cls_per_class[_sn] = (
                _raw_ext.view(_N_CLASSES, _N_COND_PER_CLASS, -1).mean(dim=1))
        elif _raw_ext.shape[0] == _N_CLASSES:
            img_extra_cls_per_class[_sn] = _raw_ext
        else:
            print(f"[WARN] {_sn} features have unexpected size {_raw_ext.shape[0]}  "
                  f"(expected {_N_COND_TOTAL} or {_N_CLASSES}). Skipping.")
            continue
        print(f"[{_sn}] Per-image: {img_extra_cls_all.get(_sn, 'N/A')}"
              f"  Per-class: {img_extra_cls_per_class[_sn].shape}")

    # Shallow Alignment: load intermediate ViT-H-14 features for proj_cls
    _proj_cls_feats_train = None
    _proj_cls_feats_test = None
    _cls_dim = getattr(args, 'cls_dim', 1024)
    _proj_cls_train_path = getattr(args, 'proj_cls_features_train', '') or ''
    _proj_cls_test_path = getattr(args, 'proj_cls_features_test', '') or ''
    if _proj_cls_train_path and os.path.isfile(_proj_cls_train_path):
        raw = load_checkpoint(_proj_cls_train_path, map_location='cpu',
                         weights_only=False)
        _proj_cls_feats_train = (raw['cls_features'] if isinstance(raw, dict)
                                 else raw).float()
        print(f"[Shallow Alignment] proj_cls train features: "
              f"{_proj_cls_feats_train.shape}  (cls_dim={_cls_dim})")
    if _proj_cls_test_path and os.path.isfile(_proj_cls_test_path):
        raw = load_checkpoint(_proj_cls_test_path, map_location='cpu',
                         weights_only=False)
        _proj_cls_feats_test = (raw['cls_features'] if isinstance(raw, dict)
                                else raw).float()
        print(f"[Shallow Alignment] proj_cls test features: "
              f"{_proj_cls_feats_test.shape}")

    # Shallow Alignment: inject proj_cls intermediate features into the
    # extra_cls pipeline so they flow through existing data paths.
    if _proj_cls_feats_train is not None:
        n_classes, n_cond = 1654, 10
        n_expected = n_classes * n_cond
        if _proj_cls_feats_train.shape[0] == n_expected:
            img_extra_cls_all['_proj_cls_intermediate'] = _proj_cls_feats_train
            img_extra_cls_per_class['_proj_cls_intermediate'] = (
                _proj_cls_feats_train.view(n_classes, n_cond, -1).mean(dim=1))
        elif _proj_cls_feats_train.shape[0] == n_classes:
            img_extra_cls_per_class['_proj_cls_intermediate'] = \
                _proj_cls_feats_train
        else:
            print(f"[WARN] proj_cls intermediate features have unexpected "
                  f"size {_proj_cls_feats_train.shape[0]} "
                  f"(expected {n_expected} or {n_classes}). Skipping.")
            _proj_cls_feats_train = None
        if _proj_cls_feats_train is not None:
            print(f"[Shallow Alignment] proj_cls intermediate features "
                  f"injected into extra_cls pipeline.")

    # Feature 5: load precomputed DINOv2 CLS features (optional)
    # Shape: (N_classes, dino_dim) — one entry per training image class.
    # Used by extract_features_ordered to build per-sample dino_feats tensors
    # which are then stored in EmbeddingDataset and fed to the bridge loss.
    dino_feats_per_class = None
    _use_dino_bridge = args.prior_type == 'bridge' and (
        args.dino_weight > 0 or args.dino_mid_weight > 0
    )
    _use_dino_encoder = args.enc_dino_weight > 0
    _use_dino = _use_dino_bridge or _use_dino_encoder
    if _use_dino:
        if not args.dino_features_path:
            print(
                "[WARN] DINO alignment requested but --dino_features_path is empty. "
                "Features 5 & 6 disabled."
            )
            args.dino_weight = 0.0
            args.dino_mid_weight = 0.0
            args.enc_dino_weight = 0.0
        else:
            _dino_path = args.dino_features_path
            if _dino_path.endswith('.npy'):
                import numpy as _np
                dino_feats_per_class = torch.from_numpy(_np.load(_dino_path)).float()
            else:
                dino_feats_per_class = load_checkpoint(_dino_path, map_location='cpu').float()
            print(
                f"[Feature 5] DINOv2 features loaded: {dino_feats_per_class.shape}  "
                f"from {_dino_path}"
            )

    # Stratified condition split — for LOSO (N>1 training subjects) we apply the
    # single-subject condition split to each subject's data block and union them.
    # Same conditions go to val across all subjects, keeping the split image-aligned.
    #
    # Exception: when xsub_trial_pool is active, the dataset has already been
    # collapsed to single-subject size (66,160 entries) because all subject
    # blocks map to the same trial pool.  Replicating indices across subjects
    # would exceed the collapsed label range and waste 8/9 of every epoch.
    n_train_subs = len(train_subjects_list)
    xsub_active = getattr(full_train_dataset, 'xsub_trial_pool', 0) > 0
    if nsd_mode.is_nsd():
        # --dataset nsd: fixed image-level holdout written by bha.data.prepare_nsd
        # (10% of each subject's non-shared images; shared1000 never present).
        # Training rows are single trials; validation rows are the
        # repetition-averaged response of each held-out image.
        train_indices = list(full_train_dataset.nsd_train_indices)
        val_indices = list(full_train_dataset.nsd_val_indices)
        _smoke_stride = int(args.nsd_smoke_image_stride or 0)
        if _smoke_stride > 1:
            # Smoke tests only: keep every k-th image (all of its trials).
            _lab = full_train_dataset.labels
            train_indices = [i for i in train_indices if int(_lab[i]) % _smoke_stride == 0]
            val_indices = [i for i in val_indices if int(_lab[i]) % _smoke_stride == 0]
            print(f"[NSD SMOKE] image stride {_smoke_stride}")
        print(f"[NSD validation] train trials={len(train_indices)}, "
              f"held-out images (averaged rows)={len(val_indices)}")
    elif getattr(full_train_dataset, 'custom_preprocess_v1', False):
        rng = np.random.RandomState(args.seed)
        all_indices = np.arange(len(full_train_dataset))
        rng.shuffle(all_indices)
        n_val = int(round(len(all_indices) * args.val_ratio))
        n_val = min(max(1, n_val), max(1, len(all_indices) - 1))
        val_indices = sorted(all_indices[:n_val].tolist())
        train_indices = sorted(all_indices[n_val:].tolist())
        print(f"[preprocess_v1] Random train/val split: "
              f"train={len(train_indices)}, val={len(val_indices)}")
    elif args.validation_holdout_concepts:
        rng = np.random.RandomState(args.seed)
        class_order = np.arange(_N_CLASSES)
        rng.shuffle(class_order)
        n_val_classes = min(
            max(1, int(round(_N_CLASSES * args.val_ratio))),
            _N_CLASSES - 1,
        )
        val_classes = set(int(value) for value in class_order[:n_val_classes])
        single_train = [
            index
            for class_id in range(_N_CLASSES)
            if class_id not in val_classes
            for index in range(
                class_id * _SAMPLES_PER_CLASS,
                (class_id + 1) * _SAMPLES_PER_CLASS,
            )
        ]
        single_val = [
            index
            for class_id in range(_N_CLASSES)
            if class_id in val_classes
            for index in range(
                class_id * _SAMPLES_PER_CLASS,
                (class_id + 1) * _SAMPLES_PER_CLASS,
            )
        ]
        train_indices = sorted(
            index + subject_index * _SPB
            for subject_index in range(n_train_subs)
            for index in single_train
        )
        val_indices = sorted(
            index + subject_index * _SPB
            for subject_index in range(n_train_subs)
            for index in single_val
        )
        print(
            f'[{args.modality.upper()} validation] held out complete concepts: '
            f'train={_N_CLASSES - n_val_classes}, val={n_val_classes}, '
            f'observations/concept={_N_COND_PER_CLASS}'
        )
    elif n_train_subs > 1 and not xsub_active:
        _single_train, _single_val = stratified_condition_split(
            n_classes=_N_CLASSES, conditions_per_class=_N_COND_PER_CLASS,
            trials_per_condition=_TRIALS_PER_COND, val_ratio=args.val_ratio,
            seed=validation_split_seed(args.seed))
        train_indices = sorted(
            idx + s * _SPB for s in range(n_train_subs) for idx in _single_train)
        val_indices = sorted(
            idx + s * _SPB for s in range(n_train_subs) for idx in _single_val)
    else:
        train_indices, val_indices = stratified_condition_split(
            n_classes=_N_CLASSES, conditions_per_class=_N_COND_PER_CLASS,
            trials_per_condition=_TRIALS_PER_COND, val_ratio=args.val_ratio,
            seed=validation_split_seed(args.seed),
        )
    if args.validation_avg_repetitions_k > 0:
        if _is_meg:
            raise ValueError(
                '--validation_avg_repetitions_k is defined only for THINGS-EEG2'
            )
        full_train_dataset.set_validation_average_indices(
            val_indices, args.validation_avg_repetitions_k
        )
        # Each held-out image has four rows, which become identical after
        # exact-K averaging.  Keep one query per image so duplicates are not
        # incorrectly treated as contrastive negatives during model selection.
        original_val_count = len(val_indices)
        val_indices = [
            index for index in val_indices
            if index % _TRIALS_PER_COND == 0
        ]
        print(
            '[EEG validation] collapsed repeated rows after averaging: '
            f'{original_val_count} -> {len(val_indices)} image-level entries'
        )
    if args.validation_signal_average_k > 0:
        if not _is_meg:
            raise ValueError(
                '--validation_signal_average_k is defined only for THINGS-MEG'
            )
        expected_val_conditions = (
            _N_COND_PER_CLASS
            if args.validation_holdout_concepts
            else max(1, int(round(_N_COND_PER_CLASS * args.val_ratio)))
        )
        if expected_val_conditions != args.validation_signal_average_k:
            raise ValueError(
                '--validation_signal_average_k must match the held-out '
                'conditions per concept: '
                f'K={args.validation_signal_average_k}, but val_ratio='
                f'{args.val_ratio} selects {expected_val_conditions}'
            )
        if args.batch_size < args.validation_signal_average_k:
            raise ValueError(
                'batch_size must be at least --validation_signal_average_k'
            )

    eeg_concept_average_batcher = None
    if args.eeg_concept_average_weight > 0.0:
        if _is_meg:
            raise ValueError('EEG concept averaging cannot be enabled for MEG')
        if args.eeg_concept_average_examples <= 0:
            raise ValueError(
                'Positive EEG concept-average weight requires examples > 0'
            )
        if args.eeg_concept_average_classes <= 1:
            raise ValueError('EEG concept-average classes must be > 1')
        if args.avg_repetitions_k != 4:
            raise ValueError(
                'Controlled EEG concept averaging keeps the main branch at '
                '--avg_repetitions_k 4'
            )
        if not args.validation_holdout_concepts:
            raise ValueError(
                'Controlled EEG concept averaging requires complete-concept '
                'validation holdout'
            )
        from bha.data.eeg_concept_average import EEGConceptAverageBatcher

        subject_rows = []
        for subject_name in full_train_dataset.loaded_subjects:
            subject_rows.append(torch.full(
                (_SPB,),
                int(subject_name.rsplit('-', 1)[-1]) - 1,
                dtype=torch.long,
            ))
        dataset_subject_ids = torch.cat(subject_rows)
        if dataset_subject_ids.numel() != len(full_train_dataset):
            raise RuntimeError(
                'EEG concept-average subject layout does not match dataset length'
            )
        eeg_concept_average_batcher = EEGConceptAverageBatcher(
            full_train_dataset.data,
            full_train_dataset.labels,
            dataset_subject_ids,
            train_indices,
            num_classes=_N_CLASSES,
            conditions_per_class=_N_COND_PER_CLASS,
            repetitions_per_condition=_TRIALS_PER_COND,
            seed=args.seed,
        )
        print(
            '  EEG concept-average auxiliary: '
            f'K={args.eeg_concept_average_examples}, '
            f'R={args.eeg_concept_average_classes}, '
            f'weight={args.eeg_concept_average_weight}; '
            'raw trials, maximum cross-image diversity'
        )
    val_subset = Subset(full_train_dataset, val_indices)
    inner_val_dataset = None
    if inner_val_subject:
        # Build validation from an entirely unseen subject while keeping the
        # same held-condition split.  This is the model-selection analogue of
        # the outer LOSO test and prevents seen-subject/no-token validation from
        # selecting checkpoints that merely fit the average training domain.
        inner_val_dataset = _DatasetClass(
            args.data_path,
            subjects=[inner_val_subject],
            train=True,
            mix_avg_repetitions=True,
            mix_diverse_k=False,
            mix_weight_dirichlet=False,
            mix_include_single=False,
            mix_quality_weight=False,
            mix_robust_median=False,
            mix_coherence_avg=False,
            augment_noise_std=0.0,
            augment_channel_drop=0.0,
            augment_time_shift=0,
            augment_scale_range=0.0,
            xsub_trial_pool=0,
            return_subject_id=False,
            use_patch_enhance=args.patch_enhance,
            patch_pool_mode=args.patch_pool_mode,
            use_vae_enhance=args.vae_enhance,
            vae_features_path=args.vae_features_path,
            extra_cls_features=_extra_cls_cfg or None,
            **_fixed_avg_kwargs,
            **_img_path_kwargs,
        )
        _, inner_val_indices = stratified_condition_split(
            n_classes=_N_CLASSES,
            conditions_per_class=_N_COND_PER_CLASS,
            trials_per_condition=_TRIALS_PER_COND,
            val_ratio=args.val_ratio,
            seed=validation_split_seed(args.seed),
        )
        val_subset = Subset(inner_val_dataset, inner_val_indices)
        print(
            f"[Nested LOSO] validation entries={len(val_subset)} from "
            f"{inner_val_subject}; subject token is disabled during validation"
        )

    # ── Cross-condition SNR boost (optional) ─────────────────────────────
    # Precompute neighbor structure for soft blending in __getitem__.
    # No extra samples — blending is applied in-place during trial averaging,
    # so dataset size, train_indices, and targets are all unchanged.
    if args.xcond_boost_topn > 0:
        train_conds = set(idx // _TRIALS_PER_COND for idx in train_indices)
        full_train_dataset.build_xcond_boost(
            train_conds, args.xcond_boost_topn,
            blend_alpha=args.xcond_blend_alpha)

    # IndexedSubset is needed when consistency loss or SNR distillation is active
    # (both require the global dataset index to look up same-condition trials).
    use_consistency = args.consistency_weight > 0.0
    use_snr_distill = (args.snr_distill_weight > 0.0 and args.encoder_ema
                       and getattr(full_train_dataset, '_cond_sums', None) is not None)
    need_global_indices = use_consistency or use_snr_distill

    if need_global_indices:
        train_subset = IndexedSubset(full_train_dataset, train_indices)
        partner_map  = _build_partner_map(train_indices) if use_consistency else None
        if use_consistency:
            print(f"  ConsistencyLoss: weight={args.consistency_weight}  "
                  f"temp={args.consistency_temp}  "
                  f"(pairable conditions: {len(set(i//4 for i in train_indices))})")
        if use_snr_distill:
            print(f"  SNR Distillation: weight={args.snr_distill_weight}  "
                  f"(EMA teacher on 4-trial condition mean)")
    else:
        train_subset = Subset(full_train_dataset, train_indices)
        partner_map  = None

    # Clamp batch_size to the training set size.  When batch_size ≥ n_train
    # the DataLoader with drop_last=True would yield zero batches (the single
    # incomplete batch is discarded), causing an empty-loop crash that surfaces
    # as "GET was unable to find an engine" or similar cryptic CUDA errors.
    _n_train = len(train_subset)
    if args.batch_size > _n_train:
        print(f"[WARN] --batch_size {args.batch_size} > training-set size "
              f"{_n_train}; clamping to {_n_train} (full dataset per batch).")
        args.batch_size = _n_train

    _pin = args.num_workers > 0  # pin_memory only helps when workers offload IO
    # drop_last=False when batch_size == n_train so the single full batch is kept
    _drop_last = args.batch_size < _n_train
    if args.grouped_signal_average_weight < 0.0:
        raise ValueError('--grouped_signal_average_weight must be non-negative')
    if args.grouped_signal_average_weight > 0.0 and args.loss_type != 'grouped_clip':
        raise ValueError(
            '--grouped_signal_average_weight requires --loss_type grouped_clip'
        )
    if args.grouped_signal_average_weight > 0.0 and args.micro_batch_size > 0:
        raise ValueError(
            'Grouped signal averaging is incompatible with GradCache'
        )
    if args.grouped_signal_average_examples < 0:
        raise ValueError('--grouped_signal_average_examples must be non-negative')
    if args.grouped_rounds_per_epoch < 0:
        raise ValueError('--grouped_rounds_per_epoch must be non-negative')
    if (
        args.grouped_signal_average_examples > 0
        and args.grouped_signal_average_weight <= 0.0
    ):
        raise ValueError(
            '--grouped_signal_average_examples requires a positive auxiliary weight'
        )

    if args.loss_type == 'grouped_clip':
        if not _is_meg:
            raise ValueError(
                "grouped_clip is currently audited only for THINGS-MEG's "
                "12-image-per-concept training protocol"
            )
        from bha.data.meg_grouped_contrast import (
            ClassGroupedBatchSampler,
            subject_class_group_ids,
        )
        sampler_labels = full_train_dataset.labels[train_indices]
        subject_pure_signal_groups = False
        if (
            args.grouped_signal_average_weight > 0.0
            and getattr(full_train_dataset, 'subject_ids', None) is not None
        ):
            sampler_labels = subject_class_group_ids(
                sampler_labels,
                full_train_dataset.subject_ids[train_indices],
            )
            subject_pure_signal_groups = True
        sampler_examples_per_group = max(
            args.grouped_examples_per_class,
            args.grouped_signal_average_examples,
        )
        grouped_sampler = ClassGroupedBatchSampler(
            sampler_labels,
            examples_per_class=sampler_examples_per_group,
            classes_per_batch=args.grouped_classes_per_batch,
            seed=args.seed,
            rounds_per_epoch=args.grouped_rounds_per_epoch,
            round_stride=(
                args.grouped_examples_per_class
                if args.grouped_signal_average_examples > 0 else 0
            ),
        )
        if grouped_sampler.batch_size != args.batch_size:
            raise ValueError(
                "grouped_clip requires batch_size = K * R; got "
                f"{args.batch_size} versus {grouped_sampler.batch_size} = "
                f"{args.grouped_examples_per_class} * "
                f"{args.grouped_classes_per_batch}"
            )
        train_loader = DataLoader(
            train_subset,
            batch_sampler=grouped_sampler,
            num_workers=args.num_workers,
            pin_memory=_pin,
            persistent_workers=args.num_workers > 0,
        )
        print(
            "  Grouped batches: "
            f"sampler_K={sampler_examples_per_group}, "
            f"main_K={args.grouped_examples_per_class}, "
            f"average_K={args.grouped_signal_average_examples or 'all'}, "
            f"R={args.grouped_classes_per_batch} groups = "
            f"{grouped_sampler.batch_size}; "
            f"{len(grouped_sampler)} batches/epoch; "
            f"subject-pure signal groups={subject_pure_signal_groups}"
        )
    else:
        train_loader = DataLoader(train_subset, batch_size=args.batch_size,
                                  shuffle=True, num_workers=args.num_workers,
                                  drop_last=_drop_last, pin_memory=_pin,
                                  persistent_workers=args.num_workers > 0)
    train_loader_ordered = DataLoader(Subset(full_train_dataset, train_indices),
                                      batch_size=args.batch_size,
                                      shuffle=False, num_workers=args.num_workers,
                                      pin_memory=_pin,
                                      persistent_workers=args.num_workers > 0)
    validation_batch_size = args.batch_size
    if args.validation_signal_average_k > 0:
        validation_batch_size = (
            args.batch_size // args.validation_signal_average_k
        ) * args.validation_signal_average_k
        print(
            '  Validation batch: '
            f'{validation_batch_size} '
            f'({validation_batch_size // args.validation_signal_average_k} '
            'complete signal-average groups)'
        )
    val_loader = DataLoader(val_subset, batch_size=validation_batch_size,
                            shuffle=False, num_workers=args.num_workers,
                            pin_memory=_pin,
                            persistent_workers=args.num_workers > 0)

    finetune = args.encoder_finetuning
    phase2_desc = "encoder + prior jointly" if finetune else "encoder frozen, prior only"

    # For cascade_bridge, Phase 2 trains a standard diffusion prior internally.
    # The bridge refinement (Phase 3) is trained after the main loop.
    effective_prior_type = (
        'diffusion' if args.prior_type == 'cascade_bridge' else args.prior_type
    )
    prior_label = args.prior_type.upper()
    _use_brain_fusion = bool(getattr(args, 'brain_encoders', ''))
    if _is_meg and args.use_visual_channels:
        print("[MEG] Overriding use_visual_channels → False (not applicable to MEG).")
        args.use_visual_channels = False
    if _use_brain_fusion and args.use_visual_channels:
        print("[BrainFusion] Overriding use_visual_channels → False "
              "(encoders may need all 63 channels).")
        args.use_visual_channels = False
    if _is_meg:
        # --dataset tvsd: per-subject MUA channel count (960 / 1024) read from
        # the loaded tensor; THINGS-MEG keeps the fixed 271 sensors.
        num_channels = (
            int(full_train_dataset.data.shape[1])
            if tvsd_mode.is_tvsd() else 271
        )
        channel_indices = None
    elif args.use_visual_channels:
        # Dynamically derive visual (P/PO/O) channel indices from ch_names when
        # available (supports any montage, e.g. the 59-ch naturalistic system
        # where correct indices are 42-58, not the 63-ch default of 46-62).
        import re as _re
        _ch_names = getattr(full_train_dataset, 'ch_names', None)
        if _ch_names is not None:
            _visual_idx = [i for i, ch in enumerate(_ch_names)
                           if _re.match(r'^(Pz|P[1-9]|POz|PO[3-9]|Oz|O[12])$',
                                        ch, _re.I)]
            if len(_visual_idx) == 0:
                print("[warn] use_visual_channels: no P/PO/O channels found in "
                      "ch_names, falling back to hardcoded indices.")
                _visual_idx = VISUAL_CHANNEL_INDICES
            channel_indices = _visual_idx
            num_channels = len(_visual_idx)
            print(f"[use_visual_channels] detected {num_channels} P/PO/O channels "
                  f"from ch_names (indices {_visual_idx[0]}–{_visual_idx[-1]})")
        else:
            num_channels = NUM_VISUAL_CHANNELS
            channel_indices = VISUAL_CHANNEL_INDICES
    else:
        num_channels = int(getattr(full_train_dataset, 'num_channels', 63))
        channel_indices = None

    print(f"=== BHA Training [{prior_label} Prior] ===")
    print(f"  Encoder arch:    {args.model_arch}")
    print(f"  Total epochs:    {args.total_epochs} (max)")
    print(f"  Phase 1 (encoder):  epoch 1 ~ {encoder_only_epochs}")
    print(f"  Phase 2:            epoch {encoder_only_epochs + 1} ~ {args.total_epochs}  [{phase2_desc}]")
    print(f"  Prior type:      {args.prior_type}")
    print(f"  Prior arch:      {args.prior_arch}")
    print(f"  EMA (prior):     {args.use_ema}" +
          (f" (decay={args.ema_decay})" if args.use_ema else ""))
    print(f"  EMA (encoder):   {args.encoder_ema}" +
          (f" (decay={args.encoder_ema_decay})" if args.encoder_ema else ""))
    print(f"  SNR Distill:     {args.snr_distill_weight > 0.0}" +
          (f" (weight={args.snr_distill_weight}, needs encoder_ema+mix_avg_reps)"
           if args.snr_distill_weight > 0.0 else ""))
    if args.prior_type == 'bridge':
        print(f"  Bridge interval: {args.bridge_interval}")
        print(f"  Bridge beta_max: {args.bridge_beta_max}")
        print(f"  Bridge OT-ODE:   {args.bridge_ot_ode}")
        print(f"  x1 noise std:    {args.x1_noise_std}")
        print(f"  Bidirectional:   {args.bidirectional}")
        if args.bidirectional:
            print(f"  Cycle weight:    {args.cycle_weight}")
            print(f"  Cycle steps:     {args.cycle_steps}")
    if args.prior_type == 'cascade_bridge':
        print(f"  [Phase 2] Diffusion prior (same arch, will be frozen after Phase 2)")
        print(f"  [Phase 3] Cascade Bridge refinement")
        print(f"  Bridge interval: {args.bridge_interval}")
        print(f"  Bridge beta_max: {args.bridge_beta_max}")
        print(f"  Bridge OT-ODE:   {args.bridge_ot_ode}")
        print(f"  x1 noise std:    {args.x1_noise_std}")
        print(f"  Cascade prior steps: {args.cascade_prior_steps}")
        print(f"  Cascade bridge epochs: {args.cascade_bridge_epochs}")
        print(f"  Bridge guidance scale: {args.cascade_bridge_guidance_scale}")
    if args.loss_type == 'mse_clip':
        print(f"  Loss type:       mse_clip (alpha={args.loss_alpha})")
    elif args.loss_type == 'symmetric_clip':
        print(f"  Loss type:       symmetric_clip")
    elif args.loss_type == 'grouped_clip':
        print(
            "  Loss type:       grouped_clip "
            f"(K={args.grouped_examples_per_class}, "
            f"R={args.grouped_classes_per_batch}, "
            f"class_weight={args.grouped_clip_weight}, "
            f"mode={args.grouped_loss_mode})"
        )
    else:  # custom
        active = []
        if args.loss_clip_weight > 0:
            active.append(f"clip×{args.loss_clip_weight}")
        if args.loss_mse_weight > 0:
            active.append(f"mse×{args.loss_mse_weight}")
        if args.loss_norm_mse_weight > 0:
            active.append(f"norm_mse×{args.loss_norm_mse_weight}")
        if args.loss_cosine_weight > 0:
            active.append(f"cosine×{args.loss_cosine_weight}")
        if args.loss_mmd_weight > 0:
            active.append(f"mmd×{args.loss_mmd_weight}(σ={args.loss_mmd_sigma})")
        print(f"  Loss type:       custom  [{' + '.join(active) if active else 'ALL ZERO — check config'}]")
    print(f"  Softplus temp:   {args.use_softplus_temp}")
    if args.use_film:
        print(f"  FiLM adapt:      ON  (hidden={args.film_hidden}, "
              f"gates: itrans[B,C,1] + proj[B,{1024}])")
    else:
        print(f"  FiLM adapt:      off")
    if args.use_hypernetwork:
        print(f"  HyperNetwork:    ON  (rank={args.hypernet_rank}, "
              f"hidden={args.hypernet_hidden}, scale={args.hypernet_scale})")
        _rdp = args.hypernet_raw_data_path or "(same as DATA_PATH — may be whitened)"
        print(f"  HyperNet src:    {_rdp}")
    else:
        print(f"  HyperNetwork:    off")
    if args.enc_dino_weight > 0:
        print(f"  Enc DINO align:  ON  (weight={args.enc_dino_weight}, dim={args.dino_dim})")
    if getattr(args, 'brain_encoders', ''):
        _bf_mode = "UNFREEZE" if getattr(args, 'brain_fusion_unfreeze', False) else "frozen"
        print(f"  BrainFusion:     ON  (arch={args.brain_fusion_arch}, "
              f"proj_depth={args.brain_fusion_proj_depth}, "
              f"refine_depth={args.brain_fusion_refine_depth}, "
              f"encoders={_bf_mode})")
    _fusion_type = getattr(args, 'fusion_type', 'patch')
    from bha.models.encoders.atms import parse_fusion_components
    _fusion_components = parse_fusion_components(_fusion_type)
    _fusion_arch_log = getattr(args, 'fusion_arch', 'sum')
    _proj_depth_log = getattr(args, 'proj_depth', 1)
    _refine_depth_log = getattr(args, 'refine_depth', 1)
    print(f"  FusionType:      {_fusion_type}  (components: {sorted(_fusion_components)})")
    print(f"  FusionArch:      {_fusion_arch_log}  "
          f"(proj_depth={_proj_depth_log}, refine_depth={_refine_depth_log})")
    if 'patch' in _fusion_components:
        print(f"    Patch:         mode={args.patch_pool_mode}, dim={args.patch_token_dim}")
    if 'vae' in _fusion_components:
        print(f"    VAE:           dim={args.vae_dim}")
    if 'concat_vae' in _fusion_components:
        print(f"    ConcatVAE:     encoder_out=2048 (CLS‖VAE), per-half L2-norm")
    for _sn in ('evaclip', 'internvl', 'unilip'):
        if _sn in _fusion_components:
            print(f"    {_sn}:       dim={getattr(args, f'{_sn}_dim', 1024)}")
    if not (_fusion_components & {'pure_cls', 'concat_vae'}):
        print(f"    FusionHidden:  {getattr(args, 'fusion_hidden', 1024)}")
    if getattr(args, 'brain_post_train', False):
        _bpt_lr_disp = args.brain_post_train_lr if args.brain_post_train_lr > 0 else args.lr_encoder
        _bpt_pat_disp = args.brain_post_train_patience if args.brain_post_train_patience > 0 else args.patience
        print(f"  BrainPostTrain:  ON  (epochs={args.brain_post_train_epochs}, "
              f"lr={_bpt_lr_disp}, patience={_bpt_pat_disp})")
    if getattr(args, 'fusion_pretrain', False):
        _fpt_bs = args.fusion_pretrain_batch if args.fusion_pretrain_batch > 0 else args.batch_size
        print(f"  FusionPretrain:  ON  (epochs={args.fusion_pretrain_epochs}, "
              f"lr={args.fusion_pretrain_lr}, drop={args.fusion_pretrain_drop}, "
              f"batch={_fpt_bs})")
    print(f"  Channels:        {num_channels}" +
          (" (visual P/PO/O)" if args.use_visual_channels else " (all)"))
    print(f"  FixedAvgReps:    {'ON (4 trials -> 1 sample/image)' if args.fixed_avg_repetitions else 'off'}")
    print(
        f"  ExactAvgK:       train={args.avg_repetitions_k or 'legacy'} "
        f"validation={args.validation_avg_repetitions_k or 'same-as-train'}"
    )
    mix_desc = "off"
    if args.mix_avg_repetitions:
        parts = []
        if args.mix_weight_dirichlet:
            parts.append("dirichlet")
        elif args.mix_quality_weight:
            parts.append("quality-weight")
        else:
            parts.append("uniform")
        if args.mix_robust_median:
            parts.append("median-k≥3")
        if args.mix_coherence_avg:
            parts.append("coherence-avg")
        if args.mix_diverse_k:
            k_range = "k∈{1,2,3,4}" if args.mix_include_single else "k∈{2,3,4}"
            parts.append(k_range)
            mix_desc = f"on ({', '.join(parts)}, biased-k)"
        else:
            mix_desc = f"on ({', '.join(parts)}, k=T always [deterministic, Brain-HIVE-style])"
    print(f"  MixAvgReps:      {mix_desc}")
    if loso_mode:
        if sub in train_subjects_list:
            print(f"  Mode:            group training (target subject included)")
            print(f"  Test subject:    {sub}  [training concepts included; test images held out]")
        else:
            print(f"  Mode:            LOSO (leave-one-subject-out)")
            print(f"  Test subject:    {sub}  [held out — not in training data]")
        print(f"  Train subjects:  {', '.join(train_subjects_list)}  ({n_train_subs} subjects)")
    else:
        print(f"  Mode:            within-subject")
        print(f"  Subject:         {sub}")
    if xsub_active:
        _k_eff = min(args.xsub_trial_pool, n_train_subs * 4)
        print(f"  Xsub pool:       k∈[4,{_k_eff}] (SNR ≈ √{_k_eff:.0f}σ vs √4σ within-sub)")
    print(f"  Train samples:   {len(train_indices)}  ({len(train_indices)/len(full_train_dataset)*100:.0f}%)")
    print(f"  Val samples:     {len(val_indices)}  ({len(val_indices)/len(full_train_dataset)*100:.0f}%)")
    print(f"  Early stopping:  patience = {args.patience} epochs")
    print(f"========================")

    # ── Models ────────────────────────────────────────────────────────────
    _use_brain_fusion = bool(getattr(args, 'brain_encoders', ''))
    if _use_brain_fusion:
        from bha.models.encoders.atms import build_brain_encoder_fusion
        print(f"\n  ──── Brain Encoder Fusion ────")
        _bf_unfreeze = getattr(args, 'brain_fusion_unfreeze', False)
        eeg_model = build_brain_encoder_fusion(
            brain_encoders_str=args.brain_encoders,
            fusion_arch=args.brain_fusion_arch,
            out_dim=1024,
            proj_depth=args.brain_fusion_proj_depth,
            refine_depth=args.brain_fusion_refine_depth,
            num_channels=num_channels,
            eeg_time_window=args.eeg_time_window,
            bottleneck_dim=args.bottleneck_dim,
            info_bottleneck=args.info_bottleneck,
            unfreeze=_bf_unfreeze,
            device=device,
        )
        eeg_model.to(device)

    else:
        _encoder_specific_kwargs = {}
        if args.model_arch == 'brainvit':
            _encoder_specific_kwargs = {
                'num_queries': args.brainvit_k,
                'readout_type': args.brainvit_readout,
                'electrode_position_encoding': (
                    args.brainvit_electrode_position_encoding
                ),
                'temporal_position_encoding': (
                    args.brainvit_temporal_position_encoding
                ),
                'transformer_layers': args.brainvit_transformer_layers,
                'model_dim': args.brainvit_model_dim,
                'ff_dim': args.brainvit_ff_dim or None,
                'transformer_heads': args.brainvit_transformer_heads,
                'private_adapter_rank': args.brainvit_private_rank,
                'private_adapter_scale': args.brainvit_private_scale,
                'train_visual_probability':
                    args.brainvit_train_visual_probability,
            }
        elif args.model_arch == 'brainvit_patch2d':
            _encoder_specific_kwargs = {
                'num_queries': args.brainvit_k,
                'transformer_layers': args.brainvit_transformer_layers,
                'model_dim': args.brainvit_model_dim,
                'ff_dim': args.brainvit_ff_dim or None,
                'transformer_heads': args.brainvit_transformer_heads,
                'patch_size_t': args.brainvit_patch_size_t,
                'patch_signal_gain': args.brainvit_patch_signal_gain,
                'temporal_summary_queries':
                    args.brainvit_temporal_summary_queries,
                'position_encoding':
                    args.brainvit_patch_position_encoding,
                'axial_order': args.brainvit_patch_axial_order,
                'spatial_rope_source':
                    args.brainvit_spatial_rope_source,
                'train_visual_probability':
                    args.brainvit_train_visual_probability,
                'dropout': args.brainvit_patch_dropout,
                'use_bfloat16': args.brainvit_patch_precision == 'bf16',
            }
        elif args.model_arch == 'dha':
            _dha_patch_size = (args.dha_patch_size * 2)[:2]
            if len(args.dha_patch_size) not in (1, 2):
                raise ValueError('--dha_patch_size expects one or two integers')
            _encoder_specific_kwargs = {
                'patch_size': tuple(_dha_patch_size),
                'patch_embedding_type': args.dha_patch_embedding,
                'mantis_kernel_size': args.dha_mantis_kernel_size,
                'mantis_scalar_dim': args.dha_mantis_scalar_dim,
                'mantis_branch_dim': args.dha_mantis_branch_dim,
                'embed_dim': args.dha_embed_dim,
                'depth': args.dha_depth,
                'num_heads': args.dha_num_heads,
                'mlp_ratio': args.dha_mlp_ratio,
                'dropout': args.dha_dropout,
                'attention_dropout': args.dha_attention_dropout,
                'use_local_mixer': args.dha_local_mixer,
                'local_mixer_bottleneck_ratio': args.dha_local_mixer_ratio,
                'use_gated_pool': args.dha_gated_pool,
                'use_concat_pool': args.dha_concat_pool,
                'use_post_bha_conv': args.dha_post_bha_conv,
                'use_post_spatial_only': args.dha_post_spatial_only,
            }
        elif args.model_arch == 'time_separate_decoding':
            _encoder_specific_kwargs = {
                'spatial_dim': args.tsd_spatial_dim,
                'spatial_kernel_size': args.tsd_spatial_kernel_size,
                'dropout': args.tsd_dropout,
                'time_chunk_size': args.tsd_time_chunk_size,
            }
        eeg_model = build_encoder(
            args.model_arch,
            num_channels=num_channels,
            use_softplus_temp=args.use_softplus_temp,
            use_film=args.use_film,
            film_hidden=args.film_hidden,
            use_hypernetwork=args.use_hypernetwork,
            hypernet_rank=args.hypernet_rank,
            hypernet_hidden=args.hypernet_hidden,
            hypernet_scale=args.hypernet_scale,
            eeg_time_window=args.eeg_time_window,
            num_latents=args.bottleneck_dim,
            info_bottleneck=args.info_bottleneck,
            fwd_weight=args.fwd_weight,
            **_encoder_specific_kwargs,
        )
        eeg_model.to(device)

    if args.initial_encoder_path:
        _initial_state = load_checkpoint(
            args.initial_encoder_path,
            map_location=device,
            weights_only=True,
        )
        eeg_model.load_state_dict(_initial_state, strict=True)
        print(
            "[INITIAL ENCODER] Strict Phase-1 initialization loaded from "
            f"{args.initial_encoder_path}; all parameters remain trainable."
        )
        print(f"  ────────────────────────────────\n")

    # ── Memory-efficient ChunkedClipLoss selection ────────────────────────────
    # Standard ClipLoss materialises an N×N logit matrix (1 GB at bs=16384).
    # ChunkedClipLoss processes it in row-chunks to stay within VRAM limits.
    #   clip_chunk_size == -1  → always use standard ClipLoss (full N×N)
    #   clip_chunk_size ==  0  → auto: chunked when batch_size >= 8192
    #   clip_chunk_size >  0   → always use chunked with this chunk size
    from bha.losses.contrastive import ChunkedClipLoss as _CkCL
    _eff_chunk = args.clip_chunk_size
    if _eff_chunk == 0:
        _eff_chunk = (args.batch_size // 4) if args.batch_size >= 8192 else -1
    if _eff_chunk > 0:
        eeg_model.loss_func = _CkCL(chunk_size=_eff_chunk)
        print(f"  ClipLoss:        ChunkedClipLoss  (chunk_size={_eff_chunk}, "
              f"peak_matrix={_eff_chunk}×{args.batch_size} = "
              f"{_eff_chunk * args.batch_size * 4 / 1024**2:.0f} MB)")
    else:
        print(f"  ClipLoss:        standard  "
              f"(N×N = {args.batch_size}×{args.batch_size} = "
              f"{args.batch_size ** 2 * 4 / 1024**2:.0f} MB)")
    if args.micro_batch_size > 0:
        print(f"  GradCache:       ON  (micro_batch={args.micro_batch_size}, "
              f"2× encoder fwd per step)")

    # The visual gallery always stays at 1024-dim (raw CLIP / PatchEnhance at 1024).
    # In info_bottleneck mode the expansion (bottleneck_dim → 1024) is baked into
    # the encoder's Proj_eeg head, so no separate module is needed here.
    img_proj = None
    _img_proj_is_identity = True

    # Feature 6: encoder-level DINOv2 alignment projector (training-only head)
    enc_dino_proj = None
    if args.enc_dino_weight > 0 and dino_feats_per_class is not None:
        _enc_embed_dim = 1024  # eeg_up_proj always maps to 1024 before aux heads
        _enc_dino_dim  = args.dino_dim
        enc_dino_proj = nn.Sequential(
            nn.LayerNorm(_enc_embed_dim),
            nn.Linear(_enc_embed_dim, _enc_embed_dim * 2),
            nn.SiLU(),
            nn.Linear(_enc_embed_dim * 2, _enc_dino_dim),
        ).to(device)
        print(f"[Feature 6] Encoder DINOv2 projector: {_enc_embed_dim} → {_enc_dino_dim}  "
              f"(weight={args.enc_dino_weight})")

    if _use_brain_fusion:
        _bf_unfreeze = getattr(args, 'brain_fusion_unfreeze', False)
        _enc_params = list(eeg_model.all_parameters) if _bf_unfreeze else list(eeg_model.fusion_parameters)
    else:
        _enc_params = list(eeg_model.parameters())
    if enc_dino_proj is not None:
        _enc_params += list(enc_dino_proj.parameters())

    # Image-side fusion projector (patch / VAE / patch_vae)
    # When --fine_tuned_proj_path is provided the projector is loaded from the
    # pre-trained checkpoint produced by a separate adapter run and kept frozen — the
    # image side is a fixed target encoder and only the EEG encoder + bridge
    # prior are optimised.  Without that path the projector trains jointly with
    # the EEG encoder (original behaviour).
    patch_proj = None
    _patch_proj_frozen = False

    _need_proj = not (_fusion_components & {'pure_cls', 'concat_vae'})

    _extra_source_dims = {}
    for _sn in _all_extra_models:
        if _sn in _fusion_components and _sn in img_extra_cls_per_class:
            _extra_source_dims[_sn] = getattr(args, f'{_sn}_dim', 1024)

    if _need_proj:
        from bha.models.encoders.atms import (build_patch_projector,
                                         build_fusion_projector)
        _fusion_arch = getattr(args, 'fusion_arch', 'sum')
        patch_proj = build_fusion_projector(
            fusion_type=_fusion_type,
            fusion_arch=_fusion_arch,
            patch_pool_mode=args.patch_pool_mode,
            patch_dim=args.patch_token_dim,
            vae_dim=args.vae_dim,
            out_dim=1024,
            hidden_dim=getattr(args, 'fusion_hidden', 1024),
            cls_dim=_cls_dim,
            extra_source_dims=_extra_source_dims or None,
            proj_depth=getattr(args, 'proj_depth', 1),
            refine_depth=getattr(args, 'refine_depth', 1),
        ).to(device)

        _ft_proj = getattr(args, 'fine_tuned_proj_path', '') or ''
        if _ft_proj and os.path.isfile(_ft_proj):
            _sd = load_checkpoint(_ft_proj, map_location='cpu', weights_only=False)
            patch_proj.load_state_dict(_sd)
            patch_proj.requires_grad_(False)
            patch_proj.eval()
            _patch_proj_frozen = True
            print(f"[Fusion={_fusion_type}] Loaded FROZEN projector from {_ft_proj}  "
                  f"params={sum(p.numel() for p in patch_proj.parameters()):,}")
        elif getattr(args, 'fusion_pretrain', False):
            # ── Strategy A: pre-train fusion projector, then freeze ──────
            _fpt_cls, _fpt_sources = _collect_all_vision_features(
                img_features_per_class,
                img_extra_cls_per_class,
                img_extra_cls_all,
                _fusion_components,
                proj_cls_key='_proj_cls_intermediate',
                device=device,
            )
            _fpt_bs = args.fusion_pretrain_batch if args.fusion_pretrain_batch > 0 else args.batch_size
            pretrain_fusion_projector(
                patch_proj,
                _fpt_cls,
                _fpt_sources,
                _fusion_components,
                device=device,
                epochs=args.fusion_pretrain_epochs,
                batch_size=_fpt_bs,
                lr=args.fusion_pretrain_lr,
                source_drop_prob=args.fusion_pretrain_drop,
            )
            # Save the pre-trained projector for potential reuse
            _fpt_save_dir = os.path.join(args.model_save_dir, 'fusion_pretrained')
            os.makedirs(_fpt_save_dir, exist_ok=True)
            _fpt_save_path = os.path.join(_fpt_save_dir, 'fusion_proj.pth')
            torch.save(patch_proj.state_dict(), _fpt_save_path)
            print(f"[FusionPretrain] Saved → {_fpt_save_path}")
            # Freeze: the EEG encoder trains against fixed targets
            patch_proj.requires_grad_(False)
            patch_proj.eval()
            _patch_proj_frozen = True
            print(f"[FusionPretrain] Projector FROZEN "
                  f"({sum(p.numel() for p in patch_proj.parameters()):,} params)")
            del _fpt_cls, _fpt_sources
            torch.cuda.empty_cache()
        else:
            # MindEye2 protocol: start the trainable fusion projector from the
            # pretrained run (--init_patch_proj <patch_proj.pth>).
            _me2_pp = args.init_patch_proj.strip()
            if _me2_pp:
                patch_proj.load_state_dict(load_checkpoint(_me2_pp, map_location='cpu', weights_only=False), strict=True)
                print(f"[NSD] trainable fusion projector initialised from {_me2_pp}", flush=True)
            _enc_params += list(patch_proj.parameters())
            print(f"[Fusion={_fusion_type}] "
                  f"projector={patch_proj.__class__.__name__}  "
                  f"params={sum(p.numel() for p in patch_proj.parameters()):,}  [trainable]")

    encoder_optimizer = AdamW(_enc_params, lr=args.lr_encoder)

    # ── HyperNetwork ────────────────────────────────────────────────────────
    # Stage 1 trains the base encoder normally (no LoRA).
    # Stage 2 (post early-stop) freezes the encoder and trains the
    # HyperNetwork with episodic support/query sampling — handled separately.

    # Encoder EMA — shadow weights updated every optimizer.step() in Phase 1 (and Phase 2
    # when finetuning).  Validation and best-checkpoint selection use EMA weights.
    encoder_ema = EncoderEMA(eeg_model, decay=args.encoder_ema_decay) if args.encoder_ema else None

    # Build prior pipe via factory
    prior_kwargs = {}
    if args.prior_type in ('bridge',):
        prior_kwargs.update(
            interval=args.bridge_interval,
            beta_max=args.bridge_beta_max,
            ot_ode=args.bridge_ot_ode,
            x1_noise_std=args.x1_noise_std,
            bidirectional=args.bidirectional,
            cycle_weight=args.cycle_weight,
            cycle_steps=args.cycle_steps,
            backward_weight=args.backward_weight,
            distill_steps=args.bridge_distill_steps,
            time_weight_gamma=args.bridge_time_weight_gamma,
            contrast_weight=args.bridge_contrast_weight,
            contrast_temp=args.bridge_contrast_temp,
            ip_token_weight=args.ip_token_weight,
            dino_weight=args.dino_weight,
            dino_mid_weight=args.dino_mid_weight,
            dino_dim=args.dino_dim,
            dino_mid_depth=args.dino_mid_depth,
        )
    # prior_align_image_proj: load frozen ip_proj to determine token-space embed_dim
    _prior_ip_proj = None
    _prior_embed_dim = 1024
    _prior_ip_num_tokens = 0
    _prior_ip_cross_attn_dim = 0
    if args.prior_align_image_proj:
        if not args.ip_adapter_path:
            raise ValueError(
                "--prior_align_image_proj requires --ip_adapter_path to be set.")
        if args.prior_type != 'bridge':
            raise ValueError(
                "--prior_align_image_proj is only supported with --prior_type=bridge.")
        _prior_ip_proj = IPTokenProjection.from_safetensors(
            args.ip_adapter_path, device=device)
        _prior_ip_num_tokens = _prior_ip_proj.num_tokens
        _prior_ip_cross_attn_dim = _prior_ip_proj.norm.normalized_shape[0]
        _prior_embed_dim = _prior_ip_num_tokens * _prior_ip_cross_attn_dim
        print(f"[prior_align_image_proj] Bridge target space: "
              f"{_prior_ip_num_tokens} tokens × {_prior_ip_cross_attn_dim}-dim "
              f"= {_prior_embed_dim}-D (flattened)")

    # Defer prior allocation when Phase 2 will never run (encoder_only_ratio=1.0).
    # Saves ~50-100 MB GPU memory for retrieval-only training.
    _skip_prior = (encoder_only_epochs >= args.total_epochs)
    if _skip_prior:
        pipe = None
        print(f"  Prior:           SKIPPED (encoder_only_ratio=1.0, Phase 2 never runs)")
    else:
        if args.prior_type in BRIDGE_PRIOR_TYPES:
            raise NotImplementedError(BRIDGE_PRIOR_UNAVAILABLE)
        pipe = build_prior(
            effective_prior_type,
            prior_arch=args.prior_arch,
            use_ema=args.use_ema,
            ema_decay=args.ema_decay,
            cond_dim=1024,
            embed_dim=_prior_embed_dim,
            dropout=args.prior_dropout,
            device=device,
            **prior_kwargs,
        )

        if args.prior_type == 'bridge' and args.ip_token_weight > 0:
            if args.ip_adapter_path:
                _ip_proj = IPTokenProjection.from_safetensors(args.ip_adapter_path, device=device)
                pipe.set_ip_proj(_ip_proj)
            else:
                print(
                    "[WARN] --ip_token_weight > 0 but --ip_adapter_path is empty. "
                    "IP token feature matching is disabled."
                )

        n_params = sum(p.numel() for p in pipe.diffusion_prior.parameters())
        phase2_label = "DIFFUSION (cascade Stage 1)" if args.prior_type == 'cascade_bridge' else effective_prior_type.upper()
        print(f"  Prior params:    {n_params/1e6:.1f}M  [{phase2_label}]")

    # Encoder-level IP token alignment: frozen image_proj used during Phase 1
    # Also required for direct_align_proj (enc_ip_proj builds 8192-d targets)
    _enc_ip_proj = None
    _need_enc_ip_proj = (args.enc_ip_token_weight > 0
                         or args.enc_ip_clip_weight > 0
                         or args.loss_type == 'direct_align_proj')
    if _need_enc_ip_proj:
        if args.ip_adapter_path:
            _enc_ip_proj = IPTokenProjection.from_safetensors(
                args.ip_adapter_path, device=device)
            parts = []
            if args.loss_type == 'direct_align_proj':
                parts.append("direct_align_proj target builder")
            if args.enc_ip_token_weight > 0:
                parts.append(f"MSE weight={args.enc_ip_token_weight}")
            if args.enc_ip_clip_weight > 0:
                parts.append(f"CLIP weight={args.enc_ip_clip_weight}")
            print(f"[enc_ip_token] Encoder IP token projection loaded ({', '.join(parts)})")
        else:
            print(
                "[WARN] enc_ip_proj needed but --ip_adapter_path is empty. "
                "Encoder IP token alignment is disabled."
            )

    # ── Directories ───────────────────────────────────────────────────────
    # For cascade_bridge, Phase 2 model lives under 'prior_diffusion' sub-dir;
    # the cascade bridge refinement model gets its own 'prior_cascade_bridge' dir.
    prior_tag = args.prior_type
    _arch_dir_tag = (getattr(args, 'brain_fusion_save_tag', '') or args.model_arch) if _use_brain_fusion else args.model_arch
    encoder_save_dir = os.path.join(args.model_save_dir, 'encoder', _arch_dir_tag, sub, current_time)
    # Phase 2 prior (diffusion when cascade_bridge)
    phase2_save_tag = 'prior_diffusion' if args.prior_type == 'cascade_bridge' else f'prior_{prior_tag}'
    prior_save_dir = os.path.join(args.model_save_dir, phase2_save_tag, _arch_dir_tag, sub, current_time)
    results_dir = os.path.join(args.output_dir, _arch_dir_tag, sub, current_time)
    os.makedirs(encoder_save_dir, exist_ok=True)
    os.makedirs(prior_save_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    # ── Pretrained encoder bootstrap ──────────────────────────────────────
    # When --pretrained_encoder_path is given, copy the checkpoint into the
    # current run's encoder_save_dir so all downstream logic (phase transition,
    # resume detection, eval) works transparently without special-casing.
    if args.pretrained_encoder_path:
        import shutil as _shutil
        _dst = os.path.join(encoder_save_dir, 'best.pth')
        _shutil.copy2(args.pretrained_encoder_path, _dst)
        print(f"[PRETRAINED ENCODER] Checkpoint copied → {_dst}")
        # Load into the model immediately so forward passes in Phase 2 use the
        # pretrained weights from epoch 0 (the phase-transition reload at
        # epoch==encoder_only_epochs==0 will do it again, which is harmless).
        _pe_ckpt = load_checkpoint(args.pretrained_encoder_path, map_location=device,
                              weights_only=False)
        if _use_brain_fusion:
            if 'fusion_proj' in _pe_ckpt:
                eeg_model.fusion_proj.load_state_dict(_pe_ckpt['fusion_proj'])
            if 'logit_scale' in _pe_ckpt:
                eeg_model.logit_scale.data.copy_(_pe_ckpt['logit_scale'])
            if _pe_ckpt.get('unfreeze') and 'encoders' in _pe_ckpt:
                eeg_model.encoders.load_state_dict(_pe_ckpt['encoders'])
        else:
            _sd = _pe_ckpt if isinstance(_pe_ckpt, dict) and not any(
                k in _pe_ckpt for k in ('model_state_dict', 'state_dict', 'fusion_proj')
            ) else (_pe_ckpt.get('model_state_dict') or _pe_ckpt.get('state_dict') or _pe_ckpt)
            eeg_model.load_state_dict(_sd, strict=True)
        print(f"[PRETRAINED ENCODER] Loaded into model (strict). Encoder will be "
              f"frozen at Phase 2 start (epoch 0).")

    # ── Resume detection ─────────────────────────────────────────────────
    # Check if Phase 1+2 checkpoints already exist from a previous run.
    # If so, load them and skip straight to Phase 3 (or eval).
    resume_skip_loop = False
    best_encoder_path = os.path.join(encoder_save_dir, 'best.pth')
    best_prior_path   = os.path.join(prior_save_dir, 'best.pth')

    # encoder_only_ratio=1.0 means the entire run is Phase 1 — no prior is ever
    # trained, so best_prior_path will never be created.  Handle this separately
    # so that `--resume_timestamp` works for pure retrieval (encoder-only) runs.
    _encoder_only_mode = (encoder_only_epochs >= args.total_epochs)

    if args.resume_timestamp and os.path.exists(best_encoder_path):
        if os.path.exists(best_prior_path) or _encoder_only_mode:
            if _use_brain_fusion:
                _bf_ckpt = load_checkpoint(best_encoder_path, map_location=device, weights_only=False)
                eeg_model.fusion_proj.load_state_dict(_bf_ckpt['fusion_proj'])
                eeg_model.logit_scale.data.copy_(_bf_ckpt['logit_scale'])
                if _bf_ckpt.get('unfreeze') and 'encoders' in _bf_ckpt:
                    eeg_model.encoders.load_state_dict(_bf_ckpt['encoders'])
            else:
                eeg_model.load_state_dict(
                    load_checkpoint(best_encoder_path, map_location=device, weights_only=True))
            for p in eeg_model.parameters():
                p.requires_grad_(False)
            eeg_model.eval()
            print(f"[RESUME] Encoder loaded  : {best_encoder_path}")
            if os.path.exists(best_prior_path):
                load_prior_checkpoint(pipe, best_prior_path, effective_prior_type, device)
                print(f"[RESUME] Prior loaded    : {best_prior_path}")
            else:
                print(f"[RESUME] Encoder-only mode — no prior checkpoint (expected).")
            resume_skip_loop = True
            print(f"[RESUME] Skipping training loop.\n")
        else:
            print(f"[RESUME] Encoder checkpoint found but prior checkpoint missing "
                  f"({best_prior_path}); cannot resume a partial two-phase run. "
                  f"Starting from scratch.")

    # Metadata for prior_align_image_proj — stored in checkpoints
    _ip_proj_meta = ({"num_tokens": _prior_ip_num_tokens,
                      "cross_attn_dim": _prior_ip_cross_attn_dim}
                     if args.prior_align_image_proj else None)

    # ── Training loop ─────────────────────────────────────────────────────
    results = []
    best_val_loss = float('inf')
    best_val_acc = 0.0
    best_encoder_epoch = 0
    best_prior_loss = float('inf')
    best_prior_epoch = 0
    patience_counter = 0
    prior_initialized = False
    encoder_frozen = False
    encoder_done = False
    phase2_started = False
    prior_val_loader = None

    # Feature caches — populated in Phase 2 (non-finetune path),
    # consumed in Phase 3 (cascade bridge training).
    eeg_feats_train_cache = None
    img_feats_train_cache = None
    eeg_feats_val_cache   = None
    img_feats_val_cache   = None

    epoch = -1  # sentinel; overwritten by the loop if it runs
    for epoch in range(args.total_epochs) if not resume_skip_loop else []:
        is_prior_phase = epoch >= encoder_only_epochs

        if not is_prior_phase and encoder_done:
            continue

        # ── Phase transition ──
        if is_prior_phase and not phase2_started:
            best_enc_file = os.path.join(encoder_save_dir, 'best.pth')
            if os.path.exists(best_enc_file):
                _ckpt = load_checkpoint(best_enc_file, map_location=device)
                if _use_brain_fusion:
                    # Checkpoint was saved as a custom dict (fusion_proj / logit_scale
                    # only), not as a flat state_dict — load each part individually.
                    eeg_model.fusion_proj.load_state_dict(_ckpt['fusion_proj'])
                    eeg_model.logit_scale.data.copy_(_ckpt['logit_scale'])
                    if getattr(args, 'brain_fusion_unfreeze', False) and 'encoders' in _ckpt:
                        eeg_model.encoders.load_state_dict(_ckpt['encoders'])
                else:
                    eeg_model.load_state_dict(_ckpt)
                print(f"[INFO] Loaded best encoder weights from epoch {best_encoder_epoch}")

            if not finetune:
                for param in eeg_model.parameters():
                    param.requires_grad = False
                eeg_model.eval()
                encoder_frozen = True

            phase2_started = True
            patience_counter = 0
            print(f"\n{'='*55}")
            if finetune:
                print(f"Phase 2: Joint training (encoder + {prior_label} prior). "
                      f"Best Phase-1 encoder: epoch {best_encoder_epoch} "
                      f"(val_loss={best_val_loss:.4f}, val_acc={best_val_acc:.4f})")
            else:
                print(f"Phase 2: Encoder frozen, {prior_label} prior only. "
                      f"Best encoder: epoch {best_encoder_epoch} "
                      f"(val_loss={best_val_loss:.4f}, val_acc={best_val_acc:.4f})")
            print(f"{'='*55}\n")

        phase_str = ("Joint" if finetune else f"{prior_label}-Prior") if is_prior_phase else "Encoder-only"

        # 1. Train encoder (Phase 1, or Phase 2 with finetuning)
        train_loss, train_acc = None, None
        loss_kwargs = dict(
            loss_clip_weight=args.loss_clip_weight,
            loss_mse_weight=args.loss_mse_weight,
            loss_norm_mse_weight=args.loss_norm_mse_weight,
            loss_cosine_weight=args.loss_cosine_weight,
            loss_mmd_weight=args.loss_mmd_weight,
            loss_mmd_sigma=args.loss_mmd_sigma,
            loss_rsa_weight=args.loss_rsa_weight,
            rsa_sample_size=args.rsa_sample_size,
            enc_ip_token_weight=args.enc_ip_token_weight,
            enc_ip_proj=_enc_ip_proj,
            enc_ip_clip_weight=args.enc_ip_clip_weight,
            grouped_clip_weight=args.grouped_clip_weight,
            grouped_loss_mode=args.grouped_loss_mode,
        )
        if not is_prior_phase or finetune:
            train_loss, train_acc = train_encoder_epoch(
                sub, eeg_model, train_loader, encoder_optimizer, device,
                img_features_per_class,
                loss_type=args.loss_type, loss_alpha=args.loss_alpha,
                channel_indices=channel_indices,
                loss_kwargs=loss_kwargs,
                consistency_weight=args.consistency_weight,
                consistency_temp=args.consistency_temp,
                partner_map=partner_map,
                full_dataset=full_train_dataset if need_global_indices else None,
                encoder_ema=encoder_ema,
                snr_distill_weight=args.snr_distill_weight if use_snr_distill else 0.0,
                lora_pairs=None,
                enc_dino_weight=args.enc_dino_weight,
                enc_dino_proj=enc_dino_proj,
                dino_feats_per_class=dino_feats_per_class,
                patch_proj=patch_proj,
                img_patch_features_per_class=img_patch_features_per_class,
                img_patch_features_all=img_patch_features_all,
                img_vae_features_per_class=img_vae_features_per_class,
                img_vae_features_all=img_vae_features_all,
                img_extra_cls_per_class=img_extra_cls_per_class,
                img_extra_cls_all=img_extra_cls_all,
                fusion_type=_fusion_type,
                time_window=args.eeg_time_window,
                micro_batch_size=args.micro_batch_size,
                use_batch_subject_ids=args.use_batch_subject_ids,
                disable_subject_token=args.disable_subject_token,
                subject_token_keep_prob=args.train_subject_token_keep_prob,
                brainvit_shared_retrieval_weight=args.brainvit_shared_retrieval_weight,
                brainvit_shared_private_weight=args.brainvit_shared_private_weight,
                brainvit_cross_subject_weight=args.brainvit_cross_subject_weight,
                grouped_signal_average_weight=(
                    args.grouped_signal_average_weight
                ),
                grouped_main_examples_per_group=(
                    args.grouped_examples_per_class
                ),
                grouped_signal_average_examples=(
                    args.grouped_signal_average_examples
                ),
                eeg_concept_average_batcher=eeg_concept_average_batcher,
                eeg_concept_average_examples=(
                    args.eeg_concept_average_examples
                ),
                eeg_concept_average_classes=(
                    args.eeg_concept_average_classes
                ),
                eeg_concept_average_weight=args.eeg_concept_average_weight,
                img_features_all=img_features_all,
            )

        # 2. Phase 2: extract features & train prior
        prior_loss = None
        if is_prior_phase:
            _prior_patch_proj  = patch_proj if _need_proj else None
            _prior_patch_feats = img_patch_features_per_class if ('patch' in _fusion_components) else None
            _prior_patch_all   = img_patch_features_all if ('patch' in _fusion_components) else None
            _prior_vae_feats = img_vae_features_per_class if ('vae' in _fusion_components) else None
            _prior_vae_all   = img_vae_features_all if ('vae' in _fusion_components) else None
            _patch_target_label = f" [fusion={_fusion_type} x0]" if _prior_patch_proj is not None else ""

            if not finetune and not prior_initialized:
                print(f"[Prior] Extracting features for bridge prior{_patch_target_label}...")
                eeg_feats_train, img_feats_train, dino_feats_train = extract_features_ordered(
                    sub, eeg_model, train_loader_ordered, device,
                    channel_indices=channel_indices,
                    lora_pairs=None,
                    dino_feats_per_class=dino_feats_per_class,
                    time_window=args.eeg_time_window,
                    patch_proj=_prior_patch_proj,
                    img_patch_features_per_class=_prior_patch_feats,
                    img_patch_features_all=_prior_patch_all,
                    img_vae_features_per_class=_prior_vae_feats,
                    img_vae_features_all=_prior_vae_all,
                    img_extra_cls_all=img_extra_cls_all,
                    fusion_type=_fusion_type)
                eeg_feats_val, img_feats_val, dino_feats_val = extract_features_ordered(
                    sub, eeg_model, val_loader, device,
                    channel_indices=channel_indices,
                    lora_pairs=None,
                    dino_feats_per_class=dino_feats_per_class,
                    time_window=args.eeg_time_window,
                    patch_proj=_prior_patch_proj,
                    img_patch_features_per_class=_prior_patch_feats,
                    img_patch_features_all=_prior_patch_all,
                    img_vae_features_per_class=_prior_vae_feats,
                    img_vae_features_all=_prior_vae_all,
                    img_extra_cls_all=img_extra_cls_all,
                    fusion_type=_fusion_type)

                # prior_align_image_proj: project both endpoints to IP token space.
                # Bridge does x_t = μ·x0 + μ·x1 + σ·ε, so x0 and x1 must share
                # the same dimensionality.  The network condition c stays in
                # original 1024-D (injected via cross-attn / additive, not
                # interpolated), stored as raw_c_embeddings in the dataset.
                _raw_eeg_train = _raw_eeg_val = None
                if args.prior_align_image_proj and _prior_ip_proj is not None:
                    _raw_eeg_train = eeg_feats_train.clone()
                    _raw_eeg_val = eeg_feats_val.clone()
                    with torch.no_grad():
                        _ip_img_t = _prior_ip_proj(img_feats_train.to(device).float())
                        img_feats_train = _ip_img_t.reshape(_ip_img_t.shape[0], -1).cpu()
                        _ip_img_v = _prior_ip_proj(img_feats_val.to(device).float())
                        img_feats_val = _ip_img_v.reshape(_ip_img_v.shape[0], -1).cpu()
                        _ip_eeg_t = _prior_ip_proj(eeg_feats_train.to(device).float())
                        eeg_feats_train = _ip_eeg_t.reshape(_ip_eeg_t.shape[0], -1).cpu()
                        _ip_eeg_v = _prior_ip_proj(eeg_feats_val.to(device).float())
                        eeg_feats_val = _ip_eeg_v.reshape(_ip_eeg_v.shape[0], -1).cpu()
                    print(f"[prior_align_image_proj] Both endpoints → "
                          f"{_ip_img_t.shape[1]}×{_ip_img_t.shape[2]} = "
                          f"{img_feats_train.shape[1]}-D  "
                          f"(condition stays 1024-D)")

                # Cache features for cascade bridge Phase 3
                eeg_feats_train_cache = eeg_feats_train
                img_feats_train_cache = img_feats_train
                eeg_feats_val_cache   = eeg_feats_val
                img_feats_val_cache   = img_feats_val

                # Normalization: standardize each endpoint independently so
                # both x0 (image) and x1/c (EEG) are ≈ N(0,1) in prior space.
                # Stats computed from train split only.
                # NOTE: cascade_bridge uses effective_prior_type='diffusion' in
                # Phase 2, so we skip normalization for that case (the bridge
                # pipe handles its own normalization in Phase 3).
                _x0_label = ("IP-token-space" if args.prior_align_image_proj
                             else "patch-enhanced" if _prior_patch_proj is not None
                             else "raw CLS")
                if args.prior_type == 'bridge':
                    mean_x0 = img_feats_train.mean(dim=0)
                    std_x0  = img_feats_train.std(dim=0).clamp(min=1e-6)
                    mean_x1 = eeg_feats_train.mean(dim=0)
                    std_x1  = eeg_feats_train.std(dim=0).clamp(min=1e-6)
                    pipe.set_normalization(mean_x0, std_x0, mean_x1, std_x1)
                    _x0n = (img_feats_train - mean_x0) / std_x0
                    _x1n = (eeg_feats_train - mean_x1) / std_x1
                    print(f"[Bridge] Separate normalization set — "
                          f"x0({_x0_label}) std={_x0n.std():.3f}, "
                          f"x1(eeg) std={_x1n.std():.3f}, "
                          f"pair dist={(_x0n - _x1n).norm(dim=1).mean():.3f}")
                elif args.prior_type == 'diffusion':
                    mean_x0 = img_feats_train.mean(dim=0)
                    std_x0  = img_feats_train.std(dim=0).clamp(min=1e-6)
                    mean_c  = eeg_feats_train.mean(dim=0)
                    std_c   = eeg_feats_train.std(dim=0).clamp(min=1e-6)
                    pipe.set_normalization(mean_x0, std_x0, mean_c, std_c)
                    _x0n = (img_feats_train - mean_x0) / std_x0
                    _cn  = (eeg_feats_train - mean_c) / std_c
                    print(f"[Diffusion] Normalization set — "
                          f"x0({_x0_label}) norm={img_feats_train.norm(dim=1).mean():.2f}"
                          f"→{_x0n.norm(dim=1).mean():.2f}, "
                          f"cond norm={eeg_feats_train.norm(dim=1).mean():.2f}"
                          f"→{_cn.norm(dim=1).mean():.2f}")

                prior_dataset = EmbeddingDataset(c_embeddings=eeg_feats_train,
                                                 h_embeddings=img_feats_train,
                                                 dino_embeddings=dino_feats_train,
                                                 raw_c_embeddings=_raw_eeg_train)
                prior_loader = DataLoader(prior_dataset, batch_size=args.prior_batch_size,
                                          shuffle=True, num_workers=0)
                prior_val_dataset = EmbeddingDataset(c_embeddings=eeg_feats_val,
                                                     h_embeddings=img_feats_val,
                                                     dino_embeddings=dino_feats_val,
                                                     raw_c_embeddings=_raw_eeg_val)
                prior_val_loader = DataLoader(prior_val_dataset, batch_size=args.prior_batch_size,
                                              shuffle=False, num_workers=0)
                remaining = args.total_epochs - encoder_only_epochs
                pipe.setup_optimizer(prior_loader, remaining, args.lr_prior)
                prior_initialized = True
            elif finetune:
                eeg_feats_train, img_feats_train, dino_feats_train = extract_features_ordered(
                    sub, eeg_model, train_loader_ordered, device,
                    channel_indices=channel_indices,
                    lora_pairs=None,
                    dino_feats_per_class=dino_feats_per_class,
                    time_window=args.eeg_time_window,
                    patch_proj=_prior_patch_proj,
                    img_patch_features_per_class=_prior_patch_feats,
                    img_patch_features_all=_prior_patch_all,
                    img_vae_features_per_class=_prior_vae_feats,
                    img_vae_features_all=_prior_vae_all,
                    img_extra_cls_all=img_extra_cls_all,
                    fusion_type=_fusion_type)
                eeg_feats_val, img_feats_val, dino_feats_val = extract_features_ordered(
                    sub, eeg_model, val_loader, device,
                    channel_indices=channel_indices,
                    lora_pairs=None,
                    dino_feats_per_class=dino_feats_per_class,
                    time_window=args.eeg_time_window,
                    patch_proj=_prior_patch_proj,
                    img_patch_features_per_class=_prior_patch_feats,
                    img_patch_features_all=_prior_patch_all,
                    img_vae_features_per_class=_prior_vae_feats,
                    img_vae_features_all=_prior_vae_all,
                    img_extra_cls_all=img_extra_cls_all,
                    fusion_type=_fusion_type)

                _raw_eeg_train_ft = _raw_eeg_val_ft = None
                if args.prior_align_image_proj and _prior_ip_proj is not None:
                    _raw_eeg_train_ft = eeg_feats_train.clone()
                    _raw_eeg_val_ft = eeg_feats_val.clone()
                    with torch.no_grad():
                        _ip_t = _prior_ip_proj(img_feats_train.to(device).float())
                        img_feats_train = _ip_t.reshape(_ip_t.shape[0], -1).cpu()
                        _ip_v = _prior_ip_proj(img_feats_val.to(device).float())
                        img_feats_val = _ip_v.reshape(_ip_v.shape[0], -1).cpu()
                        _ip_et = _prior_ip_proj(eeg_feats_train.to(device).float())
                        eeg_feats_train = _ip_et.reshape(_ip_et.shape[0], -1).cpu()
                        _ip_ev = _prior_ip_proj(eeg_feats_val.to(device).float())
                        eeg_feats_val = _ip_ev.reshape(_ip_ev.shape[0], -1).cpu()

                if args.prior_type == 'bridge' and not prior_initialized:
                    mean_x0 = img_feats_train.mean(dim=0)
                    std_x0  = img_feats_train.std(dim=0).clamp(min=1e-6)
                    mean_x1 = eeg_feats_train.mean(dim=0)
                    std_x1  = eeg_feats_train.std(dim=0).clamp(min=1e-6)
                    pipe.set_normalization(mean_x0, std_x0, mean_x1, std_x1)
                    _x0_label = ("IP-token-space" if args.prior_align_image_proj
                                 else "patch-enhanced" if _prior_patch_proj is not None
                                 else "raw CLS")
                    print(f"[Bridge] Normalization set from initial features "
                          f"(x0={_x0_label})")

                prior_dataset = EmbeddingDataset(c_embeddings=eeg_feats_train,
                                                 h_embeddings=img_feats_train,
                                                 dino_embeddings=dino_feats_train,
                                                 raw_c_embeddings=_raw_eeg_train_ft)
                prior_loader = DataLoader(prior_dataset, batch_size=args.prior_batch_size,
                                          shuffle=True, num_workers=0)
                prior_val_dataset = EmbeddingDataset(c_embeddings=eeg_feats_val,
                                                     h_embeddings=img_feats_val,
                                                     dino_embeddings=dino_feats_val,
                                                     raw_c_embeddings=_raw_eeg_val_ft)
                prior_val_loader = DataLoader(prior_val_dataset, batch_size=args.prior_batch_size,
                                              shuffle=False, num_workers=0)
                if not prior_initialized:
                    remaining = args.total_epochs - encoder_only_epochs
                    pipe.setup_optimizer(prior_loader, remaining, args.lr_prior)
                    prior_initialized = True

            for _ in range(args.prior_epochs_per_step):
                prior_loss = pipe.train_one_epoch(prior_loader)

        # 3. Evaluate on VALIDATION set (use EMA weights when available)
        _ema_backup = encoder_ema.store_and_apply(eeg_model) if (
            encoder_ema is not None and not encoder_frozen
        ) else None
        val_loss, val_acc = evaluate_val(
            sub, eeg_model, val_loader, device, img_features_per_class, k=200,
            loss_type=args.loss_type, loss_alpha=args.loss_alpha,
            channel_indices=channel_indices,
            loss_kwargs=loss_kwargs,
            lora_pairs=None,
            patch_proj=patch_proj,
            img_patch_features_per_class=img_patch_features_per_class,
            img_patch_features_all=img_patch_features_all,
            img_vae_features_per_class=img_vae_features_per_class,
            img_vae_features_all=img_vae_features_all,
            img_extra_cls_per_class=img_extra_cls_per_class,
            img_extra_cls_all=img_extra_cls_all,
            fusion_type=_fusion_type,
            time_window=args.eeg_time_window,
            use_batch_subject_ids=args.use_batch_subject_ids,
            disable_subject_token=(
                args.disable_subject_token or args.eval_disable_subject_token
            ),
            signal_average_k=args.validation_signal_average_k)
        if _ema_backup is not None:
            EncoderEMA.restore(eeg_model, _ema_backup)

        prior_val_loss = None
        if is_prior_phase and prior_val_loader is not None:
            prior_val_loss = pipe.eval_loss(prior_val_loader)

        # 4. Logging
        epoch_results = {
            "epoch": epoch + 1, "phase": phase_str, "prior_type": args.prior_type,
            "train_loss": f"{train_loss:.4f}" if train_loss is not None else "N/A",
            "train_acc": f"{train_acc:.4f}" if train_acc is not None else "N/A",
            "val_loss": f"{val_loss:.4f}", "val_acc": f"{val_acc:.4f}",
            "prior_loss": f"{prior_loss:.4f}" if prior_loss is not None else "N/A",
            "prior_val_loss": f"{prior_val_loss:.4f}" if prior_val_loss is not None else "N/A",
        }
        results.append(epoch_results)

        if not is_prior_phase:
            print(f"[{phase_str}] Epoch {epoch+1}/{args.total_epochs} "
                  f"| Train L={train_loss:.4f} A={train_acc:.4f} "
                  f"| Val L={val_loss:.4f} A={val_acc:.4f}")
        elif finetune:
            print(f"[{phase_str}] Epoch {epoch+1}/{args.total_epochs} "
                  f"| Train L={train_loss:.4f} A={train_acc:.4f} "
                  f"| Prior L={prior_loss:.4f} "
                  f"| Prior Val L={prior_val_loss:.4f} "
                  f"| Enc Val L={val_loss:.4f} A={val_acc:.4f}")
        else:
            print(f"[{phase_str}] Epoch {epoch+1}/{args.total_epochs} "
                  f"| Prior L={prior_loss:.4f} "
                  f"| Val L={prior_val_loss:.4f}")

        # 5. Model selection & early stopping
        # --fixed_epochs N: train exactly N epochs and keep the last weights
        # (MindEye2 protocol, final fine-tuning without a validation holdout).
        _me2_fixed = int(args.fixed_epochs or 0)
        if not is_prior_phase:
            if val_loss < best_val_loss or _me2_fixed > 0:
                best_val_loss = val_loss
                best_val_acc = val_acc
                best_encoder_epoch = epoch + 1
                patience_counter = 0
                _save_bk = encoder_ema.store_and_apply(eeg_model) if encoder_ema is not None else None
                if _use_brain_fusion:
                    _bf_sd = {
                        'fusion_proj': eeg_model.fusion_proj.state_dict(),
                        'logit_scale': eeg_model.logit_scale.data,
                        'encoder_names': eeg_model.encoder_names,
                        'brain_encoders': args.brain_encoders,
                        'unfreeze': getattr(args, 'brain_fusion_unfreeze', False),
                    }
                    if getattr(args, 'brain_fusion_unfreeze', False):
                        _bf_sd['encoders'] = eeg_model.encoders.state_dict()
                    torch.save(_bf_sd, os.path.join(encoder_save_dir, 'best.pth'))
                else:
                    torch.save(eeg_model.state_dict(),
                               os.path.join(encoder_save_dir, 'best.pth'))
                if _save_bk is not None:
                    EncoderEMA.restore(eeg_model, _save_bk)
                if patch_proj is not None and not _patch_proj_frozen:
                    torch.save(patch_proj.state_dict(),
                               os.path.join(encoder_save_dir, 'patch_proj.pth'))
                print(f"  ★ New best encoder: val_loss={best_val_loss:.4f} acc={best_val_acc:.4f}" +
                      (" [EMA]" if encoder_ema is not None else ""))
            else:
                patience_counter += 1
        elif finetune:
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_acc = val_acc
                best_encoder_epoch = epoch + 1
                best_prior_epoch = epoch + 1
                patience_counter = 0
                _save_bk = encoder_ema.store_and_apply(eeg_model) if encoder_ema is not None else None
                if _use_brain_fusion:
                    _bf_sd = {
                        'fusion_proj': eeg_model.fusion_proj.state_dict(),
                        'logit_scale': eeg_model.logit_scale.data,
                        'encoder_names': eeg_model.encoder_names,
                        'brain_encoders': args.brain_encoders,
                        'unfreeze': getattr(args, 'brain_fusion_unfreeze', False),
                    }
                    if getattr(args, 'brain_fusion_unfreeze', False):
                        _bf_sd['encoders'] = eeg_model.encoders.state_dict()
                    torch.save(_bf_sd, os.path.join(encoder_save_dir, 'best.pth'))
                else:
                    torch.save(eeg_model.state_dict(),
                               os.path.join(encoder_save_dir, 'best.pth'))
                if _save_bk is not None:
                    EncoderEMA.restore(eeg_model, _save_bk)
                if patch_proj is not None and not _patch_proj_frozen:
                    torch.save(patch_proj.state_dict(),
                               os.path.join(encoder_save_dir, 'patch_proj.pth'))
                save_prior_checkpoint(pipe, os.path.join(prior_save_dir, 'best.pth'), args.prior_type, _ip_proj_meta)
                print(f"  ★ New best joint: val_loss={best_val_loss:.4f} acc={best_val_acc:.4f}" +
                      (" [EMA]" if encoder_ema is not None else ""))
            else:
                patience_counter += 1
        else:
            sel_loss = prior_val_loss if prior_val_loss is not None else prior_loss
            if sel_loss < best_prior_loss:
                best_prior_loss = sel_loss
                best_prior_epoch = epoch + 1
                patience_counter = 0
                save_prior_checkpoint(pipe, os.path.join(prior_save_dir, 'best.pth'), args.prior_type, _ip_proj_meta)
                print(f"  ★ New best prior: val_loss={best_prior_loss:.4f}")
            else:
                patience_counter += 1

        # Periodic checkpoint
        if (epoch + 1) % args.save_interval == 0:
            if is_prior_phase:
                save_prior_checkpoint(pipe, os.path.join(prior_save_dir, f'{epoch+1}.pth'), args.prior_type, _ip_proj_meta)
            if not encoder_frozen:
                _ck_bk = encoder_ema.store_and_apply(eeg_model) if encoder_ema is not None else None
                if _use_brain_fusion:
                    _bf_ck = {
                        'fusion_proj': eeg_model.fusion_proj.state_dict(),
                        'logit_scale': eeg_model.logit_scale.data,
                        'encoder_names': eeg_model.encoder_names,
                        'brain_encoders': args.brain_encoders,
                        'unfreeze': getattr(args, 'brain_fusion_unfreeze', False),
                    }
                    if getattr(args, 'brain_fusion_unfreeze', False):
                        _bf_ck['encoders'] = eeg_model.encoders.state_dict()
                    torch.save(_bf_ck, os.path.join(encoder_save_dir, f'{epoch+1}.pth'))
                else:
                    torch.save(eeg_model.state_dict(),
                               os.path.join(encoder_save_dir, f'{epoch+1}.pth'))
                if _ck_bk is not None:
                    EncoderEMA.restore(eeg_model, _ck_bk)

        # Early stopping
        if _me2_fixed > 0 and not is_prior_phase and epoch + 1 >= _me2_fixed:
            print(f"[fixed epochs] budget reached: {epoch + 1}", flush=True)
            patience_counter = args.patience
        if patience_counter >= args.patience:
            if not is_prior_phase:
                print(f"\n[Early Stop] No encoder improvement for {args.patience} epochs. "
                      f"Best encoder epoch = {best_encoder_epoch}.")
                encoder_done = True
                print("[INFO] Skipping to Phase 2...")
            else:
                phase_name = "joint" if finetune else "prior"
                best_ep = best_encoder_epoch if finetune else best_prior_epoch
                print(f"\n[Early Stop] No {phase_name} improvement for {args.patience} epochs. "
                      f"Best epoch = {best_ep}.")
                break

    # ── Ensure best checkpoints exist ─────────────────────────────────────
    best_prior_path = os.path.join(prior_save_dir, 'best.pth')
    if pipe is not None and not os.path.exists(best_prior_path):
        save_prior_checkpoint(pipe, best_prior_path, effective_prior_type, _ip_proj_meta)

    best_encoder_path = os.path.join(encoder_save_dir, 'best.pth')
    if not os.path.exists(best_encoder_path):
        _fb_bk = encoder_ema.store_and_apply(eeg_model) if encoder_ema is not None else None
        torch.save(eeg_model.state_dict(), best_encoder_path)
        if _fb_bk is not None:
            EncoderEMA.restore(eeg_model, _fb_bk)

    if not resume_skip_loop:
        print(f"\n{'='*55}")
        print(f"Training finished at epoch {epoch+1}  [{prior_label} prior]")
        print(f"Best encoder: epoch {best_encoder_epoch}  val_loss={best_val_loss:.4f}  val_acc={best_val_acc:.4f}")
        print(f"Best prior:   epoch {best_prior_epoch}  prior_val_loss={best_prior_loss:.4f}")
        print(f"  Encoder: {best_encoder_path}")
        print(f"  Prior:   {best_prior_path}")
        print(f"{'='*55}")

    # ══════════════════════════════════════════════════════════════════════
    # BRAIN POST-TRAIN: Freeze vision fusion head, retrain brain encoder
    #
    # After joint training, the vision fusion head may bias the encoder.
    # This phase freezes the trained fusion projector and continues
    # training only the brain encoder against fixed fusion targets.
    # ══════════════════════════════════════════════════════════════════════
    _bpt_active = (getattr(args, 'brain_post_train', False)
                   and patch_proj is not None
                   and not _patch_proj_frozen)

    if _bpt_active and not resume_skip_loop:
        _bpt_epochs = args.brain_post_train_epochs
        _bpt_lr = args.brain_post_train_lr if args.brain_post_train_lr > 0 else args.lr_encoder
        _bpt_patience = args.brain_post_train_patience if args.brain_post_train_patience > 0 else args.patience

        print(f"\n{'='*55}")
        print(f"Brain Post-Train: freeze vision fusion head, retrain encoder")
        print(f"  Epochs:   {_bpt_epochs}")
        print(f"  LR:       {_bpt_lr}")
        print(f"  Patience: {_bpt_patience}")
        print(f"{'='*55}\n")

        # 1. Load best encoder from joint phase
        _bpt_enc_ckpt = load_checkpoint(best_encoder_path, map_location=device,
                                   weights_only=False)
        if _use_brain_fusion:
            eeg_model.fusion_proj.load_state_dict(_bpt_enc_ckpt['fusion_proj'])
            eeg_model.logit_scale.data.copy_(_bpt_enc_ckpt['logit_scale'])
            if _bpt_enc_ckpt.get('unfreeze') and 'encoders' in _bpt_enc_ckpt:
                eeg_model.encoders.load_state_dict(_bpt_enc_ckpt['encoders'])
        else:
            eeg_model.load_state_dict(_bpt_enc_ckpt)
        eeg_model.train()

        # 2. Freeze vision fusion head — save its state first
        patch_proj.eval()
        patch_proj.requires_grad_(False)
        _patch_proj_frozen = True
        print(f"[BPT] Vision fusion head frozen "
              f"({sum(p.numel() for p in patch_proj.parameters()):,} params)")

        # 3. Set up encoder-only optimizer (exclude frozen fusion head)
        if _use_brain_fusion:
            _bf_unfreeze = getattr(args, 'brain_fusion_unfreeze', False)
            _bpt_params = list(eeg_model.all_parameters) if _bf_unfreeze else list(eeg_model.fusion_parameters)
        else:
            _bpt_params = list(eeg_model.parameters())
        _bpt_optimizer = AdamW(_bpt_params, lr=_bpt_lr)

        # 4. Reset encoder EMA if active
        _bpt_ema = EncoderEMA(eeg_model, decay=args.encoder_ema_decay) if args.encoder_ema else None

        # 5. Post-train save directory
        _bpt_save_dir = os.path.join(encoder_save_dir, 'post_train')
        os.makedirs(_bpt_save_dir, exist_ok=True)

        _bpt_best_val_loss = float('inf')
        _bpt_best_val_acc = 0.0
        _bpt_best_epoch = 0
        _bpt_patience_ctr = 0

        for _bpt_ep in range(_bpt_epochs):
            # Train encoder only (fusion head is frozen, already in _enc_params exclusion)
            _bpt_train_loss, _bpt_train_acc = train_encoder_epoch(
                sub, eeg_model, train_loader, _bpt_optimizer, device,
                img_features_per_class,
                loss_type=args.loss_type, loss_alpha=args.loss_alpha,
                channel_indices=channel_indices,
                loss_kwargs=loss_kwargs,
                consistency_weight=args.consistency_weight,
                consistency_temp=args.consistency_temp,
                partner_map=partner_map,
                full_dataset=full_train_dataset if need_global_indices else None,
                encoder_ema=_bpt_ema,
                snr_distill_weight=args.snr_distill_weight if use_snr_distill else 0.0,
                lora_pairs=None,
                enc_dino_weight=args.enc_dino_weight,
                enc_dino_proj=enc_dino_proj,
                dino_feats_per_class=dino_feats_per_class,
                patch_proj=patch_proj,
                img_patch_features_per_class=img_patch_features_per_class,
                img_patch_features_all=img_patch_features_all,
                img_vae_features_per_class=img_vae_features_per_class,
                img_vae_features_all=img_vae_features_all,
                img_extra_cls_per_class=img_extra_cls_per_class,
                img_extra_cls_all=img_extra_cls_all,
                fusion_type=_fusion_type,
                time_window=args.eeg_time_window,
                micro_batch_size=args.micro_batch_size,
                use_batch_subject_ids=args.use_batch_subject_ids,
                disable_subject_token=args.disable_subject_token,
                subject_token_keep_prob=args.train_subject_token_keep_prob,
                brainvit_shared_retrieval_weight=args.brainvit_shared_retrieval_weight,
                brainvit_shared_private_weight=args.brainvit_shared_private_weight,
                brainvit_cross_subject_weight=args.brainvit_cross_subject_weight,
                grouped_signal_average_weight=(
                    args.grouped_signal_average_weight
                ),
                grouped_main_examples_per_group=(
                    args.grouped_examples_per_class
                ),
                grouped_signal_average_examples=(
                    args.grouped_signal_average_examples
                ),
                eeg_concept_average_batcher=eeg_concept_average_batcher,
                eeg_concept_average_examples=(
                    args.eeg_concept_average_examples
                ),
                eeg_concept_average_classes=(
                    args.eeg_concept_average_classes
                ),
                eeg_concept_average_weight=args.eeg_concept_average_weight,
                img_features_all=img_features_all,
            )

            # Validate (use EMA weights when available)
            _bpt_ema_bk = _bpt_ema.store_and_apply(eeg_model) if (
                _bpt_ema is not None) else None
            _bpt_val_loss, _bpt_val_acc = evaluate_val(
                sub, eeg_model, val_loader, device, img_features_per_class, k=200,
                loss_type=args.loss_type, loss_alpha=args.loss_alpha,
                channel_indices=channel_indices,
                loss_kwargs=loss_kwargs,
                lora_pairs=None,
                patch_proj=patch_proj,
                img_patch_features_per_class=img_patch_features_per_class,
                img_patch_features_all=img_patch_features_all,
                img_vae_features_per_class=img_vae_features_per_class,
                img_vae_features_all=img_vae_features_all,
                img_extra_cls_per_class=img_extra_cls_per_class,
                img_extra_cls_all=img_extra_cls_all,
                fusion_type=_fusion_type,
                time_window=args.eeg_time_window,
                use_batch_subject_ids=args.use_batch_subject_ids,
                disable_subject_token=(
                    args.disable_subject_token or args.eval_disable_subject_token
                ),
                signal_average_k=args.validation_signal_average_k)
            if _bpt_ema_bk is not None:
                EncoderEMA.restore(eeg_model, _bpt_ema_bk)

            print(f"[BPT] Epoch {_bpt_ep+1}/{_bpt_epochs} "
                  f"| Train L={_bpt_train_loss:.4f} A={_bpt_train_acc:.4f} "
                  f"| Val L={_bpt_val_loss:.4f} A={_bpt_val_acc:.4f}")

            # Model selection
            if _bpt_val_loss < _bpt_best_val_loss:
                _bpt_best_val_loss = _bpt_val_loss
                _bpt_best_val_acc = _bpt_val_acc
                _bpt_best_epoch = _bpt_ep + 1
                _bpt_patience_ctr = 0
                _bpt_save_bk = _bpt_ema.store_and_apply(eeg_model) if _bpt_ema is not None else None
                if _use_brain_fusion:
                    _bpt_sd = {
                        'fusion_proj': eeg_model.fusion_proj.state_dict(),
                        'logit_scale': eeg_model.logit_scale.data,
                        'encoder_names': eeg_model.encoder_names,
                        'brain_encoders': args.brain_encoders,
                        'unfreeze': getattr(args, 'brain_fusion_unfreeze', False),
                    }
                    if getattr(args, 'brain_fusion_unfreeze', False):
                        _bpt_sd['encoders'] = eeg_model.encoders.state_dict()
                    torch.save(_bpt_sd, os.path.join(_bpt_save_dir, 'best.pth'))
                else:
                    torch.save(eeg_model.state_dict(),
                               os.path.join(_bpt_save_dir, 'best.pth'))
                if _bpt_save_bk is not None:
                    EncoderEMA.restore(eeg_model, _bpt_save_bk)
                print(f"  ★ New best post-train encoder: "
                      f"val_loss={_bpt_best_val_loss:.4f} acc={_bpt_best_val_acc:.4f}"
                      + (" [EMA]" if _bpt_ema is not None else ""))
            else:
                _bpt_patience_ctr += 1

            if _bpt_patience_ctr >= _bpt_patience:
                print(f"\n[BPT Early Stop] No improvement for {_bpt_patience} epochs. "
                      f"Best epoch = {_bpt_best_epoch}.")
                break

        # Update best_encoder_path to point to the post-trained checkpoint
        _bpt_best_path = os.path.join(_bpt_save_dir, 'best.pth')
        if os.path.exists(_bpt_best_path):
            best_encoder_path = _bpt_best_path
            best_encoder_epoch = _bpt_best_epoch
            best_val_loss = _bpt_best_val_loss
            best_val_acc = _bpt_best_val_acc
            print(f"\n{'='*55}")
            print(f"Brain Post-Train complete")
            print(f"  Best epoch:  {_bpt_best_epoch}")
            print(f"  Val loss:    {_bpt_best_val_loss:.4f}")
            print(f"  Val acc:     {_bpt_best_val_acc:.4f}")
            print(f"  Encoder:     {best_encoder_path}")
            print(f"  Fusion head: {os.path.join(encoder_save_dir, 'patch_proj.pth')} [frozen]")
            print(f"{'='*55}")
        else:
            print("[BPT WARN] No post-train checkpoint saved — using joint-phase encoder.")

    # ══════════════════════════════════════════════════════════════════════
    # PHASE 3: Cascade Bridge refinement
    # Only executed when --prior_type cascade_bridge is selected.
    # Freezes encoder + diffusion prior, then trains a Schrödinger Bridge
    # that maps (diffusion_output → real_image_CLIP) in CLIP space where
    # the pair distance is much smaller than (EEG → image).
    # ══════════════════════════════════════════════════════════════════════
    cascade_prior_path = None
    if args.prior_type == 'cascade_bridge':
        print(f"\n{'='*55}")
        print(f"Phase 3: Cascade Bridge Refinement")
        print(f"  Frozen : encoder (epoch {best_encoder_epoch}) + "
              f"diffusion prior (epoch {best_prior_epoch})")
        print(f"{'='*55}\n")

        # Reload best diffusion prior checkpoint
        load_prior_checkpoint(pipe, best_prior_path, 'diffusion', device)
        pipe.diffusion_prior.eval()

        # ── Ensure we have feature caches (non-finetune path) ─────────────
        if eeg_feats_train_cache is None:
            print("[Cascade] Features not cached — extracting from best encoder...")
            eeg_model.load_state_dict(load_checkpoint(best_encoder_path, map_location=device))
            eeg_model.eval()
            _cas_patch_proj  = patch_proj if _fusion_type not in ('pure_cls', 'concat_vae') else None
            _cas_patch_feats = img_patch_features_per_class if ('patch' in _fusion_components) else None
            _cas_patch_all   = img_patch_features_all if ('patch' in _fusion_components) else None
            _cas_vae_feats = img_vae_features_per_class if ('vae' in _fusion_components) else None
            _cas_vae_all   = img_vae_features_all if ('vae' in _fusion_components) else None
            eeg_feats_train_cache, img_feats_train_cache, _ = extract_features_ordered(
                sub, eeg_model, train_loader_ordered, device,
                channel_indices=channel_indices,
                time_window=args.eeg_time_window,
                patch_proj=_cas_patch_proj,
                img_patch_features_per_class=_cas_patch_feats,
                img_patch_features_all=_cas_patch_all,
                img_vae_features_per_class=_cas_vae_feats,
                img_vae_features_all=_cas_vae_all,
                img_extra_cls_all=img_extra_cls_all,
                fusion_type=_fusion_type)
            eeg_feats_val_cache, img_feats_val_cache, _ = extract_features_ordered(
                sub, eeg_model, val_loader, device,
                channel_indices=channel_indices,
                time_window=args.eeg_time_window,
                patch_proj=_cas_patch_proj,
                img_patch_features_per_class=_cas_patch_feats,
                img_patch_features_all=_cas_patch_all,
                img_vae_features_per_class=_cas_vae_feats,
                img_vae_features_all=_cas_vae_all,
                img_extra_cls_all=img_extra_cls_all,
                fusion_type=_fusion_type)

        eeg_feats_train = eeg_feats_train_cache
        img_feats_train = img_feats_train_cache
        eeg_feats_val   = eeg_feats_val_cache
        img_feats_val   = img_feats_val_cache

        # ── Pre-compute diffusion outputs ──────────────────────────────────
        print(f"[Cascade] Pre-computing diffusion outputs for training data "
              f"({len(eeg_feats_train)} samples, {args.cascade_prior_steps} steps)...")
        diff_feats_train = generate_diffusion_outputs(
            pipe, eeg_feats_train, device,
            batch_size=args.prior_batch_size,
            num_steps=args.cascade_prior_steps,
            guidance_scale=args.guidance_scale,
        )
        print(f"[Cascade] Pre-computing diffusion outputs for validation data "
              f"({len(eeg_feats_val)} samples)...")
        diff_feats_val = generate_diffusion_outputs(
            pipe, eeg_feats_val, device,
            batch_size=args.prior_batch_size,
            num_steps=args.cascade_prior_steps,
            guidance_scale=args.guidance_scale,
        )

        # ── Compute normalization stats ────────────────────────────────────
        # Unified CLIP-space normalization: x0 (real CLIP) and x1 (diffusion
        # output) share the SAME mean/std from real image CLIP embeddings.
        # This preserves relative proximity — diffusion output is already
        # close to real CLIP in absolute position; independent normalization
        # would destroy that advantage by centering each to zero separately.
        mean_clip = img_feats_train.mean(dim=0)
        std_clip  = img_feats_train.std(dim=0).clamp(min=1e-6)
        mean_eeg  = eeg_feats_train.mean(dim=0)
        std_eeg   = eeg_feats_train.std(dim=0).clamp(min=1e-6)

        # ── Pair distance diagnostics ─────────────────────────────────────
        # Raw-space distances (no normalization at all)
        raw_diff2real = (img_feats_train - diff_feats_train).norm(dim=1).mean()
        raw_eeg2real  = (img_feats_train - eeg_feats_train).norm(dim=1).mean()

        # Unified CLIP-normalized distances (both use real CLIP stats)
        _x0u = (img_feats_train  - mean_clip) / std_clip
        _x1u = (diff_feats_train - mean_clip) / std_clip   # SAME stats
        _eegu = (eeg_feats_train - mean_clip) / std_clip    # for comparison
        unified_diff2real = (_x0u - _x1u).norm(dim=1).mean()
        unified_eeg2real  = (_x0u - _eegu).norm(dim=1).mean()

        print(f"[Cascade] ── Pair distance diagnostics ──")
        print(f"  Raw space      diffusion→real: {raw_diff2real:.3f}   "
              f"EEG→real: {raw_eeg2real:.3f}   "
              f"advantage: {raw_eeg2real/raw_diff2real:.1f}×")
        print(f"  Unified CLIP   diffusion→real: {unified_diff2real:.3f}   "
              f"EEG→real: {unified_eeg2real:.3f}   "
              f"advantage: {unified_eeg2real/unified_diff2real:.1f}×")
        print(f"  x1 (diff out) in unified space: "
              f"mean_offset={(_x1u.mean(0) - _x0u.mean(0)).norm():.3f}, "
              f"std_ratio={diff_feats_train.std(0).mean()/img_feats_train.std(0).mean():.3f}")

        # ── Build cascade bridge ───────────────────────────────────────────
        cascade_save_dir = os.path.join(
            args.model_save_dir, 'prior_cascade_bridge', args.model_arch, sub, current_time
        )
        os.makedirs(cascade_save_dir, exist_ok=True)

        cascade_pipe = build_cascade_bridge(
            diffusion_pipe=pipe,
            prior_arch=args.prior_arch,
            use_ema=args.use_ema,
            ema_decay=args.ema_decay,
            cond_dim=1024,
            dropout=args.prior_dropout,
            device=device,
            interval=args.bridge_interval,
            beta_max=args.bridge_beta_max,
            ot_ode=args.bridge_ot_ode,
            x1_noise_std=args.x1_noise_std,
            bridge_guidance_scale=args.cascade_bridge_guidance_scale,
        )
        n_cascade_params = sum(p.numel() for p in cascade_pipe.diffusion_prior.parameters())
        print(f"[Cascade] Bridge refinement network: {n_cascade_params/1e6:.1f}M params")

        cascade_pipe.set_normalization(
            mean_clip=mean_clip, std_clip=std_clip,
            mean_c=mean_eeg,     std_c=std_eeg,
        )
        print(f"[Cascade] Unified CLIP normalization set — "
              f"x0 std≈1.000, x1 std≈{_x1u.std():.3f}")

        # ── Cascade dataset & loader ───────────────────────────────────────
        cascade_train_ds = CascadeEmbeddingDataset(
            c_embeddings=eeg_feats_train,
            h_embeddings=img_feats_train,
            diff_embeddings=diff_feats_train,
        )
        cascade_val_ds = CascadeEmbeddingDataset(
            c_embeddings=eeg_feats_val,
            h_embeddings=img_feats_val,
            diff_embeddings=diff_feats_val,
        )
        cascade_loader = DataLoader(
            cascade_train_ds, batch_size=args.prior_batch_size,
            shuffle=True, num_workers=0
        )
        cascade_val_loader = DataLoader(
            cascade_val_ds, batch_size=args.prior_batch_size,
            shuffle=False, num_workers=0
        )

        cascade_pipe.setup_optimizer(
            cascade_loader, args.cascade_bridge_epochs, args.lr_prior
        )

        # ── Cascade training loop ──────────────────────────────────────────
        best_cascade_loss  = float('inf')
        best_cascade_epoch = 0
        cascade_patience   = 0

        for cas_ep in range(args.cascade_bridge_epochs):
            c_loss     = cascade_pipe.train_one_epoch(cascade_loader)
            c_val_loss = cascade_pipe.eval_loss(cascade_val_loader)

            print(f"[CASCADE] Epoch {cas_ep+1}/{args.cascade_bridge_epochs} "
                  f"| Loss={c_loss:.4f} | Val={c_val_loss:.4f}")

            if c_val_loss < best_cascade_loss:
                best_cascade_loss  = c_val_loss
                best_cascade_epoch = cas_ep + 1
                cascade_patience   = 0
                _cascade_best = os.path.join(cascade_save_dir, 'best.pth')
                save_cascade_checkpoint(cascade_pipe, _cascade_best)
                print(f"  ★ New best cascade: val_loss={best_cascade_loss:.4f}")
            else:
                cascade_patience += 1

            if cascade_patience >= args.patience:
                print(f"\n[Early Stop] No cascade improvement for {args.patience} epochs. "
                      f"Best cascade epoch = {best_cascade_epoch}.")
                break

        cascade_prior_path = os.path.join(cascade_save_dir, 'best.pth')
        if not os.path.exists(cascade_prior_path):
            save_cascade_checkpoint(cascade_pipe, cascade_prior_path)

        print(f"\n{'='*55}")
        print(f"Cascade Bridge training done.")
        print(f"  Best epoch : {best_cascade_epoch}  val_loss={best_cascade_loss:.4f}")
        print(f"  Checkpoint : {cascade_prior_path}")
        print(f"{'='*55}")

    # ══════════════════════════════════════════════════════════════════════
    # STAGE 2: HyperNetwork Training (episodic support/query sampling)
    #
    # After Stage 1 (and optional post-train / cascade), freeze the base
    # encoder and train the HyperNetwork to generate per-subject LoRA
    # weights from a support set of EEG trials.  Each mini-batch samples
    # one subject, splits its trials into support/query, and optimises a
    # contrastive loss between LoRA-adapted EEG embeddings and CLIP image
    # features.
    #
    # Prerequisites:
    #   - --use_hypernetwork flag (builds ATMSwithLoRA / ATMSv2withLoRA)
    #   - Multiple training subjects (LOSO mode)
    #   - Data tensor accessible (not deleted by xsub_trial_pool)
    # ══════════════════════════════════════════════════════════════════════
    _hypernet_eligible = (
        args.use_hypernetwork
        and hasattr(eeg_model, 'hypernet')
        and not _use_brain_fusion
        and n_train_subs > 1
    )
    _hn_save_dir_check = os.path.join(encoder_save_dir, 'hypernet')
    _hn_best_path_check = os.path.join(_hn_save_dir_check, 'best.pth')
    if _hypernet_eligible and os.path.exists(_hn_best_path_check) and not args.force_hypernet:
        print(f"\n[Stage2] HyperNet checkpoint already exists: {_hn_best_path_check}")
        print(f"[Stage2] Skipping Stage 2 — loading existing checkpoint.")
        best_encoder_path = _hn_best_path_check
        _hypernet_eligible = False
    _hn_data = getattr(full_train_dataset, 'data', None)
    if _hypernet_eligible and _hn_data is None:
        print("[Stage2 WARN] HyperNetwork Stage 2 requires full_train_dataset.data "
              "but xsub_trial_pool deleted it.  Skipping Stage 2.")
        _hypernet_eligible = False

    if _hypernet_eligible:
        _hn_epochs   = args.hypernet_epochs
        _hn_lr       = args.hypernet_lr
        _hn_patience = args.hypernet_patience if args.hypernet_patience > 0 else args.patience
        _hn_support_k = args.hypernet_support_k
        _hn_qry_batch = args.hypernet_query_batch if args.hypernet_query_batch > 0 else args.batch_size

        print(f"\n{'='*55}")
        print(f"Stage 2: HyperNetwork Training (episodic)")
        print(f"  Epochs:       {_hn_epochs}")
        print(f"  LR:           {_hn_lr}")
        print(f"  Patience:     {_hn_patience}")
        print(f"  Support k:    {_hn_support_k}")
        print(f"  Query batch:  {_hn_qry_batch}")
        print(f"  Subjects:     {n_train_subs}")
        print(f"{'='*55}\n")

        # 1. Load best encoder checkpoint
        _hn_ckpt = load_checkpoint(best_encoder_path, map_location=device,
                              weights_only=False)
        if isinstance(_hn_ckpt, dict) and 'fusion_proj' in _hn_ckpt:
            print("[Stage2 WARN] best_encoder_path is a brain-fusion checkpoint — "
                  "Stage 2 is not supported for brain-fusion models.  Skipping.")
        else:
            eeg_model.load_state_dict(_hn_ckpt)

            # 1b. Load best patch_proj (fusion projector) checkpoint
            _hn_pp_path = os.path.join(encoder_save_dir, 'patch_proj.pth')
            if patch_proj is not None and os.path.exists(_hn_pp_path):
                patch_proj.load_state_dict(
                    load_checkpoint(_hn_pp_path, map_location=device, weights_only=True))
                patch_proj.eval()

            # 2. Freeze everything except hypernet
            for name, param in eeg_model.named_parameters():
                param.requires_grad = 'hypernet' in name
            _hn_trainable = sum(p.numel() for p in eeg_model.parameters()
                                if p.requires_grad)
            _hn_frozen    = sum(p.numel() for p in eeg_model.parameters()
                                if not p.requires_grad)
            print(f"[Stage2] Trainable: {_hn_trainable:,} params (HyperNetwork)")
            print(f"[Stage2] Frozen:    {_hn_frozen:,} params (Base Encoder)")

            # 3. Build per-subject train/val index arrays
            #
            # Stage 1 DataLoader applies MixAvgReps (k=T, averaging all 4 trials
            # per condition) so the encoder was trained on averaged data.  Stage 2
            # indexes self.data directly, bypassing __getitem__.  We must
            # pre-average to match the encoder's expected input distribution;
            # otherwise single-trial noise drops accuracy to random.
            _T = full_train_dataset.trials_per_condition   # 4
            _use_avg = getattr(full_train_dataset, 'mix_avg_repetitions', False)
            if _use_avg:
                _n_cond = _hn_data.shape[0] // _T
                _hn_data = _hn_data.view(
                    _n_cond, _T, *_hn_data.shape[1:]).mean(dim=1)
                _hn_labels = full_train_dataset.labels[::_T]
                _spb = _N_CLASSES * _N_COND_PER_CLASS
                _s_train_raw, _s_val_raw = stratified_condition_split(
                    n_classes=_N_CLASSES, conditions_per_class=_N_COND_PER_CLASS,
                    trials_per_condition=_TRIALS_PER_COND, val_ratio=args.val_ratio,
                    seed=validation_split_seed(args.seed))
                _s_train = sorted(set(i // _T for i in _s_train_raw))
                _s_val   = sorted(set(i // _T for i in _s_val_raw))
                print(f"[Stage2] Pre-averaged data: {_n_cond} conditions "
                      f"(×{_T} trials → mean), tensor {tuple(_hn_data.shape)}")
            else:
                _spb = _SPB
                _s_train, _s_val = stratified_condition_split(
                    n_classes=_N_CLASSES, conditions_per_class=_N_COND_PER_CLASS,
                    trials_per_condition=_TRIALS_PER_COND, val_ratio=args.val_ratio,
                    seed=validation_split_seed(args.seed))
            _hn_per_subj_train = [
                torch.tensor([i + s * _spb for i in _s_train], dtype=torch.long)
                for s in range(n_train_subs)
            ]
            _hn_per_subj_val = [
                torch.tensor([i + s * _spb for i in _s_val], dtype=torch.long)
                for s in range(n_train_subs)
            ]

            # 4. Optimizer (hypernet params only)
            _hn_params = [p for p in eeg_model.parameters() if p.requires_grad]
            _hn_optimizer = AdamW(_hn_params, lr=_hn_lr)

            # 4b. Pre-compute fusion-enhanced image features
            #
            # Stage 1 trains the encoder to match fusion-projected targets
            # (patch_proj(CLIP, mae=, dinov2l=, dfn=…)) — NOT raw CLIP.
            # Stage 2 must use the same enhanced features; otherwise the
            # contrastive loss targets live in a different space.
            if patch_proj is not None and _need_proj:
                patch_proj.eval()
                from bha.models.encoders.atms import parse_fusion_components as _pfc
                _hn_fcomps = _pfc(_fusion_type)
                with torch.no_grad():
                    _fwd_all = {}
                    for _sn, _ext_all in img_extra_cls_all.items():
                        if _sn in _hn_fcomps:
                            _fwd_all[_sn] = _ext_all.to(device).float()
                    _cls_in = img_features_all.to(device).float()
                    if '_proj_cls_intermediate' in img_extra_cls_all:
                        _cls_in = img_extra_cls_all['_proj_cls_intermediate'].to(device).float()
                    _hn_img_all = patch_proj(_cls_in, **_fwd_all).cpu()
                print(f"[Stage2] Fusion-enhanced image features: {tuple(_hn_img_all.shape)}")
            else:
                _hn_img_all = img_features_all

            # 5. Save directory
            _hn_save_dir = os.path.join(encoder_save_dir, 'hypernet')
            os.makedirs(_hn_save_dir, exist_ok=True)

            _hn_episodes = max(1, len(train_indices) // _hn_qry_batch)
            _hn_best_val_loss = float('inf')
            _hn_best_val_acc  = 0.0
            _hn_best_epoch    = 0
            _hn_patience_ctr  = 0

            _hn_subject_id = extract_id_from_string(sub)

            # 6. Training loop
            for _hn_ep in range(_hn_epochs):
                _hn_tr_loss, _hn_tr_acc = train_hypernet_epoch(
                    eeg_model, _hn_data, _hn_labels,
                    _hn_per_subj_train, _hn_img_all,
                    _hn_optimizer, device,
                    subject_id=_hn_subject_id,
                    samples_per_block=_spb,
                    support_k=_hn_support_k,
                    query_batch=_hn_qry_batch,
                    channel_indices=channel_indices,
                    time_window=args.eeg_time_window,
                    episodes_per_epoch=_hn_episodes,
                )
                _hn_vl_loss, _hn_vl_acc = evaluate_hypernet_val(
                    eeg_model, _hn_data, _hn_labels,
                    _hn_per_subj_train, _hn_per_subj_val,
                    _hn_img_all, device,
                    subject_id=_hn_subject_id,
                    samples_per_block=_spb,
                    support_k=_hn_support_k,
                    channel_indices=channel_indices,
                    time_window=args.eeg_time_window,
                    seed=args.seed,
                )
                print(f"[Stage2] Epoch {_hn_ep+1}/{_hn_epochs} "
                      f"| Train L={_hn_tr_loss:.4f} A={_hn_tr_acc:.4f} "
                      f"| Val L={_hn_vl_loss:.4f} A={_hn_vl_acc:.4f}")

                if _hn_vl_loss < _hn_best_val_loss:
                    _hn_best_val_loss = _hn_vl_loss
                    _hn_best_val_acc  = _hn_vl_acc
                    _hn_best_epoch    = _hn_ep + 1
                    _hn_patience_ctr  = 0
                    torch.save(eeg_model.state_dict(),
                               os.path.join(_hn_save_dir, 'best.pth'))
                    print(f"  ★ New best HyperNet: "
                          f"val_loss={_hn_best_val_loss:.4f} "
                          f"acc={_hn_best_val_acc:.4f}")
                else:
                    _hn_patience_ctr += 1

                if _hn_patience_ctr >= _hn_patience:
                    print(f"\n[Stage2 Early Stop] No improvement for "
                          f"{_hn_patience} epochs. Best = {_hn_best_epoch}.")
                    break

            _hn_best_path = os.path.join(_hn_save_dir, 'best.pth')
            if not os.path.exists(_hn_best_path):
                torch.save(eeg_model.state_dict(), _hn_best_path)

            best_encoder_path = _hn_best_path
            print(f"\n{'='*55}")
            print(f"Stage 2 complete")
            print(f"  Best epoch:  {_hn_best_epoch}")
            print(f"  Val loss:    {_hn_best_val_loss:.4f}")
            print(f"  Val acc:     {_hn_best_val_acc:.4f}")
            print(f"  Encoder:     {best_encoder_path}")
            print(f"{'='*55}")

    # ── Save training log ─────────────────────────────────────────────────
    if results:
        results_file = os.path.join(results_dir, 'training_log.csv')
        with open(results_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print(f"Training log: {results_file}")
    else:
        print(f"[RESUME] No new training epochs — skipped training log.")

    # ── Write paths info for the evaluation script ────────────────────────
    # For cascade_bridge:
    #   prior_path          = cascade bridge refinement checkpoint
    #   diffusion_prior_path = Phase 2 diffusion prior checkpoint
    # For diffusion / bridge:
    #   prior_path          = the trained prior checkpoint
    info_path = os.path.join(results_dir, 'paths_info.txt')
    with open(info_path, 'w') as f:
        f.write(f"encoder_path={best_encoder_path}\n")
        if args.prior_type == 'cascade_bridge' and cascade_prior_path:
            f.write(f"prior_path={cascade_prior_path}\n")
            f.write(f"diffusion_prior_path={best_prior_path}\n")
        else:
            f.write(f"prior_path={best_prior_path}\n")
        # Fusion projector (saved alongside encoder for any enhance mode)
        _patch_proj_path = os.path.join(encoder_save_dir, 'patch_proj.pth')
        _fpt_proj_path = os.path.join(args.model_save_dir, 'fusion_pretrained', 'fusion_proj.pth')
        if _fusion_type not in ('pure_cls', 'concat_vae'):
            if os.path.exists(_patch_proj_path):
                f.write(f"patch_proj_path={_patch_proj_path}\n")
            elif os.path.exists(_fpt_proj_path):
                f.write(f"patch_proj_path={_fpt_proj_path}\n")
        f.write(f"bottleneck_dim={args.bottleneck_dim}\n")
        f.write(f"model_arch={args.model_arch}\n")
        if args.model_arch in {'brainvit', 'brainvit_patch2d'}:
            f.write(f"brainvit_k={args.brainvit_k}\n")
            f.write(
                "brainvit_transformer_layers="
                f"{args.brainvit_transformer_layers}\n"
            )
            f.write(
                "brainvit_train_visual_probability="
                f"{args.brainvit_train_visual_probability}\n"
            )
            f.write(f"brainvit_model_dim={args.brainvit_model_dim}\n")
            f.write(f"brainvit_ff_dim={args.brainvit_ff_dim}\n")
            f.write(
                f"brainvit_transformer_heads={args.brainvit_transformer_heads}\n"
            )
        if args.model_arch == 'brainvit':
            f.write(f"brainvit_readout={args.brainvit_readout}\n")
            f.write(
                'brainvit_electrode_position_encoding='
                f'{args.brainvit_electrode_position_encoding}\n'
            )
            f.write(
                'brainvit_temporal_position_encoding='
                f'{args.brainvit_temporal_position_encoding}\n'
            )
            f.write(f"brainvit_private_rank={args.brainvit_private_rank}\n")
            f.write(f"brainvit_private_scale={args.brainvit_private_scale}\n")
            f.write(
                "brainvit_shared_retrieval_weight="
                f"{args.brainvit_shared_retrieval_weight}\n"
            )
            f.write(
                "brainvit_shared_private_weight="
                f"{args.brainvit_shared_private_weight}\n"
            )
            f.write(
                "brainvit_cross_subject_weight="
                f"{args.brainvit_cross_subject_weight}\n"
            )
        if args.model_arch == 'brainvit_patch2d':
            f.write("brainvit_absolute_electrode_id_embedding=true\n")
            f.write("brainvit_absolute_time_patch_embedding=true\n")
            f.write(
                "brainvit_patch_position_encoding="
                f"{args.brainvit_patch_position_encoding}\n"
            )
            f.write(
                "brainvit_patch_axial_order="
                f"{args.brainvit_patch_axial_order}\n"
            )
            f.write(f"brainvit_patch_size_t={args.brainvit_patch_size_t}\n")
            f.write(
                f"brainvit_patch_signal_gain={args.brainvit_patch_signal_gain}\n"
            )
            f.write(
                "brainvit_temporal_summary_queries="
                f"{args.brainvit_temporal_summary_queries}\n"
            )
            f.write(
                "brainvit_spatial_rope_source="
                f"{args.brainvit_spatial_rope_source}\n"
            )
            f.write(
                f"brainvit_patch_dropout={args.brainvit_patch_dropout}\n"
            )
            f.write(
                f"brainvit_patch_precision={args.brainvit_patch_precision}\n"
            )
        if args.model_arch == 'atms_v2':
            f.write("atms_v2_ablation=" +
                    os.environ.get("ATMS_V2_ABLATION", "") + "\n")
            if os.environ.get("ATMS_RESAMPLER_K", ""):
                f.write("atms_resampler_k=" +
                        os.environ["ATMS_RESAMPLER_K"] + "\n")
        if args.model_arch == 'dha':
            f.write("dha_patch_size=" +
                    " ".join(str(v) for v in args.dha_patch_size) + "\n")
            if args.dha_post_spatial_only and args.dha_concat_pool:
                _dha_readout = "concat_cls_post_spatial_only"
            elif args.dha_post_spatial_only:
                _dha_readout = "post_spatial_only"
            elif args.dha_post_bha_conv and args.dha_concat_pool:
                _dha_readout = "concat_cls_post_bha_conv"
            elif args.dha_post_bha_conv:
                _dha_readout = "post_bha_conv"
            elif args.dha_concat_pool:
                _dha_readout = "concat_cls_patch_mean"
            elif args.dha_gated_pool:
                _dha_readout = "cls+gated_patch_mean"
            else:
                _dha_readout = "cls"
            f.write(f"dha_readout={_dha_readout}\n")
            f.write(f"dha_patch_embedding={args.dha_patch_embedding}\n")
            f.write(f"dha_mantis_kernel_size={args.dha_mantis_kernel_size}\n")
            f.write(f"dha_mantis_scalar_dim={args.dha_mantis_scalar_dim}\n")
            f.write(f"dha_mantis_branch_dim={args.dha_mantis_branch_dim}\n")
            f.write(f"dha_embed_dim={args.dha_embed_dim}\n")
            f.write(f"dha_depth={args.dha_depth}\n")
            f.write(f"dha_num_heads={args.dha_num_heads}\n")
            f.write(f"dha_mlp_ratio={args.dha_mlp_ratio}\n")
            f.write(f"dha_dropout={args.dha_dropout}\n")
            f.write(f"dha_attention_dropout={args.dha_attention_dropout}\n")
            f.write(f"dha_local_mixer={args.dha_local_mixer}\n")
            f.write(f"dha_local_mixer_ratio={args.dha_local_mixer_ratio}\n")
            f.write(f"dha_gated_pool={args.dha_gated_pool}\n")
            f.write(f"dha_concat_pool={args.dha_concat_pool}\n")
            f.write(f"dha_post_bha_conv={args.dha_post_bha_conv}\n")
            f.write(
                f"dha_post_spatial_only={args.dha_post_spatial_only}\n"
            )
        if args.model_arch == 'time_separate_decoding':
            f.write(f"tsd_spatial_dim={args.tsd_spatial_dim}\n")
            f.write(
                f"tsd_spatial_kernel_size={args.tsd_spatial_kernel_size}\n"
            )
            f.write(f"tsd_dropout={args.tsd_dropout}\n")
            f.write(f"tsd_time_chunk_size={args.tsd_time_chunk_size}\n")
        f.write(f"prior_type={args.prior_type}\n")
        f.write(f"prior_arch={args.prior_arch}\n")
        f.write(f"use_ema={args.use_ema}\n")
        f.write(f"ema_decay={args.ema_decay}\n")
        f.write(f"subject={sub}\n")
        f.write(f"loso_mode={loso_mode}\n")
        f.write(f"use_batch_subject_ids={args.use_batch_subject_ids}\n")
        f.write(f"disable_subject_token={args.disable_subject_token}\n")
        f.write(
            f"train_subject_token_keep_prob="
            f"{args.train_subject_token_keep_prob}\n"
        )
        f.write(
            f"eval_disable_subject_token="
            f"{args.eval_disable_subject_token}\n"
        )
        if loso_mode:
            f.write(f"train_subjects={','.join(train_subjects_list)}\n")
            f.write(f"inner_val_subject={inner_val_subject}\n")
        f.write(f"timestamp={current_time}\n")
        f.write(f"best_encoder_epoch={best_encoder_epoch}\n")
        f.write(f"best_val_loss={best_val_loss:.4f}\n")
        f.write(f"best_val_acc={best_val_acc:.4f}\n")
        f.write(f"best_prior_epoch={best_prior_epoch}\n")
        f.write(f"best_prior_loss={best_prior_loss:.4f}\n")
        f.write(f"loss_type={args.loss_type}\n")
        f.write(f"loss_alpha={args.loss_alpha}\n")
        f.write(f"initial_encoder_path={args.initial_encoder_path}\n")
        f.write(
            f"grouped_examples_per_class={args.grouped_examples_per_class}\n"
        )
        f.write(
            f"grouped_classes_per_batch={args.grouped_classes_per_batch}\n"
        )
        f.write(f"grouped_clip_weight={args.grouped_clip_weight}\n")
        f.write(f"grouped_loss_mode={args.grouped_loss_mode}\n")
        f.write(
            "grouped_signal_average_weight="
            f"{args.grouped_signal_average_weight}\n"
        )
        f.write(
            "grouped_signal_average_examples="
            f"{args.grouped_signal_average_examples}\n"
        )
        f.write(f"grouped_rounds_per_epoch={args.grouped_rounds_per_epoch}\n")
        f.write(f"loss_clip_weight={args.loss_clip_weight}\n")
        f.write(f"loss_mse_weight={args.loss_mse_weight}\n")
        f.write(f"loss_norm_mse_weight={args.loss_norm_mse_weight}\n")
        f.write(f"loss_cosine_weight={args.loss_cosine_weight}\n")
        f.write(f"loss_mmd_weight={args.loss_mmd_weight}\n")
        f.write(f"loss_mmd_sigma={args.loss_mmd_sigma}\n")
        f.write(f"enc_dino_weight={args.enc_dino_weight}\n")
        f.write(f"use_softplus_temp={args.use_softplus_temp}\n")
        f.write(f"use_film={args.use_film}\n")
        f.write(f"film_hidden={args.film_hidden}\n")
        f.write(f"use_hypernetwork={args.use_hypernetwork}\n")
        f.write(f"hypernet_rank={args.hypernet_rank}\n")
        f.write(f"hypernet_hidden={args.hypernet_hidden}\n")
        f.write(f"hypernet_scale={args.hypernet_scale}\n")
        f.write(f"use_visual_channels={args.use_visual_channels}\n")
        f.write(f"num_channels={num_channels}\n")
        f.write(f"eeg_time_window={args.eeg_time_window[0]} {args.eeg_time_window[1]}\n")
        f.write(f"mix_avg_repetitions={args.mix_avg_repetitions}\n")
        f.write(f"fixed_avg_repetitions={args.fixed_avg_repetitions}\n")
        f.write(f"avg_repetitions_k={args.avg_repetitions_k}\n")
        f.write(
            f"validation_avg_repetitions_k={args.validation_avg_repetitions_k}\n"
        )
        f.write(
            f"validation_signal_average_k={args.validation_signal_average_k}\n"
        )
        f.write(
            f"validation_holdout_concepts={args.validation_holdout_concepts}\n"
        )
        f.write(
            f"eeg_concept_average_examples={args.eeg_concept_average_examples}\n"
        )
        f.write(
            f"eeg_concept_average_classes={args.eeg_concept_average_classes}\n"
        )
        f.write(
            f"eeg_concept_average_weight={args.eeg_concept_average_weight}\n"
        )
        f.write(f"mix_diverse_k={args.mix_diverse_k}\n")
        f.write(f"mix_weight_dirichlet={args.mix_weight_dirichlet}\n")
        f.write(f"mix_include_single={args.mix_include_single}\n")
        f.write(f"mix_quality_weight={args.mix_quality_weight}\n")
        f.write(f"mix_robust_median={args.mix_robust_median}\n")
        f.write(f"mix_coherence_avg={args.mix_coherence_avg}\n")
        f.write(f"xsub_trial_pool={args.xsub_trial_pool}\n")
        f.write(f"fusion_type={_fusion_type}\n")
        f.write(f"fusion_arch={getattr(args, 'fusion_arch', 'sum')}\n")
        f.write(f"proj_depth={getattr(args, 'proj_depth', 1)}\n")
        f.write(f"refine_depth={getattr(args, 'refine_depth', 1)}\n")
        if 'patch' in _fusion_components:
            f.write(f"patch_pool_mode={args.patch_pool_mode}\n")
            f.write(f"patch_token_dim={args.patch_token_dim}\n")
        if 'vae' in _fusion_components:
            f.write(f"vae_dim={args.vae_dim}\n")
        for _sn in _all_extra_models:
            if _sn in _fusion_components:
                f.write(f"{_sn}_dim={getattr(args, f'{_sn}_dim', 1024)}\n")
        if not (_fusion_components & {'pure_cls'}):
            f.write(f"fusion_hidden={getattr(args, 'fusion_hidden', 1024)}\n")
        if getattr(args, 'brain_encoders', ''):
            f.write(f"brain_encoders={args.brain_encoders}\n")
            f.write(f"brain_fusion_arch={args.brain_fusion_arch}\n")
            f.write(f"brain_fusion_proj_depth={args.brain_fusion_proj_depth}\n")
            f.write(f"brain_fusion_refine_depth={args.brain_fusion_refine_depth}\n")
            f.write(f"brain_fusion_save_tag={getattr(args, 'brain_fusion_save_tag', 'brain_fusion')}\n")
            f.write(f"brain_fusion_unfreeze={getattr(args, 'brain_fusion_unfreeze', False)}\n")
        if _bpt_active:
            f.write(f"brain_post_train=True\n")
            f.write(f"brain_post_train_epochs={args.brain_post_train_epochs}\n")
    print(f"Paths info:   {info_path}")
    # Write the paths_info path to a marker file if the caller requested it.
    # This lets a caller locate the exact paths_info.txt for this run
    # without relying on 'find | sort | tail -1', which breaks when concurrent
    # runs for the same subject coexist and a newer timestamp appears first.
    marker_path = os.environ.get('_BHA_PATHS_MARKER', '')
    if marker_path:
        with open(marker_path, 'w') as _mf:
            _mf.write(info_path)


if __name__ == '__main__':
    main()
