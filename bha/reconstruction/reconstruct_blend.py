"""
Blended dual-path EEG-to-image reconstruction.

Combines two independent pipelines:
  High-Level:  EEG → HL Encoder (1024-d CLIP) → HL Prior → IP-Adapter embedding
  Low-Level:   EEG → LL Encoder (1024-d VAE)  → LL Prior → VAE latent (4,64,64)

The SDXL denoising process is initialised from the low-level VAE latent
(pixel structure) while the high-level IP-Adapter embedding provides
semantic guidance throughout.  Alpha controls the blend:
  α=0.0 → pure low-level VAE-z decode
  α=1.0 → pure high-level IP-Adapter generation from Gaussian noise
"""

import math
import os
import argparse
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image
from tqdm import tqdm

from bha.data.things_eeg2 import EEGDataset
from bha.models.encoders.atms import extract_id_from_string
from bha.models.encoders.encoder_factory import build_encoder
from bha.reconstruction.pipelines.sdxl import Generator4Embeds
from bha.models.priors import build_prior
from bha.training.pretrain import load_prior_checkpoint as load_hl_prior_checkpoint
from bha.training.reconstruction.low_level import load_prior_checkpoint as load_ll_prior_checkpoint

VISUAL_CHANNEL_INDICES = list(range(46, 63))
NUM_VISUAL_CHANNELS = len(VISUAL_CHANNEL_INDICES)


@torch.no_grad()
def extract_features(eeg_model, dataloader, device, channel_indices=None,
                     subject_id=0):
    """Extract EEG embeddings from the test set."""
    eeg_model.eval()
    feats = []
    for batch in dataloader:
        eeg = batch[0].float().to(device)
        if channel_indices is not None:
            eeg = eeg[:, channel_indices, :]
        B = eeg.size(0)
        sids = torch.full((B,), subject_id, dtype=torch.long, device=device)
        feats.append(eeg_model(eeg, sids).cpu())
    return torch.cat(feats, dim=0)


def vae_embed_to_latent(vae_embed, target_h=64, target_w=64):
    """Reshape D-dim VAE embedding → (B, 4, target_h, target_w) SDXL latent."""
    B = vae_embed.shape[0]
    src_side = int((vae_embed.shape[1] / 4) ** 0.5)
    latent = vae_embed.view(B, 4, src_side, src_side)
    if src_side != target_h or src_side != target_w:
        latent = F.interpolate(latent, size=(target_h, target_w),
                               mode='bilinear', align_corners=False)
    return latent


def load_test_texts(img_dir_test):
    """Load test class labels (folder names) sorted alphabetically."""
    folders = sorted([d for d in os.listdir(img_dir_test)
                      if os.path.isdir(os.path.join(img_dir_test, d))])
    return folders


def denoising_step_count(alpha: float, total_steps: int) -> int:
    """Number of scheduler steps that run for the mixing parameter ``alpha``.

    ``k = floor(alpha * total_steps)``, the rule of the paper and of Diffusers
    img2img with ``strength = alpha``.  The last ``k`` steps of the schedule
    run, and the predicted latent receives the noise scale of the first of
    them, so the noise level and the step count are one setting:
    ``alpha = 0`` decodes the predicted latent as it is, ``alpha = 1`` starts
    from noise.  The small offset absorbs floating-point error in
    ``1 - vae_strength`` (``(1 - 0.8) * 5`` evaluates to ``0.9999999999999998``).
    """
    steps = int(math.floor(alpha * total_steps + 1e-9))
    return max(0, min(total_steps, steps))


def run_blended_denoising(pipe, ip_embeds_batch, vae_latent_batch,
                          n_denoise_steps=2, num_inference_steps=4,
                          vae_scaling_factor=0.13025,
                          use_pre_projected_tokens=False,
                          generator=None):
    """Custom denoising loop that initialises from VAE latents.

    Instead of starting from pure Gaussian noise, we add noise to the VAE
    latent at the timestep corresponding to (total - n_denoise_steps), then
    denoise from that point with IP-Adapter semantic guidance.

    n_denoise_steps == 0          → no denoising; directly decode the VAE latent
                                  (pure low-level reconstruction, IP-Adapter
                                  contribution is zero).
    0 < n_denoise_steps < total   → noise the VAE latent to an intermediate
                                  timestep and denoise the remaining steps
                                  with IP-Adapter guidance.
    n_denoise_steps == total      → discard the VAE latent, start from Gaussian
                                  noise, and run the full IP-Adapter schedule.

    Args:
        ip_embeds_batch: IP-Adapter embeddings.
            use_pre_projected_tokens=False → (B, 1, embed_dim) raw CLIP
                embeddings (will be projected by the built-in image_proj).
            use_pre_projected_tokens=True → (B, num_tokens, cross_attn_dim)
                pre-projected IP tokens (bypass image_proj).
        use_pre_projected_tokens: if True, temporarily swap the UNet's
            image_proj with an identity so the pre-projected tokens are
            injected directly into IP-Adapter cross-attention.
    """
    device = pipe.device
    dtype = torch.float16
    B = ip_embeds_batch.shape[0]

    pipe.scheduler.set_timesteps(num_inference_steps, device=device)
    all_timesteps = pipe.scheduler.timesteps
    S = len(all_timesteps)

    scaled_vae = (vae_latent_batch * vae_scaling_factor).to(dtype=dtype)

    if n_denoise_steps <= 0:
        latents = scaled_vae
        timesteps = all_timesteps[S:]
    elif n_denoise_steps >= S:
        latents = torch.randn(scaled_vae.shape, generator=generator,
                              device=device, dtype=dtype)
        latents = latents * pipe.scheduler.init_noise_sigma
        timesteps = all_timesteps
    else:
        start_idx = S - n_denoise_steps
        start_t = all_timesteps[start_idx]
        noise = torch.randn(scaled_vae.shape, generator=generator,
                            device=device, dtype=dtype)
        t_batch = start_t.expand(scaled_vae.shape[0])
        latents = pipe.scheduler.add_noise(scaled_vae, noise, t_batch)
        timesteps = all_timesteps[start_idx:]

    (
        prompt_embeds,
        _negative_prompt_embeds,
        pooled_prompt_embeds,
        _negative_pooled_prompt_embeds,
    ) = pipe.encode_prompt(
        prompt=[""] * B,
        device=device,
        num_images_per_prompt=1,
        do_classifier_free_guidance=False,
    )

    text_encoder_projection_dim = pipe.text_encoder_2.config.projection_dim
    add_time_ids = pipe._get_add_time_ids(
        (512, 512), (0, 0), (512, 512),
        dtype=dtype,
        text_encoder_projection_dim=text_encoder_projection_dim,
    )
    add_time_ids = add_time_ids.repeat(B, 1).to(device)

    added_cond_kwargs = {
        "text_embeds": pooled_prompt_embeds.to(device=device, dtype=dtype),
        "time_ids": add_time_ids,
        "image_embeds": [ip_embeds_batch],
    }

    # Bypass built-in image_proj when tokens are pre-projected
    _orig_proj = None
    if use_pre_projected_tokens:
        from bha.reconstruction.pipelines.sdxl import _IdentityProjection
        proj_layers = pipe.unet.encoder_hid_proj.image_projection_layers
        _orig_proj = proj_layers[0]
        proj_layers[0] = _IdentityProjection()

    timestep_cond = None
    if pipe.unet.config.time_cond_proj_dim is not None:
        gs_tensor = torch.tensor([-1.0]).repeat(B)
        timestep_cond = pipe.get_guidance_scale_embedding(
            gs_tensor, embedding_dim=pipe.unet.config.time_cond_proj_dim
        ).to(device=device, dtype=dtype)

    try:
        with torch.no_grad():
            for t in timesteps:
                latent_input = pipe.scheduler.scale_model_input(latents, t)
                noise_pred = pipe.unet(
                    latent_input, t,
                    encoder_hidden_states=prompt_embeds,
                    timestep_cond=timestep_cond,
                    added_cond_kwargs=added_cond_kwargs,
                    return_dict=False,
                )[0]
                latents = pipe.scheduler.step(
                    noise_pred, t, latents, return_dict=False)[0]
    finally:
        if _orig_proj is not None:
            pipe.unet.encoder_hid_proj.image_projection_layers[0] = _orig_proj

    needs_upcasting = (pipe.vae.dtype == torch.float16
                       and pipe.vae.config.force_upcast)
    if needs_upcasting:
        pipe.upcast_vae()
        latents = latents.to(
            next(iter(pipe.vae.post_quant_conv.parameters())).dtype)

    with torch.no_grad():
        image = pipe.vae.decode(
            latents / vae_scaling_factor, return_dict=False)[0]

    if needs_upcasting:
        pipe.vae.to(dtype=torch.float16)

    return pipe.image_processor.postprocess(image, output_type="pil")


def main():
    parser = argparse.ArgumentParser(
        description="Blended dual-path EEG-to-image reconstruction")

    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--img_directory_test', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--subject', type=str, default='sub-08')
    parser.add_argument('--gpu', type=str, default='cuda:0')
    parser.add_argument('--seed', type=int, default=42)

    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('--sdxl_steps', type=int, default=4)
    parser.add_argument('--num_gen_per_class', type=int, default=1)
    parser.add_argument('--sdxl_batch_size', type=int, default=50)
    parser.add_argument('--hl_use_visual_channels', action='store_true',
                        help='Use only the 17 visual channels for the HL encoder.')
    parser.add_argument('--ll_use_visual_channels', action='store_true',
                        help='Use only the 17 visual channels for the LL encoder.')

    # High-level encoder + prior
    parser.add_argument('--hl_encoder_path', type=str, required=True)
    parser.add_argument('--hl_model_arch', type=str, default='atms')
    parser.add_argument('--hl_bottleneck_dim', type=int, default=1024)
    parser.add_argument('--hl_prior_path', type=str, default='')
    parser.add_argument('--hl_prior_type', type=str, default='bridge',
                        choices=['diffusion', 'bridge'])
    parser.add_argument('--hl_prior_arch', type=str, default='hybrid')
    parser.add_argument('--hl_use_ema', action='store_true')
    parser.add_argument('--hl_ema_decay', type=float, default=0.999)
    parser.add_argument('--hl_prior_dropout', type=float, default=0.1)
    parser.add_argument('--hl_prior_steps', type=int, default=50)
    parser.add_argument('--hl_guidance_scale', type=float, default=0.0)
    parser.add_argument('--hl_bridge_interval', type=int, default=1000)
    parser.add_argument('--hl_bridge_beta_max', type=float, default=20.0)
    parser.add_argument('--hl_bridge_ot_ode', action='store_true')
    parser.add_argument('--hl_x1_noise_std', type=float, default=0.0)
    parser.add_argument('--hl_bidirectional', action='store_true')
    parser.add_argument('--hl_cycle_weight', type=float, default=0.0)
    parser.add_argument('--hl_cycle_steps', type=int, default=10)
    parser.add_argument('--hl_backward_weight', type=float, default=0.1)
    parser.add_argument('--hl_prior_align_image_proj', action='store_true',
                        help='Prior was trained in IP-Adapter token space '
                             '(4×2048=8192-d). Bridge output is reshaped to '
                             'IP tokens and injected directly, bypassing '
                             'the built-in image_proj.')
    parser.add_argument('--hl_ip_adapter_path', type=str, default='',
                        help='Path to IP-Adapter safetensors. Required when '
                             '--hl_prior_align_image_proj is set.')

    # Low-level encoder + prior
    parser.add_argument('--ll_encoder_path', type=str, required=True)
    parser.add_argument('--ll_model_arch', type=str, default='atms_v2')
    parser.add_argument('--ll_vae_dim', type=int, default=1024)
    parser.add_argument('--ll_prior_path', type=str, default='')
    parser.add_argument('--ll_prior_arch', type=str, default='hybrid')
    parser.add_argument('--ll_use_ema', action='store_true')
    parser.add_argument('--ll_ema_decay', type=float, default=0.999)
    parser.add_argument('--ll_prior_dropout', type=float, default=0.3)
    parser.add_argument('--ll_prior_steps', type=int, default=50)
    parser.add_argument('--ll_bridge_interval', type=int, default=1000)
    parser.add_argument('--ll_bridge_beta_max', type=float, default=20.0)
    parser.add_argument('--ll_bridge_ot_ode', action='store_true')
    parser.add_argument('--ll_x1_noise_std', type=float, default=0.0)

    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.gpu if torch.cuda.is_available() else 'cpu')
    sub = args.subject
    subject_id = extract_id_from_string(sub)

    hl_num_channels = NUM_VISUAL_CHANNELS if args.hl_use_visual_channels else 63
    hl_channel_indices = VISUAL_CHANNEL_INDICES if args.hl_use_visual_channels else None
    ll_num_channels = NUM_VISUAL_CHANNELS if args.ll_use_visual_channels else 63
    ll_channel_indices = VISUAL_CHANNEL_INDICES if args.ll_use_visual_channels else None

    # ── Load test data ──
    print("Loading test dataset...")
    test_dataset = EEGDataset(args.data_path, subjects=[sub], train=False)
    test_loader = DataLoader(test_dataset, batch_size=1024,
                             shuffle=False, num_workers=0)
    texts = load_test_texts(args.img_directory_test)

    # ── High-level encoder ──
    print(f"\n[HL] Loading {args.hl_model_arch} encoder "
          f"[dim={args.hl_bottleneck_dim}, channels={hl_num_channels}]...")
    hl_encoder = build_encoder(
        args.hl_model_arch, num_channels=hl_num_channels,
        num_latents=args.hl_bottleneck_dim,
    ).to(device)
    hl_encoder.load_state_dict(
        torch.load(args.hl_encoder_path, map_location=device, weights_only=False))
    hl_encoder.eval()

    hl_features = extract_features(
        hl_encoder, test_loader, device, hl_channel_indices, subject_id)
    print(f"  HL features: {hl_features.shape}")
    del hl_encoder
    torch.cuda.empty_cache()

    # ── Low-level encoder ──
    print(f"\n[LL] Loading {args.ll_model_arch} encoder "
          f"[dim={args.ll_vae_dim}, channels={ll_num_channels}]...")
    ll_encoder = build_encoder(
        args.ll_model_arch, num_channels=ll_num_channels,
        num_latents=args.ll_vae_dim,
    ).to(device)
    ll_encoder.load_state_dict(
        torch.load(args.ll_encoder_path, map_location=device, weights_only=False))
    ll_encoder.eval()

    ll_features = extract_features(
        ll_encoder, test_loader, device, ll_channel_indices, subject_id=0)
    print(f"  LL features: {ll_features.shape}")
    del ll_encoder
    torch.cuda.empty_cache()

    # ── High-level prior ──
    _hl_ip_proj_meta = None
    _hl_use_tokens = False

    if args.hl_prior_path:
        print(f"\n[HL] Loading {args.hl_prior_type} prior "
              f"[{args.hl_prior_arch}]...")

        _hl_prior_embed_dim = 1024
        if args.hl_prior_align_image_proj:
            _ckpt_peek = torch.load(args.hl_prior_path, map_location='cpu',
                                    weights_only=False)
            _hl_ip_proj_meta = _ckpt_peek.get("ip_proj_meta")
            del _ckpt_peek
            if _hl_ip_proj_meta is not None:
                _hl_prior_embed_dim = (_hl_ip_proj_meta["num_tokens"]
                                       * _hl_ip_proj_meta["cross_attn_dim"])
                print(f"  [prior_align_image_proj] Token-space bridge: "
                      f"{_hl_ip_proj_meta['num_tokens']}×"
                      f"{_hl_ip_proj_meta['cross_attn_dim']} = "
                      f"{_hl_prior_embed_dim}-D")
            else:
                raise ValueError(
                    "--hl_prior_align_image_proj is set but the checkpoint has "
                    "no ip_proj_meta. Was the model trained with this option?")

        hl_prior_kwargs = {}
        if args.hl_prior_type == 'bridge':
            hl_prior_kwargs.update(
                interval=args.hl_bridge_interval,
                beta_max=args.hl_bridge_beta_max,
                ot_ode=args.hl_bridge_ot_ode,
                x1_noise_std=args.hl_x1_noise_std,
                bidirectional=args.hl_bidirectional,
                cycle_weight=args.hl_cycle_weight,
                cycle_steps=args.hl_cycle_steps,
                backward_weight=args.hl_backward_weight,
            )
        hl_pipe = build_prior(
            args.hl_prior_type,
            prior_arch=args.hl_prior_arch,
            use_ema=args.hl_use_ema,
            ema_decay=args.hl_ema_decay,
            cond_dim=args.hl_bottleneck_dim,
            embed_dim=_hl_prior_embed_dim,
            dropout=args.hl_prior_dropout,
            device=device,
            **hl_prior_kwargs,
        )
        load_hl_prior_checkpoint(hl_pipe, args.hl_prior_path,
                                 args.hl_prior_type, device)

        # prior_align_image_proj: project EEG through frozen ip_proj for
        # bridge x1, pass raw EEG as condition c
        if _hl_ip_proj_meta is not None:
            from bha.training.pretrain import IPTokenProjection
            _frozen_ip_proj = IPTokenProjection.from_safetensors(
                args.hl_ip_adapter_path, device=str(device))
            with torch.no_grad():
                _x1 = _frozen_ip_proj(hl_features.to(device).float())
                x1_flat = _x1.reshape(_x1.shape[0], -1)
            del _frozen_ip_proj

            print("[HL] Running prior bridge (IP-token space)...")
            hl_embeds = hl_pipe.generate(
                c_embeds=hl_features.to(device),
                x1_embeds=x1_flat,
                num_inference_steps=args.hl_prior_steps,
                guidance_scale=args.hl_guidance_scale,
            ).cpu()
            _hl_use_tokens = True
        else:
            print("[HL] Running prior bridge...")
            hl_embeds = hl_pipe.generate(
                c_embeds=hl_features.to(device),
                num_inference_steps=args.hl_prior_steps,
                guidance_scale=args.hl_guidance_scale,
            ).cpu()

        print(f"  HL prior output: {hl_embeds.shape}")
        del hl_pipe
        torch.cuda.empty_cache()
    else:
        print("[HL] No prior — using encoder output directly.")
        hl_embeds = hl_features

    # ── Low-level prior ──
    if args.ll_prior_path:
        print(f"\n[LL] Loading bridge prior [{args.ll_prior_arch}]...")
        ll_pipe = build_prior(
            'bridge',
            prior_arch=args.ll_prior_arch,
            use_ema=args.ll_use_ema,
            ema_decay=args.ll_ema_decay,
            cond_dim=args.ll_vae_dim,
            embed_dim=args.ll_vae_dim,
            dropout=args.ll_prior_dropout,
            device=str(device),
            interval=args.ll_bridge_interval,
            beta_max=args.ll_bridge_beta_max,
            ot_ode=args.ll_bridge_ot_ode,
            x1_noise_std=args.ll_x1_noise_std,
        )
        load_ll_prior_checkpoint(ll_pipe, args.ll_prior_path, device)

        print("[LL] Running prior bridge...")
        ll_embeds = ll_pipe.generate(
            c_embeds=ll_features.to(device),
            num_inference_steps=args.ll_prior_steps,
            guidance_scale=0.0,
        ).cpu()
        print(f"  LL prior output: {ll_embeds.shape}")
        del ll_pipe
        torch.cuda.empty_cache()
    else:
        print("[LL] No prior — using encoder output directly.")
        ll_embeds = ll_features

    # ── Convert low-level to VAE latents ──
    vae_latents = vae_embed_to_latent(ll_embeds)
    print(f"\n  VAE latents: {vae_latents.shape}")

    # ── Load SDXL + IP-Adapter ──
    print("\nLoading IP-Adapter + SDXL-Turbo...")
    generator = Generator4Embeds(
        num_inference_steps=args.sdxl_steps, device=str(device),
        seed=args.seed)
    sdxl_pipe = generator.pipe

    # ── Prepare HL embeddings for IP-Adapter injection ──
    if _hl_use_tokens and _hl_ip_proj_meta is not None:
        _nt = _hl_ip_proj_meta["num_tokens"]
        _cd = _hl_ip_proj_meta["cross_attn_dim"]
        hl_tokens = hl_embeds.reshape(len(hl_embeds), _nt, _cd)
        print(f"  [prior_align_image_proj] Reshaped to {_nt}×{_cd} tokens "
              f"(bypassing image_proj)")
    else:
        hl_tokens = None

    # ── Blended generation ──
    alpha = args.alpha
    tag = f"blend_a{alpha:.2f}"
    gen_dir = os.path.join(args.output_dir, f'generated_imgs_{tag}')
    os.makedirs(gen_dir, exist_ok=True)

    n_denoise_steps = denoising_step_count(alpha, args.sdxl_steps)
    N = len(hl_embeds)

    vae_latents_fp16 = vae_latents.to(device=device, dtype=torch.float16)

    # Dedicated generator for SDXL denoising noise — ensures identical noise
    # across different alpha invocations regardless of prior sampling state.
    sdxl_noise_gen = torch.Generator(device=device).manual_seed(args.seed)

    print(f"\n[Blend α={alpha}] Generating images "
          f"(denoising steps: {n_denoise_steps}/{args.sdxl_steps})...")

    for j in range(args.num_gen_per_class):
        print(f"  SDXL round {j+1}/{args.num_gen_per_class} "
              f"(batch_size={args.sdxl_batch_size})...")
        for bs in tqdm(range(0, N, args.sdxl_batch_size), desc="SDXL blend"):
            be = min(bs + args.sdxl_batch_size, N)

            if hl_tokens is not None:
                ip_batch = hl_tokens[bs:be].to(device=device, dtype=torch.float16)
            else:
                ip_batch = hl_embeds[bs:be].unsqueeze(1).to(
                    device=device, dtype=torch.float16)
            vae_batch = vae_latents_fp16[bs:be]

            images = run_blended_denoising(
                sdxl_pipe, ip_batch, vae_batch,
                n_denoise_steps=n_denoise_steps,
                num_inference_steps=args.sdxl_steps,
                use_pre_projected_tokens=(hl_tokens is not None),
                generator=sdxl_noise_gen,
            )

            for i, img in enumerate(images):
                k = bs + i
                label = texts[k] if k < len(texts) else f"class_{k}"
                path = os.path.join(gen_dir, label, f'{j}.png')
                os.makedirs(os.path.dirname(path), exist_ok=True)
                img.save(path)

    saved_count = sum(
        1 for d in os.listdir(gen_dir)
        if os.path.isdir(os.path.join(gen_dir, d))
        and any(f.endswith('.png')
                for f in os.listdir(os.path.join(gen_dir, d)))
    )

    print(f"\n[Blend α={alpha}] Done — {saved_count} classes saved to {gen_dir}")

    del generator, sdxl_pipe
    torch.cuda.empty_cache()

    print("\n" + "=" * 60)
    print(f"  Blended Reconstruction Complete (α={alpha})")
    print("=" * 60)
    print(f"  Output: {gen_dir}")
    print("=" * 60)


if __name__ == '__main__':
    main()
