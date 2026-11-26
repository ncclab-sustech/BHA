"""
BHA Prior Module
=====================

Two prior types for mapping EEG embeddings -> image CLIP embeddings:

  'diffusion'  -- Standard DDPM: noise -> target, conditioned on EEG  (baseline)
  'bridge'     -- Latent Schrodinger Bridge: EEG -> target via bridge  (proposed)

Six prior network architectures (prior_arch):

  'mlp_small'  -- Original 5-layer MLP-UNet, additive cond       (~5 M)
  'mlp_wide'   -- Wider 4-layer MLP-UNet, additive cond          (~15 M)
  'concat'     -- I2SB-style concat(x_t, c) input                (~15 M)
  'dit'        -- DiT-style transformer, AdaLN conditioning      (~20 M)
  'crossattn'  -- Transformer with cross-attention cond           (~20 M)
  'hybrid'     -- AdaLN (time) + cross-attn (cond)               (~25 M)

Usage:
    pipe = build_prior('bridge', prior_arch='dit', use_ema=True,
                       cond_dim=1024, dropout=0.1, device='cuda:0')
    pipe.setup_optimizer(dataloader, num_epochs=100, learning_rate=1e-3)
    loss = pipe.train_one_epoch(dataloader)
    img_embeds = pipe.generate(c_embeds=eeg_embeds)
"""

from bha.models.priors.network import (
    DiffusionPriorUNet, EmbeddingDataset, CascadeEmbeddingDataset, EMA,
    PRIOR_ARCH_REGISTRY, build_prior_network,
)


def build_prior(prior_type, prior_arch="mlp_small", use_ema=False, ema_decay=0.999,
                cond_dim=1024, embed_dim=1024, dropout=0.0, device="cuda", **kwargs):
    """
    Factory function to create a prior pipe.

    Args:
        prior_type:  'diffusion' or 'bridge'
        prior_arch:  network architecture name (see PRIOR_ARCH_REGISTRY)
        use_ema:     enable Exponential Moving Average for sampling quality
        ema_decay:   EMA decay factor (default 0.999, I2SB uses 0.9999)
        cond_dim:    conditioning dimension (EEG embedding dim)
        embed_dim:   data/output embedding dimension (default 1024)
        dropout:     dropout rate
        device:      torch device string
        **kwargs:    bridge-specific args (interval, beta_max, t0, T, ot_ode)

    Returns:
        A pipe object with .train_one_epoch(), .generate(), .setup_optimizer()
    """
    network = build_prior_network(prior_arch, cond_dim=cond_dim, dropout=dropout,
                                  embed_dim=embed_dim)

    if prior_type == "diffusion":
        from bha.models.priors.diffusion_pipe import DiffusionPriorPipe
        pipe = DiffusionPriorPipe(network, device=device)

    elif prior_type == "bridge":
        from bha.models.priors.bridge_pipe import LatentBridgePipe
        bridge_kwargs = {
            k: v for k, v in kwargs.items()
            if k in ("interval", "beta_max", "t0", "T", "ot_ode", "x1_noise_std",
                      "bidirectional", "cycle_weight", "cycle_steps", "backward_weight",
                      "distill_steps", "time_weight_gamma", "contrast_weight", "contrast_temp",
                      "ip_token_weight",
                      "dino_weight", "dino_mid_weight", "dino_dim", "dino_mid_depth")
        }
        pipe = LatentBridgePipe(network, device=device, **bridge_kwargs)

    else:
        raise ValueError(
            f"Unknown prior_type='{prior_type}'. "
            f"Choose 'diffusion' or 'bridge'. "
            f"For cascade_bridge, use build_cascade_bridge() after the diffusion prior is trained."
        )

    if use_ema:
        pipe.enable_ema(decay=ema_decay)

    return pipe


def build_cascade_bridge(
    diffusion_pipe,
    prior_arch="mlp_small",
    use_ema=False,
    ema_decay=0.999,
    cond_dim=1024,
    dropout=0.0,
    device="cuda",
    **kwargs,
):
    """
    Factory function to create a CascadeBridgePipe.

    The cascade bridge is a two-stage model:
      Stage 1 — frozen ``diffusion_pipe``  (EEG → coarse image embedding)
      Stage 2 — trainable Schrödinger Bridge  (coarse → refined image embedding)

    Args:
        diffusion_pipe:  trained + frozen DiffusionPriorPipe (Stage 1)
        prior_arch:      network architecture for the bridge refinement network
        use_ema:         enable EMA for bridge network
        ema_decay:       EMA decay factor
        cond_dim:        conditioning dimension (EEG embedding dim)
        dropout:         dropout rate for bridge network
        device:          torch device string
        **kwargs:        bridge-specific kwargs forwarded to CascadeBridgePipe:
                         interval, beta_max, t0, T, ot_ode, x1_noise_std,
                         bridge_guidance_scale

    Returns:
        CascadeBridgePipe with frozen diffusion_pipe + trainable bridge network.
        Call .set_normalization() and .setup_optimizer() before training.
    """
    from bha.models.priors.cascade_bridge_pipe import CascadeBridgePipe

    network = build_prior_network(prior_arch, cond_dim=cond_dim, dropout=dropout)
    cascade_kwargs = {
        k: v for k, v in kwargs.items()
        if k in ("interval", "beta_max", "t0", "T", "ot_ode",
                 "x1_noise_std", "bridge_guidance_scale")
    }
    pipe = CascadeBridgePipe(
        diffusion_pipe=diffusion_pipe,
        bridge_network=network,
        device=device,
        **cascade_kwargs,
    )
    if use_ema:
        pipe.enable_ema(decay=ema_decay)
    return pipe
