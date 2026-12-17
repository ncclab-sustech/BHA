"""
BHA Prior Module
=====================

Prior for mapping brain embeddings -> image CLIP embeddings:

  'diffusion'  -- Standard DDPM: noise -> target, conditioned on the brain embedding

The Schrodinger-bridge priors explored during development ('bridge' and
'cascade_bridge') are not part of this release; see
``licenses/third_party_notices.md``. The retrieval and reconstruction
pipelines of the paper do not use them.

Six prior network architectures (prior_arch):

  'mlp_small'  -- Original 5-layer MLP-UNet, additive cond       (~5 M)
  'mlp_wide'   -- Wider 4-layer MLP-UNet, additive cond          (~15 M)
  'concat'     -- concat(x_t, c) input                           (~15 M)
  'dit'        -- DiT-style transformer, AdaLN conditioning      (~20 M)
  'crossattn'  -- Transformer with cross-attention cond           (~20 M)
  'hybrid'     -- AdaLN (time) + cross-attn (cond)               (~25 M)

Usage:
    pipe = build_prior('diffusion', prior_arch='dit', use_ema=True,
                       cond_dim=1024, dropout=0.1, device='cuda:0')
    pipe.setup_optimizer(dataloader, num_epochs=100, learning_rate=1e-3)
    loss = pipe.train_one_epoch(dataloader)
    img_embeds = pipe.generate(c_embeds=eeg_embeds)
"""

from bha.models.priors.network import (
    DiffusionPriorUNet, EmbeddingDataset, CascadeEmbeddingDataset, EMA,
    PRIOR_ARCH_REGISTRY, build_prior_network,
)


BRIDGE_PRIOR_TYPES = ("bridge", "cascade_bridge")

BRIDGE_PRIOR_UNAVAILABLE = (
    "The Schrodinger-bridge prior ('bridge', 'cascade_bridge') is not part of "
    "this release (see licenses/third_party_notices.md). The pipelines of the "
    "paper train the encoder only (--encoder_only_ratio 1.0) and never build "
    "it. To train a prior, use --prior_type diffusion."
)


def build_prior(prior_type, prior_arch="mlp_small", use_ema=False, ema_decay=0.999,
                cond_dim=1024, embed_dim=1024, dropout=0.0, device="cuda", **kwargs):
    """
    Factory function to create a prior pipe.

    Args:
        prior_type:  'diffusion' ('bridge' is not part of this release)
        prior_arch:  network architecture name (see PRIOR_ARCH_REGISTRY)
        use_ema:     enable Exponential Moving Average for sampling quality
        ema_decay:   EMA decay factor (default 0.999)
        cond_dim:    conditioning dimension (EEG embedding dim)
        embed_dim:   data/output embedding dimension (default 1024)
        dropout:     dropout rate
        device:      torch device string
        **kwargs:    accepted for call compatibility; unused by the diffusion prior

    Returns:
        A pipe object with .train_one_epoch(), .generate(), .setup_optimizer()
    """
    if prior_type in BRIDGE_PRIOR_TYPES:
        raise NotImplementedError(BRIDGE_PRIOR_UNAVAILABLE)
    if prior_type != "diffusion":
        raise ValueError(
            f"Unknown prior_type='{prior_type}'. Choose 'diffusion'."
        )

    from bha.models.priors.diffusion_pipe import DiffusionPriorPipe

    network = build_prior_network(prior_arch, cond_dim=cond_dim, dropout=dropout,
                                  embed_dim=embed_dim)
    pipe = DiffusionPriorPipe(network, device=device)

    if use_ema:
        pipe.enable_ema(decay=ema_decay)

    return pipe


def build_cascade_bridge(diffusion_pipe=None, *args, **kwargs):
    """The cascade bridge prior is not part of this release."""
    raise NotImplementedError(BRIDGE_PRIOR_UNAVAILABLE)
