"""FiLM (Feature-wise Linear Modulation) subject-adaptive EEG encoders.

Architecture
------------
SubjectFiLMGenerator
    Conditioning signal: per-channel (mean, std) of the raw EEG [B, C, T].
    These two statistics are stationary summaries of the signal — they capture
    subject-level amplitude, baseline, and impedance differences but carry
    negligible information about *which stimulus* was shown (no content leakage).

    A 2-layer MLP trunk maps [B, 2C] → [B, hidden_dim].  Per-injection-point
    linear heads then output (γ, β) pairs for each registered layer.

    Init: zero weights, γ_bias = 1, β_bias = 0 → pure identity at epoch 0.
    The model therefore starts identical to plain ATMS; FiLM parameters are
    learned from scratch on top of the standard alignment loss.

ATMSwithFiLM / ATMSv2withFiLM
    Identical forward graph to ATMS / ATMS_v2 with two FiLM gates:

      Gate 1 — after iTransformer output  [B, C, d_model=250]
          x = x * γ_itrans + β_itrans        (γ, β: [B, C, 1] → broadcast d_model)
          Corrects per-channel amplitude and sign bias across subjects.

      Gate 2 — after Proj_eeg output      [B, num_latents=1024]
          out = out * γ_proj + β_proj        (element-wise)
          Aligns the final CLIP-embedding distribution to reduce cross-subject
          offset in the contrastive latent space.

Parameter budget (hidden_dim=128, C=63, num_latents=1024):
    trunk:  (126 → 128) + (128 → 128) ≈ 33 K
    heads:  (128 → 2×63) + (128 → 2×1024) ≈ 295 K
    total ≈ 328 K — negligible vs ATMS backbone (~15 M).

Interface: forward(x, subject_ids) → [B, num_latents], identical to ATMS.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bha.models.encoders.atms import (
    Config,
    iTransformer,
    iTransformer_v2,
    Enc_eeg,
    Enc_eeg_v2,
    Proj_eeg,
    Proj_eeg_v2,
    PatchEmbedding_v2,
)
from bha.losses.contrastive import ClipLoss


# ─────────────────────────────────────────────────────────────────────────────
# FiLM parameter generator
# ─────────────────────────────────────────────────────────────────────────────

class SubjectFiLMGenerator(nn.Module):
    """Generate per-layer FiLM (γ, β) from EEG per-channel statistics.

    Args:
        num_channels: number of EEG channels C (default 63).
        hidden_dim:   width of the shared MLP trunk (default 128).
        film_dims:    dict {name: int} — output feature dimension for each
                      injection point.  The head for each point outputs
                      2×dim (γ ∥ β).  Defaults to
                      {'itrans': num_channels, 'proj': 1024}.

    Forward input:
        x  [B, C, T]  raw EEG before any processing.

    Forward output:
        dict {name: (γ, β)} where
          'itrans' → ([B, C, 1], [B, C, 1])   broadcast over d_model axis
          'proj'   → ([B, D],   [B, D])        element-wise on embedding
    """

    def __init__(
        self,
        num_channels: int = 63,
        hidden_dim: int = 128,
        film_dims: dict = None,
    ):
        super().__init__()
        self.num_channels = num_channels
        if film_dims is None:
            film_dims = {"itrans": num_channels, "proj": 1024}

        # Shared 2-layer MLP trunk: [B, 2C] → [B, hidden_dim]
        in_dim = 2 * num_channels
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

        # Per-injection-point heads
        self.heads = nn.ModuleDict()
        self.head_dims: dict = {}
        for name, dim in film_dims.items():
            head = nn.Linear(hidden_dim, 2 * dim)
            # Init → identity: γ=1, β=0
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            head.bias.data[:dim].fill_(1.0)   # γ part → 1
            # β part stays 0
            self.heads[name] = head
            self.head_dims[name] = dim

    @staticmethod
    def _channel_stats(x: torch.Tensor) -> torch.Tensor:
        """Per-channel mean and std, shape [B, 2C]."""
        mu  = x.mean(dim=-1)                   # [B, C]
        sig = x.std(dim=-1).clamp(min=1e-6)    # [B, C]
        return torch.cat([mu, sig], dim=-1)    # [B, 2C]

    def forward(self, x: torch.Tensor) -> dict:
        h = self.trunk(self._channel_stats(x))  # [B, hidden_dim]

        params = {}
        for name, head in self.heads.items():
            raw  = head(h)                       # [B, 2*dim]
            dim  = self.head_dims[name]
            gamma = raw[:, :dim]
            beta  = raw[:, dim:]
            # 'itrans' gate broadcasts over d_model → unsqueeze last dim
            if name == "itrans":
                gamma = gamma.unsqueeze(-1)      # [B, C, 1]
                beta  = beta.unsqueeze(-1)
            params[name] = (gamma, beta)
        return params


# ─────────────────────────────────────────────────────────────────────────────
# ATMS with FiLM
# ─────────────────────────────────────────────────────────────────────────────

class ATMSwithFiLM(nn.Module):
    """ATMS encoder augmented with two FiLM subject-adaptation gates.

    Gate 1 (iTransformer output, [B, C, 250]):
        x = x * γ_itrans + β_itrans   (γ, β shape [B, C, 1], broadcasts d_model)

    Gate 2 (Proj_eeg output, [B, num_latents]):
        out = out * γ_proj + β_proj   (element-wise)

    FiLM parameters are derived from per-channel (mean, std) of the raw EEG
    before any processing, so they carry no content information.

    Args:
        num_channels:      EEG channel count (17 or 63).
        num_subjects:      size of the subject lookup table in iTransformer's
                           DataEmbedding (default 10 = all THINGS-EEG2 subjects).
        num_latents:       output embedding dimension (default 1024).
        use_softplus_temp: apply Softplus to logit_scale (UBP-style).
        film_hidden:       hidden width of SubjectFiLMGenerator MLP (default 128).
    """

    def __init__(
        self,
        num_channels: int = 63,
        sequence_length: int = 250,
        num_subjects: int = 10,
        num_latents: int = 1024,
        use_softplus_temp: bool = False,
        film_hidden: int = 128,
    ):
        super().__init__()
        cfg = Config(enc_in=num_channels, seq_len=sequence_length)
        self.encoder  = iTransformer(cfg, num_subjects=num_subjects)
        self.enc_eeg  = Enc_eeg(num_channels=num_channels)
        self.proj_eeg = Proj_eeg(proj_dim=num_latents)
        self.film_gen = SubjectFiLMGenerator(
            num_channels=num_channels,
            hidden_dim=film_hidden,
            film_dims={"itrans": num_channels, "proj": num_latents},
        )
        self.logit_scale       = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.use_softplus_temp = use_softplus_temp
        self.loss_func         = ClipLoss()

    def get_logit_scale(self):
        return F.softplus(self.logit_scale) if self.use_softplus_temp else self.logit_scale

    def forward(self, x: torch.Tensor, subject_ids=None) -> torch.Tensor:
        # Derive FiLM params from raw EEG statistics before any transformation
        film = self.film_gen(x)

        # Stage 1: iTransformer  →  [B, C, d_model=250]
        x_enc = self.encoder(x, None, subject_ids)
        gamma_i, beta_i = film["itrans"]          # [B, C, 1]
        x_enc = x_enc * gamma_i + beta_i          # broadcast over d_model

        # Stage 2: PatchEmbedding + Flatten  →  [B, 1440]
        eeg_emb = self.enc_eeg(x_enc)

        # Stage 3: Proj_eeg  →  [B, num_latents]
        out = self.proj_eeg(eeg_emb)
        gamma_p, beta_p = film["proj"]            # [B, num_latents]
        return out * gamma_p + beta_p


# ─────────────────────────────────────────────────────────────────────────────
# ATMS_v2 with FiLM
# ─────────────────────────────────────────────────────────────────────────────

class ATMSv2withFiLM(nn.Module):
    """ATMS_v2 encoder augmented with two FiLM subject-adaptation gates.

    Identical gating scheme to ATMSwithFiLM; uses ATMS_v2 internals
    (iTransformer_v2, PatchEmbedding_v2, Proj_eeg_v2).

    Args:
        num_channels:      EEG channel count (17 or 63).
        num_subjects:      subject lookup table size (default 10).
        num_latents:       output embedding dimension (default 1024).
        use_softplus_temp: apply Softplus to logit_scale.
        film_hidden:       hidden width of SubjectFiLMGenerator MLP (default 128).
    """

    def __init__(
        self,
        num_channels: int = 63,
        sequence_length: int = 250,
        num_subjects: int = 10,
        num_latents: int = 1024,
        use_softplus_temp: bool = False,
        film_hidden: int = 128,
    ):
        super().__init__()
        cfg = Config(enc_in=num_channels, seq_len=sequence_length)
        self.encoder  = iTransformer_v2(cfg, num_subjects=num_subjects)
        self.enc_eeg  = Enc_eeg_v2(num_channels=num_channels)
        self.proj_eeg = Proj_eeg_v2(
            embedding_dim=PatchEmbedding_v2._T_BINS * 40,  # 36 × 40 = 1440
            proj_dim=num_latents,
        )
        self.film_gen = SubjectFiLMGenerator(
            num_channels=num_channels,
            hidden_dim=film_hidden,
            film_dims={"itrans": num_channels, "proj": num_latents},
        )
        self.logit_scale       = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.use_softplus_temp = use_softplus_temp
        self.loss_func         = ClipLoss()

    def get_logit_scale(self):
        return F.softplus(self.logit_scale) if self.use_softplus_temp else self.logit_scale

    def forward(self, x: torch.Tensor, subject_ids=None) -> torch.Tensor:
        film = self.film_gen(x)

        # Stage 1: iTransformer_v2  →  [B, C, d_model=250]
        x_enc = self.encoder(x, None, subject_ids)
        gamma_i, beta_i = film["itrans"]          # [B, C, 1]
        x_enc = x_enc * gamma_i + beta_i

        # Stage 2: PatchEmbedding_v2 + Flatten  →  [B, 1440]
        eeg_emb = self.enc_eeg(x_enc)

        # Stage 3: Proj_eeg_v2  →  [B, num_latents]
        out = self.proj_eeg(eeg_emb)
        gamma_p, beta_p = film["proj"]
        return out * gamma_p + beta_p
