"""
Encoder factory for BHA.

Provides a unified interface to build different EEG encoder architectures:
  - "atms"       : corrected iTransformer-based encoder (all EEG channels)
  - "atms_legacy": historical ATM-S subject-token prefix-slice ablation
  - "atms_subject_all": explicit global token plus all EEG channels
  - "atms_v2"    : improved iTransformer + multi-scale CNN encoder
  - "atms_v2_subject_all": ATMS_v2 with explicit global token plus all channels
  - "brainvit"   : geometry-canonical variable-channel Transformer + ATMS-v2
  - "brainvit_patch2d": Cx(T/5) patch grid + axial (x,y,t) RoPE Transformer
  - "dha"        : 2-D channel-time patch transformer with CLS readout
  - "time_separate_decoding": independent per-time spatial-to-visual heads
  - "shallownet" : Shallow CNN  (from UBP eeg_backbone)
  - "deepnet"    : Deep CNN     (from UBP eeg_backbone)
  - "eegnet"     : EEGNet       (from UBP eeg_backbone)
  - "tsconv"     : TS-Conv      (from UBP eeg_backbone)
  - "projlayer"  : Flatten+MLP  (from UBP eeg_backbone)
  - "convnext"   : ConvNeXt V2-style 1D  (from phoneme_standard_track)
  - "convlstm"   : Conv + LSTM           (from phoneme_standard_track)
  - "tcn"        : Temporal Conv Network  (from phoneme_standard_track)
  - "seanet"     : SEANet strided encoder (from phoneme_standard_track)

All returned models expose a unified interface matching ATMS:
  - forward(x, subject_ids) → (batch, 1024)
  - loss_func(feat_a, feat_b, logit_scale)  (ClipLoss)
  - get_logit_scale() → scalar tensor
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bha.models.encoders.atms import ATMS, ATMS_v2
from bha.models.encoders.brain_vit import BrainViT
from bha.models.encoders.brainvit_spatiotemporal import BrainViTSpatioTemporal
from bha.models.encoders.dha_encoder import DHA
from bha.models.encoders.time_separate_decoding import TimeSeparateDecoding
from bha.losses.contrastive import ClipLoss, ChunkedClipLoss
from bha.models.encoders.phoneme_track_encoders import (
    TimeConvNextEncoder, ConvLSTMEncoder, TCNEncoder, SEANetEncoder,
)


# ─────────────────────────────────────────────────────────────────────────────
# UBP backbone components (copied from Uncertainty-aware-Blur-Prior/base/eeg_backbone.py)
# ─────────────────────────────────────────────────────────────────────────────

class _ResidualAdd(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.f = f

    def forward(self, x):
        return x + self.f(x)


class _FlattenHead(nn.Module):
    def forward(self, x):
        return x.contiguous().view(x.size(0), -1)


class _EEGProjectLayer(nn.Module):
    """Flatten raw EEG → MLP projection to z_dim.

    Normal mode (info_bottleneck=False):
        Linear(input, z_dim) → ResidualAdd[GELU+Linear(z_dim,z_dim)+Drop] → LayerNorm(z_dim)
        Output: z_dim

    Info-bottleneck mode (info_bottleneck=True):
        Linear(input, z_dim) → Linear(z_dim, 1024) → LayerNorm(1024)
        Output: 1024 (always)
        Two linear layers regardless of z_dim to keep architecture consistent across all dims.
    """

    def __init__(self, z_dim, c_num, timesteps, drop_proj=0.3, info_bottleneck=False):
        super().__init__()
        self.input_dim = c_num * (timesteps[1] - timesteps[0])
        if info_bottleneck:
            self.model = nn.Sequential(
                nn.Linear(self.input_dim, z_dim),
                nn.Linear(z_dim, 1024),
                nn.LayerNorm(1024),
            )
        else:
            self.model = nn.Sequential(
                nn.Linear(self.input_dim, z_dim),
                _ResidualAdd(nn.Sequential(
                    nn.GELU(),
                    nn.Linear(z_dim, z_dim),
                    nn.Dropout(drop_proj),
                )),
                nn.LayerNorm(z_dim),
            )
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def forward(self, x):
        x = x.reshape(x.shape[0], self.input_dim)
        return self.model(x)


class _BaseModel(nn.Module):
    """Shared head for CNN-based UBP backbones: backbone → flatten → project.

    embedding_dim is inferred automatically by running a dummy forward through
    self.backbone on the expected input shape (1, 1, c_num, T).  Subclasses must
    set self.backbone first and then call self._init_project(c_num, timesteps).
    """

    def __init__(self, z_dim, c_num, timesteps):
        super().__init__()
        self._z_dim = z_dim
        self.backbone = None   # set by subclass before _init_project()
        self.project = None    # built by _init_project()
        self.logit_scale = None  # built by _init_project()

    def _init_project(self, c_num, timesteps):
        """Compute embedding_dim via a dummy forward, then build project head."""
        T = timesteps[1] - timesteps[0]
        with torch.no_grad():
            dummy = torch.zeros(1, 1, c_num, T)
            out = self.backbone(dummy)
        embedding_dim = out.reshape(1, -1).shape[1]
        z_dim = self._z_dim
        self.project = nn.Sequential(
            _FlattenHead(),
            nn.Linear(embedding_dim, z_dim),
            _ResidualAdd(nn.Sequential(
                nn.GELU(),
                nn.Linear(z_dim, z_dim),
                nn.Dropout(0.5),
            )),
            nn.LayerNorm(z_dim),
        )
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.backbone(x)
        return self.project(x)


class _Shallownet(_BaseModel):
    def __init__(self, z_dim, c_num, timesteps):
        super().__init__(z_dim, c_num, timesteps)
        self.backbone = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25), (1, 1)),
            nn.Conv2d(40, 40, (c_num, 1), (1, 1)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.AvgPool2d((1, 51), (1, 5)),
            nn.Dropout(0.5),
        )
        self._init_project(c_num, timesteps)


class _Deepnet(_BaseModel):
    def __init__(self, z_dim, c_num, timesteps):
        super().__init__(z_dim, c_num, timesteps)
        self.backbone = nn.Sequential(
            nn.Conv2d(1, 25, (1, 10), (1, 1)),
            nn.Conv2d(25, 25, (c_num, 1), (1, 1)),
            nn.BatchNorm2d(25),
            nn.ELU(),
            nn.MaxPool2d((1, 2), (1, 2)),
            nn.Dropout(0.5),
            nn.Conv2d(25, 50, (1, 10), (1, 1)),
            nn.BatchNorm2d(50),
            nn.ELU(),
            nn.MaxPool2d((1, 2), (1, 2)),
            nn.Dropout(0.5),
            nn.Conv2d(50, 100, (1, 10), (1, 1)),
            nn.BatchNorm2d(100),
            nn.ELU(),
            nn.MaxPool2d((1, 2), (1, 2)),
            nn.Dropout(0.5),
            nn.Conv2d(100, 200, (1, 10), (1, 1)),
            nn.BatchNorm2d(200),
            nn.ELU(),
            nn.MaxPool2d((1, 2), (1, 2)),
            nn.Dropout(0.5),
        )
        self._init_project(c_num, timesteps)


class _EEGnet(_BaseModel):
    def __init__(self, z_dim, c_num, timesteps):
        super().__init__(z_dim, c_num, timesteps)
        self.backbone = nn.Sequential(
            nn.Conv2d(1, 8, (1, 64), (1, 1)),
            nn.BatchNorm2d(8),
            nn.Conv2d(8, 16, (c_num, 1), (1, 1)),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.AvgPool2d((1, 2), (1, 2)),
            nn.Dropout(0.5),
            nn.Conv2d(16, 16, (1, 16), (1, 1)),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.Dropout2d(0.5),
        )
        self._init_project(c_num, timesteps)


class _TSconv(_BaseModel):
    def __init__(self, z_dim, c_num, timesteps):
        super().__init__(z_dim, c_num, timesteps)
        self.backbone = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25), (1, 1)),
            nn.AvgPool2d((1, 51), (1, 5)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Conv2d(40, 40, (c_num, 1), (1, 1)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Dropout(0.5),
        )
        self._init_project(c_num, timesteps)


_UBP_BACKBONES = {
    "shallownet": _Shallownet,
    "deepnet": _Deepnet,
    "eegnet": _EEGnet,
    "tsconv": _TSconv,
    "projlayer": _EEGProjectLayer,
    "convnext": TimeConvNextEncoder,
    "convlstm": ConvLSTMEncoder,
    "tcn": TCNEncoder,
    "seanet": SEANetEncoder,
}


# ─────────────────────────────────────────────────────────────────────────────
# Unified wrapper
# ─────────────────────────────────────────────────────────────────────────────

class UBPEncoder(nn.Module):
    """
    Wrapper around UBP backbone models to match the ATMS interface.

    Differences handled:
      - UBP forward is forward(x); wrapper accepts and ignores subject_ids
      - Wrapper exposes get_logit_scale() with optional softplus
      - Wrapper adds loss_func (ClipLoss) for compatibility with train.py
    """

    def __init__(self, backbone_name, num_channels=63, z_dim=1024,
                 timesteps=None, use_softplus_temp=True,
                 clip_chunk_size: int = 0, **kwargs):
        super().__init__()
        if timesteps is None:
            timesteps = [0, 250]

        if backbone_name not in _UBP_BACKBONES:
            raise ValueError(
                f"Unknown UBP backbone '{backbone_name}'. "
                f"Choose from: {list(_UBP_BACKBONES.keys())}"
            )

        fwd_weight = kwargs.pop("fwd_weight", 0.5)

        # _EEGProjectLayer accepts info_bottleneck; all other UBP backbones do not.
        if backbone_name != "projlayer":
            kwargs.pop("info_bottleneck", None)

        self.backbone = _UBP_BACKBONES[backbone_name](
            z_dim=z_dim, c_num=num_channels, timesteps=timesteps, **kwargs
        )
        self.use_softplus_temp = use_softplus_temp
        if clip_chunk_size > 0:
            self.loss_func = ChunkedClipLoss(chunk_size=clip_chunk_size,
                                             fwd_weight=fwd_weight)
        else:
            self.loss_func = ClipLoss(fwd_weight=fwd_weight)

    @property
    def logit_scale(self):
        return self.backbone.logit_scale

    def get_logit_scale(self):
        if self.use_softplus_temp:
            return F.softplus(self.backbone.logit_scale)
        return self.backbone.logit_scale.exp()

    def forward(self, x, subject_ids=None, **kwargs):
        return self.backbone(x)


# ─────────────────────────────────────────────────────────────────────────────
# Image feature projection for bottleneck experiments
# ─────────────────────────────────────────────────────────────────────────────

def build_img_proj(clip_dim: int = 1024, bottleneck_dim: int = 1024) -> nn.Module:
    """Build a projection layer that maps CLIP image features to bottleneck_dim.

    When bottleneck_dim == clip_dim this returns nn.Identity() (zero overhead).
    Otherwise a Linear + LayerNorm projection is returned.
    """
    if bottleneck_dim == clip_dim:
        return nn.Identity()
    return nn.Sequential(
        nn.Linear(clip_dim, bottleneck_dim),
        nn.LayerNorm(bottleneck_dim),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Public factory
# ─────────────────────────────────────────────────────────────────────────────

ARCH_REGISTRY = {
    "atms":    (True, None),
    "atms_legacy": (True, None),
    "atms_subject_all": (True, None),
    "atms_v2": (True, None),
    "atms_v2_subject_all": (True, None),
    "brainvit": (False, None),
    "brainvit_patch2d": (False, None),
    "dha":     (False, None),
    "time_separate_decoding": (False, None),
    **{name: (False, name) for name in _UBP_BACKBONES},
}


def build_encoder(arch, num_channels=63, use_softplus_temp=False,
                  use_film=False, film_hidden=128,
                  use_hypernetwork=False, hypernet_rank=4, hypernet_hidden=256,
                  hypernet_scale=1.0,
                  eeg_time_window=None,
                  num_latents=1024,
                  info_bottleneck=False,
                  **kwargs):
    """
    Factory to create an EEG encoder model.

    Args:
        arch:              architecture name (see ARCH_REGISTRY)
        num_channels:      number of EEG channels (17 or 63)
        use_softplus_temp: apply Softplus to logit_scale
        use_film:          wrap atms / atms_v2 with FiLM subject-adaptation gates
                           (ignored for non-ATMS architectures). When True the
                           returned model is ATMSwithFiLM / ATMSv2withFiLM.
                           Mutually exclusive with use_hypernetwork.
        film_hidden:       hidden width of the SubjectFiLMGenerator MLP
                           (default 128; only used when use_film=True).
        use_hypernetwork:  enable HyperNetwork-based subject adaptation.
                           The HyperNetwork generates per-subject LoRA (A, B)
                           matrices for the projection layers.
                           Mutually exclusive with use_film.
                           forward() accepts support_eeg or lora_pairs kwargs.
        hypernet_rank:     LoRA rank r (default 4; try 4–8).
        hypernet_hidden:   HyperNetwork hidden dim (default 256).
        hypernet_scale:    LoRA scaling factor α (default 1.0).
        eeg_time_window:   [start, end] sample indices into the 250-sample EEG
                           recording.  None or [0, 250] → full signal (default).
                           Determines the encoder's expected input length.  The
                           caller is responsible for slicing EEG tensors to
                           x[..., start:end] before each forward pass.
        num_latents:       output embedding dimension (default 1024). Controls
                           the information bottleneck — both the EEG encoder
                           and the image projection must use the same value.
        brainvit_*:        BrainViT canonical/readout settings.
        dha_*:             DHA-only architecture settings forwarded through
                           ``kwargs`` (patch size, width, depth, heads, drops).
        **kwargs:          extra args forwarded to the constructor

    Returns:
        nn.Module with forward(x, subject_ids[, support_eeg/lora_pairs]) → (batch, num_latents),
        loss_func, and get_logit_scale()
    """
    if eeg_time_window is None:
        eeg_time_window = [0, 250]
    t_start, t_end = int(eeg_time_window[0]), int(eeg_time_window[1])
    seq_len = t_end - t_start        # length of the EEG window the encoder sees
    timesteps = [t_start, t_end]     # passed to UBP-type encoders
    arch = arch.lower()
    if arch not in ARCH_REGISTRY:
        raise ValueError(
            f"Unknown architecture '{arch}'. "
            f"Available: {list(ARCH_REGISTRY.keys())}"
        )

    is_atms, backbone_key = ARCH_REGISTRY[arch]

    if use_film and use_hypernetwork:
        raise ValueError("use_film and use_hypernetwork are mutually exclusive.")

    # ── HyperNetwork variants ────────────────────────────────────────────────
    if use_hypernetwork and is_atms:
        from bha.models.encoders.lora_encoder import ATMSwithLoRA, ATMSv2withLoRA
        cls = ATMSv2withLoRA if arch == "atms_v2" else ATMSwithLoRA
        lora_kwargs = {k: v for k, v in kwargs.items()
                       if k not in ("fwd_weight", "info_bottleneck")}
        return cls(
            num_channels=num_channels,
            sequence_length=seq_len,
            use_softplus_temp=use_softplus_temp,
            lora_rank=hypernet_rank,
            lora_hidden=hypernet_hidden,
            lora_scale=hypernet_scale,
            num_latents=num_latents,
            **lora_kwargs,
        )

    if use_hypernetwork and arch == "projlayer":
        from bha.models.encoders.lora_encoder import ProjLayerWithLoRA
        return ProjLayerWithLoRA(
            num_channels=num_channels,
            z_dim=num_latents,
            timesteps=timesteps,
            use_softplus_temp=use_softplus_temp,
            lora_rank=hypernet_rank,
            lora_hidden=hypernet_hidden,
            lora_scale=hypernet_scale,
            info_bottleneck=info_bottleneck,
        )

    if use_hypernetwork and not is_atms and arch != "projlayer":
        import warnings
        warnings.warn(
            f"use_hypernetwork=True is not supported for arch='{arch}'. "
            f"HyperNetwork is only available for atms, atms_v2, and projlayer. "
            f"Falling back to plain {arch} (no HyperNetwork).",
            stacklevel=2,
        )

    # ── FiLM variants (atms / atms_v2 only) ──────────────────────────────────
    if use_film and is_atms:
        from bha.models.encoders.film_encoder import ATMSwithFiLM, ATMSv2withFiLM
        cls = ATMSv2withFiLM if arch == "atms_v2" else ATMSwithFiLM
        return cls(
            num_channels=num_channels,
            sequence_length=seq_len,
            use_softplus_temp=use_softplus_temp,
            film_hidden=film_hidden,
            num_latents=num_latents,
            **kwargs,
        )

    if arch == "brainvit":
        return BrainViT(
            num_channels=num_channels,
            sequence_length=seq_len,
            use_softplus_temp=use_softplus_temp,
            num_latents=num_latents,
            info_bottleneck=info_bottleneck,
            **kwargs,
        )
    if arch == "brainvit_patch2d":
        return BrainViTSpatioTemporal(
            num_channels=num_channels,
            sequence_length=seq_len,
            use_softplus_temp=use_softplus_temp,
            num_latents=num_latents,
            info_bottleneck=info_bottleneck,
            **kwargs,
        )
    if arch in {"atms_v2", "atms_v2_subject_all"}:
        _atms_ablation = os.environ.get("ATMS_V2_ABLATION", "").strip().lower()
        if arch == "atms_v2_subject_all":
            if _atms_ablation and _atms_ablation != "keep_subject_token":
                raise ValueError(
                    "atms_v2_subject_all cannot be combined with a different "
                    f"ATMS_V2_ABLATION={_atms_ablation!r}"
                )
            _atms_ablation = "keep_subject_token"
        if _atms_ablation:
            from bha.models.readouts.atms_v2_ablation import ATMSv2Ablation
            return ATMSv2Ablation(
                variant=_atms_ablation,
                num_channels=num_channels,
                sequence_length=seq_len,
                use_softplus_temp=use_softplus_temp,
                num_latents=num_latents,
                info_bottleneck=info_bottleneck,
                **kwargs,
            )
        return ATMS_v2(
            num_channels=num_channels,
            sequence_length=seq_len,
            use_softplus_temp=use_softplus_temp,
            num_latents=num_latents,
            info_bottleneck=info_bottleneck,
            **kwargs,
        )
    elif arch == "dha":
        fwd_weight = kwargs.pop("fwd_weight", 0.5)
        return DHA(
            num_channels=num_channels,
            sequence_length=seq_len,
            use_softplus_temp=use_softplus_temp,
            num_latents=num_latents,
            info_bottleneck=info_bottleneck,
            fwd_weight=fwd_weight,
            **kwargs,
        )
    elif arch == "time_separate_decoding":
        fwd_weight = kwargs.pop("fwd_weight", 0.5)
        return TimeSeparateDecoding(
            num_channels=num_channels,
            sequence_length=seq_len,
            use_softplus_temp=use_softplus_temp,
            num_latents=num_latents,
            info_bottleneck=info_bottleneck,
            fwd_weight=fwd_weight,
            **kwargs,
        )
    elif is_atms:
        return ATMS(
            num_channels=num_channels,
            sequence_length=seq_len,
            use_softplus_temp=use_softplus_temp,
            num_latents=num_latents,
            info_bottleneck=info_bottleneck,
            legacy_subject_token=(arch == "atms_legacy"),
            keep_subject_token=(arch == "atms_subject_all"),
            **kwargs,
        )
    else:
        return UBPEncoder(
            backbone_name=backbone_key,
            num_channels=num_channels,
            z_dim=num_latents,
            use_softplus_temp=use_softplus_temp,
            timesteps=timesteps,
            info_bottleneck=info_bottleneck,
            **kwargs,
        )
