"""Spatiotemporal BrainViT with 1x5 EEG patches and relative 3-D RoPE.

The input ``[B,C,T]`` is tokenised exactly like a 2-D ViT image using a
``Conv2d`` patch projection with kernel/stride ``(1, patch_size_t)``.  For the
THINGS-EEG2 default this yields ``63 x 50 = 3150`` tokens.  A full 3150-token
attention matrix is unnecessarily expensive, so each block factorises global
mixing into temporal attention within every electrode and spatial attention
across electrodes at every time patch.  The axes can be composed serially or
computed as parallel branches followed by a learned token-wise feature gate.

Both attention axes receive the same relative ``(x,y,t)`` RoPE coordinates.
Learned absolute electrode-ID and time-patch-ID embeddings are added before
the Transformer, so the model can retain event-locked latency while RoPE still
supplies relative geometry and relative temporal offsets.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from bha.models.encoders.atms import FlattenHead, Proj_eeg_v2
from bha.models.readouts.atms_v2_ablation import LearnedQueryResamplerV2
from bha.data.eeg_montage import (
    MontageRoPE3D,
    THINGS_EEG2_GRID_XY,
    THINGS_EEG2_SUBJECT_MONTAGE_XY,
)
from bha.losses.contrastive import ClipLoss


class RoPETransformerLayer(nn.Module):
    """ViT encoder layer with optional 3-D rotary Q/K positions."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ff_dim: int,
        dropout: float,
        use_rope3d: bool = True,
    ) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = int(dim) // self.num_heads
        self.inner_dim = self.num_heads * self.head_dim
        self.qkv = nn.Linear(dim, 3 * self.inner_dim)
        self.output = nn.Linear(self.inner_dim, dim)
        self.rotary = MontageRoPE3D(self.head_dim) if use_rope3d else None
        self.attention_dropout = float(dropout)
        self.residual_dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(
        self, tokens: Tensor, positions: Tensor | None = None
    ) -> Tensor:
        batch, length, _ = tokens.shape
        query, key, value = self.qkv(tokens).chunk(3, dim=-1)
        query = query.view(batch, length, self.num_heads, self.head_dim)
        key = key.view(batch, length, self.num_heads, self.head_dim)
        value = value.view(batch, length, self.num_heads, self.head_dim)
        if self.rotary is not None:
            if positions is None:
                raise ValueError("3-D RoPE attention requires position coordinates")
            query, key = self.rotary(query, key, positions)
        attended = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            dropout_p=self.attention_dropout if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(
            batch, length, self.inner_dim
        )
        tokens = self.norm1(
            tokens + self.residual_dropout(self.output(attended))
        )
        return self.norm2(tokens + self.ffn(tokens))


class AxialSpatioTemporalBlock(nn.Module):
    """Configurable axial attention block on ``[B,C,P,D]``."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ff_dim: int,
        dropout: float,
        use_rope3d: bool = True,
        axial_order: str = "temporal_then_spatial",
    ) -> None:
        super().__init__()
        if dim // num_heads < 6:
            raise ValueError(
                f"dim={dim}, heads={num_heads} leaves too few values for 3-D RoPE"
            )
        order = str(axial_order).strip().lower()
        if order not in {
            "temporal_then_spatial",
            "spatial_then_temporal",
            "parallel_gated",
        }:
            raise ValueError(
                "axial_order must be 'temporal_then_spatial', "
                "'spatial_then_temporal', or 'parallel_gated', "
                f"got {axial_order!r}"
            )
        self.axial_order = order

        def make_layer() -> RoPETransformerLayer:
            return RoPETransformerLayer(
                dim=dim,
                num_heads=num_heads,
                ff_dim=ff_dim,
                dropout=dropout,
                use_rope3d=use_rope3d,
            )

        self.temporal_attention = make_layer()
        self.spatial_attention = make_layer()
        if self.axial_order == "parallel_gated":
            # A dynamic gate is predicted independently for every
            # electrode/time-patch token and feature.  Zero initialisation
            # starts the parallel model at an unbiased 50/50 mixture while
            # preserving gradients into both attention branches and the gate.
            self.parallel_gate = nn.Linear(2 * dim, dim)
            nn.init.zeros_(self.parallel_gate.weight)
            nn.init.zeros_(self.parallel_gate.bias)
            self.parallel_fusion_norm = nn.LayerNorm(dim)
        else:
            self.parallel_gate = None
            self.parallel_fusion_norm = None

    def forward(
        self, tokens: Tensor, positions: Tensor | None = None
    ) -> Tensor:
        if tokens.ndim != 4:
            raise ValueError(
                f"Axial block expects [B,C,P,D], got {tuple(tokens.shape)}"
            )
        if positions is not None and positions.shape != (*tokens.shape[:3], 3):
            raise ValueError(
                "Position grid must be [B,C,P,3], got "
                f"{tuple(positions.shape)} for tokens {tuple(tokens.shape)}"
            )
        batch, channels, patches, dim = tokens.shape

        def temporal_pass(current: Tensor) -> Tensor:
            temporal_tokens = current.reshape(
                batch * channels, patches, dim
            )
            temporal_positions = (
                positions.reshape(batch * channels, patches, 3)
                if positions is not None
                else None
            )
            temporal_tokens = self.temporal_attention(
                temporal_tokens, temporal_positions
            )
            return temporal_tokens.reshape(batch, channels, patches, dim)

        def spatial_pass(current: Tensor) -> Tensor:
            spatial_tokens = current.permute(0, 2, 1, 3).reshape(
                batch * patches, channels, dim
            )
            spatial_positions = (
                positions.permute(0, 2, 1, 3).reshape(
                    batch * patches, channels, 3
                )
                if positions is not None
                else None
            )
            spatial_tokens = self.spatial_attention(
                spatial_tokens, spatial_positions
            )
            return spatial_tokens.reshape(
                batch, patches, channels, dim
            ).permute(0, 2, 1, 3).contiguous()

        if self.axial_order == "parallel_gated":
            temporal_tokens = temporal_pass(tokens)
            spatial_tokens = spatial_pass(tokens)
            gate = torch.sigmoid(
                self.parallel_gate(
                    torch.cat((spatial_tokens, temporal_tokens), dim=-1)
                )
            )
            fused = gate * spatial_tokens + (1.0 - gate) * temporal_tokens
            return self.parallel_fusion_norm(fused)
        if self.axial_order == "spatial_then_temporal":
            return temporal_pass(spatial_pass(tokens))
        return spatial_pass(temporal_pass(tokens))


class BrainViTSpatioTemporal(nn.Module):
    """BrainViT over the full electrode-by-time patch grid."""

    supports_subject_montage = True
    MAX_CHANNELS = 63
    VISUAL_CHANNEL_START = 46
    VISUAL_CHANNELS = 17

    def __init__(
        self,
        num_channels: int = 63,
        sequence_length: int = 250,
        num_subjects: int = 10,
        num_latents: int = 1024,
        num_queries: int = 16,
        transformer_layers: int = 1,
        model_dim: int = 250,
        ff_dim: int | None = None,
        transformer_heads: int = 4,
        patch_size_t: int = 5,
        patch_signal_gain: float = 4.0,
        temporal_summary_queries: int = 4,
        position_encoding: str = "absolute_ids_plus_rope3d",
        axial_order: str = "temporal_then_spatial",
        spatial_rope_source: str = "captrak",
        train_visual_probability: float = 0.0,
        dropout: float = 0.25,
        use_bfloat16: bool = True,
        use_softplus_temp: bool = False,
        info_bottleneck: bool = False,
        fwd_weight: float = 0.5,
        **kwargs,
    ) -> None:
        super().__init__()
        if kwargs:
            unexpected = ", ".join(sorted(kwargs))
            raise TypeError(
                f"Unexpected BrainViTSpatioTemporal arguments: {unexpected}"
            )
        if num_channels not in {self.MAX_CHANNELS, self.VISUAL_CHANNELS}:
            raise ValueError(
                "BrainViTSpatioTemporal supports the experiment channel counts "
                f"17 or 63, got {num_channels}"
            )
        if sequence_length % patch_size_t != 0:
            raise ValueError(
                f"sequence_length={sequence_length} must be divisible by "
                f"patch_size_t={patch_size_t}"
            )
        if model_dim <= 0 or transformer_layers <= 0:
            raise ValueError("model_dim and transformer_layers must be positive")
        if patch_signal_gain <= 0:
            raise ValueError("patch_signal_gain must be positive")
        if temporal_summary_queries <= 0:
            raise ValueError("temporal_summary_queries must be positive")
        if transformer_heads <= 0:
            raise ValueError("transformer_heads must be positive")
        source = str(spatial_rope_source).strip().lower()
        if source not in {"captrak", "grid"}:
            raise ValueError(
                "spatial_rope_source must be 'captrak' or 'grid', got "
                f"{spatial_rope_source!r}"
            )
        position_mode = str(position_encoding).strip().lower()
        if position_mode not in {
            "absolute_ids",
            "absolute_ids_plus_rope3d",
        }:
            raise ValueError(
                "position_encoding must be 'absolute_ids' or "
                f"'absolute_ids_plus_rope3d', got {position_encoding!r}"
            )
        if not 0.0 <= train_visual_probability <= 1.0:
            raise ValueError("train_visual_probability must lie in [0,1]")

        self.num_channels = int(num_channels)
        self.sequence_length = int(sequence_length)
        self.num_subjects = int(num_subjects)
        self.num_queries = int(num_queries)
        self.transformer_layers = int(transformer_layers)
        self.model_dim = int(model_dim)
        self.patch_size_t = int(patch_size_t)
        self.temporal_summary_queries = int(temporal_summary_queries)
        self.patch_signal_gain = nn.Parameter(
            torch.tensor(float(patch_signal_gain))
        )
        self.num_time_patches = self.sequence_length // self.patch_size_t
        self.position_encoding = position_mode
        self.use_rope3d = position_mode == "absolute_ids_plus_rope3d"
        self.axial_order = str(axial_order).strip().lower()
        if self.axial_order not in {
            "temporal_then_spatial",
            "spatial_then_temporal",
            "parallel_gated",
        }:
            raise ValueError(
                "axial_order must be 'temporal_then_spatial', "
                "'spatial_then_temporal', or 'parallel_gated', "
                f"got {axial_order!r}"
            )
        # The absolute-ID-only model needs no subject montage metadata. This
        # lets --disable_subject_token pass subject_ids=None for the exact
        # electrode-ID + time-ID experiment.
        self.supports_subject_montage = self.use_rope3d
        self.spatial_rope_source = source
        self.train_visual_probability = float(train_visual_probability)
        self.use_bfloat16 = bool(use_bfloat16)
        self.subject_conditioning_enabled = True

        self.patch_projection = nn.Conv2d(
            1,
            self.model_dim,
            kernel_size=(1, self.patch_size_t),
            stride=(1, self.patch_size_t),
            bias=False,
        )
        self.electrode_embedding = nn.Parameter(
            torch.zeros(1, self.MAX_CHANNELS, 1, self.model_dim)
        )
        nn.init.trunc_normal_(self.electrode_embedding, std=0.02)
        self.time_patch_embedding = nn.Parameter(
            torch.zeros(1, 1, self.num_time_patches, self.model_dim)
        )
        nn.init.trunc_normal_(self.time_patch_embedding, std=0.02)
        self.subject_embedding = nn.Embedding(
            self.num_subjects, self.model_dim
        )
        nn.init.trunc_normal_(self.subject_embedding.weight, std=0.02)
        self.input_dropout = nn.Dropout(dropout)

        self.register_buffer(
            "subject_captrak_xy",
            THINGS_EEG2_SUBJECT_MONTAGE_XY.clone(),
            persistent=False,
        )
        self.register_buffer(
            "grid_xy", THINGS_EEG2_GRID_XY.clone(), persistent=False
        )
        self.blocks = nn.ModuleList(
            [
                AxialSpatioTemporalBlock(
                    dim=self.model_dim,
                    num_heads=int(transformer_heads),
                    ff_dim=int(ff_dim or max(4 * self.model_dim, 256)),
                    dropout=float(dropout),
                    use_rope3d=self.use_rope3d,
                    axial_order=self.axial_order,
                )
                for _ in range(self.transformer_layers)
            ]
        )
        self.output_norm = nn.LayerNorm(self.model_dim)

        resampler_heads = 5 if self.model_dim % 5 == 0 else 4
        if self.model_dim % resampler_heads != 0:
            raise ValueError(
                f"model_dim={self.model_dim} is incompatible with resampler heads"
            )
        # Direct near-uniform K-query readout over all C*P=3150 local tokens
        # averages away event-related activity at initialisation.  A learned
        # signed projection over the ordered temporal axis preserves latency
        # contrasts while reducing P patches to K_t summaries per electrode.
        # Every C*P token still participates in axial (x,y,t)-RoPE attention.
        self.temporal_summary_projection = nn.Linear(
            self.num_time_patches,
            self.temporal_summary_queries,
            bias=False,
        )
        self.temporal_summary_norm = nn.LayerNorm(self.model_dim)
        self.resampler = LearnedQueryResamplerV2(
            num_queries=self.num_queries,
            feature_dim=self.model_dim,
            num_heads=resampler_heads,
            dropout=float(dropout),
        )
        self.projection = nn.Sequential(
            FlattenHead(),
            Proj_eeg_v2(
                embedding_dim=self.num_queries * self.model_dim,
                proj_dim=num_latents,
                info_bottleneck=info_bottleneck,
            ),
        )
        self.logit_scale = nn.Parameter(
            torch.ones([]) * np.log(1 / 0.07)
        )
        self.use_softplus_temp = bool(use_softplus_temp)
        self.loss_func = ClipLoss(fwd_weight=fwd_weight)

    def set_subject_conditioning_enabled(self, enabled: bool) -> None:
        self.subject_conditioning_enabled = bool(enabled)

    def get_logit_scale(self) -> Tensor:
        if self.use_softplus_temp:
            return F.softplus(self.logit_scale)
        return self.logit_scale.exp()

    def _electrode_ids(self, channels: int, device: torch.device) -> Tensor:
        if channels == self.MAX_CHANNELS:
            return torch.arange(channels, device=device, dtype=torch.long)
        if channels == self.VISUAL_CHANNELS:
            return torch.arange(
                self.VISUAL_CHANNEL_START,
                self.MAX_CHANNELS,
                device=device,
                dtype=torch.long,
            )
        raise ValueError(f"Expected 17 or 63 EEG channels, got {channels}")

    def _select_training_channels(self, eeg: Tensor) -> Tensor:
        if (
            self.training
            and eeg.shape[1] == self.MAX_CHANNELS
            and self.train_visual_probability > 0
            and torch.rand((), device=eeg.device)
            < self.train_visual_probability
        ):
            return eeg[:, self.VISUAL_CHANNEL_START :, :]
        return eeg

    def _position_grid(
        self,
        batch_size: int,
        electrode_ids: Tensor,
        subject_ids: Tensor | None,
        dtype: torch.dtype,
    ) -> Tensor:
        if self.spatial_rope_source == "captrak":
            if subject_ids is None:
                spatial = self.subject_captrak_xy[0].index_select(
                    0, electrode_ids
                ).unsqueeze(0).expand(batch_size, -1, -1)
            else:
                ids = subject_ids.to(
                    device=electrode_ids.device, dtype=torch.long
                )
                if ids.shape != (batch_size,):
                    raise ValueError(
                        f"subject_ids must be [{batch_size}], got {tuple(ids.shape)}"
                    )
                if torch.any(ids < 0) or torch.any(
                    ids >= self.subject_captrak_xy.shape[0]
                ):
                    raise ValueError("subject_ids must use zero-based rows 0..9")
                spatial = self.subject_captrak_xy.index_select(
                    0, ids
                ).index_select(1, electrode_ids)
        else:
            spatial = self.grid_xy.index_select(0, electrode_ids)
            spatial = spatial.unsqueeze(0).expand(batch_size, -1, -1)

        spatial = spatial.to(dtype=dtype)
        time = torch.arange(
            self.num_time_patches,
            device=electrode_ids.device,
            dtype=dtype,
        )
        spatial = spatial[:, :, None, :].expand(
            batch_size,
            electrode_ids.numel(),
            self.num_time_patches,
            2,
        )
        time = time[None, None, :, None].expand(
            batch_size,
            electrode_ids.numel(),
            self.num_time_patches,
            1,
        )
        return torch.cat((spatial, time), dim=-1)

    def forward(
        self, eeg: Tensor, subject_ids: Tensor | None, lora_pairs=None
    ) -> Tensor:
        use_amp = self.use_bfloat16 and eeg.is_cuda
        with torch.autocast(
            device_type=eeg.device.type,
            dtype=torch.bfloat16,
            enabled=use_amp,
        ):
            output = self._forward_impl(eeg, subject_ids, lora_pairs)
        # Keep contrastive loss and exported embeddings in FP32 while the
        # expensive patch Transformer uses A800-native BF16 tensor cores.
        return output.float()

    def _forward_impl(
        self, eeg: Tensor, subject_ids: Tensor | None, lora_pairs=None
    ) -> Tensor:
        del lora_pairs
        if eeg.ndim != 3 or eeg.shape[-1] != self.sequence_length:
            raise ValueError(
                f"Expected EEG [B,C,{self.sequence_length}], got {tuple(eeg.shape)}"
            )
        eeg = self._select_training_channels(eeg)
        electrode_ids = self._electrode_ids(eeg.shape[1], eeg.device)

        tokens = self.patch_projection(eeg.unsqueeze(1))
        tokens = tokens * self.patch_signal_gain
        tokens = tokens.permute(0, 2, 3, 1).contiguous()
        expected = (
            eeg.shape[0],
            eeg.shape[1],
            self.num_time_patches,
            self.model_dim,
        )
        if tokens.shape != expected:
            raise RuntimeError(
                f"1x{self.patch_size_t} tokenisation produced "
                f"{tuple(tokens.shape)}, expected {expected}"
            )
        tokens = tokens + self.electrode_embedding.index_select(
            1, electrode_ids
        )
        tokens = tokens + self.time_patch_embedding
        if self.subject_conditioning_enabled and subject_ids is not None:
            ids = subject_ids.to(device=eeg.device, dtype=torch.long)
            if torch.any(ids < 0) or torch.any(ids >= self.num_subjects):
                raise ValueError(
                    f"learned subject IDs must lie in [0,{self.num_subjects - 1}]"
                )
            tokens = tokens + self.subject_embedding(ids)[:, None, None, :]
        tokens = self.input_dropout(tokens)

        positions = (
            self._position_grid(
                batch_size=eeg.shape[0],
                electrode_ids=electrode_ids,
                subject_ids=subject_ids,
                dtype=tokens.dtype,
            )
            if self.use_rope3d
            else None
        )
        for block in self.blocks:
            tokens = block(tokens, positions)
        tokens = self.output_norm(tokens)
        tokens = self.temporal_summary_projection(
            tokens.transpose(-2, -1)
        ).transpose(-2, -1)
        tokens = self.temporal_summary_norm(tokens)
        tokens = tokens.reshape(eeg.shape[0], -1, self.model_dim)
        return self.projection(self.resampler(tokens))


__all__ = [
    "RoPETransformerLayer",
    "AxialSpatioTemporalBlock",
    "BrainViTSpatioTemporal",
]
