"""TimeSeparateDecoding: additive per-time-point visual decoding.

Each EEG time point is decoded independently from its full channel vector.
A shared spatial frontend extracts a compact representation with channel-axis
convolution and attention pooling.  Every time point then owns an independent
low-dimensional-to-visual projection matrix.  The T visual predictions are
summed, so there is no temporal convolution, temporal attention, recurrence,
or hidden-state exchange between time points.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bha.losses.contrastive import ClipLoss


class SpatialChannelEncoder(nn.Module):
    """Shared per-time-point spatial convolution and attention pooling."""

    def __init__(
        self,
        num_channels: int,
        spatial_dim: int = 32,
        spatial_kernel_size: int = 5,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if spatial_dim <= 0:
            raise ValueError(f"spatial_dim must be positive, got {spatial_dim}")
        if spatial_kernel_size <= 0 or spatial_kernel_size % 2 == 0:
            raise ValueError(
                "spatial_kernel_size must be a positive odd integer, "
                f"got {spatial_kernel_size}"
            )

        self.num_channels = int(num_channels)
        self.spatial_dim = int(spatial_dim)
        self.output_dim = 2 * self.spatial_dim

        # Both convolutions operate strictly on the channel axis of one time
        # point. The pointwise branch retains electrode-specific amplitudes;
        # the wider branch adds local cross-electrode context.
        self.pointwise = nn.Conv1d(1, self.spatial_dim, kernel_size=1)
        self.spatial_conv = nn.Conv1d(
            1,
            self.spatial_dim,
            kernel_size=spatial_kernel_size,
            padding=spatial_kernel_size // 2,
        )
        self.channel_embedding = nn.Parameter(
            torch.zeros(1, self.spatial_dim, self.num_channels)
        )
        num_groups = min(8, self.spatial_dim)
        while self.spatial_dim % num_groups != 0:
            num_groups -= 1
        self.norm = nn.GroupNorm(num_groups, self.spatial_dim)
        self.attention_score = nn.Conv1d(
            self.spatial_dim, 1, kernel_size=1
        )
        self.dropout = nn.Dropout(dropout)

        nn.init.trunc_normal_(self.channel_embedding, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != 1 or x.shape[2] != self.num_channels:
            raise ValueError(
                "SpatialChannelEncoder expects [N, 1, C] with "
                f"C={self.num_channels}, got {tuple(x.shape)}"
            )

        features = self.pointwise(x) + self.spatial_conv(x)
        features = self.dropout(F.gelu(self.norm(features + self.channel_embedding)))

        # Attention pooling selects informative electrodes for this particular
        # sample/time point. Mean pooling supplies a stable all-channel path.
        attention = self.attention_score(features).softmax(dim=-1)
        attended = (features * attention).sum(dim=-1)
        averaged = features.mean(dim=-1)
        return torch.cat([attended, averaged], dim=-1)


class TimeSeparateDecoding(nn.Module):
    """T independent spatial-to-visual heads whose predictions are summed.

    ``time_projection[t]`` has shape ``[output_dim, spatial_feature_dim]`` and
    belongs only to time point ``t``.  A single tensor stores the T matrices for
    efficient batched contraction, but no parameter is shared across its time
    slices.
    """

    def __init__(
        self,
        num_channels: int = 63,
        sequence_length: int = 250,
        num_latents: int = 1024,
        spatial_dim: int = 32,
        spatial_kernel_size: int = 5,
        dropout: float = 0.2,
        time_chunk_size: int = 25,
        use_softplus_temp: bool = False,
        info_bottleneck: bool = False,
        fwd_weight: float = 0.5,
    ) -> None:
        super().__init__()
        if sequence_length <= 0:
            raise ValueError(
                f"sequence_length must be positive, got {sequence_length}"
            )
        if num_latents <= 0:
            raise ValueError(f"num_latents must be positive, got {num_latents}")
        if time_chunk_size <= 0:
            raise ValueError(
                f"time_chunk_size must be positive, got {time_chunk_size}"
            )
        if info_bottleneck:
            raise ValueError(
                "TimeSeparateDecoding already maps each time point directly to "
                "the requested visual dimension; info_bottleneck is unsupported"
            )

        self.num_channels = int(num_channels)
        self.sequence_length = int(sequence_length)
        self.num_latents = int(num_latents)
        self.time_chunk_size = int(time_chunk_size)
        self.use_softplus_temp = bool(use_softplus_temp)

        self.spatial_encoder = SpatialChannelEncoder(
            num_channels=self.num_channels,
            spatial_dim=spatial_dim,
            spatial_kernel_size=spatial_kernel_size,
            dropout=dropout,
        )
        spatial_feature_dim = self.spatial_encoder.output_dim

        # [T, 1024, H]: T fully independent low-D -> visual projections.
        self.time_projection = nn.Parameter(
            torch.empty(
                self.sequence_length,
                self.num_latents,
                spatial_feature_dim,
            )
        )
        self.output_bias = nn.Parameter(torch.zeros(self.num_latents))
        nn.init.trunc_normal_(self.time_projection, std=0.02)

        self.logit_scale = nn.Parameter(
            torch.ones([]) * np.log(1 / 0.07)
        )
        self.loss_func = ClipLoss(fwd_weight=fwd_weight)

    def get_logit_scale(self) -> torch.Tensor:
        if self.use_softplus_temp:
            return F.softplus(self.logit_scale)
        return self.logit_scale.exp()

    def forward(
        self,
        x: torch.Tensor,
        subject_ids: torch.Tensor = None,
        lora_pairs=None,
    ) -> torch.Tensor:
        del subject_ids, lora_pairs
        if x.ndim != 3 or x.shape[1:] != (
            self.num_channels,
            self.sequence_length,
        ):
            raise ValueError(
                "TimeSeparateDecoding expects [B, C, T] with "
                f"C={self.num_channels}, T={self.sequence_length}, "
                f"got {tuple(x.shape)}"
            )

        batch = x.shape[0]
        output = x.new_zeros(batch, self.num_latents)
        # Chunking limits peak B*T*C spatial activations. Each chunk still uses
        # only matching time slices and is accumulated additively.
        for start in range(0, self.sequence_length, self.time_chunk_size):
            end = min(start + self.time_chunk_size, self.sequence_length)
            chunk_len = end - start
            per_time = x[:, :, start:end].permute(0, 2, 1).reshape(
                batch * chunk_len, 1, self.num_channels
            )
            spatial = self.spatial_encoder(per_time).reshape(
                batch, chunk_len, -1
            )
            output = output + torch.einsum(
                "bth,toh->bo",
                spatial,
                self.time_projection[start:end],
            )

        # Variance-preserving additive aggregation of T independent models.
        return output / math.sqrt(self.sequence_length) + self.output_bias
