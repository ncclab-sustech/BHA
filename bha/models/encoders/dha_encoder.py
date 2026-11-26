"""DHA: Dense Hierarchical Attention for EEG retrieval.

DHA models an EEG trial as a two-dimensional channel-by-time signal instead
of treating every complete channel trace as one token.  The encoder has four
stages:

1. A selectable token generator on the ``C x T`` EEG plane: direct ViT-style
   non-overlapping 2-D patches, or a Mantis-inspired multi-view embedder.
2. An optional multi-scale depthwise local mixer on the 2-D patch grid.
3. A learnable CLS token plus fixed 2-D sine/cosine patch positions.
4. Transformer blocks with learnable 2-D relative position bias.
5. A gated residual readout that combines CLS with the mean patch state before
   projection into the global visual embedding space.

The public interface intentionally matches ATMS/ATMS_v2 so that DHA can be
used by the existing retrieval-only training and evaluation pipeline without
changing the visual target or the contrastive loss implementation.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bha.losses.contrastive import ClipLoss


PatchSize = Union[int, Sequence[int]]


def _to_2tuple(value: PatchSize) -> Tuple[int, int]:
    if isinstance(value, int):
        return value, value
    if len(value) != 2:
        raise ValueError(f"patch_size must be an int or a pair, got {value!r}")
    return int(value[0]), int(value[1])


def _sincos_1d(length: int, dim: int) -> torch.Tensor:
    """Return a fixed 1-D sine/cosine table with shape ``[length, dim]``."""
    if dim % 2 != 0:
        raise ValueError(f"1-D sine/cosine dimension must be even, got {dim}")
    positions = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    frequencies = torch.arange(dim // 2, dtype=torch.float32)
    frequencies = 1.0 / (10000 ** (frequencies / max(dim // 2, 1)))
    phases = positions * frequencies.unsqueeze(0)
    return torch.cat([phases.sin(), phases.cos()], dim=1)


def build_2d_sincos_position_embedding(
    grid_size: Tuple[int, int], embed_dim: int
) -> torch.Tensor:
    """Build separable 2-D absolute positions for channel/time patch indices.

    Half of the dimensions encode the channel-patch coordinate and half encode
    the temporal-patch coordinate.  The result is flattened in row-major
    ``(channel, time)`` order and has shape ``[1, N, D]``.
    """
    if embed_dim % 4 != 0:
        raise ValueError(
            f"DHA embed_dim must be divisible by 4 for 2-D sine/cosine "
            f"positions, got {embed_dim}"
        )
    grid_c, grid_t = grid_size
    axis_dim = embed_dim // 2
    channel_pos = _sincos_1d(grid_c, axis_dim)
    temporal_pos = _sincos_1d(grid_t, axis_dim)
    channel_pos = channel_pos[:, None, :].expand(grid_c, grid_t, axis_dim)
    temporal_pos = temporal_pos[None, :, :].expand(grid_c, grid_t, axis_dim)
    return torch.cat([channel_pos, temporal_pos], dim=-1).reshape(
        1, grid_c * grid_t, embed_dim
    )


class EEGPatchEmbedding2D(nn.Module):
    """Create ViT-like tokens from non-overlapping patches on ``C x T``."""

    def __init__(
        self,
        num_channels: int,
        sequence_length: int,
        patch_size: PatchSize,
        embed_dim: int,
    ) -> None:
        super().__init__()
        patch_c, patch_t = _to_2tuple(patch_size)
        if patch_c <= 0 or patch_t <= 0:
            raise ValueError(f"patch dimensions must be positive, got {patch_size}")

        self.num_channels = int(num_channels)
        self.sequence_length = int(sequence_length)
        self.patch_size = (patch_c, patch_t)
        self.grid_size = (
            math.ceil(self.num_channels / patch_c),
            math.ceil(self.sequence_length / patch_t),
        )
        self.pad_channels = self.grid_size[0] * patch_c - self.num_channels
        self.pad_time = self.grid_size[1] * patch_t - self.sequence_length
        self.num_patches = self.grid_size[0] * self.grid_size[1]

        self.projection = nn.Conv2d(
            1,
            embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            bias=False,
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        if x.ndim != 3:
            raise ValueError(f"DHA expects EEG [B, C, T], got {tuple(x.shape)}")
        if x.shape[1] != self.num_channels or x.shape[2] != self.sequence_length:
            raise ValueError(
                "DHA input shape does not match its configured channel/time axes: "
                f"expected [B, {self.num_channels}, {self.sequence_length}], "
                f"got {tuple(x.shape)}"
            )

        x = x.unsqueeze(1)  # [B, 1, C, T]
        if self.pad_channels or self.pad_time:
            # F.pad order for 4-D tensors: (left, right, top, bottom).
            x = F.pad(x, (0, self.pad_time, 0, self.pad_channels))
        x = self.projection(x)                       # [B, D, C_p, T_p]
        tokens = x.flatten(2).transpose(1, 2)       # [B, N, D]
        return self.norm(tokens), self.grid_size


class EEGChannelLinearEmbedding(nn.Module):
    """Encode each electrode's complete waveform as one channel token.

    Unlike non-overlapping C x T patchification, this tokenizer never merges
    electrodes or temporal segments before attention.  A shared dense map sees
    the complete T-sample waveform of each electrode and produces exactly C
    tokens arranged on a C x 1 grid.
    """

    def __init__(
        self,
        num_channels: int,
        sequence_length: int,
        embed_dim: int,
    ) -> None:
        super().__init__()
        self.num_channels = int(num_channels)
        self.sequence_length = int(sequence_length)
        self.grid_size = (self.num_channels, 1)
        self.num_patches = self.num_channels
        self.projection = nn.Linear(self.sequence_length, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        if x.ndim != 3 or x.shape[1:] != (
            self.num_channels,
            self.sequence_length,
        ):
            raise ValueError(
                "DHA channel-linear embedding expects [B, C, T] with "
                f"C={self.num_channels}, T={self.sequence_length}, "
                f"got {tuple(x.shape)}"
            )
        return self.norm(self.projection(x)), self.grid_size


class MantisScalarEncoder(nn.Module):
    """Encode one scalar at a particular numerical scale."""

    def __init__(self, scale: float, hidden_dim: int) -> None:
        super().__init__()
        self.scale = float(scale)
        self.weight = nn.Parameter(torch.empty(1, hidden_dim))
        self.bias = nn.Parameter(torch.empty(1, hidden_dim))
        self.norm = nn.LayerNorm(hidden_dim)
        nn.init.uniform_(self.weight)
        nn.init.uniform_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x * self.weight + self.scale * self.bias)


class MantisMultiScaleScalarEncoder(nn.Module):
    """Multi-scale scalar representation used by the Mantis tokenizer."""

    DEFAULT_SCALES = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4)

    def __init__(
        self,
        hidden_dim: int,
        scales: Tuple[float, ...] = DEFAULT_SCALES,
        epsilon: float = 1.1,
    ) -> None:
        super().__init__()
        self.epsilon = float(epsilon)
        self.register_buffer(
            "scales", torch.tensor(scales, dtype=torch.float32), persistent=False
        )
        self.encoders = nn.ModuleList(
            [MantisScalarEncoder(scale, hidden_dim) for scale in scales]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, 1].  Scales closest to the scalar magnitude receive the
        # largest normalized interpolation weight.
        scales = self.scales.to(device=x.device, dtype=x.dtype)
        scale_ratio = x.abs() / scales.view(1, 1, -1)
        weights = torch.reciprocal(
            torch.log(scale_ratio + self.epsilon).abs().clamp_min(1e-6)
        )
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        encoded = torch.stack([encoder(x) for encoder in self.encoders], dim=-2)
        return (encoded * weights.unsqueeze(-1)).sum(dim=-2)


class _MantisEEGPatchEmbedding2DBase(nn.Module):
    """Shared Mantis-style multi-view tokenizer on an EEG ``C x T`` grid.

    MantisV2's original Token Generator Unit operates on one univariate time
    series at a time.  This adaptation preserves its four information sources
    while pooling them into the same two-dimensional patch grid as DHA:

    - instance-normalized raw EEG after a local channel/temporal convolution;
    - instance-normalized first-order temporal differences after another
      local channel/temporal convolution;
    - unnormalized mean of every ``C x T`` patch;
    - unnormalized standard deviation of every ``C x T`` patch.

    The branch features are concatenated, linearly projected, and normalized.
    ``branch_dim`` controls the width of the two full-resolution convolutional
    maps independently from the final DHA token dimension.  Setting it equal
    to ``embed_dim`` reproduces the original wide adaptation; using the
    original Mantis-scale width (256) produces the memory-conscious lite
    adaptation.
    Concept adapted from https://github.com/vfeofanov/mantis (Apache-2.0).
    """

    def __init__(
        self,
        num_channels: int,
        sequence_length: int,
        patch_size: PatchSize,
        embed_dim: int,
        branch_dim: int,
        temporal_kernel_size: int = 41,
        scalar_dim: int = 32,
    ) -> None:
        super().__init__()
        patch_c, patch_t = _to_2tuple(patch_size)
        if patch_c <= 0 or patch_t <= 0:
            raise ValueError(f"patch dimensions must be positive, got {patch_size}")
        if temporal_kernel_size <= 0 or temporal_kernel_size % 2 == 0:
            raise ValueError(
                "DHA Mantis temporal kernel size must be a positive odd integer, "
                f"got {temporal_kernel_size}"
            )
        if scalar_dim <= 0:
            raise ValueError(f"DHA Mantis scalar_dim must be positive, got {scalar_dim}")
        if branch_dim <= 0:
            raise ValueError(f"DHA Mantis branch_dim must be positive, got {branch_dim}")

        self.num_channels = int(num_channels)
        self.sequence_length = int(sequence_length)
        self.patch_size = (patch_c, patch_t)
        self.branch_dim = int(branch_dim)
        self.grid_size = (
            math.ceil(self.num_channels / patch_c),
            math.ceil(self.sequence_length / patch_t),
        )
        self.pad_channels = self.grid_size[0] * patch_c - self.num_channels
        self.pad_time = self.grid_size[1] * patch_t - self.sequence_length
        self.num_patches = self.grid_size[0] * self.grid_size[1]

        # An odd channel kernel preserves the padded C x T resolution.  For an
        # even patch height, use the next odd receptive field as in MantisV1.
        channel_kernel_size = patch_c if patch_c % 2 else patch_c + 1
        kernel_size = (channel_kernel_size, int(temporal_kernel_size))
        padding = (channel_kernel_size // 2, temporal_kernel_size // 2)
        self.signal_convolution = nn.Conv2d(
            1, self.branch_dim, kernel_size=kernel_size, padding=padding
        )
        self.difference_convolution = nn.Conv2d(
            1, self.branch_dim, kernel_size=kernel_size, padding=padding
        )
        self.signal_norm = nn.LayerNorm(self.branch_dim)
        self.difference_norm = nn.LayerNorm(self.branch_dim)
        self.mean_encoder = MantisMultiScaleScalarEncoder(scalar_dim)
        self.std_encoder = MantisMultiScaleScalarEncoder(scalar_dim)
        self.projection = nn.Linear(
            2 * self.branch_dim + 2 * scalar_dim, embed_dim
        )
        self.output_norm = nn.LayerNorm(embed_dim)

    @staticmethod
    def _instance_normalize(x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True, unbiased=False)
        return (x - mean) / (std + 1e-5)

    def _pad(self, x: torch.Tensor) -> torch.Tensor:
        return F.pad(x, (0, self.pad_time, 0, self.pad_channels))

    def _convolutional_tokens(
        self,
        x: torch.Tensor,
        convolution: nn.Conv2d,
        norm: nn.LayerNorm,
    ) -> torch.Tensor:
        features = convolution(self._pad(x).unsqueeze(1))
        features = norm(features.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        features = F.avg_pool2d(
            features, kernel_size=self.patch_size, stride=self.patch_size
        )
        return features.flatten(2).transpose(1, 2)

    def _statistical_tokens(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        patch_c, patch_t = self.patch_size
        patches = self._pad(x).unfold(1, patch_c, patch_c).unfold(
            2, patch_t, patch_t
        )
        patch_mean = patches.mean(dim=(-2, -1)).flatten(1).unsqueeze(-1)
        patch_std = patches.std(
            dim=(-2, -1), unbiased=False
        ).flatten(1).unsqueeze(-1)
        return self.mean_encoder(patch_mean), self.std_encoder(patch_std)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        if x.ndim != 3:
            raise ValueError(f"DHA expects EEG [B, C, T], got {tuple(x.shape)}")
        if x.shape[1] != self.num_channels or x.shape[2] != self.sequence_length:
            raise ValueError(
                "DHA input shape does not match its configured channel/time axes: "
                f"expected [B, {self.num_channels}, {self.sequence_length}], "
                f"got {tuple(x.shape)}"
            )

        normalized_signal = self._instance_normalize(x)
        temporal_difference = F.pad(torch.diff(x, dim=-1), (0, 1))
        normalized_difference = self._instance_normalize(temporal_difference)
        signal_tokens = self._convolutional_tokens(
            normalized_signal, self.signal_convolution, self.signal_norm
        )
        difference_tokens = self._convolutional_tokens(
            normalized_difference,
            self.difference_convolution,
            self.difference_norm,
        )
        mean_tokens, std_tokens = self._statistical_tokens(x)
        tokens = torch.cat(
            [signal_tokens, difference_tokens, mean_tokens, std_tokens], dim=-1
        )
        return self.output_norm(self.projection(tokens)), self.grid_size


class MantisWideEEGPatchEmbedding2D(_MantisEEGPatchEmbedding2DBase):
    """Wide 2-D Mantis adaptation with full-resolution width ``embed_dim``.

    This is the repository's original Mantis adaptation.  It is retained as a
    separately named architecture for checkpoint compatibility and honest
    compute reporting; at DHA's default width it materializes two very large
    full-resolution feature maps before patch pooling.
    """

    def __init__(
        self,
        num_channels: int,
        sequence_length: int,
        patch_size: PatchSize,
        embed_dim: int,
        temporal_kernel_size: int = 41,
        scalar_dim: int = 32,
    ) -> None:
        super().__init__(
            num_channels=num_channels,
            sequence_length=sequence_length,
            patch_size=patch_size,
            embed_dim=embed_dim,
            branch_dim=embed_dim,
            temporal_kernel_size=temporal_kernel_size,
            scalar_dim=scalar_dim,
        )


class MantisLiteEEGPatchEmbedding2D(_MantisEEGPatchEmbedding2DBase):
    """Memory-conscious 2-D Mantis adaptation with narrow local branches.

    The raw-signal and first-difference branches retain Mantis' convolution,
    normalization, and mean-pooling order, but use a configurable narrow width
    (256 by default, matching the original Mantis hidden size).  Their pooled
    features and the patch mean/std encodings are projected to DHA's 1280-D
    token space only after the 13 x 13 grid has been formed.
    """

    def __init__(
        self,
        num_channels: int,
        sequence_length: int,
        patch_size: PatchSize,
        embed_dim: int,
        temporal_kernel_size: int = 41,
        scalar_dim: int = 32,
        branch_dim: int = 256,
    ) -> None:
        super().__init__(
            num_channels=num_channels,
            sequence_length=sequence_length,
            patch_size=patch_size,
            embed_dim=embed_dim,
            branch_dim=branch_dim,
            temporal_kernel_size=temporal_kernel_size,
            scalar_dim=scalar_dim,
        )


# Backward-compatible import: the old generic name always meant the wide
# adaptation.  New configurations should use the explicit wide/lite names.
MantisEEGPatchEmbedding2D = MantisWideEEGPatchEmbedding2D


class RelativePositionBias2D(nn.Module):
    """Learnable full-grid 2-D relative bias.

    For two patches ``i`` and ``j`` the attention bias is

    ``bias(i, j) = bias_channel(delta_channel) + bias_time(delta_time)``.

    This keeps the two physical axes explicit while avoiding a large dense
    ``(2*C-1) x (2*T-1)`` parameter table.  The CLS token has no physical
    coordinate, so its CLS→CLS, CLS→patch, and patch→CLS biases are learned
    separately per attention head.
    """

    def __init__(self, grid_size: Tuple[int, int], num_heads: int) -> None:
        super().__init__()
        grid_c, grid_t = grid_size
        self.grid_size = (grid_c, grid_t)
        self.num_heads = num_heads
        self.channel_bias = nn.Parameter(torch.zeros(2 * grid_c - 1, num_heads))
        self.temporal_bias = nn.Parameter(torch.zeros(2 * grid_t - 1, num_heads))
        self.cls_bias = nn.Parameter(torch.zeros(3, num_heads))

        coords = torch.stack(
            torch.meshgrid(
                torch.arange(grid_c),
                torch.arange(grid_t),
                indexing="ij",
            )
        ).flatten(1)  # [2, N]
        relative = coords[:, :, None] - coords[:, None, :]  # [2, N, N]
        self.register_buffer(
            "channel_index", relative[0] + grid_c - 1, persistent=False
        )
        self.register_buffer(
            "temporal_index", relative[1] + grid_t - 1, persistent=False
        )

        nn.init.trunc_normal_(self.channel_bias, std=0.02)
        nn.init.trunc_normal_(self.temporal_bias, std=0.02)
        nn.init.trunc_normal_(self.cls_bias, std=0.02)

    def forward(self) -> torch.Tensor:
        patch_bias = (
            self.channel_bias[self.channel_index]
            + self.temporal_bias[self.temporal_index]
        )  # [N, N, H]
        patch_bias = patch_bias.permute(2, 0, 1).contiguous()  # [H, N, N]
        num_patches = patch_bias.shape[-1]
        cls_to_cls = self.cls_bias[0].view(self.num_heads, 1, 1)
        cls_to_patch = self.cls_bias[1].view(
            self.num_heads, 1, 1
        ).expand(-1, 1, num_patches)
        patch_to_cls = self.cls_bias[2].view(
            self.num_heads, 1, 1
        ).expand(-1, num_patches, 1)
        top = torch.cat([cls_to_cls, cls_to_patch], dim=2)
        bottom = torch.cat([patch_to_cls, patch_bias], dim=2)
        return torch.cat([top, bottom], dim=1)  # [H, 1+N, 1+N]


class RelativeSelfAttention2D(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        attention_dropout: float,
        projection_dropout: float,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
            )
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.attention_dropout = float(attention_dropout)
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=True)
        self.projection = nn.Linear(embed_dim, embed_dim)
        self.projection_dropout = nn.Dropout(projection_dropout)

    def forward(self, x: torch.Tensor, relative_bias: torch.Tensor) -> torch.Tensor:
        batch, tokens, channels = x.shape
        qkv = self.qkv(x).reshape(
            batch, tokens, 3, self.num_heads, self.head_dim
        )
        qkv = qkv.permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(0)  # each [B, H, N, D_h]

        dropout_p = self.attention_dropout if self.training else 0.0
        if hasattr(F, "scaled_dot_product_attention"):
            attended = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=relative_bias.unsqueeze(0),
                dropout_p=dropout_p,
            )
        else:  # Compatibility with older PyTorch releases.
            logits = (query @ key.transpose(-2, -1)) * self.scale
            logits = logits + relative_bias.unsqueeze(0)
            weights = F.softmax(logits, dim=-1)
            weights = F.dropout(weights, p=dropout_p, training=self.training)
            attended = weights @ value

        attended = attended.transpose(1, 2).reshape(batch, tokens, channels)
        return self.projection_dropout(self.projection(attended))


class FeedForward(nn.Module):
    def __init__(self, embed_dim: int, mlp_ratio: float, dropout: float) -> None:
        super().__init__()
        hidden_dim = int(embed_dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DHABlock(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
        attention_dropout: float,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attention = RelativeSelfAttention2D(
            embed_dim,
            num_heads,
            attention_dropout=attention_dropout,
            projection_dropout=dropout,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.feed_forward = FeedForward(embed_dim, mlp_ratio, dropout)

    def forward(self, x: torch.Tensor, relative_bias: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.norm1(x), relative_bias)
        return x + self.feed_forward(self.norm2(x))


class DHALocalMixer2D(nn.Module):
    """Lightweight multi-scale local mixing on the channel-time patch grid.

    Patch tokens are restored to ``[B, D, C_p, T_p]`` and processed by three
    depthwise branches: local 3x3 context, channel-axis 3x1 context, and a
    wider temporal 1x5 context. A bottleneck pointwise MLP mixes feature
    channels before a layer-scaled residual returns to token layout.
    """

    def __init__(
        self,
        embed_dim: int,
        bottleneck_ratio: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if not 0.0 < bottleneck_ratio <= 1.0:
            raise ValueError(
                "DHA local mixer bottleneck ratio must be in (0, 1], "
                f"got {bottleneck_ratio}"
            )
        hidden_dim = max(64, int(embed_dim * bottleneck_ratio))
        self.embed_dim = int(embed_dim)
        self.norm = nn.LayerNorm(embed_dim)
        self.depthwise_branches = nn.ModuleList(
            [
                nn.Conv2d(
                    embed_dim,
                    embed_dim,
                    kernel_size=(3, 3),
                    padding=(1, 1),
                    groups=embed_dim,
                    bias=False,
                ),
                nn.Conv2d(
                    embed_dim,
                    embed_dim,
                    kernel_size=(3, 1),
                    padding=(1, 0),
                    groups=embed_dim,
                    bias=False,
                ),
                nn.Conv2d(
                    embed_dim,
                    embed_dim,
                    kernel_size=(1, 5),
                    padding=(0, 2),
                    groups=embed_dim,
                    bias=False,
                ),
            ]
        )
        self.branch_logits = nn.Parameter(torch.zeros(len(self.depthwise_branches)))
        self.channel_mixer = nn.Sequential(
            nn.Conv2d(embed_dim, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(hidden_dim, embed_dim, kernel_size=1),
            nn.Dropout(dropout),
        )
        self.layer_scale = nn.Parameter(torch.full((embed_dim,), 0.1))

    def forward(
        self, tokens: torch.Tensor, grid_size: Tuple[int, int]
    ) -> torch.Tensor:
        batch, num_tokens, channels = tokens.shape
        grid_c, grid_t = grid_size
        if channels != self.embed_dim or num_tokens != grid_c * grid_t:
            raise ValueError(
                "DHA local mixer received an incompatible patch grid: "
                f"tokens={tuple(tokens.shape)}, grid={grid_size}, "
                f"embed_dim={self.embed_dim}"
            )

        features = self.norm(tokens).transpose(1, 2).reshape(
            batch, channels, grid_c, grid_t
        )
        weights = self.branch_logits.softmax(dim=0)
        mixed = sum(
            weight * branch(features)
            for weight, branch in zip(weights, self.depthwise_branches)
        )
        mixed = self.channel_mixer(mixed)
        mixed = mixed.flatten(2).transpose(1, 2)
        return tokens + mixed * self.layer_scale.view(1, 1, -1)


class DHAGatedPatchReadout(nn.Module):
    """Fuse CLS with a direct mean-pooled patch residual.

    The learned per-dimension gate starts at 0.5, so every output has a direct
    path from all final patch tokens while retaining CLS as the primary global
    summary token.
    """

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.patch_norm = nn.LayerNorm(embed_dim)
        self.patch_projection = nn.Linear(embed_dim, embed_dim)
        self.gate_logits = nn.Parameter(torch.zeros(embed_dim))
        self.output_norm = nn.LayerNorm(embed_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 3 or tokens.shape[1] < 2:
            raise ValueError(
                "DHA gated readout expects [B, 1+N, D] with at least one patch, "
                f"got {tuple(tokens.shape)}"
            )
        cls_state = tokens[:, 0]
        patch_state = self.patch_norm(tokens[:, 1:].mean(dim=1))
        patch_state = self.patch_projection(patch_state)
        gate = self.gate_logits.sigmoid().view(1, -1)
        return self.output_norm(cls_state + gate * patch_state)


class DHAPostBHAConvReadout(nn.Module):
    """BHA-style convolutional readout on the post-Transformer patch grid.

    This preserves the topology of ATMS_v2 ``PatchEmbedding_v2``: parallel
    overlapping temporal convolutions, BatchNorm+ELU, a 9-row local spatial
    convolution, global spatial collapse, Dropout(0.5), and a 1x1 projection.
    The 1/3/5/7 kernels operate on DHA's 13-step token grid; copying BHA's raw
    5/15/25/51 kernels onto that short grid would mostly convolve padding.
    """

    def __init__(
        self,
        embed_dim: int,
        grid_size: Tuple[int, int],
        output_channels: int = 40,
        branch_channels: int = 16,
        temporal_kernels: Tuple[int, ...] = (1, 3, 5, 7),
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        grid_c, grid_t = grid_size
        if grid_c < 9:
            raise ValueError(
                "DHA post-BHA convolution requires at least 9 channel patches, "
                f"got grid_size={grid_size}"
            )
        if any(kernel <= 0 or kernel % 2 == 0 for kernel in temporal_kernels):
            raise ValueError(
                "DHA post-BHA kernels must be positive odd integers, "
                f"got {temporal_kernels}"
            )

        self.embed_dim = int(embed_dim)
        self.grid_size = (int(grid_c), int(grid_t))
        self.output_channels = int(output_channels)
        total_branch_channels = branch_channels * len(temporal_kernels)
        spatial_mid_rows = grid_c - 8

        self.temporal_branches = nn.ModuleList(
            [
                nn.Conv2d(
                    self.embed_dim,
                    branch_channels,
                    kernel_size=(1, kernel),
                    padding=(0, kernel // 2),
                    bias=False,
                )
                for kernel in temporal_kernels
            ]
        )
        self.temporal_norm = nn.Sequential(
            nn.BatchNorm2d(total_branch_channels),
            nn.ELU(),
        )
        self.spatial1 = nn.Sequential(
            nn.Conv2d(
                total_branch_channels,
                total_branch_channels,
                kernel_size=(9, 1),
                bias=False,
            ),
            nn.BatchNorm2d(total_branch_channels),
            nn.ELU(),
        )
        self.spatial2 = nn.Sequential(
            nn.Conv2d(
                total_branch_channels,
                self.output_channels,
                kernel_size=(spatial_mid_rows, 1),
                bias=False,
            ),
            nn.BatchNorm2d(self.output_channels),
            nn.ELU(),
        )
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Conv2d(
            self.output_channels, self.output_channels, kernel_size=1
        )
        self.output_dim = self.output_channels * grid_t

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        if patch_tokens.ndim != 3:
            raise ValueError(
                "DHA post-BHA convolution expects [B, N, D], "
                f"got {tuple(patch_tokens.shape)}"
            )
        batch, num_tokens, channels = patch_tokens.shape
        grid_c, grid_t = self.grid_size
        if num_tokens != grid_c * grid_t or channels != self.embed_dim:
            raise ValueError(
                "DHA post-BHA convolution received an incompatible grid: "
                f"tokens={tuple(patch_tokens.shape)}, grid={self.grid_size}, "
                f"embed_dim={self.embed_dim}"
            )

        features = patch_tokens.transpose(1, 2).reshape(
            batch, channels, grid_c, grid_t
        )
        features = self.temporal_norm(
            torch.cat(
                [branch(features) for branch in self.temporal_branches], dim=1
            )
        )
        features = self.spatial1(features)
        features = self.spatial2(features)
        features = self.projection(self.dropout(features))
        return features.flatten(1)


class DHAPostSpatialOnlyReadout(nn.Module):
    """Purely spatial post-Transformer readout on the DHA patch grid.

    A pointwise projection replaces BHA's parallel temporal branches.  Every
    convolution has temporal width one, so this module never mixes adjacent
    time patches.  It retains BHA's local 9-row electrode mixer, global
    electrode collapse, BatchNorm+ELU, Dropout, and final pointwise projection.
    Temporal coordinates remain available to the Transformer and to the final
    flattened readout, but no post-Transformer temporal convolution is used.
    """

    def __init__(
        self,
        embed_dim: int,
        grid_size: Tuple[int, int],
        hidden_channels: int = 64,
        output_channels: int = 40,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        grid_c, grid_t = grid_size
        if grid_c < 9:
            raise ValueError(
                "DHA post-spatial-only readout requires at least 9 channel "
                f"patches, got grid_size={grid_size}"
            )

        self.embed_dim = int(embed_dim)
        self.grid_size = (int(grid_c), int(grid_t))
        self.output_channels = int(output_channels)
        spatial_mid_rows = grid_c - 8

        self.pointwise = nn.Sequential(
            nn.Conv2d(
                self.embed_dim,
                hidden_channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(hidden_channels),
            nn.ELU(),
        )
        self.spatial1 = nn.Sequential(
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=(9, 1),
                bias=False,
            ),
            nn.BatchNorm2d(hidden_channels),
            nn.ELU(),
        )
        self.spatial2 = nn.Sequential(
            nn.Conv2d(
                hidden_channels,
                self.output_channels,
                kernel_size=(spatial_mid_rows, 1),
                bias=False,
            ),
            nn.BatchNorm2d(self.output_channels),
            nn.ELU(),
        )
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Conv2d(
            self.output_channels, self.output_channels, kernel_size=1
        )
        self.output_dim = self.output_channels * grid_t

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        if patch_tokens.ndim != 3:
            raise ValueError(
                "DHA post-spatial-only readout expects [B, N, D], "
                f"got {tuple(patch_tokens.shape)}"
            )
        batch, num_tokens, channels = patch_tokens.shape
        grid_c, grid_t = self.grid_size
        if num_tokens != grid_c * grid_t or channels != self.embed_dim:
            raise ValueError(
                "DHA post-spatial-only readout received an incompatible grid: "
                f"tokens={tuple(patch_tokens.shape)}, grid={self.grid_size}, "
                f"embed_dim={self.embed_dim}"
            )

        features = patch_tokens.transpose(1, 2).reshape(
            batch, channels, grid_c, grid_t
        )
        features = self.pointwise(features)
        features = self.spatial1(features)
        features = self.spatial2(features)
        features = self.projection(self.dropout(features))
        return features.flatten(1)


class DHAProjectionHead(nn.Module):
    """Map the final CLS token to the retrieval embedding dimension."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        dropout: float,
        info_bottleneck: bool,
        clip_dim: int = 1024,
    ) -> None:
        super().__init__()
        self.info_bottleneck = bool(info_bottleneck)
        self.input_projection = nn.Linear(input_dim, output_dim)
        if self.info_bottleneck:
            self.output_projection = nn.Linear(output_dim, clip_dim)
            self.norm = nn.LayerNorm(clip_dim)
        else:
            self.residual_mlp = nn.Sequential(
                nn.GELU(),
                nn.Linear(output_dim, output_dim),
                nn.Dropout(dropout),
            )
            self.norm = nn.LayerNorm(output_dim)

    def forward(self, cls_token: torch.Tensor) -> torch.Tensor:
        projected = self.input_projection(cls_token)
        if self.info_bottleneck:
            return self.norm(self.output_projection(projected))
        return self.norm(projected + self.residual_mlp(projected))


class DHA(nn.Module):
    """Dense Hierarchical Attention encoder with an ATMS-compatible API."""

    def __init__(
        self,
        num_channels: int = 63,
        sequence_length: int = 250,
        num_subjects: int = 10,
        num_latents: int = 1024,
        patch_size: PatchSize = (1, 10),
        patch_embedding_type: str = "conv2d",
        mantis_kernel_size: int = 41,
        mantis_scalar_dim: int = 32,
        mantis_branch_dim: int = 256,
        embed_dim: int = 1280,
        depth: int = 4,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.2,
        attention_dropout: float = 0.1,
        use_local_mixer: bool = False,
        local_mixer_bottleneck_ratio: float = 0.25,
        use_gated_pool: bool = False,
        use_concat_pool: bool = False,
        use_post_bha_conv: bool = False,
        use_post_spatial_only: bool = False,
        use_softplus_temp: bool = False,
        info_bottleneck: bool = False,
        fwd_weight: float = 0.5,
    ) -> None:
        super().__init__()
        if depth <= 0:
            raise ValueError(f"DHA depth must be positive, got {depth}")

        self.num_channels = int(num_channels)
        self.sequence_length = int(sequence_length)
        self.num_latents = int(num_latents)
        self.patch_size = _to_2tuple(patch_size)
        self.patch_embedding_type = str(patch_embedding_type).lower()
        if self.patch_embedding_type == "mantis":
            # Historical checkpoints/configs used the ambiguous "mantis"
            # label for what is now explicitly called mantis_wide.
            self.patch_embedding_type = "mantis_wide"
        self.embed_dim = int(embed_dim)
        self.depth = int(depth)
        self.num_heads = int(num_heads)
        self.use_local_mixer = bool(use_local_mixer)
        self.use_gated_pool = bool(use_gated_pool)
        self.use_concat_pool = bool(use_concat_pool)
        self.use_post_bha_conv = bool(use_post_bha_conv)
        self.use_post_spatial_only = bool(use_post_spatial_only)
        self.use_softplus_temp = use_softplus_temp
        if self.use_gated_pool and (
            self.use_concat_pool
            or self.use_post_bha_conv
            or self.use_post_spatial_only
        ):
            raise ValueError(
                "DHA gated pooling cannot be combined with concat or a "
                "post-Transformer convolutional readout"
            )
        if self.use_post_bha_conv and self.use_post_spatial_only:
            raise ValueError(
                "DHA post-BHA and post-spatial-only readouts are mutually "
                "exclusive"
            )

        if self.patch_embedding_type == "conv2d":
            self.patch_embedding = EEGPatchEmbedding2D(
                num_channels=self.num_channels,
                sequence_length=self.sequence_length,
                patch_size=self.patch_size,
                embed_dim=self.embed_dim,
            )
        elif self.patch_embedding_type == "channel_linear":
            self.patch_embedding = EEGChannelLinearEmbedding(
                num_channels=self.num_channels,
                sequence_length=self.sequence_length,
                embed_dim=self.embed_dim,
            )
        elif self.patch_embedding_type == "mantis_wide":
            self.patch_embedding = MantisWideEEGPatchEmbedding2D(
                num_channels=self.num_channels,
                sequence_length=self.sequence_length,
                patch_size=self.patch_size,
                embed_dim=self.embed_dim,
                temporal_kernel_size=mantis_kernel_size,
                scalar_dim=mantis_scalar_dim,
            )
        elif self.patch_embedding_type == "mantis_lite":
            self.patch_embedding = MantisLiteEEGPatchEmbedding2D(
                num_channels=self.num_channels,
                sequence_length=self.sequence_length,
                patch_size=self.patch_size,
                embed_dim=self.embed_dim,
                temporal_kernel_size=mantis_kernel_size,
                scalar_dim=mantis_scalar_dim,
                branch_dim=mantis_branch_dim,
            )
        else:
            raise ValueError(
                "DHA patch_embedding_type must be 'conv2d', "
                "'channel_linear', 'mantis_wide', or 'mantis_lite' "
                "('mantis' is a legacy alias for wide), "
                f"got {patch_embedding_type!r}"
            )
        self.grid_size = self.patch_embedding.grid_size
        self.num_patches = self.patch_embedding.num_patches
        self.local_mixer = (
            DHALocalMixer2D(
                embed_dim=self.embed_dim,
                bottleneck_ratio=local_mixer_bottleneck_ratio,
                dropout=dropout,
            )
            if self.use_local_mixer
            else nn.Identity()
        )

        absolute_position = build_2d_sincos_position_embedding(
            self.grid_size, self.embed_dim
        )
        self.register_buffer(
            "absolute_position", absolute_position, persistent=False
        )
        self.relative_position = RelativePositionBias2D(
            self.grid_size, self.num_heads
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))

        # The extra row supports the repository's current one-based within-
        # subject IDs (sub-01 -> 1, ..., sub-10 -> 10).  Zero-based IDs used by
        # multi-subject training are also valid; checkpoints remain mode-local.
        self.subject_embedding = nn.Embedding(num_subjects + 1, self.embed_dim)
        self.unknown_subject = nn.Parameter(torch.zeros(1, self.embed_dim))
        self.position_dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [
                DHABlock(
                    embed_dim=self.embed_dim,
                    num_heads=self.num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    attention_dropout=attention_dropout,
                )
                for _ in range(self.depth)
            ]
        )
        self.transformer_norm = nn.LayerNorm(self.embed_dim)
        self.gated_readout = (
            DHAGatedPatchReadout(self.embed_dim)
            if self.use_gated_pool
            else None
        )
        self.post_bha_conv = (
            DHAPostBHAConvReadout(
                embed_dim=self.embed_dim,
                grid_size=self.grid_size,
            )
            if self.use_post_bha_conv
            else None
        )
        self.post_spatial_only = (
            DHAPostSpatialOnlyReadout(
                embed_dim=self.embed_dim,
                grid_size=self.grid_size,
            )
            if self.use_post_spatial_only
            else None
        )
        if self.post_bha_conv is not None:
            post_dim = self.post_bha_conv.output_dim
            self.post_bha_norm = nn.LayerNorm(post_dim)
            projection_input_dim = (
                self.embed_dim + post_dim
                if self.use_concat_pool
                else post_dim
            )
        elif self.post_spatial_only is not None:
            post_dim = self.post_spatial_only.output_dim
            self.post_spatial_norm = nn.LayerNorm(post_dim)
            projection_input_dim = (
                self.embed_dim + post_dim
                if self.use_concat_pool
                else post_dim
            )
        elif self.use_concat_pool:
            self.patch_mean_norm = nn.LayerNorm(self.embed_dim)
            projection_input_dim = 2 * self.embed_dim
        else:
            projection_input_dim = self.embed_dim
        self.concat_norm = (
            nn.LayerNorm(projection_input_dim)
            if self.use_concat_pool
            else None
        )
        self.projection_head = DHAProjectionHead(
            input_dim=projection_input_dim,
            output_dim=self.num_latents,
            dropout=dropout,
            info_bottleneck=info_bottleneck,
        )
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.loss_func = ClipLoss(fwd_weight=fwd_weight)

        self.apply(self._init_weights)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.subject_embedding.weight, std=0.02)
        nn.init.trunc_normal_(self.unknown_subject, std=0.02)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def _subject_condition(
        self,
        subject_ids: Optional[torch.Tensor],
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        if subject_ids is None:
            # Strict LOSO disables subject conditioning entirely.
            return torch.zeros(
                batch_size,
                1,
                self.embed_dim,
                device=device,
                dtype=self.unknown_subject.dtype,
            )
        subject_ids = subject_ids.to(device=device, dtype=torch.long).reshape(-1)
        if subject_ids.numel() != batch_size:
            raise ValueError(
                f"Expected {batch_size} subject IDs, got {subject_ids.numel()}"
            )
        valid = (subject_ids >= 0) & (
            subject_ids < self.subject_embedding.num_embeddings
        )
        safe_ids = subject_ids.clamp(0, self.subject_embedding.num_embeddings - 1)
        known = self.subject_embedding(safe_ids)
        unknown = self.unknown_subject.expand(batch_size, -1)
        return torch.where(valid.unsqueeze(1), known, unknown).unsqueeze(1)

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
        del lora_pairs  # Interface compatibility; DHA v1 has no LoRA wrapper.
        tokens, grid_size = self.patch_embedding(x)
        if grid_size != self.grid_size:
            raise RuntimeError(
                f"Unexpected DHA patch grid {grid_size}; configured {self.grid_size}"
            )

        if self.use_local_mixer:
            tokens = self.local_mixer(tokens, grid_size)

        absolute = self.absolute_position.to(dtype=tokens.dtype)
        subject = self._subject_condition(
            subject_ids, x.shape[0], x.device
        ).to(dtype=tokens.dtype)
        patch_tokens = tokens + absolute
        cls_token = self.cls_token.expand(x.shape[0], -1, -1)
        tokens = torch.cat([cls_token, patch_tokens], dim=1)
        tokens = self.position_dropout(tokens + subject)
        relative_bias = self.relative_position().to(dtype=tokens.dtype)
        for block in self.blocks:
            tokens = block(tokens, relative_bias)
        tokens = self.transformer_norm(tokens)
        if self.post_bha_conv is not None:
            conv_state = self.post_bha_norm(
                self.post_bha_conv(tokens[:, 1:])
            )
            readout = (
                self.concat_norm(torch.cat([tokens[:, 0], conv_state], dim=-1))
                if self.use_concat_pool
                else conv_state
            )
        elif self.post_spatial_only is not None:
            spatial_state = self.post_spatial_norm(
                self.post_spatial_only(tokens[:, 1:])
            )
            readout = (
                self.concat_norm(
                    torch.cat([tokens[:, 0], spatial_state], dim=-1)
                )
                if self.use_concat_pool
                else spatial_state
            )
        elif self.use_concat_pool:
            patch_state = self.patch_mean_norm(tokens[:, 1:].mean(dim=1))
            readout = self.concat_norm(
                torch.cat([tokens[:, 0], patch_state], dim=-1)
            )
        elif self.gated_readout is not None:
            readout = self.gated_readout(tokens)
        else:
            readout = tokens[:, 0]
        return self.projection_head(readout)
