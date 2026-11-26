"""EEG-conditioned latent-pyramid upsampler for SDXL VAE means.

The module deliberately operates in the raw, unscaled AutoencoderKL posterior-
mean space.  Diffusion scaling belongs to the scheduler boundary, not here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def _sincos_2d(side: int, width: int) -> Tensor:
    if width % 4:
        raise ValueError(f"2-D sine/cosine width must be divisible by four, got {width}")
    axis_width = width // 4
    omega = torch.arange(axis_width, dtype=torch.float32)
    omega = 1.0 / (10_000 ** (omega / max(axis_width, 1)))
    positions = torch.arange(side, dtype=torch.float32)
    angles = positions[:, None] * omega[None, :]
    axis = torch.cat((angles.sin(), angles.cos()), dim=-1)
    yy, xx = torch.meshgrid(
        torch.arange(side), torch.arange(side), indexing="ij"
    )
    return torch.cat((axis[yy.reshape(-1)], axis[xx.reshape(-1)]), dim=-1)


class EEGGridConditioner(nn.Module):
    """Let every 16x16 visual query read modality-specific neural tokens."""

    def __init__(
        self,
        token_width: int = 250,
        hidden_channels: int = 64,
        heads: int = 4,
        side: int = 16,
        expected_tokens: int = 17,
    ) -> None:
        super().__init__()
        if hidden_channels % heads:
            raise ValueError("hidden_channels must be divisible by attention heads")
        self.side = int(side)
        self.expected_tokens = int(expected_tokens)
        if self.expected_tokens <= 0:
            raise ValueError("expected_tokens must be positive")
        self.token_norm = nn.LayerNorm(token_width)
        self.queries = nn.Parameter(
            torch.randn(side * side, hidden_channels) / math.sqrt(hidden_channels)
        )
        self.register_buffer(
            "positions", _sincos_2d(side, hidden_channels), persistent=True
        )
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_channels,
            num_heads=heads,
            kdim=token_width,
            vdim=token_width,
            batch_first=True,
        )
        self.output_norm = nn.LayerNorm(hidden_channels)

    def forward(self, tokens: Tensor) -> Tensor:
        expected = (self.expected_tokens, 250)
        if tokens.ndim != 3 or tuple(tokens.shape[1:]) != expected:
            raise ValueError(
                "EEGGridConditioner expects encoded neural tokens "
                f"[B,{self.expected_tokens},250], got {tuple(tokens.shape)}"
            )
        query = (self.queries + self.positions).unsqueeze(0).expand(
            tokens.shape[0], -1, -1
        )
        normalized = self.token_norm(tokens)
        features, _ = self.attention(
            query, normalized, normalized, need_weights=False
        )
        features = self.output_norm(features)
        return features.transpose(1, 2).reshape(
            tokens.shape[0], features.shape[-1], self.side, self.side
        )


class ConditionedResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = min(8, channels)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.condition = nn.Conv2d(channels, channels, 1)

    def forward(self, hidden: Tensor, condition: Tensor | None) -> Tensor:
        residual = hidden
        hidden = self.conv1(F.silu(self.norm1(hidden)))
        if condition is not None:
            hidden = hidden + self.condition(condition)
        hidden = self.conv2(F.silu(self.norm2(hidden)))
        return residual + hidden


class CoarseAdapter(nn.Module):
    """Map native 128px-VAE z16 into the 512px-VAE pyramid's z16 domain."""

    def __init__(self, hidden_channels: int = 32, gate_init: float = 0.01) -> None:
        super().__init__()
        self.input = nn.Conv2d(4, hidden_channels, 3, padding=1)
        self.output = nn.Conv2d(hidden_channels, 4, 3, padding=1)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, native_z16: Tensor) -> Tensor:
        correction = self.output(F.silu(self.input(native_z16)))
        return native_z16 + self.gate * correction


@dataclass
class PyramidOutput:
    z16: Tensor
    z32: Tensor
    z64: Tensor
    residual32: Tensor
    residual64: Tensor


class EEGConditionedLatentPyramid(nn.Module):
    """Predict 32x32 and 64x64 raw VAE means as gated residual pyramids."""

    def __init__(
        self,
        *,
        hidden_channels: int = 64,
        attention_heads: int = 4,
        use_eeg_condition: bool = True,
        gate_init: float = 0.01,
        condition_tokens: int = 17,
    ) -> None:
        super().__init__()
        self.hidden_channels = int(hidden_channels)
        self.attention_heads = int(attention_heads)
        self.use_eeg_condition = bool(use_eeg_condition)
        self.condition_tokens = int(condition_tokens)
        self.coarse_adapter = CoarseAdapter(gate_init=gate_init)
        self.conditioner = (
            EEGGridConditioner(
                hidden_channels=hidden_channels,
                heads=attention_heads,
                expected_tokens=self.condition_tokens,
            )
            if use_eeg_condition
            else None
        )

        self.stage32_input = nn.Conv2d(4, hidden_channels, 3, padding=1)
        self.stage32_16 = ConditionedResidualBlock(hidden_channels)
        self.stage32_32 = ConditionedResidualBlock(hidden_channels)
        self.stage32_output = nn.Conv2d(hidden_channels, 4, 3, padding=1)

        self.stage64_input = nn.Conv2d(4, hidden_channels, 3, padding=1)
        self.stage64_32 = ConditionedResidualBlock(hidden_channels)
        self.stage64_64 = ConditionedResidualBlock(hidden_channels)
        self.stage64_output = nn.Conv2d(hidden_channels, 4, 3, padding=1)

        self.gamma32 = nn.Parameter(torch.tensor(float(gate_init)))
        self.gamma64 = nn.Parameter(torch.tensor(float(gate_init)))

    @staticmethod
    def _up(value: Tensor, side: int) -> Tensor:
        return F.interpolate(
            value, size=(side, side), mode="bilinear", align_corners=False
        )

    def forward(
        self,
        native_z16: Tensor,
        posterior_tokens: Tensor | None,
        *,
        shuffle_eeg: bool = False,
    ) -> PyramidOutput:
        if tuple(native_z16.shape[1:]) != (4, 16, 16):
            raise ValueError(
                f"Expected native z16 [B,4,16,16], got {tuple(native_z16.shape)}"
            )
        condition16 = None
        if self.conditioner is not None:
            if posterior_tokens is None:
                raise ValueError("EEG-conditioned pyramid requires posterior tokens")
            if shuffle_eeg:
                posterior_tokens = posterior_tokens.roll(1, dims=0)
            condition16 = self.conditioner(posterior_tokens)

        z16 = self.coarse_adapter(native_z16)
        hidden32 = self.stage32_input(z16)
        hidden32 = self.stage32_16(hidden32, condition16)
        hidden32 = self._up(hidden32, 32)
        condition32 = (
            self._up(condition16, 32) if condition16 is not None else None
        )
        hidden32 = self.stage32_32(hidden32, condition32)
        residual32 = self.stage32_output(hidden32)
        z32 = self._up(z16, 32) + self.gamma32 * residual32

        hidden64 = self.stage64_input(z32)
        hidden64 = self.stage64_32(hidden64, condition32)
        hidden64 = self._up(hidden64, 64)
        condition64 = (
            self._up(condition16, 64) if condition16 is not None else None
        )
        hidden64 = self.stage64_64(hidden64, condition64)
        residual64 = self.stage64_output(hidden64)
        z64 = self._up(z32, 64) + self.gamma64 * residual64
        return PyramidOutput(z16, z32, z64, residual32, residual64)

    def parameter_report(self) -> dict[str, int | float | bool]:
        return {
            "total": sum(parameter.numel() for parameter in self.parameters()),
            "trainable": sum(
                parameter.numel()
                for parameter in self.parameters()
                if parameter.requires_grad
            ),
            "hidden_channels": self.hidden_channels,
            "attention_heads": self.attention_heads,
            "use_eeg_condition": self.use_eeg_condition,
            "condition_tokens": self.condition_tokens,
            "gamma32": float(self.gamma32.detach()),
            "gamma64": float(self.gamma64.detach()),
        }


def target_pyramid(z64: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    if tuple(z64.shape[1:]) != (4, 64, 64):
        raise ValueError(f"Expected z64 [B,4,64,64], got {tuple(z64.shape)}")
    z32 = F.interpolate(z64, size=(32, 32), mode="area")
    z16 = F.interpolate(z64, size=(16, 16), mode="area")
    residual32 = z32 - F.interpolate(
        z16, size=(32, 32), mode="bilinear", align_corners=False
    )
    residual64 = z64 - F.interpolate(
        z32, size=(64, 64), mode="bilinear", align_corners=False
    )
    return z16, z32, z64, residual32, residual64


__all__ = [
    "CoarseAdapter",
    "EEGConditionedLatentPyramid",
    "EEGGridConditioner",
    "PyramidOutput",
    "target_pyramid",
]
