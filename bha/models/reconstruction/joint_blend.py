"""Joint high/low reconstruction calibration on a frozen retrieval model.

The coordinator is deliberately residual and zero-initialized.  A checkpoint
therefore starts from the already validated independent OpenCLIP and VAE
reconstruction heads, while a small shared module can learn whether their
predictions contain complementary information for blended SDXL inference.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from bha.models.reconstruction.task_adapters import (
    BrainViTTaskSpecificReconstruction,
)


class JointBlendCoordinator(nn.Module):
    """Cross-condition native OpenCLIP and VAE outputs with safe residuals."""

    def __init__(
        self,
        feature_dim: int = 1024,
        branch_dim: int = 256,
        shared_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.high_norm = nn.LayerNorm(feature_dim)
        self.low_norm = nn.LayerNorm(feature_dim)
        self.high_down = nn.Linear(feature_dim, branch_dim)
        self.low_down = nn.Linear(feature_dim, branch_dim)
        self.shared = nn.Sequential(
            nn.LayerNorm(2 * branch_dim),
            nn.Linear(2 * branch_dim, shared_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self.high_up = nn.Linear(shared_dim, feature_dim, bias=False)
        self.low_up = nn.Linear(shared_dim, feature_dim, bias=False)
        # Random, very small deltas plus closed gates give exact base outputs at
        # initialization while still giving each gate a non-zero gradient.
        nn.init.normal_(self.high_up.weight, std=1e-3)
        nn.init.normal_(self.low_up.weight, std=1e-3)
        self.high_gate = nn.Parameter(torch.tensor(0.0))
        self.low_gate = nn.Parameter(torch.tensor(0.0))

    def _context(self, high: Tensor, low: Tensor) -> Tensor:
        high_feature = F.gelu(self.high_down(self.high_norm(high)))
        low_feature = F.gelu(self.low_down(self.low_norm(low)))
        return self.shared(torch.cat((high_feature, low_feature), dim=-1))

    def forward(
        self,
        high: Tensor,
        low: Tensor,
        *,
        shuffle_pairing: bool = False,
    ) -> tuple[Tensor, Tensor]:
        if high.shape != low.shape or high.ndim != 2:
            raise ValueError(
                "Coordinator expects paired [B,D] tensors, got "
                f"high={tuple(high.shape)} low={tuple(low.shape)}"
            )
        if shuffle_pairing and high.shape[0] > 1:
            # Preserve each branch's own sample and target while replacing only
            # its cross-branch context.  This is the negative control for true
            # paired high/low cooperation.
            high_context = self._context(high, torch.roll(low, 1, dims=0))
            low_context = self._context(torch.roll(high, -1, dims=0), low)
        else:
            context = self._context(high, low)
            high_context = context
            low_context = context
        high_output = high + self.high_gate * self.high_up(high_context)
        low_output = low + self.low_gate * self.low_up(low_context)
        return high_output, low_output


class JointBlendReconstruction(nn.Module):
    """One frozen retrieval/reconstruction base plus an optional coordinator."""

    def __init__(
        self,
        base: BrainViTTaskSpecificReconstruction,
        *,
        use_coordinator: bool,
        coordinator_branch_dim: int = 256,
        coordinator_shared_dim: int = 256,
        coordinator_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.base = base
        self.coordinator = (
            JointBlendCoordinator(
                branch_dim=coordinator_branch_dim,
                shared_dim=coordinator_shared_dim,
                dropout=coordinator_dropout,
            )
            if use_coordinator
            else None
        )

    def train(self, mode: bool = True):
        super().train(mode)
        # The retrieval trunk always remains behaviorally frozen.  Individual
        # reconstruction modules are explicitly switched by the trainer.
        if self.coordinator is not None:
            self.base.eval()
        else:
            self.base.retrieval.eval()
        return self

    def forward_interfaces(
        self,
        eeg: Tensor,
        subject_ids: Tensor | None,
        *,
        shuffle_pairing: bool = False,
        frozen_base: bool = False,
    ) -> tuple[Tensor, Tensor]:
        if frozen_base:
            with torch.no_grad():
                high = self.base.forward_openclip(eeg, subject_ids)
                low = self.base.forward_vae(eeg, subject_ids)
        else:
            high = self.base.forward_openclip(eeg, subject_ids)
            low = self.base.forward_vae(eeg, subject_ids)
        if self.coordinator is None:
            return high, low
        return self.coordinator(
            high, low, shuffle_pairing=shuffle_pairing
        )

    def forward_openclip(
        self, eeg: Tensor, subject_ids: Tensor | None
    ) -> Tensor:
        high, _ = self.forward_interfaces(
            eeg, subject_ids, frozen_base=self.coordinator is not None
        )
        return high

    def forward_vae(self, eeg: Tensor, subject_ids: Tensor | None) -> Tensor:
        _, low = self.forward_interfaces(
            eeg, subject_ids, frozen_base=self.coordinator is not None
        )
        return low

    def forward_retrieval(self, eeg: Tensor, subject_ids: Tensor | None):
        return self.base.forward_retrieval(eeg, subject_ids)

    def parameter_report(self) -> dict[str, int]:
        return {
            "base": sum(parameter.numel() for parameter in self.base.parameters()),
            "coordinator": (
                sum(parameter.numel() for parameter in self.coordinator.parameters())
                if self.coordinator is not None
                else 0
            ),
            "total": sum(parameter.numel() for parameter in self.parameters()),
            "trainable": sum(
                parameter.numel()
                for parameter in self.parameters()
                if parameter.requires_grad
            ),
        }


__all__ = ["JointBlendCoordinator", "JointBlendReconstruction"]
