"""MEG-specific variable-sensor readouts for BrainViT.

The modules in this file deliberately separate two requirements that are easy
to conflate:

* preserve the strong multiscale temporal/spatial convolutional inductive bias
  of ATMS-v2 on the complete sensor array; and
* accept a compact, masked set of sensors at inference time without assigning
  arbitrary semantics to free learned-query indices.

All fixed-size latent slots below are tied to audited helmet coordinates.  A
slot therefore keeps the same physical meaning when the observed sensor set
changes.  Missing sensors are handled before any softmax normalisation.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from bha.models.encoders.atms import FlattenHead, PatchEmbedding_v2, Proj_eeg_v2
from bha.models.readouts.atms_v2_ablation import (
    AxisWiseResidualMLPReadoutV2,
    SpatialOnlyPatchEmbeddingV2,
    TemporalOnlyPatchEmbeddingV2,
)


def _sensor_mask(sensor_tokens: Tensor, sensor_mask: Tensor | None) -> Tensor:
    if sensor_tokens.ndim != 3:
        raise ValueError(
            f"sensor_tokens must be [B,C,D], got {tuple(sensor_tokens.shape)}"
        )
    if sensor_mask is None:
        return torch.ones(
            sensor_tokens.shape[:2],
            device=sensor_tokens.device,
            dtype=torch.bool,
        )
    mask = sensor_mask.to(device=sensor_tokens.device, dtype=torch.bool)
    if tuple(mask.shape) != tuple(sensor_tokens.shape[:2]):
        raise ValueError(
            "sensor_mask must match [B,C]; expected "
            f"{tuple(sensor_tokens.shape[:2])}, got {tuple(mask.shape)}"
        )
    if not bool(mask.any(dim=1).all()):
        raise ValueError("Every example must retain at least one MEG sensor")
    return mask


def _sensor_positions(
    sensor_tokens: Tensor, sensor_positions: Tensor | None
) -> Tensor:
    if sensor_positions is None:
        raise ValueError("A geometry-aware MEG readout requires sensor positions")
    positions = sensor_positions.to(
        device=sensor_tokens.device, dtype=sensor_tokens.dtype
    )
    if positions.ndim == 2:
        positions = positions.unsqueeze(0).expand(
            sensor_tokens.shape[0], -1, -1
        )
    if positions.ndim != 3 or positions.shape[:2] != sensor_tokens.shape[:2]:
        raise ValueError(
            "sensor_positions must be [C,P] or [B,C,P] and match the sensor "
            f"tokens; got {tuple(positions.shape)}"
        )
    if positions.shape[-1] not in (2, 3):
        raise ValueError(
            f"MEG positions must have two or three coordinates, got {positions.shape[-1]}"
        )
    return positions


def farthest_point_indices(positions: Tensor, count: int) -> Tensor:
    """Deterministically cover a helmet with ``count`` physical anchors."""

    positions = torch.as_tensor(positions, dtype=torch.float32)
    if positions.ndim != 2:
        raise ValueError("positions must be [C,P]")
    count = min(int(count), int(positions.shape[0]))
    if count <= 0:
        raise ValueError(f"count must be positive, got {count}")
    center = positions.mean(dim=0, keepdim=True)
    chosen = [int((positions - center).square().sum(dim=-1).argmax())]
    closest = torch.cdist(positions, positions[chosen]).squeeze(-1)
    for _ in range(1, count):
        index = int(closest.argmax())
        chosen.append(index)
        closest = torch.minimum(
            closest,
            torch.cdist(positions, positions[index : index + 1]).squeeze(-1),
        )
    return torch.tensor(chosen, dtype=torch.long)


class MaskedRBFInterpolation(nn.Module):
    """Interpolate any masked sensor set onto fixed physical anchor locations.

    Unlike a content-softmax resampler, weights are determined by geometry and
    cannot collapse into duplicate slots.  The bandwidth is learned but is
    bounded away from zero.  ``nearest=1`` gives a stable canonicalisation
    layer; larger neighbourhoods provide smooth topographic interpolation.
    """

    def __init__(
        self,
        anchors: Tensor,
        *,
        nearest: int = 8,
        initial_bandwidth: float = 1.0,
        learnable_bandwidth: bool = True,
    ) -> None:
        super().__init__()
        anchors = torch.as_tensor(anchors, dtype=torch.float32)
        if anchors.ndim != 2 or anchors.shape[-1] not in (2, 3):
            raise ValueError("anchors must be [K,2] or [K,3]")
        self.register_buffer("anchors", anchors.contiguous(), persistent=True)
        self.nearest = int(nearest)
        if self.nearest <= 0:
            raise ValueError(f"nearest must be positive, got {nearest}")
        inverse_softplus = math.log(math.expm1(float(initial_bandwidth)))
        bandwidth = torch.tensor(inverse_softplus, dtype=torch.float32)
        if learnable_bandwidth:
            self.log_bandwidth = nn.Parameter(bandwidth)
        else:
            self.register_buffer("log_bandwidth", bandwidth, persistent=True)

    @property
    def output_tokens(self) -> int:
        return int(self.anchors.shape[0])

    def forward(
        self,
        sensor_tokens: Tensor,
        sensor_positions: Tensor,
        sensor_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        mask = _sensor_mask(sensor_tokens, sensor_mask)
        positions = _sensor_positions(sensor_tokens, sensor_positions)
        if positions.shape[-1] != self.anchors.shape[-1]:
            raise ValueError(
                "Anchor and sensor coordinate dimensions differ: "
                f"{self.anchors.shape[-1]} versus {positions.shape[-1]}"
            )
        anchors = self.anchors.to(
            device=sensor_tokens.device, dtype=sensor_tokens.dtype
        )
        distances = torch.cdist(
            anchors.unsqueeze(0).expand(sensor_tokens.shape[0], -1, -1),
            positions,
        ).square()
        distances = distances.masked_fill(~mask[:, None, :], torch.inf)
        nearest = min(self.nearest, sensor_tokens.shape[1])
        indices = distances.topk(k=nearest, dim=-1, largest=False).indices
        local = torch.zeros_like(distances, dtype=torch.bool)
        local.scatter_(-1, indices, True)
        bandwidth = torch.nn.functional.softplus(self.log_bandwidth).clamp_min(0.05)
        unnormalised = torch.exp(-distances / (2.0 * bandwidth.square()))
        unnormalised = unnormalised * local.to(unnormalised.dtype)
        unnormalised = unnormalised * mask[:, None, :].to(unnormalised.dtype)
        coverage = unnormalised.sum(dim=-1)
        weights = unnormalised / coverage.unsqueeze(-1).clamp_min(1e-6)
        tokens = torch.einsum("bkc,bcd->bkd", weights, sensor_tokens)
        return tokens, coverage


class PhysicalAnchorCrossAttention(nn.Module):
    """Content attention whose output slots are fixed helmet anchors.

    Query and key coordinates share the same physical coordinate system.  A
    learned per-head distance penalty makes locality an explicit prior rather
    than hoping free query vectors independently discover helmet regions.
    """

    def __init__(
        self,
        anchors: Tensor,
        feature_dim: int,
        *,
        num_heads: int = 5,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        anchors = torch.as_tensor(anchors, dtype=torch.float32)
        if anchors.ndim != 2 or anchors.shape[-1] not in (2, 3):
            raise ValueError("anchors must be [K,2] or [K,3]")
        self.register_buffer("anchors", anchors.contiguous(), persistent=True)
        self.feature_dim = int(feature_dim)
        self.num_heads = int(num_heads)
        if self.feature_dim % self.num_heads != 0:
            raise ValueError(
                f"feature_dim={feature_dim} must be divisible by heads={num_heads}"
            )
        self.head_dim = self.feature_dim // self.num_heads
        self.content_queries = nn.Parameter(
            torch.empty(1, anchors.shape[0], self.feature_dim)
        )
        nn.init.trunc_normal_(self.content_queries, std=0.02)
        self.anchor_encoder = nn.Sequential(
            nn.Linear(anchors.shape[-1], self.feature_dim),
            nn.Tanh(),
            nn.Linear(self.feature_dim, self.feature_dim),
        )
        self.query_norm = nn.LayerNorm(self.feature_dim)
        self.context_norm = nn.LayerNorm(self.feature_dim)
        self.query_projection = nn.Linear(self.feature_dim, self.feature_dim)
        self.key_projection = nn.Linear(self.feature_dim, self.feature_dim)
        self.value_projection = nn.Linear(self.feature_dim, self.feature_dim)
        self.output_projection = nn.Linear(self.feature_dim, self.feature_dim)
        # softplus(-0.4) ~= 0.51: a useful but not hard local prior initially.
        self.distance_logits = nn.Parameter(torch.full((self.num_heads,), -0.4))
        self.attention_dropout = nn.Dropout(float(dropout))
        self.cross_norm = nn.LayerNorm(self.feature_dim)
        self.cross_mlp = nn.Sequential(
            nn.Linear(self.feature_dim, 2 * self.feature_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(2 * self.feature_dim, self.feature_dim),
            nn.Dropout(float(dropout)),
        )
        self.anchor_self_attention = nn.MultiheadAttention(
            self.feature_dim,
            self.num_heads,
            dropout=float(dropout),
            batch_first=True,
        )
        self.self_norm = nn.LayerNorm(self.feature_dim)
        self.output_norm = nn.LayerNorm(self.feature_dim)

    @property
    def output_tokens(self) -> int:
        return int(self.anchors.shape[0])

    def _heads(self, values: Tensor) -> Tensor:
        return values.view(
            values.shape[0], values.shape[1], self.num_heads, self.head_dim
        ).transpose(1, 2)

    def forward(
        self,
        sensor_tokens: Tensor,
        sensor_positions: Tensor,
        sensor_mask: Tensor | None,
    ) -> Tensor:
        mask = _sensor_mask(sensor_tokens, sensor_mask)
        positions = _sensor_positions(sensor_tokens, sensor_positions)
        anchors = self.anchors.to(
            device=sensor_tokens.device, dtype=sensor_tokens.dtype
        )
        if positions.shape[-1] != anchors.shape[-1]:
            raise ValueError("Anchor and sensor coordinate dimensions differ")
        anchor_features = self.anchor_encoder(anchors).unsqueeze(0)
        queries = self.content_queries + anchor_features
        queries = queries.expand(sensor_tokens.shape[0], -1, -1)
        q = self._heads(self.query_projection(self.query_norm(queries)))
        context = self.context_norm(sensor_tokens)
        k = self._heads(self.key_projection(context))
        v = self._heads(self.value_projection(context))
        logits = torch.einsum("bhkd,bhcd->bhkc", q, k) / math.sqrt(
            self.head_dim
        )
        distances = torch.cdist(
            anchors.unsqueeze(0).expand(sensor_tokens.shape[0], -1, -1),
            positions,
        ).square()
        distance_scale = torch.nn.functional.softplus(self.distance_logits)
        logits = logits - distance_scale[None, :, None, None] * distances[:, None]
        logits = logits.masked_fill(~mask[:, None, None, :], -torch.inf)
        attention = self.attention_dropout(logits.softmax(dim=-1))
        update = torch.einsum("bhkc,bhcd->bhkd", attention, v)
        update = update.transpose(1, 2).contiguous().view(
            sensor_tokens.shape[0], self.output_tokens, self.feature_dim
        )
        latents = queries + self.output_projection(update)
        latents = latents + self.cross_mlp(self.cross_norm(latents))

        # A distance bias also prevents the post-pooling self-attention from
        # immediately erasing the spatial identity of the anchor slots.
        anchor_distance = torch.cdist(anchors, anchors).square()
        self_bias = -0.25 * anchor_distance
        self_update, _ = self.anchor_self_attention(
            self.self_norm(latents),
            self.self_norm(latents),
            self.self_norm(latents),
            attn_mask=self_bias,
            need_weights=False,
        )
        return self.output_norm(latents + self_update)


class PhysicalAnchorQueryReadout(nn.Module):
    """Spatially anchored replacement for the free K-query bottleneck."""

    def __init__(
        self,
        reference_positions: Tensor,
        num_anchors: int,
        feature_dim: int,
        output_dim: int,
        *,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        reference = torch.as_tensor(reference_positions, dtype=torch.float32)
        indices = farthest_point_indices(reference, num_anchors)
        anchors = reference.index_select(0, indices)
        heads = 5 if int(feature_dim) % 5 == 0 else 4
        self.pool = PhysicalAnchorCrossAttention(
            anchors,
            feature_dim,
            num_heads=heads,
            dropout=dropout,
        )
        self.readout = AxisWiseResidualMLPReadoutV2(
            num_tokens=self.pool.output_tokens,
            feature_dim=feature_dim,
            output_dim=output_dim,
            depth=2,
            token_hidden_dim=max(32, self.pool.output_tokens),
            feature_hidden_dim=2 * feature_dim,
            compressed_dim=8,
            dropout=dropout,
        )

    def forward(
        self,
        sensor_tokens: Tensor,
        *,
        sensor_mask: Tensor | None = None,
        sensor_positions: Tensor | None = None,
    ) -> Tensor:
        latents = self.pool(sensor_tokens, sensor_positions, sensor_mask)
        return self.readout(latents)


class RBFTopomapConvReadout(nn.Module):
    """Interpolate sensors to a fixed topomap and apply 3-D separable CNNs.

    The axes are latent time/frequency, helmet-y and helmet-x.  This preserves
    the local positive/negative field pattern while remaining independent of
    the number and ordering of observed sensors.
    """

    def __init__(
        self,
        reference_positions: Tensor,
        feature_dim: int,
        output_dim: int,
        *,
        grid_size: int = 12,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        reference = torch.as_tensor(reference_positions, dtype=torch.float32)
        if reference.ndim != 2 or reference.shape[-1] != 2:
            raise ValueError("Topomap convolution currently requires [C,2] coordinates")
        self.feature_dim = int(feature_dim)
        self.grid_size = int(grid_size)
        lower, upper = reference.amin(dim=0), reference.amax(dim=0)
        y = torch.linspace(lower[1], upper[1], self.grid_size)
        x = torch.linspace(lower[0], upper[0], self.grid_size)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        grid = torch.stack((xx, yy), dim=-1).reshape(-1, 2)
        nearest_distance = torch.cdist(grid, reference).amin(dim=-1)
        spacing = torch.stack(
            ((upper[0] - lower[0]) / (self.grid_size - 1),
             (upper[1] - lower[1]) / (self.grid_size - 1))
        ).mean()
        valid_grid = nearest_distance <= 1.75 * spacing
        self.register_buffer(
            "valid_grid", valid_grid.reshape(self.grid_size, self.grid_size),
            persistent=True,
        )
        self.interpolation = MaskedRBFInterpolation(
            grid,
            nearest=8,
            initial_bandwidth=float(spacing),
            learnable_bandwidth=True,
        )
        branch_width = 12
        self.temporal_branches = nn.ModuleList(
            [
                nn.Conv3d(
                    2,
                    branch_width,
                    kernel_size=(kernel, 1, 1),
                    padding=(kernel // 2, 0, 0),
                    bias=False,
                )
                for kernel in (5, 15, 31)
            ]
        )
        channels = 3 * branch_width
        self.temporal_norm = nn.Sequential(
            nn.BatchNorm3d(channels),
            nn.GELU(),
        )
        self.spatial = nn.Sequential(
            nn.Conv3d(
                channels,
                channels,
                kernel_size=(1, 3, 3),
                padding=(0, 1, 1),
                groups=channels,
                bias=False,
            ),
            nn.Conv3d(channels, 48, kernel_size=1, bias=False),
            nn.BatchNorm3d(48),
            nn.GELU(),
            nn.Dropout3d(float(dropout)),
            nn.Conv3d(
                48,
                48,
                kernel_size=(3, 3, 3),
                padding=1,
                groups=48,
                bias=False,
            ),
            nn.Conv3d(48, 48, kernel_size=1, bias=False),
            nn.BatchNorm3d(48),
            nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool3d((8, 3, 3))
        self.projection = Proj_eeg_v2(
            embedding_dim=48 * 8 * 3 * 3,
            proj_dim=int(output_dim),
            drop_proj=float(dropout),
            info_bottleneck=False,
        )

    def forward(
        self,
        sensor_tokens: Tensor,
        *,
        sensor_mask: Tensor | None = None,
        sensor_positions: Tensor | None = None,
    ) -> Tensor:
        tokens, coverage = self.interpolation(
            sensor_tokens, sensor_positions, sensor_mask
        )
        batch = tokens.shape[0]
        topomap = tokens.transpose(1, 2).reshape(
            batch, 1, self.feature_dim, self.grid_size, self.grid_size
        )
        coverage = coverage / coverage.amax(dim=1, keepdim=True).clamp_min(1e-6)
        coverage = coverage.reshape(
            batch, 1, 1, self.grid_size, self.grid_size
        ).expand(-1, -1, self.feature_dim, -1, -1)
        valid = self.valid_grid.to(topomap.dtype)[None, None, None]
        x = torch.cat((topomap * valid, coverage * valid), dim=1)
        x = self.temporal_norm(torch.cat([branch(x) for branch in self.temporal_branches], dim=1))
        x = self.spatial(x)
        return self.projection(self.pool(x).flatten(start_dim=1))


class _ATMSConvBranch(nn.Module):
    def __init__(self, num_sensors: int, output_dim: int) -> None:
        super().__init__()
        self.embedding = PatchEmbedding_v2(emb_size=40, num_channels=num_sensors)
        self.flatten = FlattenHead()
        self.projection = Proj_eeg_v2(
            embedding_dim=PatchEmbedding_v2._T_BINS * 40,
            proj_dim=output_dim,
            info_bottleneck=False,
        )

    def forward(self, tokens: Tensor) -> Tensor:
        return self.projection(self.flatten(self.embedding(tokens)))


class CanonicalATMSReadout(nn.Module):
    """Parameter-free physical canonicalisation followed by the ATMS head.

    The trainable module names intentionally match ``SensorATMSv2ConvReadout``
    exactly.  Consequently, a strong fixed-grid checkpoint loads strictly
    without surgery.  With the complete ordered helmet the nearest-neighbour
    assignment is the identity; with a compact or reordered sensor set each
    canonical helmet location receives its nearest observed sensor token.
    """

    def __init__(
        self,
        reference_positions: Tensor,
        output_dim: int,
        convolution_axes: str = "temporal_spatial",
    ) -> None:
        super().__init__()
        reference = torch.as_tensor(reference_positions, dtype=torch.float32)
        if reference.ndim != 2 or reference.shape[-1] not in (2, 3):
            raise ValueError("reference_positions must be [C,2] or [C,3]")
        self.register_buffer(
            "reference_positions",
            reference.contiguous(),
            persistent=False,
        )
        patch_types = {
            "temporal_spatial": PatchEmbedding_v2,
            "temporal_only": TemporalOnlyPatchEmbeddingV2,
            "spatial_only": SpatialOnlyPatchEmbeddingV2,
        }
        if convolution_axes not in patch_types:
            raise ValueError(f"Unknown convolution axes: {convolution_axes}")
        self.patch_embedding = patch_types[convolution_axes](
            emb_size=40,
            num_channels=reference.shape[0],
        )
        self.flatten = FlattenHead()
        self.projection = Proj_eeg_v2(
            embedding_dim=PatchEmbedding_v2._T_BINS * 40,
            proj_dim=int(output_dim),
            info_bottleneck=False,
        )

    def canonicalize(
        self,
        sensor_tokens: Tensor,
        sensor_positions: Tensor,
        sensor_mask: Tensor | None,
    ) -> Tensor:
        mask = _sensor_mask(sensor_tokens, sensor_mask)
        positions = _sensor_positions(sensor_tokens, sensor_positions)
        reference = self.reference_positions.to(
            device=sensor_tokens.device,
            dtype=sensor_tokens.dtype,
        )
        if positions.shape[-1] != reference.shape[-1]:
            raise ValueError("Reference and sensor coordinate dimensions differ")
        distances = torch.cdist(
            reference.unsqueeze(0).expand(sensor_tokens.shape[0], -1, -1),
            positions,
        ).square()
        distances = distances.masked_fill(~mask[:, None, :], torch.inf)
        nearest = distances.argmin(dim=-1)
        return sensor_tokens.gather(
            1,
            nearest.unsqueeze(-1).expand(-1, -1, sensor_tokens.shape[-1]),
        )

    def forward(
        self,
        sensor_tokens: Tensor,
        *,
        sensor_mask: Tensor | None = None,
        sensor_positions: Tensor | None = None,
    ) -> Tensor:
        canonical = self.canonicalize(
            sensor_tokens,
            sensor_positions,
            sensor_mask,
        )
        return self.projection(
            self.flatten(self.patch_embedding(canonical))
        )


class ResidualATMSGeometryReadout(nn.Module):
    """Strong fixed-grid branch plus a mask-aware geometry residual.

    Full-channel input is mapped one-to-one to the canonical montage.  With
    missing sensors, nearest observed neighbours provide a stable fallback,
    while the anchor branch uses the actual mask and locations.  A small
    initial residual gate keeps optimisation close to the strong ATMS-v2
    solution instead of forcing two immature branches to contribute equally.
    """

    def __init__(
        self,
        reference_positions: Tensor,
        num_anchors: int,
        feature_dim: int,
        output_dim: int,
        *,
        geometry: str = "anchor",
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        reference = torch.as_tensor(reference_positions, dtype=torch.float32)
        self.canonicaliser = MaskedRBFInterpolation(
            reference,
            nearest=1,
            initial_bandwidth=0.25,
            learnable_bandwidth=False,
        )
        self.base = _ATMSConvBranch(reference.shape[0], output_dim)
        if geometry == "anchor":
            self.geometry = PhysicalAnchorQueryReadout(
                reference,
                num_anchors,
                feature_dim,
                output_dim,
                dropout=dropout,
            )
        elif geometry == "topomap":
            self.geometry = RBFTopomapConvReadout(
                reference,
                feature_dim,
                output_dim,
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unknown geometry residual {geometry!r}")
        self.geometry_gate_logit = nn.Parameter(torch.tensor(-2.2))
        self.output_norm = nn.LayerNorm(output_dim)

    def forward(
        self,
        sensor_tokens: Tensor,
        *,
        sensor_mask: Tensor | None = None,
        sensor_positions: Tensor | None = None,
    ) -> Tensor:
        canonical, _ = self.canonicaliser(
            sensor_tokens, sensor_positions, sensor_mask
        )
        base = self.base(canonical)
        geometry = self.geometry(
            sensor_tokens,
            sensor_mask=sensor_mask,
            sensor_positions=sensor_positions,
        )
        scale = torch.sigmoid(self.geometry_gate_logit)
        return self.output_norm(base + scale * geometry)


__all__ = [
    "CanonicalATMSReadout",
    "MaskedRBFInterpolation",
    "PhysicalAnchorCrossAttention",
    "PhysicalAnchorQueryReadout",
    "RBFTopomapConvReadout",
    "ResidualATMSGeometryReadout",
    "farthest_point_indices",
]
