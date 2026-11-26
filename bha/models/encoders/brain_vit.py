"""BrainViT: geometry-aware variable-channel EEG/MEG Transformer.

Architecture::

    signal [B, N, T]
      -> per-sensor Linear(T, D), learnable DCT-II initialisation
      -> learned absolute sensor ID + subject-specific montage RoPE2D
      -> one channel-Transformer layer
      -> parameter-free physical canonicalisation to the full sensor grid
      -> full ATMS-v2 multiscale temporal/spatial convolution
      -> LayerNorm -> [B, output_dim]

The canonical readout is the project default for both 63-channel THINGS-EEG2
and 271-sensor THINGS-MEG. Historical learned-query readouts remain available
through an explicit ``readout_type``. Subject tokens are used when
``subject_ids`` are supplied. Strict LOSO evaluation disables subject
conditioning while retaining public subject-specific montage coordinates.
"""

import math

import torch
from torch import nn

from bha.models.encoders.atms import FlattenHead, PatchEmbedding_v2, Proj_eeg_v2
from bha.data import nsd as nsd_mode
from bha.models.readouts.atms_v2_ablation import (
    ATMSv2Ablation,
    AxisWiseResidualMLPMixerV2,
    AxisWiseResidualMLPReadoutV2,
    SubjectLowRankResidual,
)


DEFAULT_BRAINVIT_READOUT = "sensor_atms_canonical"
DEFAULT_BRAINVIT_ELECTRODE_POSITION_ENCODING = (
    "learned_id_plus_montage_rope_2d"
)
DEFAULT_BRAINVIT_TEMPORAL_POSITION_ENCODING = "dct_init"


SENSOR_DIRECT_READOUTS = {
    "sensor_attention_pool",
    "sensor_probe",
    "sensor_resampler",
    "sensor_atmsv2_conv",
    "sensor_mlp_mixer",
}

PRE_RESAMPLER_READOUTS = {
    "sensor_mlp_mixer_resampler",
}

VARIABLE_SENSOR_READOUTS = {
    "sensor_deepset_multistat",
    "sensor_rbf_anchor",
    "sensor_fourier_basis",
    "sensor_graph_rbf",
    "sensor_graph_fourier",
    "sensor_hybrid_anchor_stats",
    "sensor_physical_anchor_query",
    "sensor_topomap_conv",
    "sensor_atms_canonical",
    "sensor_atms_temporal_only",
    "sensor_atms_spatial_only",
    "sensor_atms_anchor_residual",
    "sensor_atms_topomap_residual",
}

SENSOR_DIRECT_READOUTS |= VARIABLE_SENSOR_READOUTS


class SensorAttentionPoolReadout(nn.Module):
    """Directly pool the complete sensor-token set with learned scalar weights."""

    def __init__(
        self,
        feature_dim: int,
        output_dim: int,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.input_norm = nn.LayerNorm(self.feature_dim)
        self.score = nn.Linear(self.feature_dim, 1, bias=False)
        self.projection = Proj_eeg_v2(
            embedding_dim=self.feature_dim,
            proj_dim=int(output_dim),
            drop_proj=float(dropout),
            info_bottleneck=False,
        )

    def forward(self, sensor_tokens):
        if sensor_tokens.ndim != 3 or sensor_tokens.shape[-1] != self.feature_dim:
            raise ValueError(
                "SensorAttentionPoolReadout expected [B, C, "
                f"{self.feature_dim}], got {tuple(sensor_tokens.shape)}"
            )
        normalized = self.input_norm(sensor_tokens)
        weights = self.score(normalized).softmax(dim=1)
        return self.projection((sensor_tokens * weights).sum(dim=1))


class SensorATMSv2ConvReadout(nn.Module):
    """Apply the exact ATMS_v2 multiscale temporal/spatial convolution trunk."""

    def __init__(
        self,
        num_sensors: int,
        output_dim: int,
    ) -> None:
        super().__init__()
        self.num_sensors = int(num_sensors)
        self.patch_embedding = PatchEmbedding_v2(
            emb_size=40,
            num_channels=self.num_sensors,
        )
        self.flatten = FlattenHead()
        self.projection = Proj_eeg_v2(
            embedding_dim=PatchEmbedding_v2._T_BINS * 40,
            proj_dim=int(output_dim),
            info_bottleneck=False,
        )

    def forward(self, sensor_tokens):
        if sensor_tokens.ndim != 3 or sensor_tokens.shape[1] != self.num_sensors:
            raise ValueError(
                "SensorATMSv2ConvReadout expected [B, "
                f"{self.num_sensors}, D], got {tuple(sensor_tokens.shape)}"
            )
        return self.projection(self.flatten(self.patch_embedding(sensor_tokens)))


def _as_batched_positions(sensor_positions, sensor_tokens):
    if sensor_positions is None:
        raise ValueError("This readout requires physical sensor positions")
    positions = sensor_positions.to(
        device=sensor_tokens.device, dtype=sensor_tokens.dtype
    )
    if positions.ndim == 2:
        positions = positions.unsqueeze(0).expand(
            sensor_tokens.shape[0], -1, -1
        )
    expected = (sensor_tokens.shape[0], sensor_tokens.shape[1], 2)
    if tuple(positions.shape) != expected:
        raise ValueError(
            f"sensor_positions must be [C,2] or [B,C,2], expected {expected}, "
            f"got {tuple(positions.shape)}"
        )
    return positions


def _as_sensor_mask(sensor_mask, sensor_tokens):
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
        raise ValueError("Every sample must contain at least one valid sensor")
    return mask


def _masked_sensor_statistics(features, mask, canonical_sensor_count):
    """Return mean/std/max/min plus observed fraction for a sensor set."""

    mask_f = mask.unsqueeze(-1).to(features.dtype)
    count = mask_f.sum(dim=1).clamp_min(1.0)
    mean = (features * mask_f).sum(dim=1) / count
    variance = ((features - mean.unsqueeze(1)).square() * mask_f).sum(
        dim=1
    ) / count
    std = torch.sqrt(variance + 1e-6)
    limit = torch.finfo(features.dtype)
    maximum = features.masked_fill(~mask.unsqueeze(-1), limit.min).max(dim=1).values
    minimum = features.masked_fill(~mask.unsqueeze(-1), limit.max).min(dim=1).values
    observed_fraction = count / float(canonical_sensor_count)
    return torch.cat((mean, std, maximum, minimum, observed_fraction), dim=-1)


class MultiStatisticSetReadout(nn.Module):
    """Permutation-invariant, query-free readout for a variable sensor set.

    A shared nonlinear sensor encoder receives both the BrainViT token and its
    physical XY coordinate.  Mean/std/max/min retain substantially more field
    information than the historical single scalar-attention average.
    """

    def __init__(
        self,
        feature_dim: int,
        output_dim: int,
        canonical_sensor_count: int,
        hidden_dim: int = 160,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.canonical_sensor_count = int(canonical_sensor_count)
        self.feature_encoder = nn.Sequential(
            nn.LayerNorm(self.feature_dim),
            nn.Linear(self.feature_dim, 2 * self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(2 * self.hidden_dim, self.hidden_dim),
        )
        self.position_encoder = nn.Sequential(
            nn.Linear(2, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.projection = Proj_eeg_v2(
            embedding_dim=4 * self.hidden_dim + 1,
            proj_dim=int(output_dim),
            drop_proj=float(dropout),
            info_bottleneck=False,
        )

    def forward(
        self, sensor_tokens, *, sensor_mask=None, sensor_positions=None
    ):
        mask = _as_sensor_mask(sensor_mask, sensor_tokens)
        positions = _as_batched_positions(sensor_positions, sensor_tokens)
        features = self.feature_encoder(sensor_tokens)
        features = features + self.position_encoder(positions)
        features = features * mask.unsqueeze(-1).to(features.dtype)
        return self.projection(
            _masked_sensor_statistics(
                features, mask, self.canonical_sensor_count
            )
        )


class GeometryGraphBlock(nn.Module):
    """Local geometry message passing without fixed channel count."""

    def __init__(
        self,
        feature_dim: int,
        neighbors: int = 12,
        bandwidth: float = 1.0,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.neighbors = int(neighbors)
        self.bandwidth = float(bandwidth)
        self.norm = nn.LayerNorm(self.feature_dim)
        self.update = nn.Sequential(
            nn.Linear(2 * self.feature_dim, 2 * self.feature_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(2 * self.feature_dim, self.feature_dim),
            nn.Dropout(float(dropout)),
        )

    def forward(self, sensor_tokens, sensor_positions, sensor_mask):
        positions = _as_batched_positions(sensor_positions, sensor_tokens)
        mask = _as_sensor_mask(sensor_mask, sensor_tokens)
        distances = torch.cdist(positions, positions).square()
        valid_keys = mask[:, None, :]
        distances = distances.masked_fill(~valid_keys, torch.inf)
        k = min(self.neighbors, sensor_tokens.shape[1])
        nearest = distances.topk(k=k, dim=-1, largest=False).indices
        local = torch.zeros_like(distances, dtype=torch.bool)
        local.scatter_(-1, nearest, True)
        weights = torch.exp(
            -distances / (2.0 * self.bandwidth * self.bandwidth)
        )
        weights = weights * local.to(weights.dtype) * valid_keys.to(weights.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        normalized = self.norm(sensor_tokens)
        neighbor_features = torch.einsum("bij,bjd->bid", weights, normalized)
        delta = self.update(
            torch.cat((normalized, neighbor_features - normalized), dim=-1)
        )
        output = sensor_tokens + delta
        return output * mask.unsqueeze(-1).to(output.dtype)


def _farthest_point_indices(positions, count):
    """Deterministic farthest-point anchors on the audited helmet XY grid."""

    count = min(int(count), int(positions.shape[0]))
    chosen = [int(positions.square().sum(dim=-1).argmax().item())]
    closest = torch.cdist(
        positions, positions[chosen]
    ).squeeze(-1)
    for _ in range(1, count):
        index = int(closest.argmax().item())
        chosen.append(index)
        distance = torch.cdist(
            positions, positions[index : index + 1]
        ).squeeze(-1)
        closest = torch.minimum(closest, distance)
    return torch.tensor(chosen, dtype=torch.long)


class GeometryBasisMapper(nn.Module):
    """Map any observed sensor subset to fixed physical basis coefficients."""

    def __init__(
        self,
        reference_positions,
        output_tokens: int,
        mode: str,
        bandwidth: float = 1.0,
        local_sensors: int = 24,
    ) -> None:
        super().__init__()
        reference = torch.as_tensor(reference_positions, dtype=torch.float32)
        if reference.ndim != 2 or reference.shape[1] != 2:
            raise ValueError("reference_positions must be [C,2]")
        self.output_tokens = int(output_tokens)
        self.mode = str(mode)
        self.bandwidth = float(bandwidth)
        self.local_sensors = int(local_sensors)
        if self.mode == "rbf":
            indices = _farthest_point_indices(reference, self.output_tokens)
            anchors = reference.index_select(0, indices)
            self.output_tokens = int(anchors.shape[0])
            self.register_buffer("anchors", anchors, persistent=True)
            self.register_buffer("frequencies", torch.empty(0, 2), persistent=False)
            self.register_buffer("phases", torch.empty(0), persistent=False)
        elif self.mode == "fourier":
            frequencies = []
            radius = 0
            while len(frequencies) < self.output_tokens - 1:
                radius += 1
                shell = []
                for x_frequency in range(-radius, radius + 1):
                    for y_frequency in range(-radius, radius + 1):
                        if max(abs(x_frequency), abs(y_frequency)) != radius:
                            continue
                        if x_frequency < 0 or (
                            x_frequency == 0 and y_frequency <= 0
                        ):
                            continue
                        shell.append((x_frequency, y_frequency))
                shell.sort(key=lambda item: (item[0] ** 2 + item[1] ** 2, item))
                for frequency in shell:
                    frequencies.extend((frequency, frequency))
                    if len(frequencies) >= self.output_tokens - 1:
                        break
            frequencies = torch.tensor(
                frequencies[: self.output_tokens - 1], dtype=torch.float32
            )
            phases = torch.tensor(
                [0.0 if index % 2 == 0 else math.pi / 2.0
                 for index in range(self.output_tokens - 1)],
                dtype=torch.float32,
            )
            self.register_buffer("anchors", torch.empty(0, 2), persistent=False)
            self.register_buffer("frequencies", frequencies, persistent=True)
            self.register_buffer("phases", phases, persistent=True)
        else:
            raise ValueError(f"Unknown geometry basis mode: {mode!r}")
        center = reference.mean(dim=0)
        scale = (reference - center).abs().amax().clamp_min(1e-6)
        self.register_buffer("position_center", center, persistent=True)
        self.register_buffer("position_scale", scale, persistent=True)

    def forward(self, sensor_tokens, sensor_positions, sensor_mask):
        positions = _as_batched_positions(sensor_positions, sensor_tokens)
        mask = _as_sensor_mask(sensor_mask, sensor_tokens)
        mask_f = mask.to(sensor_tokens.dtype)
        if self.mode == "rbf":
            anchors = self.anchors.to(sensor_tokens.dtype)
            distances = torch.cdist(
                anchors.unsqueeze(0).expand(sensor_tokens.shape[0], -1, -1),
                positions,
            ).square()
            distances = distances.masked_fill(~mask[:, None, :], torch.inf)
            if self.local_sensors > 0:
                k = min(self.local_sensors, sensor_tokens.shape[1])
                nearest = distances.topk(k=k, dim=-1, largest=False).indices
                local = torch.zeros_like(distances, dtype=torch.bool)
                local.scatter_(-1, nearest, True)
            else:
                local = torch.ones_like(distances, dtype=torch.bool)
            weights = torch.exp(
                -distances / (2.0 * self.bandwidth * self.bandwidth)
            )
            weights = weights * local.to(weights.dtype)
            weights = weights * mask[:, None, :].to(weights.dtype)
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            return torch.einsum("bmc,bcd->bmd", weights, sensor_tokens)

        normalized_positions = (
            (positions - self.position_center.to(positions.dtype))
            / self.position_scale.to(positions.dtype)
            * math.pi
        )
        angles = torch.einsum(
            "bcd,md->bcm",
            normalized_positions,
            self.frequencies.to(positions.dtype),
        )
        oscillatory = torch.cos(
            angles + self.phases.to(positions.dtype)[None, None, :]
        )
        basis = torch.cat(
            (torch.ones_like(oscillatory[:, :, :1]), oscillatory), dim=-1
        )
        basis = basis * mask_f.unsqueeze(-1)
        denominator = basis.abs().sum(dim=1).clamp_min(1e-6)
        return torch.einsum("bcm,bcd->bmd", basis, sensor_tokens) / denominator.unsqueeze(-1)


class GeometryBasisReadout(nn.Module):
    """Query-free geometry projection followed by a fixed-size Mixer head."""

    def __init__(
        self,
        reference_positions,
        basis_tokens: int,
        feature_dim: int,
        output_dim: int,
        basis_mode: str,
        graph_layers: int = 0,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.graph_blocks = nn.ModuleList(
            [
                GeometryGraphBlock(
                    feature_dim=feature_dim,
                    neighbors=12,
                    bandwidth=1.0,
                    dropout=dropout,
                )
                for _ in range(int(graph_layers))
            ]
        )
        self.mapper = GeometryBasisMapper(
            reference_positions=reference_positions,
            output_tokens=basis_tokens,
            mode=basis_mode,
            bandwidth=1.0,
            local_sensors=24,
        )
        self.readout = AxisWiseResidualMLPReadoutV2(
            num_tokens=self.mapper.output_tokens,
            feature_dim=feature_dim,
            output_dim=output_dim,
            depth=2,
            token_hidden_dim=max(32, self.mapper.output_tokens),
            feature_hidden_dim=2 * feature_dim,
            compressed_dim=8,
            dropout=dropout,
        )

    def forward(
        self, sensor_tokens, *, sensor_mask=None, sensor_positions=None
    ):
        mask = _as_sensor_mask(sensor_mask, sensor_tokens)
        positions = _as_batched_positions(sensor_positions, sensor_tokens)
        for block in self.graph_blocks:
            sensor_tokens = block(sensor_tokens, positions, mask)
        basis_tokens = self.mapper(sensor_tokens, positions, mask)
        return self.readout(basis_tokens)


class HybridAnchorStatisticReadout(nn.Module):
    """Fuse local helmet anchors with global set moments, without queries."""

    def __init__(
        self,
        reference_positions,
        basis_tokens: int,
        feature_dim: int,
        output_dim: int,
        canonical_sensor_count: int,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.anchor = GeometryBasisReadout(
            reference_positions=reference_positions,
            basis_tokens=basis_tokens,
            feature_dim=feature_dim,
            output_dim=output_dim,
            basis_mode="rbf",
            graph_layers=1,
            dropout=dropout,
        )
        self.statistics = MultiStatisticSetReadout(
            feature_dim=feature_dim,
            output_dim=output_dim,
            canonical_sensor_count=canonical_sensor_count,
            hidden_dim=160,
            dropout=dropout,
        )
        self.gate_logits = nn.Parameter(torch.zeros(output_dim))
        self.output_norm = nn.LayerNorm(output_dim)

    def forward(
        self, sensor_tokens, *, sensor_mask=None, sensor_positions=None
    ):
        anchor = self.anchor(
            sensor_tokens,
            sensor_mask=sensor_mask,
            sensor_positions=sensor_positions,
        )
        statistics = self.statistics(
            sensor_tokens,
            sensor_mask=sensor_mask,
            sensor_positions=sensor_positions,
        )
        gate = torch.sigmoid(self.gate_logits).unsqueeze(0)
        return self.output_norm(gate * anchor + (1.0 - gate) * statistics)


class SigLIPProbeReadout(nn.Module):
    """Pool K resampler latents with one learned cross-attention probe.

    This follows the important ordering of SigLIP's attention-pooling head:
    the learned probe is the sole query, the complete latent set supplies keys
    and values, and the pooled token is refined by a pre-norm residual MLP.
    A final residual projection maps BrainViT's token width to the visual
    embedding dimension used by the unchanged retrieval pipeline.
    """

    def __init__(
        self,
        feature_dim: int,
        output_dim: int,
        num_heads: int,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if feature_dim % num_heads != 0:
            raise ValueError(
                f"feature_dim={feature_dim} must be divisible by heads={num_heads}"
            )
        self.feature_dim = int(feature_dim)
        self.probe = nn.Parameter(torch.empty(1, 1, self.feature_dim))
        nn.init.normal_(self.probe, std=self.feature_dim ** -0.5)
        self.attention = nn.MultiheadAttention(
            embed_dim=self.feature_dim,
            num_heads=int(num_heads),
            dropout=float(dropout),
            batch_first=True,
        )
        self.layernorm = nn.LayerNorm(self.feature_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.feature_dim, 4 * self.feature_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * self.feature_dim, self.feature_dim),
            nn.Dropout(dropout),
        )
        self.projection = Proj_eeg_v2(
            embedding_dim=self.feature_dim,
            proj_dim=int(output_dim),
            drop_proj=dropout,
            info_bottleneck=False,
        )

    def forward(self, latents):
        if latents.ndim != 3 or latents.shape[-1] != self.feature_dim:
            raise ValueError(
                "SigLIPProbeReadout expected [B, K, "
                f"{self.feature_dim}], got {tuple(latents.shape)}"
            )
        probe = self.probe.expand(latents.shape[0], -1, -1)
        pooled, _ = self.attention(
            probe,
            latents,
            latents,
            need_weights=False,
        )
        pooled = pooled + self.mlp(self.layernorm(pooled))
        return self.projection(pooled[:, 0])


class SpatioTemporalConvReadout(nn.Module):
    """Locally mix the learned-query grid before the historical flat head.

    The K learned resampler slots form the first grid axis and BrainViT's
    temporal feature width forms the second.  A residual Conv2d block jointly
    mixes neighbouring query slots and temporal features while preserving the
    exact ``[B, K, T]`` shape expected by the historical ``K*T -> output``
    projection.  The final pointwise convolution is initialized near zero, so
    the readout starts close to direct flattening instead of perturbing the
    complete encoder at initialization.
    """

    def __init__(
        self,
        num_queries: int,
        feature_dim: int,
        hidden_channels: int = 32,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.num_queries = int(num_queries)
        self.feature_dim = int(feature_dim)
        hidden_channels = int(hidden_channels)
        if self.num_queries <= 0 or self.feature_dim <= 0:
            raise ValueError(
                "num_queries and feature_dim must be positive, got "
                f"{self.num_queries} and {self.feature_dim}"
            )
        if hidden_channels <= 0:
            raise ValueError(
                f"hidden_channels must be positive, got {hidden_channels}"
            )
        norm_groups = 4 if hidden_channels % 4 == 0 else 1
        self.local_mixer = nn.Sequential(
            nn.Conv2d(
                1,
                hidden_channels,
                kernel_size=(3, 9),
                padding=(1, 4),
                bias=False,
            ),
            nn.GroupNorm(norm_groups, hidden_channels),
            nn.GELU(),
            nn.Dropout2d(float(dropout)),
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=(3, 9),
                padding=(1, 4),
                groups=hidden_channels,
                bias=False,
            ),
            nn.GroupNorm(norm_groups, hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 1, kernel_size=1, bias=False),
        )
        nn.init.normal_(self.local_mixer[-1].weight, mean=0.0, std=1e-3)

    def forward(self, latents):
        expected = (self.num_queries, self.feature_dim)
        if latents.ndim != 3 or tuple(latents.shape[1:]) != expected:
            raise ValueError(
                "SpatioTemporalConvReadout expected [B, "
                f"{self.num_queries}, {self.feature_dim}], got "
                f"{tuple(latents.shape)}"
            )
        grid = latents.unsqueeze(1)
        mixed = grid + self.local_mixer(grid)
        return mixed.contiguous().view(mixed.shape[0], -1)


class BrainViT(ATMSv2Ablation):
    """Official model entry for the canonical variable-channel architecture."""

    supports_subject_montage = True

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
        private_adapter_rank: int = 0,
        private_adapter_scale: float = 1.0,
        train_visual_probability: float | None = None,
        readout_type: str = DEFAULT_BRAINVIT_READOUT,
        electrode_position_encoding: str = (
            DEFAULT_BRAINVIT_ELECTRODE_POSITION_ENCODING
        ),
        temporal_position_encoding: str = (
            DEFAULT_BRAINVIT_TEMPORAL_POSITION_ENCODING
        ),
        use_softplus_temp: bool = False,
        info_bottleneck: bool = False,
        fwd_weight: float = 0.5,
        **kwargs,
    ) -> None:
        if kwargs:
            unexpected = ", ".join(sorted(kwargs))
            raise TypeError(f"Unexpected BrainViT arguments: {unexpected}")
        # --dataset nsd: the backbone sees the [C_tok, T_tok] grid produced by the
        # subject-specific voxel adapter instead of a sensor x time array.
        _nsd_adapter = nsd_mode.build_adapter() if nsd_mode.is_nsd() else None
        if _nsd_adapter is not None:
            num_channels = _nsd_adapter.tokens
            sequence_length = _nsd_adapter.token_dim
        if train_visual_probability is None:
            # Mixed full/posterior channel training is specific to the
            # 63-electrode EEG dataset. MEG and synthetic sensor grids default
            # to mask/ID-driven variable-channel inputs without EEG slicing.
            train_visual_probability = 0.5 if int(num_channels) == 63 else 0.0
        super().__init__(
            variant="variable_channel_latent_resampler",
            num_channels=num_channels,
            sequence_length=sequence_length,
            num_subjects=num_subjects,
            num_latents=num_latents,
            use_softplus_temp=use_softplus_temp,
            info_bottleneck=info_bottleneck,
            fwd_weight=fwd_weight,
            resampler_k=num_queries,
            resampler_train_visual_probability=train_visual_probability,
            resampler_transformer_layers=transformer_layers,
            resampler_model_dim=model_dim,
            resampler_ff_dim=ff_dim,
            resampler_num_heads=transformer_heads,
            resampler_private_rank=private_adapter_rank,
            resampler_private_scale=private_adapter_scale,
            resampler_electrode_position_encoding=(
                electrode_position_encoding
            ),
            resampler_temporal_position_encoding=(
                temporal_position_encoding
            ),
        )
        self.transformer_layers = int(transformer_layers)
        self.model_dim = int(model_dim)
        self.readout_type = str(readout_type).strip().lower()
        self.electrode_position_encoding = str(
            electrode_position_encoding
        ).strip().lower()
        self.temporal_position_encoding = str(
            temporal_position_encoding
        ).strip().lower()
        if self.readout_type not in {
            "flatten",
            "spatiotemporal_conv",
            "siglip_probe",
        } | SENSOR_DIRECT_READOUTS | PRE_RESAMPLER_READOUTS:
            raise ValueError(
                "BrainViT readout_type must be 'flatten', "
                "'spatiotemporal_conv', 'siglip_probe', "
                "'sensor_attention_pool', 'sensor_probe', "
                "'sensor_resampler', 'sensor_atmsv2_conv', or "
                "'sensor_mlp_mixer', 'sensor_mlp_mixer_resampler', or a "
                "query-free variable-sensor geometry/set readout, "
                f"got {readout_type!r}"
            )
        self.probe_readout = None
        self.conv_readout = None
        self.sensor_readout = None
        self.pre_resampler_mixer = None
        self.variable_sensor_readout = self.readout_type in VARIABLE_SENSOR_READOUTS
        self.sensor_only_resampler = self.readout_type in {
            "sensor_resampler",
            "sensor_mlp_mixer_resampler",
        }
        if self.readout_type == "siglip_probe":
            probe_heads = 5 if self.model_dim == 250 else 8
            if self.model_dim % probe_heads != 0:
                probe_heads = 4
            if self.model_dim % probe_heads != 0:
                raise ValueError(
                    f"No valid probe head count for model_dim={self.model_dim}"
                )
            self.probe_readout = SigLIPProbeReadout(
                feature_dim=self.model_dim,
                output_dim=num_latents,
                num_heads=probe_heads,
            )
            # The historical K*D -> output projection is not on this forward
            # path.  Remove its parameters so optimizer state, checkpoint size,
            # and reported capacity describe the probe model truthfully.
            self.proj_eeg = nn.Identity()
        elif self.readout_type == "spatiotemporal_conv":
            self.conv_readout = SpatioTemporalConvReadout(
                num_queries=num_queries,
                feature_dim=self.model_dim,
            )
        elif self.readout_type == "sensor_attention_pool":
            self.sensor_readout = SensorAttentionPoolReadout(
                feature_dim=self.model_dim,
                output_dim=num_latents,
            )
        elif self.readout_type == "sensor_probe":
            probe_heads = 5 if self.model_dim == 250 else 8
            if self.model_dim % probe_heads != 0:
                probe_heads = 4
            if self.model_dim % probe_heads != 0:
                raise ValueError(
                    f"No valid probe head count for model_dim={self.model_dim}"
                )
            self.sensor_readout = SigLIPProbeReadout(
                feature_dim=self.model_dim,
                output_dim=num_latents,
                num_heads=probe_heads,
            )
        elif self.readout_type == "sensor_atmsv2_conv":
            self.sensor_readout = SensorATMSv2ConvReadout(
                num_sensors=num_channels,
                output_dim=num_latents,
            )
        elif self.readout_type == "sensor_mlp_mixer":
            # Three global sensor/feature mixer blocks preserve the complete
            # [C,D] state. D->4 compression yields C*4=1084 values before the
            # final projection and keeps total parameters within 3% of the
            # ATMS_v2 convolution control for C=271, D=250.
            self.sensor_readout = AxisWiseResidualMLPReadoutV2(
                num_tokens=num_channels,
                feature_dim=self.model_dim,
                output_dim=num_latents,
                depth=3,
                token_hidden_dim=72,
                feature_hidden_dim=570,
                compressed_dim=4,
                dropout=0.3,
            )
        elif self.readout_type == "sensor_mlp_mixer_resampler":
            # Match the full-grid processing prefix of sensor_mlp_mixer, but
            # keep [B,C,D] intact and place the inherited K-query resampler
            # after it. The subject token is excluded from both paths so the
            # direct and resampled controls see exactly the same sensor grid.
            self.pre_resampler_mixer = AxisWiseResidualMLPMixerV2(
                num_tokens=num_channels,
                feature_dim=self.model_dim,
                depth=3,
                token_hidden_dim=72,
                feature_hidden_dim=570,
                dropout=0.3,
            )
        elif self.variable_sensor_readout:
            if hasattr(self.encoder, "electrode_montage_xy"):
                reference_positions = self.encoder.electrode_montage_xy.mean(
                    dim=0
                )
            elif int(num_channels) == 271:
                from bha.data.meg_montage import things_meg_subject_montage_xy

                reference_positions = things_meg_subject_montage_xy().mean(
                    dim=0
                )
            else:
                # Lightweight deterministic fallback for synthetic/unit-test
                # channel sets. Production MEG uses the audited montage above.
                angles = torch.linspace(
                    0.0,
                    2.0 * math.pi,
                    steps=int(num_channels) + 1,
                )[:-1]
                reference_positions = torch.stack(
                    (angles.cos(), angles.sin()), dim=-1
                )
            self.register_buffer(
                "readout_reference_positions",
                reference_positions.detach().clone(),
                persistent=False,
            )
            if self.readout_type == "sensor_deepset_multistat":
                self.sensor_readout = MultiStatisticSetReadout(
                    feature_dim=self.model_dim,
                    output_dim=num_latents,
                    canonical_sensor_count=num_channels,
                )
            elif self.readout_type in {
                "sensor_physical_anchor_query",
                "sensor_topomap_conv",
                "sensor_atms_canonical",
                "sensor_atms_temporal_only",
                "sensor_atms_spatial_only",
                "sensor_atms_anchor_residual",
                "sensor_atms_topomap_residual",
            }:
                from bha.models.readouts.meg_brainvit_readouts import (
                    CanonicalATMSReadout,
                    PhysicalAnchorQueryReadout,
                    RBFTopomapConvReadout,
                    ResidualATMSGeometryReadout,
                )

                if self.readout_type in {
                    "sensor_atms_canonical", "sensor_atms_temporal_only",
                    "sensor_atms_spatial_only",
                }:
                    self.sensor_readout = CanonicalATMSReadout(
                        reference_positions=reference_positions,
                        output_dim=num_latents,
                        convolution_axes={
                            "sensor_atms_canonical": "temporal_spatial",
                            "sensor_atms_temporal_only": "temporal_only",
                            "sensor_atms_spatial_only": "spatial_only",
                        }[self.readout_type],
                    )
                elif self.readout_type == "sensor_physical_anchor_query":
                    self.sensor_readout = PhysicalAnchorQueryReadout(
                        reference_positions=reference_positions,
                        num_anchors=num_queries,
                        feature_dim=self.model_dim,
                        output_dim=num_latents,
                    )
                elif self.readout_type == "sensor_topomap_conv":
                    self.sensor_readout = RBFTopomapConvReadout(
                        reference_positions=reference_positions,
                        feature_dim=self.model_dim,
                        output_dim=num_latents,
                    )
                else:
                    geometry = (
                        "anchor"
                        if self.readout_type == "sensor_atms_anchor_residual"
                        else "topomap"
                    )
                    self.sensor_readout = ResidualATMSGeometryReadout(
                        reference_positions=reference_positions,
                        num_anchors=num_queries,
                        feature_dim=self.model_dim,
                        output_dim=num_latents,
                        geometry=geometry,
                    )
            elif self.readout_type == "sensor_hybrid_anchor_stats":
                self.sensor_readout = HybridAnchorStatisticReadout(
                    reference_positions=reference_positions,
                    basis_tokens=num_queries,
                    feature_dim=self.model_dim,
                    output_dim=num_latents,
                    canonical_sensor_count=num_channels,
                )
            else:
                basis_mode = (
                    "fourier"
                    if self.readout_type in {
                        "sensor_fourier_basis",
                        "sensor_graph_fourier",
                    }
                    else "rbf"
                )
                graph_layers = int(
                    self.readout_type in {
                        "sensor_graph_rbf",
                        "sensor_graph_fourier",
                    }
                )
                self.sensor_readout = GeometryBasisReadout(
                    reference_positions=reference_positions,
                    basis_tokens=num_queries,
                    feature_dim=self.model_dim,
                    output_dim=num_latents,
                    basis_mode=basis_mode,
                    graph_layers=graph_layers,
                )
        if self.sensor_readout is not None:
            # These diagnostics bypass the inherited K-query modules. Removing
            # them keeps parameter counts and optimizer state truthful.
            self.enc_eeg = nn.Identity()
            self.proj_eeg = nn.Identity()
        self.private_adapter_rank = int(private_adapter_rank)
        self.subject_conditioning_enabled = True
        self.output_private_adapter = (
            SubjectLowRankResidual(
                num_subjects=num_subjects,
                dim=num_latents,
                rank=self.private_adapter_rank,
                scale=private_adapter_scale,
            )
            if self.private_adapter_rank > 0
            else None
        )
        if _nsd_adapter is not None:
            self.nsd_input_adapter = _nsd_adapter

    def _nsd_tokens(self, x):
        """--dataset nsd: map [B, Vmax+1] voxel rows to the shared token grid."""
        adapter = getattr(self, "nsd_input_adapter", None)
        return x if adapter is None else adapter(x)

    def _sensor_tokens(self, context, sensor_count=None):
        """Return only configured sensor tokens, excluding a subject token."""
        if context.ndim != 3 or context.shape[-1] != self.model_dim:
            raise ValueError(
                "BrainViT context must be [B, N, "
                f"{self.model_dim}], got {tuple(context.shape)}"
            )
        if sensor_count is None:
            sensor_count = self.num_channels
        sensor_count = int(sensor_count)
        if context.shape[1] == sensor_count:
            return context
        if context.shape[1] == sensor_count + 1:
            return context[:, -sensor_count:, :]
        raise ValueError(
            "BrainViT expected the context to contain either exactly "
            f"{sensor_count} sensor tokens or one subject token plus sensors; "
            f"got {context.shape[1]} tokens"
        )

    def _canonicalize_sensor_grid(self, sensor_tokens, sensor_mask, electrode_ids):
        if electrode_ids is None:
            electrode_ids = torch.arange(
                sensor_tokens.shape[1],
                device=sensor_tokens.device,
                dtype=torch.long,
            )
        if (
            sensor_tokens.shape[1] == self.num_channels
            and torch.equal(
                electrode_ids,
                torch.arange(
                    self.num_channels,
                    device=electrode_ids.device,
                    dtype=torch.long,
                ),
            )
        ):
            return sensor_tokens, sensor_mask
        canonical = sensor_tokens.new_zeros(
            sensor_tokens.shape[0], self.num_channels, sensor_tokens.shape[-1]
        )
        canonical.index_copy_(1, electrode_ids, sensor_tokens)
        canonical_mask = torch.zeros(
            sensor_tokens.shape[0], self.num_channels,
            device=sensor_tokens.device, dtype=torch.bool,
        )
        canonical_mask.index_copy_(1, electrode_ids, sensor_mask)
        return canonical, canonical_mask

    def _readout_sensor_positions(
        self, electrode_ids, montage_subject_ids, sensor_tokens
    ):
        if hasattr(self.encoder, "electrode_montage_xy"):
            positions = self.encoder._rotary_positions(
                electrode_ids,
                include_subject_token=False,
                montage_subject_ids=montage_subject_ids,
            )
            if positions is not None:
                return positions
        reference = self.readout_reference_positions.index_select(
            0, electrode_ids.to(self.readout_reference_positions.device)
        )
        return reference.to(sensor_tokens.device)

    def _readout(
        self,
        context,
        *,
        sensor_mask=None,
        electrode_ids=None,
        montage_subject_ids=None,
    ):
        sensor_count = (
            sensor_mask.shape[1]
            if sensor_mask is not None
            else self.num_channels
        )
        if self.sensor_readout is not None:
            sensor_tokens = self._sensor_tokens(context, sensor_count)
            mask = _as_sensor_mask(sensor_mask, sensor_tokens)
            if self.variable_sensor_readout:
                positions = self._readout_sensor_positions(
                    electrode_ids, montage_subject_ids, sensor_tokens
                )
                return self.sensor_readout(
                    sensor_tokens,
                    sensor_mask=mask,
                    sensor_positions=positions,
                )
            sensor_tokens, _ = self._canonicalize_sensor_grid(
                sensor_tokens, mask, electrode_ids
            )
            return self.sensor_readout(sensor_tokens)
        if self.pre_resampler_mixer is not None:
            sensor_tokens = self._sensor_tokens(context, sensor_count)
            mask = _as_sensor_mask(sensor_mask, sensor_tokens)
            sensor_tokens, _ = self._canonicalize_sensor_grid(
                sensor_tokens, mask, electrode_ids
            )
            context = self.pre_resampler_mixer(sensor_tokens)
        elif self.sensor_only_resampler:
            context = self._sensor_tokens(context, sensor_count)
        latents = self.enc_eeg[0](context)
        if self.probe_readout is not None:
            return self.probe_readout(latents)
        if self.conv_readout is not None:
            return self.proj_eeg(self.conv_readout(latents))
        return self.proj_eeg(self.enc_eeg[1](latents))

    def set_subject_conditioning_enabled(self, enabled: bool) -> None:
        """Enable learned subject tokens/adapters without disabling montage.

        Strict LOSO calls this with ``False`` while still passing the public
        zero-based subject ID so RoPE can select the matching metadata row.
        """

        self.subject_conditioning_enabled = bool(enabled)

    def forward(
        self,
        x,
        subject_ids,
        lora_pairs=None,
        *,
        montage_subject_ids=None,
        channel_ids=None,
        channel_mask=None,
    ):
        del lora_pairs
        x = self._nsd_tokens(x)
        x = self.input_time_shuffle(x)
        # Perform the historical 17/63 selection before constructing masks so
        # the encoder and readout share one exact sensor subset.
        x = self.encoder.select_training_channels(x)
        if montage_subject_ids is None:
            montage_subject_ids = subject_ids
        electrode_ids = self.encoder._electrode_ids(
            x.shape[1], x.device, channel_ids=channel_ids
        )
        if channel_mask is None:
            channel_mask = x.abs().amax(dim=-1) > 0
        else:
            channel_mask = channel_mask.to(device=x.device, dtype=torch.bool)
        conditioning_ids = (
            subject_ids if self.subject_conditioning_enabled else None
        )
        context = self.encoder(
            x,
            None,
            conditioning_ids,
            montage_subject_ids=montage_subject_ids,
            apply_channel_subsampling=False,
            channel_ids=electrode_ids,
            channel_mask=channel_mask,
        )
        embedding = self._readout(
            context,
            sensor_mask=channel_mask,
            electrode_ids=electrode_ids,
            montage_subject_ids=montage_subject_ids,
        )
        if self.output_private_adapter is not None:
            embedding = self.output_private_adapter(
                embedding, conditioning_ids
            )
        return embedding

    def forward_shared_private(self, x, subject_ids):
        """Return known-subject and strict shared-path embeddings.

        Channel subset sampling is performed once so both paths see identical
        EEG inputs.  The shared path never receives a subject token and never
        activates private low-rank adapters; it is therefore exactly the path
        used for held-out LOSO inference.
        """
        if self.private_adapter_rank <= 0:
            raise RuntimeError(
                "forward_shared_private requires private_adapter_rank > 0"
            )
        x = self._nsd_tokens(x)
        x = self.input_time_shuffle(x)
        x = self.encoder.select_training_channels(x)
        channel_mask = x.abs().amax(dim=-1) > 0
        electrode_ids = self.encoder._electrode_ids(x.shape[1], x.device)
        private_context = self.encoder(
            x,
            None,
            subject_ids,
            montage_subject_ids=subject_ids,
            apply_channel_subsampling=False,
            channel_ids=electrode_ids,
            channel_mask=channel_mask,
        )
        shared_context = self.encoder(
            x,
            None,
            None,
            montage_subject_ids=subject_ids,
            apply_channel_subsampling=False,
            channel_ids=electrode_ids,
            channel_mask=channel_mask,
        )
        private_embedding = self._readout(
            private_context,
            sensor_mask=channel_mask,
            electrode_ids=electrode_ids,
            montage_subject_ids=subject_ids,
        )
        private_embedding = self.output_private_adapter(
            private_embedding, subject_ids
        )
        shared_embedding = self._readout(
            shared_context,
            sensor_mask=channel_mask,
            electrode_ids=electrode_ids,
            montage_subject_ids=subject_ids,
        )
        return private_embedding, shared_embedding

    def forward_with_resampler_latents(
        self, x, subject_ids, *, montage_subject_ids=None
    ):
        """Return the deployable embedding and the pre-projection K latents.

        Retrieval continues to call :meth:`forward` and is therefore unchanged.
        Native-space reconstruction heads can use this explicit interface to
        recover information that the final 1024-d retrieval projection may have
        discarded.  This method intentionally replays the exact modules and
        ordering used by the inherited ``ATMSv2Ablation.forward`` path.
        """
        if self.sensor_readout is not None:
            raise RuntimeError(
                f"readout_type={self.readout_type!r} bypasses the K-query "
                "resampler and therefore has no resampler latents"
            )
        x = self._nsd_tokens(x)
        x = self.input_time_shuffle(x)
        if montage_subject_ids is None:
            montage_subject_ids = subject_ids
        conditioning_ids = (
            subject_ids if self.subject_conditioning_enabled else None
        )
        context = self.encoder(
            x,
            None,
            conditioning_ids,
            montage_subject_ids=montage_subject_ids,
        )
        if self.pre_resampler_mixer is not None:
            context = self.pre_resampler_mixer(self._sensor_tokens(context))
        elif self.sensor_only_resampler:
            context = self._sensor_tokens(context)
        resampler = self.enc_eeg[0]
        latents = resampler(context)
        if self.probe_readout is not None:
            embedding = self.probe_readout(latents)
        else:
            embedding = self.proj_eeg(self.enc_eeg[1](latents))
        return embedding, latents


__all__ = [
    "BrainViT",
    "GeometryBasisReadout",
    "HybridAnchorStatisticReadout",
    "MultiStatisticSetReadout",
    "SensorATMSv2ConvReadout",
    "SensorAttentionPoolReadout",
    "SigLIPProbeReadout",
]
