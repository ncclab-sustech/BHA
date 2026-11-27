"""BrainViT with independent native-space visual experts and EEG-only routing."""

from __future__ import annotations

from bha.checkpoint_io import load_checkpoint
from collections import OrderedDict
from typing import Iterable

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from bha.data import tvsd as _tvsd_mode
from bha.models.encoders.brain_vit import (
    BrainViT,
    DEFAULT_BRAINVIT_READOUT,
    DEFAULT_BRAINVIT_TEMPORAL_POSITION_ENCODING,
)


DEFAULT_EXPERT_DIMS = OrderedDict(
    openclip=1024,
    dinov2l=1024,
    mae=1024,
    dfn=768,
)
SHARED_FUSION_EXPERT_NAME = "shared_fusion"
VAE_EXPERT_NAME = "vae_z"
OPENCLIP_RECONSTRUCTION_HEAD_NAME = "openclip_reconstruction"
# Default low-level target: SDXL VAE posterior mean extracted from 128px
# images, i.e. [4,16,16] flattened to 1024 dimensions.  Generation upsamples
# this grid to [4,64,64] before the native 512px SDXL denoising/decode path.
DEFAULT_VAE_DIM = 4 * 16 * 16


def subject_id_base_from_config(config: dict) -> int:
    """Resolve checkpoint subject-token indexing without breaking legacy runs.

    New canonical checkpoints write ``subject_id_base=0`` explicitly.  Older
    within-subject EEG checkpoints predate that field and used one-based
    filename suffixes, so they retain the historical fallback.
    """

    if "subject_id_base" in config:
        base = int(config["subject_id_base"])
        if base not in (0, 1):
            raise ValueError(f"subject_id_base must be 0 or 1, got {base}")
        return base
    convention = str(config.get("subject_id_convention", "")).lower()
    if "one-based" in convention:
        return 1
    if (
        config.get("evaluation_protocol") == "within_subject"
        and str(config.get("modality", "eeg")).lower() == "eeg"
    ):
        return 1
    return 0


def within_subject_one_based_ids_from_config(config: dict) -> bool:
    return subject_id_base_from_config(config) == 1


class FactorizedExpertHead(nn.Module):
    """Rank-limited mapping from the shared brain latent to one native space."""

    def __init__(self, input_dim: int, output_dim: int, rank: int = 256):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.down = nn.Linear(input_dim, rank, bias=False)
        self.up = nn.Linear(rank, output_dim, bias=False)
        self.output_bias = nn.Parameter(torch.zeros(output_dim))

    def forward(self, x: Tensor) -> Tensor:
        return self.up(F.gelu(self.down(self.input_norm(x)))) + self.output_bias


class ResidualConcatExpertHead(nn.Module):
    """Preserve shared ``h`` while adding a low-rank expert-specific feature.

    ``e_k = GELU(M_k(LN(h)))`` and ``z_k = P_k([LN(h); e_k])``.  The direct
    1024-dimensional path means ``rank`` constrains only the expert residual,
    rather than bottlenecking all information passed to the visual space.
    """

    def __init__(self, input_dim: int, output_dim: int, rank: int = 256):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.expert = nn.Linear(input_dim, rank, bias=False)
        self.output = nn.Linear(input_dim + rank, output_dim)

    def forward(self, x: Tensor) -> Tensor:
        shared = self.input_norm(x)
        expert = F.gelu(self.expert(shared))
        return self.output(torch.cat((shared, expert), dim=-1))


class ResidualMLPBlock(nn.Module):
    """Pre-norm low-rank residual block with a zero-initialized output path."""

    def __init__(self, width: int, rank: int, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        self.dropout = nn.Dropout(float(dropout))
        self.gate = nn.Parameter(torch.tensor(0.0))
        nn.init.normal_(self.up.weight, std=1e-3)

    def forward(self, x: Tensor) -> Tensor:
        residual = self.dropout(self.up(F.gelu(self.down(self.norm(x)))))
        return x + self.gate * residual


class SharedFusionExpertHead(nn.Module):
    """Near-identity brain expert for the jointly learned fused visual space."""

    def __init__(self, width: int = 1024, rank: int = 256, gate_init: float = 0.01):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))
        self.output_norm = nn.LayerNorm(width)
        nn.init.normal_(self.up.weight, std=1e-3)

    def forward(self, x: Tensor) -> Tensor:
        residual = self.up(F.gelu(self.down(self.norm(x))))
        return self.output_norm(x + self.gate * residual)


class RetrievalPrivateAdapter(nn.Module):
    """Task-private residual stream placed after the native BrainViT readout.

    The adapter consumes a detached native embedding, so fused-vision retrieval
    gradients can train this stream and all downstream experts without changing
    the BrainViT representation used by native OpenCLIP/VAE reconstruction.
    """

    def __init__(
        self,
        width: int = 1024,
        rank: int = 512,
        depth: int = 2,
        gate_init: float = 0.01,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("RetrievalPrivateAdapter requires depth >= 1")
        self.blocks = nn.ModuleList(
            ResidualMLPBlock(width, int(rank), dropout=0.1)
            for _ in range(int(depth))
        )
        for block in self.blocks:
            block.gate.data.fill_(float(gate_init))

    def forward(self, x: Tensor) -> Tensor:
        for block in self.blocks:
            x = block(x)
        return x


class GroupedProjectionResidual(nn.Module):
    """Low-rank EEG-to-target-space delta for one group-local expert."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        rank: int,
        gate_init: float,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.down = nn.Linear(input_dim, int(rank), bias=False)
        self.up = nn.Linear(int(rank), output_dim, bias=False)
        self.dropout = nn.Dropout(float(dropout))
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))
        nn.init.normal_(self.up.weight, std=1e-3)

    def forward(self, brain: Tensor) -> Tensor:
        delta = self.up(F.gelu(self.down(self.input_norm(brain))))
        return self.gate * self.dropout(delta)


class GroupedSoftResidualExpertBank(nn.Module):
    """Soft K-expert residual mixtures inside each native visual space.

    The existing projection head remains the semantic-space anchor. A common
    EEG-only router stem produces independent normalized K-way mixtures for
    OpenCLIP, DINO, MAE, and DFN. Because every within-group mixture sums to
    one, increasing K cannot silently increase that group's score magnitude.
    """

    def __init__(
        self,
        expert_dims: OrderedDict[str, int],
        *,
        input_dim: int = 1024,
        num_experts: int = 4,
        expert_rank: int = 64,
        router_hidden_dim: int = 256,
        router_epsilon: float = 0.02,
        residual_gate_init: float = 0.0,
        residual_dropout: float = 0.1,
        head_input: bool = False,
        direct_output: bool = False,
        shared_expert: bool = False,
    ) -> None:
        super().__init__()
        if int(num_experts) < 2:
            raise ValueError("Grouped soft routing requires at least two experts")
        if not 0.0 <= float(router_epsilon) < 1.0:
            raise ValueError("Grouped router epsilon must lie in [0,1)")
        if int(expert_rank) < 1 or int(router_hidden_dim) < 1:
            raise ValueError("Grouped expert rank/router hidden dim must be positive")
        if not 0.0 <= float(residual_dropout) < 1.0:
            raise ValueError("Grouped residual dropout must lie in [0,1)")
        self.head_input = bool(head_input)
        self.direct_output = bool(direct_output)
        self.expert_dims = OrderedDict(expert_dims)
        self.group_names = tuple(self.expert_dims)
        self.num_experts = int(num_experts)
        self.router_epsilon = float(router_epsilon)
        self.temperature = 1.0
        self.force_uniform = False
        self.router_stem = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, int(router_hidden_dim)),
            nn.GELU(),
        )
        self.group_routers = nn.ModuleDict(
            {
                name: nn.Linear(int(router_hidden_dim), self.num_experts)
                for name in self.group_names
            }
        )
        for router in self.group_routers.values():
            nn.init.zeros_(router.weight)
            nn.init.zeros_(router.bias)
        self.residuals = nn.ModuleDict(
            {
                name: nn.ModuleList(
                    GroupedProjectionResidual(
                        output_dim if self.head_input else input_dim,
                        output_dim,
                        int(expert_rank),
                        float(residual_gate_init),
                        float(residual_dropout),
                    )
                    for _ in range(self.num_experts)
                )
                for name, output_dim in self.expert_dims.items()
            }
        )

        # Each semantic group has its own always-on expert; no weights shared
        # across teachers of different dimensions. It is outside the softmax.
        self.shared_experts = nn.ModuleDict({
            name: GroupedProjectionResidual(
                output_dim if self.head_input else input_dim, output_dim,
                int(expert_rank), float(residual_gate_init), float(residual_dropout))
            for name, output_dim in self.expert_dims.items()
        } if shared_expert else {})

    def set_runtime(self, *, temperature: float, force_uniform: bool = False) -> None:
        if float(temperature) <= 0.0:
            raise ValueError("Grouped router temperature must be positive")
        self.temperature = float(temperature)
        self.force_uniform = bool(force_uniform)

    def route(self, brain: Tensor) -> dict[str, Tensor]:
        router_feature = self.router_stem(brain)
        logits = torch.stack(
            [self.group_routers[name](router_feature) for name in self.group_names],
            dim=1,
        )
        if self.force_uniform:
            dense = torch.full_like(logits, 1.0 / self.num_experts)
        else:
            dense = (logits / self.temperature).softmax(dim=-1)
        weights = (
            (1.0 - self.router_epsilon) * dense
            + self.router_epsilon / self.num_experts
        )
        return {
            "logits": logits,
            "dense": dense,
            "weights": weights,
            "hard": torch.ones_like(weights),
        }

    def forward(
        self,
        brain: Tensor,
        anchors: dict[str, Tensor],
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        missing = [name for name in self.group_names if name not in anchors]
        if missing:
            raise KeyError(f"Missing grouped expert anchors: {missing}")
        routing = self.route(brain)
        outputs: dict[str, Tensor] = {}
        for group_index, name in enumerate(self.group_names):
            deltas = torch.stack(
                [expert(anchors[name] if self.head_input else brain) for expert in self.residuals[name]], dim=1
            )
            weights = routing["weights"][:, group_index, :].unsqueeze(-1)
            mixed = torch.sum(weights * deltas, dim=1)
            if name in self.shared_experts:
                mixed = mixed + self.shared_experts[name](anchors[name] if self.head_input else brain)
            outputs[name] = mixed if self.direct_output else anchors[name] + mixed
        return outputs, routing


class DeepResidualReconstructionHead(nn.Module):
    """Independent native-feature decoder with multiple stable residual blocks."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        rank: int = 256,
        depth: int = 3,
    ):
        super().__init__()
        if depth < 1:
            raise ValueError("Deep reconstruction head requires depth >= 1")
        self.input_norm = nn.LayerNorm(input_dim)
        self.input_projection = nn.Linear(input_dim, output_dim)
        self.blocks = nn.ModuleList(
            ResidualMLPBlock(output_dim, rank) for _ in range(depth)
        )

    def forward(self, x: Tensor) -> Tensor:
        output = self.input_projection(self.input_norm(x))
        for block in self.blocks:
            output = block(output)
        return output


class NativeGeometryReconstructionHead(nn.Module):
    """Decode native OpenCLIP geometry from both ``h`` and K brain latents.

    ``h`` retains the deployable BrainViT retrieval embedding, while the
    pre-projection resampler latents provide a second path around the visual
    fusion-oriented 1024-d readout.  The zero-initialized token gate makes the
    module start as a stable native linear decoder before learning to consume
    the richer K x T representation.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        num_queries: int = 16,
        latent_dim: int = 250,
        token_rank: int = 512,
        block_rank: int = 512,
        depth: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("NativeGeometryHead requires depth >= 1")
        self.num_queries = int(num_queries)
        self.latent_dim = int(latent_dim)
        self.input_norm = nn.LayerNorm(input_dim)
        self.native_base = nn.Linear(input_dim, output_dim)
        self.token_norm = nn.LayerNorm(self.latent_dim)
        self.token_down = nn.Linear(
            self.num_queries * self.latent_dim, int(token_rank), bias=False
        )
        self.token_up = nn.Linear(int(token_rank), output_dim, bias=False)
        self.token_dropout = nn.Dropout(float(dropout))
        self.token_gate = nn.Parameter(torch.tensor(0.0))
        nn.init.normal_(self.token_up.weight, std=1e-3)
        self.blocks = nn.ModuleList(
            ResidualMLPBlock(
                output_dim, int(block_rank), dropout=float(dropout)
            )
            for _ in range(int(depth))
        )

    def forward(self, brain: Tensor, latents: Tensor) -> Tensor:
        expected = (self.num_queries, self.latent_dim)
        if latents.ndim != 3 or tuple(latents.shape[1:]) != expected:
            raise ValueError(
                "NativeGeometryHead expected resampler latents [B, "
                f"{expected[0]}, {expected[1]}], got {tuple(latents.shape)}"
            )
        base = self.native_base(self.input_norm(brain))
        token_input = self.token_norm(latents).flatten(1)
        token_residual = self.token_dropout(
            self.token_up(F.gelu(self.token_down(token_input)))
        )
        output = base + self.token_gate * token_residual
        for block in self.blocks:
            output = block(output)
        return output


class ResidualVisualAdapter(nn.Module):
    """Near-identity adapter for an auxiliary frozen visual feature space."""

    def __init__(self, feature_dim: int, rank: int = 512, gamma_init: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(feature_dim)
        self.down = nn.Linear(feature_dim, rank, bias=False)
        self.up = nn.Linear(rank, feature_dim, bias=False)
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))
        nn.init.normal_(self.up.weight, std=1e-3)

    def forward(self, feature: Tensor) -> Tensor:
        residual = self.up(F.gelu(self.down(self.norm(feature))))
        return feature + self.gamma * residual


class OpenCLIPFeatureDiscriminator(nn.Module):
    """Distinguish native from brain-predicted OpenCLIP global features."""

    def __init__(self, feature_dim: int = 1024, hidden_dim: int = 512):
        super().__init__()
        inner_dim = max(64, hidden_dim // 4)
        self.network = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, inner_dim),
            nn.GELU(),
            nn.Linear(inner_dim, 1),
        )

    def forward(self, feature: Tensor) -> Tensor:
        return self.network(feature).squeeze(-1)


class EEGRouter(nn.Module):
    """Router whose decisions use brain/task state, never gallery features."""

    def __init__(self, input_dim: int, num_experts: int, num_tasks: int = 2):
        super().__init__()
        self.task_embedding = nn.Embedding(num_tasks, input_dim)
        self.norm = nn.LayerNorm(input_dim)
        self.projection = nn.Linear(input_dim, num_experts)
        nn.init.zeros_(self.task_embedding.weight)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, brain: Tensor, task_id: int = 0) -> Tensor:
        task_ids = torch.full(
            (brain.shape[0],), int(task_id), dtype=torch.long, device=brain.device
        )
        return self.projection(self.norm(brain + self.task_embedding(task_ids)))


class MultiHeadExpertResidual(nn.Module):
    """Low-rank expert delta applied to one latent head."""

    def __init__(self, width: int, rank: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        self.gate = nn.Parameter(torch.tensor(0.01))
        nn.init.normal_(self.up.weight, std=1e-3)

    def forward(self, head: Tensor) -> Tensor:
        return self.gate * self.up(F.gelu(self.down(self.norm(head))))


class MultiHeadResidualLatentMoE(nn.Module):
    """Route independent latent heads while retaining every expert base path.

    A dense learned projection lets every head inspect all 1024 input features.
    Routing gates only the expert-specific residual, never the base head.  Thus
    an expert remains trainable through its independent alignment objective
    even when its current routing probability is small.
    """

    def __init__(
        self,
        expert_dims: OrderedDict[str, int],
        *,
        input_dim: int = 1024,
        num_heads: int = 4,
        head_dim: int = 256,
        expert_rank: int = 64,
        output_rank: int = 128,
    ) -> None:
        super().__init__()
        if num_heads <= 0 or head_dim <= 0:
            raise ValueError("Multi-head count and width must be positive")
        if num_heads * head_dim != input_dim:
            raise ValueError(
                f"num_heads*head_dim must equal {input_dim}, got "
                f"{num_heads}*{head_dim}"
            )
        if len(expert_dims) < 2:
            raise ValueError("Multi-head routing requires at least two experts")
        self.expert_dims = OrderedDict(expert_dims)
        self.expert_names = tuple(self.expert_dims)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.num_experts = len(self.expert_names)
        self.input_norm = nn.LayerNorm(input_dim)
        self.input_projection = nn.Linear(input_dim, input_dim)
        self.routers = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(self.head_dim),
                nn.Linear(self.head_dim, self.num_experts),
            )
            for _ in range(self.num_heads)
        )
        for router in self.routers:
            nn.init.zeros_(router[-1].weight)
            nn.init.zeros_(router[-1].bias)
        self.residuals = nn.ModuleDict(
            {
                name: nn.ModuleList(
                    MultiHeadExpertResidual(self.head_dim, int(expert_rank))
                    for _ in range(self.num_heads)
                )
                for name in self.expert_names
            }
        )
        self.output_projections = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.LayerNorm(input_dim),
                    nn.Linear(input_dim, int(output_dim)),
                )
                for name, output_dim in self.expert_dims.items()
            }
        )
        self.output_refiners = nn.ModuleDict(
            {
                name: ResidualMLPBlock(
                    int(output_dim), min(int(output_rank), int(output_dim)), 0.1
                )
                for name, output_dim in self.expert_dims.items()
            }
        )
        for block in self.output_refiners.values():
            block.gate.data.fill_(0.01)
        self.temperature = 1.0
        self.expert_dropout = 0.0
        self.force_uniform = False
        self.force_dense = False

    def set_runtime(
        self,
        *,
        temperature: float,
        expert_dropout: float,
        force_uniform: bool,
        force_dense: bool = False,
    ) -> None:
        if temperature <= 0:
            raise ValueError("Router temperature must be positive")
        if not 0.0 <= expert_dropout < 1.0:
            raise ValueError("Expert dropout must lie in [0,1)")
        self.temperature = float(temperature)
        self.expert_dropout = float(expert_dropout)
        self.force_uniform = bool(force_uniform)
        self.force_dense = bool(force_dense)

    def _head_tokens(self, brain: Tensor) -> Tensor:
        projected = self.input_projection(self.input_norm(brain))
        return projected.view(brain.shape[0], self.num_heads, self.head_dim)

    def route(
        self,
        head_tokens: Tensor,
        variant: str,
        *,
        training: bool | None = None,
    ) -> dict[str, Tensor]:
        logits = torch.stack(
            [
                router(head_tokens[:, head_index])
                for head_index, router in enumerate(self.routers)
            ],
            dim=1,
        )
        variant = variant.lower().replace("-", "")
        if variant in {"static", "staticsoftmax"}:
            logits = torch.stack(
                [
                    router[-1].bias.unsqueeze(0).expand(head_tokens.shape[0], -1)
                    for router in self.routers
                ],
                dim=1,
            )
        use_training = self.training if training is None else bool(training)
        if self.force_uniform or variant in {"equal", "equalall"}:
            dense = torch.full_like(logits, 1.0 / self.num_experts)
        else:
            routed_logits = logits / self.temperature
            if use_training and self.expert_dropout > 0.0:
                # On a small fraction of sample/head pairs, hide the currently
                # strongest expert so alternative routes receive real signal.
                drop = (
                    torch.rand(
                        routed_logits.shape[:2],
                        device=routed_logits.device,
                    )
                    < self.expert_dropout
                )
                top = routed_logits.argmax(dim=-1, keepdim=True)
                top_mask = torch.zeros_like(routed_logits, dtype=torch.bool)
                top_mask.scatter_(2, top, True)
                routed_logits = routed_logits.masked_fill(
                    top_mask & drop.unsqueeze(-1),
                    torch.finfo(routed_logits.dtype).min,
                )
            dense = routed_logits.softmax(dim=-1)
        if self.force_uniform or self.force_dense or variant in {
            "equal",
            "equalall",
            "dense",
            "densesoftmax",
            "static",
            "staticsoftmax",
        }:
            effective = dense
            hard = torch.ones_like(dense)
        else:
            if not variant.startswith("top"):
                raise ValueError(f"Unknown multi-head router variant: {variant}")
            top_k = int(variant[3:])
            if not 1 <= top_k <= self.num_experts:
                raise ValueError(
                    f"top_k={top_k} invalid for {self.num_experts} experts"
                )
            indices = dense.topk(top_k, dim=-1).indices
            hard = torch.zeros_like(dense).scatter_(2, indices, 1.0)
            sparse = dense * hard
            sparse = sparse / sparse.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            effective = (
                sparse.detach() + dense - dense.detach()
                if use_training
                else sparse
            )
        return {
            "logits": logits,
            "dense_per_head": dense,
            "hard_per_head": hard,
            "weights_per_head": effective,
            "dense": dense.mean(dim=1),
            "hard": hard.mean(dim=1),
            "weights": effective.mean(dim=1),
        }

    def forward(
        self,
        brain: Tensor,
        variant: str,
        *,
        training: bool | None = None,
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        head_tokens = self._head_tokens(brain)
        routing = self.route(head_tokens, variant, training=training)
        weights = routing["weights_per_head"]
        outputs: dict[str, Tensor] = {}
        for expert_index, name in enumerate(self.expert_names):
            routed_heads = []
            for head_index in range(self.num_heads):
                base = head_tokens[:, head_index]
                delta = self.residuals[name][head_index](base)
                gate = weights[:, head_index, expert_index].unsqueeze(-1)
                routed_heads.append(base + gate * delta)
            combined = torch.cat(routed_heads, dim=-1)
            output = self.output_projections[name](combined)
            outputs[name] = self.output_refiners[name](output)
        return outputs, routing


class MultiHeadSharedSpaceLatentMoE(nn.Module):
    """K-head, N-expert residual MoE with one shared fusion-space output.

    Experts are anonymous capacity slots rather than visual-space-specific
    decoders.  Each head mixes N local residuals, the K mixed heads are
    concatenated, and a near-identity residual readout produces one 1024-D
    embedding aligned only to the jointly learned fused visual target.
    """

    def __init__(
        self,
        *,
        input_dim: int = 1024,
        num_heads: int = 4,
        head_dim: int = 256,
        num_experts: int = 5,
        expert_rank: int = 64,
        output_rank: int = 128,
    ) -> None:
        super().__init__()
        if num_heads <= 0 or head_dim <= 0 or num_experts < 2:
            raise ValueError("K,D must be positive and N must be at least two")
        if num_heads * head_dim != input_dim:
            raise ValueError(
                f"num_heads*head_dim must equal {input_dim}, got "
                f"{num_heads}*{head_dim}"
            )
        self.expert_names = tuple(
            f"latent_{index + 1}" for index in range(int(num_experts))
        )
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.num_experts = int(num_experts)
        self.input_norm = nn.LayerNorm(input_dim)
        self.input_projection = nn.Linear(input_dim, input_dim)
        with torch.no_grad():
            self.input_projection.weight.copy_(torch.eye(input_dim))
            self.input_projection.bias.zero_()
        self.routers = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(self.head_dim),
                nn.Linear(self.head_dim, self.num_experts),
            )
            for _ in range(self.num_heads)
        )
        for router in self.routers:
            nn.init.zeros_(router[-1].weight)
            nn.init.zeros_(router[-1].bias)
        self.residuals = nn.ModuleList(
            nn.ModuleList(
                MultiHeadExpertResidual(self.head_dim, int(expert_rank))
                for _ in range(self.num_experts)
            )
            for _ in range(self.num_heads)
        )
        self.output_norm = nn.LayerNorm(input_dim)
        self.output_refiners = nn.ModuleList(
            ResidualMLPBlock(input_dim, int(output_rank), 0.1)
            for _ in range(2)
        )
        for block in self.output_refiners:
            block.gate.data.fill_(0.01)
        self.temperature = 1.0
        self.expert_dropout = 0.0
        self.force_uniform = False
        self.force_dense = False

    def set_runtime(
        self,
        *,
        temperature: float,
        expert_dropout: float,
        force_uniform: bool,
        force_dense: bool = False,
    ) -> None:
        if temperature <= 0:
            raise ValueError("Router temperature must be positive")
        if not 0.0 <= expert_dropout < 1.0:
            raise ValueError("Expert dropout must lie in [0,1)")
        self.temperature = float(temperature)
        self.expert_dropout = float(expert_dropout)
        self.force_uniform = bool(force_uniform)
        self.force_dense = bool(force_dense)

    def _head_tokens(self, brain: Tensor) -> Tensor:
        projected = self.input_projection(self.input_norm(brain))
        return projected.view(brain.shape[0], self.num_heads, self.head_dim)

    def route(
        self,
        head_tokens: Tensor,
        variant: str,
        *,
        training: bool | None = None,
    ) -> dict[str, Tensor]:
        logits = torch.stack(
            [
                router(head_tokens[:, head_index])
                for head_index, router in enumerate(self.routers)
            ],
            dim=1,
        )
        variant = variant.lower().replace("-", "")
        if variant in {"static", "staticsoftmax"}:
            logits = torch.stack(
                [
                    router[-1].bias.unsqueeze(0).expand(head_tokens.shape[0], -1)
                    for router in self.routers
                ],
                dim=1,
            )
        use_training = self.training if training is None else bool(training)
        if self.force_uniform or variant in {"equal", "equalall"}:
            dense = torch.full_like(logits, 1.0 / self.num_experts)
        else:
            routed_logits = logits / self.temperature
            if use_training and self.expert_dropout > 0.0:
                drop = (
                    torch.rand(routed_logits.shape[:2], device=routed_logits.device)
                    < self.expert_dropout
                )
                top = routed_logits.argmax(dim=-1, keepdim=True)
                top_mask = torch.zeros_like(routed_logits, dtype=torch.bool)
                top_mask.scatter_(2, top, True)
                routed_logits = routed_logits.masked_fill(
                    top_mask & drop.unsqueeze(-1),
                    torch.finfo(routed_logits.dtype).min,
                )
            dense = routed_logits.softmax(dim=-1)
        if self.force_uniform or self.force_dense or variant in {
            "equal",
            "equalall",
            "dense",
            "densesoftmax",
            "static",
            "staticsoftmax",
        }:
            effective = dense
            hard = torch.ones_like(dense)
        else:
            if not variant.startswith("top"):
                raise ValueError(f"Unknown shared-space router variant: {variant}")
            top_k = int(variant[3:])
            if not 1 <= top_k <= self.num_experts:
                raise ValueError(
                    f"top_k={top_k} invalid for {self.num_experts} experts"
                )
            indices = dense.topk(top_k, dim=-1).indices
            hard = torch.zeros_like(dense).scatter_(2, indices, 1.0)
            sparse = dense * hard
            sparse = sparse / sparse.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            effective = (
                sparse.detach() + dense - dense.detach()
                if use_training
                else sparse
            )
        return {
            "logits": logits,
            "dense_per_head": dense,
            "hard_per_head": hard,
            "weights_per_head": effective,
            "dense": dense.mean(dim=1),
            "hard": hard.mean(dim=1),
            "weights": effective.mean(dim=1),
        }

    def forward(
        self,
        brain: Tensor,
        variant: str,
        *,
        training: bool | None = None,
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        head_tokens = self._head_tokens(brain)
        routing = self.route(head_tokens, variant, training=training)
        weights = routing["weights_per_head"]
        mixed_heads: list[Tensor] = []
        for head_index in range(self.num_heads):
            base = head_tokens[:, head_index]
            mixed_delta = torch.zeros_like(base)
            for expert_index in range(self.num_experts):
                delta = self.residuals[head_index][expert_index](base)
                mixed_delta = mixed_delta + (
                    weights[:, head_index, expert_index].unsqueeze(-1) * delta
                )
            mixed_heads.append(base + mixed_delta)
        output = self.output_norm(torch.cat(mixed_heads, dim=-1))
        for block in self.output_refiners:
            output = block(output)
        return {SHARED_FUSION_EXPERT_NAME: output}, routing


class BrainViTLatentMoE(nn.Module):
    """Shared BrainViT, independent expert heads, and an optional sparse router."""

    def __init__(
        self,
        expert_dims: dict[str, int] | None = None,
        head_rank: int = 256,
        head_architecture: str = "factorized",
        vae_head_rank: int = 256,
        vae_head_architecture: str = "factorized",
        vae_head_depth: int = 3,
        num_channels: int = 63,
        sequence_length: int = 250,
        num_subjects: int = 10,
        num_queries: int = 16,
        transformer_layers: int = 1,
        electrode_position_encoding: str = "learned_id_plus_montage_rope_2d",
        brainvit_readout: str = DEFAULT_BRAINVIT_READOUT,
        temporal_position_encoding: str = (
            DEFAULT_BRAINVIT_TEMPORAL_POSITION_ENCODING
        ),
        train_visual_probability: float | None = None,
        use_visual_adapters: bool = False,
        visual_adapter_rank: int = 512,
        visual_adapter_gamma_init: float = 0.1,
        adapt_openclip: bool = False,
        openclip_reconstruction_head: bool = False,
        reconstruction_head_rank: int = 256,
        reconstruction_head_architecture: str = "residual_concat",
        reconstruction_head_depth: int = 3,
        openclip_feature_discriminator: bool = False,
        discriminator_hidden_dim: int = 512,
        shared_fusion_expert: bool = False,
        shared_expert_rank: int = 256,
        shared_expert_gate_init: float = 0.01,
        shared_router_init_weight: float = 0.5,
        shared_fusion_arch: str = "sum",
        shared_fusion_hidden_dim: int = 1024,
        shared_fusion_proj_depth: int = 1,
        shared_fusion_refine_depth: int = 1,
        retrieval_private_adapter: bool = False,
        retrieval_private_rank: int = 512,
        retrieval_private_depth: int = 2,
        retrieval_private_gate_init: float = 0.01,
        detach_native_for_retrieval: bool = False,
        always_on_shared_expert: bool = False,
        specific_residual_gate_init: float = 0.5,
        additive_gate_init: float = 0.5,
        grouped_soft_experts: bool = False,
        grouped_num_experts: int = 4,
        grouped_expert_rank: int = 64,
        grouped_router_hidden_dim: int = 256,
        grouped_router_epsilon: float = 0.02,
        grouped_residual_gate_init: float = 0.0,
        grouped_residual_dropout: float = 0.1,
        grouped_h_input: bool = False,
        grouped_head_input: bool = False,
        grouped_direct_output: bool = False,
        grouped_shared_expert: bool = False,
        within_subject_one_based_ids: bool = False,
        router_architecture: str = "single",
        multihead_num_heads: int = 4,
        multihead_head_dim: int = 256,
        multihead_num_experts: int = 5,
        multihead_expert_rank: int = 64,
        multihead_output_rank: int = 128,
    ) -> None:
        super().__init__()
        self.expert_dims = OrderedDict(expert_dims or DEFAULT_EXPERT_DIMS)
        self.expert_names = tuple(self.expert_dims)
        self.retrieval_expert_names = tuple(
            name for name in self.expert_names if name != VAE_EXPERT_NAME
        )
        if not self.retrieval_expert_names:
            raise ValueError("At least one semantic retrieval expert is required")
        self.head_architecture = str(head_architecture).strip().lower()
        self.vae_head_architecture = str(vae_head_architecture).strip().lower()
        head_types = {
            "factorized": FactorizedExpertHead,
            "residual_concat": ResidualConcatExpertHead,
            "deep_residual": DeepResidualReconstructionHead,
        }
        if self.head_architecture not in head_types:
            raise ValueError(
                f"Unknown head_architecture={head_architecture!r}; "
                f"choose from {sorted(head_types)}"
            )
        if self.vae_head_architecture not in head_types:
            raise ValueError(
                f"Unknown vae_head_architecture={vae_head_architecture!r}; "
                f"choose from {sorted(head_types)}"
            )
        reconstruction_head_types = {
            **head_types,
            "native_geometry": NativeGeometryReconstructionHead,
        }
        self.reconstruction_head_architecture = str(
            reconstruction_head_architecture
        ).strip().lower()
        if self.reconstruction_head_architecture not in reconstruction_head_types:
            raise ValueError(
                "Unknown reconstruction_head_architecture="
                f"{reconstruction_head_architecture!r}; choose from "
                f"{sorted(reconstruction_head_types)}"
            )
        self.brain = BrainViT(
            num_channels=num_channels,
            sequence_length=sequence_length,
            num_subjects=num_subjects,
            num_latents=1024,
            num_queries=num_queries,
            transformer_layers=transformer_layers,
            electrode_position_encoding=electrode_position_encoding,
            readout_type=brainvit_readout,
            temporal_position_encoding=temporal_position_encoding,
            train_visual_probability=train_visual_probability,
        )
        self.brainvit_readout = str(brainvit_readout)
        self.temporal_position_encoding = str(temporal_position_encoding)
        self.detach_native_for_retrieval = bool(detach_native_for_retrieval)
        self.within_subject_one_based_ids = bool(within_subject_one_based_ids)
        self.retrieval_private_adapter = (
            RetrievalPrivateAdapter(
                width=1024,
                rank=int(retrieval_private_rank),
                depth=int(retrieval_private_depth),
                gate_init=float(retrieval_private_gate_init),
            )
            if retrieval_private_adapter
            else None
        )
        router_architecture = str(router_architecture).lower().replace("-", "_")
        if router_architecture not in {
            "single",
            "multihead_residual",
            "multihead_shared",
        }:
            raise ValueError(
                "router_architecture must be single, multihead_residual, or "
                "multihead_shared, "
                f"got {router_architecture!r}"
            )
        self.router_architecture = router_architecture
        self.sharedspace_multihead_enabled = router_architecture == "multihead_shared"
        self.multihead_residual_enabled = router_architecture in {
            "multihead_residual",
            "multihead_shared",
        }
        heads: dict[str, nn.Module] = {}
        for name, output_dim in self.expert_dims.items():
            if self.multihead_residual_enabled and name != VAE_EXPERT_NAME:
                continue
            architecture = (
                self.vae_head_architecture
                if name == VAE_EXPERT_NAME
                else self.head_architecture
            )
            rank = vae_head_rank if name == VAE_EXPERT_NAME else head_rank
            kwargs = {"rank": rank}
            if architecture == "deep_residual":
                kwargs["depth"] = (
                    vae_head_depth
                    if name == VAE_EXPERT_NAME
                    else reconstruction_head_depth
                )
            heads[name] = head_types[architecture](1024, output_dim, **kwargs)
        self.heads = nn.ModuleDict(heads)
        self.shared_fusion_expert_enabled = bool(shared_fusion_expert)
        self.shared_head = (
            SharedFusionExpertHead(
                width=1024,
                rank=int(shared_expert_rank),
                gate_init=float(shared_expert_gate_init),
            )
            if self.shared_fusion_expert_enabled
            and not self.multihead_residual_enabled
            else None
        )
        if self.sharedspace_multihead_enabled and not self.shared_fusion_expert_enabled:
            raise ValueError("multihead_shared requires shared_fusion_expert")
        if self.shared_fusion_expert_enabled:
            # Jointly learned fifth expert: this replaces the external,
            # pretrained/post-hoc S_anchor path with one train-time objective.
            from bha.models.encoders.atms import build_fusion_projector

            self.shared_visual_projector = build_fusion_projector(
                fusion_type="dinov2l,mae,dfn",
                fusion_arch=str(shared_fusion_arch),
                out_dim=1024,
                hidden_dim=int(shared_fusion_hidden_dim),
                cls_dim=DEFAULT_EXPERT_DIMS["openclip"],
                extra_source_dims={
                    "dinov2l": DEFAULT_EXPERT_DIMS["dinov2l"],
                    "mae": DEFAULT_EXPERT_DIMS["mae"],
                    "dfn": DEFAULT_EXPERT_DIMS["dfn"],
                },
                proj_depth=int(shared_fusion_proj_depth),
                refine_depth=int(shared_fusion_refine_depth),
            )
        else:
            self.shared_visual_projector = None
        self.score_expert_names = (
            (SHARED_FUSION_EXPERT_NAME,)
            if self.sharedspace_multihead_enabled
            else (
                (SHARED_FUSION_EXPERT_NAME,) + self.retrieval_expert_names
                if self.shared_fusion_expert_enabled
                else self.retrieval_expert_names
            )
        )
        self.always_on_shared_expert = bool(always_on_shared_expert)
        if self.always_on_shared_expert and not self.shared_fusion_expert_enabled:
            raise ValueError(
                "always_on_shared_expert requires shared_fusion_expert"
            )
        self.router_expert_names = (
            tuple(f"latent_{index + 1}" for index in range(int(multihead_num_experts)))
            if self.sharedspace_multihead_enabled
            else (
                self.retrieval_expert_names
                if self.always_on_shared_expert
                else self.score_expert_names
            )
        )
        if self.multihead_residual_enabled and self.always_on_shared_expert:
            raise ValueError(
                "multihead_residual routes Shared Fusion as the fifth expert; "
                "it is incompatible with always_on_shared_expert"
            )
        multihead_dims = OrderedDict(
            (name, self.expert_dims[name]) for name in self.retrieval_expert_names
        )
        if self.shared_fusion_expert_enabled:
            multihead_dims = OrderedDict(
                [(SHARED_FUSION_EXPERT_NAME, 1024), *multihead_dims.items()]
            )
        if self.sharedspace_multihead_enabled:
            self.multihead_expert_bank = MultiHeadSharedSpaceLatentMoE(
                input_dim=1024,
                num_heads=int(multihead_num_heads),
                head_dim=int(multihead_head_dim),
                num_experts=int(multihead_num_experts),
                expert_rank=int(multihead_expert_rank),
                output_rank=int(multihead_output_rank),
            )
        elif self.multihead_residual_enabled:
            self.multihead_expert_bank = MultiHeadResidualLatentMoE(
                multihead_dims,
                input_dim=1024,
                num_heads=int(multihead_num_heads),
                head_dim=int(multihead_head_dim),
                expert_rank=int(multihead_expert_rank),
                output_rank=int(multihead_output_rank),
            )
        else:
            self.multihead_expert_bank = None
        self.grouped_soft_experts_enabled = bool(grouped_soft_experts)
        if self.grouped_soft_experts_enabled and self.multihead_residual_enabled:
            raise ValueError(
                "Grouped soft experts require semantic anchor heads and are "
                "incompatible with multi-head residual routing"
            )
        grouped_dims = OrderedDict(
            (name, self.expert_dims[name]) for name in self.retrieval_expert_names
        )
        self.grouped_h_input = bool(grouped_h_input)
        if self.grouped_h_input:
            assert grouped_soft_experts and grouped_shared_expert
            assert not grouped_head_input and not grouped_direct_output
        self.grouped_head_input = bool(grouped_head_input)
        self.grouped_direct_output = bool(grouped_direct_output)
        # Keep all original Stage1 initializations identical to the no-MoE recipe.
        joint_rng = torch.get_rng_state() if (grouped_head_input or grouped_h_input) else None
        self.grouped_expert_bank = (
            GroupedSoftResidualExpertBank(
                grouped_dims,
                input_dim=1024,
                num_experts=int(grouped_num_experts),
                expert_rank=int(grouped_expert_rank),
                router_hidden_dim=int(grouped_router_hidden_dim),
                router_epsilon=float(grouped_router_epsilon),
                residual_gate_init=float(grouped_residual_gate_init),
                residual_dropout=float(grouped_residual_dropout),
                head_input=grouped_head_input,
                direct_output=grouped_direct_output,
                shared_expert=grouped_shared_expert,
            )
            if self.grouped_soft_experts_enabled
            else None
        )
        if joint_rng is not None:
            torch.set_rng_state(joint_rng)
        if self.grouped_h_input:
            # Remove independently parameterized native heads. Preserve the RNG
            # stream for all unchanged modules; only DFN needs a base projection.
            with torch.random.fork_rng(devices=[]):
                self.grouped_expert_bank.base_projections = nn.ModuleDict({
                    name: nn.Identity() if dim == 1024 else nn.Linear(1024, dim, bias=False)
                    for name, dim in grouped_dims.items()
                })
            for name in self.retrieval_expert_names:
                del self.heads[name]
        # The optional reconstruction head is deliberately separate from the
        # OpenCLIP retrieval head.  Retrieval may learn an adapted visual space,
        # while reconstruction must predict the frozen native OpenCLIP global
        # image feature consumed by IP-Adapter.
        self.openclip_reconstruction_head = (
            (
                NativeGeometryReconstructionHead(
                    1024,
                    DEFAULT_EXPERT_DIMS["openclip"],
                    num_queries=num_queries,
                    latent_dim=sequence_length,
                    token_rank=512,
                    block_rank=reconstruction_head_rank,
                    depth=reconstruction_head_depth,
                    dropout=0.1,
                )
                if self.reconstruction_head_architecture == "native_geometry"
                else reconstruction_head_types[self.reconstruction_head_architecture](
                    1024,
                    DEFAULT_EXPERT_DIMS["openclip"],
                    rank=reconstruction_head_rank,
                    depth=reconstruction_head_depth,
                )
                if self.reconstruction_head_architecture == "deep_residual"
                else reconstruction_head_types[
                    self.reconstruction_head_architecture
                ](
                    1024,
                    DEFAULT_EXPERT_DIMS["openclip"],
                    rank=reconstruction_head_rank,
                )
            )
            if openclip_reconstruction_head
            else None
        )
        self.openclip_feature_discriminator = (
            OpenCLIPFeatureDiscriminator(
                DEFAULT_EXPERT_DIMS["openclip"], discriminator_hidden_dim
            )
            if openclip_feature_discriminator
            else None
        )
        self.visual_adapters = nn.ModuleDict()
        if use_visual_adapters:
            self.visual_adapters.update(
                {
                    name: ResidualVisualAdapter(
                        feature_dim=output_dim,
                        rank=visual_adapter_rank,
                        gamma_init=visual_adapter_gamma_init,
                    )
                    for name, output_dim in self.expert_dims.items()
                    if name != VAE_EXPERT_NAME
                    and (name != "openclip" or adapt_openclip)
                }
            )
        # VAE-z never participates in retrieval.  In the literature-aligned
        # configuration the shared expert is always active and excluded from
        # the router; only the native-space specific experts compete for load.
        self.router = (
            nn.Identity()
            if self.multihead_residual_enabled
            else EEGRouter(1024, len(self.router_expert_names))
        )
        if not self.multihead_residual_enabled:
            if not 0.0 < float(additive_gate_init) < 1.0:
                raise ValueError("additive_gate_init must lie in (0, 1)")
            # A common bias leaves softmax routing unchanged while independent
            # sigmoid routing starts at the requested per-expert contribution.
            # With four experts, init=0.25 preserves unit total routed mass.
            with torch.no_grad():
                self.router.projection.bias.fill_(
                    float(torch.logit(torch.tensor(float(additive_gate_init))))
                )
        self.specific_residual_gate = (
            nn.Linear(1024, 1) if self.always_on_shared_expert else None
        )
        if self.specific_residual_gate is not None:
            if not 0.0 < float(specific_residual_gate_init) < 1.0:
                raise ValueError("specific_residual_gate_init must lie in (0, 1)")
            initial_logit = torch.logit(
                torch.tensor(float(specific_residual_gate_init))
            )
            with torch.no_grad():
                self.specific_residual_gate.weight.zero_()
                self.specific_residual_gate.bias.fill_(float(initial_logit))
        if (
            self.shared_fusion_expert_enabled
            and not self.always_on_shared_expert
            and not self.multihead_residual_enabled
        ):
            if not 0.0 < float(shared_router_init_weight) < 1.0:
                raise ValueError("shared_router_init_weight must lie in (0, 1)")
            remaining = (1.0 - float(shared_router_init_weight)) / len(
                self.retrieval_expert_names
            )
            initial_probabilities = torch.tensor(
                [float(shared_router_init_weight)]
                + [remaining] * len(self.retrieval_expert_names)
            )
            with torch.no_grad():
                self.router.projection.bias.copy_(initial_probabilities.log())
        self.logit_scales = nn.ParameterDict(
            {
                name: nn.Parameter(torch.tensor(float(torch.log(torch.tensor(1 / 0.07)))))
                for name in self.score_expert_names
            }
        )
        self.fused_logit_scale = nn.Parameter(torch.log(torch.tensor(1 / 0.07)))

    def _montage_subject_ids(
        self, subject_ids: Tensor | None
    ) -> Tensor | None:
        """Keep historical within-subject tokens separate from montage rows."""
        if subject_ids is None or not self.within_subject_one_based_ids:
            return subject_ids
        montage_ids = subject_ids.to(dtype=torch.long) - 1
        if montage_ids.numel():
            lowest = int(montage_ids.min().item())
            highest = int(montage_ids.max().item())
            montage_rows = int(
                self.brain.encoder.electrode_montage_xy.shape[0]
            )
            if lowest < 0 or highest >= montage_rows:
                raise ValueError(
                    "Historical within-subject token IDs must be 1.."
                    f"{montage_rows}, "
                    f"got {lowest + 1}..{highest + 1}"
                )
        return montage_ids

    def forward_brain(
        self,
        eeg: Tensor,
        subject_ids: Tensor | None,
        *,
        montage_subject_ids: Tensor | None = None,
    ) -> Tensor:
        if montage_subject_ids is None:
            montage_subject_ids = self._montage_subject_ids(subject_ids)
        if _tvsd_mode.is_tvsd():
            # TVSD: batch-chunked forward of the frozen eval-mode brain
            # (identical outputs; falls through when the brain is trainable).
            from bha.models.encoders.tvsd_memory import chunked_frozen_forward
            return chunked_frozen_forward(
                self.brain, self.brain, eeg, subject_ids,
                montage_subject_ids=montage_subject_ids,
            )
        return self.brain(
            eeg,
            subject_ids,
            montage_subject_ids=montage_subject_ids,
        )

    def forward_brain_with_resampler_latents(
        self,
        eeg: Tensor,
        subject_ids: Tensor | None,
        *,
        montage_subject_ids: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if montage_subject_ids is None:
            montage_subject_ids = self._montage_subject_ids(subject_ids)
        if _tvsd_mode.is_tvsd():
            from bha.models.encoders.tvsd_memory import chunked_frozen_forward
            return chunked_frozen_forward(
                self.brain, self.brain.forward_with_resampler_latents,
                eeg, subject_ids, montage_subject_ids=montage_subject_ids,
            )
        return self.brain.forward_with_resampler_latents(
            eeg,
            subject_ids,
            montage_subject_ids=montage_subject_ids,
        )

    def forward_experts(self, brain: Tensor) -> dict[str, Tensor]:
        if self.multihead_expert_bank is not None:
            outputs, _ = self.multihead_expert_bank(
                brain, "dense", training=self.training
            )
            return {
                name: outputs[name] for name in self.retrieval_expert_names
            }
        if self.grouped_expert_bank is not None:
            outputs, _ = self.forward_grouped_experts(brain)
            return outputs
        return {name: self.heads[name](brain) for name in self.expert_names}

    def forward_grouped_experts(
        self, brain: Tensor
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        if self.grouped_expert_bank is None:
            raise RuntimeError("Grouped soft residual experts are not enabled")
        anchors = {
            name: (self.grouped_expert_bank.base_projections[name](brain)
                   if self.grouped_h_input else self.heads[name](brain))
            for name in self.retrieval_expert_names
        }
        outputs, routing = self.grouped_expert_bank(brain, anchors)
        if self.grouped_head_input:
            self.joint_anchor_outputs = anchors
        if VAE_EXPERT_NAME in self.heads:
            outputs[VAE_EXPERT_NAME] = self.heads[VAE_EXPERT_NAME](brain)
        return outputs, routing

    def set_grouped_router_runtime(
        self, *, temperature: float, force_uniform: bool = False
    ) -> None:
        if self.grouped_expert_bank is None:
            return
        self.grouped_expert_bank.set_runtime(
            temperature=temperature, force_uniform=force_uniform
        )

    def forward_multihead_experts(
        self,
        brain: Tensor,
        variant: str,
        *,
        training: bool | None = None,
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        if self.multihead_expert_bank is None:
            raise RuntimeError("Multi-head residual LatentMoE is not enabled")
        outputs, routing = self.multihead_expert_bank(
            brain, variant, training=training
        )
        if VAE_EXPERT_NAME in self.heads:
            outputs[VAE_EXPERT_NAME] = self.heads[VAE_EXPERT_NAME](brain)
        return outputs, routing

    def set_multihead_router_runtime(
        self,
        *,
        temperature: float,
        expert_dropout: float,
        force_uniform: bool,
        force_dense: bool = False,
    ) -> None:
        if self.multihead_expert_bank is None:
            return
        self.multihead_expert_bank.set_runtime(
            temperature=temperature,
            expert_dropout=expert_dropout,
            force_uniform=force_uniform,
            force_dense=force_dense,
        )

    def forward_retrieval_brain(self, native_brain: Tensor) -> Tensor:
        """Create a retrieval-only latent without modifying native ``h``."""
        source = (
            native_brain.detach()
            if self.detach_native_for_retrieval
            else native_brain
        )
        if self.retrieval_private_adapter is not None:
            return self.retrieval_private_adapter(source)
        return source

    def specific_gate(self, retrieval_brain: Tensor) -> Tensor:
        """Per-sample magnitude of the routed specific-expert refinement."""
        if self.specific_residual_gate is None:
            return retrieval_brain.new_ones((retrieval_brain.shape[0], 1))
        return torch.sigmoid(self.specific_residual_gate(retrieval_brain))

    def forward_visual(self, features: dict[str, Tensor]) -> dict[str, Tensor]:
        """Map cached targets into their trainable retrieval branch spaces."""
        return {
            name: self.visual_adapters[name](features[name])
            if name in self.visual_adapters
            else features[name]
            for name in self.expert_names
        }

    def forward_shared_expert(self, brain: Tensor) -> Tensor:
        if self.multihead_expert_bank is not None:
            outputs, _ = self.multihead_expert_bank(
                brain, "dense", training=self.training
            )
            return outputs[SHARED_FUSION_EXPERT_NAME]
        if self.shared_head is None:
            raise RuntimeError("Shared fusion expert is not enabled")
        return self.shared_head(brain)

    def forward_shared_visual(self, features: dict[str, Tensor]) -> Tensor:
        if self.shared_visual_projector is None:
            raise RuntimeError("Shared fusion visual projector is not enabled")
        required = ("openclip", "dinov2l", "mae", "dfn")
        missing = [name for name in required if name not in features]
        if missing:
            raise KeyError(f"Missing shared-fusion visual features: {missing}")
        return self.shared_visual_projector(
            features["openclip"],
            dinov2l=features["dinov2l"],
            mae=features["mae"],
            dfn=features["dfn"],
        )

    def forward_openclip_reconstruction(
        self,
        brain: Tensor,
        latents: Tensor | None = None,
        detach_brain: bool = True,
    ) -> Tensor:
        """Predict the native OpenCLIP global feature for frozen IP-Adapter use."""
        if self.openclip_reconstruction_head is None:
            raise RuntimeError("OpenCLIP reconstruction head is not enabled")
        source = brain.detach() if detach_brain else brain
        if self.reconstruction_head_architecture == "native_geometry":
            if latents is None:
                raise ValueError(
                    "native_geometry reconstruction requires resampler latents"
                )
            latent_source = latents.detach() if detach_brain else latents
            return self.openclip_reconstruction_head(source, latent_source)
        return self.openclip_reconstruction_head(source)

    def forward(self, eeg: Tensor, subject_ids: Tensor | None) -> tuple[Tensor, dict[str, Tensor]]:
        native_brain = self.forward_brain(eeg, subject_ids)
        retrieval_brain = self.forward_retrieval_brain(native_brain)
        return retrieval_brain, self.forward_experts(retrieval_brain)

    def expert_scale(self, name: str) -> Tensor:
        if name not in self.score_expert_names:
            raise ValueError(f"{name!r} is not a retrieval expert")
        return self.logit_scales[name].exp().clamp(max=100.0)

    def fusion_scale(self) -> Tensor:
        return self.fused_logit_scale.exp().clamp(max=100.0)

    def router_weights(
        self,
        brain: Tensor,
        variant: str,
        task_id: int = 0,
        training: bool | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return effective weights, dense probabilities, and hard selections.

        Sparse variants use a straight-through estimator: their forward pass is
        truly Top-k, while the backward pass retains dense-softmax gradients.
        """
        if self.multihead_expert_bank is not None:
            head_tokens = self.multihead_expert_bank._head_tokens(brain)
            routing = self.multihead_expert_bank.route(
                head_tokens, variant, training=training
            )
            return routing["weights"], routing["dense"], routing["hard"]
        variant = variant.lower().replace("-", "")
        if variant in {"static", "staticsoftmax"}:
            logits = self.router.projection.bias.unsqueeze(0).expand(brain.shape[0], -1)
        else:
            logits = self.router(brain, task_id=task_id)
        if variant in {"additive", "sigmoid", "sigmoidadditive"}:
            gates = logits.sigmoid()
            return gates, gates, torch.ones_like(gates)
        dense = logits.softmax(dim=-1)
        if variant in {"equal", "equalall"}:
            weights = torch.full_like(dense, 1.0 / dense.shape[-1])
            hard = torch.ones_like(dense)
            return weights, dense, hard
        if variant in {"dense", "densesoftmax"}:
            return dense, dense, torch.ones_like(dense)
        if variant in {"static", "staticsoftmax"}:
            return dense, dense, torch.ones_like(dense)
        if not variant.startswith("top"):
            raise ValueError(f"Unknown router variant: {variant}")
        top_k = int(variant[3:])
        if not 1 <= top_k <= dense.shape[-1]:
            raise ValueError(f"top_k={top_k} invalid for {dense.shape[-1]} experts")
        indices = dense.topk(top_k, dim=-1).indices
        hard = torch.zeros_like(dense).scatter_(1, indices, 1.0)
        sparse = dense * hard
        sparse = sparse / sparse.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        use_st = self.training if training is None else training
        weights = sparse.detach() + dense - dense.detach() if use_st else sparse
        return weights, dense, hard

    def load_brain_checkpoint(self, checkpoint: str) -> None:
        payload = load_checkpoint(checkpoint, map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and "model" in payload:
            payload = payload["model"]
        result = self.brain.load_state_dict(payload, strict=False)
        unexpected = [key for key in result.unexpected_keys if not key.startswith("heads.")]
        if unexpected:
            raise RuntimeError(f"Unexpected BrainViT checkpoint keys: {unexpected[:10]}")

    def set_backbone_heads_trainable(self, trainable: bool) -> None:
        modules = [
            self.brain,
            self.heads,
            self.visual_adapters,
            self.logit_scales,
            self.router,
        ]
        if self.multihead_expert_bank is not None:
            modules.append(self.multihead_expert_bank)
        if self.grouped_expert_bank is not None:
            modules.append(self.grouped_expert_bank)
        if self.retrieval_private_adapter is not None:
            modules.append(self.retrieval_private_adapter)
        if self.specific_residual_gate is not None:
            modules.append(self.specific_residual_gate)
        if self.shared_head is not None:
            modules.append(self.shared_head)
        if self.shared_visual_projector is not None:
            modules.append(self.shared_visual_projector)
        for module in modules:
            for parameter in module.parameters():
                parameter.requires_grad_(trainable)
        self.fused_logit_scale.requires_grad_(trainable)
        if self.openclip_reconstruction_head is not None:
            for parameter in self.openclip_reconstruction_head.parameters():
                parameter.requires_grad_(trainable)
        if self.openclip_feature_discriminator is not None:
            for parameter in self.openclip_feature_discriminator.parameters():
                parameter.requires_grad_(trainable)

    def parameter_report(self) -> dict[str, int]:
        groups: Iterable[tuple[str, nn.Module]] = (
            ("brainvit", self.brain),
            ("expert_heads", self.heads),
            (
                "openclip_reconstruction_head",
                self.openclip_reconstruction_head
                if self.openclip_reconstruction_head is not None
                else nn.Identity(),
            ),
            (
                "openclip_feature_discriminator",
                self.openclip_feature_discriminator
                if self.openclip_feature_discriminator is not None
                else nn.Identity(),
            ),
            ("visual_adapters", self.visual_adapters),
            (
                "retrieval_private_adapter",
                self.retrieval_private_adapter
                if self.retrieval_private_adapter is not None
                else nn.Identity(),
            ),
            (
                "shared_expert_head",
                self.shared_head if self.shared_head is not None else nn.Identity(),
            ),
            (
                "shared_visual_projector",
                self.shared_visual_projector
                if self.shared_visual_projector is not None
                else nn.Identity(),
            ),
            (
                "multihead_expert_bank",
                self.multihead_expert_bank
                if self.multihead_expert_bank is not None
                else nn.Identity(),
            ),
            (
                "grouped_expert_bank",
                self.grouped_expert_bank
                if self.grouped_expert_bank is not None
                else nn.Identity(),
            ),
            ("router", self.router),
            (
                "specific_residual_gate",
                self.specific_residual_gate
                if self.specific_residual_gate is not None
                else nn.Identity(),
            ),
        )
        report = {
            name: sum(parameter.numel() for parameter in module.parameters())
            for name, module in groups
        }
        report["total"] = sum(parameter.numel() for parameter in self.parameters())
        report["trainable"] = sum(
            parameter.numel() for parameter in self.parameters() if parameter.requires_grad
        )
        return report


class BrainViTLatentMoEExpertEncoder(nn.Module):
    """Expose one trained brain expert as a standard EEG encoder interface."""

    def __init__(self, model: BrainViTLatentMoE, expert_name: str = "openclip"):
        super().__init__()
        if expert_name not in model.heads:
            raise ValueError(
                f"Unknown expert {expert_name!r}; choose from {tuple(model.heads)}"
            )
        self.model = model
        self.expert_name = expert_name

    def forward(
        self,
        eeg: Tensor,
        subject_ids: Tensor | None = None,
        **_: object,
    ) -> Tensor:
        native_brain = self.model.forward_brain(eeg, subject_ids)
        retrieval_brain = self.model.forward_retrieval_brain(native_brain)
        # Respect checkpoint-selected grouped or multi-head expert banks.  A
        # direct call to ``heads`` would silently fall back to the frozen K=1
        # anchor when this adapter is used by the generic evaluator.
        return self.model.forward_experts(retrieval_brain)[self.expert_name]


__all__ = [
    "BrainViTLatentMoE",
    "DEFAULT_EXPERT_DIMS",
    "SHARED_FUSION_EXPERT_NAME",
    "DEFAULT_VAE_DIM",
    "VAE_EXPERT_NAME",
    "OPENCLIP_RECONSTRUCTION_HEAD_NAME",
    "FactorizedExpertHead",
    "ResidualConcatExpertHead",
    "SharedFusionExpertHead",
    "DeepResidualReconstructionHead",
    "NativeGeometryReconstructionHead",
    "ResidualVisualAdapter",
    "OpenCLIPFeatureDiscriminator",
    "MultiHeadResidualLatentMoE",
    "BrainViTLatentMoEExpertEncoder",
]
