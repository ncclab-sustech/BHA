"""Task-specific reconstruction adapters on a frozen BrainViT retrieval model.

The retrieval model is kept byte-for-byte frozen.  Reconstruction reuses its
channel Transformer but branches before the frozen retrieval readout:

* OpenCLIP default: all-channel embeddings -> task-only LoRA inside the final
  channel Transformer Q/K/V, attention-output, and FFN projections -> the
  frozen native retrieval readout -> an identity-initialized OpenCLIP
  calibrator.  Historical K-query checkpoints freeze their K-query readout;
  canonical-ATMS checkpoints freeze their sensor readout.  ``context_native``
  remains available as an explicit ablation with a fresh learned-query head.
* VAE: canonical posterior 17-channel contextual tokens -> token LoRA ->
  BHA spatial grid readout -> 128px SDXL VAE posterior mean.
"""

from __future__ import annotations

import copy
from collections import OrderedDict
import weakref

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from bha.models.encoders.atms import ATMS, Enc_eeg, Proj_eeg
from bha.models.readouts.atms_v2_ablation import LearnedQueryResamplerV2
from bha.models.retrieval.group_moe import BrainViTLatentMoE, ResidualMLPBlock


class TokenLoRA(nn.Module):
    """Task-local low-rank residual on the final Transformer token states."""

    def __init__(self, width: int = 250, rank: int = 64) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        self.scale = nn.Parameter(torch.tensor(0.01))
        nn.init.normal_(self.up.weight, std=1e-3)

    def forward(self, tokens: Tensor) -> Tensor:
        delta = self.up(F.gelu(self.down(self.norm(tokens))))
        return tokens + self.scale * delta


class LinearLoRA(nn.Module):
    """Standard zero-output LoRA delta for a frozen linear projection."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        rank: int = 64,
        alpha: float | None = None,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        self.down = nn.Linear(input_dim, rank, bias=False)
        self.up = nn.Linear(rank, output_dim, bias=False)
        self.scale = float(rank if alpha is None else alpha) / float(rank)
        nn.init.kaiming_uniform_(self.down.weight, a=5**0.5)
        # The reconstruction path initially reproduces the frozen Transformer
        # exactly; only task-local parameters can move it during training.
        nn.init.zeros_(self.up.weight)

    def forward(
        self, x: Tensor, rotary_positions: Tensor | None = None
    ) -> Tensor:
        return self.up(self.down(x)) * self.scale


class LastTransformerLayerLoRA(nn.Module):
    """Task-specific LoRA deltas inside a frozen final EncoderLayer.

    The frozen base layer is kept by weak reference so it remains owned only by
    the retrieval model.  Consequently these adapters neither duplicate nor
    mutate any retrieval state_dict entry.
    """

    def __init__(self, base_layer: nn.Module, rank: int = 64) -> None:
        super().__init__()
        attention = base_layer.attention
        self._base_layer_ref = weakref.ref(base_layer)
        self.q = LinearLoRA(
            attention.query_projection.in_features,
            attention.query_projection.out_features,
            rank,
        )
        self.k = LinearLoRA(
            attention.key_projection.in_features,
            attention.key_projection.out_features,
            rank,
        )
        self.v = LinearLoRA(
            attention.value_projection.in_features,
            attention.value_projection.out_features,
            rank,
        )
        self.attention_output = LinearLoRA(
            attention.out_projection.in_features,
            attention.out_projection.out_features,
            rank,
        )
        self.ffn_up = LinearLoRA(
            base_layer.conv1.in_channels,
            base_layer.conv1.out_channels,
            rank,
        )
        self.ffn_down = LinearLoRA(
            base_layer.conv2.in_channels,
            base_layer.conv2.out_channels,
            rank,
        )

    @property
    def base_layer(self) -> nn.Module:
        layer = self._base_layer_ref()
        if layer is None:
            raise RuntimeError("Frozen Transformer layer was released")
        return layer

    def forward(
        self, x: Tensor, rotary_positions: Tensor | None = None
    ) -> Tensor:
        layer = self.base_layer
        attention = layer.attention
        batch, length, _ = x.shape
        heads = attention.n_heads

        queries = (attention.query_projection(x) + self.q(x)).view(
            batch, length, heads, -1
        )
        keys = (attention.key_projection(x) + self.k(x)).view(
            batch, length, heads, -1
        )
        values = (attention.value_projection(x) + self.v(x)).view(
            batch, length, heads, -1
        )
        if attention.rotary_embedding is not None:
            if rotary_positions is None:
                raise ValueError(
                    "last-Transformer reconstruction LoRA requires montage "
                    "rotary positions"
                )
            queries, keys = attention.rotary_embedding(
                queries, keys, rotary_positions
            )
        attended, _ = attention.inner_attention(
            queries, keys, values, None, tau=None, delta=None
        )
        attended = attended.reshape(batch, length, -1)
        attended = (
            attention.out_projection(attended)
            + self.attention_output(attended)
        )

        # The frozen retrieval trunk stays in eval mode, so its dropout is an
        # identity here as well.  This keeps LoRA initialization exactly equal
        # to the native frozen block while the trainable deltas specialize it.
        residual = x + layer.dropout(attended)
        normalized = layer.norm1(residual)
        hidden = layer.conv1(normalized.transpose(-1, 1)).transpose(-1, 1)
        hidden = hidden + self.ffn_up(normalized)
        hidden = layer.activation(hidden)
        hidden = layer.dropout(hidden.transpose(-1, 1)).transpose(-1, 1)
        output = layer.conv2(hidden.transpose(-1, 1)).transpose(-1, 1)
        output = output + self.ffn_down(hidden)
        output = layer.dropout(output.transpose(-1, 1)).transpose(-1, 1)
        return layer.norm2(normalized + output)


class OpenCLIPTokenAdapter(nn.Module):
    """Decode native OpenCLIP global features from contextual channel tokens."""

    def __init__(
        self,
        retrieval_resampler: nn.Module,
        retrieval_projection: nn.Module,
        *,
        token_width: int = 250,
        lora_rank: int = 64,
        residual_rank: int = 1024,
        residual_depth: int = 2,
        residual_gate_init: float = 0.01,
        use_post_token_lora: bool = True,
    ) -> None:
        super().__init__()
        self.token_lora = (
            TokenLoRA(token_width, lora_rank)
            if use_post_token_lora
            else nn.Identity()
        )
        # The private copies start from the SOTA K16 retrieval solution but may
        # specialize for native OpenCLIP geometry without changing retrieval.
        self.resampler = copy.deepcopy(retrieval_resampler)
        self.projection = copy.deepcopy(retrieval_projection)
        self.native_map = nn.Linear(1024, 1024)
        with torch.no_grad():
            self.native_map.weight.copy_(torch.eye(1024))
            self.native_map.bias.zero_()
        self.blocks = nn.ModuleList(
            ResidualMLPBlock(1024, residual_rank, dropout=0.1)
            for _ in range(residual_depth)
        )
        # ResidualMLPBlock intentionally starts with a closed residual gate.
        # A small non-zero gate lets both factors receive gradients immediately.
        for block in self.blocks:
            block.gate.data.fill_(float(residual_gate_init))

    def forward(self, tokens: Tensor) -> Tensor:
        tokens = self.token_lora(tokens)
        latents = self.resampler(tokens)
        output = self.projection(latents.flatten(start_dim=1))
        output = self.native_map(output)
        for block in self.blocks:
            output = block(output)
        return output


class OpenCLIPContextNativeAdapter(nn.Module):
    """Read native OpenCLIP geometry directly from Transformer context.

    This is deliberately not initialized from the retrieval readout.  The
    contextual channel tokens are the last shared representation; everything
    after them -- learned queries, cross-attention, 4000->1024 projection, and
    residual refinement -- belongs exclusively to OpenCLIP reconstruction.
    Thus fused-visual retrieval geometry cannot constrain the high-level
    reconstruction output, while the frozen retrieval forward remains exact.
    """

    def __init__(
        self,
        *,
        token_width: int = 250,
        num_queries: int = 16,
        num_heads: int | None = None,
        lora_rank: int = 64,
        output_dim: int = 1024,
        residual_rank: int = 256,
        residual_depth: int = 2,
        residual_gate_init: float = 0.01,
        dropout: float = 0.1,
        use_post_token_lora: bool = True,
    ) -> None:
        super().__init__()
        if num_queries <= 0:
            raise ValueError(
                f"OpenCLIP context query count must be positive, got {num_queries}"
            )
        if residual_depth < 0:
            raise ValueError(
                f"OpenCLIP residual depth cannot be negative, got {residual_depth}"
            )
        if num_heads is None:
            num_heads = 5 if token_width % 5 == 0 else 4
        if token_width % num_heads != 0:
            raise ValueError(
                f"token_width={token_width} is not divisible by heads={num_heads}"
            )
        self.num_queries = int(num_queries)
        self.token_width = int(token_width)
        self.token_lora = (
            TokenLoRA(token_width, lora_rank)
            if use_post_token_lora
            else nn.Identity()
        )
        # Fresh parameters are essential here: copying retrieval's resampler
        # would keep the head anchored to fused retrieval geometry.
        self.native_resampler = LearnedQueryResamplerV2(
            num_queries=self.num_queries,
            feature_dim=self.token_width,
            num_heads=int(num_heads),
            dropout=float(dropout),
        )
        self.native_projection = nn.Linear(
            self.num_queries * self.token_width,
            int(output_dim),
        )
        self.blocks = nn.ModuleList(
            ResidualMLPBlock(int(output_dim), int(residual_rank), dropout=dropout)
            for _ in range(int(residual_depth))
        )
        for block in self.blocks:
            block.gate.data.fill_(float(residual_gate_init))
        self.output_norm = nn.LayerNorm(int(output_dim))

    def forward(self, context_tokens: Tensor) -> Tensor:
        context_tokens = self.token_lora(context_tokens)
        latents = self.native_resampler(context_tokens)
        expected = (self.num_queries, self.token_width)
        if latents.shape[1:] != expected:
            raise RuntimeError(
                f"Expected native OpenCLIP latents {expected}, "
                f"got {tuple(latents.shape[1:])}"
            )
        output = self.native_projection(latents.flatten(start_dim=1))
        for block in self.blocks:
            output = block(output)
        return self.output_norm(output)


class OpenCLIPAnchoredContextNativeAdapter(nn.Module):
    """A frozen, replayable native anchor plus a context-native residual.

    The anchor is the previously validated frozen-calibrator reconstruction
    path.  It owns a private copy of that readout and is never optimized.  The
    new context-native path is multiplied by a scalar gate initialized at
    zero, so initialization reproduces the anchor exactly while preserving an
    independent reconstruction-only route from Transformer context.
    """

    def __init__(
        self,
        retrieval_resampler: nn.Module,
        retrieval_projection: nn.Module,
        *,
        token_width: int = 250,
        num_queries: int = 16,
        lora_rank: int = 64,
        anchor_residual_rank: int = 256,
        anchor_residual_depth: int = 2,
        residual_rank: int = 128,
        residual_depth: int = 2,
        residual_gate_init: float = 0.0,
        use_post_token_lora: bool = False,
    ) -> None:
        super().__init__()
        self.anchor = OpenCLIPFrozenCalibratorAdapter(
            retrieval_resampler,
            retrieval_projection,
            token_width=token_width,
            lora_rank=lora_rank,
            native_residual_rank=anchor_residual_rank,
            native_residual_depth=anchor_residual_depth,
            use_post_token_lora=use_post_token_lora,
        )
        self.residual = OpenCLIPContextNativeAdapter(
            token_width=token_width,
            num_queries=num_queries,
            lora_rank=lora_rank,
            residual_rank=residual_rank,
            residual_depth=residual_depth,
            residual_gate_init=0.0,
            use_post_token_lora=use_post_token_lora,
        )
        self.residual_gate = nn.Parameter(
            torch.tensor(float(residual_gate_init))
        )
        self.anchor.requires_grad_(False)
        self.anchor.eval()

    def load_anchor_state_dict(self, state: dict[str, Tensor]) -> None:
        self.anchor.load_state_dict(state, strict=True)
        self.anchor.requires_grad_(False)
        self.anchor.eval()

    def configure_trainable(self) -> None:
        self.requires_grad_(False)
        self.residual.requires_grad_(True)
        self.residual_gate.requires_grad_(True)

    def train(self, mode: bool = True):
        super().train(mode)
        self.anchor.eval()
        return self

    def forward(
        self, anchor_tokens: Tensor, residual_tokens: Tensor
    ) -> Tensor:
        with torch.no_grad():
            anchor = self.anchor(anchor_tokens)
        residual = self.residual(residual_tokens)
        return anchor + self.residual_gate.to(residual.dtype) * residual


class OpenCLIPFrozenCalibratorAdapter(nn.Module):
    """Freeze the pretrained K-query readout and train only native calibration."""

    def __init__(
        self,
        retrieval_resampler: nn.Module,
        retrieval_projection: nn.Module,
        *,
        token_width: int = 250,
        lora_rank: int = 64,
        native_residual_rank: int = 256,
        native_residual_depth: int = 2,
        residual_gate_init: float = 0.01,
        use_post_token_lora: bool = True,
    ) -> None:
        super().__init__()
        self.token_lora = (
            TokenLoRA(token_width, lora_rank)
            if use_post_token_lora
            else nn.Identity()
        )
        self.resampler = copy.deepcopy(retrieval_resampler)
        self.projection = copy.deepcopy(retrieval_projection)
        self.resampler.requires_grad_(False)
        self.projection.requires_grad_(False)
        self.native_map = nn.Linear(1024, 1024)
        with torch.no_grad():
            self.native_map.weight.copy_(torch.eye(1024))
            self.native_map.bias.zero_()
        self.blocks = nn.ModuleList(
            ResidualMLPBlock(1024, native_residual_rank, dropout=0.1)
            for _ in range(native_residual_depth)
        )
        for block in self.blocks:
            block.gate.data.fill_(float(residual_gate_init))

    def configure_trainable(self) -> None:
        self.requires_grad_(False)
        self.token_lora.requires_grad_(True)
        self.native_map.requires_grad_(True)
        self.blocks.requires_grad_(True)

    def train(self, mode: bool = True):
        super().train(mode)
        # A frozen base is also behaviorally frozen: its dropout must not inject
        # a task-specific stochastic mapping during calibration.
        self.resampler.eval()
        self.projection.eval()
        return self

    def forward(self, tokens: Tensor) -> Tensor:
        tokens = self.token_lora(tokens)
        latents = self.resampler(tokens)
        output = self.projection(latents.flatten(start_dim=1))
        output = self.native_map(output)
        for block in self.blocks:
            output = block(output)
        return output


class OpenCLIPFrozenFeatureCalibratorAdapter(nn.Module):
    """Calibrate a frozen native 1024-D readout without copying its weights.

    Canonical BrainViT checkpoints replace the historical K-query modules with
    a variable-sensor canonical-ATMS readout.  That readout remains owned by
    and frozen inside ``retrieval``; this adapter trains only the same native
    1024-D calibration stack used by the historical frozen-calibrator recipe.
    Autograd is intentionally allowed through the frozen readout so the
    task-local last-Transformer LoRA can receive gradients.
    """

    def __init__(
        self,
        *,
        output_dim: int = 1024,
        native_residual_rank: int = 256,
        native_residual_depth: int = 2,
        residual_gate_init: float = 0.01,
    ) -> None:
        super().__init__()
        self.output_dim = int(output_dim)
        self.native_map = nn.Linear(self.output_dim, self.output_dim)
        with torch.no_grad():
            self.native_map.weight.copy_(torch.eye(self.output_dim))
            self.native_map.bias.zero_()
        self.blocks = nn.ModuleList(
            ResidualMLPBlock(
                self.output_dim, int(native_residual_rank), dropout=0.1
            )
            for _ in range(int(native_residual_depth))
        )
        for block in self.blocks:
            block.gate.data.fill_(float(residual_gate_init))

    def configure_trainable(self) -> None:
        self.requires_grad_(False)
        self.native_map.requires_grad_(True)
        self.blocks.requires_grad_(True)

    def forward(self, native_features: Tensor) -> Tensor:
        if native_features.ndim != 2 or native_features.shape[-1] != self.output_dim:
            raise ValueError(
                "Frozen feature calibrator expected [B, "
                f"{self.output_dim}], got {tuple(native_features.shape)}"
            )
        output = self.native_map(native_features)
        for block in self.blocks:
            output = block(output)
        return output


class OpenCLIPReadoutLoRAAdapter(OpenCLIPFrozenCalibratorAdapter):
    """LoRA-specialize both large Linear layers of a frozen K-query projection."""

    def __init__(
        self,
        retrieval_resampler: nn.Module,
        retrieval_projection: nn.Module,
        *,
        token_width: int = 250,
        lora_rank: int = 64,
        projection_lora_rank: int = 128,
        residual_lora_rank: int = 64,
        native_residual_rank: int = 256,
        native_residual_depth: int = 2,
        residual_gate_init: float = 0.01,
        use_post_token_lora: bool = True,
    ) -> None:
        super().__init__(
            retrieval_resampler,
            retrieval_projection,
            token_width=token_width,
            lora_rank=lora_rank,
            native_residual_rank=native_residual_rank,
            native_residual_depth=native_residual_depth,
            residual_gate_init=residual_gate_init,
            use_post_token_lora=use_post_token_lora,
        )
        input_linear = self.projection[0]
        residual = self.projection[1]
        if not (
            isinstance(input_linear, nn.Linear)
            and hasattr(residual, "fn")
            and isinstance(residual.fn[1], nn.Linear)
            and isinstance(self.projection[2], nn.LayerNorm)
        ):
            raise TypeError(
                "readout_lora requires Proj_eeg_v2-style "
                "Linear -> ResidualAdd -> LayerNorm"
            )
        residual_linear = residual.fn[1]
        self.projection_input_lora = LinearLoRA(
            input_linear.in_features,
            input_linear.out_features,
            rank=projection_lora_rank,
        )
        self.projection_residual_lora = LinearLoRA(
            residual_linear.in_features,
            residual_linear.out_features,
            rank=residual_lora_rank,
        )

    def configure_trainable(self) -> None:
        super().configure_trainable()
        self.projection_input_lora.requires_grad_(True)
        self.projection_residual_lora.requires_grad_(True)

    def _projection_forward(self, flattened: Tensor) -> Tensor:
        base = self.projection
        output = base[0](flattened) + self.projection_input_lora(flattened)
        residual = base[1]
        hidden = residual.fn[0](output)
        update = residual.fn[1](hidden) + self.projection_residual_lora(hidden)
        update = residual.fn[2](update)
        return base[2](output + update)

    def forward(self, tokens: Tensor) -> Tensor:
        tokens = self.token_lora(tokens)
        latents = self.resampler(tokens)
        output = self._projection_forward(latents.flatten(start_dim=1))
        output = self.native_map(output)
        for block in self.blocks:
            output = block(output)
        return output


class OpenCLIPATMSQueryGridAdapter(nn.Module):
    """ATM-S-style readout over the fixed learned-query grid.

    Learned queries have stable identities but no physical electrode adjacency.
    Consequently the ATM-S global ``(K, 1)`` convolution is appropriate here,
    whereas an ATMS_v2 local spatial kernel over neighbouring query indices
    would impose an unsupported topology.  ``Enc_eeg`` performs::

        [B,K,250] -> temporal Conv(1,25) -> average pool 250->36
                  -> global Conv(K,1) -> [B,1440]

    ``Proj_eeg`` then supplies exactly one 1024-d residual MLP and LayerNorm.
    """

    def __init__(
        self,
        retrieval_resampler: nn.Module,
        *,
        token_width: int = 250,
        lora_rank: int = 64,
        output_dim: int = 1024,
        use_post_token_lora: bool = True,
    ) -> None:
        super().__init__()
        num_queries = int(getattr(retrieval_resampler, "num_queries", 0))
        feature_dim = int(getattr(retrieval_resampler, "feature_dim", 0))
        if num_queries <= 0:
            raise ValueError("retrieval_resampler must expose a positive num_queries")
        if feature_dim != token_width:
            raise ValueError(
                f"Expected resampler feature_dim={token_width}, got {feature_dim}"
            )
        self.num_queries = num_queries
        self.token_width = int(token_width)
        self.token_lora = (
            TokenLoRA(token_width, lora_rank)
            if use_post_token_lora
            else nn.Identity()
        )
        self.resampler = copy.deepcopy(retrieval_resampler)
        self.grid_encoder = Enc_eeg(emb_size=40, num_channels=num_queries)
        self.projection = Proj_eeg(
            embedding_dim=1440,
            proj_dim=output_dim,
            drop_proj=0.5,
        )

    def forward(self, tokens: Tensor) -> Tensor:
        tokens = self.token_lora(tokens)
        latents = self.resampler(tokens)
        expected = (self.num_queries, self.token_width)
        if latents.shape[1:] != expected:
            raise RuntimeError(
                f"Expected K-query grid {expected}, got {tuple(latents.shape[1:])}"
            )
        return self.projection(self.grid_encoder(latents))


class VAEPosteriorGridAdapter(nn.Module):
    """Preserve the [17 electrodes, 250 latent-time] grid for VAE decoding."""

    def __init__(
        self,
        *,
        token_width: int = 250,
        lora_rank: int = 64,
        output_dim: int = 1024,
    ) -> None:
        super().__init__()
        self.token_lora = TokenLoRA(token_width, lora_rank)
        self.grid_encoder = Enc_eeg(emb_size=40, num_channels=17)
        self.projection = Proj_eeg(
            embedding_dim=1440,
            proj_dim=output_dim,
            drop_proj=0.5,
        )

    def forward(self, posterior_tokens: Tensor) -> Tensor:
        if posterior_tokens.ndim != 3 or posterior_tokens.shape[1:] != (17, 250):
            raise ValueError(
                "VAEPosteriorGridAdapter expects [B,17,250], got "
                f"{tuple(posterior_tokens.shape)}"
            )
        grid = self.token_lora(posterior_tokens)
        return self.projection(self.grid_encoder(grid))


class VAEFrozenATMSAdapter(nn.Module):
    """Frozen historical ATM-S VAE encoder with a small native-space adapter.

    The archived 128-pixel VAE checkpoint is a complete ATM-S encoder rather
    than an isolated final projection.  It was trained with the historical
    subject-token prefix slice, so faithfully reusing it requires preserving
    that behavior inside this reconstruction-only sidecar.  The retrieval
    trunk never calls this module.

    ``input_matrix`` permits an optional train-derived 63-to-17 MVNN mapping.
    Its default is the canonical posterior-channel selection, making the
    initial output exactly the archived model output on the supplied EEG.
    Only per-dimension calibration and gated residual blocks are trainable.
    """

    POSTERIOR_START = 46

    def __init__(
        self,
        *,
        output_dim: int = 1024,
        calibrator_rank: int = 512,
        calibrator_depth: int = 2,
    ) -> None:
        super().__init__()
        if output_dim != 1024:
            raise ValueError("The archived ATM-S VAE base requires output_dim=1024")
        self.base = ATMS(
            num_channels=17,
            num_latents=output_dim,
            legacy_subject_token=True,
        )
        self.base.requires_grad_(False)
        self.base.eval()
        selector = torch.zeros(17, 63)
        selector[:, self.POSTERIOR_START :] = torch.eye(17)
        self.register_buffer("input_matrix", selector)
        self.register_buffer("input_scale", torch.tensor(1.0))
        self.output_scale = nn.Parameter(torch.ones(output_dim))
        self.output_bias = nn.Parameter(torch.zeros(output_dim))
        self.blocks = nn.ModuleList(
            ResidualMLPBlock(output_dim, calibrator_rank, dropout=0.1)
            for _ in range(calibrator_depth)
        )
        for block in self.blocks:
            block.gate.data.fill_(0.01)

    def load_base_checkpoint(self, checkpoint: str) -> None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        if not isinstance(state, dict):
            raise TypeError(f"Unsupported ATM-S checkpoint payload: {type(state)!r}")
        self.base.load_state_dict(state, strict=True)
        self.base.requires_grad_(False)
        self.base.eval()

    def set_input_mapping(self, matrix: Tensor, scale: float = 1.0) -> None:
        if tuple(matrix.shape) != (17, 63):
            raise ValueError(
                f"ATM-S VAE input mapping must be [17,63], got {tuple(matrix.shape)}"
            )
        if not torch.isfinite(matrix).all():
            raise ValueError("ATM-S VAE input mapping contains non-finite values")
        self.input_matrix.copy_(matrix.to(self.input_matrix))
        self.input_scale.fill_(float(scale))

    def configure_trainable(self) -> None:
        self.requires_grad_(False)
        self.output_scale.requires_grad_(True)
        self.output_bias.requires_grad_(True)
        self.blocks.requires_grad_(True)

    def train(self, mode: bool = True):
        super().train(mode)
        # Frozen BatchNorm and dropout must retain inference behavior.
        self.base.eval()
        return self

    def forward(
        self, eeg: Tensor, subject_ids: Tensor | None = None
    ) -> Tensor:
        if eeg.ndim != 3 or eeg.shape[1:] != (63, 250):
            raise ValueError(
                "VAEFrozenATMSAdapter expects raw EEG [B,63,250], got "
                f"{tuple(eeg.shape)}"
            )
        posterior = torch.einsum(
            "oc,bct->bot", self.input_matrix.to(eeg.dtype), eeg
        )
        posterior = posterior * self.input_scale.to(eeg.dtype)
        # Historical single-subject low-level training always used subject row
        # zero, even for sub-08.  Preserve that checkpoint contract exactly.
        legacy_subject_ids = torch.zeros(
            eeg.shape[0], dtype=torch.long, device=eeg.device
        )
        with torch.no_grad():
            output = self.base(posterior, legacy_subject_ids).float()
        output = output * self.output_scale + self.output_bias
        for block in self.blocks:
            output = block(output)
        return output


class BrainViTTaskSpecificReconstruction(nn.Module):
    """One frozen retrieval model plus independent high-/low-level adapters."""

    POSTERIOR_START = 46

    def __init__(
        self,
        retrieval: BrainViTLatentMoE,
        *,
        openclip_lora_rank: int = 64,
        openclip_residual_rank: int = 256,
        openclip_residual_depth: int = 2,
        openclip_residual_gate_init: float = 0.01,
        vae_lora_rank: int = 64,
        openclip_lora_placement: str = "last_transformer",
        openclip_readout_arch: str = "frozen_calibrator",
        openclip_context_queries: int = 16,
        openclip_anchor_residual_rank: int = 256,
        openclip_anchor_residual_depth: int = 2,
        openclip_projection_lora_rank: int = 128,
        openclip_residual_lora_rank: int = 64,
        vae_readout_arch: str = "posterior_grid",
        vae_calibrator_rank: int = 512,
        vae_calibrator_depth: int = 2,
    ) -> None:
        super().__init__()
        self.retrieval = retrieval
        self.retrieval.requires_grad_(False)
        self.retrieval.eval()
        placement = str(openclip_lora_placement).lower().replace("-", "_")
        if placement not in {"post_token", "last_transformer", "full_high_trunk"}:
            raise ValueError(
                "openclip_lora_placement must be post_token, last_transformer, "
                "or full_high_trunk, "
                f"got {openclip_lora_placement!r}"
            )
        self.openclip_lora_placement = placement
        readout_arch = str(openclip_readout_arch).lower().replace("-", "_")
        if readout_arch not in {
            "flatten_deep",
            "frozen_calibrator",
            "readout_lora",
            "atms_query_grid",
            "context_native",
            "anchored_context_native",
        }:
            raise ValueError(
                "openclip_readout_arch must be flatten_deep, frozen_calibrator, "
                "readout_lora, atms_query_grid, context_native, or "
                "anchored_context_native, "
                f"got {openclip_readout_arch!r}"
            )
        self.openclip_readout_arch = readout_arch
        self.openclip_frozen_readout_source = None
        self.openclip_context_queries = int(openclip_context_queries)
        if readout_arch == "anchored_context_native":
            self.openclip_adapter = OpenCLIPAnchoredContextNativeAdapter(
                retrieval.brain.enc_eeg[0],
                retrieval.brain.proj_eeg,
                token_width=int(retrieval.brain.encoder.model_dim),
                num_queries=self.openclip_context_queries,
                lora_rank=openclip_lora_rank,
                anchor_residual_rank=openclip_anchor_residual_rank,
                anchor_residual_depth=openclip_anchor_residual_depth,
                residual_rank=openclip_residual_rank,
                residual_depth=openclip_residual_depth,
                residual_gate_init=openclip_residual_gate_init,
                use_post_token_lora=placement == "post_token",
            )
        elif readout_arch == "context_native":
            self.openclip_adapter = OpenCLIPContextNativeAdapter(
                token_width=int(retrieval.brain.encoder.model_dim),
                num_queries=self.openclip_context_queries,
                lora_rank=openclip_lora_rank,
                residual_rank=openclip_residual_rank,
                residual_depth=openclip_residual_depth,
                residual_gate_init=openclip_residual_gate_init,
                use_post_token_lora=placement == "post_token",
            )
        elif readout_arch == "atms_query_grid":
            self.openclip_adapter = OpenCLIPATMSQueryGridAdapter(
                retrieval.brain.enc_eeg[0],
                lora_rank=openclip_lora_rank,
                use_post_token_lora=placement == "post_token",
            )
        elif readout_arch == "frozen_calibrator":
            if retrieval.brain.sensor_readout is not None:
                if placement != "last_transformer":
                    raise ValueError(
                        "Canonical frozen_calibrator requires "
                        "openclip_lora_placement='last_transformer'"
                    )
                if not retrieval.brain.variable_sensor_readout:
                    raise ValueError(
                        "Canonical frozen_calibrator requires a mask/geometry-"
                        "aware variable-sensor readout"
                    )
                self.openclip_adapter = OpenCLIPFrozenFeatureCalibratorAdapter(
                    output_dim=1024,
                    native_residual_rank=openclip_residual_rank,
                    native_residual_depth=openclip_residual_depth,
                    residual_gate_init=openclip_residual_gate_init,
                )
                self.openclip_frozen_readout_source = (
                    "canonical_sensor_readout"
                )
            else:
                self.openclip_adapter = OpenCLIPFrozenCalibratorAdapter(
                    retrieval.brain.enc_eeg[0],
                    retrieval.brain.proj_eeg,
                    lora_rank=openclip_lora_rank,
                    native_residual_rank=openclip_residual_rank,
                    native_residual_depth=openclip_residual_depth,
                    residual_gate_init=openclip_residual_gate_init,
                    use_post_token_lora=placement == "post_token",
                )
                self.openclip_frozen_readout_source = "legacy_k_query_readout"
        elif readout_arch == "readout_lora":
            self.openclip_adapter = OpenCLIPReadoutLoRAAdapter(
                retrieval.brain.enc_eeg[0],
                retrieval.brain.proj_eeg,
                lora_rank=openclip_lora_rank,
                projection_lora_rank=openclip_projection_lora_rank,
                residual_lora_rank=openclip_residual_lora_rank,
                native_residual_rank=openclip_residual_rank,
                native_residual_depth=openclip_residual_depth,
                residual_gate_init=openclip_residual_gate_init,
                use_post_token_lora=placement == "post_token",
            )
        else:
            self.openclip_adapter = OpenCLIPTokenAdapter(
                retrieval.brain.enc_eeg[0],
                retrieval.brain.proj_eeg,
                lora_rank=openclip_lora_rank,
                residual_rank=openclip_residual_rank,
                residual_depth=openclip_residual_depth,
                residual_gate_init=openclip_residual_gate_init,
                use_post_token_lora=placement == "post_token",
            )
        transformer_layers = retrieval.brain.encoder.encoder.attn_layers
        if not transformer_layers:
            raise RuntimeError("BrainViT channel Transformer has no encoder layers")
        self.openclip_transformer_lora = (
            LastTransformerLayerLoRA(
                transformer_layers[-1], rank=openclip_lora_rank
            )
            if placement == "last_transformer"
            else None
        )
        self.openclip_high_trunk = (
            copy.deepcopy(retrieval.brain.encoder)
            if placement == "full_high_trunk"
            else None
        )
        self.openclip_anchor_transformer_lora = (
            LastTransformerLayerLoRA(
                transformer_layers[-1], rank=openclip_lora_rank
            )
            if readout_arch == "anchored_context_native"
            and placement == "last_transformer"
            else None
        )
        if self.openclip_anchor_transformer_lora is not None:
            self.openclip_anchor_transformer_lora.requires_grad_(False)
            self.openclip_anchor_transformer_lora.eval()
        if (
            readout_arch == "anchored_context_native"
            and placement == "full_high_trunk"
        ):
            raise ValueError(
                "anchored_context_native does not support full_high_trunk; "
                "the frozen anchor requires its independent last-layer LoRA"
            )
        vae_arch = str(vae_readout_arch).lower().replace("-", "_")
        if vae_arch not in {"posterior_grid", "frozen_atms"}:
            raise ValueError(
                "vae_readout_arch must be posterior_grid or frozen_atms, "
                f"got {vae_readout_arch!r}"
            )
        self.vae_readout_arch = vae_arch
        if vae_arch == "frozen_atms":
            self.vae_adapter = VAEFrozenATMSAdapter(
                calibrator_rank=vae_calibrator_rank,
                calibrator_depth=vae_calibrator_depth,
            )
        else:
            self.vae_adapter = VAEPosteriorGridAdapter(lora_rank=vae_lora_rank)

    def train(self, mode: bool = True):
        super().train(mode)
        # Recursive train() would otherwise activate dropout/random channel
        # reduction in the frozen retrieval trunk.
        self.retrieval.eval()
        if self.openclip_anchor_transformer_lora is not None:
            self.openclip_anchor_transformer_lora.eval()
        return self

    def _within_subject_montage_ids(
        self,
        subject_ids: Tensor | None,
    ) -> Tensor | None:
        """Resolve montage rows using the loaded retrieval checkpoint contract.

        Fresh checkpoints are zero-based end to end.  Historical within-EEG
        checkpoints set ``within_subject_one_based_ids`` on the retrieval model,
        whose resolver maps token rows 1..10 to montage rows 0..9.  Delegating
        here keeps reconstruction identical to the retrieval forward for both
        checkpoint families and avoids a second, drifting ID convention.
        """
        return self.retrieval._montage_subject_ids(subject_ids)

    def _context_tokens(
        self, eeg: Tensor, subject_ids: Tensor | None
    ) -> Tensor:
        eeg = self.retrieval.brain.input_time_shuffle(eeg)
        return self.retrieval.brain.encoder(
            eeg,
            None,
            subject_ids,
            montage_subject_ids=self._within_subject_montage_ids(subject_ids),
        )

    def _openclip_context_tokens(
        self, eeg: Tensor, subject_ids: Tensor | None
    ) -> Tensor:
        if self.openclip_high_trunk is not None:
            eeg = self.retrieval.brain.input_time_shuffle(eeg)
            return self.openclip_high_trunk(
                eeg,
                None,
                subject_ids,
                montage_subject_ids=self._within_subject_montage_ids(subject_ids),
            )
        return self._openclip_context_tokens_with_lora(
            eeg, subject_ids, self.openclip_transformer_lora
        )

    def _openclip_context_tokens_with_lora(
        self,
        eeg: Tensor,
        subject_ids: Tensor | None,
        transformer_lora: LastTransformerLayerLoRA | None,
    ) -> Tensor:
        if transformer_lora is None:
            return self._context_tokens(eeg, subject_ids)

        eeg = self.retrieval.brain.input_time_shuffle(eeg)
        channel_encoder = self.retrieval.brain.encoder
        electrode_ids = channel_encoder._electrode_ids(
            eeg.shape[1], eeg.device
        )
        tokens = channel_encoder.value_embedding(eeg)
        if channel_encoder.electrode_embedding is not None:
            tokens = tokens + channel_encoder.electrode_embedding.index_select(
                1, electrode_ids
            )
        if subject_ids is not None:
            subject_token = channel_encoder.subject_embedding(subject_ids)
            tokens = torch.cat((subject_token, tokens), dim=1)
        rotary_positions = channel_encoder._rotary_positions(
            electrode_ids,
            include_subject_token=subject_ids is not None,
            montage_subject_ids=self._within_subject_montage_ids(subject_ids),
        )
        tokens = channel_encoder.embedding_dropout(tokens)

        base_encoder = channel_encoder.encoder
        for layer in base_encoder.attn_layers[:-1]:
            tokens, _ = layer(
                tokens,
                attn_mask=None,
                tau=None,
                delta=None,
                rotary_positions=rotary_positions,
            )
        tokens = transformer_lora(
            tokens, rotary_positions=rotary_positions
        )
        if base_encoder.norm is not None:
            tokens = base_encoder.norm(tokens)
        return tokens

    def forward_retrieval(
        self, eeg: Tensor, subject_ids: Tensor | None
    ) -> tuple[Tensor, dict[str, Tensor]]:
        native_brain = self.retrieval.brain(
            eeg,
            subject_ids,
            montage_subject_ids=self._within_subject_montage_ids(subject_ids),
        )
        retrieval_brain = self.retrieval.forward_retrieval_brain(native_brain)
        return retrieval_brain, self.retrieval.forward_experts(retrieval_brain)

    def forward_openclip(
        self, eeg: Tensor, subject_ids: Tensor | None
    ) -> Tensor:
        # All channels plus the optional subject token are available directly
        # to the reconstruction-only readout.  In ``context_native`` mode no
        # retrieval resampler or fused-space projection lies on this path.
        tokens = self._openclip_context_tokens(eeg, subject_ids)
        if self.openclip_readout_arch == "anchored_context_native":
            anchor_tokens = self._openclip_context_tokens_with_lora(
                eeg, subject_ids, self.openclip_anchor_transformer_lora
            )
            return self.openclip_adapter(anchor_tokens, tokens)
        if self.openclip_frozen_readout_source == "canonical_sensor_readout":
            brain = self.retrieval.brain
            electrode_ids = brain.encoder._electrode_ids(
                eeg.shape[1], eeg.device
            )
            sensor_mask = eeg.abs().amax(dim=-1) > 0
            native_features = brain._readout(
                tokens,
                sensor_mask=sensor_mask,
                electrode_ids=electrode_ids,
                montage_subject_ids=self._within_subject_montage_ids(
                    subject_ids
                ),
            )
            return self.openclip_adapter(native_features)
        return self.openclip_adapter(tokens)

    def load_openclip_anchor_checkpoint(self, checkpoint: str) -> None:
        """Load only the frozen high-level anchor from a unified checkpoint."""
        if self.openclip_readout_arch != "anchored_context_native":
            raise RuntimeError(
                "OpenCLIP anchor checkpoints require anchored_context_native"
            )
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = payload.get("model", payload)
        adapter_prefix = "openclip_adapter."
        adapter_state = {
            name[len(adapter_prefix) :]: tensor
            for name, tensor in state.items()
            if name.startswith(adapter_prefix)
        }
        self.openclip_adapter.load_anchor_state_dict(adapter_state)
        lora_prefix = "openclip_transformer_lora."
        lora_state = {
            name[len(lora_prefix) :]: tensor
            for name, tensor in state.items()
            if name.startswith(lora_prefix)
        }
        if self.openclip_anchor_transformer_lora is None:
            if lora_state:
                raise RuntimeError(
                    "Anchor checkpoint has a Transformer LoRA but the requested "
                    "architecture does not"
                )
        else:
            if not lora_state:
                raise RuntimeError("Anchor checkpoint lacks Transformer LoRA state")
            self.openclip_anchor_transformer_lora.load_state_dict(
                lora_state, strict=True
            )
            self.openclip_anchor_transformer_lora.requires_grad_(False)
            self.openclip_anchor_transformer_lora.eval()

    def forward_vae(
        self, eeg: Tensor, subject_ids: Tensor | None
    ) -> Tensor:
        if self.vae_readout_arch == "frozen_atms":
            return self.vae_adapter(eeg, subject_ids)
        posterior_eeg = eeg[:, self.POSTERIOR_START :, :]
        tokens = self._context_tokens(posterior_eeg, subject_ids)
        if subject_ids is not None:
            tokens = tokens[:, 1:, :]
        return self.vae_adapter(tokens)

    def freeze_openclip_adapter(self) -> None:
        self.openclip_adapter.requires_grad_(False)
        self.openclip_adapter.eval()
        if self.openclip_transformer_lora is not None:
            self.openclip_transformer_lora.requires_grad_(False)
            self.openclip_transformer_lora.eval()
        if self.openclip_anchor_transformer_lora is not None:
            self.openclip_anchor_transformer_lora.requires_grad_(False)
            self.openclip_anchor_transformer_lora.eval()
        if self.openclip_high_trunk is not None:
            self.openclip_high_trunk.requires_grad_(False)
            self.openclip_high_trunk.eval()

    def freeze_vae_adapter(self) -> None:
        self.vae_adapter.requires_grad_(False)
        self.vae_adapter.eval()

    def parameter_report(self) -> dict[str, int]:
        modules = OrderedDict(
            retrieval=self.retrieval,
            openclip_adapter=self.openclip_adapter,
            openclip_transformer_lora=self.openclip_transformer_lora,
            openclip_anchor_transformer_lora=self.openclip_anchor_transformer_lora,
            openclip_high_trunk=self.openclip_high_trunk,
            vae_adapter=self.vae_adapter,
        )
        report = {
            name: sum(p.numel() for p in module.parameters())
            for name, module in modules.items()
            if module is not None
        }
        report["total"] = sum(p.numel() for p in self.parameters())
        report["trainable"] = sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )
        return report


__all__ = [
    "BrainViTTaskSpecificReconstruction",
    "LastTransformerLayerLoRA",
    "LinearLoRA",
    "OpenCLIPContextNativeAdapter",
    "OpenCLIPAnchoredContextNativeAdapter",
    "OpenCLIPFrozenFeatureCalibratorAdapter",
    "OpenCLIPTokenAdapter",
    "TokenLoRA",
    "VAEFrozenATMSAdapter",
    "VAEPosteriorGridAdapter",
]
