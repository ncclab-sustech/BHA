"""Controlled ATMS_v2 ablations for temporal and spatial interpretation.

Most variants retain the historical BHA token-selection semantics used by
the reproduced BHA baseline: when a subject token is prepended, the prefix
slice keeps it and drops the final EEG token. ``keep_subject_token`` is the
explicit correction requested for the legacy model: it keeps the subject token
and all EEG channel tokens, and sizes the downstream spatial encoder for C+1
tokens.

``keep_subject_token_resmlp`` keeps the same corrected Transformer tokens but
replaces the complete convolutional readout with a parameter-matched nonlinear
residual MLP.  It is intentionally global: after per-token normalization it
flattens the C x D grid, so it has no convolutional locality or weight sharing.

``keep_subject_token_axis_mixer`` is the structured MLP counterpart.  It keeps
the C x D grid through alternating residual token- and feature-mixing MLPs and
only flattens after a shared learned feature compression.

``keep_subject_token_axis_mixer_cls`` keeps the same axis-mixer trunk but uses
only the mixed subject token at index zero as the final CLS-style readout.

``keep_subject_token_direct_flatten`` removes the complete convolutional or
axis-mixer trunk: it flattens all corrected Transformer tokens directly and
applies the standard 1024-d residual projection head.

``keep_subject_token_cls_mean_concat`` concatenates the subject/CLS token with
the mean of every remaining EEG token, yielding a token-count-independent
500-d readout input before the standard residual projection head.

Input-time variants shuffle raw EEG before ``DataEmbedding_v2``.  Within one
trial every channel receives the same permutation, so simultaneous
cross-channel topographies are preserved while chronological order is broken.
"""

import math
import os
from typing import Dict, Optional, Type

import numpy as np
import torch
from torch import nn, Tensor

from bha.models.encoders.atms import (
    Config,
    FlattenHead,
    PatchEmbedding_v2,
    Proj_eeg_v2,
    iTransformer_v2,
)
from bha.losses.contrastive import ClipLoss
from bha.models.layers.embedding import SubjectEmbedding
from bha.models.layers.attention import (
    AttentionLayer,
    FullAttention,
)
from bha.models.layers.transformer import Encoder, EncoderLayer
from bha.data.eeg_montage import (
    MontageRoPE2D,
    THINGS_EEG2_SUBJECT_MONTAGE_XY,
)


class LegacyPrefixITransformerV2(iTransformer_v2):
    """Reproduce the prefix slice from the historical BHA checkpoint."""

    def forward(self, x_enc, x_mark_enc, subject_ids=None):
        enc_out = self.enc_embedding(x_enc, x_mark_enc, subject_ids)
        enc_out, _ = self.encoder(enc_out, attn_mask=None)
        return enc_out[:, : self.enc_in, :]


class KeepSubjectTokenITransformerV2(iTransformer_v2):
    """Keep the prepended subject token and every EEG channel token."""

    def forward(self, x_enc, x_mark_enc, subject_ids=None):
        if subject_ids is None:
            raise ValueError(
                "keep_subject_token requires subject_ids so DataEmbedding_v2 "
                "prepends the subject token"
            )
        enc_out = self.enc_embedding(x_enc, x_mark_enc, subject_ids)
        enc_out, _ = self.encoder(enc_out, attn_mask=None)
        expected_tokens = self.enc_in + 1
        if enc_out.shape[1] != expected_tokens:
            raise RuntimeError(
                "keep_subject_token expected one subject token plus all EEG "
                f"tokens ({expected_tokens} total), got {enc_out.shape[1]}"
            )
        return enc_out


class VariableChannelITransformerV2(nn.Module):
    """BHA channel Transformer with stable electrode IDs for variable C.

    This model has checkpoint shapes independent of the number of input
    channels.  A 63-channel input uses canonical electrode IDs 0..62; the
    established 17-channel posterior subset uses IDs 46..62.  During training
    a full input is randomly reduced to the posterior subset, so one checkpoint
    is explicitly optimized for both channel counts.
    """

    MAX_CHANNELS = 63
    VISUAL_CHANNEL_START = 46
    VISUAL_CHANNELS = 17

    TEMPORAL_POSITION_ENCODINGS = {
        "learned_linear",
        "sincos_init",
        "dct_init",
        "fixed_sincos",
        "fixed_dct",
    }

    def __init__(
        self,
        num_channels: int,
        sequence_length: int,
        num_subjects: int,
        train_visual_probability: float = 0.5,
        num_layers: int = 1,
        model_dim: Optional[int] = None,
        ff_dim: Optional[int] = None,
        num_heads: Optional[int] = None,
        private_adapter_rank: int = 0,
        private_adapter_scale: float = 1.0,
        electrode_position_encoding: str = "learned_id_plus_montage_rope_2d",
        temporal_position_encoding: str = "learned_linear",
    ) -> None:
        super().__init__()
        self.MAX_CHANNELS = int(num_channels)
        if self.MAX_CHANNELS <= 0:
            raise ValueError(f"num_channels must be positive, got {num_channels}")
        config = Config(enc_in=self.MAX_CHANNELS, seq_len=sequence_length)
        self.sequence_length = int(sequence_length)
        self.model_dim = int(model_dim or config.d_model)
        config.d_model = self.model_dim
        config.d_ff = int(ff_dim or max(config.d_ff, self.model_dim))
        config.n_heads = int(num_heads or config.n_heads)
        self.num_layers = int(num_layers)
        if self.num_layers <= 0:
            raise ValueError(
                f"Channel Transformer layer count must be positive, got {num_layers}"
            )
        self.train_visual_probability = float(train_visual_probability)
        if not 0.0 <= self.train_visual_probability <= 1.0:
            raise ValueError(
                "train_visual_probability must be in [0, 1], got "
                f"{self.train_visual_probability}"
            )
        if self.MAX_CHANNELS != 63 and self.train_visual_probability != 0.0:
            raise ValueError(
                "17/63 posterior-channel sampling is specific to THINGS-EEG2; "
                f"num_channels={self.MAX_CHANNELS} requires "
                "train_visual_probability=0"
            )

        temporal_encoding = str(temporal_position_encoding).strip().lower()
        if temporal_encoding not in self.TEMPORAL_POSITION_ENCODINGS:
            raise ValueError(
                "temporal_position_encoding must be one of "
                f"{sorted(self.TEMPORAL_POSITION_ENCODINGS)}, got "
                f"{temporal_position_encoding!r}"
            )
        self.temporal_position_encoding = temporal_encoding
        self.value_embedding = nn.Linear(self.sequence_length, config.d_model)
        self._initialise_temporal_position_basis()
        position_encoding = str(electrode_position_encoding).strip().lower()
        valid_position_encodings = {
            "learned_id",
            "montage_rope_2d",
            "learned_id_plus_montage_rope_2d",
        }
        if position_encoding not in valid_position_encodings:
            raise ValueError(
                "electrode_position_encoding must be one of "
                f"{sorted(valid_position_encodings)}, got "
                f"{electrode_position_encoding!r}"
            )
        self.electrode_position_encoding = position_encoding
        uses_learned_id = position_encoding in {
            "learned_id",
            "learned_id_plus_montage_rope_2d",
        }
        uses_montage_rope = position_encoding in {
            "montage_rope_2d",
            "learned_id_plus_montage_rope_2d",
        }
        if uses_learned_id:
            self.electrode_embedding = nn.Parameter(
                torch.zeros(1, self.MAX_CHANNELS, config.d_model)
            )
            nn.init.trunc_normal_(self.electrode_embedding, std=0.02)
        else:
            self.register_parameter("electrode_embedding", None)
        if uses_montage_rope:
            if self.MAX_CHANNELS == 63:
                montage_xy = THINGS_EEG2_SUBJECT_MONTAGE_XY.clone()
            elif self.MAX_CHANNELS == 271:
                from bha.data.meg_montage import things_meg_subject_montage_xy

                montage_xy = things_meg_subject_montage_xy().clone()
            else:
                raise ValueError(
                    "Montage RoPE is audited only for 63-channel THINGS-EEG2 "
                    f"and 271-channel THINGS-MEG, got {self.MAX_CHANNELS}"
                )
            self.register_buffer(
                "electrode_montage_xy",
                montage_xy,
                persistent=False,
            )
            rotary_embedding = MontageRoPE2D(
                head_dim=config.d_model // config.n_heads
            )
        else:
            rotary_embedding = None
        self.subject_embedding = SubjectEmbedding(
            num_subjects, config.d_model
        )
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(
                            False,
                            config.factor,
                            attention_dropout=config.dropout,
                            output_attention=config.output_attention,
                        ),
                        config.d_model,
                        config.n_heads,
                        rotary_embedding=rotary_embedding,
                    ),
                    config.d_model,
                    config.d_ff,
                    dropout=config.dropout,
                    activation=config.activation,
                )
                for _ in range(self.num_layers)
            ],
            norm_layer=nn.LayerNorm(config.d_model),
        )
        self.private_adapter_rank = int(private_adapter_rank)
        self.private_adapters = nn.ModuleList(
            [
                SubjectLowRankResidual(
                    num_subjects=num_subjects,
                    dim=config.d_model,
                    rank=self.private_adapter_rank,
                    scale=private_adapter_scale,
                )
                for _ in range(self.num_layers)
            ]
            if self.private_adapter_rank > 0
            else []
        )

    def _absolute_sincos_basis(self) -> Tensor:
        """Return a variance-matched absolute 1-D sinusoidal time basis.

        The returned matrix has the exact ``Linear(T,D).weight`` layout
        ``[D,T]``. Each row is L2-normalised to the expected row norm of
        PyTorch's default ``Linear`` initialisation, so this ablation changes
        temporal structure without changing the initial output scale.
        """
        positions = torch.arange(self.sequence_length, dtype=torch.float32)
        dimensions = torch.arange(self.model_dim, dtype=torch.float32)
        frequency_ids = torch.div(dimensions, 2, rounding_mode="floor")
        frequencies = torch.exp(
            -math.log(10_000.0) * (2.0 * frequency_ids / self.model_dim)
        )
        angles = positions[:, None] * frequencies[None, :]
        basis = torch.where(
            (dimensions.to(torch.long) % 2)[None, :] == 0,
            angles.sin(),
            angles.cos(),
        ).transpose(0, 1)
        target_norm = 1.0 / math.sqrt(3.0)
        return basis * (
            target_norm / basis.norm(dim=1, keepdim=True).clamp_min(1e-8)
        )

    def _absolute_dct_basis(self) -> Tensor:
        """Return a variance-matched DCT-II absolute time basis ``[D,T]``."""
        time = torch.arange(self.sequence_length, dtype=torch.float32) + 0.5
        frequencies = torch.arange(self.model_dim, dtype=torch.float32)
        basis = torch.cos(
            math.pi
            * frequencies[:, None]
            * time[None, :]
            / float(self.sequence_length)
        )
        basis[0] *= 1.0 / math.sqrt(float(self.sequence_length))
        if self.model_dim > 1:
            basis[1:] *= math.sqrt(2.0 / float(self.sequence_length))
        # Default Linear(T,D) rows have E[||w||_2] close to 1/sqrt(3).
        return basis / math.sqrt(3.0)

    def _initialise_temporal_position_basis(self) -> None:
        """Apply the requested full-wave absolute-time basis ablation.

        ``learned_linear`` is byte-for-byte the historical initialisation.
        The ``*_init`` modes remain fully learnable after structured
        initialisation. The ``fixed_*`` modes freeze only the T-by-D weight;
        the bias and the rest of BrainViT retain their historical training.
        """
        mode = self.temporal_position_encoding
        if mode == "learned_linear":
            return
        basis = (
            self._absolute_sincos_basis()
            if "sincos" in mode
            else self._absolute_dct_basis()
        )
        with torch.no_grad():
            self.value_embedding.weight.copy_(
                basis.to(dtype=self.value_embedding.weight.dtype)
            )
        if mode.startswith("fixed_"):
            self.value_embedding.weight.requires_grad_(False)

    def select_training_channels(self, x_enc: Tensor) -> Tensor:
        """Apply the 17/63 training mixture exactly once for dual-path runs."""
        if (
            self.training
            and x_enc.shape[1] == self.MAX_CHANNELS
            and torch.rand((), device=x_enc.device)
            < self.train_visual_probability
        ):
            return x_enc[:, self.VISUAL_CHANNEL_START :, :]
        return x_enc

    def _electrode_ids(
        self,
        channels: int,
        device: torch.device,
        channel_ids: Tensor | None = None,
    ) -> Tensor:
        if channel_ids is not None:
            ids = torch.as_tensor(
                channel_ids, device=device, dtype=torch.long
            )
            if ids.ndim != 1 or ids.numel() != channels:
                raise ValueError(
                    "channel_ids must be a shared [C] canonical-ID vector; "
                    f"expected {channels} entries, got {tuple(ids.shape)}"
                )
            if torch.any(ids < 0) or torch.any(ids >= self.MAX_CHANNELS):
                raise ValueError(
                    "channel_ids must be in canonical range "
                    f"[0, {self.MAX_CHANNELS - 1}]"
                )
            if torch.unique(ids).numel() != ids.numel():
                raise ValueError("channel_ids must not contain duplicates")
            return ids
        if channels == self.MAX_CHANNELS:
            return torch.arange(
                self.MAX_CHANNELS, device=device, dtype=torch.long
            )
        if self.MAX_CHANNELS == 63 and channels == self.VISUAL_CHANNELS:
            return torch.arange(
                self.VISUAL_CHANNEL_START,
                self.MAX_CHANNELS,
                device=device,
                dtype=torch.long,
            )
        raise ValueError(
            "VariableChannelITransformerV2 expected the configured full "
            f"channel count {self.MAX_CHANNELS}"
            + (" or the THINGS-EEG2 posterior count 17" if self.MAX_CHANNELS == 63 else "")
            + f", got {channels}"
        )

    def _rotary_positions(
        self,
        electrode_ids: Tensor,
        *,
        include_subject_token: bool,
        montage_subject_ids: Tensor | None = None,
    ) -> Tensor | None:
        if self.electrode_position_encoding not in {
            "montage_rope_2d",
            "learned_id_plus_montage_rope_2d",
        }:
            return None
        if montage_subject_ids is None:
            # Backward compatibility for direct model calls without metadata.
            # The public NEMAR XYZ rows are currently identical across all ten
            # subjects, so row zero is source-equivalent rather than guessed.
            positions = self.electrode_montage_xy[0].index_select(
                0, electrode_ids
            )
        else:
            montage_subject_ids = montage_subject_ids.to(
                device=electrode_ids.device, dtype=torch.long
            )
            if montage_subject_ids.ndim != 1:
                raise ValueError(
                    "montage_subject_ids must be [B], got "
                    f"{tuple(montage_subject_ids.shape)}"
                )
            if montage_subject_ids.numel() == 0:
                raise ValueError("montage_subject_ids must not be empty")
            lowest = int(montage_subject_ids.min().item())
            highest = int(montage_subject_ids.max().item())
            if lowest < 0 or highest >= self.electrode_montage_xy.shape[0]:
                raise ValueError(
                    "montage_subject_ids must use zero-based dataset montage "
                    f"rows 0..{self.electrode_montage_xy.shape[0] - 1}, "
                    f"got range {lowest}..{highest}"
                )
            positions = self.electrode_montage_xy.index_select(
                0, montage_subject_ids
            ).index_select(1, electrode_ids)
        if include_subject_token:
            # The subject token is not a scalp electrode.  A zero phase leaves
            # its Q/K unchanged while electrode pairs retain their true 2-D
            # relative phase offsets.
            if positions.ndim == 2:
                positions = torch.cat(
                    (positions.new_zeros(1, 2), positions), dim=0
                )
            else:
                positions = torch.cat(
                    (
                        positions.new_zeros(positions.shape[0], 1, 2),
                        positions,
                    ),
                    dim=1,
                )
        return positions

    def forward(
        self,
        x_enc,
        x_mark_enc=None,
        subject_ids=None,
        *,
        montage_subject_ids=None,
        apply_channel_subsampling: bool = True,
        channel_ids: Tensor | None = None,
        channel_mask: Tensor | None = None,
    ):
        del x_mark_enc
        if x_enc.ndim != 3 or x_enc.shape[-1] != self.sequence_length:
            raise ValueError(
                "Expected neural data [B, C, "
                f"{self.sequence_length}], got {tuple(x_enc.shape)}"
            )

        # Train one checkpoint for both entries in the 17/63 test matrix.
        if apply_channel_subsampling:
            x_enc = self.select_training_channels(x_enc)

        electrode_ids = self._electrode_ids(
            x_enc.shape[1], x_enc.device, channel_ids=channel_ids
        )
        if channel_mask is None:
            channel_mask = torch.ones(
                x_enc.shape[:2], device=x_enc.device, dtype=torch.bool
            )
        else:
            channel_mask = channel_mask.to(
                device=x_enc.device, dtype=torch.bool
            )
            if tuple(channel_mask.shape) != tuple(x_enc.shape[:2]):
                raise ValueError(
                    "channel_mask must match [B,C]; expected "
                    f"{tuple(x_enc.shape[:2])}, got {tuple(channel_mask.shape)}"
                )
        if not bool(channel_mask.any(dim=1).all()):
            raise ValueError("Every sample must contain at least one valid channel")
        tokens = self.value_embedding(x_enc)
        if self.electrode_embedding is not None:
            tokens = tokens + self.electrode_embedding.index_select(
                1, electrode_ids
            )
        # Strict LOSO passes subject_ids=None: do not expose a held-out or
        # untrained subject embedding.  Learned resampler queries provide the
        # fixed global readout tokens, so no replacement CLS token is needed.
        if subject_ids is not None:
            subject_token = self.subject_embedding(subject_ids)
            tokens = torch.cat((subject_token, tokens), dim=1)
            token_mask = torch.cat(
                (
                    torch.ones(
                        channel_mask.shape[0], 1,
                        device=channel_mask.device,
                        dtype=torch.bool,
                    ),
                    channel_mask,
                ),
                dim=1,
            )
        else:
            token_mask = channel_mask
        if montage_subject_ids is None:
            montage_subject_ids = subject_ids
        rotary_positions = self._rotary_positions(
            electrode_ids,
            include_subject_token=subject_ids is not None,
            montage_subject_ids=montage_subject_ids,
        )
        tokens = self.embedding_dropout(tokens)
        tokens = tokens * token_mask.unsqueeze(-1).to(tokens.dtype)
        # Broadcast over heads and query positions; False keys receive no
        # attention mass.  Missing query rows are zeroed again after encoding.
        attention_mask = (~token_mask)[:, None, None, :]
        if self.private_adapter_rank > 0:
            for layer, adapter in zip(
                self.encoder.attn_layers, self.private_adapters
            ):
                tokens, _ = layer(
                    tokens,
                    attn_mask=attention_mask,
                    rotary_positions=rotary_positions,
                )
                tokens = adapter(tokens, subject_ids)
            if self.encoder.norm is not None:
                tokens = self.encoder.norm(tokens)
        else:
            tokens, _ = self.encoder(
                tokens,
                attn_mask=attention_mask,
                rotary_positions=rotary_positions,
            )
        tokens = tokens * token_mask.unsqueeze(-1).to(tokens.dtype)
        return tokens


class SubjectLowRankResidual(nn.Module):
    """A private low-rank residual selected by a known training subject.

    ``subject_ids=None`` is the strict shared path and returns the input
    unchanged.  The low-rank update is zero at initialization because the up
    factors are initialized to zero.  Consequently C/D start from exactly the
    same shared function as A/B for a given width.
    """

    def __init__(
        self,
        num_subjects: int,
        dim: int,
        rank: int,
        scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_subjects = int(num_subjects)
        self.dim = int(dim)
        self.rank = int(rank)
        if self.rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")
        self.scale = float(scale) / float(self.rank)
        self.down = nn.Parameter(
            torch.empty(self.num_subjects, self.dim, self.rank)
        )
        self.up = nn.Parameter(
            torch.zeros(self.num_subjects, self.rank, self.dim)
        )
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

    def forward(self, x: Tensor, subject_ids: Optional[Tensor]) -> Tensor:
        if subject_ids is None:
            return x
        ids = subject_ids.to(device=x.device, dtype=torch.long)
        if torch.any(ids < 0) or torch.any(ids >= self.num_subjects):
            raise ValueError(
                "Private adapters require zero-based known subject IDs in "
                f"[0, {self.num_subjects - 1}]"
            )
        down = self.down.index_select(0, ids)
        up = self.up.index_select(0, ids)
        update = torch.einsum("b...d,bdr->b...r", x, down)
        update = torch.einsum("b...r,brd->b...d", update, up)
        return x + self.scale * update


class LearnedQueryResamplerV2(nn.Module):
    """Compress a variable token set into K fixed learned latent tokens."""

    def __init__(
        self,
        num_queries: int,
        feature_dim: int = 250,
        num_heads: int = 5,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.num_queries = int(num_queries)
        self.feature_dim = int(feature_dim)
        if self.num_queries <= 0:
            raise ValueError(
                f"num_queries must be positive, got {self.num_queries}"
            )
        if self.feature_dim % int(num_heads) != 0:
            raise ValueError(
                f"feature_dim={feature_dim} is not divisible by heads={num_heads}"
            )
        self.queries = nn.Parameter(
            torch.zeros(1, self.num_queries, self.feature_dim)
        )
        nn.init.trunc_normal_(self.queries, std=0.02)
        self.query_norm = nn.LayerNorm(self.feature_dim)
        self.context_norm = nn.LayerNorm(self.feature_dim)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=self.feature_dim,
            num_heads=int(num_heads),
            dropout=dropout,
            batch_first=True,
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.feed_forward = _ResidualMLPBlock(
            dim=self.feature_dim,
            hidden_dim=2 * self.feature_dim,
            dropout=dropout,
        )
        self.output_norm = nn.LayerNorm(self.feature_dim)

    def forward(self, context: Tensor) -> Tensor:
        if context.ndim != 3 or context.shape[-1] != self.feature_dim:
            raise ValueError(
                "LearnedQueryResamplerV2 expected [B, N, "
                f"{self.feature_dim}], got {tuple(context.shape)}"
            )
        queries = self.queries.expand(context.shape[0], -1, -1)
        update, _ = self.cross_attention(
            self.query_norm(queries),
            self.context_norm(context),
            self.context_norm(context),
            need_weights=False,
        )
        latents = queries + self.attention_dropout(update)
        latents = self.feed_forward(latents)
        return self.output_norm(latents)


class SpatialOnlyPatchEmbeddingV2(PatchEmbedding_v2):
    """Replace four latent-axis temporal branches with a pointwise projection."""

    def __init__(self, emb_size: int = 40, num_channels: int = 63):
        super().__init__(emb_size=emb_size, num_channels=num_channels)
        total_branch_channels = self._BRANCH_CH * 4
        self.temporal_branches = nn.ModuleList(
            [nn.Conv2d(1, total_branch_channels, kernel_size=1, bias=False)]
        )


class _ResidualMLPBlock(nn.Module):
    """Pre-norm residual MLP block operating on the final feature axis."""

    def __init__(self, dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.mlp(self.norm(x))


class ResidualMLPReadoutV2(nn.Module):
    """Global nonlinear MLP replacement for the complete Conv2d readout.

    With 18 tokens, feature_dim=250, bottleneck_dim=240 and output_dim=1024,
    this module has approximately the same number of trainable parameters as
    SpatialOnlyPatchEmbeddingV2 + Proj_eeg_v2.  Unlike that baseline, it has no
    local electrode windows, convolutional weight sharing, or fixed 250->36
    pooling.
    """

    def __init__(
        self,
        num_tokens: int,
        feature_dim: int,
        output_dim: int,
        bottleneck_dim: int = 240,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.num_tokens = int(num_tokens)
        self.feature_dim = int(feature_dim)
        self.input_norm = nn.LayerNorm(self.feature_dim)
        self.input_projection = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(
                self.num_tokens * self.feature_dim,
                bottleneck_dim,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.bottleneck_block = _ResidualMLPBlock(
            bottleneck_dim,
            hidden_dim=2 * bottleneck_dim,
            dropout=dropout,
        )
        self.output_projection = nn.Linear(bottleneck_dim, output_dim)
        # Match the nonlinear residual refinement used by Proj_eeg_v2.
        self.output_residual = nn.Sequential(
            nn.GELU(),
            nn.Linear(output_dim, output_dim),
            nn.Dropout(dropout),
        )
        self.output_norm = nn.LayerNorm(output_dim)

    def forward(self, x: Tensor) -> Tensor:
        expected = (self.num_tokens, self.feature_dim)
        if x.ndim != 3 or tuple(x.shape[1:]) != expected:
            raise ValueError(
                "ResidualMLPReadoutV2 expected Transformer output "
                f"[B, {expected[0]}, {expected[1]}], got {tuple(x.shape)}"
            )
        x = self.input_projection(self.input_norm(x))
        x = self.bottleneck_block(x)
        x = self.output_projection(x)
        x = x + self.output_residual(x)
        return self.output_norm(x)


class _AxisMixerBlock(nn.Module):
    """Residual MLP mixing along tokens and features in separate steps."""

    def __init__(
        self,
        num_tokens: int,
        feature_dim: int,
        token_hidden_dim: int,
        feature_hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.token_norm = nn.LayerNorm(num_tokens)
        self.token_mlp = nn.Sequential(
            nn.Linear(num_tokens, token_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_hidden_dim, num_tokens),
            nn.Dropout(dropout),
        )
        self.feature_norm = nn.LayerNorm(feature_dim)
        self.feature_mlp = nn.Sequential(
            nn.Linear(feature_dim, feature_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_hidden_dim, feature_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        # Token mixing is shared by all D features.
        token_view = x.transpose(1, 2)
        token_view = token_view + self.token_mlp(
            self.token_norm(token_view)
        )
        x = token_view.transpose(1, 2)
        # Feature mixing is shared by all C tokens.
        return x + self.feature_mlp(self.feature_norm(x))


class AxisWiseResidualMLPMixerV2(nn.Module):
    """Preserve the complete token-feature grid after axis-wise mixing.

    This is the feature-preserving prefix of
    :class:`AxisWiseResidualMLPReadoutV2`: the same residual token/feature
    mixer blocks and final feature normalization are applied, but no feature
    compression, flattening, or output projection follows.  It is intended
    for controlled experiments that place a K-query resampler after the
    sensor-grid mixer.
    """

    def __init__(
        self,
        num_tokens: int,
        feature_dim: int,
        depth: int = 3,
        token_hidden_dim: int = 72,
        feature_hidden_dim: int = 570,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.num_tokens = int(num_tokens)
        self.feature_dim = int(feature_dim)
        self.blocks = nn.ModuleList(
            [
                _AxisMixerBlock(
                    num_tokens=self.num_tokens,
                    feature_dim=self.feature_dim,
                    token_hidden_dim=token_hidden_dim,
                    feature_hidden_dim=feature_hidden_dim,
                    dropout=dropout,
                )
                for _ in range(int(depth))
            ]
        )
        self.final_feature_norm = nn.LayerNorm(self.feature_dim)

    def forward(self, x: Tensor) -> Tensor:
        expected = (self.num_tokens, self.feature_dim)
        if x.ndim != 3 or tuple(x.shape[1:]) != expected:
            raise ValueError(
                "AxisWiseResidualMLPMixerV2 expected Transformer output "
                f"[B, {expected[0]}, {expected[1]}], got {tuple(x.shape)}"
            )
        for block in self.blocks:
            x = block(x)
        return self.final_feature_norm(x)


class AxisWiseResidualMLPReadoutV2(nn.Module):
    """Structured all-MLP replacement that preserves the C x D grid.

    Three axis-mixer blocks operate on [B, C, D] without flattening.  A shared
    learned D->36 compression is applied per token only after axis mixing; the
    resulting grid is then flattened for the final 1024-d projection.
    """

    def __init__(
        self,
        num_tokens: int,
        feature_dim: int,
        output_dim: int,
        depth: int = 3,
        token_hidden_dim: int = 72,
        feature_hidden_dim: int = 570,
        compressed_dim: int = 36,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.num_tokens = int(num_tokens)
        self.feature_dim = int(feature_dim)
        self.blocks = nn.ModuleList(
            [
                _AxisMixerBlock(
                    num_tokens=self.num_tokens,
                    feature_dim=self.feature_dim,
                    token_hidden_dim=token_hidden_dim,
                    feature_hidden_dim=feature_hidden_dim,
                    dropout=dropout,
                )
                for _ in range(int(depth))
            ]
        )
        self.final_feature_norm = nn.LayerNorm(self.feature_dim)
        self.feature_compression = nn.Sequential(
            nn.Linear(self.feature_dim, compressed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.output_projection = nn.Linear(
            self.num_tokens * compressed_dim,
            output_dim,
        )
        self.output_residual = nn.Sequential(
            nn.GELU(),
            nn.Linear(output_dim, output_dim),
            nn.Dropout(dropout),
        )
        self.output_norm = nn.LayerNorm(output_dim)

    def forward(self, x: Tensor) -> Tensor:
        expected = (self.num_tokens, self.feature_dim)
        if x.ndim != 3 or tuple(x.shape[1:]) != expected:
            raise ValueError(
                "AxisWiseResidualMLPReadoutV2 expected Transformer output "
                f"[B, {expected[0]}, {expected[1]}], got {tuple(x.shape)}"
            )
        for block in self.blocks:
            x = block(x)
        x = self.feature_compression(self.final_feature_norm(x))
        x = self.output_projection(x.flatten(start_dim=1))
        x = x + self.output_residual(x)
        return self.output_norm(x)


class AxisWiseCLSResidualMLPReadoutV2(nn.Module):
    """Axis-wise mixer followed by a parameter-matched CLS-only head.

    The first input token is the prepended learnable subject token.  All tokens
    interact inside every mixer block, but only token zero is passed to the
    final projection.  The 250->528->1024 CLS head makes the total readout size
    nearly identical to the full-token AxisWiseResidualMLPReadoutV2.
    """

    def __init__(
        self,
        num_tokens: int,
        feature_dim: int,
        output_dim: int,
        depth: int = 3,
        token_hidden_dim: int = 72,
        feature_hidden_dim: int = 570,
        cls_hidden_dim: int = 528,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.num_tokens = int(num_tokens)
        self.feature_dim = int(feature_dim)
        self.blocks = nn.ModuleList(
            [
                _AxisMixerBlock(
                    num_tokens=self.num_tokens,
                    feature_dim=self.feature_dim,
                    token_hidden_dim=token_hidden_dim,
                    feature_hidden_dim=feature_hidden_dim,
                    dropout=dropout,
                )
                for _ in range(int(depth))
            ]
        )
        self.cls_norm = nn.LayerNorm(self.feature_dim)
        self.cls_projection = nn.Sequential(
            nn.Linear(self.feature_dim, cls_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(cls_hidden_dim, output_dim),
        )
        self.output_residual = nn.Sequential(
            nn.GELU(),
            nn.Linear(output_dim, output_dim),
            nn.Dropout(dropout),
        )
        self.output_norm = nn.LayerNorm(output_dim)

    def forward(self, x: Tensor) -> Tensor:
        expected = (self.num_tokens, self.feature_dim)
        if x.ndim != 3 or tuple(x.shape[1:]) != expected:
            raise ValueError(
                "AxisWiseCLSResidualMLPReadoutV2 expected Transformer output "
                f"[B, {expected[0]}, {expected[1]}], got {tuple(x.shape)}"
            )
        for block in self.blocks:
            x = block(x)
        x = self.cls_projection(self.cls_norm(x[:, 0, :]))
        x = x + self.output_residual(x)
        return self.output_norm(x)


class CLSMeanConcatV2(nn.Module):
    """Concatenate token zero with the mean of all remaining tokens."""

    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[-1] != self.feature_dim:
            raise ValueError(
                "CLSMeanConcatV2 expected [B, N, "
                f"{self.feature_dim}], got {tuple(x.shape)}"
            )
        if x.shape[1] < 2:
            raise ValueError(
                "CLSMeanConcatV2 requires one CLS token and at least one "
                f"patch token, got {x.shape[1]} total token(s)"
            )
        cls_token = x[:, 0, :]
        patch_mean = x[:, 1:, :].mean(dim=1)
        return torch.cat((cls_token, patch_mean), dim=-1)


class _ChannelMean(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.mean(dim=2, keepdim=True)


class TemporalOnlyPatchEmbeddingV2(PatchEmbedding_v2):
    """Keep temporal branches but replace learned spatial mixing with a mean."""

    def __init__(self, emb_size: int = 40, num_channels: int = 63):
        super().__init__(emb_size=emb_size, num_channels=num_channels)
        total_branch_channels = self._BRANCH_CH * 4
        self.spatial1 = _ChannelMean()
        self.spatial2 = nn.Sequential(
            nn.Conv2d(
                total_branch_channels, emb_size, kernel_size=1, bias=False
            ),
            nn.BatchNorm2d(emb_size),
            nn.ELU(),
        )


class LatentPermutePatchEmbeddingV2(PatchEmbedding_v2):
    """Apply a fixed random latent-axis permutation before all convolutions."""

    def __init__(
        self,
        emb_size: int = 40,
        num_channels: int = 63,
        permutation_seed: int = 2026,
    ):
        super().__init__(emb_size=emb_size, num_channels=num_channels)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(permutation_seed))
        self.register_buffer(
            "latent_permutation",
            torch.randperm(250, generator=generator),
            persistent=True,
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-1] != self.latent_permutation.numel():
            raise ValueError(
                "latent-permute ATMS_v2 expects a 250-d Transformer output, "
                f"got {tuple(x.shape)}"
            )
        return super().forward(x.index_select(-1, self.latent_permutation))


class InputTimeShuffle(nn.Module):
    """Shuffle raw EEG time points without changing channel correspondence.

    ``fixed`` uses one global permutation for every example.  ``per_sample``
    uses a bank of different permutations indexed by row within the current
    batch.  Since the training loader shuffles examples, a trial normally sees
    different permutations across epochs, preventing the encoder from learning
    one global inverse.  The bank is persistent so checkpoint evaluation is
    deterministic, and it also makes GradCache re-forwards identical.
    """

    def __init__(
        self,
        sequence_length: int,
        mode: str,
        permutation_seed: int = 2026,
        max_batch_size: int = 2048,
    ) -> None:
        super().__init__()
        self.sequence_length = int(sequence_length)
        self.mode = str(mode).strip().lower()
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(permutation_seed))

        if self.mode == "fixed":
            self.register_buffer(
                "time_permutation",
                torch.randperm(self.sequence_length, generator=generator),
                persistent=True,
            )
        elif self.mode == "per_sample":
            if max_batch_size <= 0:
                raise ValueError(
                    f"max_batch_size must be positive, got {max_batch_size}"
                )
            self.register_buffer(
                "time_permutation_bank",
                torch.stack(
                    [
                        torch.randperm(
                            self.sequence_length, generator=generator
                        )
                        for _ in range(int(max_batch_size))
                    ],
                    dim=0,
                ),
                persistent=True,
            )
        else:
            raise ValueError(
                "InputTimeShuffle mode must be 'fixed' or 'per_sample', "
                f"got {mode!r}"
            )

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[-1] != self.sequence_length:
            raise ValueError(
                "Input-time ATMS_v2 shuffle expects [B, C, T] with "
                f"T={self.sequence_length}, got {tuple(x.shape)}"
            )
        if self.mode == "fixed":
            return x.index_select(-1, self.time_permutation)

        batch, channels, _ = x.shape
        if batch > self.time_permutation_bank.shape[0]:
            raise ValueError(
                "Input-time per-sample shuffle batch exceeds its deterministic "
                f"bank: batch={batch}, bank={self.time_permutation_bank.shape[0]}"
            )
        indices = self.time_permutation_bank[:batch].unsqueeze(1).expand(
            batch, channels, self.sequence_length
        )
        return x.gather(-1, indices)


_PATCH_VARIANTS: Dict[str, Type[PatchEmbedding_v2]] = {
    "spatial_only": SpatialOnlyPatchEmbeddingV2,
    "keep_subject_token_spatial_only": SpatialOnlyPatchEmbeddingV2,
    "temporal_only": TemporalOnlyPatchEmbeddingV2,
    "latent_permute": LatentPermutePatchEmbeddingV2,
}

_INPUT_TIME_VARIANTS = {
    "input_time_permute_fixed": "fixed",
    "input_time_shuffle_per_sample": "per_sample",
}

_TOKEN_SELECTION_VARIANTS = {
    "keep_subject_token",
    "keep_subject_token_spatial_only",
    "keep_subject_token_resmlp",
    "keep_subject_token_axis_mixer",
    "keep_subject_token_axis_mixer_cls",
    "keep_subject_token_direct_flatten",
    "keep_subject_token_cls_mean_concat",
}

_RESIDUAL_MLP_VARIANTS = {"keep_subject_token_resmlp"}
_AXIS_MIXER_VARIANTS = {"keep_subject_token_axis_mixer"}
_AXIS_MIXER_CLS_VARIANTS = {"keep_subject_token_axis_mixer_cls"}
_DIRECT_FLATTEN_VARIANTS = {"keep_subject_token_direct_flatten"}
_CLS_MEAN_CONCAT_VARIANTS = {"keep_subject_token_cls_mean_concat"}
_LATENT_RESAMPLER_VARIANTS = {"variable_channel_latent_resampler"}


class ATMSv2Ablation(nn.Module):
    """ATMS_v2 with one controlled input- or post-Transformer ablation."""

    def __init__(
        self,
        variant: str,
        num_channels: int = 63,
        sequence_length: int = 250,
        num_subjects: int = 10,
        num_latents: int = 1024,
        use_softplus_temp: bool = False,
        info_bottleneck: bool = False,
        fwd_weight: float = 0.5,
        resampler_k: Optional[int] = None,
        resampler_train_visual_probability: Optional[float] = None,
        resampler_transformer_layers: int = 1,
        resampler_model_dim: Optional[int] = None,
        resampler_ff_dim: Optional[int] = None,
        resampler_num_heads: Optional[int] = None,
        resampler_private_rank: int = 0,
        resampler_private_scale: float = 1.0,
        resampler_electrode_position_encoding: str = (
            "learned_id_plus_montage_rope_2d"
        ),
        resampler_temporal_position_encoding: str = "learned_linear",
    ) -> None:
        super().__init__()
        variant = str(variant).strip().lower()
        valid_variants = sorted(
            set(_PATCH_VARIANTS)
            | set(_INPUT_TIME_VARIANTS)
            | _TOKEN_SELECTION_VARIANTS
            | _LATENT_RESAMPLER_VARIANTS
        )
        if variant not in valid_variants:
            raise ValueError(
                f"Unknown ATMS_v2 ablation {variant!r}; "
                f"choose from {valid_variants}"
            )
        self.variant = variant
        self.num_channels = int(num_channels)

        config = Config(enc_in=num_channels, seq_len=sequence_length)
        if variant in _LATENT_RESAMPLER_VARIANTS:
            self.resampler_k = int(
                resampler_k
                if resampler_k is not None
                else os.environ.get("ATMS_RESAMPLER_K", "8")
            )
            train_visual_probability = float(
                resampler_train_visual_probability
                if resampler_train_visual_probability is not None
                else os.environ.get(
                    "ATMS_RESAMPLER_TRAIN_VISUAL_PROBABILITY", "0.5"
                )
            )
            self.encoder = VariableChannelITransformerV2(
                num_channels=num_channels,
                sequence_length=sequence_length,
                num_subjects=num_subjects,
                train_visual_probability=train_visual_probability,
                num_layers=resampler_transformer_layers,
                model_dim=resampler_model_dim,
                ff_dim=resampler_ff_dim,
                num_heads=resampler_num_heads,
                private_adapter_rank=resampler_private_rank,
                private_adapter_scale=resampler_private_scale,
                electrode_position_encoding=(
                    resampler_electrode_position_encoding
                ),
                temporal_position_encoding=(
                    resampler_temporal_position_encoding
                ),
            )
        else:
            encoder_cls = (
                KeepSubjectTokenITransformerV2
                if variant in _TOKEN_SELECTION_VARIANTS
                else LegacyPrefixITransformerV2
            )
            self.encoder = encoder_cls(
                config, num_subjects=num_subjects
            )
        downstream_tokens = (
            num_channels + 1
            if variant in _TOKEN_SELECTION_VARIANTS
            else num_channels
        )
        self.input_time_shuffle = (
            InputTimeShuffle(
                sequence_length=sequence_length,
                mode=_INPUT_TIME_VARIANTS[variant],
            )
            if variant in _INPUT_TIME_VARIANTS
            else nn.Identity()
        )
        if variant in _LATENT_RESAMPLER_VARIANTS:
            if info_bottleneck:
                raise ValueError(
                    "variable_channel_latent_resampler does not support "
                    "info_bottleneck=True"
                )
            resampler_feature_dim = self.encoder.model_dim
            resampler_heads = 5 if resampler_feature_dim == 250 else 8
            if resampler_feature_dim % resampler_heads != 0:
                resampler_heads = 4
            self.enc_eeg = nn.Sequential(
                LearnedQueryResamplerV2(
                    num_queries=self.resampler_k,
                    feature_dim=resampler_feature_dim,
                    num_heads=resampler_heads,
                ),
                FlattenHead(),
            )
            self.proj_eeg = Proj_eeg_v2(
                embedding_dim=self.resampler_k * resampler_feature_dim,
                proj_dim=num_latents,
                info_bottleneck=False,
            )
        elif variant in _CLS_MEAN_CONCAT_VARIANTS:
            self.enc_eeg = CLSMeanConcatV2(feature_dim=sequence_length)
            self.proj_eeg = Proj_eeg_v2(
                embedding_dim=2 * sequence_length,
                proj_dim=num_latents,
                info_bottleneck=info_bottleneck,
            )
        elif variant in _DIRECT_FLATTEN_VARIANTS:
            self.enc_eeg = FlattenHead()
            self.proj_eeg = Proj_eeg_v2(
                embedding_dim=downstream_tokens * sequence_length,
                proj_dim=num_latents,
                info_bottleneck=info_bottleneck,
            )
        elif variant in _AXIS_MIXER_CLS_VARIANTS:
            if info_bottleneck:
                raise ValueError(
                    "keep_subject_token_axis_mixer_cls does not support "
                    "info_bottleneck=True"
                )
            self.enc_eeg = nn.Identity()
            self.proj_eeg = AxisWiseCLSResidualMLPReadoutV2(
                num_tokens=downstream_tokens,
                feature_dim=sequence_length,
                output_dim=num_latents,
            )
        elif variant in _AXIS_MIXER_VARIANTS:
            if info_bottleneck:
                raise ValueError(
                    "keep_subject_token_axis_mixer does not support "
                    "info_bottleneck=True"
                )
            self.enc_eeg = nn.Identity()
            self.proj_eeg = AxisWiseResidualMLPReadoutV2(
                num_tokens=downstream_tokens,
                feature_dim=sequence_length,
                output_dim=num_latents,
            )
        elif variant in _RESIDUAL_MLP_VARIANTS:
            if info_bottleneck:
                raise ValueError(
                    "keep_subject_token_resmlp does not support "
                    "info_bottleneck=True"
                )
            self.enc_eeg = nn.Identity()
            self.proj_eeg = ResidualMLPReadoutV2(
                num_tokens=downstream_tokens,
                feature_dim=sequence_length,
                output_dim=num_latents,
            )
        else:
            patch_embedding_cls = _PATCH_VARIANTS.get(
                variant, PatchEmbedding_v2
            )
            patch_embedding = patch_embedding_cls(
                emb_size=40, num_channels=downstream_tokens
            )
            self.enc_eeg = nn.Sequential(patch_embedding, FlattenHead())
            self.proj_eeg = Proj_eeg_v2(
                embedding_dim=PatchEmbedding_v2._T_BINS * 40,
                proj_dim=num_latents,
                info_bottleneck=info_bottleneck,
            )
        self.logit_scale = nn.Parameter(
            torch.ones([]) * np.log(1 / 0.07)
        )
        self.use_softplus_temp = bool(use_softplus_temp)
        self.loss_func = ClipLoss(fwd_weight=fwd_weight)

    def get_logit_scale(self):
        if self.use_softplus_temp:
            return torch.nn.functional.softplus(self.logit_scale)
        return self.logit_scale.exp()

    def forward(self, x, subject_ids, lora_pairs=None):
        del lora_pairs
        x = self.input_time_shuffle(x)
        x = self.encoder(x, None, subject_ids)
        return self.proj_eeg(self.enc_eeg(x))
