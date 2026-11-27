"""Strong-default reconstruction heads for unified THINGS-MEG BrainViT.

The retrieval encoder remains byte-for-byte frozen.  The promoted high branch
matches the restored EEG default: a task-local LoRA inside the final channel
Transformer, followed by the frozen native canonical-ATMS readout and a small
1024-D calibrator.  The low branch retains the complete-sensor canonical MEG
feature, then trains a coarse VAE head and a sensor-token-conditioned latent
pyramid with an explicit coarse/Phase-A/Phase-B schedule.
"""

from __future__ import annotations

from bha.checkpoint_io import load_checkpoint
import copy
from pathlib import Path

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from bha.data import nsd as nsd_mode
from bha.data import tvsd as tvsd_mode
from bha.models.encoders.brain_vit import BrainViT
from bha.models.retrieval.group_moe import ResidualMLPBlock
from bha.models.reconstruction.task_adapters import (
    LastTransformerLayerLoRA,
    OpenCLIPContextNativeAdapter,
    OpenCLIPFrozenFeatureCalibratorAdapter,
)
from bha.models.reconstruction.latent_pyramid import EEGConditionedLatentPyramid, PyramidOutput


class CanonicalVectorVAEAdapter(nn.Module):
    """Map the complete canonical-ATMS vector to a 4x16x16 VAE mean."""

    def __init__(
        self,
        width: int = 1024,
        hidden_rank: int = 1024,
        residual_depth: int = 2,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.projection = nn.Linear(width, width)
        self.blocks = nn.ModuleList(
            ResidualMLPBlock(width, hidden_rank, dropout=0.1)
            for _ in range(residual_depth)
        )
        for block in self.blocks:
            block.gate.data.fill_(0.01)

    def forward(self, canonical_feature: Tensor) -> Tensor:
        if canonical_feature.ndim != 2 or canonical_feature.shape[1] != 1024:
            raise ValueError(
                "CanonicalVectorVAEAdapter expects [B,1024], got "
                f"{tuple(canonical_feature.shape)}"
            )
        value = self.projection(self.norm(canonical_feature))
        for block in self.blocks:
            value = block(value)
        return value


class MEGBrainViTReconstruction(nn.Module):
    """Frozen canonical BrainViT with independent high/low reconstruction heads."""

    def __init__(
        self,
        brain: BrainViT,
        *,
        openclip_readout_arch: str = "frozen_calibrator",
        openclip_lora_placement: str = "last_transformer",
        openclip_queries: int = 16,
        openclip_lora_rank: int = 64,
        openclip_residual_rank: int = 256,
        openclip_residual_depth: int = 2,
        vae_hidden_rank: int = 1024,
        vae_residual_depth: int = 2,
        pyramid_hidden_channels: int = 64,
        pyramid_attention_heads: int = 4,
    ) -> None:
        super().__init__()
        # --dataset nsd: the frozen BrainViT sees the C_tok x T_tok grid of the frozen
        # subject-specific voxel adapter (128 x 32) instead of 271 MEG sensors.
        # --dataset tvsd: it has the per-subject Utah-array channel count
        # (960/1024).  Every sensor-token dimension below follows that count.
        # Hyperparameters are unchanged.
        self.nsd = nsd_mode.is_nsd()
        if not self.nsd and not tvsd_mode.is_tvsd() and int(brain.num_channels) != 271:
            raise ValueError("MEG reconstruction requires a 271-sensor BrainViT")
        if self.nsd and getattr(brain, "nsd_input_adapter", None) is None:
            raise ValueError("NSD reconstruction requires the voxel-adapter BrainViT")
        self.num_sensor_tokens = int(brain.num_channels)
        self.brain = brain
        self.brain.requires_grad_(False).eval()
        self.openclip_readout_arch = str(openclip_readout_arch).lower().replace(
            "-", "_"
        )
        self.openclip_lora_placement = str(
            openclip_lora_placement
        ).lower().replace("-", "_")
        if self.openclip_readout_arch not in {
            "frozen_calibrator", "context_native"
        }:
            raise ValueError(
                "MEG OpenCLIP readout must be frozen_calibrator or "
                f"context_native, got {openclip_readout_arch!r}"
            )
        if self.openclip_readout_arch == "frozen_calibrator":
            if self.openclip_lora_placement != "last_transformer":
                raise ValueError(
                    "MEG frozen_calibrator requires last_transformer LoRA"
                )
            if brain.sensor_readout is None or not brain.variable_sensor_readout:
                raise ValueError(
                    "MEG frozen_calibrator requires the canonical variable-sensor "
                    "readout"
                )
            self.openclip_adapter = OpenCLIPFrozenFeatureCalibratorAdapter(
                output_dim=1024,
                native_residual_rank=openclip_residual_rank,
                native_residual_depth=openclip_residual_depth,
                residual_gate_init=0.01,
            )
            layers = brain.encoder.encoder.attn_layers
            if not layers:
                raise RuntimeError("MEG BrainViT has no channel Transformer layer")
            self.openclip_transformer_lora = LastTransformerLayerLoRA(
                layers[-1], rank=openclip_lora_rank
            )
        else:
            if self.openclip_lora_placement != "post_token":
                raise ValueError(
                    "Legacy MEG context_native requires post_token LoRA"
                )
            self.openclip_adapter = OpenCLIPContextNativeAdapter(
                token_width=int(brain.encoder.model_dim),
                num_queries=openclip_queries,
                lora_rank=openclip_lora_rank,
                residual_rank=openclip_residual_rank,
                residual_depth=openclip_residual_depth,
                residual_gate_init=0.01,
                use_post_token_lora=True,
            )
            self.openclip_transformer_lora = None
        self.vae_adapter = CanonicalVectorVAEAdapter(
            hidden_rank=vae_hidden_rank,
            residual_depth=vae_residual_depth,
        )
        self.pyramid = EEGConditionedLatentPyramid(
            hidden_channels=pyramid_hidden_channels,
            attention_heads=pyramid_attention_heads,
            use_eeg_condition=True,
            gate_init=0.01,
            condition_tokens=self.num_sensor_tokens,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.brain.eval()
        return self

    def input_grid(self, meg: Tensor) -> Tensor:
        """--dataset nsd: [B, Vmax+1] voxel rows -> frozen adapter -> [B, C_tok, T_tok]."""
        return self.brain._nsd_tokens(meg) if self.nsd else meg

    def context_tokens(
        self,
        meg: Tensor,
        subject_ids: Tensor | None,
        montage_subject_ids: Tensor,
    ) -> Tensor:
        meg = self.input_grid(meg)
        value = self.brain.input_time_shuffle(meg)
        tokens = self.brain.encoder(
            value,
            None,
            subject_ids,
            montage_subject_ids=montage_subject_ids,
        )
        if subject_ids is not None:
            tokens = tokens[:, 1:, :]
        expected = (self.num_sensor_tokens, int(self.brain.encoder.model_dim))
        if tuple(tokens.shape[1:]) != expected:
            raise RuntimeError(
                f"Expected complete MEG context {expected}, got {tuple(tokens.shape[1:])}"
            )
        return tokens

    def high_context_tokens(
        self,
        meg: Tensor,
        subject_ids: Tensor | None,
        montage_subject_ids: Tensor,
    ) -> Tensor:
        """Replay the frozen encoder with LoRA only in its final layer."""
        meg = self.input_grid(meg)
        if self.openclip_transformer_lora is None:
            return self.context_tokens(meg, subject_ids, montage_subject_ids)

        value = self.brain.input_time_shuffle(meg)
        encoder = self.brain.encoder
        electrode_ids = encoder._electrode_ids(value.shape[1], value.device)
        tokens = encoder.value_embedding(value)
        if encoder.electrode_embedding is not None:
            tokens = tokens + encoder.electrode_embedding.index_select(
                1, electrode_ids
            )
        if subject_ids is not None:
            tokens = torch.cat(
                (encoder.subject_embedding(subject_ids), tokens), dim=1
            )
        rotary_positions = encoder._rotary_positions(
            electrode_ids,
            include_subject_token=subject_ids is not None,
            montage_subject_ids=montage_subject_ids,
        )
        tokens = encoder.embedding_dropout(tokens)
        base_encoder = encoder.encoder
        for layer in base_encoder.attn_layers[:-1]:
            tokens, _ = layer(
                tokens,
                attn_mask=None,
                tau=None,
                delta=None,
                rotary_positions=rotary_positions,
            )
        tokens = self.openclip_transformer_lora(
            tokens, rotary_positions=rotary_positions
        )
        if base_encoder.norm is not None:
            tokens = base_encoder.norm(tokens)
        return tokens

    def canonical_feature(
        self,
        meg: Tensor,
        subject_ids: Tensor | None,
        montage_subject_ids: Tensor,
    ) -> Tensor:
        return self.brain(
            meg,
            subject_ids,
            montage_subject_ids=montage_subject_ids,
        )

    def forward_openclip(
        self,
        meg: Tensor,
        subject_ids: Tensor | None,
        montage_subject_ids: Tensor,
    ) -> Tensor:
        meg = self.input_grid(meg)
        tokens = self.high_context_tokens(
            meg, subject_ids, montage_subject_ids
        )
        if self.openclip_readout_arch == "frozen_calibrator":
            electrode_ids = self.brain.encoder._electrode_ids(
                meg.shape[1], meg.device
            )
            sensor_mask = meg.abs().amax(dim=-1) > 0
            native = self.brain._readout(
                tokens,
                sensor_mask=sensor_mask,
                electrode_ids=electrode_ids,
                montage_subject_ids=montage_subject_ids,
            )
            return self.openclip_adapter(native)
        return self.openclip_adapter(tokens)

    def configure_high_trainable(self) -> None:
        """Expose exactly the restored-default high task parameters."""
        self.requires_grad_(False)
        if self.openclip_readout_arch == "frozen_calibrator":
            self.openclip_adapter.configure_trainable()
            if self.openclip_transformer_lora is None:
                raise RuntimeError("Missing MEG last-Transformer LoRA")
            self.openclip_transformer_lora.requires_grad_(True)
        else:
            self.openclip_adapter.requires_grad_(True)

    def forward_low(
        self,
        meg: Tensor,
        subject_ids: Tensor | None,
        montage_subject_ids: Tensor,
        *,
        shuffle_neural_condition: bool = False,
    ) -> tuple[Tensor, Tensor, PyramidOutput]:
        meg = self.input_grid(meg)
        native_z16 = self.forward_native_vae(
            meg, subject_ids, montage_subject_ids
        )
        tokens = self.context_tokens(meg, subject_ids, montage_subject_ids)
        pyramid = self.pyramid(
            native_z16,
            tokens,
            shuffle_eeg=shuffle_neural_condition,
        )
        return native_z16, tokens, pyramid

    def forward_native_vae(
        self,
        meg: Tensor,
        subject_ids: Tensor | None,
        montage_subject_ids: Tensor,
    ) -> Tensor:
        canonical = self.canonical_feature(
            meg, subject_ids, montage_subject_ids
        )
        return self.vae_adapter(canonical).reshape(-1, 4, 16, 16)

    def parameter_report(self) -> dict[str, int]:
        modules = {
            "frozen_brain": self.brain,
            "openclip_adapter": self.openclip_adapter,
            "openclip_transformer_lora": self.openclip_transformer_lora,
            "vae_adapter": self.vae_adapter,
            "pyramid": self.pyramid,
        }
        return {
            **{
                name: sum(parameter.numel() for parameter in module.parameters())
                for name, module in modules.items()
                if module is not None
            },
            "trainable": sum(
                parameter.numel()
                for parameter in self.parameters()
                if parameter.requires_grad
            ),
        }


def build_meg_brainvit(num_channels: int | None = None) -> BrainViT:
    if tvsd_mode.is_tvsd():
        # TVSD retrieval BrainViT: C channels, 5 time bins, learned absolute
        # channel IDs (no sensor montage).
        if num_channels is None:
            raise ValueError("TVSD BrainViT needs the checkpoint channel count")
        return BrainViT(
            num_channels=int(num_channels),
            sequence_length=tvsd_mode.time_samples(),
            num_subjects=10,
            num_latents=1024,
            num_queries=16,
            transformer_layers=1,
            model_dim=250,
            ff_dim=None,
            transformer_heads=4,
            electrode_position_encoding="learned_id",
            readout_type="sensor_atms_canonical",
            temporal_position_encoding="dct_init",
            train_visual_probability=0.0,
        )
    if nsd_mode.is_nsd():
        # NSD retrieval BrainViT: the voxel adapter
        # sets num_channels/sequence_length to the token grid inside BrainViT;
        # learned absolute token IDs (no sensor montage).
        tokens, token_dim = nsd_mode.token_grid()
        return BrainViT(
            num_channels=tokens,
            sequence_length=token_dim,
            num_subjects=10,
            num_latents=1024,
            num_queries=16,
            transformer_layers=1,
            model_dim=250,
            ff_dim=None,
            transformer_heads=4,
            electrode_position_encoding="learned_id",
            readout_type="sensor_atms_canonical",
            temporal_position_encoding="dct_init",
            train_visual_probability=0.0,
        )
    return BrainViT(
        num_channels=271,
        sequence_length=201,
        num_subjects=10,
        num_latents=1024,
        num_queries=16,
        transformer_layers=1,
        model_dim=250,
        ff_dim=None,
        transformer_heads=4,
        electrode_position_encoding="learned_id_plus_montage_rope_2d",
        readout_type="sensor_atms_canonical",
        temporal_position_encoding="dct_init",
        train_visual_probability=0.0,
    )


def _checkpoint_channels(state: dict) -> int | None:
    """Channel count of a BrainViT state dict (TVSD only; MEG is fixed 271)."""
    if not tvsd_mode.is_tvsd():
        return None
    for name in ("encoder.electrode_embedding", "brain.encoder.electrode_embedding"):
        if name in state:
            return int(state[name].shape[1])
    raise RuntimeError("Cannot infer TVSD channel count from checkpoint")


def load_frozen_meg_brainvit(checkpoint: str | Path) -> BrainViT:
    checkpoint = Path(checkpoint)
    payload = load_checkpoint(checkpoint, map_location="cpu", weights_only=False)
    config = payload.get("config", {}) if isinstance(payload, dict) else {}
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported BrainViT checkpoint payload: {type(state)!r}")

    # Stage-0 checkpoints store BrainViT directly.  The promoted retrieval
    # protocol stores it below ``brain.*`` in a complete LatentMoE checkpoint.
    # Reconstruction intentionally freezes and reuses the native neural trunk,
    # just like the EEG task-specific reconstruction path, while its high/low
    # heads remain independent of the retrieval-only experts.
    latent_moe = any(name.startswith("brain.") for name in state)
    if latent_moe:
        required = {
            "modality": "meg",
            "brainvit_readout": "sensor_atms_canonical",
            "temporal_position_encoding": "dct_init",
            "electrode_position_encoding": (
                "learned_id" if (nsd_mode.is_nsd() or tvsd_mode.is_tvsd())
                else "learned_id_plus_montage_rope_2d"
            ),
            "subject_id_base": 0,
        }
        mismatched = {
            name: (config.get(name), expected)
            for name, expected in required.items()
            if config.get(name) != expected
        }
        if mismatched:
            raise RuntimeError(
                f"MEG LatentMoE checkpoint contract mismatch: {mismatched}"
            )
        if not bool(config.get("grouped_soft_experts")):
            raise RuntimeError(
                "MEG reconstruction requires the Stage-2 grouped-soft checkpoint"
            )
        if not bool(config.get("train_grouped_soft_experts_only")):
            raise RuntimeError(
                "MEG reconstruction requires a frozen-anchor Stage-2 checkpoint"
            )
        if int(config.get("grouped_num_experts", -1)) != 4 or int(
            config.get("grouped_expert_rank", -1)
        ) != 64:
            raise RuntimeError("MEG reconstruction requires grouped-soft K4/R64")
        state = {
            name.removeprefix("brain."): tensor
            for name, tensor in state.items()
            if name.startswith("brain.")
        }
        checkpoint_family = "three_stage_latent_moe_grouped_soft_k4_r64"
    else:
        checkpoint_family = "legacy_single_stage_brainvit"

    brain = build_meg_brainvit(_checkpoint_channels(state))
    brain.load_state_dict(state, strict=True)
    brain.requires_grad_(False).eval()
    if nsd_mode.is_nsd():
        # Retrieval ran with the BrainViT subject token disabled
        # (--disable-subject-token: subject_ids=None).
        brain.set_subject_conditioning_enabled(False)
    brain.checkpoint_family = checkpoint_family
    brain.checkpoint_path = str(checkpoint.resolve())
    brain.subject_id_base = (
        int(config["subject_id_base"]) if latent_moe else None
    )
    return brain


def build_meg_reconstruction(payload: dict) -> MEGBrainViTReconstruction:
    config = payload["config"]
    brain = build_meg_brainvit(_checkpoint_channels(payload["model"]))
    model = MEGBrainViTReconstruction(
        brain,
        # Historical formal MEG checkpoints predate these explicit keys.
        # Preserve their load contract while making the promoted default strong.
        openclip_readout_arch=str(
            config.get("openclip_readout_arch", "context_native")
        ),
        openclip_lora_placement=str(
            config.get("openclip_lora_placement", "post_token")
        ),
        openclip_queries=int(config.get("openclip_queries", 16)),
        openclip_lora_rank=int(config.get("openclip_lora_rank", 64)),
        openclip_residual_rank=int(config.get("openclip_residual_rank", 1024)),
        openclip_residual_depth=int(config.get("openclip_residual_depth", 2)),
        vae_hidden_rank=int(config.get("vae_hidden_rank", 1024)),
        vae_residual_depth=int(config.get("vae_residual_depth", 2)),
        pyramid_hidden_channels=int(config.get("pyramid_hidden_channels", 64)),
        pyramid_attention_heads=int(config.get("pyramid_attention_heads", 4)),
    )
    model.load_state_dict(payload["model"], strict=True)
    if nsd_mode.is_nsd():
        model.brain.set_subject_conditioning_enabled(False)
    return model


def frozen_state_snapshot(module: nn.Module) -> dict[str, Tensor]:
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in module.state_dict().items()
    }


def assert_frozen_state(module: nn.Module, reference: dict[str, Tensor]) -> None:
    current = module.state_dict()
    changed = [
        name
        for name, tensor in reference.items()
        if name not in current
        or not torch.equal(current[name].detach().cpu(), tensor)
    ]
    if changed:
        raise RuntimeError(f"Frozen MEG BrainViT tensors changed: {changed[:10]}")


__all__ = [
    "CanonicalVectorVAEAdapter",
    "MEGBrainViTReconstruction",
    "assert_frozen_state",
    "build_meg_brainvit",
    "build_meg_reconstruction",
    "frozen_state_snapshot",
    "load_frozen_meg_brainvit",
]
