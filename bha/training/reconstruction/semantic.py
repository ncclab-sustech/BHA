#!/usr/bin/env python3
"""Train task-specific OpenCLIP and VAE adapters on frozen BrainViT retrieval."""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

from bha.models.retrieval.group_moe import (
    BrainViTLatentMoE,
    subject_id_base_from_config,
    within_subject_one_based_ids_from_config,
)
from bha.models.reconstruction.task_adapters import (
    BrainViTTaskSpecificReconstruction,
)
from bha.data.things_eeg2 import EEGDataset
from bha.training.pretrain import IPTokenProjection, stratified_condition_split
from bha.training.retrieval.trainer import (
    EXPERT_FILES,
    average_features_by_image_id,
    build_anchor_visual_targets,
    evaluate_test,
    load_tensor,
    multipositive_symmetric_nce,
)
from bha.config.retrieval import (
    DEFAULT_CONFIG as DEFAULT_RETRIEVAL_CONFIG,
    artifact_path as retrieval_artifact_path,
    load_profile as load_retrieval_profile,
)


class EEGIndexView(Dataset):
    def __init__(self, dataset: EEGDataset):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        item = self.dataset[index]
        subject_id = int(item[7]) if len(item) > 7 else -1
        return item[0], int(item[6]), subject_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-checkpoint",
        type=Path,
        help=(
            "Retrieval checkpoint. If omitted, resolve the subject-specific "
            "checkpoint from --retrieval-config."
        ),
    )
    parser.add_argument(
        "--retrieval-config",
        type=Path,
        default=DEFAULT_RETRIEVAL_CONFIG,
        help="Canonical grouped-retrieval profile used when --base-checkpoint is omitted.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument(
        "--train-subjects",
        default="",
        help=(
            "Comma-separated training subjects for strict LOSO; --subject is "
            "the held-out evaluation subject."
        ),
    )
    parser.add_argument(
        "--disable-subject-token",
        action="store_true",
        help="Pass subject_ids=None in train/validation/test reconstruction paths.",
    )
    parser.add_argument(
        "--train-subject-token-keep-prob",
        type=float,
        default=1.0,
        help=(
            "For LOSO training, keep true seen-subject tokens with this "
            "batch-level probability. Validation/test are always token-free."
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--validation-split-mode",
        choices=("within_concept", "heldout_concept"),
        default="within_concept",
    )
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument(
        "--validation-split-seed",
        type=int,
        default=None,
        help="Concept/sample split seed; defaults to --seed.",
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--training-images", type=Path, required=True)
    parser.add_argument("--test-images", type=Path, required=True)
    parser.add_argument("--openclip-train", type=Path, required=True)
    parser.add_argument("--openclip-test", type=Path, required=True)
    parser.add_argument("--vae-train", type=Path, required=True)
    parser.add_argument("--vae-test", type=Path, required=True)
    parser.add_argument("--ip-adapter-path", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--high-batch-size", type=int, default=1024)
    parser.add_argument("--low-batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--high-epochs", type=int, default=200)
    parser.add_argument("--low-epochs", type=int, default=300)
    parser.add_argument("--high-patience", type=int, default=15)
    parser.add_argument("--low-patience", type=int, default=20)
    parser.add_argument("--high-lr", type=float, default=3e-4)
    parser.add_argument("--low-lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--high-native-mse-weight", type=float, default=0.9)
    parser.add_argument("--high-native-biclip-weight", type=float, default=0.1)
    parser.add_argument("--high-ip-mse-weight", type=float, default=0.1)
    parser.add_argument("--high-ip-biclip-weight", type=float, default=0.0)
    parser.add_argument("--high-ip-cosine-weight", type=float, default=0.01)
    parser.add_argument("--high-native-cosine-weight", type=float, default=0.0)
    parser.add_argument("--high-log-norm-weight", type=float, default=0.0)
    parser.add_argument("--high-covariance-weight", type=float, default=0.0)
    parser.add_argument("--high-rsa-weight", type=float, default=0.0)
    parser.add_argument("--high-ip-rsa-weight", type=float, default=0.0)
    parser.add_argument("--high-ip-variance-weight", type=float, default=0.0)
    parser.add_argument("--high-rsa-sample-size", type=int, default=256)
    parser.add_argument(
        "--high-checkpoint-selection",
        choices=("loss", "pareto_joint", "pareto_geometry"),
        default="loss",
        help=(
            "Select high-level checkpoints either by minimum composite loss or "
            "by a Pareto-consistent score over native cosine, IP-token cosine, "
            "and IP-token MSE."
        ),
    )
    parser.add_argument("--high-selection-native-cosine-weight", type=float, default=0.4)
    parser.add_argument("--high-selection-ip-cosine-weight", type=float, default=0.4)
    parser.add_argument("--high-selection-ip-mse-weight", type=float, default=0.2)
    parser.add_argument("--high-selection-reference-native-cosine", type=float, default=0.536683)
    parser.add_argument("--high-selection-reference-ip-cosine", type=float, default=0.541182)
    parser.add_argument("--high-selection-reference-ip-mse", type=float, default=0.0930242)
    parser.add_argument(
        "--high-geometry-selection-ip-centered-weight", type=float, default=0.25
    )
    parser.add_argument(
        "--high-geometry-selection-ip-gram-weight", type=float, default=0.50
    )
    parser.add_argument(
        "--high-geometry-selection-ip-top1-weight", type=float, default=0.25
    )
    parser.add_argument("--openclip-lora-rank", type=int, default=64)
    parser.add_argument(
        "--openclip-lora-placement",
        choices=("post_token", "last_transformer", "full_high_trunk"),
        default="last_transformer",
    )
    parser.add_argument("--openclip-residual-rank", type=int, default=256)
    parser.add_argument("--openclip-residual-depth", type=int, default=2)
    parser.add_argument("--openclip-residual-gate-init", type=float, default=0.01)
    parser.add_argument(
        "--openclip-readout-arch",
        choices=(
            "context_native",
            "anchored_context_native",
            "flatten_deep",
            "frozen_calibrator",
            "readout_lora",
            "atms_query_grid",
        ),
        default="frozen_calibrator",
        help=(
            "OpenCLIP reconstruction readout. frozen_calibrator freezes the "
            "native K-query or canonical sensor readout and trains only the "
            "task-specific LoRA/calibration path."
        ),
    )
    parser.add_argument("--openclip-context-queries", type=int, default=16)
    parser.add_argument(
        "--openclip-anchor-checkpoint",
        type=Path,
        help=(
            "Frozen high-level checkpoint used by anchored_context_native. "
            "Its adapter and reconstruction LoRA are replayed independently."
        ),
    )
    parser.add_argument("--openclip-anchor-residual-rank", type=int, default=256)
    parser.add_argument("--openclip-anchor-residual-depth", type=int, default=2)
    parser.add_argument("--openclip-projection-lora-rank", type=int, default=128)
    parser.add_argument("--openclip-residual-lora-rank", type=int, default=64)
    parser.add_argument("--vae-lora-rank", type=int, default=64)
    parser.add_argument(
        "--vae-readout-arch",
        choices=("posterior_grid", "frozen_atms"),
        default="posterior_grid",
    )
    parser.add_argument("--vae-atms-checkpoint", type=Path)
    parser.add_argument("--vae-input-matrix", type=Path)
    parser.add_argument("--vae-input-scale", type=float, default=1.0)
    parser.add_argument("--vae-calibrator-rank", type=int, default=512)
    parser.add_argument("--vae-calibrator-depth", type=int, default=2)
    parser.add_argument("--init-unified-checkpoint", type=Path)
    parser.add_argument("--skip-high-stage", action="store_true")
    parser.add_argument(
        "--skip-low-stage",
        action="store_true",
        help="Screen only the high-level interface; the saved low head is untrained.",
    )
    parser.add_argument(
        "--screening-only",
        action="store_true",
        help=(
            "Do not evaluate the official 200-concept test targets; report only "
            "validation/Pareto metrics and frozen-retrieval integrity."
        ),
    )
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    args = parser.parse_args()
    args.retrieval_config = args.retrieval_config.expanduser().resolve()
    if args.base_checkpoint is None:
        retrieval_profile = load_retrieval_profile(args.retrieval_config)
        args.base_checkpoint = retrieval_artifact_path(
            retrieval_profile, args.subject, "checkpoint_pattern"
        )
    args.base_checkpoint = args.base_checkpoint.expanduser().resolve()
    if not args.base_checkpoint.is_file():
        raise FileNotFoundError(f"Retrieval checkpoint not found: {args.base_checkpoint}")
    return args


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_retrieval(payload: dict) -> tuple[BrainViTLatentMoE, dict]:
    config = payload.get("config", {})
    expert_dims = OrderedDict(
        (str(name), int(dim)) for name, dim in config["experts"].items()
    )
    model = BrainViTLatentMoE(
        expert_dims=expert_dims,
        head_rank=int(config.get("head_rank", 256)),
        head_architecture=str(config.get("head_architecture", "factorized")),
        vae_head_rank=int(config.get("vae_head_rank", 256)),
        vae_head_architecture=str(config.get("vae_head_architecture", "factorized")),
        vae_head_depth=int(config.get("vae_head_depth", 3)),
        num_queries=int(config.get("num_queries", 16)),
        transformer_layers=int(config.get("transformer_layers", 1)),
        electrode_position_encoding=str(
            config.get("electrode_position_encoding", "learned_id")
        ),
        brainvit_readout=str(config.get("brainvit_readout", "flatten")),
        temporal_position_encoding=str(
            config.get("temporal_position_encoding", "learned_linear")
        ),
        train_visual_probability=0.5,
        use_visual_adapters=bool(config.get("visual_adapters", False)),
        visual_adapter_rank=int(config.get("visual_adapter_rank", 512)),
        visual_adapter_gamma_init=float(config.get("visual_adapter_gamma_init", 0.1)),
        adapt_openclip=bool(config.get("adapt_openclip", False)),
        openclip_reconstruction_head=bool(config.get("openclip_reconstruction_head", False)),
        reconstruction_head_rank=int(config.get("reconstruction_head_rank", 256)),
        reconstruction_head_architecture=str(config.get("reconstruction_head_architecture", "residual_concat")),
        reconstruction_head_depth=int(config.get("reconstruction_head_depth", 3)),
        openclip_feature_discriminator=bool(config.get("openclip_feature_discriminator", False)),
        discriminator_hidden_dim=int(config.get("discriminator_hidden_dim", 512)),
        shared_fusion_expert=bool(config.get("shared_fusion_expert", False)),
        shared_expert_rank=int(config.get("shared_expert_rank", 256)),
        shared_expert_gate_init=float(config.get("shared_expert_gate_init", 0.01)),
        shared_router_init_weight=float(config.get("shared_router_init_weight", 0.5)),
        shared_fusion_arch=str(config.get("shared_fusion_arch", "sum")),
        shared_fusion_hidden_dim=int(config.get("shared_fusion_hidden_dim", 1024)),
        shared_fusion_proj_depth=int(config.get("shared_fusion_proj_depth", 1)),
        shared_fusion_refine_depth=int(config.get("shared_fusion_refine_depth", 1)),
        retrieval_private_adapter=bool(
            config.get("retrieval_private_adapter", False)
        ),
        retrieval_private_rank=int(config.get("retrieval_private_rank", 512)),
        retrieval_private_depth=int(config.get("retrieval_private_depth", 2)),
        retrieval_private_gate_init=float(
            config.get("retrieval_private_gate_init", 0.01)
        ),
        detach_native_for_retrieval=bool(
            config.get("detach_native_for_retrieval", False)
        ),
        always_on_shared_expert=bool(
            config.get("always_on_shared_expert", False)
        ),
        specific_residual_gate_init=float(
            config.get("specific_residual_gate_init", 0.5)
        ),
        additive_gate_init=float(config.get("additive_gate_init", 0.5)),
        grouped_soft_experts=bool(config.get("grouped_soft_experts", False)),
        grouped_num_experts=int(config.get("grouped_num_experts", 4)),
        grouped_expert_rank=int(config.get("grouped_expert_rank", 64)),
        grouped_router_hidden_dim=int(
            config.get("grouped_router_hidden_dim", 256)
        ),
        grouped_router_epsilon=float(
            config.get("grouped_router_epsilon", 0.02)
        ),
        grouped_residual_gate_init=float(
            config.get("grouped_residual_gate_init", 0.0)
        ),
        grouped_residual_dropout=float(
            config.get("grouped_residual_dropout", 0.1)
        ),
        within_subject_one_based_ids=within_subject_one_based_ids_from_config(config),
        router_architecture=str(config.get("router_architecture", "single")),
        multihead_num_heads=int(config.get("multihead_num_heads", 4)),
        multihead_head_dim=int(config.get("multihead_head_dim", 256)),
        multihead_num_experts=int(config.get("multihead_num_experts", 5)),
        multihead_expert_rank=int(config.get("multihead_expert_rank", 64)),
        multihead_output_rank=int(config.get("multihead_output_rank", 128)),
    )
    if model.multihead_residual_enabled:
        model.set_multihead_router_runtime(
            temperature=float(config.get("router_temperature_end", 1.0)),
            expert_dropout=0.0,
            force_uniform=False,
        )
    if model.grouped_soft_experts_enabled:
        model.set_grouped_router_runtime(
            temperature=float(config.get("router_temperature_end", 1.0)),
            force_uniform=False,
        )
    model.load_state_dict(payload["model"], strict=True)
    return model, config


def training_subjects(args: argparse.Namespace) -> list[str]:
    subjects = [
        item.strip() for item in str(args.train_subjects).split(",") if item.strip()
    ]
    return subjects or [args.subject]


def subject_ids_for_batch(
    args: argparse.Namespace,
    batch_size: int,
    device: torch.device | str,
    *,
    training: bool = False,
    batch_subject_ids: Tensor | None = None,
) -> Tensor | None:
    if args.disable_subject_token:
        return None
    if args.train_subjects:
        if not training:
            return None
        if batch_subject_ids is None:
            raise RuntimeError("LOSO training batch is missing subject IDs")
        if torch.rand((), device=device) >= args.train_subject_token_keep_prob:
            return None
        return batch_subject_ids.to(device=device, dtype=torch.long)
    subject_number = (
        int(args.subject.rsplit("-", 1)[-1])
        - 1
        + int(getattr(args, "subject_id_base", 0))
    )
    return torch.full(
        (batch_size,), subject_number, dtype=torch.long, device=device
    )


def make_dataset(args: argparse.Namespace, train: bool) -> Dataset:
    subjects = training_subjects(args) if train else [args.subject]

    def build(subject_list: list[str], return_subject_id: bool) -> EEGIndexView:
        dataset = EEGDataset(
                data_path=str(args.data_root),
                subjects=subject_list,
                train=train,
                time_window=[0, 1.0],
                img_directory_training=str(args.training_images),
                img_directory_test=str(args.test_images),
                features_path=str(args.openclip_train.parent),
                mix_avg_repetitions=train,
                mix_diverse_k=False,
                return_subject_id=return_subject_id,
            )
        if train:
            if dataset.trials_per_condition != 4:
                raise RuntimeError(
                    "EEG reconstruction requires exactly four same-image "
                    f"repetitions, got {dataset.trials_per_condition}"
                )
            if not dataset.mix_avg_repetitions or dataset.mix_diverse_k:
                raise RuntimeError(
                    "EEG reconstruction must use the deterministic same-image "
                    "4-trial mean and no diverse/concept averaging"
                )
        return EEGIndexView(dataset)

    # A single multi-subject EEGDataset copies the full nine-subject tensor in
    # torch.cat. ConcatDataset preserves the same subject-block index ordering
    # while avoiding that redundant ~37 GB LOSO allocation and copy.
    if train and len(subjects) > 1:
        return ConcatDataset(
            [build([subject], return_subject_id=True) for subject in subjects]
        )
    return build(subjects, return_subject_id=bool(train and args.train_subjects))


def make_loaders(
    args: argparse.Namespace, batch_size: int
) -> tuple[DataLoader, DataLoader]:
    # The OpenCLIP and VAE stages use the exact same EEG samples and split.
    # Retain the dataset inside this process so LOSO does not read nine subjects
    # from AFS a second time when switching stages.
    dataset = getattr(args, "_cached_training_dataset", None)
    if dataset is None:
        dataset = make_dataset(args, train=True)
        args._cached_training_dataset = dataset
    train_subject_list = training_subjects(args)
    single_subject_samples = 1654 * 10 * 4
    if args.validation_split_mode == "heldout_concept":
        split_seed = (
            args.seed
            if args.validation_split_seed is None
            else args.validation_split_seed
        )
        rng = np.random.RandomState(split_seed)
        concepts = np.arange(1654)
        rng.shuffle(concepts)
        heldout_count = max(1, int(round(1654 * args.validation_ratio)))
        heldout = set(int(item) for item in concepts[:heldout_count])
        samples_per_concept = 10 * 4
        single_train_indices = []
        single_val_indices = []
        for concept in range(1654):
            destination = (
                single_val_indices if concept in heldout else single_train_indices
            )
            start = concept * samples_per_concept
            destination.extend(range(start, start + samples_per_concept))
    else:
        single_train_indices, single_val_indices = stratified_condition_split(
            seed=(
                args.seed
                if args.validation_split_seed is None
                else args.validation_split_seed
            ),
            val_ratio=args.validation_ratio,
        )
    if len(train_subject_list) > 1:
        expected_length = single_subject_samples * len(train_subject_list)
        if len(dataset) != expected_length:
            raise RuntimeError(
                "Unexpected multi-subject dataset length: "
                f"got {len(dataset)}, expected {expected_length}"
            )
        train_indices = sorted(
            index + block * single_subject_samples
            for block in range(len(train_subject_list))
            for index in single_train_indices
        )
        val_indices = sorted(
            index + block * single_subject_samples
            for block in range(len(train_subject_list))
            for index in single_val_indices
        )
    else:
        train_indices, val_indices = single_train_indices, single_val_indices
    common = dict(
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    train_loader = DataLoader(
        Subset(dataset, train_indices),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        **common,
    )
    val_loader = DataLoader(
        Subset(dataset, val_indices),
        batch_size=args.eval_batch_size,
        shuffle=False,
        **common,
    )
    return train_loader, val_loader


def configure_stage(
    model: BrainViTTaskSpecificReconstruction, stage: str
) -> list[Tensor]:
    model.requires_grad_(False)
    if stage == "openclip":
        if hasattr(model.openclip_adapter, "configure_trainable"):
            model.openclip_adapter.configure_trainable()
        else:
            model.openclip_adapter.requires_grad_(True)
        if model.openclip_transformer_lora is not None:
            model.openclip_transformer_lora.requires_grad_(True)
        if model.openclip_high_trunk is not None:
            model.openclip_high_trunk.requires_grad_(True)
    else:
        if hasattr(model.vae_adapter, "configure_trainable"):
            model.vae_adapter.configure_trainable()
        else:
            model.vae_adapter.requires_grad_(True)
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def centered_covariance_shape_loss(
    prediction: Tensor, target: Tensor, eps: float = 1e-8
) -> Tensor:
    """Match centered covariance direction without letting raw scale dominate."""
    prediction = prediction.float() - prediction.float().mean(dim=0, keepdim=True)
    target = target.float() - target.float().mean(dim=0, keepdim=True)
    denominator = max(prediction.shape[0] - 1, 1)
    prediction_covariance = prediction.T @ prediction / denominator
    target_covariance = target.T @ target / denominator
    prediction_covariance = prediction_covariance / prediction_covariance.norm().clamp_min(eps)
    target_covariance = target_covariance / target_covariance.norm().clamp_min(eps)
    return (prediction_covariance - target_covariance).square().sum()


def centered_rsa_loss(
    prediction: Tensor,
    target: Tensor,
    sample_size: int = 256,
    eps: float = 1e-8,
) -> Tensor:
    """One minus correlation between centered representational geometries."""
    if sample_size > 0 and prediction.shape[0] > sample_size:
        prediction = prediction[:sample_size]
        target = target[:sample_size]
    prediction = F.normalize(
        prediction.float() - prediction.float().mean(dim=0, keepdim=True), dim=-1
    )
    target = F.normalize(
        target.float() - target.float().mean(dim=0, keepdim=True), dim=-1
    )
    upper = torch.triu_indices(
        prediction.shape[0], prediction.shape[0], offset=1, device=prediction.device
    )
    prediction_pairs = (prediction @ prediction.T)[upper[0], upper[1]]
    target_pairs = (target @ target.T)[upper[0], upper[1]]
    prediction_pairs = prediction_pairs - prediction_pairs.mean()
    target_pairs = target_pairs - target_pairs.mean()
    correlation = (prediction_pairs * target_pairs).sum() / (
        prediction_pairs.norm() * target_pairs.norm()
    ).clamp_min(eps)
    return 1.0 - correlation


def centered_log_variance_loss(
    prediction: Tensor, target: Tensor, eps: float = 1e-6
) -> Tensor:
    """Match cross-stimulus feature spread without matching the mean."""
    prediction_std = prediction.float().std(dim=0, unbiased=False).clamp_min(eps)
    target_std = target.float().std(dim=0, unbiased=False).clamp_min(eps)
    return F.smooth_l1_loss(prediction_std.log(), target_std.log())


def high_level_objective(
    prediction: Tensor,
    target: Tensor,
    image_ids: Tensor,
    ip_projection: IPTokenProjection,
    args: argparse.Namespace,
) -> tuple[Tensor, dict[str, Tensor]]:
    prediction = prediction.float()
    target = target.float()
    prediction_normalized = F.normalize(prediction, dim=-1)
    target_normalized = F.normalize(target, dim=-1)
    native_mse = F.mse_loss(prediction, target)
    native_logits = (prediction_normalized @ target_normalized.T) / 0.07
    native_biclip = multipositive_symmetric_nce(native_logits, image_ids)
    native_cosine = 1.0 - F.cosine_similarity(
        prediction, target, dim=-1
    ).mean()
    log_norm = F.smooth_l1_loss(
        prediction.norm(dim=-1).clamp_min(1e-8).log(),
        target.norm(dim=-1).clamp_min(1e-8).log(),
    )

    predicted_tokens = ip_projection(prediction)
    with torch.no_grad():
        target_tokens = ip_projection(target)
    ip_mse = F.mse_loss(predicted_tokens, target_tokens)
    predicted_tokens_flat = predicted_tokens.flatten(1)
    target_tokens_flat = target_tokens.flatten(1)
    ip_cosine = 1.0 - F.cosine_similarity(
        predicted_tokens_flat, target_tokens_flat, dim=-1
    ).mean()
    ip_logits = (
        F.normalize(predicted_tokens_flat, dim=-1)
        @ F.normalize(target_tokens_flat, dim=-1).T
    ) / 0.07
    ip_biclip = multipositive_symmetric_nce(ip_logits, image_ids)

    zero = prediction.sum() * 0.0
    geometry_prediction = geometry_target = None
    if args.high_covariance_weight or args.high_rsa_weight:
        geometry_prediction, unique_ids = average_features_by_image_id(
            prediction, image_ids
        )
        geometry_target, target_ids = average_features_by_image_id(
            target, image_ids
        )
        if not torch.equal(unique_ids, target_ids):
            raise RuntimeError("Prediction/target IDs diverged in geometry loss")
    covariance = (
        centered_covariance_shape_loss(geometry_prediction, geometry_target)
        if args.high_covariance_weight
        else zero
    )
    rsa = (
        centered_rsa_loss(
            geometry_prediction,
            geometry_target,
            sample_size=args.high_rsa_sample_size,
        )
        if args.high_rsa_weight
        else zero
    )
    ip_geometry_prediction = ip_geometry_target = None
    if args.high_ip_rsa_weight or args.high_ip_variance_weight:
        ip_geometry_prediction, ip_unique_ids = average_features_by_image_id(
            predicted_tokens_flat, image_ids
        )
        ip_geometry_target, ip_target_ids = average_features_by_image_id(
            target_tokens_flat, image_ids
        )
        if not torch.equal(ip_unique_ids, ip_target_ids):
            raise RuntimeError("Prediction/target IDs diverged in IP geometry loss")
    ip_rsa = (
        centered_rsa_loss(
            ip_geometry_prediction,
            ip_geometry_target,
            sample_size=args.high_rsa_sample_size,
        )
        if args.high_ip_rsa_weight
        else zero
    )
    ip_variance = (
        centered_log_variance_loss(
            ip_geometry_prediction, ip_geometry_target
        )
        if args.high_ip_variance_weight
        else zero
    )
    loss = (
        args.high_native_mse_weight * native_mse
        + args.high_native_biclip_weight * native_biclip
        + args.high_ip_mse_weight * ip_mse
        + args.high_ip_biclip_weight * ip_biclip
        + args.high_ip_cosine_weight * ip_cosine
        + args.high_native_cosine_weight * native_cosine
        + args.high_log_norm_weight * log_norm
        + args.high_covariance_weight * covariance
        + args.high_rsa_weight * rsa
        + args.high_ip_rsa_weight * ip_rsa
        + args.high_ip_variance_weight * ip_variance
    )
    return loss, {
        "loss": loss,
        "mse": native_mse,
        "biclip": native_biclip,
        "native_cosine_loss": native_cosine,
        "log_norm_loss": log_norm,
        "covariance_loss": covariance,
        "rsa_loss": rsa,
        "ip_rsa_loss": ip_rsa,
        "ip_variance_loss": ip_variance,
        "ip_mse": ip_mse,
        "ip_biclip": ip_biclip,
        "ip_cosine_loss": ip_cosine,
        "paired_cosine": 1.0 - native_cosine,
        "ip_token_cosine": 1.0 - ip_cosine,
    }


def checkpoint_selection_score(
    stage: str, values: dict[str, float], args: argparse.Namespace
) -> float:
    if stage != "openclip" or args.high_checkpoint_selection == "loss":
        return -float(values["loss"])
    if args.high_checkpoint_selection == "pareto_geometry":
        return (
            args.high_geometry_selection_ip_centered_weight
            * values["ip_centered_cosine"]
            + args.high_geometry_selection_ip_gram_weight
            * values["ip_gram_correlation"]
            + args.high_geometry_selection_ip_top1_weight
            * values["ip_raw_top1"]
        )
    # Normalize against the old frozen-calibrator's validation interface, not
    # the official 200-concept test set.  The negative regret is used only to
    # choose one checkpoint from the nondominated validation frontier.
    native_regret = (1.0 - values["paired_cosine"]) / max(
        1.0 - args.high_selection_reference_native_cosine, 1e-8
    )
    ip_cosine_regret = (1.0 - values["ip_token_cosine"]) / max(
        1.0 - args.high_selection_reference_ip_cosine, 1e-8
    )
    ip_mse_regret = values["ip_mse"] / max(
        args.high_selection_reference_ip_mse, 1e-8
    )
    return -(
        args.high_selection_native_cosine_weight * native_regret
        + args.high_selection_ip_cosine_weight * ip_cosine_regret
        + args.high_selection_ip_mse_weight * ip_mse_regret
    )


def pareto_dominates(
    left: dict[str, float], right: dict[str, float], eps: float = 1e-8
) -> bool:
    minimize = {"ip_mse"}
    if set(left) != set(right):
        raise ValueError("Pareto objectives must expose identical keys")
    comparisons = {
        key: (
            (left[key] <= right[key] + eps, left[key] < right[key] - eps)
            if key in minimize
            else (left[key] >= right[key] - eps, left[key] > right[key] + eps)
        )
        for key in left
    }
    no_worse = all(item[0] for item in comparisons.values())
    strictly_better = any(item[1] for item in comparisons.values())
    return no_worse and strictly_better


def pareto_objective(
    values: dict[str, float], mode: str
) -> dict[str, float]:
    objective = {
        "paired_cosine": values["paired_cosine"],
        "ip_token_cosine": values["ip_token_cosine"],
        "ip_mse": values["ip_mse"],
    }
    if mode == "pareto_geometry":
        objective.update(
            ip_centered_cosine=values["ip_centered_cosine"],
            ip_gram_correlation=values["ip_gram_correlation"],
            ip_raw_top1=values["ip_raw_top1"],
        )
    return objective


@torch.no_grad()
def validation_geometry(
    prediction: Tensor,
    target: Tensor,
    image_ids: Tensor,
    ip_projection: IPTokenProjection,
    device: str,
) -> dict[str, float]:
    """Whole-validation geometry after averaging repeated EEG trials."""
    prediction, unique_ids = average_features_by_image_id(
        prediction.float(), image_ids.long()
    )
    target, target_ids = average_features_by_image_id(
        target.float(), image_ids.long()
    )
    if not torch.equal(unique_ids, target_ids):
        raise RuntimeError("Validation prediction/target image IDs diverged")
    prediction = prediction.to(device)
    target = target.to(device)
    prediction_tokens = ip_projection(prediction).float().flatten(1)
    target_tokens = ip_projection(target).float().flatten(1)

    def summarize(left: Tensor, right: Tensor, prefix: str) -> dict[str, float]:
        left_normalized = F.normalize(left, dim=-1)
        right_normalized = F.normalize(right, dim=-1)
        similarities = left_normalized @ right_normalized.T
        labels = torch.arange(left.shape[0], device=left.device)
        left_centered = left - left.mean(dim=0, keepdim=True)
        right_centered = right - right.mean(dim=0, keepdim=True)
        left_gram = left_normalized @ left_normalized.T
        right_gram = right_normalized @ right_normalized.T
        upper = torch.triu_indices(
            left.shape[0], left.shape[0], offset=1, device=left.device
        )
        left_pairs = left_gram[upper[0], upper[1]]
        right_pairs = right_gram[upper[0], upper[1]]
        left_pairs = left_pairs - left_pairs.mean()
        right_pairs = right_pairs - right_pairs.mean()
        gram_correlation = (left_pairs * right_pairs).sum() / (
            left_pairs.norm() * right_pairs.norm()
        ).clamp_min(1e-8)
        return {
            f"{prefix}_centered_cosine": float(
                F.cosine_similarity(left_centered, right_centered, dim=-1)
                .mean()
                .cpu()
            ),
            f"{prefix}_gram_correlation": float(gram_correlation.cpu()),
            f"{prefix}_raw_top1": float(
                (similarities.argmax(dim=1) == labels).float().mean().cpu()
            ),
            f"{prefix}_dimension_std_ratio": float(
                (
                    left.std(dim=0).mean()
                    / right.std(dim=0).mean().clamp_min(1e-8)
                ).cpu()
            ),
        }

    return {
        **summarize(prediction, target, "native"),
        **summarize(prediction_tokens, target_tokens, "ip"),
    }


def stage_epoch(
    model: BrainViTTaskSpecificReconstruction,
    loader: DataLoader,
    targets: Tensor,
    args: argparse.Namespace,
    stage: str,
    optimizer: AdamW | None,
    ip_projection: IPTokenProjection | None,
    max_batches: int,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    if training:
        if stage == "openclip":
            model.openclip_adapter.train()
            if model.openclip_transformer_lora is not None:
                model.openclip_transformer_lora.train()
            if model.openclip_high_trunk is not None:
                model.openclip_high_trunk.train()
        else:
            model.vae_adapter.train()
    totals: dict[str, float] = {}
    samples = 0
    geometry_predictions: list[Tensor] = []
    geometry_targets: list[Tensor] = []
    geometry_image_ids: list[Tensor] = []
    grad_context = torch.enable_grad if training else torch.no_grad
    with grad_context():
        for step, (eeg, image_ids, batch_subject_ids) in enumerate(loader):
            if max_batches and step >= max_batches:
                break
            eeg = eeg.float().to(args.device, non_blocking=True)
            image_ids = image_ids.long().to(args.device, non_blocking=True)
            target = targets.index_select(0, image_ids.cpu()).to(
                args.device, non_blocking=True
            )
            subject_ids = subject_ids_for_batch(
                args,
                eeg.shape[0],
                args.device,
                training=training,
                batch_subject_ids=batch_subject_ids,
            )
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=args.device.startswith("cuda"),
            ):
                if stage == "openclip":
                    prediction = model.forward_openclip(eeg, subject_ids)
                    loss, values = high_level_objective(
                        prediction, target, image_ids, ip_projection, args
                    )
                    if not training:
                        geometry_predictions.append(
                            prediction.detach().float().cpu()
                        )
                        geometry_targets.append(target.detach().float().cpu())
                        geometry_image_ids.append(image_ids.detach().cpu())
                else:
                    prediction = model.forward_vae(eeg, subject_ids)
                    mse = F.mse_loss(prediction.float(), target.float())
                    cosine = 1.0 - F.cosine_similarity(
                        prediction.float(), target.float(), dim=-1
                    ).mean()
                    loss = mse + 0.1 * cosine
                    values = {
                        "loss": loss,
                        "mse": mse,
                        "cosine_loss": cosine,
                        "paired_cosine": 1.0 - cosine,
                    }
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
            count = eeg.shape[0]
            samples += count
            for name, value in values.items():
                totals[name] = totals.get(name, 0.0) + float(value.detach()) * count
    result = {name: value / samples for name, value in totals.items()}
    if not training and stage == "openclip":
        result.update(
            validation_geometry(
                torch.cat(geometry_predictions),
                torch.cat(geometry_targets),
                torch.cat(geometry_image_ids),
                ip_projection,
                args.device,
            )
        )
    return result


def fit_stage(
    model: BrainViTTaskSpecificReconstruction,
    args: argparse.Namespace,
    stage: str,
    targets: Tensor,
    ip_projection: IPTokenProjection | None,
) -> dict:
    if stage == "openclip":
        batch_size, epochs, patience, lr = (
            args.high_batch_size,
            args.high_epochs,
            args.high_patience,
            args.high_lr,
        )
    else:
        batch_size, epochs, patience, lr = (
            args.low_batch_size,
            args.low_epochs,
            args.low_patience,
            args.low_lr,
        )
    train_loader, val_loader = make_loaders(args, batch_size)
    parameters = configure_stage(model, stage)
    print(
        f"STAGE={stage} TRAINABLE_PARAMETERS="
        f"{sum(parameter.numel() for parameter in parameters)}",
        flush=True,
    )
    optimizer = AdamW(parameters, lr=lr, weight_decay=args.weight_decay)
    best_loss = float("inf")
    best_score = -float("inf")
    best_state = None
    best_epoch = 0
    best_val = None
    pareto_frontier: list[dict] = []
    stale = 0
    log_path = args.output_dir / f"{stage}_history.jsonl"
    for epoch in range(1, epochs + 1):
        started = time.time()
        train = stage_epoch(
            model,
            train_loader,
            targets,
            args,
            stage,
            optimizer,
            ip_projection,
            args.max_train_batches,
        )
        val = stage_epoch(
            model,
            val_loader,
            targets,
            args,
            stage,
            None,
            ip_projection,
            args.max_val_batches,
        )
        selection_score = checkpoint_selection_score(stage, val, args)
        use_pareto = (
            stage == "openclip"
            and args.high_checkpoint_selection.startswith("pareto_")
        )
        module = (
            model.openclip_adapter if stage == "openclip" else model.vae_adapter
        )

        def snapshot_state() -> dict:
            return {
                "adapter": {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in module.state_dict().items()
                },
                "transformer_lora": (
                    {
                        name: tensor.detach().cpu().clone()
                        for name, tensor in model.openclip_transformer_lora.state_dict().items()
                    }
                    if stage == "openclip"
                    and model.openclip_transformer_lora is not None
                    else None
                ),
                "high_trunk": (
                    {
                        name: tensor.detach().cpu().clone()
                        for name, tensor in model.openclip_high_trunk.state_dict().items()
                    }
                    if stage == "openclip"
                    and model.openclip_high_trunk is not None
                    else None
                ),
            }

        frontier_changed = False
        if use_pareto:
            objective = pareto_objective(
                val, args.high_checkpoint_selection
            )
            duplicate = any(
                all(abs(point["objective"][key] - objective[key]) <= 1e-8 for key in objective)
                for point in pareto_frontier
            )
            dominated = any(
                pareto_dominates(point["objective"], objective)
                for point in pareto_frontier
            )
            if not duplicate and not dominated:
                pareto_frontier = [
                    point
                    for point in pareto_frontier
                    if not pareto_dominates(objective, point["objective"])
                ]
                pareto_frontier.append(
                    {
                        "epoch": epoch,
                        "objective": objective,
                        "selection_score": selection_score,
                        "val_loss": val["loss"],
                        "val": copy.deepcopy(val),
                        "state": snapshot_state(),
                    }
                )
                frontier_changed = True
            selected = max(
                pareto_frontier,
                key=lambda point: (point["selection_score"], -point["epoch"]),
            )
            if selected["epoch"] != best_epoch:
                best_loss = selected["val_loss"]
                best_score = selected["selection_score"]
                best_epoch = selected["epoch"]
                best_val = copy.deepcopy(selected["val"])
                best_state = selected["state"]
            stale = 0 if frontier_changed else stale + 1
        elif selection_score > best_score + 1e-7:
            best_loss = val["loss"]
            best_score = selection_score
            best_epoch = epoch
            best_val = copy.deepcopy(val)
            stale = 0
            best_state = snapshot_state()
        else:
            stale += 1

        row = {
            "epoch": epoch,
            "seconds": time.time() - started,
            "train": train,
            "val": val,
        }
        row["selection"] = {
            "mode": (
                args.high_checkpoint_selection
                if stage == "openclip"
                else "loss"
            ),
            "score": selection_score,
            "pareto_frontier_size": len(pareto_frontier) if use_pareto else None,
            "pareto_frontier_changed": frontier_changed if use_pareto else None,
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        print(
            f"STAGE={stage} EPOCH={epoch} "
            f"train={train['loss']:.6f} val={val['loss']:.6f} "
            f"cos={val['paired_cosine']:.4f} stale={stale}/{patience} "
            f"select={selection_score:.6f} "
            f"sec={row['seconds']:.1f}",
            flush=True,
        )
        if stale >= patience:
            break
    if best_state is None:
        raise RuntimeError(f"No valid checkpoint for {stage}")
    module = model.openclip_adapter if stage == "openclip" else model.vae_adapter
    module.load_state_dict(best_state["adapter"], strict=True)
    if stage == "openclip" and model.openclip_transformer_lora is not None:
        model.openclip_transformer_lora.load_state_dict(
            best_state["transformer_lora"], strict=True
        )
    if stage == "openclip" and model.openclip_high_trunk is not None:
        model.openclip_high_trunk.load_state_dict(
            best_state["high_trunk"], strict=True
        )
    module.requires_grad_(False).eval()
    if stage == "openclip" and model.openclip_transformer_lora is not None:
        model.openclip_transformer_lora.requires_grad_(False).eval()
    if stage == "openclip" and model.openclip_high_trunk is not None:
        model.openclip_high_trunk.requires_grad_(False).eval()
    return {
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "trainable_parameters": sum(parameter.numel() for parameter in parameters),
        "checkpoint_selection": (
            args.high_checkpoint_selection if stage == "openclip" else "loss"
        ),
        "best_selection_score": best_score,
        "best_val": best_val,
        "pareto_frontier": [
            {
                key: value
                for key, value in point.items()
                if key not in {"state", "val"}
            }
            for point in pareto_frontier
        ],
    }


@torch.no_grad()
def retrieval_output_snapshot(
    model: BrainViTTaskSpecificReconstruction,
    args: argparse.Namespace,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Fixed prefix used to prove retrieval forward zero drift."""
    loader = DataLoader(
        make_dataset(args, train=bool(args.screening_only)),
        batch_size=min(32, args.eval_batch_size),
        shuffle=False,
        num_workers=0,
    )
    eeg, _, _ = next(iter(loader))
    eeg = eeg.float().to(args.device)
    subject_ids = subject_ids_for_batch(args, eeg.shape[0], args.device)
    model.eval()
    brain, experts = model.forward_retrieval(eeg, subject_ids)
    return (
        brain.detach().float().cpu().clone(),
        {name: value.detach().float().cpu().clone() for name, value in experts.items()},
    )


@torch.no_grad()
def evaluate_interfaces(
    model: BrainViTTaskSpecificReconstruction,
    args: argparse.Namespace,
    openclip_test: Tensor,
    vae_test: Tensor,
    ip_projection: IPTokenProjection,
    *,
    evaluate_low: bool = True,
) -> dict:
    loader = DataLoader(
        make_dataset(args, train=False),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    high, low = [], []
    model.eval()
    for eeg, _, _ in loader:
        eeg = eeg.float().to(args.device, non_blocking=True)
        subject_ids = subject_ids_for_batch(args, eeg.shape[0], args.device)
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")
        ):
            high.append(model.forward_openclip(eeg, subject_ids).float().cpu())
            if evaluate_low:
                low.append(model.forward_vae(eeg, subject_ids).float().cpu())
    high = torch.cat(high)
    high_norm = F.normalize(high, dim=-1)
    target_norm = F.normalize(openclip_test, dim=-1)
    similarities = high_norm @ target_norm.T
    labels = torch.arange(high.shape[0])
    ranking = similarities.argsort(dim=1, descending=True)
    centered_high = high - high.mean(dim=0, keepdim=True)
    centered_target = openclip_test - openclip_test.mean(dim=0, keepdim=True)
    pred_gram = high_norm @ high_norm.T
    target_gram = target_norm @ target_norm.T
    upper = torch.triu_indices(200, 200, offset=1)
    high_tokens = ip_projection(high.to(args.device)).float().cpu()
    target_tokens = ip_projection(openclip_test.to(args.device)).float().cpu()
    result = {
        "openclip": {
            "mse": F.mse_loss(high, openclip_test).item(),
            "paired_cosine": F.cosine_similarity(high, openclip_test, dim=-1).mean().item(),
            "gram_mse": F.mse_loss(pred_gram, target_gram).item(),
            "gram_correlation": torch.corrcoef(
                torch.stack((pred_gram[upper[0], upper[1]], target_gram[upper[0], upper[1]]))
            )[0, 1].item(),
            "ip_token_mse": F.mse_loss(high_tokens, target_tokens).item(),
            "ip_token_cosine": F.cosine_similarity(
                high_tokens.flatten(1), target_tokens.flatten(1), dim=-1
            ).mean().item(),
            "native_raw_top1": (
                ranking[:, :1] == labels[:, None]
            ).any(dim=1).float().mean().item(),
            "native_raw_top5": (
                ranking[:, :5] == labels[:, None]
            ).any(dim=1).float().mean().item(),
            "centered_cosine": F.cosine_similarity(
                centered_high, centered_target, dim=-1
            ).mean().item(),
            "prediction_norm": high.norm(dim=-1).mean().item(),
            "target_norm": openclip_test.norm(dim=-1).mean().item(),
            "prediction_dimension_std": high.std(dim=0).mean().item(),
            "target_dimension_std": openclip_test.std(dim=0).mean().item(),
        }
    }
    if evaluate_low:
        low = torch.cat(low)
        result["vae"] = {
            "mse": F.mse_loss(low, vae_test).item(),
            "paired_cosine": F.cosine_similarity(
                low, vae_test, dim=-1
            ).mean().item(),
        }
    return result


def main() -> None:
    args = parse_args()
    train_subject_list = training_subjects(args)
    if args.train_subjects:
        if args.subject in train_subject_list:
            raise ValueError(
                f"Held-out subject {args.subject} appears in --train-subjects"
            )
    if not 0.0 <= args.train_subject_token_keep_prob <= 1.0:
        raise ValueError("--train-subject-token-keep-prob must lie in [0,1]")
    if not 0.0 < args.validation_ratio < 1.0:
        raise ValueError("--validation-ratio must lie strictly between 0 and 1")
    if args.screening_only and not args.skip_low_stage:
        raise ValueError("--screening-only requires --skip-low-stage")
    if (
        args.openclip_readout_arch == "anchored_context_native"
        and args.openclip_anchor_checkpoint is None
    ):
        raise ValueError(
            "anchored_context_native requires --openclip-anchor-checkpoint"
        )
    if (
        args.openclip_readout_arch != "anchored_context_native"
        and args.openclip_anchor_checkpoint is not None
    ):
        raise ValueError(
            "--openclip-anchor-checkpoint is only valid for "
            "anchored_context_native"
        )
    high_weights = {
        name: float(getattr(args, name))
        for name in (
            "high_native_mse_weight",
            "high_native_biclip_weight",
            "high_ip_mse_weight",
            "high_ip_biclip_weight",
            "high_ip_cosine_weight",
            "high_native_cosine_weight",
            "high_log_norm_weight",
            "high_covariance_weight",
            "high_rsa_weight",
            "high_ip_rsa_weight",
            "high_ip_variance_weight",
        )
    }
    if any(value < 0.0 for value in high_weights.values()):
        raise ValueError(f"High-level loss weights must be non-negative: {high_weights}")
    selection_weights = (
        args.high_selection_native_cosine_weight,
        args.high_selection_ip_cosine_weight,
        args.high_selection_ip_mse_weight,
    )
    if any(value < 0.0 for value in selection_weights) or not any(selection_weights):
        raise ValueError(
            "High-level checkpoint selection weights must be non-negative and "
            "at least one must be positive"
        )
    geometry_selection_weights = (
        args.high_geometry_selection_ip_centered_weight,
        args.high_geometry_selection_ip_gram_weight,
        args.high_geometry_selection_ip_top1_weight,
    )
    if any(value < 0.0 for value in geometry_selection_weights) or not any(
        geometry_selection_weights
    ):
        raise ValueError(
            "High-level geometry selection weights must be non-negative and "
            "at least one must be positive"
        )
    if args.high_rsa_sample_size != 0 and args.high_rsa_sample_size < 3:
        raise ValueError("--high-rsa-sample-size must be 0 or at least 3")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    payload = torch.load(args.base_checkpoint, map_location="cpu", weights_only=False)
    retrieval, base_config = build_retrieval(payload)
    args.subject_id_base = subject_id_base_from_config(base_config)
    retrieval_reference = {
        name: tensor.detach().cpu().clone()
        for name, tensor in retrieval.state_dict().items()
    }
    model = BrainViTTaskSpecificReconstruction(
        retrieval,
        openclip_lora_rank=args.openclip_lora_rank,
        openclip_residual_rank=args.openclip_residual_rank,
        openclip_residual_depth=args.openclip_residual_depth,
        openclip_residual_gate_init=args.openclip_residual_gate_init,
        vae_lora_rank=args.vae_lora_rank,
        openclip_lora_placement=args.openclip_lora_placement,
        openclip_readout_arch=args.openclip_readout_arch,
        openclip_context_queries=args.openclip_context_queries,
        openclip_anchor_residual_rank=args.openclip_anchor_residual_rank,
        openclip_anchor_residual_depth=args.openclip_anchor_residual_depth,
        openclip_projection_lora_rank=args.openclip_projection_lora_rank,
        openclip_residual_lora_rank=args.openclip_residual_lora_rank,
        vae_readout_arch=args.vae_readout_arch,
        vae_calibrator_rank=args.vae_calibrator_rank,
        vae_calibrator_depth=args.vae_calibrator_depth,
    ).to(args.device)
    if args.openclip_readout_arch == "anchored_context_native":
        model.load_openclip_anchor_checkpoint(
            str(args.openclip_anchor_checkpoint)
        )
    if args.vae_readout_arch == "frozen_atms":
        if args.vae_atms_checkpoint is None:
            raise ValueError("--vae-atms-checkpoint is required for frozen_atms")
        model.vae_adapter.load_base_checkpoint(str(args.vae_atms_checkpoint))
        if args.vae_input_matrix is not None:
            mapping_payload = torch.load(
                args.vae_input_matrix, map_location="cpu", weights_only=False
            )
            if isinstance(mapping_payload, dict):
                mapping = mapping_payload.get(
                    "input_matrix", mapping_payload.get("matrix")
                )
            else:
                mapping = mapping_payload
            if not isinstance(mapping, Tensor):
                raise TypeError("VAE input-matrix file does not contain a tensor")
            model.vae_adapter.set_input_mapping(mapping, args.vae_input_scale)
        else:
            model.vae_adapter.input_scale.fill_(args.vae_input_scale)
    initial_high_payload = None
    if args.init_unified_checkpoint is not None:
        initial_high_payload = torch.load(
            args.init_unified_checkpoint, map_location="cpu", weights_only=False
        )
        source_state = initial_high_payload["model"]
        current_state = model.state_dict()
        loadable = {
            name: tensor
            for name, tensor in source_state.items()
            if not name.startswith("vae_adapter.")
            and name in current_state
            and current_state[name].shape == tensor.shape
        }
        expected_non_vae = {
            name for name in current_state if not name.startswith("vae_adapter.")
        }
        missing_non_vae = sorted(expected_non_vae - set(loadable))
        if missing_non_vae:
            raise RuntimeError(
                "Initial unified checkpoint is incompatible with the requested "
                f"high-level architecture: {missing_non_vae[:10]}"
            )
        model.load_state_dict(loadable, strict=False)
    if args.skip_high_stage and initial_high_payload is None:
        raise ValueError("--skip-high-stage requires --init-unified-checkpoint")
    retrieval_output_reference = retrieval_output_snapshot(model, args)
    openclip_train = load_tensor(args.openclip_train, EXPERT_FILES["openclip"])
    openclip_test = load_tensor(args.openclip_test, EXPERT_FILES["openclip"])
    vae_train = load_tensor(args.vae_train, EXPERT_FILES["vae_z"])
    vae_test = load_tensor(args.vae_test, EXPERT_FILES["vae_z"])
    expected = {"train": 16540, "test": 200}
    for name, tensor, rows in (
        ("openclip_train", openclip_train, expected["train"]),
        ("openclip_test", openclip_test, expected["test"]),
        ("vae_train", vae_train, expected["train"]),
        ("vae_test", vae_test, expected["test"]),
    ):
        if tensor.shape != (rows, 1024):
            raise RuntimeError(f"Bad {name} shape: {tuple(tensor.shape)}")
    ip_projection = IPTokenProjection.from_safetensors(
        str(args.ip_adapter_path), device=args.device
    )
    config = {
        "architecture": (
            "frozen BrainViT + task-specific OpenCLIP adapter + "
            "posterior-17 VAE grid adapter"
        ),
        "base_checkpoint": str(args.base_checkpoint.resolve()),
        "retrieval_config": str(args.retrieval_config),
        "base_config": base_config,
        "subject": args.subject,
        "train_subject_list": train_subject_list,
        "evaluation_protocol": (
            "strict_loso" if args.train_subjects else "within_subject"
        ),
        "disable_subject_token": args.disable_subject_token,
        "seed": args.seed,
        "validation_split_mode": args.validation_split_mode,
        "validation_ratio": args.validation_ratio,
        "validation_split_seed": (
            args.seed
            if args.validation_split_seed is None
            else args.validation_split_seed
        ),
        "screening_only": args.screening_only,
        "training_averaging": {
            "strategy": "same_image_repetition_mean",
            "same_image_repetitions": 4,
            "concept_average_examples": 0,
            "mix_diverse_k": False,
            "unique_training_images": 16540,
            "optimization_index_multiplicity_per_image": 4,
        },
        "openclip_lora_rank": args.openclip_lora_rank,
        "openclip_lora_placement": args.openclip_lora_placement,
        "openclip_residual_rank": args.openclip_residual_rank,
        "openclip_residual_depth": args.openclip_residual_depth,
        "openclip_residual_gate_init": args.openclip_residual_gate_init,
        "openclip_readout_arch": args.openclip_readout_arch,
        "openclip_frozen_readout_source": (
            model.openclip_frozen_readout_source
        ),
        "openclip_context_queries": args.openclip_context_queries,
        "openclip_anchor_checkpoint": (
            str(args.openclip_anchor_checkpoint.resolve())
            if args.openclip_anchor_checkpoint is not None
            else None
        ),
        "openclip_anchor_residual_rank": args.openclip_anchor_residual_rank,
        "openclip_anchor_residual_depth": args.openclip_anchor_residual_depth,
        "openclip_projection_lora_rank": args.openclip_projection_lora_rank,
        "openclip_residual_lora_rank": args.openclip_residual_lora_rank,
        "vae_lora_rank": args.vae_lora_rank,
        "vae_readout_arch": args.vae_readout_arch,
        "vae_calibrator_rank": args.vae_calibrator_rank,
        "vae_calibrator_depth": args.vae_calibrator_depth,
        "vae_base_checkpoint": (
            str(args.vae_atms_checkpoint.resolve())
            if args.vae_atms_checkpoint is not None
            else None
        ),
        "vae_input_mapping": (
            str(args.vae_input_matrix.resolve())
            if args.vae_input_matrix is not None
            else "canonical posterior-17 selector"
        ),
        "vae_input_scale": args.vae_input_scale,
        "high_loss": high_weights,
        "high_checkpoint_selection": {
            "mode": args.high_checkpoint_selection,
            "native_cosine_weight": args.high_selection_native_cosine_weight,
            "ip_cosine_weight": args.high_selection_ip_cosine_weight,
            "ip_mse_weight": args.high_selection_ip_mse_weight,
            "reference_source": "old frozen-calibrator validation epoch 7",
            "reference_native_cosine": args.high_selection_reference_native_cosine,
            "reference_ip_cosine": args.high_selection_reference_ip_cosine,
            "reference_ip_mse": args.high_selection_reference_ip_mse,
            "geometry_ip_centered_weight": (
                args.high_geometry_selection_ip_centered_weight
            ),
            "geometry_ip_gram_weight": (
                args.high_geometry_selection_ip_gram_weight
            ),
            "geometry_ip_top1_weight": (
                args.high_geometry_selection_ip_top1_weight
            ),
        },
        "low_loss": "MSE + 0.1*cosine-distance",
        "posterior_channel_ids": list(range(46, 63)),
        "parameter_report": model.parameter_report(),
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(config["parameter_report"], indent=2), flush=True)

    if args.skip_high_stage:
        high_result = initial_high_payload.get(
            "high", {"source": str(args.init_unified_checkpoint.resolve())}
        )
        model.freeze_openclip_adapter()
        print(
            "HIGH_STAGE_REUSED "
            f"checkpoint={args.init_unified_checkpoint.resolve()}",
            flush=True,
        )
    else:
        high_result = fit_stage(
            model, args, "openclip", openclip_train, ip_projection
        )
    torch.save(
        {"model": model.state_dict(), "config": config, "high": high_result},
        args.output_dir / "best_high.pt",
    )
    print(f"HIGH_STAGE_COMPLETE {json.dumps(high_result)}", flush=True)
    if args.skip_low_stage:
        low_result = {"skipped": True, "trained": False}
        model.freeze_vae_adapter()
        print("LOW_STAGE_SKIPPED", flush=True)
    else:
        low_result = fit_stage(model, args, "vae", vae_train, None)
        print(f"LOW_STAGE_COMPLETE {json.dumps(low_result)}", flush=True)

    changed = [
        name
        for name, tensor in model.retrieval.state_dict().items()
        if name not in retrieval_reference
        or not torch.equal(tensor.detach().cpu(), retrieval_reference[name])
    ]
    missing = sorted(set(retrieval_reference) - set(model.retrieval.state_dict()))
    if changed or missing:
        raise RuntimeError(
            f"Frozen retrieval integrity failed: changed={changed[:10]} missing={missing[:10]}"
        )
    retrieval_output_after = retrieval_output_snapshot(model, args)
    output_differences = [
        (retrieval_output_after[0] - retrieval_output_reference[0]).abs().max().item()
    ]
    output_differences.extend(
        (retrieval_output_after[1][name] - retrieval_output_reference[1][name])
        .abs()
        .max()
        .item()
        for name in retrieval_output_reference[1]
    )
    retrieval_output_max_abs_error = max(output_differences)
    if retrieval_output_max_abs_error != 0.0:
        raise RuntimeError(
            "Frozen retrieval forward drifted: max_abs_error="
            f"{retrieval_output_max_abs_error}"
        )

    if args.screening_only:
        retrieval_metrics = {
            "skipped_official_test": True,
            "reason": "high-level validation screening only",
        }
        interface_metrics = {
            "openclip_validation": high_result.get("best_val"),
            "official_test_skipped": True,
        }
        integrity = {
            "exact_retrieval_tensor_preservation": True,
            "checked_tensor_count": len(retrieval_reference),
            "changed_tensors": changed,
            "missing_tensors": missing,
            "exact_retrieval_output_preservation": True,
            "retrieval_output_max_abs_error": retrieval_output_max_abs_error,
        }
        final_payload = {
            "model": model.state_dict(),
            "config": config,
            "high": high_result,
            "low": low_result,
            "retrieval": retrieval_metrics,
            "interfaces": interface_metrics,
            "integrity": integrity,
        }
        torch.save(final_payload, args.output_dir / "best.pt")
        summary = {
            "subject": args.subject,
            "checkpoint": str((args.output_dir / "best.pt").resolve()),
            "high": high_result,
            "low": low_result,
            "retrieval": retrieval_metrics,
            "interfaces": interface_metrics,
            "integrity": integrity,
        }
        (args.output_dir / "metrics.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(f"SCREENING_CHECKPOINT_COMPLETE {json.dumps(summary)}", flush=True)
        return

    # Re-evaluate retrieval from the unified object, including the validation-
    # selected K16-anchor/MoE score fusion and both raw and CSLS reporting.
    semantic_test = {
        name: load_tensor(Path(base_config[f"{name}_test"]), EXPERT_FILES[name])
        for name in model.retrieval.expert_names
    }
    eval_args = SimpleNamespace(
        device=args.device,
        subject=args.subject,
        train_subjects=args.train_subjects,
        disable_subject_token=args.disable_subject_token,
        electrode_position_encoding=str(
            base_config.get("electrode_position_encoding", "learned_id")
        ),
        router_variant=str(base_config.get("router_variant", "static")),
        eval_batch_size=args.eval_batch_size,
        anchor_visual_proj=(
            Path(base_config["anchor_visual_proj"])
            if base_config.get("anchor_visual_proj")
            else None
        ),
        anchor_openclip_test=(
            Path(base_config["anchor_openclip_test"])
            if base_config.get("anchor_openclip_test")
            else None
        ),
    )
    anchor_test = (
        build_anchor_visual_targets(eval_args, semantic_test, "test")
        if eval_args.anchor_visual_proj is not None
        else None
    )
    test_loader = DataLoader(
        make_dataset(args, train=False),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    retrieval_metrics = evaluate_test(
        model.retrieval,
        test_loader,
        semantic_test,
        eval_args,
        anchor_targets=anchor_test,
        anchor_fusion_weight=(
            float(payload["val"]["anchor_fusion_weight"])
            if anchor_test is not None
            and payload.get("val", {}).get("anchor_fusion_weight") is not None
            else None
        ),
    )
    interface_metrics = evaluate_interfaces(
        model,
        args,
        openclip_test,
        vae_test,
        ip_projection,
        evaluate_low=not args.skip_low_stage,
    )
    integrity = {
        "exact_retrieval_tensor_preservation": True,
        "checked_tensor_count": len(retrieval_reference),
        "changed_tensors": changed,
        "missing_tensors": missing,
        "exact_retrieval_output_preservation": True,
        "retrieval_output_max_abs_error": retrieval_output_max_abs_error,
    }
    final_payload = {
        "model": model.state_dict(),
        "config": config,
        "high": high_result,
        "low": low_result,
        "retrieval": retrieval_metrics,
        "interfaces": interface_metrics,
        "integrity": integrity,
    }
    torch.save(final_payload, args.output_dir / "best.pt")
    summary = {
        "subject": args.subject,
        "checkpoint": str((args.output_dir / "best.pt").resolve()),
        "high": high_result,
        "low": low_result,
        "retrieval": retrieval_metrics,
        "interfaces": interface_metrics,
        "integrity": integrity,
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"UNIFIED_CHECKPOINT_COMPLETE {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
