#!/usr/bin/env python3
"""Subject-level staged training for BrainViT Multi-Expert/LatentMoE."""

from __future__ import annotations
from bha.checkpoint_io import load_checkpoint
from bha.paths import DATA_ROOT as _BHA_DATA


import argparse
import csv
import json
import math
import os
import random
import statistics
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

from bha.models.retrieval.group_moe import (
    BrainViTLatentMoE,
    DEFAULT_EXPERT_DIMS,
    DEFAULT_VAE_DIM,
    SHARED_FUSION_EXPERT_NAME,
    VAE_EXPERT_NAME,
)
from bha.models.encoders.brain_vit import (
    DEFAULT_BRAINVIT_READOUT,
    DEFAULT_BRAINVIT_TEMPORAL_POSITION_ENCODING,
)
from bha.data.things_eeg2 import EEGDataset
from bha.data.things_meg import MEGDataset
from bha.data import dataset_switch
from bha.data import nsd as nsd_mode
from bha.data import tvsd as tvsd_mode
from bha.training.pretrain import (
    IPTokenProjection,
    stratified_condition_split,
    validation_split_seed,
)


EXPERT_FILES = {
    "openclip": ("img_features",),
    "dinov2l": ("cls_features",),
    "mae": ("cls_features",),
    "dfn": ("cls_features",),
    VAE_EXPERT_NAME: ("img_vae_features", "vae_latents"),
}


class _GradientReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value: Tensor, scale: float) -> Tensor:
        ctx.scale = float(scale)
        return value.view_as(value)

    @staticmethod
    def backward(ctx, gradient: Tensor) -> tuple[Tensor, None]:
        return -ctx.scale * gradient, None


def gradient_reverse(value: Tensor, scale: float) -> Tensor:
    return _GradientReverse.apply(value, scale)


class EEGIndexView(Dataset):
    def __init__(self, dataset: Dataset):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        item = self.dataset[index]
        subject_id = int(item[7]) if len(item) > 7 else -1
        return item[0], int(item[6]), subject_id


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_tensor(path: Path, keys: tuple[str, ...]) -> Tensor:
    obj = load_checkpoint(path, map_location="cpu", weights_only=False)
    if 'img_features' in keys:
        from bha.data.visual_cache import validate_openclip_cache
        validate_openclip_cache(obj, path)
    if torch.is_tensor(obj):
        return obj.float().contiguous()
    for key in keys:
        if key in obj and torch.is_tensor(obj[key]):
            return obj[key].float().contiguous()
    raise KeyError(f"No key in {keys} found in {path}")


def multipositive_symmetric_nce(logits: Tensor, image_ids: Tensor) -> Tensor:
    positives = image_ids[:, None].eq(image_ids[None, :])
    negative_inf = torch.finfo(logits.dtype).min
    row_positive = torch.logsumexp(logits.masked_fill(~positives, negative_inf), dim=1)
    row_loss = torch.logsumexp(logits, dim=1) - row_positive
    col_logits = logits.T
    col_positive = torch.logsumexp(col_logits.masked_fill(~positives.T, negative_inf), dim=1)
    col_loss = torch.logsumexp(col_logits, dim=1) - col_positive
    return 0.5 * (row_loss.mean() + col_loss.mean())


def router_auxiliary(
    logits: Tensor, dense: Tensor, hard: Tensor, sparse_variant: bool
) -> tuple[Tensor, Tensor]:
    importance = dense.mean(dim=0)
    if sparse_variant:
        selected_per_row = hard.sum(dim=-1).clamp_min(1.0)
        load = (hard / selected_per_row[:, None]).mean(dim=0)
    else:
        load = dense.mean(dim=0)
    balance = dense.shape[-1] * torch.sum(importance * load)
    z_loss = torch.logsumexp(logits, dim=-1).square().mean()
    return balance, z_loss


def multihead_router_auxiliary(
    routing: dict[str, Tensor], min_effective_experts: float
) -> tuple[Tensor, Tensor, Tensor]:
    """Anti-collapse losses without forcing uniform expert probabilities."""

    dense = routing["dense_per_head"]
    effective = routing["weights_per_head"]
    logits = routing["logits"]
    num_experts = dense.shape[-1]
    if not 1.0 <= min_effective_experts <= float(num_experts):
        raise ValueError(
            "router_min_effective_experts must lie in "
            f"[1,{num_experts}], got {min_effective_experts}"
        )
    # Straight-through effective weights have sparse Top-k values forward and
    # dense-softmax gradients backward.  This makes the hinge observe actual
    # expert selection coverage instead of being fooled by high dense entropy.
    mean_per_head = effective.mean(dim=0)
    entropy_per_head = -(
        mean_per_head * mean_per_head.clamp_min(1e-8).log()
    ).sum(dim=-1)
    entropy_floor = dense.new_tensor(math.log(min_effective_experts))
    balance = F.relu(entropy_floor - entropy_per_head).square().mean()

    normalized = F.normalize(mean_per_head, dim=-1)
    similarity = normalized @ normalized.T
    if similarity.shape[0] > 1:
        mask = ~torch.eye(
            similarity.shape[0], dtype=torch.bool, device=similarity.device
        )
        # Heads may share useful experts, but near-identical routing above 0.9
        # is discouraged so they cannot all collapse in exactly the same way.
        diversity = F.relu(similarity[mask] - 0.9).square().mean()
    else:
        diversity = balance.new_zeros(())
    z_loss = torch.logsumexp(logits, dim=-1).square().mean()
    return balance, diversity, z_loss


def csls(score: Tensor, k: int = 10) -> Tensor:
    k = min(k, score.shape[0], score.shape[1])
    row_mean = score.topk(k, dim=1).values.mean(dim=1, keepdim=True)
    col_mean = score.topk(k, dim=0).values.mean(dim=0, keepdim=True)
    return 2 * score - row_mean - col_mean


def _tvsd_csls2(score: Tensor) -> dict[str, dict[str, float]]:
    """CSLS-2 entry reported next to CSLS-10 on TVSD (100-way test) only."""
    if not tvsd_mode.is_tvsd():
        return {}
    return {"csls2": topk_metrics(csls(score, 2))}


def topk_metrics(score: Tensor) -> dict[str, float]:
    n = score.shape[0]
    target = torch.arange(n, device=score.device)[:, None]
    forward = score.argsort(dim=1, descending=True)
    backward = score.T.argsort(dim=1, descending=True)
    return {
        "eeg_to_image_top1": (forward[:, :1] == target).any(1).float().mean().item(),
        "eeg_to_image_top5": (forward[:, :5] == target).any(1).float().mean().item(),
        "image_to_eeg_top1": (backward[:, :1] == target).any(1).float().mean().item(),
        "image_to_eeg_top5": (backward[:, :5] == target).any(1).float().mean().item(),
    }


def rectangular_topk_metrics(score: Tensor, target_columns: Tensor) -> dict[str, float]:
    """Top-k for a query-by-unique-gallery matrix."""
    ranking = score.argsort(dim=1, descending=True)
    top5_width = min(5, ranking.shape[1])
    return {
        "top1": (ranking[:, :1] == target_columns).any(1).float().mean().item(),
        "top5": (
            ranking[:, :top5_width] == target_columns
        ).any(1).float().mean().item(),
    }


def fit_anchor_fusion_weight(
    moe_score: Tensor,
    anchor_score: Tensor,
    target_columns: Tensor,
    grid_step: float,
) -> tuple[float, dict[str, float]]:
    """Fit one deployable anchor/MoE weight using validation labels only.

    Ties prefer the larger anchor weight, making the frozen K16 branch the
    conservative fallback when adding the new experts does not improve the
    held-out validation ranking.
    """
    if not 0.0 < grid_step <= 1.0:
        raise ValueError(f"anchor fusion grid step must be in (0, 1], got {grid_step}")
    steps = max(1, int(round(1.0 / grid_step)))
    candidates = torch.linspace(0.0, 1.0, steps + 1)
    best_weight = 1.0
    best_metrics = {"top1": -1.0, "top5": -1.0}
    for candidate in candidates.tolist():
        fused = candidate * anchor_score + (1.0 - candidate) * moe_score
        metrics = rectangular_topk_metrics(fused, target_columns)
        if (metrics["top1"], metrics["top5"], candidate) > (
            best_metrics["top1"],
            best_metrics["top5"],
            best_weight,
        ):
            best_weight = float(candidate)
            best_metrics = metrics
    return best_weight, best_metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--modality", choices=("eeg", "meg"), default="eeg"
    )
    parser.add_argument("--subject", default="sub-01")
    parser.add_argument(
        "--train-subjects",
        default="",
        help=(
            "Comma-separated training subjects for strict LOSO. The held-out "
            "test subject remains --subject. Training may use true seen-subject "
            "tokens; validation/test are always token-free."
        ),
    )
    parser.add_argument(
        "--evaluation-protocol",
        choices=("auto", "within_subject", "strict_loso", "pooled_within"),
        default="auto",
        help=(
            "Resolve how subject IDs are exposed at validation/test time. "
            "'auto' preserves the historical behavior: within_subject when "
            "--train-subjects is empty and strict_loso otherwise. "
            "Use pooled_within when one model is trained on multiple subjects "
            "and evaluated on those same subjects using their trained tokens."
        ),
    )
    parser.add_argument(
        "--eval-subjects",
        default="",
        help=(
            "Optional comma-separated subjects to evaluate after training. "
            "Multiple subjects are supported only by pooled_within and must "
            "all appear in --train-subjects."
        ),
    )
    parser.add_argument(
        "--disable-subject-token",
        action="store_true",
        help="Pass subject_ids=None in every train/validation/test forward.",
    )
    parser.add_argument(
        "--train-subject-token-keep-prob",
        type=float,
        default=1.0,
        help=(
            "For multi-subject training, keep true per-sample subject tokens "
            "with this batch-level probability. Validation/test remain token-free."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=("alignment", "router"), default="alignment")
    parser.add_argument(
        "--router-variant",
        default="equal",
        choices=(
            "equal",
            "static",
            "dense",
            "additive",
            "top1",
            "top2",
            "top4",
        ),
    )
    parser.add_argument(
        "--additive-gate-init",
        type=float,
        default=0.5,
        help=(
            "Initial independent sigmoid gate for additive routing. With four "
            "experts, 0.25 preserves unit total routed mass at initialization."
        ),
    )
    parser.add_argument(
        "--router-architecture",
        choices=("single", "multihead_residual", "multihead_shared"),
        default="single",
    )
    parser.add_argument("--multihead-num-heads", type=int, default=4)
    parser.add_argument("--multihead-head-dim", type=int, default=256)
    parser.add_argument("--multihead-num-experts", type=int, default=5)
    parser.add_argument("--multihead-expert-rank", type=int, default=64)
    parser.add_argument("--multihead-output-rank", type=int, default=128)
    parser.add_argument("--router-warmup-epochs", type=int, default=0)
    parser.add_argument("--router-dense-warmup-epochs", type=int, default=0)
    parser.add_argument("--router-temperature-start", type=float, default=1.0)
    parser.add_argument("--router-temperature-end", type=float, default=1.0)
    parser.add_argument("--router-temperature-epochs", type=int, default=1)
    parser.add_argument("--expert-dropout", type=float, default=0.0)
    parser.add_argument(
        "--router-min-effective-experts",
        type=float,
        default=1.0,
        help=(
            "Entropy-hinge floor for multi-head routing; 2.5 permits unequal "
            "usage while preventing single-expert collapse."
        ),
    )
    parser.add_argument("--lambda-router-head-diversity", type=float, default=0.0)
    parser.add_argument("--experts", nargs="+", default=list(DEFAULT_EXPERT_DIMS))
    parser.add_argument("--head-rank", type=int, default=256)
    parser.add_argument(
        "--head-architecture",
        choices=("factorized", "residual_concat"),
        default="factorized",
    )
    parser.add_argument("--grouped-h-input", action="store_true")
    parser.add_argument("--grouped-head-input", action="store_true")
    parser.add_argument("--grouped-direct-output", action="store_true")
    parser.add_argument("--grouped-shared-expert", action="store_true")
    parser.add_argument(
        "--grouped-soft-experts",
        action="store_true",
        help=(
            "Expand each semantic projection into an anchor plus a normalized "
            "soft mixture of K low-rank residual experts. The outer semantic "
            "router and the configured Shared gating policy remain unchanged."
        ),
    )
    parser.add_argument("--grouped-num-experts", type=int, default=4)
    parser.add_argument("--grouped-expert-rank", type=int, default=64)
    parser.add_argument("--grouped-router-hidden-dim", type=int, default=256)
    parser.add_argument("--grouped-router-epsilon", type=float, default=0.02)
    parser.add_argument("--grouped-residual-gate-init", type=float, default=0.0)
    parser.add_argument("--grouped-residual-dropout", type=float, default=0.1)
    parser.add_argument("--lambda-group-balance", type=float, default=0.0)
    parser.add_argument(
        "--train-grouped-soft-experts-only",
        action="store_true",
        help=(
            "Freeze the loaded retrieval model, including anchors, Shared path, "
            "visual adapters, and outer router; train only the new group routers "
            "and residual experts."
        ),
    )
    parser.add_argument(
        "--shared-fusion-expert",
        action="store_true",
        help=(
            "Add a fifth retrieval expert that jointly aligns BrainViT to a "
            "trainable OpenCLIP+DINO+MAE+DFN fused visual target."
        ),
    )
    parser.add_argument("--shared-expert-rank", type=int, default=256)
    parser.add_argument("--shared-expert-gate-init", type=float, default=0.01)
    parser.add_argument("--shared-router-init-weight", type=float, default=0.5)
    parser.add_argument(
        "--shared-fusion-arch",
        choices=("sum", "gated", "attention", "concat_mlp", "bilinear"),
        default="sum",
    )
    parser.add_argument("--shared-fusion-hidden-dim", type=int, default=1024)
    parser.add_argument("--shared-fusion-proj-depth", type=int, default=1)
    parser.add_argument("--shared-fusion-refine-depth", type=int, default=1)
    parser.add_argument(
        "--init-shared-visual-projector",
        type=Path,
        help=(
            "Initialize the always-on shared visual fusion projector from the "
            "patch_proj.pth produced by BrainViT fused-space pretraining."
        ),
    )
    parser.add_argument(
        "--freeze-shared-visual-projector",
        action="store_true",
        help=(
            "Keep the initialized shared fusion target byte-stable while the "
            "retrieval-private brain experts and native visual adapters train."
        ),
    )
    parser.add_argument(
        "--always-on-shared-expert",
        action="store_true",
        help=(
            "Keep the shared retrieval expert outside the router and add routed "
            "native experts only as a residual score refinement."
        ),
    )
    parser.add_argument(
        "--specific-residual-gate-init", type=float, default=0.5
    )
    parser.add_argument(
        "--retrieval-private-adapter",
        action="store_true",
        help=(
            "Insert a retrieval-only residual adapter after native BrainViT h."
        ),
    )
    parser.add_argument("--retrieval-private-rank", type=int, default=512)
    parser.add_argument("--retrieval-private-depth", type=int, default=2)
    parser.add_argument("--retrieval-private-gate-init", type=float, default=0.01)
    parser.add_argument(
        "--detach-native-for-retrieval",
        action="store_true",
        help=(
            "Stop all retrieval losses at native BrainViT h; intended with a "
            "retrieval-private adapter and a frozen native BrainViT."
        ),
    )
    parser.add_argument(
        "--vae-expert",
        action="store_true",
        help="Add a frozen-target SDXL VAE posterior-mean reconstruction expert.",
    )
    parser.add_argument("--vae-dim", type=int, default=DEFAULT_VAE_DIM)
    parser.add_argument("--vae-head-rank", type=int, default=256)
    parser.add_argument(
        "--vae-head-architecture",
        choices=("factorized", "residual_concat", "deep_residual"),
        default="factorized",
    )
    parser.add_argument("--vae-head-depth", type=int, default=3)
    parser.add_argument("--visual-adapters", action="store_true")
    parser.add_argument(
        "--adapt-openclip",
        action="store_true",
        help=(
            "Give the OpenCLIP retrieval branch the same trainable residual visual "
            "adapter as the other semantic experts. The native reconstruction "
            "interface remains separate and frozen."
        ),
    )
    parser.add_argument("--visual-adapter-rank", type=int, default=512)
    parser.add_argument("--visual-adapter-gamma-init", type=float, default=0.1)
    parser.add_argument(
        "--openclip-reconstruction-head",
        action="store_true",
        help="Add an independent EEG head targeting native OpenCLIP global features.",
    )
    parser.add_argument("--reconstruction-head-rank", type=int, default=256)
    parser.add_argument(
        "--reconstruction-head-architecture",
        choices=(
            "factorized",
            "residual_concat",
            "deep_residual",
            "native_geometry",
        ),
        default="residual_concat",
    )
    parser.add_argument("--reconstruction-head-depth", type=int, default=3)
    parser.add_argument(
        "--openclip-feature-discriminator",
        action="store_true",
        help=(
            "Train a native-vs-brain OpenCLIP feature discriminator. A gradient "
            "reversal layer updates only the detached reconstruction head path."
        ),
    )
    parser.add_argument("--discriminator-hidden-dim", type=int, default=512)
    parser.add_argument(
        "--openclip-adversarial-grl",
        type=float,
        default=0.0,
        help="Gradient-reversal strength seen by the OpenCLIP reconstruction head.",
    )
    parser.add_argument(
        "--alignment-fused-loss",
        action="store_true",
        help="Also optimize score-level fusion while training independent expert alignments.",
    )
    parser.add_argument("--num-queries", type=int, default=16)
    parser.add_argument(
        "--transformer-layers",
        type=int,
        default=1,
        help="Number of BrainViT channel-Transformer layers.",
    )
    parser.add_argument(
        "--electrode-position-encoding",
        choices=(
            "learned_id",
            "montage_rope_2d",
            "learned_id_plus_montage_rope_2d",
        ),
        default="learned_id_plus_montage_rope_2d",
        help=(
            "Use the learned absolute electrode-ID table or the fixed "
            "THINGS-EEG2 montage (x,y) 2-D RoPE."
        ),
    )
    parser.add_argument(
        "--brainvit-readout",
        default=DEFAULT_BRAINVIT_READOUT,
        help=(
            "BrainViT sensor readout (default: query-free physical "
            "canonicalisation plus the full ATMS-v2 path)."
        ),
    )
    parser.add_argument(
        "--temporal-position-encoding",
        choices=(
            "learned_linear",
            "sincos_init",
            "dct_init",
            "fixed_sincos",
            "fixed_dct",
        ),
        default=DEFAULT_BRAINVIT_TEMPORAL_POSITION_ENCODING,
        help="Initialisation/freeze mode for the per-sensor time projection.",
    )
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--brain-lr",
        type=float,
        default=None,
        help=(
            "Optional BrainViT-only learning rate. When set, all non-BrainViT "
            "retrieval parameters continue to use --lr."
        ),
    )
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--lambda-independent",
        type=float,
        default=1.0,
        help="Auxiliary weight for the mean of per-expert retrieval losses.",
    )
    parser.add_argument("--lambda-fused", type=float, default=1.0)
    parser.add_argument(
        "--lambda-shared",
        type=float,
        default=1.0,
        help="Independent retrieval weight for the fused-vision shared expert.",
    )
    parser.add_argument("--lambda-geometry", type=float, default=0.0)
    parser.add_argument(
        "--lambda-openclip-mse",
        type=float,
        default=0.0,
        help=(
            "Raw-feature MSE between the brain OpenCLIP expert and the frozen native "
            "OpenCLIP projected global image feature. Default 0 preserves prior runs."
        ),
    )
    parser.add_argument(
        "--lambda-openclip-reconstruction-mse",
        type=float,
        default=0.0,
        help="Native OpenCLIP MSE applied only to the independent reconstruction head.",
    )
    parser.add_argument(
        "--lambda-openclip-reconstruction-cosine",
        type=float,
        default=0.0,
        help="Paired cosine loss applied only to the independent reconstruction head.",
    )
    parser.add_argument(
        "--lambda-openclip-reconstruction-biclip",
        type=float,
        default=0.0,
        help=(
            "Multi-positive symmetric InfoNCE in the native OpenCLIP global "
            "feature space, applied only to the independent reconstruction head."
        ),
    )
    parser.add_argument(
        "--lambda-openclip-reconstruction-standardized-mse",
        type=float,
        default=0.0,
        help=(
            "Per-dimension MSE after standardizing native OpenCLIP features "
            "with statistics estimated from training image targets only."
        ),
    )
    parser.add_argument(
        "--lambda-openclip-reconstruction-gram",
        type=float,
        default=0.0,
        help=(
            "MSE between normalized within-batch image-similarity Gram matrices. "
            "Repeated EEG trials are averaged by image ID before this loss."
        ),
    )
    parser.add_argument(
        "--openclip-reconstruction-temperature",
        type=float,
        default=0.07,
        help="Fixed temperature for reconstruction-head BiCLIP losses.",
    )
    parser.add_argument(
        "--lambda-openclip-reconstruction-ip-mse",
        type=float,
        default=0.0,
        help="MSE after the frozen IP-Adapter image_proj (4x2048 tokens).",
    )
    parser.add_argument(
        "--lambda-openclip-reconstruction-ip-cosine",
        type=float,
        default=0.0,
        help="Paired cosine loss on flattened frozen IP-Adapter tokens.",
    )
    parser.add_argument(
        "--ip-adapter-path",
        type=Path,
        help=(
            "IP-Adapter safetensors containing image_proj.*; required when an "
            "OpenCLIP reconstruction IP-token loss is enabled."
        ),
    )
    parser.add_argument(
        "--lambda-vae-mse",
        type=float,
        default=0.0,
        help="Raw MSE from the VAE-z brain expert to the frozen native VAE mean.",
    )
    parser.add_argument(
        "--lambda-vae-cosine",
        type=float,
        default=0.0,
        help="Optional paired cosine loss for VAE-z; zero keeps the initial sweep pure MSE.",
    )
    parser.add_argument("--lambda-balance", type=float, default=0.01)
    parser.add_argument("--lambda-z", type=float, default=0.001)
    parser.add_argument(
        "--freeze-brain",
        action="store_true",
        help="Freeze only the pretrained BrainViT trunk while training new experts.",
    )
    parser.add_argument(
        "--anchor-visual-proj",
        type=Path,
        help=(
            "Frozen K16 patch_proj.pth used to reconstruct the original four-model "
            "visual target as a retrieval anchor."
        ),
    )
    parser.add_argument("--anchor-openclip-train", type=Path)
    parser.add_argument("--anchor-openclip-test", type=Path)
    parser.add_argument(
        "--lambda-anchor-retrieval",
        type=float,
        default=0.0,
        help="Symmetric contrastive loss from shared BrainViT h to the frozen K16 target.",
    )
    parser.add_argument(
        "--lambda-anchor-mse",
        type=float,
        default=0.0,
        help="Optional raw-space MSE from shared BrainViT h to the frozen K16 target.",
    )
    parser.add_argument(
        "--anchor-fusion-grid-step",
        type=float,
        default=0.05,
        help=(
            "Validation-only grid step for the deployable score fusion "
            "w*S_anchor + (1-w)*S_MoE."
        ),
    )
    parser.add_argument("--freeze-backbone-heads", action="store_true")
    parser.add_argument(
        "--train-vae-head-only",
        action="store_true",
        help="Freeze the existing four-expert model and warm up only the new VAE-z head.",
    )
    parser.add_argument(
        "--detach-vae-trunk",
        action="store_true",
        help=(
            "Apply a gradient firewall at shared h for VAE-z. The VAE head learns "
            "during the same run, while its pixel-geometry loss cannot update BrainViT."
        ),
    )
    parser.add_argument(
        "--train-reconstruction-heads-only",
        action="store_true",
        help=(
            "Freeze the retrieval model and train only the independent native "
            "OpenCLIP reconstruction head and/or VAE-z head."
        ),
    )
    parser.add_argument(
        "--train-openclip-reconstruction-head-only",
        action="store_true",
        help=(
            "Freeze the complete retrieval/VAE model and train only the native "
            "OpenCLIP reconstruction head."
        ),
    )
    initialization = parser.add_mutually_exclusive_group(required=True)
    initialization.add_argument(
        "--init-checkpoint",
        type=Path,
        help="Initialize from a BrainViT or LatentMoE checkpoint.",
    )
    initialization.add_argument(
        "--random-init",
        action="store_true",
        help=(
            "Train BrainViT and all requested alignment modules from their seeded "
            "random initialization; do not load pretrained model weights."
        ),
    )
    parser.add_argument("--data-root", type=Path, default=_BHA_DATA / 'THINGS-EEG2/Preprocessed_data_250Hz')
    parser.add_argument("--training-images", type=Path, default=_BHA_DATA / 'THINGS-EEG2/images_set/training_images')
    parser.add_argument("--test-images", type=Path, default=_BHA_DATA / 'THINGS-EEG2/images_set/test_images')
    parser.add_argument("--openclip-train", type=Path, required=True)
    parser.add_argument("--openclip-test", type=Path, required=True)
    parser.add_argument("--dinov2l-train", type=Path, default=_BHA_DATA / 'vision_cls/dinov2l/dinov2l_layer12_cls_train.pt')
    parser.add_argument("--dinov2l-test", type=Path, default=_BHA_DATA / 'vision_cls/dinov2l/dinov2l_layer12_cls_test.pt')
    parser.add_argument("--mae-train", type=Path, default=_BHA_DATA / 'vision_cls/mae/mae_layer18_cls_train.pt')
    parser.add_argument("--mae-test", type=Path, default=_BHA_DATA / 'vision_cls/mae/mae_layer18_cls_test.pt')
    parser.add_argument("--dfn-train", type=Path, default=_BHA_DATA / 'vision_cls/dfn/dfn_layer6_cls_train.pt')
    parser.add_argument("--dfn-test", type=Path, default=_BHA_DATA / 'vision_cls/dfn/dfn_layer6_cls_test.pt')
    parser.add_argument("--vae-train", type=Path)
    parser.add_argument("--vae-test", type=Path)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    parser.add_argument(
        "--checkpoint-metric",
        choices=("loss", "raw_top1", "reconstruction"),
        default="loss",
        help=(
            "Select/early-stop checkpoints by total validation loss or by raw "
            "fused validation EEG-to-image Top-1 (Top-5 tie-breaker)."
        ),
    )
    parser.add_argument(
        "--dual-retrieval-checkpoints",
        action="store_true",
        help=(
            "From one training trajectory, save both best_loss.pt and "
            "best_raw_top1.pt. Early stopping waits until neither validation "
            "criterion has improved for --patience epochs."
        ),
    )
    return parser


def parse_args() -> argparse.Namespace:
    parser = build_parser()
    dataset_switch.add_dataset_argument(parser)
    parser.add_argument("--nsd-absorb-val", default="",
                        help="--dataset nsd: subjects (or 'all') whose validation images are "
                             "added to training (MindEye2 protocol, final fine-tuning).")
    parser.add_argument("--fixed-epochs", type=int, default=0,
                        help="Train exactly this many epochs and keep the last weights "
                             "(no validation selection); 0 = early stopping.")
    args = parser.parse_args()
    dataset_switch.apply_dataset(args.dataset, args.data_root)
    nsd_mode.absorb_validation(args.nsd_absorb_val)
    return args


def training_subjects(args: argparse.Namespace) -> list[str]:
    subjects = [
        item.strip() for item in str(args.train_subjects).split(",") if item.strip()
    ]
    return subjects or [args.subject]


def resolved_evaluation_protocol(args: argparse.Namespace) -> str:
    requested = str(getattr(args, "evaluation_protocol", "auto"))
    if requested != "auto":
        return requested
    return "strict_loso" if args.train_subjects else "within_subject"


def evaluation_subjects(args: argparse.Namespace) -> list[str]:
    subjects = [
        item.strip()
        for item in str(getattr(args, "eval_subjects", "")).split(",")
        if item.strip()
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
        protocol = resolved_evaluation_protocol(args)
        if protocol != "pooled_within" and not training:
            return None
        if batch_subject_ids is None:
            if training:
                raise RuntimeError(
                    "Multi-subject training batch is missing subject IDs"
                )
            subject_number = int(args.subject.rsplit("-", 1)[-1]) - 1
            ids = torch.full(
                (batch_size,), subject_number, dtype=torch.long, device=device
            )
        else:
            ids = batch_subject_ids.to(device=device, dtype=torch.long)
        if (
            training
            and torch.rand((), device=device)
            >= args.train_subject_token_keep_prob
        ):
            return None
        return ids
    # Canonical EEG and MEG both use dataset-native zero-based IDs.  Keeping
    # the filename suffix one-based here silently selected a different frozen
    # Stage-0 subject-token row during Stage 1/2.
    subject_number = int(args.subject.rsplit("-", 1)[-1]) - 1
    return torch.full(
        (batch_size,), subject_number, dtype=torch.long, device=device
    )


def montage_ids_for_batch(
    args: argparse.Namespace,
    batch_size: int,
    device: torch.device | str,
    batch_subject_ids: Tensor | None,
) -> Tensor | None:
    """Keep fixed sensor metadata available when learned subject tokens are off."""

    if args.electrode_position_encoding == "learned_id":
        return None
    if batch_subject_ids is not None and torch.all(batch_subject_ids >= 0):
        return batch_subject_ids.to(device=device, dtype=torch.long)
    subject_number = int(args.subject.rsplit("-", 1)[-1])
    return torch.full(
        (batch_size,), subject_number - 1, dtype=torch.long, device=device
    )


def make_dataset(args: argparse.Namespace, train: bool) -> Dataset:
    subjects = training_subjects(args) if train else [args.subject]
    if nsd_mode.is_nsd():
        # --dataset nsd: one NSD dataset over all requested subjects; every row
        # carries its subject (adapter routing) and its feature-table index.
        return EEGIndexView(
            nsd_mode.NSDDataset(
                data_path=str(args.data_root),
                subjects=subjects,
                train=train,
                features_path=str(args.openclip_train.parent),
                return_subject_id=True,
            )
        )

    def build(subject_list: list[str], return_subject_id: bool) -> EEGIndexView:
        dataset_class = MEGDataset if args.modality == "meg" else EEGDataset
        return EEGIndexView(
            dataset_class(
                data_path=str(args.data_root),
                subjects=subject_list,
                train=train,
                time_window=[0, 1.0],
                img_directory_training=str(args.training_images),
                img_directory_test=str(args.test_images),
                features_path=str(args.openclip_train.parent),
                mix_avg_repetitions=(train and args.modality == "eeg"),
                mix_diverse_k=False,
                return_subject_id=return_subject_id,
            )
        )

    # Avoid one giant torch.cat over all nine LOSO subjects.  Per-subject
    # datasets retain identical block ordering and true zero-based IDs while
    # eliminating the large redundant concatenation allocation.
    if train and len(subjects) > 1:
        return ConcatDataset(
            [build([subject], return_subject_id=True) for subject in subjects]
        )
    needs_montage_ids = args.electrode_position_encoding != "learned_id"
    return build(
        subjects,
        return_subject_id=bool(
            needs_montage_ids or (train and args.train_subjects)
        ),
    )


def feature_paths(args: argparse.Namespace, split: str) -> dict[str, Path]:
    paths = {name: getattr(args, f"{name}_{split}") for name in args.experts}
    if args.vae_expert:
        path = getattr(args, f"vae_{split}")
        if path is None:
            raise ValueError(f"--vae-{split} is required with --vae-expert")
        paths[VAE_EXPERT_NAME] = path
    return paths


@torch.no_grad()
def build_anchor_visual_targets(
    args: argparse.Namespace,
    semantic_features: dict[str, Tensor],
    split: str,
) -> Tensor | None:
    """Replay the exact frozen visual fusion target used by K16 pretraining."""
    if args.anchor_visual_proj is None:
        return None
    openclip_path = getattr(args, f"anchor_openclip_{split}")
    if openclip_path is None:
        raise ValueError(
            f"--anchor-openclip-{split} is required with --anchor-visual-proj"
        )
    from bha.models.encoders.atms import build_fusion_projector

    projector = build_fusion_projector(
        fusion_type="mae,dinov2l,dfn",
        fusion_arch="sum",
        out_dim=1024,
        hidden_dim=1024,
        cls_dim=1024,
        extra_source_dims={"dinov2l": 1024, "mae": 1024, "dfn": 768},
        proj_depth=1,
        refine_depth=1,
    )
    state = load_checkpoint(args.anchor_visual_proj, map_location="cpu", weights_only=False)
    projector.load_state_dict(state, strict=True)
    projector.to(args.device).eval().requires_grad_(False)
    openclip = load_tensor(openclip_path, EXPERT_FILES["openclip"])
    expected_rows = semantic_features["dinov2l"].shape[0]
    if openclip.shape != (expected_rows, 1024):
        raise RuntimeError(
            f"Bad K16 anchor OpenCLIP {split} shape: {tuple(openclip.shape)}"
        )
    outputs: list[Tensor] = []
    chunk_size = max(1, args.eval_batch_size)
    for start in range(0, expected_rows, chunk_size):
        stop = min(start + chunk_size, expected_rows)
        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=args.device.startswith("cuda"),
        ):
            target = projector(
                openclip[start:stop].to(args.device, non_blocking=True),
                dinov2l=semantic_features["dinov2l"][start:stop].to(
                    args.device, non_blocking=True
                ),
                mae=semantic_features["mae"][start:stop].to(
                    args.device, non_blocking=True
                ),
                dfn=semantic_features["dfn"][start:stop].to(
                    args.device, non_blocking=True
                ),
            )
        outputs.append(target.float().cpu())
    del projector
    return torch.cat(outputs).contiguous()


def average_features_by_image_id(
    features: Tensor, image_ids: Tensor
) -> tuple[Tensor, Tensor]:
    """Differentiably average repeated EEG predictions for one image target."""
    unique_ids, inverse = torch.unique(
        image_ids, sorted=True, return_inverse=True
    )
    sums = features.new_zeros((unique_ids.numel(), features.shape[-1]))
    sums.index_add_(0, inverse, features)
    counts = torch.bincount(
        inverse, minlength=unique_ids.numel()
    ).to(features.dtype).unsqueeze(-1)
    return sums / counts.clamp_min(1.0), unique_ids


def normalized_gram_loss(
    prediction: Tensor, target: Tensor, image_ids: Tensor
) -> Tensor:
    prediction, unique_ids = average_features_by_image_id(
        prediction, image_ids
    )
    target, target_ids = average_features_by_image_id(target, image_ids)
    if not torch.equal(unique_ids, target_ids):
        raise RuntimeError("Prediction/target image IDs diverged in Gram loss")
    prediction = F.normalize(prediction, dim=-1)
    target = F.normalize(target, dim=-1)
    return F.mse_loss(prediction @ prediction.T, target @ target.T)


def compute_batch(
    model: BrainViTLatentMoE,
    eeg: Tensor,
    image_ids: Tensor,
    batch_subject_ids: Tensor | None,
    targets: dict[str, Tensor],
    anchor_targets: Tensor | None,
    ip_token_projection: IPTokenProjection | None,
    openclip_standardization: tuple[Tensor, Tensor] | None,
    args: argparse.Namespace,
    train: bool,
) -> tuple[Tensor, dict[str, float]]:
    subject_ids = subject_ids_for_batch(
        args,
        eeg.shape[0],
        eeg.device,
        training=train,
        batch_subject_ids=batch_subject_ids,
    )
    montage_subject_ids = montage_ids_for_batch(
        args, eeg.shape[0], eeg.device, batch_subject_ids
    )
    reconstruction_latents = None
    routing_state: dict[str, Tensor] | None = None
    group_routing_state: dict[str, Tensor] | None = None
    routed_shared_prediction: Tensor | None = None
    if model.reconstruction_head_architecture == "native_geometry":
        brain, reconstruction_latents = (
            model.forward_brain_with_resampler_latents(
                eeg,
                subject_ids,
                montage_subject_ids=montage_subject_ids,
            )
        )
        if model.multihead_residual_enabled:
            all_predictions, routing_state = model.forward_multihead_experts(
                brain, args.router_variant, training=train
            )
            predicted = {
                name: all_predictions[name]
                for name in model.expert_names
                if name in all_predictions
            }
            routed_shared_prediction = all_predictions.get(
                SHARED_FUSION_EXPERT_NAME
            )
        else:
            if model.grouped_soft_experts_enabled:
                predicted, group_routing_state = model.forward_grouped_experts(brain)
            else:
                predicted = model.forward_experts(brain)
    else:
        brain = model.forward_brain(
            eeg,
            subject_ids,
            montage_subject_ids=montage_subject_ids,
        )
        brain = model.forward_retrieval_brain(brain)
        if model.multihead_residual_enabled:
            all_predictions, routing_state = model.forward_multihead_experts(
                brain, args.router_variant, training=train
            )
            predicted = {
                name: all_predictions[name]
                for name in model.expert_names
                if name in all_predictions
            }
            routed_shared_prediction = all_predictions.get(
                SHARED_FUSION_EXPERT_NAME
            )
        else:
            if model.grouped_soft_experts_enabled:
                predicted, group_routing_state = model.forward_grouped_experts(brain)
            else:
                predicted = model.forward_experts(brain)
    if args.detach_vae_trunk and VAE_EXPERT_NAME in model.expert_names:
        predicted[VAE_EXPERT_NAME] = model.heads[VAE_EXPERT_NAME](brain.detach())
    cosine_scores: list[Tensor] = []
    shared_cosine: Tensor | None = None
    expert_losses: list[Tensor] = []
    cpu_image_ids = image_ids.detach().cpu()
    native_targets = {
        name: targets[name][cpu_image_ids].to(eeg.device, non_blocking=True)
        for name in model.expert_names
    }
    aligned_targets = model.forward_visual(native_targets)
    zero = brain.new_zeros(())
    shared_loss = zero
    if model.shared_fusion_expert_enabled:
        shared_prediction = (
            routed_shared_prediction
            if routed_shared_prediction is not None
            else model.forward_shared_expert(brain)
        ).float()
        shared_target = model.forward_shared_visual(native_targets).float()
        shared_cosine = (
            F.normalize(shared_prediction, dim=-1)
            @ F.normalize(shared_target, dim=-1).T
        )
        if not model.always_on_shared_expert:
            cosine_scores.append(shared_cosine)
        shared_loss = multipositive_symmetric_nce(
            model.expert_scale(SHARED_FUSION_EXPERT_NAME) * shared_cosine,
            image_ids,
        )
    anchor_retrieval_loss = zero
    anchor_mse_loss = zero
    if anchor_targets is not None:
        anchor_target = anchor_targets[cpu_image_ids].to(
            eeg.device, non_blocking=True
        ).float()
        anchor_cosine = (
            F.normalize(brain.float(), dim=-1)
            @ F.normalize(anchor_target, dim=-1).T
        )
        anchor_retrieval_loss = multipositive_symmetric_nce(
            model.brain.get_logit_scale() * anchor_cosine,
            image_ids,
        )
        anchor_mse_loss = F.mse_loss(brain.float(), anchor_target)
    openclip_mse_loss = zero
    openclip_paired_cosine = zero
    if "openclip" in predicted:
        openclip_prediction = predicted["openclip"].float()
        openclip_native_target = native_targets["openclip"].float()
        openclip_mse_loss = F.mse_loss(
            openclip_prediction, openclip_native_target
        )
        openclip_paired_cosine = F.cosine_similarity(
            openclip_prediction, openclip_native_target, dim=-1
        ).mean()
    openclip_reconstruction_mse_loss = zero
    openclip_reconstruction_cosine_loss = zero
    openclip_reconstruction_paired_cosine = zero
    openclip_reconstruction_biclip_loss = zero
    openclip_reconstruction_standardized_mse_loss = zero
    openclip_reconstruction_gram_loss = zero
    openclip_reconstruction_ip_mse_loss = zero
    openclip_reconstruction_ip_cosine_loss = zero
    openclip_reconstruction_ip_paired_cosine = zero
    openclip_adversarial_loss = zero
    openclip_discriminator_accuracy = zero
    if model.openclip_reconstruction_head is not None:
        openclip_reconstruction_prediction = model.forward_openclip_reconstruction(
            brain,
            latents=reconstruction_latents,
            detach_brain=True,
        ).float()
        openclip_native_target = native_targets["openclip"].float()
        openclip_reconstruction_mse_loss = F.mse_loss(
            openclip_reconstruction_prediction, openclip_native_target
        )
        openclip_reconstruction_paired_cosine = F.cosine_similarity(
            openclip_reconstruction_prediction, openclip_native_target, dim=-1
        ).mean()
        openclip_reconstruction_cosine_loss = (
            1.0 - openclip_reconstruction_paired_cosine
        )
        if args.lambda_openclip_reconstruction_standardized_mse:
            if openclip_standardization is None:
                raise RuntimeError(
                    "Standardized OpenCLIP MSE requested without train statistics"
                )
            target_mean, target_std = openclip_standardization
            openclip_reconstruction_standardized_mse_loss = F.mse_loss(
                (openclip_reconstruction_prediction - target_mean) / target_std,
                (openclip_native_target - target_mean) / target_std,
            )
        if args.lambda_openclip_reconstruction_gram:
            openclip_reconstruction_gram_loss = normalized_gram_loss(
                openclip_reconstruction_prediction,
                openclip_native_target,
                image_ids,
            )
        if args.lambda_openclip_reconstruction_biclip:
            openclip_reconstruction_logits = (
                F.normalize(openclip_reconstruction_prediction, dim=-1)
                @ F.normalize(openclip_native_target, dim=-1).T
            ) / args.openclip_reconstruction_temperature
            openclip_reconstruction_biclip_loss = multipositive_symmetric_nce(
                openclip_reconstruction_logits, image_ids
            )
        if ip_token_projection is not None:
            with torch.no_grad():
                openclip_native_tokens = ip_token_projection(
                    openclip_native_target
                ).float()
            openclip_reconstruction_tokens = ip_token_projection(
                openclip_reconstruction_prediction
            ).float()
            openclip_reconstruction_ip_mse_loss = F.mse_loss(
                openclip_reconstruction_tokens, openclip_native_tokens
            )
            prediction_tokens_flat = openclip_reconstruction_tokens.flatten(1)
            native_tokens_flat = openclip_native_tokens.flatten(1)
            openclip_reconstruction_ip_paired_cosine = F.cosine_similarity(
                prediction_tokens_flat, native_tokens_flat, dim=-1
            ).mean()
            openclip_reconstruction_ip_cosine_loss = (
                1.0 - openclip_reconstruction_ip_paired_cosine
            )
        if model.openclip_feature_discriminator is not None:
            predicted_logits = model.openclip_feature_discriminator(
                gradient_reverse(
                    openclip_reconstruction_prediction,
                    args.openclip_adversarial_grl,
                )
            )
            native_logits = model.openclip_feature_discriminator(
                openclip_native_target.detach()
            )
            openclip_adversarial_loss = 0.5 * (
                F.binary_cross_entropy_with_logits(
                    predicted_logits, torch.zeros_like(predicted_logits)
                )
                + F.binary_cross_entropy_with_logits(
                    native_logits, torch.ones_like(native_logits)
                )
            )
            openclip_discriminator_accuracy = 0.5 * (
                (predicted_logits < 0).float().mean()
                + (native_logits >= 0).float().mean()
            )
    vae_mse_loss = zero
    vae_cosine_loss = zero
    vae_paired_cosine = zero
    if VAE_EXPERT_NAME in model.expert_names:
        vae_prediction = predicted[VAE_EXPERT_NAME].float()
        vae_native_target = native_targets[VAE_EXPERT_NAME].float()
        vae_mse_loss = F.mse_loss(vae_prediction, vae_native_target)
        vae_paired_cosine = F.cosine_similarity(
            vae_prediction, vae_native_target, dim=-1
        ).mean()
        vae_cosine_loss = 1.0 - vae_paired_cosine
    geometry_terms: list[Tensor] = []
    active_retrieval_experts = (
        () if model.sharedspace_multihead_enabled else model.retrieval_expert_names
    )
    for name in active_retrieval_experts:
        pred = F.normalize(predicted[name].float(), dim=-1)
        target = F.normalize(aligned_targets[name].float(), dim=-1)
        cosine = pred @ target.T
        cosine_scores.append(cosine)
        expert_losses.append(
            multipositive_symmetric_nce(model.expert_scale(name) * cosine, image_ids)
        )
        if name in model.visual_adapters:
            geometry_terms.append(
                (1.0 - F.cosine_similarity(
                    aligned_targets[name].float(), native_targets[name].float(), dim=-1
                )).mean()
            )
    independent_loss = (
        torch.stack(expert_losses).mean() if expert_losses else zero
    )
    anchor_independent_loss = independent_loss.new_zeros(())
    post_independent_loss = independent_loss
    if args.grouped_head_input:
        anchor_independent_loss = torch.stack([
            multipositive_symmetric_nce(
                model.expert_scale(name) * (
                    F.normalize(model.joint_anchor_outputs[name].float(), dim=-1)
                    @ F.normalize(aligned_targets[name].float(), dim=-1).T), image_ids)
            for name in active_retrieval_experts
        ]).mean()
        # Fixed total native supervision weight, equally split across head and MoE.
        independent_loss = 0.5 * (anchor_independent_loss + post_independent_loss)
    geometry_loss = (
        torch.stack(geometry_terms).mean()
        if geometry_terms
        else independent_loss.new_zeros(())
    )
    group_balance_loss = zero
    group_router_entropy = zero
    group_router_effective_experts = zero
    if group_routing_state is not None:
        group_weights = group_routing_state["weights"]
        group_mean = group_weights.mean(dim=0)
        num_group_experts = group_weights.shape[-1]
        group_balance_loss = num_group_experts * (
            (group_mean - 1.0 / num_group_experts).square().sum(dim=-1).mean()
        )
        per_sample_entropy = -(
            group_weights * group_weights.clamp_min(1e-8).log()
        ).sum(dim=-1)
        group_router_entropy = per_sample_entropy.mean()
        group_router_effective_experts = per_sample_entropy.exp().mean()
    reconstruction_selection_loss = (
        args.lambda_openclip_reconstruction_mse
        * openclip_reconstruction_mse_loss
        + args.lambda_openclip_reconstruction_cosine
        * openclip_reconstruction_cosine_loss
        + args.lambda_openclip_reconstruction_biclip
        * openclip_reconstruction_biclip_loss
        + args.lambda_openclip_reconstruction_standardized_mse
        * openclip_reconstruction_standardized_mse_loss
        + args.lambda_openclip_reconstruction_gram
        * openclip_reconstruction_gram_loss
        + args.lambda_openclip_reconstruction_ip_mse
        * openclip_reconstruction_ip_mse_loss
        + args.lambda_openclip_reconstruction_ip_cosine
        * openclip_reconstruction_ip_cosine_loss
        + args.lambda_vae_mse * vae_mse_loss
        + args.lambda_vae_cosine * vae_cosine_loss
    )
    values = {
        "shared_loss": shared_loss.item(),
        "independent_loss": independent_loss.item(),
        "anchor_independent_loss": anchor_independent_loss.item(),
        "post_independent_loss": post_independent_loss.item(),
        "geometry_loss": geometry_loss.item(),
        "group_balance_loss": group_balance_loss.item(),
        "group_router_entropy": group_router_entropy.item(),
        "group_router_effective_experts": group_router_effective_experts.item(),
        "openclip_mse_loss": openclip_mse_loss.item(),
        "openclip_paired_cosine": openclip_paired_cosine.item(),
        "openclip_reconstruction_mse_loss": (
            openclip_reconstruction_mse_loss.item()
        ),
        "openclip_reconstruction_cosine_loss": (
            openclip_reconstruction_cosine_loss.item()
        ),
        "openclip_reconstruction_paired_cosine": (
            openclip_reconstruction_paired_cosine.item()
        ),
        "openclip_reconstruction_biclip_loss": (
            openclip_reconstruction_biclip_loss.item()
        ),
        "openclip_reconstruction_standardized_mse_loss": (
            openclip_reconstruction_standardized_mse_loss.item()
        ),
        "openclip_reconstruction_gram_loss": (
            openclip_reconstruction_gram_loss.item()
        ),
        "openclip_reconstruction_ip_mse_loss": (
            openclip_reconstruction_ip_mse_loss.item()
        ),
        "openclip_reconstruction_ip_cosine_loss": (
            openclip_reconstruction_ip_cosine_loss.item()
        ),
        "openclip_reconstruction_ip_paired_cosine": (
            openclip_reconstruction_ip_paired_cosine.item()
        ),
        "openclip_adversarial_loss": openclip_adversarial_loss.item(),
        "openclip_discriminator_accuracy": (
            openclip_discriminator_accuracy.item()
        ),
        "vae_mse_loss": vae_mse_loss.item(),
        "vae_cosine_loss": vae_cosine_loss.item(),
        "vae_paired_cosine": vae_paired_cosine.item(),
        "reconstruction_selection_loss": reconstruction_selection_loss.item(),
        "anchor_retrieval_loss": anchor_retrieval_loss.item(),
        "anchor_mse_loss": anchor_mse_loss.item(),
        **{
            f"loss_{name}": loss.item()
            for name, loss in zip(model.retrieval_expert_names, expert_losses)
        },
    }
    if model.sharedspace_multihead_enabled:
        if routing_state is None or shared_cosine is None:
            raise RuntimeError("Shared-space Multi-Head MoE is missing routing state")
        balance, head_diversity, z_loss = multihead_router_auxiliary(
            routing_state, args.router_min_effective_experts
        )
        fused_loss = shared_loss
        loss = (
            args.lambda_fused * fused_loss
            + args.lambda_shared * shared_loss
            + args.lambda_balance * balance
            + args.lambda_router_head_diversity * head_diversity
            + args.lambda_z * z_loss
        )
        values.update(
            fused_loss=fused_loss.item(),
            balance_loss=balance.item(),
            router_head_diversity_loss=head_diversity.item(),
            z_loss=z_loss.item(),
            router_entropy=(
                -(
                    routing_state["dense"]
                    * routing_state["dense"].clamp_min(1e-8).log()
                ).sum(-1).mean()
            ).item(),
            specific_residual_gate=1.0,
        )
        return loss, values
    use_fused_loss = args.mode == "router" or args.alignment_fused_loss
    if not use_fused_loss:
        loss = args.lambda_independent * independent_loss
        loss = loss + args.lambda_shared * shared_loss
        loss = loss + args.lambda_group_balance * group_balance_loss
        loss = loss + args.lambda_geometry * geometry_loss
        loss = loss + args.lambda_openclip_mse * openclip_mse_loss
        loss = loss + args.lambda_anchor_retrieval * anchor_retrieval_loss
        loss = loss + args.lambda_anchor_mse * anchor_mse_loss
        loss = loss + (
            args.lambda_openclip_reconstruction_mse
            * openclip_reconstruction_mse_loss
        )
        loss = loss + (
            args.lambda_openclip_reconstruction_cosine
            * openclip_reconstruction_cosine_loss
        )
        loss = loss + (
            args.lambda_openclip_reconstruction_biclip
            * openclip_reconstruction_biclip_loss
        )
        loss = loss + (
            args.lambda_openclip_reconstruction_standardized_mse
            * openclip_reconstruction_standardized_mse_loss
        )
        loss = loss + (
            args.lambda_openclip_reconstruction_gram
            * openclip_reconstruction_gram_loss
        )
        loss = loss + (
            args.lambda_openclip_reconstruction_ip_mse
            * openclip_reconstruction_ip_mse_loss
        )
        loss = loss + (
            args.lambda_openclip_reconstruction_ip_cosine
            * openclip_reconstruction_ip_cosine_loss
        )
        loss = loss + openclip_adversarial_loss
        loss = loss + args.lambda_vae_mse * vae_mse_loss
        loss = loss + args.lambda_vae_cosine * vae_cosine_loss
        return loss, values

    if routing_state is not None:
        weights = routing_state["weights"]
        dense = routing_state["dense"]
        hard = routing_state["hard"]
    else:
        weights, dense, hard = model.router_weights(
            brain, args.router_variant, task_id=0, training=train
        )
    stacked = torch.stack(cosine_scores, dim=-1)
    routed_score = torch.sum(stacked * weights[:, None, :], dim=-1)
    if model.always_on_shared_expert:
        if shared_cosine is None:
            raise RuntimeError("Always-on shared routing is missing its shared score")
        specific_gate = model.specific_gate(brain)
        fused_score = shared_cosine + specific_gate * routed_score
    else:
        specific_gate = brain.new_ones((brain.shape[0], 1))
        fused_score = routed_score
    fused_loss = multipositive_symmetric_nce(model.fusion_scale() * fused_score, image_ids)
    balance = independent_loss.new_zeros(())
    head_diversity = independent_loss.new_zeros(())
    z_loss = independent_loss.new_zeros(())
    loss = (
        args.lambda_independent * independent_loss
        + args.lambda_shared * shared_loss
        + args.lambda_fused * fused_loss
    )
    if args.mode == "router":
        if routing_state is not None:
            balance, head_diversity, z_loss = multihead_router_auxiliary(
                routing_state, args.router_min_effective_experts
            )
        else:
            router_logits = (
                model.router.projection.bias.unsqueeze(0).expand(brain.shape[0], -1)
                if args.router_variant == "static"
                else model.router(brain, task_id=0)
            )
            balance, z_loss = router_auxiliary(
                router_logits,
                dense,
                hard,
                sparse_variant=args.router_variant.startswith("top"),
            )
        loss = (
            loss
            + args.lambda_balance * balance
            + args.lambda_router_head_diversity * head_diversity
            + args.lambda_z * z_loss
        )
    loss = loss + args.lambda_geometry * geometry_loss
    loss = loss + args.lambda_group_balance * group_balance_loss
    loss = loss + args.lambda_openclip_mse * openclip_mse_loss
    loss = loss + args.lambda_anchor_retrieval * anchor_retrieval_loss
    loss = loss + args.lambda_anchor_mse * anchor_mse_loss
    loss = loss + (
        args.lambda_openclip_reconstruction_mse
        * openclip_reconstruction_mse_loss
    )
    loss = loss + (
        args.lambda_openclip_reconstruction_cosine
        * openclip_reconstruction_cosine_loss
    )
    loss = loss + (
        args.lambda_openclip_reconstruction_biclip
        * openclip_reconstruction_biclip_loss
    )
    loss = loss + (
        args.lambda_openclip_reconstruction_standardized_mse
        * openclip_reconstruction_standardized_mse_loss
    )
    loss = loss + (
        args.lambda_openclip_reconstruction_gram
        * openclip_reconstruction_gram_loss
    )
    loss = loss + (
        args.lambda_openclip_reconstruction_ip_mse
        * openclip_reconstruction_ip_mse_loss
    )
    loss = loss + (
        args.lambda_openclip_reconstruction_ip_cosine
        * openclip_reconstruction_ip_cosine_loss
    )
    loss = loss + openclip_adversarial_loss
    loss = loss + args.lambda_vae_mse * vae_mse_loss
    loss = loss + args.lambda_vae_cosine * vae_cosine_loss
    values.update(
        fused_loss=fused_loss.item(),
        balance_loss=balance.item(),
        router_head_diversity_loss=head_diversity.item(),
        z_loss=z_loss.item(),
        router_entropy=(-(dense * dense.clamp_min(1e-8).log()).sum(-1).mean()).item(),
        specific_residual_gate=specific_gate.mean().item(),
    )
    return loss, values


def run_epoch(
    model: BrainViTLatentMoE,
    loader: DataLoader,
    targets: dict[str, Tensor],
    anchor_targets: Tensor | None,
    ip_token_projection: IPTokenProjection | None,
    openclip_standardization: tuple[Tensor, Tensor] | None,
    args: argparse.Namespace,
    optimizer: AdamW | None,
    max_batches: int,
) -> dict[str, float]:
    train = optimizer is not None
    model.train(train)
    # ``requires_grad_(False)`` freezes parameters, not BatchNorm buffers.
    # Stage 1 advertises a frozen BrainViT, so its entire state (including
    # running mean/variance and batch counters) must remain in inference mode.
    if train and args.freeze_brain:
        model.brain.eval()
    if train and (
        args.train_vae_head_only
        or args.train_reconstruction_heads_only
        or args.train_openclip_reconstruction_head_only
        or args.train_grouped_soft_experts_only
    ):
        # requires_grad=False does not disable dropout.  A frozen pretrained
        # encoder must stay in inference mode or reconstruction heads see a
        # different stochastic h/L representation at every optimization step.
        model.brain.eval()
        model.visual_adapters.eval()
        model.router.eval()
        if model.retrieval_private_adapter is not None and not any(
            parameter.requires_grad
            for parameter in model.retrieval_private_adapter.parameters()
        ):
            model.retrieval_private_adapter.eval()
        for head in model.heads.values():
            if not any(parameter.requires_grad for parameter in head.parameters()):
                head.eval()
    totals: dict[str, float] = {}
    samples = 0
    context = torch.enable_grad if train else torch.no_grad
    with context():
        for step, (eeg, image_ids, batch_subject_ids) in enumerate(
            loader, start=1
        ):
            if max_batches and step > max_batches:
                break
            eeg = eeg.to(args.device, non_blocking=True)
            image_ids = image_ids.to(args.device, non_blocking=True)
            if train:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")):
                loss, values = compute_batch(
                    model,
                    eeg,
                    image_ids,
                    batch_subject_ids,
                    targets,
                    anchor_targets,
                    ip_token_projection,
                    openclip_standardization,
                    args,
                    train,
                )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")
            if train:
                loss.backward()
                if args.grouped_head_input or args.grouped_h_input:
                    from bha.evaluation.audits.joint_heads import gradient_audit
                    gradient_audit(model, args)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
            batch_size = eeg.shape[0]
            samples += batch_size
            totals["loss"] = totals.get("loss", 0.0) + loss.item() * batch_size
            for key, value in values.items():
                totals[key] = totals.get(key, 0.0) + value * batch_size
    return {key: value / samples for key, value in totals.items()}


@torch.no_grad()
def evaluate_test(
    model: BrainViTLatentMoE,
    loader: DataLoader,
    targets: dict[str, Tensor],
    args: argparse.Namespace,
    anchor_targets: Tensor | None = None,
    anchor_fusion_weight: float | None = None,
    ip_token_projection: IPTokenProjection | None = None,
) -> dict:
    model.eval()
    predictions: dict[str, list[Tensor]] = {
        name: []
        for name in model.expert_names
        if not model.sharedspace_multihead_enabled
    }
    shared_predictions: list[Tensor] = []
    openclip_reconstruction_predictions: list[Tensor] = []
    weights_all: list[Tensor] = []
    weights_per_head_all: list[Tensor] = []
    dense_per_head_all: list[Tensor] = []
    group_weights_all: list[Tensor] = []
    group_dense_all: list[Tensor] = []
    specific_gates_all: list[Tensor] = []
    brain_predictions: list[Tensor] = []
    for eeg, _, batch_subject_ids in loader:
        eeg = eeg.to(args.device, non_blocking=True)
        subject_ids = subject_ids_for_batch(
            args,
            eeg.shape[0],
            args.device,
            batch_subject_ids=batch_subject_ids,
        )
        montage_subject_ids = montage_ids_for_batch(
            args, eeg.shape[0], args.device, batch_subject_ids
        )
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")):
            reconstruction_latents = None
            if model.reconstruction_head_architecture == "native_geometry":
                brain, reconstruction_latents = (
                    model.forward_brain_with_resampler_latents(
                        eeg,
                        subject_ids,
                        montage_subject_ids=montage_subject_ids,
                    )
                )
            else:
                brain = model.forward_brain(
                    eeg,
                    subject_ids,
                    montage_subject_ids=montage_subject_ids,
                )
                brain = model.forward_retrieval_brain(brain)
            if model.multihead_residual_enabled:
                all_output, routing = model.forward_multihead_experts(
                    brain, args.router_variant, training=False
                )
                output = {
                    name: all_output[name]
                    for name in model.expert_names
                    if name in all_output
                }
                weights = routing["weights"]
                weights_per_head_all.append(
                    routing["weights_per_head"].float().cpu()
                )
                dense_per_head_all.append(
                    routing["dense_per_head"].float().cpu()
                )
                routed_shared = all_output.get(SHARED_FUSION_EXPERT_NAME)
            else:
                if model.grouped_soft_experts_enabled:
                    output, group_routing = model.forward_grouped_experts(brain)
                    group_weights_all.append(
                        group_routing["weights"].float().cpu()
                    )
                    group_dense_all.append(group_routing["dense"].float().cpu())
                else:
                    output = model.forward_experts(brain)
                weights, _, _ = model.router_weights(
                    brain, args.router_variant, task_id=0, training=False
                )
                routed_shared = None
            specific_gates_all.append(model.specific_gate(brain).float().cpu())
            if model.openclip_reconstruction_head is not None:
                openclip_reconstruction_predictions.append(
                    model.forward_openclip_reconstruction(
                        brain,
                        latents=reconstruction_latents,
                        detach_brain=True,
                    ).float().cpu()
                )
            if model.shared_fusion_expert_enabled:
                shared_predictions.append(
                    (
                        routed_shared
                        if routed_shared is not None
                        else model.forward_shared_expert(brain)
                    ).float().cpu()
                )
        for name in predictions:
            predictions[name].append(output[name].float().cpu())
        weights_all.append(weights.float().cpu())
        if anchor_targets is not None:
            brain_predictions.append(brain.float().cpu())

    weights = torch.cat(weights_all)
    score_parts = []
    shared_score: Tensor | None = None
    result: dict[str, object] = {"experts": {}}
    native_test = {
        name: targets[name].to(args.device, non_blocking=True)
        for name in model.expert_names
    }
    with torch.autocast(
        device_type="cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")
    ):
        aligned_test = model.forward_visual(native_test)
    adapter_report: dict[str, dict[str, float | bool]] = {}
    if model.shared_fusion_expert_enabled:
        raw_shared_prediction = torch.cat(shared_predictions)
        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=args.device.startswith("cuda"),
        ):
            shared_test = model.forward_shared_visual(native_test)
        shared_score = (
            F.normalize(raw_shared_prediction, dim=-1)
            @ F.normalize(shared_test.float(), dim=-1).cpu().T
        )
        if not model.always_on_shared_expert:
            score_parts.append(shared_score)
        result["experts"][SHARED_FUSION_EXPERT_NAME] = {
            "raw": topk_metrics(shared_score),
            **_tvsd_csls2(shared_score),
            "csls10": topk_metrics(csls(shared_score, 10)),
        }
        adapter_report[SHARED_FUSION_EXPERT_NAME] = {
            "trainable_adapter": True,
            "brain_to_target_mse": F.mse_loss(
                raw_shared_prediction, shared_test.float().cpu()
            ).item(),
            "brain_to_target_paired_cosine": F.cosine_similarity(
                raw_shared_prediction, shared_test.float().cpu(), dim=-1
            ).mean().item(),
        }
    for name in predictions:
        raw_prediction = torch.cat(predictions[name])
        if name in model.retrieval_expert_names:
            prediction = F.normalize(raw_prediction, dim=-1)
            target = F.normalize(aligned_test[name].float(), dim=-1).cpu()
            score = prediction @ target.T
            score_parts.append(score)
            result["experts"][name] = {
                "raw": topk_metrics(score),
                **_tvsd_csls2(score),
                "csls10": topk_metrics(csls(score, 10)),
            }
        max_abs_error = (
            aligned_test[name].float() - native_test[name].float()
        ).abs().max().item()
        adapter_report[name] = {
            "trainable_adapter": name in model.visual_adapters,
            "cosine_to_native": F.cosine_similarity(
                aligned_test[name].float(), native_test[name].float(), dim=-1
            ).mean().item(),
            "max_abs_error_to_native": max_abs_error,
            "brain_to_native_mse": F.mse_loss(
                raw_prediction, native_test[name].float().cpu()
            ).item(),
            "brain_to_native_paired_cosine": F.cosine_similarity(
                raw_prediction, native_test[name].float().cpu(), dim=-1
            ).mean().item(),
            "brain_prediction_norm": raw_prediction.norm(dim=-1).mean().item(),
            "native_target_norm": native_test[name].float().norm(dim=-1).mean().item(),
        }
        if name in model.visual_adapters:
            adapter_report[name]["gamma"] = model.visual_adapters[name].gamma.item()
    if model.sharedspace_multihead_enabled:
        if shared_score is None:
            raise RuntimeError("Shared-space evaluation is missing shared score")
        routed = shared_score
    else:
        stacked = torch.stack(score_parts, dim=-1)
        routed = torch.sum(stacked * weights[:, None, :], dim=-1)
    specific_gates = torch.cat(specific_gates_all)
    if model.always_on_shared_expert:
        if shared_score is None:
            raise RuntimeError("Always-on shared evaluation is missing shared score")
        fused = shared_score + specific_gates * routed
    else:
        fused = routed
    result["fused"] = {
        "raw": topk_metrics(fused),
        **_tvsd_csls2(fused),
        "csls10": topk_metrics(csls(fused, 10)),
    }
    nsd_dump = getattr(args, "nsd_score_dump", None)
    if nsd_mode.is_nsd() and nsd_dump:
        # --dataset nsd: keep the full query x gallery score matrices so that
        # bha.evaluation.retrieval.nsd can compute the 300-way/1000-way table.
        torch.save(
            {
                "gated": fused.float(),
                "shared": None if shared_score is None else shared_score.float(),
                "specific_routed": routed.float(),
                "specific_gate": specific_gates.float(),
            },
            nsd_dump,
        )
    if anchor_targets is not None:
        anchor_prediction = F.normalize(torch.cat(brain_predictions), dim=-1)
        anchor_target = F.normalize(anchor_targets.float(), dim=-1)
        anchor_score = anchor_prediction @ anchor_target.T
        result["anchor"] = {
            "raw": topk_metrics(anchor_score),
            **_tvsd_csls2(anchor_score),
            "csls10": topk_metrics(csls(anchor_score, 10)),
        }
        if anchor_fusion_weight is None:
            anchor_fusion_weight = 1.0
        combined = (
            float(anchor_fusion_weight) * anchor_score
            + (1.0 - float(anchor_fusion_weight)) * fused
        )
        result["anchor_moe_fused"] = {
            "anchor_weight": float(anchor_fusion_weight),
            "raw": topk_metrics(combined),
            **_tvsd_csls2(combined),
            "csls10": topk_metrics(csls(combined, 10)),
        }
    result["router"] = {
        "architecture": model.router_architecture,
        "variant": args.router_variant,
        "mean_weights": {
            name: weights[:, index].mean().item()
            for index, name in enumerate(model.router_expert_names)
        },
        "selection_fraction": {
            name: (weights[:, index] > 0).float().mean().item()
            for index, name in enumerate(model.router_expert_names)
        },
        "shared_always_on": model.always_on_shared_expert,
        "shared_effective_weight": 1.0 if model.always_on_shared_expert else None,
        "mean_specific_residual_gate": specific_gates.mean().item(),
        "mean_total_expert_weight": weights.sum(dim=-1).mean().item(),
        "active_fraction_at_0_1": {
            name: (weights[:, index] >= 0.1).float().mean().item()
            for index, name in enumerate(model.router_expert_names)
        },
        "active_fraction_at_0_25": {
            name: (weights[:, index] >= 0.25).float().mean().item()
            for index, name in enumerate(model.router_expert_names)
        },
    }
    if weights_per_head_all:
        weights_per_head = torch.cat(weights_per_head_all)
        dense_per_head = torch.cat(dense_per_head_all)
        result["router"].update(
            temperature=float(model.multihead_expert_bank.temperature),
            effective_experts=float(
                torch.exp(
                    -(
                        weights_per_head.mean(dim=(0, 1))
                        * weights_per_head.mean(dim=(0, 1)).clamp_min(1e-8).log()
                    ).sum()
                ).item()
            ),
            dense_effective_experts=float(
                torch.exp(
                    -(
                        dense_per_head.mean(dim=(0, 1))
                        * dense_per_head.mean(dim=(0, 1)).clamp_min(1e-8).log()
                    ).sum()
                ).item()
            ),
            head_mean_weights={
                f"head_{head_index + 1}": {
                    name: weights_per_head[:, head_index, expert_index]
                    .mean()
                    .item()
                    for expert_index, name in enumerate(model.router_expert_names)
                }
                for head_index in range(weights_per_head.shape[1])
            },
            head_selection_fraction={
                f"head_{head_index + 1}": {
                    name: (
                        weights_per_head[:, head_index, expert_index] > 0
                    )
                    .float()
                    .mean()
                    .item()
                    for expert_index, name in enumerate(model.router_expert_names)
                }
                for head_index in range(weights_per_head.shape[1])
            },
        )
    if group_weights_all:
        group_weights = torch.cat(group_weights_all)
        group_dense = torch.cat(group_dense_all)
        if model.grouped_expert_bank is None:
            raise RuntimeError("Grouped routing outputs exist without a group bank")
        group_report: dict[str, object] = {
            "architecture": "h_input_shared_plus_routed_residual" if model.grouped_h_input else (("head_input_shared_plus_routed_direct" if model.grouped_direct_output else "head_input_shared_plus_routed_residual") if model.grouped_expert_bank.shared_experts else "anchor_plus_soft_residual_groups"),
            "always_on_experts_per_group": int(bool(model.grouped_expert_bank.shared_experts)),
            "num_experts_per_group": model.grouped_expert_bank.num_experts,
            "temperature": model.grouped_expert_bank.temperature,
            "epsilon": model.grouped_expert_bank.router_epsilon,
            "groups": {},
        }
        for group_index, name in enumerate(model.grouped_expert_bank.group_names):
            weights_for_group = group_weights[:, group_index]
            dense_for_group = group_dense[:, group_index]
            mean_weights = weights_for_group.mean(dim=0)
            entropy = -(
                weights_for_group * weights_for_group.clamp_min(1e-8).log()
            ).sum(dim=-1)
            group_report["groups"][name] = {
                "mean_weights": {
                    f"expert_{index + 1}": float(value)
                    for index, value in enumerate(mean_weights.tolist())
                },
                "mean_dense_weights": {
                    f"expert_{index + 1}": float(value)
                    for index, value in enumerate(dense_for_group.mean(dim=0).tolist())
                },
                "mean_entropy": entropy.mean().item(),
                "mean_effective_experts": entropy.exp().mean().item(),
                "marginal_effective_experts": (
                    -(
                        mean_weights * mean_weights.clamp_min(1e-8).log()
                    ).sum()
                ).exp().item(),
                "minimum_observed_weight": weights_for_group.min().item(),
                "residual_gates": [
                    expert.gate.item()
                    for expert in model.grouped_expert_bank.residuals[name]
                ],
            }
        result["group_router"] = group_report
    result["visual_interface"] = adapter_report
    if openclip_reconstruction_predictions:
        reconstruction_prediction = torch.cat(
            openclip_reconstruction_predictions
        )
        reconstruction_target = native_test["openclip"].float().cpu()
        result["openclip_reconstruction_interface"] = {
            "mse_to_native": F.mse_loss(
                reconstruction_prediction, reconstruction_target
            ).item(),
            "paired_cosine_to_native": F.cosine_similarity(
                reconstruction_prediction, reconstruction_target, dim=-1
            ).mean().item(),
            "prediction_norm": reconstruction_prediction.norm(
                dim=-1
            ).mean().item(),
            "native_target_norm": reconstruction_target.norm(
                dim=-1
            ).mean().item(),
            "prediction_dimension_std": reconstruction_prediction.std(
                dim=0
            ).mean().item(),
            "native_dimension_std": reconstruction_target.std(
                dim=0
            ).mean().item(),
        }
        normalized_prediction = F.normalize(
            reconstruction_prediction, dim=-1
        )
        normalized_target = F.normalize(reconstruction_target, dim=-1)
        prediction_gram = normalized_prediction @ normalized_prediction.T
        target_gram = normalized_target @ normalized_target.T
        upper = torch.triu_indices(
            prediction_gram.shape[0], prediction_gram.shape[1], offset=1
        )
        result["openclip_reconstruction_interface"][
            "normalized_gram_correlation"
        ] = torch.corrcoef(
            torch.stack(
                (
                    prediction_gram[upper[0], upper[1]],
                    target_gram[upper[0], upper[1]],
                )
            )
        )[0, 1].item()
        result["openclip_reconstruction_interface"][
            "normalized_gram_mse"
        ] = F.mse_loss(prediction_gram, target_gram).item()
        if ip_token_projection is not None:
            token_batch_size = max(1, args.eval_batch_size)
            predicted_token_chunks: list[Tensor] = []
            target_token_chunks: list[Tensor] = []
            for start in range(0, reconstruction_prediction.shape[0], token_batch_size):
                stop = min(
                    start + token_batch_size, reconstruction_prediction.shape[0]
                )
                predicted_token_chunks.append(
                    ip_token_projection(
                        reconstruction_prediction[start:stop].to(args.device)
                    ).float().cpu()
                )
                target_token_chunks.append(
                    ip_token_projection(
                        reconstruction_target[start:stop].to(args.device)
                    ).float().cpu()
                )
            predicted_tokens = torch.cat(predicted_token_chunks)
            target_tokens = torch.cat(target_token_chunks)
            result["openclip_reconstruction_interface"].update(
                ip_token_mse=F.mse_loss(
                    predicted_tokens, target_tokens
                ).item(),
                ip_token_paired_cosine=F.cosine_similarity(
                    predicted_tokens.flatten(1),
                    target_tokens.flatten(1),
                    dim=-1,
                ).mean().item(),
            )
    return result


@torch.no_grad()
def evaluate_validation_retrieval(
    model: BrainViTLatentMoE,
    loader: DataLoader,
    targets: dict[str, Tensor],
    args: argparse.Namespace,
    anchor_targets: Tensor | None = None,
) -> dict[str, float]:
    """Evaluate raw EEG-to-image retrieval on the held-out training split.

    The validation split can contain repeated EEG trials for one image.  The
    gallery therefore contains each observed image ID exactly once, and a query
    is correct when it retrieves the column for its own image ID.
    """
    model.eval()
    predictions: dict[str, list[Tensor]] = {
        name: []
        for name in model.retrieval_expert_names
        if not model.sharedspace_multihead_enabled
    }
    shared_predictions: list[Tensor] = []
    weights_all: list[Tensor] = []
    specific_gates_all: list[Tensor] = []
    image_ids_all: list[Tensor] = []
    brain_predictions: list[Tensor] = []
    for eeg, image_ids, batch_subject_ids in loader:
        eeg = eeg.to(args.device, non_blocking=True)
        subject_ids = subject_ids_for_batch(
            args,
            eeg.shape[0],
            args.device,
            batch_subject_ids=batch_subject_ids,
        )
        montage_subject_ids = montage_ids_for_batch(
            args, eeg.shape[0], args.device, batch_subject_ids
        )
        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=args.device.startswith("cuda"),
        ):
            brain = model.forward_brain(
                eeg,
                subject_ids,
                montage_subject_ids=montage_subject_ids,
            )
            brain = model.forward_retrieval_brain(brain)
            if model.multihead_residual_enabled:
                all_output, routing = model.forward_multihead_experts(
                    brain, args.router_variant, training=False
                )
                output = {
                    name: all_output[name]
                    for name in model.expert_names
                    if name in all_output
                }
                weights = routing["weights"]
                routed_shared = all_output.get(SHARED_FUSION_EXPERT_NAME)
            else:
                if model.grouped_soft_experts_enabled:
                    output, _ = model.forward_grouped_experts(brain)
                else:
                    output = model.forward_experts(brain)
                weights, _, _ = model.router_weights(
                    brain, args.router_variant, task_id=0, training=False
                )
                routed_shared = None
            specific_gates_all.append(model.specific_gate(brain).float().cpu())
        for name in predictions:
            predictions[name].append(output[name].float().cpu())
        if model.shared_fusion_expert_enabled:
            shared_predictions.append(
                (
                    routed_shared
                    if routed_shared is not None
                    else model.forward_shared_expert(brain)
                ).float().cpu()
            )
        weights_all.append(weights.float().cpu())
        image_ids_all.append(image_ids.long().cpu())
        if anchor_targets is not None:
            brain_predictions.append(brain.float().cpu())

    query_image_ids = torch.cat(image_ids_all)
    gallery_image_ids = torch.unique(query_image_ids, sorted=True)
    native_gallery = {
        name: targets[name][gallery_image_ids].to(args.device, non_blocking=True)
        for name in model.expert_names
    }
    with torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16,
        enabled=args.device.startswith("cuda"),
    ):
        aligned_gallery = model.forward_visual(native_gallery)

    score_parts: list[Tensor] = []
    shared_score: Tensor | None = None
    if model.shared_fusion_expert_enabled:
        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=args.device.startswith("cuda"),
        ):
            shared_gallery = model.forward_shared_visual(native_gallery)
        shared_score = (
            F.normalize(torch.cat(shared_predictions), dim=-1)
            @ F.normalize(shared_gallery.float(), dim=-1).cpu().T
        )
        if not model.always_on_shared_expert:
            score_parts.append(shared_score)
    for name in predictions:
        prediction = F.normalize(torch.cat(predictions[name]), dim=-1)
        target = F.normalize(
            aligned_gallery[name].float(), dim=-1
        ).cpu()
        score_parts.append(prediction @ target.T)
    weights = torch.cat(weights_all)
    if model.sharedspace_multihead_enabled:
        if shared_score is None:
            raise RuntimeError("Shared-space validation is missing shared score")
        routed = shared_score
    else:
        stacked = torch.stack(score_parts, dim=-1)
        routed = torch.sum(stacked * weights[:, None, :], dim=-1)
    if model.always_on_shared_expert:
        if shared_score is None:
            raise RuntimeError("Always-on shared validation is missing shared score")
        fused = shared_score + torch.cat(specific_gates_all) * routed
    else:
        fused = routed
    target_columns = torch.searchsorted(gallery_image_ids, query_image_ids)[:, None]
    moe_metrics = rectangular_topk_metrics(fused, target_columns)
    result = {
        "retrieval_top1": moe_metrics["top1"],
        "retrieval_top5": moe_metrics["top5"],
        "retrieval_moe_top1": moe_metrics["top1"],
        "retrieval_moe_top5": moe_metrics["top5"],
        "retrieval_gallery_size": float(gallery_image_ids.numel()),
        "retrieval_query_count": float(query_image_ids.numel()),
    }
    if anchor_targets is not None:
        anchor_query = F.normalize(torch.cat(brain_predictions), dim=-1)
        anchor_gallery = F.normalize(
            anchor_targets[gallery_image_ids].float(), dim=-1
        )
        anchor_score = anchor_query @ anchor_gallery.T
        anchor_metrics = rectangular_topk_metrics(anchor_score, target_columns)
        anchor_weight, combined_metrics = fit_anchor_fusion_weight(
            fused,
            anchor_score,
            target_columns,
            args.anchor_fusion_grid_step,
        )
        result.update(
            retrieval_top1=combined_metrics["top1"],
            retrieval_top5=combined_metrics["top5"],
            retrieval_anchor_top1=anchor_metrics["top1"],
            retrieval_anchor_top5=anchor_metrics["top5"],
            anchor_fusion_weight=anchor_weight,
        )
    return result


def write_log_header(path: Path, keys: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle, delimiter="\t").writerow(["epoch", "seconds", "lr"] + keys)


def append_log(path: Path, epoch: int, seconds: float, lr: float, train: dict, val: dict, keys: list[str]) -> None:
    values = {f"train_{key}": train.get(key, math.nan) for key in set(train) | set(val)}
    values.update({f"val_{key}": val.get(key, math.nan) for key in set(train) | set(val)})
    with path.open("a", newline="", encoding="utf-8") as handle:
        csv.writer(handle, delimiter="\t").writerow([epoch, f"{seconds:.2f}", lr] + [values.get(key, math.nan) for key in keys])


def main() -> None:
    args = parse_args()
    train_subject_list = training_subjects(args)
    evaluation_protocol = resolved_evaluation_protocol(args)
    evaluation_subject_list = evaluation_subjects(args)
    if len(set(train_subject_list)) != len(train_subject_list):
        raise ValueError("--train-subjects contains duplicate subjects")
    if len(set(evaluation_subject_list)) != len(evaluation_subject_list):
        raise ValueError("--eval-subjects contains duplicate subjects")
    if evaluation_protocol == "pooled_within":
        if not args.train_subjects:
            raise ValueError(
                "pooled_within requires an explicit --train-subjects list"
            )
        missing = sorted(set(evaluation_subject_list) - set(train_subject_list))
        if missing:
            raise ValueError(
                "pooled_within evaluation subjects were not used for training: "
                + ", ".join(missing)
            )
    elif evaluation_protocol == "strict_loso":
        if not args.train_subjects:
            raise ValueError("strict_loso requires --train-subjects")
        overlap = sorted(set(evaluation_subject_list) & set(train_subject_list))
        if overlap:
            raise ValueError(
                "Strict-LOSO evaluation subjects appear in --train-subjects: "
                + ", ".join(overlap)
            )
    elif evaluation_protocol == "within_subject" and args.train_subjects:
        raise ValueError(
            "within_subject does not accept --train-subjects; use "
            "pooled_within for a joint multi-subject model"
        )
    if len(evaluation_subject_list) > 1 and evaluation_protocol != "pooled_within":
        raise ValueError(
            "Multiple --eval-subjects require --evaluation-protocol pooled_within"
        )
    if not 0.0 <= args.train_subject_token_keep_prob <= 1.0:
        raise ValueError("--train-subject-token-keep-prob must lie in [0,1]")
    if (
        args.router_warmup_epochs < 0
        or args.router_dense_warmup_epochs < 0
        or args.router_temperature_epochs < 1
    ):
        raise ValueError(
            "Router warmups must be >=0 and anneal epochs must be >=1"
        )
    if args.router_temperature_start <= 0 or args.router_temperature_end <= 0:
        raise ValueError("Router temperatures must be positive")
    if not 0.0 <= args.expert_dropout < 1.0:
        raise ValueError("--expert-dropout must lie in [0,1)")
    if not 0.0 < args.additive_gate_init < 1.0:
        raise ValueError("--additive-gate-init must lie in (0,1)")
    if args.router_variant == "additive" and args.mode == "router" and (
        args.lambda_balance or args.lambda_z
    ):
        raise ValueError(
            "Simplex balance/z losses are not defined for independent additive "
            "sigmoid gates; use alignment mode or set both weights to zero"
        )
    if args.router_architecture in {"multihead_residual", "multihead_shared"} and (
        args.multihead_num_heads * args.multihead_head_dim != 1024
    ):
        raise ValueError(
            "Multi-head router requires num_heads*head_dim=1024"
        )
    if args.multihead_num_experts < 2:
        raise ValueError("--multihead-num-experts must be at least two")
    if args.grouped_h_input:
        assert not args.grouped_head_input and not args.grouped_direct_output
        assert args.grouped_shared_expert and args.lambda_independent == 0.25
    if args.grouped_head_input or args.grouped_h_input:
        assert args.grouped_soft_experts and not args.train_grouped_soft_experts_only
        assert args.freeze_brain and args.freeze_shared_visual_projector
        assert args.grouped_residual_gate_init == 1.0
        assert args.mode == "alignment" and args.alignment_fused_loss
    if args.grouped_direct_output:
        assert args.grouped_head_input
    if args.grouped_soft_experts:
        if args.grouped_num_experts < 2:
            raise ValueError("--grouped-num-experts must be at least two")
        if args.grouped_expert_rank < 1 or args.grouped_router_hidden_dim < 1:
            raise ValueError("Grouped expert rank/router hidden dim must be positive")
        if not 0.0 <= args.grouped_router_epsilon < 1.0:
            raise ValueError("--grouped-router-epsilon must lie in [0,1)")
        if not 0.0 <= args.grouped_residual_dropout < 1.0:
            raise ValueError("--grouped-residual-dropout must lie in [0,1)")
        if args.router_architecture != "single":
            raise ValueError(
                "Grouped semantic experts currently require --router-architecture single"
            )
    if args.train_grouped_soft_experts_only and not args.grouped_soft_experts:
        raise ValueError(
            "--train-grouped-soft-experts-only requires --grouped-soft-experts"
        )
    if args.train_grouped_soft_experts_only and args.random_init:
        raise ValueError(
            "Grouped anchor-only expansion requires a trained --init-checkpoint"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise RuntimeError("CUDA requested but unavailable")

    if any(name not in DEFAULT_EXPERT_DIMS for name in args.experts):
        unknown = [name for name in args.experts if name not in DEFAULT_EXPERT_DIMS]
        raise ValueError(f"Unknown semantic experts: {unknown}")
    requested = OrderedDict((name, DEFAULT_EXPERT_DIMS[name]) for name in args.experts)
    if args.shared_fusion_expert:
        missing_shared_sources = [
            name for name in DEFAULT_EXPERT_DIMS if name not in requested
        ]
        if missing_shared_sources:
            raise ValueError(
                "--shared-fusion-expert requires all four native visual "
                f"experts; missing={missing_shared_sources}"
            )
    if args.always_on_shared_expert and not args.shared_fusion_expert:
        raise ValueError(
            "--always-on-shared-expert requires --shared-fusion-expert"
        )
    if args.init_shared_visual_projector is not None:
        if not args.shared_fusion_expert:
            raise ValueError(
                "--init-shared-visual-projector requires --shared-fusion-expert"
            )
        if not args.init_shared_visual_projector.is_file():
            raise FileNotFoundError(args.init_shared_visual_projector)
    if args.freeze_shared_visual_projector and args.init_shared_visual_projector is None:
        raise ValueError(
            "--freeze-shared-visual-projector requires "
            "--init-shared-visual-projector"
        )
    if args.detach_native_for_retrieval and not args.retrieval_private_adapter:
        raise ValueError(
            "--detach-native-for-retrieval requires --retrieval-private-adapter"
        )
    if args.detach_native_for_retrieval and not args.freeze_brain:
        raise ValueError(
            "A detached retrieval path requires --freeze-brain; otherwise the "
            "native BrainViT would receive no training signal."
        )
    if args.vae_expert:
        if args.vae_dim != DEFAULT_VAE_DIM:
            raise ValueError(
                f"Default 128px SDXL VAE-z must have dim={DEFAULT_VAE_DIM}, got {args.vae_dim}"
            )
        requested[VAE_EXPERT_NAME] = args.vae_dim
    elif args.train_vae_head_only or args.lambda_vae_mse or args.lambda_vae_cosine:
        raise ValueError("VAE loss/training flags require --vae-expert")
    if args.train_vae_head_only and not (args.lambda_vae_mse or args.lambda_vae_cosine):
        raise ValueError("--train-vae-head-only requires a non-zero VAE loss weight")
    exclusive_head_only_flags = sum(
        bool(flag)
        for flag in (
            args.train_vae_head_only,
            args.train_reconstruction_heads_only,
            args.train_openclip_reconstruction_head_only,
        )
    )
    if exclusive_head_only_flags > 1:
        raise ValueError(
            "Choose only one head-only training mode: VAE, OpenCLIP, or both"
        )
    if args.train_reconstruction_heads_only and not (
        args.openclip_reconstruction_head or args.vae_expert
    ):
        raise ValueError(
            "--train-reconstruction-heads-only requires at least one reconstruction head"
        )
    if (
        args.train_openclip_reconstruction_head_only
        and not args.openclip_reconstruction_head
    ):
        raise ValueError(
            "--train-openclip-reconstruction-head-only requires "
            "--openclip-reconstruction-head"
        )
    if (
        args.lambda_openclip_reconstruction_mse
        or args.lambda_openclip_reconstruction_cosine
        or args.lambda_openclip_reconstruction_biclip
        or args.lambda_openclip_reconstruction_standardized_mse
        or args.lambda_openclip_reconstruction_gram
        or args.lambda_openclip_reconstruction_ip_mse
        or args.lambda_openclip_reconstruction_ip_cosine
    ) and not args.openclip_reconstruction_head:
        raise ValueError(
            "OpenCLIP reconstruction losses require --openclip-reconstruction-head"
        )
    if args.openclip_reconstruction_temperature <= 0:
        raise ValueError("--openclip-reconstruction-temperature must be positive")
    use_ip_token_loss = bool(
        args.lambda_openclip_reconstruction_ip_mse
        or args.lambda_openclip_reconstruction_ip_cosine
    )
    if use_ip_token_loss and args.ip_adapter_path is None:
        raise ValueError(
            "OpenCLIP reconstruction IP-token losses require --ip-adapter-path"
        )
    if args.ip_adapter_path is not None and not args.ip_adapter_path.is_file():
        raise FileNotFoundError(args.ip_adapter_path)
    if args.openclip_feature_discriminator and not args.openclip_reconstruction_head:
        raise ValueError(
            "--openclip-feature-discriminator requires "
            "--openclip-reconstruction-head"
        )
    if args.openclip_adversarial_grl and not args.openclip_feature_discriminator:
        raise ValueError(
            "--openclip-adversarial-grl requires "
            "--openclip-feature-discriminator"
        )
    if args.dual_retrieval_checkpoints and args.checkpoint_metric == "reconstruction":
        raise ValueError(
            "--dual-retrieval-checkpoints is only compatible with retrieval "
            "selection (--checkpoint-metric loss or raw_top1)"
        )
    if args.anchor_visual_proj is None and (
        args.lambda_anchor_retrieval or args.lambda_anchor_mse
    ):
        raise ValueError(
            "Anchor losses require --anchor-visual-proj and matching anchor features"
        )
    if args.anchor_visual_proj is not None and (
        args.anchor_openclip_train is None or args.anchor_openclip_test is None
    ):
        raise ValueError(
            "--anchor-visual-proj requires --anchor-openclip-train and "
            "--anchor-openclip-test"
        )
    if args.freeze_brain and args.brain_lr not in (None, 0.0):
        raise ValueError("--freeze-brain cannot be combined with a non-zero --brain-lr")
    # --dataset tvsd (MEG layout): per-subject MUA channels (960 / 1024) and
    # 5 time bins; THINGS-MEG keeps 271 x 201.
    modality_num_channels = (
        tvsd_mode.num_channels(args.data_root, training_subjects(args)[0])
        if args.modality == "meg" else 63
    )
    modality_sequence_length = (
        tvsd_mode.time_samples() if args.modality == "meg" else 250
    )
    if nsd_mode.is_nsd():
        # --dataset nsd: BrainViT input contract is the adapter's token grid.
        modality_num_channels, modality_sequence_length = nsd_mode.token_grid()
    modality_train_visual_probability = 0.0 if args.modality == "meg" else 0.5
    model = BrainViTLatentMoE(
        expert_dims=requested,
        head_rank=args.head_rank,
        head_architecture=args.head_architecture,
        vae_head_rank=args.vae_head_rank,
        vae_head_architecture=args.vae_head_architecture,
        vae_head_depth=args.vae_head_depth,
        num_queries=args.num_queries,
        num_channels=modality_num_channels,
        sequence_length=modality_sequence_length,
        transformer_layers=args.transformer_layers,
        electrode_position_encoding=args.electrode_position_encoding,
        brainvit_readout=args.brainvit_readout,
        temporal_position_encoding=args.temporal_position_encoding,
        train_visual_probability=modality_train_visual_probability,
        use_visual_adapters=args.visual_adapters,
        visual_adapter_rank=args.visual_adapter_rank,
        visual_adapter_gamma_init=args.visual_adapter_gamma_init,
        adapt_openclip=args.adapt_openclip,
        openclip_reconstruction_head=args.openclip_reconstruction_head,
        reconstruction_head_rank=args.reconstruction_head_rank,
        reconstruction_head_architecture=args.reconstruction_head_architecture,
        reconstruction_head_depth=args.reconstruction_head_depth,
        openclip_feature_discriminator=args.openclip_feature_discriminator,
        discriminator_hidden_dim=args.discriminator_hidden_dim,
        shared_fusion_expert=args.shared_fusion_expert,
        shared_expert_rank=args.shared_expert_rank,
        shared_expert_gate_init=args.shared_expert_gate_init,
        shared_router_init_weight=args.shared_router_init_weight,
        shared_fusion_arch=args.shared_fusion_arch,
        shared_fusion_hidden_dim=args.shared_fusion_hidden_dim,
        shared_fusion_proj_depth=args.shared_fusion_proj_depth,
        shared_fusion_refine_depth=args.shared_fusion_refine_depth,
        retrieval_private_adapter=args.retrieval_private_adapter,
        retrieval_private_rank=args.retrieval_private_rank,
        retrieval_private_depth=args.retrieval_private_depth,
        retrieval_private_gate_init=args.retrieval_private_gate_init,
        detach_native_for_retrieval=args.detach_native_for_retrieval,
        always_on_shared_expert=args.always_on_shared_expert,
        specific_residual_gate_init=args.specific_residual_gate_init,
        additive_gate_init=args.additive_gate_init,
        grouped_soft_experts=args.grouped_soft_experts,
        grouped_num_experts=args.grouped_num_experts,
        grouped_expert_rank=args.grouped_expert_rank,
        grouped_router_hidden_dim=args.grouped_router_hidden_dim,
        grouped_router_epsilon=args.grouped_router_epsilon,
        grouped_residual_gate_init=args.grouped_residual_gate_init,
        grouped_residual_dropout=args.grouped_residual_dropout,
        grouped_h_input=args.grouped_h_input,
        grouped_head_input=args.grouped_head_input,
        grouped_direct_output=args.grouped_direct_output,
        grouped_shared_expert=args.grouped_shared_expert,
        within_subject_one_based_ids=False,
        router_architecture=args.router_architecture,
        multihead_num_heads=args.multihead_num_heads,
        multihead_head_dim=args.multihead_head_dim,
        multihead_num_experts=args.multihead_num_experts,
        multihead_expert_rank=args.multihead_expert_rank,
        multihead_output_rank=args.multihead_output_rank,
    )
    if args.init_shared_visual_projector is not None:
        shared_projector_state = load_checkpoint(
            args.init_shared_visual_projector,
            map_location="cpu",
            weights_only=False,
        )
        model.shared_visual_projector.load_state_dict(
            shared_projector_state,
            strict=True,
        )
        print(
            "SHARED_VISUAL_PROJECTOR_INITIALIZED "
            f"path={args.init_shared_visual_projector}",
            flush=True,
        )
        if args.freeze_shared_visual_projector:
            model.shared_visual_projector.requires_grad_(False)
            print("SHARED_VISUAL_PROJECTOR_FROZEN", flush=True)
    inherited_anchor_fusion_weight = None
    if args.random_init:
        init_kind = "seeded_random"
    else:
        payload = load_checkpoint(
            args.init_checkpoint, map_location="cpu", weights_only=False
        )
        if isinstance(payload, dict) and "model" in payload:
            inherited_anchor_fusion_weight = payload.get("val", {}).get(
                "anchor_fusion_weight"
            )
            expanding_checkpoint = (
                args.vae_expert
                or args.openclip_reconstruction_head
                or args.openclip_feature_discriminator
                or args.grouped_soft_experts
            )
            result = model.load_state_dict(
                payload["model"], strict=not expanding_checkpoint
            )
            if expanding_checkpoint:
                allowed_missing_prefixes = []
                if args.vae_expert:
                    allowed_missing_prefixes.append(f"heads.{VAE_EXPERT_NAME}.")
                if args.openclip_reconstruction_head:
                    allowed_missing_prefixes.append("openclip_reconstruction_head.")
                if args.openclip_feature_discriminator:
                    allowed_missing_prefixes.append(
                        "openclip_feature_discriminator."
                    )
                if args.grouped_soft_experts:
                    allowed_missing_prefixes.append("grouped_expert_bank.")
                invalid_missing = [
                    key for key in result.missing_keys
                    if not any(
                        key.startswith(prefix)
                        for prefix in allowed_missing_prefixes
                    )
                ]
                if invalid_missing or result.unexpected_keys:
                    raise RuntimeError(
                        "Expanded checkpoint mismatch: "
                        f"missing={invalid_missing[:10]}, "
                        f"unexpected={result.unexpected_keys[:10]}"
                    )
                init_kind = (
                    "latent_moe_plus_grouped_soft_experts"
                    if args.grouped_soft_experts
                    else "latent_moe_plus_reconstruction_heads"
                )
            else:
                init_kind = "latent_moe"
        else:
            result = model.brain.load_state_dict(payload, strict=False)
            if result.missing_keys or result.unexpected_keys:
                raise RuntimeError(
                    "BrainViT checkpoint mismatch: "
                    f"missing={result.missing_keys[:10]}, "
                    f"unexpected={result.unexpected_keys[:10]}"
                )
            init_kind = "brainvit"
            if model.sharedspace_multihead_enabled:
                # The legacy K16 checkpoint stores its learned CLIP
                # log-temperature inside BrainViT.  Preserve it so that the
                # only newly initialized retrieval module is the anonymous
                # Shared-Space Multi-Head bank.
                with torch.no_grad():
                    learned_logit_scale = model.brain.logit_scale.detach()
                    model.logit_scales[
                        SHARED_FUSION_EXPERT_NAME
                    ].copy_(learned_logit_scale)
                    model.fused_logit_scale.copy_(learned_logit_scale)
                print(
                    "SHAREDSPACE_LOGIT_SCALE_INITIALIZED_FROM_BRAINVIT "
                    f"value={float(learned_logit_scale):.6f}",
                    flush=True,
                )
    if args.freeze_backbone_heads:
        model.set_backbone_heads_trainable(False)
    if args.freeze_brain:
        model.brain.requires_grad_(False)
    if args.train_grouped_soft_experts_only:
        model.requires_grad_(False)
        if model.grouped_expert_bank is None:
            raise RuntimeError("Grouped expert bank was not constructed")
        model.grouped_expert_bank.requires_grad_(True)
        print(
            "GROUPED_SOFT_EXPERTS_ONLY anchors=all_loaded_retrieval_tensors_frozen",
            flush=True,
        )
    if args.train_vae_head_only:
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for parameter in model.heads[VAE_EXPERT_NAME].parameters():
            parameter.requires_grad_(True)
    if args.train_openclip_reconstruction_head_only:
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for parameter in model.openclip_reconstruction_head.parameters():
            parameter.requires_grad_(True)
    if args.train_reconstruction_heads_only:
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        if model.openclip_reconstruction_head is not None:
            for parameter in model.openclip_reconstruction_head.parameters():
                parameter.requires_grad_(True)
        if model.openclip_feature_discriminator is not None:
            for parameter in model.openclip_feature_discriminator.parameters():
                parameter.requires_grad_(True)
        if VAE_EXPERT_NAME in model.heads:
            for parameter in model.heads[VAE_EXPERT_NAME].parameters():
                parameter.requires_grad_(True)
    if args.grouped_head_input or args.grouped_h_input:
        from bha.evaluation.audits.joint_heads import initialization_audit
        initialization_audit(model, args)
    model.to(args.device)
    ip_token_projection = (
        IPTokenProjection.from_safetensors(
            str(args.ip_adapter_path), device=args.device
        )
        if use_ip_token_loss
        else None
    )

    config = vars(args).copy()
    from bha.data.visual_cache import capture_cache_manifest
    config['openclip_cache_manifest'] = capture_cache_manifest()
    config.update(
        experts=dict(requested),
        init_kind=init_kind,
        parameter_report=model.parameter_report(),
        train_subject_list=train_subject_list,
        evaluation_protocol=evaluation_protocol,
        evaluation_subject_list=evaluation_subject_list,
        input_contract={
            "modality": args.modality,
            "channels": modality_num_channels,
            "time_samples": modality_sequence_length,
        },
        subject_id_base=0,
        subject_id_convention=(
            "disabled (subject_ids=None in train/validation/test)"
            if args.disable_subject_token
            else (
                "zero-based true IDs in pooled train/validation/test with "
                "batch-level training token keep probability "
                f"{args.train_subject_token_keep_prob}"
                if evaluation_protocol == "pooled_within"
                else "zero-based true IDs in LOSO train with batch-level token "
                f"keep probability {args.train_subject_token_keep_prob}; "
                "validation/test subject_ids=None"
                if args.train_subjects
                else "zero-based dataset subject IDs (sub-01 -> row 0)"
            )
        ),
    )
    config = {key: str(value) if isinstance(value, Path) else value for key, value in config.items()}
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(config, indent=2), flush=True)

    train_features = {
        name: load_tensor(path, EXPERT_FILES[name])
        for name, path in feature_paths(args, "train").items()
    }
    test_features = {
        name: load_tensor(path, EXPERT_FILES[name])
        for name, path in feature_paths(args, "test").items()
    }
    # --dataset tvsd: 1854 x 12 = 22248 (zero-shot 21048) training images
    # and 100 test images; THINGS-MEG keeps 19848 / 200.
    expected_train_images = (
        tvsd_mode.expected_train_images() if args.modality == "meg" else 16540
    )
    expected_test_images = tvsd_mode.test_classes() if args.modality == "meg" else 200
    if nsd_mode.is_nsd():
        # --dataset nsd: table sizes recorded by the staging manifest.
        expected_train_images = int(nsd_mode.manifest()["train_table_size"])
        expected_test_images = int(nsd_mode.manifest()["test_table_size"])
    for name, dim in requested.items():
        if train_features[name].shape != (expected_train_images, dim):
            raise RuntimeError(f"Bad {name} train shape: {train_features[name].shape}")
        if test_features[name].shape != (expected_test_images, dim):
            raise RuntimeError(f"Bad {name} test shape: {test_features[name].shape}")

    anchor_train_targets = build_anchor_visual_targets(
        args, train_features, "train"
    )
    anchor_test_targets = build_anchor_visual_targets(
        args, test_features, "test"
    )
    if anchor_train_targets is not None:
        print(
            "K16_ANCHOR_READY "
            f"train={tuple(anchor_train_targets.shape)} "
            f"test={tuple(anchor_test_targets.shape)} "
            f"projector={args.anchor_visual_proj}",
            flush=True,
        )

    if args.electrode_position_encoding != "learned_id":
        if args.modality == "eeg":
            from bha.data.eeg_montage import assert_things_eeg2_dataset_files

            assert_things_eeg2_dataset_files(
                args.data_root,
                train_subject_list,
                splits=("training",),
            )
        print(
            "MONTAGE_ROPE_PRELOAD_GATE_PASS split=train "
            f"channels={modality_num_channels}",
            flush=True,
        )
    train_dataset = make_dataset(args, train=True)
    if args.electrode_position_encoding != "learned_id":
        montage_dataset = (
            train_dataset.datasets[0]
            if isinstance(train_dataset, ConcatDataset)
            else train_dataset
        )
        if args.modality == "meg":
            from bha.data.meg_montage import assert_things_meg_channel_order

            assert_things_meg_channel_order(
                montage_dataset.dataset.ch_names,
                context="LatentMoE THINGS-MEG training dataset",
            )
        else:
            from bha.data.eeg_montage import assert_things_eeg2_channel_order

            assert_things_eeg2_channel_order(
                montage_dataset.dataset.ch_names,
                context="LatentMoE training dataset",
            )
        print(
            "MONTAGE_ROPE_GATE_PASS split=train "
            f"channels={modality_num_channels}",
            flush=True,
        )
    conditions_per_class = 12 if args.modality == "meg" else 10
    trials_per_condition = 1 if args.modality == "meg" else 4
    # --dataset tvsd: 1854 (zero-shot 1754) training concepts instead of
    # THINGS-MEG's 1654.
    n_train_classes = tvsd_mode.train_classes() if args.modality == "meg" else 1654
    single_subject_samples = n_train_classes * conditions_per_class * trials_per_condition
    single_train_indices, single_val_indices = stratified_condition_split(
        n_classes=n_train_classes,
        conditions_per_class=conditions_per_class,
        trials_per_condition=trials_per_condition,
        seed=validation_split_seed(args.seed),
    )
    if nsd_mode.is_nsd():
        # --dataset nsd: the same image-level holdout as Stage 0 (single-trial
        # training rows; one repetition-averaged row per held-out image).
        train_indices = list(train_dataset.dataset.nsd_train_indices)
        val_indices = list(train_dataset.dataset.nsd_val_indices)
    elif len(train_subject_list) > 1:
        expected_length = single_subject_samples * len(train_subject_list)
        if len(train_dataset) != expected_length:
            raise RuntimeError(
                "Unexpected multi-subject dataset length: "
                f"got {len(train_dataset)}, expected {expected_length}"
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
    if args.grouped_head_input or args.grouped_h_input:
        # Joint Stage-2 runs must reuse the canonical Stage-1 image split.
        from bha.evaluation.audits.joint_heads import split_audit
        split_audit(args, train_subject_list, train_indices, val_indices, config)
    openclip_standardization = None
    if args.lambda_openclip_reconstruction_standardized_mse:
        # Four EEG trials share each image ID.  Fit statistics only on image
        # targets whose complete trial block belongs to the training subset.
        train_image_ids = torch.tensor(
            sorted(
                {
                    (int(index) % single_subject_samples)
                    // trials_per_condition
                    for index in train_indices
                }
            ),
            dtype=torch.long,
        )
        standardization_targets = train_features["openclip"].index_select(
            0, train_image_ids
        ).float()
        target_mean = standardization_targets.mean(dim=0).to(args.device)
        target_std = standardization_targets.std(dim=0).clamp_min(1e-3).to(
            args.device
        )
        openclip_standardization = (target_mean, target_std)
        config["openclip_standardization"] = {
            "fit_split": "training image IDs only",
            "image_count": int(train_image_ids.numel()),
            "std_floor": 1e-3,
        }
    train_loader = DataLoader(
        Subset(train_dataset, train_indices), batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0,
        drop_last=True,
    )
    val_loader = DataLoader(
        Subset(train_dataset, val_indices), batch_size=args.eval_batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0,
    )

    brain_parameter_ids = {id(parameter) for parameter in model.brain.parameters()}
    brain_parameters = [
        parameter
        for parameter in model.brain.parameters()
        if parameter.requires_grad
    ]
    nonbrain_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in brain_parameter_ids
    ]
    parameters = brain_parameters + nonbrain_parameters
    if not parameters:
        raise RuntimeError("No trainable parameters")
    if args.brain_lr is not None and brain_parameters:
        optimizer = AdamW(
            [
                {
                    "params": nonbrain_parameters,
                    "lr": args.lr,
                    "group_name": "heads_adapters",
                },
                {
                    "params": brain_parameters,
                    "lr": args.brain_lr,
                    "group_name": "brainvit",
                },
            ],
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
    config["optimizer_groups"] = [
        {
            "name": group.get("group_name", "all"),
            "lr": float(group["lr"]),
            "parameters": int(sum(parameter.numel() for parameter in group["params"])),
        }
        for group in optimizer.param_groups
    ]
    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    log_path = args.output_dir / "training_log.tsv"
    metric_keys = [
        f"{prefix}_{key}"
        for prefix in ("train", "val")
        for key in (
            [
                "loss",
                "shared_loss",
                "independent_loss",
                "anchor_independent_loss",
                "post_independent_loss",
                "geometry_loss",
                "openclip_mse_loss",
                "openclip_paired_cosine",
                "openclip_reconstruction_mse_loss",
                "openclip_reconstruction_cosine_loss",
                "openclip_reconstruction_paired_cosine",
                "openclip_reconstruction_biclip_loss",
                "openclip_reconstruction_standardized_mse_loss",
                "openclip_reconstruction_gram_loss",
                "openclip_reconstruction_ip_mse_loss",
                "openclip_reconstruction_ip_cosine_loss",
                "openclip_reconstruction_ip_paired_cosine",
                "openclip_adversarial_loss",
                "openclip_discriminator_accuracy",
                "vae_mse_loss",
                "vae_cosine_loss",
                "vae_paired_cosine",
                "reconstruction_selection_loss",
                "anchor_retrieval_loss",
                "anchor_mse_loss",
            ]
            + [f"loss_{name}" for name in model.retrieval_expert_names]
            + [
                "fused_loss",
                "balance_loss",
                "group_balance_loss",
                "group_router_entropy",
                "group_router_effective_experts",
                "router_head_diversity_loss",
                "z_loss",
                "router_entropy",
                "router_temperature",
                "router_force_uniform",
                "router_force_dense",
                "retrieval_top1",
                "retrieval_top5",
                "retrieval_moe_top1",
                "retrieval_moe_top5",
                "retrieval_anchor_top1",
                "retrieval_anchor_top5",
                "anchor_fusion_weight",
                "retrieval_gallery_size",
                "retrieval_query_count",
            ]
        )
    ]
    write_log_header(log_path, metric_keys)

    best_loss = float("inf")
    best_loss_epoch = 0
    best_retrieval_top1 = -1.0
    best_retrieval_top5 = -1.0
    best_retrieval_epoch = 0
    best_reconstruction_loss = float("inf")
    best_epoch = 0
    stale = 0
    stale_loss = 0
    stale_retrieval = 0
    best_path = args.output_dir / "best.pt"
    best_loss_path = args.output_dir / "best_loss.pt"
    best_retrieval_path = args.output_dir / "best_raw_top1.pt"
    for epoch in range(1, args.epochs + 1):
        if model.multihead_residual_enabled or model.grouped_soft_experts_enabled:
            anneal_index = max(0, epoch - args.router_warmup_epochs - 1)
            anneal_fraction = min(
                1.0,
                anneal_index / max(1, args.router_temperature_epochs - 1),
            )
            router_temperature = (
                args.router_temperature_start
                + anneal_fraction
                * (args.router_temperature_end - args.router_temperature_start)
            )
            router_force_uniform = epoch <= args.router_warmup_epochs
            router_force_dense = (
                not router_force_uniform
                and epoch
                <= args.router_warmup_epochs + args.router_dense_warmup_epochs
            )
            if model.multihead_residual_enabled:
                model.set_multihead_router_runtime(
                    temperature=router_temperature,
                    expert_dropout=(
                        0.0 if router_force_uniform else args.expert_dropout
                    ),
                    force_uniform=router_force_uniform,
                    force_dense=router_force_dense,
                )
            if model.grouped_soft_experts_enabled:
                model.set_grouped_router_runtime(
                    temperature=router_temperature,
                    force_uniform=router_force_uniform,
                )
            print(
                "ROUTER_SCHEDULE "
                f"epoch={epoch} temperature={router_temperature:.4f} "
                f"force_uniform={router_force_uniform} "
                f"force_dense={router_force_dense} "
                + (
                    f"expert_dropout={model.multihead_expert_bank.expert_dropout:.4f}"
                    if model.multihead_residual_enabled
                    else "expert_dropout=0.0000 grouped_soft=True"
                ),
                flush=True,
            )
        started = time.time()
        train_stats = run_epoch(
            model,
            train_loader,
            train_features,
            anchor_train_targets,
            ip_token_projection,
            openclip_standardization,
            args,
            optimizer,
            args.max_train_batches,
        )
        val_stats = run_epoch(
            model,
            val_loader,
            train_features,
            anchor_train_targets,
            ip_token_projection,
            openclip_standardization,
            args,
            None,
            args.max_val_batches,
        )
        if model.multihead_residual_enabled or model.grouped_soft_experts_enabled:
            val_stats["router_temperature"] = float(router_temperature)
            val_stats["router_force_uniform"] = float(router_force_uniform)
            val_stats["router_force_dense"] = float(router_force_dense)
        # A reconstruction-head-only stage freezes every retrieval tensor.  Its
        # checkpoint must therefore retain the validation-selected anchor/MoE
        # fusion weight from the retrieval checkpoint.  Without this metadata,
        # test evaluation silently falls back to a different fusion rule even
        # though all retrieval parameters are unchanged.
        if (
            (
                args.train_reconstruction_heads_only
                or args.train_openclip_reconstruction_head_only
                or args.train_vae_head_only
            )
            and inherited_anchor_fusion_weight is not None
        ):
            val_stats["anchor_fusion_weight"] = float(
                inherited_anchor_fusion_weight
            )
        if args.checkpoint_metric == "raw_top1" or args.dual_retrieval_checkpoints:
            # Validation ranking is monitoring-only. Preserve every RNG stream so
            # enabling dual checkpoint selection cannot alter subsequent training.
            python_rng_state = random.getstate()
            numpy_rng_state = np.random.get_state()
            torch_rng_state = torch.get_rng_state()
            cuda_rng_state = (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            )
            try:
                val_stats.update(
                    evaluate_validation_retrieval(
                        model,
                        val_loader,
                        train_features,
                        args,
                        anchor_train_targets,
                    )
                )
            finally:
                random.setstate(python_rng_state)
                np.random.set_state(numpy_rng_state)
                torch.set_rng_state(torch_rng_state)
                if cuda_rng_state is not None:
                    torch.cuda.set_rng_state_all(cuda_rng_state)
        elapsed = time.time() - started
        append_log(log_path, epoch, elapsed, optimizer.param_groups[0]["lr"], train_stats, val_stats, metric_keys)
        retrieval_message = (
            f" raw_top1={val_stats['retrieval_top1']:.5f} "
            f"raw_top5={val_stats['retrieval_top5']:.5f}"
            + (
                f" moe_top1={val_stats['retrieval_moe_top1']:.5f} "
                f"anchor_top1={val_stats['retrieval_anchor_top1']:.5f} "
                f"anchor_w={val_stats['anchor_fusion_weight']:.2f}"
                if "retrieval_anchor_top1" in val_stats
                else ""
            )
            if "retrieval_top1" in val_stats
            else ""
        )
        print(
            f"epoch={epoch:03d} seconds={elapsed:.1f} train={train_stats['loss']:.5f} "
            f"val={val_stats['loss']:.5f} independent={val_stats['independent_loss']:.5f}"
            f"{retrieval_message}",
            flush=True,
        )
        loss_improved = val_stats["loss"] < best_loss - 1e-5
        if "retrieval_top1" in val_stats:
            top1 = val_stats["retrieval_top1"]
            top5 = val_stats["retrieval_top5"]
            retrieval_improved = (
                top1 > best_retrieval_top1 + 1e-12
                or (
                    abs(top1 - best_retrieval_top1) <= 1e-12
                    and top5 > best_retrieval_top5 + 1e-12
                )
            )
        else:
            retrieval_improved = False

        # --fixed-epochs N: train exactly N epochs and keep the last weights
        # (MindEye2 protocol, final fine-tuning without a validation holdout).
        _me2_fixed = int(args.fixed_epochs or 0)
        if _me2_fixed > 0:
            loss_improved = True
            retrieval_improved = "retrieval_top1" in val_stats
        if args.dual_retrieval_checkpoints:
            checkpoint_payload = {
                "model": model.state_dict(),
                "epoch": epoch,
                "val": val_stats,
                "config": config,
            }
            if loss_improved:
                best_loss = val_stats["loss"]
                best_loss_epoch = epoch
                stale_loss = 0
                torch.save(checkpoint_payload, best_loss_path)
                print(
                    f"BEST_LOSS epoch={epoch} val={best_loss:.6f} "
                    f"raw_top1={top1:.6f} raw_top5={top5:.6f}",
                    flush=True,
                )
            else:
                stale_loss += 1
            if retrieval_improved:
                best_retrieval_top1 = top1
                best_retrieval_top5 = top5
                best_retrieval_epoch = epoch
                stale_retrieval = 0
                torch.save(checkpoint_payload, best_retrieval_path)
                print(
                    f"BEST_RAW_TOP1 epoch={epoch} val={val_stats['loss']:.6f} "
                    f"raw_top1={top1:.6f} raw_top5={top5:.6f}",
                    flush=True,
                )
            else:
                stale_retrieval += 1
            if stale_loss >= args.patience and stale_retrieval >= args.patience:
                print(
                    f"EARLY_STOP_DUAL epoch={epoch} "
                    f"best_loss_epoch={best_loss_epoch} "
                    f"best_raw_top1_epoch={best_retrieval_epoch}",
                    flush=True,
                )
                break
            if _me2_fixed > 0 and epoch >= _me2_fixed:
                print(f"FIXED_EPOCHS_STOP epoch={epoch}", flush=True)
                break
            continue

        if args.checkpoint_metric == "raw_top1":
            improved = retrieval_improved
        elif args.checkpoint_metric == "reconstruction":
            improved = (
                val_stats["reconstruction_selection_loss"]
                < best_reconstruction_loss - 1e-5
            )
        else:
            improved = loss_improved
        if improved:
            best_loss = val_stats["loss"]
            best_reconstruction_loss = val_stats[
                "reconstruction_selection_loss"
            ]
            if "retrieval_top1" in val_stats:
                best_retrieval_top1 = val_stats["retrieval_top1"]
                best_retrieval_top5 = val_stats["retrieval_top5"]
            best_epoch = epoch
            stale = 0
            torch.save(
                {"model": model.state_dict(), "epoch": epoch, "val": val_stats, "config": config},
                best_path,
            )
            print(
                f"BEST epoch={epoch} val={best_loss:.6f} "
                f"selection={args.checkpoint_metric} "
                f"raw_top1={best_retrieval_top1:.6f} "
                f"raw_top5={best_retrieval_top5:.6f} "
                f"reconstruction={best_reconstruction_loss:.6f}",
                flush=True,
            )
        else:
            stale += 1
        if stale >= args.patience:
            print(f"EARLY_STOP epoch={epoch} best_epoch={best_epoch}", flush=True)
            break

    def build_test_loader(subject: str) -> DataLoader:
        args.subject = subject
        if args.electrode_position_encoding != "learned_id":
            if args.modality == "eeg":
                from bha.data.eeg_montage import assert_things_eeg2_dataset_files

                assert_things_eeg2_dataset_files(
                    args.data_root,
                    [subject],
                    splits=("test",),
                )
            print(
                "MONTAGE_ROPE_PRELOAD_GATE_PASS split=test "
                f"subject={subject} channels={modality_num_channels}",
                flush=True,
            )
        test_dataset = make_dataset(args, train=False)
        if args.electrode_position_encoding != "learned_id":
            if args.modality == "meg":
                from bha.data.meg_montage import assert_things_meg_channel_order

                assert_things_meg_channel_order(
                    test_dataset.dataset.ch_names,
                    context=(
                        "LatentMoE THINGS-MEG evaluation dataset " + subject
                    ),
                )
            else:
                from bha.data.eeg_montage import assert_things_eeg2_channel_order

                assert_things_eeg2_channel_order(
                    test_dataset.dataset.ch_names,
                    context="LatentMoE evaluation dataset " + subject,
                )
            print(
                "MONTAGE_ROPE_GATE_PASS split=test "
                f"subject={subject} channels={modality_num_channels}",
                flush=True,
            )
        return DataLoader(
            test_dataset,
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=True,
            persistent_workers=args.workers > 0,
        )

    def evaluate_checkpoint(
        checkpoint_path: Path,
        selection: str,
        test_loader: DataLoader,
        evaluation_subject: str,
    ) -> dict:
        checkpoint = load_checkpoint(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        model.load_state_dict(checkpoint["model"])
        model.to(args.device)
        checkpoint_val = checkpoint["val"]
        if model.multihead_residual_enabled:
            model.set_multihead_router_runtime(
                temperature=float(
                    checkpoint_val.get(
                        "router_temperature", args.router_temperature_end
                    )
                ),
                expert_dropout=0.0,
                force_uniform=bool(
                    checkpoint_val.get("router_force_uniform", 0.0)
                ),
                force_dense=bool(
                    checkpoint_val.get("router_force_dense", 0.0)
                ),
            )
        if model.grouped_soft_experts_enabled:
            model.set_grouped_router_runtime(
                temperature=float(
                    checkpoint_val.get(
                        "router_temperature", args.router_temperature_end
                    )
                ),
                force_uniform=bool(
                    checkpoint_val.get("router_force_uniform", 0.0)
                ),
            )
        if nsd_mode.is_nsd():
            args.nsd_score_dump = str(
                per_subject_root / evaluation_subject
                / f"scores_best_{selection}.pt"
            )
            (per_subject_root / evaluation_subject).mkdir(
                parents=True, exist_ok=True
            )
        checkpoint_metrics = evaluate_test(
            model,
            test_loader,
            test_features,
            args,
            anchor_targets=anchor_test_targets,
            anchor_fusion_weight=checkpoint_val.get("anchor_fusion_weight"),
            ip_token_projection=ip_token_projection,
        )
        checkpoint_metrics.update(
            best_epoch=int(checkpoint["epoch"]),
            best_val_loss=float(checkpoint_val["loss"]),
            best_val_retrieval_top1=(
                float(checkpoint_val["retrieval_top1"])
                if "retrieval_top1" in checkpoint_val
                else None
            ),
            best_val_retrieval_top5=(
                float(checkpoint_val["retrieval_top5"])
                if "retrieval_top5" in checkpoint_val
                else None
            ),
            best_val_reconstruction_loss=(
                float(checkpoint_val["reconstruction_selection_loss"])
                if selection == "reconstruction"
                else None
            ),
            checkpoint_metric=selection,
            checkpoint=str(checkpoint_path.resolve()),
            seed=args.seed,
            subject=evaluation_subject,
            evaluation_protocol=evaluation_protocol,
        )
        return checkpoint_metrics

    if args.dual_retrieval_checkpoints:
        checkpoint_paths = {
            "loss": best_loss_path,
            "raw_top1": best_retrieval_path,
        }
        selected_path = checkpoint_paths[args.checkpoint_metric]
        selected_checkpoint = load_checkpoint(
            selected_path, map_location="cpu", weights_only=False
        )
        torch.save(selected_checkpoint, best_path)
        best_epoch = int(selected_checkpoint["epoch"])
        best_reconstruction_loss = float(
            selected_checkpoint["val"]["reconstruction_selection_loss"]
        )
    else:
        checkpoint_paths = {args.checkpoint_metric: best_path}

    metric_names = (
        "eeg_to_image_top1",
        "eeg_to_image_top5",
        "image_to_eeg_top1",
        "image_to_eeg_top5",
    )
    original_subject = args.subject
    per_subject_metrics: dict[str, dict] = {}
    per_subject_root = args.output_dir / "per_subject"
    per_subject_root.mkdir(parents=True, exist_ok=True)
    for evaluation_subject in evaluation_subject_list:
        test_loader = build_test_loader(evaluation_subject)
        evaluated = {
            selection: evaluate_checkpoint(
                path, selection, test_loader, evaluation_subject
            )
            for selection, path in checkpoint_paths.items()
        }
        metrics = dict(evaluated[args.checkpoint_metric])
        if args.dual_retrieval_checkpoints:
            # Copy before attaching the bundle to avoid a recursive JSON object.
            metrics["dual_checkpoint_metrics"] = evaluated
        subject_dir = per_subject_root / evaluation_subject
        subject_dir.mkdir(parents=True, exist_ok=True)
        for selection, selection_metrics in evaluated.items():
            (subject_dir / f"metrics_best_{selection}.json").write_text(
                json.dumps(selection_metrics, indent=2) + "\n",
                encoding="utf-8",
            )
        (subject_dir / "metrics.json").write_text(
            json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
        )
        with (subject_dir / "metrics.tsv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(["scoring", *metric_names])
            for scoring in ("raw", "csls10"):
                row = metrics["fused"][scoring]
                writer.writerow([scoring, *(row[name] for name in metric_names)])
        (subject_dir / "COMPLETED").write_text(
            f"checkpoint_metric={args.checkpoint_metric} "
            f"subject={evaluation_subject}\n",
            encoding="utf-8",
        )
        per_subject_metrics[evaluation_subject] = metrics
        print(
            "SUBJECT_FINAL_METRICS="
            + json.dumps({evaluation_subject: metrics}),
            flush=True,
        )
    args.subject = original_subject

    primary_subject = evaluation_subject_list[0]
    metrics = per_subject_metrics[primary_subject]
    if args.dual_retrieval_checkpoints:
        for selection, selection_metrics in metrics[
            "dual_checkpoint_metrics"
        ].items():
            (args.output_dir / f"metrics_best_{selection}.json").write_text(
                json.dumps(selection_metrics, indent=2) + "\n",
                encoding="utf-8",
            )
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "metrics.tsv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["scoring", *metric_names])
        for scoring in ("raw", "csls10"):
            row = metrics["fused"][scoring]
            writer.writerow([scoring, *(row[name] for name in metric_names)])

    aggregate = {}
    for scoring in ("raw", "csls10"):
        aggregate[scoring] = {}
        for name in metric_names:
            values = [
                float(row["fused"][scoring][name])
                for row in per_subject_metrics.values()
            ]
            aggregate[scoring][name] = {
                "mean": statistics.fmean(values),
                "sd_across_subjects": (
                    statistics.stdev(values) if len(values) > 1 else 0.0
                ),
            }
    aggregate_summary = {
        "evaluation_protocol": evaluation_protocol,
        "train_subjects": train_subject_list,
        "evaluation_subjects": evaluation_subject_list,
        "subject_count": len(evaluation_subject_list),
        "seed": args.seed,
        "checkpoint_metric": args.checkpoint_metric,
        "checkpoint": str(selected_path.resolve())
        if args.dual_retrieval_checkpoints
        else str(best_path.resolve()),
        "aggregate": aggregate,
        "per_subject": {
            subject: row["fused"]
            for subject, row in per_subject_metrics.items()
        },
    }
    (args.output_dir / "aggregate_metrics.json").write_text(
        json.dumps(aggregate_summary, indent=2) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "per_subject_metrics.tsv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["subject", "scoring", *metric_names])
        for subject, subject_metrics in per_subject_metrics.items():
            for scoring in ("raw", "csls10"):
                row = subject_metrics["fused"][scoring]
                writer.writerow(
                    [subject, scoring, *(row[name] for name in metric_names)]
                )

    report_lines = [
        "# Pooled-within retrieval evaluation",
        "",
        f"Protocol: {evaluation_protocol}",
        f"Training subjects: {', '.join(train_subject_list)}",
        f"Checkpoint selection: validation {args.checkpoint_metric}",
        "",
        "| Scoring | EEG→Image Top-1 | EEG→Image Top-5 | Image→EEG Top-1 | Image→EEG Top-5 |",
        "|---|---:|---:|---:|---:|",
    ]
    for scoring in ("raw", "csls10"):
        cells = []
        for name in metric_names:
            summary = aggregate[scoring][name]
            cells.append(
                f"{100 * summary['mean']:.2f}±"
                f"{100 * summary['sd_across_subjects']:.2f}"
            )
        report_lines.append(f"| {scoring} | " + " | ".join(cells) + " |")
    report_lines.extend((
        "",
        "Per-subject values are in `per_subject_metrics.tsv`.",
    ))
    (args.output_dir / "REPORT.md").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )

    best_epoch = int(metrics["best_epoch"])
    best_loss = float(metrics["best_val_loss"])
    if metrics["best_val_retrieval_top1"] is not None:
        best_retrieval_top1 = float(metrics["best_val_retrieval_top1"])
        best_retrieval_top5 = float(metrics["best_val_retrieval_top5"])
    (args.output_dir / "COMPLETED").write_text(
        f"best_epoch={best_epoch} best_val_loss={metrics['best_val_loss']:.6f} "
        f"checkpoint_metric={args.checkpoint_metric} "
        f"best_val_top1={metrics['best_val_retrieval_top1']} "
        f"best_val_top5={metrics['best_val_retrieval_top5']} "
        f"dual_retrieval_checkpoints={args.dual_retrieval_checkpoints} "
        f"evaluation_protocol={evaluation_protocol} "
        f"evaluation_subjects={','.join(evaluation_subject_list)}\n",
        encoding="utf-8",
    )
    print("FINAL_METRICS=" + json.dumps(aggregate_summary), flush=True)


if __name__ == "__main__":
    main()
