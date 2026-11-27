#!/usr/bin/env python3
"""Train within-subject THINGS-MEG reconstruction heads on frozen BrainViT."""

from __future__ import annotations

from bha.checkpoint_io import load_checkpoint
import argparse
import copy
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

from bha.models.reconstruction.latent_pyramid import PyramidOutput, target_pyramid
from bha.models.reconstruction.meg_adapters import (
    MEGBrainViTReconstruction,
    assert_frozen_state,
    frozen_state_snapshot,
    load_frozen_meg_brainvit,
)
from bha.data.things_meg import MEGDataset
from bha.data import dataset_switch
from bha.data import nsd as nsd_mode
from bha.data import tvsd as tvsd_mode
from bha.training.pretrain import IPTokenProjection


class ConceptAverageView(Dataset):
    """Average K same-concept MEG observations without crossing subjects."""

    def __init__(
        self,
        base: MEGDataset,
        concepts: list[int],
        *,
        examples: int,
        rounds: int,
        seed: int,
        deterministic: bool,
    ) -> None:
        self.base = base
        self.concepts = tuple(int(value) for value in concepts)
        self.examples = int(examples)
        self.rounds = int(rounds)
        self.seed = int(seed)
        self.deterministic = bool(deterministic)
        if not 1 <= self.examples <= 12:
            raise ValueError("Concept averaging examples must lie in [1,12]")
        if self.rounds <= 0:
            raise ValueError("Concept averaging rounds must be positive")

    def __len__(self) -> int:
        return len(self.concepts) * self.rounds

    def __getitem__(self, index: int):
        concept = self.concepts[index % len(self.concepts)]
        start = concept * 12
        if self.examples == 12:
            offsets = torch.arange(12)
        elif self.deterministic:
            generator = torch.Generator().manual_seed(
                self.seed + index * 1_000_003
            )
            offsets = torch.randperm(12, generator=generator)[: self.examples]
        else:
            offsets = torch.randperm(12)[: self.examples]
        indices = start + offsets
        signals = torch.stack(
            [self.base[int(sample)][0] for sample in indices], dim=0
        )
        subject_id = int(self.base.subject_ids[int(indices[0])])
        return signals.mean(dim=0), indices.long(), subject_id


class NSDImageAverageView(Dataset):
    """NSD counterpart of ConceptAverageView (class = NSD image).

    The NSD retrieval port maps the MEG class (concept, 12 single trials) to
    one NSD image (its 1-3 single-trial repetitions).  A sample averages K
    trials of one image of one subject (K=3 = all repetitions; images with
    fewer trials cycle their trials, exactly like the retrieval grouped
    sampler / same-image auxiliary average).  Averaging never crosses
    subjects.  The target index is the image's row of the NSD feature table.
    """

    def __init__(self, base, *, examples: int, rounds: int) -> None:
        self.base = base
        self.examples = int(examples)
        self.rounds = int(rounds)
        if self.examples < 1 or self.rounds < 1:
            raise ValueError("NSD averaging examples/rounds must be positive")
        groups: dict[tuple[int, int], list[int]] = {}
        for index in base.nsd_train_indices:
            key = (int(base.subject_ids[index]), int(base.labels[index]))
            groups.setdefault(key, []).append(int(index))
        self.groups = [groups[key] for key in sorted(groups)]

    def __len__(self) -> int:
        return len(self.groups) * self.rounds

    def __getitem__(self, index: int):
        rows = self.groups[index % len(self.groups)]
        if len(rows) >= self.examples:
            order = torch.randperm(len(rows))[: self.examples].tolist()
            picked = [rows[k] for k in order]
        else:
            start = int(torch.randint(len(rows), (1,)))
            picked = [rows[(start + k) % len(rows)] for k in range(self.examples)]
        signal = torch.stack([self.base.row(r) for r in picked], dim=0).mean(dim=0)
        subject = int(self.base.subject_ids[picked[0]])
        signal[-1] = float(subject)  # exact subject column after averaging
        label = int(self.base.labels[picked[0]])
        return signal, torch.full((self.examples,), label, dtype=torch.long), subject


class NSDRowView(Dataset):
    """Repetition-averaged NSD rows (validation holdout or shared1000 test)."""

    def __init__(self, base, indices: list[int]) -> None:
        self.base = base
        self.indices = [int(i) for i in indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        row = self.indices[index]
        label = int(self.base.labels[row])
        return (
            self.base.row(row),
            torch.tensor([label], dtype=torch.long),
            int(self.base.subject_ids[row]),
        )


class NSDTestView(NSDRowView):
    def __getitem__(self, index: int):
        row = self.indices[index]
        return self.base.row(row), int(self.base.labels[row]), int(self.base.subject_ids[row])


class TestView(Dataset):
    def __init__(self, base: MEGDataset) -> None:
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        item = self.base[index]
        return item[0], int(item[6]), int(item[7])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--brain-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--training-images", type=Path, required=True)
    parser.add_argument("--test-images", type=Path, required=True)
    parser.add_argument("--features-path", type=Path, required=True)
    parser.add_argument("--openclip-train", type=Path, required=True)
    parser.add_argument("--openclip-test", type=Path, required=True)
    parser.add_argument(
        "--vae128-train",
        type=Path,
        help="Optional native 128px VAE targets; otherwise area-downsample VAE512.",
    )
    parser.add_argument("--vae128-test", type=Path)
    parser.add_argument("--vae512-train", type=Path, required=True)
    parser.add_argument("--vae512-test", type=Path, required=True)
    parser.add_argument("--ip-adapter-path", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=200)
    parser.add_argument("--high-epochs", type=int, default=160)
    parser.add_argument("--low-epochs", type=int, default=200)
    parser.add_argument(
        "--low-schedule", choices=("staged", "joint"), default="staged"
    )
    parser.add_argument("--vae-base-epochs", type=int, default=200)
    parser.add_argument("--phase-a-epochs", type=int, default=120)
    parser.add_argument("--phase-b-epochs", type=int, default=80)
    parser.add_argument("--high-patience", type=int, default=20)
    parser.add_argument("--low-patience", type=int, default=20)
    parser.add_argument("--vae-base-patience", type=int, default=20)
    parser.add_argument("--phase-a-patience", type=int, default=15)
    parser.add_argument("--phase-b-patience", type=int, default=12)
    parser.add_argument("--high-lr", type=float, default=3e-4)
    parser.add_argument("--low-lr", type=float, default=3e-4)
    parser.add_argument("--phase-a-lr", type=float, default=3e-4)
    parser.add_argument("--phase-b-lr", type=float, default=3e-4)
    parser.add_argument("--phase-b-vae-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--average-examples", type=int, default=4)
    parser.add_argument("--rounds-per-epoch", type=int, default=3)
    parser.add_argument("--validation-average-examples", type=int, default=12)
    parser.add_argument(
        "--openclip-readout-arch",
        choices=("frozen_calibrator", "context_native"),
        default="frozen_calibrator",
    )
    parser.add_argument(
        "--openclip-lora-placement",
        choices=("last_transformer", "post_token"),
        default="last_transformer",
    )
    parser.add_argument("--openclip-queries", type=int, default=16)
    parser.add_argument("--openclip-lora-rank", type=int, default=64)
    parser.add_argument("--openclip-residual-rank", type=int, default=256)
    parser.add_argument("--openclip-residual-depth", type=int, default=2)
    parser.add_argument("--vae-hidden-rank", type=int, default=1024)
    parser.add_argument("--vae-residual-depth", type=int, default=2)
    parser.add_argument("--pyramid-hidden-channels", type=int, default=64)
    parser.add_argument("--pyramid-attention-heads", type=int, default=4)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    parser.add_argument(
        "--validation-split-seed",
        type=int,
        default=None,
        help=(
            "Held-out-concept split seed (default: --seed, the MEG recipe).  The "
            "three-seed protocol fixes it to 42 while the training seed varies.  "
            "NSD uses the fixed retrieval holdout and ignores it."
        ),
    )
    parser.add_argument(
        "--train-subjects",
        default="sub-01,sub-02,sub-03,sub-04,sub-05,sub-06,sub-07,sub-08",
        help="--dataset nsd: joint training subjects (all eight, as retrieval).",
    )
    parser.add_argument(
        "--eval-subjects",
        default="sub-01,sub-02,sub-05,sub-07",
        help="--dataset nsd: subjects whose shared1000 conditions are predicted.",
    )
    parser.add_argument(
        "--stage0-checkpoint",
        type=Path,
        default=None,
        help=(
            "TVSD: Stage-0 BrainViT checkpoint.  With a Stage-2 --brain-checkpoint "
            "the frozen brain tensors are asserted equal to it; alone (when "
            "--brain-checkpoint is this Stage-0 file) it lets reconstruction start "
            "before Stage 1/2 finish (identical frozen trunk, see freeze audit)."
        ),
    )
    dataset_switch.add_dataset_argument(parser)
    parser.add_argument("--nsd-absorb-val", default="",
                        help="--dataset nsd: subjects (or 'all') whose validation images are "
                             "added to training (MindEye2 protocol, final fine-tuning).")
    parser.add_argument("--init-heads", type=Path, default=None,
                        help="best.pt of a previous run whose adapter weights initialise "
                             "this run (MindEye2 protocol: adapters of the pretraining subjects).")
    parser.add_argument("--fixed-epochs", default="",
                        help="'high=N,vae_base=N,phase_a=N,phase_b=N': train the named stages "
                             "for exactly N epochs and keep the last weights.")
    parser.add_argument("--predict-only", type=Path, default=None,
                        help="best.pt of trained adapters: no training; rebuild the model on "
                             "--brain-checkpoint, load the adapters and write the test metrics "
                             "and predicted_conditions*.pt for the generator.")
    args = parser.parse_args()
    dataset_switch.apply_dataset(args.dataset, args.data_root)
    nsd_mode.absorb_validation(args.nsd_absorb_val)
    return args


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_feature(path: Path, key: str, rows: int, width: int) -> Tensor:
    payload = load_checkpoint(path, map_location="cpu", weights_only=False)
    value = payload[key] if isinstance(payload, dict) else payload
    value = value.float()
    if tuple(value.shape) != (rows, width):
        raise RuntimeError(
            f"Bad feature tensor {path}: {tuple(value.shape)} != {(rows, width)}"
        )
    if not torch.isfinite(value).all():
        raise RuntimeError(f"Non-finite feature tensor: {path}")
    return value


def target_rows() -> tuple[int, int]:
    if nsd_mode.is_nsd():
        m = nsd_mode.manifest()
        return int(m["train_table_size"]), int(m["test_table_size"])
    # --dataset tvsd: 1854 x 12 = 22248 (zero-shot 21048) training images and
    # 100 test images; THINGS-MEG: 19848 / 200.
    return tvsd_mode.expected_train_images(), tvsd_mode.test_classes()


def load_targets(args: argparse.Namespace) -> dict[str, Tensor]:
    # --dataset nsd: 69,566-row training table (nsdId order) and shared1000.
    train_rows, test_rows = target_rows()
    vae512_train = load_feature(
        args.vae512_train, "img_vae_features", train_rows, 16384
    )
    vae512_test = load_feature(
        args.vae512_test, "img_vae_features", test_rows, 16384
    )
    if (args.vae128_train is None) != (args.vae128_test is None):
        raise ValueError("Provide both --vae128-train/--vae128-test or neither")
    if args.vae128_train is None:
        vae128_train = F.interpolate(
            vae512_train.reshape(-1, 4, 64, 64), size=(16, 16), mode="area"
        ).flatten(1)
        vae128_test = F.interpolate(
            vae512_test.reshape(-1, 4, 64, 64), size=(16, 16), mode="area"
        ).flatten(1)
    else:
        vae128_train = load_feature(
            args.vae128_train, "img_vae_features", train_rows, 1024
        )
        vae128_test = load_feature(
            args.vae128_test, "img_vae_features", test_rows, 1024
        )
    return {
        "openclip_train": load_feature(args.openclip_train, "img_features", train_rows, 1024),
        "openclip_test": load_feature(args.openclip_test, "img_features", test_rows, 1024),
        "vae128_train": vae128_train,
        "vae128_test": vae128_test,
        "vae512_train": vae512_train,
        "vae512_test": vae512_test,
    }


def split_concepts(seed: int, ratio: float) -> tuple[list[int], list[int]]:
    if not 0.0 < ratio < 1.0:
        raise ValueError("validation ratio must lie strictly in (0,1)")
    generator = np.random.RandomState(seed)
    values = np.arange(tvsd_mode.train_classes())
    generator.shuffle(values)
    count = max(1, int(round(len(values) * ratio)))
    val = sorted(int(value) for value in values[:count])
    train = sorted(int(value) for value in values[count:])
    if set(train) & set(val):
        raise RuntimeError("Train/validation concept leakage")
    return train, val


def load_test_targets(args: argparse.Namespace) -> dict[str, Tensor]:
    """The test rows of :func:`load_targets` (``--predict-only``)."""
    test_rows = target_rows()[1]
    vae512 = load_feature(args.vae512_test, "img_vae_features", test_rows, 16384)
    if args.vae128_test is None:
        vae128 = F.interpolate(vae512.reshape(-1, 4, 64, 64), size=(16, 16), mode="area").flatten(1)
    else:
        vae128 = load_feature(args.vae128_test, "img_vae_features", test_rows, 1024)
    return {
        "openclip_test": load_feature(args.openclip_test, "img_features", test_rows, 1024),
        "vae128_test": vae128,
        "vae512_test": vae512,
    }


def make_test_loaders(args: argparse.Namespace):
    """Test loader(s) of :func:`make_loaders`: one, or one per evaluated subject (nsd)."""
    common = {"num_workers": args.workers, "pin_memory": True, "persistent_workers": args.workers > 0}
    if not nsd_mode.is_nsd():
        return DataLoader(TestView(make_base(args, train=False)), batch_size=args.eval_batch_size,
                          shuffle=False, **common)
    tests = {}
    for subject in [s.strip() for s in args.eval_subjects.split(",") if s.strip()]:
        base = nsd_mode.NSDDataset(
            data_path=str(args.data_root), subjects=[subject], train=False,
            features_path=str(args.features_path), return_subject_id=True)
        tests[subject] = DataLoader(NSDTestView(base, list(range(len(base)))),
                                    batch_size=args.eval_batch_size, shuffle=False, **common)
    return tests


ADAPTER_SHAPE = (
    "openclip_readout_arch", "openclip_lora_placement", "openclip_queries", "openclip_lora_rank",
    "openclip_residual_rank", "openclip_residual_depth", "vae_hidden_rank", "vae_residual_depth",
    "pyramid_hidden_channels", "pyramid_attention_heads",
)


def predict_only(args: argparse.Namespace, model, brain_reference, ip_projection) -> None:
    """Test metrics and predicted conditions of trained adapters; nothing is trained."""
    payload = load_checkpoint(args.predict_only, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"], strict=True)
    model.to(args.device)
    # the frozen trunk stored with the adapters equals the retrieval checkpoint
    assert_frozen_state(model.brain, brain_reference)
    if nsd_mode.is_nsd():
        model.brain.set_subject_conditioning_enabled(False)
    targets = load_test_targets(args)
    loaders = make_test_loaders(args)
    if nsd_mode.is_nsd():
        test, predictions = {}, {}
        for subject, loader in loaders.items():
            test[subject], predictions[subject] = evaluate_test(model, loader, targets, args, ip_projection)
            torch.save({**predictions[subject], "config": payload["config"], "eval_subject": subject},
                       args.output_dir / f"predicted_conditions_{subject}.pt")
    else:
        test, predictions = evaluate_test(model, loaders, targets, args, ip_projection)
        torch.save({**predictions, "config": payload["config"]}, args.output_dir / "predicted_conditions.pt")
    (args.output_dir / "metrics.json").write_text(json.dumps(
        {"test": test, "recorded_test": payload.get("test_metrics"),
         "adapters": str(args.predict_only), "evaluation_only": True}, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "COMPLETED").write_text("\n", encoding="utf-8")
    print(json.dumps(test, indent=2), flush=True)
    if payload.get("test_metrics") is not None:
        print(f"PREDICT_ONLY equals recorded test metrics: {test == payload['test_metrics']}", flush=True)


def make_base(args: argparse.Namespace, train: bool) -> MEGDataset:
    return MEGDataset(
        data_path=str(args.data_root),
        subjects=[args.subject],
        train=train,
        time_window=[0, 1.0],
        img_directory_training=str(args.training_images),
        img_directory_test=str(args.test_images),
        features_path=str(args.features_path),
        return_subject_id=True,
    )


def make_nsd_loaders(args: argparse.Namespace):
    common = {
        "num_workers": args.workers,
        "pin_memory": True,
        "persistent_workers": args.workers > 0,
    }
    subjects = [s.strip() for s in args.train_subjects.split(",") if s.strip()]
    base = nsd_mode.NSDDataset(
        data_path=str(args.data_root), subjects=subjects, train=True,
        features_path=str(args.features_path), return_subject_id=True,
    )
    train_view = NSDImageAverageView(
        base, examples=args.average_examples, rounds=args.rounds_per_epoch
    )
    train = DataLoader(
        train_view, batch_size=args.batch_size, shuffle=True, drop_last=True,
        **common,
    )
    val = DataLoader(
        NSDRowView(base, base.nsd_val_indices),
        batch_size=args.eval_batch_size, shuffle=False, **common,
    )
    tests = {}
    for subject in [s.strip() for s in args.eval_subjects.split(",") if s.strip()]:
        test_base = nsd_mode.NSDDataset(
            data_path=str(args.data_root), subjects=[subject], train=False,
            features_path=str(args.features_path), return_subject_id=True,
        )
        tests[subject] = DataLoader(
            NSDTestView(test_base, list(range(len(test_base)))),
            batch_size=args.eval_batch_size, shuffle=False, **common,
        )
    return train, val, tests, len(train_view.groups), len(base.nsd_val_indices)


def make_loaders(args: argparse.Namespace):
    if nsd_mode.is_nsd():
        return make_nsd_loaders(args)
    split_seed = (
        args.seed if args.validation_split_seed is None
        else args.validation_split_seed
    )
    train_concepts, val_concepts = split_concepts(
        split_seed, args.validation_ratio
    )
    base = make_base(args, train=True)
    common = {
        "num_workers": args.workers,
        "pin_memory": True,
        "persistent_workers": args.workers > 0,
    }
    train = DataLoader(
        ConceptAverageView(
            base,
            train_concepts,
            examples=args.average_examples,
            rounds=args.rounds_per_epoch,
            seed=args.seed,
            deterministic=False,
        ),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        **common,
    )
    val = DataLoader(
        ConceptAverageView(
            base,
            val_concepts,
            examples=args.validation_average_examples,
            rounds=1,
            seed=split_seed,
            deterministic=True,
        ),
        batch_size=args.eval_batch_size,
        shuffle=False,
        **common,
    )
    test = DataLoader(
        TestView(make_base(args, train=False)),
        batch_size=args.eval_batch_size,
        shuffle=False,
        **common,
    )
    return train, val, test, train_concepts, val_concepts


def averaged_target(targets: Tensor, image_ids: Tensor, device: str) -> Tensor:
    flat = image_ids.reshape(-1)
    values = targets.index_select(0, flat).reshape(
        image_ids.shape[0], image_ids.shape[1], -1
    )
    return values.mean(dim=1).to(device, non_blocking=True)


def symmetric_nce(prediction: Tensor, target: Tensor) -> Tensor:
    prediction = F.normalize(prediction.float(), dim=-1)
    target = F.normalize(target.float(), dim=-1)
    logits = prediction @ target.T / 0.07
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (
        F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
    )


def high_loss(
    prediction: Tensor,
    target: Tensor,
    ip_projection: IPTokenProjection,
) -> dict[str, Tensor]:
    mse = F.mse_loss(prediction.float(), target.float())
    cosine = 1.0 - F.cosine_similarity(
        prediction.float(), target.float(), dim=-1
    ).mean()
    contrast = symmetric_nce(prediction, target)
    predicted_tokens = ip_projection(prediction).float().flatten(1)
    target_tokens = ip_projection(target).float().flatten(1)
    ip_mse = F.mse_loss(predicted_tokens, target_tokens)
    ip_cosine = 1.0 - F.cosine_similarity(
        predicted_tokens, target_tokens, dim=-1
    ).mean()
    loss = 0.9 * mse + 0.1 * contrast + 0.1 * ip_mse + 0.01 * ip_cosine
    return {
        "loss": loss,
        "mse": mse,
        "paired_cosine": 1.0 - cosine,
        "contrast": contrast,
        "ip_mse": ip_mse,
        "ip_token_cosine": 1.0 - ip_cosine,
    }


def vae_base_loss(native: Tensor, target128: Tensor) -> dict[str, Tensor]:
    target128 = target128.reshape(-1, 4, 16, 16)
    native_mse = F.mse_loss(native.float(), target128.float())
    cosine_loss = 1.0 - F.cosine_similarity(
        native.float().flatten(1), target128.float().flatten(1), dim=-1
    ).mean()
    return {
        "loss": native_mse + 0.1 * cosine_loss,
        "native_mse": native_mse,
        "native_paired_cosine": 1.0 - cosine_loss,
    }


def low_loss(
    native: Tensor,
    output: PyramidOutput,
    target128: Tensor,
    target512: Tensor,
    *,
    include_native: bool,
) -> dict[str, Tensor]:
    target128 = target128.reshape(-1, 4, 16, 16)
    target64 = target512.reshape(-1, 4, 64, 64)
    z16, z32, z64, residual32, residual64 = target_pyramid(target64)
    native_mse = F.mse_loss(native.float(), target128.float())
    l16 = F.mse_loss(output.z16.float(), z16.float())
    l32 = F.mse_loss(output.z32.float(), z32.float())
    l64 = F.mse_loss(output.z64.float(), z64.float())
    lr32 = F.mse_loss(output.residual32.float(), residual32.float())
    lr64 = F.mse_loss(output.residual64.float(), residual64.float())
    cosine = 1.0 - F.cosine_similarity(
        output.z64.float().flatten(1), target64.float().flatten(1), dim=-1
    ).mean()
    pyramid_loss = (
        0.5 * l16 + 0.5 * l32 + l64
        + 0.2 * (lr32 + lr64) + 0.05 * cosine
    )
    loss = pyramid_loss + (native_mse if include_native else 0.0)
    return {
        "loss": loss,
        "native_mse": native_mse,
        "z16_mse": l16,
        "z32_mse": l32,
        "z64_mse": l64,
        "residual32_mse": lr32,
        "residual64_mse": lr64,
        "z64_cosine": 1.0 - cosine,
    }


def run_epoch(
    model: MEGBrainViTReconstruction,
    loader: DataLoader,
    targets: dict[str, Tensor],
    stage: str,
    args: argparse.Namespace,
    optimizer: AdamW | None,
    ip_projection: IPTokenProjection,
    max_batches: int,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals: dict[str, float] = {}
    samples = 0
    grad_context = torch.enable_grad if training else torch.no_grad
    with grad_context():
        for step, (meg, image_ids, batch_subject_ids) in enumerate(loader):
            if max_batches and step >= max_batches:
                break
            meg = meg.float().to(args.device, non_blocking=True)
            image_ids = image_ids.long()
            montage_ids = batch_subject_ids.long().to(args.device)
            subject_ids = montage_ids
            if nsd_mode.is_nsd():
                # Subject routing is the last input column (frozen adapter);
                # the BrainViT subject token was disabled in retrieval.
                subject_ids = montage_ids = None
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=args.device.startswith("cuda"),
            ):
                if stage == "high":
                    target = averaged_target(
                        targets["openclip_train"], image_ids, args.device
                    )
                    prediction = model.forward_openclip(
                        meg, subject_ids, montage_ids
                    )
                    values = high_loss(prediction, target, ip_projection)
                elif stage == "vae_base":
                    target128 = averaged_target(
                        targets["vae128_train"], image_ids, args.device
                    )
                    native = model.forward_native_vae(
                        meg, subject_ids, montage_ids
                    )
                    values = vae_base_loss(native, target128)
                else:
                    target128 = averaged_target(
                        targets["vae128_train"], image_ids, args.device
                    )
                    target512 = averaged_target(
                        targets["vae512_train"], image_ids, args.device
                    )
                    native, _, pyramid = model.forward_low(
                        meg, subject_ids, montage_ids
                    )
                    values = low_loss(
                        native,
                        pyramid,
                        target128,
                        target512,
                        include_native=stage in {"phase_b", "joint"},
                    )
            if training:
                values["loss"].backward()
                parameters = [
                    parameter
                    for group in optimizer.param_groups
                    for parameter in group["params"]
                    if parameter.grad is not None
                ]
                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step()
            count = meg.shape[0]
            samples += count
            for name, value in values.items():
                totals[name] = totals.get(name, 0.0) + float(value.detach()) * count
    if samples == 0:
        raise RuntimeError("No reconstruction samples were processed")
    return {name: value / samples for name, value in totals.items()}


def configure_stage(
    model: MEGBrainViTReconstruction, stage: str
) -> list[Tensor]:
    model.requires_grad_(False)
    if stage == "high":
        model.configure_high_trainable()
    elif stage == "vae_base":
        model.vae_adapter.requires_grad_(True)
    elif stage == "phase_a":
        model.pyramid.requires_grad_(True)
    elif stage in {"phase_b", "joint"}:
        model.vae_adapter.requires_grad_(True)
        model.pyramid.requires_grad_(True)
    else:
        raise ValueError(f"Unknown reconstruction stage: {stage}")
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def fit_stage(
    model: MEGBrainViTReconstruction,
    train_loader: DataLoader,
    val_loader: DataLoader,
    targets: dict[str, Tensor],
    stage: str,
    args: argparse.Namespace,
    ip_projection: IPTokenProjection,
) -> dict:
    parameters = configure_stage(model, stage)
    schedules = {
        "high": (args.high_epochs, args.high_patience, args.high_lr),
        "vae_base": (
            args.vae_base_epochs, args.vae_base_patience, args.low_lr
        ),
        "phase_a": (
            args.phase_a_epochs, args.phase_a_patience, args.phase_a_lr
        ),
        "phase_b": (
            args.phase_b_epochs, args.phase_b_patience, args.phase_b_lr
        ),
        "joint": (args.low_epochs, args.low_patience, args.low_lr),
    }
    epochs, patience, lr = schedules[stage]
    # --fixed-epochs stage=N,...: train the named stages for exactly N epochs
    # and keep the last weights (MindEye2 protocol, final fine-tuning).
    _me2_fixed = dict(kv.split("=", 1) for kv in (args.fixed_epochs or "").split(",") if kv)
    _me2_force = stage in _me2_fixed
    if _me2_force:
        epochs = int(_me2_fixed[stage])
        patience = epochs + 1
        print(f"RECON_FIXED_EPOCHS stage={stage} epochs={epochs}", flush=True)
    if stage == "phase_b":
        optimizer = AdamW(
            (
                {"params": list(model.pyramid.parameters()), "lr": lr},
                {
                    "params": list(model.vae_adapter.parameters()),
                    "lr": args.phase_b_vae_lr,
                },
            ),
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = AdamW(
            parameters, lr=lr, weight_decay=args.weight_decay
        )
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    stale = 0
    history = []
    for epoch in range(1, epochs + 1):
        started = time.time()
        train = run_epoch(
            model, train_loader, targets, stage, args, optimizer,
            ip_projection, args.max_train_batches,
        )
        val = run_epoch(
            model, val_loader, targets, stage, args, None,
            ip_projection, args.max_val_batches,
        )
        row = {
            "epoch": epoch,
            "seconds": time.time() - started,
            "train": train,
            "val": val,
        }
        history.append(row)
        print(
            f"STAGE={stage} epoch={epoch:03d} train={train['loss']:.6f} "
            f"val={val['loss']:.6f} stale={stale}/{patience} "
            f"sec={row['seconds']:.1f}",
            flush=True,
        )
        if np.isfinite(val["loss"]) and (_me2_force or val["loss"] < best_loss - 1e-7):
            best_loss = val["loss"]
            best_epoch = epoch
            stale = 0
            if stage == "high":
                best_state = {
                    "openclip_adapter": copy.deepcopy(
                        model.openclip_adapter.state_dict()
                    ),
                    "openclip_transformer_lora": (
                        copy.deepcopy(
                            model.openclip_transformer_lora.state_dict()
                        )
                        if model.openclip_transformer_lora is not None
                        else None
                    ),
                }
            elif stage == "vae_base":
                best_state = {
                    "vae_adapter": copy.deepcopy(model.vae_adapter.state_dict()),
                }
            elif stage == "phase_a":
                best_state = {
                    "pyramid": copy.deepcopy(model.pyramid.state_dict()),
                }
            else:
                best_state = {
                    "vae_adapter": copy.deepcopy(model.vae_adapter.state_dict()),
                    "pyramid": copy.deepcopy(model.pyramid.state_dict()),
                }
        else:
            stale += 1
        if stale >= patience:
            break
    if best_state is None:
        raise RuntimeError(f"Stage {stage} did not produce a finite checkpoint")
    if torch.cuda.is_available() and dataset_switch.ported():
        print(
            f"STAGE_DONE={stage} epochs={len(history)} best_epoch={best_epoch} "
            f"peak_alloc_gb={torch.cuda.max_memory_allocated() / 2**30:.2f} "
            f"peak_reserved_gb={torch.cuda.max_memory_reserved() / 2**30:.2f}",
            flush=True,
        )
    if stage == "high":
        model.openclip_adapter.load_state_dict(
            best_state["openclip_adapter"], strict=True
        )
        if model.openclip_transformer_lora is not None:
            lora_state = best_state["openclip_transformer_lora"]
            if lora_state is None:
                raise RuntimeError("Best high state lacks Transformer LoRA")
            model.openclip_transformer_lora.load_state_dict(
                lora_state, strict=True
            )
    elif stage == "vae_base":
        model.vae_adapter.load_state_dict(
            best_state["vae_adapter"], strict=True
        )
    elif stage == "phase_a":
        model.pyramid.load_state_dict(best_state["pyramid"], strict=True)
    else:
        model.vae_adapter.load_state_dict(best_state["vae_adapter"], strict=True)
        model.pyramid.load_state_dict(best_state["pyramid"], strict=True)
    return {
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "history": history,
    }


@torch.inference_mode()
def evaluate_test(
    model: MEGBrainViTReconstruction,
    loader: DataLoader,
    targets: dict[str, Tensor],
    args: argparse.Namespace,
    ip_projection: IPTokenProjection,
) -> tuple[dict, dict[str, Tensor]]:
    model.eval()
    high_values = []
    native_values = []
    pyramid_values = []
    shuffled_values = []
    image_ids_values = []
    for meg, image_ids, batch_subject_ids in loader:
        meg = meg.float().to(args.device, non_blocking=True)
        montage_ids = batch_subject_ids.long().to(args.device)
        if nsd_mode.is_nsd():
            montage_ids = None
        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=args.device.startswith("cuda"),
        ):
            high = model.forward_openclip(meg, montage_ids, montage_ids)
            native, _, pyramid = model.forward_low(
                meg, montage_ids, montage_ids
            )
            _, _, shuffled = model.forward_low(
                meg, montage_ids, montage_ids, shuffle_neural_condition=True
            )
        high_values.append(high.float().cpu())
        native_values.append(native.float().cpu())
        pyramid_values.append(pyramid.z64.float().cpu())
        shuffled_values.append(shuffled.z64.float().cpu())
        image_ids_values.append(image_ids.long())
    high = torch.cat(high_values)
    native = torch.cat(native_values)
    pyramid = torch.cat(pyramid_values)
    shuffled = torch.cat(shuffled_values)
    image_ids = torch.cat(image_ids_values)
    test_rows = target_rows()[1]
    if not torch.equal(image_ids, torch.arange(test_rows)):
        raise RuntimeError(
            f"Test image IDs are not the canonical 0..{test_rows - 1} order"
        )
    openclip = targets["openclip_test"]
    vae128 = targets["vae128_test"].reshape(-1, 4, 16, 16)
    vae512 = targets["vae512_test"].reshape(-1, 4, 64, 64)
    high_norm = F.normalize(high, dim=-1)
    target_norm = F.normalize(openclip, dim=-1)
    ranking = (high_norm @ target_norm.T).argsort(dim=1, descending=True)
    labels = torch.arange(test_rows)
    high_tokens = ip_projection(high.to(args.device)).float().cpu().flatten(1)
    target_tokens = ip_projection(openclip.to(args.device)).float().cpu().flatten(1)
    metrics = {
        "openclip": {
            "mse": float(F.mse_loss(high, openclip)),
            "paired_cosine": float(F.cosine_similarity(high, openclip, dim=-1).mean()),
            "raw_top1": float((ranking[:, :1] == labels[:, None]).any(1).float().mean()),
            "raw_top5": float((ranking[:, :5] == labels[:, None]).any(1).float().mean()),
            "ip_token_mse": float(F.mse_loss(high_tokens, target_tokens)),
            "ip_token_cosine": float(F.cosine_similarity(high_tokens, target_tokens, dim=-1).mean()),
        },
        "vae128": {
            "mse": float(F.mse_loss(native, vae128)),
            "paired_cosine": float(F.cosine_similarity(native.flatten(1), vae128.flatten(1), dim=-1).mean()),
        },
        "vae512": {
            "mse": float(F.mse_loss(pyramid, vae512)),
            "paired_cosine": float(F.cosine_similarity(pyramid.flatten(1), vae512.flatten(1), dim=-1).mean()),
            "shuffled_condition_mse": float(F.mse_loss(shuffled, vae512)),
        },
    }
    predictions = {
        "openclip_global_image_feature": high,
        "vae_z_res128": native.flatten(1),
        "vae_z_res512": pyramid,
        "vae_z_res512_shuffled_neural_condition": shuffled,
    }
    return metrics, predictions


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing stale output directory: {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    seed_everything(args.seed)
    if args.predict_only is not None:
        # the adapter shapes are those of the trained run
        recorded = load_checkpoint(args.predict_only, map_location="cpu", weights_only=False)["config"]
        for name in ADAPTER_SHAPE:
            setattr(args, name, recorded[name])
        del recorded
    else:
        targets = load_targets(args)
    brain = load_frozen_meg_brainvit(args.brain_checkpoint)
    brain_source = "stage2"
    stage0_equal_tensors = None
    if getattr(brain, "checkpoint_family", None) != (
        "three_stage_latent_moe_grouped_soft_k4_r64"
    ):
        tvsd_stage0 = (
            tvsd_mode.is_tvsd()
            and args.stage0_checkpoint is not None
            and args.stage0_checkpoint.resolve() == args.brain_checkpoint.resolve()
        )
        if not tvsd_stage0:
            raise RuntimeError(
                "The unified MEG reconstruction run must start from the promoted "
                "Stage-2 LatentMoE grouped-soft K4/R64 retrieval checkpoint"
            )
        brain_source = "stage0"
        brain.subject_id_base = 0
    elif args.stage0_checkpoint is not None:
        stage0_brain = load_frozen_meg_brainvit(args.stage0_checkpoint)
        reference = stage0_brain.state_dict()
        current = brain.state_dict()
        if set(reference) != set(current) or any(
            not torch.equal(reference[name], current[name]) for name in reference
        ):
            raise RuntimeError(
                "Stage-2 frozen BrainViT differs from the Stage-0 checkpoint"
            )
        stage0_equal_tensors = len(reference)
        del stage0_brain
    if tvsd_mode.is_tvsd():
        print(
            f"BRAIN source={brain_source} family={brain.checkpoint_family} "
            f"channels={int(brain.num_channels)} stage0_equal={stage0_equal_tensors}",
            flush=True,
        )
    brain_reference = frozen_state_snapshot(brain)
    model = MEGBrainViTReconstruction(
        brain,
        openclip_readout_arch=args.openclip_readout_arch,
        openclip_lora_placement=args.openclip_lora_placement,
        openclip_queries=args.openclip_queries,
        openclip_lora_rank=args.openclip_lora_rank,
        openclip_residual_rank=args.openclip_residual_rank,
        openclip_residual_depth=args.openclip_residual_depth,
        vae_hidden_rank=args.vae_hidden_rank,
        vae_residual_depth=args.vae_residual_depth,
        pyramid_hidden_channels=args.pyramid_hidden_channels,
        pyramid_attention_heads=args.pyramid_attention_heads,
    ).to(args.device)
    # --init-heads <best.pt>: initialise the adapters from a previous run
    # (MindEye2 protocol: adapters pretrained on the other seven subjects).
    _me2_init = str(args.init_heads) if args.init_heads is not None else ""
    if _me2_init:
        _me2_payload = load_checkpoint(_me2_init, map_location="cpu", weights_only=False)["model"]
        _me2_heads = {k: v for k, v in _me2_payload.items() if not k.startswith("brain.")}
        _me2_res = model.load_state_dict(_me2_heads, strict=False)
        _me2_bad = [k for k in _me2_res.missing_keys if not k.startswith("brain.")]
        if _me2_bad or _me2_res.unexpected_keys:
            raise RuntimeError(f"recon head init mismatch: missing={_me2_bad[:5]} "
                               f"unexpected={_me2_res.unexpected_keys[:5]}")
        model.to(args.device)
        assert_frozen_state(model.brain, brain_reference)
        print(f"RECON_INIT_HEADS {_me2_init} tensors={len(_me2_heads)}", flush=True)
    if args.predict_only is not None:
        predict_only(args, model, brain_reference, IPTokenProjection.from_safetensors(
            str(args.ip_adapter_path), device=args.device).requires_grad_(False).eval())
        return
    if nsd_mode.is_nsd():
        model.brain.set_subject_conditioning_enabled(False)
        train_loader, val_loader, test_loaders, train_groups, val_rows = make_loaders(args)
        train_concepts, val_concepts = range(train_groups), range(val_rows)
        test_loader = None
    else:
        train_loader, val_loader, test_loader, train_concepts, val_concepts = make_loaders(args)
    ip_projection = IPTokenProjection.from_safetensors(
        str(args.ip_adapter_path), device=args.device
    ).requires_grad_(False).eval()
    high = fit_stage(
        model, train_loader, val_loader, targets, "high", args, ip_projection
    )
    assert_frozen_state(model.brain, brain_reference)
    if args.low_schedule == "staged":
        vae_base = fit_stage(
            model, train_loader, val_loader, targets, "vae_base", args,
            ip_projection,
        )
        assert_frozen_state(model.brain, brain_reference)
        phase_a = fit_stage(
            model, train_loader, val_loader, targets, "phase_a", args,
            ip_projection,
        )
        assert_frozen_state(model.brain, brain_reference)
        phase_b = fit_stage(
            model, train_loader, val_loader, targets, "phase_b", args,
            ip_projection,
        )
        low = phase_b
        training = {
            "high": high,
            "vae_base": vae_base,
            "phase_a": phase_a,
            "phase_b": phase_b,
        }
    else:
        low = fit_stage(
            model, train_loader, val_loader, targets, "joint", args,
            ip_projection,
        )
        training = {"high": high, "joint": low}
    if nsd_mode.is_nsd():
        test, predictions = {}, {}
        for subject, loader in test_loaders.items():
            test[subject], predictions[subject] = evaluate_test(
                model, loader, targets, args, ip_projection
            )
    else:
        test, predictions = evaluate_test(
            model, test_loader, targets, args, ip_projection
        )
    dataset_config = {}
    if nsd_mode.is_nsd():
        dataset_config = {
            "dataset": "nsd",
            "nsd_train_subjects": args.train_subjects,
            "nsd_eval_subjects": args.eval_subjects,
            "nsd_token_grid": list(nsd_mode.token_grid()),
            "nsd_training_unit": (
                "K-trial same-image average (K=all 3 repetitions, cycled when fewer), "
                "1 round/epoch; validation = retrieval 10% image holdout (rep-averaged); "
                "test = shared1000 3-rep means"
            ),
        }
    elif tvsd_mode.is_tvsd():
        dataset_config = {
            "dataset": "tvsd",
            "num_channels": int(brain.num_channels),
            "time_samples": tvsd_mode.time_samples(),
            "brain_source": brain_source,
            "stage0_checkpoint": (
                str(args.stage0_checkpoint.resolve())
                if args.stage0_checkpoint is not None else None
            ),
            "stage2_brain_equals_stage0_tensors": stage0_equal_tensors,
        }
    if dataset_config or args.validation_split_seed is not None:
        dataset_config["validation_split_seed"] = (
            args.seed if args.validation_split_seed is None
            else args.validation_split_seed
        )
    config = {
        "architecture": (
            "frozen unified canonical-ATMS BrainViT; last-Transformer LoRA + "
            "frozen canonical readout OpenCLIP calibrator; canonical-ATMS vector "
            "VAE coarse head; 271-token-conditioned staged latent pyramid"
        ),
        "strong_default_profile": (
            "frozen_calibrator_last_transformer_lora_plus_"
            "vae_base_phase_a_phase_b"
        ),
        "modality": "meg",
        **dataset_config,
        "subject": args.subject,
        "seed": args.seed,
        "brain_checkpoint": str(args.brain_checkpoint.resolve()),
        "retrieval_checkpoint_family": brain.checkpoint_family,
        "subject_id_base": brain.subject_id_base,
        "brain_frozen_exact": True,
        "evaluation_protocol": "pooled_within" if nsd_mode.is_nsd() else "within_subject",
        "train_concepts": len(train_concepts),
        "validation_concepts": len(val_concepts),
        "validation_split": "nsd_retrieval_image_holdout" if nsd_mode.is_nsd() else "heldout_concept",
        "average_examples": args.average_examples,
        "rounds_per_epoch": args.rounds_per_epoch,
        "validation_average_examples": args.validation_average_examples,
        "openclip_readout_arch": args.openclip_readout_arch,
        "openclip_lora_placement": args.openclip_lora_placement,
        "openclip_queries": args.openclip_queries,
        "openclip_lora_rank": args.openclip_lora_rank,
        "openclip_residual_rank": args.openclip_residual_rank,
        "openclip_residual_depth": args.openclip_residual_depth,
        "vae_hidden_rank": args.vae_hidden_rank,
        "vae_residual_depth": args.vae_residual_depth,
        "pyramid_hidden_channels": args.pyramid_hidden_channels,
        "pyramid_attention_heads": args.pyramid_attention_heads,
        "low_training_schedule": args.low_schedule,
        "parameter_report": model.parameter_report(),
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    payload = {
        "model": model.state_dict(),
        "config": config,
        "training": training,
        "test_metrics": test,
        "integrity": {
            "brain_unchanged": True,
            "checked_tensors": len(brain_reference),
        },
    }
    torch.save(payload, args.output_dir / "best.pt")
    if nsd_mode.is_nsd():
        for subject, values in predictions.items():
            torch.save(
                {**values, "config": config, "eval_subject": subject},
                args.output_dir / f"predicted_conditions_{subject}.pt",
            )
    else:
        torch.save(
            {**predictions, "config": config},
            args.output_dir / "predicted_conditions.pt",
        )
    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "metrics.json").write_text(
        json.dumps(
            {
                "training": {
                    "high_best_epoch": high["best_epoch"],
                    "high_best_val_loss": high["best_val_loss"],
                    "low_best_epoch": low["best_epoch"],
                    "low_best_val_loss": low["best_val_loss"],
                    "schedule": args.low_schedule,
                    **(
                        {
                            "vae_base_best_epoch": vae_base["best_epoch"],
                            "vae_base_best_val_loss": vae_base["best_val_loss"],
                            "phase_a_best_epoch": phase_a["best_epoch"],
                            "phase_a_best_val_loss": phase_a["best_val_loss"],
                            "phase_b_best_epoch": phase_b["best_epoch"],
                            "phase_b_best_val_loss": phase_b["best_val_loss"],
                        }
                        if args.low_schedule == "staged" else {}
                    ),
                },
                "test": test,
                "integrity": payload["integrity"],
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "COMPLETED").write_text("\n", encoding="utf-8")
    print(json.dumps(test, indent=2), flush=True)


if __name__ == "__main__":
    main()
