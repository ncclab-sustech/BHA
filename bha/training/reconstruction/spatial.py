#!/usr/bin/env python3
"""Train a frozen-head EEG-conditioned SDXL VAE latent pyramid."""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset, Subset

from bha.models.reconstruction.task_adapters import (
    BrainViTTaskSpecificReconstruction,
)
from bha.models.retrieval.group_moe import subject_id_base_from_config
from bha.models.reconstruction.latent_pyramid import (
    EEGConditionedLatentPyramid,
    PyramidOutput,
    target_pyramid,
)
from bha.data.things_eeg2 import EEGDataset
from bha.reconstruction.reconstruct_latent_moe_blend import build_model
from bha.training.pretrain import stratified_condition_split


class EEGIndexView(Dataset):
    def __init__(self, dataset: EEGDataset) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        item = self.dataset[index]
        return item[0], int(item[6])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--init-pyramid-checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subject", default="sub-01")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--training-images", type=Path, required=True)
    parser.add_argument("--test-images", type=Path, required=True)
    parser.add_argument("--features-path", type=Path, required=True)
    parser.add_argument("--vae128-train", type=Path, required=True)
    parser.add_argument("--vae128-test", type=Path, required=True)
    parser.add_argument("--vae512-train", type=Path, required=True)
    parser.add_argument("--vae512-test", type=Path, required=True)
    parser.add_argument(
        "--condition-mode", choices=("eeg", "none"), default="eeg"
    )
    parser.add_argument("--phase", choices=("a", "b"), default="a")
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--attention-heads", type=int, default=4)
    parser.add_argument("--gate-init", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=200)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--coarse-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lambda-z16", type=float, default=0.5)
    parser.add_argument("--lambda-z32", type=float, default=0.5)
    parser.add_argument("--lambda-z64", type=float, default=1.0)
    parser.add_argument("--lambda-residual", type=float, default=0.2)
    parser.add_argument("--lambda-cosine", type=float, default=0.05)
    parser.add_argument("--lambda-old128", type=float, default=0.5)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_vae(path: Path, rows: int, side: int) -> tuple[Tensor, dict, list[str]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "img_vae_features" not in payload:
        raise RuntimeError(f"Unsupported VAE payload: {path}")
    tensor = payload["img_vae_features"].float()
    expected = (rows, 4 * side * side)
    if tuple(tensor.shape) != expected:
        raise RuntimeError(f"Bad target shape in {path}: {tuple(tensor.shape)} != {expected}")
    if not torch.isfinite(tensor).all():
        raise RuntimeError(f"Non-finite target in {path}")
    metadata = payload.get("metadata", {})
    if metadata.get("scaled_by_vae_scaling_factor") is not False:
        raise RuntimeError(f"Targets must be raw posterior means: {path}")
    paths = list(payload.get("image_paths", []))
    if paths and len(paths) != rows:
        raise RuntimeError(f"Image-path count mismatch in {path}")
    return tensor, metadata, paths


def assert_target_alignment(paths128: list[str], paths512: list[str], split: str) -> None:
    if not paths128 or not paths512:
        raise RuntimeError(f"{split} target payload is missing image_paths")
    names128 = [Path(path).name for path in paths128]
    names512 = [Path(path).name for path in paths512]
    if names128 != names512:
        first = next(
            index
            for index, pair in enumerate(zip(names128, names512))
            if pair[0] != pair[1]
        )
        raise RuntimeError(
            f"{split} 128/512 target ordering differs at {first}: "
            f"{names128[first]} != {names512[first]}"
        )


def make_dataset(args: argparse.Namespace, train: bool) -> EEGIndexView:
    return EEGIndexView(
        EEGDataset(
            data_path=str(args.data_root),
            subjects=[args.subject],
            train=train,
            time_window=[0, 1.0],
            img_directory_training=str(args.training_images),
            img_directory_test=str(args.test_images),
            features_path=str(args.features_path),
            mix_avg_repetitions=train,
            mix_diverse_k=False,
        )
    )


def make_loaders(args: argparse.Namespace) -> tuple[DataLoader, DataLoader, DataLoader]:
    training = make_dataset(args, train=True)
    train_indices, val_indices = stratified_condition_split(seed=args.seed)
    common = {
        "num_workers": args.workers,
        "pin_memory": True,
        "persistent_workers": args.workers > 0,
    }
    train = DataLoader(
        Subset(training, train_indices),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        **common,
    )
    val = DataLoader(
        Subset(training, val_indices),
        batch_size=args.eval_batch_size,
        shuffle=False,
        **common,
    )
    test = DataLoader(
        make_dataset(args, train=False),
        batch_size=args.eval_batch_size,
        shuffle=False,
        **common,
    )
    return train, val, test


def posterior_features(
    model: BrainViTTaskSpecificReconstruction,
    eeg: Tensor,
    subject_ids: Tensor,
    *,
    coarse_grad: bool,
) -> tuple[Tensor, Tensor]:
    if model.vae_readout_arch != "posterior_grid":
        raise RuntimeError("The pyramid requires the posterior_grid VAE readout")
    posterior_eeg = eeg[:, model.POSTERIOR_START :, :]
    with torch.no_grad():
        tokens = model._context_tokens(posterior_eeg, subject_ids)
        tokens = tokens[:, 1:, :]
    if coarse_grad:
        native_z16 = model.vae_adapter(tokens)
    else:
        with torch.no_grad():
            native_z16 = model.vae_adapter(tokens)
    return native_z16.reshape(-1, 4, 16, 16), tokens


def channel_statistics(
    targets: Tensor, device: str, image_ids: Tensor
) -> dict[str, Tensor]:
    sums: dict[str, Tensor] = {}
    squares: dict[str, Tensor] = {}
    counts: dict[str, int] = {}
    for start in range(0, len(image_ids), 256):
        selected = image_ids[start : start + 256]
        z64 = targets.index_select(0, selected).to(device).reshape(-1, 4, 64, 64)
        values = target_pyramid(z64)
        for name, value in zip(
            ("z16", "z32", "z64", "residual32", "residual64"), values
        ):
            flat = value.permute(1, 0, 2, 3).reshape(4, -1).double()
            current_sum = flat.sum(dim=1).cpu()
            current_square = flat.square().sum(dim=1).cpu()
            sums[name] = sums.get(name, torch.zeros(4, dtype=torch.float64)) + current_sum
            squares[name] = squares.get(
                name, torch.zeros(4, dtype=torch.float64)
            ) + current_square
            counts[name] = counts.get(name, 0) + flat.shape[1]
    statistics: dict[str, Tensor] = {}
    for name in sums:
        mean = sums[name] / counts[name]
        variance = squares[name] / counts[name] - mean.square()
        statistics[name] = variance.clamp_min(1e-12).sqrt().float()
    return statistics


def scaled_mse(prediction: Tensor, target: Tensor, std: Tensor) -> Tensor:
    scale = std.to(prediction.device).view(1, 4, 1, 1).clamp_min(1e-6)
    return ((prediction.float() - target.float()) / scale).square().mean()


def loss_terms(
    output: PyramidOutput,
    target64: Tensor,
    statistics: dict[str, Tensor],
    native_z16: Tensor,
    old128_target: Tensor,
    args: argparse.Namespace,
) -> dict[str, Tensor]:
    z16, z32, z64, residual32, residual64 = target_pyramid(target64)
    l16 = scaled_mse(output.z16, z16, statistics["z16"])
    l32 = scaled_mse(output.z32, z32, statistics["z32"])
    l64 = scaled_mse(output.z64, z64, statistics["z64"])
    lr32 = scaled_mse(
        output.residual32, residual32, statistics["residual32"]
    )
    lr64 = scaled_mse(
        output.residual64, residual64, statistics["residual64"]
    )
    cosine = 1.0 - F.cosine_similarity(
        output.z64.float().flatten(1), z64.float().flatten(1), dim=1
    ).mean()
    old128 = F.mse_loss(native_z16.float(), old128_target.float())
    total = (
        args.lambda_z16 * l16
        + args.lambda_z32 * l32
        + args.lambda_z64 * l64
        + args.lambda_residual * (lr32 + lr64)
        + args.lambda_cosine * cosine
    )
    if args.phase == "b":
        total = total + args.lambda_old128 * old128
    return {
        "loss": total,
        "z16": l16,
        "z32": l32,
        "z64": l64,
        "residual32": lr32,
        "residual64": lr64,
        "cosine_loss": cosine,
        "old128_mse": old128,
    }


def run_epoch(
    model: BrainViTTaskSpecificReconstruction,
    pyramid: EEGConditionedLatentPyramid,
    loader: DataLoader,
    vae128_targets: Tensor,
    vae512_targets: Tensor,
    statistics: dict[str, Tensor],
    args: argparse.Namespace,
    optimizer: AdamW | None,
    max_batches: int,
) -> dict[str, float]:
    training = optimizer is not None
    model.eval()
    pyramid.train(training)
    coarse_grad = training and args.phase == "b"
    if coarse_grad:
        model.vae_adapter.train()
    totals: dict[str, float] = {}
    samples = 0
    grad_context = torch.enable_grad if training else torch.no_grad
    with grad_context():
        for step, (eeg, image_ids) in enumerate(loader):
            if max_batches and step >= max_batches:
                break
            eeg = eeg.float().to(args.device, non_blocking=True)
            image_ids = image_ids.long()
            target64 = vae512_targets.index_select(0, image_ids).to(
                args.device, non_blocking=True
            ).reshape(-1, 4, 64, 64)
            target128 = vae128_targets.index_select(0, image_ids).to(
                args.device, non_blocking=True
            ).reshape(-1, 4, 16, 16)
            subject_ids = torch.full(
                (eeg.shape[0],),
                int(args.subject.rsplit("-", 1)[-1])
                - 1
                + args.subject_id_base,
                dtype=torch.long,
                device=args.device,
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=args.device.startswith("cuda"),
            ):
                native_z16, tokens = posterior_features(
                    model, eeg, subject_ids, coarse_grad=coarse_grad
                )
                output = pyramid(
                    native_z16,
                    tokens if args.condition_mode == "eeg" else None,
                )
                terms = loss_terms(
                    output,
                    target64,
                    statistics,
                    native_z16,
                    target128,
                    args,
                )
            if training:
                terms["loss"].backward()
                trainable = [
                    parameter
                    for group in optimizer.param_groups
                    for parameter in group["params"]
                    if parameter.grad is not None
                ]
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
            count = eeg.shape[0]
            samples += count
            for name, value in terms.items():
                totals[name] = totals.get(name, 0.0) + float(value.detach()) * count
    if not samples:
        raise RuntimeError("No samples were processed")
    return {name: value / samples for name, value in totals.items()}


def paired_correlation(prediction: Tensor, target: Tensor) -> float:
    prediction = prediction.float().flatten(1)
    target = target.float().flatten(1)
    prediction = prediction - prediction.mean(dim=1, keepdim=True)
    target = target - target.mean(dim=1, keepdim=True)
    denominator = prediction.norm(dim=1) * target.norm(dim=1)
    correlation = (prediction * target).sum(dim=1) / denominator.clamp_min(1e-8)
    return float(correlation.mean())


def interface_metrics(
    output: PyramidOutput,
    target64: Tensor,
    statistics: dict[str, Tensor],
) -> dict[str, float]:
    targets = target_pyramid(target64)
    predicted = (output.z16, output.z32, output.z64)
    result: dict[str, float] = {}
    for name, value, target in zip(("z16", "z32", "z64"), predicted, targets[:3]):
        result[f"{name}_mse"] = float(F.mse_loss(value.float(), target.float()))
        result[f"{name}_standardized_mse"] = float(
            scaled_mse(value, target, statistics[name])
        )
        result[f"{name}_paired_cosine"] = float(
            F.cosine_similarity(
                value.float().flatten(1), target.float().flatten(1), dim=1
            ).mean()
        )
    result["residual32_correlation"] = paired_correlation(
        output.residual32, targets[3]
    )
    result["residual64_correlation"] = paired_correlation(
        output.residual64, targets[4]
    )
    return result


@torch.no_grad()
def evaluate_test(
    model: BrainViTTaskSpecificReconstruction,
    pyramid: EEGConditionedLatentPyramid,
    loader: DataLoader,
    vae128_targets: Tensor,
    vae512_targets: Tensor,
    statistics: dict[str, Tensor],
    args: argparse.Namespace,
) -> dict:
    model.eval()
    pyramid.eval()
    native_values: list[Tensor] = []
    token_values: list[Tensor] = []
    image_ids_values: list[Tensor] = []
    for eeg, image_ids in loader:
        eeg = eeg.float().to(args.device, non_blocking=True)
        subject_ids = torch.full(
            (eeg.shape[0],),
            int(args.subject.rsplit("-", 1)[-1])
            - 1
            + args.subject_id_base,
            dtype=torch.long,
            device=args.device,
        )
        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=args.device.startswith("cuda"),
        ):
            native, tokens = posterior_features(
                model, eeg, subject_ids, coarse_grad=False
            )
        native_values.append(native.float().cpu())
        token_values.append(tokens.float().cpu())
        image_ids_values.append(image_ids.long())
    native = torch.cat(native_values).to(args.device)
    tokens = torch.cat(token_values).to(args.device)
    image_ids = torch.cat(image_ids_values)
    target64 = vae512_targets.index_select(0, image_ids).to(args.device).reshape(
        -1, 4, 64, 64
    )
    target128 = vae128_targets.index_select(0, image_ids).to(args.device).reshape(
        -1, 4, 16, 16
    )

    with torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16,
        enabled=args.device.startswith("cuda"),
    ):
        learned = pyramid(
            native, tokens if args.condition_mode == "eeg" else None
        )
        shuffled = (
            pyramid(native, tokens, shuffle_eeg=True)
            if args.condition_mode == "eeg"
            else None
        )
        oracle = pyramid(
            target128, tokens if args.condition_mode == "eeg" else None
        )
    bilinear32 = F.interpolate(
        native, size=(32, 32), mode="bilinear", align_corners=False
    )
    bilinear64 = F.interpolate(
        native, size=(64, 64), mode="bilinear", align_corners=False
    )
    zeros32 = torch.zeros_like(bilinear32)
    zeros64 = torch.zeros_like(bilinear64)
    baseline = PyramidOutput(native, bilinear32, bilinear64, zeros32, zeros64)
    result = {
        "baseline_bilinear": interface_metrics(baseline, target64, statistics),
        "learned": interface_metrics(learned, target64, statistics),
        # This is a distribution-shift diagnostic, not a trained oracle: the
        # CoarseAdapter was fitted on predicted native z16 values.
        "gt_native128_input_probe_not_trained_oracle": interface_metrics(
            oracle, target64, statistics
        ),
        "old_native128": {
            "mse": float(F.mse_loss(native.float(), target128.float())),
            "paired_cosine": float(
                F.cosine_similarity(native.flatten(1), target128.flatten(1), dim=1).mean()
            ),
        },
        "gates": {
            "coarse": float(pyramid.coarse_adapter.gate.detach()),
            "gamma32": float(pyramid.gamma32.detach()),
            "gamma64": float(pyramid.gamma64.detach()),
        },
    }
    if shuffled is not None:
        result["shuffled_eeg"] = interface_metrics(shuffled, target64, statistics)
    return result


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing stale output directory: {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    seed_everything(args.seed)

    base_payload = torch.load(
        args.base_checkpoint, map_location="cpu", weights_only=False
    )
    model, base_config = build_model(base_payload)
    args.subject_id_base = subject_id_base_from_config(
        base_config.get("base_config", base_config)
    )
    if not isinstance(model, BrainViTTaskSpecificReconstruction):
        raise TypeError("Base checkpoint is not task-specific reconstruction")
    model.requires_grad_(False).eval().to(args.device)

    pyramid = EEGConditionedLatentPyramid(
        hidden_channels=args.hidden_channels,
        attention_heads=args.attention_heads,
        use_eeg_condition=args.condition_mode == "eeg",
        gate_init=args.gate_init,
    ).to(args.device)
    initial_payload = None
    if args.init_pyramid_checkpoint is not None:
        initial_payload = torch.load(
            args.init_pyramid_checkpoint, map_location="cpu", weights_only=False
        )
        initial_config = initial_payload.get("config", {})
        if Path(initial_config.get("base_checkpoint", "")).resolve() != args.base_checkpoint.resolve():
            raise RuntimeError("Initial pyramid uses a different base checkpoint")
        pyramid.load_state_dict(initial_payload["pyramid"], strict=True)
        if "vae_adapter" in initial_payload:
            model.vae_adapter.load_state_dict(
                initial_payload["vae_adapter"], strict=True
            )

    vae128_train, metadata128_train, paths128_train = load_vae(
        args.vae128_train, 16540, 16
    )
    vae128_test, metadata128_test, paths128_test = load_vae(
        args.vae128_test, 200, 16
    )
    vae512_train, metadata512_train, paths512_train = load_vae(
        args.vae512_train, 16540, 64
    )
    vae512_test, metadata512_test, paths512_test = load_vae(
        args.vae512_test, 200, 64
    )
    assert_target_alignment(paths128_train, paths512_train, "train")
    assert_target_alignment(paths128_test, paths512_test, "test")
    fit_indices, _ = stratified_condition_split(seed=args.seed)
    # Four EEG repetitions share one image condition.  Normalization/loss
    # scales must be estimated from fit conditions only, never validation or
    # the public 200-image test split.
    fit_image_ids = torch.tensor(
        sorted({index // 4 for index in fit_indices}), dtype=torch.long
    )
    if tuple(fit_image_ids.shape) != (14886,):
        raise RuntimeError(
            f"Unexpected fit-condition count: {tuple(fit_image_ids.shape)}"
        )
    statistics = channel_statistics(
        vae512_train, args.device, fit_image_ids
    )

    model_reference = {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
        if args.phase != "b" or not name.startswith("vae_adapter.")
    }
    pyramid.requires_grad_(True)
    groups = [{"params": list(pyramid.parameters()), "lr": args.lr}]
    if args.phase == "b":
        model.vae_adapter.requires_grad_(True)
        groups.append(
            {"params": list(model.vae_adapter.parameters()), "lr": args.coarse_lr}
        )
    optimizer = AdamW(groups, weight_decay=args.weight_decay)
    train_loader, val_loader, test_loader = make_loaders(args)

    config = {
        "architecture": "EEG-conditioned latent pyramid with CoarseAdapter",
        "base_checkpoint": str(args.base_checkpoint.resolve()),
        "base_reconstruction_config": base_config,
        "subject": args.subject,
        "seed": args.seed,
        "phase": args.phase,
        "condition_mode": args.condition_mode,
        "target_contract": "raw unscaled SDXL AutoencoderKL posterior mean",
        "pyramid_target": "single 512 encode then area-downsample to 32/16",
        "split_protocol": "train-derived stratified condition validation; test held out",
        "statistics_fit_condition_count": len(fit_image_ids),
        "parameter_report": pyramid.parameter_report(),
        "statistics": {name: value.tolist() for name, value in statistics.items()},
        "target_metadata": {
            "vae128_train": metadata128_train,
            "vae128_test": metadata128_test,
            "vae512_train": metadata512_train,
            "vae512_test": metadata512_test,
        },
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(config["parameter_report"], indent=2), flush=True)

    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    stale = 0
    history_path = args.output_dir / "history.jsonl"
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        train = run_epoch(
            model,
            pyramid,
            train_loader,
            vae128_train,
            vae512_train,
            statistics,
            args,
            optimizer,
            args.max_train_batches,
        )
        val = run_epoch(
            model,
            pyramid,
            val_loader,
            vae128_train,
            vae512_train,
            statistics,
            args,
            None,
            args.max_val_batches,
        )
        row = {
            "epoch": epoch,
            "seconds": time.time() - started,
            "train": train,
            "val": val,
            "gates": {
                "coarse": float(pyramid.coarse_adapter.gate.detach()),
                "gamma32": float(pyramid.gamma32.detach()),
                "gamma64": float(pyramid.gamma64.detach()),
            },
        }
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        print(
            f"EPOCH={epoch} train={train['loss']:.6f} "
            f"val={val['loss']:.6f} z64={val['z64']:.6f} "
            f"cos={1.0-val['cosine_loss']:.4f} stale={stale}/{args.patience} "
            f"sec={row['seconds']:.1f}",
            flush=True,
        )
        if val["loss"] < best_loss - 1e-7:
            best_loss = val["loss"]
            best_epoch = epoch
            stale = 0
            best_state = {
                "pyramid": copy.deepcopy(pyramid.state_dict()),
                "vae_adapter": (
                    copy.deepcopy(model.vae_adapter.state_dict())
                    if args.phase == "b"
                    else None
                ),
            }
        else:
            stale += 1
        if stale >= args.patience:
            break
    if best_state is None:
        raise RuntimeError("Training did not produce a finite checkpoint")
    pyramid.load_state_dict(best_state["pyramid"], strict=True)
    if best_state["vae_adapter"] is not None:
        model.vae_adapter.load_state_dict(best_state["vae_adapter"], strict=True)

    changed = []
    current = model.state_dict()
    for name, reference in model_reference.items():
        if name not in current or not torch.equal(current[name].detach().cpu(), reference):
            changed.append(name)
    if changed:
        raise RuntimeError(f"Frozen base tensors changed: {changed[:10]}")

    test_metrics = evaluate_test(
        model,
        pyramid,
        test_loader,
        vae128_test,
        vae512_test,
        statistics,
        args,
    )
    payload = {
        "pyramid": pyramid.state_dict(),
        "config": config,
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "statistics": statistics,
        "test_metrics": test_metrics,
        "base_integrity": {
            "unchanged": True,
            "checked_tensors": len(model_reference),
            "allowed_trainable_prefix": "vae_adapter." if args.phase == "b" else None,
        },
        "high_interface": base_payload.get("interfaces", {}).get("openclip", {}),
    }
    if args.phase == "b":
        payload["vae_adapter"] = model.vae_adapter.state_dict()
    torch.save(payload, args.output_dir / "best.pt")
    summary = {
        key: value
        for key, value in payload.items()
        if key not in {"pyramid", "statistics", "vae_adapter"}
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "COMPLETED").write_text("\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
