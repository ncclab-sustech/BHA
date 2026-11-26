#!/usr/bin/env python3
"""Replay one selected BrainViT LOSO checkpoint with extended CSLS Top-k metrics."""

from __future__ import annotations

import argparse
import json
from argparse import Namespace
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import DataLoader

import bha.training.retrieval.trainer as latent_moe_train
from bha.training.retrieval.trainer import EXPERT_FILES, load_tensor, make_dataset
from bha.training.reconstruction.semantic import build_retrieval


TOPK = (1, 3, 5, 10)
PATH_KEYS = (
    "data_root",
    "training_images",
    "test_images",
    "openclip_train",
    "openclip_test",
    "dinov2l_train",
    "dinov2l_test",
    "mae_train",
    "mae_test",
    "dfn_train",
    "dfn_test",
    "vae_train",
    "vae_test",
    "anchor_visual_proj",
    "anchor_openclip_train",
    "anchor_openclip_test",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def extended_topk_metrics(score: Tensor) -> dict[str, float]:
    """Return both retrieval directions at every Top-k needed by the paper."""
    n = score.shape[0]
    if score.shape != (n, n):
        raise RuntimeError(f"Expected a square score matrix, got {tuple(score.shape)}")
    target = torch.arange(n, device=score.device)[:, None]
    forward = score.argsort(dim=1, descending=True)
    backward = score.T.argsort(dim=1, descending=True)
    result: dict[str, float] = {}
    for k in TOPK:
        width = min(k, n)
        result[f"eeg_to_image_top{k}"] = (
            (forward[:, :width] == target).any(1).float().mean().item()
        )
        result[f"image_to_eeg_top{k}"] = (
            (backward[:, :width] == target).any(1).float().mean().item()
        )
    return result


def namespace_from_config(config: dict, device: str, workers: int) -> Namespace:
    values = dict(config)
    for key in PATH_KEYS:
        value = values.get(key)
        if value:
            values[key] = Path(value)
    values["experts"] = list(config["experts"])
    values["device"] = device
    values["workers"] = workers
    return Namespace(**values)


def main() -> None:
    cli = parse_args()
    stage_dir = (
        cli.run_root
        / cli.subject
        / "stage2_loso_grouped_soft_retrieval"
    )
    checkpoint_path = stage_dir / "best_raw_top1.pt"
    reference_path = stage_dir / "metrics_best_raw_top1.json"
    for path in (checkpoint_path, reference_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = payload["config"]
    if config.get("evaluation_protocol") != "strict_loso":
        raise RuntimeError("Checkpoint is not strict LOSO")
    if config.get("disable_subject_token") is not True:
        raise RuntimeError("Strict replay requires subject tokens to be disabled")
    if config.get("subject") != cli.subject:
        raise RuntimeError(
            f"Checkpoint subject mismatch: {config.get('subject')} != {cli.subject}"
        )

    runtime_args = namespace_from_config(config, cli.device, cli.workers)
    model, _ = build_retrieval(payload)
    selected_temperature = float(
        payload.get("val", {}).get(
            "router_temperature", config.get("router_temperature_end", 1.0)
        )
    )
    if model.grouped_soft_experts_enabled:
        model.set_grouped_router_runtime(
            temperature=selected_temperature,
            force_uniform=bool(
                payload.get("val", {}).get("router_force_uniform", 0.0)
            ),
        )
    model.to(cli.device).eval()

    test_features = {
        name: load_tensor(Path(getattr(runtime_args, f"{name}_test")), EXPERT_FILES[name])
        for name in runtime_args.experts
    }
    for name, dim in config["experts"].items():
        if test_features[name].shape != (200, int(dim)):
            raise RuntimeError(
                f"Bad {name} test feature shape: {tuple(test_features[name].shape)}"
            )

    test_dataset = make_dataset(runtime_args, train=False)
    if len(test_dataset) != 200:
        raise RuntimeError(f"Expected 200 test concepts, got {len(test_dataset)}")
    test_loader = DataLoader(
        test_dataset,
        batch_size=int(config.get("eval_batch_size", 512)),
        shuffle=False,
        num_workers=cli.workers,
        pin_memory=True,
        persistent_workers=cli.workers > 0,
    )

    original_topk_metrics = latent_moe_train.topk_metrics
    latent_moe_train.topk_metrics = extended_topk_metrics
    try:
        replay = latent_moe_train.evaluate_test(
            model,
            test_loader,
            test_features,
            runtime_args,
        )
    finally:
        latent_moe_train.topk_metrics = original_topk_metrics

    metrics = replay["fused"]["csls10"]
    reference = json.loads(reference_path.read_text(encoding="utf-8"))[
        "fused"
    ]["csls10"]
    parity_fields = (
        "eeg_to_image_top1",
        "eeg_to_image_top5",
        "image_to_eeg_top1",
        "image_to_eeg_top5",
    )
    parity_errors = {
        key: abs(float(metrics[key]) - float(reference[key]))
        for key in parity_fields
    }
    if any(error > 1e-8 for error in parity_errors.values()):
        raise RuntimeError(f"Metric replay parity failed: {parity_errors}")

    output = {
        "subject": cli.subject,
        "protocol": "strict_loso; 9 train subjects -> 1 unseen subject",
        "subject_tokens_disabled": True,
        "seed": int(config["seed"]),
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_epoch": int(payload["epoch"]),
        "checkpoint_selection": "train-derived validation raw EEG-to-image Top-1",
        "scoring": "CSLS-10",
        "candidate_count": 200,
        "router_temperature": selected_temperature,
        "fused": metrics,
        "top1_top5_replay_parity": True,
        "top1_top5_max_abs_error": max(parity_errors.values()),
    }
    cli.output.parent.mkdir(parents=True, exist_ok=True)
    cli.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
