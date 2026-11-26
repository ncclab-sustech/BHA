#!/usr/bin/env python3
"""Evaluate a complete generated-image directory with BHA's native metrics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from bha.evaluation.reconstruction.metrics import (
    compute_metrics,
    load_generated_images_grouped,
    load_gt_images_as_tensor,
)


DIRECTIONS = {
    "PixCorr": "higher",
    "SSIM": "higher",
    "AlexNet(2)": "higher",
    "AlexNet(5)": "higher",
    "InceptionV3": "higher",
    "CLIP": "higher",
    "EffNet-B": "lower",
    "SwAV": "lower",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generated-dir", type=Path, required=True)
    parser.add_argument("--test-images", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def class_directories(root: Path) -> list[str]:
    return sorted(path.name for path in root.iterdir() if path.is_dir())


def main() -> None:
    args = parse_args()
    gt_labels = class_directories(args.test_images)
    generated_labels = class_directories(args.generated_dir)
    if generated_labels != gt_labels:
        missing = sorted(set(gt_labels) - set(generated_labels))
        extra = sorted(set(generated_labels) - set(gt_labels))
        raise RuntimeError(
            "Generated/GT class directories do not align exactly: "
            f"missing={missing[:8]} extra={extra[:8]}"
        )
    counts = {
        label: len(
            [
                path
                for path in (args.generated_dir / label).iterdir()
                if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
            ]
        )
        for label in generated_labels
    }
    unique_counts = set(counts.values())
    if len(unique_counts) != 1 or not unique_counts or min(unique_counts) < 1:
        raise RuntimeError(f"Inconsistent generated images per class: {unique_counts}")

    device = torch.device(args.device)
    recons, n_per_class = load_generated_images_grouped(
        str(args.generated_dir), device
    )
    ground_truth = load_gt_images_as_tensor(str(args.test_images), device)
    metrics, stds = compute_metrics(
        recons, ground_truth, device, n_per_class=n_per_class
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "Metric": metric,
            "Mean": float(metrics[metric]),
            "Std": float(stds[metric]),
            "Direction": DIRECTIONS[metric],
        }
        for metric in DIRECTIONS
    ]
    tsv_path = args.output_dir / "reconstruction_metrics.tsv"
    with tsv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("Metric", "Mean", "Std", "Direction"),
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "status": "ok",
        "generated_dir": str(args.generated_dir.resolve()),
        "test_images": str(args.test_images.resolve()),
        "classes": len(gt_labels),
        "images_per_class": n_per_class,
        "metrics": {
            row["Metric"]: {
                "mean": row["Mean"],
                "std": row["Std"],
                "direction": row["Direction"],
            }
            for row in rows
        },
    }
    json_path = args.output_dir / "reconstruction_metrics.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
