#!/usr/bin/env python3
"""Prepare fail-closed THINGS-MEG zero-calibration LOSO views.

Each fold exposes normalized training files for the three seen subjects and a
newly normalized *raw test* file for the outer subject. The outer subject's
training pickle and z-score parameters are never read.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
from pathlib import Path

import numpy as np


SUBJECTS = tuple(f"sub-{index:02d}" for index in range(1, 5))


def pooled_seen_statistics(zscore_root: Path, seen: tuple[str, ...]):
    moments = []
    paths = []
    for subject in seen:
        path = zscore_root / subject / "zscore_params.npz"
        with np.load(path) as payload:
            mean = float(payload["mean"])
            std = float(payload["std"])
        moments.append((mean, std))
        paths.append(str(path.resolve()))
    mean = sum(item[0] for item in moments) / len(moments)
    second = sum(item[1] ** 2 + item[0] ** 2 for item in moments) / len(moments)
    std = math.sqrt(max(0.0, second - mean * mean))
    return mean, std, paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--zscore-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    if args.output_root.exists():
        raise FileExistsError(args.output_root)
    args.output_root.mkdir(parents=True)

    fold_reports = {}
    for outer in SUBJECTS:
        seen = tuple(subject for subject in SUBJECTS if subject != outer)
        mean, std, statistics_inputs = pooled_seen_statistics(
            args.zscore_root, seen
        )
        fold_root = args.output_root / f"outer-{outer}"
        fold_root.mkdir()
        read_paths = list(statistics_inputs)

        for subject in seen:
            subject_root = fold_root / subject
            subject_root.mkdir()
            source = (
                args.zscore_root / subject / "preprocessed_meg_training.pkl"
            ).resolve()
            os.symlink(source, subject_root / "preprocessed_meg_training.pkl")

        outer_root = fold_root / outer
        outer_root.mkdir()
        raw_test_path = (
            args.raw_root / outer / "preprocessed_meg_test.pkl"
        ).resolve()
        read_paths.append(str(raw_test_path))
        with raw_test_path.open("rb") as handle:
            payload = pickle.load(handle)
        raw = np.asarray(payload["meg_data"])
        normalized = ((raw - mean) / std).astype(np.float32)
        flattened_shape = normalized.reshape(-1, 271, 201).shape
        if flattened_shape != (2400, 271, 201):
            raise RuntimeError(f"Bad test shape for {outer}: {normalized.shape}")
        if not np.isfinite(normalized).all():
            raise RuntimeError(f"Non-finite strict-LOSO test values for {outer}")
        output_payload = dict(payload)
        output_payload["meg_data"] = normalized
        output_test = outer_root / "preprocessed_meg_test.pkl"
        with output_test.open("wb") as handle:
            pickle.dump(output_payload, handle, protocol=pickle.HIGHEST_PROTOCOL)

        forbidden = {
            str((args.raw_root / outer / "preprocessed_meg_training.pkl").resolve()),
            str((args.zscore_root / outer / "preprocessed_meg_training.pkl").resolve()),
            str((args.zscore_root / outer / "zscore_params.npz").resolve()),
        }
        if forbidden.intersection(read_paths):
            raise RuntimeError(f"Outer-subject calibration input was read: {outer}")
        report = {
            "protocol": "strict_zero_calibration_loso",
            "outer_subject": outer,
            "seen_subjects": list(seen),
            "normalization": "scalar pooled moments from seen-subject training only",
            "pooled_seen_mean": mean,
            "pooled_seen_std": std,
            "read_paths": read_paths,
            "forbidden_outer_training_paths": sorted(forbidden),
            "forbidden_paths_read": [],
            "outer_test_source": str(raw_test_path),
            "outer_test_output": str(output_test.resolve()),
            "outer_test_stored_shape": list(normalized.shape),
            "outer_test_flattened_shape": list(flattened_shape),
            "outer_test_mean": float(normalized.mean(dtype=np.float64)),
            "outer_test_std": float(normalized.std(dtype=np.float64)),
        }
        (fold_root / "normalization_manifest.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        fold_reports[outer] = report
        print(f"PASS {outer} seen={seen}", flush=True)

    (args.output_root / "MANIFEST.json").write_text(
        json.dumps(fold_reports, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_root / "COMPLETED").write_text("\n", encoding="utf-8")


if __name__ == "__main__":
    main()
