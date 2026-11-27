#!/usr/bin/env python3
"""Fail-closed tensor audit for canonical Stage 0 -> Stage 1 -> Stage 2."""

from __future__ import annotations

from bha.checkpoint_io import load_checkpoint
import argparse
import json
from pathlib import Path

import torch

from bha.models.retrieval.group_moe import subject_id_base_from_config


def load_state(path: Path) -> tuple[dict[str, torch.Tensor], dict]:
    payload = load_checkpoint(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and isinstance(payload.get("model"), dict):
        return payload["model"], dict(payload.get("config", {}))
    if not isinstance(payload, dict) or not all(
        isinstance(value, torch.Tensor) for value in payload.values()
    ):
        raise TypeError(f"Unsupported checkpoint payload: {path}")
    return payload, {}


def assert_equal_state(
    reference: dict[str, torch.Tensor],
    candidate: dict[str, torch.Tensor],
    *,
    candidate_prefix: str = "",
) -> int:
    missing = [name for name in reference if candidate_prefix + name not in candidate]
    if missing:
        raise RuntimeError(f"Missing frozen tensors: {missing[:10]}")
    changed = [
        name
        for name, tensor in reference.items()
        if not torch.equal(tensor, candidate[candidate_prefix + name])
    ]
    if changed:
        raise RuntimeError(f"Frozen tensors changed: {changed[:10]}")
    return len(reference)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage0", type=Path, required=True)
    parser.add_argument("--stage1", type=Path, required=True)
    parser.add_argument("--stage2", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-zero-based", action="store_true")
    args = parser.parse_args()

    stage0, _ = load_state(args.stage0)
    stage1, config1 = load_state(args.stage1)
    stage2, config2 = load_state(args.stage2)
    stage0_stage1_count = assert_equal_state(
        stage0, stage1, candidate_prefix="brain."
    )
    stage1_stage2_count = assert_equal_state(stage1, stage2)
    missing_stage1 = sorted(set(stage1) - set(stage2))
    unexpected_stage2 = sorted(set(stage2) - set(stage1))
    if missing_stage1:
        raise RuntimeError(f"Stage 2 dropped Stage-1 tensors: {missing_stage1[:10]}")
    invalid_new = [
        name for name in unexpected_stage2
        if not name.startswith("grouped_expert_bank.")
    ]
    if invalid_new:
        raise RuntimeError(f"Unexpected non-grouped Stage-2 tensors: {invalid_new[:10]}")
    if not unexpected_stage2:
        raise RuntimeError("Stage 2 did not add a grouped expert bank")
    if not bool(config2.get("train_grouped_soft_experts_only", False)):
        raise RuntimeError("Stage 2 is not marked grouped-soft-only")
    if args.require_zero_based:
        for label, config in (("stage1", config1), ("stage2", config2)):
            if subject_id_base_from_config(config) != 0:
                raise RuntimeError(f"{label} is not explicitly zero-based")
            if config.get("subject_id_base") != 0:
                raise RuntimeError(f"{label} lacks subject_id_base=0")

    report = {
        "status": "PASS",
        "stage0_to_stage1_exact_tensors": stage0_stage1_count,
        "stage1_to_stage2_exact_tensors": stage1_stage2_count,
        "stage2_new_grouped_tensors": len(unexpected_stage2),
        "subject_id_base": config2.get("subject_id_base"),
        "stage0": str(args.stage0.resolve()),
        "stage1": str(args.stage1.resolve()),
        "stage2": str(args.stage2.resolve()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
