#!/usr/bin/env python3
"""Input and configuration audits of the NSD and TVSD runs.

``input``   before Stage 1: array shapes and finiteness, split disjointness, image
            folders and cached-target shapes (replaces the THINGS data audit).
``config``  after the three-stage readouts: the recorded trainer configurations
            match the recipe (input contract, encodings, protocol, K4/R64 head).
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

TEACHERS = {"dinov2l": ("dinov2l/dinov2l_layer12_cls_{split}.pt", 1024),
            "mae": ("mae/mae_layer18_cls_{split}.pt", 1024),
            "dfn": ("dfn/dfn_layer6_cls_{split}.pt", 768)}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def audit_features(openclip: Path, teachers: Path, train_rows: int, test_rows: int) -> None:
    import torch

    specs = [(openclip / "ViT-H-14_features_{split}.pt", "img_features", 1024)]
    specs += [(teachers / pattern, "cls_features", dim) for pattern, dim in TEACHERS.values()]
    for pattern, key, dim in specs:
        for split, rows in (("train", train_rows), ("test", test_rows)):
            path = Path(str(pattern).format(split=split))
            tensor = torch.load(path, map_location="cpu", weights_only=False)[key]
            require(tuple(tensor.shape) == (rows, dim) and bool(torch.isfinite(tensor).all()),
                    f"bad cached target {path.name}: {tuple(tensor.shape)}")


def nsd_input(args) -> dict:
    data = args.data_root
    manifest = json.loads((data / "manifest.json").read_text())
    train_table = np.load(data / "train_table_nsd.npy")
    test_table = np.load(data / "test_table_nsd.npy")
    test = set(test_table.tolist())
    require(len(test_table) == 1000 and not set(train_table.tolist()) & test,
            "shared1000 leaked into the training feature table")
    for subject in manifest["subjects"]:
        sdir = data / f"subj{subject['subject']:02d}"
        split = np.load(sdir / "split.npz")
        require(not set(split["train_nsd"].tolist()) & test, "test image in train")
        require(not set(split["val_nsd"].tolist()) & test, "test image in val")
        require(not set(split["train_nsd"].tolist()) & set(split["val_nsd"].tolist()), "train/val overlap")
        trials = data / subject["trials"]
        if not trials.is_file():
            trials = data.parent / "betas" / sdir.name / "trials.npy"
        require(np.load(trials, mmap_mode="r").shape[1] == subject["voxels"], "voxel mismatch")
        if subject["evaluated"]:
            require(len(split["test_nsd"]) == 1000 and bool((split["test_reps"] == 3).all()),
                    "evaluated subject lacks 3 repetitions")
    audit_features(args.openclip, args.teachers, len(train_table), 1000)
    return dict(dataset="nsd", subjects=len(manifest["subjects"]), train_table=int(len(train_table)),
                test_table=1000, train_trials=manifest["totals"]["train_trials"],
                val_images=manifest["totals"]["val_images"],
                input_width=max(int(s["voxels"]) for s in manifest["subjects"]) + 1)


def tvsd_input(args) -> dict:
    shapes, channels = {}, None
    for split, rows in (("training", args.train_count), ("test", 3000)):
        with open(args.data_root / args.subject / f"preprocessed_meg_{split}.pkl", "rb") as handle:
            payload = pickle.load(handle)
        data = payload["meg_data"]
        require(data.ndim == 3 and data.shape[0] == rows and data.shape[2] == 5,
                f"unexpected {split} array {data.shape}")
        require(bool(np.isfinite(data).all()), f"non-finite values in {split}")
        require(len(payload["ch_names"]) == data.shape[1], "channel names mismatch")
        channels = int(data.shape[1]) if channels is None else channels
        require(channels == int(data.shape[1]), "train/test channel mismatch")
        shapes[split] = list(data.shape)
    train_dirs = [p for p in args.train_images.iterdir() if p.is_dir()]
    test_dirs = [p for p in args.test_images.iterdir() if p.is_dir()]
    require(len(train_dirs) * 12 == args.train_count and len(test_dirs) == 100,
            f"image folders {len(train_dirs)}/{len(test_dirs)}")
    audit_features(args.openclip, args.teachers, args.train_count, 100)
    return dict(dataset="tvsd", subject=args.subject, channels=channels, train=shapes["training"],
                test=shapes["test"], train_concepts=len(train_dirs), test_images=len(test_dirs))


def config_audit(args) -> dict:
    configs = [json.loads((root / "config.json").read_text()) for root in (args.anchor, args.grouped)]
    if args.dataset == "nsd":
        import os
        channels = int(os.environ.get("BHA_NSD_TOKENS", 128))
        samples = int(os.environ.get("BHA_NSD_TOKEN_DIM", 32))
        protocol = "pooled_within"
    else:
        with open(args.data_root / args.subject / "preprocessed_meg_test.pkl", "rb") as handle:
            channels = int(pickle.load(handle)["meg_data"].shape[1])
        samples, protocol = 5, "within_subject"
    for config in configs:
        require(config.get("modality") == "meg", "wrong modality")
        require(config.get("evaluation_protocol") == protocol, "wrong evaluation protocol")
        require(config.get("input_contract") == {"modality": "meg", "channels": channels,
                                                 "time_samples": samples}, "wrong input contract")
        require(config.get("brainvit_readout") == args.readout, "wrong BrainViT readout")
        require(config.get("temporal_position_encoding") == "dct_init", "wrong temporal encoding")
        require(config.get("electrode_position_encoding") == "learned_id", "wrong position encoding")
        require(config.get("subject_id_base") == 0, "wrong subject-ID base")
        if args.dataset == "nsd":
            require(config.get("disable_subject_token") is True, "subject token enabled")
    final = configs[1]
    require(final.get("grouped_soft_experts") is True, "grouped experts disabled")
    require(final.get("train_grouped_soft_experts_only") is True, "grouped step is not grouped-only")
    require(final.get("grouped_num_experts") == 4 and final.get("grouped_expert_rank") == 64,
            "wrong K4/R64 head")
    return dict(dataset=args.dataset, channels=channels, time_samples=samples, protocol=protocol,
                train_subjects=configs[1].get("train_subject_list"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("input", "config"):
        p = commands.add_parser(name)
        p.add_argument("--dataset", choices=("nsd", "tvsd"), required=True)
        p.add_argument("--subject", required=True)
        p.add_argument("--data-root", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        if name == "input":
            p.add_argument("--train-images", type=Path, required=True)
            p.add_argument("--test-images", type=Path, required=True)
            p.add_argument("--openclip", type=Path, required=True)
            p.add_argument("--teachers", type=Path, required=True)
            p.add_argument("--train-count", type=int, required=True)
        else:
            p.add_argument("--anchor", type=Path, required=True)
            p.add_argument("--grouped", type=Path, required=True)
            p.add_argument("--readout", default="sensor_atms_canonical",
                           help="Expected BrainViT readout (bha.pipelines.retrieval READOUTS).")
    args = parser.parse_args()
    if args.command == "input":
        result = nsd_input(args) if args.dataset == "nsd" else tvsd_input(args)
    else:
        result = config_audit(args)
    result["status"] = "passed"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
