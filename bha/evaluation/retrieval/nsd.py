#!/usr/bin/env python3
"""MindEye2-style retrieval table for an NSD run (300-way x 30 draws, 1000-way).

Readouts
  stage1_fused   Stage-1 BrainViT embedding vs the Stage-1 fused visual target
                 (mae,dinov2l,dfn + OpenCLIP fusion projector, patch_proj.pth).
  anchor_shared / anchor_gated, grouped_shared / grouped_gated
                 score matrices saved by bha.training.retrieval.trainer (--dataset nsd)
                 for the raw-top-1-selected checkpoint of the two three-stage readout
                 steps (shared = always-on shared-fusion expert; gated = shared +
                 gate * routed teacher experts).  grouped_gated is the full method.
Metrics (per subject, test query = mean of the 3 repetitions of a shared1000 image)
  image retrieval  : brain -> correct image among N candidate images (row argmax)
  brain retrieval  : image -> correct brain response among N (column argmax)
  300-way          : N=300 random test images, averaged over 30 draws (MindEye2);
                     the same 30 draws (seeded) are used for every readout/subject.
  1000-way         : all 1000 shared images.
  raw cosine scores are primary; CSLS-2 (recomputed inside each N x N block) is secondary.
Usage: python -m bha.evaluation.retrieval.nsd --run-root CELL --data DATA --features FEATURES
       [--subjects sub-01,...] [--output-dir DIR]
CELL is a cell of `bha run-retrieval --dataset nsd` (stage1/, three_stage/anchor,
three_stage/grouped); --stage1-dir / --anchor-dir / --grouped-dir name other layouts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from bha.data import dataset_switch


def csls(score: torch.Tensor, k: int) -> torch.Tensor:
    k = min(k, score.shape[0], score.shape[1])
    row = score.topk(k, dim=1).values.mean(dim=1, keepdim=True)
    col = score.topk(k, dim=0).values.mean(dim=0, keepdim=True)
    return 2 * score - row - col


def top1(score: torch.Tensor) -> tuple[float, float]:
    target = torch.arange(score.shape[0])
    image = (score.argmax(dim=1) == target).float().mean().item()
    brain = (score.argmax(dim=0) == target).float().mean().item()
    return image, brain


def metrics(score: torch.Tensor, draws: list[np.ndarray]) -> dict[str, float]:
    score = score.double().cpu()
    out = {}
    for name, transform in (("raw", lambda s: s), ("csls2", lambda s: csls(s, 2))):
        img, brn = [], []
        for idx in draws:
            t = torch.as_tensor(idx)
            i, b = top1(transform(score[t][:, t]))
            img.append(i)
            brn.append(b)
        out[f"{name}_image_300"] = float(np.mean(img))
        out[f"{name}_brain_300"] = float(np.mean(brn))
        i, b = top1(transform(score))
        out[f"{name}_image_1000"] = i
        out[f"{name}_brain_1000"] = b
    return out


@torch.no_grad()
def stage1_scores(stage1_dir: Path, data: Path, features: Path, subjects: list[str], device: str):
    from bha.data import nsd as nsd_mode
    from bha.models.encoders.atms import build_fusion_projector
    from bha.models.encoders.brain_vit import BrainViT

    ckpt = Path((stage1_dir / "checkpoint_path.txt").read_text().strip())
    proj = Path((stage1_dir / "projector_path.txt").read_text().strip())
    brain = BrainViT(num_channels=271, sequence_length=201, num_subjects=10, num_latents=1024,
                     num_queries=16, transformer_layers=1, electrode_position_encoding="learned_id",
                     readout_type="sensor_atms_canonical", temporal_position_encoding="dct_init",
                     train_visual_probability=0.0)
    brain.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=True)
    brain.set_subject_conditioning_enabled(False)
    brain.to(device).eval()
    projector = build_fusion_projector(
        fusion_type="mae,dinov2l,dfn", fusion_arch="sum", out_dim=1024, hidden_dim=1024, cls_dim=1024,
        extra_source_dims={"dinov2l": 1024, "mae": 1024, "dfn": 768}, proj_depth=1, refine_depth=1)
    projector.load_state_dict(torch.load(proj, map_location="cpu", weights_only=False), strict=True)
    projector.to(device).eval()
    load = lambda p, k: torch.load(features / p, map_location="cpu", weights_only=False)[k].float().to(device)
    target = projector(load("OpenCLIP/ViT-H-14/ViT-H-14_features_test.pt", "img_features"),
                       dinov2l=load("vision_cls/dinov2l/dinov2l_layer12_cls_test.pt", "cls_features"),
                       mae=load("vision_cls/mae/mae_layer18_cls_test.pt", "cls_features"),
                       dfn=load("vision_cls/dfn/dfn_layer6_cls_test.pt", "cls_features"))
    target = F.normalize(target.float(), dim=-1)
    out = {}
    for subject in subjects:
        ds = nsd_mode.NSDDataset(data_path=str(data), subjects=[subject], train=False,
                                 features_path=str(features / "OpenCLIP/ViT-H-14"))
        x = torch.stack([ds.row(i) for i in range(len(ds))]).to(device)
        labels = ds.labels.numpy()
        if not np.array_equal(labels, np.arange(1000)):
            raise RuntimeError(f"{subject}: expected all 1000 shared images in table order")
        emb = torch.cat([brain(x[i:i + 250], None) for i in range(0, len(x), 250)])
        out[subject] = (F.normalize(emb.float(), dim=-1) @ target.T).cpu()
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--subjects", default="sub-01,sub-02,sub-05,sub-07")
    p.add_argument("--selection", default="raw_top1")
    p.add_argument("--draws", type=int, default=30)
    p.add_argument("--way", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output-dir", type=Path, default=None,
                   help="Where the three result files go (default: the run root).")
    p.add_argument("--stage1-dir", type=Path, default=None, help="Default: <run root>/stage1.")
    p.add_argument("--anchor-dir", type=Path, default=None, help="Default: <run root>/three_stage/anchor.")
    p.add_argument("--grouped-dir", type=Path, default=None, help="Default: <run root>/three_stage/grouped.")
    args = p.parse_args()
    dataset_switch.apply_dataset("nsd", args.data)
    out_dir = args.output_dir or args.run_root
    out_dir.mkdir(parents=True, exist_ok=True)
    subjects = [s.strip() for s in args.subjects.split(",") if s.strip()]
    rng = np.random.RandomState(args.seed)
    draws = [rng.permutation(1000)[: args.way] for _ in range(args.draws)]

    stage1_dir = args.stage1_dir or args.run_root / "stage1"
    readout_dirs = (("anchor", args.anchor_dir or args.run_root / "three_stage/anchor"),
                    ("grouped", args.grouped_dir or args.run_root / "three_stage/grouped"))
    scores: dict[str, dict[str, torch.Tensor]] = {"stage1_fused": stage1_scores(
        stage1_dir, args.data, args.features, subjects, args.device)}
    for stage, folder in readout_dirs:
        for subject in subjects:
            path = folder / "per_subject" / subject / f"scores_best_{args.selection}.pt"
            if not path.is_file():
                print(f"[warn] missing {path}")
                continue
            dump = torch.load(path, map_location="cpu", weights_only=False)
            scores.setdefault(f"{stage}_shared", {})[subject] = dump["shared"]
            scores.setdefault(f"{stage}_gated", {})[subject] = dump["gated"]

    table = {}
    for readout, per_subject in scores.items():
        table[readout] = {}
        for subject, score in per_subject.items():
            if tuple(score.shape) != (1000, 1000):
                raise RuntimeError(f"{readout} {subject}: score shape {tuple(score.shape)}")
            table[readout][subject] = metrics(score, draws)
        keys = next(iter(table[readout].values())).keys()
        table[readout]["mean"] = {k: float(np.mean([table[readout][s][k] for s in subjects
                                                    if s in table[readout]])) for k in keys}
    out_json = out_dir / "nsd_retrieval_metrics.json"
    out_json.write_text(json.dumps({"protocol": {
        "test_query": "mean of 3 repetitions (shared1000)", "way": args.way, "draws": args.draws,
        "seed": args.seed, "selection": args.selection, "primary": "raw cosine", "secondary": "CSLS-2"},
        "table": table}, indent=2) + "\n")

    cols = ["image_300", "brain_300", "image_1000", "brain_1000"]
    lines = []
    for scoring in ("raw", "csls2"):
        lines.append(f"## {scoring} (top-1 %, test query = 3-rep mean; 300-way = mean of {args.draws} draws)")
        header = "| readout | " + " | ".join(f"{s} {c}" for s in subjects + ["mean"] for c in cols) + " |"
        lines.append(header)
        lines.append("|" + "---|" * (1 + len(cols) * (len(subjects) + 1)))
        for readout in table:
            cells = []
            for s in subjects + ["mean"]:
                for c in cols:
                    v = table[readout].get(s, {}).get(f"{scoring}_{c}")
                    cells.append("-" if v is None else f"{100 * v:.1f}")
            lines.append(f"| {readout} | " + " | ".join(cells) + " |")
        lines.append("")
    tsv = ["readout\tsubject\t" + "\t".join(f"{sc}_{c}" for sc in ("raw", "csls2") for c in cols)]
    for readout in table:
        for s in subjects + ["mean"]:
            if s in table[readout]:
                tsv.append(f"{readout}\t{s}\t" + "\t".join(
                    f"{table[readout][s][f'{sc}_{c}']:.4f}" for sc in ("raw", "csls2") for c in cols))
    (out_dir / "nsd_retrieval_metrics.tsv").write_text("\n".join(tsv) + "\n")
    (out_dir / "nsd_retrieval_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
