#!/usr/bin/env python3
"""MindEye2 protocol on NSD: pretrain on seven subjects, fine-tune on the target.

One cell = one target subject (sub-01/02/05/07) and one seed, on one GPU:

  pre       Stage 1 -> anchor -> grouped on the seven other subjects (their 10% image
            holdout selects the checkpoints);
  ftpilot   every stage fine-tuned on the target from the pretrained weights; the
            target's 10% holdout selects -> per-stage epoch counts (no test data);
  ft        the same fine-tuning on ALL of the target's training images (holdout
            absorbed), each stage trained for the pilot's epoch count, last weights
            kept -> the reported retrieval numbers;
  --reconstruction   the same three steps for the reconstruction adapters, then
            generation and metrics on the target.

Data: the ``train-stats`` variant (z-scoring with training-trial statistics only).
Each step is one `bha run-retrieval --dataset nsd` / `bha run-reconstruction` call with
output root ``<output-root>/<step>_<target>``.

    bha nsd-mindeye2 run --target sub-01 --seed 42 --gpu 0 [--reconstruction]

``merge-anchor`` / ``merge-grouped`` build the fine-tuning initialisations (called by
the retrieval launcher):
  anchor   pretrained anchor model with its frozen BrainViT and fused-target projector
           replaced by this run's fine-tuned Stage-1 weights;
  grouped  pretrained grouped model with every tensor that also exists in this run's
           fine-tuned anchor model replaced by it, so only the grouped experts and
           their router come from pretraining.
"""
from __future__ import annotations


from bha.checkpoint_io import load_checkpoint
from pathlib import Path



def _load(path):
    import torch

    return load_checkpoint(path, map_location="cpu", weights_only=False)


def merge_anchor(pretrained, brain_path, projector_path, out) -> str:
    pre = _load(pretrained)
    model = dict(pre["model"])
    brain = _load(brain_path)
    proj = _load(projector_path)
    bkeys = {k[len("brain."):] for k in model if k.startswith("brain.")}
    if bkeys != set(brain):
        raise RuntimeError(f"brain key mismatch: {sorted(bkeys ^ set(brain))[:5]}")
    pkeys = {k[len("shared_visual_projector."):] for k in model
             if k.startswith("shared_visual_projector.")}
    if pkeys != set(proj):
        raise RuntimeError(f"projector key mismatch: {sorted(pkeys ^ set(proj))[:5]}")
    for k, v in brain.items():
        assert model["brain." + k].shape == v.shape, k
        model["brain." + k] = v
    for k, v in proj.items():
        assert model["shared_visual_projector." + k].shape == v.shape, k
        model["shared_visual_projector." + k] = v
    n_new = len(brain) + len(proj)
    import torch

    torch.save({"model": model, "epoch": 0, "val": pre.get("val", {}), "config": pre.get("config"),
                "merge": {"mode": "anchor", "pretrained": str(pretrained), "brain": str(brain_path),
                          "projector": str(projector_path)}}, out)
    return (f"MERGED anchor: {n_new} tensors from the fine-tuned run, "
            f"{len(model) - n_new} from pretraining -> {Path(out).name}")


def merge_grouped(pretrained, anchor_path, out) -> str:
    pre = _load(pretrained)
    model = dict(pre["model"])
    ft = _load(anchor_path)
    m1 = ft["model"]
    extra = set(m1) - set(model)
    if extra:
        raise RuntimeError(
            f"Anchor tensors missing from the pretrained grouped model: {sorted(extra)[:5]}")
    for k, v in m1.items():
        assert model[k].shape == v.shape, k
        model[k] = v
    n_new = len(m1)
    import torch

    torch.save({"model": model, "epoch": 0, "val": ft.get("val", {}), "config": ft.get("config"),
                "merge": {"mode": "grouped", "pretrained": str(pretrained),
                          "anchor": str(anchor_path)}}, out)
    return (f"MERGED grouped: {n_new} tensors from the fine-tuned run, "
            f"{len(model) - n_new} from pretraining -> {Path(out).name}")


ALL_SUBJECTS = [f"sub-{i:02d}" for i in range(1, 9)]
EVALUATED = ["sub-01", "sub-02", "sub-05", "sub-07"]
RECON_STAGES = ("high", "vae_base", "phase_a", "phase_b")


def pilot_epochs(cell: Path) -> tuple[int, int, int]:
    """Epochs selected by the pilot's validation holdout for the three stages."""
    import re

    epoch = best = None
    for line in (cell / "logs/stage1.log").read_text().splitlines():
        match = re.search(r"\] Epoch (\d+)/\d+", line)
        if match:
            epoch = int(match.group(1))
        if "New best encoder" in line:
            best = epoch
    anchor = _load(cell / "three_stage/anchor/best_raw_top1.pt")["epoch"]
    grouped = _load(cell / "three_stage/grouped/best_raw_top1.pt")["epoch"]
    if not (best and anchor and grouped):
        raise RuntimeError(f"pilot epochs could not be read below {cell}")
    return int(best), int(anchor), int(grouped)


def run_protocol(args) -> None:
    import json
    import subprocess
    import sys

    from bha.paths import RUNS_ROOT

    target, seed = args.target, args.seed
    root = (args.output_root or RUNS_ROOT / "retrieval" / "nsd-mindeye2").resolve()
    recon_root = (args.reconstruction_root or RUNS_ROOT / "reconstruction" / "nsd-mindeye2").resolve()
    others = [s for s in ALL_SUBJECTS if s != target]
    eval_others = [s for s in EVALUATED if s != target]
    shared = ["--dataset", "nsd", "--variant", "train-stats", "--seeds", str(seed), "--gpus", str(args.gpu)]
    if args.data_root:
        shared += ["--data-root", str(args.data_root)]
    if args.smoke:
        shared += ["--smoke"]

    def launch(module, *arguments):
        command = [sys.executable, "-m", module, *map(str, arguments)]
        print("$", " ".join(command), flush=True)
        subprocess.run(command, check=True)

    def cell(step):
        return root / f"{step}_{target}" / f"seed{seed}" / "within" / "joint8"

    def retrieval(step, *arguments):
        launch("bha.pipelines.retrieval", *shared, "--output-root", root / f"{step}_{target}", *arguments)

    retrieval("pre", "--train-subjects", *others, "--eval-subjects", *eval_others)
    pre = cell("pre")
    finetune = ["--train-subjects", target, "--eval-subjects", target,
                "--init-stage1", (pre / "stage1/checkpoint_path.txt").read_text().strip(),
                "--init-projector", (pre / "stage1/projector_path.txt").read_text().strip(),
                "--init-anchor", pre / "three_stage/anchor/best_raw_top1.pt",
                "--init-grouped", pre / "three_stage/grouped/best_raw_top1.pt"]
    retrieval("ftpilot", *finetune)
    epochs = pilot_epochs(cell("ftpilot"))
    print(f"PILOT epochs stage1={epochs[0]} anchor={epochs[1]} grouped={epochs[2]}", flush=True)
    retrieval("ft", *finetune, "--absorb-validation", target, "--fixed-epochs", *epochs)
    if not args.reconstruction:
        return

    def reconstruction(step, *arguments):
        launch("bha.pipelines.reconstruction", *shared, "--subjects", "joint8",
               "--retrieval-root", root / f"{step}_{target}",
               "--output-root", recon_root / f"{step}_{target}", *arguments)

    def training(step):
        return recon_root / f"{step}_{target}" / f"seed{seed}" / "joint8" / "training"

    reconstruction("pre", "--stages", "train", "--train-subjects", *others, "--eval-subjects", *eval_others)
    heads = training("pre") / "best.pt"
    reconstruction("ftpilot", "--stages", "train", "--train-subjects", target, "--eval-subjects", target,
                   "--init-heads", heads)
    record = json.loads((training("ftpilot") / "metrics.json").read_text())["training"]
    fixed = ",".join(f"{stage}={int(record[stage + '_best_epoch'])}" for stage in RECON_STAGES)
    print(f"RECON PILOT {fixed}", flush=True)
    reconstruction("ft", "--train-subjects", target, "--eval-subjects", target,
                   "--absorb-validation", target, "--init-heads", heads, "--fixed-epochs", fixed)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="bha nsd-mindeye2", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("run")
    p.add_argument("--target", required=True, choices=EVALUATED)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--data-root", type=Path, default=None, help="Overrides BHA_DATA_ROOT.")
    p.add_argument("--output-root", type=Path, default=None,
                   help="Default: <BHA_OUTPUT_ROOT>/runs/retrieval/nsd-mindeye2.")
    p.add_argument("--reconstruction-root", type=Path, default=None,
                   help="Default: <BHA_OUTPUT_ROOT>/runs/reconstruction/nsd-mindeye2.")
    p.add_argument("--reconstruction", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p = commands.add_parser("merge-anchor")
    p.add_argument("--pretrained", type=Path, required=True)
    p.add_argument("--brain", type=Path, required=True)
    p.add_argument("--projector", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = commands.add_parser("merge-grouped")
    p.add_argument("--pretrained", type=Path, required=True)
    p.add_argument("--anchor", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        run_protocol(args)
    elif args.command == "merge-anchor":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        print(merge_anchor(args.pretrained, args.brain, args.projector, args.out))
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        print(merge_grouped(args.pretrained, args.anchor, args.out))


if __name__ == "__main__":
    main()
