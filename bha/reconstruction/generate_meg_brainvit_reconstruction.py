#!/usr/bin/env python3
"""Generate SDXL-Turbo images from trained THINGS-MEG reconstruction heads."""

from __future__ import annotations
from bha.checkpoint_io import load_checkpoint
from bha.paths import MODELS_ROOT as _BHA_MODELS


import argparse
import json
from pathlib import Path

import torch

from bha.reconstruction.reconstruct_fusion_adapter_blend import (
    build_pipeline,
    run_dual_blended_denoising,
)
from bha.reconstruction.reconstruct_blend import denoising_step_count
from bha.reconstruction.reconstruct_latent_moe_blend import class_names
from bha.data import dataset_switch
from bha.data import nsd as nsd_mode
from bha.data import tvsd as tvsd_mode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--conditions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--test-images", type=Path, required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument(
        "--sdxl-model-path",
        type=Path,
        default=_BHA_MODELS / 'sdxl-turbo',
    )
    parser.add_argument(
        "--ip-adapter-path",
        type=Path,
        default=Path(
            str(_BHA_MODELS / 'ip-adapter/sdxl_models/ip-adapter_sdxl_vit-h.safetensors')
        ),
    )
    parser.add_argument(
        "--fusion-adapter-dir",
        type=Path,
        default=None,
        help=(
            "Optional legacy fusion adapter. The unified MEG protocol fixes "
            "--fusion-scale=0 and therefore does not load this artifact."
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ip-scale", type=float, default=1.5)
    parser.add_argument("--fusion-scale", type=float, default=0.0)
    parser.add_argument("--vae-strength", type=float, default=0.25)
    parser.add_argument("--sdxl-steps", type=int, default=5)
    parser.add_argument("--high-level-steps", type=int, default=3)
    parser.add_argument("--guidance-scale", type=float, default=0.0)
    parser.add_argument("--prompt", default="best quality, high quality")
    parser.add_argument(
        "--negative-prompt",
        default="monochrome, lowres, bad anatomy, worst quality, low quality",
    )
    parser.add_argument("--num-gen-per-class", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-classes", type=int, default=0)
    dataset_switch.add_dataset_argument(parser)
    args = parser.parse_args()
    dataset_switch.apply_dataset(args.dataset)
    return args


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing stale output directory: {args.output_dir}")
    expected_sdxl = Path(
        str(_BHA_MODELS / 'sdxl-turbo')
    ).resolve()
    expected_ip_adapter = Path(
        str(_BHA_MODELS / 'ip-adapter/sdxl_models/ip-adapter_sdxl_vit-h.safetensors')
    ).resolve()
    if args.sdxl_model_path.resolve() != expected_sdxl:
        raise ValueError(
            "The strong MEG protocol requires the audited SDXL-Turbo model: "
            f"{expected_sdxl}"
        )
    if args.ip_adapter_path.resolve() != expected_ip_adapter:
        raise ValueError(
            "The strong MEG protocol requires the audited OpenCLIP-H "
            f"IP-Adapter: {expected_ip_adapter}"
        )
    if args.ip_scale != 1.5:
        raise ValueError("The strong MEG protocol requires ip_scale=1.5")
    if args.fusion_scale != 0.0:
        raise ValueError(
            "The MEG reconstruction protocol requires fusion_scale=0; no "
            "MEG-specific fusion adapter is trained."
        )
    if args.vae_strength != 0.25:
        raise ValueError("The strong MEG protocol requires vae_strength=0.25")
    if args.sdxl_steps != 5 or args.high_level_steps != 3:
        raise ValueError(
            "The strong MEG protocol requires 5 requested SDXL-Turbo steps "
            "and 3 explicit high-level denoising steps"
        )
    if args.guidance_scale != 0.0:
        raise ValueError("The strong MEG protocol requires guidance_scale=0")
    if args.num_gen_per_class != 3 and not args.max_classes:
        raise ValueError(
            "Formal MEG evaluation requires three generations per class"
        )
    payload = load_checkpoint(args.conditions, map_location="cpu", weights_only=False)
    high = payload["openclip_global_image_feature"].float()
    latent = payload["vae_z_res512"].float()
    # --dataset nsd: shared1000 (nsdId-sorted folders = test-table order);
    # --dataset tvsd: 100 test images; THINGS-MEG: 200 test concepts.
    test_rows = 1000 if nsd_mode.is_nsd() else tvsd_mode.test_classes()
    if nsd_mode.is_nsd() and payload.get("eval_subject") != args.subject:
        raise RuntimeError(
            f"Conditions are for {payload.get('eval_subject')}, not {args.subject}"
        )
    if tuple(high.shape) != (test_rows, 1024):
        raise RuntimeError(f"Bad OpenCLIP conditions: {tuple(high.shape)}")
    if tuple(latent.shape) != (test_rows, 4, 64, 64):
        raise RuntimeError(f"Bad VAE conditions: {tuple(latent.shape)}")
    labels = class_names(args.test_images)
    if len(labels) != test_rows:
        raise RuntimeError(f"Expected {test_rows} test concepts, found {len(labels)}")
    if args.max_classes:
        labels = labels[: args.max_classes]

    args.output_dir.mkdir(parents=True)
    pipe, openclip_projection, fusion_projection, _ = build_pipeline(args)
    with torch.inference_mode():
        ip_tokens = openclip_projection(high.to(args.device)).to(torch.float16)
        if fusion_projection is not None:
            raise RuntimeError(
                "Unified MEG generation unexpectedly loaded a fusion projection"
            )
        # The dual-attention implementation still expects a second token tensor,
        # but scale_fusion=0 makes this branch exactly inactive.
        fusion_tokens = torch.zeros_like(ip_tokens)
    generated = args.output_dir / "generated_imgs"
    generated.mkdir(parents=True)
    for round_index in range(args.num_gen_per_class):
        for start in range(0, len(labels), args.batch_size):
            stop = min(start + args.batch_size, len(labels))
            generators = [
                torch.Generator(device=args.device).manual_seed(
                    args.seed + round_index * 1_000_000 + index
                )
                for index in range(start, stop)
            ]
            images = run_dual_blended_denoising(
                pipe,
                ip_tokens[start:stop],
                fusion_tokens[start:stop],
                latent[start:stop].to(args.device),
                args.high_level_steps,
                args.sdxl_steps,
                generators,
                guidance_scale=args.guidance_scale,
                prompt_text=args.prompt,
                negative_prompt_text=args.negative_prompt,
                vae_scaling_factor=float(pipe.vae.config.scaling_factor),
            )
            for offset, image in enumerate(images):
                target = generated / labels[start + offset]
                target.mkdir(parents=True, exist_ok=True)
                image.save(target / f"{round_index}.png")
        print(
            f"ROUND={round_index + 1}/{args.num_gen_per_class} "
            f"classes={len(labels)}",
            flush=True,
        )
    config = {
        "profile": "meg_canonical_brainvit_sdxl_turbo_a075_ip150",
        "subject": args.subject,
        **({"dataset": dataset_switch.ported()} if dataset_switch.ported() else {}),
        "conditions": str(args.conditions.resolve()),
        "generator": "SDXL-Turbo",
        "sdxl_model_path": str(args.sdxl_model_path.resolve()),
        "ip_adapter_path": str(args.ip_adapter_path.resolve()),
        "ip_scale": args.ip_scale,
        "fusion_scale": args.fusion_scale,
        "fusion_adapter_dir": None,
        "fusion_condition": "zero/inactive API placeholder; no adapter loaded",
        "vae_strength": args.vae_strength,
        "high_level_strength": 1.0 - args.vae_strength,
        "sdxl_steps": args.sdxl_steps,
        "effective_high_level_steps": args.high_level_steps,
        "inferred_high_level_steps": denoising_step_count(
            1.0 - args.vae_strength, args.sdxl_steps
        ),
        "high_level_step_rule": "explicit count; equals the floor rule when the two agree",
        "guidance_scale": args.guidance_scale,
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "low_level_latent": "predicted raw SDXL VAE posterior mean [4,64,64]",
        "rounds": args.num_gen_per_class,
        "seed": args.seed,
        "seed_policy": "seed + round*1000000 + class_index",
        "classes": len(labels),
    }
    (args.output_dir / "generation_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "GENERATION_COMPLETED").write_text(
        "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
