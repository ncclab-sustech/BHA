#!/usr/bin/env python3
"""Default PhaseB OpenCLIP + latent-pyramid SDXL-Turbo reconstruction."""

from __future__ import annotations
from bha.paths import PROJECT_ROOT as _BHA_ROOT


import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from bha.models.reconstruction.task_adapters import (
    BrainViTTaskSpecificReconstruction,
)
from bha.models.retrieval.group_moe import subject_id_base_from_config
from bha.models.reconstruction.latent_pyramid import EEGConditionedLatentPyramid
from bha.data.things_eeg2 import EEGDataset
from bha.models.reconstruction.fusion_adapter import extract_fusion_condition
from bha.reconstruction.reconstruct_fusion_adapter_blend import (
    build_pipeline,
    run_dual_blended_denoising,
)
from bha.reconstruction.reconstruct_blend import denoising_step_count
from bha.reconstruction.reconstruct_latent_moe_blend import build_model, class_names


VALID_MODES = {"bilinear", "pyramid", "shuffle_eeg"}
PROJECT_ROOT = _BHA_ROOT
DEFAULT_CONFIG_PATH = (
    PROJECT_ROOT / "configs" / "reconstruction" / "default.json"
)


def _load_config() -> tuple[Path, dict, dict]:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG_PATH
    )
    pre_parser.add_argument("--subject", default=None)
    preliminary, _ = pre_parser.parse_known_args()
    config_path = preliminary.config.expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Reconstruction config not found: {config_path}")
    from bha.paths import resolve_config
    payload = resolve_config(json.loads(config_path.read_text(encoding="utf-8")))
    arguments = payload.get("arguments")
    if not isinstance(arguments, dict):
        raise ValueError(f"Config requires an arguments object: {config_path}")
    configured = dict(arguments)
    selected_subject = preliminary.subject or configured.get("subject", "sub-01")
    subject_checkpoints = payload.get("subject_checkpoints")
    if subject_checkpoints is not None:
        if not isinstance(subject_checkpoints, dict):
            raise ValueError(
                f"subject_checkpoints must be an object: {config_path}"
            )
        subject_defaults = subject_checkpoints.get(selected_subject)
        if not isinstance(subject_defaults, dict):
            raise ValueError(
                f"No subject-specific defaults for {selected_subject} in "
                f"{config_path}"
            )
        supported_subject_defaults = {
            "brain_checkpoint",
            "pyramid_checkpoint",
            "fusion_adapter_dir",
        }
        unknown = sorted(set(subject_defaults) - supported_subject_defaults)
        if unknown:
            raise ValueError(
                f"Unsupported subject defaults in {config_path}: {unknown}"
            )
        configured.update(subject_defaults)
    configured["subject"] = selected_subject
    return config_path, payload, configured


def _configured_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    config_path, payload, configured = _load_config()
    parser = argparse.ArgumentParser(
        description=(
            "PhaseB EEG-conditioned latent pyramid with the validated "
            "SDXL-Turbo reconstruction defaults."
        )
    )
    parser.add_argument("--config", type=Path, default=config_path)
    parser.add_argument(
        "--pyramid-checkpoint",
        type=Path,
        default=(
            _configured_path(configured["pyramid_checkpoint"])
            if configured.get("pyramid_checkpoint") is not None
            else None
        ),
        required=configured.get("pyramid_checkpoint") is None,
    )
    parser.add_argument(
        "--brain-checkpoint",
        type=Path,
        default=(
            _configured_path(configured["brain_checkpoint"])
            if configured.get("brain_checkpoint") is not None
            else None
        ),
        help=(
            "Optional unified BrainViT checkpoint for the high-level branch. "
            "The pyramid checkpoint still supplies the fixed low-level VAE "
            "adapter and Phase-B upsampler."
        ),
    )
    parser.add_argument(
        "--fusion-adapter-dir",
        type=Path,
        default=(
            _configured_path(configured["fusion_adapter_dir"])
            if configured.get("fusion_adapter_dir") is not None
            else None
        ),
    )
    parser.add_argument(
        "--ip-adapter-path",
        type=Path,
        default=_configured_path(configured["ip_adapter_path"]),
    )
    parser.add_argument(
        "--sdxl-model-path",
        type=Path,
        default=_configured_path(configured["sdxl_model_path"]),
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=_configured_path(configured["data_root"]),
    )
    parser.add_argument(
        "--training-images",
        type=Path,
        default=_configured_path(configured["training_images"]),
    )
    parser.add_argument(
        "--test-images",
        type=Path,
        default=_configured_path(configured["test_images"]),
    )
    parser.add_argument(
        "--features-path",
        type=Path,
        default=_configured_path(configured["features_path"]),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subject", default=configured.get("subject", "sub-01"))
    parser.add_argument("--device", default=configured.get("device", "cuda:0"))
    parser.add_argument("--modes", default=configured.get("modes", "pyramid"))
    parser.add_argument(
        "--vae-strength", type=float, default=configured.get("vae_strength", 0.25)
    )
    parser.add_argument(
        "--fusion-scale", type=float, default=configured.get("fusion_scale", 0.0)
    )
    parser.add_argument(
        "--ip-scale", type=float, default=configured.get("ip_scale", 1.5)
    )
    parser.add_argument(
        "--fusion-condition-source",
        default=configured.get("fusion_condition_source", "shared_expert"),
    )
    parser.add_argument(
        "--sdxl-steps", type=int, default=configured.get("sdxl_steps", 5)
    )
    parser.add_argument(
        "--high-level-steps",
        type=int,
        default=configured.get("high_level_steps", 3),
        help=(
            "Explicit count of denoising steps: the last k steps of the "
            "schedule run, and the predicted latent gets the noise of the "
            "first of them. Without it, k = floor((1 - vae_strength) * "
            "sdxl_steps), as in Diffusers img2img (strength .75 with five "
            "steps runs three)."
        ),
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=configured.get("guidance_scale", 0.0),
    )
    parser.add_argument(
        "--prompt", default=configured.get("prompt", "best quality, high quality")
    )
    parser.add_argument(
        "--negative-prompt",
        default=configured.get(
            "negative_prompt",
            "monochrome, lowres, bad anatomy, worst quality, low quality",
        ),
    )
    parser.add_argument(
        "--num-gen-per-class",
        type=int,
        default=configured.get("num_gen_per_class", 3),
    )
    parser.add_argument(
        "--sdxl-batch-size",
        type=int,
        default=configured.get("sdxl_batch_size", 10),
    )
    parser.add_argument(
        "--seed", type=int, default=configured.get("seed", 42)
    )
    parser.add_argument(
        "--seed-policy",
        choices=("sequential", "per_sample"),
        default=configured.get("seed_policy", "per_sample"),
        help=(
            "Use one sequential generator per mode, or the historical matched "
            "policy seed + round*1000000 + class_index."
        ),
    )
    parser.add_argument(
        "--condition-permutation",
        choices=("none", "derangement"),
        default=configured.get("condition_permutation", "none"),
        help=(
            "Optionally apply one shared non-target class permutation to the "
            "predicted high-, low-, and fusion-level conditions before generation."
        ),
    )
    parser.add_argument(
        "--condition-permutation-seed",
        type=int,
        default=configured.get("condition_permutation_seed", 0),
    )
    parser.add_argument(
        "--workers", type=int, default=configured.get("workers", 2)
    )
    parser.add_argument("--max-classes", type=int, default=0)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate the effective default profile without loading a GPU model.",
    )
    parser.set_defaults(
        reconstruction_profile=payload.get("profile", config_path.stem),
        config_schema_version=payload.get("schema_version"),
    )
    args = parser.parse_args()
    supported = {action.dest for action in parser._actions}
    unknown = sorted(set(configured) - supported)
    if unknown:
        raise ValueError(f"Unsupported config arguments: {unknown}")
    args.config = args.config.expanduser().resolve()
    return args


def validate_args(
    args: argparse.Namespace,
) -> tuple[list[str], int, int]:
    if not 0.0 <= args.vae_strength <= 1.0:
        raise ValueError("--vae-strength must lie in [0,1]")
    if args.sdxl_steps < 1:
        raise ValueError("--sdxl-steps must be positive")
    if args.num_gen_per_class < 1:
        raise ValueError("--num-gen-per-class must be positive")
    if args.sdxl_batch_size < 1:
        raise ValueError("--sdxl-batch-size must be positive")
    if args.condition_permutation_seed < 0:
        raise ValueError("--condition-permutation-seed must be non-negative")
    modes = [item.strip() for item in args.modes.split(",") if item.strip()]
    if not modes or len(modes) != len(set(modes)):
        raise ValueError("--modes must contain distinct mode names")
    unsupported = sorted(set(modes) - VALID_MODES)
    if unsupported:
        raise ValueError(f"Unsupported modes: {unsupported}")
    inferred_high_steps = denoising_step_count(
        1.0 - args.vae_strength, args.sdxl_steps
    )
    n_high_steps = (
        inferred_high_steps
        if args.high_level_steps is None
        else args.high_level_steps
    )
    if not 0 <= n_high_steps <= args.sdxl_steps:
        raise ValueError("--high-level-steps must lie in [0, --sdxl-steps]")
    required_files = {
        "pyramid checkpoint": args.pyramid_checkpoint,
        "IP-Adapter": args.ip_adapter_path,
    }
    if args.fusion_scale != 0.0:
        if args.fusion_adapter_dir is None:
            raise ValueError("Non-zero fusion scale requires --fusion-adapter-dir")
        required_files.update({
            "fusion adapter": args.fusion_adapter_dir / "fusion_adapter_best.pt",
            "fusion projection": args.fusion_adapter_dir / "fusion_projection_best.pt",
        })
    if args.brain_checkpoint is not None:
        required_files["BrainViT checkpoint"] = args.brain_checkpoint
    required_directories = {
        "SDXL model": args.sdxl_model_path,
        "EEG data": args.data_root,
        "training images": args.training_images,
        "test images": args.test_images,
        "OpenCLIP features": args.features_path,
    }
    if args.fusion_scale != 0.0:
        required_directories["fusion adapter directory"] = args.fusion_adapter_dir
    missing = [
        f"{label}: {path}"
        for label, path in required_files.items()
        if not path.is_file()
    ]
    missing.extend(
        f"{label}: {path}"
        for label, path in required_directories.items()
        if not path.is_dir()
    )
    if missing:
        raise FileNotFoundError("Missing reconstruction inputs:\n" + "\n".join(missing))
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing stale output directory: {args.output_dir}")
    return modes, inferred_high_steps, n_high_steps


def effective_config(
    args: argparse.Namespace,
    modes: list[str],
    inferred_high_steps: int,
    n_high_steps: int,
) -> dict:
    return {
        "profile": args.reconstruction_profile,
        "schema_version": args.config_schema_version,
        "config": str(args.config),
        "subject": args.subject,
        "device": args.device,
        "pyramid_checkpoint": str(args.pyramid_checkpoint),
        "brain_checkpoint": (
            str(args.brain_checkpoint)
            if args.brain_checkpoint is not None
            else None
        ),
        "fusion_adapter_dir": (
            str(args.fusion_adapter_dir)
            if args.fusion_adapter_dir is not None else None
        ),
        "ip_adapter_path": str(args.ip_adapter_path),
        "sdxl_model_path": str(args.sdxl_model_path),
        "data_root": str(args.data_root),
        "training_images": str(args.training_images),
        "test_images": str(args.test_images),
        "features_path": str(args.features_path),
        "output_dir": str(args.output_dir),
        "modes": modes,
        "vae_strength": args.vae_strength,
        "high_level_strength": 1.0 - args.vae_strength,
        "sdxl_steps": args.sdxl_steps,
        "effective_high_level_steps": n_high_steps,
        "inferred_high_level_steps": inferred_high_steps,
        "ip_scale": args.ip_scale,
        "fusion_scale": args.fusion_scale,
        "fusion_condition_source": args.fusion_condition_source,
        "guidance_scale": args.guidance_scale,
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "num_gen_per_class": args.num_gen_per_class,
        "sdxl_batch_size": args.sdxl_batch_size,
        "seed": args.seed,
        "seed_policy": args.seed_policy,
        "condition_permutation": args.condition_permutation,
        "condition_permutation_seed": args.condition_permutation_seed,
        "workers": args.workers,
        "max_classes": args.max_classes,
    }


@torch.inference_mode()
def predict_conditions(
    model: BrainViTTaskSpecificReconstruction,
    pyramid: EEGConditionedLatentPyramid,
    loader: DataLoader,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
    model.eval()
    pyramid.eval()
    high_values = []
    fused_values = []
    native_values = []
    token_values = []
    subject_number = (
        int(args.subject.rsplit("-", 1)[-1])
        - 1
        + args.subject_id_base
    )
    for batch in loader:
        eeg = batch[0].float().to(args.device, non_blocking=True)
        subject_ids = torch.full(
            (eeg.shape[0],),
            subject_number,
            dtype=torch.long,
            device=args.device,
        )
        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=args.device.startswith("cuda"),
        ):
            high = model.forward_openclip(eeg, subject_ids)
            fused = extract_fusion_condition(
                model,
                eeg,
                subject_ids,
                args.fusion_condition_source,
            )
            posterior_eeg = eeg[:, model.POSTERIOR_START :, :]
            tokens = model._context_tokens(posterior_eeg, subject_ids)[:, 1:, :]
            native = model.vae_adapter(tokens).reshape(-1, 4, 16, 16)
        high_values.append(high.float().cpu())
        fused_values.append(fused.float().cpu())
        native_values.append(native.float().cpu())
        token_values.append(tokens.float().cpu())

    high = torch.cat(high_values)
    fused = torch.cat(fused_values)
    native = torch.cat(native_values).to(args.device)
    tokens = torch.cat(token_values).to(args.device)
    latents = {
        "bilinear": torch.nn.functional.interpolate(
            native,
            size=(64, 64),
            mode="bilinear",
            align_corners=False,
        ).float().cpu(),
        "pyramid": pyramid(
            native,
            tokens if pyramid.use_eeg_condition else None,
        ).z64.float().cpu(),
    }
    if pyramid.use_eeg_condition:
        latents["shuffle_eeg"] = pyramid(
            native, tokens, shuffle_eeg=True
        ).z64.float().cpu()
    return high, fused, latents, native.float().cpu()


def random_derangement(length: int, seed: int) -> torch.Tensor:
    """Return a deterministic permutation with no target/source class matches."""
    if length < 2:
        raise ValueError("A non-target condition control requires at least two classes")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    target_indices = torch.arange(length)
    for _ in range(10_000):
        permutation = torch.randperm(length, generator=generator)
        if not torch.any(permutation == target_indices):
            return permutation
    raise RuntimeError("Could not sample a derangement after 10,000 attempts")


def main() -> None:
    args = parse_args()
    modes, inferred_high_steps, n_high_steps = validate_args(args)
    resolved_config = effective_config(
        args, modes, inferred_high_steps, n_high_steps
    )
    if args.validate_only:
        print(json.dumps(resolved_config, indent=2), flush=True)
        return
    args.output_dir.mkdir(parents=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    pyramid_payload = torch.load(
        args.pyramid_checkpoint, map_location="cpu", weights_only=False
    )
    pyramid_config = pyramid_payload.get("config", {})
    base_checkpoint = (
        args.brain_checkpoint
        if args.brain_checkpoint is not None
        else Path(pyramid_config["base_checkpoint"])
    )
    base_payload = torch.load(base_checkpoint, map_location="cpu", weights_only=False)
    model, base_config = build_model(base_payload)
    args.subject_id_base = subject_id_base_from_config(
        base_config.get("base_config", base_config)
    )
    if not isinstance(model, BrainViTTaskSpecificReconstruction):
        raise TypeError("Pyramid base is not task-specific reconstruction")
    if "vae_adapter" in pyramid_payload:
        model.vae_adapter.load_state_dict(
            pyramid_payload["vae_adapter"], strict=True
        )
    model.requires_grad_(False).eval().to(args.device)

    pyramid = EEGConditionedLatentPyramid(
        hidden_channels=int(
            pyramid_config.get("arguments", {}).get("hidden_channels", 64)
        ),
        attention_heads=int(
            pyramid_config.get("arguments", {}).get("attention_heads", 4)
        ),
        use_eeg_condition=pyramid_config.get("condition_mode", "eeg") == "eeg",
        condition_tokens=int(
            pyramid_config.get("arguments", {}).get("condition_tokens", 17)
        ),
        gate_init=float(
            pyramid_config.get("arguments", {}).get("gate_init", 0.01)
        ),
    )
    pyramid.load_state_dict(pyramid_payload["pyramid"], strict=True)
    pyramid.requires_grad_(False).eval().to(args.device)
    if "shuffle_eeg" in modes and not pyramid.use_eeg_condition:
        raise ValueError("shuffle_eeg requires an EEG-conditioned checkpoint")

    dataset = EEGDataset(
        data_path=str(args.data_root),
        subjects=[args.subject],
        train=False,
        time_window=[0, 1.0],
        img_directory_training=str(args.training_images),
        img_directory_test=str(args.test_images),
        features_path=str(args.features_path),
    )
    loader = DataLoader(
        dataset,
        batch_size=200,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    high, fused, latents, native = predict_conditions(
        model, pyramid, loader, args
    )
    labels = class_names(args.test_images)
    if not (len(labels) == high.shape[0] == fused.shape[0] == native.shape[0]):
        raise RuntimeError(
            "Predicted-condition/test-class count mismatch: "
            f"labels={len(labels)} high={high.shape[0]} fused={fused.shape[0]} "
            f"native={native.shape[0]}"
        )
    for mode in modes:
        if mode not in latents:
            raise RuntimeError(f"No predicted latent for requested mode {mode}")
        if latents[mode].shape[0] != len(labels):
            raise RuntimeError(
                f"{mode} latent/test-class count mismatch: "
                f"{latents[mode].shape[0]} versus {len(labels)}"
            )
    if args.condition_permutation == "derangement":
        source_indices = random_derangement(
            len(labels), args.condition_permutation_seed
        )
        high = high[source_indices]
        fused = fused[source_indices]
        native = native[source_indices]
        latents = {name: value[source_indices] for name, value in latents.items()}
    else:
        source_indices = torch.arange(len(labels))
    permutation_payload = {
        "policy": args.condition_permutation,
        "seed": args.condition_permutation_seed,
        "target_to_source_index": source_indices.tolist(),
        "target_to_source_class": {
            target: labels[int(source_indices[index])]
            for index, target in enumerate(labels)
        },
        "fixed_points": int(
            (source_indices == torch.arange(len(labels))).sum().item()
        ),
        "unique_sources": int(torch.unique(source_indices).numel()),
    }
    if args.condition_permutation == "derangement":
        if permutation_payload["fixed_points"] != 0:
            raise RuntimeError("Non-target condition permutation contains fixed points")
        if permutation_payload["unique_sources"] != len(labels):
            raise RuntimeError("Non-target condition permutation is not one-to-one")
    (args.output_dir / "condition_permutation.json").write_text(
        json.dumps(permutation_payload, indent=2) + "\n", encoding="utf-8"
    )
    torch.save(
        {
            "openclip_global_image_feature": high,
            "fusion_condition": fused,
            "vae_z_res128": native.flatten(1),
            "vae_z_res512": {mode: latents[mode] for mode in modes},
            "condition_source_indices": source_indices,
            "base_checkpoint": str(base_checkpoint.resolve()),
            "pyramid_checkpoint": str(args.pyramid_checkpoint.resolve()),
        },
        args.output_dir / "predicted_conditions.pt",
    )
    del model, pyramid
    torch.cuda.empty_cache()

    pipe, openclip_projection, fusion_projection, _ = build_pipeline(args)
    with torch.inference_mode():
        ip_tokens = openclip_projection(high.to(args.device)).to(torch.float16)
        fusion_tokens = (
            fusion_projection(fused.to(args.device)).to(torch.float16)
            if fusion_projection is not None
            else torch.zeros_like(ip_tokens)
        )
    if args.max_classes:
        labels = labels[: args.max_classes]
    for mode in modes:
        generated_dir = args.output_dir / mode / "generated_imgs"
        generated_dir.mkdir(parents=True)
        sequential_generator = torch.Generator(device=args.device).manual_seed(
            args.seed
        )
        latent = latents[mode]
        print(
            f"MODE={mode} vae_strength={args.vae_strength:.2f} "
            f"high_steps={n_high_steps}/{args.sdxl_steps}",
            flush=True,
        )
        for round_index in range(args.num_gen_per_class):
            for start in range(0, len(labels), args.sdxl_batch_size):
                stop = min(start + args.sdxl_batch_size, len(labels))
                if args.seed_policy == "per_sample":
                    noise_generator = [
                        torch.Generator(device=args.device).manual_seed(
                            args.seed
                            + round_index * 1_000_000
                            + sample_index
                        )
                        for sample_index in range(start, stop)
                    ]
                else:
                    noise_generator = sequential_generator
                images = run_dual_blended_denoising(
                    pipe,
                    ip_tokens[start:stop],
                    fusion_tokens[start:stop],
                    latent[start:stop].to(args.device),
                    n_high_steps,
                    args.sdxl_steps,
                    noise_generator,
                    guidance_scale=args.guidance_scale,
                    prompt_text=args.prompt,
                    negative_prompt_text=args.negative_prompt,
                    vae_scaling_factor=float(pipe.vae.config.scaling_factor),
                )
                for offset, image in enumerate(images):
                    target = generated_dir / labels[start + offset]
                    target.mkdir(parents=True, exist_ok=True)
                    image.save(target / f"{round_index}.png")
        (args.output_dir / mode / "GENERATION_COMPLETED").write_text(
            "\n", encoding="utf-8"
        )

    config = {
        "reconstruction_profile": args.reconstruction_profile,
        "config_schema_version": args.config_schema_version,
        "config_path": str(args.config),
        "subject": args.subject,
        "base_checkpoint": str(base_checkpoint.resolve()),
        "pyramid_checkpoint": str(args.pyramid_checkpoint.resolve()),
        "fusion_adapter_dir": (
            str(args.fusion_adapter_dir.resolve())
            if args.fusion_adapter_dir is not None else None
        ),
        "sdxl_model_path": str(args.sdxl_model_path.resolve()),
        "modes": modes,
        "vae_strength": args.vae_strength,
        "high_level_strength": 1.0 - args.vae_strength,
        "effective_high_level_steps": n_high_steps,
        "inferred_high_level_steps": inferred_high_steps,
        "high_level_step_rule": (
            "floor((1-vae_strength)*sdxl_steps)"
            if args.high_level_steps is None
            else "explicit count; equals the floor rule when the two agree"
        ),
        "ip_scale": args.ip_scale,
        "fusion_scale": args.fusion_scale,
        "fusion_condition_source": args.fusion_condition_source,
        "sdxl_steps": args.sdxl_steps,
        "guidance_scale": args.guidance_scale,
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "rounds": args.num_gen_per_class,
        "seed": args.seed,
        "seed_policy": args.seed_policy,
        "condition_permutation": args.condition_permutation,
        "condition_permutation_seed": args.condition_permutation_seed,
        "condition_permutation_file": str(
            (args.output_dir / "condition_permutation.json").resolve()
        ),
        "condition_permutation_fixed_points": permutation_payload["fixed_points"],
        "condition_permutation_unique_sources": permutation_payload["unique_sources"],
        "per_sample_seed_policy": (
            "seed + round*1000000 + class_index"
            if args.seed_policy == "per_sample"
            else None
        ),
        "base_config": base_config,
        "pyramid_config": pyramid_config,
    }
    (args.output_dir / "generation_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "GENERATION_COMPLETED").write_text(
        "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
