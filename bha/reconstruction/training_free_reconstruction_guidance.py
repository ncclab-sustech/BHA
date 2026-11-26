#!/usr/bin/env python3
"""Paired, training-free OpenCLIP/VAE guidance on the canonical EEG sampler.

No ground-truth RGB/features enter generation. Hyperparameters are fixed before
test evaluation; this is a first ablation, not a test-selected optimum.
"""
from __future__ import annotations
from bha.paths import PROJECT_ROOT as _BHA_ROOT, MODELS_ROOT as _BHA_MODELS

import argparse
import gc
import importlib.util
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = _BHA_ROOT
ARMS = ("baseline", "clip", "vae", "both")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def resolve_profile(config, subject, device):
    from bha.paths import resolve_config
    payload = resolve_config(json.loads(Path(config).read_text()))
    values = dict(payload["arguments"])
    values.update(payload.get("subject_checkpoints", {}).get(subject, {}))
    for key in ("brain_checkpoint", "pyramid_checkpoint"):
        if values.get(key) is None:
            raise ValueError(f"{config} defines no {key} for {subject}")
    for key in ("brain_checkpoint", "pyramid_checkpoint", "fusion_adapter_dir",
                "ip_adapter_path", "sdxl_model_path", "data_root",
                "training_images", "test_images", "features_path"):
        if values.get(key) is not None:
            p = Path(values[key])
            values[key] = p if p.is_absolute() else ROOT / p
    values.update(subject=subject, device=device)
    assert values["fusion_scale"] == 0 and values["guidance_scale"] == 0
    return SimpleNamespace(**values)


def extract_conditions(args, profile):
    from torch.utils.data import DataLoader
    from bha.models.retrieval.group_moe import subject_id_base_from_config
    from bha.models.reconstruction.task_adapters import BrainViTTaskSpecificReconstruction
    from bha.models.reconstruction.latent_pyramid import EEGConditionedLatentPyramid
    from bha.data.things_eeg2 import EEGDataset
    from bha.reconstruction.reconstruct_latent_moe_blend import build_model, class_names
    from bha.reconstruction.sdxl import predict_conditions

    dest = args.run_dir / args.subject / "conditions.pt"
    if dest.exists():
        raise FileExistsError(f"Refusing to replace extracted conditions: {dest}")
    torch.manual_seed(profile.seed)
    payload = torch.load(profile.brain_checkpoint, map_location="cpu", weights_only=False)
    model, config = build_model(payload)
    assert isinstance(model, BrainViTTaskSpecificReconstruction)
    profile.subject_id_base = subject_id_base_from_config(config.get("base_config", config))
    low = torch.load(profile.pyramid_checkpoint, map_location="cpu", weights_only=False)
    if "vae_adapter" in low:
        model.vae_adapter.load_state_dict(low["vae_adapter"], strict=True)
    pc = low["config"]
    pa = pc.get("arguments", {})
    pyramid = EEGConditionedLatentPyramid(
        hidden_channels=int(pa.get("hidden_channels", 64)),
        attention_heads=int(pa.get("attention_heads", 4)),
        use_eeg_condition=pc.get("condition_mode", "eeg") == "eeg",
        condition_tokens=int(pa.get("condition_tokens", 17)),
        gate_init=float(pa.get("gate_init", .01)))
    pyramid.load_state_dict(low["pyramid"], strict=True)
    model.requires_grad_(False).eval().to(args.device)
    pyramid.requires_grad_(False).eval().to(args.device)
    dataset = EEGDataset(
        data_path=str(profile.data_root), subjects=[args.subject], train=False,
        time_window=[0, 1.0], img_directory_training=str(profile.training_images),
        img_directory_test=str(profile.test_images), features_path=str(profile.features_path))
    loader = DataLoader(dataset, batch_size=200, shuffle=False, num_workers=2)
    high, _, latents, _ = predict_conditions(model, pyramid, loader, profile)
    labels = class_names(profile.test_images)
    assert high.shape == (200, 1024) and latents["pyramid"].shape == (200, 4, 64, 64)
    assert len(labels) == 200
    assert torch.isfinite(high).all() and torch.isfinite(latents["pyramid"]).all()
    metadata = dict(subject=args.subject, labels=labels,
                    brain_checkpoint=str(profile.brain_checkpoint.resolve()),
                    pyramid_checkpoint=str(profile.pyramid_checkpoint.resolve()),
                    target_source="EEG prediction only; no test RGB/visual targets",
                    profile=json.loads(Path(args.config).read_text()))
    # Read checkpoint identity only; do not pass test image features to guidance.
    target_cache = torch.load(profile.features_path / "ViT-H-14_features_test.pt",
                              map_location="cpu", weights_only=False)
    metadata["openclip_metadata"] = target_cache["metadata"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(high=high, low=latents["pyramid"], **metadata), dest)
    write_json(dest.with_suffix(".json"), metadata)
    print(f"CONDITIONS_COMPLETED {dest}", flush=True)


class LatentRefiner:
    def __init__(self, pipe, clip_model, high, low, arm, step_fraction=.02):
        self.pipe, self.clip_model = pipe, clip_model
        self.high, self.low = high.detach().clone(), low.detach().clone()
        self.arm, self.step_fraction = arm, step_fraction
        self.records = []
        self.mean = torch.tensor((.48145466, .4578275, .40821073), device=high.device)[None, :, None, None]
        self.std = torch.tensor((.26862954, .26130258, .27577711), device=high.device)[None, :, None, None]

    def losses(self, clean):
        result = {}
        if self.arm in ("clip", "both"):
            image = self.pipe.vae.decode(
                clean / self.pipe.vae.config.scaling_factor, return_dict=False)[0]
            image = (image / 2 + .5).clamp(0, 1)
            # Outputs are square, so Resize(short side 224)+CenterCrop(224)
            # equals this differentiable bicubic resize (PIL rounding differs).
            image = F.interpolate(image, size=(224, 224), mode="bicubic",
                                  align_corners=False, antialias=True).clamp(0, 1)
            embedding = self.clip_model.encode_image((image - self.mean) / self.std,
                                                       normalize=False).float()
            result["clip"] = 1 - F.cosine_similarity(embedding, self.high, dim=-1).mean()
        if self.arm in ("vae", "both"):
            result["vae"] = F.mse_loss(clean / self.pipe.vae.config.scaling_factor, self.low)
        return result

    def __call__(self, latents, timestep, predict_noise, local_index, step_count):
        # Preserve the first high-noise update, then refine once per last step.
        if local_index < step_count - 2 or self.step_fraction == 0:
            return latents
        sigma = self.pipe.scheduler.sigmas[self.pipe.scheduler.step_index].float()
        if self.arm in ("clip", "both"):
            self.pipe.vae.to(dtype=torch.float32)
        with torch.enable_grad():
            z = latents.detach().float().clone().requires_grad_(True)
            epsilon = predict_noise(z, timestep).float()
            clean = z - sigma * epsilon
            losses = self.losses(clean)
            directions, norms = [], {}
            for index, (name, loss) in enumerate(losses.items()):
                grad = torch.autograd.grad(loss, z, retain_graph=index + 1 < len(losses))[0]
                rms = grad.square().flatten(1).mean(1).sqrt().reshape(-1, 1, 1, 1)
                if not torch.isfinite(grad).all() or (rms <= 0).any():
                    raise FloatingPointError(f"Invalid {name} gradient at {timestep}: {rms}")
                directions.append(grad / rms.clamp_min(1e-12))
                norms[name] = float(rms.mean())
            # Equal per-loss gradient budgets avoid raw-unit loss-scale dominance.
            # Averaging bounds the joint RMS by the same budget as each single arm.
            direction = torch.stack(directions).mean(0)
            delta = -self.step_fraction * sigma * direction
            updated = (z + delta).detach().to(latents.dtype)
            record = dict(timestep=float(timestep), sigma=float(sigma),
                          losses={k: float(v.detach()) for k, v in losses.items()},
                          gradient_rms=norms, update_rms=float(delta.square().mean().sqrt()),
                          latent_rms=float(z.detach().square().mean().sqrt()))
            if len(directions) == 2:
                record["gradient_cosine"] = float(F.cosine_similarity(
                    directions[0].flatten(1), directions[1].flatten(1)).mean())
            self.records.append(record)
        # Restore the canonical final-decode precision path for all four arms.
        if self.arm in ("clip", "both"):
            self.pipe.vae.to(dtype=torch.float16)
        assert torch.isfinite(updated).all()
        return updated


def load_generator(profile, clip_needed, metadata):
    from bha.reconstruction.reconstruct_fusion_adapter_blend import build_pipeline
    pipe, projection, _, adapter = build_pipeline(profile)
    pipe.unet.eval().requires_grad_(False)
    pipe.vae.eval().requires_grad_(False)
    pipe.text_encoder.eval().requires_grad_(False)
    pipe.text_encoder_2.eval().requires_grad_(False)
    assert type(pipe.scheduler).__name__ == "EulerAncestralDiscreteScheduler"
    assert pipe.scheduler.config.prediction_type == "epsilon"
    clip_model = preprocess = None
    if clip_needed:
        import open_clip
        checkpoint = Path(metadata["checkpoint"])
        if not checkpoint.is_file():
            # The feature cache may have been extracted on another machine;
            # fall back to the OpenCLIP ViT-H/14 weights under the model root.
            checkpoint = Path(os.environ.get(
                "BHA_OPENCLIP_CHECKPOINT",
                str(_BHA_MODELS / "vision/openclip_vith14_laion2b/open_clip_pytorch_model.bin")))
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        print(f"GUIDANCE_OPENCLIP_CHECKPOINT={checkpoint}", flush=True)
        clip_model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-H-14", pretrained=str(checkpoint), precision="fp32", device=profile.device)
        clip_model.eval().requires_grad_(False)
    return pipe, projection, adapter, clip_model, preprocess


def generator_list(profile, indices, round_index):
    return [torch.Generator(device=profile.device).manual_seed(
        profile.seed + round_index * 1_000_000 + i) for i in indices]


def sample(pipe, ip, low, profile, indices, round_index, refiner=None, fn=None):
    if fn is None:
        from bha.reconstruction.reconstruct_fusion_adapter_blend import run_dual_blended_denoising
        fn = run_dual_blended_denoising
    kwargs = dict(guidance_scale=profile.guidance_scale, prompt_text=profile.prompt,
                  negative_prompt_text=profile.negative_prompt,
                  vae_scaling_factor=float(pipe.vae.config.scaling_factor))
    if refiner is not None:
        kwargs["latent_refiner"] = refiner
    return fn(pipe, ip, torch.zeros_like(ip), low, profile.high_level_steps,
              profile.sdxl_steps, generator_list(profile, indices, round_index), **kwargs)


def smoke(args, profile, conditions):
    pipe, projection, adapter, clip_model, preprocess = load_generator(
        profile, True, conditions["openclip_metadata"])
    high, low = (conditions[k][:1].to(args.device) for k in ("high", "low"))
    with torch.inference_mode():
        ip = projection(high).half()
    spec = importlib.util.spec_from_file_location("original_sampler", args.original_sampler)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    out = args.run_dir / args.subject / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    old = sample(pipe, ip, low, profile, [0], 0, fn=original.run_dual_blended_denoising)[0]
    new = sample(pipe, ip, low, profile, [0], 0)[0]
    zero = sample(pipe, ip, low, profile, [0], 0,
                  LatentRefiner(pipe, clip_model, high, low, "both", 0))[0]
    assert np.array_equal(np.asarray(old), np.asarray(new)), "Default sampler changed"
    assert np.array_equal(np.asarray(old), np.asarray(zero)), "Zero guidance is not identical"
    old.save(out / "baseline.png")
    checks = {"original_vs_new_png_exact": True, "zero_guidance_png_exact": True}
    # Same image, tensor preprocessing versus authoritative PIL preprocessing.
    tensor = torch.from_numpy(np.asarray(old).copy()).permute(2, 0, 1)[None].float().to(args.device) / 255
    helper = LatentRefiner(pipe, clip_model, high, low, "clip")
    with torch.no_grad():
        a = clip_model.encode_image(preprocess(old)[None].to(args.device)).float()
        b = clip_model.encode_image((F.interpolate(tensor, (224, 224), mode="bicubic",
            align_corners=False, antialias=True).clamp(0, 1) - helper.mean) / helper.std).float()
    checks["pil_tensor_preprocess_feature_cosine"] = float(F.cosine_similarity(a, b).mean())
    assert checks["pil_tensor_preprocess_feature_cosine"] > .99
    for arm in ("clip", "vae", "both"):
        refiner = LatentRefiner(pipe, clip_model, high, low, arm, args.step_fraction)
        started = time.time()
        image = sample(pipe, ip, low, profile, [0], 0, refiner)[0]
        image.save(out / f"{arm}.png")
        assert len(refiner.records) == 2
        checks[arm] = dict(seconds=time.time() - started, records=refiner.records,
                          differs_from_baseline=not np.array_equal(np.asarray(image), np.asarray(old)))
        assert checks[arm]["differs_from_baseline"]
    for module in (pipe.unet, pipe.vae, clip_model, projection, adapter):
        assert all(not p.requires_grad and p.grad is None for p in module.parameters())
    checks["all_model_parameters_frozen_no_parameter_grads"] = True
    write_json(out / "checks.json", checks)
    print(json.dumps(checks, indent=2), flush=True)


def generate(args, profile, conditions):
    arm_dir = args.run_dir / args.subject / args.arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    guided = args.arm != "baseline"
    pipe, projection, adapter, clip_model, _ = load_generator(
        profile, args.arm in ("clip", "both"), conditions["openclip_metadata"])
    high, low = (conditions[k].to(args.device) for k in ("high", "low"))
    with torch.no_grad():
        ip = projection(high).half()
    labels = conditions["labels"]
    count = args.max_classes or len(labels)
    labels = labels[:count]
    config = dict(arm=args.arm, subject=args.subject, classes=count,
                  rounds=profile.num_gen_per_class, seed=profile.seed,
                  step_fraction=args.step_fraction, active_guidance_steps="last two",
                  updates_per_step=1, gradient_combination="mean of per-loss RMS-normalized gradients",
                  update_rms_upper_bound="step_fraction * current Euler sigma; joint gradients can cancel",
                  losses={"clip": "1-cosine(raw OpenCLIP-H global, EEG high)",
                          "vae": "MSE(predicted clean raw latent, EEG Phase-B q64)"},
                  selected_using_test_results=False, frozen_weights=True,
                  batch_size=args.batch_size, source_conditions=str(args.run_dir / args.subject / "conditions.pt"),
                  generation_defaults={k: str(v) if isinstance(v, Path) else v
                                       for k, v in vars(profile).items()})
    config_path = arm_dir / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise RuntimeError("Cannot resume an arm with changed configuration")
    write_json(config_path, config)
    completed = 0
    started = time.time()
    with (arm_dir / "guidance.jsonl").open("a", buffering=1) as history:
        for round_index in range(profile.num_gen_per_class):
            for start in range(0, count, args.batch_size):
                indices = list(range(start, min(start + args.batch_size, count)))
                paths = [arm_dir / "generated_imgs" / labels[i] / f"{round_index}.png" for i in indices]
                if all(path.exists() for path in paths):
                    completed += len(indices)
                    continue
                refiner = (LatentRefiner(pipe, clip_model, high[indices], low[indices],
                                         args.arm, args.step_fraction) if guided else None)
                images = sample(pipe, ip[indices], low[indices], profile, indices, round_index, refiner)
                for path, image in zip(paths, images):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temp = path.with_suffix(".tmp.png")
                    image.save(temp)
                    temp.replace(path)
                if refiner is not None:
                    history.write(json.dumps(dict(indices=indices, round=round_index,
                                                   steps=refiner.records)) + "\n")
                completed += len(indices)
                status = dict(arm=args.arm, generated=completed,
                              total=count * profile.num_gen_per_class, elapsed_seconds=time.time() - started)
                write_json(arm_dir / "progress.json", status)
                if completed % 10 == 0 or completed <= args.batch_size:
                    print(json.dumps(status), flush=True)
    for module in (pipe.unet, pipe.vae, projection, adapter):
        assert all(not p.requires_grad and p.grad is None for p in module.parameters())
    if clip_model is not None:
        assert all(not p.requires_grad and p.grad is None for p in clip_model.parameters())
    assert len(list((arm_dir / "generated_imgs").glob("*/*.png"))) == count * profile.num_gen_per_class
    (arm_dir / "GENERATION_COMPLETED").write_text("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("extract", "smoke", "generate"))
    parser.add_argument("--config", type=Path, default=_BHA_ROOT / 'configs/reconstruction/default.json')
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--subject", default="sub-01")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--arm", choices=ARMS, default="baseline")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-classes", type=int, default=0)
    parser.add_argument("--step-fraction", type=float, default=.02)
    parser.add_argument("--original-sampler", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    profile = resolve_profile(args.config, args.subject, args.device)
    if args.action == "extract":
        extract_conditions(args, profile)
        return
    conditions = torch.load(args.run_dir / args.subject / "conditions.pt", map_location="cpu", weights_only=False)
    assert conditions["brain_checkpoint"] == str(profile.brain_checkpoint.resolve())
    assert conditions["pyramid_checkpoint"] == str(profile.pyramid_checkpoint.resolve())
    if args.action == "smoke":
        smoke(args, profile, conditions)
    else:
        generate(args, profile, conditions)


if __name__ == "__main__":
    main()
