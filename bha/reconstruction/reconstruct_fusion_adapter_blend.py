#!/usr/bin/env python3
"""Unified OpenCLIP + Fusion-Adapter + low-level VAE reconstruction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import StableDiffusionXLPipeline
from diffusers.utils import logging as diffusers_logging
from diffusers.utils.torch_utils import randn_tensor
from torch.utils.data import DataLoader

from bha.models.reconstruction.task_adapters import (
    BrainViTTaskSpecificReconstruction,
)
from bha.data.things_eeg2 import EEGDataset
from bha.training.reconstruction.ip_projection import IPProjectionModel
from bha.models.reconstruction.fusion_adapter import (
    DualIPAttnAdapterModel,
    FUSION_CONDITION_SOURCES,
    build_fusion_projection,
    extract_fusion_condition,
)
from bha.models.reconstruction.joint_blend import JointBlendReconstruction
from bha.reconstruction.reconstruct_blend import denoising_step_count
from bha.reconstruction.reconstruct_latent_moe_blend import build_model, class_names


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--fusion-adapter-dir",
        type=Path,
        default=None,
        help="Required only when --fusion-scale is non-zero.",
    )
    parser.add_argument("--ip-adapter-path", type=Path, required=True)
    parser.add_argument("--sdxl-model-path", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--training-images", type=Path, required=True)
    parser.add_argument("--test-images", type=Path, required=True)
    parser.add_argument("--features-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subject", default="sub-01")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help=(
            "Backward-compatible high-level strength: 0 directly decodes VAE "
            "and 1 starts from pure noise. Prefer --vae-strength."
        ),
    )
    parser.add_argument(
        "--vae-strength",
        type=float,
        default=None,
        help=(
            "Low-level VAE contribution: 0 starts from pure noise and 1 "
            "directly decodes the predicted VAE latent."
        ),
    )
    parser.add_argument("--fusion-scale", type=float, default=1.0)
    parser.add_argument("--ip-scale", type=float, default=1.0)
    parser.add_argument(
        "--fusion-condition-source",
        choices=FUSION_CONDITION_SOURCES,
        default="retrieval_brain",
    )
    parser.add_argument("--sdxl-steps", type=int, default=4)
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=0.0,
        help="Classifier-free guidance scale; SDXL-base is evaluated with 5.0.",
    )
    parser.add_argument("--prompt", default="")
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--num-gen-per-class", type=int, default=3)
    parser.add_argument("--sdxl-batch-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--max-classes", type=int, default=0, help="Smoke-test class limit."
    )
    return parser.parse_args()


@torch.inference_mode()
def predict_conditions(
    model,
    loader,
    subject_number: int,
    device: str,
    fusion_condition_source: str,
):
    model.eval()
    high_values, low_values, fused_values = [], [], []
    for batch in loader:
        eeg = batch[0].float().to(device, non_blocking=True)
        subject_ids = torch.full(
            (eeg.shape[0],), subject_number, dtype=torch.long, device=device
        )
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")
        ):
            if isinstance(
                model,
                (BrainViTTaskSpecificReconstruction, JointBlendReconstruction),
            ):
                high = model.forward_openclip(eeg, subject_ids)
                low = model.forward_vae(eeg, subject_ids)
                fused = extract_fusion_condition(
                    model,
                    eeg,
                    subject_ids,
                    fusion_condition_source,
                )
            else:
                brain = model.forward_brain(eeg, subject_ids)
                outputs = model.forward_experts(brain)
                high = (
                    model.forward_openclip_reconstruction(brain, detach_brain=True)
                    if model.openclip_reconstruction_head is not None
                    else outputs["openclip"]
                )
                low = outputs["vae_z"]
                fused = extract_fusion_condition(
                    model,
                    eeg,
                    subject_ids,
                    fusion_condition_source,
                )
        high_values.append(high.float().cpu())
        low_values.append(low.float().cpu())
        fused_values.append(fused.float().cpu())
    return tuple(map(torch.cat, (high_values, low_values, fused_values)))


def build_pipeline(args):
    # The fusion condition is meaningful only for bound cross-attention
    # processors.  Suppress the repeated, benign self-attention filter warning.
    diffusers_logging.set_verbosity_error()
    pipe = StableDiffusionXLPipeline.from_pretrained(
        str(args.sdxl_model_path),
        torch_dtype=torch.float16,
        variant="fp16",
    ).to(args.device)
    dual = DualIPAttnAdapterModel.from_ip_adapter(
        args.ip_adapter_path,
        pipe.unet,
        scale_ip=args.ip_scale,
        scale_fusion=args.fusion_scale,
        device=args.device,
    )
    if args.fusion_scale != 0.0:
        if args.fusion_adapter_dir is None:
            raise ValueError("Non-zero fusion scale requires a fusion adapter")
        dual.load_fusion(args.fusion_adapter_dir / "fusion_adapter_best.pt")
    dual.requires_grad_(False).eval()
    dual.bind_unet(pipe.unet)
    openclip_projection = build_fusion_projection(
        args.ip_adapter_path, device=args.device
    ).requires_grad_(False).eval()
    fusion_projection = (
        IPProjectionModel.load(
            args.fusion_adapter_dir / "fusion_projection_best.pt",
            device=args.device,
        ).requires_grad_(False).eval()
        if args.fusion_scale != 0.0 else None
    )
    return pipe, openclip_projection, fusion_projection, dual


@torch.no_grad()
def run_dual_blended_denoising(
    pipe,
    ip_tokens,
    fusion_tokens,
    vae_latent,
    n_high_steps: int,
    num_inference_steps: int,
    generator,
    guidance_scale: float = 0.0,
    prompt_text: str = "",
    negative_prompt_text: str = "",
    vae_scaling_factor: float = 0.13025,
    latent_refiner=None,
):
    device = pipe.device
    dtype = torch.float16
    if latent_refiner is not None:
        # Callers may construct conditions in inference_mode. Autograd needs
        # ordinary tensors even for frozen cross-attention conditioning.
        ip_tokens = ip_tokens.detach().clone()
        fusion_tokens = fusion_tokens.detach().clone()
        vae_latent = vae_latent.detach().clone()
    batch = ip_tokens.shape[0]
    pipe.scheduler.set_timesteps(num_inference_steps, device=device)
    all_timesteps = pipe.scheduler.timesteps
    count = len(all_timesteps)
    scaled_vae = (vae_latent * vae_scaling_factor).to(device, dtype=dtype)
    if n_high_steps <= 0:
        latents = scaled_vae
        timesteps = all_timesteps[count:]
    elif n_high_steps >= count:
        latents = randn_tensor(
            scaled_vae.shape,
            device=device,
            dtype=dtype,
            generator=generator,
        ) * pipe.scheduler.init_noise_sigma
        timesteps = all_timesteps
    else:
        start_index = count - n_high_steps
        start_timestep = all_timesteps[start_index]
        noise = randn_tensor(
            scaled_vae.shape,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        latents = pipe.scheduler.add_noise(
            scaled_vae, noise, start_timestep.expand(batch)
        )
        timesteps = all_timesteps[start_index:]
    do_cfg = guidance_scale > 1.0
    prompt, negative_prompt, pooled, negative_pooled = pipe.encode_prompt(
        prompt=[prompt_text] * batch,
        negative_prompt=[negative_prompt_text] * batch,
        device=device,
        num_images_per_prompt=1,
        do_classifier_free_guidance=do_cfg,
    )
    projection_dim = pipe.text_encoder_2.config.projection_dim
    positive_time_ids = pipe._get_add_time_ids(
        (512, 512),
        (0, 0),
        (512, 512),
        dtype=dtype,
        text_encoder_projection_dim=projection_dim,
    ).repeat(batch, 1).to(device)
    if do_cfg:
        if negative_prompt is None or negative_pooled is None:
            raise RuntimeError("SDXL CFG requested but negative text embeddings are missing")
        prompt = torch.cat([negative_prompt, prompt], dim=0)
        pooled = torch.cat([negative_pooled, pooled], dim=0)
        time_ids = torch.cat([positive_time_ids, positive_time_ids], dim=0)
        # The unconditional branch must not receive EEG image conditions.
        # This mirrors Diffusers' precomputed IP-Adapter embedding convention.
        ip_model_tokens = torch.cat([torch.zeros_like(ip_tokens), ip_tokens], dim=0)
        fusion_model_tokens = torch.cat(
            [torch.zeros_like(fusion_tokens), fusion_tokens], dim=0
        )
    else:
        time_ids = positive_time_ids
        ip_model_tokens = ip_tokens
        fusion_model_tokens = fusion_tokens
    timestep_cond = None
    if pipe.unet.config.time_cond_proj_dim is not None:
        timestep_cond = pipe.get_guidance_scale_embedding(
            torch.full((batch,), guidance_scale - 1.0),
            embedding_dim=pipe.unet.config.time_cond_proj_dim,
        ).to(device=device, dtype=dtype)
    extra_step_kwargs = pipe.prepare_extra_step_kwargs(generator, eta=0.0)
    def predict_noise(value, timestep):
        latent_input = torch.cat([value, value], dim=0) if do_cfg else value
        latent_input = pipe.scheduler.scale_model_input(latent_input, timestep)
        latent_input = latent_input.to(dtype=dtype)
        prediction = pipe.unet(
            latent_input,
            timestep,
            encoder_hidden_states=prompt,
            timestep_cond=timestep_cond,
            added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids},
            cross_attention_kwargs={
                "ip_hidden_states": ip_model_tokens,
                "fusion_hidden_states": fusion_model_tokens,
            },
            return_dict=False,
        )[0]
        if do_cfg:
            prediction_uncond, prediction_cond = prediction.chunk(2)
            prediction = prediction_uncond + guidance_scale * (
                prediction_cond - prediction_uncond
            )
        return prediction

    for local_index, timestep in enumerate(timesteps):
        prediction = predict_noise(latents, timestep)
        if latent_refiner is not None:
            refined = latent_refiner(
                latents, timestep, predict_noise, local_index, len(timesteps)
            )
            if refined is not latents:
                latents = refined
                prediction = predict_noise(latents, timestep)
        latents = pipe.scheduler.step(
            prediction,
            timestep,
            latents,
            return_dict=False,
            **extra_step_kwargs,
        )[0]
    needs_upcast = pipe.vae.dtype == torch.float16 and pipe.vae.config.force_upcast
    if needs_upcast:
        pipe.upcast_vae()
        latents = latents.to(next(pipe.vae.post_quant_conv.parameters()).dtype)
    elif latent_refiner is not None:
        latents = latents.to(next(pipe.vae.post_quant_conv.parameters()).dtype)
    image = pipe.vae.decode(
        latents / vae_scaling_factor, return_dict=False
    )[0]
    if needs_upcast:
        pipe.vae.to(dtype=torch.float16)
    return pipe.image_processor.postprocess(image, output_type="pil")


def main() -> None:
    args = parse_args()
    if args.alpha is not None and args.vae_strength is not None:
        raise ValueError("Use either --alpha or --vae-strength, not both")
    if args.alpha is None and args.vae_strength is None:
        raise ValueError("One of --alpha or --vae-strength is required")
    if args.alpha is not None:
        if not 0 <= args.alpha <= 1:
            raise ValueError("--alpha must lie in [0,1]")
        vae_strength = 1.0 - float(args.alpha)
    else:
        if not 0 <= args.vae_strength <= 1:
            raise ValueError("--vae-strength must lie in [0,1]")
        vae_strength = float(args.vae_strength)
    high_level_strength = 1.0 - vae_strength
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model, checkpoint_config = build_model(payload)
    model.to(args.device)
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
        batch_size=512,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    high, low, fused = predict_conditions(
        model,
        loader,
        int(args.subject.rsplit("-", 1)[-1]),
        args.device,
        args.fusion_condition_source,
    )
    if not (high.shape == low.shape == fused.shape == (200, 1024)):
        raise RuntimeError(
            f"Unexpected conditions: high={high.shape}, low={low.shape}, "
            f"fused={fused.shape}"
        )
    del model
    torch.cuda.empty_cache()
    vae_latent = F.interpolate(
        low.view(-1, 4, 16, 16),
        size=(64, 64),
        mode="bilinear",
        align_corners=False,
    )
    torch.save(
        {
            "openclip_global_image_feature": high,
            "vae_z_res128": low,
            "fusion_condition": fused,
            "fusion_condition_source": args.fusion_condition_source,
        },
        args.output_dir / "predicted_conditions.pt",
    )
    pipe, openclip_projection, fusion_projection, _ = build_pipeline(args)
    with torch.inference_mode():
        ip_tokens = openclip_projection(high.to(args.device)).to(torch.float16)
        fusion_tokens = (
            fusion_projection(fused.to(args.device)).to(torch.float16)
            if fusion_projection is not None
            else torch.zeros_like(ip_tokens)
        )
    labels = class_names(args.test_images)
    if args.max_classes:
        labels = labels[: args.max_classes]
    generated_dir = args.output_dir / "generated_imgs"
    generated_dir.mkdir(parents=True, exist_ok=True)
    n_high_steps = denoising_step_count(high_level_strength, args.sdxl_steps)
    noise_generator = torch.Generator(device=args.device).manual_seed(args.seed)
    for round_index in range(args.num_gen_per_class):
        print(
            f"round={round_index + 1}/{args.num_gen_per_class} "
            f"ip_scale={args.ip_scale:.2f} "
            f"fusion_scale={args.fusion_scale:.2f} "
            f"vae_strength={vae_strength:.2f} "
            f"high_steps={n_high_steps}/{args.sdxl_steps}",
            flush=True,
        )
        for start in range(0, len(labels), args.sdxl_batch_size):
            stop = min(start + args.sdxl_batch_size, len(labels))
            images = run_dual_blended_denoising(
                pipe,
                ip_tokens[start:stop],
                fusion_tokens[start:stop],
                vae_latent[start:stop].to(args.device),
                n_high_steps,
                args.sdxl_steps,
                noise_generator,
                guidance_scale=args.guidance_scale,
                prompt_text=args.prompt,
                negative_prompt_text=args.negative_prompt,
            )
            for offset, image in enumerate(images):
                target = generated_dir / labels[start + offset]
                target.mkdir(parents=True, exist_ok=True)
                image.save(target / f"{round_index}.png")
    config = {
        "brain_checkpoint": str(args.checkpoint.resolve()),
        "fusion_adapter_dir": (
            str(args.fusion_adapter_dir.resolve())
            if args.fusion_adapter_dir is not None
            else None
        ),
        "alpha_backward_compatible": args.alpha,
        "vae_strength": vae_strength,
        "high_level_strength": high_level_strength,
        "effective_high_level_steps": n_high_steps,
        "fusion_condition_source": args.fusion_condition_source,
        "fusion_scale": args.fusion_scale,
        "ip_scale": args.ip_scale,
        "sdxl_steps": args.sdxl_steps,
        "guidance_scale": args.guidance_scale,
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "rounds": args.num_gen_per_class,
        "checkpoint_config": checkpoint_config,
    }
    (args.output_dir / "generation_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "GENERATION_COMPLETED").write_text(
        "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
