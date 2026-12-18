#!/usr/bin/env python3
"""Blend OpenCLIP global-image and low-resolution VAE-z predictions from one model."""

from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from bha.models.retrieval.group_moe import (
    BrainViTLatentMoE,
    VAE_EXPERT_NAME,
    subject_id_base_from_config,
    within_subject_one_based_ids_from_config,
)
from bha.models.reconstruction.task_adapters import (
    BrainViTTaskSpecificReconstruction,
)
from bha.models.reconstruction.joint_blend import JointBlendReconstruction
from bha.reconstruction.pipelines.sdxl import Generator4Embeds
from bha.data.things_eeg2 import EEGDataset
from bha.reconstruction.reconstruct_blend import (
    denoising_step_count,
    run_blended_denoising,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--training-images", type=Path, required=True)
    parser.add_argument("--test-images", type=Path, required=True)
    parser.add_argument("--features-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subject", default="sub-01")
    parser.add_argument(
        "--disable-subject-token",
        action="store_true",
        help=(
            "Use subject_ids=None. Strict-LOSO checkpoints also enable this "
            "automatically from their saved config."
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--sdxl-steps", type=int, default=4)
    parser.add_argument("--num-gen-per-class", type=int, default=3)
    parser.add_argument("--sdxl-batch-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def build_model(payload: dict) -> tuple[torch.nn.Module, dict]:
    config = payload.get("config")
    if not isinstance(config, dict):
        raise RuntimeError("LatentMoE checkpoint is missing its config")
    if str(config.get("architecture", "")) == "joint_blend_reconstruction":
        from bha.training.reconstruction.joint_blend import build_base

        wrapper_state = payload["model"]
        base_state = {
            key.removeprefix("base."): value
            for key, value in wrapper_state.items()
            if key.startswith("base.")
        }
        base_config = config.get("base_reconstruction_config")
        if not isinstance(base_config, dict):
            raise RuntimeError(
                "Joint blend checkpoint is missing base reconstruction config"
            )
        base, _ = build_base({"config": base_config, "model": base_state})
        variant = str(config.get("variant", ""))
        arguments = config.get("arguments", {})
        model = JointBlendReconstruction(
            base,
            use_coordinator=variant != "normalized_joint",
            coordinator_branch_dim=int(
                arguments.get("coordinator_branch_dim", 256)
            ),
            coordinator_shared_dim=int(
                arguments.get("coordinator_shared_dim", 256)
            ),
            coordinator_dropout=float(
                arguments.get("coordinator_dropout", 0.1)
            ),
        )
        model.load_state_dict(wrapper_state, strict=True)
        return model, config
    if str(config.get("architecture", "")).startswith("frozen BrainViT"):
        from bha.training.reconstruction.semantic import build_retrieval

        wrapper_state = payload["model"]
        retrieval_state = {
            key.removeprefix("retrieval."): value
            for key, value in wrapper_state.items()
            if key.startswith("retrieval.")
        }
        retrieval, _ = build_retrieval(
            {"config": config["base_config"], "model": retrieval_state}
        )
        model = BrainViTTaskSpecificReconstruction(
            retrieval,
            openclip_lora_rank=int(config.get("openclip_lora_rank", 64)),
            openclip_residual_rank=int(
                config.get("openclip_residual_rank", 1024)
            ),
            openclip_residual_depth=int(
                config.get("openclip_residual_depth", 2)
            ),
            openclip_residual_gate_init=float(
                config.get("openclip_residual_gate_init", 0.01)
            ),
            vae_lora_rank=int(config.get("vae_lora_rank", 64)),
            openclip_lora_placement=str(
                config.get("openclip_lora_placement", "post_token")
            ),
            openclip_readout_arch=str(
                config.get("openclip_readout_arch", "flatten_deep")
            ),
            openclip_context_queries=int(
                config.get("openclip_context_queries", 16)
            ),
            openclip_anchor_residual_rank=int(
                config.get("openclip_anchor_residual_rank", 256)
            ),
            openclip_anchor_residual_depth=int(
                config.get("openclip_anchor_residual_depth", 2)
            ),
            openclip_projection_lora_rank=int(
                config.get("openclip_projection_lora_rank", 128)
            ),
            openclip_residual_lora_rank=int(
                config.get("openclip_residual_lora_rank", 64)
            ),
            vae_readout_arch=str(
                config.get("vae_readout_arch", "posterior_grid")
            ),
            vae_calibrator_rank=int(config.get("vae_calibrator_rank", 512)),
            vae_calibrator_depth=int(config.get("vae_calibrator_depth", 2)),
        )
        model.load_state_dict(wrapper_state, strict=True)
        return model, config
    expert_dims = config.get("experts")
    if not isinstance(expert_dims, dict):
        raise RuntimeError("Checkpoint config is missing expert dimensions")
    expert_dims = OrderedDict((str(name), int(dim)) for name, dim in expert_dims.items())
    required = {"openclip", VAE_EXPERT_NAME}
    if not required.issubset(expert_dims):
        raise RuntimeError(f"Checkpoint must contain experts {sorted(required)}")
    if expert_dims[VAE_EXPERT_NAME] != 1024:
        raise RuntimeError(
            "This reconstruction path expects the default 128px VAE target "
            f"(1024-d), got {expert_dims[VAE_EXPERT_NAME]}"
        )
    model = BrainViTLatentMoE(
        expert_dims=expert_dims,
        head_rank=int(config.get("head_rank", 256)),
        head_architecture=str(config.get("head_architecture", "factorized")),
        vae_head_rank=int(config.get("vae_head_rank", 256)),
        vae_head_architecture=str(
            config.get("vae_head_architecture", "factorized")
        ),
        vae_head_depth=int(config.get("vae_head_depth", 3)),
        num_queries=int(config.get("num_queries", 16)),
        transformer_layers=int(config.get("transformer_layers", 1)),
        electrode_position_encoding=str(
            config.get("electrode_position_encoding", "learned_id")
        ),
        brainvit_readout=str(config.get("brainvit_readout", "flatten")),
        temporal_position_encoding=str(
            config.get("temporal_position_encoding", "learned_linear")
        ),
        train_visual_probability=0.5,
        use_visual_adapters=bool(config.get("visual_adapters", False)),
        visual_adapter_rank=int(config.get("visual_adapter_rank", 512)),
        visual_adapter_gamma_init=float(
            config.get("visual_adapter_gamma_init", 0.1)
        ),
        adapt_openclip=bool(config.get("adapt_openclip", False)),
        openclip_reconstruction_head=bool(
            config.get("openclip_reconstruction_head", False)
        ),
        reconstruction_head_rank=int(
            config.get("reconstruction_head_rank", 256)
        ),
        reconstruction_head_architecture=str(
            config.get(
                "reconstruction_head_architecture", "residual_concat"
            )
        ),
        reconstruction_head_depth=int(
            config.get("reconstruction_head_depth", 3)
        ),
        openclip_feature_discriminator=bool(
            config.get("openclip_feature_discriminator", False)
        ),
        discriminator_hidden_dim=int(
            config.get("discriminator_hidden_dim", 512)
        ),
        shared_fusion_expert=bool(config.get("shared_fusion_expert", False)),
        shared_expert_rank=int(config.get("shared_expert_rank", 256)),
        shared_expert_gate_init=float(config.get("shared_expert_gate_init", 0.01)),
        shared_router_init_weight=float(config.get("shared_router_init_weight", 0.5)),
        shared_fusion_arch=str(config.get("shared_fusion_arch", "sum")),
        shared_fusion_hidden_dim=int(config.get("shared_fusion_hidden_dim", 1024)),
        shared_fusion_proj_depth=int(config.get("shared_fusion_proj_depth", 1)),
        shared_fusion_refine_depth=int(config.get("shared_fusion_refine_depth", 1)),
        retrieval_private_adapter=bool(
            config.get("retrieval_private_adapter", False)
        ),
        retrieval_private_rank=int(config.get("retrieval_private_rank", 512)),
        retrieval_private_depth=int(config.get("retrieval_private_depth", 2)),
        retrieval_private_gate_init=float(
            config.get("retrieval_private_gate_init", 0.01)
        ),
        detach_native_for_retrieval=bool(
            config.get("detach_native_for_retrieval", False)
        ),
        always_on_shared_expert=bool(
            config.get("always_on_shared_expert", False)
        ),
        specific_residual_gate_init=float(
            config.get("specific_residual_gate_init", 0.5)
        ),
        additive_gate_init=float(config.get("additive_gate_init", 0.5)),
        grouped_soft_experts=bool(config.get("grouped_soft_experts", False)),
        grouped_num_experts=int(config.get("grouped_num_experts", 4)),
        grouped_expert_rank=int(config.get("grouped_expert_rank", 64)),
        grouped_router_hidden_dim=int(
            config.get("grouped_router_hidden_dim", 256)
        ),
        grouped_router_epsilon=float(
            config.get("grouped_router_epsilon", 0.02)
        ),
        grouped_residual_gate_init=float(
            config.get("grouped_residual_gate_init", 0.0)
        ),
        grouped_residual_dropout=float(
            config.get("grouped_residual_dropout", 0.1)
        ),
        within_subject_one_based_ids=within_subject_one_based_ids_from_config(config),
        router_architecture=str(config.get("router_architecture", "single")),
        multihead_num_heads=int(config.get("multihead_num_heads", 4)),
        multihead_head_dim=int(config.get("multihead_head_dim", 256)),
        multihead_num_experts=int(config.get("multihead_num_experts", 5)),
        multihead_expert_rank=int(config.get("multihead_expert_rank", 64)),
        multihead_output_rank=int(config.get("multihead_output_rank", 128)),
    )
    if model.multihead_residual_enabled:
        model.set_multihead_router_runtime(
            temperature=float(config.get("router_temperature_end", 1.0)),
            expert_dropout=0.0,
            force_uniform=False,
        )
    if model.grouped_soft_experts_enabled:
        model.set_grouped_router_runtime(
            temperature=float(config.get("router_temperature_end", 1.0)),
            force_uniform=False,
        )
    model.load_state_dict(payload["model"], strict=True)
    return model, config


@torch.inference_mode()
def predict_interfaces(
    model: torch.nn.Module,
    loader: DataLoader,
    subject_number: int | None,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    openclip: list[torch.Tensor] = []
    vae_z: list[torch.Tensor] = []
    for batch in loader:
        eeg = batch[0].float().to(device, non_blocking=True)
        subject_ids = (
            None
            if subject_number is None
            else torch.full(
                (eeg.shape[0],), subject_number, dtype=torch.long, device=device
            )
        )
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")
        ):
            if isinstance(
                model,
                (BrainViTTaskSpecificReconstruction, JointBlendReconstruction),
            ):
                openclip_output = model.forward_openclip(eeg, subject_ids)
                vae_output = model.forward_vae(eeg, subject_ids)
            else:
                reconstruction_latents = None
                if model.reconstruction_head_architecture == "native_geometry":
                    brain, reconstruction_latents = (
                        model.forward_brain_with_resampler_latents(eeg, subject_ids)
                    )
                else:
                    brain = model.forward_brain(eeg, subject_ids)
                outputs = model.forward_experts(brain)
                if model.openclip_reconstruction_head is not None:
                    openclip_output = model.forward_openclip_reconstruction(
                        brain,
                        latents=reconstruction_latents,
                        detach_brain=True,
                    )
                else:
                    # Backward compatibility with earlier checkpoints that reused
                    # the OpenCLIP retrieval head for reconstruction.
                    openclip_output = outputs["openclip"]
                vae_output = outputs[VAE_EXPERT_NAME]
        openclip.append(openclip_output.float().cpu())
        vae_z.append(vae_output.float().cpu())
    return torch.cat(openclip), torch.cat(vae_z)


def class_names(root: Path) -> list[str]:
    return [path.name for path in sorted(path for path in root.iterdir() if path.is_dir())]


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.alpha <= 1.0:
        raise ValueError("--alpha must lie in [0,1]")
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
    saved_disable_subject_token = bool(
        checkpoint_config.get("disable_subject_token", False)
        or checkpoint_config.get("evaluation_protocol") == "strict_loso"
        or checkpoint_config.get("base_config", {}).get(
            "disable_subject_token", False
        )
        or checkpoint_config.get("base_config", {}).get(
            "evaluation_protocol"
        )
        == "strict_loso"
    )
    subject_number = (
        None
        if args.disable_subject_token or saved_disable_subject_token
        else (
            int(args.subject.rsplit("-", 1)[-1])
            - 1
            + subject_id_base_from_config(
                checkpoint_config.get("base_config", checkpoint_config)
            )
        )
    )
    openclip_global, vae_embedding = predict_interfaces(
        model, loader, subject_number, args.device
    )
    if openclip_global.shape != (200, 1024) or vae_embedding.shape != (200, 1024):
        raise RuntimeError(
            f"Unexpected interfaces: OpenCLIP={tuple(openclip_global.shape)}, "
            f"VAE={tuple(vae_embedding.shape)}"
        )
    del model
    torch.cuda.empty_cache()

    # Low-resolution VAE target [4,16,16] follows the established low-level
    # path: bilinear upsampling to SDXL's native [4,64,64] latent grid.
    vae_latents = F.interpolate(
        vae_embedding.view(-1, 4, 16, 16),
        size=(64, 64),
        mode="bilinear",
        align_corners=False,
    )
    prediction_path = args.output_dir / "predicted_interfaces.pt"
    torch.save(
        {
            "openclip_global_image_feature": openclip_global,
            "vae_z_res128": vae_embedding,
            "vae_z_upsampled_4x64x64": vae_latents,
            "checkpoint": str(args.checkpoint.resolve()),
        },
        prediction_path,
    )

    generator = Generator4Embeds(
        num_inference_steps=args.sdxl_steps,
        device=args.device,
        seed=args.seed,
    )
    pipe = generator.pipe
    noise_generator = torch.Generator(device=args.device).manual_seed(args.seed)
    n_high_level_steps = denoising_step_count(args.alpha, args.sdxl_steps)
    labels = class_names(args.test_images)
    generated_dir = args.output_dir / "generated_imgs"
    generated_dir.mkdir(parents=True, exist_ok=True)
    for round_index in range(args.num_gen_per_class):
        print(
            f"round={round_index + 1}/{args.num_gen_per_class} alpha={args.alpha:.2f} "
            f"high_level_steps={n_high_level_steps}/{args.sdxl_steps}",
            flush=True,
        )
        for start in range(0, len(labels), args.sdxl_batch_size):
            end = min(start + args.sdxl_batch_size, len(labels))
            images = run_blended_denoising(
                pipe,
                openclip_global[start:end]
                .unsqueeze(1)
                .to(args.device, dtype=torch.float16),
                vae_latents[start:end].to(args.device, dtype=torch.float16),
                n_denoise_steps=n_high_level_steps,
                num_inference_steps=args.sdxl_steps,
                generator=noise_generator,
            )
            for offset, image in enumerate(images):
                target_dir = generated_dir / labels[start + offset]
                target_dir.mkdir(parents=True, exist_ok=True)
                image.save(target_dir / f"{round_index}.png")

    run = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_epoch": payload.get("epoch"),
        "alpha": args.alpha,
        "alpha_semantics": (
            "alpha=0 directly decodes predicted VAE-z; alpha=1 runs the full "
            "OpenCLIP-global-feature-conditioned SDXL denoising schedule"
        ),
        "high_level_steps": n_high_level_steps,
        "sdxl_steps": args.sdxl_steps,
        "num_generation_rounds": args.num_gen_per_class,
        "vae_target": "frozen SDXL VAE posterior mean at 128px, [4,16,16]",
        "vae_generation_interface": "bilinear upsample [4,16,16] -> [4,64,64]",
        "checkpoint_config": checkpoint_config,
    }
    (args.output_dir / "generation_config.json").write_text(
        json.dumps(run, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "GENERATION_COMPLETED").write_text(
        f"alpha={args.alpha} rounds={args.num_gen_per_class}\n", encoding="utf-8"
    )
    print(f"Saved blended reconstructions to {generated_dir}", flush=True)


if __name__ == "__main__":
    main()
