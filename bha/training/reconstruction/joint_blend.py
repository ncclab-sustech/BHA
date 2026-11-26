#!/usr/bin/env python3
"""Train the sub-01 joint high/low reconstruction ablation matrix.

Every variant starts from the same completed L2-K32 high/low reconstruction
checkpoint.  Retrieval is frozen and audited for exact tensor/output identity.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader

from bha.models.reconstruction.task_adapters import (
    BrainViTTaskSpecificReconstruction,
)
from bha.models.reconstruction.joint_blend import JointBlendReconstruction
from bha.training.pretrain import IPTokenProjection
from bha.training.retrieval.trainer import (
    EXPERT_FILES,
    build_anchor_visual_targets,
    evaluate_test,
    load_tensor,
    multipositive_symmetric_nce,
)
from bha.training.reconstruction.semantic import (
    build_retrieval,
    evaluate_interfaces,
    make_dataset,
    make_loaders,
    retrieval_output_snapshot,
    subject_ids_for_batch,
)


VARIANTS = (
    "normalized_joint",
    "coordinator",
    "coordinator_blend",
    "coordinator_shuffled",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--subject", default="sub-01")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--training-images", type=Path, required=True)
    parser.add_argument("--test-images", type=Path, required=True)
    parser.add_argument("--openclip-train", type=Path, required=True)
    parser.add_argument("--openclip-test", type=Path, required=True)
    parser.add_argument("--vae-train", type=Path, required=True)
    parser.add_argument("--vae-test", type=Path, required=True)
    parser.add_argument("--ip-adapter-path", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--high-weight", type=float, default=1.0)
    parser.add_argument("--low-weight", type=float, default=1.0)
    parser.add_argument("--blend-weight", type=float, default=0.05)
    parser.add_argument(
        "--blend-timestep",
        type=int,
        default=-1,
        help=(
            "Diffusion timestep for alpha=0.5 compatibility. Negative selects "
            "the exact start timestep of the final 3/5 SDXL-Turbo steps."
        ),
    )
    parser.add_argument(
        "--blend-micro-batch",
        type=int,
        default=2,
        help="Samples per batch carrying the expensive frozen-UNet loss.",
    )
    parser.add_argument("--coordinator-branch-dim", type=int, default=256)
    parser.add_argument("--coordinator-shared-dim", type=int, default=256)
    parser.add_argument("--coordinator-dropout", type=float, default=0.1)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_base(payload: dict) -> tuple[BrainViTTaskSpecificReconstruction, dict]:
    config = payload.get("config", {})
    if not str(config.get("architecture", "")).startswith("frozen BrainViT"):
        raise ValueError("Joint training requires a task-specific reconstruction checkpoint")
    wrapper_state = payload["model"]
    retrieval_state = {
        key.removeprefix("retrieval."): value
        for key, value in wrapper_state.items()
        if key.startswith("retrieval.")
    }
    retrieval, _ = build_retrieval(
        {"config": config["base_config"], "model": retrieval_state}
    )
    base = BrainViTTaskSpecificReconstruction(
        retrieval,
        openclip_lora_rank=int(config.get("openclip_lora_rank", 64)),
        openclip_residual_rank=int(config.get("openclip_residual_rank", 1024)),
        openclip_residual_depth=int(config.get("openclip_residual_depth", 2)),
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
        openclip_projection_lora_rank=int(
            config.get("openclip_projection_lora_rank", 128)
        ),
        openclip_residual_lora_rank=int(
            config.get("openclip_residual_lora_rank", 64)
        ),
        vae_readout_arch=str(config.get("vae_readout_arch", "posterior_grid")),
        vae_calibrator_rank=int(config.get("vae_calibrator_rank", 512)),
        vae_calibrator_depth=int(config.get("vae_calibrator_depth", 2)),
    )
    base.load_state_dict(wrapper_state, strict=True)
    return base, config


def configure_variant(
    model: JointBlendReconstruction, variant: str
) -> list[nn.Parameter]:
    model.requires_grad_(False)
    if variant == "normalized_joint":
        if hasattr(model.base.openclip_adapter, "configure_trainable"):
            model.base.openclip_adapter.configure_trainable()
        else:
            model.base.openclip_adapter.requires_grad_(True)
        if model.base.openclip_transformer_lora is not None:
            model.base.openclip_transformer_lora.requires_grad_(True)
        model.base.vae_adapter.requires_grad_(True)
    else:
        if model.coordinator is None:
            raise RuntimeError("Coordinator variant was constructed without a coordinator")
        model.coordinator.requires_grad_(True)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise RuntimeError(f"No trainable parameters for variant={variant}")
    return parameters


def interface_losses(
    high: Tensor,
    low: Tensor,
    openclip_target: Tensor,
    vae_target: Tensor,
    image_ids: Tensor,
    ip_projection: IPTokenProjection,
) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    high_float = high.float()
    low_float = low.float()
    openclip_float = openclip_target.float()
    vae_float = vae_target.float()
    high_mse = F.mse_loss(high_float, openclip_float)
    logits = (
        F.normalize(high_float, dim=-1)
        @ F.normalize(openclip_float, dim=-1).T
    ) / 0.07
    high_biclip = multipositive_symmetric_nce(logits, image_ids)
    predicted_tokens = ip_projection(high_float)
    with torch.no_grad():
        target_tokens = ip_projection(openclip_float)
    high_ip_mse = F.mse_loss(predicted_tokens, target_tokens)
    high_ip_cosine = 1.0 - F.cosine_similarity(
        predicted_tokens.flatten(1), target_tokens.flatten(1), dim=-1
    ).mean()
    high_loss = (
        0.9 * high_mse
        + 0.1 * high_biclip
        + 0.1 * high_ip_mse
        + 0.01 * high_ip_cosine
    )
    low_mse = F.mse_loss(low_float, vae_float)
    low_cosine = 1.0 - F.cosine_similarity(
        low_float, vae_float, dim=-1
    ).mean()
    low_loss = low_mse + 0.1 * low_cosine
    values = {
        "high_loss": high_loss,
        "high_mse": high_mse,
        "high_biclip": high_biclip,
        "high_ip_mse": high_ip_mse,
        "high_ip_cosine_loss": high_ip_cosine,
        "high_paired_cosine": F.cosine_similarity(
            high_float, openclip_float, dim=-1
        ).mean(),
        "low_loss": low_loss,
        "low_mse": low_mse,
        "low_cosine_loss": low_cosine,
        "low_paired_cosine": F.cosine_similarity(
            low_float, vae_float, dim=-1
        ).mean(),
    }
    return high_loss, low_loss, values


class FrozenBlendTeacher:
    """Frozen SDXL-Turbo/IP-Adapter teacher for alpha=0.5 compatibility."""

    def __init__(
        self,
        device: str,
        ip_adapter_path: Path,
        timestep: int,
    ) -> None:
        from bha.reconstruction.pipelines.sdxl import Generator4Embeds

        generator = Generator4Embeds(
            num_inference_steps=5, device=device, seed=42
        )
        self.pipe = generator.pipe
        self.unet = self.pipe.unet
        self.scheduler = self.pipe.scheduler
        self.vae_scaling_factor = 0.13025
        self.scheduler.set_timesteps(5, device=device)
        self.timestep = (
            int(self.scheduler.timesteps[2].item())
            if int(timestep) < 0
            else int(timestep)
        )
        self.ip_projection = IPTokenProjection.from_safetensors(
            str(ip_adapter_path), device=device
        )
        # The train-time teacher needs only UNet, scheduler and the already
        # loaded IP image projection.  Release VAE/text encoders to save memory.
        self.prompt_embeds, self.pooled_prompt_embeds, self.time_ids = (
            self._empty_prompt_condition()
        )
        self.pipe.vae.to("cpu")
        if self.pipe.text_encoder is not None:
            self.pipe.text_encoder.to("cpu")
        if self.pipe.text_encoder_2 is not None:
            self.pipe.text_encoder_2.to("cpu")
        self.unet.requires_grad_(False).eval()

    def _empty_prompt_condition(self) -> tuple[Tensor, Tensor, Tensor]:
        with torch.no_grad():
            (
                prompt_embeds,
                _negative_prompt_embeds,
                pooled_prompt_embeds,
                _negative_pooled_prompt_embeds,
            ) = self.pipe.encode_prompt(
                prompt=[""],
                device=self.pipe.device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=False,
            )
            projection_dim = self.pipe.text_encoder_2.config.projection_dim
            time_ids = self.pipe._get_add_time_ids(
                (512, 512),
                (0, 0),
                (512, 512),
                dtype=torch.float16,
                text_encoder_projection_dim=projection_dim,
            )
        return prompt_embeds, pooled_prompt_embeds, time_ids

    def _unet_noise(self, latent: Tensor, image_feature: Tensor) -> Tensor:
        batch = latent.shape[0]
        timestep = torch.full(
            (batch,), self.timestep, device=latent.device, dtype=torch.long
        )
        prompt = self.prompt_embeds.expand(batch, -1, -1)
        pooled = self.pooled_prompt_embeds.expand(batch, -1)
        time_ids = self.time_ids.expand(batch, -1).to(latent.device)
        timestep_cond = None
        if self.unet.config.time_cond_proj_dim is not None:
            guidance = torch.full((batch,), -1.0, device=latent.device)
            timestep_cond = self.pipe.get_guidance_scale_embedding(
                guidance,
                embedding_dim=self.unet.config.time_cond_proj_dim,
            ).to(device=latent.device, dtype=torch.float16)
        return self.unet(
            latent.to(torch.float16),
            timestep,
            encoder_hidden_states=prompt,
            timestep_cond=timestep_cond,
            added_cond_kwargs={
                "text_embeds": pooled,
                "time_ids": time_ids,
                "image_embeds": [image_feature.unsqueeze(1).to(torch.float16)],
            },
            return_dict=False,
        )[0]

    def loss(
        self,
        high: Tensor,
        low: Tensor,
        high_target: Tensor,
        low_target: Tensor,
        noise: Tensor,
    ) -> Tensor:
        predicted_latent = F.interpolate(
            low.float().view(-1, 4, 16, 16),
            size=(64, 64),
            mode="bilinear",
            align_corners=False,
        ) * self.vae_scaling_factor
        target_latent = F.interpolate(
            low_target.float().view(-1, 4, 16, 16),
            size=(64, 64),
            mode="bilinear",
            align_corners=False,
        ) * self.vae_scaling_factor
        timestep = torch.full(
            (predicted_latent.shape[0],),
            self.timestep,
            device=predicted_latent.device,
            dtype=torch.long,
        )
        predicted_noisy = self.scheduler.add_noise(
            predicted_latent, noise, timestep
        )
        with torch.no_grad():
            target_noisy = self.scheduler.add_noise(
                target_latent, noise, timestep
            )
            teacher = self._unet_noise(target_noisy, high_target.float())
        student = self._unet_noise(predicted_noisy, high.float())
        return F.mse_loss(student.float(), teacher.float())


def run_epoch(
    model: JointBlendReconstruction,
    loader: DataLoader,
    openclip_targets: Tensor,
    vae_targets: Tensor,
    args: argparse.Namespace,
    optimizer: AdamW | None,
    ip_projection: IPTokenProjection,
    teacher: FrozenBlendTeacher | None,
    high_scale: float,
    low_scale: float,
    max_batches: int,
    noise_seed: int,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    if args.variant == "normalized_joint":
        model.base.openclip_adapter.train(training)
        if model.base.openclip_transformer_lora is not None:
            model.base.openclip_transformer_lora.train(training)
        model.base.vae_adapter.train(training)
    elif model.coordinator is not None:
        model.coordinator.train(training)
    totals: dict[str, float] = {}
    sample_count = 0
    noise_generator = torch.Generator(device=args.device)
    noise_generator.manual_seed(int(noise_seed))
    grad_context = torch.enable_grad if training else torch.no_grad
    with grad_context():
        for step, (eeg, image_ids, _) in enumerate(loader):
            if max_batches and step >= max_batches:
                break
            eeg = eeg.float().to(args.device, non_blocking=True)
            image_ids = image_ids.long().to(args.device, non_blocking=True)
            openclip_target = openclip_targets.index_select(
                0, image_ids.cpu()
            ).to(args.device, non_blocking=True)
            vae_target = vae_targets.index_select(0, image_ids.cpu()).to(
                args.device, non_blocking=True
            )
            subject_ids = subject_ids_for_batch(
                args, eeg.shape[0], args.device, training=training
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=args.device.startswith("cuda"),
            ):
                high, low = model.forward_interfaces(
                    eeg,
                    subject_ids,
                    shuffle_pairing=(
                        args.variant == "coordinator_shuffled" and training
                    ),
                    frozen_base=args.variant != "normalized_joint",
                )
                high_loss, low_loss, values = interface_losses(
                    high,
                    low,
                    openclip_target,
                    vae_target,
                    image_ids,
                    ip_projection,
                )
                normalized_high = high_loss / max(float(high_scale), 1e-8)
                normalized_low = low_loss / max(float(low_scale), 1e-8)
                blend_loss = torch.zeros((), device=args.device)
                if teacher is not None:
                    blend_count = min(args.blend_micro_batch, eeg.shape[0])
                    noise = torch.randn(
                        (blend_count, 4, 64, 64),
                        device=args.device,
                        dtype=torch.float32,
                        generator=noise_generator,
                    )
                    blend_loss = teacher.loss(
                        high[:blend_count],
                        low[:blend_count],
                        openclip_target[:blend_count],
                        vae_target[:blend_count],
                        noise,
                    )
                loss = (
                    args.high_weight * normalized_high
                    + args.low_weight * normalized_low
                    + args.blend_weight * blend_loss
                )
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [
                        parameter
                        for parameter in model.parameters()
                        if parameter.requires_grad
                    ],
                    args.gradient_clip,
                )
                optimizer.step()
            values.update(
                {
                    "loss": loss,
                    "normalized_high": normalized_high,
                    "normalized_low": normalized_low,
                    "blend_loss": blend_loss,
                }
            )
            count = eeg.shape[0]
            sample_count += count
            for name, value in values.items():
                totals[name] = totals.get(name, 0.0) + float(value.detach()) * count
    if sample_count == 0:
        raise RuntimeError("No samples were processed")
    return {name: value / sample_count for name, value in totals.items()}


def main() -> None:
    args = parse_args()
    # Helpers imported from the staged trainer expect these protocol fields.
    args.train_subjects = ""
    args.disable_subject_token = False
    args.train_subject_token_keep_prob = 1.0
    args.output_dir.mkdir(parents=True, exist_ok=False)
    seed_everything(args.seed)
    payload = torch.load(
        args.base_checkpoint, map_location="cpu", weights_only=False
    )
    base, base_reconstruction_config = build_base(payload)
    base_config = base_reconstruction_config["base_config"]
    use_coordinator = args.variant != "normalized_joint"
    model = JointBlendReconstruction(
        base,
        use_coordinator=use_coordinator,
        coordinator_branch_dim=args.coordinator_branch_dim,
        coordinator_shared_dim=args.coordinator_shared_dim,
        coordinator_dropout=args.coordinator_dropout,
    ).to(args.device)
    retrieval_reference = {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.base.retrieval.state_dict().items()
    }
    retrieval_output_reference = retrieval_output_snapshot(model.base, args)
    parameters = configure_variant(model, args.variant)
    optimizer = AdamW(
        parameters, lr=args.lr, weight_decay=args.weight_decay
    )
    openclip_train = load_tensor(args.openclip_train, EXPERT_FILES["openclip"])
    openclip_test = load_tensor(args.openclip_test, EXPERT_FILES["openclip"])
    vae_train = load_tensor(args.vae_train, EXPERT_FILES["vae_z"])
    vae_test = load_tensor(args.vae_test, EXPERT_FILES["vae_z"])
    ip_projection = IPTokenProjection.from_safetensors(
        str(args.ip_adapter_path), device=args.device
    )
    teacher = (
        FrozenBlendTeacher(
            args.device, args.ip_adapter_path, args.blend_timestep
        )
        if args.variant == "coordinator_blend"
        else None
    )
    train_loader, val_loader = make_loaders(args, args.batch_size)
    base_metrics = payload.get("interfaces", {})
    high_scale = float(
        payload.get("high", {}).get(
            "best_val_loss", base_metrics.get("openclip", {}).get("mse", 0.3)
        )
    )
    low_scale = float(
        payload.get("low", {}).get(
            "best_val_loss", base_metrics.get("vae", {}).get("mse", 36.0)
        )
    )
    if args.max_train_batches:
        # Smoke tests should not inherit misleading whole-dataset scales.
        high_scale = max(high_scale, 1e-6)
        low_scale = max(low_scale, 1e-6)
    config = {
        "architecture": "joint_blend_reconstruction",
        "variant": args.variant,
        "base_checkpoint": str(args.base_checkpoint.resolve()),
        "base_config": base_config,
        "base_reconstruction_config": base_reconstruction_config,
        "normalization_scales": {"high": high_scale, "low": low_scale},
        "loss": (
            "high/high_scale + low/low_scale"
            + (
                f" + {args.blend_weight}*frozen_sdxl_teacher"
                if teacher is not None
                else ""
            )
        ),
        "shuffle_pairing": args.variant == "coordinator_shuffled",
        "parameter_report": model.parameter_report(),
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
            if not key.startswith("_")
        },
    }
    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(config, indent=2), flush=True)

    # Epoch 0 is the already validated staged checkpoint.  It must be a legal
    # model-selection candidate; otherwise every ablation is forced to accept
    # at least one update even when joint/coordinator training only degrades it.
    initial_started = time.time()
    initial_val = run_epoch(
        model,
        val_loader,
        openclip_train,
        vae_train,
        args,
        None,
        ip_projection,
        teacher,
        high_scale,
        low_scale,
        args.max_val_batches,
        args.seed + 1_000_003,
    )
    initial_row = {
        "epoch": 0,
        "seconds": time.time() - initial_started,
        "train": None,
        "val": initial_val,
        "selection_role": "unchanged input checkpoint",
    }
    history_path = args.output_dir / "history.jsonl"
    with history_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(initial_row) + "\n")
    print(
        f"EPOCH=0 val={initial_val['loss']:.6f} "
        f"high_cos={initial_val['high_paired_cosine']:.4f} "
        f"low_cos={initial_val['low_paired_cosine']:.4f} "
        f"blend={initial_val['blend_loss']:.6f} [unchanged checkpoint]",
        flush=True,
    )
    best_loss = initial_val["loss"]
    best_state = {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }
    best_epoch = 0
    stale = 0
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        train = run_epoch(
            model,
            train_loader,
            openclip_train,
            vae_train,
            args,
            optimizer,
            ip_projection,
            teacher,
            high_scale,
            low_scale,
            args.max_train_batches,
            args.seed + epoch * 1009,
        )
        val = run_epoch(
            model,
            val_loader,
            openclip_train,
            vae_train,
            args,
            None,
            ip_projection,
            teacher,
            high_scale,
            low_scale,
            args.max_val_batches,
            args.seed + 1_000_003,
        )
        row = {
            "epoch": epoch,
            "seconds": time.time() - started,
            "train": train,
            "val": val,
        }
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        print(
            f"EPOCH={epoch} train={train['loss']:.6f} "
            f"val={val['loss']:.6f} high_cos={val['high_paired_cosine']:.4f} "
            f"low_cos={val['low_paired_cosine']:.4f} "
            f"blend={val['blend_loss']:.6f} stale={stale}/{args.patience} "
            f"sec={row['seconds']:.1f}",
            flush=True,
        )
        if val["loss"] < best_loss - 1e-7:
            best_loss = val["loss"]
            best_epoch = epoch
            stale = 0
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
        else:
            stale += 1
        if stale >= args.patience:
            break
    if best_state is None:
        raise RuntimeError("No valid checkpoint was selected")
    model.load_state_dict(best_state, strict=True)
    model.requires_grad_(False).eval()

    changed = [
        name
        for name, tensor in model.base.retrieval.state_dict().items()
        if name not in retrieval_reference
        or not torch.equal(tensor.detach().cpu(), retrieval_reference[name])
    ]
    if changed:
        raise RuntimeError(f"Frozen retrieval tensors changed: {changed[:10]}")
    retrieval_output_after = retrieval_output_snapshot(model.base, args)
    differences = [
        (retrieval_output_after[0] - retrieval_output_reference[0])
        .abs()
        .max()
        .item()
    ]
    differences.extend(
        (
            retrieval_output_after[1][name]
            - retrieval_output_reference[1][name]
        )
        .abs()
        .max()
        .item()
        for name in retrieval_output_reference[1]
    )
    retrieval_output_error = max(differences)
    if retrieval_output_error != 0.0:
        raise RuntimeError(
            f"Frozen retrieval output drifted: {retrieval_output_error}"
        )

    # Reuse interface evaluator through the same forward_openclip/forward_vae API.
    interface_metrics = evaluate_interfaces(
        model, args, openclip_test, vae_test, ip_projection
    )
    semantic_test = {
        name: load_tensor(
            Path(base_config[f"{name}_test"]), EXPERT_FILES[name]
        )
        for name in model.base.retrieval.expert_names
    }
    eval_args = SimpleNamespace(
        device=args.device,
        subject=args.subject,
        train_subjects="",
        disable_subject_token=False,
        router_variant=str(base_config.get("router_variant", "static")),
        eval_batch_size=args.eval_batch_size,
        anchor_visual_proj=Path(base_config["anchor_visual_proj"]),
        anchor_openclip_test=Path(base_config["anchor_openclip_test"]),
    )
    anchor_test = build_anchor_visual_targets(eval_args, semantic_test, "test")
    test_loader = DataLoader(
        make_dataset(args, train=False),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    retrieval_metrics = evaluate_test(
        model.base.retrieval,
        test_loader,
        semantic_test,
        eval_args,
        anchor_targets=anchor_test,
        anchor_fusion_weight=float(
            payload.get("retrieval", {})
            .get("anchor_moe_fused", {})
            .get("anchor_weight", 0.5)
        ),
    )
    result = {
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "interfaces": interface_metrics,
        "retrieval": retrieval_metrics,
        "integrity": {
            "exact_retrieval_tensor_preservation": True,
            "changed_tensors": changed,
            "exact_retrieval_output_preservation": True,
            "retrieval_output_max_abs_error": retrieval_output_error,
        },
    }
    final_payload = {
        "model": model.state_dict(),
        "config": config,
        "result": result,
    }
    torch.save(final_payload, args.output_dir / "best.pt")
    (args.output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "COMPLETED").write_text("\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
