#!/usr/bin/env python3
"""Deterministically extract sharded VAE posterior-mean targets.

The historical defaults reproduce the SDXL-Turbo target cache.  The explicit
VAE-loading and output-label options allow the same extraction contract to be
used for SD1.5 or SDXL-base without silently reusing another generator's VAE.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def ordered_images(root: Path) -> list[Path]:
    paths: list[Path] = []
    for folder in sorted(path for path in root.iterdir() if path.is_dir()):
        paths.extend(
            sorted(
                path
                for path in folder.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            )
        )
    return paths


class ImageDataset(Dataset):
    def __init__(self, paths: list[Path], resolution: int) -> None:
        self.paths = paths
        self.transform = transforms.Compose(
            [
                transforms.Resize(
                    resolution,
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.CenterCrop(resolution),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)
                ),
            ]
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, str]:
        path = self.paths[index]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, str(path)


def shard_bounds(total: int, rank: int, world_size: int) -> tuple[int, int]:
    start = total * rank // world_size
    end = total * (rank + 1) // world_size
    return start, end


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-root", type=Path)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument(
        "--vae-subfolder",
        default="vae",
        help="VAE subfolder below --model-root; pass an empty string for a direct VAE repository.",
    )
    parser.add_argument(
        "--variant",
        default="fp16",
        help="Diffusers weight variant; pass 'none' when the VAE has no variant filename.",
    )
    parser.add_argument(
        "--model-label", default="SDXL-Turbo frozen VAE"
    )
    parser.add_argument(
        "--output-prefix", default="sdxl_vae_latents"
    )
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument(
        "--expected-count",
        type=int,
        default=0,
        help=(
            "Expected image count for this split. Zero keeps the historical "
            "THINGS-EEG2 defaults (16540 train / 200 test)."
        ),
    )
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--merge-only", action="store_true")
    return parser.parse_args()


def merge(args: argparse.Namespace) -> None:
    expected = args.expected_count or (16540 if args.split == "train" else 200)
    tensors: list[torch.Tensor] = []
    paths: list[str] = []
    for rank in range(args.world_size):
        shard_path = args.output_dir / "shards" / f"{args.split}_rank{rank:02d}.pt"
        if not shard_path.is_file():
            raise FileNotFoundError(shard_path)
        shard = torch.load(shard_path, map_location="cpu", weights_only=False)
        tensors.append(shard["img_vae_features"].float())
        paths.extend(shard["image_paths"])
    features = torch.cat(tensors, dim=0)
    expected_dim = 4 * (args.resolution // 8) ** 2
    if features.shape != (expected, expected_dim):
        raise RuntimeError(
            f"Merged shape {tuple(features.shape)} != {(expected, expected_dim)}"
        )
    if not torch.isfinite(features).all():
        raise RuntimeError("Non-finite VAE z values")
    if len(paths) != expected or len(set(paths)) != expected:
        raise RuntimeError("Merged image path coverage is incomplete or duplicated")
    output = args.output_dir / f"{args.output_prefix}_{args.split}.pt"
    shard_metadata = []
    for rank in range(args.world_size):
        shard_path = args.output_dir / "shards" / f"{args.split}_rank{rank:02d}.pt"
        shard = torch.load(shard_path, map_location="cpu", weights_only=False)
        shard_metadata.append(shard.get("vae_metadata", {}))
    if any(item != shard_metadata[0] for item in shard_metadata[1:]):
        raise RuntimeError("VAE metadata differs across extraction shards")
    payload = {
        "img_vae_features": features,
        "image_paths": paths,
        "metadata": {
            "model": args.model_label,
            "model_root": str(args.model_root.resolve()),
            "vae_subfolder": args.vae_subfolder or None,
            "variant": None if args.variant.lower() == "none" else args.variant,
            "target": "AutoencoderKL.encode(image).latent_dist.mean",
            "preprocess": (
                f"deterministic Resize({args.resolution})/CenterCrop/[-1,1]"
            ),
            "resolution": args.resolution,
            "latent_shape": [4, args.resolution // 8, args.resolution // 8],
            "scaled_by_vae_scaling_factor": False,
            "vae_runtime": shard_metadata[0],
            "split": args.split,
        },
    }
    torch.save(payload, output)
    summary = {
        "output": str(output.resolve()),
        "shape": list(features.shape),
        "dtype": str(features.dtype),
        "mean": features.mean().item(),
        "std": features.std().item(),
        "mean_l2_norm": features.norm(dim=-1).mean().item(),
    }
    (args.output_dir / f"extract_{args.split}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.merge_only:
        merge(args)
        return
    if args.images_root is None:
        raise ValueError("--images-root is required unless --merge-only is used")
    if not 0 <= args.rank < args.world_size:
        raise ValueError(f"rank={args.rank} invalid for world_size={args.world_size}")
    all_paths = ordered_images(args.images_root)
    expected = args.expected_count or (16540 if args.split == "train" else 200)
    if len(all_paths) != expected:
        raise RuntimeError(f"Expected {expected} images, found {len(all_paths)}")
    start, end = shard_bounds(len(all_paths), args.rank, args.world_size)
    paths = all_paths[start:end]

    from diffusers import AutoencoderKL

    load_kwargs = {
        "torch_dtype": torch.float32,
        "local_files_only": True,
    }
    if args.vae_subfolder:
        load_kwargs["subfolder"] = args.vae_subfolder
    if args.variant.lower() != "none":
        load_kwargs["variant"] = args.variant
    vae = AutoencoderKL.from_pretrained(
        args.model_root,
        # The public cache stores fp16-named weights, but VAE encoding itself
        # must run in fp32: this model overflows to non-finite posterior means
        # under pure fp16 on the 128px extraction path.
        **load_kwargs,
    )
    vae.eval().requires_grad_(False).to(args.device)
    loader = DataLoader(
        ImageDataset(paths, args.resolution),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    features: list[torch.Tensor] = []
    image_paths: list[str] = []
    with torch.inference_mode():
        for step, (images, batch_paths) in enumerate(loader, start=1):
            latent = vae.encode(
                images.to(
                    args.device,
                    dtype=next(vae.parameters()).dtype,
                    non_blocking=True,
                )
            ).latent_dist.mean
            features.append(latent.float().flatten(1).cpu())
            image_paths.extend(batch_paths)
            if step == 1 or step % 25 == 0 or step == len(loader):
                done = min(step * args.batch_size, len(paths))
                print(
                    f"[{args.split} rank={args.rank}] {done}/{len(paths)}",
                    flush=True,
                )
    result = torch.cat(features, dim=0)
    shard_dir = args.output_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    output = shard_dir / f"{args.split}_rank{args.rank:02d}.pt"
    torch.save(
        {
            "img_vae_features": result,
            "image_paths": image_paths,
            "global_start": start,
            "global_end": end,
            "vae_metadata": {
                "class": type(vae).__name__,
                "latent_channels": int(vae.config.latent_channels),
                "scaling_factor": float(vae.config.scaling_factor),
                "sample_size": int(vae.config.sample_size),
                "parameter_dtype": str(next(vae.parameters()).dtype),
            },
        },
        output,
    )
    print(f"SAVED {output} shape={tuple(result.shape)}", flush=True)


if __name__ == "__main__":
    main()
