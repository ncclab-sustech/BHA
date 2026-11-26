#!/usr/bin/env python3
"""Extract deterministic IP-Adapter-compatible OpenCLIP image features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


class ImagePathDataset(Dataset):
    def __init__(self, paths: list[Path], transform):
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        path = self.paths[index]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, str(path)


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


def ordered_prompts(root: Path) -> list[str]:
    prompts = []
    for folder in sorted(path for path in root.iterdir() if path.is_dir()):
        description = folder.name.split("_", 1)[-1]
        prompts.append(f"This picture is {description}")
    return prompts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-root", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--legacy-cache", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--expected-count",
        type=int,
        default=0,
        help="Fail closed unless this many ordered images are found (0=infer).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    paths = ordered_images(args.images_root)
    expected = args.expected_count or (16540 if args.split == "train" else 200)
    if len(paths) != expected:
        raise RuntimeError(
            f"Expected {expected} ordered {args.split} images, found {len(paths)}"
        )

    import open_clip

    model, _, preprocess_val = open_clip.create_model_and_transforms(
        "ViT-H-14",
        pretrained=str(args.checkpoint),
        precision="fp32",
        device=args.device,
    )
    model.eval()
    loader = DataLoader(
        ImagePathDataset(paths, preprocess_val),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )

    features: list[torch.Tensor] = []
    with torch.inference_mode(), torch.autocast(
        device_type="cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")
    ):
        for step, (images, _) in enumerate(loader, start=1):
            encoded = model.encode_image(images.to(args.device, non_blocking=True))
            features.append(encoded.float().cpu())
            if step == 1 or step % 25 == 0 or step == len(loader):
                print(f"[{args.split}] {min(step * args.batch_size, len(paths))}/{len(paths)}", flush=True)

    image_features = torch.cat(features, dim=0)
    if not torch.isfinite(image_features).all():
        raise RuntimeError("Non-finite OpenCLIP features were extracted")

    text_features = None
    if args.legacy_cache and args.legacy_cache.is_file():
        legacy = torch.load(args.legacy_cache, map_location="cpu", weights_only=False)
        text_features = legacy.get("text_features") if isinstance(legacy, dict) else None
    prompts = ordered_prompts(args.images_root)
    if text_features is None:
        tokenizer = open_clip.get_tokenizer("ViT-H-14")
        text_chunks = []
        with torch.inference_mode(), torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=args.device.startswith("cuda"),
        ):
            for start in range(0, len(prompts), args.batch_size):
                tokens = tokenizer(
                    prompts[start:start + args.batch_size]
                ).to(args.device)
                text_chunks.append(model.encode_text(tokens).float().cpu())
        text_features = torch.cat(text_chunks, dim=0)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"ViT-H-14_features_{args.split}.pt"
    payload = {
        "img_features": image_features,
        "text_features": text_features,
        "image_paths": [str(path) for path in paths],
        "metadata": {
            "model": "ViT-H-14",
            "checkpoint": str(args.checkpoint.resolve()),
            "preprocess": "open_clip preprocess_val (deterministic Resize/CenterCrop)",
            "split": args.split,
            "normalized": False,
        },
    }
    torch.save(payload, output)
    summary = {
        "output": str(output.resolve()),
        "shape": list(image_features.shape),
        "text_shape": list(text_features.shape),
        "dtype": str(image_features.dtype),
        "mean_l2_norm": image_features.norm(dim=-1).mean().item(),
        "min_l2_norm": image_features.norm(dim=-1).min().item(),
        "max_l2_norm": image_features.norm(dim=-1).max().item(),
    }
    (args.output_dir / f"extract_{args.split}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
