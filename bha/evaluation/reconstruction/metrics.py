"""
BHA: Evaluation script for EEG/MEG-to-Image reconstruction.

Given a trained ATMS encoder + Prior (diffusion or bridge):
  1. Extract EEG/MEG features from test set
  2. Generate image embeddings via the selected prior
  3. Generate images via IP-Adapter + SDXL-Turbo
  4. Compute reconstruction metrics (PixCorr, SSIM, AlexNet, InceptionV3, CLIP, EffNet, SwAV)

Supports both EEG (THINGS-EEG2, 63ch/250Hz) and MEG (THINGS-MEG, 271ch/200Hz).
All paths are passed via command-line arguments.
"""
from bha.paths import MODELS_ROOT as _BHA_MODELS


import os
import sys
import shutil
import argparse
import random
import json
import warnings

# Metric backbones are read from the pretrained-weight root (TORCH_HOME)
# so that evaluation never depends on per-user download caches.
_SHARED_PRETRAINED_ROOT = os.environ.get(
    "BHA_PRETRAINED_ROOT", str(_BHA_MODELS))
os.environ.setdefault(
    "TORCH_HOME", os.path.join(_SHARED_PRETRAINED_ROOT, "torch"))

warnings.filterwarnings("ignore", category=FutureWarning, message=".*_register_pytree_node.*")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import scipy as sp
import pandas as pd
from skimage.color import rgb2gray
from skimage.metrics import structural_similarity as ssim_func

from bha.data.things_eeg2 import EEGDataset
from bha.data.things_meg import MEGDataset
from bha.models.encoders.atms import extract_id_from_string
from bha.models.encoders.encoder_factory import build_encoder
from bha.reconstruction.pipelines.sdxl import Generator4Embeds
from bha.models.priors import build_prior, build_cascade_bridge
from bha.training.pretrain import load_prior_checkpoint, load_cascade_checkpoint

VISUAL_CHANNEL_INDICES = list(range(46, 63))
NUM_VISUAL_CHANNELS = len(VISUAL_CHANNEL_INDICES)  # 17


def extract_eeg_features(sub, eeg_model, dataloader, device, channel_indices=None,
                          eval_embed_avg=1, eval_aug_noise_std=0.05,
                          lora_pairs=None):
    """Extract EEG embeddings from the test set.

    Args:
        eval_embed_avg: Number of augmented forward passes whose embeddings
            are averaged (default 1 = no averaging).
        eval_aug_noise_std: Std of Gaussian noise for TTA augmentation.
        lora_pairs: pre-computed [(A0,B0), (A1,B1)] from HyperNetwork, or None.
    """
    eeg_model.eval()
    features_list = []
    with torch.no_grad():
        for batch in dataloader:
            eeg_data, labels, text, text_features, img, img_features = batch[:6]
            eeg_data = eeg_data.to(device)
            if channel_indices is not None:
                eeg_data = eeg_data[:, channel_indices, :]
            batch_size = eeg_data.size(0)
            subject_id = extract_id_from_string(sub)
            subject_ids = torch.full((batch_size,), subject_id, dtype=torch.long).to(device)

            _lp = None
            if lora_pairs is not None:
                _lp = [(A.expand(batch_size, -1, -1), B.expand(batch_size, -1, -1))
                       for A, B in lora_pairs]

            if eval_embed_avg <= 1:
                eeg_features = eeg_model(eeg_data, subject_ids, lora_pairs=_lp)
            else:
                aug_feats = []
                for _ in range(eval_embed_avg):
                    noisy = eeg_data + torch.randn_like(eeg_data) * eval_aug_noise_std
                    aug_feats.append(eeg_model(noisy, subject_ids, lora_pairs=_lp))
                eeg_features = torch.stack(aug_feats).mean(dim=0)

            features_list.append(eeg_features.detach().cpu())
    return torch.cat(features_list, dim=0)


@torch.no_grad()
def extract_eeg_features_multi_trial(sub, eeg_model, data_path, device,
                                      channel_indices=None, group_size=1,
                                      batch_size=512, time_window=(0.0, 1.0),
                                      lora_pairs=None, modality='eeg'):
    """Load raw test trials and average embeddings across groups.

    Args:
        group_size: trials averaged before encoding.
        batch_size: encoder batch size (across classes × groups).
        time_window: (start, end) in seconds; must match training (default 0–1 s).
        lora_pairs: pre-computed [(A0,B0), (A1,B1)] from HyperNetwork, or None.
        modality: 'eeg' or 'meg'.

    Returns:
        Tensor [n_classes, embed_dim] on CPU.
    """
    if modality == 'meg':
        import pickle
        test_path = os.path.join(data_path, sub, 'preprocessed_meg_test.pkl')
        with open(test_path, 'rb') as f:
            d = pickle.load(f)
        flat = torch.from_numpy(d['meg_data']).float()
        times = torch.from_numpy(d['times']).float()
        mask = (times >= 0.0) & (times <= 1.0)
        flat = flat[..., mask]
        n_classes = 200
        n_trials = 12
        raw = flat.view(n_classes, n_trials, flat.shape[1], flat.shape[2])
    else:
        test_path = os.path.join(data_path, sub, 'preprocessed_eeg_test.npy')
        d = np.load(test_path, allow_pickle=True)
        raw   = torch.from_numpy(d['preprocessed_eeg_data']).float()  # [200, 80, 63, 250]
        times = torch.from_numpy(d['times']).float()[50:]             # [250] after baseline

        t0, t1 = time_window
        mask = (times >= t0) & (times <= t1)
        raw = raw[..., mask]                    # [200, 80, 63, T]

    n_classes, n_trials, C_full, T = raw.shape
    print(f"  Raw trials loaded: {n_classes} classes × {n_trials} trials "
          f"× {C_full} ch × {T} t")

    # Channel selection
    if channel_indices is not None:
        raw = raw[:, :, channel_indices, :]   # [200, 80, C, T]
    C = raw.shape[2]

    # Clamp and compute groups
    group_size = min(group_size, n_trials)
    n_groups   = n_trials // group_size
    used       = n_groups * group_size       # discard remainder trials

    # Group-average: [n_classes, n_groups, group_size, C, T] → mean → [n_classes, n_groups, C, T]
    eeg_groups = (raw[:, :used]
                  .reshape(n_classes, n_groups, group_size, C, T)
                  .mean(dim=2))              # [n_classes, n_groups, C, T]

    # Flatten for batched encoding
    eeg_flat = eeg_groups.reshape(-1, C, T) # [n_classes * n_groups, C, T]
    N = len(eeg_flat)

    subject_id = extract_id_from_string(sub)
    all_feats  = []

    eeg_model.eval()
    for start in range(0, N, batch_size):
        batch_eeg = eeg_flat[start:start + batch_size].to(device)
        bs = len(batch_eeg)
        sids = torch.full((bs,), subject_id, dtype=torch.long, device=device)
        _lp = None
        if lora_pairs is not None:
            _lp = [(A.expand(bs, -1, -1), B.expand(bs, -1, -1))
                   for A, B in lora_pairs]
        feats = eeg_model(batch_eeg, sids, lora_pairs=_lp)
        all_feats.append(feats.cpu())

    all_feats   = torch.cat(all_feats, dim=0)                     # [N, D]
    embed_dim   = all_feats.shape[1]
    group_feats = all_feats.reshape(n_classes, n_groups, embed_dim)
    return group_feats.mean(dim=1)                                 # [n_classes, D]


@torch.no_grad()
def collect_gt_image_features(dataloader):
    """Collect pre-extracted ground-truth image CLIP features from the test dataloader.

    Returns:
        Tensor [N, D] on CPU — one feature vector per test image, in dataloader order.
    """
    feats = []
    for batch in dataloader:
        feats.append(batch[5])
    return torch.cat(feats, dim=0)


@torch.no_grad()
def compute_retrieval_metrics(query_feats, gallery_feats, topk=(1, 3, 5)):
    """Top-k retrieval accuracy in both directions.

    Assumes query_feats[i] ↔ gallery_feats[i] (diagonal = correct pair).

    Args:
        query_feats:   (N, D) — e.g. EEG embeddings or prior outputs (CPU or GPU)
        gallery_feats: (N, D) — e.g. GT image CLIP embeddings
        topk: tuple of k values to evaluate

    Returns:
        fwd (dict k→float): EEG→Image top-k accuracy
        bwd (dict k→float): Image→EEG top-k accuracy
    """
    q = F.normalize(query_feats.float(), dim=-1)
    g = F.normalize(gallery_feats.float().to(q.device), dim=-1)
    sim = torch.matmul(q, g.T)            # (N, N)
    N = sim.shape[0]
    targets = torch.arange(N, device=sim.device).unsqueeze(1)  # (N, 1)

    fwd_sorted = sim.argsort(dim=1, descending=True)    # (N, N)
    bwd_sorted = sim.T.argsort(dim=1, descending=True)  # (N, N) — gallery-as-query

    fwd, bwd = {}, {}
    for k in topk:
        fwd[k] = (fwd_sorted[:, :k] == targets).any(1).float().mean().item()
        bwd[k] = (bwd_sorted[:, :k] == targets).any(1).float().mean().item()
    return fwd, bwd


def load_test_texts(img_directory_test):
    dirnames = [d for d in os.listdir(img_directory_test)
                if os.path.isdir(os.path.join(img_directory_test, d))]
    dirnames.sort()
    texts = []
    for dir_name in dirnames:
        try:
            idx = dir_name.index('_')
            description = dir_name[idx + 1:]
        except ValueError:
            description = dir_name
        texts.append(description)
    return texts


def generate_images(eeg_features_test, pipe, generator, texts, output_dir, sub,
                    num_gen_per_class=10, prior_steps=50, guidance_scale=5.0,
                    device='cuda', sdxl_batch_size=50, ip_proj=None,
                    ip_proj_meta=None, frozen_ip_proj=None,
                    encoder_only=False):
    """Generate images from EEG features via prior + SDXL.

    Args:
        ip_proj_meta: when prior_align_image_proj is used, dict with
            'num_tokens' and 'cross_attn_dim'. Bridge output is reshaped
            to (B, num_tokens, cross_attn_dim) and injected directly.
        frozen_ip_proj: frozen IPTokenProjection for projecting EEG to x1
            when prior_align_image_proj is used.
        encoder_only: skip the prior entirely; feed encoder output through
            the IP-Adapter built-in image_proj (generate_batch path).
    """
    gen_dir = os.path.join(output_dir, 'generated_imgs', sub)
    if os.path.exists(gen_dir):
        shutil.rmtree(gen_dir)
    os.makedirs(gen_dir)

    n_samples = len(eeg_features_test)

    # encoder_only: skip prior entirely, feed encoder output through image_proj
    if encoder_only:
        print(f"\n[encoder_only] Feeding encoder output directly through IP-Adapter "
              f"image_proj ({eeg_features_test.shape[-1]}-d)...")
        all_h = eeg_features_test
        all_h_fp16 = all_h.to(dtype=torch.float16)
        all_h_tokens = None
        use_tokens = False

        noise_gen = generator.new_noise_generator()
        for j in range(num_gen_per_class):
            print(f"SDXL rendering round {j+1}/{num_gen_per_class} "
                  f"(batch_size={sdxl_batch_size})...")
            for batch_start in tqdm(range(0, n_samples, sdxl_batch_size),
                                    desc="SDXL batches"):
                batch_end = min(batch_start + sdxl_batch_size, n_samples)
                h_batch = all_h_fp16[batch_start:batch_end]
                images = generator.generate_batch(h_batch, generator=noise_gen)
                for i, image in enumerate(images):
                    k = batch_start + i
                    text_label = texts[k] if k < len(texts) else f"class_{k}"
                    path = os.path.join(gen_dir, text_label, f'{j}.png')
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    image.save(path)

        saved_folders = [d for d in os.listdir(gen_dir)
                         if os.path.isdir(os.path.join(gen_dir, d))]
        print(f"\n  Saved {len(saved_folders)} class folders to {gen_dir}")
        return gen_dir, all_h.cpu()

    print(f"\nGenerating image embeddings for {n_samples} test samples (batched prior)...")

    # prior_align_image_proj: project EEG through ip_proj for bridge x1,
    # pass raw EEG as condition c (different dimensionality)
    if ip_proj_meta is not None and frozen_ip_proj is not None:
        with torch.no_grad():
            _x1 = frozen_ip_proj(eeg_features_test.to(device).float())
            x1_flat = _x1.reshape(_x1.shape[0], -1)
        all_h = pipe.generate(c_embeds=eeg_features_test.to(device),
                              x1_embeds=x1_flat,
                              num_inference_steps=prior_steps,
                              guidance_scale=guidance_scale)
    else:
        all_h = pipe.generate(c_embeds=eeg_features_test.to(device),
                              num_inference_steps=prior_steps,
                              guidance_scale=guidance_scale)
    print(f"  Prior done — output shape: {all_h.shape}")

    # prior_align_image_proj: bridge output is already in token space
    if ip_proj_meta is not None:
        _nt = ip_proj_meta["num_tokens"]
        _cd = ip_proj_meta["cross_attn_dim"]
        all_h_tokens = all_h.reshape(n_samples, _nt, _cd).cpu()
        use_tokens = True
        print(f"  [prior_align_image_proj] Reshaped to {_nt}×{_cd} tokens "
              f"(bypassing image_proj)")
    elif ip_proj is not None:
        print(f"  Applying fine-tuned ip_proj "
              f"({ip_proj.num_tokens} tokens × {ip_proj.ip_attn_dim}-dim)...")
        with torch.no_grad():
            all_h_tokens = ip_proj(all_h.to(device).float()).cpu()
        use_tokens = True
    else:
        all_h_tokens = None
        use_tokens   = False

    all_h_fp16 = all_h.to(dtype=torch.float16)

    noise_gen = generator.new_noise_generator()
    for j in range(num_gen_per_class):
        print(f"SDXL rendering round {j+1}/{num_gen_per_class} "
              f"(batch_size={sdxl_batch_size})...")
        for batch_start in tqdm(range(0, n_samples, sdxl_batch_size),
                                desc="SDXL batches"):
            batch_end = min(batch_start + sdxl_batch_size, n_samples)
            if use_tokens:
                tok_batch = all_h_tokens[batch_start:batch_end].to(dtype=torch.float16)
                images = generator.generate_batch_with_tokens(tok_batch, generator=noise_gen)
            else:
                h_batch = all_h_fp16[batch_start:batch_end]
                images = generator.generate_batch(h_batch, generator=noise_gen)
            if len(images) != batch_end - batch_start:
                print(f"  [WARN] SDXL returned {len(images)} images for "
                      f"batch [{batch_start}:{batch_end}] (expected {batch_end - batch_start})")
            for i, image in enumerate(images):
                k = batch_start + i
                text_label = texts[k] if k < len(texts) else f"class_{k}"
                path = os.path.join(gen_dir, text_label, f'{j}.png')
                os.makedirs(os.path.dirname(path), exist_ok=True)
                image.save(path)

    saved_folders = [d for d in os.listdir(gen_dir)
                     if os.path.isdir(os.path.join(gen_dir, d))]
    saved_count = sum(
        1 for d in saved_folders
        if any(f.endswith('.png') for f in os.listdir(os.path.join(gen_dir, d)))
    )
    if saved_count != n_samples:
        print(f"  [WARN] Expected {n_samples} class folders with images, "
              f"but found {saved_count}")

    return gen_dir, all_h.cpu()


def render_images(embeds, generator, texts, gen_dir,
                  num_gen_per_class=10, sdxl_batch_size=50,
                  ip_proj=None, device='cuda', label=""):
    """Render images from pre-computed embeddings via IP-Adapter + SDXL-Turbo.

    Shared rendering logic used by both Stage 2 (prior output) and Stage 1
    (encoder-only) reconstruction paths.
    """
    n_samples = len(embeds)
    if os.path.exists(gen_dir):
        shutil.rmtree(gen_dir)
    os.makedirs(gen_dir)

    if ip_proj is not None:
        tag = label or "embeds"
        print(f"  [{tag}] Applying ip_proj "
              f"({ip_proj.num_tokens} tokens × {ip_proj.ip_attn_dim}-dim)...")
        with torch.no_grad():
            all_h_tokens = ip_proj(embeds.to(device).float()).cpu()
        use_tokens = True
    else:
        all_h_tokens = None
        use_tokens = False

    embeds_fp16 = embeds.to(dtype=torch.float16)
    tag_prefix = f"[{label}] " if label else ""

    noise_gen = generator.new_noise_generator()
    for j in range(num_gen_per_class):
        print(f"{tag_prefix}SDXL rendering round {j+1}/{num_gen_per_class} "
              f"(batch_size={sdxl_batch_size})...")
        for batch_start in tqdm(range(0, n_samples, sdxl_batch_size),
                                desc=f"{tag_prefix}SDXL batches"):
            batch_end = min(batch_start + sdxl_batch_size, n_samples)
            if use_tokens:
                tok_batch = all_h_tokens[batch_start:batch_end].to(dtype=torch.float16)
                images = generator.generate_batch_with_tokens(tok_batch, generator=noise_gen)
            else:
                h_batch = embeds_fp16[batch_start:batch_end]
                images = generator.generate_batch(h_batch, generator=noise_gen)
            if len(images) != batch_end - batch_start:
                print(f"  [WARN] SDXL returned {len(images)} images for "
                      f"batch [{batch_start}:{batch_end}] "
                      f"(expected {batch_end - batch_start})")
            for i, image in enumerate(images):
                k = batch_start + i
                text_label = texts[k] if k < len(texts) else f"class_{k}"
                path = os.path.join(gen_dir, text_label, f'{j}.png')
                os.makedirs(os.path.dirname(path), exist_ok=True)
                image.save(path)

    saved_folders = [d for d in os.listdir(gen_dir)
                     if os.path.isdir(os.path.join(gen_dir, d))]
    saved_count = sum(
        1 for d in saved_folders
        if any(f.endswith('.png') for f in os.listdir(os.path.join(gen_dir, d)))
    )
    if saved_count != n_samples:
        print(f"  [WARN] Expected {n_samples} class folders with images, "
              f"but found {saved_count}")


def load_generated_images_grouped(gen_dir, device):
    folders = sorted([d for d in os.listdir(gen_dir)
                      if os.path.isdir(os.path.join(gen_dir, d))])
    all_classes = []
    n_per_class = 0
    for folder_name in folders:
        folder_path = os.path.join(gen_dir, folder_name)
        images = sorted([f for f in os.listdir(folder_path)
                         if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        if not images:
            continue
        n_per_class = len(images)
        class_tensors = []
        for img_name in images:
            with Image.open(os.path.join(folder_path, img_name)) as img:
                t = torch.tensor(np.array(img.convert('RGB'))).permute(2, 0, 1).float() / 255.0
                class_tensors.append(t)
        all_classes.append(torch.stack(class_tensors, dim=0))
    recons = torch.stack(all_classes, dim=0).to(device)
    print(f"  Loaded {recons.shape[0]} classes x {recons.shape[1]} images per class")
    return recons, n_per_class


def load_gt_images_as_tensor(img_directory_test, device, size=512):
    _resize = transforms.Resize((size, size), antialias=True)
    tensor_list = []
    folders = sorted([d for d in os.listdir(img_directory_test)
                      if os.path.isdir(os.path.join(img_directory_test, d))])
    for folder_name in folders:
        folder_path = os.path.join(img_directory_test, folder_name)
        images = sorted([f for f in os.listdir(folder_path)
                         if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        if images:
            with Image.open(os.path.join(folder_path, images[0])) as img:
                t = torch.tensor(np.array(img.convert('RGB'))).permute(2, 0, 1).float() / 255.0
                t = _resize(t)
                tensor_list.append(t.unsqueeze(0))
    return torch.cat(tensor_list, dim=0).to(device)


@torch.no_grad()
def two_way_identification(recons_round, gt_images, model, preprocess,
                           feature_layer=None):
    device = gt_images.device
    preds = model(torch.stack([preprocess(r) for r in recons_round], dim=0).to(device))
    reals = model(torch.stack([preprocess(g) for g in gt_images], dim=0).to(device))
    if feature_layer is None:
        preds = preds.float().flatten(1).cpu().numpy()
        reals = reals.float().flatten(1).cpu().numpy()
    else:
        preds = preds[feature_layer].float().flatten(1).cpu().numpy()
        reals = reals[feature_layer].float().flatten(1).cpu().numpy()

    n_classes = len(gt_images)
    r = np.corrcoef(reals, preds)
    r = r[:n_classes, n_classes:]
    congruents = np.diag(r)
    success = r < congruents
    return np.mean(np.sum(success, 0)) / (n_classes - 1)


def compute_metrics(recons_grouped, gt_images, device, n_per_class=1):
    from torchvision.models.feature_extraction import create_feature_extractor

    n_recons = recons_grouped.shape[0]
    n_gt = gt_images.shape[0]
    if n_recons != n_gt:
        print(f"  [WARN] Reconstructed classes ({n_recons}) != GT classes ({n_gt}). "
              f"Using min({n_recons}, {n_gt}) for metrics.")
    n_classes = min(n_recons, n_gt)
    gt_images = gt_images[:n_classes]
    recons_grouped = recons_grouped[:n_classes]

    imsize = 256
    gt_images = transforms.Resize((imsize, imsize))(gt_images)
    recons_grouped = transforms.Resize((imsize, imsize))(
        recons_grouped.view(-1, *recons_grouped.shape[2:])
    ).view(n_classes, n_per_class, 3, imsize, imsize).clamp(0, 1).to(gt_images.dtype)

    results = {k: [] for k in ['PixCorr', 'SSIM', 'AlexNet(2)', 'AlexNet(5)',
                                'InceptionV3', 'CLIP', 'EffNet-B', 'SwAV']}

    preprocess_pix = transforms.Resize(425, interpolation=transforms.InterpolationMode.BILINEAR)
    gt_pix = preprocess_pix(gt_images).reshape(n_classes, -1).cpu()
    gt_gray_arr = rgb2gray(
        preprocess_pix(gt_images).permute(0, 2, 3, 1).cpu().numpy())

    from torchvision.models import alexnet, AlexNet_Weights
    alex_model = create_feature_extractor(
        alexnet(weights=AlexNet_Weights.IMAGENET1K_V1),
        return_nodes=['features.4', 'features.11']
    ).to(device).eval().requires_grad_(False)
    preprocess_alex = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    from torchvision.models import inception_v3, Inception_V3_Weights
    inception_model = create_feature_extractor(
        inception_v3(weights=Inception_V3_Weights.DEFAULT), return_nodes=['avgpool']
    ).to(device).eval().requires_grad_(False)
    preprocess_inc = transforms.Compose([
        transforms.Resize(342, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    import clip
    clip_model, _ = clip.load(
        "ViT-L/14", device=device,
        download_root=os.path.join(_SHARED_PRETRAINED_ROOT, "clip"))
    preprocess_clip = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                             std=[0.26862954, 0.26130258, 0.27577711]),
    ])

    from torchvision.models import efficientnet_b1, EfficientNet_B1_Weights
    eff_model = create_feature_extractor(
        efficientnet_b1(weights=EfficientNet_B1_Weights.DEFAULT), return_nodes=['avgpool']
    ).to(device).eval().requires_grad_(False)
    preprocess_eff = transforms.Compose([
        transforms.Resize(255, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    swav_model = torch.hub.load('facebookresearch/swav:main', 'resnet50')
    swav_model = create_feature_extractor(
        swav_model, return_nodes=['avgpool']
    ).to(device).eval().requires_grad_(False)
    preprocess_swav = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    gt_eff = eff_model(preprocess_eff(gt_images))['avgpool'].reshape(n_classes, -1).cpu().numpy()
    gt_swav = swav_model(preprocess_swav(gt_images))['avgpool'].reshape(n_classes, -1).cpu().numpy()

    print(f"\nRunning {n_per_class} evaluation rounds ({n_classes} classes per round)...")
    for j in range(n_per_class):
        recons_j = recons_grouped[:, j]

        rec_pix = preprocess_pix(recons_j).reshape(n_classes, -1).cpu()
        pix_scores = [np.corrcoef(gt_pix[i].numpy(), rec_pix[i].numpy())[0][1]
                      for i in range(n_classes)]
        results['PixCorr'].append(np.mean(pix_scores))

        rec_gray = rgb2gray(preprocess_pix(recons_j).permute(0, 2, 3, 1).cpu().numpy())
        ssim_scores = [ssim_func(rec_gray[i], gt_gray_arr[i],
                                 multichannel=True, gaussian_weights=True,
                                 sigma=1.5, use_sample_covariance=False, data_range=1.0)
                       for i in range(n_classes)]
        results['SSIM'].append(np.mean(ssim_scores))

        results['AlexNet(2)'].append(two_way_identification(
            recons_j.to(device).float(), gt_images, alex_model, preprocess_alex, 'features.4'))
        results['AlexNet(5)'].append(two_way_identification(
            recons_j.to(device).float(), gt_images, alex_model, preprocess_alex, 'features.11'))

        results['InceptionV3'].append(two_way_identification(
            recons_j, gt_images, inception_model, preprocess_inc, 'avgpool'))

        results['CLIP'].append(two_way_identification(
            recons_j, gt_images, clip_model.encode_image, preprocess_clip, None))

        fake_eff = eff_model(preprocess_eff(recons_j))['avgpool'].reshape(n_classes, -1).cpu().numpy()
        results['EffNet-B'].append(np.mean(
            [sp.spatial.distance.correlation(gt_eff[i], fake_eff[i]) for i in range(n_classes)]))

        fake_swav = swav_model(preprocess_swav(recons_j))['avgpool'].reshape(n_classes, -1).cpu().numpy()
        results['SwAV'].append(np.mean(
            [sp.spatial.distance.correlation(gt_swav[i], fake_swav[i]) for i in range(n_classes)]))

        print(f"  Round {j+1}/{n_per_class}: " +
              "  ".join(f"{k}={results[k][-1]:.4f}" for k in results))

    del alex_model, inception_model, clip_model, eff_model, swav_model
    torch.cuda.empty_cache()

    final = {k: np.mean(v) for k, v in results.items()}
    return final, {k: np.std(v) for k, v in results.items()}


def main():
    parser = argparse.ArgumentParser(description='BHA: EEG-to-Image Reconstruction Evaluation')
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--img_directory_test', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--encoder_path', type=str, required=True)
    parser.add_argument('--prior_path', type=str, default='',
                        help='Path to prior checkpoint. Required unless --direct_align_proj.')
    parser.add_argument('--subject', type=str, default='sub-08')
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--num_gen_per_class', type=int, default=10)
    parser.add_argument('--prior_steps', type=int, default=50)
    parser.add_argument('--guidance_scale', type=float, default=5.0)
    parser.add_argument('--sdxl_steps', type=int, default=4)
    parser.add_argument('--prior_dropout', type=float, default=0.1)
    parser.add_argument('--gpu', type=str, default='cuda:0')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--skip_generation', action='store_true')
    parser.add_argument('--generated_imgs_dir', type=str, default=None)

    # ── Modality ──
    parser.add_argument('--modality', type=str, default='eeg',
                        choices=['eeg', 'meg'],
                        help='Brain signal modality: eeg (63ch, 250Hz THINGS-EEG2) '
                             'or meg (271ch, 200Hz THINGS-MEG)')

    # ── Encoder architecture (must match training) ──
    parser.add_argument('--model_arch', type=str, default='atms',
                        choices=['atms', 'atms_legacy', 'atms_subject_all', 'atms_v2', 'atms_v2_subject_all', 'brainvit', 'shallownet', 'deepnet', 'eegnet', 'tsconv',
                                 'projlayer', 'convnext', 'convlstm', 'tcn', 'seanet',
                                 'brainvit_latent_moe'],
                        help='EEG encoder architecture (must match training)')
    parser.add_argument('--brainvit_k', type=int, default=16,
                        help='Number of learned resampler queries for BrainViT.')
    parser.add_argument('--brainvit_readout', type=str,
                        default='sensor_atms_canonical',
                        choices=['flatten', 'spatiotemporal_conv', 'siglip_probe',
                                 'sensor_attention_pool', 'sensor_probe',
                                 'sensor_resampler', 'sensor_atmsv2_conv',
                                 'sensor_mlp_mixer',
                                 'sensor_mlp_mixer_resampler',
                                 'sensor_deepset_multistat',
                                 'sensor_physical_anchor_query',
                                 'sensor_topomap_conv',
                                 'sensor_atms_canonical',
                                 'sensor_atms_anchor_residual',
                                 'sensor_atms_topomap_residual',
                                 'sensor_hybrid_anchor_stats',
                                 'sensor_rbf_basis', 'sensor_fourier_basis',
                                 'sensor_graph_rbf', 'sensor_graph_fourier'],
                        help='BrainViT readout used by the checkpoint.')
    parser.add_argument('--brainvit_transformer_layers', type=int, default=1,
                        help='BrainViT channel-Transformer depth used by the checkpoint.')
    parser.add_argument('--brainvit_train_visual_probability', type=float,
                        default=0.5,
                        help='BrainViT channel-subset probability used at training; '
                             'stored here to reconstruct the checkpoint architecture.')
    parser.add_argument('--latent_moe_expert', type=str, default='openclip',
                        choices=['openclip', 'dinov2l', 'mae', 'dfn'],
                        help='Brain expert exposed by a BrainViT LatentMoE checkpoint. '
                             'High-level IP-Adapter reconstruction requires openclip.')
    parser.add_argument('--features_path', type=str, default='',
                        help='OpenCLIP feature-cache directory used by the test dataset. '
                             'Set this to the deterministic IP-Adapter-compatible cache.')

    # ── Prior type / architecture selection ──
    parser.add_argument('--prior_type', type=str, default='bridge',
                        choices=['diffusion', 'bridge', 'cascade_bridge'],
                        help='Prior type used for training')
    parser.add_argument('--prior_arch', type=str, default='mlp_small',
                        choices=['mlp_small', 'mlp_wide', 'concat', 'dit', 'crossattn', 'hybrid'],
                        help='Prior network architecture (must match training)')
    parser.add_argument('--use_ema', action='store_true',
                        help='Load EMA weights for prior (must match training)')
    parser.add_argument('--ema_decay', type=float, default=0.999)

    # ── Embedding-level averaging at inference (Method B) ──
    parser.add_argument('--eval_embed_avg', type=int, default=1,
                        help='Number of augmented forward passes whose embeddings are '
                             'mean-pooled at inference (default 1 = off). When > 1, each '
                             'pass adds Gaussian noise of std --eval_aug_noise_std to the '
                             'test EEG before encoding; averaging in feature space provides '
                             'a Jensen-inequality improvement over signal-level averaging. '
                             'Typical values: 8–32 (higher = better quality, more GPU time).')
    parser.add_argument('--eval_aug_noise_std', type=float, default=0.05,
                        help='Std of zero-mean Gaussian noise added to each augmented EEG '
                             'copy during embedding-level averaging (default 0.05). '
                             'Should be ≤ the training augment_noise_std so each view '
                             'stays in-distribution.')
    parser.add_argument('--eval_group_size', type=int, default=0,
                        help='Enable proper multi-trial embedding averaging (default 0 = off, '
                             'uses current signal-level pre-average: 80 trials for EEG, 12 for MEG). '
                             'When > 0, loads raw test trials directly, groups them into '
                             'non-overlapping groups of this size, computes a per-group mean, '
                             'encodes each group separately, then averages all resulting '
                             'embeddings (E[f(x_group)] >= f(E[x])). '
                             'EEG recommended: 1 (80 encodes), 4 (20 groups), 8 (10 groups). '
                             'MEG recommended: 1 (12 encodes), 3 (4 groups), 4 (3 groups). '
                             'Mutually exclusive with --eval_embed_avg > 1 (set that to 1).')

    # Bridge-specific hyperparameters (must match training)
    parser.add_argument('--bridge_interval', type=int, default=1000)
    parser.add_argument('--bridge_beta_max', type=float, default=20.0)
    parser.add_argument('--bridge_ot_ode', action='store_true')
    parser.add_argument('--x1_noise_std', type=float, default=0.0,
                        help='Gaussian noise std for bridge source x1 decoupling (must match training)')
    parser.add_argument('--bidirectional', action='store_true',
                        help='Bridge was trained bidirectionally (must match training)')
    parser.add_argument('--cycle_weight', type=float, default=0.0,
                        help='Cycle weight used during training (for checkpoint compat)')
    parser.add_argument('--cycle_steps', type=int, default=10,
                        help='Cycle steps used during training (for checkpoint compat)')
    parser.add_argument('--backward_weight', type=float, default=0.1,
                        help='Backward loss weight used during training (for checkpoint compat)')
    parser.add_argument('--prior_align_image_proj', action='store_true',
                        help='Bridge was trained in IP-Adapter token space (must match training). '
                             'The bridge output is reshaped to (num_tokens, cross_attn_dim) and '
                             'fed directly to SDXL, bypassing the built-in image_proj.')
    parser.add_argument('--direct_align_proj', action='store_true',
                        help='Encoder was trained with loss_type=direct_align_proj: '
                             'output is 8192-d, directly matching IP-Adapter token space '
                             '(4×2048). No prior is needed — encoder output is reshaped to '
                             '(4, 2048) tokens and fed directly to SDXL. '
                             'Retrieval metrics are skipped.')
    parser.add_argument('--encoder_only', action='store_true',
                        help='Skip the prior entirely and feed the encoder output '
                             '(bottleneck_dim-d, e.g. 1024-d CLIP space) through the '
                             'IP-Adapter built-in image_proj → SDXL. '
                             'No prior_path is required. '
                             'Equivalent to using the encoder as a zero-shot baseline.')
    parser.add_argument('--bottleneck_dim', type=int, default=1024,
                        help='Encoder output dimension (must match training). '
                             'Default 1024.  Set to 8192 for direct_align_proj.')
    parser.add_argument('--ip_adapter_path', type=str, default='',
                        help='Path to ip-adapter_sdxl_vit-h.safetensors. '
                             'Required when --prior_align_image_proj is set.')

    # Cascade bridge specific arguments
    parser.add_argument('--diffusion_prior_path', type=str, default=None,
                        help='Path to the Stage 1 diffusion prior checkpoint '
                             '(required when prior_type=cascade_bridge)')
    parser.add_argument('--cascade_bridge_guidance_scale', type=float, default=1.0,
                        help='CFG weight for the bridge refinement stage '
                             '(1.0 = no CFG; only used when prior_type=cascade_bridge)')

    # Time window (must match training)
    parser.add_argument('--eeg_time_window', type=int, nargs=2, default=[0, 250],
                        metavar=('T_START', 'T_END'),
                        help='EEG/MEG time window [start, end) in samples (default: 0 250). '
                             'Must match the value used during training. '
                             'EEG: 250 samples (1 s at 250 Hz). '
                             'MEG: 201 samples (1 s at 200 Hz).')

    # Channel selection (must match training)
    parser.add_argument('--use_visual_channels', action='store_true',
                        help='Use only 17 posterior visual channels (must match training)')
    parser.add_argument('--use_film', action='store_true',
                        help='Reconstruct encoder as ATMSwithFiLM / ATMSv2withFiLM '
                             '(must match the --use_film flag used during training)')
    parser.add_argument('--film_hidden', type=int, default=128,
                        help='FiLM generator hidden width (must match training, default 128)')
    parser.add_argument('--use_hypernetwork', action='store_true',
                        help='Reconstruct encoder with HyperNetwork subject adaptation '
                             '(must match the --use_hypernetwork flag used during training).')
    parser.add_argument('--hypernet_rank', type=int, default=4,
                        help='HyperNetwork LoRA rank (must match training, default 4)')
    parser.add_argument('--hypernet_hidden', type=int, default=256,
                        help='HyperNetwork hidden dim (must match training, default 256)')
    parser.add_argument('--hypernet_scale', type=float, default=1.0,
                        help='HyperNetwork LoRA scaling factor (must match training, default 1.0)')
    parser.add_argument('--hypernet_support_k', type=int, default=16,
                        help='Number of support trials for HyperNetwork (default 16).')

    # Brain encoder fusion (must match training)
    parser.add_argument('--brain_encoders', type=str, default='',
                        help='Comma-separated arch:checkpoint_path pairs for multi-encoder '
                             'fusion. When set, builds a BrainEncoderFusion model and loads '
                             'the fusion projector from --encoder_path.')
    parser.add_argument('--brain_fusion_arch', type=str, default='sum',
                        choices=['sum', 'gated', 'attention', 'concat_mlp', 'bilinear'],
                        help='Brain encoder fusion strategy (must match training).')
    parser.add_argument('--brain_fusion_proj_depth', type=int, default=1,
                        help='Per-encoder projector depth in brain fusion (must match training).')
    parser.add_argument('--brain_fusion_refine_depth', type=int, default=1,
                        help='Post-fusion residual MLP depth (must match training).')
    parser.add_argument('--brain_fusion_unfreeze', action='store_true',
                        help='Encoders were unfrozen during training — load their '
                             'fine-tuned weights from the checkpoint.')

    # Optional fine-tuned ip_proj + attn_adapter
    parser.add_argument('--finetuned_ip_proj_path', type=str, default=None,
                        help='Path to a fine-tuned ip_proj checkpoint (.pt).')
    parser.add_argument('--finetuned_attn_adapter_path', type=str, default=None,
                        help='Path to a fine-tuned attn_adapter checkpoint (.pt). '
                             'When set alongside ip_proj, custom IP-Adapter cross-attention '
                             'processors replace the pretrained ones.')
    parser.add_argument('--ip_inject_mode', type=str, default='added_cond',
                        choices=['added_cond', 'cross_attn'],
                        help=(
                            'How fine-tuned IP tokens are injected into the UNet.  '
                            'added_cond: legacy path via added_cond_kwargs.  '
                            'cross_attn: Brain-HIVE style via cross_attention_kwargs.'
                        ))

    # Stage comparison: also evaluate encoder-only (Stage 1) reconstruction
    parser.add_argument('--eval_encoder_recon', action='store_true',
                        help='Also generate and evaluate images from encoder output '
                             'directly (Stage 1, no prior), then print a comparison '
                             'table showing the delta between Stage 1 and Stage 2.')

    # Reconstruction ceiling: feed the real projected OpenCLIP ViT-H-14 global
    # image feature directly into IP-Adapter.  This is the 1024-d encode_image()
    # output, not the transformer's unprojected 1280-d CLS hidden state.
    parser.add_argument('--show_reconst_ceiling', action='store_true',
                        help='Also generate images from the real GT ViT-H-14 global image feature '
                             'fed directly into IP-Adapter (bypassing EEG entirely). '
                             'This provides an empirical upper bound on reconstruction '
                             'quality achievable by the IP-Adapter + SDXL stack, and is '
                             'shown as a "Ceiling" column in the stage comparison table.')

    # Patch token enhancement (must match training when --patch_enhance was set)
    parser.add_argument('--patch_enhance', action='store_true')
    parser.add_argument('--patch_pool_mode', type=str, default='mean',
                        choices=['mean', 'multi_stat', 'full_seq'])
    parser.add_argument('--patch_proj_path', type=str, default='',
                        help='Full pre-trained patch pipeline state_dict '
                             '(projection + adapter).  Used when '
                             '--fine_tuned_proj_path / --fine_tuned_adapter_path '
                             'are not set.')
    parser.add_argument('--fine_tuned_proj_path', type=str, default='',
                        help='Pre-trained image-side MLP+LN projection weights '
                             '(stat_proj / patch_proj / gate keys).  When set '
                             'alongside --fine_tuned_adapter_path the two '
                             'checkpoints are merged: projection keys from this '
                             'file, residual-MLP keys from the adapter file.')
    parser.add_argument('--fine_tuned_adapter_path', type=str, default='',
                        help='Pre-trained residual-MLP adapter weights '
                             '(mlp_w1 / mlp_w2 / norm keys).  Can also be a '
                             'full pipeline checkpoint when used alone.')
    parser.add_argument('--patch_token_dim', type=int, default=1280)
    parser.add_argument('--patch_enhance_hidden', type=int, default=1024)

    args = parser.parse_args()

    if not args.direct_align_proj and not args.encoder_only and not args.prior_path:
        parser.error("--prior_path is required unless --direct_align_proj or --encoder_only is set.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.gpu if torch.cuda.is_available() else 'cpu')
    sub = args.subject

    _is_meg = (args.modality == 'meg')

    if _is_meg and args.use_visual_channels:
        print("[MEG] Overriding use_visual_channels → False (not applicable to MEG).")
        args.use_visual_channels = False

    # --- Load test data ---
    print("Loading test dataset...")
    _DatasetClass = MEGDataset if _is_meg else EEGDataset
    _ds_kwargs = dict(subjects=[sub], train=False,
                      img_directory_test=args.img_directory_test,
                      use_patch_enhance=args.patch_enhance,
                      patch_pool_mode=args.patch_pool_mode)
    if args.features_path:
        _ds_kwargs['features_path'] = args.features_path
    test_dataset = _DatasetClass(args.data_path, **_ds_kwargs)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                             shuffle=False, num_workers=0)

    texts = load_test_texts(args.img_directory_test)

    if _is_meg:
        num_channels = 271
        channel_indices = None
    elif args.use_visual_channels:
        num_channels = NUM_VISUAL_CHANNELS
        channel_indices = VISUAL_CHANNEL_INDICES
    else:
        num_channels = 63
        channel_indices = None

    # Collect GT image CLIP features for retrieval (always, regardless of skip_generation)
    print("Collecting GT image CLIP features for retrieval...")
    img_feats_gt = collect_gt_image_features(test_loader)  # (N, D) CPU
    print(f"  GT image features shape: {img_feats_gt.shape}")

    # Keep a pristine copy of the projected ViT-H-14 global image features for use as the
    # reconstruction ceiling: real GT embedding → IP-Adapter → SDXL.
    # Must be saved before any PatchTokenProjector / ResidualMLPAdapter
    # transforms that may alter img_feats_gt below.
    img_feats_gt_raw = img_feats_gt.clone()

    # Apply PatchTokenProjector to gallery when patch_enhance is active.
    # The projector was trained jointly with the encoder to map mean-pooled
    # patch tokens to a 1024-d enhancement added to the global feature.  Using
    # the same enhancement here keeps the train/eval spaces consistent.
    if args.patch_enhance:
        _patch_feats = getattr(test_dataset, 'img_patch_features', None)

        # Resolve the patch-enhance module checkpoint.
        # Priority: fine_tuned_proj_path > patch_proj_path (encoder-trained)
        _ft_proj   = getattr(args, 'fine_tuned_proj_path', '') or ''
        _ft_adapt  = getattr(args, 'fine_tuned_adapter_path', '') or ''
        _proj_path = args.patch_proj_path or ''
        _enhance_ckpt = (
            _ft_proj   if _ft_proj   and os.path.isfile(_ft_proj)   else
            _proj_path if _proj_path and os.path.isfile(_proj_path) else None
        )
        _adapter_ckpt = _ft_adapt if _ft_adapt and os.path.isfile(_ft_adapt) else None

        if _enhance_ckpt is None:
            print("[WARN] --patch_enhance set but no valid patch-enhance checkpoint found. "
                  "Gallery enhancement skipped.")
        elif _patch_feats is None:
            print("[WARN] --patch_enhance set but test patch features not loaded. "
                  "Gallery enhancement skipped.")
        else:
            from bha.models.encoders.atms import build_patch_projector, ResidualMLPAdapter

            # Stage 1: patch-enhance module
            _enhance = build_patch_projector(
                pool_mode=args.patch_pool_mode,
                patch_dim=args.patch_token_dim,
                out_dim=1024,
                hidden_dim=args.patch_enhance_hidden,
            )
            _enhance.load_state_dict(
                torch.load(_enhance_ckpt, map_location='cpu', weights_only=False))
            _enhance.eval()
            print(f"[PatchEnhance] Stage-1 enhance module: {os.path.basename(_enhance_ckpt)}")

            # Stage 2: ResidualMLPAdapter (optional — only when fine-tuned adapter provided)
            _res_adapter = None
            if _adapter_ckpt is not None:
                _adapter_sd = torch.load(_adapter_ckpt, map_location='cpu',
                                         weights_only=False)
                # Infer architecture from checkpoint
                _hs = _adapter_sd['layers.0.norm.weight'].shape[0]
                _is = _adapter_sd['layers.0.w1.weight'].shape[0]
                _nl = sum(1 for k in _adapter_sd if k.endswith('norm.weight'))
                _res_adapter = ResidualMLPAdapter(
                    hidden_size=_hs, intermediate_size=_is, num_layers=_nl)
                _res_adapter.load_state_dict(_adapter_sd)
                _res_adapter.eval()
                print(f"[PatchEnhance] Stage-2 adapter: {os.path.basename(_adapter_ckpt)}  "
                      f"(hidden={_hs}, intermediate={_is}, layers={_nl})")
            else:
                print("[PatchEnhance] Stage-2 adapter: not loaded (enhance-only mode)")

            with torch.no_grad():
                # Stage 1: (global feature, patches) → enhanced (L2-normalised)
                img_feats_gt = _enhance(img_feats_gt.float(), _patch_feats.float())
                # Stage 2: enhanced → adapted global-feature space for IP-Adapter
                if _res_adapter is not None:
                    img_feats_gt = _res_adapter(img_feats_gt)
            print(f"[PatchEnhance] Gallery enhanced: {img_feats_gt.shape} "
                  f"(mode={args.patch_pool_mode})")

    # Retrieval metrics storage (populated during generation if not skipped)
    eeg_features_test = None
    all_h_cpu = None
    gen_dir_enc = None      # populated when --eval_encoder_recon is set
    gen_dir_ceiling = None  # populated when --show_reconst_ceiling is set

    if not args.skip_generation:
        # --- Load encoder ---
        _use_brain_fusion_eval = bool(getattr(args, 'brain_encoders', ''))
        if _use_brain_fusion_eval and args.use_visual_channels:
            _full_ch = 271 if _is_meg else 63
            print(f"[BrainFusion] Overriding use_visual_channels → False "
                  f"(encoders may need all {_full_ch} channels).")
            args.use_visual_channels = False
            num_channels = _full_ch
            channel_indices = None

        if _use_brain_fusion_eval:
            from bha.models.encoders.atms import build_brain_encoder_fusion
            print(f"Loading BrainEncoderFusion (channels={num_channels})...")
            eeg_model = build_brain_encoder_fusion(
                brain_encoders_str=args.brain_encoders,
                fusion_arch=args.brain_fusion_arch,
                out_dim=1024,
                proj_depth=args.brain_fusion_proj_depth,
                refine_depth=args.brain_fusion_refine_depth,
                num_channels=num_channels,
                eeg_time_window=args.eeg_time_window,
                bottleneck_dim=args.bottleneck_dim,
                unfreeze=False,
                device=device,
            )
            _bf_ckpt = torch.load(args.encoder_path, map_location=device, weights_only=False)
            eeg_model.fusion_proj.load_state_dict(_bf_ckpt['fusion_proj'])
            eeg_model.logit_scale.data.copy_(_bf_ckpt['logit_scale'])
            if _bf_ckpt.get('unfreeze') and 'encoders' in _bf_ckpt:
                eeg_model.encoders.load_state_dict(_bf_ckpt['encoders'])
                print(f"  Encoder weights loaded (unfrozen training checkpoint)")
            print(f"  Fusion projector loaded from: {args.encoder_path}")
            eeg_model = eeg_model.to(device)
            eeg_model.eval()
        elif args.model_arch == 'brainvit_latent_moe':
            from collections import OrderedDict
            from bha.models.retrieval.group_moe import (
                BrainViTLatentMoE,
                BrainViTLatentMoEExpertEncoder,
                DEFAULT_EXPERT_DIMS,
                within_subject_one_based_ids_from_config,
            )
            if args.latent_moe_expert != 'openclip' and args.encoder_only:
                raise ValueError(
                    "IP-Adapter encoder-only reconstruction requires the native "
                    "OpenCLIP expert; use --latent_moe_expert openclip."
                )
            payload = torch.load(
                args.encoder_path, map_location='cpu', weights_only=False)
            if not isinstance(payload, dict) or 'model' not in payload:
                raise ValueError(
                    "brainvit_latent_moe expects a checkpoint containing model/config"
                )
            checkpoint_config = payload.get('config', {})
            configured_experts = checkpoint_config.get('experts', DEFAULT_EXPERT_DIMS)
            expert_dims = OrderedDict(
                (name, int(dim)) for name, dim in configured_experts.items())
            latent_moe = BrainViTLatentMoE(
                expert_dims=expert_dims,
                head_rank=int(checkpoint_config.get('head_rank', 256)),
                head_architecture=checkpoint_config.get(
                    'head_architecture', 'factorized'),
                num_channels=num_channels,
                num_queries=int(checkpoint_config.get('num_queries', 16)),
                transformer_layers=int(
                    checkpoint_config.get('transformer_layers', 1)),
                electrode_position_encoding=str(
                    checkpoint_config.get(
                        'electrode_position_encoding', 'learned_id'
                    )
                ),
                brainvit_readout=str(
                    checkpoint_config.get('brainvit_readout', 'flatten')
                ),
                temporal_position_encoding=str(
                    checkpoint_config.get(
                        'temporal_position_encoding', 'learned_linear'
                    )
                ),
                use_visual_adapters=bool(
                    checkpoint_config.get('visual_adapters', False)),
                visual_adapter_rank=int(
                    checkpoint_config.get('visual_adapter_rank', 512)),
                visual_adapter_gamma_init=float(
                    checkpoint_config.get('visual_adapter_gamma_init', 0.1)),
                shared_fusion_expert=bool(
                    checkpoint_config.get('shared_fusion_expert', False)),
                shared_expert_rank=int(
                    checkpoint_config.get('shared_expert_rank', 256)),
                shared_expert_gate_init=float(
                    checkpoint_config.get('shared_expert_gate_init', 0.01)),
                shared_router_init_weight=float(
                    checkpoint_config.get('shared_router_init_weight', 0.5)),
                shared_fusion_arch=str(
                    checkpoint_config.get('shared_fusion_arch', 'sum')),
                shared_fusion_hidden_dim=int(
                    checkpoint_config.get('shared_fusion_hidden_dim', 1024)),
                shared_fusion_proj_depth=int(
                    checkpoint_config.get('shared_fusion_proj_depth', 1)),
                shared_fusion_refine_depth=int(
                    checkpoint_config.get('shared_fusion_refine_depth', 1)),
                retrieval_private_adapter=bool(
                    checkpoint_config.get('retrieval_private_adapter', False)),
                retrieval_private_rank=int(
                    checkpoint_config.get('retrieval_private_rank', 512)),
                retrieval_private_depth=int(
                    checkpoint_config.get('retrieval_private_depth', 2)),
                retrieval_private_gate_init=float(
                    checkpoint_config.get('retrieval_private_gate_init', 0.01)),
                detach_native_for_retrieval=bool(
                    checkpoint_config.get('detach_native_for_retrieval', False)),
                always_on_shared_expert=bool(
                    checkpoint_config.get('always_on_shared_expert', False)),
                specific_residual_gate_init=float(
                    checkpoint_config.get('specific_residual_gate_init', 0.5)),
                additive_gate_init=float(
                    checkpoint_config.get('additive_gate_init', 0.5)),
                grouped_soft_experts=bool(
                    checkpoint_config.get('grouped_soft_experts', False)),
                grouped_num_experts=int(
                    checkpoint_config.get('grouped_num_experts', 4)),
                grouped_expert_rank=int(
                    checkpoint_config.get('grouped_expert_rank', 64)),
                grouped_router_hidden_dim=int(
                    checkpoint_config.get('grouped_router_hidden_dim', 256)),
                grouped_router_epsilon=float(
                    checkpoint_config.get('grouped_router_epsilon', 0.02)),
                grouped_residual_gate_init=float(
                    checkpoint_config.get('grouped_residual_gate_init', 0.0)),
                grouped_residual_dropout=float(
                    checkpoint_config.get('grouped_residual_dropout', 0.1)),
                within_subject_one_based_ids=(
                    within_subject_one_based_ids_from_config(checkpoint_config)
                ),
            )
            if latent_moe.grouped_soft_experts_enabled:
                latent_moe.set_grouped_router_runtime(
                    temperature=float(
                        checkpoint_config.get('router_temperature_end', 1.0)),
                    force_uniform=False,
                )
            latent_moe.load_state_dict(payload['model'], strict=True)
            eeg_model = BrainViTLatentMoEExpertEncoder(
                latent_moe, expert_name=args.latent_moe_expert)
            eeg_model = eeg_model.to(device).eval()
            print(
                f"Loaded BrainViT LatentMoE expert={args.latent_moe_expert} "
                f"from epoch={payload.get('epoch', 'unknown')}"
            )
        else:
            adapt_tag = ""
            if args.use_film:
                adapt_tag = f" + FiLM(hidden={args.film_hidden})"
            elif args.use_hypernetwork:
                adapt_tag = (f" + HyperNet(rank={args.hypernet_rank}, "
                             f"hidden={args.hypernet_hidden}, scale={args.hypernet_scale})")
            _enc_dim = args.bottleneck_dim
            if args.direct_align_proj and _enc_dim != 8192:
                print(f"[direct_align_proj] Overriding bottleneck_dim {_enc_dim} → 8192")
                _enc_dim = 8192
            print(f"Loading {args.model_arch}{adapt_tag} encoder "
                  f"(channels={num_channels}, output_dim={_enc_dim})...")
            _encoder_specific_kwargs = {}
            if args.model_arch == 'brainvit':
                _encoder_specific_kwargs = {
                    'num_queries': args.brainvit_k,
                    'readout_type': args.brainvit_readout,
                    'transformer_layers': args.brainvit_transformer_layers,
                    # Training-time channel subsampling must be disabled for
                    # deterministic evaluation (and is invalid when the
                    # evaluation model itself is constructed with 17 inputs).
                    'train_visual_probability': 0.0,
                }
            eeg_model = build_encoder(
                args.model_arch,
                num_channels=num_channels,
                use_film=args.use_film,
                film_hidden=args.film_hidden,
                use_hypernetwork=args.use_hypernetwork,
                hypernet_rank=args.hypernet_rank,
                hypernet_hidden=args.hypernet_hidden,
                hypernet_scale=args.hypernet_scale,
                eeg_time_window=args.eeg_time_window,
                num_latents=_enc_dim,
                **_encoder_specific_kwargs,
            )
            eeg_model.load_state_dict(torch.load(args.encoder_path, map_location=device))
            eeg_model = eeg_model.to(device)
            eeg_model.eval()

        # --- HyperNetwork: pre-compute LoRA from support set ---
        _lora_pairs = None
        if args.use_hypernetwork:
            from bha.models.encoders.lora_encoder import load_test_support_set
            support_k = getattr(args, 'hypernet_support_k', 16)
            print(f"[HyperNet] Loading support set for {sub} (k={support_k})...")
            support_eeg = load_test_support_set(
                args.data_path, sub, device,
                support_k=support_k,
                channel_indices=channel_indices,
            )
            subject_id = extract_id_from_string(sub)
            _sid = torch.tensor([subject_id], dtype=torch.long, device=device)
            with torch.no_grad():
                _lora_pairs = eeg_model.hypernet(
                    support_eeg.unsqueeze(0), _sid,
                )
            _lora_pairs = [(A.detach(), B.detach()) for A, B in _lora_pairs]

        # --- Extract EEG/MEG features ---
        _n_test_trials = 12 if _is_meg else 80
        if args.eval_group_size > 0:
            n_groups = _n_test_trials // args.eval_group_size
            print(f"Extracting {args.modality.upper()} features [multi-trial embed avg: "
                  f"group_size={args.eval_group_size}, "
                  f"n_groups={n_groups} per class]...")
            eeg_features_test = extract_eeg_features_multi_trial(
                sub, eeg_model, args.data_path, device,
                channel_indices=channel_indices,
                group_size=args.eval_group_size,
                batch_size=args.batch_size,
                lora_pairs=_lora_pairs,
                modality=args.modality,
            )
        else:
            avg_desc = (f"TTA × {args.eval_embed_avg} (noise_std={args.eval_aug_noise_std})"
                        if args.eval_embed_avg > 1 else f"single-pass (signal-level {_n_test_trials}-avg)")
            print(f"Extracting {args.modality.upper()} features [{avg_desc}]...")
            eeg_features_test = extract_eeg_features(
                sub, eeg_model, test_loader, device,
                channel_indices=channel_indices,
                eval_embed_avg=args.eval_embed_avg,
                eval_aug_noise_std=args.eval_aug_noise_std,
                lora_pairs=_lora_pairs,
            )
        print(f"  EEG features shape: {eeg_features_test.shape}")
        del eeg_model
        torch.cuda.empty_cache()

        # ── direct_align_proj: encoder → tokens → SDXL (no prior) ────────
        if args.direct_align_proj:
            print("\n" + "=" * 60)
            print("  direct_align_proj: encoder output → IP tokens → SDXL")
            print(f"  Reshaping ({eeg_features_test.shape[-1]}-d) → (4, 2048) tokens")
            print("=" * 60)

            gen_dir = os.path.join(args.output_dir, 'generated_imgs', sub)
            if os.path.exists(gen_dir):
                shutil.rmtree(gen_dir)
            os.makedirs(gen_dir)

            generator = Generator4Embeds(
                num_inference_steps=args.sdxl_steps, device=str(device),
                inject_mode=args.ip_inject_mode, seed=args.seed)

            n_samples = len(eeg_features_test)
            all_h_tokens = eeg_features_test.view(n_samples, 4, 2048).cpu()
            all_h_cpu = eeg_features_test.cpu()

            noise_gen = generator.new_noise_generator()
            for j in range(args.num_gen_per_class):
                print(f"SDXL rendering round {j+1}/{args.num_gen_per_class} "
                      f"(batch_size=50)...")
                for batch_start in tqdm(range(0, n_samples, 50),
                                        desc="SDXL batches"):
                    batch_end = min(batch_start + 50, n_samples)
                    tok_batch = all_h_tokens[batch_start:batch_end].to(
                        dtype=torch.float16)
                    images = generator.generate_batch_with_tokens(tok_batch, generator=noise_gen)
                    for i, image in enumerate(images):
                        k = batch_start + i
                        text_label = texts[k] if k < len(texts) else f"class_{k}"
                        path = os.path.join(gen_dir, text_label, f'{j}.png')
                        os.makedirs(os.path.dirname(path), exist_ok=True)
                        image.save(path)

            del generator
            torch.cuda.empty_cache()

            # Skip retrieval (encoder dim=8192 ≠ gallery dim=1024)
            print("\n" + "=" * 52)
            print(f"RETRIEVAL METRICS  [direct_align_proj — SKIPPED]")
            print("  (encoder outputs 8192-d IP tokens, not 1024-d CLIP)")
            print("=" * 52)
            enc_fwd = enc_bwd = pri_fwd = pri_bwd = {}

            # Jump to reconstruction metrics
            print("\nLoading images for metric computation...")
            recons_grouped, n_per_class = load_generated_images_grouped(gen_dir, device)
            gt_images = load_gt_images_as_tensor(args.img_directory_test, device)
            print(f"  Reconstructed: {recons_grouped.shape}  (classes, images_per_class, C, H, W)")
            print(f"  Ground truth:  {gt_images.shape}  (classes, C, H, W)")

            print("\n" + "=" * 50)
            print(f"Computing Reconstruction Metrics ({n_per_class} rounds x "
                  f"{gt_images.shape[0]} classes)")
            print("=" * 50)
            metrics, stds = compute_metrics(
                recons_grouped, gt_images, device, n_per_class=n_per_class)

            print("\n" + "=" * 50)
            print(f"RECONSTRUCTION METRICS SUMMARY  [direct_align_proj]")
            print("=" * 50)
            df = pd.DataFrame({
                "Metric": list(metrics.keys()),
                "Mean": [f"{v:.4f}" for v in metrics.values()],
                "Std": [f"{stds[k]:.4f}" for k in metrics.keys()],
            })
            print(df.to_string(index=False))
            print("=" * 50)

            csv_path = os.path.join(args.output_dir,
                                    f'reconstruction_metrics_{sub}.csv')
            df.to_csv(csv_path, sep='\t', index=False)
            print(f"\nMetrics saved to: {csv_path}")

            print(f"\n{'=' * 60}")
            print(f"  Benchmark Complete!  [direct_align_proj — encoder-only]")
            print(f"{'=' * 60}")
            print(f"  Results saved to: {args.output_dir}")
            print(f"  Metrics file:     {csv_path}")
            print(f"  Generated images: {gen_dir}")
            print(f"{'=' * 60}")
            return

        # ── encoder_only: encoder → image_proj → SDXL (no prior) ─────────
        if args.encoder_only:
            print("\n" + "=" * 60)
            print("  encoder_only: encoder output → IP-Adapter image_proj → SDXL")
            print(f"  Encoder dim: {eeg_features_test.shape[-1]}-d")
            print("=" * 60)

            if eeg_features_test.shape == img_feats_gt_raw.shape:
                prediction = eeg_features_test.float()
                target = img_feats_gt_raw.float()
                prediction_normalized = F.normalize(prediction, dim=-1)
                target_normalized = F.normalize(target, dim=-1)
                prediction_gram = prediction_normalized @ prediction_normalized.T
                target_gram = target_normalized @ target_normalized.T
                upper = torch.triu_indices(
                    prediction_gram.shape[0], prediction_gram.shape[1], offset=1
                )
                gram_prediction_values = prediction_gram[upper[0], upper[1]]
                gram_target_values = target_gram[upper[0], upper[1]]
                gram_correlation = torch.corrcoef(
                    torch.stack([gram_prediction_values, gram_target_values])
                )[0, 1]
                interface_metrics = {
                    'mse_to_native': float(F.mse_loss(prediction, target)),
                    'paired_cosine_to_native': float(
                        F.cosine_similarity(prediction, target, dim=-1).mean()
                    ),
                    'prediction_norm': float(prediction.norm(dim=-1).mean()),
                    'native_target_norm': float(target.norm(dim=-1).mean()),
                    'prediction_dimension_std': float(
                        prediction.std(dim=0).mean()
                    ),
                    'native_dimension_std': float(target.std(dim=0).mean()),
                    'normalized_gram_correlation': float(gram_correlation),
                    'normalized_gram_mse': float(
                        F.mse_loss(prediction_gram, target_gram)
                    ),
                }
                interface_path = os.path.join(
                    args.output_dir, 'openclip_interface_metrics.json'
                )
                with open(interface_path, 'w', encoding='utf-8') as handle:
                    json.dump(interface_metrics, handle, indent=2)
                    handle.write('\n')
                print(f"  OpenCLIP interface: {interface_metrics}")
                print(f"  Interface metrics saved to: {interface_path}")

            generator = Generator4Embeds(
                num_inference_steps=args.sdxl_steps, device=str(device),
                inject_mode=args.ip_inject_mode, seed=args.seed)

            gen_dir, all_h_cpu = generate_images(
                eeg_features_test, pipe=None, generator=generator, texts=texts,
                output_dir=args.output_dir, sub=sub,
                num_gen_per_class=args.num_gen_per_class,
                prior_steps=0,
                guidance_scale=0.0,
                device=device,
                encoder_only=True,
            )

            del generator
            torch.cuda.empty_cache()

            print("\nComputing retrieval metrics...")
            enc_fwd, enc_bwd = compute_retrieval_metrics(
                eeg_features_test, img_feats_gt)

            print("\nLoading images for metric computation...")
            recons_grouped, n_per_class = load_generated_images_grouped(gen_dir, device)
            gt_images = load_gt_images_as_tensor(args.img_directory_test, device)

            print("\n" + "=" * 50)
            print(f"Computing Reconstruction Metrics ({n_per_class} rounds x "
                  f"{gt_images.shape[0]} classes)")
            print("=" * 50)
            metrics, stds = compute_metrics(
                recons_grouped, gt_images, device, n_per_class=n_per_class)

            print("\n" + "=" * 50)
            print(f"RECONSTRUCTION METRICS SUMMARY  [encoder_only]")
            print("=" * 50)
            df = pd.DataFrame({
                "Metric": list(metrics.keys()),
                "Mean": [f"{v:.4f}" for v in metrics.values()],
                "Std": [f"{stds[k]:.4f}" for k in metrics.keys()],
            })
            print(df.to_string(index=False))
            print("=" * 50)

            csv_path = os.path.join(args.output_dir,
                                    f'reconstruction_metrics_{sub}.csv')
            df.to_csv(csv_path, sep='\t', index=False)
            print(f"\nMetrics saved to: {csv_path}")

            print(f"\n{'=' * 60}")
            print(f"  Benchmark Complete!  [encoder_only — no prior]")
            print(f"{'=' * 60}")
            print(f"  Results saved to: {args.output_dir}")
            print(f"  Metrics file:     {csv_path}")
            print(f"  Generated images: {gen_dir}")
            print(f"{'=' * 60}")
            return

        # --- Load prior ---
        prior_label = args.prior_type.upper()
        print(f"Loading {prior_label} Prior...")

        if args.prior_type == 'cascade_bridge':
            # ── Two-stage cascade: diffusion prior (Stage 1) + bridge (Stage 2) ──
            if args.diffusion_prior_path is None:
                raise ValueError(
                    "--diffusion_prior_path is required when prior_type=cascade_bridge. "
                    "It should point to the Stage 1 diffusion prior checkpoint."
                )
            # Build & load Stage 1 diffusion prior
            diffusion_pipe = build_prior(
                'diffusion',
                prior_arch=args.prior_arch,
                use_ema=args.use_ema,
                ema_decay=args.ema_decay,
                cond_dim=1024,
                dropout=args.prior_dropout,
                device=device,
            )
            load_prior_checkpoint(diffusion_pipe, args.diffusion_prior_path,
                                  'diffusion', device)
            print(f"  Stage 1 diffusion prior loaded from: {args.diffusion_prior_path}")

            # Build Stage 2 cascade bridge
            pipe = build_cascade_bridge(
                diffusion_pipe=diffusion_pipe,
                prior_arch=args.prior_arch,
                use_ema=args.use_ema,
                ema_decay=args.ema_decay,
                cond_dim=1024,
                dropout=args.prior_dropout,
                device=device,
                interval=args.bridge_interval,
                beta_max=args.bridge_beta_max,
                ot_ode=args.bridge_ot_ode,
                x1_noise_std=args.x1_noise_std,
                bridge_guidance_scale=args.cascade_bridge_guidance_scale,
            )
            load_cascade_checkpoint(pipe, args.prior_path, device)
            print(f"  Stage 2 cascade bridge loaded from: {args.prior_path}")

        else:
            prior_kwargs = {}
            if args.prior_type == 'bridge':
                prior_kwargs.update(
                    interval=args.bridge_interval,
                    beta_max=args.bridge_beta_max,
                    ot_ode=args.bridge_ot_ode,
                    x1_noise_std=args.x1_noise_std,
                    bidirectional=args.bidirectional,
                    cycle_weight=args.cycle_weight,
                    cycle_steps=args.cycle_steps,
                    backward_weight=args.backward_weight,
                )

            # Detect embed_dim from checkpoint when prior_align_image_proj
            _ip_proj_meta = None
            _prior_embed_dim = 1024
            if args.prior_align_image_proj:
                _ckpt_peek = torch.load(args.prior_path, map_location='cpu',
                                        weights_only=False)
                _ip_proj_meta = _ckpt_peek.get("ip_proj_meta")
                del _ckpt_peek
                if _ip_proj_meta is not None:
                    _prior_embed_dim = (_ip_proj_meta["num_tokens"]
                                        * _ip_proj_meta["cross_attn_dim"])
                    print(f"[prior_align_image_proj] Token-space bridge: "
                          f"{_ip_proj_meta['num_tokens']}×"
                          f"{_ip_proj_meta['cross_attn_dim']} = "
                          f"{_prior_embed_dim}-D")
                else:
                    raise ValueError(
                        "--prior_align_image_proj is set but the checkpoint has no "
                        "ip_proj_meta. Was the model trained with this option?")

            pipe = build_prior(
                args.prior_type,
                prior_arch=args.prior_arch,
                use_ema=args.use_ema,
                ema_decay=args.ema_decay,
                cond_dim=1024,
                embed_dim=_prior_embed_dim,
                dropout=args.prior_dropout,
                device=device,
                **prior_kwargs,
            )
            load_prior_checkpoint(pipe, args.prior_path, args.prior_type, device)

        # --- Load generator ---
        print("Loading IP-Adapter + SDXL-Turbo...")
        _attn_adapter = None
        if args.finetuned_attn_adapter_path:
            # When attn_adapter is provided, Generator4Embeds skips load_ip_adapter
            # and instead binds the fine-tuned cross-attention processors directly.
            generator = Generator4Embeds(
                num_inference_steps=args.sdxl_steps, device=str(device),
                inject_mode='cross_attn',
                attn_adapter_path=args.finetuned_attn_adapter_path,
                seed=args.seed)
        else:
            generator = Generator4Embeds(
                num_inference_steps=args.sdxl_steps, device=str(device),
                inject_mode=args.ip_inject_mode, seed=args.seed)

        # --- Load fine-tuned ip_proj (optional) ---
        _ip_proj = None
        if args.finetuned_ip_proj_path:
            from bha.training.reconstruction.ip_projection import IPProjectionModel
            print(f"Loading fine-tuned ip_proj from {args.finetuned_ip_proj_path}...")
            _ip_proj = IPProjectionModel.load(
                args.finetuned_ip_proj_path, device=str(device))
            _ip_proj.eval()
            print(f"  ip_proj: {_ip_proj.proj.in_features} → "
                  f"{_ip_proj.num_tokens}×{_ip_proj.ip_attn_dim}")

        # --- Load frozen ip_proj for prior_align_image_proj ---
        _frozen_ip_proj = None
        if args.prior_align_image_proj and _ip_proj_meta is not None:
            from bha.training.pretrain import IPTokenProjection
            _frozen_ip_proj = IPTokenProjection.from_safetensors(
                args.ip_adapter_path, device=str(device))

        # --- Generate Stage 2 images (prior output) ---
        gen_dir, all_h_cpu = generate_images(
            eeg_features_test, pipe, generator, texts,
            args.output_dir, sub,
            num_gen_per_class=args.num_gen_per_class,
            prior_steps=args.prior_steps,
            guidance_scale=args.guidance_scale,
            device=device,
            ip_proj=_ip_proj,
            ip_proj_meta=_ip_proj_meta if args.prior_align_image_proj else None,
            frozen_ip_proj=_frozen_ip_proj,
        )

        # --- Generate Stage 1 images (encoder-only, no prior) ---
        if args.eval_encoder_recon:
            gen_dir_enc = os.path.join(args.output_dir, 'generated_imgs_encoder', sub)
            print("\n" + "=" * 60)
            print("  Stage 1: Generating images from encoder output (no prior)")
            print("=" * 60)
            render_images(eeg_features_test.cpu(), generator, texts, gen_dir_enc,
                          num_gen_per_class=args.num_gen_per_class,
                          sdxl_batch_size=50,
                          ip_proj=_ip_proj, device=device,
                          label="Stage 1 (encoder)")

        # --- Generate ceiling images (real GT global image feature → IP-Adapter) ---
        gen_dir_ceiling = None
        if args.show_reconst_ceiling:
            gen_dir_ceiling = os.path.join(
                args.output_dir, 'generated_imgs_ceiling', sub)
            print("\n" + "=" * 60)
            print("  Ceiling: Generating images from real ViT-H-14 global image feature")
            print("           (GT image embedding → IP-Adapter, no EEG pipeline)")
            print("=" * 60)
            render_images(img_feats_gt_raw.cpu().float(), generator, texts,
                          gen_dir_ceiling,
                          num_gen_per_class=args.num_gen_per_class,
                          sdxl_batch_size=50,
                          ip_proj=_ip_proj, device=device,
                          label="Ceiling (GT global feature)")

        del pipe, generator, _ip_proj
        torch.cuda.empty_cache()
    else:
        gen_dir = args.generated_imgs_dir or os.path.join(args.output_dir, 'generated_imgs', sub)
        print(f"Skipping generation, using images from: {gen_dir}")

    # --- Retrieval metrics ---
    # Computed in CLIP embedding space; no image generation required.
    # Two query sets:
    #   encoder : raw EEG encoder output  vs GT image CLIP features
    #   prior   : prior's predicted image embedding vs GT image CLIP features
    TOPK = (1, 3, 5, 10)
    _has_embeds = (eeg_features_test is not None and all_h_cpu is not None)
    N_ret = img_feats_gt.shape[0]

    print("\n" + "=" * 52)
    print(f"RETRIEVAL METRICS  [prior={args.prior_type}, N={N_ret}]")
    print("=" * 52)

    if _has_embeds:
        # ── Encoder-level: EEG embed ↔ GT image CLIP ──────────────────────
        enc_fwd, enc_bwd = compute_retrieval_metrics(
            eeg_features_test, img_feats_gt, topk=TOPK)

        _col_w = 12
        _hdr = f"{'':16s}{'EEG→Image':>{_col_w}}{'Image→EEG':>{_col_w}}"
        print(f"\n  [Encoder output vs GT image features]")
        print(f"  {_hdr}")
        for k in TOPK:
            print(f"  Top-{k:<2d} (encoder) :  "
                  f"{enc_fwd[k]:>{_col_w-2}.4f}    {enc_bwd[k]:>{_col_w-2}.4f}")

        # Prior-level retrieval only when output is in CLIP space
        if args.prior_align_image_proj:
            print(f"\n  [Prior output vs GT: skipped — bridge output is in "
                  f"IP token space ({all_h_cpu.shape[-1]}-D), not CLIP space]")
            pri_fwd = pri_bwd = {}
        else:
            pri_fwd, pri_bwd = compute_retrieval_metrics(
                all_h_cpu, img_feats_gt, topk=TOPK)
            print(f"\n  [Prior output vs GT image features]")
            print(f"  {_hdr}")
            for k in TOPK:
                print(f"  Top-{k:<2d} (prior)   :  "
                      f"{pri_fwd[k]:>{_col_w-2}.4f}    {pri_bwd[k]:>{_col_w-2}.4f}")
    else:
        print("  (skipped — embeddings not available when --skip_generation is set)")
        enc_fwd = enc_bwd = pri_fwd = pri_bwd = {}

    print("=" * 52)

    # --- Load images for reconstruction metric computation ---
    print("\nLoading images for metric computation...")
    recons_grouped, n_per_class = load_generated_images_grouped(gen_dir, device)
    gt_images = load_gt_images_as_tensor(args.img_directory_test, device)
    print(f"  Reconstructed: {recons_grouped.shape}  (classes, images_per_class, C, H, W)")
    print(f"  Ground truth:  {gt_images.shape}  (classes, C, H, W)")

    # --- Compute reconstruction metrics ---
    print("\n" + "=" * 50)
    print(f"Computing Reconstruction Metrics ({n_per_class} rounds x {gt_images.shape[0]} classes)")
    print("=" * 50)
    metrics, stds = compute_metrics(recons_grouped, gt_images, device, n_per_class=n_per_class)

    # --- Print reconstruction results ---
    print("\n" + "=" * 50)
    print(f"RECONSTRUCTION METRICS SUMMARY  [prior={args.prior_type}]")
    print("=" * 50)
    df = pd.DataFrame({
        "Metric": list(metrics.keys()),
        "Mean": [f"{v:.4f}" for v in metrics.values()],
        "Std": [f"{stds[k]:.4f}" for k in metrics.keys()],
    })
    print(df.to_string(index=False))
    print("=" * 50)

    # --- Save reconstruction metrics ---
    results_path = os.path.join(args.output_dir, f'reconstruction_metrics_{sub}.csv')
    df.to_csv(results_path, sep='\t', index=False)
    print(f"\nMetrics saved to: {results_path}")

    # --- Save retrieval metrics ---
    if _has_embeds:
        rows = []
        _has_prior_ret = bool(pri_fwd)
        for k in TOPK:
            row = {
                "k": k,
                "enc_fwd_top_k": f"{enc_fwd[k]:.4f}",
                "enc_bwd_top_k": f"{enc_bwd[k]:.4f}",
            }
            if _has_prior_ret:
                row["prior_fwd_top_k"] = f"{pri_fwd[k]:.4f}"
                row["prior_bwd_top_k"] = f"{pri_bwd[k]:.4f}"
            rows.append(row)
        ret_df = pd.DataFrame(rows)
        ret_path = os.path.join(args.output_dir, f'retrieval_metrics_{sub}.csv')
        ret_df.to_csv(ret_path, sep='\t', index=False)
        print(f"Retrieval metrics saved to: {ret_path}")

    # =====================================================================
    # Stage 1 (encoder-only) reconstruction metrics + comparison table
    # =====================================================================
    if gen_dir_enc is not None and os.path.exists(gen_dir_enc):
        print("\n" + "=" * 50)
        print("Computing Stage 1 (Encoder-Only) Reconstruction Metrics "
              f"({n_per_class} rounds x {gt_images.shape[0]} classes)")
        print("=" * 50)
        recons_enc, n_per_class_enc = load_generated_images_grouped(gen_dir_enc, device)
        print(f"  Reconstructed (encoder): {recons_enc.shape}")
        metrics_enc, stds_enc = compute_metrics(
            recons_enc, gt_images, device, n_per_class=n_per_class_enc)

        # --- Print Stage 1 results ---
        print("\n" + "=" * 50)
        print("STAGE 1 (ENCODER-ONLY) METRICS SUMMARY")
        print("=" * 50)
        df_enc = pd.DataFrame({
            "Metric": list(metrics_enc.keys()),
            "Mean": [f"{v:.4f}" for v in metrics_enc.values()],
            "Std": [f"{stds_enc[k]:.4f}" for k in metrics_enc.keys()],
        })
        print(df_enc.to_string(index=False))
        print("=" * 50)

        # --- Save Stage 1 metrics CSV ---
        enc_results_path = os.path.join(
            args.output_dir, f'reconstruction_metrics_encoder_{sub}.csv')
        df_enc.to_csv(enc_results_path, sep='\t', index=False)
        print(f"Stage 1 metrics saved to: {enc_results_path}")
    else:
        metrics_enc = None

    # =====================================================================
    # Ceiling reconstruction metrics
    # =====================================================================
    metrics_ceiling = None
    if gen_dir_ceiling is not None and os.path.exists(gen_dir_ceiling):
        print("\n" + "=" * 50)
        print("Computing Ceiling Reconstruction Metrics "
              f"({n_per_class} rounds x {gt_images.shape[0]} classes)")
        print("=" * 50)
        recons_ceil, n_per_class_ceil = load_generated_images_grouped(
            gen_dir_ceiling, device)
        print(f"  Reconstructed (ceiling): {recons_ceil.shape}")
        metrics_ceiling, stds_ceiling = compute_metrics(
            recons_ceil, gt_images, device, n_per_class=n_per_class_ceil)

        # --- Print ceiling results ---
        print("\n" + "=" * 50)
        print("CEILING (GT GLOBAL FEATURE → IP-ADAPTER) METRICS SUMMARY")
        print("=" * 50)
        df_ceil = pd.DataFrame({
            "Metric": list(metrics_ceiling.keys()),
            "Mean": [f"{v:.4f}" for v in metrics_ceiling.values()],
            "Std": [f"{stds_ceiling[k]:.4f}" for k in metrics_ceiling.keys()],
        })
        print(df_ceil.to_string(index=False))
        print("=" * 50)

        # --- Save ceiling metrics CSV ---
        ceil_results_path = os.path.join(
            args.output_dir, f'reconstruction_metrics_ceiling_{sub}.csv')
        df_ceil.to_csv(ceil_results_path, sep='\t', index=False)
        print(f"Ceiling metrics saved to: {ceil_results_path}")

    # =====================================================================
    # Stage comparison table  (S1 / S2 / Ceiling — whatever is available)
    # =====================================================================
    _has_enc  = metrics_enc     is not None
    _has_ceil = metrics_ceiling is not None

    if _has_enc or _has_ceil:
        # Build title + header based on which columns exist
        if _has_enc and _has_ceil:
            _title  = ("STAGE COMPARISON:  "
                       "S1 (Encoder-Only) vs S2 (Prior) vs Ceiling (GT global→IP-Adapter)")
            _w = 88
            header  = (f"{'Metric':>12s}  {'S1(Encoder)':>12s}  {'S2(Prior)':>12s}"
                       f"  {'Ceiling':>10s}  {'Δ(S2−S1)':>12s}  {'Δ(C−S2)':>11s}")
        elif _has_enc:
            _title  = "STAGE COMPARISON:  Stage 1 (Encoder-Only) vs Stage 2 (Prior)"
            _w = 72
            header  = (f"{'Metric':>12s}  {'S1(Encoder)':>12s}  {'S2(Prior)':>12s}"
                       f"  {'Δ(S2−S1)':>12s}  {'Δ%':>8s}")
        else:  # ceiling only (no encoder-only stage)
            _title  = "STAGE COMPARISON:  Stage 2 (Prior) vs Ceiling (GT global→IP-Adapter)"
            _w = 72
            header  = (f"{'Metric':>12s}  {'S2(Prior)':>12s}  {'Ceiling':>10s}"
                       f"  {'Δ(C−S2)':>12s}  {'Δ%':>8s}")

        print("\n" + "=" * _w)
        print(_title)
        print("=" * _w)
        print(header)
        print("-" * _w)

        comp_rows = []
        for m in metrics.keys():
            s2 = metrics[m]

            if _has_enc and _has_ceil:
                s1 = metrics_enc[m]
                sc = metrics_ceiling[m]
                d21 = s2 - s1
                dc2 = sc - s2
                arrow21 = "↑" if d21 >  0.0005 else ("↓" if d21 < -0.0005 else "≈")
                arrowc2 = "↑" if dc2 >  0.0005 else ("↓" if dc2 < -0.0005 else "≈")
                print(f"{m:>12s}  {s1:>12.4f}  {s2:>12.4f}  {sc:>10.4f}"
                      f"  {d21:>+11.4f}{arrow21}  {dc2:>+10.4f}{arrowc2}")
                comp_rows.append({
                    "Metric": m,
                    "S1_Encoder": f"{s1:.4f}",
                    "S2_Prior": f"{s2:.4f}",
                    "Ceiling": f"{sc:.4f}",
                    "Delta_S2_minus_S1": f"{d21:+.4f}",
                    "Delta_Ceiling_minus_S2": f"{dc2:+.4f}",
                })

            elif _has_enc:
                s1 = metrics_enc[m]
                delta = s2 - s1
                pct = (delta / abs(s1) * 100) if abs(s1) > 1e-9 else 0.0
                arrow = "↑" if delta > 0.0005 else ("↓" if delta < -0.0005 else "≈")
                print(f"{m:>12s}  {s1:>12.4f}  {s2:>12.4f}"
                      f"  {delta:>+11.4f}{arrow}  {pct:>+7.1f}%")
                comp_rows.append({
                    "Metric": m,
                    "S1_Encoder": f"{s1:.4f}",
                    "S2_Prior": f"{s2:.4f}",
                    "Delta": f"{delta:+.4f}",
                    "Delta_pct": f"{pct:+.1f}%",
                })

            else:  # ceiling only
                sc = metrics_ceiling[m]
                delta = sc - s2
                pct = (delta / abs(s2) * 100) if abs(s2) > 1e-9 else 0.0
                arrow = "↑" if delta > 0.0005 else ("↓" if delta < -0.0005 else "≈")
                print(f"{m:>12s}  {s2:>12.4f}  {sc:>10.4f}"
                      f"  {delta:>+11.4f}{arrow}  {pct:>+7.1f}%")
                comp_rows.append({
                    "Metric": m,
                    "S2_Prior": f"{s2:.4f}",
                    "Ceiling": f"{sc:.4f}",
                    "Delta": f"{delta:+.4f}",
                    "Delta_pct": f"{pct:+.1f}%",
                })

        print("=" * _w)

        # --- Save comparison CSV ---
        comp_df = pd.DataFrame(comp_rows)
        comp_path = os.path.join(args.output_dir, f'stage_comparison_{sub}.csv')
        comp_df.to_csv(comp_path, sep='\t', index=False)
        print(f"Stage comparison saved to: {comp_path}")


if __name__ == '__main__':
    main()
