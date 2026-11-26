
from bha.paths import DATA_ROOT as _BHA_DATA
import gc
import random
import csv
import re
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import clip
from torch.nn import functional as F
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from pathlib import Path


def _coherence_average(trials: torch.Tensor) -> torch.Tensor:
    """Frequency-domain coherent averaging with inter-trial coherence (ITC) weighting.

    Unlike simple time-domain averaging, this additionally applies a per-frequency
    soft mask equal to the inter-trial phase coherence (ITC ∈ [0, 1]):
      - Phase-locked components (ERPs): ITC → 1 → preserved at full amplitude.
      - Random-phase noise:            ITC → 0 → suppressed proportionally.

    For k=4 trials the gain over plain averaging is modest (+10–20% noise reduction)
    but the improvement compounds when stacked with other augmentations.

    Args:
        trials: (k, C, T) float tensor — k EEG trials, C channels, T time points.
    Returns:
        (C, T) coherence-weighted average.
    """
    # Complex FFT along time axis
    X = torch.fft.rfft(trials, dim=-1)          # (k, C, F) complex

    # Time-domain average in frequency space (equivalent to time-domain avg)
    X_avg = X.mean(dim=0)                        # (C, F)

    # Inter-trial coherence: |mean of phase-normalised spectra| ∈ [0, 1]
    phi = X / X.abs().clamp(min=1e-8)            # (k, C, F) unit-complex
    itc = phi.mean(dim=0).abs()                  # (C, F) ∈ [0, 1]

    # Soft spectral mask — suppress incoherent (noisy) frequency bins
    X_filtered = X_avg * itc                     # (C, F)

    return torch.fft.irfft(X_filtered, n=trials.shape[-1])  # (C, T)


def _uniform_exact_k_average(
    data: torch.Tensor,
    *,
    index: int,
    trials_per_condition: int,
    k: int,
    condition_sum: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return an exact same-image K-trial mean without changing epoch size."""

    total = int(trials_per_condition)
    k = int(k)
    if not 1 <= k <= total:
        raise ValueError(f"Exact averaging K must lie in [1,{total}], got {k}")
    if k == 1:
        return data[index]
    base = (int(index) // total) * total
    if k == total and condition_sum is not None:
        return condition_sum * (1.0 / total)
    offsets = random.sample(range(total), k)
    if k == total - 1 and condition_sum is not None:
        omitted = next(offset for offset in range(total) if offset not in offsets)
        return (condition_sum - data[base + omitted]) * (1.0 / k)
    return torch.stack([data[base + offset] for offset in offsets]).mean(dim=0)

model_type = 'ViT-H-14'
open_clip_cache = os.environ.get('OPEN_CLIP_CACHE_DIR', None)

_DEFAULT_EEG_FEATURES = os.environ.get(
    "BHA_EEG_OPENCLIP_CACHE", str(_BHA_DATA / 'THINGS-EEG2/OpenCLIP/ViT-H-14_eval'))


def _load_vl_model(device="cpu"):
    """Lazy-load OpenCLIP ViT-H-14 with its inference transform.

    Feature extraction must be deterministic and match the IP-Adapter image
    encoder interface.  Returning ``preprocess_train`` here used to inject a
    RandomResizedCrop into cached targets, so the same GT image could acquire
    a different embedding on every extraction run.
    """
    import open_clip
    vlmodel, _, preprocess_val = open_clip.create_model_and_transforms(
        model_type, pretrained='laion2b_s32b_b79k', precision='fp32',
        device=device, cache_dir=open_clip_cache)
    vlmodel.eval().requires_grad_(False)
    return vlmodel, preprocess_val


def _resize_to_square(image, size=224):
    """Resize an image directly to a square canvas."""
    if image.size == (size, size):
        return image
    resample = getattr(Image, "Resampling", Image).BICUBIC
    return image.resize((size, size), resample)


def _pad_to_square(image, fill=(128, 128, 128)):
    """Pad an image to square without cropping its content."""
    width, height = image.size
    if width == height:
        return image
    side = max(width, height)
    canvas = Image.new(image.mode, (side, side), fill)
    offset = ((side - width) // 2, (side - height) // 2)
    canvas.paste(image, offset)
    return canvas


def _centercrop_to_square(image):
    """Center-crop to the shorter side, preserving aspect ratio (no padding)."""
    w, h = image.size
    side = min(w, h)
    if w == h:
        return image
    left = (w - side) // 2
    top  = (h - side) // 2
    return image.crop((left, top, left + side, top + side))


def _extract_patch_tokens_openclip(vlmodel, image_inputs, pool_mode='mean'):
    """Extract patch tokens from the last ResBlock of an OpenCLIP ViT.

    Uses a forward hook to capture the last transformer block's output before
    the CLS-only ln_post / projection head.  The CLS token (index 0) is excluded.

    For ViT-H/14: D_patch = 1280, N_patches = 256 (224px / 14px)².

    Args:
        vlmodel:      loaded OpenCLIP vision-language model.
        image_inputs: (B, C, H, W) preprocessed image tensor on the model's device.
        pool_mode:    how to aggregate patch tokens:
            'mean'       — mean pool → (B, D).  Fast but destroys spatial structure.
            'multi_stat' — concat(mean, std, max) → (B, 3*D).  Preserves
                           distributional shape (variance = texture, max = salient).
            'full_seq'   — keep all tokens → (B, N_patches, D).  Full spatial info
                           for cross-attention fusion.
    Returns:
        pool_mode='mean':       (B, D_patch)
        pool_mode='multi_stat': (B, 3*D_patch)
        pool_mode='full_seq':   (B, N_patches, D_patch)
    """
    patch_buf = []

    def _hook(module, inp, out):
        if isinstance(out, tuple):
            out = out[0]
        if out.ndim != 3:
            return
        if out.shape[0] > out.shape[1]:   # [L, B, D] → [B, L, D]
            tokens = out.permute(1, 0, 2)
        else:
            tokens = out
        patches = tokens[:, 1:, :]  # exclude CLS

        if pool_mode == 'multi_stat':
            p_mean = patches.mean(dim=1)
            p_std  = patches.std(dim=1)
            p_max  = patches.max(dim=1).values
            patch_buf.append(torch.cat([p_mean, p_std, p_max], dim=-1)
                             .detach().cpu().float())
        elif pool_mode == 'full_seq':
            patch_buf.append(patches.detach().cpu().float())
        else:
            patch_buf.append(patches.mean(dim=1).detach().cpu().float())

    handle = vlmodel.visual.transformer.resblocks[-1].register_forward_hook(_hook)
    try:
        with torch.no_grad():
            vlmodel.encode_image(image_inputs)
    finally:
        handle.remove()

    return patch_buf[0]


class EEGDataset():
    """
    subjects = ['sub-01', 'sub-02', 'sub-05', 'sub-04', 'sub-03', 'sub-06', 'sub-07', 'sub-08', 'sub-09', 'sub-10']
    """
    def __init__(self, data_path, exclude_subject=None, subjects=None, train=True, time_window=[0, 1.0], classes = None, pictures = None, val_size=None,
                 img_directory_training=None, img_directory_test=None,
                 features_path=None,
                 mix_avg_repetitions=False, mix_weight_dirichlet=False,
                 mix_include_single=False, mix_quality_weight=False,
                 mix_robust_median=False, mix_coherence_avg=False,
                 mix_diverse_k=False,
                 fixed_avg_repetitions=False,
                 avg_repetitions_k=0,
                 augment_noise_std=0.0, augment_channel_drop=0.0,
                 augment_time_shift=0, augment_scale_range=0.0,
                 xsub_trial_pool=0,
                 return_subject_id=False,
                 use_patch_enhance=False,
                 patch_pool_mode='mean',
                 use_vae_enhance=False,
                 vae_features_path='',
                 extra_cls_features=None):
        self.data_path = data_path
        self.train = train
        self.return_subject_id = return_subject_id
        self.custom_preprocess_v1 = self._is_preprocess_v1_root(data_path)
        self.fixed_avg_repetitions = bool(fixed_avg_repetitions and train)
        self.avg_repetitions_k = int(avg_repetitions_k) if train else 0
        if self.avg_repetitions_k not in {0, 1, 2, 3, 4}:
            raise ValueError("avg_repetitions_k must be one of 0,1,2,3,4")
        if self.fixed_avg_repetitions and self.avg_repetitions_k:
            raise ValueError(
                "fixed_avg_repetitions and avg_repetitions_k are mutually exclusive"
            )
        if self.fixed_avg_repetitions and xsub_trial_pool > 0:
            raise ValueError(
                "fixed_avg_repetitions cannot be combined with xsub_trial_pool")

        _eeg_root = os.path.dirname(data_path)
        if img_directory_training is None:
            img_directory_training = os.path.join(
                _eeg_root, "images_set", "training_images")
        if img_directory_test is None:
            img_directory_test = os.path.join(
                _eeg_root, "images_set", "test_images")
        if features_path is None:
            features_path = _DEFAULT_EEG_FEATURES
        self.img_directory_training = img_directory_training
        self.img_directory_test = img_directory_test
        self.features_path = features_path
        self.subject_list = self._list_preprocess_v1_subjects(data_path) if self.custom_preprocess_v1 else os.listdir(data_path)
        self.subjects = self.subject_list if subjects is None else subjects
        self.n_sub = len(self.subjects)
        self.time_window = time_window
        self.n_cls = 0 if self.custom_preprocess_v1 else (1654 if train else 200)
        self.classes = classes
        self.pictures = pictures
        self.exclude_subject = exclude_subject  
        if self.custom_preprocess_v1:
            self.loaded_subjects = list(self.subjects)
        elif self.train:
            self.loaded_subjects = [
                subject for subject in self.subjects
                if subject != self.exclude_subject
            ]
        elif self.exclude_subject is None:
            self.loaded_subjects = list(self.subjects)
        else:
            self.loaded_subjects = [
                subject for subject in self.subjects
                if subject == self.exclude_subject
            ]
        self.val_size = val_size
        self.mix_avg_repetitions = (
            mix_avg_repetitions and train and not self.fixed_avg_repetitions
            and self.avg_repetitions_k == 0)
        self.mix_weight_dirichlet = mix_weight_dirichlet
        self.mix_include_single = mix_include_single
        self.mix_quality_weight = mix_quality_weight
        self.mix_robust_median = mix_robust_median
        self.mix_coherence_avg = mix_coherence_avg and train
        self.mix_diverse_k = mix_diverse_k  # False = always k=T (all trials); True = biased k∈{2..T}
        self.trials_per_condition = (
            1 if self.custom_preprocess_v1 or self.fixed_avg_repetitions else 4)
        self.conditions_per_class = 1 if self.custom_preprocess_v1 else (10 if train else 1)
        self.samples_per_class = self.conditions_per_class * self.trials_per_condition
        _square_default = "resize" if self.custom_preprocess_v1 else "none"
        _legacy_pad = os.environ.get("BHA_PAD_IMAGES_TO_SQUARE")
        if _legacy_pad is not None:
            _square_default = (
                "pad" if _legacy_pad.lower() in {"1", "true", "yes", "y", "on"}
                else "none"
            )
        self.image_square_mode = os.environ.get(
            "BHA_IMAGE_SQUARE_MODE", _square_default).lower()
        if self.image_square_mode not in {"resize", "pad", "centercrop", "none"}:
            raise ValueError(
                "BHA_IMAGE_SQUARE_MODE must be one of: resize, pad, centercrop, none")
        self.feature_name_suffix = (
            f"_{self.image_square_mode}_square"
            if self.image_square_mode in {"resize", "pad", "centercrop"} else ""
        )
        self.augment_noise_std = augment_noise_std if train else 0.0
        self.augment_channel_drop = augment_channel_drop if train else 0.0
        self.augment_time_shift = augment_time_shift if train else 0
        self.augment_scale_range = augment_scale_range if train else 0.0
        self.xsub_trial_pool = 0  # resolved below after data loading
        # assert any subjects in subject_list
        assert any(sub in self.subject_list for sub in self.subjects)

        self.data, self.labels, self.text, self.img = self.load_data()
        
        self.data = self.extract_eeg(self.data, time_window)

        # ── Cross-subject trial pooling (scheme B) ──────────────────────────────
        # When the dataset is loaded with N>1 subjects (e.g. LOSO training with
        # 9 subjects, or within-subject training with all 10 subjects), normalize
        # each subject's EEG block per-channel (z-score) so that signals from
        # different subjects are on a common scale, then build a trial bank that
        # lets __getitem__ draw k random trials from ALL subjects for the same
        # image.  SNR gain ≈ √(N_sub × 4) / √4 = √N_sub.
        #
        # Requirements:
        #   • train=True  (test set is already pre-averaged, no benefit)
        #   • len(subjects) > 1  (need at least two subjects to pool across)
        #   • classes=None and pictures=None  (bank assumes full 16540 image set)
        n_sub = len(self.subjects)
        _xsub_eligible = (
            train and xsub_trial_pool > 0
            and n_sub > 1
            and self.classes is None and self.pictures is None
        )
        if _xsub_eligible:
            self.xsub_trial_pool = xsub_trial_pool
            T   = self.trials_per_condition          # 4
            spb = self.n_cls * 10 * T                # samples per subject block = 66160

            # Per-subject per-channel z-score normalization (in-place).
            # Stats computed from each subject's own block only (no leakage).
            self._xsub_norm_stats = []  # [(mu_C, sg_C), ...] per subject
            for s in range(n_sub):
                block = self.data[s * spb : (s + 1) * spb]   # (spb, C, T_eeg)
                C = block.shape[1]
                flat  = block.permute(1, 0, 2).reshape(C, -1)  # (C, spb*T_eeg)
                mu    = flat.mean(dim=1)                        # (C,)
                sg    = flat.std(dim=1).clamp(min=1e-6)         # (C,)
                self.data[s * spb : (s + 1) * spb] = (
                    (block - mu[None, :, None]) / sg[None, :, None]
                )
                self._xsub_norm_stats.append((mu, sg))
            print(f"[xsub_trial_pool] In-place per-channel z-score normalization "
                  f"applied to {n_sub} subjects.")

            # Cross-subject trial bank stored as a LongTensor of shape
            # (n_images, n_sub*T) for zero-copy, vectorised indexing in
            # __getitem__ — avoids Python-list→tensor conversion per call.
            # _xsub_bank[img_idx, :] = global dataset indices for every
            # trial of that image across all subjects.
            n_images = self.n_cls * 10
            # Build flat index matrix: rows=images, cols=subject×trial
            # subject s, image i, trial t  →  s*spb + i*T + t
            _s_offsets = torch.arange(n_sub, dtype=torch.long) * spb  # (n_sub,)
            _img_base  = torch.arange(n_images, dtype=torch.long) * T  # (n_images,)
            _trial_off = torch.arange(T, dtype=torch.long)              # (T,)
            # (n_images, n_sub, T) → (n_images, n_sub*T)
            self._xsub_bank = (
                _img_base[:, None, None]
                + _s_offsets[None, :, None]
                + _trial_off[None, None, :]
            ).reshape(n_images, n_sub * T)   # LongTensor, shape (16540, 36)
            total_trials = n_sub * T
            k_eff = min(xsub_trial_pool, total_trials)
            print(f"[xsub_trial_pool] Bank: {n_images} images × {total_trials} trials "
                  f"(max k={k_eff}, SNR ≈ √{k_eff:.0f}σ vs √4σ within-subject).")

            # ── Contiguous per-image cache ────────────────────────────────────
            # Current layout: self.data (n_sub*n_images*T, C, T_eeg) — subjects
            # in contiguous blocks, so the 36 trials for one image span 9 memory
            # regions each ~4 GB apart.  Every __getitem__ causes 36 cache misses
            # across the full 37.5 GB tensor (effective bandwidth ≈ 5 GB/s).
            #
            # New layout: xsub_data (n_images, n_sub*T, C, T_eeg) — all 36 trials
            # for image i are stored in a 2.3 MB contiguous block.  __getitem__
            # reads k rows within that block; hardware prefetch is effective and
            # TLB pressure drops from 36 misses/sample to ~2 misses/sample.
            # Effective bandwidth improves to ~60–100 GB/s (10-20× faster).
            #
            # Peak memory during build ≈ 2 × data_size (original + rearranged);
            # original is freed immediately after.
            _C, _T_eeg = self.data.shape[1], self.data.shape[2]
            print(f"[xsub_trial_pool] Building contiguous per-image cache "
                  f"({n_images}×{total_trials}×{_C}×{_T_eeg}, "
                  f"{n_images * total_trials * _C * _T_eeg * 4 / 1e9:.1f} GB)…")
            # Fill subject by subject to reuse existing memory views (no giant gather)
            self.xsub_data = torch.empty(
                n_images, total_trials, _C, _T_eeg, dtype=self.data.dtype)
            for s in range(n_sub):
                subj_view = self.data[s * spb : (s + 1) * spb].view(
                    n_images, T, _C, _T_eeg)                        # view, no copy
                self.xsub_data[:, s * T : (s + 1) * T] = subj_view  # copy into cache
            del self.data           # free the scattered-layout original
            self.data = None        # sentinel — only xsub path in __getitem__ is valid
            gc.collect()
            self._xsub_pool_size = total_trials

            # Collapse labels to single-subject equivalent: every subject's
            # label block is identical, and __getitem__ maps all indices through
            # (index % spb) // T → img_idx, so N_sub copies only inflate epoch
            # length by N_sub× with zero information gain (each sample draws
            # from the same 36-trial pool regardless of subject offset).
            # This reduces Phase 1 from ~8400 batches/epoch to ~930 (9× speedup).
            self.labels = self.labels[:spb]

            print(f"[xsub_trial_pool] Contiguous cache ready; "
                  f"each image block = {total_trials * _C * _T_eeg * 4 / 1e6:.1f} MB. "
                  f"Dataset collapsed to {spb} samples (single-subject equivalent).")
        elif xsub_trial_pool > 0:
            reason = ("test split" if not train
                      else "single subject" if n_sub <= 1
                      else "classes/pictures filter active")
            print(f"[xsub_trial_pool] Disabled ({reason}).")

        # _cond_sums and quality weights are only used by the mix_avg path.
        # When xsub is active, __getitem__ takes the xsub branch exclusively, so
        # these structures are never accessed — skip the (expensive) build.
        if (
            (self.mix_avg_repetitions or self.avg_repetitions_k > 0)
            and self.xsub_trial_pool == 0
        ):
            T = self.trials_per_condition
            n_cond = self.data.shape[0] // T
            reshaped = self.data[:n_cond * T].view(
                n_cond, T, *self.data.shape[1:])
            self._cond_sums = reshaped.sum(dim=1)

            if self.mix_robust_median:
                self._cond_median_k4 = reshaped.median(dim=1).values

            if self.mix_quality_weight:
                flat = reshaped.view(n_cond, T, -1)
                cond_mean = flat.mean(dim=1, keepdim=True)
                cos_sim = F.cosine_similarity(flat, cond_mean, dim=-1)
                self._quality_weights = torch.softmax(cos_sim * 10.0, dim=-1)

        self._validation_average_mask = None
        self._validation_avg_repetitions_k = 0

        if self.classes is None and self.pictures is None:
            # Try to load the saved features if they exist
            split_tag = 'train' if self.train else 'test'
            feat_fname = f'{model_type}_features_{split_tag}{self.feature_name_suffix}.pt'
            features_dir = self.features_path
            features_filename = os.path.join(features_dir, feat_fname)
            load_path = features_filename if os.path.exists(features_filename) else None

            if load_path is not None:
                print(f"Loading pre-extracted features from: {load_path}")
                saved_features = torch.load(load_path, weights_only=False)
                from bha.data.visual_cache import validate_openclip_cache
                validate_openclip_cache(saved_features, load_path,
                                        split=split_tag, image_paths=self.img)
                self.text_features = saved_features['text_features']
                self.img_features = saved_features['img_features']
            else:
                if os.environ.get('BHA_OPENCLIP_MANIFEST') or os.path.isfile(
                        os.path.join(features_dir, 'QUARANTINED.json')):
                    raise FileNotFoundError(f'Expected verified OpenCLIP cache: {features_filename}')
                print("Pre-extracted features not found, computing from scratch...")
                self.text_features = self.Textencoder(self.text)
                self.img_features = self.ImageEncoder(self.img)
                os.makedirs(features_dir, exist_ok=True)
                torch.save({
                    'text_features': self.text_features.cpu(),
                    'img_features': self.img_features.cpu(),
                    'image_paths': [str(x) for x in self.img],
                    'metadata': {'model': model_type,
                                 'checkpoint': 'open_clip:laion2b_s32b_b79k',
                                 'preprocess': 'open_clip preprocess_val (deterministic Resize/CenterCrop)',
                                 'image_square_mode': self.image_square_mode,
                                 'split': split_tag, 'normalized': False},
                }, features_filename)
                print(f"Features saved to: {features_filename}")

            # ── Patch token features (optional) ───────────────────────────────
            # Pooling modes (patch_pool_mode):
            #   'mean'       — mean pool → (N, D_patch).  Legacy default.
            #   'multi_stat' — concat(mean, std, max) → (N, 3*D_patch).
            #   'full_seq'   — keep all tokens → (N, N_patches, D_patch).
            self.img_patch_features = None
            self.patch_pool_mode = patch_pool_mode
            if use_patch_enhance:
                split_tag = 'train' if self.train else 'test'
                mode_suffix = f'_{patch_pool_mode}' if patch_pool_mode != 'mean' else ''
                mode_suffix = f'{mode_suffix}{self.feature_name_suffix}'
                patch_fname = f'{model_type}_patch_features_{split_tag}{mode_suffix}.pt'
                patch_path = os.path.join(features_dir, patch_fname)
                patch_fallback = patch_fname

                patch_load = patch_path if os.path.exists(patch_path) else (
                    patch_fallback if os.path.exists(patch_fallback) else None
                )

                if patch_load is not None:
                    print(f"Loading pre-extracted patch features from: {patch_load}")
                    self.img_patch_features = torch.load(
                        patch_load, weights_only=False)['img_patch_features']
                else:
                    print(f"Patch features ({patch_pool_mode}) not found, extracting "
                          "(this runs the ViT forward pass once with a hook)...")
                    self.img_patch_features = self.PatchEncoder(
                        self.img, pool_mode=patch_pool_mode)
                    os.makedirs(features_dir, exist_ok=True)
                    torch.save({'img_patch_features': self.img_patch_features.cpu()},
                               patch_path)
                    print(f"Patch features saved to: {patch_path}")
                print(f"[PatchEnhance] patch features shape: "
                      f"{self.img_patch_features.shape}  (mode={patch_pool_mode})")

            # ── VAE latent features (optional) ────────────────────────────────
            # Pre-extracted SDXL VAE latents: (N, 4*64*64) = (N, 16384) flattened.
            self.img_vae_features = None
            if use_vae_enhance:
                split_tag = 'train' if self.train else 'test'
                vae_fname = f'sdxl_vae_latents_{split_tag}.pt'
                if vae_features_path and os.path.isdir(vae_features_path):
                    vae_path = os.path.join(vae_features_path, vae_fname)
                elif vae_features_path and os.path.isfile(vae_features_path):
                    vae_path = vae_features_path
                else:
                    vae_path = os.path.join(features_dir, vae_fname)
                vae_fallback = vae_fname

                vae_load = vae_path if os.path.exists(vae_path) else (
                    vae_fallback if os.path.exists(vae_fallback) else None
                )

                if vae_load is not None:
                    print(f"Loading pre-extracted VAE latents from: {vae_load}")
                    _vae_saved = torch.load(vae_load, weights_only=False)
                    if isinstance(_vae_saved, dict):
                        self.img_vae_features = _vae_saved.get(
                            'img_vae_features',
                            _vae_saved.get('vae_latents', None))
                    else:
                        self.img_vae_features = _vae_saved
                    if self.img_vae_features is not None:
                        if self.img_vae_features.ndim > 2:
                            self.img_vae_features = self.img_vae_features.flatten(1)
                        print(f"[VAEEnhance] VAE latent features shape: "
                              f"{self.img_vae_features.shape}")
                    else:
                        print("[WARN] VAE file loaded but no recognized tensor key found.")
                else:
                    print(f"[WARN] VAE latent features not found at {vae_path}. "
                          "Run the VAE extraction script first.")

            # ── Extra CLS features (EVA-CLIP, InternVL, UniLIP, etc.) ──────
            # extra_cls_features: dict mapping source name to
            #   {'train_path': ..., 'test_path': ..., 'cls_key': ..., 'cls_index': ...}
            self.img_extra_cls = {}
            if extra_cls_features:
                split_tag = 'train' if self.train else 'test'
                for src_name, cfg in extra_cls_features.items():
                    path = cfg.get(f'{split_tag}_path', '')
                    if not path or not os.path.exists(path):
                        print(f"[WARN] {src_name} features not found: {path}")
                        continue
                    print(f"Loading {src_name} CLS features from: {path}")
                    raw = torch.load(path, map_location='cpu', weights_only=False)
                    if isinstance(raw, dict):
                        cls_key = cfg.get('cls_key', 'cls_features')
                        for k in [cls_key, 'cls_features', 'embeddings', 'features']:
                            if k in raw:
                                feats = raw[k]
                                break
                        else:
                            print(f"[WARN] {src_name}: no recognized tensor key in {path}")
                            continue
                    else:
                        feats = raw
                    cls_idx = cfg.get('cls_index', None)
                    if cls_idx is not None and feats.ndim == 3:
                        feats = feats[:, cls_idx, :]
                    if feats.ndim > 2:
                        feats = feats.flatten(1)
                    self.img_extra_cls[src_name] = feats
                    print(f"[{src_name}] CLS features shape: {feats.shape}")
        else:
            self.text_features = self.Textencoder(self.text)
            self.img_features = self.ImageEncoder(self.img)
            
    def set_validation_average_indices(self, indices, k: int) -> None:
        """Apply an exact K only to the disjoint validation indices."""

        if not self.train or self.custom_preprocess_v1:
            raise RuntimeError(
                "Validation averaging is defined for standard training EEG"
            )
        k = int(k)
        if not 1 <= k <= 4:
            raise ValueError("validation averaging K must lie in [1,4]")
        if not hasattr(self, "_cond_sums"):
            total = self.trials_per_condition
            n_conditions = self.data.shape[0] // total
            self._cond_sums = self.data[: n_conditions * total].view(
                n_conditions, total, *self.data.shape[1:]
            ).sum(dim=1)
        mask = torch.zeros(len(self.labels), dtype=torch.bool)
        mask[torch.as_tensor(list(indices), dtype=torch.long)] = True
        self._validation_average_mask = mask
        self._validation_avg_repetitions_k = k

    @staticmethod
    def _is_preprocess_v1_root(data_path):
        root = Path(data_path)
        return (root / "train").is_dir() and (root / "test").is_dir()

    @staticmethod
    def _list_preprocess_v1_subjects(data_path):
        root = Path(data_path)
        subjects = set()
        for split in ("train", "test"):
            split_dir = root / split
            if not split_dir.is_dir():
                continue
            for path in split_dir.iterdir():
                if path.is_dir() and (path / "eeg.npy").is_file():
                    subjects.add(path.name)
        return sorted(subjects)

    def _load_preprocess_v1_split(self):
        if len(self.subjects) != 1:
            raise ValueError("preprocess_v1 loader expects exactly one subject per run")

        subject = self.subjects[0]
        split = "train" if self.train else "test"
        split_dir = Path(self.data_path) / split / subject
        if not split_dir.is_dir():
            raise FileNotFoundError(f"preprocess_v1 split directory not found: {split_dir}")

        eeg_path = split_dir / "eeg.npy"
        metadata_path = split_dir / "metadata.csv"
        if not eeg_path.is_file():
            raise FileNotFoundError(f"Missing EEG array: {eeg_path}")
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Missing metadata: {metadata_path}")

        eeg = np.load(eeg_path, mmap_mode="r")
        data_tensor = torch.from_numpy(np.array(eeg, dtype=np.float32, copy=True)).float().detach()

        with metadata_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != data_tensor.shape[0]:
            raise ValueError(
                f"metadata/eeg row mismatch for {split_dir}: "
                f"{len(rows)} rows vs {data_tensor.shape[0]} EEG samples"
            )

        images = [str(split_dir / row["image_file"]) for row in rows]
        missing = [p for p in images if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(f"Missing image file, first example: {missing[0]}")

        texts = []
        for row in rows:
            title = row.get("film_title") or row.get("film_code") or "movie frame"
            frame_t = row.get("frame_time_s") or row.get("full_movie_frame_time_s") or ""
            texts.append(f"This picture is a frame from {title} at {frame_t} seconds")

        n_samples, n_channels, n_times = data_tensor.shape
        self.n_cls = n_samples
        self.conditions_per_class = 1
        self.trials_per_condition = 1
        self.samples_per_class = 1
        self.num_channels = n_channels
        self.times = torch.linspace(0.0, 1.0, n_times)

        channel_path = split_dir / "channel_names.txt"
        if channel_path.is_file():
            self.ch_names = [line.strip() for line in channel_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            self.ch_names = [f"ch_{i}" for i in range(n_channels)]

        label_tensor = torch.arange(n_samples, dtype=torch.long)
        print(
            f"[preprocess_v1] Loaded {split}/{subject}: "
            f"EEG={tuple(data_tensor.shape)}, images={len(images)}"
        )
        return data_tensor, label_tensor, texts, images

    def load_data(self):
        if self.custom_preprocess_v1:
            return self._load_preprocess_v1_split()

        data_list = []
        label_list = []
        texts = []
        images = []
        
        if self.train:
            directory = self.img_directory_training
        else:
            directory = self.img_directory_test
        
        dirnames = [d for d in os.listdir(directory) if os.path.isdir(os.path.join(directory, d))]
        dirnames.sort()
        
        if self.classes is not None:
            dirnames = [dirnames[i] for i in self.classes]

        for dir in dirnames:
            
            try:
                idx = dir.index('_')
                description = dir[idx+1:]  
            except ValueError:
                print(f"Skipped: {dir} due to no '_' found.")
                continue
                
            new_description = f"This picture is {description}"
            texts.append(new_description)

        img_directory = directory
        
        all_folders = [d for d in os.listdir(img_directory) if os.path.isdir(os.path.join(img_directory, d))]
        all_folders.sort()  

        if self.classes is not None and self.pictures is not None:
            images = []  
            for i in range(len(self.classes)):
                class_idx = self.classes[i]
                pic_idx = self.pictures[i]
                if class_idx < len(all_folders):
                    folder = all_folders[class_idx]
                    folder_path = os.path.join(img_directory, folder)
                    all_images = [img for img in os.listdir(folder_path) if img.lower().endswith(('.png', '.jpg', '.jpeg'))]
                    all_images.sort()
                    if pic_idx < len(all_images):
                        images.append(os.path.join(folder_path, all_images[pic_idx]))
        elif self.classes is not None and self.pictures is None:
            images = []  
            for i in range(len(self.classes)):
                class_idx = self.classes[i]
                if class_idx < len(all_folders):
                    folder = all_folders[class_idx]
                    folder_path = os.path.join(img_directory, folder)
                    all_images = [img for img in os.listdir(folder_path) if img.lower().endswith(('.png', '.jpg', '.jpeg'))]
                    all_images.sort()
                    images.extend(os.path.join(folder_path, img) for img in all_images)
        elif self.classes is None:
            images = []  
            for folder in all_folders:
                folder_path = os.path.join(img_directory, folder)
                all_images = [img for img in os.listdir(folder_path) if img.lower().endswith(('.png', '.jpg', '.jpeg'))]
                all_images.sort()  
                images.extend(os.path.join(folder_path, img) for img in all_images)
        else:
            
            print("Error")
            
        print("self.subjects", self.subjects)
        print("exclude_subject", self.exclude_subject)
        for subject in self.subjects:
            if self.train:
                if subject == self.exclude_subject:  
                    continue            
                # print("subject:", subject)    
                file_name = 'preprocessed_eeg_training.npy'

                file_path = os.path.join(self.data_path, subject, file_name)
                data = np.load(file_path, allow_pickle=True)
                
                preprocessed_eeg_data = torch.from_numpy(data['preprocessed_eeg_data']).float().detach()                
                if self.fixed_avg_repetitions:
                    # Paper-style training set: collapse the four repetitions of
                    # every image to one deterministic EEG sample.  Averaging here,
                    # before concatenating subjects, avoids materializing the much
                    # larger flattened 4-repetition tensor in LOSO runs.
                    if preprocessed_eeg_data.ndim != 4 or preprocessed_eeg_data.shape[1] != 4:
                        raise RuntimeError(
                            "fixed_avg_repetitions expects training EEG shaped "
                            f"[conditions, 4, channels, time], got "
                            f"{tuple(preprocessed_eeg_data.shape)} for {subject}")
                    preprocessed_eeg_data = preprocessed_eeg_data.mean(
                        dim=1, keepdim=True)
                times = torch.from_numpy(data['times']).detach()[50:]
                ch_names = data['ch_names']  

                n_classes = 1654  
                samples_per_class = 10  
                
                if self.classes is not None and self.pictures is not None:
                    for c, p in zip(self.classes, self.pictures):
                        start_index = c * 1 + p
                        if start_index < len(preprocessed_eeg_data):  
                            preprocessed_eeg_data_class = preprocessed_eeg_data[start_index: start_index+1]  
                            labels = torch.full((1,), c, dtype=torch.long).detach()  
                            data_list.append(preprocessed_eeg_data_class)
                            label_list.append(labels)  

                elif self.classes is not None and self.pictures is None:
                    for c in self.classes:
                        start_index = c * samples_per_class
                        preprocessed_eeg_data_class = preprocessed_eeg_data[start_index: start_index+samples_per_class]
                        labels = torch.full((samples_per_class,), c, dtype=torch.long).detach()  
                        data_list.append(preprocessed_eeg_data_class)
                        label_list.append(labels)

                else:
                    # Fast path: append the full subject array in one shot instead of
                    # 1654 individual class slices.  Shape: (n_cls*10, 4, 63, raw_T).
                    # torch.cat + view at the end produces the same result with a
                    # fraction of Python overhead (1 append vs 1654 per subject).
                    data_list.append(preprocessed_eeg_data)
                    labels = torch.arange(n_classes, dtype=torch.long).repeat_interleave(
                        samples_per_class)  # (n_cls*10,)
                    label_list.append(labels)

                 
            else:
                if subject == self.exclude_subject or self.exclude_subject==None:  
                    file_name = 'preprocessed_eeg_test.npy'
                    file_path = os.path.join(self.data_path, subject, file_name)
                    data = np.load(file_path, allow_pickle=True)
                    preprocessed_eeg_data = torch.from_numpy(data['preprocessed_eeg_data']).float().detach()
                    times = torch.from_numpy(data['times']).detach()[50:]
                    ch_names = data['ch_names']  
                    n_classes = 200  # Each class contains 1 images
                    
                    samples_per_class = 1  

                    for i in range(n_classes):
                        if self.classes is not None and i not in self.classes:  # If we've defined specific classes and the current class is not in the list, skip
                            continue
                        start_index = i * samples_per_class  # Update start_index for each class
                        preprocessed_eeg_data_class = preprocessed_eeg_data[start_index:start_index+samples_per_class]
                        # print("preprocessed_eeg_data_class", preprocessed_eeg_data_class.shape)
                        labels = torch.full((samples_per_class,), i, dtype=torch.long).detach()  # Add class labels
                        preprocessed_eeg_data_class = torch.mean(preprocessed_eeg_data_class.squeeze(0), 0)
                        # print("preprocessed_eeg_data_class", preprocessed_eeg_data_class.shape)
                        data_list.append(preprocessed_eeg_data_class)
                        label_list.append(labels)  # Add labels to the label list
                else:
                    continue
        # datalist: (subjects * classes) * (10 * 4 * 17 * 100)
        # data_tensor: (subjects * classes * 10 * 4) * 17 * 100
        # data_list = np.mean(data_list, )
        # print("data_list", len(data_list))
        if self.train:
            # print("data_list", *data_list[0].shape[1:])            
            data_tensor = torch.cat(data_list, dim=0).view(-1, *data_list[0].shape[2:])                 
            # data_tensor = torch.cat(data_list, dim=0).view(-1, *data_list[0].shape[1:])
            # data_tensor = torch.cat(data_list, dim=0).view(-1, *data_list[0].shape)   
            # print("label_tensor", label_tensor.shape)
            print("data_tensor", data_tensor.shape)
        else:           
            data_tensor = torch.cat(data_list, dim=0).view(-1, *data_list[0].shape)   
            # label_tensor = torch.cat(label_list, dim=0)
            # print("label_tensor", label_tensor.shape)
            # data_tensor = torch.cat(data_list, dim=0).view(-1, *data_list[0].shape[2:])
        # print("data_tensor", data_tensor.shape)
        # label_list: (subjects * classes) * 10
        # label_tensor: (subjects * classes * 10)
        # print("label_tensor = torch.cat(label_list, dim=0)")
        # print(label_list)
        label_tensor = torch.cat(label_list, dim=0)
        # label_tensor = torch.cat(label_list, dim=0)
        # print(label_tensor[:300])
        if self.train:
            # label_tensor: (subjects * classes * 10 * 4)
            label_tensor = label_tensor.repeat_interleave(
                self.trials_per_condition)
            if self.classes is not None:
                unique_values = list(label_tensor.numpy())
                lis = []
                for i in unique_values:
                    if i not in lis:
                        lis.append(i)
                unique_values = torch.tensor(lis)        
                mapping = {val.item(): index for index, val in enumerate(unique_values)}   
                label_tensor = torch.tensor([mapping[val.item()] for val in label_tensor], dtype=torch.long)

        else:
            # label_tensor = label_tensor.repeat_interleave(80)
            # if self.classes is not None:
            #     unique_values = torch.unique(label_tensor, sorted=False)
           
            #     mapping = {val.item(): index for index, val in enumerate(torch.flip(unique_values, [0]))}
            #     label_tensor = torch.tensor([mapping[val.item()] for val in label_tensor], dtype=torch.long)
            pass      

                    
        self.times = times
        self.ch_names = ch_names

        print(f"Data tensor shape: {data_tensor.shape}, label tensor shape: {label_tensor.shape}, text length: {len(texts)}, image length: {len(images)}")
        
        return data_tensor, label_tensor, texts, images

    def extract_eeg(self, eeg_data, time_window):

        start, end = time_window

        # Get the indices of the times within the specified window
        indices = (self.times >= start) & (self.times <= end)
        # print("self.times", self.times.shape)
        # print("indices", indices)
        # print("indices", indices.shape)
        # print("eeg_data", eeg_data.shape)
        # Use these indices to select the corresponding data
        extracted_data = eeg_data[..., indices]
        # print(f"extracted_data shape: {extracted_data.shape}")

        return extracted_data

    def build_xcond_boost(self, train_cond_indices, topn, blend_alpha=0.3):
        """Precompute cross-condition neighbor structure for soft SNR blending.

        Instead of creating extra synthetic samples (which suffer from target
        mismatch — the averaged CLS doesn't correspond to any real test-time
        image), this method precomputes per-condition neighbor trial sums so
        that __getitem__ can softly blend neighbor EEG into the existing
        4-trial average:

            x = (1 - α) × self_avg  +  α × neighbor_avg

        The image-feature target is UNCHANGED (original condition's own CLS),
        because:
          - The blended EEG is dominated by self (weight 1 - α ≈ 0.7)
          - Similar images evoke similar neural responses, so neighbor EEG
            adds noise reduction without significantly distorting the signal
          - At test time the model sees single-image EEG — using the real
            image CLS as target keeps the mapping consistent

        Effective SNR:  √( (1-α)²×4 + α²×N×4 ) / √4  (approximate,
        ignoring cross-correlation).  For α=0.3, N=4: ≈ 1.15× pure 4-trial.
        The real benefit is signal denoising from correlated neighbors, not
        the statistical SNR formula.

        Args:
            train_cond_indices: set/list of condition indices (0..16539) in
                                the training split.
            topn: number of neighbor conditions per condition.
            blend_alpha: weight on neighbor average (0 = disabled, 1 = full).
        """
        if self.data is None:
            print("[xcond_boost] Skipped — data tensor not available (xsub active).")
            return
        if not self.train:
            print("[xcond_boost] Skipped — test split.")
            return

        _use_cond_sums = (hasattr(self, '_cond_sums')
                          and self._cond_sums is not None)
        if not _use_cond_sums:
            print("[xcond_boost] Skipped — _cond_sums not available "
                  "(requires mix_avg_repetitions).")
            return

        n_classes = self.n_cls
        n_cond_per_class = 10
        T = self.trials_per_condition
        cond_shape = self._cond_sums.shape[1:]

        train_conds_set = set(train_cond_indices)
        img_feat_norm = F.normalize(self.img_features.float(), dim=-1)

        n_total_conds = self.data.shape[0] // T
        self._xcond_neighbor_sums = torch.zeros(
            n_total_conds, *cond_shape, dtype=torch.float)
        self._xcond_n_neighbors = torch.zeros(
            n_total_conds, dtype=torch.long)
        self._xcond_blend_alpha = blend_alpha

        n_boosted = 0
        for cls in range(n_classes):
            class_conds = list(range(cls * n_cond_per_class,
                                     (cls + 1) * n_cond_per_class))
            train_cls_conds = [c for c in class_conds if c in train_conds_set]

            if len(train_cls_conds) < 2:
                continue

            effective_topn = min(topn, len(train_cls_conds) - 1)

            feats = img_feat_norm[train_cls_conds]
            sim = feats @ feats.T

            for i, ci in enumerate(train_cls_conds):
                sims_i = sim[i].clone()
                sims_i[i] = -float('inf')
                _, topk_local = sims_i.topk(effective_topn)

                neighbors = [train_cls_conds[j]
                             for j in topk_local.tolist()]

                nb_sum = torch.zeros(cond_shape, dtype=torch.float)
                for c in neighbors:
                    nb_sum = nb_sum + self._cond_sums[c].float()

                self._xcond_neighbor_sums[ci] = nb_sum
                self._xcond_n_neighbors[ci] = len(neighbors)
                n_boosted += 1

        typical_eff = min(topn, n_cond_per_class - 2)
        print(f"[xcond_boost] {n_boosted} conditions boosted "
              f"(top-{topn} neighbors, blend α={blend_alpha:.2f}, "
              f"effective noise reduction from {typical_eff}×{T}="
              f"{typical_eff * T} neighbor trials)")

    def Textencoder(self, text):
            dev = "cuda:0" if torch.cuda.is_available() else "cpu"
            vlmodel, _ = _load_vl_model(dev)
            text_inputs = torch.cat([clip.tokenize(t) for t in text]).to(dev)

            with torch.no_grad():
                text_features = vlmodel.encode_text(text_inputs)
            del vlmodel
            torch.cuda.empty_cache()
            return text_features

    def ImageEncoder(self, images):
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        vlmodel, preprocess_fn = _load_vl_model(dev)
        batch_size = 20
        image_features_list = []

        def _prepare_image(path):
            image = Image.open(path).convert("RGB")
            if self.image_square_mode == "resize":
                image = _resize_to_square(image)
            elif self.image_square_mode == "pad":
                image = _pad_to_square(image)
            elif self.image_square_mode == "centercrop":
                image = _centercrop_to_square(image)
            return image

        for i in range(0, len(images), batch_size):
            batch_images = images[i:i + batch_size]
            image_inputs = torch.stack([
                preprocess_fn(_prepare_image(img))
                for img in batch_images
            ]).to(dev)

            with torch.no_grad():
                batch_image_features = vlmodel.encode_image(image_inputs)

            image_features_list.append(batch_image_features.cpu())

        del vlmodel
        torch.cuda.empty_cache()
        image_features = torch.cat(image_features_list, dim=0)
        return image_features

    def PatchEncoder(self, images, pool_mode='mean'):
        """Extract patch token features for all images.

        Uses a forward hook on the last OpenCLIP transformer ResBlock to capture
        all patch tokens (positions 1…N, excluding CLS at 0).

        For ViT-H/14: D_patch = 1280, N_patches = 256 (224 / 14)².

        Args:
            pool_mode: 'mean', 'multi_stat', or 'full_seq'.

        Returns:
            pool_mode='mean':       (N, D_patch)
            pool_mode='multi_stat': (N, 3*D_patch)
            pool_mode='full_seq':   (N, N_patches, D_patch)
        """
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        vlmodel, preprocess_fn = _load_vl_model(dev)
        batch_size = 20
        patch_features_list = []

        def _prepare_image(path):
            image = Image.open(path).convert("RGB")
            if self.image_square_mode == "resize":
                image = _resize_to_square(image)
            elif self.image_square_mode == "pad":
                image = _pad_to_square(image)
            elif self.image_square_mode == "centercrop":
                image = _centercrop_to_square(image)
            return image

        for i in range(0, len(images), batch_size):
            batch_images = images[i:i + batch_size]
            image_inputs = torch.stack([
                preprocess_fn(_prepare_image(img))
                for img in batch_images
            ]).to(dev)
            pf = _extract_patch_tokens_openclip(vlmodel, image_inputs,
                                                pool_mode=pool_mode)
            patch_features_list.append(pf)

        del vlmodel
        torch.cuda.empty_cache()
        return torch.cat(patch_features_list, dim=0)

    def __getitem__(self, index):
        # Get the data and label corresponding to "index"
        # index: (subjects * classes * 10 * 4)
        label = self.labels[index]

        if self.xsub_trial_pool > 0:
            # ── Cross-subject trial pooling (scheme B) — contiguous cache path ──
            # xsub_data shape: (n_images, n_sub*T, C, T_eeg).
            # All n_sub*T trials for an image are in a 2.3 MB contiguous block;
            # selecting k rows from within it is cache-friendly (vs. the old
            # scattered-index path across 37.5 GB which caused 36 cache misses).
            T   = self.trials_per_condition
            spb = self.n_cls * 10 * T
            local_idx = index % spb         # position within single-subject block
            img_idx   = local_idx // T      # which of the n_cls*10 images
            pool_size = self._xsub_pool_size
            k_max = min(self.xsub_trial_pool, pool_size)
            k_min = min(4, k_max)
            # Bias-toward-larger-k sampling (same distribution as MixAvgReps)
            k = random.choices(range(k_min, k_max + 1),
                               weights=range(k_min, k_max + 1))[0]
            # Python random.sample is faster than torch.randperm for small pools
            col_idx = random.sample(range(pool_size), k)
            x = self.xsub_data[img_idx, col_idx].mean(0)   # (C, T_eeg)

        else:
            x = self.data[index]

        exact_k = self.avg_repetitions_k
        if (
            self._validation_average_mask is not None
            and bool(self._validation_average_mask[index])
        ):
            exact_k = self._validation_avg_repetitions_k
        if self.xsub_trial_pool == 0 and exact_k > 0:
            ci = index // self.trials_per_condition
            x = _uniform_exact_k_average(
                self.data,
                index=index,
                trials_per_condition=self.trials_per_condition,
                k=exact_k,
                condition_sum=self._cond_sums[ci],
            )
        elif self.xsub_trial_pool == 0 and self.mix_avg_repetitions:
            T = self.trials_per_condition
            ci = index // T
            base = ci * T
            if not self.mix_diverse_k:
                # Default: always average all T trials — same high-SNR behavior as
                # Brain-HIVE avg_trials=True (deterministic, no augmentation noise).
                k = T
            else:
                # Diversity mode: biased random k∈{k_min..T} for augmentation.
                k_min = 1 if self.mix_include_single else 2
                k_range = list(range(k_min, T + 1))
                k = random.choices(k_range, weights=k_range)[0]

            if k == 1:
                pass
            elif self.mix_robust_median and k >= 3:
                if k == T:
                    x = self._cond_median_k4[ci]
                else:
                    o = random.sample(range(T), 3)
                    a, b, c = (self.data[base + o[0]],
                               self.data[base + o[1]],
                               self.data[base + o[2]])
                    x = torch.max(torch.min(a, b),
                                  torch.min(torch.max(a, b), c))
            elif self.mix_quality_weight:
                offsets = random.sample(range(T), k)
                w = self._quality_weights[ci, offsets]
                w = w / w.sum()
                x = self.data[base + offsets[0]] * w[0].item()
                for i in range(1, k):
                    x.add_(self.data[base + offsets[i]], alpha=w[i].item())
            elif self.mix_weight_dirichlet:
                offsets = random.sample(range(T), k)
                if k == 2:
                    alpha = random.random()
                    x = torch.lerp(self.data[base + offsets[0]],
                                   self.data[base + offsets[1]], alpha)
                else:
                    w = torch.rand(k)
                    w /= w.sum()
                    x = self.data[base + offsets[0]] * w[0].item()
                    for i in range(1, k):
                        x.add_(self.data[base + offsets[i]], alpha=w[i].item())
            else:
                # Determine which trial offsets to use
                drop_idx = None
                if k == T:
                    offsets = list(range(T))
                elif k == T - 1:
                    drop_idx = random.randint(0, T - 1)
                    offsets = [j for j in range(T) if j != drop_idx]
                else:
                    offsets = random.sample(range(T), 2)

                if self.mix_coherence_avg:
                    # Frequency-domain coherent averaging with ITC soft mask
                    trials = torch.stack([self.data[base + o] for o in offsets])
                    x = _coherence_average(trials)
                else:
                    # Fast path using precomputed sums
                    if k == T:
                        x = self._cond_sums[ci] * (1.0 / T)
                    elif k == T - 1:
                        x = (self._cond_sums[ci] - self.data[base + drop_idx]) / float(k)
                    else:
                        x = (self.data[base + offsets[0]] + self.data[base + offsets[1]]) * 0.5

        # ── Cross-condition soft blending (xcond_boost) ───────────────────
        # Blend a small fraction of visually similar neighbors' EEG into the
        # current sample.  Target (image CLS) is UNCHANGED — this is pure
        # noise reduction, not signal replacement.
        _xcond_nb = getattr(self, '_xcond_neighbor_sums', None)
        if _xcond_nb is not None and self.xsub_trial_pool == 0:
            T_xc = self.trials_per_condition
            ci_xc = index // T_xc
            n_nb = self._xcond_n_neighbors[ci_xc].item()
            alpha = self._xcond_blend_alpha
            if n_nb > 0 and alpha > 0:
                nb_avg = self._xcond_neighbor_sums[ci_xc] / (n_nb * T_xc)
                x = (1.0 - alpha) * x + alpha * nb_avg

        if self.augment_scale_range > 0:
            scale = 1.0 + (random.random() * 2 - 1) * self.augment_scale_range
            x = x * scale

        if self.augment_noise_std > 0:
            x = x + torch.randn_like(x) * self.augment_noise_std

        if self.augment_channel_drop > 0:
            mask = (torch.rand(x.shape[0]) > self.augment_channel_drop).float()
            x = x * mask.unsqueeze(1)

        if self.augment_time_shift > 0:
            shift = random.randint(-self.augment_time_shift, self.augment_time_shift)
            if shift != 0:
                x = torch.roll(x, shifts=shift, dims=-1)

        if self.custom_preprocess_v1:
            text_index = int(index)
            img_index = int(index)
        elif self.pictures is None:
            if self.classes is None:
                T_train = self.trials_per_condition
                index_n_sub_train = self.n_cls * 10 * T_train
                index_n_sub_test = self.n_cls * 1 * 80
            else:
                index_n_sub_test = len(self.classes)* 1 * 80
                index_n_sub_train = len(self.classes)* 10 * 4
            # text_index: classes
            if self.train:
                text_index = (index % index_n_sub_train) // (10 * T_train)
            else:
                text_index = (index % index_n_sub_test)
            # img_index: classes * 10
            if self.train:
                img_index = (index % index_n_sub_train) // T_train
            else:
                img_index = (index % index_n_sub_test)
        else:
            if self.classes is None:
                T_train = self.trials_per_condition
                index_n_sub_train = self.n_cls * 1 * T_train
                index_n_sub_test = self.n_cls * 1 * 80
            else:
                index_n_sub_test = len(self.classes)* 1 * 80
                index_n_sub_train = len(self.classes)* 1 * 4
            # text_index: classes
            if self.train:
                text_index = (index % index_n_sub_train) // T_train
            else:
                text_index = (index % index_n_sub_test)
            # img_index: classes * 10
            if self.train:
                img_index = (index % index_n_sub_train) // T_train
            else:
                img_index = (index % index_n_sub_test)
        # print("text_index", text_index)
        # print("self.text", self.text)
        # print("self.text", len(self.text))
        text = self.text[text_index]
        img = self.img[img_index]
        
        text_features = self.text_features[text_index]
        img_features = self.img_features[img_index]
        
        item = (x, label, text, text_features, img, img_features, img_index)
        if not self.return_subject_id:
            return item

        if self.xsub_trial_pool > 0:
            raise RuntimeError(
                "return_subject_id is incompatible with xsub_trial_pool: a "
                "pooled sample contains trials from multiple subjects")
        if not self.loaded_subjects:
            raise RuntimeError("No loaded subject is available for subject-id tagging")

        samples_per_subject = len(self.labels) // len(self.loaded_subjects)
        subject_position = min(index // samples_per_subject,
                               len(self.loaded_subjects) - 1)
        subject_name = self.loaded_subjects[subject_position]
        match = re.search(r'\d+$', subject_name)
        if match is None:
            raise ValueError(f"Cannot parse subject id from {subject_name!r}")
        # SubjectEmbedding has ten rows indexed 0..9.  Historical BHA code
        # passed one-based suffixes directly, leaving row 0 unused and making
        # sub-10 out of range.  Tagged batches intentionally use zero-based ids.
        subject_id = int(match.group()) - 1
        return item + (subject_id,)

    def __len__(self):
        return self.labels.shape[0]  # self.data may be None when xsub_data cache is active
