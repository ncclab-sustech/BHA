"""THINGS-MEG dataset class — drop-in replacement for EEGDataset.

THINGS-MEG paradigm: each of 1854 object concepts has 12 unique images,
each shown once per subject.  Training split uses 1654 concepts (×12 = 19848),
test split uses 200 concepts (×12 = 2400, averaged to 200).

Data format: pickle files with keys 'meg_data', 'times', 'ch_names'.
  - meg_data: (n_samples, 271, 201) float64 — 271 MEG channels, 201 time points
  - times: (201,) — seconds [0.0 .. 1.0] at 200 Hz
  - ch_names: list of 271 channel names

Interface matches EEGDataset.__getitem__ return signature, with an optional
zero-based subject ID appended for multi-subject/LOSO training.
"""
from bha.paths import DATA_ROOT as _BHA_DATA

import gc
import random
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import pickle
from torch.nn import functional as F
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from bha.data import tvsd as tvsd_mode


model_type = 'ViT-H-14'
open_clip_cache = os.environ.get('OPEN_CLIP_CACHE_DIR', None)

_DEFAULT_MEG_FEATURES = str(_BHA_DATA / 'THINGS_MEG/features/OpenCLIP/ViT-H-14')


def _load_vl_model(device="cpu"):
    """Load OpenCLIP with deterministic inference preprocessing."""
    import open_clip
    vlmodel, _, preprocess_val = open_clip.create_model_and_transforms(
        model_type, pretrained='laion2b_s32b_b79k', precision='fp32',
        device=device, cache_dir=open_clip_cache)
    vlmodel.eval().requires_grad_(False)
    return vlmodel, preprocess_val


class MEGDataset(Dataset):
    """
    THINGS-MEG dataset with interface matching EEGDataset.
    subjects = ['sub-01', 'sub-02', 'sub-03', 'sub-04']
    """
    def __init__(self, data_path, exclude_subject=None, subjects=None, train=True,
                 time_window=[0, 1.0], classes=None, pictures=None, val_size=None,
                 img_directory_training=None, img_directory_test=None,
                 features_path=None,
                 mix_avg_repetitions=False, mix_weight_dirichlet=False,
                 mix_include_single=False, mix_quality_weight=False,
                 mix_robust_median=False, mix_coherence_avg=False,
                 mix_diverse_k=False,
                 augment_noise_std=0.0, augment_channel_drop=0.0,
                 augment_time_shift=0, augment_scale_range=0.0,
                 xsub_trial_pool=0,
                 use_patch_enhance=False,
                 patch_pool_mode='mean',
                 use_vae_enhance=False,
                 vae_features_path='',
                 extra_cls_features=None,
                 return_subject_id=False):
        self.data_path = data_path
        self.train = train
        self.return_subject_id = bool(return_subject_id)

        if img_directory_training is None:
            img_directory_training = os.path.join(
                data_path, "images_set", "training_images", "images")
        if img_directory_test is None:
            img_directory_test = os.path.join(
                data_path, "images_set", "test_images", "images")
        if features_path is None:
            features_path = _DEFAULT_MEG_FEATURES
        self.img_directory_training = img_directory_training
        self.img_directory_test = img_directory_test
        self.features_path = features_path

        self.subject_list = [d for d in os.listdir(data_path)
                             if os.path.isdir(os.path.join(data_path, d))
                             and d.startswith('sub-')]
        self.subject_list.sort()
        self.subjects = self.subject_list if subjects is None else subjects
        self.n_sub = len(self.subjects)
        self.time_window = time_window
        # --dataset tvsd: 1854 (zero-shot 1754) train / 100 test concepts.
        self.n_cls = tvsd_mode.train_classes() if train else tvsd_mode.test_classes()
        self.classes = classes
        self.pictures = pictures
        self.exclude_subject = exclude_subject
        self.val_size = val_size

        self.samples_per_class = 12
        self.trials_per_condition = 1

        self.mix_avg_repetitions = False
        self.mix_weight_dirichlet = False
        self.mix_include_single = False
        self.mix_quality_weight = False
        self.mix_robust_median = False
        self.mix_coherence_avg = False
        self.mix_diverse_k = False
        self.xsub_trial_pool = 0

        self.augment_noise_std = augment_noise_std if train else 0.0
        self.augment_channel_drop = augment_channel_drop if train else 0.0
        self.augment_time_shift = augment_time_shift if train else 0
        self.augment_scale_range = augment_scale_range if train else 0.0

        assert any(sub in self.subject_list for sub in self.subjects), \
            f"No matching subjects found. Available: {self.subject_list}, requested: {self.subjects}"

        self.data, self.labels, self.text, self.img = self.load_data()
        self.data = self.extract_meg(self.data, time_window)

        if self.classes is None and self.pictures is None:
            feat_fname = (f'{model_type}_features_train.pt' if self.train
                          else f'{model_type}_features_test.pt')
            features_dir = self.features_path
            features_filename = os.path.join(features_dir, feat_fname)
            load_path = features_filename if os.path.exists(features_filename) else None

            if load_path is not None:
                print(f"Loading pre-extracted features from: {load_path}")
                saved_features = torch.load(load_path, weights_only=False)
                from bha.data.visual_cache import validate_openclip_cache
                validate_openclip_cache(saved_features, load_path,
                                        split='train' if self.train else 'test', image_paths=self.img)
                self.text_features = saved_features['text_features']
                self.img_features = saved_features['img_features']
            else:
                if os.environ.get('BHA_OPENCLIP_MANIFEST'):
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
                                 'split': 'train' if self.train else 'test', 'normalized': False},
                }, features_filename)
                print(f"Features saved to: {features_filename}")

            self.img_patch_features = None
            self.patch_pool_mode = patch_pool_mode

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

            self.img_extra_cls = {}
            if extra_cls_features:
                split_tag = 'train' if self.train else 'test'
                for src_name, cfg_entry in extra_cls_features.items():
                    path = cfg_entry.get(f'{split_tag}_path', '')
                    if not path or not os.path.exists(path):
                        print(f"[WARN] {src_name} features not found: {path}")
                        continue
                    print(f"Loading {src_name} CLS features from: {path}")
                    raw = torch.load(path, map_location='cpu', weights_only=False)
                    if isinstance(raw, dict):
                        cls_key = cfg_entry.get('cls_key', 'cls_features')
                        feats = None
                        for k in [cls_key, 'cls_features', 'embeddings', 'features']:
                            if k in raw:
                                feats = raw[k]
                                break
                        if feats is None:
                            print(f"[WARN] {src_name}: no recognized tensor key in {path}")
                            continue
                    else:
                        feats = raw
                    cls_idx = cfg_entry.get('cls_index', None)
                    if cls_idx is not None and feats.ndim == 3:
                        feats = feats[:, cls_idx, :]
                    if feats.ndim > 2:
                        feats = feats.flatten(1)
                    self.img_extra_cls[src_name] = feats
                    print(f"[{src_name}] CLS features shape: {feats.shape}")
        else:
            self.text_features = self.Textencoder(self.text)
            self.img_features = self.ImageEncoder(self.img)

    def load_data(self):
        data_list = []
        label_list = []
        subject_id_list = []
        texts = []
        images = []

        if self.train:
            directory = self.img_directory_training
        else:
            directory = self.img_directory_test

        dirnames = [d for d in os.listdir(directory)
                    if os.path.isdir(os.path.join(directory, d))]
        dirnames.sort()

        if self.classes is not None:
            dirnames = [dirnames[i] for i in self.classes]

        for dir_name in dirnames:
            try:
                idx = dir_name.index('_')
                description = dir_name[idx + 1:]
            except ValueError:
                print(f"Skipped: {dir_name} due to no '_' found.")
                continue
            texts.append(f"This picture is {description}")

        img_directory = directory

        all_folders = [d for d in os.listdir(img_directory)
                       if os.path.isdir(os.path.join(img_directory, d))]
        all_folders.sort()

        if self.classes is None:
            for folder in all_folders:
                folder_path = os.path.join(img_directory, folder)
                all_images = [img for img in os.listdir(folder_path)
                              if img.lower().endswith(('.png', '.jpg', '.jpeg'))]
                all_images.sort()
                images.extend(os.path.join(folder_path, img) for img in all_images)
        else:
            for class_idx in self.classes:
                if class_idx < len(all_folders):
                    folder = all_folders[class_idx]
                    folder_path = os.path.join(img_directory, folder)
                    all_images = [img for img in os.listdir(folder_path)
                                  if img.lower().endswith(('.png', '.jpg', '.jpeg'))]
                    all_images.sort()
                    images.extend(os.path.join(folder_path, img) for img in all_images)

        n_imgs_per_class = len(images) // len(dirnames) if dirnames else self.samples_per_class

        print("self.subjects", self.subjects)
        print("exclude_subject", self.exclude_subject)
        for subject in self.subjects:
            if self.train:
                if subject == self.exclude_subject:
                    continue
                file_path = os.path.join(self.data_path, subject,
                                         'preprocessed_meg_training.pkl')
                print(f"Loading MEG training data: {file_path}")
                with open(file_path, 'rb') as f:
                    raw = pickle.load(f)
                meg_data = torch.from_numpy(raw['meg_data']).float().detach()
                if meg_data.ndim > 3:
                    n_ch, n_time = meg_data.shape[-2], meg_data.shape[-1]
                    meg_data = meg_data.reshape(-1, n_ch, n_time)
                times = torch.from_numpy(raw['times']).detach()
                ch_names = raw['ch_names']

                n_classes = tvsd_mode.train_classes()
                spc = self.samples_per_class
                if tvsd_mode.is_tvsd() and self.classes is None and meg_data.shape[0] != n_classes * spc:
                    raise RuntimeError(
                        f'Unexpected training rows {meg_data.shape[0]} != '
                        f'{n_classes} x {spc} in {file_path}')

                if self.classes is not None:
                    for c in self.classes:
                        start = c * spc
                        data_list.append(meg_data[start:start + spc])
                        label_list.append(
                            torch.full((spc,), c, dtype=torch.long))
                        subject_id_list.append(
                            torch.full(
                                (spc,), int(subject.rsplit('-', 1)[-1]) - 1,
                                dtype=torch.long,
                            )
                        )
                else:
                    data_list.append(meg_data)
                    labels = torch.arange(n_classes, dtype=torch.long
                                          ).repeat_interleave(spc)
                    label_list.append(labels)
                    subject_id_list.append(
                        torch.full(
                            (meg_data.shape[0],),
                            int(subject.rsplit('-', 1)[-1]) - 1,
                            dtype=torch.long,
                        )
                    )
            else:
                if subject == self.exclude_subject or self.exclude_subject is None:
                    file_path = os.path.join(self.data_path, subject,
                                             'preprocessed_meg_test.pkl')
                    print(f"Loading MEG test data: {file_path}")
                    with open(file_path, 'rb') as f:
                        raw = pickle.load(f)
                    meg_data = torch.from_numpy(raw['meg_data']).float().detach()
                    if meg_data.ndim > 3:
                        n_ch, n_time = meg_data.shape[-2], meg_data.shape[-1]
                        meg_data = meg_data.reshape(-1, n_ch, n_time)
                    times = torch.from_numpy(raw['times']).detach()
                    ch_names = raw['ch_names']

                    n_classes = tvsd_mode.test_classes()
                    # Test rows are image-major repeated presentations:
                    # 12 for THINGS-MEG, 30 for TVSD (--dataset tvsd).
                    spc = tvsd_mode.test_repetitions()
                    if tvsd_mode.is_tvsd() and meg_data.shape[0] != n_classes * spc:
                        raise RuntimeError(
                            f'Unexpected test rows {meg_data.shape[0]} != '
                            f'{n_classes} x {spc} in {file_path}')

                    for i in range(n_classes):
                        if self.classes is not None and i not in self.classes:
                            continue
                        start = i * spc
                        class_data = meg_data[start:start + spc]
                        avg_data = torch.mean(class_data, dim=0)
                        data_list.append(avg_data)
                        label_list.append(
                            torch.full((1,), i, dtype=torch.long))
                        subject_id_list.append(
                            torch.full(
                                (1,), int(subject.rsplit('-', 1)[-1]) - 1,
                                dtype=torch.long,
                            )
                        )
                else:
                    continue

        if self.train:
            data_tensor = torch.cat(data_list, dim=0)
            label_tensor = torch.cat(label_list, dim=0)
            print(f"data_tensor {data_tensor.shape}")
        else:
            data_tensor = torch.stack(data_list, dim=0)
            label_tensor = torch.cat(label_list, dim=0)
            print(f"data_tensor {data_tensor.shape}")

        if self.train and self.classes is not None:
            unique_values = list(label_tensor.numpy())
            lis = []
            for i in unique_values:
                if i not in lis:
                    lis.append(i)
            unique_values = torch.tensor(lis)
            mapping = {val.item(): index for index, val in enumerate(unique_values)}
            label_tensor = torch.tensor(
                [mapping[val.item()] for val in label_tensor], dtype=torch.long)

        self.times = times
        self.ch_names = ch_names
        self.subject_ids = torch.cat(subject_id_list, dim=0)
        self.n_imgs_per_class = n_imgs_per_class

        print(f"Data tensor shape: {data_tensor.shape}, label tensor shape: "
              f"{label_tensor.shape}, text length: {len(texts)}, image length: {len(images)}")

        return data_tensor, label_tensor, texts, images

    def extract_meg(self, meg_data, time_window):
        start, end = time_window
        indices = (self.times >= start) & (self.times <= end)
        extracted_data = meg_data[..., indices]
        return extracted_data

    def Textencoder(self, text):
        import clip as openai_clip
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        vlmodel, _ = _load_vl_model(dev)
        text_inputs = torch.cat(
            [openai_clip.tokenize(t) for t in text]).to(dev)
        with torch.no_grad():
            text_features = vlmodel.encode_text(text_inputs)
        del vlmodel
        torch.cuda.empty_cache()
        return text_features.cpu()

    def ImageEncoder(self, images):
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        vlmodel, preprocess_fn = _load_vl_model(dev)
        batch_size = 20
        image_features_list = []
        for i in range(0, len(images), batch_size):
            batch_images = images[i:i + batch_size]
            image_inputs = torch.stack([
                preprocess_fn(Image.open(img).convert("RGB"))
                for img in batch_images
            ]).to(dev)
            with torch.no_grad():
                batch_feats = vlmodel.encode_image(image_inputs)
            image_features_list.append(batch_feats.cpu())
        del vlmodel
        torch.cuda.empty_cache()
        return torch.cat(image_features_list, dim=0)

    def __getitem__(self, index):
        x = self.data[index]
        label = self.labels[index]

        if self.augment_scale_range > 0:
            scale = 1.0 + (random.random() * 2 - 1) * self.augment_scale_range
            x = x * scale

        if self.augment_noise_std > 0:
            x = x + torch.randn_like(x) * self.augment_noise_std

        if self.augment_channel_drop > 0:
            mask = (torch.rand(x.shape[0]) > self.augment_channel_drop).float()
            x = x * mask.unsqueeze(1)

        if self.augment_time_shift > 0:
            shift = random.randint(-self.augment_time_shift,
                                   self.augment_time_shift)
            if shift != 0:
                x = torch.roll(x, shifts=shift, dims=-1)

        spc = self.samples_per_class
        if self.train:
            n_samples_per_sub = self.n_cls * spc
            local_idx = index % n_samples_per_sub
            text_index = local_idx // spc
            img_index = local_idx
        else:
            text_index = index % self.n_cls
            img_index = index % self.n_cls

        text = self.text[text_index]
        text_features = self.text_features[text_index]

        if self.train:
            img_features = self.img_features[img_index]
            img = self.img[img_index]
        else:
            n_imgs_per_class = self.n_imgs_per_class
            img_features = self.img_features[
                img_index * n_imgs_per_class] if n_imgs_per_class > 1 else self.img_features[img_index]
            img = self.img[
                img_index * n_imgs_per_class] if n_imgs_per_class > 1 else self.img[img_index]

        item = (x, label, text, text_features, img, img_features, img_index)
        if self.return_subject_id:
            return item + (self.subject_ids[index],)
        return item

    def __len__(self):
        return self.labels.shape[0]


if __name__ == "__main__":
    data_path = str(_BHA_DATA / 'THINGS_MEG/ds004212/derivatives/preprocessed_npy_zscore')
    train_dataset = MEGDataset(data_path, subjects=['sub-01'], train=True)
    test_dataset = MEGDataset(data_path, subjects=['sub-01'], train=False)

    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=True)

    i = 0
    x, label, text, text_features, img, img_features, img_index = test_dataset[i]
    print(f"Index {i}, Label: {label}, text: {text}, x.shape: {x.shape}")
    print(f"img_features.shape: {img_features.shape}")
