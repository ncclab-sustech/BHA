"""Dataset registry used by the pipeline launchers.

A dataset is described once: its modality, input shape, subjects, where its
recordings, stimuli and cached targets live below ``BHA_DATA_ROOT``, and the
dataset-specific Stage-1 options.  The launchers in :mod:`bha.pipelines` only
read this description, so a further dataset is added with one
:func:`register_dataset` call (plus a data module and the trainer branches the
modality needs; see ``docs/architecture.md``).
"""
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

from bha.paths import DATA_ROOT

TEACHERS = (
    # name, layer, feature dimension, checkpoint below BHA_PRETRAINED_ROOT
    ('dinov2l', 12, 1024, 'vision/dinov2_vitl14/dinov2_vitl14_pretrain.pth'),
    ('mae', 18, 1024, 'vision/mae_vitl16/mae_pretrain_vit_large.pth'),
    ('dfn', 6, 768, 'vision/dfn_public'),
)
OPENCLIP_CHECKPOINT = 'vision/openclip_vith14_laion2b/open_clip_model.safetensors'
IP_ADAPTER = 'ip-adapter/sdxl_models/ip-adapter_sdxl_vit-h.safetensors'
SDXL_TURBO = 'sdxl-turbo'
SDXL_BASE = 'stable-diffusion-xl-base-1.0'


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    modality: str                      # value of the trainers' --modality
    subjects: tuple
    channels: int
    samples: int
    train_images_count: int
    within_data: str                   # relative to the data root
    loso_data: str                     # may contain {subject}
    train_images: str
    test_images: str
    openclip: str
    teachers: str
    vae128: str = None                 # 128-px SDXL-VAE latents (EEG semantic stage)
    vae512: str = None                 # 512-px SDXL-VAE latents
    vae512_generator: str = None       # generator folder whose VAE encodes the 512-px targets
    stage1_args: tuple = ()            # dataset-specific Stage-1 options
    stage1_averaging: str = 'eeg'      # key of signal_averaging_defaults
    extra_env: dict = field(default_factory=dict)   # name -> path relative to the data root
    reconstruction: str = None         # 'eeg' (semantic + spatial trainers) or 'meg' (joint trainer)
    # --- datasets beyond THINGS-EEG2 / THINGS-MEG (defaults keep those two unchanged) ---
    switch: bool = False               # pass --dataset <name> to the trainers (bha.data.dataset_switch)
    position: str = 'learned_id_plus_montage_rope_2d'   # BrainViT sensor-position encoding
    time_window: int = None            # samples kept of one recording row (default: samples)
    test_images_count: int = 200
    recipe: str = 'two-stage'          # default retrieval recipe of `bha run-retrieval`
    recipes: tuple = ('two-stage', 'three-stage')   # recipes defined for the dataset
    protocols: tuple = ('within', 'loso')           # protocols defined for the dataset
    variants: tuple = ()               # data variants; folders may contain {variant}; first = default
    variant_env: dict = field(default_factory=dict)      # variant -> {environment variable: value}
    variant_train_images: dict = field(default_factory=dict)   # variant -> training image count
    joint_subjects: tuple = ()         # one model trained on these subjects (cell label = subjects[0])
    eval_subjects: tuple = ()          # subjects scored for a joint model
    recon_profile: str = None          # reconstruction profile below configs/reconstruction/
    extraction: dict = field(default_factory=dict)  # folders/counts used by `bha extract-features`

    def variant(self, name=None):
        """This dataset with ``{variant}`` resolved in its folders (``name=None``: default)."""
        if not self.variants:
            if name:
                raise SystemExit(f'{self.name} has no data variants')
            return self
        name = name or self.variants[0]
        if name not in self.variants:
            raise SystemExit(f'{self.name} has no variant {name!r}; available: {self.variants}')
        fields = ('within_data', 'loso_data', 'train_images', 'test_images', 'openclip', 'teachers', 'vae512')
        values = {key: getattr(self, key).format(variant=name) for key in fields if getattr(self, key)}
        return replace(self, **values, variants=(name,),
                       train_images_count=self.variant_train_images.get(name, self.train_images_count))

    def paths(self, protocol, subject, data_root=None):
        """Absolute input locations of one (protocol, subject) cell."""
        root = Path(data_root) if data_root else DATA_ROOT
        data = self.within_data if protocol == 'within' else self.loso_data.format(subject=subject)
        openclip = root / self.openclip
        teachers = root / self.teachers
        values = dict(
            data=root / data,
            train_images=root / self.train_images,
            test_images=root / self.test_images,
            openclip=openclip,
            openclip_train=openclip / 'ViT-H-14_features_train.pt',
            openclip_test=openclip / 'ViT-H-14_features_test.pt',
            openclip_manifest=openclip / 'manifest.json',
            teachers=teachers,
            vae128=root / self.vae128 if self.vae128 else None,
            vae512=root / self.vae512 if self.vae512 else None,
        )
        for name, layer, _, _ in TEACHERS:
            for split in ('train', 'test'):
                values[f'{name}_{split}'] = teachers / name / f'{name}_layer{layer}_cls_{split}.pt'
        return SimpleNamespace(**values)

    def training_subjects(self, protocol, subject):
        if self.joint_subjects:
            return list(self.joint_subjects)
        if protocol == 'within':
            return [subject]
        return [s for s in self.subjects if s != subject]

    def environment(self, data_root=None):
        root = Path(data_root) if data_root else DATA_ROOT
        values = {name: str(root / relative) for name, relative in self.extra_env.items()}
        if self.variants:
            values.update(self.variant_env.get(self.variants[0], {}))
        return values


DATASETS = {}


def register_dataset(spec):
    DATASETS[spec.name] = spec
    return spec


def get_dataset(name):
    try:
        return DATASETS[name]
    except KeyError:
        raise SystemExit(f'Unknown dataset {name!r}; registered: {sorted(DATASETS)}') from None


register_dataset(DatasetSpec(
    name='things-eeg2', modality='eeg',
    subjects=tuple(f'sub-{i:02d}' for i in range(1, 11)),
    channels=63, samples=250, train_images_count=16540,
    within_data='THINGS-EEG2/Preprocessed_data_250Hz',
    loso_data='THINGS-EEG2/Preprocessed_data_250Hz',
    train_images='THINGS-EEG2/images_set/training_images',
    test_images='THINGS-EEG2/images_set/test_images',
    openclip='THINGS-EEG2/OpenCLIP/ViT-H-14_eval',
    teachers='vision_cls',
    vae128='THINGS-EEG2/features/sdxl_vae_z_res128',
    vae512='THINGS-EEG2/features/sdxl_vae_z_res512', vae512_generator=SDXL_BASE,
    stage1_args=('--loss_type', 'symmetric_clip', '--grouped_clip_weight', '1.0',
                 '--batch_size', '1024', '--brainvit_train_visual_probability', '0.5'),
    stage1_averaging='eeg',
    reconstruction='eeg',
))

register_dataset(DatasetSpec(
    name='things-meg', modality='meg',
    subjects=tuple(f'sub-{i:02d}' for i in range(1, 5)),
    channels=271, samples=201, train_images_count=19848,
    within_data='THINGS_MEG/ds004212/derivatives/preprocessed_npy_zscore',
    loso_data='THINGS_MEG/ds004212/derivatives/preprocessed_npy_strict_loso_seen_stats/outer-{subject}',
    train_images='THINGS_MEG/images_set/training_images/images',
    test_images='THINGS_MEG/images_set/test_images/images',
    openclip='THINGS_MEG/features/OpenCLIP/ViT-H-14',
    teachers='THINGS_MEG/features/vision_cls',
    vae512='THINGS_MEG/features/sdxl_vae_z_res512', vae512_generator=SDXL_TURBO,
    stage1_args=('--loss_type', 'grouped_clip', '--grouped_clip_weight', '0.50',
                 '--batch_size', '256', '--brainvit_train_visual_probability', '0'),
    stage1_averaging='meg',
    extra_env={'THINGS_MEG_BIDS_ROOT': 'THINGS_MEG/ds004212'},
    reconstruction='meg',
))

# NSD (7T fMRI): THINGS-MEG recipe behind a per-subject linear voxel tokenizer.  One
# model is trained on all eight subjects (cell label ``joint8``); a recording row is the
# padded voxel vector plus the subject index (17,907 + 1 columns), which the tokenizer
# maps to the 128 x 32 BrainViT input.  Variants: ``session`` (z-score per session over
# all trials) and ``train-stats`` (training-trial statistics only, MindEye2 protocol).
register_dataset(DatasetSpec(
    name='nsd', modality='meg', switch=True, recipe='three-stage',
    recipes=('three-stage',), protocols=('within',),
    subjects=('joint8',), joint_subjects=tuple(f'sub-{i:02d}' for i in range(1, 9)),
    eval_subjects=('sub-01', 'sub-02', 'sub-05', 'sub-07'),
    channels=128, samples=32, time_window=17908, position='learned_id',
    train_images_count=69566, test_images_count=1000,
    variants=('session', 'train-stats'),
    within_data='NSD/bha/prepared/{variant}/data', loso_data='NSD/bha/prepared/{variant}/data',
    train_images='NSD/bha/images/all', test_images='NSD/bha/images/shared1000',
    openclip='NSD/bha/features/OpenCLIP/ViT-H-14', teachers='NSD/bha/features/vision_cls',
    vae512='NSD/bha/features/sdxl_vae_z_res512', vae512_generator=SDXL_TURBO,
    stage1_args=('--loss_type', 'grouped_clip', '--grouped_clip_weight', '0.50',
                 '--batch_size', '255', '--brainvit_train_visual_probability', '0',
                 '--save_interval', '100000', '--use_batch_subject_ids',
                 '--disable_subject_token', '--eval_disable_subject_token'),
    stage1_averaging='nsd', reconstruction='meg', recon_profile='nsd_default.json',
    # all 73,000 stimuli are encoded once; `bha prepare-nsd tables` slices the training tables
    extraction=dict(root='NSD/bha/features_raw', train_count=73000, test_count=1000, vae_splits=('train',)),
))

# TVSD (macaque multi-unit activity): THINGS-MEG recipe, one model per animal
# (sub-01 = monkey N, 960 channels; sub-02 = monkey F, 1,024), 5 time bins.  Variants:
# ``zeroshot`` (the 100 test concepts removed from training; reported) and ``official``.
register_dataset(DatasetSpec(
    name='tvsd', modality='meg', switch=True, recipe='three-stage',
    recipes=('three-stage',), protocols=('within',),
    subjects=('sub-01', 'sub-02'), channels=1024, samples=5, position='learned_id',
    train_images_count=21048, test_images_count=100,
    variants=('zeroshot', 'official'),
    variant_env={'zeroshot': {'BHA_TVSD_TRAIN_CLASSES': '1754'},
                 'official': {'BHA_TVSD_TRAIN_CLASSES': '1854'}},
    variant_train_images={'zeroshot': 21048, 'official': 22248},
    within_data='TVSD/bha/{variant}/data', loso_data='TVSD/bha/{variant}/data',
    train_images='TVSD/bha/{variant}/images_set/training_images',
    test_images='TVSD/bha/{variant}/images_set/test_images',
    openclip='TVSD/bha/{variant}/features/OpenCLIP/ViT-H-14',
    teachers='TVSD/bha/{variant}/features/vision_cls',
    vae512='TVSD/bha/{variant}/features/sdxl_vae_z_res512', vae512_generator=SDXL_TURBO,
    stage1_args=('--loss_type', 'grouped_clip', '--grouped_clip_weight', '0.50',
                 '--batch_size', '256', '--brainvit_train_visual_probability', '0'),
    stage1_averaging='meg', reconstruction='meg', recon_profile='tvsd_default.json',
))
