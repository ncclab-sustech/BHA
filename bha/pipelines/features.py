"""Feature extraction: every cached visual target the trainers read.

``openclip``  deterministic OpenCLIP ViT-H/14 image embeddings (fourth teacher,
              retrieval gallery and IP-Adapter condition);
``manifest``  sha256 manifest of that cache, verified by every later stage;
``teachers``  DINOv2-L block 12, MAE-L block 18 and DFN block 6 CLS features;
``vae``       SDXL-VAE posterior means used as spatial reconstruction targets
              (128 px: SDXL-Turbo VAE; 512 px: the VAE named by the dataset).

Targets are written below the dataset's feature folders in ``BHA_DATA_ROOT``;
weights are read from ``BHA_PRETRAINED_ROOT``.
"""
import argparse
import hashlib
import json
from pathlib import Path

from bha.paths import MODELS_ROOT
from bha.pipelines.common import Steps, environment, module_command, save_json
from bha.pipelines.datasets import (DATASETS, OPENCLIP_CHECKPOINT, SDXL_BASE, SDXL_TURBO,
                                    TEACHERS, get_dataset)

STEPS = ('openclip', 'manifest', 'teachers', 'vae')
VAE_LABELS = {SDXL_TURBO: 'SDXL-Turbo frozen VAE', SDXL_BASE: 'SDXL-base frozen VAE'}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(paths, checkpoint):
    """Record the hashes of the OpenCLIP cache files under their resolved paths."""
    files = {}
    for split in ('train', 'test'):
        path = getattr(paths, f'openclip_{split}').resolve()
        files[str(path)] = dict(sha256=sha256(path), split=split)
    manifest = dict(checkpoint=str(checkpoint), files=files)
    save_json(paths.openclip_manifest, manifest)
    return manifest


def build_parser():
    parser = argparse.ArgumentParser(
        prog='bha extract-features', description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', choices=sorted(DATASETS), default='things-eeg2')
    parser.add_argument('--steps', nargs='+', choices=STEPS, default=list(STEPS))
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--data-root', type=Path, default=None, help='Overrides BHA_DATA_ROOT.')
    parser.add_argument('--pretrained-root', type=Path, default=None, help='Overrides BHA_PRETRAINED_ROOT.')
    parser.add_argument('--manifest-output', type=Path, default=None,
                        help='Write the manifest here instead of next to the OpenCLIP cache.')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--variant', default=None,
                        help='Data variant (tvsd: extract for "official"; `bha prepare-tvsd zeroshot` '
                             'derives the zero-shot tables).')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    spec = get_dataset(args.dataset).variant(args.variant)
    paths = spec.paths('within', spec.subjects[0], args.data_root)
    extraction = dict(spec.extraction)
    if extraction.get('root'):
        # Targets are extracted for a superset of the images and sliced into the
        # training tables by the dataset's preparation command (NSD).
        from bha.paths import DATA_ROOT
        root = (Path(args.data_root) if args.data_root else DATA_ROOT) / extraction['root']
        paths.openclip, paths.teachers = root / 'OpenCLIP/ViT-H-14', root / 'vision_cls'
        paths.vae512 = root / 'sdxl_vae_z_res512'
        paths.openclip_train = paths.openclip / 'ViT-H-14_features_train.pt'
        paths.openclip_test = paths.openclip / 'ViT-H-14_features_test.pt'
        paths.openclip_manifest = paths.openclip / 'manifest.json'
    if spec.switch:
        args.steps = [step for step in args.steps if step != 'manifest']
    if args.manifest_output:
        paths.openclip_manifest = args.manifest_output
    models = Path(args.pretrained_root) if args.pretrained_root else MODELS_ROOT
    steps = Steps(paths.openclip.parent / 'extraction_logs', environment(args.gpu, 42), args.dry_run)
    counts = dict(train=extraction.get('train_count', spec.train_images_count),
                  test=extraction.get('test_count', spec.test_images_count))
    images = dict(train=paths.train_images, test=paths.test_images)

    if 'openclip' in args.steps:
        for split in ('train', 'test'):
            steps.run(f'openclip_{split}', module_command(
                'bha.data.features.extract_openclip_deterministic',
                '--images-root', images[split], '--split', split, '--output-dir', paths.openclip,
                '--checkpoint', models / OPENCLIP_CHECKPOINT, '--expected-count', counts[split],
                '--device', 'cuda:0'))
    if 'manifest' in args.steps:
        if args.dry_run:
            print(f'[manifest] {paths.openclip_manifest}')
        else:
            print(json.dumps(write_manifest(paths, models / OPENCLIP_CHECKPOINT), indent=2))
    if 'teachers' in args.steps:
        for name, layer, _, checkpoint in TEACHERS:
            steps.run(f'teacher_{name}', module_command(
                'bha.data.features.extract_vision_features',
                '--model_type', name, '--ckpt_path', models / checkpoint,
                '--img_dir_train', paths.train_images, '--img_dir_test', paths.test_images,
                '--save_dir', paths.teachers, '--gpu', 'cuda:0', '--num_workers', 8, '--layer', layer))
    if 'vae' in args.steps:
        # 128-px targets use the SDXL-Turbo VAE; the VAE of the 512-px targets is
        # declared per dataset (SDXL-base for THINGS-EEG2, SDXL-Turbo for THINGS-MEG).
        for attribute, resolution, generator in (('vae128', 128, SDXL_TURBO),
                                                 ('vae512', 512, spec.vae512_generator)):
            folder = getattr(paths, attribute)
            if folder is None:
                continue
            label = VAE_LABELS[generator]
            for split in extraction.get('vae_splits', ('train', 'test')):
                common = ['--split', split, '--output-dir', folder, '--model-root', models / generator,
                          '--model-label', label, '--resolution', resolution,
                          '--expected-count', counts[split]]
                steps.run(f'{attribute}_{split}', module_command(
                    'bha.data.features.extract_sdxl_vae_z', '--images-root', images[split],
                    *common, '--device', 'cuda:0'))
                steps.run(f'{attribute}_{split}_merge', module_command(
                    'bha.data.features.extract_sdxl_vae_z', *common, '--merge-only'))


if __name__ == '__main__':
    main()
