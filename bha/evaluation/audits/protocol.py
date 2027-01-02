#!/usr/bin/env python3
"""Fail-closed protocol checks run by the retrieval launcher around training.

``data``       before Stage 1: the cell reads exactly the recordings its
               protocol allows (and, for THINGS-MEG leave-one-subject-out, the
               normalization fitted without the held-out subject).
``stage1``     after Stage 1: the checkpoint uses the canonical sensor readout.
``three-stage`` after the three-stage recipe: both readout configurations match
               the intended architecture and protocol.
"""
import argparse
import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def data_audit(args):
    train = args.train_subjects.split(',')
    everyone = args.all_subjects.split(',')
    outer, protocol = args.subject, args.protocol
    expected = [outer] if protocol == 'within' else [s for s in everyone if s != outer]
    require(train == expected, f'train subjects mismatch: {train} != {expected}')
    require((outer in train) == (protocol == 'within'), 'held-out subject membership mismatch')
    if args.modality == 'eeg':
        from bha.data.eeg_montage import assert_things_eeg2_dataset_files
        assert_things_eeg2_dataset_files(str(args.data_root), train if protocol == 'within' else train + [outer])
        return dict(status='passed', protocol=protocol, outer=outer, train_subjects=train,
                    canonical_channels=63)
    from bha.data.meg_montage import things_meg_subject_montage_xy
    required = ([(outer, 'training'), (outer, 'test')] if protocol == 'within'
                else [(subject, 'training') for subject in train] + [(outer, 'test')])
    for subject, split in required:
        path = args.data_root / subject / f'preprocessed_meg_{split}.pkl'
        require(path.is_file() and path.stat().st_size > 100_000_000, f'missing/short data: {path}')
    if protocol == 'loso':
        forbidden = args.data_root / outer / 'preprocessed_meg_training.pkl'
        require(not forbidden.exists(), f'held-out training file present: {forbidden}')
        manifest = json.loads((args.data_root / 'normalization_manifest.json').read_text())
        require(manifest.get('protocol') == 'strict_zero_calibration_loso', 'wrong LOSO normalization protocol')
        require(manifest.get('outer_subject') == outer, 'wrong LOSO outer subject')
        require(manifest.get('seen_subjects') == train, 'wrong LOSO seen subjects')
        require(manifest.get('forbidden_paths_read') == [], 'forbidden LOSO paths were read')
    xy = things_meg_subject_montage_xy()
    require(tuple(xy.shape) == (4, 271, 2) and bool(xy.isfinite().all()), f'bad montage tensor: {tuple(xy.shape)}')
    return dict(status='passed', protocol=protocol, outer=outer, train_subjects=train,
                montage=list(xy.shape))


def stage1_audit(args):
    import torch
    checkpoint = Path((args.stage_dir / 'checkpoint_path.txt').read_text().strip())
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    keys = tuple(state)
    require(any(name.startswith('sensor_readout.patch_embedding.') for name in keys),
            'Stage-1 checkpoint has no canonical sensor readout')
    require(not any(name.startswith('enc_eeg.0.latents') for name in keys),
            'Stage-1 checkpoint still contains the query resampler')
    return dict(status='passed', checkpoint=str(checkpoint), readout=args.readout,
                query_resampler_bypassed=True)


def three_stage_audit(args):
    anchor = json.loads((args.anchor / 'config.json').read_text())
    grouped = json.loads((args.grouped / 'config.json').read_text())
    for config in (anchor, grouped):
        require(config['brainvit_readout'] == args.readout, 'wrong BrainViT readout')
        require(config['temporal_position_encoding'] == 'dct_init', 'wrong temporal encoding')
        require(config['electrode_position_encoding'] == 'learned_id_plus_montage_rope_2d', 'wrong spatial encoding')
        require(config.get('modality', 'eeg') == args.modality, 'wrong modality')
        if args.protocol == 'within':
            require(config['subject_id_base'] == 0, 'wrong subject-ID base')
    if args.protocol == 'loso':
        require(grouped.get('disable_subject_token') is True, 'LOSO subject token is enabled')
        require(args.subject not in grouped.get('train_subject_list', [args.subject]), 'held-out subject was trained on')
    require(grouped['grouped_soft_experts'] is True, 'grouped experts disabled')
    require(grouped['train_grouped_soft_experts_only'] is True, 'last stage is not grouped-only')
    require(grouped['grouped_num_experts'] == 4 and grouped['grouped_expert_rank'] == 64, 'wrong K4/R64 head')
    return dict(status='passed', architecture='canonical readout, grouped-soft K4 rank 64')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='check', required=True)
    data = sub.add_parser('data')
    data.add_argument('--data-root', type=Path, required=True)
    data.add_argument('--all-subjects', required=True)
    data.add_argument('--train-subjects', required=True)
    stage1 = sub.add_parser('stage1')
    stage1.add_argument('--stage-dir', type=Path, required=True)
    three = sub.add_parser('three-stage')
    three.add_argument('--anchor', type=Path, required=True)
    three.add_argument('--grouped', type=Path, required=True)
    for command in (data, three):
        command.add_argument('--modality', choices=('eeg', 'meg'), required=True)
        command.add_argument('--protocol', choices=('within', 'loso'), required=True)
        command.add_argument('--subject', required=True)
    for command in (stage1, three):
        command.add_argument('--readout', default='sensor_atms_canonical',
                             help='Expected BrainViT readout (bha.pipelines.retrieval READOUTS).')
    for command in (data, stage1, three):
        command.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = dict(data=data_audit, stage1=stage1_audit)[args.check](args) if args.check != 'three-stage' else three_stage_audit(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
