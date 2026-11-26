#!/usr/bin/env python3
"""Replay fixed Stage-2 checkpoints: EEG LOSO uses Shared; MEG uses gating.

No training, calibration, or checkpoint selection is performed. Raw and CSLS
matrices and both directions at Top-1/3/5/10 are retained for the paper audit.
"""
import argparse
import hashlib
import os
import inspect
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from bha.models.retrieval.group_moe import BrainViTLatentMoE
from bha.evaluation.retrieval.loso import extended_topk_metrics, namespace_from_config
import bha.training.retrieval.trainer as trainer


def state_hash(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--stage-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dataset', default=None,
                        help='Registry name of the dataset; needed for tvsd, otherwise from the modality.')
    parser.add_argument('--data-root', type=Path, default=None,
                        help='Data root of this machine; default: BHA_DATA_ROOT, then the recorded paths.')
    parser.add_argument('--variant', default=None, help='Data variant of the dataset (tvsd: zeroshot | official).')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint_path = args.stage_dir / 'best_raw_top1.pt'
    reference_path = args.stage_dir / 'metrics_best_raw_top1.json'
    payload = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    from bha.data import dataset_switch
    from bha.evaluation.retrieval.locate import relocate
    from bha.pipelines.datasets import get_dataset
    if args.dataset:
        for name, value in get_dataset(args.dataset).variant(args.variant).environment(args.data_root).items():
            os.environ.setdefault(name, value)
    config = relocate(payload['config'], args.stage_dir, args.dataset, args.data_root, args.variant)
    ported = dataset_switch.apply_dataset(args.dataset, config['data_root']) in dataset_switch.PORTED
    from bha.data.visual_cache import activate_cache_manifest
    activate_cache_manifest(config)
    modality = config['modality']
    protocol = config['evaluation_protocol']
    assert modality in ('eeg', 'meg')
    assert protocol in ('within_subject', 'strict_loso')
    assert config['checkpoint_metric'] == 'raw_top1'
    assert config['shared_fusion_expert'] and config['always_on_shared_expert']
    assert config.get('anchor_visual_proj') is None
    normalization = None
    if protocol == 'strict_loso':
        count = 4 if modality == 'meg' else 10
        expected = {f'sub-{i:02d}' for i in range(1, count + 1)} - {config['subject']}
        assert set(config['train_subjects'].split(',')) == expected
        assert config['disable_subject_token']
        if modality == 'meg':
            normalization = json.loads((args.stage_dir.parent / 'normalization_manifest.json').read_text())
            assert normalization['outer_subject'] == config['subject']
            assert set(normalization['seen_subjects']) == expected
            assert not normalization['forbidden_paths_read']
            assert Path(normalization['outer_test_output']).parent.parent == Path(config['data_root'])
    trainer.seed_everything(int(config['seed']))
    torch.set_num_threads(4)
    constructor = inspect.signature(BrainViTLatentMoE.__init__).parameters
    kwargs = {name: config[name] for name in constructor if name in config}
    kwargs.update(expert_dims=config['experts'], use_visual_adapters=config['visual_adapters'],
                  num_channels=config['input_contract']['channels'] if ported else (271 if modality == 'meg' else 63),
                  sequence_length=config['input_contract']['time_samples'] if ported else (201 if modality == 'meg' else 250),
                  train_visual_probability=0.0 if modality == 'meg' else 0.5,
                  within_subject_one_based_ids=False)
    model = BrainViTLatentMoE(**kwargs)
    model.load_state_dict(payload['model'], strict=True)
    temperature = float(payload['val'].get('router_temperature', config['router_temperature_end']))
    model.set_grouped_router_runtime(temperature=temperature,
                                    force_uniform=bool(payload['val'].get('router_force_uniform', 0)))
    model.cuda().eval().requires_grad_(False)
    before = state_hash(model)
    runtime = namespace_from_config(config, 'cuda:0', 0)
    targets = {name: trainer.load_tensor(Path(config[f'{name}_test']), trainer.EXPERT_FILES[name])
               for name in model.expert_names}
    count = next(iter(targets.values())).shape[0] if ported else 200   # test images
    for name, target in targets.items():
        assert target.shape == (count, config['experts'][name]), (name, target.shape)
    dataset = trainer.make_dataset(runtime, train=False)
    assert len(dataset) == count
    if ported:
        pass   # no sensor montage (bha/data/tvsd.py)
    elif modality == 'meg':
        from bha.data.meg_montage import assert_things_meg_channel_order
        assert_things_meg_channel_order(dataset.dataset.ch_names, context='paper readout replay')
    else:
        from bha.data.eeg_montage import assert_things_eeg2_channel_order
        assert_things_eeg2_channel_order(dataset.dataset.ch_names, context='paper readout replay')
    loader = DataLoader(dataset, batch_size=config['eval_batch_size'], shuffle=False, num_workers=0)
    captured = []
    original = trainer.topk_metrics

    def capture(score):
        assert score.shape == (count, count)
        captured.append(score.detach().cpu().numpy().copy())
        return extended_topk_metrics(score)

    trainer.topk_metrics = capture
    try:
        metrics = trainer.evaluate_test(model, loader, targets, runtime)
    finally:
        trainer.topk_metrics = original
    after = state_hash(model)
    assert before == after, 'Evaluation changed model state'
    score_names = ['shared_fusion', *model.retrieval_expert_names, 'fused']
    modes = ('raw', 'csls2', 'csls10') if len(captured) == 3 * len(score_names) else ('raw', 'csls10')
    assert len(captured) == len(modes) * len(score_names)
    matrices = {f'{name}_{mode}': captured[len(modes) * i + j]
                for i, name in enumerate(score_names) for j, mode in enumerate(modes)}
    # A downloaded checkpoint folder may come without the recorded test metrics.
    reference = json.loads(reference_path.read_text()) if reference_path.is_file() else None
    parity = {}
    for name in score_names if reference is not None else ():
        current = metrics['fused'] if name == 'fused' else metrics['experts'][name]
        previous = reference['fused'] if name == 'fused' else reference['experts'][name]
        for mode in ('raw', 'csls10'):
            for key, value in previous[mode].items():
                if key.endswith(('top1', 'top5')):
                    parity[f'{name}/{mode}/{key}'] = abs(current[mode][key] - value)
    selected = 'shared_fusion' if modality == 'eeg' and protocol == 'strict_loso' else 'fused'
    selected_metrics = metrics['fused'] if selected == 'fused' else metrics['experts'][selected]
    output = dict(modality=modality, subject=config['subject'], protocol=protocol,
                  seed=config['seed'], selected_output=selected, selected=selected_metrics,
                  checkpoint=str(checkpoint_path.resolve()), checkpoint_epoch=payload['epoch'],
                  reference=str(reference_path.resolve()), checkpoint_selection='source validation raw Top-1',
                  candidate_count=count, query_count=count, normalization_manifest=normalization,
                  train_subjects=config['train_subjects'], subject_tokens_disabled=config['disable_subject_token'],
                  state_hash_before=before, state_hash_after=after, parameters_and_buffers_unchanged=before == after,
                  evaluation_only=True, target_adaptation=False, router_temperature=temperature,
                  replay_max_abs_error=max(parity.values()) if parity else None, replay_errors=parity, all_outputs=metrics)
    np.savez_compressed(args.output / 'scores.npz', **matrices)
    (args.output / 'metrics.json').write_text(json.dumps(output, indent=2) + '\n')
    (args.output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    assert not parity or max(parity.values()) < 1e-6, f'Checkpoint parity failed: {parity}'
    (args.output / 'COMPLETED').write_text(
        'Fixed checkpoint replay and parity checks passed.\n' if parity else
        'Fixed checkpoint replay; no recorded test metrics next to the checkpoint to compare with.\n')
    print(json.dumps({k: output[k] for k in ('modality', 'subject', 'protocol', 'selected_output', 'selected', 'replay_max_abs_error')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
