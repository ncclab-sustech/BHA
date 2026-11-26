#!/usr/bin/env python3
"""Protocol-aware retrieval evaluation.

Within-subject: replay the Stage-2 checkpoint and score with the gated
composition.  Leave-one-subject-out: score the Stage-1 BrainViT output against
the frozen fused visual target; no Stage-2 module is built.  ``--stage-dir``
only has to contain a ``config.json`` naming the checkpoints and data paths.
Raw and CSLS (k = 2, 4, 10, 20) Top-1/Top-5 are written to
``default_metrics.json``.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


@torch.no_grad()
def pretrained_loso_scores(config, device='cuda:0'):
    """Use the original Stage 1 weights, with no Stage 2 modules instantiated.

    Keep FP32 extraction and CPU visual fusion, as in the original pretrained
    evaluator. BF16 joint-model inference is a different numerical protocol.
    """
    from bha.models.encoders.encoder_factory import build_encoder
    from bha.models.encoders.atms import build_fusion_projector
    from bha.evaluation.retrieval.metrics import EEGDataset, extract_eeg_features
    from bha.data.eeg_montage import assert_things_eeg2_channel_order, assert_things_eeg2_dataset_files
    from bha.training.retrieval.trainer import load_tensor, EXPERT_FILES, seed_everything
    from bha.data.visual_cache import activate_cache_manifest

    c = config
    modality = c['modality']
    assert modality in ('eeg', 'meg') and c['evaluation_protocol'] == 'strict_loso'
    assert c['disable_subject_token']
    subject_count = 4 if modality == 'meg' else 10
    channels, samples = (271, 201) if modality == 'meg' else (63, 250)
    assert set(c['train_subjects'].split(',')) == {f'sub-{i:02d}' for i in range(1, subject_count + 1)} - {c['subject']}
    assert c['experts'] == dict(openclip=1024, dinov2l=1024, mae=1024, dfn=768)
    activate_cache_manifest(c)
    seed_everything(c['seed'])
    dataset_type = EEGDataset
    if modality == 'meg':
        from bha.data.things_meg import MEGDataset
        from bha.data.meg_montage import assert_things_meg_channel_order
        dataset_type = MEGDataset
        normalization = json.loads((Path(c['data_root']) / 'normalization_manifest.json').read_text())
        assert normalization['outer_subject'] == c['subject']
        assert set(normalization['seen_subjects']) == set(c['train_subjects'].split(','))
        assert not normalization['forbidden_paths_read']
        assert Path(normalization['outer_test_output']).parent.parent == Path(c['data_root'])
    else:
        assert_things_eeg2_dataset_files(c['data_root'], [c['subject']], splits=('test',))
    ds = dataset_type(c['data_root'], subjects=[c['subject']], train=False,
                    img_directory_training=c['training_images'], img_directory_test=c['test_images'],
                    features_path=str(Path(c['openclip_test']).parent))
    check_channels = assert_things_meg_channel_order if modality == 'meg' else assert_things_eeg2_channel_order
    check_channels(ds.ch_names, context='default pretrained BrainViT LOSO')
    batches = list(DataLoader(ds, batch_size=512, shuffle=False, num_workers=0))
    assert len(ds) == 200 and len(batches) == 1 and batches[0][0].shape == (200, channels, samples)
    assert torch.equal(torch.as_tensor(batches[0][6]), torch.arange(200))
    brain = build_encoder('brainvit', num_channels=channels, num_latents=1024, eeg_time_window=[0, samples],
                          num_queries=c['num_queries'], readout_type=c['brainvit_readout'],
                          electrode_position_encoding=c['electrode_position_encoding'],
                          temporal_position_encoding=c['temporal_position_encoding'],
                          transformer_layers=c['transformer_layers'], model_dim=250, ff_dim=None,
                          transformer_heads=4, private_adapter_rank=0, private_adapter_scale=1.,
                          train_visual_probability=0.)
    brain.load_state_dict(torch.load(c['init_checkpoint'], map_location='cpu', weights_only=False), strict=True)
    brain.to(device).eval().requires_grad_(False)
    query = extract_eeg_features(c['subject'], brain, batches, device, eval_embed_avg=1,
                                eval_aug_noise_std=0, time_window=[0, samples],
                                zero_based_subject_ids=True, disable_subject_token=True)
    # The CLS input is OpenCLIP; fusion_type lists the three additional teachers.
    fusion = build_fusion_projector(fusion_type='mae,dinov2l,dfn', fusion_arch=c['shared_fusion_arch'],
                                    out_dim=1024, hidden_dim=c['shared_fusion_hidden_dim'], cls_dim=1024,
                                    extra_source_dims={'dinov2l': 1024, 'mae': 1024, 'dfn': 768},
                                    proj_depth=c['shared_fusion_proj_depth'],
                                    refine_depth=c['shared_fusion_refine_depth'])
    fusion.load_state_dict(torch.load(c['init_shared_visual_projector'], map_location='cpu', weights_only=False), strict=True)
    fusion.eval().requires_grad_(False)
    features = {name: load_tensor(Path(c[f'{name}_test']), EXPERT_FILES[name]) for name in c['experts']}
    gallery = fusion(features['openclip'], dinov2l=features['dinov2l'], mae=features['mae'], dfn=features['dfn'])
    assert query.shape == gallery.shape == (200, 1024)
    return (F.normalize(query.float(), dim=-1) @ F.normalize(gallery.float(), dim=-1).T).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage-dir', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--runtime-module', default='bha.evaluation.retrieval.shared_readout',
                    help='Module that replays the Stage-2 checkpoint for within-subject evaluation')
    a = ap.parse_args()
    from bha.paths import resolve_config
    c = resolve_config(json.loads((a.stage_dir / 'config.json').read_text()))
    runtime_module = a.runtime_module
    from bha.evaluation.retrieval.score_metrics import metrics

    torch.set_num_threads(4)
    if c['evaluation_protocol'] == 'within_subject':
        assert c.get('grouped_h_input') and c['freeze_brain'] and not c['grouped_head_input']
        subprocess.run([sys.executable, '-m', runtime_module,
                        '--stage-dir', str(a.stage_dir), '--output', str(a.output)], check=True)
        with np.load(a.output / 'scores.npz') as scores:
            raw = scores['fused_raw'].copy()
        info = dict(default_readout='gated', checkpoint=str(a.stage_dir / 'best_raw_top1.pt'),
                    native_experts_and_gating_executed=True, stage2_adapter_and_shared_head_executed=True,
                    inference_precision='BF16, matching joint-stage evaluator')
    else:
        assert c['evaluation_protocol'] == 'strict_loso'
        a.output.mkdir(parents=True, exist_ok=False)
        raw = pretrained_loso_scores(c)
        info = dict(default_readout='pretrained', modality=c['modality'], subject=c['subject'],
                    evaluation_protocol='strict_loso', train_subjects=c['train_subjects'].split(','),
                    target_adaptation=False, checkpoint=c['init_checkpoint'],
                    visual_projector=c['init_shared_visual_projector'], visual_sources=list(c['experts']),
                    native_experts_and_gating_executed=False, stage2_adapter_and_shared_head_executed=False,
                    inference_precision='FP32, matching pretrained evaluator', subject_token_enabled=False)
    np.savez_compressed(a.output / 'default_scores.npz', raw=raw)
    (a.output / 'default_metrics.json').write_text(json.dumps(dict(
        **info, config_source=str(a.stage_dir / 'config.json'),
        metrics={('raw' if k == 0 else f'csls{k}'): metrics(raw, k) for k in (0, 2, 4, 10, 20)}), indent=2))
    (a.output / 'DEFAULT_COMPLETED').write_text('Within: Stage 2 gated; LOSO: pretrained BrainViT against CFMD fusion.\n')


if __name__ == '__main__':
    main()
