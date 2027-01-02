"""Retrieval pipeline: Stage 1 -> Stage 2 -> evaluation for one or more cells.

A cell is (seed, protocol, subject).  Two recipes share the same Stage 1:

``two-stage`` (main retrieval results)
    Stage 1 jointly pretrains BrainViT and the fused visual target
    (:mod:`bha.training.pretrain`).  Stage 2 freezes both and jointly trains
    the teacher-specific Group MoE readouts (:mod:`bha.training.retrieval.trainer`
    with ``--grouped-h-input``).  Within-subject cells are scored with the
    Stage-2 gated composition, leave-one-subject-out cells with the Stage-1
    output (:mod:`bha.evaluation.retrieval.default`); Stage 2 is therefore not
    trained for ``loso`` unless ``--stages`` asks for it.

``three-stage`` (frozen backbone of the reconstruction adapters)
    Stage 1 as above, then the shared/anchor readout and finally the
    grouped-soft residual experts alone, each on a frozen predecessor, followed
    by the freeze audit.  The reconstruction trainers start from its last
    checkpoint.

Outputs are written to ``<output-root>/seed<seed>/<protocol>/<subject>/``.

NSD and TVSD (``--dataset nsd`` / ``tvsd``) run the THINGS-MEG recipe with the
``three-stage`` recipe by default; their dataset-specific audits and evaluators
replace the THINGS ones (``docs/datasets/``).  ``--variant`` selects a data
variant of the dataset (TVSD: ``zeroshot`` or ``official``; NSD: ``session``
or ``train-stats``).
"""
import argparse
import json
from pathlib import Path
import sys

from bha.config.retrieval import DEFAULT_CONFIG, averaging_defaults, load_profile
from bha.paths import RUNS_ROOT
from bha.pipelines.common import (Steps, environment, module_command, run_jobs,
                                  save_json, single_file)
from bha.pipelines.datasets import DATASETS, TEACHERS, get_dataset

PRETRAIN = 'bha.training.pretrain'
TRAINER = 'bha.training.retrieval.trainer'
# BrainViT encoder readout, two rows of the paper's readout search: `temporal-spatial`
# ("Temporal + spatial conv", Modules 4 + 5; default, released checkpoints) and
# `spatial` ("Spatial conv", Module 5 alone).
READOUTS = {'temporal-spatial': 'sensor_atms_canonical', 'spatial': 'sensor_atms_spatial_only'}
READOUT = READOUTS['temporal-spatial']
POSITION = 'learned_id_plus_montage_rope_2d'
TEMPORAL = 'dct_init'
STAGES = {'two-stage': ('stage1', 'stage2', 'evaluate'),
          'three-stage': ('stage1', 'anchor', 'grouped', 'evaluate')}


def cell_root(output_root, seed, protocol, subject):
    return Path(output_root) / f'seed{seed}' / protocol / subject


def stage1_command(spec, paths, protocol, subject, seed, stage_dir, profile, smoke, options=None):
    """Stage 1: BrainViT and the four-teacher fused target, trained jointly."""
    averaging = averaging_defaults(profile, spec.stage1_averaging)
    stage = profile['training']['stage1']
    command = module_command(
        PRETRAIN,
        '--modality', spec.modality, '--data_path', paths.data,
        '--img_directory_training', paths.train_images, '--img_directory_test', paths.test_images,
        '--features_path', paths.openclip, '--features_dir', paths.openclip,
        '--output_dir', stage_dir / 'outputs', '--model_save_dir', stage_dir / 'models',
        '--subject', subject, '--model_arch', 'brainvit', '--bottleneck_dim', 1024,
        '--total_epochs', 1 if smoke else stage['epochs'], '--encoder_only_ratio', '1.0',
        '--num_workers', 0 if smoke else 6, '--micro_batch_size', 0,
        '--lr_encoder', '3e-4', '--lr_prior', '1e-3', '--prior_epochs_per_step', 1,
        '--prior_batch_size', 1024, '--prior_dropout', '0.1', '--gpu', 'cuda:0', '--seed', seed,
        '--save_interval', 10, '--val_ratio', averaging['validation_ratio'],
        '--patience', 1 if smoke else stage['patience'],
        # Stage 1 is encoder-only (--encoder_only_ratio 1.0); the prior options
        # below are inert and kept at the values of the original runs.
        '--prior_type', 'bridge', '--prior_arch', 'hybrid', '--ema_decay', '0.999',
        '--bridge_interval', 1000, '--bridge_beta_max', 20, '--x1_noise_std', '0.1',
        '--cycle_weight', '0.0', '--cycle_steps', 10, '--backward_weight', '0.1',
        '--bridge_distill_steps', 0, '--bridge_time_weight_gamma', '0.0',
        '--bridge_contrast_weight', '0.0', '--bridge_contrast_temp', '0.07', '--ip_token_weight', '0.0',
        '--loss_alpha', '0.90', '--grouped_examples_per_class', 4, '--grouped_classes_per_batch', 64,
        '--grouped_loss_mode', 'logsumexp', '--loss_clip_weight', '0.10', '--loss_mse_weight', '0.90',
        '--loss_norm_mse_weight', '0.0', '--loss_cosine_weight', '0.0', '--loss_mmd_weight', '0.0',
        '--loss_mmd_sigma', '1.0', '--loss_rsa_weight', '0.0', '--rsa_sample_size', 0,
        '--enc_ip_token_weight', '0.0', '--enc_ip_clip_weight', '0.0', '--consistency_weight', '0.0',
        '--consistency_temp', '0.07', '--snr_distill_weight', '0.0', '--guidance_scale', '0.0',
        '--cascade_prior_steps', 50, '--cascade_bridge_epochs', 500,
        '--cascade_bridge_guidance_scale', '0.0', '--dino_weight', '0.0', '--dino_mid_weight', '0.0',
        '--dino_dim', 1024, '--dino_mid_depth', '0.75', '--enc_dino_weight', '0.0',
        '--eeg_time_window', 0, spec.time_window or spec.samples,
        '--brainvit_k', 16, '--brainvit_readout', (options or {}).get('readout') or READOUT,
        '--brainvit_electrode_position_encoding', spec.position,
        '--brainvit_temporal_position_encoding', TEMPORAL,
        '--brainvit_transformer_layers', 1, '--brainvit_model_dim', 250, '--brainvit_ff_dim', 0,
        '--brainvit_transformer_heads', 4, '--brainvit_private_rank', 0, '--brainvit_private_scale', '1.0',
        '--brainvit_shared_retrieval_weight', '0.0', '--brainvit_shared_private_weight', '0.0',
        '--brainvit_cross_subject_weight', '0.0',
        '--fusion_type', 'mae,dinov2l,dfn', '--fusion_arch', 'sum', '--proj_depth', 1,
        '--refine_depth', 1, '--fusion_hidden', 1024, '--cls_dim', 1024,
        '--train_subject_token_keep_prob', '1.0',
        *spec.stage1_args)
    for name, _, dim, _ in TEACHERS:
        command += [f'--{name}_enhance',
                    f'--{name}_features_train', str(getattr(paths, f'{name}_train')),
                    f'--{name}_features_test', str(getattr(paths, f'{name}_test')),
                    f'--{name}_dim', str(dim)]
    if spec.stage1_averaging == 'eeg':
        command += ['--avg_repetitions_k', str(averaging['main_same_image_repetitions']),
                    '--validation_avg_repetitions_k', str(averaging['validation_same_image_repetitions'])]
    else:
        grouping = (averaging['main_grouped_examples_per_class'], averaging['main_grouped_classes_per_batch'])
        if grouping != (4, 64):       # NSD: 3 repetitions of one image x 85 images
            command += ['--grouped_examples_per_class', str(grouping[0]),
                        '--grouped_classes_per_batch', str(grouping[1])]
        command += ['--grouped_signal_average_examples', str(averaging['concept_average_examples']),
                    '--grouped_signal_average_weight', str(averaging['concept_average_weight']),
                    '--grouped_rounds_per_epoch', '1' if smoke else str(averaging['grouped_rounds_per_epoch'])]
        if averaging['validation_signal_average_examples']:
            command += ['--validation_signal_average_k', str(averaging['validation_signal_average_examples'])]
    if averaging['validation_holdout_concepts']:
        command.append('--validation_holdout_concepts')
    if protocol == 'loso':
        command += ['--train_subjects', ','.join(spec.training_subjects(protocol, subject)),
                    '--disable_subject_token', '--eval_disable_subject_token']
    options = options or {}
    if spec.switch:
        command += ['--dataset', spec.name]
    if spec.joint_subjects:
        command += ['--nsd_train_subjects', ','.join(options.get('train_subjects') or spec.joint_subjects)]
        if smoke and options.get('smoke_image_stride'):
            command += ['--nsd_smoke_image_stride', str(options['smoke_image_stride'])]
    if options.get('init_stage1'):
        command += ['--initial_encoder_path', str(options['init_stage1']),
                    '--init_patch_proj', str(options['init_projector'])]
    if options.get('absorb_validation'):
        command += ['--nsd_absorb_val', options['absorb_validation']]
    if options.get('fixed_epochs'):
        command += ['--fixed_epochs', str(options['fixed_epochs'][0])]
    return command


def readout_arguments(spec, paths, protocol, subject, seed, projector, workers, options=None):
    """Options shared by every Stage-2 style trainer invocation."""
    options = options or {}
    if spec.joint_subjects:
        # One model for several subjects: --subject is a label, the subjects follow below.
        subject = spec.joint_subjects[0]
    arguments = [
        '--modality', spec.modality, '--device', 'cuda:0', '--subject', subject, '--seed', seed,
        '--mode', 'alignment', '--router-variant', 'dense',
        '--experts', 'openclip', 'dinov2l', 'mae', 'dfn',
        '--head-rank', 256, '--head-architecture', 'residual_concat',
        '--shared-fusion-expert', '--always-on-shared-expert',
        '--specific-residual-gate-init', '0.5',
        '--shared-expert-rank', 256, '--shared-expert-gate-init', '0.01',
        '--shared-fusion-arch', 'sum', '--shared-fusion-hidden-dim', 1024,
        '--shared-fusion-proj-depth', 1, '--shared-fusion-refine-depth', 1,
        '--init-shared-visual-projector', projector, '--freeze-shared-visual-projector',
        '--retrieval-private-adapter', '--retrieval-private-rank', 512,
        '--retrieval-private-depth', 2, '--retrieval-private-gate-init', '0.01',
        '--detach-native-for-retrieval', '--freeze-brain',
        '--visual-adapters', '--adapt-openclip', '--visual-adapter-rank', 512,
        '--visual-adapter-gamma-init', '0.1', '--alignment-fused-loss',
        '--num-queries', 16, '--transformer-layers', 1,
        '--electrode-position-encoding', spec.position, '--brainvit-readout', options.get('readout') or READOUT,
        '--temporal-position-encoding', TEMPORAL,
        '--batch-size', 1024, '--eval-batch-size', 512, '--workers', workers,
        '--lr', '3e-4', '--weight-decay', '1e-4',
        '--lambda-independent', '0.25', '--lambda-shared', 1, '--lambda-fused', 1,
        '--lambda-geometry', '0.1', '--lambda-openclip-mse', 0,
        '--lambda-balance', 0, '--lambda-z', 0,
        '--checkpoint-metric', 'raw_top1', '--dual-retrieval-checkpoints',
        '--data-root', paths.data, '--training-images', paths.train_images,
        '--test-images', paths.test_images,
        '--openclip-train', paths.openclip_train, '--openclip-test', paths.openclip_test,
    ]
    for name, _, _, _ in TEACHERS:
        arguments += [f'--{name}-train', getattr(paths, f'{name}_train'),
                      f'--{name}-test', getattr(paths, f'{name}_test')]
    if protocol == 'loso':
        arguments += ['--train-subjects', ','.join(spec.training_subjects(protocol, subject)),
                      '--disable-subject-token']
    if spec.switch:
        arguments += ['--dataset', spec.name]
    if spec.joint_subjects:
        arguments += ['--train-subjects', ','.join(options.get('train_subjects') or spec.joint_subjects),
                      '--evaluation-protocol', 'pooled_within',
                      '--eval-subjects', ','.join(options.get('eval_subjects') or spec.eval_subjects),
                      '--disable-subject-token']
    if options.get('absorb_validation'):
        arguments += ['--nsd-absorb-val', options['absorb_validation']]
    return arguments


GROUP_MOE = ['--grouped-soft-experts', '--grouped-num-experts', 4, '--grouped-expert-rank', 64,
             '--grouped-router-hidden-dim', 256, '--grouped-router-epsilon', '0.02',
             '--grouped-residual-dropout', '0.1', '--router-warmup-epochs', 1,
             '--router-temperature-start', '1.5', '--router-temperature-end', '0.8',
             '--router-temperature-epochs', 40, '--lambda-group-balance', '0.01']


def joint_stage2_command(spec, paths, protocol, subject, seed, checkpoint, projector, stage_dir, profile, smoke,
                         options=None):
    """Stage 2 of the two-stage recipe: joint h-input Group MoE on the frozen backbone."""
    stage = profile['training']['stage2']
    command = module_command(
        TRAINER, *readout_arguments(spec, paths, protocol, subject, seed, projector, 0 if smoke else 4, options),
        '--output-dir', stage_dir, '--init-checkpoint', checkpoint,
        '--epochs', 2 if smoke else stage['epochs'], '--patience', 2 if smoke else stage['patience'],
        *GROUP_MOE, '--grouped-h-input', '--grouped-shared-expert', '--grouped-residual-gate-init', 1,
        '--evaluation-protocol', 'strict_loso' if protocol == 'loso' else 'within_subject')
    if smoke:
        command += ['--max-train-batches', '3', '--max-val-batches', '2']
    return command


def three_stage_command(spec, paths, protocol, subject, seed, checkpoint, projector, stage_dir, profile,
                        smoke, grouped, options=None):
    """Anchor readout (``grouped=False``) or grouped-soft experts on the frozen anchor."""
    stage = profile['training']['stage2']
    command = module_command(
        TRAINER, *readout_arguments(spec, paths, protocol, subject, seed, projector, 0 if smoke else 6,
                                    options),
        '--output-dir', stage_dir, '--init-checkpoint', checkpoint,
        '--epochs', 1 if smoke else stage['epochs'], '--patience', 1 if smoke else stage['patience'])
    if (options or {}).get('fixed_epochs'):
        command += ['--fixed-epochs', str(options['fixed_epochs'][2 if grouped else 1])]
    if grouped:
        command += list(map(str, [*GROUP_MOE, '--grouped-residual-gate-init', 0,
                                  '--train-grouped-soft-experts-only']))
    if smoke:
        command += ['--max-train-batches', '1', '--max-val-batches', '1']
    return command


def stage1_evaluation_command(spec, paths, subject, seed, checkpoint, projector, output, csls_k,
                              readout=READOUT):
    """Test retrieval of the Stage-1 BrainViT against the fused target (feature tensors saved)."""
    command = module_command(
        'bha.evaluation.retrieval.metrics', '--dataset', spec.name, '--modality', spec.modality,
        '--data_path', paths.data, '--img_directory_training', paths.train_images,
        '--img_directory_test', paths.test_images, '--features_path', paths.openclip,
        '--output_dir', output, '--encoder_path', checkpoint, '--subject', subject,
        '--model_arch', 'brainvit', '--bottleneck_dim', 1024, '--batch_size', 512, '--gpu', 'cuda:0',
        '--seed', seed, '--eval_embed_avg', 1, '--eval_aug_noise_std', 0, '--eval_group_size', 0,
        '--csls_k', csls_k, '--eeg_time_window', 0, spec.time_window or spec.samples,
        '--save_feature_tensors', '--brainvit_k', 16, '--brainvit_readout', readout,
        '--brainvit_electrode_position_encoding', spec.position,
        '--brainvit_temporal_position_encoding', TEMPORAL,
        '--brainvit_transformer_layers', 1, '--brainvit_model_dim', 250, '--brainvit_ff_dim', 0,
        '--brainvit_transformer_heads', 4, '--brainvit_private_rank', 0, '--brainvit_private_scale', '1.0',
        '--brainvit_train_visual_probability', 0,
        '--fusion_type', 'mae,dinov2l,dfn', '--fusion_arch', 'sum', '--proj_depth', 1, '--refine_depth', 1)
    for name, _, dim, _ in TEACHERS:
        command += [f'--{name}_enhance',
                    f'--{name}_features_train', str(getattr(paths, f'{name}_train')),
                    f'--{name}_features_test', str(getattr(paths, f'{name}_test')),
                    f'--{name}_dim', str(dim)]
    return command + ['--cls_dim', '1024', '--patch_proj_path', str(projector)]


def loso_stage1_config(spec, paths, subject, seed, checkpoint, projector, readout=READOUT):
    """Description of a Stage-1 model in the format read by the default evaluator."""
    config = dict(
        modality=spec.modality, subject=subject, seed=seed,
        evaluation_protocol='strict_loso', disable_subject_token=True,
        train_subjects=','.join(spec.training_subjects('loso', subject)),
        experts={'openclip': 1024, **{name: dim for name, _, dim, _ in TEACHERS}},
        num_queries=16, transformer_layers=1, brainvit_readout=readout,
        electrode_position_encoding=spec.position, temporal_position_encoding=TEMPORAL,
        shared_fusion_arch='sum', shared_fusion_hidden_dim=1024,
        shared_fusion_proj_depth=1, shared_fusion_refine_depth=1,
        init_checkpoint=str(checkpoint), init_shared_visual_projector=str(projector),
        data_root=str(paths.data), training_images=str(paths.train_images),
        test_images=str(paths.test_images), openclip_test=str(paths.openclip_test))
    for name, _, _, _ in TEACHERS:
        config[f'{name}_test'] = str(getattr(paths, f'{name}_test'))
    return config


def run_cell(job, gpu, args, spec, profile):
    protocol, subject, seed = job['protocol'], job['subject'], job['seed']
    cell = Path(job['folder'])
    paths = spec.paths(protocol, subject, args.data_root)
    extra = spec.environment(args.data_root)
    if paths.openclip_manifest.is_file():
        extra.setdefault('BHA_OPENCLIP_MANIFEST', str(paths.openclip_manifest))
    env = environment(gpu, args.validation_split_seed, extra)
    if spec.modality == 'eeg' and not env.get('BHA_OPENCLIP_MANIFEST') and not args.dry_run:
        raise FileNotFoundError(
            f'Missing OpenCLIP cache manifest {paths.openclip_manifest}; create it with '
            '`bha extract-features --steps manifest` or export BHA_OPENCLIP_MANIFEST.')
    steps = Steps(cell / 'logs', env, args.dry_run)
    stage1 = cell / 'stage1'
    selected = args.stages
    options = {name: getattr(args, name, None) for name in (
        'train_subjects', 'eval_subjects', 'init_stage1', 'init_projector', 'init_anchor',
        'init_grouped', 'fixed_epochs', 'absorb_validation', 'smoke_image_stride')}
    readout = READOUTS[getattr(args, 'readout', None) or 'temporal-spatial']
    options['readout'] = readout
    ported = 'bha.evaluation.audits.ported'
    # An explicit data root also overrides the paths recorded in checkpoints.
    located = ['--data-root', args.data_root] if args.data_root else []

    audit = 'bha.evaluation.audits.protocol'
    identity = ['--modality', spec.modality, '--protocol', protocol, '--subject', subject]
    if protocol == 'loso' and not args.dry_run:
        # THINGS-MEG LOSO data carry the normalization fitted without the held-out
        # subject; the evaluators expect its manifest next to the stage directories.
        manifest = paths.data / 'normalization_manifest.json'
        if manifest.is_file():
            for target in (cell, cell / 'three_stage'):
                target.mkdir(parents=True, exist_ok=True)
                (target / manifest.name).write_bytes(manifest.read_bytes())

    if 'stage1' in selected:
        if spec.switch:
            steps.run('data_audit', module_command(
                ported, 'input', '--dataset', spec.name, '--subject', subject, '--data-root', paths.data,
                '--train-images', paths.train_images, '--test-images', paths.test_images,
                '--openclip', paths.openclip, '--teachers', paths.teachers,
                '--train-count', spec.train_images_count, '--output', cell / 'data_audit.json'))
        else:
            steps.run('data_audit', module_command(
                audit, 'data', *identity, '--data-root', paths.data,
                '--all-subjects', ','.join(spec.subjects),
                '--train-subjects', ','.join(spec.training_subjects(protocol, subject)),
                '--output', cell / 'data_audit.json'))
        steps.run('stage1', stage1_command(spec, paths, protocol, subject, seed, stage1, profile, args.smoke,
                                           options))
        if not args.dry_run:
            checkpoint = single_file(stage1 / 'models', 'best.pth')
            projector = checkpoint.with_name('patch_proj.pth')
            if not projector.is_file():
                raise FileNotFoundError(projector)
            (stage1 / 'checkpoint_path.txt').write_text(f'{checkpoint}\n')
            (stage1 / 'projector_path.txt').write_text(f'{projector}\n')
        if not spec.switch:
            steps.run('stage1_audit', module_command(
                audit, 'stage1', '--stage-dir', stage1, '--readout', readout,
                '--output', stage1 / 'readout_audit.json'))
    if args.dry_run:
        checkpoint, projector = stage1 / 'models/<run>/best.pth', stage1 / 'models/<run>/patch_proj.pth'
    else:
        pointer = stage1 / 'checkpoint_path.txt'
        if pointer.is_file() and Path(pointer.read_text().strip()).is_file():
            checkpoint = Path(pointer.read_text().strip())
            projector = Path((stage1 / 'projector_path.txt').read_text().strip())
        else:
            # e.g. a downloaded cell: the weights lie below stage1/models
            checkpoint = single_file(stage1 / 'models', 'best.pth')
            projector = checkpoint.with_name('patch_proj.pth')

    if args.recipe == 'two-stage':
        stage2 = cell / 'stage2'
        if 'stage2' in selected:
            steps.run('stage2', joint_stage2_command(
                spec, paths, protocol, subject, seed, checkpoint, projector, stage2, profile, args.smoke,
                options))
            steps.run('stage2_audit', module_command('bha.evaluation.audits.joint_heads', stage2))
            if not args.dry_run:
                assert json.loads((stage2 / 'split_audit.json').read_text())['status'] == 'passed'
        if 'evaluate' in selected:
            evaluation = cell / 'evaluation'
            if protocol == 'within':
                source = stage2
            else:
                # LOSO is scored from the Stage-1 model; no Stage-2 weights are read.
                source = cell / 'stage1_evaluation_config'
                if not args.dry_run:
                    save_json(source / 'config.json',
                              loso_stage1_config(spec, paths, subject, seed, checkpoint, projector, readout))
            steps.run('evaluate', module_command(
                'bha.evaluation.retrieval.default', '--stage-dir', source, '--output', evaluation, *located))
    else:
        anchor, grouped = cell / 'three_stage/anchor', cell / 'three_stage/grouped'
        merge = 'bha.pipelines.nsd_mindeye2'
        if 'anchor' in selected:
            anchor_init = checkpoint
            if options['init_anchor']:
                # MindEye2 protocol: pretrained heads on this run's fine-tuned Stage 1.
                anchor_init = anchor / 'init_merged.pt'
                steps.run('anchor_init', module_command(
                    merge, 'merge-anchor', '--pretrained', options['init_anchor'], '--brain', checkpoint,
                    '--projector', projector, '--out', anchor_init))
            steps.run('anchor', three_stage_command(
                spec, paths, protocol, subject, seed, anchor_init, projector, anchor, profile, args.smoke,
                False, options))
        if 'grouped' in selected:
            grouped_init = anchor / 'best_raw_top1.pt'
            if options['init_grouped']:
                grouped_init = grouped / 'init_merged.pt'
                steps.run('grouped_init', module_command(
                    merge, 'merge-grouped', '--pretrained', options['init_grouped'],
                    '--anchor', anchor / 'best_raw_top1.pt', '--out', grouped_init))
            steps.run('grouped', three_stage_command(
                spec, paths, protocol, subject, seed, grouped_init, projector, grouped,
                profile, args.smoke, True, options))
            steps.run('freeze_audit', module_command(
                'bha.evaluation.audits.stage_freeze', '--stage0', checkpoint,
                '--stage1', anchor / 'best_raw_top1.pt', '--stage2', grouped / 'best_raw_top1.pt',
                '--output', cell / 'three_stage/freeze_audit.json', '--require-zero-based'))
            if spec.switch:
                steps.run('architecture_audit', module_command(
                    ported, 'config', '--dataset', spec.name, '--anchor', anchor, '--grouped', grouped,
                    '--data-root', paths.data, '--subject', subject, '--readout', readout,
                    '--output', cell / 'three_stage/architecture_audit.json'))
            else:
                steps.run('architecture_audit', module_command(
                    audit, 'three-stage', *identity, '--anchor', anchor, '--grouped', grouped,
                    '--readout', readout,
                    '--output', cell / 'three_stage/architecture_audit.json'))
        if 'evaluate' in selected and spec.name == 'nsd':
            # 300-way (30 draws) and 1000-way image / brain retrieval per evaluated subject.
            steps.run('three_stage_evaluate', module_command(
                'bha.evaluation.retrieval.nsd', '--run-root', cell, '--data', paths.data,
                '--features', paths.openclip.parent.parent,
                '--subjects', ','.join(options['eval_subjects'] or spec.eval_subjects),
                '--brainvit-readout', readout, '--output-dir', cell / 'three_stage/evaluation'))
        elif 'evaluate' in selected and spec.name == 'tvsd':
            # Stage-1 (fused target) test retrieval; the anchor / grouped test metrics are
            # written by the trainer (metrics_best_raw_top1.json).
            for label, csls_k in (('raw', 0), ('csls10', 10)):
                steps.run(f'stage1_evaluate_{label}', stage1_evaluation_command(
                    spec, paths, subject, seed, checkpoint, projector,
                    cell / 'three_stage/evaluation/stage1' / label, csls_k, readout))
            # Replay of the grouped checkpoint (gated readout; raw and CSLS Top-1/Top-5).
            steps.run('three_stage_evaluate', module_command(
                'bha.evaluation.retrieval.default', '--stage-dir', grouped,
                '--output', cell / 'three_stage/evaluation/grouped',
                '--dataset', spec.name, '--variant', spec.variants[0], *located))
        elif 'evaluate' in selected:
            steps.run('three_stage_evaluate', module_command(
                'bha.evaluation.retrieval.shared_readout', '--stage-dir', grouped,
                '--output', cell / 'three_stage/evaluation', *located))
    if not args.dry_run:
        save_json(cell / 'status.json', dict(status='completed', job=job['id'], gpu=gpu,
                                             recipe=args.recipe, stages=list(selected), steps=steps.records))


def build_parser():
    parser = argparse.ArgumentParser(
        prog='bha run-retrieval', description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', choices=sorted(DATASETS), default='things-eeg2')
    parser.add_argument('--protocol', choices=('within', 'loso'), nargs='+', default=['within'])
    parser.add_argument('--subjects', nargs='+', default=['all'],
                        help='Subject names such as sub-01, or "all" (default).')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42],
                        help='Training seeds; the reported protocol uses 42 43 44.')
    parser.add_argument('--validation-split-seed', type=int, default=42,
                        help='Seed of the fixed train/validation image split (VALIDATION_SPLIT_SEED).')
    parser.add_argument('--recipe', choices=sorted(STAGES), default=None,
                        help='Default: two-stage (THINGS datasets), three-stage (nsd, tvsd).')
    parser.add_argument('--variant', default=None,
                        help='Data variant of the dataset (tvsd: zeroshot | official; '
                             'nsd: session | train-stats); default: the first one.')
    joint = parser.add_argument_group('joint multi-subject datasets (nsd; used by `bha nsd-mindeye2`)')
    joint.add_argument('--train-subjects', nargs='+', default=None, help='Default: all subjects.')
    joint.add_argument('--eval-subjects', nargs='+', default=None, help='Default: sub-01 02 05 07.')
    joint.add_argument('--init-stage1', type=Path, default=None, help='Pretrained Stage-1 best.pth.')
    joint.add_argument('--init-projector', type=Path, default=None, help='Pretrained patch_proj.pth.')
    joint.add_argument('--init-anchor', type=Path, default=None, help='Pretrained anchor checkpoint.')
    joint.add_argument('--init-grouped', type=Path, default=None, help='Pretrained grouped checkpoint.')
    joint.add_argument('--fixed-epochs', type=int, nargs=3, default=None, metavar=('STAGE1', 'ANCHOR', 'GROUPED'),
                       help='Train each stage for exactly this many epochs and keep the last weights.')
    joint.add_argument('--absorb-validation', default=None,
                       help='Subjects (comma list or "all") whose validation images join training.')
    joint.add_argument('--smoke-image-stride', type=int, default=0,
                       help='With --smoke: keep every k-th image in Stage 1.')
    parser.add_argument('--readout', choices=sorted(READOUTS), default='temporal-spatial',
                        help='BrainViT readout from the paper\'s readout search: temporal-spatial '
                             '("Temporal + spatial conv", default) or spatial ("Spatial conv"). '
                             'Without --output-root, a non-default readout writes to runs/retrieval/<dataset>-<readout>.')
    parser.add_argument('--stages', nargs='+', default=None,
                        help='Subset of the recipe stages; default: all (LOSO two-stage: stage1 evaluate).')
    parser.add_argument('--gpus', type=int, nargs='+', default=[0],
                        help='Physical GPU indices; one cell runs on each at a time.')
    parser.add_argument('--data-root', type=Path, default=None, help='Overrides BHA_DATA_ROOT.')
    parser.add_argument('--output-root', type=Path, default=None,
                        help='Default: <BHA_OUTPUT_ROOT>/runs/retrieval/<dataset>.')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--smoke', action='store_true',
                        help='Interface test: one or two epochs and a few batches per stage.')
    parser.add_argument('--dry-run', action='store_true', help='Print the commands without running them.')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    spec = get_dataset(args.dataset).variant(args.variant)
    args.recipe = args.recipe or spec.recipe
    if args.recipe not in spec.recipes:
        raise SystemExit(f'{args.dataset} is defined for --recipe {" / ".join(spec.recipes)} only')
    undefined = [name for name in args.protocol if name not in spec.protocols]
    if undefined:
        raise SystemExit(f'{args.dataset} has no protocol {undefined}; available: {spec.protocols}')
    protocol_options = ('train_subjects', 'eval_subjects', 'init_stage1', 'init_projector', 'init_anchor',
                        'init_grouped', 'fixed_epochs', 'absorb_validation')
    if not spec.joint_subjects and any(getattr(args, name) for name in protocol_options):
        raise SystemExit(f'{args.dataset}: the joint multi-subject options apply to nsd only')
    if (args.init_stage1 is None) != (args.init_projector is None):
        raise SystemExit('--init-stage1 and --init-projector go together')
    profile = load_profile(args.config)
    subjects = list(spec.subjects) if args.subjects == ['all'] else args.subjects
    unknown = [s for s in subjects if s not in spec.subjects]
    if unknown:
        raise SystemExit(f'{args.dataset} has no subject(s) {unknown}')
    default_variant = not spec.variants or spec.variants[0] == get_dataset(args.dataset).variants[0]
    output_root = args.output_root or RUNS_ROOT / 'retrieval' / (
        args.dataset if default_variant else f'{args.dataset}-{spec.variants[0]}')
    if args.readout != 'temporal-spatial' and args.output_root is None:
        output_root = output_root.with_name(f'{output_root.name}-{args.readout}')
    requested = args.stages
    invalid = [s for s in requested or () if s not in STAGES[args.recipe]]
    if invalid:
        raise SystemExit(f'--stages {invalid} not in recipe {args.recipe}: {STAGES[args.recipe]}')
    jobs = []
    for seed in args.seeds:
        for protocol in args.protocol:
            for subject in subjects:
                folder = cell_root(output_root, seed, protocol, subject)
                jobs.append(dict(id=f'seed{seed}_{protocol}_{subject}', seed=seed, protocol=protocol,
                                 subject=subject, folder=str(folder)))

    def execute(job, gpu):
        cell_args = argparse.Namespace(**vars(args))
        if requested is None:
            cell_args.stages = (('stage1', 'evaluate')
                                if args.recipe == 'two-stage' and job['protocol'] == 'loso'
                                else STAGES[args.recipe])
        else:
            cell_args.stages = tuple(requested)
        run_cell(job, gpu, cell_args, spec, profile)

    states = run_jobs(jobs, args.gpus, execute)
    if not args.dry_run:
        save_json(Path(output_root) / 'last_launch.json', dict(argv=sys.argv, states=states))
    if any(state != 'completed' for state in states.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
