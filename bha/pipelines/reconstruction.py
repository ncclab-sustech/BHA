"""Reconstruction pipeline: adapter training -> generation -> metrics.

The adapters are trained on the frozen BrainViT trunk stored in the three-stage
grouped-soft retrieval checkpoint of the same subject and seed
(``bha run-retrieval --recipe three-stage --protocol within``).

THINGS-EEG2 (``reconstruction='eeg'`` datasets)
    ``semantic``  :mod:`bha.training.reconstruction.semantic` - OpenCLIP image
                  embedding (IP-Adapter condition) and the VAE base readout;
    ``spatial``   :mod:`bha.training.reconstruction.spatial` - latent pyramid,
                  phase A then phase B;
    ``generate``  :mod:`bha.reconstruction.sdxl` - frozen SDXL-Turbo;
    ``evaluate``  :mod:`bha.evaluation.reconstruction.evaluate_directory`;
    ``guidance``  optional training-free guidance toward the predicted VAE
                  latent (:mod:`bha.reconstruction.training_free_reconstruction_guidance`),
                  generated and evaluated separately.

THINGS-MEG (``reconstruction='meg'`` datasets)
    ``train`` (:mod:`bha.training.reconstruction.meg`), ``generate``
    (:mod:`bha.reconstruction.generate_meg_brainvit_reconstruction`), ``evaluate``.
    ``predict``   optional, instead of ``train``: recompute the predicted
                  conditions from existing adapters (``training/best.pt``, e.g. a
                  downloaded checkpoint) for ``generate``.

Outputs are written to ``<output-root>/seed<seed>/<subject>/``.
"""
import argparse
import json
from pathlib import Path
import sys

from bha.paths import MODELS_ROOT, PROJECT_ROOT, RUNS_ROOT, resolve_config
from bha.pipelines.common import Steps, environment, module_command, run_jobs, save_json
from bha.pipelines.datasets import DATASETS, IP_ADAPTER, SDXL_TURBO, get_dataset

EVALUATE = 'bha.evaluation.reconstruction.evaluate_directory'
GUIDANCE = 'bha.reconstruction.training_free_reconstruction_guidance'
STAGES = {'eeg': ('semantic', 'spatial', 'generate', 'evaluate'),
          'meg': ('train', 'generate', 'evaluate')}
OPTIONAL = {'eeg': ('guidance',), 'meg': ('predict',)}
CONFIGS = {'eeg': PROJECT_ROOT / 'configs/reconstruction/default.json',
           'meg': PROJECT_ROOT / 'configs/reconstruction/meg_default.json'}


def base_checkpoint(args, seed, subject):
    if args.base_checkpoint is not None:
        return args.base_checkpoint
    root = args.retrieval_root or RUNS_ROOT / 'retrieval' / args.dataset
    return Path(root) / f'seed{seed}' / 'within' / subject / 'three_stage/grouped/best_raw_top1.pt'


def partial(args, step):
    """The metric evaluator needs all 200 test classes; skip it for partial generations."""
    if args.smoke or args.max_classes:
        print(f'[{step}] skipped: metrics need every test class (--smoke / --max-classes in use)', flush=True)
        return True
    return False


def run_eeg(job, steps, args, spec, profile):
    subject, cell = job['subject'], Path(job['folder'])
    paths = spec.paths('within', subject, args.data_root)
    models = Path(args.pretrained_root) if args.pretrained_root else MODELS_ROOT
    semantic, phase_a, phase_b, output = cell / 'semantic', cell / 'phase_a', cell / 'phase_b', cell / 'reconstruction'
    if not (phase_b / 'best.pt').is_file() and (cell / 'spatial/phase_b/best.pt').is_file():
        phase_b = cell / 'spatial/phase_b'      # layout of the released checkpoints
    training = profile['training']
    seed = training['adapter_seed'] if args.adapter_seed is None else args.adapter_seed
    data = ['--subject', subject, '--device', 'cuda:0', '--seed', seed,
            '--data-root', paths.data, '--training-images', paths.train_images,
            '--test-images', paths.test_images]

    if 'semantic' in args.stages:
        settings = training['semantic']
        command = module_command(
            'bha.training.reconstruction.semantic',
            '--base-checkpoint', job['base'], '--output-dir', semantic, *data,
            '--openclip-train', paths.openclip_train, '--openclip-test', paths.openclip_test,
            '--vae-train', paths.vae128 / 'sdxl_vae_latents_train.pt',
            '--vae-test', paths.vae128 / 'sdxl_vae_latents_test.pt',
            '--ip-adapter-path', models / IP_ADAPTER,
            '--openclip-readout-arch', settings['openclip_readout_arch'],
            '--openclip-lora-placement', settings['openclip_lora_placement'],
            '--vae-readout-arch', settings['vae_readout_arch'],
            '--workers', 6, '--high-batch-size', 1024, '--low-batch-size', 256,
            '--eval-batch-size', 512, '--high-epochs', settings['high_epochs'],
            '--low-epochs', settings['low_epochs'], '--high-patience', settings['high_patience'],
            '--low-patience', settings['low_patience'],
            '--high-lr', '3e-4', '--low-lr', '3e-4', '--weight-decay', '1e-4',
            '--openclip-lora-rank', 64, '--openclip-residual-rank', 256,
            '--openclip-residual-depth', 2, '--vae-lora-rank', 64)
        if args.smoke:
            command += ['--high-epochs', '1', '--low-epochs', '1', '--high-patience', '1',
                        '--low-patience', '1', '--workers', '0',
                        '--max-train-batches', '1', '--max-val-batches', '1']
        steps.run('semantic', command)

    if 'spatial' in args.stages:
        settings = training['spatial']
        for phase, folder, init in (('a', phase_a, None), ('b', phase_b, phase_a / 'best.pt')):
            command = module_command(
                'bha.training.reconstruction.spatial',
                '--base-checkpoint', semantic / 'best.pt', '--output-dir', folder, *data,
                '--features-path', paths.openclip,
                '--vae128-train', paths.vae128 / 'sdxl_vae_latents_train.pt',
                '--vae128-test', paths.vae128 / 'sdxl_vae_latents_test.pt',
                '--vae512-train', paths.vae512 / 'sdxl_vae_latents_train.pt',
                '--vae512-test', paths.vae512 / 'sdxl_vae_latents_test.pt',
                '--condition-mode', 'eeg', '--phase', phase,
                '--hidden-channels', 64, '--attention-heads', 4, '--gate-init', '0.01',
                '--batch-size', 256, '--eval-batch-size', 256, '--workers', 6,
                '--epochs', settings[f'phase_{phase}_epochs'],
                '--patience', settings[f'phase_{phase}_patience'],
                '--lr', '3e-4', '--coarse-lr', '1e-5', '--weight-decay', '1e-4',
                '--lambda-z16', '0.5', '--lambda-z32', '0.5', '--lambda-z64', '1.0',
                '--lambda-residual', '0.2', '--lambda-cosine', '0.05', '--lambda-old128', '0.5')
            if init is not None:
                command += ['--init-pyramid-checkpoint', str(init)]
            if args.smoke:
                command += ['--epochs', '1', '--patience', '1', '--workers', '0',
                            '--max-train-batches', '1', '--max-val-batches', '1']
            steps.run(f'spatial_phase_{phase}', command)

    # Generation profile of this cell: default arguments with resolved roots and
    # the two adapter checkpoints of this subject.
    config = cell / 'reconstruction_config.json'
    if not args.dry_run:
        resolved = json.loads(json.dumps(profile))
        resolved['arguments'].update(
            ip_adapter_path=str(models / IP_ADAPTER), sdxl_model_path=str(models / SDXL_TURBO),
            data_root=str(paths.data), training_images=str(paths.train_images),
            test_images=str(paths.test_images), features_path=str(paths.openclip))
        resolved['subject_checkpoints'] = {subject: dict(
            brain_checkpoint=str(semantic / 'best.pt'), pyramid_checkpoint=str(phase_b / 'best.pt'),
            fusion_adapter_dir=None)}
        save_json(config, resolved)

    if 'generate' in args.stages:
        command = module_command(
            'bha.reconstruction.sdxl', '--config', config,
            '--brain-checkpoint', semantic / 'best.pt', '--pyramid-checkpoint', phase_b / 'best.pt',
            '--output-dir', output, '--subject', subject, '--device', 'cuda:0')
        if args.smoke or args.max_classes:
            command += ['--max-classes', str(args.max_classes or 1)]
        if args.smoke:
            command += ['--num-gen-per-class', '1', '--sdxl-batch-size', '1']
        steps.run('generate', command)
    if 'evaluate' in args.stages and not partial(args, 'evaluate'):
        steps.run('evaluate', module_command(
            EVALUATE, '--generated-dir', output / 'pyramid/generated_imgs',
            '--test-images', paths.test_images, '--output-dir', output / 'pyramid/evaluation',
            '--device', 'cuda:0'))
    if 'guidance' in args.stages:
        guidance = profile['guidance']
        common = ['--config', config, '--run-dir', cell / 'guidance', '--subject', subject, '--device', 'cuda:0']
        limit = ['--max-classes', str(args.max_classes or 1)] if (args.smoke or args.max_classes) else []
        steps.run('guidance_extract', module_command(GUIDANCE, 'extract', *common))
        steps.run('guidance_generate', module_command(
            GUIDANCE, 'generate', *common, '--arm', guidance['arm'],
            '--batch-size', guidance['batch_size'], '--step-fraction', guidance['step_fraction'], *limit))
        generated = cell / 'guidance' / subject / guidance['arm']
        if partial(args, 'guidance_evaluate'):
            return
        steps.run('guidance_evaluate', module_command(
            EVALUATE, '--generated-dir', generated / 'generated_imgs', '--test-images', paths.test_images,
            '--output-dir', generated / 'evaluation', '--device', 'cuda:0'))


def run_meg(job, steps, args, spec, profile):
    subject, cell = job['subject'], Path(job['folder'])
    paths = spec.paths('within', subject, args.data_root)
    models = Path(args.pretrained_root) if args.pretrained_root else MODELS_ROOT
    training, generation = profile['training'], profile['generation']
    seed = generation['seed'] if args.adapter_seed is None else args.adapter_seed
    if spec.switch and args.adapter_seed is None:
        seed = job['seed']       # NSD / TVSD: the adapters use the retrieval seed
    train_root, output = cell / 'training', cell / 'reconstruction'
    eval_subjects = list(args.eval_subjects or spec.eval_subjects)   # joint datasets only
    if 'train' in args.stages or 'predict' in args.stages:
        lr = training['learning_rate']
        command = module_command(
            'bha.training.reconstruction.meg',
            '--brain-checkpoint', job['base'], '--output-dir', train_root, '--subject', subject,
            '--data-root', paths.data, '--training-images', paths.train_images,
            '--test-images', paths.test_images, '--features-path', paths.openclip,
            '--openclip-train', paths.openclip_train, '--openclip-test', paths.openclip_test,
            '--vae512-train', paths.vae512 / 'sdxl_vae_latents_train.pt',
            '--vae512-test', paths.vae512 / 'sdxl_vae_latents_test.pt',
            '--ip-adapter-path', models / IP_ADAPTER, '--device', 'cuda:0', '--seed', seed,
            '--average-examples', training['average_examples'],
            '--rounds-per-epoch', training['rounds_per_epoch'],
            '--validation-average-examples', training['validation_average_examples'],
            '--validation-ratio', training['validation_ratio'],
            '--batch-size', 256, '--eval-batch-size', 200, '--workers', training.get('workers', 4),
            '--openclip-readout-arch', training['openclip_readout_arch'],
            '--openclip-lora-placement', training['openclip_lora_placement'],
            '--openclip-lora-rank', training['openclip_lora_rank'],
            '--openclip-residual-rank', training['openclip_residual_rank'],
            '--openclip-residual-depth', training['openclip_residual_depth'],
            '--vae-hidden-rank', training['vae_hidden_rank'],
            '--vae-residual-depth', training['vae_residual_depth'],
            '--pyramid-hidden-channels', training['pyramid_hidden_channels'],
            '--pyramid-attention-heads', training['pyramid_attention_heads'],
            '--low-schedule', training['low_schedule'],
            '--high-epochs', training['high_epochs'], '--high-patience', training['high_patience'],
            '--vae-base-epochs', training['vae_base_epochs'], '--vae-base-patience', training['vae_base_patience'],
            '--phase-a-epochs', training['phase_a_epochs'], '--phase-a-patience', training['phase_a_patience'],
            '--phase-b-epochs', training['phase_b_epochs'], '--phase-b-patience', training['phase_b_patience'],
            '--high-lr', lr, '--low-lr', lr, '--phase-a-lr', lr, '--phase-b-lr', lr,
            '--phase-b-vae-lr', training['phase_b_vae_learning_rate'])
        if spec.switch:
            command += ['--dataset', spec.name, '--validation-split-seed', str(args.validation_split_seed)]
        if spec.joint_subjects:
            command += ['--train-subjects', ','.join(args.train_subjects or spec.joint_subjects),
                        '--eval-subjects', ','.join(eval_subjects)]
        elif spec.switch and job.get('stage1'):
            # TVSD: assert that the frozen trunk equals the Stage-1 BrainViT.
            command += ['--stage0-checkpoint', job['stage1']]
        if args.init_heads:
            command += ['--init-heads', str(args.init_heads)]
        if args.fixed_epochs:
            command += ['--fixed-epochs', args.fixed_epochs]
        if args.absorb_validation:
            command += ['--nsd-absorb-val', args.absorb_validation]
        if args.smoke:
            command += ['--high-epochs', '1', '--high-patience', '1', '--vae-base-epochs', '1',
                        '--vae-base-patience', '1', '--phase-a-epochs', '1', '--phase-a-patience', '1',
                        '--phase-b-epochs', '1', '--phase-b-patience', '1', '--workers', '0',
                        '--max-train-batches', '1', '--max-val-batches', '1']
            if args.smoke_batch_size:
                command += ['--batch-size', str(args.smoke_batch_size)]
        if 'predict' in args.stages:
            command[command.index('--output-dir') + 1] = str(cell / 'predicted')
            command += ['--predict-only', str(train_root / 'best.pt')]
        steps.run('predict' if 'predict' in args.stages else 'train', command)
    # A joint model (NSD) is generated and scored per evaluated subject, each in
    # <output-root>/seed<S>/<subject>/reconstruction; other datasets use the cell itself.
    predicted = cell / 'predicted' if 'predict' in args.stages else train_root
    targets = ([(name, predicted / f'predicted_conditions_{name}.pt', cell.parent / name / 'reconstruction')
                for name in eval_subjects] if spec.joint_subjects
               else [(subject, predicted / 'predicted_conditions.pt', output)])
    for subject, conditions, output in targets:
        suffix = f'_{subject}' if spec.joint_subjects else ''
        _generate_and_evaluate(steps, args, spec, paths, models, generation, subject, conditions, output, suffix)


def _generate_and_evaluate(steps, args, spec, paths, models, generation, subject, conditions, output, suffix):
    if 'generate' in args.stages:
        command = module_command(
            'bha.reconstruction.generate_meg_brainvit_reconstruction',
            '--conditions', conditions, '--output-dir', output,
            '--test-images', paths.test_images, '--subject', subject,
            '--sdxl-model-path', models / SDXL_TURBO, '--ip-adapter-path', models / IP_ADAPTER,
            '--device', 'cuda:0', '--ip-scale', generation['ip_scale'],
            '--fusion-scale', generation['fusion_scale'], '--vae-strength', generation['vae_strength'],
            '--sdxl-steps', generation['sdxl_steps'], '--high-level-steps', generation['high_level_steps'],
            '--guidance-scale', generation['guidance_scale'],
            '--num-gen-per-class', generation['num_gen_per_class'],
            '--batch-size', generation['batch_size'], '--seed', generation['seed'])
        if args.smoke or args.max_classes:
            command += ['--max-classes', str(args.max_classes or 1)]
        if args.smoke:
            command += ['--num-gen-per-class', '1', '--batch-size', '1']
        if spec.switch:
            command += ['--dataset', spec.name]
        steps.run(f'generate{suffix}', command)
    if 'evaluate' in args.stages and not partial(args, 'evaluate'):
        steps.run(f'evaluate{suffix}', module_command(
            EVALUATE, '--generated-dir', output / 'generated_imgs', '--test-images', paths.test_images,
            '--output-dir', output / 'evaluation', '--device', 'cuda:0'))


def build_parser():
    parser = argparse.ArgumentParser(
        prog='bha run-reconstruction', description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', choices=sorted(n for n, s in DATASETS.items() if s.reconstruction),
                        default='things-eeg2')
    parser.add_argument('--subjects', nargs='+', default=['all'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[42],
                        help='Seeds of the retrieval runs whose frozen trunk is used.')
    parser.add_argument('--adapter-seed', type=int, default=None,
                        help='Adapter training seed; default: the value in the profile (42).')
    parser.add_argument('--validation-split-seed', type=int, default=42)
    parser.add_argument('--stages', nargs='+', default=None,
                        help='Default: every stage of the dataset except the optional "guidance".')
    parser.add_argument('--retrieval-root', type=Path, default=None,
                        help='Root written by `bha run-retrieval`; default <BHA_OUTPUT_ROOT>/runs/retrieval/<dataset>.')
    parser.add_argument('--base-checkpoint', type=Path, default=None,
                        help='Explicit three-stage grouped-soft checkpoint (single subject and seed).')
    parser.add_argument('--gpus', type=int, nargs='+', default=[0])
    parser.add_argument('--data-root', type=Path, default=None, help='Overrides BHA_DATA_ROOT.')
    parser.add_argument('--pretrained-root', type=Path, default=None, help='Overrides BHA_PRETRAINED_ROOT.')
    parser.add_argument('--output-root', type=Path, default=None,
                        help='Default: <BHA_OUTPUT_ROOT>/runs/reconstruction/<dataset>.')
    parser.add_argument('--config', type=Path, default=None, help='Reconstruction profile of the dataset.')
    parser.add_argument('--max-classes', type=int, default=0,
                        help='Generate only the first N test classes (0 = all 200).')
    parser.add_argument('--smoke', action='store_true',
                        help='Interface test: one epoch and one batch per stage, one generated image.')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--variant', default=None,
                        help='Data variant of the dataset (tvsd: zeroshot | official; nsd: session | train-stats).')
    joint = parser.add_argument_group('nsd (used by `bha nsd-mindeye2`)')
    joint.add_argument('--train-subjects', nargs='+', default=None)
    joint.add_argument('--eval-subjects', nargs='+', default=None)
    joint.add_argument('--init-heads', type=Path, default=None, help='training/best.pt of a pretrained adapter set.')
    joint.add_argument('--fixed-epochs', default=None, help="'high=N,vae_base=N,phase_a=N,phase_b=N'.")
    joint.add_argument('--absorb-validation', default=None)
    parser.add_argument('--smoke-batch-size', type=int, default=0,
                        help='With --smoke: adapter batch size (default: the recipe value 256).')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    spec = get_dataset(args.dataset).variant(args.variant)
    kind = spec.reconstruction
    default_profile = (PROJECT_ROOT / 'configs/reconstruction' / spec.recon_profile
                       if spec.recon_profile else CONFIGS[kind])
    profile = resolve_config(json.loads(Path(args.config or default_profile).read_text()))
    allowed = STAGES[kind] + OPTIONAL[kind]
    args.stages = tuple(args.stages or (s for s in STAGES[kind] if not (args.smoke and s == 'evaluate')))
    invalid = [s for s in args.stages if s not in allowed]
    if invalid:
        raise SystemExit(f'--stages {invalid} not available for {args.dataset}: {allowed}')
    subjects = list(spec.subjects) if args.subjects == ['all'] else args.subjects
    if args.base_checkpoint is not None and (len(subjects) != 1 or len(args.seeds) != 1):
        raise SystemExit('--base-checkpoint needs exactly one subject and one seed')
    output_root = args.output_root or RUNS_ROOT / 'reconstruction' / args.dataset
    jobs = [dict(id=f'seed{seed}_{subject}', seed=seed, subject=subject,
                 folder=str(Path(output_root) / f'seed{seed}' / subject),
                 base=str(base_checkpoint(args, seed, subject)))
            for seed in args.seeds for subject in subjects]
    for job in jobs:
        # Stage-1 checkpoint of the same retrieval cell (TVSD trunk-equality check).
        pointer = Path(job['base']).parents[2] / 'stage1/checkpoint_path.txt'
        job['stage1'] = pointer.read_text().strip() if pointer.is_file() else None
        if job['stage1'] is None or not Path(job['stage1']).is_file():
            # e.g. a downloaded cell: the weights lie below stage1/models
            found = sorted((pointer.parent / 'models').rglob('best.pth')) if (pointer.parent / 'models').is_dir() else []
            job['stage1'] = str(found[0]) if len(found) == 1 else None

    def execute(job, gpu):
        if not args.dry_run and not Path(job['base']).is_file() and set(args.stages) & {'semantic', 'train', 'predict'}:
            raise FileNotFoundError(
                f"{job['base']}: run `bha run-retrieval --recipe three-stage --protocol within` first "
                'or pass --base-checkpoint')
        env = environment(gpu, args.validation_split_seed, spec.environment(args.data_root))
        if args.pretrained_root:
            env['BHA_PRETRAINED_ROOT'] = str(args.pretrained_root)
        manifest = spec.paths('within', job['subject'], args.data_root).openclip_manifest
        if manifest.is_file():
            env.setdefault('BHA_OPENCLIP_MANIFEST', str(manifest))
        steps = Steps(Path(job['folder']) / 'logs', env, args.dry_run)
        (run_eeg if kind == 'eeg' else run_meg)(job, steps, args, spec, profile)
        if not args.dry_run:
            save_json(Path(job['folder']) / 'status.json',
                      dict(status='completed', job=job['id'], gpu=gpu, stages=list(args.stages), steps=steps.records))

    states = run_jobs(jobs, args.gpus, execute)
    if not args.dry_run:
        save_json(Path(output_root) / 'last_launch.json', dict(argv=sys.argv, states=states))
    if any(state != 'completed' for state in states.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
