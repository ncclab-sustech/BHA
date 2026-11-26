"""Lazy command dispatcher; ``bha --help`` loads neither models nor data."""
import json
import runpy
import sys

PIPELINES = {
    'extract-features': ('bha.pipelines.features', 'Cache teacher, OpenCLIP and SDXL-VAE targets of a dataset'),
    'run-retrieval': ('bha.pipelines.retrieval', 'Stage 1 -> Stage 2 -> evaluation for subjects/seeds/protocols'),
    'run-reconstruction': ('bha.pipelines.reconstruction', 'Adapter training -> generation -> metrics'),
    'summarize': ('bha.pipelines.summarize', 'Average results over subjects and seeds'),
    'nsd-mindeye2': ('bha.pipelines.nsd_mindeye2', 'NSD MindEye2 protocol: pretrain on seven subjects, fine-tune on one'),
}
MODULES = {
    'pretrain': ('bha.training.pretrain', 'Stage 1: BrainViT and fused visual target'),
    'train-retrieval': ('bha.training.retrieval.trainer', 'Stage 2: Group MoE readouts (EEG and MEG)'),
    'train-retrieval-eeg': ('bha.training.retrieval.trainer', 'Alias of train-retrieval (--modality eeg)'),
    'train-retrieval-meg': ('bha.training.retrieval.trainer', 'Alias of train-retrieval; pass --modality meg'),
    'evaluate-retrieval': ('bha.evaluation.retrieval.default', 'Protocol-aware retrieval evaluation'),
    'train-semantic': ('bha.training.reconstruction.semantic', 'EEG semantic adapter and VAE base readout'),
    'train-spatial': ('bha.training.reconstruction.spatial', 'EEG spatial adapter (latent pyramid)'),
    'train-reconstruction-meg': ('bha.training.reconstruction.meg', 'MEG semantic and spatial adapters'),
    'reconstruct': ('bha.reconstruction.sdxl', 'Generate with frozen SDXL from predicted conditions'),
    'reconstruct-meg': ('bha.reconstruction.generate_meg_brainvit_reconstruction', 'MEG generation'),
    'reconstruct-guided': ('bha.reconstruction.training_free_reconstruction_guidance',
                           'Training-free guidance toward the predicted VAE latent'),
    'evaluate-reconstruction': ('bha.evaluation.reconstruction.evaluate_directory', 'Eight reconstruction metrics'),
    'prepare-meg-loso': ('bha.data.prepare_meg_loso', 'THINGS-MEG normalization without the held-out subject'),
    'prepare-nsd': ('bha.data.prepare_nsd', 'NSD: betas, stimuli, split and target tables'),
    'prepare-tvsd': ('bha.data.prepare_tvsd', 'TVSD: official and zero-shot splits in the THINGS-MEG layout'),
    'evaluate-retrieval-nsd': ('bha.evaluation.retrieval.nsd', 'NSD 300-way / 1000-way image and brain retrieval'),
}
COMMANDS = {**PIPELINES, **MODULES}


def usage():
    lines = ['usage: bha <command> [options]    (bha <command> --help for the options)', '',
             'Beyond Hierarchical Alignment: brain-to-image retrieval and reconstruction.', '', 'pipelines:']
    lines += [f'  {name:<26}{text}' for name, (_, text) in PIPELINES.items()]
    lines += ['', 'single steps:']
    lines += [f'  {name:<26}{text}' for name, (_, text) in MODULES.items()]
    lines += ['', 'other:', f"  {'paths':<26}Print the project, data, weight and output roots"]
    return '\n'.join(lines)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ('-h', '--help'):
        print(usage())
        return
    selected, remaining = args[0], args[1:]
    if selected == 'paths':
        from bha.paths import DATA_ROOT, MODELS_ROOT, OUTPUT_ROOT, PROJECT_ROOT
        print(json.dumps(dict(project=str(PROJECT_ROOT), data=str(DATA_ROOT),
                              pretrained=str(MODELS_ROOT), outputs=str(OUTPUT_ROOT)), indent=2))
        return
    if selected not in COMMANDS:
        print(usage(), file=sys.stderr)
        raise SystemExit(f'bha: unknown command {selected!r}')
    if remaining[:1] == ['--']:
        remaining = remaining[1:]
    module = COMMANDS[selected][0]
    sys.argv = [f'bha {selected}', *remaining]
    runpy.run_module(module, run_name='__main__')


if __name__ == '__main__':
    main()
