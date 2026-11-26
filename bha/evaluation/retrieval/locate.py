"""Find the inputs of a recorded run configuration on this machine.

Checkpoints record the data, cached-target and initial-checkpoint paths of the
machine they were trained on.  An evaluator resolves every such entry in this
order:

1. an explicit command-line option (``--data-root``);
2. the location declared for the dataset in ``bha/pipelines/datasets.py`` below
   ``BHA_DATA_ROOT``, and for Stage-1 weights the launcher layout next to the
   stage directory (``<cell>/stage1/models/**/best.pth``), if it exists;
3. the recorded value, if that path exists.

``relocate`` prints one ``RESOLVED`` line per entry with the source it used.
"""
from __future__ import annotations

import os
from pathlib import Path

from bha.pipelines.datasets import TEACHERS, get_dataset


def dataset_name(config: dict, explicit: str | None = None) -> str:
    name = explicit or os.environ.get('BHA_DATASET', '').strip() or config.get('dataset')
    if name:
        return name
    return 'things-meg' if config.get('modality') == 'meg' else 'things-eeg2'


def stage1_weights(stage_dir: Path | None):
    """(best.pth, patch_proj.pth) of the cell that holds ``stage_dir``, or (None, None)."""
    if stage_dir is None:
        return None, None
    stage_dir = Path(stage_dir).resolve()
    # <cell>/stage1, <cell>/stage2 and <cell>/three_stage/<step> all belong to <cell>
    for cell in (stage_dir.parent, stage_dir.parent.parent):
        models = cell / 'stage1' / 'models'
        matches = sorted(models.rglob('best.pth')) if models.is_dir() else []
        if len(matches) == 1 and matches[0].with_name('patch_proj.pth').is_file():
            return matches[0], matches[0].with_name('patch_proj.pth')
    return None, None


def relocate(config: dict, stage_dir=None, dataset: str | None = None, data_root=None,
             variant: str | None = None, verbose: bool = True) -> dict:
    """Copy of ``config`` whose path entries point at files of this machine."""
    spec = get_dataset(dataset_name(config, dataset)).variant(variant)
    protocol = 'loso' if config.get('evaluation_protocol') == 'strict_loso' else 'within'
    subject = config.get('subject') if config.get('subject') in spec.subjects else spec.subjects[0]
    paths = spec.paths(protocol, subject, data_root)
    candidates = dict(data_root=paths.data, training_images=paths.train_images, test_images=paths.test_images,
                      openclip_train=paths.openclip_train, openclip_test=paths.openclip_test)
    for name, _, _, _ in TEACHERS:
        candidates[f'{name}_train'] = getattr(paths, f'{name}_train')
        candidates[f'{name}_test'] = getattr(paths, f'{name}_test')
    checkpoint, projector = stage1_weights(stage_dir)
    out, report = dict(config), {}
    for key, candidate in candidates.items():
        if key not in config or config[key] is None:
            continue
        recorded = Path(str(config[key]))
        if data_root is not None:
            out[key], report[key] = str(candidate), 'option'
        elif Path(candidate).exists():
            out[key], report[key] = str(candidate), 'registry'
        elif recorded.exists():
            out[key], report[key] = str(recorded), 'recorded'
        else:
            raise FileNotFoundError(
                f'{key}: neither {candidate} (dataset registry below the data root) nor the recorded '
                f'{recorded} exists; set BHA_DATA_ROOT or pass --data-root')
    for key, local in (('init_checkpoint', checkpoint), ('init_shared_visual_projector', projector)):
        if not config.get(key):
            continue
        # init_checkpoint of a three-stage step names the previous step, not Stage 1
        if local is not None and Path(str(config[key])).name == local.name:
            out[key], report[key] = str(local), 'stage directory'
        elif Path(str(config[key])).exists():
            report[key] = 'recorded'
        else:
            report[key] = 'recorded file not on this machine; only read by evaluators that rebuild Stage 1'
    record = config.get('openclip_cache_manifest')
    if record is not None and not Path(str(record.get('path', ''))).exists():
        # The recorded manifest belongs to the training machine; use this machine's one.
        out.pop('openclip_cache_manifest')
        if paths.openclip_manifest.is_file():
            os.environ.setdefault('BHA_OPENCLIP_MANIFEST', str(paths.openclip_manifest))
        report['openclip_cache_manifest'] = f'local ({os.environ.get("BHA_OPENCLIP_MANIFEST", "none")})'
    if verbose:
        for key, source in report.items():
            print(f'RESOLVED {key} = {out.get(key, "-")} ({source})', flush=True)
    return out
