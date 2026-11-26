# Repository architecture

The repository contains the direct implementation of the method and the launchers
that reproduce the main retrieval and reconstruction results on THINGS-EEG2 and
THINGS-MEG, and the same recipe on NSD (7T fMRI) and TVSD (macaque multi-unit
activity). Python code is one installable package, `bha`; every step is a module
that can be run with `python -m <module>` or through the `bha` command.

| Location | Responsibility |
|---|---|
| `bha/cli.py` | `bha <command>` dispatcher (no model or data is loaded for `--help`) |
| `bha/paths.py` | The four roots (`BHA_PROJECT_ROOT`, `BHA_DATA_ROOT`, `BHA_PRETRAINED_ROOT`, `BHA_OUTPUT_ROOT`) and `${...}` placeholder expansion for configs |
| `bha/pipelines/` | Launchers: `datasets.py` (dataset registry), `features.py`, `retrieval.py`, `reconstruction.py`, `summarize.py`, `common.py`, `nsd_mindeye2.py` (NSD pretrain -> fine-tune protocol) |
| `bha/data/` | `dataset_switch.py` (active dataset of a process), `nsd.py` (NSD dataset and voxel tokenizer), `tvsd.py` (TVSD constants), `prepare_nsd.py`, `prepare_tvsd.py`; THINGS-EEG2 and THINGS-MEG datasets, sensor montages, trial averaging, cache validation, feature extractors (`features/`), MEG leave-one-subject-out normalization |
| `bha/models/encoders/` | BrainViT (`brain_vit.py`), the convolutional sensor readout and fused-target projector (`atms.py`), encoder factory, `tvsd_memory.py` (exact chunked temporal stage for 960-1,024 channels) |
| `bha/models/retrieval/group_moe.py` | Stage-2 model: frozen BrainViT, shared head, visual adapters, teacher-specific Group MoE, router and gate |
| `bha/models/reconstruction/` | Semantic adapters (`task_adapters.py`), latent pyramid (`latent_pyramid.py`), MEG adapters (`meg_adapters.py`) |
| `bha/models/layers/`, `bha/models/priors/`, `bha/models/readouts/`, `bha/losses/` | Building blocks imported by the encoders and trainers |
| `bha/training/pretrain.py` | Stage 1: BrainViT and the fused visual target, trained jointly |
| `bha/training/retrieval/trainer.py` | Stage-2 trainer for EEG and MEG (`--modality`) |
| `bha/training/reconstruction/` | `semantic.py` and `spatial.py` (EEG adapters), `meg.py` (MEG adapters) |
| `bha/evaluation/retrieval/` | `default.py` (protocol-aware evaluation), `shared_readout.py` (Stage-2 checkpoint replay), `locate.py` (re-points the paths recorded in a checkpoint to this machine, see [checkpoints.md](checkpoints.md)), `score_metrics.py` (raw / CSLS Top-k), `metrics.py` (Stage-1 feature extraction and retrieval metrics), `nsd.py` (NSD 300-way / 1000-way image and brain retrieval) |
| `bha/evaluation/audits/` | `protocol.py` (data and architecture checks), `joint_heads.py` (initialization, gradient, split and freeze audits of Stage 2), `stage_freeze.py` (three-stage freeze audit), `ported.py` (NSD / TVSD input and configuration audits) |
| `bha/evaluation/reconstruction/` | The eight image metrics (`metrics.py`) and the directory evaluator |
| `bha/reconstruction/` | Generation with frozen SDXL (`sdxl.py`, `generate_meg_brainvit_reconstruction.py`, `pipelines/sdxl.py`) and training-free guidance |
| `configs/` | `retrieval/default.json`, `reconstruction/default.json`, `reconstruction/meg_default.json`, `reconstruction/nsd_default.json`, `reconstruction/tvsd_default.json` |
| `tests/` | Unit tests that need PyTorch but no data, weights or GPU |
| `datasets/`, `models/`, `outputs/` | Default locations of the data, weight and output roots (contents are not tracked) |

## Stages and modules

Retrieval, `bha run-retrieval` (`bha/pipelines/retrieval.py`):

| Stage | Module | Notes |
|---|---|---|
| data audit | `bha.evaluation.audits.protocol data` | subjects and files allowed by the protocol |
| Stage 1 | `bha.training.pretrain` | selects the minimum validation loss; writes `best.pth` (BrainViT) and `patch_proj.pth` (fused visual target) |
| Stage 2 (`two-stage`) | `bha.training.retrieval.trainer --grouped-h-input ...` | backbone and fused target frozen; selects validation raw Top-1 |
| audits | `bha.evaluation.audits.joint_heads` | frozen modules byte-identical, Group MoE updated, canonical split |
| evaluation | `bha.evaluation.retrieval.default` | within-subject: Stage-2 gated scores; leave-one-subject-out: Stage-1 output against the frozen fused target |

The `three-stage` recipe replaces Stage 2 by two trainer calls on the same Stage-1
checkpoint (anchor readout, then grouped-soft experts trained alone) followed by
`bha.evaluation.audits.stage_freeze`. Its last checkpoint is the frozen backbone
container that the reconstruction trainers load; they use only its BrainViT trunk.

Reconstruction, `bha run-reconstruction` (`bha/pipelines/reconstruction.py`):
`semantic` -> `spatial` (phase A, phase B) -> `generate` -> `evaluate` for
THINGS-EEG2, `train` -> `generate` -> `evaluate` for THINGS-MEG, with optional
training-free guidance (`guidance`).

One training seed never changes the data split: the launchers export
`VALIDATION_SPLIT_SEED` (default 42), which `bha.training.pretrain.validation_split_seed`
reads in Stage 1 and Stage 2.

## NSD and TVSD

Both datasets run the THINGS-MEG recipe (`--modality meg`) and are registered as `nsd` and
`tvsd`. What their data format forces beyond the registry entry sits behind one
process-wide choice, `--dataset <registry name>` on the trainers
(`bha/data/dataset_switch.py`; the launchers pass it for these two datasets only, so the
THINGS command lines are unchanged):

| | NSD | TVSD |
|---|---|---|
| input | per-subject linear voxel tokenizer in front of BrainViT (`bha/data/nsd.py`, hooked in `brain_vit.py`) | 960 / 1,024 channels x 5 bins; chunked temporal stage (`tvsd_memory.py`, hooked in `atms.py` and `group_moe.py`) |
| data module | `NSDDataset` (class = image, single-trial rows, fixed image holdout) | `MEGDataset` with the TVSD constants of `bha/data/tvsd.py` |
| cells | one joint model (`joint8`), scored on four subjects | one model per animal |
| recipe | `three-stage`; audits `bha.evaluation.audits.ported`; evaluation `bha.evaluation.retrieval.nsd` | `three-stage`; same audits; test metrics from the trainer, the Stage-1 evaluation and a replay of the grouped checkpoint (`bha evaluate-retrieval --dataset tvsd`) |
| variants (`--variant`) | `session`, `train-stats` | `zeroshot`, `official` |
| reconstruction | MEG adapters, one set for all subjects, generation per evaluated subject | MEG adapters per animal |

The two-stage recipe and the leave-one-subject-out protocol are not defined for these
datasets; of the THINGS evaluators only the checkpoint replay is used (TVSD). Details:
`docs/datasets/nsd.md`, `docs/datasets/tvsd.md`.

## Adding a dataset

1. **Data module.** Provide a dataset class with the interface of
   `bha/data/things_meg.py::MEGDataset` (items carry the recording, class label,
   image index and, optionally, the subject index) and, if the sensors have a
   layout, a montage module like `bha/data/meg_montage.py`.
2. **Trainers.** `bha/training/pretrain.py` and `bha/training/retrieval/trainer.py`
   select the data module, input shape and split layout from `--modality`; add the
   new modality where `"meg"` is handled (dataset construction, channels and time
   samples, conditions per class). The split audit in
   `bha/evaluation/audits/joint_heads.py::split_audit` and the evaluators in
   `bha/evaluation/retrieval/` hold the subject count and input shape per modality.
3. **Registry.** Add one `register_dataset(DatasetSpec(...))` call in
   `bha/pipelines/datasets.py`: modality, subjects, input shape, folders below the
   data root, dataset-specific Stage-1 options and which reconstruction path
   (`'eeg'` or `'meg'`) applies. The launchers and `bha extract-features` read
   nothing else, so no launcher code changes.
4. **Configs.** Add the signal-averaging block of the new modality to
   `configs/retrieval/default.json` (`training.signal_averaging_defaults`) and, for
   reconstruction, a profile next to `configs/reconstruction/meg_default.json`.
