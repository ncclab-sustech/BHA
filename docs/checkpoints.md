# Released checkpoints

The checkpoint repository holds the seed-42 models behind the THINGS-EEG2, NSD and TVSD
results (131 files, about 15 GB). It is laid out like the run folders written by
`bha run-retrieval` and `bha run-reconstruction`, so the evaluation stages of the
launchers and the single-step evaluators run on a downloaded copy.

```bash
hf download LidongYang/BHA --local-dir CKPT
hf download LidongYang/BHA --local-dir CKPT --include "retrieval/tvsd/*"   # one part only
```

`CKPT` stands for that folder in every command below.

## 1. Layout

```text
CKPT/
  retrieval/
    things-eeg2/seed42/
      within/sub-01..sub-10/
        stage1/models/{best.pth,patch_proj.pth}      Stage-1 BrainViT and fused-target projector
        stage2/{best_raw_top1.pt,config.json}        Stage 2 of the two-stage recipe (reported retrieval model)
        three_stage/grouped/best_raw_top1.pt         three-stage grouped step (frozen trunk of the reconstruction adapters)
      loso/sub-01..sub-10/
        stage1/models/{best.pth,patch_proj.pth}      leave-one-subject-out model (held-out subject = folder name)
    nsd/seed42/within/joint8/
      nsd_input_adapter.pt                           voxel input layers of the eight subjects, stored once (see below)
      stage1/models/{best.pth,patch_proj.pth}        joint model of all eight subjects
      three_stage/grouped/best_raw_top1.pt
      three_stage/grouped/per_subject/sub-0{1,2,5,7}/scores_best_raw_top1.pt   1000 x 1000 test score matrices
    nsd-mindeye2/ft_sub-0{1,2,5,7}/seed42/within/joint8/                       MindEye2 protocol, one run per target subject
      nsd_input_adapter.pt, stage1/models/..., three_stage/grouped/best_raw_top1.pt,
      three_stage/grouped/per_subject/<target>/scores_best_raw_top1.pt
    tvsd/seed42/within/sub-01,sub-02/                zero-shot split; sub-01 = monkey N, sub-02 = monkey F
      stage1/models/{best.pth,patch_proj.pth}
      three_stage/grouped/best_raw_top1.pt
  reconstruction/
    things-eeg2/seed42/sub-01..sub-10/
      semantic/best.pt                               frozen trunk + OpenCLIP / VAE adapters
      spatial/phase_b/best.pt                        latent pyramid
    nsd/seed42/joint8/training/best.pt               one adapter set for all subjects
    nsd-mindeye2/ft_sub-0{1,2,5,7}/seed42/joint8/training/best.pt
    tvsd/seed42/sub-01,sub-02/training/best.pt
```

| Part | Files | Size |
|---|---|---|
| `retrieval/things-eeg2` | 70 | 2.3 GB |
| `retrieval/nsd` | 8 | 2.1 GB |
| `retrieval/nsd-mindeye2` | 20 | 8.2 GB |
| `retrieval/tvsd` | 6 | 0.3 GB |
| `reconstruction/things-eeg2` | 20 | 1.2 GB |
| `reconstruction/nsd`, `reconstruction/nsd-mindeye2` | 5 | 0.2 GB |
| `reconstruction/tvsd` | 2 | 0.1 GB |

Not included: THINGS-MEG models, seeds 43 and 44, the anchor step of the three-stage
recipe (its rows are left out of the NSD table below) and the first spatial phase.
Stage-1 files are plain state dictionaries. The other checkpoints
store the training configuration next to the weights; its path entries were shortened
to their last components and are not used as locations (section 2).

**NSD input layers.** An NSD model maps the voxels of each subject (14,000 to 18,000) to
4,096 dimensions with one linear layer per subject, 1.8 GB for the eight subjects. Stage 1,
the grouped step and the reconstruction adapters of one run hold identical copies of these
layers, so the release stores them once per run in `nsd_input_adapter.pt` of the retrieval
folder, and the three checkpoints carry a reference to that file.
`bha.checkpoint_io.load_checkpoint`, through which the package reads these checkpoints, puts the
tensors back and returns the payload that training wrote; plain `torch.load` returns the
checkpoint without them. The file is found in any folder above the checkpoint, so the
NSD reconstruction folders need the matching `retrieval/nsd*` folder in the same tree
(`--include "retrieval/nsd/*" --include "reconstruction/nsd/*"`).

## 2. What the commands read

Recordings, stimuli and cached targets are not part of the checkpoint repository. Prepare
them as in [reproduction.md](reproduction.md) (sections 2 and 3; NSD and TVSD:
[datasets/nsd.md](datasets/nsd.md), [datasets/tvsd.md](datasets/tvsd.md)) below
`BHA_DATA_ROOT`; reconstruction also needs SDXL-Turbo, the IP-Adapter and the metric
backbones below `BHA_PRETRAINED_ROOT`.

An evaluator resolves every input in this order (`bha/evaluation/retrieval/locate.py`):

1. an explicit option (`--data-root`; `--data` / `--features` of the NSD evaluator);
2. the location declared for the dataset in `bha/pipelines/datasets.py` below
   `BHA_DATA_ROOT`, and for Stage-1 weights `<cell>/stage1/models/` next to the stage
   folder;
3. the path recorded in the checkpoint, only if it exists.

Each resolved input is printed as a `RESOLVED <name> = <path> (<source>)` line. For
THINGS-EEG2 the OpenCLIP cache manifest of this machine
(`THINGS-EEG2/OpenCLIP/ViT-H-14_eval/manifest.json`, written by `bha extract-features`)
replaces the one recorded at training time.

The launchers write next to the checkpoints (`<cell>/evaluation`, `<cell>/logs`,
`<cell>/status.json`, `<cell>/reconstruction`); a finished step is skipped on a second
call until its `<cell>/logs/<step>.done` and output folder are removed. The single-step
commands write only to the folder given: `--output` of `bha evaluate-retrieval` must not
exist yet, `--output-dir` of `bha evaluate-retrieval-nsd` may.

## 3. Retrieval

Numbers are Top-1 / Top-5 in percent, brain-to-image, seed 42. They were obtained with
the released files and the cached targets of the reported runs; targets extracted on
other hardware or library versions are close to, not identical with, those targets
([reproduction.md](reproduction.md), section 8), so small deviations are possible.

### THINGS-EEG2, within-subject (Stage 2, gated readout)

```bash
# one subject
bha evaluate-retrieval --stage-dir CKPT/retrieval/things-eeg2/seed42/within/sub-01/stage2 \
    --output OUT/eeg_within_sub-01
# all subjects through the launcher (results: <cell>/evaluation/default_metrics.json)
bha run-retrieval --dataset things-eeg2 --protocol within --stages evaluate \
    --output-root CKPT/retrieval/things-eeg2
bha summarize retrieval --root CKPT/retrieval/things-eeg2 --protocol within
```

The first command ends with

```text
RESULT gated raw: brain-to-image Top-1 93.00 Top-5 99.50 | image-to-brain Top-1 94.00 Top-5 99.50
RESULT gated csls2: brain-to-image Top-1 98.50 Top-5 99.50 | image-to-brain Top-1 98.50 Top-5 100.00
```

(with the launcher the same two lines are in `<cell>/logs/evaluate.log`).

All ten subjects (brain-to-image):

| subject | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| raw Top-1 | 93.0 | 85.5 | 90.0 | 82.5 | 77.5 | 87.0 | 87.5 | 88.5 | 82.0 | 87.5 | 86.10 |
| raw Top-5 | 99.5 | 98.0 | 99.5 | 98.0 | 96.0 | 98.5 | 98.5 | 99.5 | 98.5 | 98.5 | 98.45 |
| CSLS-2 Top-1 | 98.5 | 94.5 | 94.5 | 92.0 | 84.5 | 95.5 | 94.0 | 96.0 | 90.5 | 95.5 | 93.55 |
| CSLS-2 Top-5 | 99.5 | 98.5 | 100.0 | 99.0 | 98.5 | 99.5 | 99.0 | 100.0 | 99.5 | 100.0 | 99.35 |

### THINGS-EEG2, leave-one-subject-out (Stage 1)

```bash
bha evaluate-retrieval --stage-dir CKPT/retrieval/things-eeg2/seed42/loso/sub-01/stage1 \
    --output OUT/eeg_loso_sub-01
bha run-retrieval --dataset things-eeg2 --protocol loso --stages evaluate \
    --output-root CKPT/retrieval/things-eeg2
bha summarize retrieval --root CKPT/retrieval/things-eeg2 --protocol loso
```

```text
RESULT pretrained raw: brain-to-image Top-1 29.00 Top-5 63.00 | image-to-brain Top-1 44.00 Top-5 78.50
RESULT pretrained csls2: brain-to-image Top-1 43.00 Top-5 81.50 | image-to-brain Top-1 48.50 Top-5 79.50
```

All ten held-out subjects (brain-to-image):

| subject | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| raw Top-1 | 29.0 | 30.0 | 14.5 | 24.5 | 14.5 | 17.0 | 24.5 | 18.0 | 15.5 | 31.0 | 21.85 |
| raw Top-5 | 63.0 | 59.0 | 39.5 | 52.0 | 42.5 | 46.5 | 48.0 | 45.5 | 43.5 | 66.0 | 50.55 |
| CSLS-2 Top-1 | 43.0 | 40.0 | 26.0 | 31.0 | 21.5 | 29.0 | 29.5 | 22.5 | 22.5 | 45.0 | 31.00 |
| CSLS-2 Top-5 | 81.5 | 70.0 | 55.5 | 60.0 | 51.5 | 60.5 | 61.5 | 54.5 | 59.5 | 82.0 | 63.65 |

### NSD, joint model of eight subjects

```bash
bha evaluate-retrieval-nsd --run-root CKPT/retrieval/nsd/seed42/within/joint8 \
    --output-dir OUT/nsd_joint8
```

prints the table of `nsd_retrieval_table.md` (Top-1, image / brain retrieval, test query
= mean of three repetitions). Its `mean` columns, raw scores:

| readout | image 300-way | brain 300-way | image 1000-way | brain 1000-way |
|---|---|---|---|---|
| `stage1_fused` | 92.5 | 93.4 | 84.7 | 86.0 |
| `grouped_gated` (full method) | 93.0 | 94.1 | 85.6 | 87.2 |

The `stage1_fused` row is computed from the Stage-1 weights; the `grouped_*` rows are read
from the released score matrices. Without those files the evaluator recomputes them from
`three_stage/grouped/best_raw_top1.pt` and gives the same table. The launcher form is
`bha run-retrieval --dataset nsd --stages evaluate --output-root CKPT/retrieval/nsd`.

### NSD, MindEye2 protocol (one target subject)

```bash
bha evaluate-retrieval-nsd --variant train-stats --subjects sub-01 \
    --run-root CKPT/retrieval/nsd-mindeye2/ft_sub-01/seed42/within/joint8 \
    --output-dir OUT/nsd_mindeye2_sub-01
```

| readout | image 300-way | brain 300-way | image 1000-way | brain 1000-way |
|---|---|---|---|---|
| `stage1_fused` | 95.5 | 95.7 | 90.0 | 90.4 |
| `grouped_gated` (full method) | 95.6 | 96.7 | 89.7 | 92.1 |

### TVSD, zero-shot split

```bash
bha evaluate-retrieval --dataset tvsd \
    --stage-dir CKPT/retrieval/tvsd/seed42/within/sub-01/three_stage/grouped \
    --output OUT/tvsd_sub-01
bha run-retrieval --dataset tvsd --stages evaluate --output-root CKPT/retrieval/tvsd
```

```text
RESULT gated raw: brain-to-image Top-1 100.00 Top-5 100.00 | image-to-brain Top-1 99.00 Top-5 100.00
RESULT gated csls2: brain-to-image Top-1 100.00 Top-5 100.00 | image-to-brain Top-1 99.00 Top-5 100.00
```

`OUT/tvsd_sub-01/metrics.json` (`all_outputs`) holds every readout: for this animal the
single teacher branches reach 100 / 100 (DFN), 92 / 100 (MAE), 90 / 99 (DINOv2) and
74 / 94 (OpenCLIP). Monkey F (`sub-02`): 100 / 100 for the full method (DFN 99 / 100,
MAE 81 / 99, DINOv2 80 / 96, OpenCLIP 78 / 96). `--variant official` selects the
official split; no model trained on it is released.

## 4. Reconstruction

Generation uses the frozen SDXL-Turbo + IP-Adapter generator; `--smoke` generates one
image of the first test class and skips the metrics (they need every test class).

### THINGS-EEG2

```bash
bha run-reconstruction --dataset things-eeg2 --subjects sub-01 --stages generate evaluate \
    --output-root CKPT/reconstruction/things-eeg2
```

writes 200 x 3 images to `<cell>/reconstruction/pyramid/generated_imgs` and the eight
metrics to `<cell>/reconstruction/pyramid/evaluation/reconstruction_metrics.json`
(`<cell>` = `CKPT/reconstruction/things-eeg2/seed42/sub-01`). Subject 1: PixCorr 0.297,
SSIM 0.461, AlexNet(2) 0.894, AlexNet(5) 0.928, InceptionV3 0.791, CLIP 0.835,
EffNet-B 0.840, SwAV 0.507. These values differ from the recorded run of the same
adapters by at most 0.003: the regenerated images are close to, not pixel-identical
with, the recorded ones.

### TVSD

```bash
bha run-reconstruction --dataset tvsd --subjects sub-01 --stages predict generate evaluate \
    --output-root CKPT/reconstruction/tvsd --retrieval-root CKPT/retrieval/tvsd
```

`predict` replaces `train`: it rebuilds the model on the grouped retrieval checkpoint,
loads the released adapters (`training/best.pt`), checks that the stored trunk equals
that checkpoint and the Stage-1 weights, and writes the test metrics and
`<cell>/predicted/predicted_conditions.pt` for the generator. Its log
(`<cell>/logs/predict.log`) ends with `PREDICT_ONLY equals recorded test metrics: True`.
Monkey N (100 x 3 images): PixCorr 0.269, SSIM 0.465, AlexNet(2) 0.912, AlexNet(5) 0.964,
InceptionV3 0.873, CLIP 0.864, EffNet-B 0.788, SwAV 0.494.

### NSD

```bash
bha run-reconstruction --dataset nsd --stages predict generate evaluate \
    --output-root CKPT/reconstruction/nsd --retrieval-root CKPT/retrieval/nsd
```

There is one cell (`seed42/joint8`); `predict` writes the conditions of the four
evaluated subjects, and every subject is generated and scored in
`CKPT/reconstruction/nsd/seed42/sub-0X/reconstruction` (1,000 x 3 images each). For this
guide only `predict` (recorded test metrics reproduced) and a `--smoke` generation were
run on the joint model; the full generation and the `nsd-mindeye2` adapter sets
(`--variant train-stats`, roots `CKPT/{reconstruction,retrieval}/nsd-mindeye2/ft_sub-0X`,
`--eval-subjects` = the target subject) were not.

## 5. Options added for downloaded checkpoints

| Command | Option | Meaning |
|---|---|---|
| `bha evaluate-retrieval` | `--data-root` | data root of this machine (overrides `BHA_DATA_ROOT` and recorded paths) |
| | `--dataset`, `--variant` | registry name and data variant; `--dataset tvsd` is required for TVSD |
| `bha evaluate-retrieval-nsd` | `--data-root`, `--variant` | `--data` and `--features` are now optional and default to the registry locations |
| `bha run-retrieval` | `--data-root` | now also passed to the evaluation step |
| `bha run-reconstruction` | `--stages predict ...` | MEG-type datasets (THINGS-MEG, NSD, TVSD): predicted conditions from existing adapters instead of training |
| `bha train-reconstruction-meg` | `--predict-only BEST_PT` | the single step behind `predict` |
