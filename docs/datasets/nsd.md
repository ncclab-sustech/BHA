# Natural Scenes Dataset (7T fMRI)

BHA on NSD uses the THINGS-MEG recipe and the same four teachers. Only the input
tokenizer changes: a linear voxel tokenizer per subject in front of the shared BrainViT.
The dataset is registered as `nsd` in `bha/pipelines/datasets.py`; the launchers pass
`--dataset nsd` to the trainers, and without that option the THINGS-EEG2 / THINGS-MEG code
paths are unchanged.

Two rows are reported, both evaluated on subjects 1, 2, 5 and 7 with the MindEye protocol
(single-trial training; test = the shared 1,000 images, responses averaged over the three
repetitions):

| Row | Model | Voxel normalisation |
|---|---|---|
| Joint 8-subject | one model trained on all eight subjects | z-score per session over all trials |
| MindEye2 protocol | pretrain on the other seven subjects, fine-tune on the target's 40 sessions | z-score per session with training-trial statistics only |

## Raw inputs

Obtain NSD from its providers (Allen et al., "A massive 7T fMRI dataset to bridge
cognitive neuroscience and artificial intelligence", Nature Neuroscience 2022). Access and
licence: see the dataset's own terms. The stimuli are COCO images (Lin et al., 2014); see
the COCO terms.

Expected below one directory (`--nsd-raw`), in the layout of the NSD release:

| Path | Used for |
|---|---|
| `nsddata_betas/ppdata/subjXX/func1pt8mm/betas_fithrf_GLMdenoise_RR/betas_sessionNN.nii.gz` | single-trial betas (GLMsingle, 1.8 mm), all acquired sessions: 40/40/32/30/40/32/40/30 for subjects 1-8 |
| `nsddata/ppdata/subjXX/func1pt8mm/roi/nsdgeneral.nii.gz` | ROI mask (`> 0`); 15724, 14278, 15226, 13153, 13039, 17907, 12682, 14386 voxels |
| `nsddata/experiments/nsd/nsd_stim_info_merged.csv` | experiment design: trial -> image, `shared1000`, COCO id and crop box |
| `nsddata/stimuli/nsd/shared1000/*.png` | optional, image audit only |

Stimuli: the reported runs rebuilt the 73,000 stimuli from the COCO originals
(`train2017/`, `val2017/`) with the NSD recipe (crop by `cropBox`, PIL bicubic resize to
425 x 425; 46.9 dB mean PSNR against the official shared1000 PNGs). The official
`nsd_stimuli.hdf5` can be used instead (`--stimuli-hdf5`); features then differ slightly
from the reported runs.

## Preprocessing

`ROOT` is `$BHA_DATA_ROOT/NSD/bha` (the location declared in the registry), `RAW` the NSD
download. `prepare-nsd betas` needs `nibabel`.

```bash
# 1. trial-level nsdgeneral betas: x slope + inter, /300, z-score per voxel within session
bha prepare-nsd betas --nsd-raw RAW --out ROOT/prepared/session/betas
# 2. (MindEye2 protocol) the same betas with training-trial statistics only
bha prepare-nsd renormalize --nsd-raw RAW --src ROOT/prepared/session/betas \
    --dst ROOT/prepared/train-stats/betas
# 3. stimuli, one folder per image (all/ and shared1000/); default source: COCO originals
bha prepare-nsd images --nsd-raw RAW --coco COCO --out ROOT/images
# 4. split, repetition-averaged validation/test queries, manifest (once per variant)
for V in session train-stats; do
  bha prepare-nsd split --nsd-raw RAW --betas ROOT/prepared/$V/betas \
      --out ROOT/prepared/$V/data --image-root ROOT/images/all
done
# 5. targets of all 73,000 images (ROOT/features_raw), then the training tables
bha extract-features --dataset nsd
bha prepare-nsd tables --raw ROOT/features_raw --data ROOT/prepared/session/data --out ROOT/features
```

`prepare-nsd images --stimuli-hdf5 <nsd_stimuli.hdf5>` writes the official stimuli instead
of the COCO rebuild; that branch is untested and its features differ slightly from the
reported runs.

The split is the same for both variants (seed 42): per subject the shared1000 images are
the test set and are excluded from training and validation for every subject; 10% of the
remaining images are the validation holdout (repetition-averaged queries); every single
trial of the other images is a training row (172,670 trials of 62,610 subject-image
pairs; 6,956 validation images). The training feature table has 69,566 rows (nsdId
order), the test table 1,000.

## Training and evaluation

### Joint 8-subject model

```bash
bha run-retrieval --dataset nsd --seeds 42 43 44 --gpus 0 1 2
bha summarize nsd-retrieval --root $BHA_OUTPUT_ROOT/runs/retrieval/nsd
bha run-reconstruction --dataset nsd --seeds 42 43 44 --gpus 0 1 2
bha summarize reconstruction --root $BHA_OUTPUT_ROOT/runs/reconstruction/nsd \
    --metrics-file reconstruction/evaluation/reconstruction_metrics.json
```

The cell is `seed<S>/within/joint8`. `run-retrieval` uses the `three-stage` recipe (the
default for this dataset): input audit, Stage 1 (`bha.training.pretrain`), the anchor and
grouped readout steps (`bha.training.retrieval.trainer`, `--evaluation-protocol
pooled_within`), freeze and configuration audits, and `bha evaluate-retrieval-nsd`, which
writes `three_stage/evaluation/nsd_retrieval_{table.md,metrics.tsv,metrics.json}`: top-1
image retrieval (brain -> image) and brain retrieval (image -> brain), 300-way averaged
over 30 seeded draws and 1000-way, raw cosine scores (CSLS-2 as a secondary score).
Readouts: `stage1_fused` (Stage 1 alone), `grouped_shared` (shared readout only) and
`grouped_gated` (the full method). `run-reconstruction` trains one adapter set on all
subjects (`seed<S>/joint8/training`, adapter seed = retrieval seed) and, per evaluated
subject (`seed<S>/sub-0X/reconstruction`), generates 1,000 x 3 images with the frozen
SDXL-Turbo + IP-Adapter generator and computes the eight metrics.

Reported (mean over three seeds; subjects averaged within a seed first): 300-way image /
brain retrieval 92.9% / 94.1%; reconstruction PixCorr 0.239, SSIM 0.419, Alex(2) 88.3%,
Alex(5) 95.9%, Incep 94.1%, CLIP 94.7%, EffNet-B 0.656, SwAV 0.373.

### MindEye2 protocol

```bash
for SEED in 42 43 44; do for T in sub-01 sub-02 sub-05 sub-07; do
  bha nsd-mindeye2 run --target $T --seed $SEED --gpu 0 --reconstruction
done; done
bha summarize nsd-retrieval --root $BHA_OUTPUT_ROOT/runs/retrieval/nsd-mindeye2 --cells 'ft_*'
```

One cell is three `run-retrieval --dataset nsd --variant train-stats` calls with output
roots `pre_<target>` (seven other subjects), `ftpilot_<target>` (fine-tuning on the target
with its validation holdout, which fixes the number of epochs per stage) and
`ft_<target>` (the same fine-tuning on all of the target's training images for that
number of epochs; this run is reported). No test data enters any selection.
`--reconstruction` adds the same three steps for the adapters (roots below
`runs/reconstruction/nsd-mindeye2`); the reported reconstruction row is the mean of the
twelve `ft_*` cells.

Reported: 300-way image / brain retrieval 93.2% / 94.1%; reconstruction PixCorr 0.235,
SSIM 0.419, Alex(2) 88.1%, Alex(5) 95.7%, Incep 94.1%, CLIP 94.6%, EffNet-B 0.659,
SwAV 0.374.

## What differs from THINGS-EEG2 / THINGS-MEG

| THINGS-MEG | NSD | Reason |
|---|---|---|
| sensors x time [271 x 201] into BrainViT | per-subject `Linear(V_s, 128*32)` -> 128 tokens x 32 samples into the same BrainViT | voxels have no sensor/time grid; 4,096 is the width of MindEye2's subject-specific ridge |
| learned subject token | disabled | the tokenizer is the only subject-specific module |
| learned ID + montage RoPE | `learned_id` | no sensor montage for latent tokens |
| class = concept (12 images), K=4 x R=64 | class = image, K=3 single trials (all repetitions) x R=85 (255 rows) | NSD has no concepts; repetitions of an image are the natural positives |
| concept average of 4 trials, weight 0.25 | same-image average of the 3 trials, weight 0.25 | training matches the evaluation unit |
| 3 grouped rounds per epoch | 1 | every trial once per epoch in both cases |
| images always have K trials | images with 1-2 trials (subjects 3, 4, 6, 8) cycle them | keeps all data |
| validation: 10% held-out concepts | 10% image holdout per subject, used by all stages | closest image-level equivalent |
| one model per subject | one joint model; Stages 1/2 run `pooled_within` | MindEye2 setting |

Losses, the BrainViT backbone, the canonical-ATMS readout, the fusion projector, the
heads, gates, router, freezing, learning rates, epochs/patience and checkpoint selection
are identical. A brain row is `[V_max + 1]`: the subject's voxels, zero padding, and the
zero-based subject index in the last column, which routes the row to its tokenizer.

## Options

| Where | Option | Meaning |
|---|---|---|
| launchers | `--variant session` / `train-stats` | prepared-data variant (default `session`) |
| `run-retrieval`, `run-reconstruction` | `--train-subjects`, `--eval-subjects` | subjects of a joint run (MindEye2 steps) |
| `run-retrieval` | `--init-stage1`, `--init-projector`, `--init-anchor`, `--init-grouped` | pretrained weights of the fine-tuning steps |
| `run-retrieval` | `--fixed-epochs S1 ANCHOR GROUPED` | fixed epoch budgets, last weights kept |
| `run-retrieval`, `run-reconstruction` | `--absorb-validation <subjects>` | validation images added to training |
| `run-reconstruction` | `--init-heads`, `--fixed-epochs high=N,...` | the same two mechanisms for the adapters |
| trainers | `--dataset nsd` | dataset switch (exported as `BHA_DATASET` for worker processes) |

Environment variables that remain, because the value is needed where no argument
reaches (model construction inside `BrainViT`, dataset construction in worker processes):
`BHA_DATASET` (set by `--dataset`), `BHA_NSD_DATA` (staged data directory; set from the
data-root argument), `BHA_NSD_ABSORB_VAL` (set by the absorb-validation options), and the
token grid `BHA_NSD_TOKENS` / `BHA_NSD_TOKEN_DIM` (128 / 32; change only together for
training and evaluation).

## Hardware

Measured on 95 GB GPUs shared with other jobs (upper bounds).

| Step | GPU memory | Time |
|---|---|---|
| BrainViT pretraining (255 trials + 85 averages per step) | about 20 GB | 6-16 min per epoch, 30-50 epochs |
| Stages 1/2 (frozen brain, batch 1024) | 10-15 GB | 1-3 h each |
| Reconstruction heads (batch 256) | about 7 GB | 2-5 h, at most 12 h |
| Generation (3,000 images per subject) | about 12 GB | 25-30 min per subject |
| Reconstruction metrics (1,000 x 3) | 20-30 GB | 5-10 min per subject |

One seed of retrieval takes roughly 6-18 h on one GPU. Host memory: the prepared arrays
(about 14 GB) are read through mmap; `--cache-dir` copies them to a RAM disk or local
scratch first. Disk: about 14 GB prepared data per normalisation variant, 11 GB raw
feature caches, 6 GB tables; a BrainViT checkpoint is 1.9 GB (the tokenizers dominate:
477 M parameters for eight subjects, 3.3 M for the shared backbone).
