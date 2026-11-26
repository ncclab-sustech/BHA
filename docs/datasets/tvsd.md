# THINGS Ventral Stream Spiking Dataset (macaque multi-unit activity)

BHA on TVSD uses the THINGS-MEG recipe with unchanged hyperparameters and the same four
teachers; one model per animal (sub-01 = monkey N, sub-02 = monkey F). Everything is
registered as `tvsd` in `bha/pipelines/datasets.py`; the launchers pass `--dataset tvsd` to
the trainers, and without that option the THINGS-EEG2 / THINGS-MEG code paths are unchanged.

The reported split is the zero-shot split of Song et al. (2026): the 100 test concepts
are removed from training, leaving 1,754 concepts x 12 images = 21,048 training images;
the test set is the 100 test images with 30 repetitions each (queries = repetition mean).
The dataset's official split (all 1,854 concepts, 22,248 training images, where the test
concepts also occur in training) is available as `--variant official`.

## Raw inputs

Obtain TVSD from its providers (Papale et al., "An extensive dataset of spiking activity
to reveal the syntax of the ventral stream", Neuron 2025) and the stimuli from the THINGS
database (Hebart et al., 2019). Access and licence: see each dataset's own terms.

`bha.data.prepare_tvsd` reads one directory (`--source`) holding the normalized MUA in
five time bins (window centres 12.5, 37.5, 62.5, 87.5 and 112.5 ms) together with the
per-day normalization statistics:

| File | Content |
|---|---|
| `images.csv` | one row per image in `image_index` order (22,248 training + 100 test): `image_index`, `official_split`, `concept_id`, `image_id`, `source_image_path` (THINGS image; absolute or relative to `--things-images`) |
| `monkeyN.h5`, `monkeyF.h5` | `profiles/official_reproduction/train/{spatiotemporal,image_indices}`, `.../test_trials/spatiotemporal` (100 x 30 presentations), `.../test/image_indices`, `.../stats/spatiotemporal/{train_valid_channel_mask,train_mean,train_std}` (per recording day), `raw_features/spatiotemporal` (per trial, before normalization), `metadata/{ALLMAT,train_trial_rows,test_trial_rows,roi}` |

Channels are 1,024 per animal; the training-valid channel mask keeps 960 (monkey N) and
1,024 (monkey F). This container is an intermediate export of the dataset release
(time-resolved MUA binned into the five windows, the trial table `ALLMAT`, and the
per-day z-scoring statistics of the dataset's normalization). The script that writes it
from the provider's files is not part of this release yet; see the note at the end.

## Preprocessing

`ROOT` is `$BHA_DATA_ROOT/TVSD/bha` (the location declared in the registry).

```bash
# 1. official split in the THINGS-MEG on-disk layout + THINGS-style image tree
bha prepare-tvsd official --source SOURCE --out ROOT/official
# 2. teacher features and SDXL-VAE targets (22,248 + 100 images)
bha extract-features --dataset tvsd --variant official
# 3. zero-shot split: data re-normalised without the removed concepts, feature tables
#    and image tree subset from the official ones
bha prepare-tvsd zeroshot --source SOURCE --official ROOT/official --out ROOT/zeroshot
```

Training rows are one presentation per image, ordered by image index (concept-major, 12
images per concept, the THINGS-MEG structure); test rows are image-major (100 images x 30
presentations). Only valid channels are kept and non-finite values are set to 0. For the
zero-shot split the per-day, per-channel, per-bin mean and standard deviation (ddof = 1)
are refit on the retained training trials only, and training and test trials are z-scored
with these statistics, so no test-session statistics are used. The recomputation is first
checked against the stored statistics on all training trials. `data/split_audit.json`
lists the removed concepts.

## Training and evaluation

```bash
bha run-retrieval --dataset tvsd --seeds 42 43 44 --gpus 0 1
bha summarize tvsd-retrieval --root $BHA_OUTPUT_ROOT/runs/retrieval/tvsd
bha run-reconstruction --dataset tvsd --seeds 42 43 44 --gpus 0 1
bha summarize reconstruction --root $BHA_OUTPUT_ROOT/runs/reconstruction/tvsd \
    --metrics-file reconstruction/evaluation/reconstruction_metrics.json
```

A cell is `seed<S>/within/sub-0X`. `run-retrieval` uses the `three-stage` recipe (the
default for this dataset): input audit, Stage 1, the anchor and grouped readout steps,
freeze and configuration audits, the Stage-1 test evaluation and a replay of the grouped
checkpoint (`bha evaluate-retrieval --dataset tvsd`, output `three_stage/evaluation/grouped`).
The trainer writes the
test metrics of every readout to `three_stage/{anchor,grouped}/metrics_best_raw_top1.json`
(raw, CSLS-2, CSLS-10); `summarize tvsd-retrieval` reports 100-way Top-1/Top-5 in both
directions for `stage1_fused`, the shared readout, the full method (`grouped_gated`) and
every single teacher branch of the final model (`grouped_openclip`, `grouped_dinov2l`,
`grouped_mae`, `grouped_dfn`). `run-reconstruction` trains the adapters of one animal
(adapter seed = retrieval seed; validation split seed and generation seed 42), generates
100 x 3 images with the frozen SDXL-Turbo + IP-Adapter generator and computes the eight
metrics. Add `--variant official` to every command for the official split (output roots
then end in `tvsd-official`).

The reported runs used the training seed also for the Stage-1/readout validation split;
pass `--validation-split-seed <seed>` to `run-retrieval` to repeat seeds 43 and 44 exactly
(the launcher default is 42 for every seed).

Reported for the zero-shot split (mean over three seeds and both animals): brain-to-image
Top-1 100.0% for the full method, 97.8% for the DFN branch alone and 70.2% for the
OpenCLIP branch alone; reconstruction PixCorr 0.268 and SSIM 0.465.

## What differs from THINGS-MEG

| THINGS-MEG | TVSD | Reason |
|---|---|---|
| 271 sensors x 201 samples | 960 / 1,024 channels x 5 time bins | recording format |
| 1,654 training / 200 test concepts, 12 test repetitions | 1,754 (zero-shot) or 1,854 training concepts, 100 test images, 30 test repetitions | dataset |
| learned ID + montage RoPE | `learned_id` | no sensor montage for Utah arrays; the canonical channel order is the data order |
| temporal stage of the canonical-ATMS readout in one pass | exact sensor-row-chunked temporal stage; batch-chunked forward of the frozen brain in Stages 1/2 | memory, see below |
| metrics: raw and CSLS-10 | additionally CSLS-2 | 100-way test |

Grouping (K=4 x R=64), the concept average (K=4, weight 0.25), 3 rounds per epoch, the
10% held-out validation concepts with 12-signal averages, all losses, heads, learning
rates, epochs/patience and checkpoint selection are the THINGS-MEG values.

## Memory: why the temporal stage is chunked

The temporal stage of the canonical-ATMS readout materialises several `[B, 64, C, 250]`
float32 tensors, so memory grows linearly with the channel count C. With the unchanged
recipe (float32, 256 grouped + 64 concept-averaged rows per step) 271 MEG sensors need
about 21 GB, but 960-1,024 channels exceed a 95 GB GPU; ordinary gradient checkpointing
does not help because the backward pass rebuilds the same tensors.
`bha.models.encoders.tvsd_memory` therefore

* recomputes the temporal stage (four convolution branches, BatchNorm, ELU, pooling) in
  chunks of sensor rows inside a custom autograd function with an analytic BatchNorm
  gradient. Batch statistics are accumulated over the chunks in float64 and the running
  statistics are updated exactly once per forward pass, so values and gradients equal the
  unchunked module up to float32 summation order (`tests/test_tvsd_memory.py`);
* splits the batch for the frozen, eval-mode brain of Stages 1/2 (the logical batch and
  all losses are unchanged);
* checkpoints each sensor-row chunk in the reconstruction head stage, where gradients
  flow through the frozen readout.

Peak memory of BrainViT alone at 1,024 channels and batch 256 drops from more than 95 GB
to about 33 GB.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--variant zeroshot` / `official` (launchers) | `zeroshot` | data split; sets `BHA_TVSD_TRAIN_CLASSES` (1754 / 1854) for the trainers |
| `--dataset tvsd` (trainers) | unset | dataset switch (exported as `BHA_DATASET` for worker processes) |
| `BHA_TVSD_CHANNELS` | read from the data | override of the channel count |
| `BHA_TVSD_CHUNK_GB` | 2 | activation budget of one sensor-row chunk |
| `BHA_TVSD_BRAIN_CHUNK` | 256 | batch chunk of the frozen brain |

The three `BHA_TVSD_*` variables stay environment variables because they are read inside
the readout and the data module, where no argument reaches.

## Hardware

Measured on 95 GB GPUs shared with other jobs.

| Step | GPU memory | Time |
|---|---|---|
| BrainViT pretraining | about 57 GB per process (sampled peak 83 GB) | 5-8 min per epoch, about 4.5 h |
| Stages 1/2 | below the pretraining peak | 10-25 min each |
| Reconstruction adapters (batch 256) | about 30 GB (semantic adapter, estimated), 12 GB (spatial adapter) | 2-4 h |
| Generation + metrics (100 x 3 images) | about 12 GB / 5 GB | about 5 min |

## Note on the raw-data conversion

The preprocessing above starts from the HDF5 container and `images.csv` described under
"Raw inputs". **The converter from the provider's raw files to that container (binning,
trial table, per-day statistics) is not included in this repository.**
