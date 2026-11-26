# Beyond Hierarchical Alignment (BHA)

Code for **Beyond Hierarchical Alignment: Distilling Teacher Diversity for Brain Visual Decoding**.

Dongyang Li, Peng Jiang, Jiayu Zuo, Chen Wei, Mei Wang, Liyuan Wang, Xiaoxuan Jia, Quanying Liu

Tsinghua University · Southern University of Science and Technology · Omni-Intelligence

[Project page](https://ncclab-sustech.github.io/BHA-project-page/)

## Overview

Brain decoding usually aligns neural recordings with the features of one pretrained
vision model, or with several models fused into a single target. BHA keeps the
teachers apart. It learns a shared brain–visual alignment and, on the same brain
backbone, one prediction space per teacher, then composes their matching scores
with learned weights. The same backbone drives image reconstruction through
semantic and spatial adapters that predict the native conditions of a frozen
image generator.

- **Stage 1** jointly trains the brain encoder (BrainViT) and a fused visual
  target from four teachers: OpenCLIP ViT-H/14, DFN, MAE and DINOv2.
- **Stage 2** freezes the backbone and trains teacher-specific readouts. At test
  time the shared score and the teacher scores are combined by a learned gate and
  learned teacher weights.
- **Reconstruction** trains a semantic adapter (OpenCLIP image embedding, used
  through IP-Adapter) and a spatial adapter (SDXL-VAE latent) on the frozen
  backbone. The generator is not fine-tuned. Optional training-free guidance
  pulls the sample toward the predicted VAE latent.

This repository contains the implementation of the method and what is needed to
reproduce the main retrieval and reconstruction results: preprocessing, feature
extraction, training, evaluation and result summaries.

## Datasets

| Dataset | Recording | Tasks | Guide |
|---|---|---|---|
| THINGS-EEG2 | EEG, 10 subjects | retrieval (within-subject, leave-one-subject-out), reconstruction | [docs/reproduction.md](docs/reproduction.md) |
| THINGS-MEG | MEG, 4 subjects | retrieval (within-subject, leave-one-subject-out), reconstruction | [docs/reproduction.md](docs/reproduction.md) |
| NSD | 7T fMRI, 8 subjects | retrieval and reconstruction: joint 8-subject model, MindEye2 protocol | [docs/datasets/nsd.md](docs/datasets/nsd.md) |
| TVSD | macaque multi-unit activity, 2 animals | retrieval and reconstruction: zero-shot split, official split | [docs/datasets/tvsd.md](docs/datasets/tvsd.md) |

No recordings, stimuli, pretrained weights or generated images are distributed
here. Each dataset is used under its own terms; the guides say what to download
and where to place it.

## Installation

Python 3.10 or newer and a CUDA build of PyTorch are required.

```bash
git clone https://github.com/ncclab-sustech/BHA.git
cd BHA
python -m pip install -e .
bha --help
```

Four environment variables set where things live. `bha paths` prints the values in use.

| Variable | Default | Contents |
|---|---|---|
| `BHA_PROJECT_ROOT` | this checkout | `configs/` |
| `BHA_DATA_ROOT` | `datasets/` | recordings, stimuli, cached visual targets |
| `BHA_PRETRAINED_ROOT` | `models/` | teacher, generator and metric weights |
| `BHA_OUTPUT_ROOT` | `outputs/` | runs and summaries |

## Quick start

The example below runs THINGS-EEG2 end to end. [docs/reproduction.md](docs/reproduction.md)
gives the expected data layout, the commands for THINGS-MEG, and every step the
launchers call.

```bash
# 1. Cache the visual targets (teachers, OpenCLIP, SDXL-VAE latents)
bha extract-features --dataset things-eeg2

# 2. Retrieval: Stage 1 -> Stage 2 -> evaluation, 10 subjects x 3 seeds
bha run-retrieval --dataset things-eeg2 --protocol within --seeds 42 43 44 --gpus 0 1 2 3
bha run-retrieval --dataset things-eeg2 --protocol loso   --seeds 42 43 44 --gpus 0 1 2 3
bha summarize retrieval --root $BHA_OUTPUT_ROOT/runs/retrieval/things-eeg2 --protocol within

# 3. Reconstruction: adapters -> generation -> metrics
bha run-retrieval --dataset things-eeg2 --protocol within --recipe three-stage --seeds 42 --gpus 0 1 2 3
bha run-reconstruction --dataset things-eeg2 --seeds 42 --gpus 0 1 2 3
bha summarize reconstruction --root $BHA_OUTPUT_ROOT/runs/reconstruction/things-eeg2
```

With `bha run-retrieval` and `bha run-reconstruction`, add `--dry-run` to print
every command the launcher would run, `--smoke` for a short end-to-end check,
and `--subjects sub-01` to run a single subject. Each
stage is also available as its own command (`bha pretrain`, `bha train-retrieval`,
`bha evaluate-retrieval`, `bha train-semantic`, `bha train-spatial`,
`bha reconstruct`, `bha evaluate-reconstruction`).

NSD and TVSD use the same two launchers after a dataset-specific preparation step
(`bha prepare-nsd`, `bha prepare-tvsd`):

```bash
bha run-retrieval --dataset nsd --seeds 42 43 44 --gpus 0 1 2
bha run-reconstruction --dataset nsd --seeds 42 43 44 --gpus 0 1 2
bha nsd-mindeye2 run --target sub-01 --seed 42 --gpu 0 --reconstruction

bha run-retrieval --dataset tvsd --seeds 42 43 44 --gpus 0 1
bha run-reconstruction --dataset tvsd --seeds 42 43 44 --gpus 0 1
```

The two dataset guides give the raw inputs, the preparation commands, the
summary commands and the GPU memory each step needs.

## Repository layout

```text
bha/
  pipelines/       launchers: feature extraction, retrieval, reconstruction, summaries
  data/            dataset modules, preprocessing and feature extraction
  models/          BrainViT encoder, readouts, reconstruction adapters
  training/        Stage 1, Stage 2 and reconstruction trainers
  evaluation/      retrieval and reconstruction metrics, protocol audits
  reconstruction/  generation with the frozen SDXL generator, training-free guidance
  losses/          contrastive loss
configs/           default retrieval and reconstruction settings
docs/              reproduction guide, architecture notes, dataset guides
tests/             unit tests
```

[docs/architecture.md](docs/architecture.md) describes the modules in more detail.

## Reproducibility notes

- The retrieval protocol averages subjects within a training seed and then the
  three seeds (42, 43, 44). The train/validation image split is fixed by
  `VALIDATION_SPLIT_SEED=42` for every training seed; the launchers set it.
- On THINGS-EEG2 and THINGS-MEG, within-subject retrieval scores the Stage-2
  gated composition and leave-one-subject-out retrieval scores Stage-1 outputs.
  NSD and TVSD have their own evaluators, described in the dataset guides.
- CSLS uses k = 2 and takes its neighbours from the test set, so it is
  transductive. Raw scores are the primary comparison.
- Visual targets extracted on a different machine can differ from ours in the
  last digits, which can move results slightly.

## Citation

```bibtex
@article{li2026bha,
  title  = {Beyond Hierarchical Alignment: Distilling Teacher Diversity for Brain Visual Decoding},
  author = {Li, Dongyang and Jiang, Peng and Zuo, Jiayu and Wei, Chen and Wang, Mei and Wang, Liyuan and Jia, Xiaoxuan and Liu, Quanying},
  year   = {2026}
}
```

## License

Original BHA code is released under the [MIT License](LICENSE). Components
adapted from other projects keep their own terms, listed in
[licenses/third_party_notices.md](licenses/third_party_notices.md).
