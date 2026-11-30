<div align="center">

<h1>Beyond Hierarchical Alignment:<br>Distilling Teacher Diversity for Brain Visual Decoding</h1>

**Dongyang Li**<sup>1,2,3</sup> · **Peng Jiang**<sup>1</sup> · **Jiayu Zuo**<sup>2,3</sup> · **Chen Wei**<sup>2,3</sup> · **Mei Wang**<sup>1</sup><br>
**Liyuan Wang**<sup>1,†</sup> · **Xiaoxuan Jia**<sup>1,†</sup> · **Quanying Liu**<sup>2,3,†</sup>

<sup>1</sup>Tsinghua University · <sup>2</sup>Omni-Intelligence · <sup>3</sup>Southern University of Science and Technology<br>
<sup>†</sup>Corresponding authors

[![arXiv](https://img.shields.io/badge/arXiv-2611.36444-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.36444)
[![Project Page](https://img.shields.io/badge/Project_Page-1f6feb?style=for-the-badge&logo=googlechrome&logoColor=white)](https://ncclab-sustech.github.io/BHA-project-page/)
[![Technical Report](https://img.shields.io/badge/Technical_Report-8250df?style=for-the-badge&logo=readthedocs&logoColor=white)](https://ncclab-sustech.github.io/BHA-project-page/report.html)
[![Demo](https://img.shields.io/badge/Demo-Hugging_Face-ffb000?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/spaces/LidongYang/BHA)
[![License](https://img.shields.io/badge/License-MIT-2ea44f?style=for-the-badge)](LICENSE)

**One brain encoder, four vision teachers: images retrieved and reconstructed from EEG, MEG, fMRI and multi-unit activity (MUA).**

</div>

<div align="center">
  <a href="https://ncclab-sustech.github.io/BHA-project-page/"><img src="assets/promo.webp" alt="Excerpt from the BHA film (silent): an image a participant saw next to the image decoded from their EEG" width="100%"></a>
</div>

<p align="center">
  <a href="https://ncclab-sustech.github.io/BHA-project-page/"><b>▶ Watch the film and explore the results on the project page</b></a>
</p>

<div align="center">
  <img src="assets/teaser.jpg" alt="Twenty THINGS-EEG2 test images (rows labelled Seen) and the images BHA reconstructs from the EEG recorded while a participant looked at them (rows labelled Decoded from EEG)" width="100%">
</div>

<p align="center">
  <sub>Selected THINGS-EEG2 test images and the first of three samples BHA generates from the EEG response to each. The generator is a frozen SDXL-Turbo.</sub>
</p>

<p align="center">
  <b>87.0% Top-1 from EEG (200-way) · 55.6% from MEG (200-way) · 92.9% from fMRI (300-way) · 100% from MUA (100-way)</b><br>
  <sub>Raw cosine scores. THINGS-EEG2 and THINGS-MEG within participant, NSD joint 8-subject model, TVSD zero-shot split.</sub>
</p>

Brain decoding usually aligns neural recordings with the features of one pretrained
vision model, or with several models fused into a single target. BHA keeps the
teachers apart. It learns a shared brain–visual alignment and, on the same brain
backbone, one prediction space per teacher, then composes their matching scores
with learned weights. The same backbone drives image reconstruction through
semantic and spatial adapters that predict the native conditions of a frozen
image generator.

<div align="center">
  <img src="assets/framework.png" alt="BHA framework. (a) BrainViT encoder. (b) Stage 1 pretrains BrainViT against a fusion of four frozen teachers; Stage 2 freezes it and trains routed teacher-specific experts and a shared expert whose scores are composed by a gate. (c) Reconstruction: adapters on the frozen BrainViT predict the IP-Adapter condition and the VAE latent of a frozen SDXL generator." width="100%">
</div>

- **Stage 1** jointly trains the brain encoder (BrainViT) and a fused visual
  target from four teachers: OpenCLIP ViT-H/14, DFN, MAE and DINOv2.
- **Stage 2** freezes the backbone and trains teacher-specific readouts. At test
  time the shared score and the teacher scores are combined by a learned gate and
  learned teacher weights.
- **Reconstruction** trains a semantic adapter (OpenCLIP image embedding, used
  through IP-Adapter) and a spatial adapter (SDXL-VAE latent) on the frozen
  backbone. The generator is not fine-tuned. Optional training-free guidance
  pulls the sample toward the predicted VAE latent.

## Release

- [x] Method, preprocessing, feature extraction, training and evaluation code
  for THINGS-EEG2, THINGS-MEG, NSD and TVSD
- [ ] Pretrained checkpoints and cached visual targets
- [x] [Interactive demo](https://huggingface.co/spaces/LidongYang/BHA): rankings, recordings and reconstructions for held-out test images

## Results

### Retrieval on THINGS-EEG2 and THINGS-MEG

200-way retrieval, Top-1 / Top-5 (%), mean over participants. Chance is 0.5 / 2.5.
"Within" trains and tests on the same participant; "LOSO" (leave one subject out)
tests on a participant never seen in training.

| Method | EEG within | EEG LOSO | MEG within | MEG LOSO |
|---|---|---|---|---|
| DMSA | 82.6&nbsp;/&nbsp;97.7 | 21.8&nbsp;/&nbsp;49.4 | 48.0&nbsp;/&nbsp;74.4 | 3.7&nbsp;/&nbsp;13.0 |
| **BHA**, raw scores | **87.0&nbsp;/&nbsp;98.5** | **22.5&nbsp;/&nbsp;51.6** | **55.6&nbsp;/&nbsp;85.8** | 3.6&nbsp;/&nbsp;12.8 |
| **BHA**, CSLS (k = 2) | **93.9&nbsp;/&nbsp;99.7** | **30.4&nbsp;/&nbsp;63.4** | **68.1&nbsp;/&nbsp;91.4** | 5.3&nbsp;/&nbsp;16.5 |

DMSA is the strongest earlier method in the first three settings. On MEG LOSO
every method stays close to chance; the best earlier
results are 5.4 Top-1 (MBP) and 15.9 Top-5 (LVBP). CSLS takes its neighbours from the test set,
so it is transductive; raw scores are the primary comparison. The
[paper](https://arxiv.org/abs/2611.36444) compares against nine methods.

### Reconstruction on THINGS-EEG2

| Method | PixCorr ↑ | SSIM ↑ | Alex(2) ↑ | Alex(5) ↑ | Incep ↑ | CLIP ↑ | EffNet ↓ | SwAV ↓ |
|---|---|---|---|---|---|---|---|---|
| MBP | 0.195 | 0.336 | 0.843 | 0.905 | 0.756 | 0.808 | – | 0.554 |
| **BHA** | 0.277 | 0.454 | **0.874** | **0.922** | **0.791** | **0.830** | 0.845 | 0.516 |
| **BHA** + training-free guidance | **0.283** | **0.464** | **0.874** | 0.921 | 0.790 | **0.830** | 0.845 | **0.515** |

This is a system-level comparison: earlier methods use their own generators and
sampling settings.

### NSD (7T fMRI) and TVSD (macaque multi-unit activity)

| Dataset | Setting | Retrieval Top-1 (%) | PixCorr ↑ | SSIM ↑ | CLIP ↑ |
|---|---|---|---|---|---|
| NSD | joint 8-subject model | 92.9 image / 94.1 brain (300-way) | 0.239 | 0.419 | 94.7% |
| NSD | MindEye2 protocol | 93.2 image / 94.1 brain (300-way) | 0.235 | 0.419 | 94.6% |
| TVSD | zero-shot split | 100.0 (100-way) | 0.268 | 0.465 | – |

NSD is evaluated on subjects 1, 2, 5 and 7 with the shared 1,000 test images.
The dataset guides list all eight reconstruction metrics and the per-teacher
TVSD results.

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
@misc{li2026bha,
  title         = {Beyond Hierarchical Alignment: Distilling Teacher Diversity for Brain Visual Decoding},
  author        = {Dongyang Li and Peng Jiang and Jiayu Zuo and Chen Wei and Mei Wang and Liyuan Wang and Xiaoxuan Jia and Quanying Liu},
  year          = {2026},
  eprint        = {2611.36444},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.36444}
}
```

## License

BHA is released under the [MIT License](LICENSE). A few files adapt code from
other projects and keep the upstream terms; they are listed in
[licenses/third_party_notices.md](licenses/third_party_notices.md).

## Acknowledgements

BHA builds on the THINGS-EEG2, THINGS-MEG, NSD and TVSD datasets and on
OpenCLIP, DFN, MAE, DINOv2, SDXL-Turbo, IP-Adapter and Diffusers. We thank
their authors for making them available.
