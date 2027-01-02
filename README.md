<h1 align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/wordmark-dark.svg">
  <img src="assets/wordmark-light.svg" alt="BHA" width="230">
</picture><br>
Beyond Hierarchical Alignment:<br>Distilling Teacher Diversity for Brain Visual Decoding
</h1>

<div align="center">

**Dongyang Li**<sup>1,2,3</sup> · **Peng Jiang**<sup>1</sup> · **Jiayu Zuo**<sup>2,3</sup> · **Chen Wei**<sup>2,3</sup> · **Mei Wang**<sup>1</sup><br>
**Liyuan Wang**<sup>1,†</sup> · **Xiaoxuan Jia**<sup>1,†</sup> · **Quanying Liu**<sup>2,3,†</sup>

<sup>1</sup>Tsinghua University · <sup>2</sup>Omni-Intelligence · <sup>3</sup>Southern University of Science and Technology<br>
<sup>†</sup>Corresponding authors

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-0b5fff?style=for-the-badge)](https://openreview.net/forum?id=YXMCrebFiU)
[![arXiv](https://img.shields.io/badge/arXiv-2611.36444-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.36444)
[![Project Page](https://img.shields.io/badge/Project_Page-1f6feb?style=for-the-badge&logo=googlechrome&logoColor=white)](https://ncclab-sustech.github.io/BHA-project-page/)
[![Technical Report](https://img.shields.io/badge/Technical_Report-8250df?style=for-the-badge&logo=readthedocs&logoColor=white)](https://ncclab-sustech.github.io/BHA-project-page/report.html)
[![Demo](https://img.shields.io/badge/Demo-ffb000?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/spaces/LidongYang/BHA)
[![Models](https://img.shields.io/badge/Models-ff7a00?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/LidongYang/BHA)

**One brain encoder, four vision teachers.<br>Images retrieved and reconstructed from EEG, MEG, fMRI and multi-unit activity (MUA).**

[News](#-news) · [Highlights](#-highlights) · [Method](#-method) · [Release](#-release) · [Quick start](#-quick-start) · [Experiments](#-experiments) · [Evaluation](#-evaluation) · [Docs](#-documentation) · [Citation](#-citation)

</div>

<div align="center">
  <a href="https://ncclab-sustech.github.io/BHA-project-page/"><img src="assets/promo.webp" alt="Excerpt from the BHA film (silent): an image a participant saw next to the image decoded from their EEG" width="100%"></a>
</div>

<p align="center">
  <a href="https://ncclab-sustech.github.io/BHA-project-page/"><b>▶ Watch the full film on the project page</b></a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/spaces/LidongYang/BHA"><b>🤗 Try the interactive demo</b></a>
</p>

## 📰 News

- **2027-01-02** · 🧠 Check out our follow-up work **[NeuroPlato](https://github.com/NeuroPlato/NeuroPlato)** (*A foundation model of visual brain activity across modalities and species*). One neural backbone, pretrained on 16 datasets with seven recording modalities in humans, macaques and mice, for visual decoding, neural encoding and signal conversion. [Paper](https://arxiv.org/abs/2612.24909) · [Project page](https://neuroplato.github.io) · [Weights](https://huggingface.co/NeuroPlato) · [Code](https://github.com/NeuroPlato/NeuroPlato)
- **2026-12-17** · 🚀 The code and the [pretrained checkpoints](https://huggingface.co/LidongYang/BHA) are released.
- **2026-12-17** · 🎉 BHA is accepted to **ICLR 2027**.
- **2026-11-30** · 🤗 The [interactive demo](https://huggingface.co/spaces/LidongYang/BHA) is live: pick a held-out test image and see what BHA retrieves and reconstructs from EEG, MEG, fMRI and MUA.
- **2026-11-26** · 📄 The paper is on [arXiv](https://arxiv.org/abs/2611.36444), with a [project page](https://ncclab-sustech.github.io/BHA-project-page/) and a [technical report](https://ncclab-sustech.github.io/BHA-project-page/report.html).

## ✨ Highlights

- 🎓 **Multi-teacher distillation, several views of one image.** OpenCLIP, DFN, MAE and DINOv2 each describe a picture differently. BHA distils all four into the brain encoder and keeps them apart instead of fusing them into one target: each teacher gets its own prediction space, and a learned gate composes their matching scores.
- 🔍 **Interpretable brain–AI alignment.** Every teacher-specific expert keeps its own output, so the model can be read expert by expert: which visual representation a recording carries, when it arrives and which part of cortex it is read from. See the [insights](https://ncclab-sustech.github.io/BHA-project-page/#insights) on the project page.
- 🖼️ **Retrieval and reconstruction from one backbone.** Two adapters predict the native conditions of a frozen SDXL-Turbo. The generator is never fine-tuned.

<div align="center">
  <img src="assets/teaser.jpg" alt="Twenty THINGS-EEG2 test images (rows labelled Seen) and the images BHA reconstructs from the EEG recorded while a participant looked at them (rows labelled Decoded from EEG)" width="100%">
</div>

<p align="center">
  <sub>Selected THINGS-EEG2 test images and the first of three samples BHA generates from the EEG response to each.</sub>
</p>

## 🔬 Method

<div align="center">
  <img src="assets/framework.png" alt="BHA framework. (a) BrainViT encoder. (b) Stage 1 pretrains BrainViT against a fusion of four frozen teachers; Stage 2 freezes it and trains routed teacher-specific experts and a shared expert whose scores are composed by a gate. (c) Reconstruction: adapters on the frozen BrainViT predict the IP-Adapter condition and the VAE latent of a frozen SDXL generator." width="100%">
</div>

<p align="center">
  <sub>(a) The BrainViT encoder. (b) Pretraining and multi-teacher distillation. (c) Reconstruction with a frozen image generator. Details are in the <a href="https://arxiv.org/abs/2611.36444">paper</a> and the <a href="https://ncclab-sustech.github.io/BHA-project-page/report.html">technical report</a>.</sub>
</p>

## 🚀 Release

| Component | Status |
|:--|:--:|
| **Code** · preprocessing, feature extraction, training and evaluation for all four datasets | ![Released](https://img.shields.io/badge/Released-2ea44f?style=for-the-badge) |
| **[Interactive demo](https://huggingface.co/spaces/LidongYang/BHA)** · rankings, recordings and reconstructions for held-out test images | [![Live](https://img.shields.io/badge/Live-2ea44f?style=for-the-badge)](https://huggingface.co/spaces/LidongYang/BHA) |
| **[Paper](https://arxiv.org/abs/2611.36444)**, **[project page](https://ncclab-sustech.github.io/BHA-project-page/)** and **[technical report](https://ncclab-sustech.github.io/BHA-project-page/report.html)** | ![Online](https://img.shields.io/badge/Online-2ea44f?style=for-the-badge) |
| **[Pretrained checkpoints](https://huggingface.co/LidongYang/BHA)** on 🤗 Hugging Face · seed-42 models for THINGS-EEG2, NSD and TVSD | [![Released](https://img.shields.io/badge/Released-2ea44f?style=for-the-badge)](https://huggingface.co/LidongYang/BHA) |

> [!NOTE]
> [docs/checkpoints.md](docs/checkpoints.md) gives the layout of the checkpoints and one command that evaluates each downloaded model.

## ⚡ Quick start

Python 3.10 or newer and a CUDA build of PyTorch are required.

```bash
git clone https://github.com/ncclab-sustech/BHA.git
cd BHA
python -m pip install -e .
bha --help
```

The example below runs THINGS-EEG2 end to end.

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

> [!TIP]
> Add `--dry-run` to print every command a launcher would run, `--smoke` for a short end-to-end check, and `--subjects sub-01` to run one subject. `--readout spatial` selects the "Spatial conv" BrainViT readout of the paper's readout search instead of the default ([details](docs/reproduction.md#4-retrieval)). `bha paths` prints where data, weights and outputs are read from; the four `BHA_*_ROOT` variables in the [reproduction guide](docs/reproduction.md#1-installation) change them.

## 🧪 Experiments

Every dataset supports retrieval and reconstruction through the same two launchers. A separate model is trained for each dataset.

| Dataset | Recording | Protocols | Guide |
|:--|:--|:--|:--|
| [THINGS&#8209;EEG2](https://osf.io/3jk45/) | EEG, 10&nbsp;participants | within-subject, leave-one-subject-out | [Reproduction](docs/reproduction.md) |
| [THINGS&#8209;MEG](https://openneuro.org/datasets/ds004212) | MEG, 4&nbsp;participants | within-subject, leave-one-subject-out | [Reproduction](docs/reproduction.md) |
| [NSD](https://naturalscenesdataset.org/) | 7T&nbsp;fMRI, 8&nbsp;subjects | joint 8-subject model, MindEye2 protocol | [NSD&nbsp;guide](docs/datasets/nsd.md) |
| [TVSD](https://gin.g-node.org/paolo_papale/TVSD) | Macaque&nbsp;MUA, 2&nbsp;animals | zero-shot split, official split | [TVSD&nbsp;guide](docs/datasets/tvsd.md) |

No recordings, stimuli or weights of the frozen vision models are distributed here. Each guide says what to download and where to place it.

NSD and TVSD add one preparation step (`bha prepare-nsd`, `bha prepare-tvsd`), then use the same launchers:

```bash
bha run-retrieval --dataset nsd --seeds 42 43 44 --gpus 0 1 2
bha run-reconstruction --dataset nsd --seeds 42 43 44 --gpus 0 1 2
bha nsd-mindeye2 run --target sub-01 --seed 42 --gpu 0 --reconstruction

bha run-retrieval --dataset tvsd --seeds 42 43 44 --gpus 0 1
bha run-reconstruction --dataset tvsd --seeds 42 43 44 --gpus 0 1
```

Each stage is also a command of its own: `bha pretrain`, `bha train-retrieval`, `bha evaluate-retrieval`, `bha train-semantic`, `bha train-spatial`, `bha reconstruct` and `bha evaluate-reconstruction`.

Results for every setting are in the [paper](https://arxiv.org/abs/2611.36444) and the [technical report](https://ncclab-sustech.github.io/BHA-project-page/report.html); the [demo](https://huggingface.co/spaces/LidongYang/BHA) shows them image by image.

## 📏 Evaluation

**Test data is used only for the final report. Everything else is decided on validation data.**

| # | Step | Setting |
|:--:|:--|:--|
| 1 | Split off the test set | **THINGS&#8209;EEG2, THINGS&#8209;MEG, TVSD:** no test concept in training<br>**NSD:** the shared 1,000 images, unseen in training by any subject |
| 2 | Hold out validation data | 10% of the training images, the same split for every seed |
| 3 | Select checkpoints on validation | Stage&nbsp;1: lowest loss · Stage&nbsp;2: highest Raw Top&#8209;1 |
| 4 | Test once | each query averages all repetitions of its test image |
| 5 | Average three seeds | seeds 42, 43, 44; subjects averaged within each seed |

Raw scores each query on its own and is the primary score. CSLS (k&nbsp;=&nbsp;2, chosen on validation) uses the other test queries as references, so it is transductive and reported separately. Details: [protocol notes](docs/reproduction.md#9-protocol-notes).

Open-source baselines rerun with their official code on our split under the same protocol and the same CSLS code (THINGS&#8209;EEG2, within-subject Top&#8209;1, appendix of the [paper](https://arxiv.org/abs/2611.36444)). Inductive CSLS takes its references from validation images only:

<p align="center">
  <img src="assets/table_eval.webp" alt="THINGS-EEG2 within-subject Top-1 (%) with every method rerun on the BHA split, checkpoints selected on validation, means over ten subjects and three seeds. Raw / CSLS / inductive CSLS: NICE 27.5 / 38.6 / 32.9; ATM-S 28.7 / 40.7 / 36.1; UBP 46.4 / 57.1 / 49.8; MBP 75.7 / 86.3 / 78.5; DMSA 78.9 / 91.2 / 82.0; BHA 86.5 / 93.9 / 88.6" width="80%">
</p>

> [!NOTE]
> Numbers published by other methods do not all follow this protocol, so they can differ from this table.

## 📚 Documentation

| Guide | What it covers |
|:--|:--|
| [Reproduction](docs/reproduction.md) | Data layout, feature extraction, every command behind the THINGS-EEG2 and THINGS-MEG results, hardware and [protocol notes](docs/reproduction.md#9-protocol-notes) |
| [NSD](docs/datasets/nsd.md) | Raw inputs, preprocessing, the joint 8-subject model and the MindEye2 protocol |
| [TVSD](docs/datasets/tvsd.md) | Raw inputs, the zero-shot and official splits, memory use |
| [Checkpoints](docs/checkpoints.md) | Layout of the checkpoint repository and the commands that evaluate a downloaded copy |
| [Architecture](docs/architecture.md) | Package layout, pipeline stages and how to add a dataset |

<details>
<summary><b>Repository layout</b></summary>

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

</details>

## 📝 Citation

If BHA is useful for your research, please cite the BHA paper and consider giving the repository a ⭐. If your work also uses or builds on one of our other papers, please cite that one as well:

| If you use or build on | Please cite |
|:--|:--|
| Several vision models as teachers of one brain encoder, or the code, checkpoints or results of this repository | **BHA** · ICLR 2027 · [paper](https://arxiv.org/abs/2611.36444) |
| The EEG encoder ATM-S, or its two-stage EEG-to-image pipeline | **ATM** · NeurIPS 2024 · [paper](https://arxiv.org/abs/2403.07721) · [code](https://github.com/dongyangli-del/EEG_Image_decode) |
| Multimodal alignment: one embedding space for EEG, MEG and fMRI | **BrainFLORA** · ACM MM 2025 · [paper](https://arxiv.org/abs/2507.09747) · [code](https://github.com/ncclab-sustech/BrainFLORA) |
| Closed-loop stimulation: images optimized with EEG feedback | **MindPilot** · ICLR 2026 · [paper](https://arxiv.org/abs/2602.10552) · [code](https://github.com/ncclab-sustech/MindPilot) |
| A pretrained foundation model across recording modalities and species, for decoding, neural encoding or signal conversion | **NeuroPlato** · arXiv 2026 · [paper](https://arxiv.org/abs/2612.24909) · [code](https://github.com/NeuroPlato/NeuroPlato) |

**BHA**

```bibtex
@inproceedings{li2027bha,
  title     = {Beyond Hierarchical Alignment: Distilling Teacher Diversity
               for Brain Visual Decoding},
  author    = {Dongyang Li and Peng Jiang and Jiayu Zuo and Chen Wei and
               Mei Wang and Liyuan Wang and Xiaoxuan Jia and Quanying Liu},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2611.36444}
}
```

BHA builds on our earlier work:

```bibtex
@inproceedings{li2026mindpilot,
  title     = {MindPilot: Closed-loop Visual Stimulation Optimization for
               Brain Modulation with {EEG}-guided Diffusion},
  author    = {Dongyang Li and Kunpeng Xie and Mingyang Wu and Yiwei Kong and
               Jiahua Tang and Haoyang Qin and Chen Wei and Quanying Liu},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
  url       = {https://arxiv.org/abs/2602.10552}
}

@inproceedings{li2025brainflora,
  title     = {BrainFLORA: Uncovering Brain Concept Representation via
               Multimodal Neural Embeddings},
  author    = {Dongyang Li and Haoyang Qin and Mingyang Wu and Chen Wei and
               Quanying Liu},
  booktitle = {Proceedings of the 33rd ACM International Conference on Multimedia},
  pages     = {5577--5586},
  year      = {2025},
  doi       = {10.1145/3746027.3754996}
}

@inproceedings{li2024visual,
  title     = {Visual Decoding and Reconstruction via {EEG} Embeddings
               with Guided Diffusion},
  author    = {Dongyang Li and Chen Wei and Shiying Li and Jiachen Zou and
               Quanying Liu},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {37},
  pages     = {102822--102864},
  year      = {2024}
}
```

Our follow-up work NeuroPlato:

```bibtex
@article{neuroplato,
  title     = {A foundation model of visual brain activity across modalities
               and species},
  author    = {Dongyang Li and Fan Ye and Zimo Zhangren and Ying Zhou and
               Liyuan Wang and Xiaoxuan Jia},
  journal   = {arXiv preprint arXiv:2612.24909},
  year      = {2026},
  url       = {https://arxiv.org/abs/2612.24909}
}
```

## 🙏 Acknowledgements

BHA stands on open data and open models. We thank the teams behind them.

- **Datasets** · [THINGS-EEG2](https://osf.io/3jk45/), [THINGS-MEG](https://openneuro.org/datasets/ds004212), [NSD](https://naturalscenesdataset.org/) and [TVSD](https://gin.g-node.org/paolo_papale/TVSD), with images from the [THINGS](https://things-initiative.org/) database and [COCO](https://cocodataset.org/)
- **Vision teachers** · [OpenCLIP](https://github.com/mlfoundations/open_clip), [DFN](https://arxiv.org/abs/2309.17425), [MAE](https://github.com/facebookresearch/mae) and [DINOv2](https://github.com/facebookresearch/dinov2)
- **Image generation** · [SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo), [IP-Adapter](https://github.com/tencent-ailab/IP-Adapter) and [Diffusers](https://github.com/huggingface/diffusers)
- **Evaluation protocol on NSD** · [MindEye2](https://github.com/MedARC-AI/MindEyeV2)

## ⚖️ License

The code of BHA is released under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE).
A few files adapt code from other projects and keep the upstream terms; they are
listed in [licenses/third_party_notices.md](licenses/third_party_notices.md).
The released weights on Hugging Face ([LidongYang/BHA](https://huggingface.co/LidongYang/BHA))
stay under the MIT License stated on their model card.

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-475569?style=flat-square&logo=python&logoColor=white&labelColor=64748b" height="22">&nbsp;
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-CUDA-475569?style=flat-square&logo=pytorch&logoColor=white&labelColor=64748b" height="22">&nbsp;
  <img alt="License MITNC-1.0" src="https://img.shields.io/badge/License-MITNC--1.0-475569?style=flat-square&labelColor=64748b" height="22">
</p>
