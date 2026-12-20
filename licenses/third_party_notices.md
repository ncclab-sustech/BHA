# Third-party notices

BHA is released under the MIT + NO CLAUDE License, MITNC-1.0 (`LICENSE` in the repository root). The
files below contain or adapt code from other projects. Those portions keep the
terms of their upstream project; source headers and attributions are retained.

| Component | Upstream and terms |
|---|---|
| `bha/reconstruction/pipelines/sdxl.py` | Builds on the Hugging Face Diffusers SDXL pipeline, Apache-2.0 (`licenses/Apache-2.0.txt`). |
| `bha/losses/contrastive.py` | Carries a Salesforce copyright header, BSD-3-Clause (`licenses/BSD-3-Clause.txt`). |
| `bha/models/encoders/dha_encoder.py` | Patch-embedding concept adapted from Mantis, Apache-2.0 (`licenses/Apache-2.0.txt`), as stated in the source. |
| `bha/data/eeg_montage.py` | THINGS-EEG2 electrode coordinates transcribed from the NEMAR dataset entry referenced in the file. |

The Schrödinger-bridge priors explored during development (`--prior_type bridge`
and `cascade_bridge`) were adapted from I2SB, which NVIDIA distributes under a
non-commercial source licence. They are not part of this release, and the
pipelines of the paper do not use them; selecting them stops with a message.

Datasets (THINGS-EEG2, THINGS-MEG, THINGS images, NSD and its COCO stimuli, TVSD),
pretrained models (OpenCLIP, DFN, MAE, DINOv2, SDXL, IP-Adapter, metric backbones)
and generated images are not distributed; each is obtained and used under its own terms.
