# Third-party notices

BHA is released under the MIT License (`LICENSE` in the repository root). The
files below contain or adapt code from other projects. Those portions keep the
terms of their upstream project; source headers and attributions are retained.

| Component | Upstream and terms |
|---|---|
| `bha/reconstruction/pipelines/sdxl.py` | Builds on the Hugging Face Diffusers SDXL pipeline, Apache-2.0 (`licenses/Apache-2.0.txt`). |
| `bha/losses/contrastive.py` | Carries a Salesforce copyright header, BSD-3-Clause (`licenses/BSD-3-Clause.txt`). |
| `bha/models/priors/bridge_pipe.py` and `cascade_bridge_pipe.py`, which follows the same formulation | Adapted from I2SB (NVIDIA, 2023), as stated in the file header; the upstream terms apply to the adapted portions. |
| `bha/models/encoders/dha_encoder.py` | Patch-embedding concept adapted from Mantis, Apache-2.0 (`licenses/Apache-2.0.txt`), as stated in the source. |
| `bha/data/eeg_montage.py` | THINGS-EEG2 electrode coordinates transcribed from the NEMAR dataset entry referenced in the file. |

Datasets (THINGS-EEG2, THINGS-MEG, THINGS images, NSD and its COCO stimuli, TVSD),
pretrained models (OpenCLIP, DFN, MAE, DINOv2, SDXL, IP-Adapter, metric backbones)
and generated images are not distributed; each is obtained and used under its own terms.
