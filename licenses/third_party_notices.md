# License scope and upstream notices

The root MIT license applies to original BHA contributions and to the packaging of
this repository. It does not replace third-party terms or claim ownership of upstream code.

The source workspace this release was prepared from carried an Apache-2.0 `LICENSE`
while its README said MIT. The complete original license is preserved in
`licenses/apache_2_0_original.txt`; inherited portions remain subject to it and are
not relicensed here. Source headers and existing attributions are retained.

| Component | Attribution / retained terms |
|---|---|
| Inherited workspace code, including `bha/models/encoders/atms.py`, `bha/models/layers/` and `bha/models/priors/` | Original project Apache-2.0 license retained (`licenses/apache_2_0_original.txt`); the MIT file does not remove inherited terms. |
| `bha/reconstruction/pipelines/sdxl.py` | Builds on the Hugging Face Diffusers SDXL pipeline; upstream Apache-2.0 terms apply to inherited portions. |
| `bha/losses/contrastive.py` | Carries a Salesforce copyright header with SPDX identifier BSD-3-Clause; the header is retained and those terms apply to that file. |
| `bha/models/priors/bridge_pipe.py` (and `cascade_bridge_pipe.py`, which follows the same formulation) | Adapted from I2SB (NVIDIA, 2023) as stated in the file header; upstream terms apply to adapted portions and should be checked before redistribution. |
| `bha/models/encoders/dha_encoder.py` | Patch-embedding concept adapted from Mantis (Apache-2.0), as stated in the source. |
| `bha/data/eeg_montage.py` | THINGS-EEG2 electrode coordinates transcribed from the NEMAR dataset entry referenced in the file. |

Datasets (THINGS-EEG2, THINGS-MEG, THINGS images, NSD and its COCO stimuli, TVSD), pretrained models (OpenCLIP, DFN,
MAE, DINOv2, SDXL, IP-Adapter, metric backbones) and generated images are not
distributed; each is obtained and used under its own terms.

License references: https://opensource.org/license/mit and
https://www.apache.org/licenses/LICENSE-2.0 .
