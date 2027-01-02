# Reproducing the main results

This guide covers 200-way brain-to-image retrieval and image reconstruction on
THINGS-EEG2 (10 subjects) and THINGS-MEG (4 subjects). Section 6 gives the commands
for NSD (7T fMRI) and TVSD (macaque multi-unit activity); their raw inputs,
preprocessing and protocol differences are in `docs/datasets/nsd.md` and
`docs/datasets/tvsd.md`.

## 1. Installation

```bash
python -m pip install -e .          # Python >= 3.10, PyTorch with CUDA
bha --help                          # lists every command; loads no model
bha paths                           # prints the four roots in use
```

All locations derive from four roots (`bha/paths.py`):

| Variable | Default | Contents |
|---|---|---|
| `BHA_PROJECT_ROOT` | repository | `configs/` |
| `BHA_DATA_ROOT` | `datasets/` | recordings, stimuli, cached targets |
| `BHA_PRETRAINED_ROOT` | `models/` | teacher, generator and metric weights |
| `BHA_OUTPUT_ROOT` | `outputs/` | runs (`outputs/runs/...`) |

The launchers set `HF_HUB_OFFLINE=1` and `WANDB_MODE=offline` unless these are
already defined, and export `VALIDATION_SPLIT_SEED` (default 42) so that the
train/validation image split is identical for every training seed.

## 2. Expected layout

```text
$BHA_DATA_ROOT/
  THINGS-EEG2/
    Preprocessed_data_250Hz/sub-01..sub-10/preprocessed_eeg_{training,test}.npy
    images_set/{training_images,test_images}/<concept>/<image>.jpg
    OpenCLIP/ViT-H-14_eval/ViT-H-14_features_{train,test}.pt, manifest.json   (extracted)
    features/sdxl_vae_z_res128/sdxl_vae_latents_{train,test}.pt               (extracted)
    features/sdxl_vae_z_res512/sdxl_vae_latents_{train,test}.pt               (extracted)
  vision_cls/{dinov2l,mae,dfn}/<name>_layer<L>_cls_{train,test}.pt            (extracted)
  THINGS_MEG/
    ds004212/                                   BIDS root (sensor positions)
    ds004212/derivatives/preprocessed_npy_zscore/sub-01..sub-04/preprocessed_meg_{training,test}.pkl
    ds004212/derivatives/preprocessed_npy_strict_loso_seen_stats/outer-sub-0X/   (bha prepare-meg-loso)
    images_set/{training_images,test_images}/images/<concept>/<image>.jpg
    features/OpenCLIP/ViT-H-14/ViT-H-14_features_{train,test}.pt              (extracted)
    features/vision_cls/{dinov2l,mae,dfn}/...                                 (extracted)
    features/sdxl_vae_z_res512/sdxl_vae_latents_{train,test}.pt               (extracted)

$BHA_PRETRAINED_ROOT/
  vision/openclip_vith14_laion2b/open_clip_model.safetensors    OpenCLIP ViT-H/14 (LAION-2B)
  vision/dinov2_vitl14/dinov2_vitl14_pretrain.pth               DINOv2 ViT-L/14
  vision/mae_vitl16/mae_pretrain_vit_large.pth                  MAE ViT-L/16
  vision/dfn_public/                                            DFN (Hugging Face folder)
  ip-adapter/sdxl_models/ip-adapter_sdxl_vit-h.safetensors      IP-Adapter for SDXL (ViT-H)
  sdxl-turbo/                                                   SDXL-Turbo (Diffusers folder)
  stable-diffusion-xl-base-1.0/                                 SDXL base (its VAE gives the 512-px THINGS-EEG2 targets)
  torch/                                                        TORCH_HOME for the metric backbones
```

Preprocessed THINGS-EEG2 (250 Hz, 63 channels, 4 repetitions x 16,540 training
images, 80 repetitions x 200 test images) and THINGS-MEG (271 channels, 201
samples) follow the public preprocessing of those datasets; this repository
does not redistribute them. The folders of a dataset are declared in
`bha/pipelines/datasets.py`.

## 3. Feature extraction

```bash
bha extract-features --dataset things-eeg2      # OpenCLIP, manifest, three teachers, VAE latents
bha extract-features --dataset things-meg
bha prepare-meg-loso --raw-root <preprocessed_npy> --zscore-root <preprocessed_npy_zscore> \
    --output-root $BHA_DATA_ROOT/THINGS_MEG/ds004212/derivatives/preprocessed_npy_strict_loso_seen_stats
```

`extract-features` runs, per dataset (`--steps` selects a subset, `--dry-run`
prints the commands):

| Step | Module | Target |
|---|---|---|
| `openclip` | `bha.data.features.extract_openclip_deterministic` | OpenCLIP ViT-H/14 image embedding with the deterministic evaluation transform |
| `manifest` | (`bha.pipelines.features.write_manifest`) | sha256 of the two OpenCLIP cache files; training and evaluation refuse a cache that differs |
| `teachers` | `bha.data.features.extract_vision_features --model_type {dinov2l,mae,dfn} --layer {12,18,6}` | CLS features of DINOv2-L block 12, MAE-L block 18, DFN block 6 |
| `vae` | `bha.data.features.extract_sdxl_vae_z --resolution {128,512}` | SDXL-VAE posterior means. THINGS-EEG2: 128 px with the SDXL-Turbo VAE and 512 px with the SDXL-base VAE; THINGS-MEG: 512 px with the SDXL-Turbo VAE |

## 4. Retrieval

One cell is (seed, protocol, subject). `bha run-retrieval` runs the cells on the
listed GPUs, one cell per GPU at a time; completed steps are skipped on restart.
`--dry-run` prints every command; `--smoke` runs one or two epochs on a few batches.

```bash
# THINGS-EEG2, within-subject: Stage 1 -> Stage 2 -> audits -> gated evaluation
bha run-retrieval --dataset things-eeg2 --protocol within --seeds 42 43 44 --gpus 0 1 2 3
# THINGS-EEG2, leave-one-subject-out: Stage 1 on nine subjects -> Stage-1 evaluation
bha run-retrieval --dataset things-eeg2 --protocol loso   --seeds 42 43 44 --gpus 0 1 2 3
# THINGS-MEG
bha run-retrieval --dataset things-meg  --protocol within loso --seeds 42 43 44 --gpus 0 1
# one cell
bha run-retrieval --dataset things-eeg2 --protocol within --subjects sub-01 --seeds 42 --gpus 0

bha summarize retrieval --root $BHA_OUTPUT_ROOT/runs/retrieval/things-eeg2 --protocol within
bha summarize retrieval --root $BHA_OUTPUT_ROOT/runs/retrieval/things-eeg2 --protocol loso
```

Per cell (`<output-root>/seed<S>/<protocol>/<subject>/`) the launcher calls:

| Step | Command | Output |
|---|---|---|
| data audit | `python -m bha.evaluation.audits.protocol data ...` | `data_audit.json` |
| Stage 1 | `python -m bha.training.pretrain --modality <m> --subject <sub> --seed <S> --model_arch brainvit --brainvit_readout sensor_atms_canonical --fusion_type mae,dinov2l,dfn --fusion_arch sum --total_epochs 100 --encoder_only_ratio 1.0 --patience 10 --batch_size 1024 --lr_encoder 3e-4 --loss_type symmetric_clip --avg_repetitions_k 4 ...` (LOSO adds `--train_subjects <others> --disable_subject_token --eval_disable_subject_token`; MEG uses `--loss_type grouped_clip --batch_size 256` with grouped signal averaging) | `stage1/models/**/best.pth`, `patch_proj.pth` |
| Stage 2 (within) | `python -m bha.training.retrieval.trainer --modality <m> --subject <sub> --seed <S> --init-checkpoint <best.pth> --init-shared-visual-projector <patch_proj.pth> --freeze-brain --freeze-shared-visual-projector --grouped-soft-experts --grouped-h-input --grouped-shared-expert --grouped-num-experts 4 --grouped-expert-rank 64 --epochs 160 --patience 20 --lr 3e-4 --checkpoint-metric raw_top1 ...` | `stage2/best_raw_top1.pt`, `config.json`, audit files |
| audit | `python -m bha.evaluation.audits.joint_heads <stage2>` | `stage2/freeze_audit.json` |
| evaluation | `python -m bha.evaluation.retrieval.default --stage-dir <dir> --output <cell>/evaluation` | `evaluation/default_metrics.json`, `default_scores.npz` |

`bha run-retrieval --dry-run ...` prints the complete argument lists; they are the
argument lists of the original runs with locations taken from the roots.
Within-subject evaluation replays the Stage-2 checkpoint and scores the gated
composition. Leave-one-subject-out evaluation reads only the Stage-1 BrainViT and
fused-target weights (the launcher writes their description to
`stage1_evaluation_config/config.json`); Stage 2 is not trained for `loso` unless
`--stages stage1 stage2 evaluate` is given. `default_metrics.json` holds raw and
CSLS Top-1/Top-5 for k = 2, 4, 10, 20 in both retrieval directions; the reported
numbers are `raw` and `csls2`, `eeg_to_image_top1/top5` (the key name is the same
for MEG). `bha summarize retrieval` averages subjects within a seed and then the
seed means.

**Encoder readout.** `--readout` selects one of two rows of the paper's BrainViT
readout search (Appendix, "BrainViT readout search on THINGS-EEG2"):
`temporal-spatial` (default) is "Temporal + spatial conv", the Module 4 + Module 5
readout used for every other result in the paper and for the released checkpoints;
`spatial` is "Spatial conv", Module 5 alone. Without `--output-root`, a `spatial`
run writes to `runs/retrieval/<dataset>-spatial`.

## 5. Reconstruction

The adapters are trained on the frozen BrainViT trunk. The trainers load it from a
three-stage grouped-soft retrieval checkpoint of the same subject and seed, which
shares Stage 1 with the retrieval run above:

```bash
bha run-retrieval --dataset things-eeg2 --protocol within --recipe three-stage --seeds 42 --gpus 0 1 2 3
bha run-reconstruction --dataset things-eeg2 --seeds 42 --gpus 0 1 2 3
bha run-reconstruction --dataset things-eeg2 --seeds 42 --stages guidance --gpus 0 1 2 3   # optional
bha summarize reconstruction --root $BHA_OUTPUT_ROOT/runs/reconstruction/things-eeg2

bha run-retrieval --dataset things-meg --protocol within --recipe three-stage --seeds 42 --gpus 0 1
bha run-reconstruction --dataset things-meg --seeds 42 --gpus 0 1
bha summarize reconstruction --root $BHA_OUTPUT_ROOT/runs/reconstruction/things-meg \
    --metrics-file reconstruction/evaluation/reconstruction_metrics.json
```

THINGS-EEG2 steps per subject (`<output-root>/seed<S>/<subject>/`):

| Step | Command |
|---|---|
| `semantic` | `python -m bha.training.reconstruction.semantic --base-checkpoint <three_stage/grouped/best_raw_top1.pt> --openclip-readout-arch frozen_calibrator --openclip-lora-placement last_transformer --vae-readout-arch posterior_grid --high-epochs 200 --low-epochs 300 --seed 42 ...` |
| `spatial` | `python -m bha.training.reconstruction.spatial --base-checkpoint semantic/best.pt --phase a --epochs 120 ...`, then `--phase b --epochs 80 --init-pyramid-checkpoint phase_a/best.pt` |
| `generate` | `python -m bha.reconstruction.sdxl --config reconstruction_config.json --brain-checkpoint semantic/best.pt --pyramid-checkpoint phase_b/best.pt` (SDXL-Turbo, IP-Adapter scale 1.5, VAE strength 0.25, which is α = 0.75 in the paper: noise is added to the predicted latent and the last 3 of 5 denoising steps run; 3 images per test image) |
| `evaluate` | `python -m bha.evaluation.reconstruction.evaluate_directory --generated-dir reconstruction/pyramid/generated_imgs --test-images <test_images>` (PixCorr, SSIM, AlexNet(2), AlexNet(5), Inception, CLIP, EffNet-B, SwAV) |
| `guidance` | `python -m bha.reconstruction.training_free_reconstruction_guidance extract|generate --arm vae --step-fraction 0.02 --batch-size 1`, then the evaluator on `guidance/<subject>/vae/generated_imgs` |

THINGS-MEG uses `bha.training.reconstruction.meg` (all adapters in one run,
settings in `configs/reconstruction/meg_default.json`),
`bha.reconstruction.generate_meg_brainvit_reconstruction` and the same evaluator.
The adapter seed and the generation seed are 42 for every retrieval seed.

## 6. NSD and TVSD

Both datasets use the THINGS-MEG recipe, the `three-stage` retrieval recipe and the MEG
reconstruction adapters; `--variant` selects a data variant.

```text
$BHA_DATA_ROOT/
  NSD/bha/
    prepared/{session,train-stats}/{betas,data}/     (bha prepare-nsd betas | renormalize | split)
    images/{all,shared1000}/<image folder>/<image>.png   (bha prepare-nsd images)
    features_raw/                                    (bha extract-features --dataset nsd; all 73,000 images)
    features/{OpenCLIP/ViT-H-14,vision_cls,sdxl_vae_z_res512}/   (bha prepare-nsd tables)
  TVSD/bha/{official,zeroshot}/
    data/sub-0{1,2}/preprocessed_meg_{training,test}.pkl   (bha prepare-tvsd official | zeroshot)
    images_set/{training_images,test_images}/
    features/{OpenCLIP/ViT-H-14,vision_cls,sdxl_vae_z_res512}/   (extracted for official; subset for zeroshot)
```

```bash
# NSD, joint 8-subject model, evaluated on subjects 1, 2, 5, 7
bha run-retrieval --dataset nsd --seeds 42 43 44 --gpus 0 1 2
bha summarize nsd-retrieval --root $BHA_OUTPUT_ROOT/runs/retrieval/nsd
bha run-reconstruction --dataset nsd --seeds 42 43 44 --gpus 0 1 2
bha summarize reconstruction --root $BHA_OUTPUT_ROOT/runs/reconstruction/nsd \
    --metrics-file reconstruction/evaluation/reconstruction_metrics.json
# NSD, MindEye2 protocol (pretrain on seven subjects, fine-tune on the target)
bha nsd-mindeye2 run --target sub-01 --seed 42 --gpu 0 --reconstruction
bha summarize nsd-retrieval --root $BHA_OUTPUT_ROOT/runs/retrieval/nsd-mindeye2 --cells 'ft_*'
# TVSD, zero-shot split (default variant), one model per animal
bha run-retrieval --dataset tvsd --seeds 42 43 44 --gpus 0 1
bha summarize tvsd-retrieval --root $BHA_OUTPUT_ROOT/runs/retrieval/tvsd
bha run-reconstruction --dataset tvsd --seeds 42 43 44 --gpus 0 1
bha summarize reconstruction --root $BHA_OUTPUT_ROOT/runs/reconstruction/tvsd \
    --metrics-file reconstruction/evaluation/reconstruction_metrics.json
```

| Result | Where it is read |
|---|---|
| NSD 300-way image / brain retrieval, 1000-way | `three_stage/evaluation/nsd_retrieval_metrics.json`, readout `grouped_gated` (`stage1_fused`: Stage 1 alone; `grouped_shared`: shared readout only), raw scores |
| TVSD 100-way Top-1 / Top-5, single teacher branches | `three_stage/grouped/metrics_best_raw_top1.json`: `fused` and `experts.<teacher>`, raw scores |
| reconstruction metrics | `<subject>/reconstruction/evaluation/reconstruction_metrics.json` |

## 7. Hardware and runtime

Every stage runs on one GPU; a cell needs one GPU and its recordings in host
memory (THINGS-EEG2 reads one 8 GB training file per training subject, so a
leave-one-subject-out cell holds nine of them). Durations below were read from the job records of the
full ten-subject seed-42 THINGS-EEG2 run on 96 GB GPUs, with several cells sharing
the machine; they are indications, not benchmarks.

| Stage | Duration per cell |
|---|---|
| Stage 1, within-subject (THINGS-EEG2) | about 25 min |
| Stage 1, leave-one-subject-out (THINGS-EEG2, nine subjects) | about 55 min |
| Stage 2, within-subject (THINGS-EEG2) | 5 to 10 min |
| Evaluation of one cell | 20 to 35 s |
| Eight reconstruction metrics for one subject (600 images) | about 2 min |

Full training of the reconstruction adapters, full generation, the THINGS-MEG
stages and feature extraction were not timed.

## 8. What was checked on real data

The following was run with this tree on one GPU against existing data,
cached targets and checkpoints (seed 42):

- **Evaluation fidelity, THINGS-EEG2.** `bha evaluate-retrieval` on the existing
  Stage-2 checkpoints of all ten subjects reproduces the recorded within-subject
  means exactly (raw Top-1/Top-5 86.10/98.45, CSLS-2 93.55/99.35), and on the
  existing Stage-1 leave-one-subject-out checkpoints of all ten folds likewise
  (raw 21.85/50.55, CSLS-2 31.00/63.65).
- **Metric fidelity.** `bha evaluate-reconstruction` on existing generated images
  of one subject reproduces the recorded PixCorr and SSIM exactly and the six
  network-based metrics to within 1.2e-4.
- **Smoke runs** (`--smoke`: one or two epochs, one to three batches, sub-01):
  the THINGS-EEG2 and THINGS-MEG two-stage within-subject pipelines end to end
  (data audit, Stage 1, Stage 2, audits, evaluation), both three-stage recipes
  with their audits, THINGS-EEG2 reconstruction (semantic adapter, spatial
  phases A and B, one SDXL-Turbo image), training-free guidance (extraction and
  one guided image) and THINGS-MEG reconstruction (adapter training, one image).
- **Feature extractors** on THINGS-EEG2 images against the existing caches: DFN
  block 6 on all 16,740 images agrees to 1.2e-4; the OpenCLIP embedding and the
  128-px SDXL-VAE latent of the 200 test images agree in direction (mean cosine
  0.99996 and 0.99999) but not element-wise. Targets extracted on other hardware
  or library versions are therefore close to, not identical with, the ones behind
  the reported numbers.
- The unit tests and `--help` of every command.
- **NSD and TVSD, evaluation fidelity** (existing three-stage checkpoints, seed 42).
  NSD joint model: `bha evaluate-retrieval-nsd` reproduces the recorded table of all
  four evaluated subjects exactly (25 rows; means: Stage 1 alone 92.46 / 93.44 300-way
  and 84.75 / 86.05 1000-way image / brain retrieval, full method 93.02 / 94.09 and
  85.60 / 87.20); the grouped checkpoint loads with `strict=True` and its replayed
  1000 x 1000 score matrices of subject 1 equal the recorded ones. The same holds for a
  MindEye2-protocol fine-tuning run (target subject 1: 95.64 / 96.73 and 89.70 / 92.10).
  TVSD zero-shot, monkey N: the grouped checkpoint loads with `strict=True` and its
  replay gives the recorded 100-way Top-1 / Top-5 (full method 100.0 / 100.0, DFN branch
  100.0 / 100.0, OpenCLIP branch 74.0 / 94.0 for this animal and seed).
  `bha evaluate-reconstruction` on the existing generated images reproduces all eight
  recorded metrics exactly for TVSD (100 x 3 images) and NSD (1,000 x 3 images, subject 1).
- **NSD and TVSD, smoke runs** (`--smoke`, seed 42, one GPU): `bha run-retrieval
  --dataset nsd` end to end (input audit, Stage 1 on every 40th image, anchor and
  grouped steps, freeze and configuration audits, 300-way / 1000-way evaluation;
  17 min, dominated by reading the arrays from a network file system) and
  `bha run-retrieval --dataset tvsd --subjects sub-01` (960 channels, chunked temporal
  stage; Stage 1 with 24 batches in 3 min at 56 GB GPU memory, then both readout steps,
  audits and the Stage-1 evaluation); `bha run-reconstruction` for both datasets
  (adapter training with one batch per stage, one generated image per evaluated
  subject).
- **Released checkpoints** ([checkpoints.md](checkpoints.md)). A folder with the layout
  and files of the checkpoint repository, evaluated with a data root at a path that
  occurs in no checkpoint: THINGS-EEG2 within-subject and leave-one-subject-out (all
  ten subjects, through the launcher; subject 1 also with `bha evaluate-retrieval`)
  give the numbers above; NSD (joint model, and target subject 1 of the MindEye2
  protocol) and TVSD (both animals) give the recorded tables, NSD also when the score
  matrices are recomputed from the checkpoint. Reconstruction from the released
  adapters: TVSD monkey N, full generation, reproduces the eight recorded metrics
  exactly; THINGS-EEG2 subject 1, full generation, agrees with the recorded metrics to
  within 0.003 (the predicted conditions are bit-identical to those from the original
  checkpoint files with this code); NSD joint model, `predict` reproduces the recorded
  adapter test metrics and one image per evaluated subject was generated.
- **NSD and TVSD, preprocessing.** `bha prepare-tvsd zeroshot` on the existing source
  container reproduces the prepared recordings of both animals, the subset target tables
  and the image tree of the reported runs exactly. `bha prepare-nsd split` on the
  existing betas reproduces the two feature-table index files and, for the three
  subjects compared (1, 4, 7), the split and the averaged validation / test queries of
  the reported runs exactly.

Not run for NSD / TVSD: training to convergence, the MindEye2 protocol launcher
(`bha nsd-mindeye2 run`) and the launcher options it uses (pretrained initialisation,
checkpoint merging, fixed epoch budgets, absorbed validation images; an existing
fine-tuned checkpoint was re-evaluated, see above), the `betas`, `renormalize`, `images`
and `tables` steps of `bha prepare-nsd`,
`bha prepare-tvsd official`, `bha extract-features` for these datasets (dry run only),
and full generation.

Not run: any training to convergence, leave-one-subject-out training, full
generation, the DINOv2/MAE and 512-px VAE extractions, and `bha extract-features`
as a whole (its `manifest` step and three of its modules were run as above).

## 9. Protocol notes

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
