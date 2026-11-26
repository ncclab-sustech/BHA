"""
BHA: Retrieval-only evaluation.

Given a trained EEG encoder:
  1. Extract EEG features from the test set
  2. Load GT image CLIP features (optionally patch-enhanced)
  3. Compute Top-k retrieval metrics in both directions (EEG→Image, Image→EEG)

No prior, no image generation, no reconstruction metrics — pure retrieval.
"""

import os
import argparse
import random
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import pandas as pd

from bha.data.things_eeg2 import EEGDataset
from bha.data.things_meg import MEGDataset
from bha.models.encoders.atms import extract_id_from_string
from bha.models.encoders.encoder_factory import build_encoder

VISUAL_CHANNEL_INDICES = list(range(46, 63))
NUM_VISUAL_CHANNELS = len(VISUAL_CHANNEL_INDICES)


def resolve_subject_id(sub, zero_based=False, disable_subject_token=False):
    if disable_subject_token:
        return None
    subject_id = extract_id_from_string(sub)
    return subject_id - 1 if zero_based else subject_id


# ─────────────────────────────────────────────────────────────────────────────
# Feature extraction (reuses evaluate.py logic)
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def extract_eeg_features(sub, eeg_model, dataloader, device,
                         channel_indices=None, eval_embed_avg=1,
                         eval_aug_noise_std=0.05, lora_pairs=None,
                         time_window=None, zero_based_subject_ids=False,
                         disable_subject_token=False,
                         eval_sensor_keep_fraction=1.0,
                         eval_sensor_subset_seed=42):
    """Extract EEG embeddings from the test set."""
    _uses_subject_montage = bool(
        getattr(eeg_model, "supports_subject_montage", False)
    )
    if _uses_subject_montage:
        eeg_model.set_subject_conditioning_enabled(
            not disable_subject_token
        )
    eeg_model.eval()
    features_list = []
    _compact_local_indices = None
    _compact_channel_ids = None
    for batch in dataloader:
        eeg_data, labels, text, text_features, img, img_features = batch[:6]
        eeg_data = eeg_data.to(device)
        if channel_indices is not None:
            eeg_data = eeg_data[:, channel_indices, :]
        if time_window is not None:
            eeg_data = eeg_data[..., time_window[0]:time_window[1]]
        if eval_sensor_keep_fraction < 1.0:
            if not _uses_subject_montage:
                raise ValueError(
                    "Compact sensor evaluation requires a montage-aware model"
                )
            if _compact_local_indices is None:
                available = eeg_data.shape[1]
                keep = max(1, int(round(
                    available * float(eval_sensor_keep_fraction)
                )))
                generator = torch.Generator(device="cpu")
                generator.manual_seed(int(eval_sensor_subset_seed))
                _compact_local_indices = torch.randperm(
                    available, generator=generator
                )[:keep].sort().values
                canonical = (
                    torch.as_tensor(channel_indices, dtype=torch.long)
                    if channel_indices is not None
                    else torch.arange(available, dtype=torch.long)
                )
                _compact_channel_ids = canonical.index_select(
                    0, _compact_local_indices
                ).to(device)
                print(
                    "  Compact sensor subset: "
                    f"{keep}/{available} "
                    f"(fraction={eval_sensor_keep_fraction:.3f}, "
                    f"seed={eval_sensor_subset_seed})"
                )
            eeg_data = eeg_data.index_select(
                1, _compact_local_indices.to(eeg_data.device)
            )
        batch_size = eeg_data.size(0)
        subject_id = resolve_subject_id(
            sub,
            zero_based_subject_ids or _uses_subject_montage,
            disable_subject_token and not _uses_subject_montage,
        )
        subject_ids = (None if subject_id is None else
                       torch.full((batch_size,), subject_id,
                                  dtype=torch.long, device=device))

        _lp = None
        if lora_pairs is not None:
            _lp = [(A.expand(batch_size, -1, -1), B.expand(batch_size, -1, -1))
                   for A, B in lora_pairs]

        if eval_embed_avg <= 1:
            eeg_features = eeg_model(
                eeg_data,
                subject_ids,
                lora_pairs=_lp,
                **(
                    {"channel_ids": _compact_channel_ids}
                    if _compact_channel_ids is not None
                    else {}
                ),
            )
        else:
            aug_feats = []
            for _ in range(eval_embed_avg):
                noisy = eeg_data + torch.randn_like(eeg_data) * eval_aug_noise_std
                aug_feats.append(eeg_model(
                    noisy,
                    subject_ids,
                    lora_pairs=_lp,
                    **(
                        {"channel_ids": _compact_channel_ids}
                        if _compact_channel_ids is not None
                        else {}
                    ),
                ))
            eeg_features = torch.stack(aug_feats).mean(dim=0)

        features_list.append(eeg_features.detach().cpu())
    return torch.cat(features_list, dim=0)


@torch.no_grad()
def extract_eeg_features_multi_trial(sub, eeg_model, data_path, device,
                                      channel_indices=None, group_size=1,
                                      batch_size=512, lora_pairs=None,
                                      time_window=None, modality='eeg',
                                      zero_based_subject_ids=False,
                                      disable_subject_token=False):
    """Load raw test trials, group-average, encode, then average embeddings."""
    _uses_subject_montage = bool(
        getattr(eeg_model, "supports_subject_montage", False)
    )
    if _uses_subject_montage:
        eeg_model.set_subject_conditioning_enabled(
            not disable_subject_token
        )
    if modality == 'meg':
        import pickle
        test_path = os.path.join(data_path, sub, 'preprocessed_meg_test.pkl')
        with open(test_path, 'rb') as f:
            d = pickle.load(f)
        flat = torch.from_numpy(d['meg_data']).float()
        times = torch.from_numpy(d['times']).float()
        mask = (times >= 0.0) & (times <= 1.0)
        flat = flat[..., mask]
        from bha.data import tvsd as tvsd_mode
        # --dataset tvsd: 100 test images x 30 presentations (image-major).
        n_classes = tvsd_mode.test_classes()
        n_trials = tvsd_mode.test_repetitions()
        raw = flat.view(n_classes, n_trials, flat.shape[1], flat.shape[2])
    else:
        test_path = os.path.join(data_path, sub, 'preprocessed_eeg_test.npy')
        d = np.load(test_path, allow_pickle=True)
        raw   = torch.from_numpy(d['preprocessed_eeg_data']).float()
        times = torch.from_numpy(d['times']).float()[50:]
        mask = (times >= 0.0) & (times <= 1.0)
        raw = raw[..., mask]

    n_classes, n_trials, C_full, T = raw.shape
    if channel_indices is not None:
        raw = raw[:, :, channel_indices, :]
    if time_window is not None:
        raw = raw[..., time_window[0]:time_window[1]]
    C = raw.shape[2]

    group_size = min(group_size, n_trials)
    n_groups = n_trials // group_size
    used = n_groups * group_size

    eeg_groups = (raw[:, :used]
                  .reshape(n_classes, n_groups, group_size, C, T)
                  .mean(dim=2))
    eeg_flat = eeg_groups.reshape(-1, C, T)
    N = len(eeg_flat)

    subject_id = resolve_subject_id(
        sub,
        zero_based_subject_ids or _uses_subject_montage,
        disable_subject_token and not _uses_subject_montage,
    )
    all_feats = []

    eeg_model.eval()
    for start in range(0, N, batch_size):
        batch_eeg = eeg_flat[start:start + batch_size].to(device)
        bs = len(batch_eeg)
        sids = (None if subject_id is None else
                torch.full((bs,), subject_id, dtype=torch.long, device=device))
        _lp = None
        if lora_pairs is not None:
            _lp = [(A.expand(bs, -1, -1), B.expand(bs, -1, -1))
                   for A, B in lora_pairs]
        feats = eeg_model(batch_eeg, sids, lora_pairs=_lp)
        all_feats.append(feats.cpu())

    all_feats = torch.cat(all_feats, dim=0)
    embed_dim = all_feats.shape[1]
    group_feats = all_feats.reshape(n_classes, n_groups, embed_dim)
    return group_feats.mean(dim=1)


@torch.no_grad()
def collect_gt_image_features(dataloader):
    """Collect GT image CLIP features from the test dataloader."""
    feats = []
    for batch in dataloader:
        feats.append(batch[5])
    return torch.cat(feats, dim=0)


# ─────────────────────────────────────────────────────────────────────────────
# Retrieval metric computation
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def _csls_similarity(sim: torch.Tensor, csls_k: int = 10) -> torch.Tensor:
    """CSLS (Cross-domain Similarity Local Scaling) to mitigate hubness.

    Conneau et al., "Word Translation Without Parallel Data", ICLR 2018.
    CSLS(x, y) = 2*cos(x, y) - mean_NN_y(cos(x, .)) - mean_NN_x(cos(., y))
    """
    r_s = sim.topk(csls_k, dim=1).values.mean(dim=1, keepdim=True)
    r_t = sim.topk(csls_k, dim=0).values.mean(dim=0, keepdim=True)
    return 2 * sim - r_s - r_t


@torch.no_grad()
def compute_retrieval_metrics(query_feats, gallery_feats, topk=(1, 3, 5, 10),
                              csls_k: int = 0):
    """Top-k retrieval accuracy in both directions.

    Assumes query_feats[i] <-> gallery_feats[i] (diagonal = correct pair).
    When csls_k > 0, applies CSLS hubness correction before ranking.
    """
    q = F.normalize(query_feats.float(), dim=-1)
    g = F.normalize(gallery_feats.float().to(q.device), dim=-1)
    sim = torch.matmul(q, g.T)

    if csls_k > 0:
        sim = _csls_similarity(sim, csls_k)

    N = sim.shape[0]
    targets = torch.arange(N, device=sim.device).unsqueeze(1)

    fwd_sorted = sim.argsort(dim=1, descending=True)
    bwd_sorted = sim.T.argsort(dim=1, descending=True)

    fwd, bwd = {}, {}
    for k in topk:
        fwd[k] = (fwd_sorted[:, :k] == targets).any(1).float().mean().item()
        bwd[k] = (bwd_sorted[:, :k] == targets).any(1).float().mean().item()
    return fwd, bwd


@torch.no_grad()
def compute_2way_accuracy(query_feats, gallery_feats, n_trials: int = 20,
                          seed: int = 42, csls_k: int = 0):
    """2-Way forced-choice accuracy.

    For each query i, compares sim(query_i, gallery_i) against
    sim(query_i, gallery_j) for a randomly drawn distractor j != i.
    Repeats n_trials times with different distractors and returns
    mean accuracy and std across trials.

    Returns: (mean_acc_fwd, std_acc_fwd, mean_acc_bwd, std_acc_bwd)
      fwd: EEG -> Image  (query=EEG, gallery=Image)
      bwd: Image -> EEG  (query=Image, gallery=EEG)
    """
    q = F.normalize(query_feats.float(), dim=-1)
    g = F.normalize(gallery_feats.float().to(q.device), dim=-1)
    sim = torch.matmul(q, g.T)  # (N, N)
    if csls_k > 0:
        sim = _csls_similarity(sim, csls_k)

    N = sim.shape[0]
    rng = torch.Generator(device='cpu')
    rng.manual_seed(seed)

    fwd_accs, bwd_accs = [], []
    for _ in range(n_trials):
        # Sample distractor indices != i for each sample
        offsets = torch.randint(1, N, (N,), generator=rng)
        distractors = (torch.arange(N) + offsets) % N  # guaranteed != i

        gt_sim_fwd = sim[torch.arange(N), torch.arange(N)]          # (N,)
        dist_sim_fwd = sim[torch.arange(N), distractors]             # (N,)
        fwd_accs.append((gt_sim_fwd > dist_sim_fwd).float().mean().item())

        # bwd: Image -> EEG  (sim.T)
        sim_t = sim.T
        gt_sim_bwd = sim_t[torch.arange(N), torch.arange(N)]
        dist_sim_bwd = sim_t[torch.arange(N), distractors]
        bwd_accs.append((gt_sim_bwd > dist_sim_bwd).float().mean().item())

    fwd_arr = torch.tensor(fwd_accs)
    bwd_arr = torch.tensor(bwd_accs)
    return fwd_arr.mean().item(), fwd_arr.std().item(), \
           bwd_arr.mean().item(), bwd_arr.std().item()


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="BHA — Retrieval-only evaluation")

    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--img_directory_training', type=str, default=None,
                        help='Path to training images directory (class subfolders).')
    parser.add_argument('--img_directory_test', type=str, default=None,
                        help='Path to test images directory (class subfolders).')
    parser.add_argument('--features_path', type=str, default=None,
                        help='Path to pre-extracted OpenCLIP features directory.')
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--encoder_path', type=str, required=True)
    parser.add_argument('--subject', type=str, default='sub-08')
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--gpu', type=str, default='cuda:0')
    parser.add_argument('--seed', type=int, default=42)

    # Encoder architecture
    parser.add_argument('--model_arch', type=str, default='atms',
                        choices=['atms', 'atms_legacy', 'atms_subject_all', 'atms_v2', 'atms_v2_subject_all', 'brainvit', 'brainvit_patch2d', 'dha', 'time_separate_decoding', 'shallownet', 'deepnet',
                                 'eegnet', 'tsconv', 'projlayer', 'convnext',
                                 'convlstm', 'tcn', 'seanet'])
    parser.add_argument('--brainvit_k', type=int, default=16,
                        help='BrainViT learned-query count used by the checkpoint.')
    parser.add_argument('--brainvit_readout', type=str,
                        default='sensor_atms_canonical',
                        choices=['flatten', 'spatiotemporal_conv', 'siglip_probe',
                                 'sensor_attention_pool', 'sensor_probe',
                                 'sensor_resampler', 'sensor_atmsv2_conv',
                                 'sensor_mlp_mixer',
                                 'sensor_mlp_mixer_resampler',
                                 'sensor_deepset_multistat',
                                 'sensor_rbf_anchor',
                                 'sensor_fourier_basis',
                                 'sensor_graph_rbf',
                                 'sensor_graph_fourier',
                                 'sensor_hybrid_anchor_stats',
                                 'sensor_physical_anchor_query',
                                 'sensor_topomap_conv',
                                 'sensor_atms_canonical',
                                 'sensor_atms_temporal_only',
                                 'sensor_atms_spatial_only',
                                 'sensor_atms_anchor_residual',
                                 'sensor_atms_topomap_residual'],
                        help='BrainViT readout used by the checkpoint.')
    parser.add_argument(
        '--brainvit_electrode_position_encoding',
        type=str,
        default='learned_id_plus_montage_rope_2d',
        choices=[
            'learned_id',
            'montage_rope_2d',
            'learned_id_plus_montage_rope_2d',
        ],
        help='BrainViT electrode position mechanism used by the checkpoint.',
    )
    parser.add_argument(
        '--brainvit_temporal_position_encoding',
        type=str,
        default='dct_init',
        choices=[
            'learned_linear',
            'sincos_init',
            'dct_init',
            'fixed_sincos',
            'fixed_dct',
        ],
        help='BrainViT full-wave absolute-time basis stored in the checkpoint.',
    )
    parser.add_argument('--brainvit_transformer_layers', type=int, default=1,
                        help='BrainViT channel-Transformer depth used by the checkpoint.')
    parser.add_argument('--brainvit_model_dim', type=int, default=250,
                        help='BrainViT channel-token hidden width used by the checkpoint.')
    parser.add_argument('--brainvit_ff_dim', type=int, default=0,
                        help='BrainViT FFN width used by the checkpoint; 0 selects the model default.')
    parser.add_argument('--brainvit_transformer_heads', type=int, default=4,
                        help='BrainViT channel self-attention head count.')
    parser.add_argument('--brainvit_private_rank', type=int, default=0,
                        help='Subject-private low-rank residual rank in the checkpoint.')
    parser.add_argument('--brainvit_private_scale', type=float, default=1.0,
                        help='Subject-private low-rank residual scale numerator.')
    parser.add_argument('--brainvit_train_visual_probability', type=float,
                        default=0.5,
                        help='BrainViT training channel-mix probability; retained '
                             'for exact model configuration at load time.')
    parser.add_argument('--brainvit_patch_size_t', type=int, default=5,
                        help='Temporal patch width for brainvit_patch2d.')
    parser.add_argument('--brainvit_patch_signal_gain', type=float, default=4.0,
                        help='Initial patch-signal gain used by the checkpoint.')
    parser.add_argument('--brainvit_temporal_summary_queries', type=int,
                        default=4,
                        help='Per-electrode temporal summary count used by the checkpoint.')
    parser.add_argument(
        '--brainvit_patch_position_encoding', type=str,
        default='absolute_ids_plus_rope3d',
        choices=['absolute_ids', 'absolute_ids_plus_rope3d'],
        help='Patch checkpoint position mechanism.',
    )
    parser.add_argument(
        '--brainvit_patch_axial_order', type=str,
        default='temporal_then_spatial',
        choices=[
            'temporal_then_spatial',
            'spatial_then_temporal',
            'parallel_gated',
        ],
        help=(
            'Patch checkpoint axial attention composition; parallel_gated '
            'uses independent spatial/time branches and gated fusion.'
        ),
    )
    parser.add_argument(
        '--brainvit_spatial_rope_source', type=str, default='captrak',
        choices=['captrak', 'grid'],
        help='Spatial (x,y) coordinates for brainvit_patch2d 3-D RoPE.',
    )
    parser.add_argument('--brainvit_patch_dropout', type=float, default=0.25,
                        help='Dropout used by brainvit_patch2d.')
    parser.add_argument(
        '--brainvit_patch_precision', type=str, default='bf16',
        choices=['bf16', 'fp32'],
        help='Internal patch-Transformer precision used by the checkpoint.',
    )
    parser.add_argument('--modality', type=str, default='eeg',
                        choices=['eeg', 'meg'],
                        help='Brain signal modality: eeg or meg')
    parser.add_argument('--use_visual_channels', action='store_true')
    parser.add_argument('--eeg_time_window', type=int, nargs=2, default=[0, 250],
                        metavar=('T_START', 'T_END'),
                        help='EEG time window [start, end) used during training. '
                             'Must match the value used when training the encoder. '
                             'Default: 0 250 (full 1 s signal).')
    parser.add_argument('--use_film', action='store_true')
    parser.add_argument('--film_hidden', type=int, default=128)
    parser.add_argument('--use_hypernetwork', action='store_true')
    parser.add_argument('--hypernet_rank', type=int, default=4)
    parser.add_argument('--hypernet_hidden', type=int, default=256)
    parser.add_argument('--hypernet_scale', type=float, default=1.0)
    parser.add_argument('--hypernet_support_k', type=int, default=16,
                        help='Number of support trials for HyperNetwork (default 16).')

    # Eval inference mode
    parser.add_argument('--eval_embed_avg', type=int, default=1)
    parser.add_argument('--eval_aug_noise_std', type=float, default=0.0)
    parser.add_argument(
        '--eval_sensor_keep_fraction', type=float, default=1.0,
        help='Deterministically retain this fraction of sensors and pass a '
             'compact tensor plus canonical channel IDs to montage-aware BrainViT.',
    )
    parser.add_argument(
        '--eval_sensor_subset_seed', type=int, default=42,
        help='Seed for the deterministic compact-sensor subset.',
    )
    parser.add_argument('--eval_group_size', type=int, default=0,
                        help='Multi-trial group embedding avg (0=disabled, 4=recommended)')
    parser.add_argument('--csls_k', type=int, default=0,
                        help='CSLS hubness correction neighbourhood size. '
                             '0=disabled (raw cosine), 10=recommended.')
    parser.add_argument('--zero_based_subject_ids', action='store_true',
                        help='Map sub-01..sub-10 to SubjectEmbedding rows 0..9.')
    parser.add_argument('--disable_subject_token', action='store_true',
                        help='Evaluate without an ATMS subject token (strict LOSO).')
    parser.add_argument('--twoway_trials', type=int, default=20,
                        help='Number of random-distractor repetitions for 2-Way accuracy. '
                             '0=skip 2-Way evaluation.')
    parser.add_argument(
        '--save_feature_tensors', action='store_true',
        help='Save the raw query and gallery tensors used by retrieval. This '
             'supports audited seed ensembles without re-running encoders.',
    )

    # Patch / VAE config (set by shell based on FUSION_TYPE)
    parser.add_argument('--patch_enhance', action='store_true')
    parser.add_argument('--patch_pool_mode', type=str, default='mean',
                        choices=['mean', 'multi_stat', 'full_seq'])
    parser.add_argument('--patch_proj_path', type=str, default=None,
                        help='Full pre-trained fusion projector state_dict.')
    parser.add_argument('--fine_tuned_proj_path', type=str, default='',
                        help='Pre-trained fusion projector weights (frozen).')
    parser.add_argument('--fine_tuned_adapter_path', type=str, default='',
                        help='Pre-trained residual-MLP adapter weights.')
    parser.add_argument('--patch_token_dim', type=int, default=1280)
    parser.add_argument('--fusion_hidden', '--patch_enhance_hidden',
                        type=int, default=1024, dest='fusion_hidden')
    parser.add_argument('--vae_enhance', action='store_true')
    parser.add_argument('--vae_features_path', type=str, default='')
    parser.add_argument('--vae_dim', type=int, default=16384)

    # Fusion type — comma-separated components
    parser.add_argument('--fusion_type', type=str, default='patch',
                        help='Comma-separated fusion components.')
    parser.add_argument('--fusion_arch', type=str, default='sum',
                        choices=['sum', 'gated', 'attention', 'concat_mlp', 'bilinear'],
                        help='Fusion architecture (must match training).')
    parser.add_argument('--proj_depth', type=int, default=1,
                        help='Per-source projector depth (must match training).')
    parser.add_argument('--refine_depth', type=int, default=1,
                        help='Post-fusion residual MLP depth (must match training).')

    # Extra vision model CLS features
    parser.add_argument('--evaclip_enhance', action='store_true')
    parser.add_argument('--evaclip_features_train', type=str, default='')
    parser.add_argument('--evaclip_features_test', type=str, default='')
    parser.add_argument('--evaclip_dim', type=int, default=1024)
    parser.add_argument('--internvl_enhance', action='store_true')
    parser.add_argument('--internvl_features_train', type=str, default='')
    parser.add_argument('--internvl_features_test', type=str, default='')
    parser.add_argument('--internvl_dim', type=int, default=1024)
    parser.add_argument('--unilip_enhance', action='store_true')
    parser.add_argument('--unilip_features_train', type=str, default='')
    parser.add_argument('--unilip_features_test', type=str, default='')
    parser.add_argument('--unilip_dim', type=int, default=1024)
    parser.add_argument('--dinov3_enhance', action='store_true')
    parser.add_argument('--dinov3_features_train', type=str, default='')
    parser.add_argument('--dinov3_features_test', type=str, default='')
    parser.add_argument('--dinov3_dim', type=int, default=768)
    _repa_defaults = {'dinov1b': 768, 'dinov2b': 768, 'dinov2l': 1024,
                      'dinov2g': 1536, 'clip_hf': 1024, 'ijepa': 1280,
                      'mae': 1024, 'mocov3b': 768, 'clipl': 768, 'mocov3l': 1024,
                      'rn50': 1024, 'synclr': 768, 'clipb32': 512,
                      'dfn': 768, 'pecore': 1280, 'siglip2': 1536,
                      'evaclip_e': 1024, 'internvit6b': 3200}
    for _rn, _rd in _repa_defaults.items():
        parser.add_argument(f'--{_rn}_enhance', action='store_true')
        parser.add_argument(f'--{_rn}_features_train', type=str, default='')
        parser.add_argument(f'--{_rn}_features_test', type=str, default='')
        parser.add_argument(f'--{_rn}_dim', type=int, default=_rd)

    # Shallow Alignment: intermediate layer features for proj_cls (ViT-H-14)
    parser.add_argument('--cls_dim', type=int, default=1024,
                        help='Dimension of the CLS features fed to the fusion '
                             'projector (1280 for ViT-H-14 intermediate layers).')
    parser.add_argument('--proj_cls_features_train', type=str, default='',
                        help='Path to ViT-H-14 intermediate CLS features (train).')
    parser.add_argument('--proj_cls_features_test', type=str, default='',
                        help='Path to ViT-H-14 intermediate CLS features (test).')

    # ── Direct alignment to frozen vision features (ALIGN_TYPE mode) ──
    parser.add_argument('--align_features_test', type=str, default='',
                        help='Path to frozen vision model features for test images. '
                             'When set, these REPLACE CLIP CLS as the retrieval gallery.')

    # Bottleneck dimension / info bottleneck mode
    parser.add_argument('--bottleneck_dim', type=int, default=1024,
                        help='EEG encoder compression dimension. Must match training.')
    parser.add_argument('--info_bottleneck', action='store_true',
                        help='Load encoder in info-bottleneck mode (projection head without residual MLP). '
                             'Must match the --info_bottleneck flag used during training.')

    # DHA architecture (must exactly match the training checkpoint).
    parser.add_argument('--dha_patch_size', type=int, nargs='+', default=[1, 10],
                        metavar='PATCH')
    parser.add_argument('--dha_patch_embedding', type=str, default='conv2d',
                        choices=['conv2d', 'channel_linear', 'mantis',
                                 'mantis_wide', 'mantis_lite'])
    parser.add_argument('--dha_mantis_kernel_size', type=int, default=41)
    parser.add_argument('--dha_mantis_scalar_dim', type=int, default=32)
    parser.add_argument('--dha_mantis_branch_dim', type=int, default=256)
    parser.add_argument('--dha_embed_dim', type=int, default=1280)
    parser.add_argument('--dha_depth', type=int, default=4)
    parser.add_argument('--dha_num_heads', type=int, default=8)
    parser.add_argument('--dha_mlp_ratio', type=float, default=4.0)
    parser.add_argument('--dha_dropout', type=float, default=0.2)
    parser.add_argument('--dha_attention_dropout', type=float, default=0.1)
    parser.add_argument('--dha_local_mixer', action='store_true')
    parser.add_argument('--dha_local_mixer_ratio', type=float, default=0.25)
    parser.add_argument('--dha_gated_pool', action='store_true')
    parser.add_argument(
        '--dha_concat_pool',
        action='store_true',
        default=os.environ.get('DHA_CONCAT_POOL', 'false').lower()
        in {'1', 'true', 'yes', 'on'},
    )
    parser.add_argument(
        '--dha_post_bha_conv',
        action='store_true',
        default=os.environ.get('DHA_POST_BHA_CONV', 'false').lower()
        in {'1', 'true', 'yes', 'on'},
    )
    parser.add_argument(
        '--dha_post_spatial_only',
        action='store_true',
        default=os.environ.get('DHA_POST_SPATIAL_ONLY', 'false').lower()
        in {'1', 'true', 'yes', 'on'},
    )
    parser.add_argument('--tsd_spatial_dim', type=int, default=32)
    parser.add_argument('--tsd_spatial_kernel_size', type=int, default=5)
    parser.add_argument('--tsd_dropout', type=float, default=0.2)
    parser.add_argument('--tsd_time_chunk_size', type=int, default=25)

    # Brain encoder fusion
    parser.add_argument('--brain_encoders', type=str, default='',
                        help='Comma-separated arch:checkpoint_path pairs for multi-encoder '
                             'fusion. When set, builds a BrainEncoderFusion model and loads '
                             'the fusion projector from --encoder_path.')
    parser.add_argument('--brain_fusion_arch', type=str, default='sum',
                        choices=['sum', 'gated', 'attention', 'concat_mlp', 'bilinear'],
                        help='Brain encoder fusion strategy (must match training).')
    parser.add_argument('--brain_fusion_proj_depth', type=int, default=1,
                        help='Per-encoder projector depth in brain fusion (must match training).')
    parser.add_argument('--brain_fusion_refine_depth', type=int, default=1,
                        help='Post-fusion residual MLP depth (must match training).')
    parser.add_argument('--brain_fusion_save_tag', type=str, default='brain_fusion',
                        help='Directory tag for brain fusion (informational only at eval).')
    parser.add_argument('--brain_fusion_unfreeze', action='store_true',
                        help='Encoders were unfrozen during training — load their '
                             'fine-tuned weights from the checkpoint.')

    from bha.data import dataset_switch
    dataset_switch.add_dataset_argument(parser)
    args = parser.parse_args()
    dataset_switch.apply_dataset(args.dataset, args.data_path)

    if not 0.0 < args.eval_sensor_keep_fraction <= 1.0:
        raise ValueError('--eval_sensor_keep_fraction must be in (0, 1]')
    if args.eval_sensor_keep_fraction < 1.0:
        if args.model_arch != 'brainvit':
            raise ValueError(
                'Compact sensor evaluation is currently audited for BrainViT only'
            )
        if args.eval_group_size > 0:
            raise ValueError(
                'Compact sensor evaluation and multi-trial group evaluation '
                'must be run separately'
            )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.gpu if torch.cuda.is_available() else 'cpu')
    sub = args.subject

    _use_brain_fusion_eval = bool(getattr(args, 'brain_encoders', ''))
    _is_meg = (args.modality == 'meg')
    if _is_meg and args.use_visual_channels:
        print("[MEG] Overriding use_visual_channels → False (not applicable to MEG).")
        args.use_visual_channels = False
    if _use_brain_fusion_eval and args.use_visual_channels:
        print("[BrainFusion] Overriding use_visual_channels → False "
              "(encoders may need all 63 channels).")
        args.use_visual_channels = False
    if _is_meg:
        # --dataset tvsd: per-subject MUA channel count (960 / 1024).
        from bha.data import tvsd as tvsd_mode
        num_channels = tvsd_mode.num_channels(args.data_path, sub)
        channel_indices = None
    elif args.use_visual_channels:
        # Placeholder — resolved after test_dataset is loaded below
        num_channels = NUM_VISUAL_CHANNELS
        channel_indices = VISUAL_CHANNEL_INDICES
    else:
        num_channels = 63
        channel_indices = None

    # ── Load test data ────────────────────────────────────────────────────
    print("Loading test dataset...")
    _extra_cls_cfg = {}
    _extra_cls_keys = {
        'evaclip': 'embeddings', 'internvl': 'cls_features',
        'unilip': 'cls_features', 'dinov3': 'cls_features',
    }
    _all_extra_models = list(_extra_cls_keys.keys()) + [
        'dinov1b', 'dinov2b', 'dinov2l', 'dinov2g', 'clip_hf',
        'ijepa', 'mae', 'mocov3b', 'clipl', 'mocov3l',
        'rn50', 'synclr', 'clipb32',
        'dfn', 'pecore', 'siglip2',
        'evaclip_e', 'internvit6b',
    ]
    for _sn in _all_extra_models:
        if getattr(args, f'{_sn}_enhance', False):
            _extra_cls_cfg[_sn] = {
                'train_path': getattr(args, f'{_sn}_features_train', ''),
                'test_path': getattr(args, f'{_sn}_features_test', ''),
                'cls_key': _extra_cls_keys.get(_sn, 'cls_features'),
            }
            if _sn in ('unilip', 'dinov3'):
                _extra_cls_cfg[_sn]['cls_index'] = 0

    _DatasetClass = MEGDataset if _is_meg else EEGDataset
    _img_path_kwargs = {}
    if args.img_directory_training:
        _img_path_kwargs['img_directory_training'] = args.img_directory_training
    if args.img_directory_test:
        _img_path_kwargs['img_directory_test'] = args.img_directory_test
    if args.features_path:
        _img_path_kwargs['features_path'] = args.features_path
    if (
        not _is_meg
        and args.model_arch in {'brainvit', 'brainvit_patch2d'}
        and (
            args.model_arch == 'brainvit_patch2d'
            or args.brainvit_electrode_position_encoding != 'learned_id'
        )
    ):
        from bha.data.eeg_montage import assert_things_eeg2_dataset_files

        assert_things_eeg2_dataset_files(
            args.data_path,
            [sub],
            splits=('test',),
        )
        print(
            f'[{args.brainvit_spatial_rope_source if args.model_arch == "brainvit_patch2d" else args.brainvit_electrode_position_encoding}] PRELOAD PASS: '
            'evaluation file matches the '
            'subject-indexed 63-channel montage contract'
        )
    test_dataset = _DatasetClass(args.data_path, subjects=[sub], train=False,
                              use_patch_enhance=args.patch_enhance,
                              patch_pool_mode=args.patch_pool_mode,
                              use_vae_enhance=args.vae_enhance,
                              vae_features_path=args.vae_features_path,
                              extra_cls_features=_extra_cls_cfg or None,
                              **_img_path_kwargs)
    if (
        args.model_arch in {'brainvit', 'brainvit_patch2d'}
        and (
            args.model_arch == 'brainvit_patch2d'
            or args.brainvit_electrode_position_encoding != 'learned_id'
        )
    ):
        if _is_meg:
            if args.model_arch == 'brainvit_patch2d':
                raise ValueError(
                    'brainvit_patch2d montage metadata is currently audited '
                    'only for THINGS-EEG2; use model_arch=brainvit for THINGS-MEG'
                )
            from bha.data.meg_montage import assert_things_meg_channel_order
            assert_things_meg_channel_order(
                test_dataset.ch_names,
                context='BrainViT THINGS-MEG evaluation dataset',
            )
        else:
            from bha.data.eeg_montage import assert_things_eeg2_channel_order
            assert_things_eeg2_channel_order(
                test_dataset.ch_names,
                context='BrainViT evaluation dataset',
            )
        print(
            f'[{args.brainvit_spatial_rope_source if args.model_arch == "brainvit_patch2d" else args.brainvit_electrode_position_encoding}] PASS: canonical '
            + ('271-channel MEG sensor order verified before checkpoint loading'
               if _is_meg else
               '63-channel order and posterior IDs 46:63 verified before checkpoint loading')
        )
    if not _is_meg and not args.use_visual_channels:
        num_channels = int(getattr(test_dataset, 'num_channels', num_channels))
    elif not _is_meg and args.use_visual_channels:
        # Dynamically resolve P/PO/O indices from ch_names (e.g. 59-ch data)
        import re as _re
        _ch_names = getattr(test_dataset, 'ch_names', None)
        if _ch_names is not None:
            _visual_idx = [i for i, ch in enumerate(_ch_names)
                           if _re.match(r'^(Pz|P[1-9]|POz|PO[3-9]|Oz|O[12])$',
                                        ch, _re.I)]
            if _visual_idx:
                channel_indices = _visual_idx
                num_channels = len(_visual_idx)
                print(f"[use_visual_channels] {num_channels} P/PO/O channels "
                      f"(indices {_visual_idx[0]}\u2013{_visual_idx[-1]})")
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                             shuffle=False, num_workers=0)

    # ── GT image features (gallery) ─────────────────────────────────────
    _align_test_path = getattr(args, 'align_features_test', '') or ''
    if _align_test_path and os.path.isfile(_align_test_path):
        print(f"Loading alignment gallery features: {_align_test_path}")
        _align_raw = torch.load(_align_test_path, map_location='cpu',
                                weights_only=False)
        img_feats_gt = (_align_raw['cls_features'] if isinstance(_align_raw, dict)
                        else _align_raw).float()
        # Center using training-set mean (saved by train.py) to match
        # the transform applied to train features.
        _mean_path = _align_test_path.replace('_test.pt', '_train_mean.pt')
        if os.path.isfile(_mean_path):
            _train_mean = torch.load(_mean_path, map_location='cpu',
                                     weights_only=False)
            img_feats_gt = img_feats_gt - _train_mean
            print(f"  [ALIGN_TYPE] Centered (mean from {_mean_path})")
        print(f"  [ALIGN_TYPE] Gallery features: {img_feats_gt.shape}")
        del _align_raw
    else:
        print("Collecting GT image CLIP features...")
        img_feats_gt = collect_gt_image_features(test_loader)
        print(f"  GT image features: {img_feats_gt.shape}")

    # ── Optional fusion enhancement on gallery ──────────────────────────
    _fusion_type = args.fusion_type
    from bha.models.encoders.atms import parse_fusion_components
    _fusion_comps = parse_fusion_components(_fusion_type)
    _is_concat = 'concat_vae' in _fusion_comps
    _need_enhance = not (_fusion_comps & {'pure_cls', 'concat_vae'})
    if _need_enhance:
        _patch_proj_path = args.patch_proj_path
        _patch_feats = getattr(test_dataset, 'img_patch_features', None)
        _vae_feats = getattr(test_dataset, 'img_vae_features', None)
        _extra_cls = getattr(test_dataset, 'img_extra_cls', {})
        _ft_proj   = getattr(args, 'fine_tuned_proj_path', '') or ''
        _ft_adapt  = getattr(args, 'fine_tuned_adapter_path', '') or ''
        _proj_path = _patch_proj_path or ''
        _enhance_ckpt = (
            _ft_proj   if _ft_proj   and os.path.isfile(_ft_proj)   else
            _proj_path if _proj_path and os.path.isfile(_proj_path) else None
        )
        _adapter_ckpt = _ft_adapt if _ft_adapt and os.path.isfile(_ft_adapt) else None

        _extra_source_dims = {}
        for _sn in _all_extra_models:
            if _sn in _fusion_comps and _sn in _extra_cls:
                _extra_source_dims[_sn] = getattr(args, f'{_sn}_dim', 1024)

        # Shallow Alignment: load intermediate proj_cls test features
        _cls_dim = getattr(args, 'cls_dim', 1024)
        _proj_cls_test_path = getattr(args, 'proj_cls_features_test', '') or ''
        _proj_cls_test_feats = None
        if _proj_cls_test_path and os.path.isfile(_proj_cls_test_path):
            _raw = torch.load(_proj_cls_test_path, map_location='cpu',
                              weights_only=False)
            _proj_cls_test_feats = (_raw['cls_features']
                                   if isinstance(_raw, dict) else _raw).float()
            _cls_dim = _proj_cls_test_feats.shape[-1]
            print(f"[Shallow Alignment] proj_cls test features: "
                  f"{_proj_cls_test_feats.shape}  cls_dim={_cls_dim}")

        if _enhance_ckpt is None:
            print(f"[WARN] fusion_type={_fusion_type} but no valid projector checkpoint found. "
                  "Gallery enhancement skipped.")
        else:
            from bha.models.encoders.atms import (build_patch_projector,
                                             build_fusion_projector,
                                             ResidualMLPAdapter)

            _fusion_arch = getattr(args, 'fusion_arch', 'sum')
            _enhance = build_fusion_projector(
                fusion_type=_fusion_type,
                fusion_arch=_fusion_arch,
                patch_pool_mode=args.patch_pool_mode,
                patch_dim=args.patch_token_dim,
                vae_dim=args.vae_dim,
                out_dim=1024,
                hidden_dim=args.fusion_hidden,
                extra_source_dims=_extra_source_dims or None,
                proj_depth=getattr(args, 'proj_depth', 1),
                refine_depth=getattr(args, 'refine_depth', 1),
                cls_dim=_cls_dim,
            )
            _enhance.load_state_dict(
                torch.load(_enhance_ckpt, map_location='cpu', weights_only=False))
            _enhance.eval()
            print(f"[Fusion={_fusion_type}] Projector loaded: {os.path.basename(_enhance_ckpt)}")

            _res_adapter = None
            if _adapter_ckpt is not None:
                _adapter_sd = torch.load(_adapter_ckpt, map_location='cpu',
                                         weights_only=False)
                _hs = _adapter_sd['layers.0.norm.weight'].shape[0]
                _is = _adapter_sd['layers.0.w1.weight'].shape[0]
                _nl = sum(1 for k in _adapter_sd if k.endswith('norm.weight'))
                _res_adapter = ResidualMLPAdapter(
                    hidden_size=_hs, intermediate_size=_is, num_layers=_nl)
                _res_adapter.load_state_dict(_adapter_sd)
                _res_adapter.eval()
                print(f"[Fusion] Stage-2 adapter: {os.path.basename(_adapter_ckpt)}  "
                      f"(hidden={_hs}, intermediate={_is}, layers={_nl})")

            with torch.no_grad():
                _fwd_eval = {}
                if 'patch' in _fusion_comps and _patch_feats is not None:
                    _fwd_eval['patch'] = _patch_feats.float()
                if 'vae' in _fusion_comps and _vae_feats is not None:
                    _fwd_eval['vae'] = _vae_feats.float()
                for _sn, _feats in _extra_cls.items():
                    if _sn in _fusion_comps:
                        _fwd_eval[_sn] = _feats.float()
                _cls_input = img_feats_gt.float()
                if _proj_cls_test_feats is not None:
                    _cls_input = _proj_cls_test_feats
                img_feats_gt = _enhance(_cls_input, **_fwd_eval)
                if _res_adapter is not None:
                    img_feats_gt = _res_adapter(img_feats_gt)
            print(f"[Fusion={_fusion_type}] Gallery enhanced: {img_feats_gt.shape}")

    # Visual gallery stays at 1024-dim — no img_proj needed.
    # In info_bottleneck mode the encoder internally expands back to 1024.

    # ── Load encoder ──────────────────────────────────────────────────────
    # Posterior-only evaluation is an input subset of the trained
    # 63-location BrainViT, not a separate 17-location architecture. Keep the
    # checkpoint's full geometry/ID tables and let ``channel_indices`` select
    # the 17 inputs; BrainViT maps those inputs to canonical IDs 46..62.
    encoder_num_channels = num_channels
    if (
        not _is_meg
        and args.model_arch == 'brainvit'
        and args.use_visual_channels
    ):
        encoder_num_channels = int(getattr(test_dataset, 'num_channels', 63))
        if encoder_num_channels != 63:
            raise ValueError(
                'Posterior-only BrainViT evaluation requires a canonical '
                f'63-channel checkpoint, got dataset channels={encoder_num_channels}'
            )

    _use_brain_fusion = bool(getattr(args, 'brain_encoders', ''))
    if _use_brain_fusion:
        from bha.models.encoders.atms import build_brain_encoder_fusion
        print(f"Loading BrainEncoderFusion (channels={num_channels})...")
        _bf_unfreeze = getattr(args, 'brain_fusion_unfreeze', False)
        eeg_model = build_brain_encoder_fusion(
            brain_encoders_str=args.brain_encoders,
            fusion_arch=args.brain_fusion_arch,
            out_dim=1024,
            proj_depth=args.brain_fusion_proj_depth,
            refine_depth=args.brain_fusion_refine_depth,
            num_channels=num_channels,
            eeg_time_window=args.eeg_time_window,
            bottleneck_dim=args.bottleneck_dim,
            info_bottleneck=args.info_bottleneck,
            unfreeze=False,
            device=device,
        )
        _bf_ckpt = torch.load(args.encoder_path, map_location=device, weights_only=False)
        eeg_model.fusion_proj.load_state_dict(_bf_ckpt['fusion_proj'])
        eeg_model.logit_scale.data.copy_(_bf_ckpt['logit_scale'])
        if _bf_ckpt.get('unfreeze') and 'encoders' in _bf_ckpt:
            eeg_model.encoders.load_state_dict(_bf_ckpt['encoders'])
            print(f"  Encoder weights loaded (unfrozen training checkpoint)")
        print(f"  Fusion projector loaded from: {args.encoder_path}")
        eeg_model = eeg_model.to(device)
        eeg_model.eval()
    else:
        adapt_tag = ""
        if args.use_film:
            adapt_tag = f" + FiLM(hidden={args.film_hidden})"
        elif args.use_hypernetwork:
            adapt_tag = (f" + HyperNet(rank={args.hypernet_rank}, "
                         f"hidden={args.hypernet_hidden}, scale={args.hypernet_scale})")
        bottleneck_tag = (f" [bottleneck={args.bottleneck_dim}]"
                          if args.bottleneck_dim != 1024 else "")
        print(
            f"Loading {args.model_arch}{adapt_tag}{bottleneck_tag} encoder "
            f"(checkpoint_channels={encoder_num_channels}, "
            f"input_channels={num_channels})..."
        )
        _encoder_specific_kwargs = {}
        if args.model_arch == 'brainvit':
            _encoder_specific_kwargs = {
                'num_queries': args.brainvit_k,
                'readout_type': args.brainvit_readout,
                'electrode_position_encoding': (
                    args.brainvit_electrode_position_encoding
                ),
                'temporal_position_encoding': (
                    args.brainvit_temporal_position_encoding
                ),
                'transformer_layers': args.brainvit_transformer_layers,
                'model_dim': args.brainvit_model_dim,
                'ff_dim': args.brainvit_ff_dim or None,
                'transformer_heads': args.brainvit_transformer_heads,
                'private_adapter_rank': args.brainvit_private_rank,
                'private_adapter_scale': args.brainvit_private_scale,
                # Channel subsampling is a training-only augmentation.  In
                # particular, a fixed 17-channel evaluation model must not
                # inherit the 63-channel training probability, because the
                # sampler's 17/63 contract is only defined for a 63-channel
                # input model.  This flag has no checkpoint parameters, so
                # disabling it preserves exact state-dict compatibility.
                'train_visual_probability': 0.0,
            }
        elif args.model_arch == 'brainvit_patch2d':
            _encoder_specific_kwargs = {
                'num_queries': args.brainvit_k,
                'transformer_layers': args.brainvit_transformer_layers,
                'model_dim': args.brainvit_model_dim,
                'ff_dim': args.brainvit_ff_dim or None,
                'transformer_heads': args.brainvit_transformer_heads,
                'patch_size_t': args.brainvit_patch_size_t,
                'patch_signal_gain': args.brainvit_patch_signal_gain,
                'temporal_summary_queries':
                    args.brainvit_temporal_summary_queries,
                'position_encoding':
                    args.brainvit_patch_position_encoding,
                'axial_order': args.brainvit_patch_axial_order,
                'spatial_rope_source': args.brainvit_spatial_rope_source,
                'train_visual_probability':
                    args.brainvit_train_visual_probability,
                'dropout': args.brainvit_patch_dropout,
                'use_bfloat16': args.brainvit_patch_precision == 'bf16',
            }
        elif args.model_arch == 'dha':
            _dha_patch_size = (args.dha_patch_size * 2)[:2]
            if len(args.dha_patch_size) not in (1, 2):
                raise ValueError('--dha_patch_size expects one or two integers')
            _encoder_specific_kwargs = {
                'patch_size': tuple(_dha_patch_size),
                'patch_embedding_type': args.dha_patch_embedding,
                'mantis_kernel_size': args.dha_mantis_kernel_size,
                'mantis_scalar_dim': args.dha_mantis_scalar_dim,
                'mantis_branch_dim': args.dha_mantis_branch_dim,
                'embed_dim': args.dha_embed_dim,
                'depth': args.dha_depth,
                'num_heads': args.dha_num_heads,
                'mlp_ratio': args.dha_mlp_ratio,
                'dropout': args.dha_dropout,
                'attention_dropout': args.dha_attention_dropout,
                'use_local_mixer': args.dha_local_mixer,
                'local_mixer_bottleneck_ratio': args.dha_local_mixer_ratio,
                'use_gated_pool': args.dha_gated_pool,
                'use_concat_pool': args.dha_concat_pool,
                'use_post_bha_conv': args.dha_post_bha_conv,
                'use_post_spatial_only': args.dha_post_spatial_only,
            }
        elif args.model_arch == 'time_separate_decoding':
            _encoder_specific_kwargs = {
                'spatial_dim': args.tsd_spatial_dim,
                'spatial_kernel_size': args.tsd_spatial_kernel_size,
                'dropout': args.tsd_dropout,
                'time_chunk_size': args.tsd_time_chunk_size,
            }
        eeg_model = build_encoder(
            args.model_arch,
            num_channels=encoder_num_channels,
            use_film=args.use_film,
            film_hidden=args.film_hidden,
            use_hypernetwork=args.use_hypernetwork,
            hypernet_rank=args.hypernet_rank,
            hypernet_hidden=args.hypernet_hidden,
            hypernet_scale=args.hypernet_scale,
            eeg_time_window=args.eeg_time_window,
            num_latents=args.bottleneck_dim,
            info_bottleneck=args.info_bottleneck,
            **_encoder_specific_kwargs,
        )
        eeg_model.load_state_dict(torch.load(args.encoder_path, map_location=device))
        eeg_model = eeg_model.to(device)
        eeg_model.eval()

    # ── HyperNetwork: pre-compute LoRA from support set ─────────────────
    _lora_pairs = None
    _hypernet_query_eeg = None
    if args.use_hypernetwork:
        from bha.models.encoders.lora_encoder import load_test_support_and_query
        print(f"[HyperNet] Loading support/query split for {sub}...")
        support_eeg, _hypernet_query_eeg = load_test_support_and_query(
            args.data_path, sub, device,
            n_sup_per_class=16,
            channel_indices=channel_indices,
            time_window=tuple(args.eeg_time_window) if args.eeg_time_window else (0.0, 1.0),
        )
        subject_id = extract_id_from_string(sub)
        _sid = torch.tensor([subject_id], dtype=torch.long, device=device)
        with torch.no_grad():
            _lora_pairs = eeg_model.hypernet(
                support_eeg.unsqueeze(0), _sid,
            )
        _lora_pairs = [(A.detach(), B.detach()) for A, B in _lora_pairs]
        print(f"  [HyperNet] LoRA pairs generated: "
              f"{len(_lora_pairs)} layers, rank={_lora_pairs[0][0].shape[1]}")

    # ── Extract EEG features ──────────────────────────────────────────────
    if _hypernet_query_eeg is not None:
        print(f"Extracting EEG features [HyperNet split-query, "
              f"{_hypernet_query_eeg.shape[0]} classes]...")
        eeg_model.eval()
        _hq = _hypernet_query_eeg.to(device)
        _bs = args.batch_size
        _feats = []
        _subj_id = extract_id_from_string(sub)
        for _start in range(0, _hq.shape[0], _bs):
            _chunk = _hq[_start:_start + _bs]
            _n = _chunk.shape[0]
            _sids = torch.full((_n,), _subj_id, dtype=torch.long, device=device)
            _lp = [(A.expand(_n, -1, -1), B.expand(_n, -1, -1))
                   for A, B in _lora_pairs] if _lora_pairs is not None else None
            _feats.append(eeg_model(_chunk, _sids, lora_pairs=_lp).cpu())
        eeg_features_test = torch.cat(_feats, dim=0)
    elif args.eval_group_size > 0:
        from bha.data import tvsd as tvsd_mode
        _mt_trials = tvsd_mode.test_repetitions() if _is_meg else 80
        n_groups = _mt_trials // args.eval_group_size
        print(f"Extracting features [multi-trial: "
              f"group_size={args.eval_group_size}, n_groups={n_groups}]...")
        eeg_features_test = extract_eeg_features_multi_trial(
            sub, eeg_model, args.data_path, device,
            channel_indices=channel_indices,
            group_size=args.eval_group_size,
            batch_size=args.batch_size,
            lora_pairs=_lora_pairs,
            time_window=args.eeg_time_window,
            modality=args.modality,
            zero_based_subject_ids=args.zero_based_subject_ids,
            disable_subject_token=args.disable_subject_token,
        )
    else:
        avg_desc = (f"TTA x {args.eval_embed_avg}" if args.eval_embed_avg > 1
                    else "single-pass")
        print(f"Extracting EEG features [{avg_desc}]...")
        eeg_features_test = extract_eeg_features(
            sub, eeg_model, test_loader, device,
            channel_indices=channel_indices,
            eval_embed_avg=args.eval_embed_avg,
            eval_aug_noise_std=args.eval_aug_noise_std,
            lora_pairs=_lora_pairs,
            time_window=args.eeg_time_window,
            zero_based_subject_ids=args.zero_based_subject_ids,
            disable_subject_token=args.disable_subject_token,
            eval_sensor_keep_fraction=args.eval_sensor_keep_fraction,
            eval_sensor_subset_seed=args.eval_sensor_subset_seed,
        )
    print(f"  EEG features: {eeg_features_test.shape}")
    del eeg_model
    torch.cuda.empty_cache()

    # ── Retrieval metrics ─────────────────────────────────────────────────
    TOPK = (1, 3, 5, 10)
    N = img_feats_gt.shape[0]

    # For concat_vae, also build VAE gallery from test dataset
    _vae_gallery = None
    if _is_concat:
        _vae_gallery = getattr(test_dataset, 'img_vae_features', None)

    def _print_metrics(label, fwd, bwd, n):
        _col_w = 12
        print(f"\n{'=' * 52}")
        print(f"RETRIEVAL METRICS  [{label}, N={n}]")
        print("=" * 52)
        _hdr = f"{'':16s}{'EEG->Image':>{_col_w}}{'Image->EEG':>{_col_w}}"
        print(f"  {_hdr}")
        for k in TOPK:
            print(f"  Top-{k:<2d}          :  "
                  f"{fwd[k]:>{_col_w-2}.4f}    {bwd[k]:>{_col_w-2}.4f}")
        print("=" * 52)

    if _is_concat:
        eeg_cls = eeg_features_test[:, :1024]
        eeg_vae = eeg_features_test[:, 1024:]

        # 1) Full 2048: cat(L2(cls_gallery), L2(vae_gallery)) vs cat(L2(eeg_cls), L2(eeg_vae))
        if _vae_gallery is not None:
            gallery_full = torch.cat([
                F.normalize(img_feats_gt.float(), dim=-1),
                F.normalize(_vae_gallery.float(), dim=-1),
            ], dim=-1)
            query_full = torch.cat([
                F.normalize(eeg_cls.float(), dim=-1),
                F.normalize(eeg_vae.float(), dim=-1),
            ], dim=-1)
            fwd_full, bwd_full = compute_retrieval_metrics(
                query_full, gallery_full, topk=TOPK, csls_k=args.csls_k)
            _print_metrics("Full 2048", fwd_full, bwd_full, N)
        else:
            fwd_full, bwd_full = None, None
            print("[WARN] VAE gallery not available — skipping full-2048 retrieval")

        # 2) CLS subspace: first 1024 vs CLS gallery
        fwd_cls, bwd_cls = compute_retrieval_metrics(
            eeg_cls, img_feats_gt, topk=TOPK, csls_k=args.csls_k)
        _print_metrics("CLS 1024", fwd_cls, bwd_cls, N)

        # 3) VAE subspace: last 1024 vs VAE gallery
        if _vae_gallery is not None:
            fwd_vae, bwd_vae = compute_retrieval_metrics(
                eeg_vae, _vae_gallery, topk=TOPK, csls_k=args.csls_k)
            _print_metrics("VAE 1024", fwd_vae, bwd_vae, N)
        else:
            fwd_vae, bwd_vae = None, None

        # Primary metrics = CLS subspace (for early-stopping / comparison)
        enc_fwd, enc_bwd = fwd_cls, bwd_cls
    else:
        enc_fwd, enc_bwd = compute_retrieval_metrics(
            eeg_features_test, img_feats_gt, topk=TOPK, csls_k=args.csls_k)
        _print_metrics("N", enc_fwd, enc_bwd, N)

    # ── 2-Way forced-choice accuracy ──────────────────────────────────────
    twoway_result = None
    if getattr(args, 'twoway_trials', 20) > 0:
        _n_trials = args.twoway_trials
        if _is_concat:
            _2way_q, _2way_g = eeg_cls, img_feats_gt
        else:
            _2way_q, _2way_g = eeg_features_test, img_feats_gt
        tw_fwd_mean, tw_fwd_std, tw_bwd_mean, tw_bwd_std = compute_2way_accuracy(
            _2way_q, _2way_g, n_trials=_n_trials, seed=args.seed,
            csls_k=args.csls_k)
        print(f"\n{'=' * 52}")
        print(f"2-WAY ACCURACY  [N={N}, trials={_n_trials}]")
        print("=" * 52)
        print(f"  EEG->Image:  {tw_fwd_mean:.4f} ± {tw_fwd_std:.4f}  "
              f"(chance=0.5000)")
        print(f"  Image->EEG:  {tw_bwd_mean:.4f} ± {tw_bwd_std:.4f}  "
              f"(chance=0.5000)")
        print("=" * 52)
        twoway_result = (tw_fwd_mean, tw_fwd_std, tw_bwd_mean, tw_bwd_std)

    # ── Save results ──────────────────────────────────────────────────────
    os.makedirs(args.output_dir, exist_ok=True)
    if args.save_feature_tensors:
        feature_path = os.path.join(
            args.output_dir, f'retrieval_features_{sub}.pt'
        )
        torch.save(
            {
                'query_features': eeg_features_test.detach().cpu(),
                'gallery_features': img_feats_gt.detach().cpu(),
                'subject': sub,
                'csls_k': int(args.csls_k),
                'sensor_keep_fraction': float(args.eval_sensor_keep_fraction),
                'sensor_subset_seed': int(args.eval_sensor_subset_seed),
            },
            feature_path,
        )
        print(f"Feature tensors saved to: {feature_path}")
    rows = []
    if _is_concat:
        for k in TOPK:
            row = {
                "k": k,
                "sensor_keep_fraction": args.eval_sensor_keep_fraction,
                "sensor_subset_seed": args.eval_sensor_subset_seed,
            }
            if fwd_full:
                row["full_eeg2img"] = f"{fwd_full[k]:.4f}"
                row["full_img2eeg"] = f"{bwd_full[k]:.4f}"
            row["cls_eeg2img"] = f"{fwd_cls[k]:.4f}"
            row["cls_img2eeg"] = f"{bwd_cls[k]:.4f}"
            if fwd_vae:
                row["vae_eeg2img"] = f"{fwd_vae[k]:.4f}"
                row["vae_img2eeg"] = f"{bwd_vae[k]:.4f}"
            rows.append(row)
    else:
        for k in TOPK:
            rows.append({
                "k": k,
                "sensor_keep_fraction": args.eval_sensor_keep_fraction,
                "sensor_subset_seed": args.eval_sensor_subset_seed,
                "eeg_to_image": f"{enc_fwd[k]:.4f}",
                "image_to_eeg": f"{enc_bwd[k]:.4f}",
            })
    ret_df = pd.DataFrame(rows)
    ret_path = os.path.join(args.output_dir, f'retrieval_metrics_{sub}.csv')
    ret_df.to_csv(ret_path, sep='\t', index=False)
    print(f"\nMetrics saved to: {ret_path}")

    # ── Save 2-Way results ────────────────────────────────────────────────
    if twoway_result is not None:
        tw_fwd_mean, tw_fwd_std, tw_bwd_mean, tw_bwd_std = twoway_result
        twoway_df = pd.DataFrame([{
            "eeg_to_image_mean": f"{tw_fwd_mean:.4f}",
            "eeg_to_image_std":  f"{tw_fwd_std:.4f}",
            "image_to_eeg_mean": f"{tw_bwd_mean:.4f}",
            "image_to_eeg_std":  f"{tw_bwd_std:.4f}",
            "n_trials": _n_trials,
            "chance": "0.5000",
        }])
        twoway_path = os.path.join(args.output_dir, f'2way_accuracy_{sub}.csv')
        twoway_df.to_csv(twoway_path, sep='\t', index=False)
        print(f"2-Way metrics saved: {twoway_path}")

    return enc_fwd, enc_bwd


if __name__ == '__main__':
    main()
