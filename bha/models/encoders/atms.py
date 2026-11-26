import os
from contextlib import nullcontext

import torch
import torch.optim as optim
from torch.nn import CrossEntropyLoss
from torch.nn import functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader

# Note: Set WANDB_API_KEY environment variable before running if using wandb
from itertools import combinations

import clip
import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn
import torchvision.transforms as transforms
import tqdm
from bha.data.things_eeg2 import EEGDataset
from bha.data import tvsd as _tvsd_mode

from einops.layers.torch import Rearrange, Reduce

from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, Dataset
import random
import sys
pass  # Local modules use the installed bha package.
from bha.training.utils import wandb_logger
try:
    from braindecode.models import EEGNetv4, ATCNet, EEGConformer, EEGITNet, ShallowFBCSPNet
except Exception as _braindecode_import_error:
    EEGNetv4 = ATCNet = EEGConformer = EEGITNet = ShallowFBCSPNet = None
    _BRAINDECODE_IMPORT_ERROR = _braindecode_import_error
import csv
from torch import Tensor
import itertools
import math
import re
from bha.models.layers.transformer import Encoder, EncoderLayer
from bha.models.layers.attention import FullAttention, AttentionLayer
from bha.models.layers.embedding import DataEmbedding, DataEmbedding_v2
import numpy as np
from bha.losses.contrastive import ClipLoss, ChunkedClipLoss
import argparse
from torch import nn
from torch.optim import AdamW

class Config:
    def __init__(self, enc_in=63, seq_len=250):
        self.task_name = 'classification'
        self.seq_len = seq_len
        self.pred_len = seq_len
        self.output_attention = False
        self.d_model = 250
        self.embed = 'timeF'
        self.freq = 'h'
        self.dropout = 0.25
        self.factor = 1
        self.n_heads = 4
        self.e_layers = 1
        self.d_ff = 256
        self.activation = 'gelu'
        self.enc_in = enc_in


def _select_eeg_channel_tokens(enc_out: Tensor, num_channels: int) -> Tensor:
    """Return only EEG channel tokens, excluding an optional prepended subject token.

    Both EEG embeddings used below emit either ``C`` channel tokens or a
    prepended subject token followed by those channels (``C + 1`` tokens).  A
    prefix slice of length ``C`` is therefore incorrect in the latter case: it
    retains the subject token and drops the final EEG channel.
    """
    if enc_out.ndim != 3:
        raise ValueError(
            f"Expected encoded EEG tokens with shape [B, N, D], got {tuple(enc_out.shape)}"
        )

    num_tokens = enc_out.size(1)
    if num_tokens == num_channels + 1:
        return enc_out[:, 1:1 + num_channels, :]
    if num_tokens == num_channels:
        return enc_out[:, :num_channels, :]
    raise ValueError(
        "Encoded EEG token count must equal the channel count, optionally plus "
        f"one prepended subject token; got {num_tokens} tokens for {num_channels} channels"
    )

class iTransformer(nn.Module):
    def __init__(self, configs, joint_train=False,  num_subjects=10):
        super(iTransformer, self).__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.output_attention = configs.output_attention
        self.enc_embedding = DataEmbedding(configs.seq_len, configs.d_model, configs.embed, configs.freq, configs.dropout, joint_train=False, num_subjects=num_subjects)
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout, output_attention=configs.output_attention),
                        configs.d_model, configs.n_heads
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )

    def forward(self, x_enc, x_mark_enc, subject_ids=None):
        enc_out = self.enc_embedding(x_enc, x_mark_enc, subject_ids)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        return _select_eeg_channel_tokens(enc_out, self.enc_in)


class iTransformerLegacy(iTransformer):
    """Historical ATM-S token selection kept only for controlled ablations.

    The original implementation sliced the first ``C`` tokens after a subject
    token had been prepended.  It therefore retained the subject token and the
    first ``C-1`` electrodes, dropping the last electrode.  Production models
    should use :class:`iTransformer`; this class exists solely to reproduce and
    attribute the historical reconstruction result.
    """

    def forward(self, x_enc, x_mark_enc, subject_ids=None):
        enc_out = self.enc_embedding(x_enc, x_mark_enc, subject_ids)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        return enc_out[:, :self.enc_in, :]


class iTransformerSubjectAll(iTransformer):
    """Keep one explicit subject/global token and every EEG channel token.

    This is the corrected counterpart to :class:`iTransformerLegacy`: it
    preserves the useful global-token path without silently discarding the
    final electrode.  The downstream spatial encoder must therefore be sized
    for ``C + 1`` tokens.
    """

    def forward(self, x_enc, x_mark_enc, subject_ids=None):
        if subject_ids is None:
            raise ValueError(
                "subject_all requires subject_ids so the global token is prepended"
            )
        enc_out = self.enc_embedding(x_enc, x_mark_enc, subject_ids)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        expected_tokens = self.enc_in + 1
        if enc_out.size(1) != expected_tokens:
            raise RuntimeError(
                "subject_all expected one subject/global token plus every EEG "
                f"channel ({expected_tokens} total), got {enc_out.size(1)}"
            )
        return enc_out

class PatchEmbedding(nn.Module):
    def __init__(self, emb_size=40, num_channels=63):
        super().__init__()
        self.tsconv = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25), stride=(1, 1)),
            nn.AvgPool2d((1, 51), (1, 5)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Conv2d(40, 40, (num_channels, 1), stride=(1, 1)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Dropout(0.5),
        )

        self.projection = nn.Sequential(
            nn.Conv2d(40, emb_size, (1, 1), stride=(1, 1)),  
            Rearrange('b e (h) (w) -> b (h w) e'),
        )

    def forward(self, x: Tensor) -> Tensor:
        # b, _, _, _ = x.shape
        x = x.unsqueeze(1)     
        # print("x", x.shape)   
        x = self.tsconv(x)
        # print("tsconv", x.shape)   
        x = self.projection(x)
        # print("projection", x.shape)  
        return x

class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        res = x
        x = self.fn(x, **kwargs)
        x += res
        return x

class FlattenHead(nn.Sequential):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous().view(x.size(0), -1)
        return x

class Enc_eeg(nn.Sequential):
    def __init__(self, emb_size=40, num_channels=63, **kwargs):
        super().__init__(
            PatchEmbedding(emb_size, num_channels=num_channels),
            FlattenHead()
        )

class Proj_eeg(nn.Sequential):
    """EEG projection head.

    Normal mode (info_bottleneck=False):
        Linear(embedding_dim, proj_dim) → ResidualAdd[GELU+Linear(proj_dim,proj_dim)+Drop] → LayerNorm(proj_dim)
        Output: proj_dim

    Info-bottleneck mode (info_bottleneck=True):
        Linear(embedding_dim, proj_dim) → Linear(proj_dim, clip_dim) → LayerNorm(clip_dim)
        Output: clip_dim (always 1024)
        Two linear layers regardless of proj_dim to keep architecture consistent across all dims.
        The residual MLP is omitted so only the two-linear bottleneck adds parameters.
    """
    def __init__(self, embedding_dim=1440, proj_dim=1024, drop_proj=0.5,
                 info_bottleneck=False, clip_dim=1024):
        if info_bottleneck:
            layers = [
                nn.Linear(embedding_dim, proj_dim),
                nn.Linear(proj_dim, clip_dim),
                nn.LayerNorm(clip_dim),
            ]
        else:
            layers = [
                nn.Linear(embedding_dim, proj_dim),
                ResidualAdd(nn.Sequential(
                    nn.GELU(),
                    nn.Linear(proj_dim, proj_dim),
                    nn.Dropout(drop_proj),
                )),
                nn.LayerNorm(proj_dim),
            ]
        super().__init__(*layers)

class ATMS(nn.Module):    
    def __init__(self, num_channels=63, sequence_length=250, num_subjects=2, num_features=64, num_latents=1024, num_blocks=1,
                 use_softplus_temp=False, info_bottleneck=False, fwd_weight=0.5,
                 legacy_subject_token=False, keep_subject_token=False):
        super(ATMS, self).__init__()
        if legacy_subject_token and keep_subject_token:
            raise ValueError(
                "legacy_subject_token and keep_subject_token are mutually exclusive"
            )
        default_config = Config(enc_in=num_channels, seq_len=sequence_length)
        self.num_channels = num_channels
        if legacy_subject_token:
            encoder_cls = iTransformerLegacy
        elif keep_subject_token:
            encoder_cls = iTransformerSubjectAll
        else:
            encoder_cls = iTransformer
        self.encoder = encoder_cls(default_config)
        self.legacy_subject_token = bool(legacy_subject_token)
        self.keep_subject_token = bool(keep_subject_token)
        self.subject_wise_linear = nn.ModuleList([nn.Linear(default_config.d_model, sequence_length) for _ in range(num_subjects)])
        self.enc_eeg = Enc_eeg(
            num_channels=num_channels + (1 if keep_subject_token else 0)
        )
        self.proj_eeg = Proj_eeg(proj_dim=num_latents, info_bottleneck=info_bottleneck)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.use_softplus_temp = use_softplus_temp
        self.loss_func = ClipLoss(fwd_weight=fwd_weight)       
         
    def get_logit_scale(self):
        if self.use_softplus_temp:
            return F.softplus(self.logit_scale)
        # Default: treat logit_scale as log-temperature (same as Brain-HIVE / CLIP).
        # exp(log(1/0.07)) ≈ 14.3 at init, matching Brain-HIVE's logit_scale.exp().
        return self.logit_scale.exp()

    def forward(self, x, subject_ids, lora_pairs=None):
        x = self.encoder(x, None, subject_ids)
        eeg_embedding = self.enc_eeg(x)
        
        out = self.proj_eeg(eeg_embedding)
        return out  


# ─────────────────────────────────────────────────────────────────────────────
# ATMS_v2: improved EEG encoder
#
# Bottleneck fixes vs. ATMS:
#   B2 — value_embedding: MultiScaleValueEmbedding (REVERTED → Linear).
#          GELU after Conv1d clips ~51% of output energy on bipolar EEG
#          signals, and it is redundant with B4's multi-scale PatchEmbedding.
#          Observed impact: −1.35% val_acc at every epoch vs original ATMS.
#          Keeping original Linear(seq_len, d_model) — same as ATMS baseline.
#   B3 — positional_embedding: sinusoidal (fake sequence order prior)
#          →  learnable per-channel parameter (channel identity embedding).
#          EEG channels are a spatial set, not an ordered sequence.  ✓ kept
#   B4 — PatchEmbedding: single Conv2d(1,40,(1,25)) + aggressive AvgPool
#          + one-step spatial Conv2d(40,40,(C,1))
#          → 4 parallel temporal branches (k=5/15/25/51: ≈20/60/100/204 ms)
#          + AdaptiveAvgPool to 36 bins (finer ERP resolution)
#          + two-step progressive spatial compression (local 9-ch → global). ✓
#   B5 — Dropout: 0.5 (PatchEmbedding) → 0.5 (kept; 0.2 causes overfitting);
#          0.5 (Proj_eeg) → 0.3.                                              ✓
#
# Output shape is identical to ATMS: [B, 1024]. Proj_eeg and all downstream
# components (prior, evaluate.py) are fully compatible without modification.
# ─────────────────────────────────────────────────────────────────────────────

class iTransformer_v2(nn.Module):
    """iTransformer using DataEmbedding_v2 (multi-scale value + learnable channel embed)."""

    def __init__(self, configs, num_subjects: int = 10):
        super().__init__()
        self.enc_in = configs.enc_in
        self.enc_embedding = DataEmbedding_v2(
            seq_len=configs.seq_len,
            d_model=configs.d_model,
            num_channels=configs.enc_in,
            dropout=configs.dropout,
            num_subjects=num_subjects,
        )
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor,
                                      attention_dropout=configs.dropout,
                                      output_attention=configs.output_attention),
                        configs.d_model, configs.n_heads,
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                ) for _ in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model),
        )

    def forward(self, x_enc, x_mark_enc, subject_ids=None):
        enc_out = self.enc_embedding(x_enc, x_mark_enc, subject_ids)
        enc_out, _ = self.encoder(enc_out, attn_mask=None)
        return _select_eeg_channel_tokens(enc_out, self.enc_in)


class PatchEmbedding_v2(nn.Module):
    """Multi-scale temporal + progressive spatial EEG patch embedding.

    Changes from PatchEmbedding:
    - 4 parallel temporal Conv2d branches (k=5/15/25/51: ≈20/60/100/204 ms)
      instead of a single (1,25) kernel; all zero-padded to preserve T=250.
    - AdaptiveAvgPool2d to _T_BINS=36 temporal bins, replacing the aggressive
      AvgPool2d((1,51),(1,5)) that blurred over 204 ms windows.
    - Two-step progressive spatial compression:
        spatial1 Conv2d(64,64,(9,1))   — local 9-channel neighbourhood mixing
        spatial2 Conv2d(64,40,(C',1))  — global collapse to 1 spatial output
      instead of a single Conv2d(40,40,(C,1)) with no intermediate representations.
    - Dropout: kept at 0.5 (same as original PatchEmbedding).
        Reducing below 0.4 causes severe overfitting on THINGS-EEG2 (~36 train
        samples per class): val_acc peaks at epoch 7 then collapses to 0.06 by
        epoch 35 (train/val ratio 2.6×) when dropout is set to 0.2.

    Output: [B, T_bins, emb_size] → after FlattenHead → [B, 1440]  (same as v1,
    so Proj_eeg(embedding_dim=1440) is reused without modification).
    """

    _T_BINS    = 36   # temporal bins (40 ch × 36 bins = 1440, same as original)
    _BRANCH_CH = 16   # output channels per temporal branch (4 × 16 = 64 total)

    def __init__(self, emb_size: int = 40, num_channels: int = 63):
        super().__init__()
        assert num_channels >= 9, (
            f"PatchEmbedding_v2 requires num_channels ≥ 9 (got {num_channels})"
        )
        total_br_ch = self._BRANCH_CH * 4   # 64
        mid_ch = num_channels - 8           # after spatial1 (9,1) without padding

        # 4 parallel temporal branches, zero-padded to keep T unchanged
        self.temporal_branches = nn.ModuleList([
            nn.Conv2d(1, self._BRANCH_CH, (1, k), padding=(0, k // 2), bias=False)
            for k in [5, 15, 25, 51]
        ])
        self.temporal_norm = nn.Sequential(
            nn.BatchNorm2d(total_br_ch),
            nn.ELU(),
        )
        # Fix temporal dim to _T_BINS; keep spatial dim at num_channels
        self.temporal_pool = nn.AdaptiveAvgPool2d((num_channels, self._T_BINS))

        # Step 1: local spatial mixing over 9 adjacent channels
        self.spatial1 = nn.Sequential(
            nn.Conv2d(total_br_ch, total_br_ch, (9, 1), bias=False),
            nn.BatchNorm2d(total_br_ch),
            nn.ELU(),
        )
        # Step 2: global spatial collapse — kernel height = mid_ch (num_channels - 8)
        self.spatial2 = nn.Sequential(
            nn.Conv2d(total_br_ch, emb_size, (mid_ch, 1), bias=False),
            nn.BatchNorm2d(emb_size),
            nn.ELU(),
        )
        self.drop = nn.Dropout(0.5)
        self.projection = nn.Sequential(
            nn.Conv2d(emb_size, emb_size, (1, 1)),
            Rearrange('b e (h) (w) -> b (h w) e'),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x.unsqueeze(1)                                           # [B, 1, C, T]
        if _tvsd_mode.is_tvsd():
            # TVSD (960/1024 channels): exact sensor-row-chunked temporal stage
            # with analytic BN backward and a single running-stat update
            # (tvsd_memory.py).  THINGS-EEG/MEG keep the original path below.
            from bha.models.encoders.tvsd_memory import chunked_temporal_stage
            x = chunked_temporal_stage(self, x)                       # [B, 64, C, T_bins]
        else:
            branches = [br(x) for br in self.temporal_branches]      # each [B, 16, C, T]
            x = self.temporal_norm(torch.cat(branches, dim=1))        # [B, 64, C, T]
            x = self.temporal_pool(x)                                 # [B, 64, C, T_bins]
        x = self.spatial1(x)                                          # [B, 64, C-8, T_bins]
        x = self.spatial2(x)                                          # [B, 40, 1, T_bins]
        x = self.drop(x)
        return self.projection(x)                                      # [B, T_bins, 40]


class Enc_eeg_v2(nn.Sequential):
    def __init__(self, emb_size: int = 40, num_channels: int = 63, **kwargs):
        super().__init__(
            PatchEmbedding_v2(emb_size, num_channels=num_channels),
            FlattenHead(),
        )


class Proj_eeg_v2(nn.Sequential):
    """Proj_eeg_v2: same info_bottleneck logic as Proj_eeg, with reduced Dropout (0.5→0.3)."""

    def __init__(self, embedding_dim: int = 1440, proj_dim: int = 1024,
                 drop_proj: float = 0.3, info_bottleneck: bool = False,
                 clip_dim: int = 1024):
        if info_bottleneck:
            layers = [
                nn.Linear(embedding_dim, proj_dim),
                nn.Linear(proj_dim, clip_dim),
                nn.LayerNorm(clip_dim),
            ]
        else:
            layers = [
                nn.Linear(embedding_dim, proj_dim),
                ResidualAdd(nn.Sequential(
                    nn.GELU(),
                    nn.Linear(proj_dim, proj_dim),
                    nn.Dropout(drop_proj),
                )),
                nn.LayerNorm(proj_dim),
            ]
        super().__init__(*layers)


class ATMS_v2(nn.Module):
    """Improved ATMS encoder (Bottleneck fixes B2–B5).

    Architecture is identical to ATMS (iTransformer → PatchEmbedding → Proj_eeg)
    but with improved sub-components; the output shape [B, num_latents] and the
    external interface (forward signature, loss_func, logit_scale, get_logit_scale)
    are fully compatible with the original ATMS.
    """

    def __init__(self, num_channels: int = 63, sequence_length: int = 250,
                 num_subjects: int = 10, num_latents: int = 1024,
                 use_softplus_temp: bool = False, info_bottleneck: bool = False,
                 fwd_weight: float = 0.5):
        super().__init__()
        default_config = Config(enc_in=num_channels, seq_len=sequence_length)
        self.num_channels = num_channels

        self.encoder  = iTransformer_v2(default_config, num_subjects=num_subjects)
        self.enc_eeg  = Enc_eeg_v2(num_channels=num_channels)
        self.proj_eeg = Proj_eeg_v2(
            embedding_dim=PatchEmbedding_v2._T_BINS * 40,   # 36 × 40 = 1440
            proj_dim=num_latents,
            info_bottleneck=info_bottleneck,
        )
        self.logit_scale      = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.use_softplus_temp = use_softplus_temp
        self.loss_func         = ClipLoss(fwd_weight=fwd_weight)

    def get_logit_scale(self):
        if self.use_softplus_temp:
            return F.softplus(self.logit_scale)
        return self.logit_scale.exp()

    def forward(self, x, subject_ids, lora_pairs=None):
        x             = self.encoder(x, None, subject_ids)
        eeg_embedding = self.enc_eeg(x)
        return self.proj_eeg(eeg_embedding)


def extract_id_from_string(s):
    match = re.search(r'\d+$', s)
    if match:
        return int(match.group())
    return None

def train_model(sub, eeg_model, dataloader, optimizer, device, text_features_all, img_features_all, config):
    eeg_model.train()
    text_features_all = text_features_all.to(device).float() # (n_cls, d)
    img_features_all = (img_features_all[::10]).to(device).float()
    total_loss = 0
    correct = 0
    total = 0
    alpha=0.90
    features_list = []  # List to store features
    save_features= True
    mse_loss_fn = nn.MSELoss()
    for batch_idx, batch in enumerate(dataloader):
        eeg_data, labels, text, text_features, img, img_features = batch[:6]
        eeg_data = eeg_data.to(device)
        text_features = text_features.to(device).float()
        img_features = img_features.to(device).float()
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        batch_size = eeg_data.size(0)  # Assume the first element is the data tensor
        subject_id = extract_id_from_string(sub)
        # eeg_data = eeg_data.permute(0, 2, 1)
        subject_ids = torch.full((batch_size,), subject_id, dtype=torch.long).to(device)
        # if not config.insubject:
        #     subject_ids = torch.full((batch_size,), -1, dtype=torch.long).to(device)     
        eeg_features = eeg_model(eeg_data, subject_ids).float()

        
        features_list.append(eeg_features)
        logit_scale = eeg_model.logit_scale
        
        img_loss = eeg_model.loss_func(eeg_features, img_features, logit_scale)
        text_loss = eeg_model.loss_func(eeg_features, text_features, logit_scale)
        # loss = img_loss + text_loss
        # print("text_loss", text_loss)
        # print("img_loss", img_loss)
        regress_loss =  mse_loss_fn(eeg_features, img_features)
        loss = (alpha * regress_loss *10 + (1 - alpha) * img_loss*10)
        loss.backward()

        optimizer.step()
        total_loss += loss.item()
        
        # logits = logit_scale * eeg_features @ text_features_all.T # (n_batch, n_cls)
        # Compute corresponding logits
        logits_img = logit_scale * eeg_features @ img_features_all.T
        # logits_text = logit_scale * eeg_features @ text_features_all.T
        # logits_single = (logits_text + logits_img) / 2.0        
        # logits_text = logit_scale * eeg_features @ text_features_all.T
        logits_single = logits_img
        predicted = torch.argmax(logits_single, dim=1) # (n_batch, ) ∈ {0, 1, ..., n_cls-1}

        batch_size = predicted.shape[0]
        total += batch_size
        correct += (predicted == labels).sum().item()
        del eeg_data, eeg_features, img_features
    average_loss = total_loss / (batch_idx+1)
    accuracy = correct / total
    return average_loss, accuracy, torch.cat(features_list, dim=0)

def evaluate_model(sub, eeg_model, dataloader, device, text_features_all, img_features_all, k, config):
    eeg_model.eval()

    text_features_all = text_features_all.to(device).float()
    img_features_all = img_features_all.to(device).float()
    total_loss = 0
    correct = 0
    total = 0
    alpha = 0.99
    top5_correct = 0
    top5_correct_count = 0
    all_labels = set(range(text_features_all.size(0)))
    top5_acc = 0
    mse_loss_fn = nn.MSELoss()
    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            eeg_data, labels, text, text_features, img, img_features = batch[:6]
            eeg_data = eeg_data.to(device)
            text_features = text_features.to(device).float()
            labels = labels.to(device)
            img_features = img_features.to(device).float()
            
            batch_size = eeg_data.size(0)  # Assume the first element is the data tensor
            subject_id = extract_id_from_string(sub)
            # eeg_data = eeg_data.permute(0, 2, 1)
            subject_ids = torch.full((batch_size,), subject_id, dtype=torch.long).to(device)
            # if not config.insubject:
            #     subject_ids = torch.full((batch_size,), -1, dtype=torch.long).to(device)          
            eeg_features = eeg_model(eeg_data, subject_ids)

        
            logit_scale = eeg_model.logit_scale 
            # print(eeg_features.type, text_features.type, img_features.type)
            img_loss = eeg_model.loss_func(eeg_features, img_features, logit_scale)
            text_loss = eeg_model.loss_func(eeg_features, text_features, logit_scale)
            regress_loss =  mse_loss_fn(eeg_features, img_features)
            loss = (alpha * regress_loss *10 + (1 - alpha) * img_loss*10)
                
            total_loss += loss.item()
            
            for idx, label in enumerate(labels):
                # First select k-1 classes excluding the correct class
                possible_classes = list(all_labels - {label.item()})
                selected_classes = random.sample(possible_classes, k-1) + [label.item()]
                selected_img_features = img_features_all[selected_classes]
                selected_text_features = text_features_all[selected_classes]
                
                if k==200:
                    # Compute corresponding logits
                    logits_img = logit_scale * eeg_features[idx] @ selected_img_features.T
                    logits_single = logits_img
                    # print("logits_single", logits_single.shape)
                    # Get predicted class
                    # predicted_label = selected_classes[torch.argmax(logits_single).item()]
                    predicted_label = selected_classes[torch.argmax(logits_single).item()] # (n_batch, ) ∈ {0, 1, ..., n_cls-1}
                    if predicted_label == label.item():
                        # print("predicted_label", predicted_label)
                        correct += 1
                    
                    # logits_single is the model output, assumed to be shape (n_batch, n_classes)
                    # label is the true label, shape (n_batch,)
                    # Get top-5 predicted indices
                    # print("logits_single", logits_single)
                    _, top5_indices = torch.topk(logits_single, 5, largest =True)
                                                           
                    # Check if true label is in top-5 predictions
                    if label.item() in [selected_classes[i] for i in top5_indices.tolist()]:                
                        top5_correct_count+=1                                
                    total += 1
                elif k == 50 or k == 100:
                    # For k=50 or 100, select k classes for evaluation
                    selected_classes = random.sample(possible_classes, k-1) + [label.item()]

                    logits_img = logit_scale * eeg_features[idx] @ selected_img_features.T
                    logits_single = logits_img
                    
                    predicted_label = selected_classes[torch.argmax(logits_single).item()]
                    if predicted_label == label.item():
                        correct += 1
                    _, top5_indices = torch.topk(logits_single, 5, largest =True)
                                                           
                    # Check if true label is in top-5 predictions
                    if label.item() in [selected_classes[i] for i in top5_indices.tolist()]:                
                        top5_correct_count+=1                                
                    total += 1
                elif k==2 or k==4 or k==10:
                    selected_classes = random.sample(possible_classes, k-1) + [label.item()]
                    # Compute corresponding logits
                    logits_img = logit_scale * eeg_features[idx] @ selected_img_features.T
                    # logits_text = logit_scale * eeg_features[idx] @ selected_text_features.T
                    # logits_single = (logits_text + logits_img) / 2.0
                    logits_single = logits_img
                    # print("logits_single", logits_single.shape)
                    # Get predicted class
                    # predicted_label = selected_classes[torch.argmax(logits_single).item()]
                    predicted_label = selected_classes[torch.argmax(logits_single).item()] # (n_batch, ) ∈ {0, 1, ..., n_cls-1}
                    if predicted_label == label.item():
                        correct += 1
                    total += 1
                else:
                    print("Error.")
            del eeg_data, eeg_features, img_features
    average_loss = total_loss / (batch_idx+1)
    accuracy = correct / total
    top5_acc = top5_correct_count / total
    return average_loss, accuracy, top5_acc

def main_train_loop(sub, current_time, eeg_model, train_dataloader, test_dataloader, optimizer, device, text_features_train_all, text_features_test_all, img_features_train_all, img_features_test_all, config, logger=None):
    logger = wandb_logger(config) if logger else None
    logger.watch(eeg_model,logger) 
    train_losses, train_accuracies = [], []
    test_losses, test_accuracies = [], []
    v2_accs = []
    v4_accs = []
    v10_accs = []

    best_accuracy = 0.0
    best_model_weights = None
    best_epoch_info = {}
    results = []  # List to store results for each epoch
    
    for epoch in range(config.epochs):
        # Train the model
        train_loss, train_accuracy, features_tensor = train_model(sub, eeg_model, train_dataloader, optimizer, device, text_features_train_all, img_features_train_all, config=config)
        if (epoch +1) % 5 == 0:                    
            # Save the model every 5 epochs                  
            if config.insubject==True:       
                os.makedirs(f"./models/contrast/{config.encoder_type}/{sub}/{current_time}", exist_ok=True)             
                file_path = f"./models/contrast/{config.encoder_type}/{sub}/{current_time}/{epoch+1}.pth"
                torch.save(eeg_model.state_dict(), file_path)            
            else:                
                os.makedirs(f"./models/contrast/across/{config.encoder_type}/{current_time}", exist_ok=True)             
                file_path = f"./models/contrast/across/{config.encoder_type}/{current_time}/{epoch+1}.pth"
                torch.save(eeg_model.state_dict(), file_path)
            print(f"Model saved in {file_path}!")
        train_losses.append(train_loss)
        train_accuracies.append(train_accuracy)


        # Evaluate the model
        test_loss, test_accuracy, top5_acc = evaluate_model(sub, eeg_model, test_dataloader, device, text_features_test_all, img_features_test_all,k=200, config=config)
        _, v2_acc, _ = evaluate_model(sub, eeg_model, test_dataloader, device, text_features_test_all, img_features_test_all, k = 2, config=config)
        _, v4_acc, _ = evaluate_model(sub, eeg_model, test_dataloader, device, text_features_test_all, img_features_test_all, k = 4, config=config)
        _, v10_acc, _ = evaluate_model(sub, eeg_model, test_dataloader, device, text_features_test_all, img_features_test_all, k = 10, config=config)
        _, v50_acc, v50_top5_acc = evaluate_model(sub, eeg_model, test_dataloader, device, text_features_test_all, img_features_test_all,  k=50, config=config)
        _, v100_acc, v100_top5_acc = evaluate_model(sub, eeg_model, test_dataloader, device, text_features_test_all, img_features_test_all,  k=100, config=config)
        test_losses.append(test_loss)
        test_accuracies.append(test_accuracy)
        v2_accs.append(v2_acc)
        v4_accs.append(v4_acc)
        v10_accs.append(v10_acc)
        
        # Append results for this epoch
        epoch_results = {
        "epoch": epoch + 1,
        # "train_loss": train_loss,
        # "train_accuracy": train_accuracy,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "v2_acc": v2_acc,
        "v4_acc": v4_acc,
        "v10_acc": v10_acc,
        "top5_acc":top5_acc,
        "v50_acc": v50_acc,
        "v100_acc": v100_acc,
        "v50_top5_acc":v50_top5_acc,
        "v100_top5_acc": v100_top5_acc
        }

        results.append(epoch_results)
        # If the test accuracy of the current epoch is the best, save the model and related information
        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy
            # best_model_weights = model.state_dict().copy()
            
            best_epoch_info = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "test_loss": test_loss,
                "test_accuracy": test_accuracy,
                "v2_acc":v2_acc,
                "v4_acc":v4_acc,
                "v10_acc":v10_acc
            }
        logger.log({
            "Train Loss": train_loss,
            "Train Accuracy": train_accuracy,
            "Test Loss": test_loss,
            "Test Accuracy": test_accuracy,
            "v2 Accuracy": v2_acc,
            "v4 Accuracy": v4_acc,
            "v10 Accuracy": v10_acc,
            "Epoch": epoch
        })

        print(f"Epoch {epoch + 1}/{config.epochs} - Train Loss: {train_loss:.4f}, Train Accuracy: {train_accuracy:.4f}, Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}, Top5 Accuracy: {top5_acc:.4f}")
        print(f"Epoch {epoch + 1}/{config.epochs} - v2 Accuracy:{v2_acc} - v4 Accuracy:{v4_acc} - v10 Accuracy:{v10_acc} - v50 Accuracy:{v50_acc} - v100 Accuracy:{v100_acc}")
  
    # # Load best model weights
    # model.load_state_dict(best_model_weights)

    # # # Save best model
    # torch.save(model.state_dict(), '{train_pos_img_text}.pth')

    # Create 5 subplots
    fig, axs = plt.subplots(3, 2, figsize=(10, 15))

    # Loss plot
    axs[0, 0].plot(train_losses, label='Train Loss')
    axs[0, 0].plot(test_losses, label='Test Loss')
    axs[0, 0].legend()
    axs[0, 0].set_title("Loss Curve")

    # Overall accuracy plot
    axs[0, 1].plot(train_accuracies, label='Train Accuracy')
    axs[0, 1].plot(test_accuracies, label='Test Accuracy')
    axs[0, 1].legend()
    axs[0, 1].set_title("Accuracy Curve")

    # The following are the three new plots you added, assuming you have calculated the corresponding accuracies
    # 2-class accuracy plot
    axs[1, 0].plot(v2_accs, label='2-class Accuracy')
    axs[1, 0].legend()
    axs[1, 0].set_title("2-Class Accuracy Curve")

    # 4-class accuracy plot
    axs[1, 1].plot(v4_accs, label='4-class Accuracy')
    axs[1, 1].legend()
    axs[1, 1].set_title("4-Class Accuracy Curve")

    # 10-class accuracy plot
    axs[2, 0].plot(v10_accs, label='10-class Accuracy')
    axs[2, 0].legend()
    axs[2, 0].set_title("10-Class Accuracy Curve")

    # Construct the string information you want to annotate
    info_text = (f"Best Model Info (from Epoch {best_epoch_info['epoch']}):\n"
                f"Train Loss: {best_epoch_info['train_loss']:.4f}\n"
                f"Train Accuracy: {best_epoch_info['train_accuracy']:.4f}\n"
                f"Test Loss: {best_epoch_info['test_loss']:.4f}\n"
                f"Test Accuracy: {best_epoch_info['test_accuracy']:.4f}\n"
                f"v2_acc:{best_epoch_info['v2_acc']:.4f}\n"
                f"v4_acc:{best_epoch_info['v4_acc']:.4f}\n"
                f"v10_acc:{best_epoch_info['v10_acc']:.4f}")

    axs[2, 1].axis('off')  
    axs[2, 1].text(0.5, 0.5, info_text, fontsize=10, ha='center', va='center', transform=axs[2, 1].transAxes)

    plt.tight_layout()

    # Add main title
    plt.suptitle('pos_img_text', fontsize=16, y=1.05)
    plt.savefig('pos_img_text')
    logger.finish()
    return results

import datetime

def main():
    # Use argparse to parse the command-line arguments
    parser = argparse.ArgumentParser(description='EEG Transformer Training Script')
    parser.add_argument('--data_path', type=str, default="/root/autodl-tmp/THINGS/Preprocessed_data_250Hz", help='Path to the EEG dataset')
    parser.add_argument('--output_dir', type=str, default='./outputs/contrast', help='Directory to save output results')    
    parser.add_argument('--project', type=str, default="train_pos_img_text_rep", help='WandB project name')
    parser.add_argument('--entity', type=str, default="sustech_rethinkingbci", help='WandB entity name')
    parser.add_argument('--name', type=str, default="lr=3e-4_img_pos_pro_eeg", help='Experiment name')
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=40, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--logger', type=bool, default=True, help='Enable WandB logging')
    parser.add_argument('--gpu', type=str, default='cuda:0', help='GPU device to use')
    parser.add_argument('--device', type=str, choices=['cpu', 'gpu'], default='gpu', help='Device to run on (cpu or gpu)')    
    parser.add_argument('--insubject', type=bool, default=True, help='In-subject mode or cross-subject mode')
    parser.add_argument('--encoder_type', type=str, default='ATMS', help='Encoder type')
    parser.add_argument('--subjects', nargs='+', default=['sub-01', 'sub-02', 'sub-03', 'sub-04', 'sub-05', 'sub-06', 'sub-07', 'sub-08', 'sub-09', 'sub-10'], help='List of subject IDs (default: sub-01 to sub-10)')    
    args = parser.parse_args()

    # Set device based on the argument
    if args.device == 'gpu' and torch.cuda.is_available():
        device = torch.device(args.gpu)
    else:
        device = torch.device('cpu')

    subjects = args.subjects        
    current_time = datetime.datetime.now().strftime("%m-%d_%H-%M")

    for sub in subjects:
        eeg_model = globals()[args.encoder_type]()
        eeg_model.to(device)

        optimizer = AdamW(itertools.chain(eeg_model.parameters()), lr=args.lr)

        if args.insubject:
            train_dataset = EEGDataset(args.data_path, subjects=[sub], train=True)
            test_dataset = EEGDataset(args.data_path, subjects=[sub], train=False)
        else:
            train_dataset = EEGDataset(args.data_path, exclude_subject=sub, subjects=subjects, train=True)
            test_dataset = EEGDataset(args.data_path, exclude_subject=sub, subjects=subjects, train=False)

        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
        test_loader = DataLoader(test_dataset, batch_size=1, shuffle=True, num_workers=0, drop_last=True)

        text_features_train_all = train_dataset.text_features
        text_features_test_all = test_dataset.text_features
        img_features_train_all = train_dataset.img_features
        img_features_test_all = test_dataset.img_features

        results = main_train_loop(sub, current_time, eeg_model, train_loader, test_loader, optimizer, device, 
                                  text_features_train_all, text_features_test_all, img_features_train_all, img_features_test_all, config=args, logger=args.logger)


        # Save results to a CSV file
        results_dir = os.path.join(args.output_dir, args.encoder_type, sub, current_time)
        os.makedirs(results_dir, exist_ok=True)

        if args.insubject:
            results_file = f"{results_dir}/{args.encoder_type}_{sub}.csv"
        else:
            results_file = f"{results_dir}/{args.encoder_type}_cross_exclude_{sub}.csv"

        with open(results_file, 'w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
            print(f'Results saved to {results_file}')

                
# ─────────────────────────────────────────────────────────────────────────────
# PatchTokenProjector — enriches the image training target with patch detail
# ─────────────────────────────────────────────────────────────────────────────
#
# Three pooling modes with corresponding projector architectures:
#
#   'mean'       — legacy: mean-pool → (B, D).  Simple but discards spatial
#                  structure; mean-pooled patches ≈ CLS (redundant).
#
#   'multi_stat' — concat(mean, std, max) → (B, 3D).  Preserves distributional
#                  shape.  std captures texture/contrast diversity,
#                  max captures salient features.  No extra ViT passes.
#
#   'full_seq'   — keep all N patch tokens → (B, N, D).  CLS cross-attends
#                  into patches to selectively extract complementary info.
#                  Highest capacity but larger cache files.
# ─────────────────────────────────────────────────────────────────────────────


def build_patch_projector(pool_mode: str = 'mean',
                          patch_dim: int = 1280,
                          out_dim: int = 1024,
                          cls_dim: int = 1024,
                          **kwargs) -> 'PatchTokenProjector':
    """Factory: create the right projector variant for the pooling mode.

    Args:
        cls_dim: dimension of the input CLS tokens.  When cls_dim != out_dim
                 (bottleneck experiments) a learned projection is added inside
                 the projector so CLS and patch features share the same space.
    """
    if pool_mode == 'multi_stat':
        return MultiStatPatchProjector(patch_dim=patch_dim, out_dim=out_dim,
                                       cls_dim=cls_dim, **kwargs)
    elif pool_mode == 'full_seq':
        return CrossAttnPatchProjector(patch_dim=patch_dim, out_dim=out_dim,
                                       cls_dim=cls_dim, **kwargs)
    else:
        return PatchTokenProjector(patch_dim=patch_dim, out_dim=out_dim,
                                   cls_dim=cls_dim, **kwargs)


class PatchTokenProjector(nn.Module):
    """Fuses mean-pooled ViT patch tokens with the CLS image feature.

    The CLS token is used directly without any learned transformation —
    it already captures global semantics from CLIP's image encoder.
    Only the patch tokens are projected, adding spatial/texture detail
    that CLS alone does not contain.

    Architecture:
        1. patch_proj  : Linear(patch_dim → out_dim, no bias)
        2. early fusion: x = cls_tokens + patch_proj(patch_tokens)
        3. residual MLP: x = LayerNorm(BaseMLP(x) + x)
        4. L2 normalise: return F.normalize(x, dim=-1)

    Args:
        patch_dim:   input dimension of the mean-pooled patch tokens.
                     ViT-H/14 → 1280,  ViT-L/14 → 1024,  ViT-B/16 → 768.
        out_dim:     output dimension (default 1024). Must equal cls_dim.
        hidden_dim:  intermediate width of the residual MLP (default: out_dim).
        cls_dim:     kept for API compatibility; not used internally.
    """

    pool_mode = 'mean'

    def __init__(self, patch_dim: int = 1280, out_dim: int = 1024,
                 hidden_dim: int = None, cls_dim: int = 1024):
        super().__init__()
        hidden = hidden_dim or out_dim
        self.patch_dim  = patch_dim
        self.out_dim    = out_dim
        self.patch_proj = nn.Linear(patch_dim, out_dim, bias=False)
        self.mlp_w1 = nn.Linear(out_dim, hidden, bias=False)
        self.mlp_w2 = nn.Linear(hidden, out_dim, bias=False)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, cls_tokens: torch.Tensor,
                patch_tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            cls_tokens:   (B, out_dim) — raw CLS features, used unchanged.
            patch_tokens: (B, patch_dim) — mean-pooled patch tokens.
        Returns:
            (B, out_dim) — L2-normalised fused feature.
        """
        p = self.patch_proj(patch_tokens)   # (B, out_dim)
        x = cls_tokens + p
        x = self.norm(self.mlp_w2(F.gelu(self.mlp_w1(x))) + x)
        return F.normalize(x, dim=-1)


class MultiStatPatchProjector(nn.Module):
    """Fuses multi-statistic pooled patch tokens (mean|std|max) with CLS.

    Instead of mean-pooling alone, the extraction preserves three statistics
    per patch dimension:
        mean — global content summary (similar to CLS)
        std  — texture / contrast diversity (NOT in CLS)
        max  — most salient activations (NOT in CLS)

    The concatenated 3*D vector is projected down, gated against the raw CLS,
    and fused via a residual MLP.  The CLS token is used directly without
    any learned transformation — it already encodes global semantics from CLIP.
    The learned gate amplifies complementary std/max patch signals.

    Input: patch_tokens shape = (B, 3*patch_dim).

    Args:
        cls_dim:  kept for API compatibility; not used internally.
                  out_dim must equal cls_dim (both 1024 for CLIP ViT-H/14).
    """

    pool_mode = 'multi_stat'

    def __init__(self, patch_dim: int = 1280, out_dim: int = 1024,
                 hidden_dim: int = None, cls_dim: int = 1024):
        super().__init__()
        hidden = hidden_dim or out_dim
        self.patch_dim = patch_dim
        self.out_dim   = out_dim
        self.stat_proj = nn.Linear(3 * patch_dim, out_dim, bias=False)
        self.gate = nn.Sequential(
            nn.Linear(2 * out_dim, out_dim),
            nn.Sigmoid(),
        )
        self.mlp_w1 = nn.Linear(out_dim, hidden, bias=False)
        self.mlp_w2 = nn.Linear(hidden, out_dim, bias=False)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, cls_tokens: torch.Tensor,
                patch_tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            cls_tokens:   (B, out_dim) — raw CLS features, used unchanged.
            patch_tokens: (B, 3*patch_dim) — concat(mean, std, max).
        """
        p = self.stat_proj(patch_tokens)                      # (B, out_dim)
        g = self.gate(torch.cat([cls_tokens, p], dim=-1))    # (B, out_dim)
        x = cls_tokens + g * p
        x = self.norm(self.mlp_w2(F.gelu(self.mlp_w1(x))) + x)
        return F.normalize(x, dim=-1)


class CrossAttnPatchProjector(nn.Module):
    """Fuses full-sequence patch tokens with CLS via flatten + MLP.

    Two-stage dimensionality reduction to keep parameters tractable:
        1. Per-token projection: Linear(patch_dim → bottleneck)  (shared across tokens)
        2. Flatten: (B, N_patches * bottleneck)
        3. MLP down to out_dim
        4. Gate against raw CLS + residual MLP + LN + L2 norm

    For ViT-H/14 with bottleneck=64: 256*64 = 16,384 → MLP → 1024.
    Total params ~17M (vs 335M for naive flatten, vs cross-attn that underfits).

    The CLS token is used directly without any learned transformation —
    it already encodes global semantics from CLIP's image encoder.

    Input: patch_tokens shape = (B, N_patches, patch_dim).

    Args:
        cls_dim:  kept for API compatibility; not used internally.
                  out_dim must equal cls_dim (both 1024 for CLIP ViT-H/14).
    """

    pool_mode = 'full_seq'

    def __init__(self, patch_dim: int = 1280, out_dim: int = 1024,
                 hidden_dim: int = None, bottleneck: int = 64,
                 n_patches: int = 256, cls_dim: int = 1024, **kwargs):
        super().__init__()
        hidden = hidden_dim or out_dim
        self.patch_dim  = patch_dim
        self.out_dim    = out_dim
        self.bottleneck = bottleneck
        self.n_patches  = n_patches
        flat_dim = n_patches * bottleneck  # 256 * 64 = 16384

        self.token_proj = nn.Linear(patch_dim, bottleneck, bias=False)
        self.flat_proj  = nn.Linear(flat_dim, out_dim, bias=False)
        self.flat_norm  = nn.LayerNorm(out_dim)
        self.gate = nn.Sequential(
            nn.Linear(2 * out_dim, out_dim),
            nn.Sigmoid(),
        )
        self.mlp_w1 = nn.Linear(out_dim, hidden, bias=False)
        self.mlp_w2 = nn.Linear(hidden, out_dim, bias=False)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, cls_tokens: torch.Tensor,
                patch_tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            cls_tokens:   (B, out_dim) — raw CLS features, used unchanged.
            patch_tokens: (B, N_patches, patch_dim)
        """
        B = cls_tokens.shape[0]
        t = self.token_proj(patch_tokens)                          # (B, N, bottleneck)
        flat = self.flat_norm(self.flat_proj(t.reshape(B, -1)))   # (B, out_dim)
        g = self.gate(torch.cat([cls_tokens, flat], dim=-1))
        x = cls_tokens + g * flat
        x = self.norm(self.mlp_w2(F.gelu(self.mlp_w1(x))) + x)
        return F.normalize(x, dim=-1)


# ─────────────────────────────────────────────────────────────────────────────
# VAELatentProjector — fuses flattened SDXL VAE latent (4×64×64 = 16384-d)
# with the CLS token, following the same gate + residual MLP pattern as
# MultiStatPatchProjector.
# ─────────────────────────────────────────────────────────────────────────────

class VAELatentProjector(nn.Module):
    """Fuses flattened SDXL VAE latent features with the CLS token.

    The VAE latent (4×64×64 = 16384-d) captures low-level pixel structure
    that neither CLS nor ViT patch tokens preserve — fine textures, exact
    colour distributions, and spatial layout at pixel resolution.

    Architecture mirrors MultiStatPatchProjector:
        1. vae_proj:   Linear(16384 → out_dim, no bias)
        2. gate:       Sigmoid(Linear(2*out_dim → out_dim))
        3. fusion:     x = cls + gate * vae_proj
        4. res MLP:    x = LayerNorm(MLP(x) + x)
        5. L2 norm
    """

    def __init__(self, vae_dim: int = 16384, out_dim: int = 1024,
                 hidden_dim: int = None, cls_dim: int = 1024):
        super().__init__()
        hidden = hidden_dim or out_dim
        self.vae_dim = vae_dim
        self.out_dim = out_dim
        self.vae_proj = nn.Linear(vae_dim, out_dim, bias=False)
        self.gate = nn.Sequential(
            nn.Linear(2 * out_dim, out_dim),
            nn.Sigmoid(),
        )
        self.mlp_w1 = nn.Linear(out_dim, hidden, bias=False)
        self.mlp_w2 = nn.Linear(hidden, out_dim, bias=False)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, cls_tokens: torch.Tensor,
                vae_tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            cls_tokens: (B, out_dim) — CLS features.
            vae_tokens: (B, vae_dim) — flattened VAE latent (4*64*64).
        Returns:
            (B, out_dim) — L2-normalised fused feature.
        """
        v = self.vae_proj(vae_tokens)                          # (B, out_dim)
        g = self.gate(torch.cat([cls_tokens, v], dim=-1))     # (B, out_dim)
        x = cls_tokens + g * v
        x = self.norm(self.mlp_w2(F.gelu(self.mlp_w1(x))) + x)
        return F.normalize(x, dim=-1)


class MultiModalFusionProjector(nn.Module):
    """Fuses CLS + patch + VAE features via independent projectors and a
    learned multi-source gate.

    Each modality branch projects to out_dim independently, then a single
    gate vector (conditioned on all branches concatenated) weights the
    additive contribution of each non-CLS branch.

    Supports arbitrary subsets via fusion_sources (e.g. ['patch', 'vae']).
    """

    def __init__(self, patch_proj_module: nn.Module = None,
                 vae_proj_module: nn.Module = None,
                 out_dim: int = 1024, hidden_dim: int = None):
        super().__init__()
        self.out_dim = out_dim
        hidden = hidden_dim or out_dim
        self.patch_proj_module = patch_proj_module
        self.vae_proj_module = vae_proj_module

        n_sources = sum([patch_proj_module is not None,
                         vae_proj_module is not None])
        gate_in = (1 + n_sources) * out_dim
        self.gate = nn.Sequential(
            nn.Linear(gate_in, n_sources * out_dim),
            nn.Sigmoid(),
        )
        self.n_sources = n_sources
        self.mlp_w1 = nn.Linear(out_dim, hidden, bias=False)
        self.mlp_w2 = nn.Linear(hidden, out_dim, bias=False)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, cls_tokens: torch.Tensor,
                patch_tokens: torch.Tensor = None,
                vae_tokens: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            cls_tokens:   (B, out_dim)
            patch_tokens: (B, patch_feat_dim) or None
            vae_tokens:   (B, vae_dim) or None
        """
        projections = []
        if self.patch_proj_module is not None and patch_tokens is not None:
            projections.append(self.patch_proj_module(patch_tokens))
        if self.vae_proj_module is not None and vae_tokens is not None:
            projections.append(self.vae_proj_module(vae_tokens))

        if not projections:
            return F.normalize(cls_tokens, dim=-1)

        gate_input = torch.cat([cls_tokens] + projections, dim=-1)
        g = self.gate(gate_input)

        x = cls_tokens
        for i, p in enumerate(projections):
            gi = g[:, i * self.out_dim:(i + 1) * self.out_dim]
            x = x + gi * p

        x = self.norm(self.mlp_w2(F.gelu(self.mlp_w1(x))) + x)
        return F.normalize(x, dim=-1)


class _FusionProjectorBase(nn.Module):
    """Shared skeleton for all multi-source fusion projectors.

    Subclasses only override ``_fuse(branches) -> Tensor`` — the method that
    combines the list of L2-normalised per-source projections into a single
    ``(B, out_dim)`` vector.  The residual MLP + LN refinement is shared.

    ``proj_depth``: number of layers per source projector.
      1 = single Linear (default, backward-compatible).
      2 = Linear → GELU → Linear (richer per-source transformation).

    ``refine_depth``: number of residual MLP blocks after fusion.
      1 = original single block (default).
      2+ = deeper post-fusion refinement.
    """

    def __init__(self, proj_modules: dict, out_dim: int = 1024,
                 hidden_dim: int = None, cls_dim: int = 1024,
                 use_cls: bool = True, proj_depth: int = 1,
                 refine_depth: int = 1):
        super().__init__()
        self.out_dim = out_dim
        self._hidden = hidden_dim or out_dim

        self.cls_proj = (
            self._make_proj(cls_dim, out_dim, proj_depth)
            if use_cls else None
        )
        if proj_depth > 1:
            deep_modules = {}
            for name, mod in proj_modules.items():
                in_dim = self._infer_in_dim(mod)
                deep_modules[name] = self._make_proj(in_dim, out_dim, proj_depth)
            self.proj_maps = nn.ModuleDict(deep_modules)
        else:
            self.proj_maps = nn.ModuleDict(proj_modules)
        self._source_keys = list(self.proj_maps.keys())
        self._n_sources = len(self.proj_maps) + (1 if use_cls else 0)

        self.refine = nn.ModuleList()
        for _ in range(refine_depth):
            self.refine.append(nn.ModuleDict({
                'w1': nn.Linear(out_dim, self._hidden, bias=False),
                'w2': nn.Linear(self._hidden, out_dim, bias=False),
                'norm': nn.LayerNorm(out_dim),
            }))

    @staticmethod
    def _infer_in_dim(mod):
        if isinstance(mod, nn.Linear):
            return mod.in_features
        if isinstance(mod, nn.Sequential):
            for m in mod:
                if isinstance(m, nn.Linear):
                    return m.in_features
        return 1024

    @staticmethod
    def _make_proj(in_dim, out_dim, depth):
        if depth <= 1:
            return nn.Linear(in_dim, out_dim)
        return nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        mapped = {}
        for k, v in state_dict.items():
            if k == 'mlp_w1.weight':
                mapped['refine.0.w1.weight'] = v
            elif k == 'mlp_w2.weight':
                mapped['refine.0.w2.weight'] = v
            elif k.startswith('norm.'):
                mapped[k.replace('norm.', 'refine.0.norm.')] = v
            else:
                mapped[k] = v
        return super().load_state_dict(mapped, strict=strict, **kwargs)

    def _project_branches(self, cls_tokens, **source_tokens):
        branches = []
        if self.cls_proj is not None:
            branches.append(self.cls_proj(cls_tokens))
        for key in self._source_keys:
            tok = source_tokens.get(key)
            if tok is not None:
                branches.append(self.proj_maps[key](tok))
        if not branches:
            raise RuntimeError(
                f"{self.__class__.__name__}: no active branches. "
                "Either enable use_cls or pass at least one source tensor "
                f"matching source keys {self._source_keys}."
            )
        return [F.normalize(b, dim=-1) for b in branches]

    def _fuse(self, branches: list) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, cls_tokens: torch.Tensor, **source_tokens) -> torch.Tensor:
        branches = self._project_branches(cls_tokens, **source_tokens)
        x = self._fuse(branches)
        for block in self.refine:
            x = block['norm'](block['w2'](F.gelu(block['w1'](x))) + x)
        return F.normalize(x, dim=-1)


class SumFusionProjector(_FusionProjectorBase):
    """Brain-HIVE-style sum fusion: project ALL sources + sum + residual MLP.

    Every source — including CLS — is linearly projected to ``out_dim``, then
    all projections are summed.  A residual MLP block (GELU + skip + LayerNorm)
    refines the fused representation.

    Projecting CLS is critical: raw CLS norm (~22) vs raw VAE norm (~208)
    causes VAE to dominate a naive ``cls + proj(vae)`` sum.  By projecting all
    sources, the network learns balanced scales automatically.

    Reference: Brain-HIVE ``FusionEncoder`` (layers.py).
    """

    def _fuse(self, branches):
        return sum(branches)


class FMDNormalizedFusionProjector(_FusionProjectorBase):
    """Exact FMD Shared-source projector, without an OpenCLIP contribution.

    The explicit architecture name is checkpoint metadata; historical fusion
    architectures keep their original behaviour.
    """

    def __init__(self, *args, **kwargs):
        kwargs['use_cls'] = False
        super().__init__(*args, **kwargs)
        if set(self.proj_maps) != {'dfn', 'mae', 'dinov2l'} or len(self.refine) != 1:
            raise ValueError('FMD Shared requires exactly DFN/MAE/DINOv2 and one refinement block')

    def forward(self, cls_tokens=None, **source_tokens):
        branches = [F.normalize(self.proj_maps[n](source_tokens[n]).float(), dim=-1)
                    for n in ('dfn', 'mae', 'dinov2l')]
        x = F.normalize(torch.stack(branches).sum(0), dim=-1)
        block = self.refine[0]
        x = block['norm'](x + block['w2'](F.gelu(block['w1'](x))))
        return F.normalize(x.float(), dim=-1)


class GatedFusionProjector(_FusionProjectorBase):
    """SE-Net-style per-dimension sigmoid gating — non-competitive.

    Unlike softmax (weights sum to 1 → forced competition), each source gets
    an independent sigmoid gate per dimension.  This preserves the additive
    superposition property of ``sum`` while letting the network selectively
    amplify or suppress individual feature channels per source.

    Squeeze-and-Excite architecture:
      1. Squeeze: mean-pool across N sources → (B, D)
      2. Excite:  Linear → GELU → Linear → (B, N*D) → sigmoid → (B, N, D)

    Zero-init on the excite output layer so sigmoid(0) = 0.5 at init,
    making the initial behaviour ≈ 0.5 * sum (a safe starting point that
    preserves all source information).
    """

    def __init__(self, proj_modules: dict, out_dim: int = 1024,
                 hidden_dim: int = None, cls_dim: int = 1024,
                 use_cls: bool = True, **kwargs):
        super().__init__(proj_modules, out_dim, hidden_dim, cls_dim, use_cls,
                         **kwargs)
        n = self._n_sources
        squeeze_dim = max(out_dim // 4, 128)
        self.squeeze = nn.Linear(out_dim, squeeze_dim)
        self.excite = nn.Linear(squeeze_dim, n * out_dim)
        nn.init.zeros_(self.excite.weight)
        nn.init.zeros_(self.excite.bias)

    def _fuse(self, branches):
        stacked = torch.stack(branches, dim=1)               # (B, N, D)
        pooled = stacked.mean(dim=1)                          # (B, D)
        gates = torch.sigmoid(
            self.excite(F.gelu(self.squeeze(pooled))))         # (B, N*D)
        gates = gates.view(stacked.shape)                      # (B, N, D)
        return (stacked * gates).sum(dim=1)                    # (B, D)


class AttentionFusionProjector(_FusionProjectorBase):
    """Multi-head self-attention fusion across sources.

    Each projected source is treated as a token in a length-N sequence.
    Standard multi-head self-attention lets sources attend to each other —
    e.g., ijepa can inform how much to trust VAE, and vice versa.  The
    attended tokens are mean-pooled to produce the fused vector.

    This captures higher-order cross-source dependencies that simple
    summation or gating cannot.
    """

    def __init__(self, proj_modules: dict, out_dim: int = 1024,
                 hidden_dim: int = None, cls_dim: int = 1024,
                 use_cls: bool = True, n_heads: int = 4, **kwargs):
        super().__init__(proj_modules, out_dim, hidden_dim, cls_dim, use_cls,
                         **kwargs)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=out_dim, num_heads=n_heads, batch_first=True)
        self.attn_norm = nn.LayerNorm(out_dim)

    def _fuse(self, branches):
        x = torch.stack(branches, dim=1)                        # (B, N, D)
        attn_out, _ = self.self_attn(x, x, x, need_weights=False)
        x = self.attn_norm(attn_out + x)                        # residual
        return x.mean(dim=1)                                     # (B, D)


class ConcatMLPFusionProjector(_FusionProjectorBase):
    """Concatenation + deep residual MLP fusion.

    All L2-normalised branch projections are concatenated into a wide vector,
    then processed by a 2-layer residual MLP that compresses back to out_dim.
    This is the most parameter-rich architecture and can learn arbitrary
    non-linear combinations of source features.

    Trades compute for expressivity — best when you have many diverse sources.
    """

    def __init__(self, proj_modules: dict, out_dim: int = 1024,
                 hidden_dim: int = None, cls_dim: int = 1024,
                 use_cls: bool = True, **kwargs):
        super().__init__(proj_modules, out_dim, hidden_dim, cls_dim, use_cls,
                         **kwargs)
        n = self._n_sources
        cat_dim = n * out_dim
        h = hidden_dim or out_dim
        self.compress = nn.Sequential(
            nn.Linear(cat_dim, h),
            nn.GELU(),
            nn.LayerNorm(h),
            nn.Linear(h, out_dim),
        )

    def _fuse(self, branches):
        return self.compress(torch.cat(branches, dim=-1))  # (B, N*D) → (B, D)


class BilinearFusionProjector(_FusionProjectorBase):
    """Low-rank bilinear pooling fusion.

    Computes pairwise Hadamard (element-wise) products between all source
    branches, capturing second-order feature interactions that additive fusion
    misses (e.g., "this region is salient in both VAE and ijepa").

    The sum of first-order terms (individual branches) and all second-order
    terms (pairwise products) is projected through a linear layer, giving the
    network access to both additive and multiplicative cues.

    Inspired by compact bilinear pooling (Gao et al. 2016) and MCB/MLB
    methods in VQA.
    """

    def __init__(self, proj_modules: dict, out_dim: int = 1024,
                 hidden_dim: int = None, cls_dim: int = 1024,
                 use_cls: bool = True, **kwargs):
        super().__init__(proj_modules, out_dim, hidden_dim, cls_dim, use_cls,
                         **kwargs)
        n = self._n_sources
        n_pairs = n * (n - 1) // 2
        total = n + max(n_pairs, 1)
        self.combine = nn.Linear(total * out_dim, out_dim)

    def _fuse(self, branches):
        terms = list(branches)
        n = len(branches)
        for i in range(n):
            for j in range(i + 1, n):
                terms.append(branches[i] * branches[j])
        return self.combine(torch.cat(terms, dim=-1))


def build_vae_projector(vae_dim: int = 16384, out_dim: int = 1024,
                        hidden_dim: int = None, **kwargs) -> VAELatentProjector:
    return VAELatentProjector(vae_dim=vae_dim, out_dim=out_dim,
                              hidden_dim=hidden_dim)


def parse_fusion_components(fusion_type: str):
    """Parse a fusion_type string into a set of active components.

    Accepts comma-separated components (e.g. ``'vae,evaclip'``) or legacy
    single-value types (``'patch_vae'``, ``'proj_cls'``, etc.).

    Returns a frozenset of component names.
    """
    _legacy_map = {'patch_vae': 'patch,vae'}
    fusion_type = _legacy_map.get(fusion_type, fusion_type)
    return frozenset(c.strip() for c in fusion_type.split(',') if c.strip())


FUSION_ARCH_REGISTRY = {
    'sum':        SumFusionProjector,
    'fmd_normalized_sum': FMDNormalizedFusionProjector,
    'gated':      GatedFusionProjector,
    'attention':  AttentionFusionProjector,
    'concat_mlp': ConcatMLPFusionProjector,
    'bilinear':   BilinearFusionProjector,
}


def build_fusion_projector(fusion_type: str = 'patch',
                           fusion_arch: str = 'sum',
                           patch_pool_mode: str = 'multi_stat',
                           patch_dim: int = 1280,
                           vae_dim: int = 16384,
                           out_dim: int = 1024,
                           hidden_dim: int = None,
                           cls_dim: int = 1024,
                           extra_source_dims: dict = None,
                           proj_depth: int = 1,
                           refine_depth: int = 1,
                           **kwargs):
    """Factory: build a multi-source fusion projector.

    ``fusion_arch`` selects the fusion strategy:

      * ``sum``        — equal-weight L2-norm + sum (Brain-HIVE baseline).
      * ``gated``      — learned sigmoid per-dim gates (non-competitive).
      * ``attention``  — multi-head self-attention across sources.
      * ``concat_mlp`` — concatenation + deep residual MLP.
      * ``bilinear``   — pairwise Hadamard products for 2nd-order interactions.

    ``proj_depth`` controls per-source projector depth:
      1 = single Linear (default).  2 = Linear → GELU → Linear.

    ``refine_depth`` controls post-fusion residual MLP stack depth:
      1 = original single block (default).  2+ = deeper refinement.

    ``extra_source_dims`` maps additional source names to their input
    dimensions, e.g. ``{'evaclip': 1024, 'internvl': 1024}``.
    """
    components = parse_fusion_components(fusion_type)

    if components & {'pure_cls', 'concat_vae'}:
        return None

    proj_modules = {}
    if 'patch' in components:
        proj_modules['patch'] = _build_raw_patch_proj(patch_pool_mode,
                                                      patch_dim, out_dim)
    if 'vae' in components:
        proj_modules['vae'] = nn.Linear(vae_dim, out_dim)

    if extra_source_dims:
        for name, dim in extra_source_dims.items():
            if name in components:
                proj_modules[name] = nn.Linear(dim, out_dim)

    use_cls = 'no_cls' not in components

    cls_type = FUSION_ARCH_REGISTRY.get(fusion_arch)
    if cls_type is None:
        raise ValueError(
            f"Unknown fusion_arch='{fusion_arch}'. "
            f"Choose from: {sorted(FUSION_ARCH_REGISTRY.keys())}")

    return cls_type(proj_modules=proj_modules, out_dim=out_dim,
                    hidden_dim=hidden_dim, cls_dim=cls_dim,
                    use_cls=use_cls, proj_depth=proj_depth,
                    refine_depth=refine_depth)


# ─────────────────────────────────────────────────────────────────────────────
# BrainEncoderFusion — fuse N frozen pre-trained EEG encoders.
#
# Analogous to vision-side multi-model fusion but on the brain encoder side.
# Each frozen encoder produces a 1024-d embedding; a trainable fusion module
# (reusing _FusionProjectorBase) projects, combines, and refines them.
# ─────────────────────────────────────────────────────────────────────────────

class BrainEncoderFusion(nn.Module):
    """Multi-encoder fusion wrapper.

    Loads N pre-trained EEG encoders (frozen), forwards each through the same
    input, projects their outputs, and fuses them via the chosen architecture
    (sum / gated / attention / concat_mlp / bilinear).

    The ``forward()`` signature is ``(eeg_data, subject_ids, **kwargs)`` —
    identical to a single encoder — so it can be used as a drop-in replacement
    in the existing training and evaluation loops.

    Only the fusion projector parameters are trainable.
    """

    VISUAL_CHANNEL_INDICES = list(range(46, 63))

    def __init__(self, encoders: nn.ModuleList, encoder_names: list,
                 channel_counts: list = None,
                 fusion_arch: str = 'sum', out_dim: int = 1024,
                 proj_depth: int = 1, refine_depth: int = 1,
                 unfreeze: bool = False):
        super().__init__()
        self.encoders = encoders
        self.encoder_names = encoder_names
        self.channel_counts = channel_counts or [63] * len(encoders)
        self.unfreeze = unfreeze

        if not unfreeze:
            for enc in self.encoders:
                enc.eval()
                for p in enc.parameters():
                    p.requires_grad_(False)

        proj_modules = {}
        for name in encoder_names:
            proj_modules[name] = nn.Linear(out_dim, out_dim)

        cls_type = FUSION_ARCH_REGISTRY.get(fusion_arch)
        if cls_type is None:
            raise ValueError(
                f"Unknown brain_fusion_arch='{fusion_arch}'. "
                f"Choose from: {sorted(FUSION_ARCH_REGISTRY.keys())}")

        self.fusion_proj = cls_type(
            proj_modules=proj_modules, out_dim=out_dim,
            hidden_dim=out_dim, cls_dim=out_dim,
            use_cls=False, proj_depth=proj_depth,
            refine_depth=refine_depth,
        )

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.loss_func = ClipLoss()

    def get_logit_scale(self):
        return self.logit_scale.exp()

    @property
    def fusion_parameters(self):
        """Return only the trainable fusion projector + logit_scale parameters."""
        return list(self.fusion_proj.parameters()) + [self.logit_scale]

    @property
    def all_parameters(self):
        """Return all parameters (encoders + fusion projector + logit_scale)."""
        return list(self.parameters())

    def train(self, mode=True):
        """When frozen: encoders stay in eval; only fusion_proj enters training.
        When unfrozen: all modules follow standard train/eval toggling."""
        super().train(mode)
        if not self.unfreeze:
            for enc in self.encoders:
                enc.eval()
        return self

    def _select_channels(self, eeg_data, enc_channels, input_channels):
        """Select correct channels for an encoder that may differ from input."""
        if enc_channels == input_channels:
            return eeg_data
        if enc_channels == 17 and input_channels == 63:
            return eeg_data[:, self.VISUAL_CHANNEL_INDICES, :]
        if enc_channels == 63 and input_channels == 17:
            raise RuntimeError(
                f"Encoder expects {enc_channels} channels but input has "
                f"{input_channels}. Cannot upsample 17→63; ensure the data "
                f"loader provides all 63 channels (set USE_VISUAL_CHANNELS=false).")
        return eeg_data

    def forward(self, eeg_data, subject_ids, **kwargs):
        input_channels = eeg_data.shape[1]
        branch_outputs = {}
        ctx = torch.no_grad() if not self.unfreeze else nullcontext()
        with ctx:
            for name, enc, ch in zip(self.encoder_names, self.encoders,
                                     self.channel_counts):
                x = self._select_channels(eeg_data, ch, input_channels)
                branch_outputs[name] = enc(x, subject_ids, **kwargs).float()

        dummy_cls = torch.zeros(
            eeg_data.size(0), self.fusion_proj.out_dim,
            device=eeg_data.device, dtype=torch.float)
        return self.fusion_proj(dummy_cls, **branch_outputs)


def _infer_num_channels(sd: dict, seq_len: int = 250) -> int:
    """Infer EEG channel count from a checkpoint state_dict.

    Detection heuristics (in priority order):
      1. ``*channel_embedding`` with shape ``[1, C, T]`` → C
         (ATMS_v2 encoder.enc_embedding.channel_embedding)
      2. ``*tsconv*.weight`` with shape ``[*, *, C, 1]`` → C
         (ATMS enc_eeg.0.tsconv.4.weight, TSconv backbone.backbone.*.weight)
      3. First Linear weight where ``in_features % seq_len == 0``
         → ``in_features // seq_len``  (projlayer: model.0.weight [1024, C*T])
      4. Fall back to 63 (full channel set).
    """
    for k, v in sd.items():
        if 'channel_embedding' in k and v.ndim == 3:
            return int(v.shape[1])

    for k, v in sd.items():
        if ('tsconv' in k or 'backbone' in k) and k.endswith('.weight') \
                and v.ndim == 4 and v.shape[3] == 1 and v.shape[2] > 1:
            return int(v.shape[2])

    for k, v in sd.items():
        if k.endswith('.weight') and v.ndim == 2:
            in_f = v.shape[1]
            if seq_len > 0 and in_f % seq_len == 0:
                c = in_f // seq_len
                if 1 < c <= 128:
                    return c

    return 63


def build_brain_encoder_fusion(brain_encoders_str: str,
                               fusion_arch: str = 'sum',
                               out_dim: int = 1024,
                               proj_depth: int = 1,
                               refine_depth: int = 1,
                               num_channels: int = 63,
                               eeg_time_window=(0, 250),
                               bottleneck_dim: int = 1024,
                               info_bottleneck: bool = False,
                               unfreeze: bool = False,
                               device='cpu'):
    """Parse ``brain_encoders_str`` and build a BrainEncoderFusion module.

    Each encoder's ``num_channels`` is auto-detected from its checkpoint
    so encoders trained with different channel configurations (e.g. 17 visual
    channels vs 63 full channels) can be freely mixed.

    Args:
        brain_encoders_str: comma-separated ``arch:path`` pairs,
            e.g. ``'atms_v2:path1.pth,tsconv:path2.pth'``
        fusion_arch: fusion strategy (sum/gated/attention/concat_mlp/bilinear)
        out_dim: output embedding dimension
        proj_depth: per-encoder projector depth
        refine_depth: post-fusion residual MLP depth
        num_channels: fallback EEG channel count (used only when auto-detect fails)
        eeg_time_window: (start, end) sample window
        bottleneck_dim: encoder bottleneck dimension
        info_bottleneck: info-bottleneck encoder mode
        unfreeze: if True, all encoders are trainable (end-to-end fine-tuning)
        device: target device
    """
    from bha.models.encoders.encoder_factory import build_encoder

    seq_len = int(eeg_time_window[1]) - int(eeg_time_window[0])
    entries = [e.strip() for e in brain_encoders_str.split(',') if e.strip()]
    encoder_list = []
    name_list = []
    channel_counts = []
    seen_names = {}

    for entry in entries:
        parts = entry.split(':', 1)
        if len(parts) != 2:
            raise ValueError(f"Invalid brain_encoders entry: '{entry}'. "
                             f"Expected arch:path")
        arch, ckpt_path = parts[0].strip(), parts[1].strip()

        if arch in seen_names:
            seen_names[arch] += 1
            unique_name = f"{arch}_{seen_names[arch]}"
        else:
            seen_names[arch] = 0
            unique_name = arch

        sd = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        enc_channels = _infer_num_channels(sd, seq_len)
        channel_counts.append(enc_channels)

        enc = build_encoder(
            arch,
            num_channels=enc_channels,
            eeg_time_window=list(eeg_time_window),
            num_latents=bottleneck_dim,
            info_bottleneck=info_bottleneck,
        )
        enc.load_state_dict(sd)
        enc.to(device)
        if not unfreeze:
            enc.eval()
            for p in enc.parameters():
                p.requires_grad_(False)
        n_params = sum(p.numel() for p in enc.parameters())
        _ch_tag = f"ch={enc_channels}" + (" (visual)" if enc_channels == 17 else "")
        _freeze_tag = "unfrozen" if unfreeze else "frozen"
        print(f"  [BrainFusion] Loaded {arch} ({unique_name}): "
              f"{n_params/1e6:.1f}M params, {_ch_tag}, {_freeze_tag} ← {ckpt_path}")

        encoder_list.append(enc)
        name_list.append(unique_name)

    _has_63 = any(c == 63 for c in channel_counts)
    _has_17 = any(c == 17 for c in channel_counts)
    if _has_63 and _has_17:
        print(f"  [BrainFusion] Mixed channels detected (63 + 17). "
              f"Data loader MUST provide all 63 channels — "
              f"visual channel selection is handled internally per encoder.")

    model = BrainEncoderFusion(
        encoders=nn.ModuleList(encoder_list),
        encoder_names=name_list,
        channel_counts=channel_counts,
        fusion_arch=fusion_arch,
        out_dim=out_dim,
        proj_depth=proj_depth,
        refine_depth=refine_depth,
        unfreeze=unfreeze,
    )
    n_fusion = sum(p.numel() for p in model.fusion_parameters)
    n_enc = sum(p.numel() for p in model.encoders.parameters())
    if unfreeze:
        n_total = sum(p.numel() for p in model.parameters())
        print(f"  [BrainFusion] {len(encoder_list)} encoders UNFROZEN — "
              f"total trainable: {n_total/1e6:.2f}M "
              f"(encoders {n_enc/1e6:.1f}M + fusion {n_fusion/1e6:.2f}M)  "
              f"(arch={fusion_arch}, proj_depth={proj_depth}, "
              f"refine_depth={refine_depth})")
    else:
        print(f"  [BrainFusion] {len(encoder_list)} encoders frozen ({n_enc/1e6:.1f}M), "
              f"fusion trainable: {n_fusion/1e6:.2f}M  "
              f"(arch={fusion_arch}, proj_depth={proj_depth}, "
              f"refine_depth={refine_depth})")
    return model


def _build_raw_patch_proj(pool_mode, patch_dim, out_dim):
    """Return just the raw projection layer (no gate/MLP) for embedding
    into MultiModalFusionProjector."""
    if pool_mode == 'multi_stat':
        return nn.Linear(3 * patch_dim, out_dim, bias=False)
    elif pool_mode == 'full_seq':
        bottleneck = 64
        n_patches = 256
        return nn.Sequential(
            nn.Linear(patch_dim, bottleneck, bias=False),
            nn.Flatten(start_dim=1),
            nn.Linear(n_patches * bottleneck, out_dim, bias=False),
            nn.LayerNorm(out_dim),
        )
    else:
        return nn.Linear(patch_dim, out_dim, bias=False)


# ─────────────────────────────────────────────────────────────────────────────
# ResidualMLPAdapter — standalone adapter that converts patch-enhanced visual
# features back to the projected ViT-H-14 global image-feature space consumed
# by a frozen IP-Adapter.
# ─────────────────────────────────────────────────────────────────────────────

class _ResMLPLayer(nn.Module):
    """Single residual MLP layer: BaseMLP(x) + x → LayerNorm."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.w1   = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w2   = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.w2(F.gelu(self.w1(x))) + x)


class ResidualMLPAdapter(nn.Module):
    """Residual MLP adapter for the patch-enhancement pipeline.

    Sits AFTER the patch-enhance module (PatchTokenProjector /
    MultiStatPatchProjector) and converts its L2-normalised output back to
    the projected ViT-H-14 global image-feature space consumed by the frozen
    IP-Adapter.

    Architecture per layer (Brain-HIVE ResNet1DLayer style):
        h  = GELU( Linear(d → intermediate) )
        h  = Linear(intermediate → d)
        x  = LayerNorm(h + x)           ← skip connection

    Multiple layers are stacked via num_layers > 1.

    Training objective (image-only, no EEG):
        enhanced = patch_enhance_module(real_cls, patch_tokens)   # L2-normed
        adapted  = ResidualMLPAdapter(enhanced)
        loss     = MSE(adapted, real_cls)
    """

    def __init__(self, hidden_size: int = 1024,
                 intermediate_size: int = 1024,
                 num_layers: int = 1):
        super().__init__()
        self.hidden_size       = hidden_size
        self.intermediate_size = intermediate_size
        self.num_layers        = num_layers
        self.layers = nn.ModuleList([
            _ResMLPLayer(hidden_size, intermediate_size)
            for _ in range(num_layers)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


if __name__ == '__main__':
    main()
