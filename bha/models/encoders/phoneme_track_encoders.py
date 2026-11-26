"""
EEG encoder architectures adapted from phoneme_standard_track/model/collect.py.

Each model takes [B, C, T] EEG input and outputs [B, z_dim] embeddings.
They expose a `logit_scale` parameter for compatibility with UBPEncoder wrapper.

Models:
  - TimeConvNextEncoder  ("convnext")  — ConvNeXt V2-style 1D temporal backbone
  - ConvLSTMEncoder      ("convlstm")  — Conv + LSTM with global average pooling
  - TCNEncoder           ("tcn")       — Temporal Convolutional Network
  - SEANetEncoder        ("seanet")    — SEANet-style strided encoder
"""

import math
import warnings
import typing as tp

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm, weight_norm

try:
    from timm.layers import DropPath
except ImportError:
    class DropPath(nn.Module):
        def __init__(self, drop_prob=0.0):
            super().__init__()
            self.drop_prob = drop_prob

        def forward(self, x):
            if not self.training or self.drop_prob == 0.0:
                return x
            keep = 1 - self.drop_prob
            mask = torch.rand((x.shape[0],) + (1,) * (x.ndim - 1),
                              dtype=x.dtype, device=x.device).floor_(keep + 1e-9)
            return x / keep * mask


# ─────────────────────────────────────────────────────────────────────────────
# Shared projection head (matches UBP encoder pattern)
# ─────────────────────────────────────────────────────────────────────────────

class _ResidualAdd(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.f = f

    def forward(self, x):
        return x + self.f(x)


def _projection_head(in_dim, z_dim, dropout=0.3):
    return nn.Sequential(
        nn.Linear(in_dim, z_dim),
        _ResidualAdd(nn.Sequential(
            nn.GELU(),
            nn.Linear(z_dim, z_dim),
            nn.Dropout(dropout),
        )),
        nn.LayerNorm(z_dim),
    )


# ─────────────────────────────────────────────────────────────────────────────
# ConvNeXt building blocks (from phoneme_standard_track/model/conv.py)
# ─────────────────────────────────────────────────────────────────────────────

class _GRN(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, dim))

    def forward(self, x):
        Gx = torch.norm(x, p=2, dim=1, keepdim=True)
        Nx = Gx / (Gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * Nx) + self.beta + x


class _ChannelLastLN(nn.Module):
    def __init__(self, n_dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n_dim))
        self.bias = nn.Parameter(torch.zeros(n_dim))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        x = (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + self.eps)
        return (x * self.weight + self.bias).to(dt)


class _ConvNextBlock(nn.Module):
    def __init__(self, in_chans, dim, ratio, groups):
        super().__init__()
        assert in_chans % groups == 0 and dim % groups == 0
        self.dwconv = nn.Conv1d(in_chans, dim, kernel_size=ratio,
                                stride=ratio, groups=groups)
        self.norm = _ChannelLastLN(dim)
        self.pwconv1 = nn.Linear(dim, 2 * dim)
        self.act = nn.GELU()
        self.grn = _GRN(2 * dim)
        self.pwconv2 = nn.Linear(2 * dim, dim)
        self.drop_path = DropPath(0.1)

    def forward(self, x):
        x = self.dwconv(x)
        x = x.transpose(1, 2)
        x = self.norm(x)
        x = x + self.drop_path(self.pwconv2(self.grn(self.act(self.pwconv1(x)))))
        return x.transpose(1, 2)


# ─────────────────────────────────────────────────────────────────────────────
# Conv / TCN blocks (from phoneme_standard_track/model/collect.py)
# ─────────────────────────────────────────────────────────────────────────────

class _ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, dropout=0.1):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv_stack = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding),
            nn.GroupNorm(1, out_channels),
            nn.ReLU(),
            nn.Dropout(p=dropout),
        )
        self.downsample = (nn.Conv1d(in_channels, out_channels, 1)
                           if in_channels != out_channels else nn.Identity())
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.conv_stack(x) + self.downsample(x))


class _TCNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3,
                 dilation=1, dropout=0.1):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size,
                               padding=padding, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size,
                               padding=padding, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)
        self.downsample = (nn.Conv1d(in_channels, out_channels, 1)
                           if in_channels != out_channels else nn.Identity())

    def forward(self, x):
        residual = self.downsample(x)
        out = self.drop1(self.relu(self.bn1(self.conv1(x))))
        out = self.drop2(self.bn2(self.conv2(out)))
        return self.relu(out + residual)


# ─────────────────────────────────────────────────────────────────────────────
# SEANet building blocks (from phoneme_standard_track/model/collect.py)
# ─────────────────────────────────────────────────────────────────────────────

_CONV_NORMS = frozenset([
    "none", "weight_norm", "spectral_norm",
    "time_layer_norm", "layer_norm", "time_group_norm",
])


def _apply_param_norm(module, norm="none"):
    if norm == "weight_norm":
        return weight_norm(module)
    elif norm == "spectral_norm":
        return spectral_norm(module)
    return module


class _ConvLayerNorm(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.permute(0, 2, 1)).permute(0, 2, 1)


def _get_norm(module, causal=False, norm="none", **kw):
    if norm == "layer_norm":
        return _ConvLayerNorm(module.out_channels, **kw)
    elif norm == "time_group_norm":
        return nn.GroupNorm(1, module.out_channels, **kw)
    return nn.Identity()


def _extra_pad(x, kernel_size, stride, padding_total=0):
    length = x.shape[-1]
    n_frames = (length - kernel_size + padding_total) / stride + 1
    ideal = (math.ceil(n_frames) - 1) * stride + (kernel_size - padding_total)
    return ideal - length


def _pad1d(x, paddings, mode="zero", value=0.0):
    length = x.shape[-1]
    pl, pr = paddings
    if mode == "reflect":
        mx = max(pl, pr)
        extra = 0
        if length <= mx:
            extra = mx - length + 1
            x = F.pad(x, (0, extra))
        padded = F.pad(x, paddings, mode, value)
        return padded[..., : padded.shape[-1] - extra]
    return F.pad(x, paddings, mode, value)


def _unpad1d(x, paddings):
    pl, pr = paddings
    end = x.shape[-1] - pr
    return x[..., pl:end]


class _NormConv1d(nn.Module):
    def __init__(self, *args, causal=False, norm="none", norm_kwargs=None, **kwargs):
        super().__init__()
        if norm_kwargs is None:
            norm_kwargs = {}
        self.conv = _apply_param_norm(nn.Conv1d(*args, **kwargs), norm)
        self.norm = _get_norm(self.conv, causal, norm, **norm_kwargs)

    def forward(self, x):
        return self.norm(self.conv(x))


class _SConv1d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride=1, dilation=1,
                 groups=1, bias=True, causal=False, norm="none",
                 norm_kwargs=None, pad_mode="reflect"):
        super().__init__()
        if norm_kwargs is None:
            norm_kwargs = {}
        self.conv = _NormConv1d(in_ch, out_ch, kernel_size, stride,
                                dilation=dilation, groups=groups, bias=bias,
                                causal=causal, norm=norm, norm_kwargs=norm_kwargs)
        self.causal = causal
        self.pad_mode = pad_mode

    def forward(self, x):
        k = self.conv.conv.kernel_size[0]
        s = self.conv.conv.stride[0]
        d = self.conv.conv.dilation[0]
        ek = (k - 1) * d + 1
        pt = ek - s
        ep = _extra_pad(x, ek, s, pt)
        if self.causal:
            x = _pad1d(x, (pt, int(ep)), mode=self.pad_mode)
        else:
            pr = pt // 2
            pl = pt - pr
            x = _pad1d(x, (pl, pr + int(ep)), mode=self.pad_mode)
        return self.conv(x)


class _SLSTM(nn.Module):
    def __init__(self, dim, num_layers=2, skip=True):
        super().__init__()
        self.skip = skip
        self.lstm = nn.LSTM(dim, dim, num_layers)

    def forward(self, x):
        x = x.permute(2, 0, 1)
        y, _ = self.lstm(x)
        if self.skip:
            y = y + x
        return y.permute(1, 2, 0)


class _SEANetResBlock(nn.Module):
    def __init__(self, dim, kernel_sizes=(3, 1), dilations=(1, 1),
                 activation="ELU", act_params=None, norm="weight_norm",
                 norm_params=None, causal=False, pad_mode="reflect",
                 compress=2, true_skip=True):
        super().__init__()
        if act_params is None:
            act_params = {"alpha": 1.0}
        if norm_params is None:
            norm_params = {}
        act = getattr(nn, activation)
        hidden = dim // compress
        block = []
        for i, (ks, dil) in enumerate(zip(kernel_sizes, dilations)):
            ic = dim if i == 0 else hidden
            oc = dim if i == len(kernel_sizes) - 1 else hidden
            block += [
                act(**act_params),
                _SConv1d(ic, oc, kernel_size=ks, dilation=dil,
                         norm=norm, norm_kwargs=norm_params,
                         causal=causal, pad_mode=pad_mode),
            ]
        self.block = nn.Sequential(*block)
        self.shortcut = (nn.Identity() if true_skip
                         else _SConv1d(dim, dim, 1, norm=norm,
                                       norm_kwargs=norm_params,
                                       causal=causal, pad_mode=pad_mode))

    def forward(self, x):
        return self.shortcut(x) + self.block(x)


class _SEANetBrainEncoder(nn.Module):
    def __init__(self, channels, conv_channels=(64, 128, 256, 512),
                 dimension=256, n_residual_layers=1,
                 ratios=(4, 2, 2), activation="ELU",
                 act_params=None, norm="weight_norm", norm_params=None,
                 kernel_size=7, last_kernel_size=7,
                 residual_kernel_size=3, dilation_base=2,
                 causal=False, pad_mode="reflect",
                 true_skip=False, compress=2, lstm=2):
        super().__init__()
        if act_params is None:
            act_params = {"alpha": 1.0}
        if norm_params is None:
            norm_params = {}
        self.ratios = list(reversed(ratios))
        act = getattr(nn, activation)

        model: tp.List[nn.Module] = [
            _SConv1d(channels, conv_channels[0], kernel_size,
                     norm=norm, norm_kwargs=norm_params,
                     causal=causal, pad_mode=pad_mode),
        ]
        for ch_in, ch_out, r in zip(conv_channels, conv_channels[1:], self.ratios):
            for j in range(n_residual_layers):
                model.append(_SEANetResBlock(
                    ch_in, kernel_sizes=[residual_kernel_size, 1],
                    dilations=[dilation_base ** j, 1],
                    norm=norm, norm_params=norm_params,
                    activation=activation, act_params=act_params,
                    causal=causal, pad_mode=pad_mode,
                    compress=compress, true_skip=true_skip,
                ))
            model += [
                act(**act_params),
                _SConv1d(ch_in, ch_out, kernel_size=r * 2, stride=r,
                         norm=norm, norm_kwargs=norm_params,
                         causal=causal, pad_mode=pad_mode),
            ]
        if lstm:
            model.append(_SLSTM(conv_channels[-1], num_layers=lstm))
        model += [
            act(**act_params),
            _SConv1d(conv_channels[-1], dimension, last_kernel_size,
                     norm=norm, norm_kwargs=norm_params,
                     causal=causal, pad_mode=pad_mode),
        ]
        self.model = nn.Sequential(*model)

    def forward(self, x):
        return self.model(x)


# ─────────────────────────────────────────────────────────────────────────────
# Adapted EEG encoder classes
# ─────────────────────────────────────────────────────────────────────────────

class TimeConvNextEncoder(nn.Module):
    """ConvNeXt V2-style 1D temporal encoder for EEG → z_dim."""

    def __init__(self, z_dim, c_num, timesteps=None,
                 init_chans=128, ratios=None, dims=None,
                 groups=None, drop_proj=0.3):
        super().__init__()
        if ratios is None:
            ratios = [2, 2, 5]
        if dims is None:
            dims = [256, 256, 512]
        if groups is None:
            groups = [2, 4, 8]

        self.dropout = nn.Dropout(0.1)
        self.conv = nn.Conv1d(c_num, init_chans, kernel_size=3, padding=1)
        all_dims = [init_chans] + list(dims)
        self.blocks = nn.ModuleList([
            _ConvNextBlock(all_dims[i], all_dims[i + 1], ratios[i], groups[i])
            for i in range(len(all_dims) - 1)
        ])
        self.norm = nn.LayerNorm(all_dims[-1])
        self.project = _projection_head(all_dims[-1], z_dim, drop_proj)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def forward(self, x):
        x = self.conv(self.dropout(x))
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x.mean(dim=-1))
        return self.project(x)


class ConvLSTMEncoder(nn.Module):
    """Conv + LSTM encoder for EEG → z_dim (adapted from SpeechModel)."""

    def __init__(self, z_dim, c_num, timesteps=None,
                 model_dim=256, n_conv_blocks=3,
                 lstm_layers=1, dropout=0.3):
        super().__init__()
        self.conv = nn.Conv1d(c_num, model_dim, kernel_size=5, padding=2)
        self.blocks = nn.ModuleList([
            _ConvBlock(model_dim, model_dim, kernel_size=3, dropout=dropout)
            for _ in range(n_conv_blocks)
        ])
        self.norm = nn.LayerNorm(model_dim)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(model_dim, model_dim, num_layers=lstm_layers,
                            dropout=dropout if lstm_layers > 1 else 0,
                            batch_first=True)
        self.project = _projection_head(model_dim, z_dim, dropout)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def forward(self, x):
        x = self.drop(self.conv(x))
        for blk in self.blocks:
            x = blk(x)
        x = self.relu(self.norm(x.permute(0, 2, 1)))
        x = self.drop(x)
        out, _ = self.lstm(x)
        x = out.mean(dim=1)
        return self.project(x)


class TCNEncoder(nn.Module):
    """Temporal Convolutional Network encoder for EEG → z_dim."""

    def __init__(self, z_dim, c_num, timesteps=None,
                 res_channels=128, tcn_channels=256,
                 tcn_layers=4, dropout=0.1):
        super().__init__()
        self.conv = nn.Conv1d(c_num, res_channels, kernel_size=1)
        self.drop = nn.Dropout(dropout)
        blocks = []
        for i in range(tcn_layers):
            ic = res_channels if i == 0 else tcn_channels
            blocks.append(_TCNBlock(ic, tcn_channels, dilation=2 ** i,
                                    dropout=dropout))
        self.tcn = nn.Sequential(*blocks)
        self.norm = nn.GroupNorm(min(32, tcn_channels), tcn_channels)
        self.relu = nn.ReLU()
        self.project = _projection_head(tcn_channels, z_dim, dropout)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def forward(self, x):
        x = self.drop(self.conv(x))
        x = self.tcn(x)
        x = self.relu(self.norm(x.mean(dim=-1, keepdim=True)).squeeze(-1))
        return self.project(x)


class SEANetEncoder(nn.Module):
    """SEANet-style strided encoder for EEG → z_dim."""

    def __init__(self, z_dim, c_num, timesteps=None,
                 model_dim=256,
                 conv_channels=None, ratios=None,
                 n_residual_layers=1, lstm_layers=2, dropout=0.3):
        super().__init__()
        if conv_channels is None:
            conv_channels = [64, 128, 256, 512]
        if ratios is None:
            ratios = [4, 2, 2]

        self.encoder = _SEANetBrainEncoder(
            channels=c_num, dimension=model_dim,
            conv_channels=conv_channels, ratios=ratios,
            n_residual_layers=n_residual_layers, lstm=lstm_layers,
        )
        self.norm = nn.LayerNorm(model_dim)
        self.drop = nn.Dropout(dropout)
        self.project = _projection_head(model_dim, z_dim, dropout)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def forward(self, x):
        x = self.encoder(x)
        x = self.norm(x.mean(dim=-1))
        x = self.drop(x)
        return self.project(x)
