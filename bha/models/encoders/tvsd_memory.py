"""Exact memory reductions for TVSD (called only with ``--dataset tvsd``).

TVSD has 960 / 1024 channels instead of THINGS-MEG's 271.  The canonical-ATMS
readout (``PatchEmbedding_v2``) materialises several ``[B, 64, C, 250]`` fp32
tensors in its temporal stage, so the unchanged MEG recipe (fp32, 256 grouped
+ 64 concept-averaged rows per step) does not fit on one 95 GB GPU.

B (Stage 0): ``chunked_temporal_stage`` recomputes the temporal stage
    conv branches -> BatchNorm2d -> ELU -> AdaptiveAvgPool2d
in chunks of sensor rows.  Every op except BatchNorm is independent across
sensor rows, so only per-channel BN statistics need global reductions; they are
accumulated over chunks.  This is activation checkpointing with an explicit,
analytic BatchNorm backward:
  * forward/backward are mathematically identical to the unchunked module
    (batch statistics over B x C x T, biased var for normalisation);
  * BN running_mean / running_var / num_batches_tracked are updated exactly
    once per forward (as in nn.BatchNorm2d); the recomputations in backward
    never touch the buffers;
  * only the input (``[B,1,C,T]``) and two per-channel vectors are saved.
In eval mode the same row chunking is applied with the running statistics.

D (Stages 1-2): ``chunked_frozen_forward`` splits the batch for a frozen,
eval-mode brain (no parameter requires grad, BN/dropout in eval), so the
outputs equal the unchunked forward.  The logical batch is unchanged.

Environment:
  BHA_TVSD_CHUNK_GB=2        activation budget (GiB) of one sensor-row chunk (B)
  BHA_TVSD_BRAIN_CHUNK=256   batch chunk of the frozen forward (D)

``tests/test_tvsd_memory.py`` checks both against the unchunked module.
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F
from torch import Tensor

_KERNELS = (5, 15, 25, 51)


def _row_chunk(batch: int, channels: int, time: int) -> int:
    budget = float(os.environ.get("BHA_TVSD_CHUNK_GB", "2")) * 2**30
    per_row = max(1, batch * 64 * time * 4)
    return max(1, min(channels, int(budget // per_row)))


def _conv(x: Tensor, weights) -> Tensor:
    return torch.cat(
        [F.conv2d(x, w, padding=(0, w.shape[-1] // 2)) for w in weights], dim=1
    )


def _elu_pool(z: Tensor, bins: int) -> Tensor:
    return F.adaptive_avg_pool2d(F.elu(z), (z.shape[2], bins))


class _ChunkedTemporalStageTrain(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gamma, beta, bins, eps, chunk, stats_out, *weights):
        B, _, C, T = x.shape
        n = B * C * T
        s1 = torch.zeros(gamma.shape[0], dtype=torch.float64, device=x.device)
        s2 = torch.zeros_like(s1)
        for r in range(0, C, chunk):
            y = _conv(x[:, :, r:r + chunk], weights).double()
            s1 += y.sum(dim=(0, 2, 3))
            s2 += y.square().sum(dim=(0, 2, 3))
            del y
        mean = s1 / n
        var = (s2 / n - mean.square()).clamp_min(0.0)
        invstd = torch.rsqrt(var + eps)
        mean_f, invstd_f = mean.to(x.dtype), invstd.to(x.dtype)
        out = x.new_empty(B, gamma.shape[0], C, bins)
        g = gamma.view(1, -1, 1, 1)
        b = beta.view(1, -1, 1, 1)
        for r in range(0, C, chunk):
            y = _conv(x[:, :, r:r + chunk], weights)
            z = (y - mean_f.view(1, -1, 1, 1)) * invstd_f.view(1, -1, 1, 1) * g + b
            out[:, :, r:r + chunk] = _elu_pool(z, bins)
            del y, z
        stats_out.append((mean, var * n / max(n - 1, 1)))
        ctx.save_for_backward(x, gamma, beta, mean_f, invstd_f, *weights)
        ctx.bins, ctx.chunk = bins, chunk
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, gamma, beta, mean, invstd, *weights = ctx.saved_tensors
        bins, chunk = ctx.bins, ctx.chunk
        B, _, C, T = x.shape
        n = B * C * T
        m4, s4 = mean.view(1, -1, 1, 1), invstd.view(1, -1, 1, 1)
        g4, b4 = gamma.view(1, -1, 1, 1), beta.view(1, -1, 1, 1)

        def grad_z_of(r, y):
            xhat = (y - m4) * s4
            z = (xhat * g4 + b4).detach().requires_grad_(True)
            with torch.enable_grad():
                o = _elu_pool(z, bins)
                (gz,) = torch.autograd.grad(o, z, grad_out[:, :, r:r + chunk])
            return xhat, gz

        S1 = torch.zeros(gamma.shape[0], dtype=torch.float64, device=x.device)
        S2 = torch.zeros_like(S1)
        with torch.no_grad():
            for r in range(0, C, chunk):
                y = _conv(x[:, :, r:r + chunk], weights)
                xhat, gz = grad_z_of(r, y)
                S1 += gz.double().sum(dim=(0, 2, 3))
                S2 += (gz.double() * xhat.double()).sum(dim=(0, 2, 3))
                del y, xhat, gz
        grad_gamma = S2.to(gamma.dtype)
        grad_beta = S1.to(beta.dtype)
        mean_gz = (S1 / n).to(x.dtype).view(1, -1, 1, 1)
        mean_gzx = (S2 / n).to(x.dtype).view(1, -1, 1, 1)
        need_x = ctx.needs_input_grad[0]
        grad_x = torch.zeros_like(x) if need_x else None
        grad_w = [torch.zeros_like(w) for w in weights]
        for r in range(0, C, chunk):
            xc = x[:, :, r:r + chunk].detach().requires_grad_(need_x)
            ws = [w.detach().requires_grad_(True) for w in weights]
            with torch.enable_grad():
                y = _conv(xc, ws)
            with torch.no_grad():
                xhat, gz = grad_z_of(r, y.detach())
                gy = g4 * s4 * (gz - mean_gz - xhat * mean_gzx)
                del xhat, gz
            inputs = ([xc] if need_x else []) + ws
            grads = torch.autograd.grad(y, inputs, gy)
            if need_x:
                grad_x[:, :, r:r + chunk] = grads[0]
                grads = grads[1:]
            for acc, gw in zip(grad_w, grads):
                acc += gw
            del y, gy, grads
        return (grad_x, grad_gamma, grad_beta, None, None, None, None, *grad_w)


def chunked_temporal_stage(module, x: Tensor) -> Tensor:
    """Exact chunked replacement for PatchEmbedding_v2's temporal stage.

    ``x`` is ``[B, 1, C, T]``; returns ``[B, 64, C, T_bins]``.
    """
    bn = module.temporal_norm[0]
    elu = module.temporal_norm[1]
    if not (isinstance(bn, torch.nn.BatchNorm2d) and isinstance(elu, torch.nn.ELU)
            and float(elu.alpha) == 1.0 and bn.affine and bn.track_running_stats):
        raise RuntimeError("Unexpected PatchEmbedding_v2 temporal_norm layout")
    if tuple(br.kernel_size[1] for br in module.temporal_branches) != _KERNELS or any(
        br.bias is not None for br in module.temporal_branches
    ):
        raise RuntimeError("Unexpected PatchEmbedding_v2 temporal branches")
    bins = module._T_BINS
    B, _, C, T = x.shape
    chunk = _row_chunk(B, C, T)
    weights = [br.weight for br in module.temporal_branches]
    if bn.training:
        stats: list = []
        out = _ChunkedTemporalStageTrain.apply(
            x, bn.weight, bn.bias, bins, bn.eps, chunk, stats, *weights
        )
        mean, var_unbiased = stats[0]
        with torch.no_grad():
            bn.num_batches_tracked.add_(1)
            factor = (
                1.0 / float(bn.num_batches_tracked)
                if bn.momentum is None else bn.momentum
            )
            bn.running_mean.mul_(1 - factor).add_(mean.to(bn.running_mean.dtype), alpha=factor)
            bn.running_var.mul_(1 - factor).add_(var_unbiased.to(bn.running_var.dtype), alpha=factor)
        return out
    # Eval mode: running statistics, every op is row-independent.
    if torch.is_grad_enabled() and x.requires_grad:
        # Reconstruction: the frozen eval-mode readout sits
        # between a trainable LoRA and the loss, so autograd would keep every
        # [B,64,rows,250] activation of every chunk.  Checkpoint each row chunk
        # instead: backward recomputes one chunk at a time with the same frozen
        # weights and running statistics, so values and gradients are identical.
        from torch.utils.checkpoint import checkpoint

        def _chunk_fn(xc, *ws):
            return _elu_pool(bn(_conv(xc, ws)), bins)

        outs = [
            checkpoint(_chunk_fn, x[:, :, r:r + chunk], *weights, use_reentrant=False)
            for r in range(0, C, chunk)
        ]
        return torch.cat(outs, dim=2)
    outs = []
    for r in range(0, C, chunk):
        y = _conv(x[:, :, r:r + chunk], weights)
        outs.append(_elu_pool(bn(y), bins))
        del y
    return torch.cat(outs, dim=2)


def chunked_frozen_forward(module, fn, eeg: Tensor, *args, **kwargs):
    """Run ``fn(eeg_chunk, *arg_chunks, **kwarg_chunks)`` over batch chunks.

    Used only for a frozen (no trainable parameter), eval-mode module, so the
    concatenated result equals the unchunked forward.  Tensor positional /
    keyword arguments whose first dim equals the batch are sliced alongside.
    """
    batch = eeg.shape[0]
    size = int(os.environ.get("BHA_TVSD_BRAIN_CHUNK", "256"))
    if (
        batch <= size
        or module.training
        or any(p.requires_grad for p in module.parameters())
    ):
        return fn(eeg, *args, **kwargs)

    def part(value, s):
        if isinstance(value, Tensor) and value.ndim > 0 and value.shape[0] == batch:
            return value[s]
        return value

    pieces = []
    for start in range(0, batch, size):
        s = slice(start, start + size)
        pieces.append(fn(eeg[s], *(part(a, s) for a in args),
                         **{k: part(v, s) for k, v in kwargs.items()}))
    if isinstance(pieces[0], tuple):
        return tuple(torch.cat(items, dim=0) for items in zip(*pieces))
    return torch.cat(pieces, dim=0)
