"""
 Copyright (c) 2022, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""

import logging
import torch
import torch.distributed.nn
from torch import distributed as dist, nn as nn
from torch.nn import functional as F


# ---------------------------------------------------------------------------
# Memory-efficient chunked CLIP loss
# ---------------------------------------------------------------------------

class _ChunkedClipLossFn(torch.autograd.Function):
    """Symmetric InfoNCE loss that never materialises the full N×N similarity
    matrix.  Instead it processes the matrix in row-chunks of size `chunk_size`,
    keeping peak extra VRAM at O(chunk × N) rather than O(N²).

    Gradients are computed analytically inside forward() (with no_grad) and
    stored for backward(), so autograd only sees a single scalar → scalar edge.
    This includes the gradient for logit_scale (the learnable temperature).

    Memory comparison (N=16384, D=1024, chunk=4096):
      Standard ClipLoss  : ~2 × N² × 4 B ≈ 2 GB  (logits + softmax)
      ChunkedClipLoss    : ~2 × chunk × N × 4 B ≈ 512 MB  peak per chunk
    """

    @staticmethod
    def forward(ctx, q, k, logit_scale, chunk_size, fwd_weight):
        """
        q            : [N, D]  EEG features     (may require grad)
        k            : [N, D]  Image features   (usually no grad)
        logit_scale  : scalar tensor  temperature (e.g. exp(log_scale)), may require grad
        chunk_size   : int     rows processed per step
        fwd_weight   : float   weight for q→k direction (0.5 = symmetric)
        """
        N, D = q.shape
        ls = logit_scale.item()
        device = q.device
        dtype = q.dtype
        w_fwd = fwd_weight
        w_bwd = 1.0 - fwd_weight

        grad_q  = torch.zeros(N, D, device=device, dtype=dtype)
        grad_k  = torch.zeros(N, D, device=device, dtype=dtype) if k.requires_grad else None
        grad_ls = torch.zeros(1, device=device, dtype=dtype)
        total_loss = 0.0

        with torch.no_grad():
            # ── Direction 1: q → k ────────────────────────────────────────────
            for i in range(0, N, chunk_size):
                end = min(i + chunk_size, N)
                c = end - i
                q_chunk = q[i:end]                           # [c, D]
                s = q_chunk @ k.T                            # [c, N]  (no ls yet)
                sim = ls * s                                 # [c, N]
                log_p = F.log_softmax(sim, dim=-1)           # [c, N]
                p = log_p.exp()                              # [c, N]

                label_cols = torch.arange(i, end, device=device)
                chunk_rows = torch.arange(c, device=device)
                total_loss -= log_p[chunk_rows, label_cols].sum().item() * w_fwd / N

                grad_ls += (s[chunk_rows, label_cols] - (p * s).sum(dim=-1)).sum() * w_fwd / N

                p[chunk_rows, label_cols] -= 1.0             # p → (p - one_hot)
                grad_q[i:end] += (ls * w_fwd / N) * (p @ k)
                if grad_k is not None:
                    grad_k += (ls * w_fwd / N) * (p.T @ q_chunk)

            # ── Direction 2: k → q ────────────────────────────────────────────
            for i in range(0, N, chunk_size):
                end = min(i + chunk_size, N)
                c = end - i
                k_chunk = k[i:end]                           # [c, D]
                s = k_chunk @ q.T                            # [c, N]
                sim = ls * s
                log_p = F.log_softmax(sim, dim=-1)
                p = log_p.exp()

                label_cols = torch.arange(i, end, device=device)
                chunk_rows = torch.arange(c, device=device)
                total_loss -= log_p[chunk_rows, label_cols].sum().item() * w_bwd / N

                grad_ls += (s[chunk_rows, label_cols] - (p * s).sum(dim=-1)).sum() * w_bwd / N

                p[chunk_rows, label_cols] -= 1.0
                grad_q += (ls * w_bwd / N) * (p.T @ k_chunk)
                if grad_k is not None:
                    grad_k[i:end] += (ls * w_bwd / N) * (p @ q)

        # grad_ls sign: the loss decreases when ls increases (sharper softmax),
        # so ∂L/∂ls is negative — negate to get ∂(-log_p_correct)/∂ls.
        grad_ls = -grad_ls

        ctx.save_for_backward(
            grad_q,
            grad_k if grad_k is not None else torch.empty(0),
            grad_ls,
        )
        ctx._has_grad_k = grad_k is not None
        loss_tensor = torch.tensor(total_loss, device=device, dtype=dtype)
        return loss_tensor

    @staticmethod
    def backward(ctx, grad_output):
        grad_q, grad_k_stored, grad_ls = ctx.saved_tensors
        scale = grad_output
        g_q  = grad_q * scale
        g_k  = (grad_k_stored * scale) if ctx._has_grad_k else None
        g_ls = grad_ls.squeeze() * scale   # scalar gradient for logit_scale
        # Return gradients for (q, k, logit_scale, chunk_size, fwd_weight)
        return g_q, g_k, g_ls, None, None


class ChunkedClipLoss(nn.Module):
    """Drop-in replacement for ClipLoss that avoids the full N×N matrix.

    Use when batch_size is large enough to OOM on the standard ClipLoss.
    The `chunk_size` controls the trade-off between speed and memory:
      - smaller chunk  → less VRAM,  more kernel launches (slower)
      - larger chunk   → more VRAM,  fewer kernel launches (faster)
    A good default is 4096.
    """

    def __init__(self, chunk_size: int = 4096, fwd_weight: float = 0.5):
        super().__init__()
        self.chunk_size = chunk_size
        self.fwd_weight = fwd_weight

    def forward(self, image_features, text_features, logit_scale):
        return _ChunkedClipLossFn.apply(
            image_features, text_features, logit_scale, self.chunk_size,
            self.fwd_weight,
        )

try:
    import horovod.torch as hvd
except ImportError:
    hvd = None


def gather_features(
    image_features,
    text_features,
    local_loss=False,
    gather_with_grad=False,
    rank=0,
    world_size=1,
    use_horovod=False,
):
    if use_horovod:
        assert hvd is not None, "Please install horovod"
        if gather_with_grad:
            all_image_features = hvd.allgather(image_features)
            all_text_features = hvd.allgather(text_features)
        else:
            with torch.no_grad():
                all_image_features = hvd.allgather(image_features)
                all_text_features = hvd.allgather(text_features)
            if not local_loss:
                # ensure grads for local rank when all_* features don't have a gradient
                gathered_image_features = list(
                    all_image_features.chunk(world_size, dim=0)
                )
                gathered_text_features = list(
                    all_text_features.chunk(world_size, dim=0)
                )
                gathered_image_features[rank] = image_features
                gathered_text_features[rank] = text_features
                all_image_features = torch.cat(gathered_image_features, dim=0)
                all_text_features = torch.cat(gathered_text_features, dim=0)
    else:
        # We gather tensors from all gpus
        if gather_with_grad:
            all_image_features = torch.cat(
                torch.distributed.nn.all_gather(image_features), dim=0
            )
            all_text_features = torch.cat(
                torch.distributed.nn.all_gather(text_features), dim=0
            )
        else:
            gathered_image_features = [
                torch.zeros_like(image_features) for _ in range(world_size)
            ]
            gathered_text_features = [
                torch.zeros_like(text_features) for _ in range(world_size)
            ]
            dist.all_gather(gathered_image_features, image_features)
            dist.all_gather(gathered_text_features, text_features)
            if not local_loss:
                # ensure grads for local rank when all_* features don't have a gradient
                gathered_image_features[rank] = image_features
                gathered_text_features[rank] = text_features
            all_image_features = torch.cat(gathered_image_features, dim=0)
            all_text_features = torch.cat(gathered_text_features, dim=0)

    return all_image_features, all_text_features


class ClipLoss(nn.Module):
    def __init__(
        self,
        local_loss=False,
        gather_with_grad=False,
        cache_labels=False,
        rank=0,
        world_size=1,
        use_horovod=False,
        fwd_weight=0.5,
    ):
        super().__init__()
        self.local_loss = local_loss
        self.gather_with_grad = gather_with_grad
        self.cache_labels = cache_labels
        self.rank = rank
        self.world_size = world_size
        self.use_horovod = use_horovod
        self.fwd_weight = fwd_weight

        # cache state
        self.prev_num_logits = 0
        self.labels = {}

    def forward(self, image_features, text_features, logit_scale):
        device = image_features.device
        if self.world_size > 1:
            all_image_features, all_text_features = gather_features(
                image_features,
                text_features,
                self.local_loss,
                self.gather_with_grad,
                self.rank,
                self.world_size,
                self.use_horovod,
            )

            if self.local_loss:
                logits_per_image = logit_scale * image_features @ all_text_features.T
                logits_per_text = logit_scale * text_features @ all_image_features.T
            else:
                logits_per_image = (
                    logit_scale * all_image_features @ all_text_features.T
                )
                logits_per_text = logits_per_image.T
        else:
            logits_per_image = logit_scale * image_features @ text_features.T
            logits_per_text = logit_scale * text_features @ image_features.T

        # calculated ground-truth and cache if enabled
        num_logits = logits_per_image.shape[0]
        if self.prev_num_logits != num_logits or device not in self.labels:
            labels = torch.arange(num_logits, device=device, dtype=torch.long)
            if self.world_size > 1 and self.local_loss:
                labels = labels + num_logits * self.rank
            if self.cache_labels:
                self.labels[device] = labels
                self.prev_num_logits = num_logits
        else:
            labels = self.labels[device]

        w = self.fwd_weight
        total_loss = (
            w * F.cross_entropy(logits_per_image, labels)
            + (1.0 - w) * F.cross_entropy(logits_per_text, labels)
        )
        return total_loss
