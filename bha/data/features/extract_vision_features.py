#!/usr/bin/env python3
"""Extract and cache CLS-token features from pretrained vision models.

Supports: dinov1b, dinov2b, dinov2l, dinov2g, clip_hf, ijepa, mae,
          mocov3b, clipl, mocov3l, proj_cls, internvl, unilip,
          dfn, pecore, siglip2, evaclip_e, internvit6b.

Shallow Alignment (Du et al. 2026):
    --layer N   extracts from intermediate transformer block N (0-indexed)
    --layer final  (default) uses the model's final-layer output

Usage:
    python extract_vision_features.py \
        --model_type dinov2b \
        --ckpt_path /path/to/dinov2-vit-b.pth \
        --img_dir_train /path/to/training_images \
        --img_dir_test /path/to/test_images \
        --save_dir /path/to/cache \
        --gpu cuda:0

    # Intermediate layer extraction (Shallow Alignment):
    python extract_vision_features.py \
        --model_type mae --layer 12 \
        --ckpt_path /path/to/mae_vitl.pth \
        --img_dir_train ... --img_dir_test ... --save_dir ... --gpu cuda:0
"""

import argparse
import math
import os
import sys
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
SIGLIP_MEAN = (0.5, 0.5, 0.5)
SIGLIP_STD = (0.5, 0.5, 0.5)

# dim: output dim at final layer (may differ from hidden_dim for models
#      with a projection head, e.g. proj_cls 1280→1024).
# hidden_dim: transformer hidden size (same across all blocks).
#      For intermediate extraction the feature dim is always hidden_dim.
# num_layers: total number of transformer blocks (for --layer validation).
MODEL_REGISTRY = {
    'dinov1b':  {'dim': 768,  'hidden_dim': 768,  'num_layers': 12, 'input_size': 224, 'norm': 'imagenet', 'has_cls': True},
    'dinov2b':  {'dim': 768,  'hidden_dim': 768,  'num_layers': 12, 'input_size': 518, 'norm': 'imagenet', 'has_cls': True},
    'dinov2l':  {'dim': 1024, 'hidden_dim': 1024, 'num_layers': 24, 'input_size': 518, 'norm': 'imagenet', 'has_cls': True},
    'dinov2g':  {'dim': 1536, 'hidden_dim': 1536, 'num_layers': 40, 'input_size': 518, 'norm': 'imagenet', 'has_cls': True},
    'clip_hf':  {'dim': 1024, 'hidden_dim': 1024, 'num_layers': 24, 'input_size': 224, 'norm': 'clip',     'has_cls': True},
    'ijepa':    {'dim': 1280, 'hidden_dim': 1280, 'num_layers': 32, 'input_size': 224, 'norm': 'imagenet', 'has_cls': False},
    'mae':      {'dim': 1024, 'hidden_dim': 1024, 'num_layers': 24, 'input_size': 224, 'norm': 'imagenet', 'has_cls': True},
    'mocov3b':  {'dim': 768,  'hidden_dim': 768,  'num_layers': 12, 'input_size': 224, 'norm': 'imagenet', 'has_cls': True},
    'clipl':    {'dim': 768,  'hidden_dim': 768,  'num_layers': 24, 'input_size': 224, 'norm': 'clip',     'has_cls': True},
    'mocov3l':  {'dim': 1024, 'hidden_dim': 1024, 'num_layers': 24, 'input_size': 224, 'norm': 'imagenet', 'has_cls': True},
    'proj_cls': {'dim': 1024, 'hidden_dim': 1280, 'num_layers': 32, 'input_size': 224, 'norm': 'clip',     'has_cls': True},
    'internvl': {'dim': 1024, 'hidden_dim': 1024, 'num_layers': 24, 'input_size': 448, 'norm': 'imagenet', 'has_cls': True},
    'unilip':   {'dim': 1024, 'hidden_dim': 1024, 'num_layers': 24, 'input_size': 448, 'norm': 'imagenet', 'has_cls': True},
    'dfn':      {'dim': 768,  'hidden_dim': 768,  'num_layers': 12, 'input_size': 224, 'norm': 'clip',     'has_cls': True},
    'pecore':   {'dim': 1280, 'hidden_dim': 1536, 'num_layers': 50, 'input_size': 448, 'norm': 'clip',     'has_cls': False},
    'siglip2':  {'dim': 1536, 'hidden_dim': 1536, 'num_layers': 40, 'input_size': 256, 'norm': 'siglip',   'has_cls': False},
    'evaclip_e':  {'dim': 1024, 'hidden_dim': 1792, 'num_layers': 64, 'input_size': 224, 'norm': 'clip',   'has_cls': True},
    'internvit6b': {'dim': 3200, 'hidden_dim': 3200, 'num_layers': 45, 'input_size': 448, 'norm': 'imagenet', 'has_cls': True},
}


# ═══════════════════════════════════════════════════════════════════════════
# Minimal I-JEPA ViT (no CLS token) — derived from REPA/models/jepa.py
# ═══════════════════════════════════════════════════════════════════════════

def _get_2d_sincos_pos_embed(embed_dim, grid_size):
    import numpy as np
    grid_h = np.arange(grid_size, dtype=float)
    grid_w = np.arange(grid_size, dtype=float)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0).reshape([2, 1, grid_size, grid_size])
    emb_h = _sincos_from_grid(embed_dim // 2, grid[0].flatten())
    emb_w = _sincos_from_grid(embed_dim // 2, grid[1].flatten())
    return np.concatenate([emb_h, emb_w], axis=1)


def _sincos_from_grid(embed_dim, pos):
    import numpy as np
    omega = np.arange(embed_dim // 2, dtype=float) / (embed_dim / 2.)
    omega = 1. / 10000**omega
    out = np.einsum('m,d->md', pos.reshape(-1), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


class _IJEPAPatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=14, embed_dim=1280):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class _IJEPABlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x):
        x2, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x))
        x = x + x2
        x = x + self.mlp(self.norm2(x))
        return x


class IJEPAViT(nn.Module):
    """Minimal I-JEPA ViT (no CLS token)."""

    def __init__(self, img_size=224, patch_size=14, embed_dim=1280,
                 depth=32, num_heads=16, mlp_ratio=4.):
        super().__init__()
        self.patch_embed = _IJEPAPatchEmbed(img_size, patch_size, embed_dim)
        n = self.patch_embed.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, n, embed_dim),
                                      requires_grad=False)
        pe = _get_2d_sincos_pos_embed(embed_dim, int(n**0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pe).float().unsqueeze(0))
        self.blocks = nn.ModuleList([
            _IJEPABlock(embed_dim, num_heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.patch_embed(x) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)  # [B, N_patches, D]


# ═══════════════════════════════════════════════════════════════════════════
# InternViT — shared by InternVL and UniLIP
# ═══════════════════════════════════════════════════════════════════════════

class _InternAttention(nn.Module):
    def __init__(self, hidden_size, num_heads):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=True)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn_out = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
        return self.proj(attn_out.transpose(1, 2).reshape(B, N, C))


class _InternMLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, intermediate_size, bias=True)
        self.fc2 = nn.Linear(intermediate_size, hidden_size, bias=True)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class _InternEncoderLayer(nn.Module):
    def __init__(self, hidden_size, num_heads, intermediate_size):
        super().__init__()
        self.ls1 = nn.Parameter(torch.ones(hidden_size))
        self.ls2 = nn.Parameter(torch.ones(hidden_size))
        self.attn = _InternAttention(hidden_size, num_heads)
        self.mlp = _InternMLP(hidden_size, intermediate_size)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)

    def forward(self, x):
        x = x + self.ls1 * self.attn(self.norm1(x))
        x = x + self.ls2 * self.mlp(self.norm2(x))
        return x


class InternViT(nn.Module):
    """InternViT used by InternVL3-2B and UniLIP-2B/3B."""

    def __init__(self, hidden_size=1024, num_heads=16, intermediate_size=4096,
                 num_layers=24, image_size=448, patch_size=14):
        super().__init__()
        n_patches = (image_size // patch_size) ** 2
        self.class_embedding = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.position_embedding = nn.Parameter(
            torch.zeros(1, n_patches + 1, hidden_size))
        self.patch_embedding = nn.Conv2d(
            3, hidden_size, kernel_size=patch_size, stride=patch_size, bias=True)
        self.layers = nn.ModuleList([
            _InternEncoderLayer(hidden_size, num_heads, intermediate_size)
            for _ in range(num_layers)])

    def forward(self, pixel_values):
        B = pixel_values.shape[0]
        x = self.patch_embedding(pixel_values).flatten(2).transpose(1, 2)
        x = torch.cat([self.class_embedding.expand(B, -1, -1), x], dim=1)
        x = x + self.position_embedding
        for layer in self.layers:
            x = layer(x)
        return x  # [B, 1+N_patches, hidden_size]


# ═══════════════════════════════════════════════════════════════════════════
# PE-Core ViT-G/14 (Perception Encoder, Meta)
# ═══════════════════════════════════════════════════════════════════════════

class _PECoreBlock(nn.Module):
    def __init__(self, width, heads, mlp_dim):
        super().__init__()
        self.ln_1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=False)
        self.ln_2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, width),
        )

    def forward(self, x):
        x = x + self.attn(self.ln_1(x), self.ln_1(x), self.ln_1(x))[0]
        x = x + self.mlp(self.ln_2(x))
        return x


class _PECoreAttnPool(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.probe = nn.Parameter(torch.zeros(1, 1, width))
        self.attn = nn.MultiheadAttention(width, heads, batch_first=False)
        self.layernorm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, width * 4),
            nn.GELU(),
            nn.Linear(width * 4, width),
        )

    def forward(self, x):
        # x: [L, B, D]  (seq_first for nn.MultiheadAttention)
        B = x.shape[1]
        q = self.probe.permute(1, 0, 2).expand(-1, B, -1)  # [1, B, D]
        out = self.attn(q, x, x)[0]  # [1, B, D]
        out = out + self.mlp(self.layernorm(out))
        return out.squeeze(0)  # [B, D]


class PECoreViT(nn.Module):
    """Perception Encoder Core ViT-G/14 (Meta, 2025)."""

    def __init__(self, width=1536, depth=50, heads=16, mlp_dim=8960,
                 image_size=448, patch_size=14, attn_pool_heads=8,
                 clip_dim=1280):
        super().__init__()
        n_patches = (image_size // patch_size) ** 2
        self.conv1 = nn.Conv2d(3, width, kernel_size=patch_size,
                               stride=patch_size, bias=False)
        self.positional_embedding = nn.Parameter(
            torch.zeros(n_patches, width))
        self.ln_pre = nn.LayerNorm(width)

        self.resblocks = nn.ModuleList([
            _PECoreBlock(width, heads, mlp_dim) for _ in range(depth)])

        self.attn_pool = _PECoreAttnPool(width, attn_pool_heads)
        self.ln_post = nn.LayerNorm(width)
        self.proj = nn.Parameter(torch.zeros(width, clip_dim))

    def forward(self, x):
        x = self.conv1(x)  # [B, D, H, W]
        x = x.flatten(2).transpose(1, 2)  # [B, N, D]
        x = x + self.positional_embedding
        x = self.ln_pre(x)
        x = x.permute(1, 0, 2)  # [N, B, D] — seq-first for MHA
        for blk in self.resblocks:
            x = blk(x)
        x = self.attn_pool(x)  # [B, D]
        x = self.ln_post(x)
        x = x @ self.proj  # [B, clip_dim]
        return x


# ═══════════════════════════════════════════════════════════════════════════
# EVA02-CLIP ViT-E/14 (EVA-CLIP, BAAI)
# ═══════════════════════════════════════════════════════════════════════════

class _EVACLIPBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.attn.q_bias = nn.Parameter(torch.zeros(dim))
        self.attn.v_bias = nn.Parameter(torch.zeros(dim))
        self.attn.proj = nn.Linear(dim, dim)
        self.attn.num_heads = num_heads
        self.attn.head_dim = dim // num_heads
        self.attn.scale = self.attn.head_dim ** -0.5
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(dim, mlp_dim)
        self.mlp.fc2 = nn.Linear(mlp_dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        # Attention with fused QKV and q/v bias (no k bias)
        h = self.norm1(x)
        qkv_bias = torch.cat([
            self.attn.q_bias,
            torch.zeros_like(self.attn.v_bias),
            self.attn.v_bias])
        qkv = F.linear(h, self.attn.qkv.weight, qkv_bias)
        qkv = qkv.reshape(B, N, 3, self.attn.num_heads,
                           self.attn.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn_out = F.scaled_dot_product_attention(
            q, k, v, scale=self.attn.scale)
        attn_out = attn_out.transpose(1, 2).reshape(B, N, C)
        x = x + self.attn.proj(attn_out)
        # MLP
        h = self.norm2(x)
        x = x + self.mlp.fc2(F.gelu(self.mlp.fc1(h)))
        return x


class EVACLIPViT(nn.Module):
    """EVA02-CLIP ViT-E/14 vision encoder."""

    def __init__(self, img_size=224, patch_size=14, embed_dim=1792,
                 depth=64, num_heads=16, mlp_dim=15360, proj_dim=1024):
        super().__init__()
        n_patches = (img_size // patch_size) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, embed_dim))
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(
            3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.blocks = nn.ModuleList([
            _EVACLIPBlock(embed_dim, num_heads, mlp_dim)
            for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, proj_dim)

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        cls_out = x[:, 0]
        return self.head(cls_out)


# ═══════════════════════════════════════════════════════════════════════════
# Hook-based intermediate layer extraction
# ═══════════════════════════════════════════════════════════════════════════

def _get_blocks(model, model_type):
    """Return the nn.ModuleList of transformer blocks for a given model."""
    if model_type in ('dinov1b', 'dinov2b', 'dinov2l', 'dinov2g',
                      'mae', 'mocov3b', 'mocov3l'):
        return model.blocks
    elif model_type == 'ijepa':
        return model.blocks
    elif model_type == 'clip_hf':
        return model.vision_model.encoder.layers
    elif model_type == 'dfn':
        if hasattr(model, 'vision_model'):
            return model.vision_model.encoder.layers
        return model.encoder.layers
    elif model_type == 'clipl':
        return model.visual.transformer.resblocks
    elif model_type == 'proj_cls':
        return model.visual.transformer.resblocks
    elif model_type in ('internvl', 'unilip'):
        return model.layers
    elif model_type == 'pecore':
        return model.resblocks
    elif model_type == 'siglip2':
        return model.vision_model.encoder.layers
    elif model_type == 'evaclip_e':
        return model.blocks
    elif model_type == 'internvit6b':
        if hasattr(model, 'encoder'):
            return model.encoder.layers
        return model.layers
    else:
        raise ValueError(f"Cannot get blocks for model_type={model_type}")


def _get_final_norm(model, model_type):
    """Return the final LayerNorm that follows the last block (if any)."""
    if model_type in ('dinov1b', 'dinov2b', 'dinov2l', 'dinov2g',
                      'mae', 'mocov3b', 'mocov3l'):
        return model.norm
    elif model_type == 'ijepa':
        return model.norm
    elif model_type == 'clip_hf':
        return model.vision_model.post_layernorm
    elif model_type == 'dfn':
        if hasattr(model, 'vision_model'):
            return model.vision_model.post_layernorm
        return model.post_layernorm
    elif model_type == 'clipl':
        return model.visual.ln_post
    elif model_type == 'proj_cls':
        return model.visual.ln_post
    elif model_type in ('internvl', 'unilip'):
        return None  # no post-encoder LN; pre-norm architecture
    elif model_type == 'pecore':
        return model.ln_post
    elif model_type == 'siglip2':
        return model.vision_model.post_layernorm
    elif model_type == 'evaclip_e':
        return model.norm
    elif model_type == 'internvit6b':
        return None  # pre-norm architecture (RMSNorm inside each block)
    else:
        return None


def _make_intermediate_extract_fn(model, model_type, layer_idx, has_cls):
    """Build an extract_fn that captures output from an intermediate block.

    The hook captures the output of ``blocks[layer_idx]``, applies the model's
    final LayerNorm (if present), and returns the CLS token (or mean-pool for
    models without CLS).
    """
    blocks = _get_blocks(model, model_type)
    final_norm = _get_final_norm(model, model_type)
    _captured = {}

    def _hook(module, inp, out):
        if isinstance(out, tuple):
            out = out[0]
        _captured['value'] = out

    handle = blocks[layer_idx].register_forward_hook(_hook)

    def _extract(m, x):
        _captured.clear()
        # Run the full forward to trigger the hook.
        # We discard the final output and use the captured intermediate one.
        if model_type in ('dinov1b', 'dinov2b', 'dinov2l', 'dinov2g',
                          'mae', 'mocov3b', 'mocov3l'):
            m.forward_features(x)
        elif model_type == 'ijepa':
            m(x)
        elif model_type in ('clip_hf', 'dfn'):
            m(pixel_values=x)
        elif model_type in ('clipl', 'proj_cls'):
            m.encode_image(x)
        elif model_type in ('internvl', 'unilip'):
            m(x)
        elif model_type == 'pecore':
            m(x)
        elif model_type == 'siglip2':
            m(pixel_values=x)
        elif model_type == 'evaclip_e':
            m(x)
        elif model_type == 'internvit6b':
            m(pixel_values=x)

        h = _captured['value']  # [B, seq_len, D]
        if final_norm is not None:
            h = final_norm(h)
        if has_cls:
            return h[:, 0].float()
        else:
            return h.mean(1).float()

    return _extract, handle


# ═══════════════════════════════════════════════════════════════════════════
# Model loading
# ═══════════════════════════════════════════════════════════════════════════

def _fix_mocov3_state_dict(state_dict):
    """Strip 'module.base_encoder.' prefix from MoCo v3 checkpoint."""
    import timm.layers.pos_embed as tpe
    new_sd = {}
    for k, v in state_dict.items():
        if not k.startswith('module.base_encoder'):
            continue
        nk = k[len('module.base_encoder.'):]
        if 'head' in nk or nk.startswith('fc.'):
            continue
        new_sd[nk] = v
    return new_sd


def load_model(model_type, ckpt_path, device, layer='final'):
    """Load a pretrained vision model.

    Parameters
    ----------
    model_type : str
    ckpt_path : str
    device : torch.device
    layer : str or int
        ``'final'`` for the model's default output; an integer for
        intermediate block extraction (0-indexed, Shallow Alignment).

    Returns
    -------
    model : nn.Module
    extract_fn : callable(model, batch_tensor) -> [B, D] CLS features
    handle : hook handle (or None) — caller should ``handle.remove()``
             when done if not None.
    """
    import timm
    handle = None
    cfg = MODEL_REGISTRY[model_type]
    use_intermediate = (layer != 'final')

    def _audited_non_strict_load(module, state_dict, source):
        expected = module.state_dict()
        compatible = {
            key: value
            for key, value in state_dict.items()
            if key in expected and tuple(value.shape) == tuple(expected[key].shape)
        }
        coverage = len(compatible) / max(1, len(expected))
        if coverage < 0.9:
            raise RuntimeError(
                f'{source} checkpoint coverage too low: '
                f'{len(compatible)}/{len(expected)} ({coverage:.1%})'
            )
        result = module.load_state_dict(compatible, strict=False)
        print(
            f'[{source}] checkpoint audit: compatible='
            f'{len(compatible)}/{len(expected)} ({coverage:.1%}), '
            f'missing={len(result.missing_keys)}',
            flush=True,
        )

    if model_type == 'dinov1b':
        model = timm.create_model('vit_base_patch16_224', pretrained=False,
                                  num_classes=0)
        sd = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        sd = {k: v for k, v in sd.items()
              if not k.startswith('head.') and k != 'head'}
        _audited_non_strict_load(model, sd, model_type)
        model = model.to(device).eval()

        def _extract(m, x):
            return m.forward_features(x)[:, 0]
        extract_fn = _extract

    elif model_type.startswith('dinov2'):
        size_map = {'dinov2b': 'vit_base_patch14_dinov2',
                    'dinov2l': 'vit_large_patch14_dinov2',
                    'dinov2g': 'vit_giant_patch14_dinov2'}
        model = timm.create_model(size_map[model_type], pretrained=False,
                                  num_classes=0)
        sd = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        sd = {k: v for k, v in sd.items()
              if not k.startswith('head.') and k != 'mask_token'}
        _audited_non_strict_load(model, sd, model_type)
        model = model.to(device).eval()

        def _extract(m, x):
            return m.forward_features(x)[:, 0]
        extract_fn = _extract

    elif model_type == 'clip_hf':
        from transformers import CLIPVisionModel, CLIPVisionConfig
        config = CLIPVisionConfig(
            hidden_size=1024, intermediate_size=4096,
            num_hidden_layers=24, num_attention_heads=16,
            image_size=224, patch_size=14)
        model = CLIPVisionModel(config)
        sd = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        vision_sd = {}
        for k, v in sd.items():
            if k.startswith('vision_model.'):
                vision_sd[k[len('vision_model.'):]] = v
        if not vision_sd:
            vision_sd = sd
        model.load_state_dict(vision_sd, strict=False)
        model = model.to(device).eval()

        def _extract(m, x):
            out = m(pixel_values=x)
            return out.pooler_output
        extract_fn = _extract

    elif model_type == 'ijepa':
        model = IJEPAViT(img_size=224, patch_size=14, embed_dim=1280,
                         depth=32, num_heads=16, mlp_ratio=4.)
        raw = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        encoder_sd = raw.get('encoder', raw)
        sd = {}
        for k, v in encoder_sd.items():
            nk = k.replace('module.', '')
            sd[nk] = v
        _audited_non_strict_load(model, sd, model_type)
        model = model.to(device).eval()

        def _extract(m, x):
            patches = m(x)
            return patches.mean(1)
        extract_fn = _extract

    elif model_type == 'mae':
        model = timm.create_model('vit_large_patch16_224', pretrained=False,
                                  num_classes=0)
        raw = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        sd = raw.get('model', raw)
        sd = {k: v for k, v in sd.items()
              if not k.startswith('decoder_') and 'mask_token' not in k
              and not k.startswith('head.') and 'fc_norm' not in k}
        _audited_non_strict_load(model, sd, model_type)
        model = model.to(device).eval()

        def _extract(m, x):
            return m.forward_features(x)[:, 0]
        extract_fn = _extract

    elif model_type in ('mocov3b', 'mocov3l'):
        timm_name = ('vit_base_patch16_224' if model_type == 'mocov3b'
                      else 'vit_large_patch16_224')
        model = timm.create_model(timm_name, pretrained=False, num_classes=0)
        raw = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        sd = _fix_mocov3_state_dict(raw.get('state_dict', raw))
        if 'pos_embed' in sd:
            import timm.layers.pos_embed as tpe
            expected = model.pos_embed.shape
            if sd['pos_embed'].shape != expected:
                grid_size = int((expected[1] - 1) ** 0.5)
                sd['pos_embed'] = tpe.resample_abs_pos_embed(
                    sd['pos_embed'], [grid_size, grid_size])
        model.load_state_dict(sd, strict=False)
        model = model.to(device).eval()

        def _extract(m, x):
            return m.forward_features(x)[:, 0]
        extract_fn = _extract

    elif model_type == 'clipl':
        import clip as _clip
        clip_model, _ = _clip.load(ckpt_path, device=device, jit=False)
        clip_model = clip_model.eval()

        def _extract(m, x):
            return m.encode_image(x).float()
        model = clip_model
        extract_fn = _extract

    elif model_type == 'proj_cls':
        # OpenCLIP ViT-H-14 — the main CLIP backbone
        import open_clip
        clip_model, _, _ = open_clip.create_model_and_transforms(
            'ViT-H-14', pretrained=ckpt_path)
        clip_model = clip_model.to(device).eval()

        def _extract(m, x):
            return m.encode_image(x).float()
        model = clip_model
        extract_fn = _extract

    elif model_type in ('internvl', 'unilip'):
        model = InternViT(hidden_size=1024, num_heads=16,
                          intermediate_size=4096, num_layers=24,
                          image_size=448, patch_size=14)
        if ckpt_path.endswith('.safetensors'):
            from safetensors.torch import load_file as _load_sf
            raw = _load_sf(ckpt_path, device='cpu')
        else:
            raw = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        if isinstance(raw, dict) and 'model' in raw:
            raw = raw['model']
        # Strip 'encoder.' prefix (UniLIP) or 'vision_model.' prefix (InternVL)
        sd = {}
        for k, v in raw.items():
            nk = k
            for pfx in ('encoder.', 'vision_model.'):
                if nk.startswith(pfx):
                    nk = nk[len(pfx):]
            # Map InternVisionEncoder: encoder.layers.N -> layers.N
            if nk.startswith('encoder.'):
                nk = nk[len('encoder.'):]
            # Map embeddings: embeddings.class_embedding -> class_embedding, etc.
            if nk.startswith('embeddings.'):
                nk = nk[len('embeddings.'):]
            sd[nk] = v
        model.load_state_dict(sd, strict=False)
        model = model.to(device).eval()

        def _extract(m, x):
            out = m(x)       # [B, 1+N, D]
            return out[:, 0].float()  # CLS token
        extract_fn = _extract

    elif model_type == 'dfn':
        from transformers import CLIPVisionModel, CLIPVisionConfig
        if os.path.isdir(ckpt_path):
            config = CLIPVisionConfig.from_pretrained(ckpt_path)
            model = CLIPVisionModel(config)
            bin_path = os.path.join(ckpt_path, 'pytorch_model.bin')
            raw = torch.load(bin_path, map_location='cpu',
                             weights_only=False)
            # Hugging Face DFN directories contain a full CLIPModel state
            # dict (``vision_model.*``, ``text_model.*``, and projection
            # heads), whereas this branch intentionally instantiates only a
            # CLIPVisionModel.  Loading the full dict directly with
            # ``strict=False`` silently leaves every vision parameter at its
            # random initialization.  Strip the vision prefix and require all
            # CLIPVisionModel parameters to load.  ``position_ids`` is a
            # version-dependent non-persistent buffer and is ignored when it
            # is absent from the instantiated model state.
            if any(key.startswith('vision_model.') for key in raw):
                raw = {
                    key[len('vision_model.'):]: value
                    for key, value in raw.items()
                    if key.startswith('vision_model.')
                }
            expected = set(model.state_dict())
            raw = {key: value for key, value in raw.items() if key in expected}
            model.load_state_dict(raw, strict=True)
        else:
            config = CLIPVisionConfig(
                hidden_size=768, intermediate_size=3072,
                num_hidden_layers=12, num_attention_heads=12,
                image_size=224, patch_size=32, hidden_act='quick_gelu')
            model = CLIPVisionModel(config)
            raw = torch.load(ckpt_path, map_location='cpu',
                             weights_only=False)
            model.load_state_dict(raw, strict=False)
        model = model.to(device).eval()

        def _extract(m, x):
            return m(pixel_values=x).pooler_output.float()
        extract_fn = _extract

    elif model_type == 'pecore':
        model = PECoreViT(width=1536, depth=50, heads=16, mlp_dim=8960,
                          image_size=448, patch_size=14,
                          attn_pool_heads=8, clip_dim=1280)
        raw = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        # Remap from OpenCLIP-style keys: visual.transformer.resblocks.N → resblocks.N
        sd = {}
        for k, v in raw.items():
            if not k.startswith('visual.'):
                continue
            nk = k[len('visual.'):]
            nk = nk.replace('transformer.resblocks.', 'resblocks.')
            # MLP key remap: c_fc → 0, c_proj → 2 (nn.Sequential)
            nk = nk.replace('.mlp.c_fc.', '.mlp.0.')
            nk = nk.replace('.mlp.c_proj.', '.mlp.2.')
            sd[nk] = v
        model.load_state_dict(sd, strict=False)
        model = model.to(device).eval()

        def _extract(m, x):
            return m(x).float()
        extract_fn = _extract

    elif model_type == 'siglip2':
        from transformers import SiglipVisionModel
        if os.path.isdir(ckpt_path):
            model = SiglipVisionModel.from_pretrained(ckpt_path)
        else:
            from transformers import SiglipVisionConfig
            config = SiglipVisionConfig(
                hidden_size=1536, intermediate_size=6144,
                num_hidden_layers=40, num_attention_heads=16,
                image_size=256, patch_size=16)
            model = SiglipVisionModel(config)
            raw = torch.load(ckpt_path, map_location='cpu',
                             weights_only=False)
            model.load_state_dict(raw, strict=False)
        model = model.to(device).eval()

        def _extract(m, x):
            return m(pixel_values=x).pooler_output.float()
        extract_fn = _extract

    elif model_type == 'evaclip_e':
        # EVA02-CLIP-E (ViT-E/14, 64 layers, hidden 1792, proj 1024)
        model = EVACLIPViT(img_size=224, patch_size=14, embed_dim=1792,
                           depth=64, num_heads=16, mlp_dim=15360,
                           proj_dim=1024)
        raw = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        sd = {}
        for k, v in raw.items():
            if k.startswith('visual.'):
                sd[k[len('visual.'):]] = v
        model.load_state_dict(sd, strict=False)
        model = model.to(device).eval()

        def _extract(m, x):
            return m(x).float()
        extract_fn = _extract

    elif model_type == 'internvit6b':
        # InternViT-6B-448px-V1-5 (45 layers, hidden 3200, 25 heads)
        # Load using the model's own code via transformers AutoModel, or
        # build a standalone version compatible with the checkpoint.
        sys.path.insert(0, ckpt_path)
        try:
            from transformers import AutoModel
            model = AutoModel.from_pretrained(
                ckpt_path, torch_dtype=torch.float32,
                trust_remote_code=True)
        except Exception:
            # Fallback: build InternViT with matching architecture
            model = InternViT(hidden_size=3200, num_heads=25,
                              intermediate_size=12800, num_layers=45,
                              image_size=448, patch_size=14)
            from safetensors.torch import load_file as _load_sf
            raw = _load_sf(
                os.path.join(ckpt_path, 'model-00001-of-00003.safetensors'),
                device='cpu')
            for sf in sorted(os.listdir(ckpt_path)):
                if sf.endswith('.safetensors') and sf != 'model-00001-of-00003.safetensors':
                    raw.update(_load_sf(os.path.join(ckpt_path, sf),
                                        device='cpu'))
            sd = {}
            for k, v in raw.items():
                nk = k
                for pfx in ('vision_model.', 'encoder.'):
                    if nk.startswith(pfx):
                        nk = nk[len(pfx):]
                if nk.startswith('embeddings.'):
                    nk = nk[len('embeddings.'):]
                sd[nk] = v
            model.load_state_dict(sd, strict=False)
        model = model.to(device).eval()

        def _extract(m, x):
            out = m(pixel_values=x)
            if hasattr(out, 'pooler_output') and out.pooler_output is not None:
                return out.pooler_output.float()
            if hasattr(out, 'last_hidden_state'):
                return out.last_hidden_state[:, 0].float()
            return out[:, 0].float()
        extract_fn = _extract

    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    # Wrap with intermediate extraction if requested
    if use_intermediate:
        layer_idx = int(layer)
        extract_fn, handle = _make_intermediate_extract_fn(
            model, model_type, layer_idx, cfg['has_cls'])

    return model, extract_fn, handle


# ═══════════════════════════════════════════════════════════════════════════
# Image listing and preprocessing
# ═══════════════════════════════════════════════════════════════════════════

def list_images(img_dir, split):
    """List image paths in the same order as EEGDataset.

    For train: all images in all class folders (sorted).
    For test: first image per class folder.
    If img_dir is a flat image directory, return all image files sorted.
    """
    flat_imgs = sorted([
        f for f in os.listdir(img_dir)
        if os.path.isfile(os.path.join(img_dir, f))
        and f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ])
    if flat_imgs:
        return [os.path.join(img_dir, f) for f in flat_imgs]

    folders = sorted([d for d in os.listdir(img_dir)
                      if os.path.isdir(os.path.join(img_dir, d))])
    paths = []
    for folder in folders:
        fp = os.path.join(img_dir, folder)
        imgs = sorted([f for f in os.listdir(fp)
                       if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        if split == 'train':
            for im in imgs:
                paths.append(os.path.join(fp, im))
        elif imgs:
            paths.append(os.path.join(fp, imgs[0]))
    return paths


def _pad_to_square(image, fill=(128, 128, 128)):
    width, height = image.size
    if width == height:
        return image
    side = max(width, height)
    canvas = Image.new(image.mode, (side, side), fill)
    canvas.paste(image, ((side - width) // 2, (side - height) // 2))
    return canvas


def build_preprocess(input_size, norm_type, square_mode='none'):
    if norm_type == 'clip':
        mean, std = CLIP_MEAN, CLIP_STD
    elif norm_type == 'siglip':
        mean, std = SIGLIP_MEAN, SIGLIP_STD
    else:
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    if square_mode == 'resize':
        first_steps = [
            transforms.Resize((input_size, input_size),
                              interpolation=transforms.InterpolationMode.BICUBIC),
        ]
    elif square_mode == 'pad':
        first_steps = [
            transforms.Lambda(_pad_to_square),
            transforms.Resize(input_size,
                              interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(input_size),
        ]
    elif square_mode == 'none':
        first_steps = [
            transforms.Resize(input_size,
                              interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(input_size),
        ]
    else:
        raise ValueError('--image_square_mode must be one of: resize, pad, none')
    return transforms.Compose([
        *first_steps,
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


# ═══════════════════════════════════════════════════════════════════════════
# Extraction and caching
# ═══════════════════════════════════════════════════════════════════════════

def validate_cache(path, expected_dim):
    """Return True if cached file is valid."""
    if not os.path.exists(path):
        return False
    try:
        data = torch.load(path, map_location='cpu', weights_only=False)
        t = data['cls_features'] if isinstance(data, dict) else data
        if t.ndim != 2 or t.shape[-1] != expected_dim:
            return False
        file_mb = os.path.getsize(path) / (1024 * 1024)
        expected_mb = t.shape[0] * t.shape[1] * 4 / (1024 * 1024)
        if file_mb > expected_mb * 3:
            return False
        return True
    except Exception:
        return False


class _ImageDataset(Dataset):
    def __init__(self, img_paths, preprocess):
        self.img_paths = img_paths
        self.preprocess = preprocess

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        return self.preprocess(Image.open(self.img_paths[idx]).convert('RGB'))


@torch.no_grad()
def extract_features(model, extract_fn, preprocess, img_paths, device,
                     batch_size=128, num_workers=8):
    """Extract features using a DataLoader for parallel CPU preprocessing."""
    dataset = _ImageDataset(img_paths, preprocess)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=4 if num_workers > 0 else None,
        persistent_workers=num_workers > 0,
        drop_last=False,
    )
    all_feats = []
    done = 0
    n = len(img_paths)
    for x in loader:
        x = x.to(device, non_blocking=True)
        feats = extract_fn(model, x)
        all_feats.append(feats.cpu().float())
        done += x.size(0)
        print(f"  {done}/{n}", end="\r", flush=True)
    features = torch.cat(all_feats, dim=0)
    print()
    return features


def feature_filename(model_type, layer, split, square_mode='none'):
    """Build the cache filename with per-model subdirectory."""
    suffix = f'_{square_mode}_square' if square_mode in {'resize', 'pad'} else ''
    if layer == 'final':
        return os.path.join(model_type, f'{model_type}_cls_{split}{suffix}.pt')
    return os.path.join(model_type, f'{model_type}_layer{layer}_cls_{split}{suffix}.pt')


def effective_dim(model_type, layer):
    """Return the feature dimension for the given model and layer choice."""
    cfg = MODEL_REGISTRY[model_type]
    if layer == 'final':
        return cfg['dim']
    return cfg['hidden_dim']


def main():
    parser = argparse.ArgumentParser(description='Extract vision model features')
    parser.add_argument('--model_type', required=True,
                        choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument('--ckpt_path', required=True)
    parser.add_argument('--img_dir_train', required=True)
    parser.add_argument('--img_dir_test', required=True)
    parser.add_argument('--save_dir', required=True)
    parser.add_argument('--gpu', default='cuda:0')
    parser.add_argument('--batch_size', type=int, default=-1,
                        help='Batch size for extraction. Default: auto (128 for 224px, 64 for 518px)')
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--layer', default='final',
                        help='Transformer block to extract from (0-indexed int '
                             'or "final"). Shallow Alignment uses intermediate '
                             'layers for better EEG-image retrieval.')
    parser.add_argument('--image_square_mode',
                        default=os.environ.get('BHA_IMAGE_SQUARE_MODE', 'none'),
                        choices=['resize', 'pad', 'none'],
                        help='How to adapt non-square images before model input.')
    args = parser.parse_args()

    cfg = MODEL_REGISTRY[args.model_type]
    layer = args.layer
    if layer != 'final':
        layer_idx = int(layer)
        n_layers = cfg['num_layers']
        if layer_idx < 0 or layer_idx >= n_layers:
            print(f"[ERROR] --layer {layer_idx} out of range for "
                  f"{args.model_type} (0..{n_layers - 1})")
            sys.exit(1)

    dim = effective_dim(args.model_type, layer)

    if args.batch_size == -1:
        args.batch_size = 64 if cfg['input_size'] >= 448 else 128
    device = torch.device(args.gpu if torch.cuda.is_available() else 'cpu')

    train_path = os.path.join(args.save_dir,
                              feature_filename(args.model_type, layer, 'train',
                                               args.image_square_mode))
    test_path = os.path.join(args.save_dir,
                             feature_filename(args.model_type, layer, 'test',
                                              args.image_square_mode))
    os.makedirs(os.path.dirname(train_path), exist_ok=True)

    train_ok = validate_cache(train_path, dim)
    test_ok = validate_cache(test_path, dim)

    layer_tag = f" layer={layer}" if layer != 'final' else ''
    if train_ok and test_ok:
        t = torch.load(train_path, map_location='cpu',
                        weights_only=False)['cls_features']
        t2 = torch.load(test_path, map_location='cpu',
                         weights_only=False)['cls_features']
        print(f"[{args.model_type}{layer_tag}] Cached OK: "
              f"train {t.shape}, test {t2.shape}")
        return

    print(f"[{args.model_type}{layer_tag}] Loading model from "
          f"{args.ckpt_path} ...")
    model, extract_fn, hook_handle = load_model(
        args.model_type, args.ckpt_path, device, layer=layer)
    preprocess = build_preprocess(
        cfg['input_size'], cfg['norm'], args.image_square_mode)

    for split, img_dir, save_path, is_ok in [
        ('train', args.img_dir_train, train_path, train_ok),
        ('test', args.img_dir_test, test_path, test_ok),
    ]:
        if is_ok:
            t = torch.load(save_path, map_location='cpu',
                            weights_only=False)['cls_features']
            print(f"[{args.model_type}{layer_tag}] {split} cached OK: "
                  f"{t.shape}")
            continue

        img_paths = list_images(img_dir, split)
        print(f"[{args.model_type}{layer_tag}] Extracting {split}: "
              f"{len(img_paths)} images ...")
        feats = extract_features(model, extract_fn, preprocess, img_paths,
                                 device, args.batch_size, args.num_workers)
        feats = feats.clone().contiguous()
        torch.save({
            'cls_features': feats,
            'metadata': {
                'model_type': args.model_type,
                'checkpoint': os.path.abspath(args.ckpt_path),
                'layer': layer,
                'split': split,
                'image_count': len(img_paths),
                'image_square_mode': args.image_square_mode,
            },
        }, save_path)
        mb = os.path.getsize(save_path) / (1024 * 1024)
        print(f"[{args.model_type}{layer_tag}] Saved {split}: "
              f"{feats.shape} ({mb:.1f} MB) → {save_path}")

    if hook_handle is not None:
        hook_handle.remove()
    del model
    torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
