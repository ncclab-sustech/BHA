"""
Prior network architectures for BHA.

All networks share the same interface:
    forward(x, t, c=None) → (batch, embed_dim)
      x: (batch, embed_dim)  — noisy / bridge-perturbed embedding
      t: (batch,)            — timestep or continuous noise level
      c: (batch, cond_dim)   — optional conditioning (EEG) embedding

Available architectures (select via prior_arch):
  mlp_small   — Original 5-layer MLP-UNet, additive cond       (~5 M)
  mlp_wide    — Wider 4-layer MLP-UNet, additive cond          (~15 M)
  concat      — Concat(x,c) input, wide MLP-UNet               (~15 M)
  dit         — DiT-style transformer, AdaLN cond               (~20 M)
  crossattn   — Transformer with cross-attention cond           (~20 M)
  hybrid      — AdaLN (time) + cross-attn (cond)               (~25 M)
"""

import math
import torch
from torch import nn
from torch.utils.data import Dataset
from diffusers.models.embeddings import Timesteps, TimestepEmbedding


# ═════════════════════════════════════════════════════════════════════════════
# Shared helpers
# ═════════════════════════════════════════════════════════════════════════════

class _TimeMLP(nn.Module):
    """Project raw timestep → dense vector."""
    def __init__(self, time_channels=256, out_dim=512):
        super().__init__()
        self.proj = Timesteps(time_channels, True, 0)
        self.mlp = nn.Sequential(
            nn.Linear(time_channels, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, t):
        return self.mlp(self.proj(t))


class _FFN(nn.Module):
    def __init__(self, dim, mult=4, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mult, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


# ═════════════════════════════════════════════════════════════════════════════
# 1. mlp_small  — Original MLP-UNet (additive conditioning)
# ═════════════════════════════════════════════════════════════════════════════

class DiffusionPriorUNet(nn.Module):
    """Original MLP-UNet with additive time + condition injection."""

    def __init__(self, embed_dim=1024, cond_dim=1024, hidden_dim=None,
                 time_embed_dim=512, act_fn=nn.SiLU, dropout=0.0):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = [1024, 512, 256, 128, 64]

        self.embed_dim = embed_dim
        self.cond_dim = cond_dim
        self.hidden_dim = hidden_dim
        self.time_proj = Timesteps(time_embed_dim, True, 0)
        self.input_layer = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim[0]), nn.LayerNorm(hidden_dim[0]), act_fn())
        self.num_layers = len(hidden_dim)

        self.encode_time_embedding = nn.ModuleList([
            TimestepEmbedding(time_embed_dim, hidden_dim[i])
            for i in range(self.num_layers - 1)])
        self.encode_cond_embedding = nn.ModuleList([
            nn.Linear(cond_dim, hidden_dim[i])
            for i in range(self.num_layers - 1)])
        self.encode_layers = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_dim[i], hidden_dim[i + 1]),
                          nn.LayerNorm(hidden_dim[i + 1]), act_fn(), nn.Dropout(dropout))
            for i in range(self.num_layers - 1)])

        self.decode_time_embedding = nn.ModuleList([
            TimestepEmbedding(time_embed_dim, hidden_dim[i])
            for i in range(self.num_layers - 1, 0, -1)])
        self.decode_cond_embedding = nn.ModuleList([
            nn.Linear(cond_dim, hidden_dim[i])
            for i in range(self.num_layers - 1, 0, -1)])
        self.decode_layers = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_dim[i], hidden_dim[i - 1]),
                          nn.LayerNorm(hidden_dim[i - 1]), act_fn(), nn.Dropout(dropout))
            for i in range(self.num_layers - 1, 0, -1)])
        self.output_layer = nn.Linear(hidden_dim[0], embed_dim)

    def forward(self, x, t, c=None):
        t = self.time_proj(t)
        x = self.input_layer(x)
        skips = []
        for i in range(self.num_layers - 1):
            skips.append(x)
            t_emb = self.encode_time_embedding[i](t)
            c_emb = self.encode_cond_embedding[i](c) if c is not None else 0
            x = x + t_emb + c_emb
            x = self.encode_layers[i](x)
        for i in range(self.num_layers - 1):
            t_emb = self.decode_time_embedding[i](t)
            c_emb = self.decode_cond_embedding[i](c) if c is not None else 0
            x = x + t_emb + c_emb
            x = self.decode_layers[i](x)
            x = x + skips[-1 - i]
        return self.output_layer(x)


# ═════════════════════════════════════════════════════════════════════════════
# 2. mlp_wide  — Wider MLP-UNet (additive conditioning)
# ═════════════════════════════════════════════════════════════════════════════

class DiffusionPriorMLPWide(DiffusionPriorUNet):
    """Wider MLP-UNet: hidden_dim=[2048, 1024, 512, 256]."""
    def __init__(self, embed_dim=1024, cond_dim=1024, dropout=0.0):
        super().__init__(embed_dim=embed_dim, cond_dim=cond_dim,
                         hidden_dim=[2048, 1024, 512, 256], dropout=dropout)


# ═════════════════════════════════════════════════════════════════════════════
# 3. concat  — I2SB-style concat(x_t, c) input
# ═════════════════════════════════════════════════════════════════════════════

class DiffusionPriorConcat(nn.Module):
    """
    I2SB-style: concatenate x_t and c as input (2×embed_dim → embed_dim).
    Time injected additively. No separate condition projection per layer.
    """
    def __init__(self, embed_dim=1024, cond_dim=1024, dropout=0.0):
        super().__init__()
        self.embed_dim = embed_dim
        hidden = [2048, 1024, 512, 256]
        self.net = DiffusionPriorUNet(
            embed_dim=embed_dim + cond_dim, cond_dim=1,
            hidden_dim=hidden, dropout=dropout)
        self.net.output_layer = nn.Linear(hidden[0], embed_dim)
        for m in self.net.encode_cond_embedding:
            m.weight.data.zero_()
            m.bias.data.zero_()
        for m in self.net.decode_cond_embedding:
            m.weight.data.zero_()
            m.bias.data.zero_()

    def forward(self, x, t, c=None):
        if c is not None:
            x = torch.cat([x, c], dim=-1)
        else:
            x = torch.cat([x, torch.zeros_like(x)], dim=-1)
        return self.net(x, t, c=None)


# ═════════════════════════════════════════════════════════════════════════════
# 4. dit  — DiT-style Transformer with AdaLN-Zero conditioning
# ═════════════════════════════════════════════════════════════════════════════

class _AdaLNBlock(nn.Module):
    """Transformer block with Adaptive Layer Norm (DiT-style).
    Both time and condition are fused into a single AdaLN vector."""

    def __init__(self, d_model, n_heads, ffn_mult=4, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ffn = _FFN(d_model, mult=ffn_mult, dropout=dropout)
        self.adaln = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model))
        nn.init.zeros_(self.adaln[-1].weight)
        nn.init.zeros_(self.adaln[-1].bias)

    def forward(self, x, adaln_input):
        """x: (B, T, D), adaln_input: (B, D)."""
        params = self.adaln(adaln_input).unsqueeze(1)
        g1, b1, a1, g2, b2, a2 = params.chunk(6, dim=-1)

        h = self.norm1(x) * (1 + g1) + b1
        h = self.attn(h, h, h, need_weights=False)[0]
        x = x + a1 * h

        h = self.norm2(x) * (1 + g2) + b2
        h = self.ffn(h)
        x = x + a2 * h
        return x


class DiffusionPriorDiT(nn.Module):
    """DiT-style transformer: split embedding into tokens, AdaLN conditioning."""

    def __init__(self, embed_dim=1024, cond_dim=1024, d_model=256,
                 n_heads=8, n_blocks=8, ffn_mult=4, dropout=0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.d_model = d_model
        self.n_tokens = embed_dim // d_model
        assert embed_dim % d_model == 0

        self.input_proj = nn.Linear(d_model, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.n_tokens, d_model) * 0.02)
        self.time_mlp = _TimeMLP(time_channels=256, out_dim=d_model)
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, d_model), nn.SiLU(), nn.Linear(d_model, d_model))

        self.blocks = nn.ModuleList([
            _AdaLNBlock(d_model, n_heads, ffn_mult, dropout) for _ in range(n_blocks)])

        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.final_adaln = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        self.output_proj = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.final_adaln[-1].weight)
        nn.init.zeros_(self.final_adaln[-1].bias)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, x, t, c=None, return_hidden=False):
        B = x.shape[0]
        x = x.view(B, self.n_tokens, self.d_model)
        x = self.input_proj(x) + self.pos_embed

        t_emb = self.time_mlp(t)
        c_emb = self.cond_mlp(c) if c is not None else torch.zeros_like(t_emb)
        adaln_input = t_emb + c_emb

        mid_hidden = None
        n_blocks = len(self.blocks)
        if return_hidden is False or return_hidden is None:
            capture_idx = -1
        elif return_hidden is True:
            capture_idx = n_blocks - 2
        else:
            capture_idx = int(return_hidden)
        for i, block in enumerate(self.blocks):
            x = block(x, adaln_input)
            if i == capture_idx:
                mid_hidden = x.mean(dim=1)  # (B, d_model) — mean over tokens

        params = self.final_adaln(adaln_input).unsqueeze(1)
        g, b = params.chunk(2, dim=-1)
        x = self.final_norm(x) * (1 + g) + b
        x = self.output_proj(x)
        output = x.reshape(B, self.embed_dim)
        if return_hidden is not False and return_hidden is not None:
            return output, mid_hidden
        return output


# ═════════════════════════════════════════════════════════════════════════════
# 5. crossattn  — Transformer with cross-attention on condition
# ═════════════════════════════════════════════════════════════════════════════

class _CrossAttnBlock(nn.Module):
    """Transformer block: self-attn → cross-attn(cond) → FFN.
    Time added to x before self-attention."""

    def __init__(self, d_model, n_heads, cond_dim=1024, ffn_mult=4, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = _FFN(d_model, mult=ffn_mult, dropout=dropout)
        self.time_proj = nn.Linear(d_model, d_model)
        self.cond_proj = nn.Linear(cond_dim, d_model)
        self.cond_norm = nn.LayerNorm(d_model)

    def forward(self, x, t_emb, c):
        """x: (B,T,D), t_emb: (B,D), c: (B,cond_dim) or None."""
        x = x + self.time_proj(t_emb).unsqueeze(1)

        h = self.norm1(x)
        h = self.self_attn(h, h, h, need_weights=False)[0]
        x = x + h

        if c is not None:
            c_tokens = self.cond_norm(self.cond_proj(c)).unsqueeze(1)
            h = self.norm2(x)
            h = self.cross_attn(h, c_tokens, c_tokens, need_weights=False)[0]
            x = x + h

        h = self.norm3(x)
        x = x + self.ffn(h)
        return x


class DiffusionPriorCrossAttn(nn.Module):
    """Transformer prior with cross-attention conditioning on EEG embeddings."""

    def __init__(self, embed_dim=1024, cond_dim=1024, d_model=256,
                 n_heads=8, n_blocks=8, ffn_mult=4, dropout=0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.d_model = d_model
        self.n_tokens = embed_dim // d_model
        assert embed_dim % d_model == 0

        self.input_proj = nn.Linear(d_model, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.n_tokens, d_model) * 0.02)
        self.time_mlp = _TimeMLP(time_channels=256, out_dim=d_model)

        self.blocks = nn.ModuleList([
            _CrossAttnBlock(d_model, n_heads, cond_dim, ffn_mult, dropout)
            for _ in range(n_blocks)])

        self.final_norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, x, t, c=None, return_hidden=False):
        B = x.shape[0]
        x = x.view(B, self.n_tokens, self.d_model)
        x = self.input_proj(x) + self.pos_embed
        t_emb = self.time_mlp(t)

        mid_hidden = None
        n_blocks = len(self.blocks)
        if return_hidden is False or return_hidden is None:
            capture_idx = -1
        elif return_hidden is True:
            capture_idx = n_blocks - 2
        else:
            capture_idx = int(return_hidden)
        for i, block in enumerate(self.blocks):
            x = block(x, t_emb, c)
            if i == capture_idx:
                mid_hidden = x.mean(dim=1)  # (B, d_model)

        x = self.final_norm(x)
        x = self.output_proj(x)
        output = x.reshape(B, self.embed_dim)
        if return_hidden is not False and return_hidden is not None:
            return output, mid_hidden
        return output


# ═════════════════════════════════════════════════════════════════════════════
# 6. hybrid  — AdaLN (time) + cross-attention (condition)
# ═════════════════════════════════════════════════════════════════════════════

class _HybridBlock(nn.Module):
    """AdaLN-modulated self-attn (time) → cross-attn (cond) → AdaLN-modulated FFN."""

    def __init__(self, d_model, n_heads, cond_dim=1024, ffn_mult=4, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        self.norm_cross = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.cond_proj = nn.Linear(cond_dim, d_model)
        self.cond_norm = nn.LayerNorm(d_model)

        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ffn = _FFN(d_model, mult=ffn_mult, dropout=dropout)

        self.adaln = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model))
        nn.init.zeros_(self.adaln[-1].weight)
        nn.init.zeros_(self.adaln[-1].bias)

    def forward(self, x, t_emb, c):
        params = self.adaln(t_emb).unsqueeze(1)
        g1, b1, a1, g2, b2, a2 = params.chunk(6, dim=-1)

        h = self.norm1(x) * (1 + g1) + b1
        h = self.self_attn(h, h, h, need_weights=False)[0]
        x = x + a1 * h

        if c is not None:
            c_tokens = self.cond_norm(self.cond_proj(c)).unsqueeze(1)
            h = self.norm_cross(x)
            h = self.cross_attn(h, c_tokens, c_tokens, need_weights=False)[0]
            x = x + h

        h = self.norm2(x) * (1 + g2) + b2
        h = self.ffn(h)
        x = x + a2 * h
        return x


class DiffusionPriorHybrid(nn.Module):
    """Hybrid prior: AdaLN for time + cross-attention for condition.
    Closest to how Stable Diffusion UNet handles (time, text)."""

    def __init__(self, embed_dim=1024, cond_dim=1024, d_model=256,
                 n_heads=8, n_blocks=8, ffn_mult=4, dropout=0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.d_model = d_model
        self.n_tokens = embed_dim // d_model
        assert embed_dim % d_model == 0

        self.input_proj = nn.Linear(d_model, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.n_tokens, d_model) * 0.02)
        self.time_mlp = _TimeMLP(time_channels=256, out_dim=d_model)

        self.blocks = nn.ModuleList([
            _HybridBlock(d_model, n_heads, cond_dim, ffn_mult, dropout)
            for _ in range(n_blocks)])

        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.final_adaln = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        self.output_proj = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.final_adaln[-1].weight)
        nn.init.zeros_(self.final_adaln[-1].bias)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, x, t, c=None, return_hidden=False):
        B = x.shape[0]
        x = x.view(B, self.n_tokens, self.d_model)
        x = self.input_proj(x) + self.pos_embed
        t_emb = self.time_mlp(t)

        mid_hidden = None
        n_blocks = len(self.blocks)
        if return_hidden is False or return_hidden is None:
            capture_idx = -1
        elif return_hidden is True:
            capture_idx = n_blocks - 2
        else:
            capture_idx = int(return_hidden)
        for i, block in enumerate(self.blocks):
            x = block(x, t_emb, c)
            if i == capture_idx:
                mid_hidden = x.mean(dim=1)  # (B, d_model)

        params = self.final_adaln(t_emb).unsqueeze(1)
        g, b = params.chunk(2, dim=-1)
        x = self.final_norm(x) * (1 + g) + b
        x = self.output_proj(x)
        output = x.reshape(B, self.embed_dim)
        if return_hidden is not False and return_hidden is not None:
            return output, mid_hidden
        return output


# ═════════════════════════════════════════════════════════════════════════════
# EMA helper
# ═════════════════════════════════════════════════════════════════════════════

class EMA:
    """Exponential Moving Average of model parameters (following I2SB)."""

    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[name] = p.data.clone()

    @torch.no_grad()
    def update(self, model):
        for name, p in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].lerp_(p.data, 1 - self.decay)

    def state_dict(self):
        return {k: v.cpu() for k, v in self.shadow.items()}

    def load_state_dict(self, state_dict, device="cpu"):
        self.shadow = {k: v.to(device) for k, v in state_dict.items()}

    def apply_shadow(self, model):
        """Copy EMA weights into model (for inference)."""
        for name, p in model.named_parameters():
            if name in self.shadow:
                p.data.copy_(self.shadow[name])

    def store_and_apply(self, model):
        """Save current weights, apply EMA. Returns backup dict."""
        backup = {}
        for name, p in model.named_parameters():
            if name in self.shadow:
                backup[name] = p.data.clone()
                p.data.copy_(self.shadow[name])
        return backup

    @staticmethod
    def restore(model, backup):
        """Restore weights from backup dict."""
        for name, p in model.named_parameters():
            if name in backup:
                p.data.copy_(backup[name])


# ═════════════════════════════════════════════════════════════════════════════
# Architecture registry
# ═════════════════════════════════════════════════════════════════════════════

PRIOR_ARCH_REGISTRY = {
    "mlp_small":  DiffusionPriorUNet,
    "mlp_wide":   DiffusionPriorMLPWide,
    "concat":     DiffusionPriorConcat,
    "dit":        DiffusionPriorDiT,
    "crossattn":  DiffusionPriorCrossAttn,
    "hybrid":     DiffusionPriorHybrid,
}


def build_prior_network(arch, cond_dim=1024, dropout=0.0, embed_dim=1024):
    """Build a prior network by architecture name."""
    arch = arch.lower()
    if arch not in PRIOR_ARCH_REGISTRY:
        raise ValueError(
            f"Unknown prior_arch '{arch}'. "
            f"Available: {list(PRIOR_ARCH_REGISTRY.keys())}")
    cls = PRIOR_ARCH_REGISTRY[arch]
    return cls(embed_dim=embed_dim, cond_dim=cond_dim, dropout=dropout)


# ═════════════════════════════════════════════════════════════════════════════
# Dataset (unchanged)
# ═════════════════════════════════════════════════════════════════════════════

class EmbeddingDataset(Dataset):
    """Paired (condition, target) embedding dataset for prior training.

    Optionally accepts ``dino_embeddings`` — per-sample DINOv2 CLS features
    used by Feature 5 (cross-domain representation alignment).  When provided,
    each batch item includes a ``dino_embedding`` key.

    When ``raw_c_embeddings`` is provided (prior_align_image_proj mode),
    ``c_embedding`` contains projected EEG (8192-D, used as bridge x1) and
    ``raw_c_embedding`` contains original EEG (1024-D, used as network
    condition c).  This decouples the bridge endpoint from the condition.
    """
    def __init__(self, c_embeddings, h_embeddings, dino_embeddings=None,
                 raw_c_embeddings=None):
        self.c_embeddings = c_embeddings
        self.h_embeddings = h_embeddings
        self.dino_embeddings = dino_embeddings
        self.raw_c_embeddings = raw_c_embeddings

    def __len__(self):
        return len(self.c_embeddings)

    def __getitem__(self, idx):
        item = {"c_embedding": self.c_embeddings[idx],
                "h_embedding": self.h_embeddings[idx]}
        if self.dino_embeddings is not None:
            item["dino_embedding"] = self.dino_embeddings[idx]
        if self.raw_c_embeddings is not None:
            item["raw_c_embedding"] = self.raw_c_embeddings[idx]
        return item


class CascadeEmbeddingDataset(Dataset):
    """
    Three-way dataset for cascade bridge training.

    Each sample contains:
        c_embedding   — EEG embedding            (condition)
        h_embedding   — real image CLIP embedding (x0 target)
        diff_embedding — diffusion prior output   (x1 source, pre-computed)
    """
    def __init__(self, c_embeddings, h_embeddings, diff_embeddings):
        assert len(c_embeddings) == len(h_embeddings) == len(diff_embeddings), (
            "All embedding tensors must have the same number of samples."
        )
        self.c_embeddings    = c_embeddings
        self.h_embeddings    = h_embeddings
        self.diff_embeddings = diff_embeddings

    def __len__(self):
        return len(self.c_embeddings)

    def __getitem__(self, idx):
        return {
            "c_embedding":    self.c_embeddings[idx],
            "h_embedding":    self.h_embeddings[idx],
            "diff_embedding": self.diff_embeddings[idx],
        }
