#!/usr/bin/env python3
"""A second, independent IP-Adapter branch for fused retrieval features.

The frozen OpenCLIP IP-Adapter branch and the trainable fusion branch each own
their image projection and per-UNet-cross-attention K/V projections.  Their
attention outputs are added only after the ordinary text cross-attention has
been computed:

    text attention + scale_ip * OpenCLIP-IP attention
                   + scale_fusion * fused-retrieval attention

This preserves the native OpenCLIP/IP-Adapter interface while giving the
retrieval space its own diffusion-facing parameters.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from bha.training.reconstruction.ip_projection import IPProjectionModel


FUSION_CONDITION_SOURCES = ("retrieval_brain", "shared_expert")


def _retrieval_module(model: nn.Module) -> nn.Module:
    """Find the LatentMoE module underneath reconstruction sidecars."""
    current = model
    visited: set[int] = set()
    while id(current) not in visited:
        visited.add(id(current))
        if hasattr(current, "forward_shared_expert"):
            return current
        if hasattr(current, "retrieval"):
            current = current.retrieval
            continue
        if hasattr(current, "base"):
            current = current.base
            continue
        break
    raise TypeError(
        "Cannot locate a BrainViTLatentMoE retrieval module under "
        f"{type(model).__name__}"
    )


def extract_fusion_condition(
    model: nn.Module,
    eeg: torch.Tensor,
    subject_ids: torch.Tensor | None,
    source: str,
) -> torch.Tensor:
    """Return the exact brain condition used by the Fusion-Adapter.

    ``retrieval_brain`` preserves the historical implementation.  The new
    ``shared_expert`` path implements the intended data flow
    ``h_retrieval -> SharedFusionExpertHead -> z_shared``.  Both paths are
    computed from EEG at train and test time, so no image feature can leak into
    the generation condition.
    """
    source = str(source).strip().lower().replace("-", "_")
    if source not in FUSION_CONDITION_SOURCES:
        raise ValueError(
            f"Unknown fusion condition source {source!r}; "
            f"choose from {FUSION_CONDITION_SOURCES}"
        )
    if hasattr(model, "forward_retrieval"):
        retrieval_brain, _ = model.forward_retrieval(eeg, subject_ids)
    else:
        retrieval = _retrieval_module(model)
        native_brain = retrieval.forward_brain(eeg, subject_ids)
        retrieval_brain = retrieval.forward_retrieval_brain(native_brain)
    if source == "retrieval_brain":
        return retrieval_brain
    retrieval = _retrieval_module(model)
    if not getattr(retrieval, "shared_fusion_expert_enabled", False):
        raise RuntimeError(
            "fusion-condition-source=shared_expert requires a checkpoint with "
            "SharedFusionExpertHead enabled"
        )
    return retrieval.forward_shared_expert(retrieval_brain)


class DualIPAttnProcessor2_0(nn.Module):
    """Text cross-attention plus frozen IP and trainable fusion branches."""

    def __init__(
        self,
        hidden_size: int,
        cross_attention_dim: int,
        scale_ip: float = 1.0,
        scale_fusion: float = 1.0,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.cross_attention_dim = int(cross_attention_dim)
        self.scale_ip = float(scale_ip)
        self.scale_fusion = float(scale_fusion)
        self.to_k_ip = nn.Linear(cross_attention_dim, hidden_size, bias=False)
        self.to_v_ip = nn.Linear(cross_attention_dim, hidden_size, bias=False)
        self.to_k_fusion = nn.Linear(
            cross_attention_dim, hidden_size, bias=False
        )
        self.to_v_fusion = nn.Linear(
            cross_attention_dim, hidden_size, bias=False
        )

    @staticmethod
    def _branch_attention(
        query: torch.Tensor,
        states: torch.Tensor,
        to_k: nn.Linear,
        to_v: nn.Linear,
        heads: int,
        head_dim: int,
    ) -> torch.Tensor:
        states = states.to(dtype=to_k.weight.dtype)
        key = to_k(states)
        value = to_v(states)
        batch = query.shape[0]
        key = key.view(batch, -1, heads, head_dim).transpose(1, 2)
        value = value.view(batch, -1, heads, head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            query,
            key.to(dtype=query.dtype),
            value.to(dtype=query.dtype),
            attn_mask=None,
            dropout_p=0.0,
            is_causal=False,
        )
        return out.transpose(1, 2).reshape(
            batch, -1, heads * head_dim
        ).to(dtype=query.dtype)

    # diffusers inspects ``processor.__call__`` to decide which
    # cross_attention_kwargs are legal, so this signature must be explicit.
    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        temb=None,
        ip_hidden_states=None,
        fusion_hidden_states=None,
        *args,
        **kwargs,
    ):
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(
                batch_size, channel, height * width
            ).transpose(1, 2)

        batch_size, sequence_length, _ = (
            hidden_states.shape
            if encoder_hidden_states is None
            else encoder_hidden_states.shape
        )
        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(
                attention_mask, sequence_length, batch_size
            )
            attention_mask = attention_mask.view(
                batch_size, attn.heads, -1, attention_mask.shape[-1]
            )
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(
                hidden_states.transpose(1, 2)
            ).transpose(1, 2)

        query = attn.to_q(hidden_states)
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(
                encoder_hidden_states
            )
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)
        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads
        query = query.view(
            batch_size, -1, attn.heads, head_dim
        ).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(
            batch_size, -1, attn.heads, head_dim
        ).transpose(1, 2)
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        hidden_states = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
        )
        hidden_states = hidden_states.transpose(1, 2).reshape(
            batch_size, -1, attn.heads * head_dim
        ).to(dtype=query.dtype)
        if ip_hidden_states is not None:
            hidden_states = hidden_states + self.scale_ip * self._branch_attention(
                query,
                ip_hidden_states,
                self.to_k_ip,
                self.to_v_ip,
                attn.heads,
                head_dim,
            )
        if fusion_hidden_states is not None and self.scale_fusion != 0.0:
            hidden_states = (
                hidden_states
                + self.scale_fusion
                * self._branch_attention(
                    query,
                    fusion_hidden_states,
                    self.to_k_fusion,
                    self.to_v_fusion,
                    attn.heads,
                    head_dim,
                )
            )

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(
                batch_size, channel, height, width
            )
        if attn.residual_connection:
            hidden_states = hidden_states + residual
        return hidden_states / attn.rescale_output_factor


class DualIPAttnAdapterModel(nn.Module):
    """Own and bind all dual cross-attention processors of an SDXL UNet."""

    def __init__(self) -> None:
        super().__init__()
        self.processors = nn.ModuleDict()
        self._attn_processor_keys: list[str] = []

    @classmethod
    def from_ip_adapter(
        cls,
        path: str | Path,
        unet,
        scale_ip: float = 1.0,
        scale_fusion: float = 1.0,
        device: str = "cpu",
    ) -> "DualIPAttnAdapterModel":
        import safetensors.torch as sf

        state = sf.load_file(str(path), device="cpu")
        cross_dim = int(state["image_proj.norm.weight"].shape[0])
        model = cls()
        model._attn_processor_keys = list(unet.attn_processors.keys())
        block_out = unet.config.block_out_channels
        loaded = 0
        for index, name in enumerate(model._attn_processor_keys):
            if name.endswith("attn1.processor"):
                continue
            if name.startswith("mid_block"):
                hidden_size = block_out[-1]
            elif name.startswith("up_blocks"):
                block_id = int(name[len("up_blocks.")])
                hidden_size = list(reversed(block_out))[block_id]
            elif name.startswith("down_blocks"):
                block_id = int(name[len("down_blocks.")])
                hidden_size = block_out[block_id]
            else:
                continue
            processor = DualIPAttnProcessor2_0(
                hidden_size,
                cross_dim,
                scale_ip=scale_ip,
                scale_fusion=scale_fusion,
            )
            k_key = f"ip_adapter.{index}.to_k_ip.weight"
            v_key = f"ip_adapter.{index}.to_v_ip.weight"
            if k_key not in state or v_key not in state:
                raise KeyError(f"Missing IP-Adapter weights for processor {index}")
            with torch.no_grad():
                processor.to_k_ip.weight.copy_(state[k_key])
                processor.to_v_ip.weight.copy_(state[v_key])
                # The fusion branch has the exact IP-Adapter architecture and a
                # strong initialization, but remains parameter-independent.
                processor.to_k_fusion.weight.copy_(state[k_key])
                processor.to_v_fusion.weight.copy_(state[v_key])
            processor.to_k_ip.requires_grad_(False)
            processor.to_v_ip.requires_grad_(False)
            model.processors[str(index)] = processor
            loaded += 1
        print(
            f"[dual-adapter] loaded {loaded} cross-attention processors; "
            f"fusion trainable parameters={model.fusion_parameter_count():,}",
            flush=True,
        )
        return model.to(device)

    def bind_unet(self, unet) -> None:
        processors = dict(unet.attn_processors)
        for index, name in enumerate(processors):
            if str(index) in self.processors:
                processors[name] = self.processors[str(index)]
        unet.set_attn_processor(processors)

    def set_scales(
        self, scale_ip: float | None = None, scale_fusion: float | None = None
    ) -> None:
        for processor in self.processors.values():
            if scale_ip is not None:
                processor.scale_ip = float(scale_ip)
            if scale_fusion is not None:
                processor.scale_fusion = float(scale_fusion)

    def fusion_parameters(self):
        for processor in self.processors.values():
            yield from processor.to_k_fusion.parameters()
            yield from processor.to_v_fusion.parameters()

    def fusion_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.fusion_parameters())

    def configure_trainable(self) -> None:
        self.requires_grad_(False)
        for parameter in self.fusion_parameters():
            parameter.requires_grad_(True)

    def save_fusion(self, path: str | Path) -> None:
        state = {
            key: value.detach().cpu()
            for key, value in self.state_dict().items()
            if ".to_k_fusion." in key or ".to_v_fusion." in key
        }
        torch.save(
            {
                "fusion_state_dict": state,
                "attn_processor_keys": self._attn_processor_keys,
            },
            path,
        )

    def load_fusion(self, path: str | Path) -> None:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        missing, unexpected = self.load_state_dict(
            payload["fusion_state_dict"], strict=False
        )
        relevant_missing = [
            key
            for key in missing
            if ".to_k_fusion." in key or ".to_v_fusion." in key
        ]
        if relevant_missing or unexpected:
            raise RuntimeError(
                f"Invalid fusion adapter: missing={relevant_missing}, "
                f"unexpected={unexpected}"
            )


def build_fusion_projection(
    ip_adapter_path: str | Path, device: str = "cpu"
) -> IPProjectionModel:
    """Clone the official IP-Adapter image projection for fused features."""
    import safetensors.torch as sf

    state = sf.load_file(str(ip_adapter_path), device="cpu")
    cross_dim = int(state["image_proj.norm.weight"].shape[0])
    return IPProjectionModel.from_safetensors(
        str(ip_adapter_path), ip_attn_dim=cross_dim, device=device
    )


__all__ = [
    "DualIPAttnAdapterModel",
    "DualIPAttnProcessor2_0",
    "FUSION_CONDITION_SOURCES",
    "build_fusion_projection",
    "extract_fusion_condition",
]
