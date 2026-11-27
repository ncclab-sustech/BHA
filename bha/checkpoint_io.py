"""Reading checkpoints whose large tensors are stored once per run.

The three NSD checkpoints of one run (Stage 1, grouped readouts, reconstruction
adapters) contain the same per-subject voxel input layers, 1.8 GB out of 1.9 GB
each. The released files therefore keep these tensors in one file per run and
carry a reference to it. :func:`load_checkpoint` puts the tensors back, so the
caller sees the payload that training wrote. A checkpoint without a reference,
such as any file written by training, is returned as ``torch.load`` gives it.
"""
from __future__ import annotations

from pathlib import Path

import torch

SHARED_KEY = "__bha_shared__"


def _target(payload: dict, container: str) -> dict:
    return payload[container] if container else payload


def split_shared(payload: dict, *, prefix: str, container: str = "", path: str):
    """Take the tensors below ``prefix`` out of ``payload``.

    ``container`` names the state dict inside the payload ("" when the payload is
    the state dict). ``path`` is where the shared file will lie, relative to the
    root of the checkpoint tree. Returns the payload with a reference in place
    of the tensors, and the tensors keyed without the prefix.
    """
    state = _target(payload, container)
    shared = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
    if not shared:
        raise KeyError(f"No tensor below {prefix!r}")
    kept = type(state)((key, value) for key, value in state.items() if not key.startswith(prefix))
    if hasattr(state, "_metadata"):
        # module versions that ``state_dict()`` attaches and ``load_state_dict`` reads
        kept._metadata = state._metadata
    stripped = type(payload)(payload)
    if container:
        stripped[container] = kept
    else:
        stripped = kept
    stripped[SHARED_KEY] = {"path": str(path), "container": container, "prefix": prefix,
                            "tensors": len(shared)}
    return stripped, shared


def _find(checkpoint: Path, relative: str) -> Path:
    # absolute(), not resolve(): a download through the Hub cache is a tree of links
    for parent in checkpoint.absolute().parents:
        candidate = parent / relative
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"{checkpoint} stores part of its weights in {relative}, which was not found in any "
        f"folder above it. Download that file into the same checkpoint tree.")


def load_checkpoint(path, **kwargs):
    """``torch.load`` that resolves a reference to tensors shared within a run."""
    payload = torch.load(path, **kwargs)
    if not isinstance(payload, dict) or SHARED_KEY not in payload:
        return payload
    reference = payload.pop(SHARED_KEY)
    shared = torch.load(_find(Path(path), reference["path"]),
                        map_location=kwargs.get("map_location"), weights_only=True)
    if len(shared) != reference["tensors"]:
        raise RuntimeError(f"{reference['path']}: expected {reference['tensors']} tensors, "
                           f"found {len(shared)}")
    state = _target(payload, reference["container"])
    for key, value in shared.items():
        name = reference["prefix"] + key
        if name in state:
            raise RuntimeError(f"{path}: {name} is both stored and shared")
        state[name] = value
    return payload
