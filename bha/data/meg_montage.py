"""Audited THINGS-MEG sensor coordinates for BrainViT montage RoPE.

The public THINGS-MEG derivative stores the exact 271-channel order and MEG
sensor locations in each subject's preprocessed FIF header.  This module reads
only those headers (never the epoch arrays), validates subject/channel
consistency, and returns an explicit subject-indexed ``[4, 271, 2]`` table.
"""

from __future__ import annotations
from bha.paths import DATA_ROOT as _BHA_DATA


import os
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import Tensor


THINGS_MEG_SUBJECTS: tuple[str, ...] = tuple(
    f"sub-{index:02d}" for index in range(1, 5)
)
THINGS_MEG_CHANNELS = 271
THINGS_MEG_ROPE_METERS_PER_UNIT = 0.02


def _default_bids_root() -> Path:
    return Path(
        os.environ.get(
            "THINGS_MEG_BIDS_ROOT",
            str(_BHA_DATA / 'THINGS_MEG/ds004212'),
        )
    )


def _epochs_path(subject_index: int, bids_root: Path) -> Path:
    return (
        bids_root
        / "derivatives"
        / "preprocessed"
        / f"preprocessed_P{subject_index}-epo.fif"
    )


@lru_cache(maxsize=4)
def _read_subject_geometry(
    subject_index: int, bids_root_string: str
) -> tuple[tuple[str, ...], Tensor]:
    import mne

    path = _epochs_path(subject_index, Path(bids_root_string))
    if not path.is_file():
        raise FileNotFoundError(path)
    epochs = mne.read_epochs(path, preload=False, verbose="ERROR")
    names = tuple(epochs.ch_names)
    xyz = torch.from_numpy(
        np.stack(
            [
                epochs.info["chs"][index]["loc"][:3]
                for index in range(len(names))
            ]
        ).astype(np.float32, copy=False)
    )
    del epochs
    if len(names) != THINGS_MEG_CHANNELS or len(set(names)) != len(names):
        raise RuntimeError(
            f"{path} must contain {THINGS_MEG_CHANNELS} unique channels, "
            f"found {len(names)}"
        )
    if not torch.isfinite(xyz).all() or torch.any(xyz.norm(dim=-1) == 0):
        raise RuntimeError(f"Invalid/non-finite sensor locations in {path}")
    return names, xyz


@lru_cache(maxsize=2)
def things_meg_subject_montage_xy(
    bids_root_string: str | None = None,
) -> Tensor:
    """Return audited subject-indexed sensor XY in fixed two-centimetre units."""

    root = str(Path(bids_root_string) if bids_root_string else _default_bids_root())
    records = [_read_subject_geometry(index, root) for index in range(1, 5)]
    canonical_names, canonical_xyz = records[0]
    for subject_index, (names, xyz) in enumerate(records[1:], start=2):
        if names != canonical_names:
            raise RuntimeError(
                f"THINGS-MEG P{subject_index} channel order differs from P1"
            )
        if not torch.allclose(xyz, canonical_xyz, atol=1e-6, rtol=0.0):
            # Different digitizations are legal; the explicit subject axis is
            # precisely why every table is retained.  Only order must match.
            continue
    subject_xy = []
    for _, xyz in records:
        xy = xyz[:, :2]
        xy = xy - xy.mean(dim=0, keepdim=True)
        subject_xy.append(xy / THINGS_MEG_ROPE_METERS_PER_UNIT)
    return torch.stack(subject_xy).contiguous()


def things_meg_channel_names(bids_root_string: str | None = None) -> tuple[str, ...]:
    root = str(Path(bids_root_string) if bids_root_string else _default_bids_root())
    return _read_subject_geometry(1, root)[0]


def assert_things_meg_channel_order(
    channel_names: Sequence[str], *, context: str = "THINGS-MEG input"
) -> None:
    expected = things_meg_channel_names()
    actual = tuple(str(name) for name in channel_names)
    if actual != expected:
        mismatch = next(
            (
                index,
                expected[index] if index < len(expected) else "<end>",
                actual[index] if index < len(actual) else "<end>",
            )
            for index in range(max(len(expected), len(actual)))
            if index >= len(expected)
            or index >= len(actual)
            or expected[index] != actual[index]
        )
        raise RuntimeError(
            f"{context} channel order mismatch at {mismatch[0]}: "
            f"expected {mismatch[1]!r}, got {mismatch[2]!r}"
        )
