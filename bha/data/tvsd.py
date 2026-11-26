"""TVSD (THINGS Ventral Stream Spiking Dataset, macaque MUA) with the THINGS-MEG recipe.

Active with ``--dataset tvsd`` (``bha.data.dataset_switch``).
TVSD is stored in the THINGS-MEG on-disk layout
(``preprocessed_meg_{training,test}.pkl``) by ``bha.data.prepare_tvsd``:

* training: concepts x 12 images, one presentation each (concept-major), the
  same "12 images per concept" structure as THINGS-MEG.  Official split: 1854
  concepts (22248 rows).  Zero-shot split: the 100 test concepts are removed,
  1754 concepts (21048 rows); select it with ``BHA_TVSD_TRAIN_CLASSES=1754``;
* test: 100 images x 30 presentations (3000 rows, image-major); queries are
  the mean of the 30 presentations;
* per-subject channel count (sub-01/monkeyN 960, sub-02/monkeyF 1024) and
  5 time bins.

Every THINGS-MEG constant that is hard-coded in the MEG pipeline is routed
through this module when the switch is on; with the switch off the MEG values
are returned unchanged.

Environment:
  BHA_TVSD_TRAIN_CLASSES=1854   training concepts (1754 for the zero-shot split)
  BHA_TVSD_CHANNELS=<int>       override the channel count read from the pickle
"""
from __future__ import annotations

import os
import pickle
from functools import lru_cache
from pathlib import Path

from bha.data import dataset_switch

MEG_TRAIN_CLASSES = 1654
MEG_TEST_CLASSES = 200
MEG_TEST_REPETITIONS = 12
MEG_CHANNELS = 271
MEG_TIME_SAMPLES = 201

TVSD_TRAIN_CLASSES = 1854          # official split
TVSD_ZEROSHOT_TRAIN_CLASSES = 1754  # the 100 test concepts removed from training
TVSD_TEST_CLASSES = 100
TVSD_TEST_REPETITIONS = 30
TVSD_TIME_SAMPLES = 5
SAMPLES_PER_CLASS = 12  # unique training images per concept (both datasets)


def is_tvsd() -> bool:
    return dataset_switch.is_active("tvsd")


def train_classes() -> int:
    if not is_tvsd():
        return MEG_TRAIN_CLASSES
    # Read on every call: the split is chosen by the launcher per process.
    return int(os.environ.get("BHA_TVSD_TRAIN_CLASSES", TVSD_TRAIN_CLASSES))


def test_classes() -> int:
    return TVSD_TEST_CLASSES if is_tvsd() else MEG_TEST_CLASSES


def test_repetitions() -> int:
    return TVSD_TEST_REPETITIONS if is_tvsd() else MEG_TEST_REPETITIONS


def time_samples() -> int:
    return TVSD_TIME_SAMPLES if is_tvsd() else MEG_TIME_SAMPLES


def expected_train_images() -> int:
    return train_classes() * SAMPLES_PER_CLASS


@lru_cache(maxsize=None)
def _channels_from_pickle(data_root: str, subject: str) -> int:
    root = Path(data_root) / subject
    # The test pickle is ~8x smaller than the training pickle.
    for name in ("preprocessed_meg_test.pkl", "preprocessed_meg_training.pkl"):
        path = root / name
        if path.is_file():
            with open(path, "rb") as handle:
                payload = pickle.load(handle)
            channels = int(payload["meg_data"].shape[-2])
            if len(payload.get("ch_names", [])) not in (0, channels):
                raise RuntimeError(f"ch_names/meg_data channel mismatch in {path}")
            return channels
    raise FileNotFoundError(f"No TVSD pickle below {root}")


def num_channels(data_root: str | None = None, subject: str | None = None) -> int:
    """Return 271 for THINGS-MEG, or the per-subject TVSD channel count."""
    if not is_tvsd():
        return MEG_CHANNELS
    override = os.environ.get("BHA_TVSD_CHANNELS", "").strip()
    if override:
        return int(override)
    if data_root is None or subject is None:
        raise ValueError("TVSD channel count needs data_root and subject")
    return _channels_from_pickle(str(data_root), str(subject))
