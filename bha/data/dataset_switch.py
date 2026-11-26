"""The active dataset of a process, named as in the dataset registry.

Datasets are declared once in ``bha/pipelines/datasets.py``.  THINGS-EEG2 and
THINGS-MEG are fully described by the trainers' ``--modality``; NSD (7T fMRI)
and TVSD (macaque multi-unit activity) reuse the THINGS-MEG recipe
(``--modality meg``) and additionally change what their data format forces
(``docs/datasets/nsd.md``, ``docs/datasets/tvsd.md``).  Those changes sit deep
inside the models (``BrainViT``, the convolutional sensor readout) and the data
modules, so the choice is process wide: the entry points take ``--dataset
<registry name>`` and export it as ``BHA_DATASET`` for their worker processes.

With the option absent (or a THINGS dataset named) every code path is the
THINGS-EEG2 / THINGS-MEG one.
"""
from __future__ import annotations

import os

ENV_NAME = "BHA_DATASET"
PORTED = ("nsd", "tvsd")   # datasets that change code paths beyond --modality


def registered() -> tuple[str, ...]:
    from bha.pipelines.datasets import DATASETS

    return tuple(sorted(DATASETS))


def active() -> str | None:
    """Registry name of the active dataset, or ``None`` when none was selected."""
    value = os.environ.get(ENV_NAME, "").strip().lower()
    if not value:
        return None
    if value not in registered():
        raise ValueError(f"{ENV_NAME} must be one of {registered()}, got {value!r}")
    return value


def ported() -> str | None:
    """``'nsd'`` / ``'tvsd'`` when one of them is active, else ``None``."""
    value = active()
    return value if value in PORTED else None


def is_active(name: str) -> bool:
    return active() == name


def add_dataset_argument(parser, flag: str = "--dataset") -> None:
    """Add the dataset option to an ``argparse`` parser (default: environment)."""
    parser.add_argument(
        flag,
        dest="dataset",
        choices=registered(),
        default=None,
        help=(
            "Dataset as named in the registry (bha/pipelines/datasets.py).  Needed "
            "for nsd and tvsd; THINGS datasets are selected by --modality.  "
            "Defaults to $BHA_DATASET."
        ),
    )


def apply_dataset(name: str | None, data_root=None) -> str | None:
    """Activate ``name`` for this process and its worker processes.

    ``data_root`` is the staged data directory given to the entry point.  NSD
    needs it before any model is built (the voxel tokenizer reads the voxel
    counts from ``manifest.json``), so it is exported as ``BHA_NSD_DATA``
    unless that variable is already set.
    """
    if name is not None:
        if name not in registered():
            raise ValueError(f"dataset must be one of {registered()}, got {name!r}")
        os.environ[ENV_NAME] = name
    current = active()
    if current == "nsd" and data_root and not os.environ.get("BHA_NSD_DATA", "").strip():
        os.environ["BHA_NSD_DATA"] = str(data_root)
    return current
