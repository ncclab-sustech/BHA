"""Load the default retrieval profile (``configs/retrieval/default.json``)."""

from __future__ import annotations

import json
from pathlib import Path

from bha.paths import PROJECT_ROOT, resolve_config, resolve_path


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "retrieval" / "default.json"


def load_profile(path: Path = DEFAULT_CONFIG) -> dict:
    path = Path(path).expanduser().resolve()
    payload = resolve_config(json.loads(path.read_text(encoding="utf-8")))
    if payload.get("schema_version") != 2:
        raise ValueError(f"Unsupported retrieval profile schema: {path}")
    return payload


def artifact_path(profile: dict, subject: str, key: str) -> Path:
    """Resolve a trained artifact of one subject from ``trained_artifacts``."""
    artifacts = profile["trained_artifacts"]
    return resolve_path(artifacts["run_root"]) / artifacts[key].format(subject=subject)


def averaging_defaults(profile: dict, modality: str) -> dict:
    """Return and validate the signal-averaging settings of Stage-1 pretraining."""
    defaults = profile["training"]["signal_averaging_defaults"][modality]
    if modality == "eeg":
        expected_keys = (
            "main_same_image_repetitions",
            "validation_same_image_repetitions",
            "validation_holdout_concepts",
            "validation_ratio",
        )
        removed_keys = (
            "concept_average_examples",
            "concept_average_classes",
            "concept_average_weight",
        )
        present = [key for key in removed_keys if key in defaults]
        if present:
            raise ValueError(
                "EEG concept-average auxiliary settings were removed from the "
                f"default training protocol: {present}"
            )
        if defaults["main_same_image_repetitions"] != 4:
            raise ValueError("EEG default must retain the exact four-trial image mean")
    else:
        expected_keys = (
            "main_grouped_examples_per_class",
            "main_grouped_classes_per_batch",
            "concept_average_examples",
            "concept_average_weight",
            "grouped_rounds_per_epoch",
            "validation_signal_average_examples",
            "validation_holdout_concepts",
            "validation_ratio",
        )
    missing = [key for key in expected_keys if key not in defaults]
    if missing:
        raise ValueError(f"Missing {modality.upper()} averaging defaults: {missing}")
    if modality == "meg":
        if defaults["concept_average_examples"] != 4:
            raise ValueError("MEG promoted concept-average K must be 4")
        if float(defaults["concept_average_weight"]) != 0.25:
            raise ValueError("MEG promoted average weight must be 0.25")
    if modality == "meg" and not defaults["validation_holdout_concepts"]:
        raise ValueError("MEG averaging defaults require complete unseen-concept validation")
    return defaults
