"""Project, data, weight and output locations.

Every default path in the package derives from four roots.  Each root can be
moved with an environment variable, and configuration files may refer to them
with the placeholders ``${BHA_PROJECT_ROOT}``, ``${BHA_DATA_ROOT}``,
``${BHA_PRETRAINED_ROOT}`` and ``${BHA_OUTPUT_ROOT}``.

==========================  ==================  ===============================
Environment variable        Default             Contents
==========================  ==================  ===============================
``BHA_PROJECT_ROOT``        repository root     ``configs/`` and the package
``BHA_DATA_ROOT``           ``datasets/``       recordings, stimuli, features
``BHA_PRETRAINED_ROOT``     ``models/``         teacher and generator weights
``BHA_OUTPUT_ROOT``         ``outputs/``        checkpoints, scores, images
==========================  ==================  ===============================
"""
import os
from pathlib import Path
import sys


def _root(variable, default):
    return Path(os.environ.get(variable, default)).expanduser().resolve()


PROJECT_ROOT = _root('BHA_PROJECT_ROOT', Path(__file__).resolve().parents[1])
DATA_ROOT = _root('BHA_DATA_ROOT', PROJECT_ROOT / 'datasets')
MODELS_ROOT = _root('BHA_PRETRAINED_ROOT', PROJECT_ROOT / 'models')
OUTPUT_ROOT = _root('BHA_OUTPUT_ROOT', PROJECT_ROOT / 'outputs')
RUNS_ROOT = OUTPUT_ROOT / 'runs'

PLACEHOLDERS = {
    '${BHA_PROJECT_ROOT}': PROJECT_ROOT,
    '${BHA_DATA_ROOT}': DATA_ROOT,
    '${BHA_PRETRAINED_ROOT}': MODELS_ROOT,
    '${BHA_OUTPUT_ROOT}': OUTPUT_ROOT,
}


def resolve_path(value):
    """Expand root placeholders, environment variables and ``~`` in one path."""
    text = str(value)
    for placeholder, root in PLACEHOLDERS.items():
        text = text.replace(placeholder, str(root))
    return Path(os.path.expandvars(text)).expanduser()


def resolve_config(value):
    """Expand root placeholders in every string of a nested configuration."""
    if isinstance(value, dict):
        return {key: resolve_config(item) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve_config(item) for item in value]
    if isinstance(value, str) and '${BHA_' in value:
        return str(resolve_path(value))
    return value


def python_executable():
    return sys.executable
