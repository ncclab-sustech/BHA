"""Validate frozen OpenCLIP targets before training or evaluation."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=64)
def _digest(path, size, mtime_ns):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def validate_openclip_cache(payload, path, *, split=None, image_paths=None):
    path = Path(path)
    metadata = payload.get('metadata', {}) if isinstance(payload, dict) else {}
    description = str(metadata.get('preprocess', '')).lower()
    if (metadata.get('model') != 'ViT-H-14' or 'deterministic' not in description
            or 'preprocess_val' not in description or 'random' in description
            or not metadata.get('checkpoint')):
        raise ValueError(f'Unverified/legacy OpenCLIP cache: {path}. '
                         'Use deterministic preprocess_val features with checkpoint metadata; '
                         'do not reuse historical random-crop targets.')
    inferred = 'train' if '_train' in path.name else ('test' if '_test' in path.name else None)
    if (split or inferred) and metadata.get('split') != (split or inferred):
        raise ValueError(f'OpenCLIP cache split mismatch: {path}')
    features = payload.get('img_features')
    identities = payload.get('image_paths')
    if features is None or features.ndim != 2 or features.shape[1] != 1024:
        raise ValueError(f'Invalid OpenCLIP feature dimensions: {path}')
    if not isinstance(identities, list) or len(identities) != features.shape[0]:
        raise ValueError(f'Missing image identity/order in OpenCLIP cache: {path}')
    if image_paths is not None:
        def identity(value):
            return tuple(Path(value).parts[-2:])
        if [identity(x) for x in identities] != [identity(x) for x in image_paths]:
            raise ValueError(f'OpenCLIP cache image order differs from dataset: {path}')
    manifest_path = os.environ.get('BHA_OPENCLIP_MANIFEST')
    if manifest_path:
        manifest = json.loads(Path(manifest_path).read_text())
        key = str(path.resolve())
        entry = manifest['files'].get(key)
        if entry is None:
            raise ValueError(f'OpenCLIP cache is outside this run manifest: {path}')
        stat = path.stat()
        if _digest(key, stat.st_size, stat.st_mtime_ns) != entry['sha256']:
            raise ValueError(f'OpenCLIP cache hash changed: {path}')
    return metadata


def capture_cache_manifest():
    path = os.environ.get('BHA_OPENCLIP_MANIFEST')
    if not path:
        return None
    path = Path(path).resolve()
    stat = path.stat()
    return {'path': str(path), 'sha256': _digest(str(path), stat.st_size, stat.st_mtime_ns)}


def activate_cache_manifest(config):
    record = config.get('openclip_cache_manifest')
    if record is None:
        return
    path = Path(record['path']).resolve()
    stat = path.stat()
    if _digest(str(path), stat.st_size, stat.st_mtime_ns) != record['sha256']:
        raise ValueError(f'Training cache manifest changed: {path}')
    active = os.environ.get('BHA_OPENCLIP_MANIFEST')
    if active and Path(active).resolve() != path:
        raise ValueError('Evaluation cache manifest differs from checkpoint training manifest')
    os.environ['BHA_OPENCLIP_MANIFEST'] = str(path)
