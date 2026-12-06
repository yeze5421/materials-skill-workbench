"""Input fingerprinting and reproducibility metadata; never modify inputs."""
from __future__ import annotations

import hashlib
import importlib.metadata
import os
from pathlib import Path
import platform
import subprocess
import sys


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def input_paths(config: dict, config_path: Path):
    """Yield declared sources, including all ordinary files below directories."""
    yield config_path.resolve()
    for key in ('vasp_to_train', 'source_manifest'):
        if config.get(key):
            yield Path(config[key])
    for item in config.get('test_sets', []):
        if item.get('path'):
            yield Path(item['path'])
    for method in config.get('methods', []):
        for item in method.get('train_sets', []):
            for key in ('path', 'split_record', 'fit_path', 'valid_path'):
                if item.get(key):
                    yield Path(item[key])
    for model in config.get('models', []):
        for key in ('file', 'executable'):
            if model.get(key):
                yield Path(model[key])


def walk_directory(root, onerror):
    """Follow directory links while pruning cycles; explicitly report walk errors."""
    visited = set()
    for folder, dirs, names in os.walk(root, followlinks=True, onerror=onerror):
        try:
            stat = os.stat(folder)
            identity = (stat.st_dev, stat.st_ino)
        except OSError as exc:
            onerror(exc)
            dirs[:] = []
            continue
        if identity in visited:
            dirs[:] = []
            continue
        visited.add(identity)
        dirs.sort()
        yield Path(folder), sorted(names)


def fingerprints(paths):
    """Record distinct input files, including linked directories, and all errors."""
    seen = set()
    records = []
    for root in paths:
        root = Path(root)
        if root.is_dir():
            def onerror(exc):
                records.append({'path': str(getattr(exc, 'filename', None) or root), 'error': str(exc)})
            files = (folder / name for folder, names in walk_directory(root, onerror) for name in names)
        else:
            files = (root,)
        for path in files:
            canonical = str(path.resolve())
            if canonical in seen:
                continue
            seen.add(canonical)
            try:
                records.append({'path': canonical, 'sha256': sha256(path), 'size_bytes': path.stat().st_size})
            except OSError as exc:
                records.append({'path': canonical, 'error': str(exc)})
    return records


def runtime_metadata():
    packages = {}
    for name in ('numpy', 'ase', 'PyYAML', 'scipy', 'scikit-learn', 'matplotlib', 'torch', 'mace-torch', 'calorine', 'pynep'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    try:
        git = subprocess.run(['git', '-C', str(Path(__file__).resolve().parent), 'rev-parse', 'HEAD'],
                             capture_output=True, text=True, timeout=5, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        git = None
    return {'python': sys.version, 'platform': platform.platform(), 'packages': packages, 'git_commit': git}
