"""Input fingerprinting and reproducibility metadata; never modify inputs."""
from __future__ import annotations

import hashlib
import importlib.metadata
import os
from pathlib import Path, PureWindowsPath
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
    for record in config.get('_parameter_files', []):
        if not isinstance(record, dict) or not isinstance(record.get('path'), str) or not isinstance(record.get('sha256'), str):
            raise ValueError('Invalid parameter file provenance')
        path = Path(record['path'])
        if not path.is_file() or sha256(path) != record['sha256']:
            raise ValueError('参数文件已变更或丢失，请重新检查任务：%s' % path)
        yield path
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
        provenance = model.get('provenance')
        if isinstance(provenance, str) and Path(provenance).is_absolute() and Path(provenance).is_file():
            yield Path(provenance)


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


def check_output_separation(output_root, paths):
    """Reject writes within input directories, including linked descendants."""
    output_root = Path(output_root).resolve()
    for path in paths:
        path = Path(path).resolve()
        if path == output_root or (path.is_dir() and output_root.is_relative_to(path)):
            raise ValueError('Output root would write into an input: %s' % path)
        if path.is_dir():
            def fail(exc):
                raise OSError('Cannot verify output separation: %s' % exc)
            for folder, _ in walk_directory(path, fail):
                if output_root.is_relative_to(folder.resolve()):
                    raise ValueError('Output root would write into an input: %s' % folder)


def _analysis_path(value):
    path = Path(value).expanduser()
    if not path.is_absolute() or (os.name != 'nt' and PureWindowsPath(str(value)).drive):
        raise ValueError('Analysis paths must be normalized absolute paths for this OS: %s' % value)
    path = path.resolve()
    if path == Path(path.anchor) or (path.is_dir() and path.is_mount()):
        raise ValueError('Unsafe disk/mount root for analysis: %s' % path)
    if path.exists() and not path.is_dir():
        raise ValueError('Analysis root is not a directory: %s' % path)
    return path


def common_analysis_root(roots):
    """Use only the actual common parent; never invent a cross-drive location."""
    roots = list(roots)
    if not roots:
        raise ValueError('No training source root; declare methods[].analysis_root')
    try:
        return _analysis_path(os.path.commonpath([str(root) for root in roots]))
    except ValueError as exc:
        raise ValueError('No safe common analysis directory; check methods[].analysis_root: %s' % exc) from exc


def analysis_roots(config, method_ids):
    """Resolve source roots without writes; explicit roots disambiguate layouts."""
    methods = {str(item['id']): item for item in config['methods']}
    result = {}
    for mid in sorted(set(method_ids)):
        method = methods.get(mid)
        if method is None:
            raise ValueError('Unknown training source %s; declare methods[].analysis_root' % mid)
        if method.get('analysis_root'):
            result[mid] = _analysis_path(method['analysis_root'])
            continue
        parents = []
        for item in method.get('train_sets', []):
            value = item.get('path')
            if not value:
                continue
            path = Path(value).expanduser()
            if not path.is_absolute() or (os.name != 'nt' and PureWindowsPath(str(value)).drive):
                raise ValueError('Unnormalized train_sets path; load configuration first: %s' % value)
            path = path.resolve()
            if not path.is_file():
                raise ValueError('Training source %s is not an unambiguous training file; declare methods[].analysis_root' % mid)
            parents.append(path.parent)
        if not parents:
            raise ValueError('Cannot infer training source %s; declare methods[].analysis_root' % mid)
        # 仅同一明确目录内的训练文件可以安全推断，嵌套或分散布局必须显式配置。
        if len(set(parents)) != 1:
            raise ValueError('Ambiguous training source %s; declare methods[].analysis_root' % mid)
        result[mid] = common_analysis_root(parents)
    return result


def figure_roots(config, method_ids):
    """将来源图片集中在输出根目录内，不再写入训练数据目录。"""
    from .config import DEFAULT_OUTPUT_ROOT, _identifier
    root = _analysis_path(config.get('output_root', DEFAULT_OUTPUT_ROOT))
    methods = {str(item['id']) for item in config['methods']}
    result = {}
    for mid in sorted(set(method_ids)):
        if mid not in methods or not _identifier(mid):
            raise ValueError('Unknown or unsafe training source: %s' % mid)
        # 保留综合图目录名，避免与同名训练来源混淆。
        folder = mid if mid.casefold() != 'analysis' else 'analysis_' + hashlib.sha256(mid.encode()).hexdigest()[:8]
        result[mid] = root / folder
    return result


def figure_artifacts(config, table_dir, *, synthetic=False):
    """核验集中输出的图片索引，只读取允许目录内且哈希匹配的文件。"""
    import csv
    prefix = 'SYNTHETIC_' if synthetic else ''
    index = Path(table_dir) / (prefix + 'figure_index.csv')
    if not index.is_file():
        return {}
    with index.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != [prefix + key for key in ('path', 'sha256', 'format')]:
            raise ValueError('Invalid figure index headers')
        records = [{key: row[prefix + key] for key in ('path', 'sha256', 'format')} for row in reader]
    if not records:
        return {}
    mids = {str(model.get('method') or '') for model in config['models'] if model.get('method')}
    roots = figure_roots(config, mids)
    allowed = {root / 'analysis' for root in roots.values()}
    allowed.add(common_analysis_root(roots.values()) / 'analysis')
    result = {}
    for row in records:
        path = Path(row['path'])
        if (not path.is_absolute() or path != path.resolve() or
                not any(path.is_relative_to(root.resolve()) for root in allowed) or
                path.suffix != '.' + row['format'] or row['format'] not in ('png', 'pdf', 'svg') or
                (synthetic and not path.name.startswith('SYNTHETIC_'))):
            raise ValueError('Unsafe external figure path: %s' % path)
        if not path.is_file() or sha256(path) != row['sha256']:
            raise ValueError('External figure missing or modified: %s' % path)
        if str(path) in result:
            raise ValueError('Duplicate external figure path: %s' % path)
        result[str(path)] = row['sha256']
    return result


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
