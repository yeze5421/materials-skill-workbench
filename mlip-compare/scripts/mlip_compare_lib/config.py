"""Load and validate an explicit, portable MLIP comparison configuration.

Paths are resolved relative to the configuration file, never to the process's
working directory. This module only reads configuration and path metadata.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parents[2] / "pic"


class ConfigError(ValueError):
    """Configuration is missing required or consistent declarations."""


def _nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _identifier(value: Any) -> bool:
    return (_nonempty(value) and value not in {".", ".."}
            and not any(c in value for c in "/\\\x00\n\r"))


def _positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _path(value: str, config_dir: Path) -> Path:
    p = Path(value).expanduser()
    return (p if p.is_absolute() else config_dir / p).resolve()


def validate_config(data: Any, *, config_dir: str | Path | None = None,
                    check_paths: bool = False) -> list[str]:
    """Return all detected configuration errors without mutating the input.

    With ``check_paths``, check inputs exist but do not create output_root or
    open model/data files. Missing optional metadata is not silently inferred.
    """
    errors: list[str] = []
    root = Path(config_dir or Path.cwd()).expanduser().resolve()
    if not isinstance(data, dict):
        return ["configuration: expected a mapping"]

    def path_value(value: Any, where: str, kind: str = "any", optional: bool = False) -> None:
        if value is None and optional:
            return
        if not _nonempty(value):
            errors.append(f"{where}: expected a non-empty path")
            return
        if check_paths:
            try:
                path = _path(value, root)
                exists = path.is_file() if kind == "file" else path.exists()
                if not exists:
                    errors.append(f"{where}: missing {kind} path: {path}")
            except (OSError, ValueError) as exc:
                errors.append(f"{where}: invalid path: {exc}")

    if "output_root" in data and not _nonempty(data["output_root"]):
        errors.append("output_root: expected a non-empty path")
    path_value(data.get("vasp_to_train"), "vasp_to_train", "file", optional=True)
    path_value(data.get("source_manifest"), "source_manifest", "file", optional=True)

    conventions = data.get("conventions")
    if not isinstance(conventions, dict):
        errors.append("conventions: expected a mapping with explicit keys and units")
        conventions = {}
    for key in ("energy_key", "forces_key", "stress_key", "stress_unit", "stress_sign", "energy_reference"):
        if not _nonempty(conventions.get(key)):
            errors.append(f"conventions.{key}: explicit non-empty value required")
    if _nonempty(conventions.get("stress_sign")) and conventions["stress_sign"] not in {
        "tensile_positive", "compressive_positive"
    }:
        errors.append("conventions.stress_sign: expected tensile_positive or compressive_positive")
    if _nonempty(conventions.get("stress_unit")) and conventions["stress_unit"] not in {
        "eV/angstrom^3", "GPa", "kbar"
    }:
        errors.append("conventions.stress_unit: expected eV/angstrom^3, GPa, or kbar")
    if _nonempty(conventions.get("energy_reference")) and conventions["energy_reference"] not in {
        "absolute", "per_atom_offset"
    }:
        errors.append("conventions.energy_reference: expected absolute or per_atom_offset")
    vasp_energy = conventions.get("vasp_energy_kind")
    if vasp_energy is not None and vasp_energy not in ("free", "sigma0"):
        errors.append("conventions.vasp_energy_kind: expected free or sigma0")

    methods = data.get("methods")
    if not isinstance(methods, list) or not methods:
        errors.append("methods: expected a non-empty list")
        methods = []
    method_ids: set[str] = set()
    method_sizes: dict[str, set[int]] = {}
    claimed_names: dict[str, str] = {}
    for i, method in enumerate(methods):
        w = f"methods[{i}]"
        if not isinstance(method, dict):
            errors.append(f"{w}: expected a mapping")
            continue
        mid = method.get("id")
        if not _identifier(mid):
            errors.append(f"{w}.id: invalid or missing identifier")
        elif mid in method_ids:
            errors.append(f"{w}.id: duplicate identifier {mid!r}")
        else:
            method_ids.add(mid)
            method_sizes[mid] = set()
        if not _nonempty(method.get("label")):
            errors.append(f"{w}.label: expected a non-empty label")
        if "analysis_root" in method:
            path_value(method["analysis_root"], f"{w}.analysis_root")
            if check_paths and _nonempty(method["analysis_root"]) and not _path(method["analysis_root"], root).is_dir():
                errors.append(f"{w}.analysis_root: expected an existing directory")
        color = method.get("color", "auto")
        if not _nonempty(color):
            errors.append(f"{w}.color: expected a color string or auto")
        aliases = method.get("aliases", [])
        if not isinstance(aliases, list) or any(not _identifier(x) for x in aliases):
            errors.append(f"{w}.aliases: expected a list of explicit identifiers")
            aliases = []
        for name in ([mid] if _identifier(mid) else []) + aliases:
            if name in claimed_names and claimed_names[name] != mid:
                errors.append(f"{w}: name or alias {name!r} also belongs to {claimed_names[name]!r}")
            elif _identifier(mid):
                claimed_names[name] = mid
        train_sets = method.get("train_sets")
        if not isinstance(train_sets, list) or not train_sets:
            errors.append(f"{w}.train_sets: expected a non-empty list")
            continue
        sizes_seen = set()
        for j, ts in enumerate(train_sets):
            tw = f"{w}.train_sets[{j}]"
            if not isinstance(ts, dict):
                errors.append(f"{tw}: expected a mapping")
                continue
            n = ts.get("N")
            if not _positive_int(n):
                errors.append(f"{tw}.N: expected a positive integer")
            elif n in sizes_seen:
                errors.append(f"{tw}.N: duplicate size {n}; assign distinct method IDs for different training sets")
            else:
                sizes_seen.add(n)
                if isinstance(mid, str) and mid in method_sizes:
                    method_sizes[mid].add(n)
            path_value(ts.get("path"), f"{tw}.path")
            path_value(ts.get("split_record"), f"{tw}.split_record", "file", optional=True)
            path_value(ts.get("fit_path"), f"{tw}.fit_path", "any", optional=True)
            path_value(ts.get("valid_path"), f"{tw}.valid_path", "any", optional=True)
            if (ts.get("fit_path") is None) != (ts.get("valid_path") is None):
                errors.append(f"{tw}: provide fit_path and valid_path together")

    tests = data.get("test_sets")
    if not isinstance(tests, list) or not tests:
        errors.append("test_sets: expected a non-empty list")
        tests = []
    test_ids: set[str] = set()
    for i, ts in enumerate(tests):
        w = f"test_sets[{i}]"
        if not isinstance(ts, dict):
            errors.append(f"{w}: expected a mapping")
            continue
        tid = ts.get("id")
        if isinstance(tid, str) and tid in {"pooled", "macro"}:
            errors.append(f"{w}.id: pooled and macro are reserved aggregate IDs")
        if not _identifier(tid):
            errors.append(f"{w}.id: invalid or missing identifier")
        elif tid in test_ids:
            errors.append(f"{w}.id: duplicate identifier {tid!r}")
        else:
            test_ids.add(tid)
        if not _nonempty(ts.get("label")):
            errors.append(f"{w}.label: expected a non-empty label")
        path_value(ts.get("path"), f"{w}.path")
        kind = ts.get("kind")
        if kind not in ("in_distribution_candidate", "external"):
            errors.append(f"{w}.kind: expected in_distribution_candidate or external")
        related = ts.get("in_distribution_methods", [])
        if not isinstance(related, list) or any(not _identifier(x) for x in related):
            errors.append(f"{w}.in_distribution_methods: expected a list of explicit method IDs")
        else:
            for mid in related:
                if mid not in method_ids:
                    errors.append(f"{w}.in_distribution_methods: unknown method {mid!r}")
            if kind == "external" and related:
                errors.append(f"{w}: external tests cannot declare in-distribution methods")

    models = data.get("models")
    if not isinstance(models, list) or not models:
        errors.append("models: expected a non-empty list")
        models = []
    model_ids: set[str] = set()
    for i, model in enumerate(models):
        w = f"models[{i}]"
        if not isinstance(model, dict):
            errors.append(f"{w}: expected a mapping")
            continue
        identifier = model.get("id")
        if not _identifier(identifier):
            errors.append(f"{w}.id: invalid or missing identifier")
        elif identifier in model_ids:
            errors.append(f"{w}.id: duplicate identifier {identifier!r}")
        else:
            model_ids.add(identifier)
        typ = model.get("type")
        if not _identifier(typ):
            errors.append(f"{w}.type: expected an explicit model type identifier")
        method = model.get("method")
        n = model.get("N")
        if typ != "mace_mp0_zeroshot" or method is not None or n is not None:
            if not isinstance(method, str) or method not in method_ids:
                errors.append(f"{w}.method: unknown or missing method {method!r}")
            if not _positive_int(n):
                errors.append(f"{w}.N: expected a positive integer")
            elif isinstance(method, str) and method in method_sizes and n not in method_sizes[method]:
                errors.append(f"{w}.N: no matching train_set for method {method!r}")
        seed = model.get("seed")
        if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
            errors.append(f"{w}.seed: expected integer or null")
        path_value(model.get("file"), f"{w}.file", "file")
        path_value(model.get("executable"), f"{w}.executable", "file", optional=True)
        if not _nonempty(model.get("backend")):
            errors.append(f"{w}.backend: explicit backend required")
        if model.get("backend") == "nep_exe" and not _nonempty(model.get("executable")):
            errors.append(f"{w}.executable: nep_exe requires an explicitly configured executable path")

    # File-only extxyz workflows do not require an arbitrary converter.  A
    # directory is treated conservatively as a potential VASP directory.
    # Its contents are checked separately in data_validation, never guessed.
    if check_paths:
        input_paths = [ts.get("path") for ts in tests if isinstance(ts, dict)]
        for method in methods:
            if isinstance(method, dict) and isinstance(method.get("train_sets"), list):
                for ts in method["train_sets"]:
                    if isinstance(ts, dict):
                        input_paths.extend(ts.get(key) for key in ("path", "fit_path", "valid_path"))
        def is_directory(p: Any) -> bool:
            try:
                return _nonempty(p) and _path(p, root).is_dir()
            except (OSError, ValueError):
                return False
        has_directory = any(is_directory(p) for p in input_paths)
        if has_directory:
            if not _nonempty(data.get("vasp_to_train")):
                errors.append("vasp_to_train: explicit converter path required for VASP directory input")
            if conventions.get("vasp_energy_kind") not in ("free", "sigma0"):
                errors.append("conventions.vasp_energy_kind: free or sigma0 required for VASP directory input")

    analysis = data.get("analysis")
    if not isinstance(analysis, dict):
        errors.append("analysis: expected a mapping")
        analysis = {}
    bootstrap = analysis.get("bootstrap")
    if not isinstance(bootstrap, dict):
        errors.append("analysis.bootstrap: expected a mapping")
    else:
        if not _positive_int(bootstrap.get("n_resamples")):
            errors.append("analysis.bootstrap.n_resamples: expected a positive integer")
        seed = bootstrap.get("seed")
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            errors.append("analysis.bootstrap.seed: expected a non-negative integer")
        if bootstrap.get("unit") != "structure":
            errors.append("analysis.bootstrap.unit: must be structure")
    if not isinstance(analysis.get("thresholds", {}), dict):
        errors.append("analysis.thresholds: expected a mapping")
    near = analysis.get("near_duplicate", {})
    if not isinstance(near, dict):
        errors.append("analysis.near_duplicate: expected a mapping")
    else:
        if "rmsd_threshold" in near:
            val = near["rmsd_threshold"]
            if (not isinstance(val, (int, float)) or isinstance(val, bool)
                    or not math.isfinite(val) or val <= 0):
                errors.append("analysis.near_duplicate.rmsd_threshold: expected a positive finite number")
        if "round_decimals" in near:
            val = near["round_decimals"]
            if not isinstance(val, int) or isinstance(val, bool) or not 0 <= val <= 12:
                errors.append("analysis.near_duplicate.round_decimals: expected an integer from 0 to 12")
    gen_key = analysis.get("generation_seed_key")
    if gen_key is not None and not _nonempty(gen_key):
        errors.append("analysis.generation_seed_key: expected a non-empty string or null")
    if "threads" in analysis and not _positive_int(analysis["threads"]):
        errors.append("analysis.threads: expected a positive integer")
    if "synthetic" in analysis and not isinstance(analysis["synthetic"], bool):
        errors.append("analysis.synthetic: expected a boolean")

    plot = analysis.get("plot", {})
    if not isinstance(plot, dict):
        errors.append("analysis.plot: expected a mapping")
    else:
        if "language" in plot and plot["language"] not in ("en", "zh"):
            errors.append("analysis.plot.language: expected en or zh")
        if "formats" in plot:
            formats = plot["formats"]
            if not isinstance(formats, list) or any(fmt not in ("svg", "pdf") for fmt in formats):
                errors.append("analysis.plot.formats: expected a list containing svg and/or pdf")
            elif len(set(formats)) != len(formats):
                errors.append("analysis.plot.formats: duplicate formats are not allowed")
        for key in ("max_rows", "max_cols"):
            if key in plot and (not _positive_int(plot[key]) or plot[key] > 6):
                errors.append(f"analysis.plot.{key}: expected an integer from 1 to 6")
        for key in plot:
            if key not in ("language", "formats", "max_rows", "max_cols"):
                errors.append(f"analysis.plot.{key}: unsupported setting")

    selfcheck = analysis.get("selfcheck", {})
    if not isinstance(selfcheck, dict):
        errors.append("analysis.selfcheck: expected a mapping")
    else:
        allowed = {"displacement", "strain", "force_atol", "stress_atol", "rtol", "seed", "max_atoms"}
        for key in selfcheck:
            if key not in allowed:
                errors.append(f"analysis.selfcheck.{key}: unsupported setting")
        for key in ("displacement", "strain", "force_atol", "stress_atol", "rtol"):
            if key not in selfcheck:
                continue
            value = selfcheck[key]
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                errors.append(f"analysis.selfcheck.{key}: expected a finite number")
            elif key in ("displacement", "strain") and value <= 0:
                errors.append(f"analysis.selfcheck.{key}: must be positive")
            elif key in ("force_atol", "stress_atol", "rtol") and value < 0:
                errors.append(f"analysis.selfcheck.{key}: must be non-negative")
            elif key == "strain" and value >= 1:
                errors.append("analysis.selfcheck.strain: must be smaller than 1")
            elif key == "rtol" and value >= 1:
                errors.append("analysis.selfcheck.rtol: must be smaller than 1")
        if "max_atoms" in selfcheck and not _positive_int(selfcheck["max_atoms"]):
            errors.append("analysis.selfcheck.max_atoms: expected a positive integer")
        if "seed" in selfcheck:
            value = selfcheck["seed"]
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                errors.append("analysis.selfcheck.seed: expected a non-negative integer")
    return errors


def resolve_paths(data: dict[str, Any], config_dir: str | Path) -> dict[str, Any]:
    """Return a deep copy with declared filesystem paths made absolute."""
    result = copy.deepcopy(data)
    root = Path(config_dir).expanduser().resolve()
    result.setdefault("output_root", str(DEFAULT_OUTPUT_ROOT))
    result.setdefault("analysis", {}).setdefault("threads", 1)
    result["analysis"].setdefault("synthetic", False)
    for key in ("output_root", "vasp_to_train", "source_manifest"):
        if _nonempty(result.get(key)):
            result[key] = str(_path(result[key], root))
    for ts in result.get("test_sets", []):
        if isinstance(ts, dict) and _nonempty(ts.get("path")):
            ts["path"] = str(_path(ts["path"], root))
    for method in result.get("methods", []):
        if isinstance(method, dict):
            if _nonempty(method.get("analysis_root")):
                method["analysis_root"] = str(_path(method["analysis_root"], root))
            for ts in method.get("train_sets", []):
                if isinstance(ts, dict):
                    for key in ("path", "split_record", "fit_path", "valid_path"):
                        if _nonempty(ts.get(key)):
                            ts[key] = str(_path(ts[key], root))
    for model in result.get("models", []):
        if isinstance(model, dict):
            for key in ("file", "executable"):
                if _nonempty(model.get(key)):
                    model[key] = str(_path(model[key], root))
    return result


def load_config(path: str | Path, *, check_paths: bool = False) -> dict[str, Any]:
    """Load YAML safely, validate it, and resolve its paths to absolute paths."""
    try:
        import yaml
    except ImportError as exc:
        raise ConfigError("PyYAML is required to read YAML configuration") from exc
    file = Path(path).expanduser().resolve()

    class UniqueKeyLoader(yaml.SafeLoader):
        pass

    def unique_mapping(loader: Any, node: Any, deep: bool = False) -> dict[Any, Any]:
        loader.flatten_mapping(node)
        mapping: dict[Any, Any] = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            try:
                duplicate = key in mapping
            except TypeError as exc:
                raise yaml.constructor.ConstructorError(
                    "while loading mapping", node.start_mark, "unhashable key", key_node.start_mark
                ) from exc
            if duplicate:
                raise yaml.constructor.ConstructorError(
                    "while loading mapping", node.start_mark,
                    f"duplicate key: {key!r}", key_node.start_mark
                )
            mapping[key] = loader.construct_object(value_node, deep=deep)
        return mapping

    UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, unique_mapping)
    try:
        with file.open(encoding="utf-8") as fh:
            data = yaml.load(fh, Loader=UniqueKeyLoader)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot read configuration {file}: {exc}") from exc
    from .simple_config import expand
    data = expand(data, file.parent)
    errors = validate_config(data, config_dir=file.parent, check_paths=check_paths)
    if errors:
        raise ConfigError("Invalid configuration:\n- " + "\n- ".join(errors))
    return resolve_paths(data, file.parent)
