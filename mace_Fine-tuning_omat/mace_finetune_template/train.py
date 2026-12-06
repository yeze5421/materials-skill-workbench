#!/usr/bin/env python3
"""Explicit local-MACE E/F/stress fine-tuning; default is a static check.

No checkpoint is loaded, CUDA queried, directory written, package installed, or
MACE CLI invoked unless --execute is supplied. Each execution creates a new run.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import traceback
import uuid

VERSION = "1.1.0"
TRAINING_KEYS = {
    "device", "default_dtype", "seed", "multiheads_finetuning", "foundation_model_elements",
    "E0s", "loss", "compute_stress", "energy_weight", "forces_weight", "stress_weight",
    "lr", "weight_decay", "ema", "ema_decay", "clip_grad", "swa", "batch_size",
    "valid_batch_size", "max_num_epochs", "patience", "eval_interval", "num_workers",
    "amsgrad", "save_all_checkpoints", "keep_checkpoints", "save_cpu",
}
ARCHITECTURE_KEYS = {"r_max", "hidden_irreps", "MLP_irreps", "num_interactions", "correlation",
                     "max_L", "num_channels", "num_radial_basis", "num_cutoff_basis", "radial_MLP", "model"}
PATH_KEYS = ("pool", "train", "valid", "frame_map")
PACKAGES = ("numpy", "ase", "PyYAML", "torch", "mace-torch", "e3nn", "configargparse")


def environment():
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": sys.version, "executable": sys.executable, "packages": versions,
            "torch_imported": "torch" in sys.modules}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if hasattr(value, "tolist"):
        return json_safe(value.tolist())
    return value


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".writing")
    temporary.write_text(json.dumps(json_safe(value), ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_config(path):
    import yaml
    path = Path(path).expanduser().resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or cfg.get("schema_version") != 1:
        raise ValueError("config.schema_version must be 1")
    for key in ("model", "data", "runtime", "training"):
        if not isinstance(cfg.get(key), dict):
            raise ValueError(f"config.{key} must be an object")
    def full(value):
        candidate = Path(value).expanduser()
        return str((candidate if candidate.is_absolute() else path.parent / candidate).resolve())
    cfg["output_root"] = full(cfg.get("output_root", "runs"))
    cfg["model"]["file"] = full(cfg["model"]["file"])
    for key in PATH_KEYS:
        cfg["data"][key] = full(cfg["data"][key])
    if cfg["runtime"].get("gpu_lock"):
        cfg["runtime"]["gpu_lock"] = full(cfg["runtime"]["gpu_lock"])
    return path, cfg


def configure_threads(cfg):
    threads = cfg["runtime"].get("threads", 1)
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("runtime.threads must be a positive integer")
    if os.environ.get("SLURM_JOB_ID"):
        tasks = int(os.environ.get("SLURM_NTASKS", "1"))
        nodes = int(os.environ.get("SLURM_JOB_NUM_NODES", os.environ.get("SLURM_NNODES", "1")))
        cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
        if tasks != 1 or nodes != 1:
            raise ValueError("This runner supports one Slurm node and one task only")
        if cpus < 1 or threads > cpus:
            raise ValueError("runtime.threads exceeds the allocated SLURM_CPUS_PER_TASK")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(threads)


def scalar_or_array(atoms, key):
    if key in atoms.info:
        return atoms.info[key]
    if key in atoms.arrays:
        return atoms.arrays[key]
    if atoms.calc is not None:
        return atoms.calc.results.get(key)
    return None


def stress6(value):
    import numpy as np
    tensor = np.asarray(value, dtype=float)
    if tensor.shape == (6,):
        return tensor.copy()
    if tensor.shape == (9,):
        tensor = tensor.reshape(3, 3)
    if tensor.shape != (3, 3) or not np.allclose(tensor, tensor.T, atol=1e-8, rtol=0):
        raise ValueError("Reference stress must be symmetric 3x3/row-major9, or ASE Voigt6 xx yy zz yz xz xy")
    return tensor[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]].copy()


def geometry_fingerprint(atoms, permutation_invariant=False):
    import numpy as np
    positions = np.round(np.asarray(atoms.positions), 8)
    cell = np.round(atoms.cell.array, 8)
    # Positive and negative zero represent the same geometry.
    positions[positions == 0] = 0.0
    cell[cell == 0] = 0.0
    numbers = np.asarray(atoms.numbers, dtype="<i8")
    if permutation_invariant:
        order = np.lexsort((positions[:, 2], positions[:, 1], positions[:, 0], numbers))
        positions, numbers = positions[order], numbers[order]
    digest = hashlib.sha256()
    for array in (numbers, positions.astype("<f8"), cell.astype("<f8"), np.asarray(atoms.pbc, dtype="u1")):
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def read_data(path, data_cfg):
    import numpy as np
    from ase.io import iread
    records, issues = [], []
    convergence = Counter()
    for index, atoms in enumerate(iread(str(path), index=":", format="extxyz")):
        try:
            if not len(atoms) or not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell.array).all():
                raise ValueError("Empty structure or non-finite geometry")
            if not atoms.pbc.all() or atoms.cell.rank != 3 or atoms.get_volume() <= 1e-10:
                raise ValueError("E/F/stress training requires complete 3D periodic cells")
            ev = scalar_or_array(atoms, data_cfg["energy_key"])
            fv = scalar_or_array(atoms, data_cfg["forces_key"])
            sv = scalar_or_array(atoms, data_cfg["stress_key"])
            if ev is None or fv is None or sv is None:
                raise ValueError("Missing configured energy, forces, or stress")
            ea = np.asarray(ev, dtype=float)
            if ea.size != 1:
                raise ValueError("Reference energy must be scalar total eV")
            energy = float(ea.reshape(-1)[0])
            forces = np.asarray(fv, dtype=float)
            stress = stress6(sv)
            if forces.shape != (len(atoms), 3) or not all(np.isfinite(a).all() for a in (np.asarray(energy), forces, stress)):
                raise ValueError("Reference shape or finite-value check failed")
            conv = atoms.info.get("electronic_converged")
            if conv is True or isinstance(conv, np.bool_) and bool(conv):
                convergence["verified_true"] += 1
            elif conv is False or isinstance(conv, np.bool_) and not bool(conv):
                convergence["explicit_false"] += 1
                raise ValueError("electronic_converged is explicitly false")
            else:
                convergence["unverified_missing_metadata"] += 1
            records.append({"index": index, "composition": Counter(atoms.get_chemical_symbols()), "geometry": geometry_fingerprint(atoms),
                            "leakage_geometry": geometry_fingerprint(atoms, True),
                            "energy": energy, "forces": forces, "stress": stress})
        except Exception as exc:
            issues.append({"index": index, "error": f"{type(exc).__name__}: {exc}"})
    return records, {"path": str(path), "frames": len(records) + len(issues), "accepted": len(records),
                     "issues": issues, "electronic_convergence": dict(convergence),
                     "sha256": sha256(path), "bytes": Path(path).stat().st_size}


def targets_equal(left, right):
    import numpy as np
    return left["geometry"] == right["geometry"] and abs(left["energy"] - right["energy"]) <= 1e-10 and np.allclose(left["forces"], right["forces"], atol=1e-10, rtol=0) and np.allclose(left["stress"], right["stress"], atol=1e-10, rtol=0)


def static_check(cfg):
    import csv
    import numpy as np
    errors, warnings, sets = [], [], {}
    data, model, training = cfg["data"], cfg["model"], cfg["training"]
    env = environment()
    for name, version in env["packages"].items():
        if version is None:
            errors.append(f"Missing package: {name}")
    if not isinstance(cfg.get("name"), str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", cfg["name"]):
        errors.append("name must be a nonempty filename-safe identifier")
    forbidden = ARCHITECTURE_KEYS.intersection(training) | ARCHITECTURE_KEYS.intersection(model)
    if forbidden:
        errors.append(f"Foundation architecture overrides are forbidden: {sorted(forbidden)}")
    unknown = set(training) - TRAINING_KEYS
    if unknown:
        errors.append(f"Unsupported training fields: {sorted(unknown)}")
    if model.get("trusted") is not True:
        errors.append("model.trusted must explicitly be true for a checkpoint of known origin")
    if model.get("head") is not None and (not isinstance(model["head"], str) or not model["head"].strip()):
        errors.append("model.head must be null (detect a single head) or a nonempty head name")
    if training.get("device") not in ("cpu", "cuda"):
        errors.append("training.device must explicitly be cpu or cuda; no fallback")
    elif training.get("device") == "cuda":
        lock_name = cfg["runtime"].get("gpu_lock")
        if not isinstance(lock_name, str) or not lock_name or not Path(lock_name).parent.is_dir():
            errors.append("CUDA requires an explicit shared gpu_lock with an existing parent directory")
    if training.get("default_dtype") not in ("float32", "float64"):
        errors.append("training.default_dtype must explicitly be float32 or float64")
    for key in ("multiheads_finetuning", "foundation_model_elements", "compute_stress", "ema", "swa", "amsgrad", "save_all_checkpoints", "keep_checkpoints", "save_cpu"):
        if not isinstance(training.get(key), bool):
            errors.append(f"training.{key} must be an explicit boolean")
    if training.get("multiheads_finetuning") is not False:
        errors.append("This local-only runner requires multiheads_finetuning:false; automatic replay downloads are disabled")
    if training.get("swa") is not False:
        errors.append("This runner requires swa:false; stage-two schedules need an explicitly reviewed workflow")
    if training.get("loss") != "stress" or training.get("compute_stress") is not True:
        errors.append("E/F/stress fine-tuning requires loss:stress and compute_stress:true")
    if training.get("E0s") not in ("estimated", "foundation", "average"):
        errors.append("E0s must explicitly be estimated, foundation, or average")
    for key in ("energy_weight", "forces_weight", "stress_weight", "lr", "ema_decay", "clip_grad"):
        value = training.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
            errors.append(f"training.{key} must be a positive finite number")
    if not 0 < training.get("ema_decay", 0) < 1:
        errors.append("ema_decay must be between zero and one")
    if isinstance(training.get("weight_decay"), bool) or not isinstance(training.get("weight_decay"), (int, float)) or not np.isfinite(training["weight_decay"]) or training["weight_decay"] < 0:
        errors.append("weight_decay must be finite and nonnegative")
    for key in ("batch_size", "valid_batch_size", "max_num_epochs", "patience", "eval_interval"):
        if isinstance(training.get(key), bool) or not isinstance(training.get(key), int) or training[key] < 1:
            errors.append(f"training.{key} must be a positive integer")
    if isinstance(training.get("num_workers"), bool) or not isinstance(training.get("num_workers"), int) or training["num_workers"] < 0:
        errors.append("num_workers must be a nonnegative integer")
    if isinstance(training.get("seed"), bool) or not isinstance(training.get("seed"), int):
        errors.append("seed must be an integer")
    if training.get("save_all_checkpoints") or training.get("keep_checkpoints"):
        warnings.append("Keeping all foundation-model checkpoints can require substantial disk space")
    if data.get("energy_unit") != "eV" or data.get("forces_unit") != "eV/angstrom" or data.get("stress_unit") != "eV/angstrom^3" or data.get("stress_sign") != "tensile_positive":
        errors.append("Raw training data must explicitly use total energy eV, force eV/angstrom, tensile-positive stress eV/angstrom^3")
    for key in ("energy_key", "forces_key", "stress_key"):
        if not isinstance(data.get(key), str) or not data[key]:
            errors.append(f"data.{key} must be explicit")
    foundation = Path(model["file"])
    model_info = {"path": str(foundation), "exists": foundation.is_file(), "head": model.get("head")}
    model_info["dtype_inspection"] = "not performed during static check; execution freezes a precision-matched initialization copy"
    if foundation.is_file():
        model_info.update(sha256=sha256(foundation), bytes=foundation.stat().st_size)
        if model.get("sha256") is not None:
            if not isinstance(model["sha256"], str) or not re.fullmatch(r"[0-9a-fA-F]{64}", model["sha256"]):
                errors.append("model.sha256 must be null or a 64-digit hexadecimal SHA-256")
            elif model_info["sha256"] != model["sha256"].lower():
                errors.append("Foundation model SHA-256 mismatch")
        model_info["sha256_source"] = "configured" if model.get("sha256") is not None else "measured_from_local_file"
    else:
        errors.append(f"Local foundation checkpoint missing: {foundation}; this runner does not download weights")
    summaries = {}
    for key in ("pool", "train", "valid"):
        file = Path(data[key])
        if not file.is_file():
            errors.append(f"Data file missing: {file}")
            continue
        try:
            sets[key], summaries[key] = read_data(file, data)
            expected = data.get("expected_" + key)
            if not summaries[key]["frames"]:
                errors.append(f"{key} must contain at least one frame")
            elif expected is not None and (isinstance(expected, bool) or not isinstance(expected, int) or expected != summaries[key]["frames"]):
                errors.append(f"{key} count differs from explicit expected_{key}={expected}")
            if summaries[key]["issues"]:
                errors.append(f"{key}: {len(summaries[key]['issues'])} invalid structures; none will be silently dropped")
            if summaries[key]["electronic_convergence"].get("unverified_missing_metadata"):
                warnings.append(f"{key}: electronic convergence metadata is missing; convergence remains unverified")
        except Exception as exc:
            errors.append(f"Cannot read {key}: {type(exc).__name__}: {exc}")
    split_audit = {}
    frame_map_info = {"path": data["frame_map"]}
    if all(key in sets for key in ("pool", "train", "valid")):
        pool, train, valid = (sets[key] for key in ("pool", "train", "valid"))
        overlap = sorted({r["leakage_geometry"] for r in train}.intersection(r["leakage_geometry"] for r in valid))
        split_audit.update(exact_geometry_overlap_count=len(overlap), exact_geometry_fingerprints=overlap,
                           fingerprint="species/positions/cell rounded to 8 decimals and PBC; atom-permutation invariant for leakage; no near/rotation/translation equivalence claim")
        if overlap:
            errors.append(f"Training/validation exact geometry overlap detected: {len(overlap)} fingerprints")
        if Counter(r["geometry"] for r in train + valid) != Counter(r["geometry"] for r in pool):
            errors.append("Training plus validation geometries do not exactly cover the configured pool")
        try:
            with Path(data["frame_map"]).open(encoding="utf-8-sig", newline="") as f:
                mapping = list(csv.DictReader(f))
            frame_map_info.update(sha256=sha256(data["frame_map"]), bytes=Path(data["frame_map"]).stat().st_size, rows=len(mapping))
            if len(mapping) != len(pool) or sorted(int(r["ordered_index"]) for r in mapping) != list(range(1, len(pool) + 1)):
                raise ValueError("frame_map must contain every 1-based ordered_index exactly once")
            by_role = {"train": [], "valid": []}
            for row in sorted(mapping, key=lambda r: int(r["ordered_index"])):
                if row["role"] not in by_role:
                    raise ValueError(f"Unexpected frame_map role: {row['role']}")
                by_role[row["role"]].append(pool[int(row["ordered_index"]) - 1])
            for role in by_role:
                if len(by_role[role]) != len(sets[role]):
                    raise ValueError(f"frame_map {role} count mismatch")
                available = defaultdict(list)
                for actual in sets[role]:
                    available[actual["geometry"]].append(actual)
                for expected in by_role[role]:
                    candidates = available[expected["geometry"]]
                    match = next((i for i, actual in enumerate(candidates) if targets_equal(expected, actual)), None)
                    if match is None:
                        raise ValueError(f"{role} energy/forces/stress or geometry differ from mapped pool index {expected['index']}")
                    candidates.pop(match)
            split_audit["pool_reference_mapping"] = "verified"
        except Exception as exc:
            errors.append(f"Split/reference mapping failed: {type(exc).__name__}: {exc}")
    else:
        split_audit["pool_reference_mapping"] = "unverified"
    composition = {}
    if sets.get("train"):
        elements = sorted({symbol for r in sets["train"] for symbol in r["composition"]})
        matrix = np.array([[r["composition"][symbol] for symbol in elements] for r in sets["train"]], dtype=float)
        rank = int(np.linalg.matrix_rank(matrix))
        pool_elements = sorted({symbol for r in sets.get("pool", []) for symbol in r["composition"]})
        composition = {"elements": elements, "pool_elements": pool_elements, "rows": len(matrix), "columns": len(elements), "rank": rank,
                       "per_element_E0_identifiable_from_composition": rank == len(elements),
                       "distinct_composition_counts": np.unique(matrix, axis=0).astype(int).tolist()}
        if rank < len(elements):
            warnings.append(f"Training composition matrix rank={rank}/{len(elements)}: individual elemental E0s cannot be identified uniquely; E0s strategy is explicit and no full-rank claim is made")
    output = Path(cfg["output_root"])
    for file in (foundation,) + tuple(Path(data[k]) for k in PATH_KEYS):
        if file == output or file.is_relative_to(output):
            errors.append("output_root must not contain or overwrite a model/data input")
    report = {"status": "passed_with_warnings" if warnings and not errors else ("passed" if not errors else "blocked"),
              "errors": errors, "warnings": warnings, "environment": env, "foundation_model": model_info,
              "datasets": summaries, "frame_map": frame_map_info, "split_audit": split_audit,
              "composition_audit": composition,
              "test_data_usage": "No test set is configured or used for training, validation, early stopping, E0 estimation or parameter selection."}
    return report


def render_mace_config(cfg, run_dir):
    run_dir = Path(run_dir).resolve()
    values = dict(cfg["training"])
    values.update(name=cfg["name"], foundation_model=str(run_dir / "inputs" / "foundation.model"), foundation_head=cfg["model"].get("head"),
                  train_file=str(run_dir / "inputs" / "train.xyz"), valid_file=str(run_dir / "inputs" / "valid.xyz"),
                  energy_key=cfg["data"]["energy_key"], forces_key=cfg["data"]["forces_key"], stress_key=cfg["data"]["stress_key"],
                  work_dir=str(run_dir), model_dir=str(run_dir / "models"), checkpoints_dir=str(run_dir / "checkpoints"),
                  log_dir=str(run_dir / "logs"), results_dir=str(run_dir / "results"), downloads_dir=str(run_dir / "downloads"),
                  pseudolabel_replay=False, restart_latest=False)
    return values


@contextmanager
def gpu_lock(cfg):
    stream = None
    if cfg["training"]["device"] == "cuda":
        import fcntl
        name = cfg["runtime"].get("gpu_lock")
        if not name or not Path(name).parent.is_dir():
            raise ValueError("CUDA requires an existing parent for the explicit shared runtime.gpu_lock")
        stream = Path(name).open("a+")
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            stream.close()
            raise RuntimeError("Shared GPU is busy; no model/CUDA operation or training was started") from exc
    try:
        yield
    finally:
        if stream is not None:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_UN)
            stream.close()


def inspect_foundation(cfg, report):
    """Only called under explicit execution and the shared GPU lock."""
    import gc
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    import torch
    from ase.data import atomic_numbers
    torch.set_num_threads(cfg["runtime"].get("threads", 1))
    model = torch.load(cfg["model"]["file"], map_location="cpu", weights_only=False)
    heads = list(getattr(model, "heads", ["Default"]))
    requested = cfg["model"].get("head")
    if requested is None:
        if len(heads) != 1:
            raise ValueError(f"Set model.head to one explicit head from {heads}")
        requested = heads[0]
    if requested not in heads:
        raise ValueError(f"Foundation head {requested!r} is unavailable; heads={heads}; no fallback accepted")
    numbers = {int(z) for z in model.atomic_numbers}
    unsupported = [s for s in report["composition_audit"]["pool_elements"] if atomic_numbers[s] not in numbers]
    if unsupported:
        raise ValueError(f"Dataset elements are unsupported by the foundation model: {unsupported}")
    metadata = {"available_heads": heads, "selected_head": requested, "atomic_numbers": sorted(numbers),
                "class": type(model).__name__, "r_max": float(model.r_max),
                "source_parameter_dtypes": sorted({str(p.dtype) for p in model.parameters() if p.is_floating_point()}),
                "source_floating_buffer_dtypes": sorted({str(p.dtype) for p in model.buffers() if p.is_floating_point()}),
                "checkpoint_inspection_device": "cpu", "torch_version": torch.__version__}
    del model
    gc.collect()
    return metadata


def freeze_foundation(cfg, metadata, target):
    """Freeze a run-local initialization; preserve the shared source byte-for-byte.

    MACE 0.3.16 estimates E0s before its ordinary precision conversion. A
    precision-matched local checkpoint therefore also prevents Float/Double
    mismatches during that explicitly requested E0-estimation step.
    """
    source, target = Path(cfg["model"]["file"]), Path(target)
    expected_hash = cfg["model"]["sha256"].lower()
    if sha256(source) != expected_hash:
        raise ValueError("Foundation checkpoint changed before freezing")
    requested = "torch." + cfg["training"]["default_dtype"]
    source_dtypes = set(metadata["source_parameter_dtypes"]) | set(metadata["source_floating_buffer_dtypes"])
    if not metadata["source_parameter_dtypes"]:
        raise ValueError("Foundation checkpoint has no floating trainable parameters")
    changed = source_dtypes != {requested}
    if changed:
        import gc
        import torch
        initialized = torch.load(source, map_location="cpu", weights_only=False)
        initialized = initialized.to(dtype=getattr(torch, cfg["training"]["default_dtype"]))
        actual = {str(p.dtype) for p in initialized.parameters() if p.is_floating_point()}
        if actual != {requested}:
            raise ValueError("Run-local foundation precision conversion did not produce the requested parameter dtype")
        temporary = target.with_name(target.name + ".writing")
        torch.save(initialized, temporary)
        temporary.replace(target)
        del initialized
        gc.collect()
    else:
        shutil.copy2(source, target)
        if sha256(target) != expected_hash:
            raise ValueError("Frozen foundation copy failed its hash check")
    if sha256(source) != expected_hash:
        raise ValueError("Shared foundation source changed during freezing")
    return {"path": str(target), "sha256": sha256(target), "bytes": target.stat().st_size,
            "source_path": str(source), "source_sha256": expected_hash,
            "source_parameter_dtypes": metadata["source_parameter_dtypes"],
            "source_floating_buffer_dtypes": metadata["source_floating_buffer_dtypes"],
            "initialization_dtype": requested, "precision_converted": changed,
            "source_cache_unchanged": True}


def run_training(config_path, cfg, audit):
    import yaml
    with gpu_lock(cfg):
        expected_hash = audit["foundation_model"]["sha256"]
        if sha256(cfg["model"]["file"]) != expected_hash:
            raise ValueError("Foundation checkpoint changed after static validation")
        cfg = {**cfg, "model": {**cfg["model"], "sha256": expected_hash}, "data": dict(cfg["data"])}
        for key, summary in audit["datasets"].items():
            cfg["data"]["expected_" + key] = summary["frames"]
        foundation = inspect_foundation(cfg, audit)
        cfg["model"]["head"] = foundation["selected_head"]
        output = Path(cfg["output_root"])
        output.mkdir(parents=True, exist_ok=True)
        run_dir = output / (datetime.now(timezone.utc).strftime("RUN_%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8])
        run_dir.mkdir(exist_ok=False)
        manifest_file = run_dir / "manifest.json"
        preparing = {"runner_version": VERSION, "status": "running", "phase": "freezing_inputs",
                     "created_utc": datetime.now(timezone.utc).isoformat(), "run_dir": str(run_dir),
                     "source_config": str(config_path), "child_started": False}
        write_json(manifest_file, preparing)
        try:
            inputs_dir = run_dir / "inputs"
            inputs_dir.mkdir()
            for key, name in (("pool", "pool.xyz"), ("train", "train.xyz"), ("valid", "valid.xyz"), ("frame_map", "frame_map.csv")):
                source = Path(cfg["data"][key])
                expected = audit["frame_map"]["sha256"] if key == "frame_map" else audit["datasets"][key]["sha256"]
                if sha256(source) != expected:
                    raise ValueError(f"{key} changed after static validation")
                target = inputs_dir / name
                shutil.copy2(source, target)
                if sha256(target) != expected:
                    raise ValueError(f"Frozen {key} copy failed its hash check")
            shutil.copy2(config_path, run_dir / "config_snapshot.yaml")
            shutil.copy2(Path(__file__).resolve(), run_dir / "train_snapshot.py")
            write_json(run_dir / "config_resolved.json", cfg)
            write_json(run_dir / "validation.json", audit)
            initialization = freeze_foundation(cfg, foundation, inputs_dir / "foundation.model")
            mace_cfg = render_mace_config(cfg, run_dir)
            mace_cfg["foundation_model"] = initialization["path"]
            mace_file = run_dir / "mace_training.yaml"
            mace_file.write_text(yaml.safe_dump(mace_cfg, sort_keys=False), encoding="utf-8")
        except BaseException as exc:
            preparing.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                             error=f"{type(exc).__name__}: {exc}", completed_utc=datetime.now(timezone.utc).isoformat())
            write_json(manifest_file, preparing)
            raise
        command = [sys.executable, "-m", "mace.cli.run_train", "--config", str(mace_file)]
        log_file = run_dir / "training.log"
        manifest = {"runner_version": VERSION, "status": "running", "created_utc": datetime.now(timezone.utc).isoformat(),
                    "run_dir": str(run_dir), "source_config": str(config_path), "source_config_sha256": sha256(config_path),
                    "resolved_config_sha256": sha256(run_dir / "config_resolved.json"), "runner_sha256": sha256(Path(__file__).resolve()),
                    "foundation": {**audit["foundation_model"], **foundation},
                    "initialization_checkpoint": initialization, "data": audit["datasets"],
                    "frame_map": audit["frame_map"], "composition_audit": audit["composition_audit"],
                    "environment": environment(), "training_command": command, "training_yaml_sha256": sha256(mace_file),
                    "training_log": str(log_file), "warnings": audit["warnings"], "test_set_used": False}
        write_json(manifest_file, manifest)
        child = None
        received_signal = None
        previous = {}
        def forward(sig, frame):
            nonlocal received_signal
            received_signal = int(sig)
            if child is not None and child.poll() is None:
                try:
                    os.killpg(child.pid, sig)
                except ProcessLookupError:
                    pass
        def finish_owned_child(send_term=False):
            if child is None:
                return None
            if child.poll() is not None:
                return child.returncode
            manifest["interruption_cleanup_attempted"] = True
            if send_term:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            try:
                return child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                manifest["owned_process_group_sigkill"] = True
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    return child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    manifest["owned_child_unreaped"] = True
                    return None
        try:
            if sha256(cfg["model"]["file"]) != audit["foundation_model"]["sha256"]:
                raise ValueError("Foundation checkpoint changed before training")
            worker_env = dict(os.environ)
            worker_env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
            worker_env["PYTHONDONTWRITEBYTECODE"] = "1"
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous[sig] = signal.signal(sig, forward)
            print("Run directory: " + str(run_dir), flush=True)
            print("Training log: " + str(log_file), flush=True)
            print("Command: " + shlex.join(command), flush=True)
            with log_file.open("xb") as log:
                if received_signal is not None:
                    raise InterruptedError(f"Signal {received_signal} received before child launch; no training started")
                child = subprocess.Popen(command, cwd=str(run_dir), env=worker_env, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
                # A signal can arrive while Popen is returning, before child is assigned.
                if received_signal is not None and child.poll() is None:
                    try:
                        os.killpg(child.pid, received_signal)
                    except ProcessLookupError:
                        pass
                manifest["child_pid"] = child.pid
                write_json(manifest_file, manifest)
                while True:
                    try:
                        rc = child.wait(timeout=1)
                        break
                    except subprocess.TimeoutExpired:
                        if received_signal is not None:
                            rc = finish_owned_child()
                            if rc is None:
                                raise RuntimeError("Owned child did not exit after signal and bounded cleanup; see child_pid and owned_child_unreaped. No other process was touched.")
                            break
            manifest["child_returncode"] = rc
            if received_signal is not None:
                manifest.update(status="interrupted", received_signal=received_signal)
                result = 128 + received_signal
            else:
                log_text = log_file.read_text(encoding="utf-8", errors="replace")
                exported = run_dir / "models" / (cfg["name"] + ".model")
                completed_marker = "Training complete" in log_text
                manifest["training_complete_marker"] = completed_marker
                if rc == 0 and completed_marker and exported.is_file() and exported.stat().st_size > 0:
                    manifest.update(status="complete", final_model={"path": str(exported), "sha256": sha256(exported), "bytes": exported.stat().st_size})
                    result = 0
                else:
                    manifest.update(status="failed", error="Require child returncode=0, 'Training complete' log marker, and nonempty exported models/<name>.model")
                    result = 3
            if sha256(cfg["model"]["file"]) != audit["foundation_model"]["sha256"]:
                manifest.update(status="failed", error="Foundation checkpoint changed during training")
                result = 3
        except BaseException as exc:
            if child is not None and child.poll() is None and not manifest.get("interruption_cleanup_attempted"):
                # Only this explicitly launched process group is signalled.
                finish_owned_child(send_term=True)
            interrupted = received_signal is not None or isinstance(exc, KeyboardInterrupt)
            manifest.update(status="interrupted" if interrupted else "failed",
                            error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
            if received_signal is not None:
                manifest["received_signal"] = received_signal
            result = 128 + received_signal if received_signal is not None else (130 if interrupted else 3)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
            manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
            write_json(manifest_file, manifest)
        print(json.dumps({"status": manifest["status"], "run_dir": str(run_dir),
                          "manifest": str(manifest_file)}, ensure_ascii=False), flush=True)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(Path(__file__).resolve().parent / "config.yaml"))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", "--dry-run", dest="check", action="store_true", help="Static check only; never runs MACE --dry_run")
    action.add_argument("--execute", action="store_true", help="Start a fresh explicitly configured fine-tuning run")
    action.add_argument("--environment", action="store_true", help="Package metadata only, without torch import")
    parser.add_argument("--resume", metavar="RUN_DIR", help="Reserved; safely rejected because MACE can silently fall back on restart failure")
    args = parser.parse_args(argv)
    if args.environment:
        print(json.dumps(environment(), ensure_ascii=False, indent=2))
        return 0
    if args.resume:
        print("ERROR: --resume is not enabled. MACE 0.3.16 can silently restart from epoch zero after checkpoint-load failure; use a separately reviewed recovery procedure. No training started.", file=sys.stderr)
        return 2
    try:
        config_path, cfg = load_config(args.config)
        configure_threads(cfg)
        audit = static_check(cfg)
        print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)
        if audit["errors"]:
            return 2
        if not args.execute:
            import yaml
            placeholder = Path(cfg["output_root"]) / "RUN_CREATED_ONLY_WITH_EXECUTE"
            print("\nSTATIC CHECK ONLY: no model loaded, no CUDA call, no training CLI, no run written.\n")
            print("Planned MACE YAML (paths will point to frozen inputs in the actual fresh run):")
            planned = render_mace_config(cfg, placeholder)
            planned["foundation_model"] = str(placeholder / "inputs" / "foundation.model")
            print(yaml.safe_dump(planned, sort_keys=False))
            print("Only --execute inspects checkpoint dtype and freezes inputs/foundation.model at the configured training precision; the shared source cache remains unchanged.")
            print("Planned command: " + shlex.join([sys.executable, "-m", "mace.cli.run_train", "--config", str(placeholder / "mace_training.yaml")]))
            return 0
        return run_training(config_path, cfg, audit)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
