"""Per-model finite-difference checks and checkpointable prediction caches."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import yaml
from ase.stress import full_3x3_to_voigt_6_stress

from .data_validation import _read_converter, _read_set, _scalar_or_array, fingerprint
from .provenance import fingerprints, input_paths, runtime_metadata, sha256

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from adapters import create_adapter


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _prefix(config):
    return "SYNTHETIC_" if config.get("analysis", {}).get("synthetic", False) else ""


def _config_key(config):
    value = dict(config)
    value.pop("output_root", None)
    return _digest(value)


def _adapter_source_hash():
    digest = hashlib.sha256()
    files = sorted((PROJECT / "adapters").glob("*.py"))
    files.append(Path(__file__).resolve())
    for file in files:
        digest.update(file.name.encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()


def _model_signature(model, backend_versions):
    versions = runtime_metadata()["packages"]
    for package in ("calorine", "pynep"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return _digest({"model": model, "model_sha256": sha256(Path(model["file"])),
                    "adapter_source_sha256": _adapter_source_hash(),
                    "backend_versions": backend_versions,
                    "versions": versions})


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _construct_adapter(model, workdir, config):
    if model.get("backend") == "synthetic_harmonic":
        if config.get("analysis", {}).get("synthetic") is not True:
            raise ValueError("SYNTHETIC harmonic adapter requires analysis.synthetic: true")
        from adapters.synthetic import SyntheticHarmonicAdapter
        return SyntheticHarmonicAdapter(model, workdir)
    return create_adapter(model, workdir)


def _verify_validation(config, config_path, validation_run):
    """Refuse failed, stale, modified or scientifically different validation."""
    prior = Path(validation_run)
    prefix = _prefix(config)
    manifest = _read_json(prior / (prefix + "manifest.json"))
    report = _read_json(prior / "04_data_tables" / (prefix + "validation.json"))
    previous_packages = manifest.get("runtime", {}).get("packages", {})
    current_packages = runtime_metadata()["packages"]
    for package in ("numpy", "ase", "PyYAML", "scipy", "scikit-learn"):
        if package not in previous_packages or previous_packages[package] != current_packages.get(package):
            raise ValueError("Scientific dependency changed since validation: " + package)
    from .overlap_policy import assess
    blockers, approved = assess(report, config)
    if (manifest.get("validation_status") not in ("passed", "passed_with_warnings")
            or blockers or report.get("approved_overrides", []) != approved):
        raise ValueError("Earlier validation failed, its overlap approval is invalid, or it has no complete success status")
    snapshot = yaml.safe_load((prior / (prefix + "config_snapshot.yaml")).read_text(encoding="utf-8"))
    if _config_key(snapshot) != _config_key(config):
        raise ValueError("Config differs from validated snapshot; rerun validation")
    old = manifest.get("input_files")
    if not isinstance(old, list) or not old:
        raise ValueError("Earlier validation has no input fingerprint list")
    current = fingerprints(list(input_paths(config, Path(config_path).resolve())))
    if any("error" in x for x in old + current):
        raise ValueError("A validation input cannot be fingerprinted")
    expected = {x["path"]: (x["sha256"], x["size_bytes"]) for x in old}
    actual = {x["path"]: (x["sha256"], x["size_bytes"]) for x in current}
    if expected != actual:
        raise ValueError("Inputs changed since validation; rerun validation")
    return _digest({"config": _config_key(config), "inputs": expected})


def _load_set(config, path, *, test):
    conv = config["conventions"]
    converter = _read_converter(config["vasp_to_train"]) if config.get("vasp_to_train") else None
    return _read_set(path, test=test, conventions=conv, converter=converter,
                     energy_kind=conv.get("vasp_energy_kind"),
                     seed_key=config.get("analysis", {}).get("generation_seed_key"))


def _small_reference_structure(config):
    """Use the same bounded, training-derived geometry for each model."""
    max_atoms = int(config.get("analysis", {}).get("selfcheck", {}).get("max_atoms", 16))
    if max_atoms < 1:
        raise ValueError("analysis.selfcheck.max_atoms must be positive")
    for method in config["methods"]:
        for train_set in method["train_sets"]:
            frames, summary = _load_set(config, train_set["path"], test=False)
            if frames:
                atoms = frames[0]["atoms"]
                if len(atoms) <= max_atoms:
                    return atoms.copy()
                symbols = atoms.get_chemical_symbols()
                types = sorted(set(symbols))
                if max_atoms < len(types):
                    raise ValueError("Selfcheck max_atoms is smaller than the number of species")
                selected = [symbols.index(symbol) for symbol in types]
                selected.extend(i for i in range(len(atoms)) if i not in selected)
                return atoms[sorted(selected[:max_atoms])]
    raise ValueError("No training structure available for selfcheck")


def finite_difference(adapter, atoms, *, displacement=0.01, strain=0.003,
                      force_atol=0.05, stress_atol=0.00005, rtol=0.05, seed=12345):
    """Compare energy gradients against force and all six stress components."""
    if displacement <= 0 or strain <= 0 or force_atol < 0 or stress_atol < 0 or rtol < 0:
        raise ValueError("Finite difference steps must be positive and tolerances nonnegative")
    if len(atoms) == 0 or not atoms.pbc.all() or atoms.get_volume() <= 0:
        raise ValueError("Selfcheck requires a non-empty fully periodic structure")
    base = adapter.predict(atoms)
    rng = np.random.default_rng(seed)
    force_candidates = np.argwhere(np.abs(base["forces"]) > 2 * force_atol)
    if not len(force_candidates):
        raise ValueError("Selfcheck inconclusive: all forces are too small relative to the configured tolerance")
    atom_index, axis = (int(x) for x in force_candidates[int(rng.integers(len(force_candidates)))])
    if (np.max(np.abs(base["stress"][:3])) <= 2 * stress_atol or
            np.max(np.abs(base["stress"][3:])) <= 2 * stress_atol):
        raise ValueError("Selfcheck inconclusive: both normal and shear stress need measurable signals above the configured tolerance")
    precision = None
    if adapter.backend_versions.get("nep_output_precision"):
        per_atom = abs(float(base["energy"]) / len(atoms))
        quantum = 10.0 ** (np.floor(np.log10(per_atom)) - 5) if per_atom else 0.0
        force_resolution = quantum * len(atoms) / (2 * displacement)
        stress_resolution = quantum * len(atoms) / (2 * strain * atoms.get_volume())
        precision = {"energy_quantum_eV_per_atom": quantum,
                     "force_resolution_eV_per_A": force_resolution,
                     "stress_resolution_eV_per_A3": stress_resolution}
        if force_resolution > force_atol / 2 or stress_resolution > stress_atol / 2:
            raise ValueError("NEP six-digit output precision makes finite differences inconclusive; increase steps or use a higher-precision backend")
    plus, minus = atoms.copy(), atoms.copy()
    plus.positions[atom_index, axis] += displacement
    minus.positions[atom_index, axis] -= displacement
    num_force = -(adapter.predict(plus)["energy"] - adapter.predict(minus)["energy"]) / (2 * displacement)
    model_force = float(base["forces"][atom_index, axis])
    force_error = abs(num_force - model_force)
    force_limit = force_atol + rtol * max(abs(num_force), abs(model_force))
    volume = atoms.get_volume()
    stress_numeric = []
    for i, j in ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)):
        deformation = np.zeros((3, 3))
        if i == j:
            deformation[i, j] = 1.0
        else:
            deformation[i, j] = deformation[j, i] = 0.5
        ep, em = atoms.copy(), atoms.copy()
        ep.set_cell(atoms.cell.array @ (np.eye(3) + strain * deformation), scale_atoms=True)
        em.set_cell(atoms.cell.array @ (np.eye(3) - strain * deformation), scale_atoms=True)
        stress_numeric.append((adapter.predict(ep)["energy"] - adapter.predict(em)["energy"]) / (2 * strain * volume))
    numerical = np.asarray(stress_numeric)
    predicted = np.asarray(base["stress"])
    errors = np.abs(numerical - predicted)
    limits = stress_atol + rtol * np.maximum(np.abs(numerical), np.abs(predicted))
    if not (np.isfinite(numerical).all() and np.isfinite(predicted).all() and np.isfinite(num_force)):
        raise ValueError("Non-finite finite difference results")
    return {"passed": bool(force_error <= force_limit and (errors <= limits).all()),
            "force": {"atom_index": atom_index, "axis": axis, "numeric": num_force,
                      "model": model_force, "abs_error": float(force_error), "tolerance": float(force_limit)},
            "stress": {"order": "xx yy zz yz xz xy", "unit": "eV/angstrom^3",
                       "sign": "tensile_positive", "numeric": numerical.tolist(),
                       "model": predicted.tolist(), "abs_error": errors.tolist(), "tolerances": limits.tolist()},
            "parameters": {"displacement_A": displacement, "strain": strain, "force_atol": force_atol,
                           "stress_atol": stress_atol, "rtol": rtol, "seed": seed},
            "backend_precision": precision}


def _selfcheck_kwargs(config):
    options = config.get("analysis", {}).get("selfcheck", {})
    return {key: options[key] for key in ("displacement", "strain", "force_atol", "stress_atol", "rtol", "seed") if key in options}


def run_selfcheck(config, config_path, validation_run, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    validation_key = _verify_validation(config, config_path, validation_run)
    reference = _small_reference_structure(config)
    records = []
    for model_index, model in enumerate(config["models"], 1):
        print("[SELFCHECK %d/%d] %s" % (model_index, len(config["models"]), model["id"]), flush=True)
        record = {"model_id": model["id"], "status": "failed"}
        try:
            adapter = _construct_adapter(model, output_dir / "scratch", config)
            record["signature"] = _model_signature(model, adapter.backend_versions)
            record["backend_versions"] = adapter.backend_versions
            record["result"] = finite_difference(adapter, reference, **_selfcheck_kwargs(config))
            record["status"] = "passed" if record["result"]["passed"] else "failed"
            if record["status"] != "passed":
                record["error"] = "Energy-force or energy-strain finite-difference check failed"
        except Exception as exc:
            record["error"] = "%s: %s" % (type(exc).__name__, exc)
        records.append(record)
        print("[SELFCHECK %s] %s%s" % (record["status"].upper(), model["id"],
              (": " + record["error"]) if record.get("error") else ""), flush=True)
    if _verify_validation(config, config_path, validation_run) != validation_key:
        raise ValueError("Inputs changed during selfcheck; run validation again")
    passed_count = sum(x["status"] == "passed" for x in records)
    status = "passed" if passed_count == len(records) and records else ("partial" if passed_count else "failed")
    report = {"validation_key": validation_key, "config_key": _config_key(config),
              "reference_geometry_sha256": fingerprint(reference), "reference_atoms": len(reference),
              "status": status, "passed_models": passed_count, "total_models": len(records),
              "models": records}
    (output_dir / (_prefix(config) + "selfcheck.json")).write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return report


def _reference_arrays(atoms, conv):
    e = float(np.asarray(_scalar_or_array(atoms, conv["energy_key"])).reshape(-1)[0])
    f = np.asarray(_scalar_or_array(atoms, conv["forces_key"]), dtype=float)
    s = np.asarray(_scalar_or_array(atoms, conv["stress_key"]), dtype=float)
    if s.shape == (9,):
        s = s.reshape(3, 3)
    if s.shape == (3, 3):
        s = full_3x3_to_voigt_6_stress(s)
    if f.shape != (len(atoms), 3) or s.shape != (6,) or not all(np.isfinite(x).all() for x in (np.asarray(e), f, s)):
        raise ValueError("Invalid reference energy, force, or stress")
    return e, f, s


def _cache_key(model, signature, subset, current_input_records, conv):
    return _digest({"model": model, "model_signature": signature, "test_id": subset["id"],
                    "test_inputs": current_input_records, "conventions": conv,
                    "schema": "mlip_compare_prediction_v1"})


def _write_npz(path, entries, metadata):
    keys = list(entries)
    n = np.asarray([len(entries[k]["reference_forces"]) for k in keys], dtype=np.int64)
    def values(field, tail):
        if not keys:
            return np.empty((0,) + tail, dtype=float)
        return np.asarray([entries[k][field] for k in keys], dtype=float)
    fields = {"ids": np.asarray(keys, dtype=str), "numbers_counts": n,
              "reference_energy": values("reference_energy", ()),
              "predicted_energy": values("predicted_energy", ()),
              "reference_stress": values("reference_stress", (6,)),
              "predicted_stress": values("predicted_stress", (6,)),
              "reference_forces": np.concatenate([entries[k]["reference_forces"] for k in keys], axis=0) if keys else np.empty((0, 3)),
              "predicted_forces": np.concatenate([entries[k]["predicted_forces"] for k in keys], axis=0) if keys else np.empty((0, 3)),
              "metadata_json": np.asarray(json.dumps(metadata, sort_keys=True, ensure_ascii=False, allow_nan=False))}
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as handle:
        np.savez_compressed(handle, **fields)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def _load_cache(path, expected_key):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata_json"].item()))
        if meta.get("cache_key") != expected_key:
            raise ValueError("Cache key mismatch")
        ids = [str(x) for x in data["ids"]]
        counts = np.asarray(data["numbers_counts"], dtype=int)
        if len(ids) != len(set(ids)) or len(counts) != len(ids) or (counts <= 0).any():
            raise ValueError("Invalid cache IDs/counts")
        entries, start = {}, 0
        for i, key in enumerate(ids):
            end = start + counts[i]
            entries[key] = {"reference_energy": float(data["reference_energy"][i]),
                "predicted_energy": float(data["predicted_energy"][i]),
                "reference_forces": np.array(data["reference_forces"][start:end]),
                "predicted_forces": np.array(data["predicted_forces"][start:end]),
                "reference_stress": np.array(data["reference_stress"][i]),
                "predicted_stress": np.array(data["predicted_stress"][i])}
            if not all(np.isfinite(np.asarray(value)).all() for value in entries[key].values()):
                raise ValueError("Non-finite cached value")
            start = end
        if start != len(data["reference_forces"]) or start != len(data["predicted_forces"]):
            raise ValueError("Invalid force cache length")
        return entries


def _selfcheck_partition(config, check, validation_key):
    """Only passed individual checks can produce predictions; reject incomplete/tampered checks."""
    if check.get("validation_key") != validation_key or check.get("config_key") != _config_key(config):
        raise ValueError("Selfcheck report is stale or mismatches validation/configuration")
    records = check.get("models")
    if not isinstance(records, list) or any(not isinstance(x, dict) for x in records):
        raise ValueError("Malformed selfcheck model records")
    ids = [x.get("model_id") for x in records]
    expected = [x["id"] for x in config["models"]]
    if len(ids) != len(set(ids)) or set(ids) != set(expected):
        raise ValueError("Selfcheck does not cover exactly the configured model IDs")
    if any(x.get("status") not in ("passed", "failed") for x in records):
        raise ValueError("Invalid individual selfcheck status")
    checked = {x["model_id"]: x for x in records}
    passed = [mid for mid in expected if checked[mid]["status"] == "passed"]
    skipped = [{"model_id": mid, "reason": str(checked[mid].get("error") or "Selfcheck failed without a reported reason")}
               for mid in expected if checked[mid]["status"] == "failed"]
    expected_status = "passed" if passed and not skipped else ("partial" if passed else "failed")
    if check.get("status") != expected_status or not passed:
        raise ValueError("Selfcheck status is inconsistent or no models passed")
    for mid in passed:
        if not checked[mid].get("signature") or not isinstance(checked[mid].get("backend_versions"), dict):
            raise ValueError("Passed selfcheck lacks model signature: " + mid)
    return checked, passed, skipped


def run_predict(config, config_path, validation_run, selfcheck_run, output_dir, cache_dirs=()):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    validation_key = _verify_validation(config, config_path, validation_run)
    check = _read_json(Path(selfcheck_run) / (_prefix(config) + "selfcheck.json"))
    checked, passed, skipped = _selfcheck_partition(config, check, validation_key)
    if config["conventions"]["stress_sign"] != "tensile_positive" or config["conventions"]["stress_unit"] != "eV/angstrom^3":
        raise ValueError("Prediction currently requires tensile_positive reference stress in eV/angstrom^3; no automatic sign correction")
    output = output_dir / "predictions"
    output.mkdir(exist_ok=True)
    results = []
    for model in config["models"]:
        record = checked[model["id"]]
        if model["id"] not in passed:
            continue
        adapter = _construct_adapter(model, output_dir / "scratch", config)
        signature = _model_signature(model, adapter.backend_versions)
        if record.get("signature") != signature:
            raise ValueError("Model, adapter, backend or environment changed since selfcheck: " + model["id"])
        for subset in config["test_sets"]:
            print("[PREDICT] model=%s test=%s" % (model["id"], subset["id"]), flush=True)
            structures, summary = _load_set(config, subset["path"], test=True)
            test_files = fingerprints([Path(subset["path"])])
            if any("error" in item for item in test_files):
                raise ValueError("Cannot fingerprint test subset: " + subset["id"])
            key = _cache_key(model, signature, subset, test_files, config["conventions"])
            filename = _prefix(config) + key + ".npz"
            path = output / filename
            entries, cache_source = {}, None
            for directory in cache_dirs:
                directory = Path(directory)
                candidates = (directory / "predictions" / filename, directory / filename)
                existing = next((candidate for candidate in candidates if candidate.is_file()), None)
                if existing is not None:
                    entries = _load_cache(existing, key)
                    cache_source = str(existing)
                    break
            accepted_ids = {s["id"] for s in structures}
            if not set(entries) <= accepted_ids:
                raise ValueError("Cache contains unexpected structure IDs")
            failed = list(summary.get("excluded_structures", []))
            meta = {"schema": "mlip_compare_prediction_v1", "model_id": model["id"],
                    "model_type": model["type"], "type": model["type"], "method": model.get("method"),
                    "N": model.get("N"), "seed": model.get("seed"), "test_id": subset["id"],
                    "synthetic": bool(config.get("analysis", {}).get("synthetic", False)),
                    "cache_key": key, "status": "partial", "failed": failed,
                    "total": summary["total"], "cache_source": cache_source,
                    "energy_unit": "eV", "force_unit": "eV/angstrom",
                    "stress_unit": "eV/angstrom^3", "stress_sign": "tensile_positive",
                    "stress_order": "xx yy zz yz xz xy"}
            _write_npz(path, entries, meta)
            for structure_index, item in enumerate(structures, 1):
                sid = item["id"]
                reference_e, reference_f, reference_s = _reference_arrays(item["atoms"], config["conventions"])
                if sid in entries:
                    existing = entries[sid]
                    if (not np.isclose(existing["reference_energy"], reference_e, rtol=0, atol=1e-12)
                        or not np.array_equal(existing["reference_forces"], reference_f)
                        or not np.array_equal(existing["reference_stress"], reference_s)):
                        raise ValueError("Cached reference differs from current validated input: " + sid)
                    continue
                try:
                    prediction = adapter.predict(item["atoms"])
                    entries[sid] = {"reference_energy": reference_e, "predicted_energy": prediction["energy"],
                                    "reference_forces": reference_f, "predicted_forces": prediction["forces"],
                                    "reference_stress": reference_s, "predicted_stress": prediction["stress"]}
                except Exception as exc:
                    failed.append({"id": sid, "reason": "%s: %s" % (type(exc).__name__, exc)})
                meta["failed"] = failed
                _write_npz(path, entries, meta)
                if structure_index % 10 == 0 or structure_index == len(structures):
                    print("[PROGRESS] model=%s test=%s processed=%d/%d failed=%d" %
                          (model["id"], subset["id"], structure_index, len(structures), len(failed)), flush=True)
            meta["status"] = "complete" if not failed else "partial"
            _write_npz(path, entries, meta)
            results.append({"model_id": model["id"], "test_id": subset["id"], "file": str(path.resolve()),
                            "sha256": sha256(path), "successful": len(entries),
                            "failed": failed, "cache_source": cache_source})
    if _verify_validation(config, config_path, validation_run) != validation_key:
        raise ValueError("Inputs changed during prediction; results are not eligible for evaluation")
    report = {"validation_key": validation_key, "selfcheck_run": str(selfcheck_run),
              "outputs": results, "skipped_models": skipped,
              "total_models": len(config["models"]), "passed_models": len(passed),
              "status": "partial" if skipped or any(x["failed"] for x in results) else "complete"}
    (output_dir / (_prefix(config) + "prediction_report.json")).write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return report


def verify_prediction_run(config, config_path, validation_run, selfcheck_run, prediction_run):
    """Return verified NPZ paths or reject stale/changed predictions before evaluation."""
    validation_key = _verify_validation(config, config_path, validation_run)
    check = _read_json(Path(selfcheck_run) / (_prefix(config) + "selfcheck.json"))
    checks, passed, skipped = _selfcheck_partition(config, check, validation_key)
    models = {x["id"]: x for x in config["models"]}
    subsets = {x["id"]: x for x in config["test_sets"]}
    for mid in passed:
        model = models[mid]
        record = checks[mid]
        if record.get("status") != "passed" or record.get("signature") != _model_signature(model, record.get("backend_versions", {})):
            raise ValueError("Model or adapter changed since selfcheck: " + mid)
    root = Path(prediction_run).resolve()
    report = _read_json(root / (_prefix(config) + "prediction_report.json"))
    if report.get("validation_key") != validation_key:
        raise ValueError("Prediction report refers to stale inputs")
    if report.get("skipped_models", []) != skipped:
        raise ValueError("Skipped models do not exactly match the selfcheck failures")
    paths = []
    seen = set()
    for item in report.get("outputs", []):
        mid, tid = item["model_id"], item["test_id"]
        if mid not in passed or tid not in subsets or (mid, tid) in seen:
            raise ValueError("Unknown or duplicate model/test pair in prediction report")
        seen.add((mid, tid))
        path = Path(item["file"]).resolve()
        if not path.is_relative_to(root / "predictions") or not path.is_file():
            raise ValueError("Prediction file is outside its recorded run")
        if sha256(path) != item.get("sha256"):
            raise ValueError("Prediction file hash changed: " + str(path))
        subset_records = fingerprints([Path(subsets[tid]["path"])])
        if any("error" in x for x in subset_records):
            raise ValueError("Cannot fingerprint test subset: " + tid)
        key = _cache_key(models[mid], checks[mid]["signature"], subsets[tid], subset_records, config["conventions"])
        entries = _load_cache(path, key)
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata_json"].item()))
        if meta.get("model_id") != mid or meta.get("test_id") != tid or len(entries) != item.get("successful"):
            raise ValueError("Prediction metadata does not match its report")
        paths.append(path)
    expected = {(m, t) for m in passed for t in subsets}
    if seen != expected:
        raise ValueError("Prediction report does not cover every configured model/test pair")
    return paths
