"""Read-only input, split, data completeness and leakage validation.

The JSON-serializable report contains explicit exclusions and uncertainty.
No model is loaded and no input file is created, changed, or removed.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.geometry import find_mic
from ase.io import iread

# Only the source confirmed and reviewed for this stage may be executed.
# Supporting another converter requires an explicit review and code update.
REVIEWED_CONVERTER_SHA256 = "f5f0bd0d832b864bb636bb2e056b181c40d1603a2905ea1507103f55c219a6c8"


def _scalar_or_array(atoms, key):
    if not key:
        return None
    if key in atoms.info:
        return atoms.info[key]
    if key in atoms.arrays:
        return atoms.arrays[key]
    if atoms.calc is not None:
        return atoms.calc.results.get(key)
    return None


def _finite(value):
    try:
        return bool(np.isfinite(np.asarray(value, dtype=float)).all())
    except (ValueError, TypeError):
        return False


def _geometry_ok(atoms):
    return (len(atoms) > 0 and _finite(atoms.positions) and _finite(atoms.cell.array)
            and (not atoms.pbc.any() or abs(float(np.linalg.det(atoms.cell.array))) > 1e-12))


def _check_properties(atoms, conventions):
    errors = []
    for field, shape in (("energy_key", ()), ("forces_key", (len(atoms), 3)),
                         ("stress_key", None)):
        key = conventions.get(field)
        val = _scalar_or_array(atoms, key)
        if val is None:
            errors.append("missing %s (%s)" % (field, key))
            continue
        arr = np.asarray(val)
        if not _finite(arr):
            errors.append("non-finite %s" % field)
        elif field == "stress_key" and arr.shape not in ((6,), (9,), (3, 3)):
            errors.append("invalid stress shape %s" % (arr.shape,))
        elif shape is not None and arr.shape != shape:
            # A scalar stored as a one-element array is a valid scalar energy.
            if field != "energy_key" or arr.size != 1:
                errors.append("invalid %s shape %s" % (field, arr.shape))
    return errors


def _training_target_errors(atoms, conventions):
    return [problem for problem in _check_properties(atoms, conventions)
            if not problem.startswith("missing stress_key")]


def _read_converter(path):
    """Load the explicitly specified converter without creating __pycache__."""
    if not path:
        raise ValueError("VASP input requires an explicit converter path")
    file = Path(path)
    source = file.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != REVIEWED_CONVERTER_SHA256:
        raise ValueError("converter SHA256 %s has not been reviewed; review it before use" % digest)
    code = compile(source, str(file), "exec")
    namespace = {"__name__": "_mlip_readonly_converter", "__file__": str(file)}
    exec(code, namespace)
    func = namespace.get("load_frame")
    if not callable(func):
        raise ValueError("converter does not expose load_frame(folder, energy_kind)")
    return func


def _directories(root):
    """Find explicit VASP candidates including incomplete leaf directories."""
    candidates = ([root] if any((root / n).is_file() for n in
                                ("POSCAR", "OUTCAR", "vasprun.xml")) else [])
    for folder in sorted(p for p in root.rglob("*") if p.is_dir()):
        if any((folder / n).is_file() for n in ("POSCAR", "OUTCAR", "vasprun.xml")):
            candidates.append(folder)
        elif not any(p.is_dir() for p in folder.iterdir()):
            candidates.append(folder)
    for parent in candidates:
        if any(parent in child.parents for child in candidates if child != parent):
            raise ValueError("ambiguous nested VASP candidates under %s; configure individual calculation roots" % parent)
    return candidates


def _vasp_atoms(frame, conventions):
    atoms = Atoms(symbols=frame["symbols"], positions=frame["positions"],
                  cell=frame["cell"], pbc=True)
    if conventions.get("energy_key"):
        atoms.info[conventions["energy_key"]] = frame["energy"]
    if conventions.get("forces_key"):
        atoms.arrays[conventions["forces_key"]] = np.asarray(frame["forces"])
    if conventions.get("stress_key") and frame.get("stress") is not None:
        atoms.info[conventions["stress_key"]] = np.asarray(frame["stress"])
    if frame.get("energy_kind") is not None:
        atoms.info["energy_kind"] = frame["energy_kind"]
    return atoms


def _read_set(path, *, test, conventions, converter, energy_kind, seed_key):
    path = Path(path)
    structures, excluded, energy_kinds, missing_energy_kinds = [], [], set(), 0
    total, converged, convergence_status = 0, 0, "verified"
    if not path.exists():
        return [], {"path": str(path), "total": 0, "accepted": 0, "excluded": 0,
                    "electronic_convergence": "unverified", "excluded_structures": [],
                    "error": "input path does not exist"}
    if path.is_dir():
        if converter is None or energy_kind not in ("free", "sigma0"):
            return [], {"path": str(path), "total": None, "accepted": 0, "excluded": None,
                        "electronic_convergence": "unverified", "excluded_structures": [],
                        "error": "VASP input requires converter and explicit vasp_energy_kind (free or sigma0)"}
        if (conventions.get("stress_unit") != "eV/angstrom^3" or
                conventions.get("stress_sign") != "tensile_positive"):
            return [], {"path": str(path), "total": None, "accepted": 0, "excluded": None,
                        "electronic_convergence": "unverified", "excluded_structures": [],
                        "error": "VASP converter outputs eV/angstrom^3 tensile_positive; "
                                 "the declared stress unit and sign must match; no conversion is assumed"}
        try:
            candidates = _directories(path)
        except (OSError, ValueError) as exc:
            return [], {"path": str(path), "total": None, "accepted": 0, "excluded": None,
                        "electronic_convergence": "unverified", "excluded_structures": [], "error": str(exc)}
        for folder in candidates:
            total += 1
            try:
                frame = converter(folder, energy_kind)
                converged += 1  # loader checks convergence as well as source/geometry consistency
                atoms = _vasp_atoms(frame, conventions)
                energy_kinds.add(energy_kind)
                errors = [] if _geometry_ok(atoms) else ["invalid geometry"]
                if test:
                    errors.extend(_check_properties(atoms, conventions))
                else:
                    errors.extend(_training_target_errors(atoms, conventions))
                if errors:
                    raise ValueError("; ".join(errors))
                structures.append({"id": str(folder), "atoms": atoms, "seed": None})
            except Exception as exc:
                excluded.append({"id": str(folder), "reason": str(exc) or type(exc).__name__})
        # A loader may reject a calculation for provenance/geometry before its SCF state
        # is established; this is an accepted-loader count, not a pure SCF-only count.
        convergence_status = "checked_by_converter"
    else:
        # Existing XYZ is not proof of SCF convergence: require per-frame evidence.
        convergence_status = "verified" if test else "not_applicable"
        try:
            for index, atoms in enumerate(iread(str(path), index=":", format="extxyz")):
                total += 1
                label = "%s#%d" % (path, index)
                kind = atoms.info.get("energy_kind")
                if kind is None or str(kind).strip().lower() in ("", "unspecified", "unknown"):
                    missing_energy_kinds += 1
                else:
                    energy_kinds.add(str(kind).strip().lower())
                reasons = [] if _geometry_ok(atoms) else ["invalid geometry"]
                if test:
                    evidence = atoms.info.get("electronic_converged")
                    if evidence is not True and not isinstance(evidence, np.bool_):
                        reasons.append("electronic convergence unverified")
                        convergence_status = "unverified"
                    elif not bool(evidence):
                        reasons.append("electronic convergence is false")
                    else:
                        converged += 1
                    reasons.extend(_check_properties(atoms, conventions))
                else:
                    reasons.extend(_training_target_errors(atoms, conventions))
                if reasons:
                    excluded.append({"id": label, "reason": "; ".join(reasons)})
                    continue
                seed = atoms.info.get(seed_key) if seed_key else None
                if isinstance(seed, np.generic):
                    seed = seed.item()
                structures.append({"id": label, "atoms": atoms, "seed": seed,
                                   "source_dir": str(atoms.info.get("source_dir", ""))})
        except Exception as exc:
            excluded.append({"id": str(path), "reason": "parse failure; remaining frame count unknown: %s" % exc})
            total = None
    summary = {"path": str(path), "total": total, "accepted": len(structures),
               "excluded": len(excluded), "electronic_convergence": convergence_status,
               "converged": converged if test else None, "excluded_structures": excluded,
               "energy_kind_values": sorted(energy_kinds), "energy_kind_missing": missing_energy_kinds}
    if test and path.is_dir():
        summary["convergence_count_note"] = ("Count confirmed by complete converter loading; rejected "
            "calculations may have converged but failed other checks, so their convergence is unknown.")
    if not test:
        summary["converged"] = None
    return structures, summary


def fingerprint(atoms, decimals=6):
    """Canonical composition+rounded Cartesian-position hash; order invariant.

    Does not recognize rotation, global translation, wrapping or cell changes.
    """
    coords = np.round(atoms.positions, decimals=decimals)
    coords[coords == 0] = 0.0  # normalize -0.0
    rows = sorted((symbol, *(float(v) for v in pos))
                  for symbol, pos in zip(atoms.get_chemical_symbols(), coords))
    return hashlib.sha256(json.dumps(rows, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _nearest_rmsd(a, b):
    """Species-matched one-to-one nearest RMSD without rotational alignment.

    For periodic structures, only compare equal cells and PBC; use MIC. A cell
    mismatch is unverified, never implicitly treated as no overlap.
    """
    from scipy.optimize import linear_sum_assignment
    if len(a) != len(b) or sorted(a.get_chemical_symbols()) != sorted(b.get_chemical_symbols()):
        return None
    if not np.array_equal(a.pbc, b.pbc):
        return None
    if a.pbc.any() and not np.allclose(a.cell.array, b.cell.array, rtol=1e-8, atol=1e-8):
        return None
    symbols_a = np.asarray(a.get_chemical_symbols())
    symbols_b = np.asarray(b.get_chemical_symbols())
    squared = 0.0
    for symbol in sorted(set(symbols_a)):
        pa = a.positions[symbols_a == symbol]
        pb = b.positions[symbols_b == symbol]
        disp = (pa[:, None, :] - pb[None, :, :]).reshape(-1, 3)
        if a.pbc.any():
            disp, _ = find_mic(disp, a.cell, a.pbc)
        costs = np.einsum("ij,ij->i", disp, disp).reshape(len(pa), len(pb))
        rows, cols = linear_sum_assignment(costs)
        squared += float(costs[rows, cols].sum())
    return math.sqrt(squared / len(a))


def _same_frame(a, b, conventions):
    if (a.get_chemical_symbols() != b.get_chemical_symbols() or
            not np.array_equal(a.pbc, b.pbc) or
            not np.allclose(a.positions, b.positions, rtol=0, atol=1e-12) or
            not np.allclose(a.cell.array, b.cell.array, rtol=0, atol=1e-12)):
        return False
    for field in ("energy_key", "forces_key", "stress_key"):
        key = conventions.get(field)
        va, vb = _scalar_or_array(a, key), _scalar_or_array(b, key)
        if va is None or vb is None:
            if va is not None or vb is not None:
                return False
        elif np.shape(va) != np.shape(vb) or not np.allclose(va, vb, rtol=0, atol=1e-12):
            return False
    return True


def _split_summary(split_path, structures, n, train_fraction, fit_path, valid_path, conventions):
    result = {"path": str(split_path) if split_path else None, "status": "unverified"}
    if not split_path:
        result["reason"] = "split record missing"
        return result
    try:
        with Path(split_path).open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows or "role" not in rows[0]:
            raise ValueError("split CSV must contain role")
        counts = {role: sum(row["role"].strip().lower() == role for row in rows)
                  for role in ("train", "valid")}
        if counts["train"] + counts["valid"] != len(rows):
            raise ValueError("unknown split role; expected train or valid")
        expected_train = n * train_fraction
        if not math.isclose(expected_train, round(expected_train), abs_tol=1e-9):
            raise ValueError("N and split fraction cannot produce integral counts")
        if len(rows) != n or counts["train"] != round(expected_train):
            raise ValueError("split count inconsistent with N and configured fraction")
        ids = [x.get("source_dir", "") for x in rows]
        data_ids = [x.get("source_dir", "") for x in structures]
        if not all(ids) or not all(data_ids):
            result.update(status="unverified", counts=counts,
                          reason="split counts valid but source_dir linkage unavailable")
        elif ids != data_ids:
            raise ValueError("split source_dir order differs from training prefix")
        elif len(ids) != len(set(ids)):
            raise ValueError("duplicate source_dir values in split record")
        else:
            result.update(status="record_verified", counts=counts,
                          reason="split record matches prefix; actual fit/valid files not yet verified")
            if bool(fit_path) != bool(valid_path):
                raise ValueError("fit_path and valid_path must both be specified")
            if fit_path and valid_path:
                for role, file in (("train", fit_path), ("valid", valid_path)):
                    actual, summary = _read_set(file, test=False, conventions=conventions,
                                                converter=None, energy_kind=None, seed_key=None)
                    expected = [frame for row, frame in zip(rows, structures)
                                if row["role"].strip().lower() == role]
                    if summary.get("error") or summary["excluded"] or len(actual) != len(expected):
                        raise ValueError("%s input missing, unreadable, or has wrong frame count" % role)
                    if any(not _same_frame(a["atoms"], b["atoms"], conventions)
                           for a, b in zip(actual, expected)):
                        raise ValueError("%s input does not match split-record frames and target values" % role)
                    if any(a.get("source_dir") != b.get("source_dir") for a, b in zip(actual, expected)):
                        raise ValueError("%s input source_dir IDs differ from split record" % role)
                result.update(status="verified", reason="prefix, role record and explicit fit/valid files match")
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        result.update(status="invalid", reason=str(exc))
    return result


def validate_data(config, converter_path=None):
    """Return a JSON-serializable report from a validated, path-resolved config."""
    report = {"errors": [], "warnings": [], "open_questions": [], "test_sets": [],
              "train_sets": [], "leakage": {"exact": [], "near": [], "position_matches_unverified": [], "unverified_pairs": 0},
              "seed_checks": []}
    conventions = config.get("conventions", {})
    analysis = config.get("analysis", {})
    near_cfg = analysis.get("near_duplicate", {}) or {}
    decimals = near_cfg.get("round_decimals", 6)
    threshold = near_cfg.get("rmsd_threshold")
    seed_key = analysis.get("generation_seed_key")
    train_fraction = analysis.get("train_fraction", 0.8)
    energy_kind = conventions.get("vasp_energy_kind")
    if not isinstance(decimals, int) or not 0 <= decimals <= 12:
        raise ValueError("round_decimals must be an integer from 0 to 12")
    if threshold is not None and (not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or threshold <= 0):
        raise ValueError("rmsd_threshold must be finite and positive")
    if not isinstance(train_fraction, (int, float)) or not 0 < train_fraction < 1:
        raise ValueError("train_fraction must lie strictly between 0 and 1")
    try:
        converter = _read_converter(converter_path or config.get("vasp_to_train")) if (converter_path or config.get("vasp_to_train")) else None
    except Exception as exc:
        converter = None
        report["errors"].append("Cannot load explicitly configured converter: %s" % exc)
    tests, trains = [], []
    for item in config.get("test_sets", []):
        structures, summary = _read_set(item["path"], test=True, conventions=conventions,
                                        converter=converter, energy_kind=energy_kind, seed_key=seed_key)
        summary["id"] = item["id"]
        report["test_sets"].append(summary)
        tests.append((item["id"], structures))
        if summary.get("error") or not structures:
            report["errors"].append("Test %s: %s" % (item["id"], summary.get("error", "no accepted structures")))
        if summary["excluded"]:
            report["warnings"].append("Test %s: %s rejected or unreadable record(s); see excluded_structures" % (item["id"], summary["excluded"]))
        if summary["electronic_convergence"] == "unverified":
            report["open_questions"].append("Test %s contains frames with unverified electronic convergence" % item["id"])
    for method in config.get("methods", []):
        for item in method.get("train_sets", []):
            structures, summary = _read_set(item["path"], test=False, conventions=conventions,
                                            converter=converter, energy_kind=energy_kind, seed_key=seed_key)
            n = item["N"]
            summary.update(method=method["id"], N=n)
            summary["split"] = _split_summary(item.get("split_record"), structures, n, train_fraction,
                                              item.get("fit_path"), item.get("valid_path"), conventions)
            report["train_sets"].append(summary)
            fit_elements = None
            if summary["split"]["status"] == "verified":
                with Path(item["split_record"]).open(encoding="utf-8-sig", newline="") as handle:
                    roles = [row["role"].strip().lower() for row in csv.DictReader(handle)]
                fit_elements = set(itertools.chain.from_iterable(
                    st["atoms"].get_chemical_symbols() for role, st in zip(roles, structures)
                    if role == "train"))
            trains.append((method["id"], n, structures, fit_elements))
            if summary.get("error") or summary["total"] != n or summary["excluded"]:
                report["errors"].append("Training %s N=%s: expected %s complete frames; found total=%s, excluded=%s%s" %
                                        (method["id"], n, n, summary["total"], summary["excluded"],
                                         "; " + summary["error"] if summary.get("error") else ""))
            if summary["split"]["status"] == "invalid":
                report["errors"].append("Training %s N=%s: %s" % (method["id"], n, summary["split"]["reason"]))
            elif summary["split"]["status"] != "verified":
                report["open_questions"].append("Training %s N=%s: %s" % (method["id"], n, summary["split"]["reason"]))
    all_kinds = set()
    for summary in report["test_sets"] + report["train_sets"]:
        kinds = set(summary.get("energy_kind_values", []))
        unknown = kinds - {"free", "sigma0"}
        if unknown:
            report["errors"].append("Unrecognized energy_kind in %s: %s" % (summary["path"], ", ".join(sorted(unknown))))
        if summary.get("energy_kind_missing"):
            report["open_questions"].append("Energy kind unverified for %s: %s frame(s) lack energy_kind" %
                                            (summary["path"], summary["energy_kind_missing"]))
        all_kinds.update(kinds)
    if len(all_kinds) > 1:
        report["errors"].append("Mixed energy_kind across input frames: %s" % ", ".join(sorted(all_kinds)))
    if energy_kind in ("free", "sigma0") and any(k != energy_kind for k in all_kinds):
        report["errors"].append("Input energy_kind conflicts with conventions.vasp_energy_kind=%s" % energy_kind)
    if energy_kind not in ("free", "sigma0"):
        report["open_questions"].append("Intended energy kind unverified: declare conventions.vasp_energy_kind as free or sigma0")
    if threshold is None:
        report["open_questions"].append("Near-duplicate check not run: provide analysis.near_duplicate.rmsd_threshold")
    near_available = threshold is not None
    if near_available:
        try:
            from scipy.optimize import linear_sum_assignment  # noqa: F401
        except ImportError:
            report["errors"].append("Near-duplicate checking requires scipy; no fallback was used")
            report["open_questions"].append("Near-duplicate check not run: scipy is unavailable")
            near_available = False
    if not seed_key:
        report["open_questions"].append("Generation-seed comparison unverified: explicitly configure analysis.generation_seed_key")
    report["leakage"]["method"] = {"exact": "sorted species and rounded Cartesian coordinates, with matching cell and PBC",
                                      "round_decimals": decimals, "near_rmsd_threshold": threshold,
                                      "near": "species-matched one-to-one MIC RMSD; no translation or rotation alignment; equal periodic cells required"}
    report["open_questions"].append("Fingerprint does not prove absence of rotated, translated, wrapped or differently ordered periodic-cell equivalents")
    for test_id, test_structures in tests:
        for method, n, train_structures, train_elements in trains:
            test_elements = set(itertools.chain.from_iterable(s["atoms"].get_chemical_symbols() for s in test_structures))
            if train_elements is None:
                report["open_questions"].append("Test %s vs %s N=%s: fit-set element coverage unverified because actual fit/valid files are not fully verified" % (test_id, method, n))
            else:
                missing = sorted(test_elements - train_elements)
                if missing:
                    report["warnings"].append("Test %s vs %s N=%s has unseen fit-set elements: %s" % (test_id, method, n, ", ".join(missing)))
            train_by_hash = {}
            for st in train_structures:
                train_by_hash.setdefault(fingerprint(st["atoms"], decimals), []).append(st)
            for tst in test_structures:
                matches = train_by_hash.get(fingerprint(tst["atoms"], decimals), [])
                for trn in matches:
                    record = {"test_set": test_id, "test": tst["id"],
                              "method": method, "N": n, "train": trn["id"]}
                    if (np.array_equal(tst["atoms"].pbc, trn["atoms"].pbc) and
                            np.allclose(tst["atoms"].cell.array, trn["atoms"].cell.array,
                                        rtol=1e-8, atol=1e-8)):
                        report["leakage"]["exact"].append(record)
                    else:
                        record["reason"] = "rounded positions match but PBC or cell differs"
                        report["leakage"]["position_matches_unverified"].append(record)
                if near_available:
                    for trn in train_structures:
                        if any(trn is match for match in matches):
                            continue
                        if len(tst["atoms"]) != len(trn["atoms"]) or sorted(tst["atoms"].get_chemical_symbols()) != sorted(trn["atoms"].get_chemical_symbols()):
                            continue
                        distance = _nearest_rmsd(tst["atoms"], trn["atoms"])
                        if distance is None:
                            report["leakage"]["unverified_pairs"] += 1
                        elif distance <= threshold:
                            report["leakage"]["near"].append({"test_set": test_id, "test": tst["id"],
                                "method": method, "N": n, "train": trn["id"], "rmsd_A": distance})
            tst_seeds = [s["seed"] for s in test_structures]
            trn_seeds = [s["seed"] for s in train_structures]
            check = {"test_set": test_id, "method": method, "N": n, "status": "unverified"}
            if seed_key and tst_seeds and trn_seeds and all(v is not None for v in tst_seeds + trn_seeds):
                overlap = sorted(set(map(str, tst_seeds)) & set(map(str, trn_seeds)))
                check.update(status="overlap" if overlap else "disjoint", overlap=overlap)
                if overlap:
                    report["warnings"].append("Generation seeds overlap for %s vs %s N=%s" % (test_id, method, n))
            elif seed_key:
                report["open_questions"].append("Generation-seed overlap unverified for %s vs %s N=%s: one or more seed values unavailable" % (test_id, method, n))
            report["seed_checks"].append(check)
    if report["leakage"]["exact"]:
        report["errors"].append("Exact train/test structure fingerprint overlap detected")
    if report["leakage"]["near"]:
        report["warnings"].append("Near-duplicate train/test structures detected")
    if report["leakage"]["position_matches_unverified"]:
        report["open_questions"].append("Some position matches have different cells or PBC and require review")
    if report["leakage"]["unverified_pairs"]:
        report["open_questions"].append("Near-duplicate comparison skipped pairs with incompatible PBC or cells")
    return report
