"""Evaluate immutable, explicit model/test prediction caches.

All scalar metrics and bootstrap calculations delegate to metrics.py. Inputs
are never modified and an individual bad cache cannot silently disappear.
"""
from __future__ import annotations

from collections import defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from .metrics import compute_metrics, structure_bootstrap, paired_bootstrap, macro_metrics, summarize_seeds


FIELDS = ["model", "model_type", "method", "N", "seed", "test_subset",
          "property", "n_structs", "n_values", "R2", "R2_ci_low", "R2_ci_high",
          "RMSE", "RMSE_ci_low", "RMSE_ci_high", "MAE", "max_err", "mean_err",
          "test_std", "rmse_over_std", "offset_corrected_RMSE", "in_distribution",
          "failed_predictions"]
PAIRED_FIELDS = ["model_a", "model_b", "model_type", "method_a", "method_b", "N",
                 "seed_a", "seed_b", "test_subset", "property", "metric",
                 "difference_a_minus_b", "ci_low", "ci_high", "contains_zero",
                 "n_structs", "n_undefined", "R2_a", "RMSE_a", "R2_b", "RMSE_b", "test_std", "reason"]
SEED_FIELDS = ["model_type", "method", "N", "test_subset", "property", "metric", "n_seeds",
               "n_unknown", "n_undefined", "mean", "min", "max", "std", "insufficient_seeds", "reason"]
VALUE_FIELDS = ["model", "model_type", "method", "N", "seed", "test_subset", "structure_id",
                "property", "component", "reference", "prediction", "units"]
ERROR_FIELDS = ["model", "model_type", "method", "N", "seed", "test_subset", "structure_id",
                "property", "absolute_error_mean", "absolute_error_max", "rmse", "n_values"]
FAIL_FIELDS = ["model", "test_subset", "structure_id", "stage", "reason", "source"]
STRESS_DIAG_FIELDS = ["model", "test_subset", "n_structs", "R2", "RMSE", "test_std", "flipped_R2", "flipped_RMSE", "flagged", "rule"]
VIRIAL_UNAVAILABLE_FIELDS = ["model", "test_subset", "reason"]


def _safe_key(row):
    return (str(row.get("model_type")), str(row.get("method")), str(row.get("N")),
            str(row.get("seed")), str(row.get("model")), str(row.get("test_subset")))


def _distribution(config, subset, method):
    if subset in {"pooled", "macro"} or method is None:
        return None
    spec = next((x for x in config["test_sets"] if x["id"] == subset), None)
    if spec is None:
        raise ValueError("Unknown test subset " + subset)
    if spec.get("kind") == "external":
        return False
    declared = spec.get("in_distribution_methods")
    if declared is None or not declared:
        return None
    return method in declared


def _load_cache(path, config):
    """Load strict, no-pickle cache and verify identifiers, units, shapes."""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(np.asarray(z["metadata_json"]).item()))
        ids = np.asarray(z["ids"])
        raw_counts = np.asarray(z["numbers_counts"])
        if ids.ndim != 1 or raw_counts.ndim != 1 or len(ids) != len(raw_counts):
            raise ValueError("ids and numbers_counts must be 1D of equal length")
        if np.any(raw_counts != raw_counts.astype(int)) or np.any(raw_counts <= 0):
            raise ValueError("invalid atom counts")
        counts = raw_counts.astype(int)
        ids = [str(x) for x in ids]
        if not all(ids) or len(set(ids)) != len(ids):
            raise ValueError("structure IDs must be unique and nonempty within a test set")
        arrays = {name: np.asarray(z[name], dtype=float) for name in (
            "reference_energy", "predicted_energy", "reference_forces", "predicted_forces",
            "reference_stress", "predicted_stress")}
    n, n_atoms = len(ids), int(np.sum(counts))
    for name in ("reference_energy", "predicted_energy"):
        if arrays[name].shape != (n,):
            raise ValueError(name + " shape mismatch")
    for name in ("reference_forces", "predicted_forces"):
        if arrays[name].shape != (n_atoms, 3):
            raise ValueError(name + " shape mismatch")
    for name in ("reference_stress", "predicted_stress"):
        if arrays[name].shape != (n, 6):
            raise ValueError(name + " shape mismatch")
    mid, tid = meta.get("model_id"), meta.get("test_id")
    model = next((x for x in config["models"] if x["id"] == mid), None)
    if model is None or tid not in {x["id"] for x in config["test_sets"]}:
        raise ValueError("cache model_id/test_id not present in config")
    if bool(meta.get("synthetic", False)) != bool(config.get("analysis", {}).get("synthetic", False)):
        raise ValueError("SYNTHETIC and real prediction caches cannot be mixed")
    conventions = {"energy_unit": "eV", "force_unit": "eV/angstrom", "stress_unit": "eV/angstrom^3",
                   "stress_sign": "tensile_positive", "stress_order": "xx yy zz yz xz xy"}
    for key, expected in conventions.items():
        if meta.get(key) != expected:
            raise ValueError("cache missing or incompatible explicit convention: " + key)
    # The cache is tied to the model ID and config; mismatched metadata is not silently accepted.
    for key, target in (("method", "method"), ("N", "N"), ("seed", "seed"), ("type", "type")):
        if key in meta and meta[key] != model.get(target):
            raise ValueError("cache %s differs from configured model" % key)
    return meta, model, tid, ids, counts, arrays


def _flatten(out, records, base, tid, failed_count, config, n_resamples, seed):
    for prop in ("energy", "forces", "stress"):
        refs = {k: v[prop][0] for k, v in records.items()}
        preds = {k: v[prop][1] for k, v in records.items()}
        summary = structure_bootstrap(refs, preds, n_resamples=n_resamples, seed=seed)
        estimate, intervals = summary["estimate"], summary["intervals"]
        result = dict(base, test_subset=tid, property=prop, **estimate)
        for key in ("R2", "RMSE"):
            result[key + "_ci_low"] = intervals[key]["low"]
            result[key + "_ci_high"] = intervals[key]["high"]
        result["offset_corrected_RMSE"] = estimate["offset_corrected_RMSE"] if prop == "energy" else None
        result["in_distribution"] = _distribution(config, tid, base["method"])
        result["failed_predictions"] = failed_count
        out.append(result)


def _macro_intervals(subsets, prop, n_resamples, seed):
    """Stratified bootstrap: resample whole structures separately in each subset."""
    if any(len(records) < 2 for records in subsets.values()):
        return {x: (None, None) for x in ("R2", "RMSE")}
    rng = np.random.default_rng(seed)
    vals = {"R2": [], "RMSE": []}
    for _ in range(n_resamples):
        subset_estimates = []
        for records in subsets.values():
            items = list(records.values())
            picks = rng.integers(0, len(items), len(items))
            ref = np.concatenate([items[i][prop][0] for i in picks])
            pred = np.concatenate([items[i][prop][1] for i in picks])
            subset_estimates.append(compute_metrics(ref, pred))
        for key in vals:
            samples = [x[key] for x in subset_estimates]
            vals[key].append(None if any(x is None for x in samples) else float(np.mean(samples)))
    return {key: ((None, None) if any(v is None for v in seq)
                  else tuple(float(x) for x in np.quantile(seq, [0.025, 0.975])))
            for key, seq in vals.items()}


def summarize_seed_rows(rows):
    """Summarize each metric across known seeds; never hide undefined values."""
    seed_groups = defaultdict(list)
    for row in rows:
        seed_groups[(row["model_type"], row["method"], row["N"], row["test_subset"], row["property"])].append(row)
    seeds = []
    statistics = ("R2", "RMSE", "MAE", "max_err", "mean_err", "test_std", "rmse_over_std", "offset_corrected_RMSE")
    for key, group in sorted(seed_groups.items(), key=lambda x: str(x[0])):
        for metric in statistics:
            if metric == "offset_corrected_RMSE" and key[-1] != "energy":
                continue  # Offset correction is defined only for energy.
            known, duplicate = {}, False
            for row in group:
                seed = row.get("seed")
                if seed is not None:
                    if seed in known:
                        duplicate = True
                    known[seed] = row.get(metric)
            unknown = sum(row.get("seed") is None for row in group)
            undefined = sum(value is None or not np.isfinite(value) for value in known.values())
            reasons = []
            if duplicate:
                reasons.append("duplicate seed; cannot aggregate")
            if undefined:
                reasons.append("%d known seed(s) have undefined %s; aggregate unavailable" % (undefined, metric))
            if unknown:
                reasons.append("%d unknown seed(s) not included in seed summary" % unknown)
            if not known:
                reasons.append("no known seeds")
            item = dict(zip(("model_type", "method", "N", "test_subset", "property"), key), metric=metric)
            if known and not duplicate and not undefined:
                item.update(summarize_seeds(known))
            else:
                item.update(n_seeds=len(known), mean=None, min=None, max=None, std=None,
                            insufficient_seeds=len(known) < 3)
            item.update(n_unknown=unknown, n_undefined=undefined, reason="; ".join(reasons))
            seeds.append(item)
    return seeds


def _derive_virial_sidecars(config, grouped, skipped_ids):
    """Derive W=-V*sigma from validated structures; never guess missing volumes.

    Returned records deliberately remain separate from the established energy,
    force and stress tables.  Cache IDs are joined within each test subset;
    references must still match the source structure before its volume is used.
    A partial cache yields virials only for its verified successful structures.
    """
    from .prediction import _load_set, _reference_arrays

    n_resamples = config["analysis"]["bootstrap"]["n_resamples"]
    seed = config["analysis"]["bootstrap"]["seed"]
    metrics, values, unavailable = [], [], []
    derived = {}
    specs = {item["id"]: item for item in config["test_sets"]}
    geometry, geometry_error = {}, {}
    conventions = config.get("conventions", {})
    convention_error = None
    if (conventions.get("stress_sign") != "tensile_positive" or
            conventions.get("stress_unit") != "eV/angstrom^3"):
        convention_error = "virial requires explicit tensile_positive stress in eV/angstrom^3"
    for tid, spec in specs.items():
        try:
            if convention_error:
                raise ValueError(convention_error)
            if not spec.get("path"):
                raise ValueError("test set has no configured structure path")
            structures, summary = _load_set(config, spec["path"], test=True)
            if summary.get("error"):
                raise ValueError(summary["error"])
            ids = [item["id"] for item in structures]
            if len(ids) != len(set(ids)):
                raise ValueError("duplicate source structure IDs")
            geometry[tid] = {item["id"]: item["atoms"] for item in structures}
        except Exception as exc:
            geometry_error[tid] = "%s: %s" % (type(exc).__name__, exc)

    def add_metrics(base, tid, records, failed_count):
        refs = {k: pair[0] for k, pair in records.items()}
        preds = {k: pair[1] for k, pair in records.items()}
        summary = structure_bootstrap(refs, preds, n_resamples=n_resamples, seed=seed)
        estimate, intervals = summary["estimate"], summary["intervals"]
        row = dict(base, test_subset=tid, property="virial", **estimate)
        for key in ("R2", "RMSE"):
            row[key + "_ci_low"] = intervals[key]["low"]
            row[key + "_ci_high"] = intervals[key]["high"]
        row.update(offset_corrected_RMSE=None,
                   in_distribution=_distribution(config, tid, base["method"]),
                   failed_predictions=failed_count)
        metrics.append(row)

    for model in config["models"]:
        for tid in specs:
            mid = model["id"]
            if mid in skipped_ids or (mid, tid) not in grouped:
                unavailable.append({"model": mid, "test_subset": tid,
                                    "reason": "no verified prediction cache for model and test set"})
                continue
            if tid in geometry_error:
                unavailable.append({"model": mid, "test_subset": tid,
                                    "reason": "source structures unavailable: " + geometry_error[tid]})
                continue
            base, records, failed_count = grouped[(mid, tid)]
            entries = {}
            try:
                for sid, data in records.items():
                    if sid not in geometry[tid]:
                        raise ValueError("cached structure ID absent from validated source: " + sid)
                    atoms = geometry[tid][sid]
                    if not np.asarray(atoms.pbc, dtype=bool).all():
                        raise ValueError("structure is not fully periodic: " + sid)
                    volume = float(atoms.get_volume())
                    if not np.isfinite(volume) or volume <= 0:
                        raise ValueError("nonpositive or non-finite cell volume: " + sid)
                    _, force_ref, stress_ref = _reference_arrays(atoms, conventions)
                    ref, pred = data["stress"]
                    if force_ref.size != data["forces"][0].size:
                        raise ValueError("source atom count differs from cache: " + sid)
                    if not np.allclose(stress_ref, ref, rtol=0, atol=1e-12):
                        raise ValueError("source reference stress differs from cache: " + sid)
                    a, b = -volume * ref, -volume * pred
                    if not np.isfinite(a).all() or not np.isfinite(b).all():
                        raise ValueError("non-finite derived virial: " + sid)
                    entries[sid] = (a, b)
                if not entries:
                    raise ValueError("no usable structures")
            except Exception as exc:
                unavailable.append({"model": mid, "test_subset": tid,
                                    "reason": "%s: %s" % (type(exc).__name__, exc)})
                continue
            derived[(mid, tid)] = (base, entries, failed_count)
            add_metrics(base, tid, entries, failed_count)
            for sid, (reference, prediction) in entries.items():
                for index, (a, b) in enumerate(zip(reference, prediction)):
                    values.append(dict(base, test_subset=tid, structure_id=sid,
                                       property="virial", component=index,
                                       reference=float(a), prediction=float(b), units="eV"))

    for model in config["models"]:
        mid = model["id"]
        if not specs or any((mid, tid) not in derived for tid in specs):
            continue  # Never present an incomplete subset collection as pooled.
        joint, count = {}, 0
        for tid in sorted(specs):
            base, entries, failed = derived[(mid, tid)]
            count += failed
            joint.update({tid + "::" + sid: pair for sid, pair in entries.items()})
        add_metrics(base, "pooled", joint, count)
        subset_rows = {r["test_subset"]: r for r in metrics
                       if r["model"] == mid and r["test_subset"] in specs}
        macro = macro_metrics(subset_rows)
        macro.pop("n_undefined", None)
        macro.pop("n_subsets", None)
        macro["offset_corrected_RMSE"] = None
        by_subset = {tid: {sid: {"virial": pair} for sid, pair in derived[(mid, tid)][1].items()}
                     for tid in sorted(specs)}
        intervals = _macro_intervals(by_subset, "virial", n_resamples, seed)
        metrics.append(dict(base, test_subset="macro", property="virial", **macro,
                            in_distribution=None, R2_ci_low=intervals["R2"][0],
                            R2_ci_high=intervals["R2"][1], RMSE_ci_low=intervals["RMSE"][0],
                            RMSE_ci_high=intervals["RMSE"][1], failed_predictions=count))
    return sorted(metrics, key=_safe_key), values, unavailable


def evaluate(config, cache_files, *, validation_context=None):
    """Evaluate caches; return tables and explicit failure/unavailable records."""
    cache_files = [Path(p).resolve() for p in cache_files]
    skipped_models = []
    if not config.get("analysis", {}).get("synthetic", False) or validation_context is not None:
        if not isinstance(validation_context, dict):
            raise ValueError("Real evaluation requires validated prediction provenance context")
        from .prediction import verify_prediction_run
        required = ("config_path", "validation_run", "selfcheck_run", "prediction_run")
        if any(not validation_context.get(x) for x in required):
            raise ValueError("Incomplete validation/selfcheck/prediction provenance context")
        verified = verify_prediction_run(config, *(validation_context[x] for x in required))
        if set(cache_files) != {Path(p).resolve() for p in verified} or len(cache_files) != len(verified):
            raise ValueError("Explicit caches differ from verified prediction run")
        prefix = "SYNTHETIC_" if config.get("analysis", {}).get("synthetic", False) else ""
        report_path = Path(validation_context["prediction_run"]) / (prefix + "prediction_report.json")
        skipped_models = json.loads(report_path.read_text(encoding="utf-8")).get("skipped_models", [])
    n_resamples = config["analysis"]["bootstrap"]["n_resamples"]
    random_seed = config["analysis"]["bootstrap"]["seed"]
    failures, values, struct_errors, rows, stress_diagnostics = [], [], [], [], []
    for item in skipped_models:
        failures.append({"model": item["model_id"], "test_subset": "", "structure_id": "",
                         "stage": "selfcheck", "reason": item["reason"], "source": str(report_path)})
    skipped_ids = {item["model_id"] for item in skipped_models}
    grouped = {}
    seen = set()
    for path in sorted(map(Path, cache_files), key=str):
        try:
            meta, model, tid, ids, counts, arrays = _load_cache(path, config)
            identity = (model["id"], tid)
            if identity in seen:
                raise ValueError("duplicate cache for same model and test set")
            seen.add(identity)
            failed = meta.get("failed", [])
            if not isinstance(failed, list):
                raise ValueError("cache failed field must be a list")
            for failure in failed:
                failures.append({"model": model["id"], "test_subset": tid,
                                 "structure_id": failure.get("id", ""), "stage": "predict",
                                 "reason": failure.get("reason", "unspecified failure"), "source": str(path)})
            base = {"model": model["id"], "model_type": model["type"], "method": model.get("method"),
                    "N": model.get("N"), "seed": model.get("seed")}
            records = {}
            pos = 0
            for idx, (sid, n) in enumerate(zip(ids, counts)):
                n = int(n)
                items = {"energy": (np.atleast_1d(arrays["reference_energy"][idx] / n),
                                    np.atleast_1d(arrays["predicted_energy"][idx] / n)),
                         "forces": (arrays["reference_forces"][pos:pos+n].reshape(-1),
                                    arrays["predicted_forces"][pos:pos+n].reshape(-1)),
                         "stress": (arrays["reference_stress"][idx].reshape(-1),
                                    arrays["predicted_stress"][idx].reshape(-1))}
                pos += n
                if any(not np.isfinite(v).all() for pair in items.values() for v in pair):
                    failures.append({"model": model["id"], "test_subset": tid, "structure_id": sid,
                                     "stage": "evaluate", "reason": "non-finite reference or prediction",
                                     "source": str(path)})
                    continue
                records[sid] = items
                for prop, (ref, pred) in items.items():
                    err = np.asarray(pred) - np.asarray(ref)
                    units = {"energy": "eV/atom", "forces": "eV/angstrom", "stress": "eV/angstrom^3"}[prop]
                    for k, (a, b) in enumerate(zip(ref, pred)):
                        values.append(dict(base, test_subset=tid, structure_id=sid, property=prop,
                                           component=k, reference=float(a), prediction=float(b), units=units))
                    struct_errors.append(dict(base, test_subset=tid, structure_id=sid, property=prop,
                                              absolute_error_mean=float(np.mean(np.abs(err))),
                                              absolute_error_max=float(np.max(np.abs(err))),
                                              rmse=float(np.sqrt(np.mean(err * err))), n_values=len(err)))
            if not records:
                failures.append({"model": model["id"], "test_subset": tid, "structure_id": "",
                                 "stage": "evaluate", "reason": "no usable structures", "source": str(path)})
                continue
            n_failed = len(ids) - len(records) + len(failed)
            grouped[identity] = (base, records, n_failed)
            _flatten(rows, records, base, tid, n_failed, config, n_resamples, random_seed)
            ref_s = np.concatenate([x["stress"][0] for x in records.values()])
            pred_s = np.concatenate([x["stress"][1] for x in records.values()])
            original, flipped = compute_metrics(ref_s, pred_s), compute_metrics(ref_s, -pred_s)
            flag = (original["R2"] is not None and original["R2"] < 0 and flipped["R2"] is not None
                    and flipped["R2"] > 0 and flipped["R2"] - original["R2"] >= .5
                    and flipped["RMSE"] <= original["RMSE"] * .5)
            stress_diagnostics.append({"model": model["id"], "test_subset": tid,
                 "n_structs": len(records), "R2": original["R2"], "RMSE": original["RMSE"],
                 "test_std": original["test_std"], "flipped_R2": flipped["R2"], "flipped_RMSE": flipped["RMSE"],
                 "flagged": flag, "rule": "diagnostic only: R2<0, flipped R2>0, delta R2>=0.5, flipped RMSE<=0.5 original"})
        except Exception as exc:
            failures.append({"model": "", "test_subset": "", "structure_id": "", "stage": "cache",
                             "reason": type(exc).__name__ + ": " + str(exc), "source": str(path)})

    # Summaries are offered only when every configured subset has a valid cache.
    test_ids = {x["id"] for x in config["test_sets"]}
    paired_inputs = dict(grouped)
    for model in config["models"]:
        if model["id"] in skipped_ids:
            continue
        available = {tid for mid, tid in grouped if mid == model["id"]}
        if available != test_ids:
            missing = sorted(test_ids - available)
            if missing:
                failures.append({"model": model["id"], "test_subset": ",".join(missing), "structure_id": "",
                                 "stage": "aggregate", "reason": "missing test-set predictions; pooled/macro omitted",
                                 "source": ""})
            continue
        joint, base, count = {}, None, 0
        for tid in sorted(test_ids):
            base, records, failed = grouped[(model["id"], tid)]
            count += failed
            joint.update({tid + "::" + sid: values_ for sid, values_ in records.items()})
        if joint:
            _flatten(rows, joint, base, "pooled", count, config, n_resamples, random_seed)
            paired_inputs[(model["id"], "pooled")] = (base, joint, count)
        for prop in ("energy", "forces", "stress"):
            subset = {x["test_subset"]: x for x in rows if x["model"] == model["id"]
                      and x["property"] == prop and x["test_subset"] in test_ids}
            if len(subset) != len(test_ids):
                continue
            m = macro_metrics(subset)
            # n_undefined is metadata, not a tidy metric column.
            m.pop("n_undefined", None)
            m.pop("n_subsets", None)
            m["offset_corrected_RMSE"] = m["offset_corrected_RMSE"] if prop == "energy" else None
            intervals = _macro_intervals({tid: grouped[(model["id"], tid)][1] for tid in sorted(test_ids)},
                                         prop, n_resamples, random_seed)
            rows.append(dict(base, test_subset="macro", property=prop, **m, in_distribution=None,
                             R2_ci_low=intervals["R2"][0], R2_ci_high=intervals["R2"][1],
                             RMSE_ci_low=intervals["RMSE"][0], RMSE_ci_high=intervals["RMSE"][1],
                             failed_predictions=count))

    paired = []
    cohorts = defaultdict(list)
    for (mid, tid), (base, records, count) in paired_inputs.items():
        cohorts[(base["model_type"], base["N"], tid)].append((base, records))
    for (_, _, tid), runs in sorted(cohorts.items(), key=lambda x: str(x[0])):
        for (a, ar), (b, br) in combinations(sorted(runs, key=lambda x: x[0]["model"]), 2):
            if a["method"] == b["method"]:
                continue
            for prop in ("energy", "forces", "stress"):
                base = {"model_a": a["model"], "model_b": b["model"], "model_type": a["model_type"],
                        "method_a": a["method"], "method_b": b["method"], "N": a["N"],
                        "seed_a": a["seed"], "seed_b": b["seed"], "test_subset": tid, "property": prop}
                try:
                    if set(ar) != set(br):
                        raise ValueError("structure sets differ; no paired comparison")
                    if any(not np.array_equal(ar[k][prop][0], br[k][prop][0]) for k in ar):
                        raise ValueError("reference values differ for paired structures")
                    refs = {k: ar[k][prop][0] for k in ar}
                    pa = {k: ar[k][prop][1] for k in ar}
                    pb = {k: br[k][prop][1] for k in br}
                    result = paired_bootstrap(refs, pa, pb, n_resamples=n_resamples, seed=random_seed)
                    ra = np.concatenate([refs[k] for k in sorted(refs)])
                    ma = compute_metrics(ra, np.concatenate([pa[k] for k in sorted(pa)]))
                    mb = compute_metrics(ra, np.concatenate([pb[k] for k in sorted(pb)]))
                    for metric, item in result["metrics"].items():
                        paired.append(dict(base, metric=metric, difference_a_minus_b=item["difference_a_minus_b"],
                                           ci_low=item["low"], ci_high=item["high"], contains_zero=item["contains_zero"],
                                           n_structs=result["n_structs"], n_undefined=item["n_undefined"],
                                           R2_a=ma["R2"], RMSE_a=ma["RMSE"], R2_b=mb["R2"], RMSE_b=mb["RMSE"],
                                           test_std=ma["test_std"],
                                           reason=item.get("reason", "")))
                except ValueError as exc:
                    for metric in ("R2", "RMSE"):
                        paired.append(dict(base, metric=metric, reason=str(exc), n_structs=0))
    seeds = summarize_seed_rows(rows)
    # Virial is a derived, optional plotting data source. Its availability must
    # never change established energy/force/stress results or failure records.
    try:
        virial_metrics, virial_values, virial_unavailable = _derive_virial_sidecars(
            config, grouped, skipped_ids)
        if validation_context is not None:
            # Check the original validation fingerprints again after loading the
            # source cells: a changed geometry must never create a valid virial.
            from .prediction import _verify_validation
            _verify_validation(config, validation_context["config_path"], validation_context["validation_run"])
    except Exception as exc:
        virial_metrics, virial_values = [], []
        virial_unavailable = [{"model": item["id"], "test_subset": subset["id"],
                               "reason": "virial derivation unavailable: %s: %s" % (type(exc).__name__, exc)}
                              for item in config["models"] for subset in config["test_sets"]]
    return {"metrics": sorted(rows, key=_safe_key), "paired_differences": paired,
            "seed_summary": seeds, "prediction_values": values,
            "structure_errors": struct_errors, "failed_predictions": failures,
            "stress_sign_diagnostics": stress_diagnostics,
            "virial_metrics": virial_metrics, "virial_prediction_values": virial_values,
            "virial_unavailable": virial_unavailable}


def _write_csv(path, fieldnames, rows, synthetic=False):
    prefix = "SYNTHETIC_" if synthetic else ""
    with Path(path).open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[prefix + x for x in fieldnames], extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({prefix + k: v for k, v in row.items()})


def write_evaluation(config, cache_files, out_dir, *, validation_context=None):
    """Create new tables under one result directory; fail instead of overwriting."""
    result = evaluate(config, cache_files, validation_context=validation_context)
    table_root = Path(out_dir) / "04_data_tables"
    table_root.mkdir(parents=True, exist_ok=True)
    synthetic = bool(config.get("analysis", {}).get("synthetic", False))
    prefix = "SYNTHETIC_" if synthetic else ""
    specs = [("metrics", FIELDS), ("paired_differences", PAIRED_FIELDS), ("seed_summary", SEED_FIELDS),
             ("prediction_values", VALUE_FIELDS), ("structure_errors", ERROR_FIELDS),
             ("failed_predictions", FAIL_FIELDS), ("stress_sign_diagnostics", STRESS_DIAG_FIELDS),
             ("virial_metrics", FIELDS), ("virial_prediction_values", VALUE_FIELDS),
             ("virial_unavailable", VIRIAL_UNAVAILABLE_FIELDS)]
    for name, columns in specs:
        _write_csv(table_root / (prefix + name + ".csv"), columns, result[name], synthetic)
    # Pivot columns encode [subset, property, statistic] as JSON, avoiding
    # ambiguous separators inside user-provided IDs. All metrics remain tidy too.
    identity = ("model", "model_type", "method", "N", "seed")
    pivot = {}
    measure_columns = set()
    for row in result["metrics"]:
        key = tuple(row.get(k) for k in identity)
        target = pivot.setdefault(key, dict(zip(identity, key)))
        for statistic in ("RMSE", "R2", "test_std", "MAE"):
            column = json.dumps([row["test_subset"], row["property"], statistic], ensure_ascii=False, separators=(",", ":"))
            if column in target:
                raise ValueError("Duplicate row in wide-table pivot: " + column)
            target[column] = row.get(statistic)
            measure_columns.add(column)
    _write_csv(table_root / (prefix + "wide_summary.csv"), list(identity) + sorted(measure_columns),
               list(pivot.values()), synthetic)
    return result
