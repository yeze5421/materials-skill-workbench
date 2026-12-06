"""Metrics and reproducible structure-level resampling for MLIP comparisons.

All errors use prediction minus reference. Inputs must be finite. A statistic
that is mathematically undefined, such as R² for a constant reference, is
represented as None; bootstrap results record the number of undefined draws.
No backend, property, dataset, or model names are assumed here.
"""
from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral

import numpy as np


def _paired_arrays(reference, prediction):
    a = np.asarray(reference, dtype=float)
    b = np.asarray(prediction, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"reference and prediction shapes differ: {a.shape} != {b.shape}")
    if a.size == 0:
        raise ValueError("reference and prediction must contain at least one value")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("non-finite reference or prediction values are not allowed")
    return a.reshape(-1), b.reshape(-1)


def compute_metrics(reference, prediction):
    """Compute metrics over values already expressed in the desired units.

    For energy, pass one per-atom energy per structure; force/stress inputs can
    contain components. Offset correction is an auxiliary in-sample statistic,
    not a fitted or modified model. The standard deviation uses population N.
    R² is undefined for constant references or fewer than two values.
    """
    a, b = _paired_arrays(reference, prediction)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            error = b - a
            mse = float(np.mean(error * error))
            rmse = float(np.sqrt(mse))
            std = float(np.std(a, ddof=0))
            ss_tot = float(np.sum((a - np.mean(a)) ** 2))
            r2 = None if a.size < 2 or ss_tot == 0.0 else float(1 - np.sum(error * error) / ss_tot)
            result = {
                "n_values": int(a.size), "R2": r2, "RMSE": rmse,
                "MAE": float(np.mean(np.abs(error))),
                "max_err": float(np.max(np.abs(error))), "mean_err": float(np.mean(error)),
                "test_std": std, "rmse_over_std": None if std == 0 else rmse / std,
                "offset_corrected_RMSE": float(np.sqrt(np.mean((error - np.mean(error)) ** 2))),
            }
    except FloatingPointError as exc:
        raise ValueError("numeric overflow or invalid operation while computing metrics") from exc
    if any(value is not None and not np.isfinite(value) for value in result.values()):
        raise ValueError("non-finite computed metric")
    return result


def _groups(reference, prediction):
    """Validate mappings keyed by stable structure ID and preserve pairing."""
    if not isinstance(reference, Mapping) or not isinstance(prediction, Mapping):
        raise TypeError("structure groups must be mappings from structure IDs to values")
    if not reference:
        raise ValueError("structure groups cannot be empty")
    if not all(isinstance(k, str) and k for k in reference) or not all(
            isinstance(k, str) and k for k in prediction):
        raise ValueError("structure IDs must be non-empty strings")
    if set(reference) != set(prediction):
        raise ValueError("reference and prediction structure IDs differ")
    keys = sorted(reference)
    pairs = [_paired_arrays(reference[key], prediction[key]) for key in keys]
    return keys, pairs


def _combine(pairs):
    return np.concatenate([p[0] for p in pairs]), np.concatenate([p[1] for p in pairs])


def pooled_metrics(reference, prediction):
    """Pool all per-structure values (large structures have more weight)."""
    keys, pairs = _groups(reference, prediction)
    result = compute_metrics(*_combine(pairs))
    result["n_structs"] = len(keys)
    return result


def macro_metrics(subset_metrics):
    """Average per-subset statistics with equal subset weight.

    Input maps subset IDs to metric dicts. Undefined values propagate to the
    macro result rather than being silently dropped; n_undefined records them.
    Counts are sums, not averages. Confidence bounds are not averaged here.
    """
    if not isinstance(subset_metrics, Mapping) or not subset_metrics:
        raise ValueError("at least one subset metric record is required")
    names = ("R2", "RMSE", "MAE", "max_err", "mean_err", "test_std",
             "rmse_over_std", "offset_corrected_RMSE")
    result = {"n_subsets": len(subset_metrics),
              "n_structs": sum(m["n_structs"] for m in subset_metrics.values()),
              "n_values": sum(m["n_values"] for m in subset_metrics.values()),
              "n_undefined": {}}
    for name in names:
        values = [m[name] for m in subset_metrics.values()]
        undefined = sum(value is None for value in values)
        result["n_undefined"][name] = undefined
        if undefined:
            result[name] = None
        else:
            arr = np.asarray(values, dtype=float)
            if not np.isfinite(arr).all():
                raise ValueError(f"non-finite subset metric {name}")
            result[name] = float(np.mean(arr))
    return result


def _validate_resampling(n_resamples, confidence, seed):
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, Integral) or n_resamples < 1:
        raise ValueError("n_resamples must be a positive integer")
    if not np.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("confidence must be strictly between 0 and 1")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a non-negative integer")


def _interval(values, confidence, total):
    valid = [v for v in values if v is not None]
    # Never present a conditional-on-valid-draws interval as an ordinary CI.
    # Undefined bootstrap draws make the interval unavailable.
    if len(valid) != total:
        return {"low": None, "high": None, "n_valid": len(valid),
                "n_undefined": total - len(valid)}
    tail = (1 - confidence) / 2
    low, high = np.quantile(valid, [tail, 1 - tail])
    return {"low": float(low), "high": float(high),
            "n_valid": len(valid), "n_undefined": 0}


def structure_bootstrap(reference, prediction, n_resamples=1000, seed=12345,
                        confidence=0.95):
    """Percentile CIs by resampling whole structures with replacement.

    The same drawn structure includes all of its atoms and components. This is
    not a substitute for independent training seeds or for hold-out data.
    """
    _validate_resampling(n_resamples, confidence, seed)
    keys, pairs = _groups(reference, prediction)
    point = compute_metrics(*_combine(pairs))
    point["n_structs"] = len(keys)
    if len(keys) < 2:
        unavailable = {"low": None, "high": None, "n_valid": 0,
                       "n_undefined": 0, "reason": "fewer than two structures"}
        return {"estimate": point, "intervals": {k: dict(unavailable) for k in
                ("R2", "RMSE", "MAE", "offset_corrected_RMSE")},
                "n_resamples": int(n_resamples), "n_draws_evaluated": 0,
                "seed": int(seed), "confidence": float(confidence), "unit": "structure"}
    rng = np.random.default_rng(seed)
    samples = {key: [] for key in ("R2", "RMSE", "MAE", "offset_corrected_RMSE")}
    for _ in range(n_resamples):
        indices = rng.integers(0, len(pairs), size=len(pairs))
        row = compute_metrics(*_combine([pairs[i] for i in indices]))
        for name in samples:
            samples[name].append(row[name])
    return {"estimate": point, "intervals": {k: _interval(v, confidence, n_resamples)
                                               for k, v in samples.items()},
            "n_resamples": int(n_resamples), "n_draws_evaluated": int(n_resamples), "seed": int(seed),
            "confidence": float(confidence), "unit": "structure"}


def paired_bootstrap(reference, prediction_a, prediction_b, n_resamples=1000,
                     seed=12345, confidence=0.95):
    """Paired percentile CIs for A minus B metrics on identical structures.

    Structure IDs, values and shapes are checked exactly. For RMSE a negative
    difference favors A; for R² a positive difference favors A. A CI containing
    zero does not justify a claim that one model is better.
    """
    _validate_resampling(n_resamples, confidence, seed)
    keys_a, pairs_a = _groups(reference, prediction_a)
    keys_b, pairs_b = _groups(reference, prediction_b)
    if keys_a != keys_b:
        raise ValueError("paired predictions must have identical structure IDs")
    if len(keys_a) < 2:
        a = compute_metrics(*_combine(pairs_a))
        b = compute_metrics(*_combine(pairs_b))
        result = {}
        for key in ("R2", "RMSE"):
            estimate = None if a[key] is None or b[key] is None else a[key] - b[key]
            result[key] = {"difference_a_minus_b": estimate, "low": None, "high": None,
                           "n_valid": 0, "n_undefined": 0, "contains_zero": None,
                           "reason": "fewer than two structures"}
        return {"metrics": result, "n_structs": len(keys_a), "n_resamples": int(n_resamples),
                "n_draws_evaluated": 0, "seed": int(seed), "confidence": float(confidence),
                "unit": "structure"}
    rng = np.random.default_rng(seed)
    diffs = {"R2": [], "RMSE": []}
    for _ in range(n_resamples):
        indices = rng.integers(0, len(keys_a), size=len(keys_a))
        ma = compute_metrics(*_combine([pairs_a[i] for i in indices]))
        mb = compute_metrics(*_combine([pairs_b[i] for i in indices]))
        for key in diffs:
            diffs[key].append(None if ma[key] is None or mb[key] is None else ma[key] - mb[key])
    a = compute_metrics(*_combine(pairs_a))
    b = compute_metrics(*_combine(pairs_b))
    result = {}
    for key, values in diffs.items():
        ci = _interval(values, confidence, n_resamples)
        estimate = None if a[key] is None or b[key] is None else a[key] - b[key]
        contains_zero = None if ci["low"] is None else ci["low"] <= 0 <= ci["high"]
        result[key] = {"difference_a_minus_b": estimate, **ci, "contains_zero": contains_zero}
    return {"metrics": result, "n_structs": len(keys_a), "n_resamples": int(n_resamples),
            "n_draws_evaluated": int(n_resamples),
            "seed": int(seed), "confidence": float(confidence), "unit": "structure"}


def summarize_seeds(seed_values):
    """Summarize known, distinct seed IDs; never invent a seed for unknowns."""
    if not isinstance(seed_values, Mapping) or not seed_values:
        raise ValueError("seed_values must be a nonempty mapping of known seed IDs to values")
    if any(seed is None or isinstance(seed, bool) or not isinstance(seed, Integral)
           for seed in seed_values):
        raise ValueError("seed IDs must be known integers; unknown seeds cannot be counted")
    values = np.asarray(list(seed_values.values()), dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("non-finite seed metric")
    n = len(values)
    return {"n_seeds": n, "mean": float(np.mean(values)), "min": float(np.min(values)),
            "max": float(np.max(values)), "std": float(np.std(values, ddof=1)) if n >= 3 else None,
            "insufficient_seeds": n < 3}
