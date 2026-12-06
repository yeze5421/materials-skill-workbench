"""Scientific figures from immutable evaluation tables; matplotlib Agg only."""
from __future__ import annotations

from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re
from uuid import uuid4

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
import numpy as np

from .evaluation import _write_csv
from .provenance import figure_roots, common_analysis_root, check_output_separation, input_paths, sha256

_PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00",
            "#56B4E9", "#F0E442", "#000000", "#6A3D9A", "#A65628"]
_UNITS = {"energy": "eV/atom", "forces": "eV/Å", "stress": "eV/Å³", "virial": "eV"}


def _rows(path, synthetic):
    prefix = "SYNTHETIC_" if synthetic else ""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if synthetic and any(not k.startswith(prefix) for k in reader.fieldnames or []):
            raise ValueError("Synthetic table must label every header SYNTHETIC")
        return [{k[len(prefix):] if prefix else k: v for k, v in row.items()} for row in reader]


def _number(value):
    try:
        result = float(value)
        return result if np.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def _filename(*parts):
    text = "_".join(str(x) for x in parts)
    safe = re.sub(r"[^A-Za-z0-9_-]+", "-", text).strip("-")[:100] or "plot"
    return safe + "_" + hashlib.sha256(text.encode()).hexdigest()[:8]


def _title(text, synthetic):
    return ("SYNTHETIC — " if synthetic else "") + text


def _save(fig, path, synthetic, language="en", extra_formats=(), overlap_pairs=(), partial=False):
    if synthetic and "SYNTHETIC" not in path.name:
        raise ValueError("Synthetic plot filename lacks marker")
    if synthetic:
        title = fig._suptitle.get_text() if fig._suptitle else ""
        if not title.startswith("SYNTHETIC"):
            raise ValueError("Synthetic figure title lacks marker")
    if language == "zh":
        headings = {"Learning curve": "学习曲线", "Parity grid": "散点对比矩阵"}
        title = fig._suptitle.get_text()
        marker = "SYNTHETIC — " if title.startswith("SYNTHETIC — ") else ""
        first, *rest = title[len(marker):].split(" | ")
        fig._suptitle.set_text(marker + " | ".join([headings.get(first, first), *rest]))
        for ax in fig.axes:
            if ax.get_xlabel() == "Training + validation structures N":
                ax.set_xlabel("训练及验证结构数 N")
    if partial:
        fig._suptitle.set_text(fig._suptitle.get_text() + " | PARTIAL: SOME MODELS FAILED")
    if overlap_pairs:
        pairs = ", ".join(str(pair.get("method")) + " → " + str(pair.get("test_set")) for pair in overlap_pairs)
        fig.text(0.5, -0.025, "EXPLORATORY ONLY: TRAIN/TEST OVERLAP (" + pairs + "); NOT AN INDEPENDENT TEST",
                 ha="center", va="top", fontsize=11, color="#a00000", fontweight="bold")
        fig._suptitle.set_text(fig._suptitle.get_text() + " | EXPLORATORY: TRAIN/TEST OVERLAP")
    try:
        with path.open("xb") as handle:
            fig.savefig(handle, format="png", dpi=320, bbox_inches="tight", metadata={"Title": fig._suptitle.get_text()})
        for fmt in extra_formats:
            with path.with_suffix("." + fmt).open("xb") as handle:
                fig.savefig(handle, format=fmt, dpi=320, bbox_inches="tight", metadata={"Title": fig._suptitle.get_text()})
    finally:
        plt.close(fig)


def _palette(config):
    methods = sorted(config["methods"], key=lambda x: x["id"])
    result = {}
    for i, method in enumerate(methods):
        color = method.get("color", "auto")
        if color == "auto":
            color = _PALETTE[i % len(_PALETTE)] if i < len(_PALETTE) else plt.get_cmap("turbo")(i / max(1, len(methods)-1))
        result[method["id"]] = color
    return result


def _groups(rows, keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(k, "") for k in keys)].append(row)
    return grouped


def _mean(rows, key):
    vals = [v for row in rows if (v := _number(row.get(key))) is not None]
    return float(np.mean(vals)) if vals else None


def _style_axes(ax, xlab="", ylab=""):
    ax.set_xlabel(xlab, fontsize=14)
    ax.set_ylabel(ylab, fontsize=14)
    ax.tick_params(labelsize=12)
    ax.grid(alpha=.2)


def _numeric_key(item):
    val = _number(item)
    return (val is None, val if val is not None else str(item))


def _summary_metrics(rows):
    data = []
    keys = ("model_type", "method", "N", "test_subset", "property")
    for key, group in _groups(rows, keys).items():
        seeds = [x.get("seed", "") for x in group]
        reason = ""
        if len(group) > 1 and (any(not x for x in seeds) or len(set(seeds)) != len(seeds)):
            reason = "unknown or duplicate seeds; aggregate omitted"
        rmses = [v for x in group if (v := _number(x.get("RMSE"))) is not None]
        r2 = [v for x in group if (v := _number(x.get("R2"))) is not None]
        undefined_r2 = len(group) - len(r2)
        if undefined_r2:
            r2 = []
        if reason:
            rmses, r2 = [], []
        record = dict(zip(keys, key))
        record.update(RMSE=np.mean(rmses) if rmses else None,
                      RMSE_min=min(rmses) if rmses else None,
                      RMSE_max=max(rmses) if rmses else None,
                      R2=np.mean(r2) if r2 else None,
                      R2_min=min(r2) if r2 else None,
                      R2_max=max(r2) if r2 else None,
                      test_std=_mean(group, "test_std"),
                      RMSE_ci_low=_number(group[0].get("RMSE_ci_low")) if len(group) == 1 else (min(rmses) if rmses else None),
                      RMSE_ci_high=_number(group[0].get("RMSE_ci_high")) if len(group) == 1 else (max(rmses) if rmses else None),
                      n_models=len(group), n_undefined_R2=undefined_r2,
                      aggregation_reason=reason, in_distribution=group[0].get("in_distribution", ""))
        data.append(record)
    return data


def _read_tables(config, root):
    synthetic = bool(config.get("analysis", {}).get("synthetic", False))
    prefix = "SYNTHETIC_" if synthetic else ""
    folder = Path(root) / "04_data_tables"
    def get(name):
        return _rows(folder / (prefix + name + ".csv"), synthetic)
    return synthetic, prefix, folder, get("metrics"), get("prediction_values"), get("structure_errors")


def _unified_test(config):
    tests = config.get("test_sets", [])
    if len(tests) != 1:
        raise ValueError("Plotting requires exactly one validated unified test_set; do not use pooled results or silently merge historical tests")
    return str(tests[0]["id"])


def _figure_folder(config, out_dir, methods, category, run_id):
    roots = figure_roots(config, methods)
    parent = common_analysis_root(roots.values())
    base = parent / "analysis" / category
    protected = list(input_paths(config, Path(out_dir) / "config_snapshot.yaml"))
    check_output_separation(base, protected)
    if not config.get("analysis", {}).get("synthetic", False) and any(p.upper() == "SYNTHETIC" for p in base.parts):
        raise ValueError("Real figures cannot be written inside a SYNTHETIC directory")
    return base / run_id


def _figure_run(synthetic):
    return ("SYNTHETIC_" if synthetic else "") + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid4().hex[:8]


def plot_results(config, out_dir, *, partial=False):
    """Write only controlled curves and paginated grids; never modify inputs."""
    test_id = _unified_test(config)
    synthetic, prefix, tables, rows, values, errors = _read_tables(config, out_dir)
    sidecars = (tables / (prefix + "virial_metrics.csv"), tables / (prefix + "virial_prediction_values.csv"))
    warnings, written = [], []
    if all(path.is_file() for path in sidecars):
        virial_rows, virial_values = (_rows(path, synthetic) for path in sidecars)
        if any(row.get("property") != "virial" for row in virial_rows + virial_values):
            raise ValueError("Virial sidecar contains non-virial properties")
        rows += virial_rows
        values += virial_values
        if not virial_rows or not virial_values:
            warnings.append({"figure": "virial", "group": "all", "reason": "virial sidecar is empty"})
    else:
        warnings.append({"figure": "virial", "group": "all", "reason": "verified virial sidecars are missing; no virial plots can be produced"})
    rows = [row for row in rows if row.get("test_subset") == test_id]
    values = [row for row in values if row.get("test_subset") == test_id]
    if not rows:
        raise ValueError("No metric records for the unified test set")
    models = {str(model["id"]): model for model in config["models"]}
    active = {r["model"] for r in rows + values if r.get("model") in models
              and models[r["model"]].get("method") and _number(models[r["model"]].get("N")) is not None}
    for mid in {r["model"] for r in rows + values if r.get("model") in models} - active:
        warnings.append({"figure": "all", "group": mid,
                         "reason": "no training size or explicit training source; retained in tables, omitted from training comparisons"})
    # Preflight every possible location before creating any image directories.
    roots = figure_roots(config, {str(models[mid].get("method") or "") for mid in active})
    run_id = _figure_run(synthetic)
    for mid in roots:
        _figure_folder(config, out_dir, [mid], "curves", run_id)
    for typ in {models[mid]["type"] for mid in active}:
        involved = {str(models[mid].get("method") or "") for mid in active if models[mid]["type"] == typ}
        _figure_folder(config, out_dir, involved, "parity", run_id)
    overlap_pairs = config.get("analysis", {}).get("approved_overlap_pairs", [])
    colors = _palette(config)
    unavailable_path = tables / (prefix + "virial_unavailable.csv")
    if unavailable_path.is_file():
        for item in _rows(unavailable_path, synthetic):
            warnings.append({"figure": "virial", "group": str(item.get("model", "")) + "/" + str(item.get("test_subset", "")),
                             "reason": item.get("reason", "virial unavailable")})
    plot_config = config.get("analysis", {}).get("plot", {})
    language = plot_config.get("language", "en")
    extra_formats = plot_config.get("formats", ["pdf"])
    if not isinstance(extra_formats, list) or any(fmt not in ("svg", "pdf") for fmt in extra_formats):
        raise ValueError("analysis.plot.formats must be a list containing svg and/or pdf")
    if len(set(extra_formats)) != len(extra_formats):
        raise ValueError("analysis.plot.formats must not contain duplicates")
    if language not in {"en", "zh"}:
        raise ValueError("analysis.plot.language must be en or zh")
    if language == "zh":
        font_names = {font.name for font in fontManager.ttflist}
        chosen = next((font for font in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Source Han Sans SC", "Microsoft YaHei", "SimHei") if font in font_names), None)
        if chosen:
            plt.rcParams["font.sans-serif"] = [chosen]
            plt.rcParams["axes.unicode_minus"] = False
        else:
            warnings.append({"figure": "all", "group": "font", "reason": "Chinese font unavailable; English used"})
            language = "en"
    summary = _summary_metrics(rows)
    summary_fields = ["model_type", "method", "N", "test_subset", "property", "RMSE", "RMSE_min", "RMSE_max", "RMSE_ci_low", "RMSE_ci_high", "R2", "R2_min", "R2_max", "test_std", "n_models", "n_undefined_R2", "aggregation_reason", "in_distribution"]
    _write_csv(tables / (prefix + "plot_summary.csv"), summary_fields, summary, synthetic)
    warnings.extend({"figure": "seed_aggregate", "group": "/".join(str(x[k]) for k in ("model_type", "method", "N", "test_subset", "property")),
                     "reason": x["aggregation_reason"]} for x in summary if x["aggregation_reason"])
    warnings.extend({"figure": "seed_aggregate", "group": "/".join(str(x[k]) for k in ("model_type", "method", "N", "test_subset", "property")),
                     "reason": f"R² undefined for {x['n_undefined_R2']} model(s); aggregate omitted"} for x in summary if x["n_undefined_R2"])
    fields = ["model_type", "method", "N", "property", "cross_method_mean_RMSE", "n_subsets"]
    cross = []
    real_subsets = {x["id"] for x in config["test_sets"]}
    for key, group in _groups(summary, ("model_type", "method", "N", "property")).items():
        eligible = [r for r in group if r["test_subset"] in real_subsets and str(r.get("in_distribution", "")).lower() == "false" and _number(r.get("RMSE")) is not None]
        if eligible:
            cross.append(dict(zip(fields[:4], key), cross_method_mean_RMSE=_mean(eligible, "RMSE"), n_subsets=len(eligible)))
    _write_csv(tables / (prefix + "cross_method_average.csv"), fields, cross, synthetic)
    efficiency = []
    thresholds = config.get("analysis", {}).get("thresholds", {})
    threshold_rules = []
    for key, rule in thresholds.items():
        metric = str(key).upper()
        if metric in {"RMSE", "R2"} and isinstance(rule, dict):
            threshold_rules.extend((prop, metric, limit) for prop, limit in rule.items())
        elif isinstance(rule, dict):
            threshold_rules.extend((key, metric_name, rule[field]) for field, metric_name in (("RMSE_max", "RMSE"), ("R2_min", "R2")) if field in rule)
        else:
            warnings.append({"figure": "data_efficiency", "group": str(key), "reason": "unsupported explicit threshold format"})
    for prop, metric, value in threshold_rules:
        limit = _number(value)
        if limit is None:
            warnings.append({"figure": "data_efficiency", "group": str(prop), "reason": "threshold is not finite"})
            continue
        for (typ, method, subset), group in _groups([r for r in summary if r["property"] == prop], ("model_type", "method", "test_subset")).items():
            valid = [r for r in group if _number(r["N"]) is not None and _number(r[metric]) is not None and (float(r[metric]) <= limit if metric == "RMSE" else float(r[metric]) >= limit)]
            chosen = min(valid, key=lambda r: int(r["N"])) if valid else None
            efficiency.append({"model_type": typ, "method": method, "property": prop, "test_subset": subset, "metric": metric, "threshold": limit,
                               "minimum_N": int(chosen["N"]) if chosen else None, "RMSE_at_min_N": chosen["RMSE"] if chosen else None,
                               "test_std_at_min_N": chosen["test_std"] if chosen else None, "basis": "point estimate only; not a confidence-bound claim"})
    _write_csv(tables / (prefix + "data_efficiency.csv"), ["model_type", "method", "property", "test_subset", "metric", "threshold", "minimum_N", "RMSE_at_min_N", "test_std_at_min_N", "basis"], efficiency, synthetic)
    fields = ["model", "model_type", "method", "N", "seed", "test_subset", "structure_id", "property", "absolute_error_mean", "absolute_error_max", "rmse", "n_values"]
    worst = sorted(errors, key=lambda r: _number(r["rmse"]) or 0, reverse=True)
    _write_csv(tables / (prefix + "worst_structures.csv"), fields, worst, synthetic)

    properties = ("energy", "forces", "stress", "virial")
    all_sizes = sorted({n for model in models.values() if (n := _number(model.get("N"))) is not None and n > 0})
    metric_lookup = {(r.get("model"), r.get("property")) for r in rows}
    value_lookup = {(r.get("model"), r.get("property")) for r in values}
    for mid in models:
        for prop in properties:
            if (mid, prop) not in metric_lookup:
                warnings.append({"figure": "learning", "group": f"{mid}/{prop}/{test_id}", "reason": "no verified metric for this model and test set"})
            if (mid, prop) not in value_lookup:
                warnings.append({"figure": "parity", "group": f"{mid}/{prop}/{test_id}", "reason": "no verified prediction values for this model and property"})
    learning_rows = []
    for row in rows:
        if row.get("model") not in models or row.get("property") not in properties:
            continue
        model = models[row["model"]]
        n, rmse = _number(row.get("N")), _number(row.get("RMSE"))
        if n is None or n <= 0 or rmse is None or rmse < 0:
            warnings.append({"figure": "learning", "group": str(row.get("model")), "reason": "training size or RMSE is missing, nonfinite or negative; omitted"})
            continue
        learning_rows.append(dict(row, model_type=str(model["type"]), method=str(model.get("method") or "")))
    for key, group in _groups(learning_rows, ("model_type", "method", "N", "seed", "property")).items():
        if len(group) > 1:
            warnings.append({"figure": "learning", "group": "/".join(str(value) for value in key),
                             "reason": "multiple models share size and seed; retained individually without merging"})
    type_ids = sorted({str(model.get("type") or "") for model in models.values()})
    type_colors = {typ: (_PALETTE[i] if i < len(_PALETTE) else plt.get_cmap("turbo")(i / max(1, len(type_ids)-1))) for i, typ in enumerate(type_ids)}
    method_labels = {str(method["id"]): str(method.get("label") or method["id"]) for method in config["methods"]}
    styles = ("-", "--", ":", "-.")
    for view, fixed_key, compared_key, curve_colors in (
            ("training_sources", "model_type", "method", colors),
            ("model_types", "method", "model_type", type_colors)):
        for (fixed, prop, subset), group in sorted(_groups(learning_rows, (fixed_key, "property", "test_subset")).items()):
            categories = _groups(group, (compared_key,))
            size_sets = [{float(row["N"]) for row in items} for items in categories.values()]
            if len(categories) < 2 or not any(a & b for i, a in enumerate(size_sets) for b in size_sets[i+1:]):
                warnings.append({"figure": "learning", "group": f"{view}/{fixed}/{prop}/{subset}", "reason": "fewer than two valid comparison categories or no shared N; curve omitted"})
                continue
            seeds = sorted({str(r.get("seed") or "") for r in group})
            seed_styles = {seed: styles[i % len(styles)] for i, seed in enumerate(seeds)}
            legend_count = len({(r[compared_key], str(r.get("seed") or "")) for r in group})
            fig, ax = plt.subplots(figsize=(11.5, max(6.2, .31*legend_count+2.2)))
            plotted_values = []
            for (compared,), selected in sorted(categories.items()):
                color = curve_colors[compared]
                category = method_labels.get(compared, compared) if compared_key == "method" else compared
                if category != compared:
                    category += f" [{compared}]"
                states = {str(r.get("in_distribution") or "").lower() for r in selected}
                domain = "in-domain" if states == {"true"} else "out-of-domain" if states == {"false"} else "domain unknown"
                for seed in sorted({str(r.get("seed") or "") for r in selected}):
                    size_groups = defaultdict(list)
                    for row in selected:
                        if str(row.get("seed") or "") == seed:
                            size_groups[float(row["N"])].append(row)
                    duplicates = {n for n, items in size_groups.items() if len(items) > 1}
                    by_size = {n: items[0] for n, items in size_groups.items() if len(items) == 1}
                    positions = [float(by_size[n]["RMSE"]) if n in by_size else np.nan for n in all_sizes]
                    label = category + (f" | seed={seed}" if seed else " | seed unknown, unpaired") + f" ({domain})"
                    if any(np.isfinite(positions)):
                        ax.plot(all_sizes, positions, marker="o", markersize=6, linestyle=seed_styles[seed], color=color, label=label)
                        plotted_values.extend(y for y in positions if np.isfinite(y))
                    for n in sorted(duplicates):
                        warnings.append({"figure": "learning", "group": f"{fixed}/{compared}/{prop}/{n:g}", "reason": "multiple models share size and seed; shown individually without merging"})
                        for item in size_groups[n]:
                            y = float(item["RMSE"])
                            ax.scatter([n], [y], marker="x", color=color, label=label + " | model=" + item["model"])
                            plotted_values.append(y)
                    missing = [n for n in all_sizes if n not in size_groups]
                    if missing and by_size:
                        warnings.append({"figure": "learning", "group": f"{fixed}/{compared}/{prop}/seed={seed or 'unknown'}", "reason": "missing training sizes are not joined: " + ", ".join(f"{n:g}" for n in missing)})
                    if not seed and len(by_size) > 1:
                        warnings.append({"figure": "learning", "group": f"{fixed}/{compared}/{prop}", "reason": "unknown training seeds; line connects unpaired runs and does not establish independence"})
            ax.set_xscale("log")
            if 0 in plotted_values:
                positives = [y for y in plotted_values if y > 0]
                ax.set_yscale("symlog", linthresh=min(positives)*.1 if positives else 1e-12)
                scale_label = "symlog"
            else:
                ax.set_yscale("log")
                scale_label = "log"
            from matplotlib.ticker import NullFormatter
            ax.set_xticks(all_sizes, [f"{n:g}" for n in all_sizes])
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.legend(fontsize=11, loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0)
            _style_axes(ax, "Training + validation structures N", f"RMSE ({_UNITS[prop]}, {scale_label})")
            fixed_label = "model=" + fixed if fixed_key == "model_type" else "source=" + fixed
            fig.suptitle(_title(f"Learning curve | {fixed_label} | {prop} | test={subset}", synthetic), fontsize=15)
            fig.subplots_adjust(bottom=.23, right=.65, top=.86, left=.11)
            fig.text(.11, .035, "R² and reference standard deviation: see plot_summary.csv", fontsize=11)
            fig.text(.11, .10, "Compare training sources; model and test fixed" if view == "training_sources" else "Compare model types; training source and test fixed", fontsize=11)
            if prop == "virial":
                fig.text(.11, .16, "Derived configurational virial: W = -V × stress", fontsize=11)
            methods = {r["method"] for r in group}
            folder = _figure_folder(config, out_dir, methods, "curves", run_id) / view / _filename(fixed)
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / (prefix + _filename("learning", view, fixed, prop, subset) + ".png")
            _save(fig, path, synthetic, language, extra_formats, overlap_pairs, partial)
            written.append(str(path))

    from .parity_grid import render_parity_grids
    grids = render_parity_grids(config, out_dir, values, save=_save, synthetic=synthetic, prefix=prefix,
                               language=language, extra_formats=extra_formats, overlap_pairs=overlap_pairs,
                               partial=partial, run_id=run_id)
    written.extend(grids["figures"])
    warnings.extend(grids["warnings"])
    _write_csv(tables / (prefix + "plot_warnings.csv"), ["figure", "group", "reason"], warnings, synthetic)
    artifacts = [Path(path).with_suffix("." + fmt) for path in written for fmt in ["png", *extra_formats]]
    _write_csv(tables / (prefix + "figure_index.csv"), ["path", "sha256", "format"],
               [{"path": str(path.resolve()), "sha256": sha256(path) if path.is_file() else "", "format": path.suffix[1:]} for path in artifacts], synthetic)
    return {"figures": written, "warnings": warnings, "method_colors": colors}
