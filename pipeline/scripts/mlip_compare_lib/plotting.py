"""Scientific figures from immutable evaluation tables; matplotlib Agg only."""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from .evaluation import _write_csv

_PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00",
            "#56B4E9", "#F0E442", "#000000", "#6A3D9A", "#A65628"]
_UNITS = {"energy": "eV/atom", "forces": "eV/Å", "stress": "eV/Å³"}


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
        headings = {"RMSE and R²": "RMSE 与 R²", "RMSE comparison": "RMSE 对比",
                    "Cross-source average": "跨来源平均", "Learning curve": "学习曲线",
                    "Model comparison": "模型比较", "Data efficiency": "数据效率",
                    "Error distribution": "误差分布", "Parity": "预测与真值"}
        title = fig._suptitle.get_text()
        marker = "SYNTHETIC — " if title.startswith("SYNTHETIC — ") else ""
        core = title[len(marker):]
        first, *rest = core.split(" | ")
        # Translate only the fixed heading. All user-provided IDs stay verbatim.
        fig._suptitle.set_text(marker + " | ".join([headings.get(first, first), *rest]))
        axes_labels = {"Training + validation structures N": "训练及验证结构数 N", "Test subset": "测试子集",
                       "Training source": "训练来源", "Minimum N": "最小 N"}
        for ax in fig.axes:
            for label in (ax.xaxis.label, ax.yaxis.label):
                text = label.get_text()
                if text in axes_labels:
                    label.set_text(axes_labels[text])
                elif text.startswith("Per-structure RMSE"):
                    label.set_text(text.replace("Per-structure RMSE", "每个结构的 RMSE", 1))
                elif text.startswith("Cross-source mean RMSE"):
                    label.set_text(text.replace("Cross-source mean RMSE", "跨来源平均 RMSE", 1))
                elif text.startswith("Prediction "):
                    label.set_text(text.replace("Prediction ", "预测 ", 1))
            panel = ax.get_title()
            if panel.startswith(("N=", "SYNTHETIC — N=")):
                for old, new in ((" | energy", " | 能量"), (" | forces", " | 力"), (" | stress", " | 应力")):
                    if panel.endswith(old):
                        ax.set_title(panel[:-len(old)] + new)
                        break
    if partial:
        fig._suptitle.set_text(fig._suptitle.get_text() + " | PARTIAL: SOME MODELS FAILED")
    if overlap_pairs:
        pairs = ", ".join(str(pair.get("method")) + " → " + str(pair.get("test_set")) for pair in overlap_pairs)
        message = "EXPLORATORY ONLY: TRAIN/TEST OVERLAP (" + pairs + "); NOT AN INDEPENDENT TEST"
        # Every exported view carries this warning, including figures involving
        # pooled results where an affected subset may not be apparent.
        fig.text(0.5, -0.025, message, ha="center", va="top", fontsize=8,
                 color="#a00000", fontweight="bold")
        fig._suptitle.set_text(fig._suptitle.get_text() + " | EXPLORATORY: TRAIN/TEST OVERLAP")
    with path.open("xb") as handle:
        fig.savefig(handle, format="png", dpi=300, bbox_inches="tight", metadata={"Title": fig._suptitle.get_text()})
    for fmt in extra_formats:
        with path.with_suffix("." + fmt).open("xb") as handle:
            fig.savefig(handle, format=fmt, bbox_inches="tight", metadata={"Title": fig._suptitle.get_text()})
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
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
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
            # Treat neither unknown seeds nor multiple models with the same seed
            # as independent runs. Individual rows remain in metrics.csv.
            reason = "unknown or duplicate seeds; aggregate omitted"
        rmses = [v for x in group if (v := _number(x.get("RMSE"))) is not None]
        r2 = [v for x in group if (v := _number(x.get("R2"))) is not None]
        undefined_r2 = len(group) - len(r2)
        if undefined_r2:
            r2 = []  # Never present a subset of seeds as the complete mean.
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
                      n_models=len(group),
                      n_undefined_R2=undefined_r2,
                      aggregation_reason=reason,
                      in_distribution=group[0].get("in_distribution", ""))
        data.append(record)
    return data


def _read_tables(config, root):
    synthetic = bool(config.get("analysis", {}).get("synthetic", False))
    prefix = "SYNTHETIC_" if synthetic else ""
    folder = Path(root) / "04_data_tables"
    def get(name):
        return _rows(folder / (prefix + name + ".csv"), synthetic)
    return synthetic, prefix, folder, get("metrics"), get("prediction_values"), get("structure_errors")


def plot_results(config, out_dir, *, partial=False):
    """Write figures and derived plot tables; return figure paths and warnings."""
    synthetic, prefix, tables, rows, values, errors = _read_tables(config, out_dir)
    overlap_pairs = config.get("analysis", {}).get("approved_overlap_pairs", [])
    if not rows:
        raise ValueError("No metric records to plot")
    out = Path(out_dir)
    paths = {n: out / n for n in ("01_horizontal_comparison", "02_vertical_comparison",
                                   "03_rmse_test_prediction")}
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    colors = _palette(config)
    warnings, written = [], []
    plot_config = config.get("analysis", {}).get("plot", {})
    language = plot_config.get("language", "en")
    extra_formats = plot_config.get("formats", [])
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
    summary_fields = ["model_type", "method", "N", "test_subset", "property", "RMSE",
                      "RMSE_min", "RMSE_max", "RMSE_ci_low", "RMSE_ci_high", "R2", "R2_min", "R2_max", "test_std", "n_models", "n_undefined_R2", "aggregation_reason", "in_distribution"]
    _write_csv(tables / (prefix + "plot_summary.csv"), summary_fields, summary, synthetic)
    warnings.extend({"figure": "seed_aggregate", "group": "/".join(str(x[k]) for k in
                     ("model_type", "method", "N", "test_subset", "property")),
                     "reason": x["aggregation_reason"]} for x in summary if x["aggregation_reason"])
    warnings.extend({"figure": "seed_aggregate", "group": "/".join(str(x[k]) for k in
                     ("model_type", "method", "N", "test_subset", "property")),
                     "reason": f"R² undefined for {x['n_undefined_R2']} model(s); aggregate omitted"}
                    for x in summary if x["n_undefined_R2"])
    fields = ["model_type", "method", "N", "property", "cross_method_mean_RMSE", "n_subsets"]
    cross = []
    real_subsets = {x["id"] for x in config["test_sets"]}
    for key, group in _groups(summary, ("model_type", "method", "N", "property")).items():
        # Unknown distribution status is never silently treated as cross-domain.
        eligible = [r for r in group if r["test_subset"] in real_subsets
                    and str(r.get("in_distribution", "")).lower() == "false"
                    and _number(r.get("RMSE")) is not None]
        if eligible:
            cross.append(dict(zip(fields[:4], key), cross_method_mean_RMSE=_mean(eligible, "RMSE"),
                              n_subsets=len(eligible)))
    _write_csv(tables / (prefix + "cross_method_average.csv"), fields, cross, synthetic)

    # Share parity limits per property and log RMSE limits per property.
    parity_limits, rmse_limits, r2loss_limits = {}, {}, {}
    for prop in _UNITS:
        scalars = [v for row in values if row["property"] == prop
                   for key in ("reference", "prediction") if (v := _number(row.get(key))) is not None]
        if scalars:
            lo, hi = min(scalars), max(scalars)
            pad = (hi-lo)*.04 if hi > lo else .5
            parity_limits[prop] = (lo-pad, hi+pad)
        positive = [v for row in summary if row["property"] == prop
                    for key in ("RMSE", "RMSE_min", "RMSE_max", "RMSE_ci_low", "RMSE_ci_high")
                    if (v := _number(row.get(key))) is not None and v > 0]
        if positive:
            rmse_limits[prop] = (min(positive)*.8, max(positive)*1.25)
        positive_loss = [1-v for row in summary if row["property"] == prop
                         for key in ("R2", "R2_min", "R2_max")
                         if (v := _number(row.get(key))) is not None and 1-v > 0]
        if positive_loss:
            r2loss_limits[prop] = (min(positive_loss)*.8, max(positive_loss)*1.25)

    # 01: heatmaps and bars: every cell is a seed-average, backed by plot_summary.csv.
    subset_order = [x["id"] for x in config["test_sets"]]
    for (typ, size, prop), group in _groups(summary, ("model_type", "N", "property")).items():
        group = [r for r in group if r["test_subset"] in subset_order]
        if not group:
            continue
        methods = sorted({r["method"] for r in group})
        fig, ax = plt.subplots(figsize=(max(4, len(subset_order)*1.15), max(2.5, len(methods)*.65)))
        matrix = np.full((len(methods), len(subset_order)), np.nan)
        cell_labels = []
        for i, method in enumerate(methods):
            for j, subset in enumerate(subset_order):
                r = next((r for r in group if r["method"] == method and r["test_subset"] == subset), None)
                if r and _number(r["RMSE"]) is not None:
                    matrix[i, j] = float(r["RMSE"])
                    score = _number(r.get("R2"))
                    std = _number(r.get("test_std"))
                    text = f"{matrix[i,j]:.3g}\nR² " + (f"{score:.3g}" if score is not None else "NA") + "\nσ " + (f"{std:.3g}" if std is not None else "NA")
                    label = ax.text(j, i, text, ha="center", va="center", fontsize=7)
                    cell_labels.append((label, i, j))
                    if str(r["in_distribution"]).lower() == "true":
                        ax.add_patch(Rectangle((j-.5, i-.5), 1, 1, fill=False, edgecolor="white", linewidth=3))
                        ax.add_patch(Rectangle((j-.5, i-.5), 1, 1, fill=False, edgecolor="black", linewidth=1))
        if not np.isfinite(matrix).any():
            warnings.append({"figure": "heatmap", "group": f"{typ}/{size}/{prop}", "reason": "no valid aggregate metrics"})
            plt.close(fig)
            continue
        im = ax.imshow(matrix, aspect="auto", cmap="viridis")
        for label, i, j in cell_labels:
            red, green, blue, _ = im.cmap(im.norm(matrix[i, j]))
            luminance = .2126*red + .7152*green + .0722*blue
            label.set_color("white" if luminance < .5 else "black")
        ax.set_xticks(range(len(subset_order)), subset_order, rotation=35, ha="right")
        ax.set_yticks(range(len(methods)), methods)
        fig.colorbar(im, ax=ax, label="RMSE (" + _UNITS[prop] + ")")
        fig.suptitle(_title(f"RMSE and R² | {typ} | N={size} | {prop}", synthetic))
        path = paths["01_horizontal_comparison"] / (prefix + _filename("heatmap", typ, size, prop) + ".png")
        _save(fig, path, synthetic, language, extra_formats, overlap_pairs, partial); written.append(str(path))
        bar_rows = [r for r in summary if r["model_type"] == typ and r["N"] == size and r["property"] == prop]
        xlabels = subset_order + ["pooled", "macro"]
        fig, ax = plt.subplots(figsize=(max(5, len(xlabels)), 3))
        width = .8 / max(1, len(methods))
        bars_present = False
        for i, method in enumerate(methods):
            ys, lower, upper = [], [], []
            for x in xlabels:
                r = next((v for v in bar_rows if v["method"] == method and v["test_subset"] == x), None)
                y = _number(r["RMSE"]) if r else None
                if y is not None and y <= 0:
                    warnings.append({"figure": "bars", "group": f"{typ}/{size}/{prop}/{method}/{x}", "reason": "nonpositive RMSE cannot appear on log scale"})
                    y = None
                ys.append(np.nan if y is None else y)
                bars_present = bars_present or y is not None
                l = _number(r.get("RMSE_ci_low")) if r else None
                h = _number(r.get("RMSE_ci_high")) if r else None
                lower.append(0 if y is None or l is None else max(0, y-l))
                upper.append(0 if y is None or h is None else max(0, h-y))
            ax.bar(np.arange(len(xlabels)) + (i-(len(methods)-1)/2)*width, ys, width,
                   color=colors.get(method, "#777777"), label=method or "zero-shot", yerr=[lower, upper], capsize=2)
        if not bars_present:
            warnings.append({"figure": "bars", "group": f"{typ}/{size}/{prop}", "reason": "no positive finite RMSE"})
            plt.close(fig)
            continue
        ax.set_yscale("log"); ax.set_xticks(range(len(xlabels)), xlabels, rotation=35, ha="right")
        if prop in rmse_limits: ax.set_ylim(*rmse_limits[prop])
        _style_axes(ax, "Test subset", "RMSE (" + _UNITS[prop] + ", log)")
        ax.legend(fontsize=6)
        fig.suptitle(_title(f"RMSE comparison | {typ} | N={size} | {prop}", synthetic))
        fig.text(.01, .01, "Error bars: single-seed bootstrap CI; multiple seeds: min–max", fontsize=6)
        path = paths["01_horizontal_comparison"] / (prefix + _filename("bars", typ, size, prop) + ".png")
        _save(fig, path, synthetic, language, extra_formats, overlap_pairs, partial); written.append(str(path))

    # Cross-method average explicitly excludes same-source and unknown relationships.
    for (typ, prop), group in _groups(cross, ("model_type", "property")).items():
        fig, ax = plt.subplots(figsize=(5, 3))
        for method in sorted({x["method"] for x in group}):
            g = sorted([x for x in group if x["method"] == method and _number(x["N"]) is not None], key=lambda x: _numeric_key(x["N"]))
            if not g: continue
            ax.plot([float(x["N"]) for x in g], [x["cross_method_mean_RMSE"] for x in g],
                    marker="o", label=method, color=colors.get(method, "#777777"))
        if not ax.lines:
            warnings.append({"figure": "cross-average", "group": f"{typ}/{prop}", "reason": "no finite training sizes"})
            plt.close(fig)
            continue
        ax.set_xscale("log"); ax.set_yscale("log"); ax.legend(fontsize=6)
        if prop in rmse_limits: ax.set_ylim(*rmse_limits[prop])
        _style_axes(ax, "Training + validation structures N", "Cross-source mean RMSE (" + _UNITS[prop] + ", log)")
        fig.suptitle(_title(f"Cross-source average | {typ} | {prop}", synthetic))
        path = paths["01_horizontal_comparison"] / (prefix + _filename("cross-average", typ, prop) + ".png")
        _save(fig, path, synthetic, language, extra_formats, overlap_pairs, partial); written.append(str(path))

    # 02: learning curves, both measures, one plot per model/property/subset.
    for (typ, prop, subset), group in _groups(summary, ("model_type", "property", "test_subset")).items():
        if subset == "macro":
            continue
        for metric in ("RMSE", "1-R2"):
            fig, ax = plt.subplots(figsize=(5, 3))
            for method in sorted({x["method"] for x in group}):
                selected = sorted([x for x in group if x["method"] == method], key=lambda x: _numeric_key(x["N"]))
                xs, ys, lo, hi, annotations = [], [], [], [], []
                for r in selected:
                    if _number(r["N"]) is None:
                        warnings.append({"figure": "learning", "group": f"{typ}/{prop}/{subset}/{method}", "reason": "model has no training size; learning curve omitted"})
                        continue
                    y = _number(r["RMSE"] if metric == "RMSE" else r["R2"])
                    y = y if metric == "RMSE" else (1-y if y is not None else None)
                    if y is None or y <= 0:
                        warnings.append({"figure": "learning", "group": f"{typ}/{prop}/{subset}/{method}/{r['N']}", "reason": f"{metric} missing or nonpositive on log scale"})
                        continue
                    xs.append(float(r["N"])); ys.append(y)
                    annotations.append((_number(r["RMSE"]), _number(r["test_std"])))
                    low = _number(r["RMSE_min"]) if metric == "RMSE" else (1-_number(r["R2_max"]) if _number(r["R2_max"]) is not None else None)
                    high = _number(r["RMSE_max"]) if metric == "RMSE" else (1-_number(r["R2_min"]) if _number(r["R2_min"]) is not None else None)
                    lo.append(low if low is not None and low > 0 else y)
                    hi.append(high if high is not None and high > 0 else y)
                if xs:
                    ax.plot(xs, ys, marker="o", label=method, color=colors.get(method, "#777777"))
                    ax.fill_between(xs, lo, hi, alpha=.15, color=colors.get(method, "#777777"))
                    if metric == "1-R2":
                        for x, y, (rmse, std) in zip(xs, ys, annotations):
                            label = "RMSE=" + (f"{rmse:.2g}" if rmse is not None else "NA") + "\nσ=" + (f"{std:.2g}" if std is not None else "NA")
                            ax.annotate(label, (x, y), xytext=(3, 3), textcoords="offset points", fontsize=5, color=colors.get(method, "#777777"))
            if not ax.lines:
                warnings.append({"figure": "learning", "group": f"{typ}/{prop}/{subset}/{metric}", "reason": "no positive finite values for logarithmic plot"})
                plt.close(fig)
                continue
            ax.set_xscale("log"); ax.set_yscale("log"); ax.legend(fontsize=6)
            limits = rmse_limits if metric == "RMSE" else r2loss_limits
            if prop in limits: ax.set_ylim(*limits[prop])
            _style_axes(ax, "Training + validation structures N", metric + (" (" + _UNITS[prop] + ", log)" if metric == "RMSE" else " (log)"))
            fig.suptitle(_title(f"Learning curve | {typ} | {prop} | {subset}", synthetic))
            if metric == "1-R2":
                fig.text(.01, .01, "R², RMSE and test_std: see 04_data_tables/plot_summary.csv", fontsize=6)
            path = paths["02_vertical_comparison"] / (prefix + _filename("learning", typ, prop, subset, metric) + ".png")
            _save(fig, path, synthetic, language, extra_formats, overlap_pairs, partial); written.append(str(path))

    # Models compared within a training source; pooled charts preserve seed means.
    for (method, prop, subset), group in _groups(summary, ("method", "property", "test_subset")).items():
        if subset == "macro":
            continue
        fig, ax = plt.subplots(figsize=(5, 3))
        for index, typ in enumerate(sorted({x["model_type"] for x in group})):
            selected = sorted([x for x in group if x["model_type"] == typ and _number(x["N"]) is not None and (_number(x["RMSE"]) or 0) > 0], key=lambda x: _numeric_key(x["N"]))
            if selected:
                ax.plot([float(x["N"]) for x in selected], [float(x["RMSE"]) for x in selected],
                        marker=("o", "s", "^", "D")[index % 4],
                        linestyle=("-", "--", ":", "-.")[index % 4],
                        color=colors.get(method, "#777777"), label=typ)
        if not ax.lines:
            warnings.append({"figure": "model-comparison", "group": f"{method}/{prop}/{subset}", "reason": "no finite positive values at known training sizes"})
            plt.close(fig)
            continue
        ax.set_xscale("log"); ax.set_yscale("log"); ax.legend(fontsize=6)
        if prop in rmse_limits: ax.set_ylim(*rmse_limits[prop])
        _style_axes(ax, "Training + validation structures N", "RMSE (" + _UNITS[prop] + ", log)")
        fig.suptitle(_title(f"Model comparison | {method} | {prop} | {subset}", synthetic))
        path = paths["02_vertical_comparison"] / (prefix + _filename("model-comparison", method, prop, subset) + ".png")
        _save(fig, path, synthetic, language, extra_formats, overlap_pairs, partial); written.append(str(path))

    # Thresholds are never invented. Use an explicitly declared upper RMSE or lower R².
    efficiency = []
    thresholds = config.get("analysis", {}).get("thresholds", {})
    threshold_rules = []
    for key, rule in thresholds.items():
        metric = str(key).upper()
        if metric in {"RMSE", "R2"} and isinstance(rule, dict):
            threshold_rules.extend((prop, metric, limit) for prop, limit in rule.items())
        elif isinstance(rule, dict):
            threshold_rules.extend((key, metric_name, rule[field]) for field, metric_name in
                                   (("RMSE_max", "RMSE"), ("R2_min", "R2")) if field in rule)
        else:
            warnings.append({"figure": "data_efficiency", "group": str(key), "reason": "unsupported explicit threshold format"})
    for prop, metric, value in threshold_rules:
        limit = _number(value)
        if limit is None:
            warnings.append({"figure": "data_efficiency", "group": str(prop), "reason": "threshold is not finite"})
            continue
        for (typ, method, subset), group in _groups([r for r in summary if r["property"] == prop],
                                                    ("model_type", "method", "test_subset")).items():
            valid = [r for r in group if _number(r["N"]) is not None and _number(r[metric]) is not None
                     and (float(r[metric]) <= limit if metric == "RMSE" else float(r[metric]) >= limit)]
            chosen = min(valid, key=lambda r: int(r["N"])) if valid else None
            efficiency.append({"model_type": typ, "method": method, "property": prop, "test_subset": subset,
                               "metric": metric, "threshold": limit, "minimum_N": int(chosen["N"]) if chosen else None,
                               "RMSE_at_min_N": chosen["RMSE"] if chosen else None,
                               "test_std_at_min_N": chosen["test_std"] if chosen else None,
                               "basis": "point estimate only; not a confidence-bound claim"})
    _write_csv(tables / (prefix + "data_efficiency.csv"),
               ["model_type", "method", "property", "test_subset", "metric", "threshold", "minimum_N", "RMSE_at_min_N", "test_std_at_min_N", "basis"], efficiency, synthetic)
    if efficiency:
        for (prop, subset, metric), group in _groups(efficiency, ("property", "test_subset", "metric")).items():
            valid = [r for r in group if r["minimum_N"] is not None]
            if not valid: continue
            fig, ax = plt.subplots(figsize=(max(4, len(valid)*.7), 3))
            ax.bar(range(len(valid)), [r["minimum_N"] for r in valid],
                   color=[colors.get(r["method"], "#777777") for r in valid])
            if metric == "R2":
                for i, item in enumerate(valid):
                    error, std = _number(item["RMSE_at_min_N"]), _number(item["test_std_at_min_N"])
                    ax.annotate("RMSE=" + (f"{error:.2g}" if error is not None else "NA") +
                                "\nσ=" + (f"{std:.2g}" if std is not None else "NA"),
                                (i, item["minimum_N"]), xytext=(0, 3), textcoords="offset points",
                                ha="center", fontsize=5)
            ax.set_xticks(range(len(valid)), [r["method"] + "/" + r["model_type"] for r in valid], rotation=35, ha="right")
            _style_axes(ax, "", "Minimum N")
            fig.suptitle(_title(f"Data efficiency | {prop} | {subset} | {metric}", synthetic))
            fig.text(.01, .01, "Threshold uses point estimate, not confidence bound", fontsize=6)
            path = paths["02_vertical_comparison"] / (prefix + _filename("data-efficiency", prop, subset, metric) + ".png")
            _save(fig, path, synthetic, language, extra_formats, overlap_pairs, partial); written.append(str(path))

    # 03: parity grid per method/model/seed, N rows and energy-force-stress columns.
    value_groups = _groups(values, ("model_type", "method", "seed"))
    test_colors = {t["id"]: _PALETTE[i % len(_PALETTE)] for i, t in enumerate(config["test_sets"])}
    for (typ, method, seed), group in value_groups.items():
        by_size = defaultdict(set)
        for record in group:
            by_size[record["N"]].add(record["model"])
        ambiguous = {size for size, models in by_size.items() if len(models) > 1}
        for size in ambiguous:
            warnings.append({"figure": "parity", "group": f"{typ}/{method}/{seed}/N={size}",
                             "reason": "multiple models share size and seed; parity panel omitted rather than merged"})
        sizes = sorted(set(by_size) - ambiguous, key=_numeric_key)
        if not sizes:
            continue
        fig, axes = plt.subplots(len(sizes), 3, figsize=(9, max(2.5, 2.5*len(sizes))), squeeze=False)
        for i, size in enumerate(sizes):
            for j, prop in enumerate(("energy", "forces", "stress")):
                ax = axes[i, j]
                g = [v for v in group if v["N"] == size and v["property"] == prop]
                all_ref, all_pred = [], []
                for subset in subset_order:
                    sub = [v for v in g if v["test_subset"] == subset]
                    x = np.array([float(v["reference"]) for v in sub])
                    y = np.array([float(v["prediction"]) for v in sub])
                    if not len(x): continue
                    all_ref.extend(x); all_pred.extend(y)
                    if prop == "forces":
                        cmap = LinearSegmentedColormap.from_list("subset", ["white", test_colors[subset]])
                        ax.hexbin(x, y, gridsize=25, mincnt=1, cmap=cmap, alpha=.55)
                    else:
                        ax.scatter(x, y, s=5, alpha=.5, color=test_colors[subset])
                if all_ref:
                    lo, hi = parity_limits[prop]
                    ax.plot([lo, hi], [lo, hi], "k--", linewidth=.6)
                    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
                    from .metrics import compute_metrics
                    m = compute_metrics(all_ref, all_pred)
                    r2 = "NA" if m["R2"] is None else f'{m["R2"]:.3g}'
                    ax.text(.03, .97, f'R²={r2}\nRMSE={m["RMSE"]:.3g}\nσ={m["test_std"]:.3g}\nMAE={m["MAE"]:.3g}\nn={m["n_values"]}',
                            transform=ax.transAxes, va="top", fontsize=6)
                ax.set_aspect("equal", adjustable="box")
                unit = _UNITS[prop]
                ax.set_xlabel("DFT " + unit, fontsize=7); ax.set_ylabel("Prediction " + unit, fontsize=7)
                ax.set_title(_title(f"N={size or 'zero-shot'} | {prop}", synthetic), fontsize=8)
        handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=test_colors[x], label=x, markersize=5)
                   for x in subset_order]
        fig.legend(handles=handles, loc="upper right", fontsize=6)
        fig.suptitle(_title(f"Parity | {typ} | {method} | seed={seed or 'unknown'}", synthetic))
        path = paths["03_rmse_test_prediction"] / (prefix + _filename("parity", typ, method, seed) + ".png")
        _save(fig, path, synthetic, language, extra_formats, overlap_pairs, partial); written.append(str(path))

    # Per-structure error distributions and a complete descending list.
    fields = ["model", "model_type", "method", "N", "seed", "test_subset", "structure_id",
              "property", "absolute_error_mean", "absolute_error_max", "rmse", "n_values"]
    worst = sorted(errors, key=lambda r: _number(r["rmse"]) or 0, reverse=True)
    _write_csv(tables / (prefix + "worst_structures.csv"), fields, worst, synthetic)
    for (typ, size, prop, subset), group in _groups(errors, ("model_type", "N", "property", "test_subset")).items():
        labels = sorted({x["method"] for x in group})
        series = [[float(x["rmse"]) for x in group if x["method"] == label] for label in labels]
        fig, ax = plt.subplots(figsize=(max(4, len(labels)), 3))
        ax.boxplot(series, tick_labels=labels)
        _style_axes(ax, "Training source", "Per-structure RMSE (" + _UNITS[prop] + ")")
        fig.suptitle(_title(f"Error distribution | {typ} | N={size} | {prop} | {subset}", synthetic))
        path = paths["03_rmse_test_prediction"] / (prefix + _filename("error-distribution", typ, size, prop, subset) + ".png")
        _save(fig, path, synthetic, language, extra_formats, overlap_pairs, partial); written.append(str(path))

    _write_csv(tables / (prefix + "plot_warnings.csv"), ["figure", "group", "reason"], warnings, synthetic)
    return {"figures": written, "warnings": warnings, "method_colors": colors}


