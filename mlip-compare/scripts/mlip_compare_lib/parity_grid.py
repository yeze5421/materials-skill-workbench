"""Reference-versus-prediction small multiples from immutable evaluated values."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import textwrap

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np

from .evaluation import _write_csv
from .metrics import compute_metrics


_PROPERTIES = ("energy", "forces", "stress", "virial")
_PANEL_FIELDS = ["figure", "model_type", "property", "test_subset", "row", "column",
                 "method", "N", "seed", "model", "status", "RMSE", "R2", "test_std",
                 "n_structs", "n_values", "x_min", "x_max", "y_min", "y_max", "page"]


def _seed(model):
    value = model.get("seed")
    return "" if value is None else str(value)


def _size(model):
    value = model.get("N")
    try:
        number = float(value)
        return number if np.isfinite(number) and number > 0 else None
    except (ValueError, TypeError):
        return None


def _size_label(value):
    return "unknown" if value is None else f"{value:g}"


def _prepare_panel(records):
    """Preserve every supplied component, reject malformed records as a panel."""
    x = np.asarray([float(item["reference"]) for item in records], dtype=float)
    y = np.asarray([float(item["prediction"]) for item in records], dtype=float)
    metrics = compute_metrics(x, y)
    ids = [str(item.get("structure_id") or "") for item in records]
    components = [str(item.get("component") or "") for item in records]
    keys = None
    if all(ids) and all(components):
        keys = list(zip(ids, components))
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate structure/component keys")
    return {"reference": x, "prediction": y, "metrics": metrics,
            "keys": keys, "n_structs": len(set(ids)) if all(ids) else None,
            "status": "complete" if keys is not None else "partial"}


def render_parity_grids(config, out_dir, values, *, save, synthetic, prefix,
                        language, extra_formats, overlap_pairs, partial, run_id=None):
    """Sources/seeds/instances in rows, N in columns; paginate without averaging."""
    from .plotting import _filename, _palette, _title, _UNITS, _unified_test, _figure_folder, _figure_run

    root = Path(out_dir)
    tables = root / "04_data_tables"
    test_id = _unified_test(config)
    run_id = run_id or _figure_run(synthetic)
    options = config.get("analysis", {}).get("plot", {})
    max_rows, max_cols = options.get("max_rows", 3), options.get("max_cols", 4)
    for key, limit in (("max_rows", max_rows), ("max_cols", max_cols)):
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 6:
            raise ValueError("analysis.plot.%s must be an integer from 1 to 6" % key)
    warnings, written, panel_rows = [], [], []
    model_map = {str(model["id"]): model for model in config["models"]
                 if model.get("method") and _size(model) is not None}
    types = sorted({str(model.get("type") or "unknown") for model in model_map.values()})
    labels = {str(method["id"]): str(method.get("label") or method["id"]) for method in config["methods"]}
    colors = _palette(config)
    grouped = defaultdict(list)
    for row in values:
        if (row.get("model") in model_map and row.get("test_subset") == test_id
                and row.get("property") in _PROPERTIES):
            grouped[(row["model"], row["property"])].append(row)

    def warn(group, reason):
        warnings.append({"figure": "parity_grid", "group": group, "reason": reason})

    for typ in types:
        type_models = [model for model in model_map.values() if str(model.get("type") or "unknown") == typ]
        for prop in _PROPERTIES:
            available = {mid for mid, p in grouped if p == prop and model_map[mid] in type_models}
            if not available:
                warn(f"{typ}/{prop}/{test_id}", "no valid prediction values; grid omitted")
                continue
            actual_methods = {str(model_map[mid].get("method") or "unknown") for mid in available}
            models = [model for model in type_models if str(model.get("method") or "unknown") in actual_methods]
            sizes = sorted({_size(model_map[mid]) for mid in available}, key=lambda n: (n is None, n or 0))
            methods = [str(method["id"]) for method in config["methods"] if str(method["id"]) in actual_methods]
            methods.extend(sorted(actual_methods - set(methods)))
            slots = defaultdict(list)
            for model in models:
                if _size(model) in sizes:
                    slots[(str(model.get("method") or "unknown"), _seed(model), _size(model))].append(model)
            for items in slots.values():
                items.sort(key=lambda model: str(model["id"]))
            row_specs = []
            for method in methods:
                seeds = sorted({_seed(model_map[mid]) for mid in available if str(model_map[mid].get("method") or "unknown") == method})
                for seed in seeds:
                    replicas = max((len(slots.get((method, seed, size), [])) for size in sizes), default=1)
                    for replica in range(replicas):
                        row_specs.append((method, seed, replica, replicas))
            panels, reference_union, reference_conflicts = {}, {}, set()
            for ri, (method, seed, replica, replicas) in enumerate(row_specs):
                for ci, size in enumerate(sizes):
                    items = slots.get((method, seed, size), [])
                    if replica >= len(items):
                        panels[(ri, ci)] = {"model": None, "status": "missing_model"}
                        continue
                    model = items[replica]
                    mid = str(model["id"])
                    group = f"{mid}/{prop}/{test_id}"
                    records = grouped.get((mid, prop), [])
                    if not records:
                        panels[(ri, ci)] = {"model": model, "status": "missing_data"}
                        warn(group, "no verified prediction values for this model, property and test set")
                        continue
                    try:
                        prepared = _prepare_panel(records)
                        keys = prepared["keys"]
                        if keys is not None:
                            for key, value in zip(keys, prepared["reference"]):
                                if key in reference_union and abs(float(reference_union[key]) - float(value)) > 1e-12:
                                    reference_conflicts.add(key)
                                reference_union.setdefault(key, value)
                        else:
                            warn(group, "structure/component IDs are incomplete; comparison is partial")
                        panels[(ri, ci)] = dict(prepared, model=model)
                    except (ValueError, TypeError, KeyError, OverflowError) as exc:
                        panels[(ri, ci)] = {"model": model, "status": "invalid"}
                        warn(group, f"invalid prediction panel: {exc}")
            for panel in panels.values():
                if panel.get("keys") is not None and reference_conflicts.intersection(panel["keys"]):
                    panel["status"] = "invalid"
                    panel.pop("reference", None)
                    panel.pop("prediction", None)
                    warn(f"{panel['model']['id']}/{prop}/{test_id}", "reference values disagree between model panels; all affected panels are invalid")
            valid = [panel for panel in panels.values() if "reference" in panel]
            if not valid:
                warn(f"{typ}/{prop}/{test_id}", "no valid prediction values; grid omitted")
                for (ri, ci), panel in panels.items():
                    method, seed, _, _ = row_specs[ri]
                    panel_rows.append({"figure": "", "model_type": typ, "property": prop,
                                       "test_subset": test_id, "row": ri, "column": ci,
                                       "method": method, "N": sizes[ci], "seed": seed,
                                       "model": str(panel["model"]["id"]) if panel.get("model") else "",
                                       "status": panel["status"]})
                continue
            union_keys = set(reference_union)
            for panel in valid:
                if panel["keys"] is not None and set(panel["keys"]) != union_keys:
                    panel["status"] = "partial"
                    warn(f"{panel['model']['id']}/{prop}/{test_id}", "structure/component coverage differs between panels; values shown are partial")
            low = min(min(float(np.min(panel["reference"])), float(np.min(panel["prediction"]))) for panel in valid)
            high = max(max(float(np.max(panel["reference"])), float(np.max(panel["prediction"]))) for panel in valid)
            pad = (high - low) * .045 if high > low else max(abs(low) * .045, .5)
            low, high = low - pad, high + pad
            pages = [(list(range(r, min(r+max_rows, len(row_specs)))), list(range(c, min(c+max_cols, len(sizes)))))
                     for r in range(0, len(row_specs), max_rows) for c in range(0, len(sizes), max_cols)]
            involved = {str(panel["model"].get("method") or "unknown") for panel in valid}
            # All pages remain together at the common parent of sources in this matrix.
            folder = _figure_folder(config, out_dir, involved, "parity", run_id) / _filename(typ)
            for page, (row_ids, col_ids) in enumerate(pages, 1):
                if not any("reference" in panels[(ri, ci)] for ri in row_ids for ci in col_ids):
                    warn(f"{typ}/{prop}/page={page}", "no valid panels on page; omitted")
                    continue
                nrows, ncols = len(row_ids), len(col_ids)
                label_width = max(len(labels.get(row_specs[ri][0], row_specs[ri][0])) for ri in row_ids)
                left_inches = min(5.0, max(2.5, .10*label_width))
                width, height = left_inches + 4.1*ncols + .5, 3.8*nrows + 2.5
                fig, axes = plt.subplots(nrows, ncols, squeeze=False, sharex=True, sharey=True, figsize=(width, height))
                fig.subplots_adjust(left=left_inches/width, right=1-.35/width, bottom=1.05/height,
                                    top=1-1.1/height, wspace=.22, hspace=.30)
                suffix = (f"page{page}",) if len(pages) > 1 else ()
                destination = folder / (prefix + _filename("parity_grid", typ, prop, test_id, *suffix) + ".png")
                has_partial = False
                for local_ri, ri in enumerate(row_ids):
                    method, seed, replica, replicas = row_specs[ri]
                    source_label = labels.get(method, method)
                    if source_label != method:
                        source_label += f" [{method}]"
                    row_label = "\n".join(textwrap.wrap(source_label, width=32)) + (f"\nseed={seed}" if seed else "\nseed unknown")
                    if replicas > 1:
                        row_label += f"\ninstance row {replica+1}/{replicas}"
                    axes[local_ri, 0].text(-.27, .5, row_label, transform=axes[local_ri, 0].transAxes,
                                              ha="right", va="center", fontsize=12, color=colors.get(method, "#444444"))
                    for local_ci, ci in enumerate(col_ids):
                        size, panel = sizes[ci], panels[(ri, ci)]
                        ax, model = axes[local_ri, local_ci], panel.get("model")
                        record = {"figure": str(destination.resolve()), "model_type": typ, "property": prop, "test_subset": test_id,
                                  "row": local_ri, "column": local_ci, "page": page, "method": method, "N": size, "seed": seed,
                                  "model": str(model["id"]) if model else "", "status": panel["status"],
                                  "x_min": low, "x_max": high, "y_min": low, "y_max": high}
                        ax.set_xlim(low, high)
                        ax.set_ylim(low, high)
                        ax.set_aspect("equal", adjustable="box")
                        ax.tick_params(labelsize=11)
                        ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
                        ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
                        ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
                        ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
                        ax.grid(color="#cccccc", alpha=.30, linewidth=.5)
                        if local_ri == 0:
                            ax.set_title("N=" + _size_label(size), fontsize=14, pad=10, fontweight="semibold")
                        if "reference" not in panel:
                            ax.set_facecolor("#f2f2f2")
                            message = {"missing_model": "No trained model", "missing_data": "No prediction data", "invalid": "Invalid prediction data"}[panel["status"]]
                            ax.text(.5, .5, message, ha="center", va="center", transform=ax.transAxes, fontsize=12, color="#686868")
                            has_partial |= panel["status"] != "missing_model"
                            panel_rows.append(record)
                            continue
                        x, y, metrics = panel["reference"], panel["prediction"], panel["metrics"]
                        ax.scatter(x, y, s=8 if len(x) < 1000 else 2.5 if len(x) < 20000 else 1.1,
                                   alpha=.60 if len(x) < 1000 else .30 if len(x) < 20000 else .16,
                                   color=colors.get(method, "#444444"), linewidths=0, rasterized=len(x) >= 20000)
                        ax.plot([low, high], [low, high], color="#333333", linestyle="--", linewidth=1)
                        r2 = "NA" if metrics["R2"] is None else f"{metrics['R2']:.4g}"
                        n_structs = "NA" if panel["n_structs"] is None else str(panel["n_structs"])
                        annotation = (f"RMSE={metrics['RMSE']:.4g}\nR²={r2} | σ={metrics['test_std']:.3g}"
                                      f"\nstructures={n_structs} | values={metrics['n_values']}")
                        if panel["status"] == "partial":
                            annotation = "PARTIAL\n" + annotation
                            has_partial = True
                        ax.text(.035, .965, annotation, transform=ax.transAxes, ha="left", va="top", fontsize=11,
                                linespacing=1.35, bbox={"facecolor": "white", "alpha": .85, "edgecolor": "none", "pad": 2.5})
                        ax.text(.5, -.18, "\n".join(textwrap.wrap(str(model["id"]), 42)), transform=ax.transAxes,
                                ha="center", va="top", fontsize=10)
                        record.update(RMSE=metrics["RMSE"], R2=metrics["R2"], test_std=metrics["test_std"], n_structs=panel["n_structs"], n_values=metrics["n_values"])
                        panel_rows.append(record)
                heading = "散点对比矩阵" if language == "zh" else "Parity grid"
                fig.suptitle(_title(f"{heading} | {typ} | {prop} | test={test_id} | page {page}/{len(pages)}", synthetic), fontsize=16, y=1-.18/height)
                fig.text(.55, 1-.66/height, "Rows: training source / seed / instance | Columns: N", ha="center", fontsize=12)
                fig.text(.55, .39/height, "DFT reference (" + _UNITS[prop] + ")", ha="center", fontsize=14)
                fig.text(.18/width, .51, "Prediction (" + _UNITS[prop] + ")", va="center", rotation=90, fontsize=14)
                footer = "Shared x/y limits across pages; dashed: reference = prediction."
                if any(not spec[1] for spec in row_specs):
                    footer += " Unknown seeds are unpaired."
                if prop == "virial":
                    footer += " W = -V × stress."
                fig.text(left_inches/width, .08/height, footer, fontsize=11)
                folder.mkdir(parents=True, exist_ok=True)
                save(fig, destination, synthetic, language, extra_formats, overlap_pairs, partial or has_partial)
                written.append(str(destination))
    _write_csv(tables / (prefix + "parity_grid_panels.csv"), _PANEL_FIELDS, panel_rows, synthetic)
    return {"figures": written, "warnings": warnings, "panels": panel_rows}
