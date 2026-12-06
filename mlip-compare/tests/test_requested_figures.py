"""Requested dynamic figure products, exercised with fabricated data only."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mlip_compare_lib import plotting
from mlip_compare_lib.evaluation import _write_csv


PROPS = ("energy", "forces", "stress", "virial")
UNITS = {"energy": "eV/atom", "forces": "eV/angstrom", "stress": "eV/angstrom^3", "virial": "eV"}


def _tables(root, *, extra_seed=False, extra_missing_size=False, include_virial=True,
            zero_rmse=False, unknown_seeds=False, duplicate_seed=False,
            types=("nep", "mace"), sources=("source_a", "source_b"), sizes=(10, 50)):
    """Two model types, two training sources, two real test sets and pooled."""
    methods = [{"id": x, "label": x, "color": "auto"} for x in sources]
    test_sets = [{"id": "test_a", "label": "Unified test", "kind": "external"}]
    for method in methods:
        source = root.parent / (root.name + "_sources") / method["id"]
        source.mkdir(parents=True)
        method["analysis_root"] = str(source.resolve())
    models = []
    for typ in types:
        for method in sources:
            for size in sizes:
                if typ == "mace" and method == "source_b" and size == 50:
                    continue  # A genuinely absent trained model, not a zero-valued point.
                models.append(dict(id=f"{typ}_{method}_{size}_seed1", type=typ,
                                   method=method, N=size, seed=1))
    if extra_seed:
        models.append(dict(id="nep_source_a_10_seed2", type="nep",
                           method="source_a", N=10, seed=2))
    if duplicate_seed:
        models.append(dict(id="nep_source_a_10_duplicate", type="nep",
                           method="source_a", N=10, seed=1))
    if extra_missing_size:
        # This model makes N=20 a real configured data size, while source_a has
        # no N=20 result; its N=10 and N=50 points must not be joined.
        models.append(dict(id="mace_source_b_20_seed1", type="mace",
                           method="source_b", N=20, seed=1))
    if unknown_seeds:
        for model in models:
            if model["type"] == "nep" and model["method"] == "source_a":
                model["seed"] = None
    config = {"output_root": str(root / "pic"),
              "analysis": {"synthetic": True, "bootstrap": {"n_resamples": 5, "seed": 1}},
              "models": models, "methods": methods, "test_sets": test_sets}
    metric_fields = ["model", "model_type", "method", "N", "seed", "test_subset", "property",
                     "RMSE", "RMSE_ci_low", "RMSE_ci_high", "R2", "test_std", "n_structs",
                     "n_values", "in_distribution"]
    value_fields = ["model", "model_type", "method", "N", "seed", "test_subset", "structure_id",
                    "property", "component", "reference", "prediction", "units"]
    error_fields = ["model", "model_type", "method", "N", "seed", "test_subset", "structure_id",
                    "property", "absolute_error_mean", "absolute_error_max", "rmse", "n_values"]
    metrics, values, vmetrics, vvalues = [], [], [], []
    for model in models:
        for prop in PROPS:
            if prop == "virial" and not include_virial:
                continue
            target_m, target_v = (vmetrics, vvalues) if prop == "virial" else (metrics, values)
            base = dict(model=model["id"], model_type=model["type"], method=model["method"],
                        N=model["N"], seed=model["seed"], property=prop)
            # Every seed receives its own deliberately distinct RMSE.
            # Distinct type, source and property values catch accidental grouping
            # or arithmetic mixing, not merely a renamed figure/legend.
            base_rmse = (3. * (model["seed"] or 1) + model["N"] / 100.
                         + (10. if model["type"] == "mace" else 0.)
                         + (20. if model["method"] == "source_b" else 0.)
                         + 100. * PROPS.index(prop)
                         + (1. if model["id"].endswith("_duplicate") else 0.))
            first_rmse = base_rmse + .1
            if zero_rmse and model["id"] == "nep_source_a_10_seed1" and prop == "energy":
                first_rmse = 0.
            second_rmse = base_rmse + .2
            # Pooled RMSE comes from squared errors, not an arithmetic mean of
            # the two test-set RMSE values. Both test sets have two values.
            pooled_rmse = np.sqrt((first_rmse ** 2 + second_rmse ** 2) / 2.)
            for subset, rmse in (("test_a", first_rmse), ("test_b", second_rmse),
                                 ("pooled", pooled_rmse)):
                target_m.append(dict(base, test_subset=subset, RMSE=rmse, RMSE_ci_low=rmse-.01,
                                     RMSE_ci_high=rmse+.01, R2=.5, test_std=2.,
                                     n_structs=4 if subset == "pooled" else 2,
                                     n_values=4 if subset == "pooled" else 2, in_distribution=False))
                if subset == "pooled":
                    continue  # Real test observations only; pooled is an aggregate.
                for i in range(2):
                    reference = float(i + (0 if subset == "test_a" else 4))
                    target_v.append(dict(base, test_subset=subset, structure_id=f"{subset}_{i}",
                                         component="0", reference=reference,
                                         prediction=reference + rmse, units=UNITS[prop]))
    tables = root / "04_data_tables"
    tables.mkdir(parents=True)
    for name, fields, rows in (("metrics", metric_fields, metrics),
                               ("prediction_values", value_fields, values),
                               ("structure_errors", error_fields, [])):
        _write_csv(tables / f"SYNTHETIC_{name}.csv", fields, rows, True)
    if include_virial:
        _write_csv(tables / "SYNTHETIC_virial_metrics.csv", metric_fields, vmetrics, True)
        _write_csv(tables / "SYNTHETIC_virial_prediction_values.csv", value_fields, vvalues, True)
    return config


def _capture(monkeypatch):
    """Inspect plotted data before closing; no PNG file or model execution required."""
    captured = {}
    def save(fig, path, synthetic, language, extra_formats, *args):
        assert synthetic
        assert path.name not in captured, f"figure overwritten: {path.name}"
        axes = fig.axes
        captured[path.name] = {
            "family": path.parent.parent.name,
            "group_folder": path.parent.name,
            "parent_folders": [parent.name for parent in path.parents],
            "lines": [(np.asarray(line.get_xdata(), dtype=float).copy(),
                       np.asarray(line.get_ydata(), dtype=float).copy(), line.get_label())
                      for ax in axes for line in ax.lines],
            "line_styles": [line.get_linestyle() for ax in axes for line in ax.lines],
            "y_scales": [ax.get_yscale() for ax in axes],
            "text": " ".join(t.get_text() for ax in axes for t in ax.texts),
            "collections": [np.asarray(collection.get_offsets()).copy()
                            for ax in axes for collection in ax.collections
                            if hasattr(collection, "get_offsets")],
            "legend_labels": [t.get_text() for legend in fig.legends for t in legend.get_texts()]
                             + [t.get_text() for ax in axes if ax.get_legend()
                                for t in ax.get_legend().get_texts()],
            "titles": " ".join([fig._suptitle.get_text() if fig._suptitle else ""]
                               + [ax.get_title() for ax in axes]),
            "panels": {(ax.get_subplotspec().rowspan.start, ax.get_subplotspec().colspan.start): {
                "points": [np.asarray(collection.get_offsets()).copy()
                           for collection in ax.collections if hasattr(collection, "get_offsets")],
                "lines": [(np.asarray(line.get_xdata(), dtype=float).copy(),
                           np.asarray(line.get_ydata(), dtype=float).copy()) for line in ax.lines],
                "text": " ".join(text.get_text() for text in ax.texts),
                "xlim": ax.get_xlim(), "ylim": ax.get_ylim(), "aspect": ax.get_aspect(),
                "xscale": ax.get_xscale(), "yscale": ax.get_yscale(),
            } for ax in axes},
        }
        plotting.plt.close(fig)
    monkeypatch.setattr(plotting, "_save", save)
    return captured


def _name(*parts):
    return "SYNTHETIC_" + plotting._filename(*parts) + ".png"


def _curve_name(family, fixed, prop="energy", subset="test_a"):
    return _name("learning", family, fixed, prop, subset)


def _grid_name(typ, prop="energy", subset="test_a"):
    return _name("parity_grid", typ, prop, subset)


def _panel_rows(root):
    return plotting._rows(root / "04_data_tables" / "SYNTHETIC_parity_grid_panels.csv", True)


def _panel(seen, record):
    return seen[Path(record["figure"]).name]["panels"][(int(record["row"]), int(record["column"]))]


def _scatter_points(panel):
    parts = [points for points in panel["points"] if len(points)]
    return np.concatenate(parts) if parts else np.empty((0, 2))


def _replace_values(root, edit):
    table = root / "04_data_tables" / "SYNTHETIC_prediction_values.csv"
    rows = plotting._rows(table, True)
    fields = list(rows[0])
    table.unlink()
    _write_csv(table, fields, edit(rows), True)


def _points(curve, label_contains):
    return [(float(x), float(y)) for xs, ys, label in curve["lines"]
            if label_contains in label
            for x, y in zip(xs, ys) if np.isfinite(x) and np.isfinite(y)]


def test_dynamic_products_test_sets_seed_separation_and_no_extra_figures(tmp_path, monkeypatch):
    config = _tables(tmp_path, extra_seed=True)
    config["methods"].append({"id": "unused_source", "label": "Unused", "color": "auto"})
    seen = _capture(monkeypatch)
    result = plotting.plot_results(config, tmp_path)
    # Two controlled comparisons, each on a single test subset. Legacy pooled
    # metrics have their own plots and are not added as lines on subset plots.
    learning = {_curve_name(family, fixed, prop, subset)
                for family, choices in (("training_sources", ("nep", "mace")),
                                        ("model_types", ("source_a", "source_b")))
                for fixed in choices for prop in PROPS
                for subset in ("test_a",)}
    parity = {_grid_name(typ, prop, subset) for typ in ("nep", "mace") for prop in PROPS
              for subset in ("test_a",)}
    assert len(config["models"]) == 8
    assert len(learning) == 16 and len(parity) == 8
    assert set(seen) == learning | parity
    assert {Path(path).name for path in result["figures"]} == learning | parity
    assert len(result["figures"]) == 24
    for family, fixed in (("training_sources", "nep"), ("model_types", "source_a")):
        for prop in PROPS:
            for subset in ("test_a",):
                captured = seen[_curve_name(family, fixed, prop, subset)]
                assert captured["family"] == family
                assert captured["group_folder"] == plotting._filename(fixed)
    for typ in ("nep", "mace"):
        for prop in PROPS:
            assert seen[_grid_name(typ, prop)]["parent_folders"][0] == plotting._filename(typ)
            assert "parity" in seen[_grid_name(typ, prop)]["parent_folders"]

    records = _panel_rows(tmp_path)
    observed = [row for row in records if row["status"] == "complete"]
    # Every actual instance gets its own panel for each property/test. Extra
    # seeds add rows, not averages or new files, and pooled data are excluded.
    assert len(observed) == 8 * 4
    assert {row["test_subset"] for row in records} == {"test_a"}
    assert {row["model"] for row in observed} == {model["id"] for model in config["models"]}
    assert all(int(row["n_structs"]) == 2 and int(row["n_values"]) == 2 for row in observed)
    assert any(row["status"] == "missing_model" and row["model_type"] == "mace"
               and row["method"] == "source_b" and float(row["N"]) == 50 for row in records)
    seed_panels = [row for row in observed if row["model"] in
                   {"nep_source_a_10_seed1", "nep_source_a_10_seed2"}
                   and row["property"] == "energy" and row["test_subset"] == "test_a"]
    assert len(seed_panels) == 2 and len({row["row"] for row in seed_panels}) == 2
    assert sorted(float(row["RMSE"]) for row in seed_panels) == pytest.approx([3.2, 6.2])

    # Seeds must retain their measured values. A mean of seeds 1 and 2 would be
    # 4.7 at N=10; no such invented value may replace either original run.
    curve = seen[_curve_name("training_sources", "nep")]
    at_10 = [float(y) for xdata, ydata, _ in curve["lines"]
             for x, y in zip(xdata, ydata) if np.isfinite(x) and np.isfinite(y) and x == 10]
    assert any(y == pytest.approx(3.2) for y in at_10)
    assert any(y == pytest.approx(6.2) for y in at_10)
    assert not any(y == pytest.approx(4.7) for y in at_10)
    assert not any("pooled" in name or "test_b" in name for name in seen)


def test_curves_compare_multiple_sources_or_types_without_mixing_fixed_variables(tmp_path, monkeypatch):
    config = _tables(tmp_path)
    seen = _capture(monkeypatch)
    plotting.plot_results(config, tmp_path)
    for prop in PROPS:
        prop_offset = 100. * PROPS.index(prop)
        for subset, subset_offset in (("test_a", .1),):
            sources = seen[_curve_name("training_sources", "nep", prop, subset)]
            assert len(sources["lines"]) == 2
            np.testing.assert_allclose(_points(sources, "source_a"),
                [(10., 3.1 + subset_offset + prop_offset),
                 (50., 3.5 + subset_offset + prop_offset)])
            np.testing.assert_allclose(_points(sources, "source_b"),
                [(10., 23.1 + subset_offset + prop_offset),
                 (50., 23.5 + subset_offset + prop_offset)])

            types = seen[_curve_name("model_types", "source_a", prop, subset)]
            assert len(types["lines"]) == 2
            np.testing.assert_allclose(_points(types, "nep"),
                [(10., 3.1 + subset_offset + prop_offset),
                 (50., 3.5 + subset_offset + prop_offset)])
            np.testing.assert_allclose(_points(types, "mace"),
                [(10., 13.1 + subset_offset + prop_offset),
                 (50., 13.5 + subset_offset + prop_offset)])
            # Each figure fixes a test subset; another subset or pooled mean
            # must not be smuggled in as an additional comparison line.
            assert len(_points(sources, "seed=1")) == 4
            assert len(_points(types, "seed=1")) == 4


def test_grid_panels_preserve_every_measured_value_and_share_equal_axes(tmp_path, monkeypatch):
    config = _tables(tmp_path)
    seen = _capture(monkeypatch)
    plotting.plot_results(config, tmp_path)
    raw = plotting._rows(tmp_path / "04_data_tables" / "SYNTHETIC_prediction_values.csv", True)
    raw += plotting._rows(tmp_path / "04_data_tables" / "SYNTHETIC_virial_prediction_values.csv", True)
    models = {model["id"]: model for model in config["models"]}
    grouped = {}
    for row in raw:
        grouped.setdefault((row["model"], row["property"], row["test_subset"]), []).append(row)
    records = _panel_rows(tmp_path)
    for record in records:
        panel = _panel(seen, record)
        image = seen[Path(record["figure"]).name]
        assert panel["xlim"] == panel["ylim"]
        assert panel["aspect"] == 1.
        assert panel["xscale"] == panel["yscale"] == "linear"
        # Every axes, including missing cells, uses exactly the same full range.
        assert len({tuple(value["xlim"]) for value in image["panels"].values()}) == 1
        if record["status"] == "missing_model":
            assert len(_scatter_points(panel)) == 0
            assert panel["text"]
            assert record["RMSE"] == ""
            continue
        assert record["status"] == "complete"
        model = models[record["model"]]
        assert record["method"] == model["method"]
        assert record["model_type"] == model["type"]
        assert float(record["N"]) == model["N"]
        assert Path(record["figure"]).name == _grid_name(model["type"], record["property"], record["test_subset"])
        expected_rows = grouped[(record["model"], record["property"], record["test_subset"])]
        expected = np.array([[float(value["reference"]), float(value["prediction"])]
                             for value in expected_rows])
        points = _scatter_points(panel)
        np.testing.assert_array_equal(points, expected)
        assert len(points) == int(record["n_values"])
        rmse = np.sqrt(np.mean((expected[:, 1] - expected[:, 0]) ** 2))
        r2 = 1. - np.sum((expected[:, 1] - expected[:, 0]) ** 2) / np.sum((expected[:, 0] - expected[:, 0].mean()) ** 2)
        assert float(record["RMSE"]) == pytest.approx(rmse)
        assert float(record["R2"]) == pytest.approx(r2)
        assert float(record["test_std"]) == pytest.approx(expected[:, 0].std())
        # Limits include all predictions, even when one model is much worse.
        assert panel["xlim"][0] <= expected.min() <= expected.max() <= panel["xlim"][1]
        assert any(np.array_equal(x, y) and len(x) == 2 for x, y in panel["lines"])


def test_one_unified_test_set_is_shared_without_duplicate_pooled_plot_data(tmp_path, monkeypatch):
    config = _tables(tmp_path)
    # Leave unrelated historical test_b and pooled records on disk to ensure
    # only the explicitly configured unified set enters the plots.
    config["test_sets"] = [{"id": "test_a", "label": "Unified test", "kind": "external"}]
    seen = _capture(monkeypatch)
    plotting.plot_results(config, tmp_path)
    records = _panel_rows(tmp_path)
    assert {record["test_subset"] for record in records} == {"test_a"}
    for record in records:
        if record["status"] == "complete":
            points = _scatter_points(_panel(seen, record))
            assert len(points) == 2
            np.testing.assert_array_equal(points[:, 0], [0., 1.])
    assert {name for name in seen if "parity_grid" in name} == {
        _grid_name(typ, prop) for typ in ("nep", "mace") for prop in PROPS}
    expected_curves = {_curve_name(family, fixed, prop)
                       for family, choices in (("training_sources", ("nep", "mace")),
                                               ("model_types", ("source_a", "source_b")))
                       for fixed in choices for prop in PROPS}
    assert {name for name in seen if "learning" in name} == expected_curves
    for name in expected_curves:
        assert not any("pooled" in label for _, _, label in seen[name]["lines"])


def test_missing_virial_is_reported_not_invented(tmp_path, monkeypatch):
    config = _tables(tmp_path, include_virial=False)
    seen = _capture(monkeypatch)
    result = plotting.plot_results(config, tmp_path)
    assert not any("virial" in name for name in seen)
    assert any("virial" in str(item).lower() for item in result["warnings"])


def test_partial_virial_unavailability_keeps_specific_reason(tmp_path, monkeypatch):
    config = _tables(tmp_path)
    fields = ["model", "test_subset", "reason"]
    _write_csv(tmp_path / "04_data_tables" / "SYNTHETIC_virial_unavailable.csv", fields,
               [{"model": "nep_source_a_10_seed1", "test_subset": "test_a",
                 "reason": "reference stress differs from cache"}], True)
    _capture(monkeypatch)
    result = plotting.plot_results(config, tmp_path)
    assert any(item["figure"] == "virial" and "reference stress differs" in item["reason"]
               and "test_a" in item["group"] for item in result["warnings"])


def test_a_missing_size_is_not_connected(tmp_path, monkeypatch):
    config = _tables(tmp_path, extra_missing_size=True)
    seen = _capture(monkeypatch)
    plotting.plot_results(config, tmp_path)
    # N=20 exists in the experiment, but not for nep/source_a. No line segment
    # may imply a measured or interpolated source_a value at the missing size.
    for family, fixed, varying in (("training_sources", "nep", "source_a"),
                                   ("model_types", "source_a", "nep")):
        curve = seen[_curve_name(family, fixed)]
        checked = 0
        for xs, ys, label in curve["lines"]:
            if varying not in label:
                continue
            checked += 1
            pairs = list(zip(xs, ys))
            assert (10., 3.2) in pairs
            assert (50., 3.6) in pairs
            assert any(x == 20 and np.isnan(y) for x, y in pairs)
            assert not any(all(np.isfinite(v) for v in (*a, *b)) and
                           (a[0] < 20 < b[0] or b[0] < 20 < a[0])
                           for a, b in zip(pairs, pairs[1:]))
        assert checked == 1


def test_zero_rmse_remains_visible_as_zero(tmp_path, monkeypatch):
    config = _tables(tmp_path, zero_rmse=True)
    seen = _capture(monkeypatch)
    plotting.plot_results(config, tmp_path)
    for family, fixed in (("training_sources", "nep"), ("model_types", "source_a")):
        curve = seen[_curve_name(family, fixed)]
        assert curve["y_scales"] == ["symlog"]
        assert any(x == 10 and y == 0 for xs, ys, _ in curve["lines"] for x, y in zip(xs, ys))


def test_unknown_seeds_are_explicitly_labelled_without_seed_aggregation(tmp_path, monkeypatch):
    config = _tables(tmp_path, unknown_seeds=True)
    seen = _capture(monkeypatch)
    result = plotting.plot_results(config, tmp_path)
    for family, fixed in (("training_sources", "nep"), ("model_types", "source_a")):
        curve = seen[_curve_name(family, fixed)]
        assert curve["line_styles"]
        assert any("unknown" in text.lower() for text in curve["legend_labels"])
    assert any("unknown" in str(row).lower() for row in result["warnings"])


def test_duplicate_models_at_same_size_and_seed_are_kept_as_individual_points(tmp_path, monkeypatch):
    config = _tables(tmp_path, duplicate_seed=True)
    seen = _capture(monkeypatch)
    result = plotting.plot_results(config, tmp_path)
    for family, fixed, varying in (("training_sources", "nep", "source_a"),
                                   ("model_types", "source_a", "nep")):
        curve = seen[_curve_name(family, fixed)]
        # The ambiguous N=10 point cannot be averaged into or connected along
        # either trajectory. Both measured values remain visible as markers.
        assert _points(curve, varying) == [(50., 3.6)]
        individual = sorted(tuple(point) for collection in curve["collections"]
                            for point in collection)
        np.testing.assert_allclose(individual, [(10., 3.2), (10., 4.2)])
    assert any("multiple models" in str(row).lower() for row in result["warnings"])
    panels = [row for row in _panel_rows(tmp_path) if row["model"] in
              {"nep_source_a_10_seed1", "nep_source_a_10_duplicate"}
              and row["property"] == "energy" and row["test_subset"] == "test_a"]
    assert len(panels) == 2 and len({row["row"] for row in panels}) == 2
    assert sorted(float(row["RMSE"]) for row in panels) == pytest.approx([3.2, 4.2])


def test_missing_test_subset_is_never_presented_as_complete(tmp_path, monkeypatch):
    config = _tables(tmp_path)
    _replace_values(tmp_path, lambda rows: [row for row in rows
        if not (row["model"] == "nep_source_a_10_seed1" and
                row["property"] == "energy" and row["test_subset"] == "test_a")])
    seen = _capture(monkeypatch)
    result = plotting.plot_results(config, tmp_path)
    records = [row for row in _panel_rows(tmp_path) if row["model"] == "nep_source_a_10_seed1"
               and row["property"] == "energy"]
    assert {row["test_subset"]: row["status"] for row in records} == {"test_a": "missing_data"}
    missing = records[0]
    assert len(_scatter_points(_panel(seen, missing))) == 0
    assert _panel(seen, missing)["text"]
    assert any("test_a" in str(item) for item in result["warnings"])


def _render_energy_grids(config, root, values):
    from mlip_compare_lib.parity_grid import render_parity_grids
    return render_parity_grids(config, root, values, save=plotting._save,
        synthetic=True, prefix="SYNTHETIC_", language="en", extra_formats=[],
        overlap_pairs=[], partial=False)


@pytest.mark.parametrize("problem, expected_status", [
    ("missing_component", "partial"), ("nonfinite", "invalid"),
    ("duplicate_component", "invalid"), ("reference_mismatch", "invalid"),
])
def test_grid_preserves_partial_and_invalid_panel_states(tmp_path, monkeypatch, problem, expected_status):
    config = _tables(tmp_path)
    config["test_sets"] = [config["test_sets"][0]]
    config["models"] = [model for model in config["models"] if model["type"] == "nep"]
    values = [row for row in plotting._rows(tmp_path / "04_data_tables" / "SYNTHETIC_prediction_values.csv", True)
              if row["model_type"] == "nep" and row["property"] == "energy"
              and row["test_subset"] == "test_a"]
    affected = next(row for row in values if row["model"] == "nep_source_a_10_seed1")
    if problem == "missing_component":
        values.remove(affected)
    elif problem == "nonfinite":
        affected["prediction"] = "nan"
    elif problem == "duplicate_component":
        values.append(dict(affected))
    else:
        affected["reference"] = "999"
    seen = _capture(monkeypatch)
    result = _render_energy_grids(config, tmp_path, values)
    records = _panel_rows(tmp_path)
    target = next(row for row in records if row["model"] == "nep_source_a_10_seed1")
    assert target["status"] == expected_status
    if target["figure"]:
        assert _panel(seen, target)["text"]
    else:
        assert not result["figures"]
    assert result["warnings"]
    if expected_status == "partial":
        assert int(target["n_values"]) == 1
        assert len(_scatter_points(_panel(seen, target))) == 1
    else:
        assert target["RMSE"] == ""
        if target["figure"]:
            assert len(_scatter_points(_panel(seen, target))) == 0


def test_grid_dense_components_are_not_sampled_or_counted_as_structures(tmp_path, monkeypatch):
    config = _tables(tmp_path)
    config["test_sets"] = [config["test_sets"][0]]
    config["models"] = [config["models"][0]]
    model = config["models"][0]
    # One structure with many components exercises the dense-cloud path without
    # permitting point thinning or mistaking component count for structure count.
    n_values = 20001
    values = [dict(model=model["id"], model_type=model["type"], method=model["method"],
                   N=model["N"], seed=model["seed"], test_subset="test_a", structure_id="s1",
                   property="forces", component=str(i), reference=str(i / 1000.),
                   prediction=str(i / 1000. + .25), units="eV/angstrom")
              for i in range(n_values)]
    seen = _capture(monkeypatch)
    _render_energy_grids(config, tmp_path, values)
    record, = _panel_rows(tmp_path)
    assert int(record["n_structs"]) == 1
    assert int(record["n_values"]) == n_values
    assert len(_scatter_points(_panel(seen, record))) == n_values
    assert float(record["RMSE"]) == pytest.approx(.25)


@pytest.mark.parametrize("n_types,n_sources", [(1, 1), (1, 3), (4, 1), (3, 4)])
def test_arbitrary_counts_locations_pagination_and_no_single_curves(tmp_path, monkeypatch, n_types, n_sources):
    types = tuple(f"potential_{i}" for i in range(n_types))
    sources = tuple(f"dataset_{i}" for i in range(n_sources))
    config = _tables(tmp_path, types=types, sources=sources, sizes=(7, 19, 31, 43, 89))
    seen = _capture(monkeypatch)
    result = plotting.plot_results(config, tmp_path)
    curves = [path for path in result["figures"] if "learning_" in Path(path).name]
    expected_curves = 4 * ((n_types if n_sources > 1 else 0) + (n_sources if n_types > 1 else 0))
    assert len(curves) == expected_curves
    grids = [path for path in result["figures"] if "parity_grid_" in Path(path).name]
    assert len(grids) == n_types * 4 * 2 * int(np.ceil(n_sources / 3))
    output = Path(config["output_root"])
    roots = {m["id"]: output / m["id"] for m in config["methods"]}
    common = output if n_sources > 1 else next(iter(roots.values()))
    for path in result["figures"]:
        path = Path(path)
        if "model_types" in path.parts:
            fixed = next(source for source in sources if plotting._filename(source) == path.parent.name)
            assert path.is_relative_to(roots[fixed] / "analysis" / "curves")
        else:
            category = "parity" if "parity_grid_" in path.name else "curves"
            assert path.is_relative_to(common / "analysis" / category)
        assert path.is_relative_to(output)
        assert all(not path.is_relative_to(Path(m["analysis_root"])) for m in config["methods"])
    for name, image in seen.items():
        if "learning_" in name:
            assert len(image["lines"]) >= 2
    records = _panel_rows(tmp_path)
    assert {row["method"] for row in records} == set(sources)
    assert {float(row["N"]) for row in records} == {7., 19., 31., 43., 89.}
    for typ in types:
        for prop in PROPS:
            selected = [row for row in records if row["model_type"] == typ and row["property"] == prop]
            assert len({(row["x_min"], row["x_max"], row["y_min"], row["y_max"]) for row in selected}) == 1
    assert all(len(image["panels"]) <= 12 for name, image in seen.items() if "parity_grid_" in name)


def test_real_png_pdf_resolution_index_and_input_preservation(tmp_path):
    from PIL import Image
    from mlip_compare_lib.provenance import figure_artifacts, sha256
    config = _tables(tmp_path, types=("potential",), sources=("dataset",), sizes=(13, 37))
    source = Path(config["methods"][0]["analysis_root"])
    original = source / "train.xyz"
    original.write_text("SYNTHETIC immutable training fixture\n", encoding="utf-8")
    before = sha256(original)
    config["methods"][0]["train_sets"] = [{"path": str(original), "N": 13}]
    result = plotting.plot_results(config, tmp_path)
    assert len(result["figures"]) == 4
    artifacts = figure_artifacts(config, tmp_path / "04_data_tables", synthetic=True)
    assert len(artifacts) == 8
    for filename in result["figures"]:
        path = Path(filename)
        assert path.is_relative_to(Path(config["output_root"]) / "dataset" / "analysis" / "parity")
        with Image.open(path) as image:
            assert min(image.info["dpi"]) >= 300
            assert image.width >= 3000 and image.height >= 1500
        assert path.with_suffix(".pdf").read_bytes().startswith(b"%PDF-")
    assert sha256(original) == before
    next_run = tmp_path / "fresh_output"
    _tables(next_run, types=("potential",), sources=("dataset",), sizes=(13, 37))
    repeat = plotting.plot_results(config, next_run)
    assert set(result["figures"]).isdisjoint(repeat["figures"])
    assert all(Path(path).is_file() for path in artifacts)


def test_output_roots_do_not_require_training_roots_and_protect_raw_inputs(tmp_path, monkeypatch):
    config = _tables(tmp_path)
    _capture(monkeypatch)
    for method in config["methods"]:
        method.pop("analysis_root")
    result = plotting.plot_results(config, tmp_path)
    assert all(Path(path).is_relative_to(Path(config["output_root"])) for path in result["figures"])
    source = tmp_path.parent / (tmp_path.name + "_sources") / "source_a"
    config["methods"][0]["train_sets"] = [{"path": str(source), "N": 10}]
    config["output_root"] = str(source)
    with pytest.raises(ValueError, match="write into an input"):
        plotting.plot_results(config, tmp_path)


def test_default_output_is_project_pic_and_explicit_override_is_preserved(tmp_path):
    from mlip_compare_lib.config import DEFAULT_OUTPUT_ROOT, resolve_paths, validate_config
    expected = Path(__file__).resolve().parents[1] / "pic"
    assert DEFAULT_OUTPUT_ROOT == expected
    config = {"methods": [], "test_sets": [], "models": []}
    assert resolve_paths(config, tmp_path)["output_root"] == str(expected)
    assert "output_root" not in config
    assert not any(error.startswith("output_root:") for error in validate_config(config))
    config["output_root"] = "custom_pic"
    assert resolve_paths(config, tmp_path)["output_root"] == str((tmp_path / "custom_pic").resolve())


def test_figure_index_rejects_paths_outside_pic(tmp_path):
    from mlip_compare_lib.provenance import figure_artifacts, sha256
    config = _tables(tmp_path)
    outside = Path(config["methods"][0]["analysis_root"]) / "analysis" / "SYNTHETIC_old.png"
    outside.parent.mkdir()
    outside.write_bytes(b"historical image fixture")
    _write_csv(tmp_path / "04_data_tables" / "SYNTHETIC_figure_index.csv",
               ["path", "sha256", "format"],
               [{"path": str(outside), "sha256": sha256(outside), "format": "png"}], True)
    with pytest.raises(ValueError, match="Unsafe external figure path"):
        figure_artifacts(config, tmp_path / "04_data_tables", synthetic=True)


def test_multiple_test_sets_rejected_without_outputs(tmp_path, monkeypatch):
    config = _tables(tmp_path)
    config["test_sets"].append({"id": "second"})
    seen = _capture(monkeypatch)
    with pytest.raises(ValueError, match="exactly one"):
        plotting.plot_results(config, tmp_path)
    assert not seen
