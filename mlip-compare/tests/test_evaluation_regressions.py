"""Regression tests for scientific pitfalls in evaluation/plotting."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mlip_compare_lib.evaluation import evaluate, write_evaluation, summarize_seed_rows
from mlip_compare_lib import plotting


def _cache(path, model, test, flip_stress=False):
    ref_s = np.arange(18, dtype=float).reshape(3, 6) / 10
    meta = dict(model_id=model["id"], test_id=test, synthetic=True, failed=[],
                method=model.get("method"), N=model.get("N"), seed=model.get("seed"), type=model["type"],
                energy_unit="eV", force_unit="eV/angstrom", stress_unit="eV/angstrom^3",
                stress_sign="tensile_positive", stress_order="xx yy zz yz xz xy")
    np.savez_compressed(path, ids=np.array(["s1", "s2", "s3"]), numbers_counts=np.array([2, 2, 2]),
                        metadata_json=np.array(json.dumps(meta)),
                        reference_energy=np.array([1., 2., 3.]), predicted_energy=np.array([1.1, 2.1, 3.1]),
                        reference_forces=np.arange(18.).reshape(6, 3),
                        predicted_forces=np.arange(18.).reshape(6, 3) + .1,
                        reference_stress=ref_s, predicted_stress=-ref_s if flip_stress else ref_s + .01)


def _config(models):
    return {"analysis": {"synthetic": True, "bootstrap": {"n_resamples": 5, "seed": 1, "unit": "structure"}},
            "models": models, "methods": [{"id": "m", "label": "SYNTHETIC m", "color": "auto"}],
            "test_sets": [{"id": "test", "label": "SYNTHETIC test", "kind": "external"}]}


def test_stress_sign_is_only_diagnostic(tmp_path):
    model = {"id": "model", "type": "mace", "method": "m", "N": 10, "seed": 1}
    path = tmp_path / "SYNTHETIC_predict.npz"
    _cache(path, model, "test", flip_stress=True)
    result = evaluate(_config([model]), [path])
    diag = result["stress_sign_diagnostics"][0]
    assert diag["flagged"] is True and diag["flipped_R2"] == pytest.approx(1)
    row = next(r for r in result["metrics"] if r["property"] == "stress" and r["test_subset"] == "test")
    assert row["R2"] == diag["R2"] and row["R2"] < 0
    assert any(v["prediction"] < 0 for v in result["prediction_values"] if v["property"] == "stress")


def test_zeroshot_and_ambiguous_models_do_not_crash_or_merge(tmp_path, monkeypatch):
    models = [{"id": "first", "type": "mace", "method": "m", "N": 10, "seed": 1},
              {"id": "duplicate", "type": "mace", "method": "m", "N": 10, "seed": 1},
              {"id": "zero", "type": "mace_mp0_zeroshot", "method": None, "N": None, "seed": None}]
    config = _config(models)
    source = tmp_path / "training_source"
    source.mkdir()
    config["methods"][0]["analysis_root"] = str(source.resolve())
    caches = []
    for model in models:
        path = tmp_path / ("SYNTHETIC_" + model["id"] + ".npz")
        _cache(path, model, "test")
        caches.append(path)
    root = tmp_path / "SYNTHETIC_output"
    write_evaluation(config, caches, root)
    monkeypatch.setattr(plotting, "_save", lambda fig, path, synthetic, language, extra_formats, *args: plotting.plt.close(fig))
    figures = plotting.plot_results(config, root)
    reasons = [x["reason"] for x in figures["warnings"]]
    assert any("multiple models share size and seed" in x for x in reasons)
    assert any("unknown or duplicate seeds" in x for x in reasons)
    assert any("no training size" in x for x in reasons)


def test_real_prediction_provenance_required(tmp_path):
    config = _config([])
    config["analysis"]["synthetic"] = False
    with pytest.raises(ValueError, match="provenance context"):
        evaluate(config, [])


def test_optional_vector_exports_never_overwrite(tmp_path):
    fig, ax = plotting.plt.subplots()
    ax.plot([0, 1], [0, 1])
    fig.suptitle("SYNTHETIC vector output")
    target = tmp_path / "SYNTHETIC_chart.png"
    plotting._save(fig, target, True, "en", ["svg", "pdf"])
    assert target.is_file() and target.with_suffix(".svg").is_file() and target.with_suffix(".pdf").is_file()
    fig, ax = plotting.plt.subplots()
    fig.suptitle("SYNTHETIC vector output")
    with pytest.raises(FileExistsError):
        plotting._save(fig, target, True, "en", [])
    plotting.plt.close(fig)


def test_chinese_localization_preserves_user_identifiers(tmp_path, monkeypatch):
    fig, ax = plotting.plt.subplots()
    fig.suptitle("SYNTHETIC — Learning curve | energy_source | stress_method")
    ax.set_xticks([0], ["energy_source"])
    ax.set_xlabel("Training + validation structures N")
    monkeypatch.setattr(fig, "savefig", lambda *a, **k: None)
    plotting._save(fig, tmp_path / "SYNTHETIC_localized.png", True, "zh", [])
    assert fig._suptitle.get_text() == "SYNTHETIC — 学习曲线 | energy_source | stress_method"
    assert ax.get_xticklabels()[0].get_text() == "energy_source"
    assert ax.get_xlabel() == "训练及验证结构数 N"


def test_seed_summaries_cover_metrics_and_preserve_undefined():
    base = {"model_type": "mace", "method": "m", "N": 10, "test_subset": "t",
            "property": "energy", "MAE": 1., "max_err": 2., "mean_err": .5,
            "test_std": 1., "rmse_over_std": 1., "offset_corrected_RMSE": .8}
    rows = [dict(base, seed=1, RMSE=1., R2=.1), dict(base, seed=2, RMSE=2., R2=.2),
            dict(base, seed=3, RMSE=3., R2=.3)]
    results = {item["metric"]: item for item in summarize_seed_rows(rows)}
    assert results["RMSE"]["mean"] == pytest.approx(2.)
    assert results["RMSE"]["min"] == 1. and results["RMSE"]["max"] == 3.
    assert results["RMSE"]["std"] == pytest.approx(1.)
    assert results["R2"]["mean"] == pytest.approx(.2)
    assert results["R2"]["std"] is not None
    only_two = {item["metric"]: item for item in summarize_seed_rows(rows[:2])}
    assert only_two["R2"]["std"] is None and only_two["R2"]["insufficient_seeds"]
    rows[1]["R2"] = None
    rows.append(dict(base, seed=None, RMSE=100., R2=.9))
    missing = {item["metric"]: item for item in summarize_seed_rows(rows)}
    assert missing["R2"]["mean"] is None and missing["R2"]["n_undefined"] == 1
    assert missing["R2"]["n_unknown"] == 1 and "undefined" in missing["R2"]["reason"]
    assert missing["RMSE"]["mean"] == pytest.approx(2.) and "unknown" in missing["RMSE"]["reason"]

