"""The numerical all pipeline preserves validation and partial-result rules."""
import csv
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import yaml
from ase.io import read, write

from test_cli import synthetic_config


BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "scripts"))


def _cli():
    spec = importlib.util.spec_from_file_location("no_plot_cli_test", BASE / "scripts/mlip_compare.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _config(tmp_path, *, overlap=False, partial=False):
    config_path, inputs = synthetic_config(tmp_path, overlapping=overlap)
    if not overlap:
        frames = read(inputs / "train.xyz", index=":")
        for frame in frames:
            frame.positions += np.array([1.0, 2.0, 3.0])
        write(inputs / "train.xyz", frames, format="extxyz")
    config = yaml.safe_load(config_path.read_text())
    config["analysis"]["selfcheck"] = {"stress_atol": 1e-8, "force_atol": 1e-6, "rtol": 1e-5}
    config["models"][0]["backend"] = "synthetic_harmonic"
    Path(config["models"][0]["file"]).write_text(json.dumps({"spring_constant": 1.0, "energy_offset": 0.0}))
    if partial:
        bad_file = inputs / "SYNTHETIC_unavailable_model.json"
        bad_file.write_text("{}")
        config["models"].append({"id": "will_fail", "type": "custom", "method": "m", "N": 5,
                                 "seed": None, "file": str(bad_file), "backend": "custom"})
    config_path.write_text(yaml.safe_dump(config))
    return config_path, inputs


def _run(tmp_path):
    runs = list((tmp_path / "results/SYNTHETIC").iterdir())
    assert len(runs) == 1
    return runs[0]


def _assert_no_figures(tmp_path, run):
    assert not list(tmp_path.rglob("analysis"))
    for extension in ("png", "pdf", "svg"):
        assert not list(tmp_path.rglob("*." + extension))
    assert not (run / "04_data_tables/SYNTHETIC_figure_index.csv").exists()
    manifest = json.loads((run / "SYNTHETIC_manifest.json").read_text())
    assert manifest["external_artifacts"] == {}


def test_all_no_plots_runs_numerical_pipeline_and_report(tmp_path, monkeypatch, capsys):
    config, inputs = _config(tmp_path)
    before = {path.name: path.read_bytes() for path in inputs.iterdir()}
    from mlip_compare_lib import plotting

    def unexpected_plot(*args, **kwargs):
        raise AssertionError("The no-plots pipeline must not call the plotter")

    monkeypatch.setattr(plotting, "plot_results", unexpected_plot)
    cli = _cli()
    # Selecting no plots must not turn the original preview into execution.
    assert cli.main(["all", "--config", str(config), "--no-plots"]) == 0
    assert not (tmp_path / "results").exists()
    assert cli.main(["all", "--config", str(config), "--no-plots", "--execute"]) == 0
    run = _run(tmp_path)
    tables = run / "04_data_tables"
    for name in ("validation.json", "metrics.csv", "prediction_values.csv", "failed_predictions.csv"):
        assert (tables / ("SYNTHETIC_" + name)).is_file()
    assert list((run / "predictions").glob("*.npz"))
    selfcheck = json.loads((run / "SYNTHETIC_selfcheck.json").read_text())
    prediction = json.loads((run / "SYNTHETIC_prediction_report.json").read_text())
    manifest = json.loads((run / "SYNTHETIC_manifest.json").read_text())
    assert selfcheck["status"] == "passed"
    assert prediction["status"] == "complete"
    assert manifest["stage_status"] == "success" and manifest["last_stage"] == "all"
    assert (run / "SYNTHETIC_README_report.md").is_file()
    assert "Plots skipped" in capsys.readouterr().out
    _assert_no_figures(tmp_path, run)
    assert before == {path.name: path.read_bytes() for path in inputs.iterdir()}


def test_all_no_plots_still_blocks_overlapping_training_data(tmp_path):
    config, _ = _config(tmp_path, overlap=True)
    assert _cli().main(["all", "--config", str(config), "--no-plots", "--execute"]) == 1
    run = _run(tmp_path)
    manifest = json.loads((run / "SYNTHETIC_manifest.json").read_text())
    validation = json.loads((run / "04_data_tables/SYNTHETIC_validation.json").read_text())
    assert manifest["validation_status"] == "failed"
    assert manifest["stage_status"] != "success"
    assert validation["leakage"]["exact"]
    assert not (run / "predictions").exists()
    assert not (run / "SYNTHETIC_README_report.md").exists()
    _assert_no_figures(tmp_path, run)


def test_all_no_plots_reports_partial_without_predicting_failed_model(tmp_path, monkeypatch):
    config, _ = _config(tmp_path, partial=True)
    from mlip_compare_lib import prediction
    construct = prediction._construct_adapter
    attempts = []

    def tracked(model, workdir, current_config):
        attempts.append(model["id"])
        return construct(model, workdir, current_config)

    monkeypatch.setattr(prediction, "_construct_adapter", tracked)
    assert _cli().main(["all", "--config", str(config), "--no-plots", "--execute"]) == 1
    run = _run(tmp_path)
    assert attempts.count("will_fail") == 1  # Attempted at selfcheck only.
    manifest = json.loads((run / "SYNTHETIC_manifest.json").read_text())
    prediction_report = json.loads((run / "SYNTHETIC_prediction_report.json").read_text())
    assert manifest["stage_status"] == "partial"
    assert prediction_report["status"] == "partial"
    assert {item["model_id"] for item in prediction_report["outputs"]} == {"m5"}
    assert "PARTIAL" in (run / "SYNTHETIC_README_report.md").read_text()
    with (run / "04_data_tables/SYNTHETIC_failed_predictions.csv").open() as handle:
        failures = list(csv.DictReader(handle))
    assert any(row["SYNTHETIC_model"] == "will_fail" and row["SYNTHETIC_stage"] == "selfcheck"
               for row in failures)
    _assert_no_figures(tmp_path, run)


def test_no_plots_is_only_an_all_option():
    with pytest.raises(SystemExit) as error:
        _cli().parser_for_cli().parse_args(["predict", "--config", "unused.yaml", "--no-plots"])
    assert error.value.code == 2
