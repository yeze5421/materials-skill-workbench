"""A failed selfcheck excludes only that model and remains visible everywhere."""
import csv
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import yaml
from ase.io import read, write
from PIL import Image

from test_cli import synthetic_config
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "scripts"))
from mlip_compare_lib import prediction


def test_partial_models_are_never_predicted_but_are_reported(tmp_path, monkeypatch):
    config_file, inputs = synthetic_config(tmp_path)
    frames = read(inputs / "train.xyz", index=":")
    for frame in frames:
        frame.positions += np.array([1.0, 2.0, 3.0])
    write(inputs / "train.xyz", frames, format="extxyz")
    cfg = yaml.safe_load(config_file.read_text())
    cfg["analysis"]["selfcheck"] = {"stress_atol": 1e-8, "force_atol": 1e-6, "rtol": 1e-5}
    model = cfg["models"][0]
    model["backend"] = "synthetic_harmonic"
    Path(model["file"]).write_text(json.dumps({"spring_constant": 1.0, "energy_offset": 0.0}))
    bad_file = inputs / "SYNTHETIC_bad.json"
    bad_file.write_text("{}")
    cfg["models"].append({"id": "will_fail", "type": "custom", "method": "m", "N": 5,
                          "seed": 1, "file": str(bad_file), "backend": "custom"})
    config_file.write_text(yaml.safe_dump(cfg))
    spec = importlib.util.spec_from_file_location("partial_cli_test", BASE / "scripts" / "mlip_compare.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    original_construct = prediction._construct_adapter
    constructed = []
    def tracked(model, workdir, config):
        constructed.append(model["id"])
        return original_construct(model, workdir, config)
    monkeypatch.setattr(prediction, "_construct_adapter", tracked)
    result = cli.main(["all", "--config", str(config_file), "--execute"])
    assert result == 1  # Partial output must never be reported as full success.
    runs = list((tmp_path / "results" / "SYNTHETIC").iterdir())
    assert len(runs) == 1
    run = runs[0]
    selfcheck = json.loads((run / "SYNTHETIC_selfcheck.json").read_text())
    report = json.loads((run / "SYNTHETIC_prediction_report.json").read_text())
    manifest = json.loads((run / "SYNTHETIC_manifest.json").read_text())
    assert selfcheck["status"] == "partial" and selfcheck["passed_models"] == 1
    assert report["status"] == "partial" and report["skipped_models"][0]["model_id"] == "will_fail"
    assert constructed.count("will_fail") == 1  # selfcheck only; never prediction
    assert {x["model_id"] for x in report["outputs"]} == {"m5"}
    assert manifest["stage_status"] == "partial"
    with (run / "04_data_tables" / "SYNTHETIC_failed_predictions.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert any(row["SYNTHETIC_model"] == "will_fail" and row["SYNTHETIC_stage"] == "selfcheck" for row in rows)
    assert "PARTIAL" in (run / "SYNTHETIC_README_report.md").read_text()
    pictures = [Path(path) for path in manifest["external_artifacts"] if path.endswith(".png")]
    assert pictures and all("PARTIAL" in Image.open(path).info.get("Title", "") for path in pictures)
    normalized = __import__("mlip_compare_lib.config", fromlist=["load_config"]).load_config(config_file, check_paths=True)
    paths = prediction.verify_prediction_run(normalized, config_file, run, run, run)
    assert len(paths) == 1
    report["skipped_models"] = []
    (run / "SYNTHETIC_prediction_report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Skipped models"):
        prediction.verify_prediction_run(normalized, config_file, run, run, run)


def test_no_successful_models_cannot_reach_prediction():
    config = {"models": [{"id": "failed"}], "analysis": {}}
    record = {"validation_key": "v", "config_key": prediction._config_key(config), "status": "failed",
              "models": [{"model_id": "failed", "status": "failed", "error": "no backend"}]}
    with pytest.raises(ValueError, match="no models passed"):
        prediction._selfcheck_partition(config, record, "v")
