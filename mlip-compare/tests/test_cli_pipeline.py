"""Synthetic integration test exercises the actual all command, without models."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from test_cli import synthetic_config
from test_adapters import Harmonic

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "scripts"))
from mlip_compare_lib import prediction


def test_all_preview_does_not_run_and_full_synthetic_pipeline(tmp_path, monkeypatch):
    config_path, inputs = synthetic_config(tmp_path)
    from ase.io import read, write
    training_frames = read(inputs / "train.xyz", index=":")
    for frame in training_frames: frame.positions += np.array([1.0, 2.0, 3.0])
    write(inputs / "train.xyz", training_frames, format="extxyz")
    import yaml
    cfg = yaml.safe_load(config_path.read_text())
    cfg["analysis"]["selfcheck"] = {"stress_atol": 1e-8, "force_atol": 1e-6, "rtol": 1e-5}
    cfg["models"][0]["backend"] = "synthetic_harmonic"
    Path(cfg["models"][0]["file"]).write_text(json.dumps({"spring_constant": 1.0, "energy_offset": 0.0}))
    config_path.write_text(yaml.safe_dump(cfg))
    original = {p.name: p.read_bytes() for p in inputs.iterdir()}
    module_file = BASE / "scripts" / "mlip_compare.py"
    spec = importlib.util.spec_from_file_location("mlip_compare_cli_test", module_file)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    assert cli.main(["all", "--config", str(config_path)]) == 0
    assert not (tmp_path / "results").exists()
    assert cli.main(["all", "--config", str(config_path), "--execute"]) == 0
    runs = list((tmp_path / "results" / "SYNTHETIC").iterdir())
    assert len(runs) == 1
    root = runs[0]
    assert (root / "SYNTHETIC_manifest.json").is_file()
    assert (root / "SYNTHETIC_OPEN_QUESTIONS.md").is_file()
    assert (root / "SYNTHETIC_README_report.md").is_file()
    assert json.loads((root / "SYNTHETIC_prediction_report.json").read_text())["status"] == "complete"
    assert (root / "04_data_tables").is_dir()
    external = json.loads((root / "SYNTHETIC_manifest.json").read_text())["external_artifacts"]
    assert external and all(Path(path).is_file() for path in external)
    assert not list(root.rglob("*.png"))
    assert original == {p.name: p.read_bytes() for p in inputs.iterdir() if p.is_file()}


def test_individual_stages_preserve_provenance_and_refuse_modified_results(tmp_path, monkeypatch):
    import yaml
    config_path, inputs = synthetic_config(tmp_path)
    from ase.io import read, write
    training_frames = read(inputs / "train.xyz", index=":")
    for frame in training_frames: frame.positions += np.array([1.0, 2.0, 3.0])
    write(inputs / "train.xyz", training_frames, format="extxyz")
    cfg = yaml.safe_load(config_path.read_text())
    cfg["analysis"]["selfcheck"] = {"stress_atol": 1e-8, "force_atol": 1e-6, "rtol": 1e-5}
    cfg["models"][0]["backend"] = "synthetic_harmonic"
    Path(cfg["models"][0]["file"]).write_text(json.dumps({"spring_constant": 1.0, "energy_offset": 0.0}))
    config_path.write_text(yaml.safe_dump(cfg))
    spec = importlib.util.spec_from_file_location("mlip_compare_cli_stages_test", BASE / "scripts" / "mlip_compare.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    output = tmp_path / "results" / "SYNTHETIC"
    def stage(name, *arguments):
        before = set(output.iterdir()) if output.exists() else set()
        rc = cli.main([name, "--config", str(config_path), *map(str, arguments)])
        created = set(output.iterdir()) - before
        assert rc == 0 and len(created) == 1, (name, rc, created)
        run = created.pop()
        meta = json.loads((run / "SYNTHETIC_manifest.json").read_text())
        assert meta["stage_status"] == "success" and meta["input_files"] and meta["artifacts"]
        return run
    validation = stage("validate")
    selfcheck = stage("selfcheck", "--validation-run", validation)
    predicted = stage("predict", "--validation-run", validation, "--selfcheck-run", selfcheck)
    evaluated = stage("evaluate", "--input-run", predicted, "--validation-run", validation, "--selfcheck-run", selfcheck)
    plotted = stage("plot", "--input-run", evaluated)
    assert (plotted / "04_data_tables" / "SYNTHETIC_virial_metrics.csv").is_file()
    external = json.loads((plotted / "SYNTHETIC_manifest.json").read_text())["external_artifacts"]
    assert any("_virial_" in path and path.endswith(".png") for path in external)
    assert (plotted / "04_data_tables" / "SYNTHETIC_parity_grid_panels.csv").is_file()
    reported = stage("report", "--input-run", plotted, "--validation-run", validation)
    assert (reported / "SYNTHETIC_README_report.md").is_file()
    assert (reported / "04_data_tables" / "SYNTHETIC_validation.json").is_file()
    evaluated_manifest = evaluated / "SYNTHETIC_manifest.json"
    meta = json.loads(evaluated_manifest.read_text())
    meta["stage_status"] = "partial"
    evaluated_manifest.write_text(json.dumps(meta))
    before = set(output.iterdir())
    assert cli.main(["plot", "--config", str(config_path), "--input-run", str(evaluated)]) == 1
    partial_plot, = set(output.iterdir()) - before
    assert json.loads((partial_plot / "SYNTHETIC_manifest.json").read_text())["stage_status"] == "partial"
    before = set(output.iterdir())
    assert cli.main(["report", "--config", str(config_path), "--input-run", str(partial_plot), "--validation-run", str(validation)]) == 1
    partial_report, = set(output.iterdir()) - before
    assert json.loads((partial_report / "SYNTHETIC_manifest.json").read_text())["stage_status"] == "partial"
    with (evaluated / "04_data_tables" / "SYNTHETIC_metrics.csv").open("a") as f:
        f.write("tampered")
    assert cli.main(["plot", "--config", str(config_path), "--input-run", str(evaluated)]) == 2
