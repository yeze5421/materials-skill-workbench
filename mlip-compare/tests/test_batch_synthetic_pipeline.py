"""Two isolated synthetic groups exercise the real child-process pipeline."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml
from ase.io import read, write

from test_no_plot_pipeline import _config


PROJECT = Path(__file__).resolve().parents[1]


def test_batch_real_synthetic_core_processes_keep_groups_separate(tmp_path):
    groups = []
    protected = []
    for index, identifier in enumerate(("first_group", "second_group")):
        parent = tmp_path / ("source " + str(index))
        parent.mkdir()
        config_file, inputs = _config(parent)
        if index:
            test = read(inputs / "test.xyz")
            test.positions[1, 0] = 4.5
            test.info["source_dir"] = "second_group_test"
            write(inputs / "test.xyz", test, format="extxyz")
        config = yaml.safe_load(config_file.read_text())
        if not index:
            variant_file = inputs / "SYNTHETIC_model_variant.json"
            variant_file.write_text(json.dumps({"spring_constant": 1.5, "energy_offset": 0.0}))
            config["models"].append({**config["models"][0], "id": "m5_variant", "file": str(variant_file)})
        # IDs intentionally repeat across groups. Paths are relative to the
        # original batch file, not the later persistent derived YAML files.
        for test in config["test_sets"]:
            test["path"] = Path(test["path"]).relative_to(tmp_path).as_posix()
        for method in config["methods"]:
            for training in method["train_sets"]:
                training["path"] = Path(training["path"]).relative_to(tmp_path).as_posix()
        for model in config["models"]:
            model["file"] = Path(model["file"]).relative_to(tmp_path).as_posix()
        config.pop("output_root")
        groups.append({"id": identifier, **config})
        protected.extend(path for path in inputs.iterdir() if path.is_file())
        protected.append(config_file)
    batch = tmp_path / "compare.yaml"
    batch.write_text(yaml.safe_dump({"output_root": "batch comparisons",
                                    "continue_on_error": True, "groups": groups}))
    protected.append(batch)
    before = {path: path.read_bytes() for path in protected}
    cwd = tmp_path / "unrelated working directory"
    cwd.mkdir()
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith("SLURM_")}
    environment.update(PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
    result = subprocess.run([sys.executable, str(PROJECT / "scripts/run_compare_job.py"),
                             "--config", str(batch), "--execute"],
                            cwd=cwd, env=environment, text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    summary_files = list((tmp_path / "batch comparisons/SYNTHETIC").glob(
        "SYNTHETIC_*_batch_*/SYNTHETIC_batch_summary.json"))
    assert len(summary_files) == 1
    summary_file = summary_files[0]
    batch_root = summary_file.parent
    summary = json.loads(summary_file.read_text())
    assert summary["status"] == "success" and summary["sequential"] is True
    assert len(summary["groups"]) == 2
    assert Path(summary["source_snapshot"]).read_bytes() == before[batch]
    assert summary["source_sha256"] == hashlib.sha256(before[batch]).hexdigest()
    with (batch_root / "SYNTHETIC_batch_summary.csv").open() as handle:
        assert {row["group_id"] for row in csv.DictReader(handle)} == {"first_group", "second_group"}
    assert (batch_root / "SYNTHETIC_README_batch.md").is_file()
    tests, predictions = [], {}
    for row in summary["groups"]:
        assert row["status"] == "success" and row["return_code"] == 0
        output = Path(row["run_directory"])
        assert output.is_relative_to(batch_root / "groups" / row["group_id"])
        assert Path(row["report"]).is_file() and Path(row["log"]).is_file()
        group_file = Path(row["group_config"])
        assert hashlib.sha256(group_file.read_bytes()).hexdigest() == row["group_config_sha256"]
        derived = yaml.safe_load(group_file.read_text())
        assert derived["analysis"]["synthetic"] is True
        assert derived["batch_origin"]["group_id"] == row["group_id"]
        assert derived["batch_origin"]["source_sha256"] == summary["source_sha256"]
        assert Path(derived["test_sets"][0]["path"]).is_absolute()
        assert Path(derived["models"][0]["file"]).is_absolute()
        assert derived["models"][0]["id"] == "m5"
        tests.append(derived["test_sets"][0]["path"])
        tables = output / "04_data_tables"
        validation = json.loads((tables / "SYNTHETIC_validation.json").read_text())
        check = json.loads((output / "SYNTHETIC_selfcheck.json").read_text())
        prediction = json.loads((output / "SYNTHETIC_prediction_report.json").read_text())
        manifest = json.loads((output / "SYNTHETIC_manifest.json").read_text())
        assert not validation["blocking_errors"]
        assert check["status"] == "passed"
        assert prediction["status"] == "complete"
        assert manifest["stage_status"] == "success" and manifest["last_stage"] == "all"
        assert manifest["external_artifacts"] == {}
        assert (tables / "SYNTHETIC_metrics.csv").is_file()
        assert (tables / "SYNTHETIC_prediction_values.csv").is_file()
        expected_models = {"m5", "m5_variant"} if row["group_id"] == "first_group" else {"m5"}
        assert {item["model_id"] for item in prediction["outputs"]} == expected_models
        assert len(prediction["outputs"]) == len(expected_models)
        assert len(list((output / "predictions").glob("*.npz"))) == len(expected_models)
        predictions[row["group_id"]] = {}
        for predicted in prediction["outputs"]:
            # Every model in this group uses its one declared test; no group
            # adopts another group's test despite the deliberately reused ID.
            assert predicted["test_id"] == "t" and predicted["successful"] == 1
            with np.load(predicted["file"], allow_pickle=False) as cache:
                predictions[row["group_id"]][predicted["model_id"]] = float(cache["predicted_energy"][0])
    assert len(set(tests)) == 2
    np.testing.assert_allclose(predictions["first_group"]["m5"], 4.5)
    np.testing.assert_allclose(predictions["first_group"]["m5_variant"], 6.75)
    np.testing.assert_allclose(predictions["second_group"]["m5"], 10.125)
    assert before == {path: path.read_bytes() for path in protected}
    assert not list(tmp_path.rglob("analysis"))
    for extension in ("png", "pdf", "svg"):
        assert not list(tmp_path.rglob("*." + extension))
