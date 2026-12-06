import json
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unified_runner


def test_md_inputs_override_parameter_paths(tmp_path):
    params = tmp_path / "md.json"
    params.write_text(json.dumps({
        "structure": {"file": "old.xyz"},
        "model": {"family": "local", "path": "old.model", "trusted": True},
        "runtime": {"output_root": "old-runs"},
        "run": {"mode": "md", "steps": 3},
    }), encoding="utf-8")
    task = tmp_path / "INPUT"
    task.write_text(yaml.safe_dump({
        "skill": "mace-wsl-md", "parameters": "md.json",
        "inputs": {"structure": "new.xyz", "model": "new.model"}, "output": "results",
    }), encoding="utf-8")
    _, _, _, _, _, contents, output = unified_runner.prepare(task, "mace-wsl-md")
    config = json.loads(contents)
    assert config["structure"]["file"] == str(tmp_path / "new.xyz")
    assert config["model"]["path"] == str(tmp_path / "new.model")
    assert config["run"]["steps"] == 3
    assert output == tmp_path / "results"


def test_finetune_paths_are_task_relative_and_settings_preserved(tmp_path):
    (tmp_path / "parameters.yaml").write_text(
        "model: {trusted: true}\ndata: {}\nruntime: {}\ntraining: {max_num_epochs: 7}\n",
        encoding="utf-8")
    task = tmp_path / "INPUT"
    task.write_text(yaml.safe_dump({
        "skill": "mace_Fine-tuning_omat", "parameters": "parameters.yaml",
        "inputs": {"model": "base.model", "train": "train.xyz"}, "output": "runs",
    }), encoding="utf-8")
    _, _, _, _, _, contents, output = unified_runner.prepare(task, "mace_Fine-tuning_omat")
    config = yaml.safe_load(contents)
    assert config["model"]["file"] == str(tmp_path / "base.model")
    assert config["data"]["train"] == str(tmp_path / "train.xyz")
    assert config["training"]["max_num_epochs"] == 7
    assert output == tmp_path / "runs"


def test_rejects_extra_input_fields(tmp_path):
    (tmp_path / "params.json").write_text("{}", encoding="utf-8")
    task = tmp_path / "INPUT"
    task.write_text("skill: mace-wsl-md\nparameters: params.json\ninputs: {}\nextra: ignored\n")
    with pytest.raises(ValueError, match="extra"):
        unified_runner.prepare(task, "mace-wsl-md")
