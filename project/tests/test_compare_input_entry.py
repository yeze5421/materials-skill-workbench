import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import catalog
import compare_context as context


def task(tmp_path):
    parameter = tmp_path / "compare.yaml"
    parameter.write_text("device: cpu\nmodels: [{trusted: true}]\n")
    entry = tmp_path / "INPUT"
    entry.write_text(yaml.safe_dump({"skill": "mlip-compare", "parameters": "compare.yaml",
                                   "inputs": {"model": "model.model", "test_set": "test.xyz"},
                                   "output": "results"}))
    return entry, parameter


def test_discovers_input_once_instead_of_its_parameters(tmp_path):
    entry, parameter = task(tmp_path)
    assert context._configs(tmp_path) == [entry]
    assert context._candidates(tmp_path, False, entry) == [entry]
    assert context.task_config(parameter) == entry


@pytest.mark.parametrize("raw", ["model: other.model\ntest_set: other.xyz\n",
                                 "test_sets: []\nmodels: []\n", "skill: pipeline\ninputs: {}\n"])
def test_explicit_task_never_redirected(tmp_path, raw):
    entry, parameter = task(tmp_path)
    parameter.write_text(raw)
    assert context.task_config(parameter) == parameter


def test_unrelated_or_invalid_input_does_not_redirect(tmp_path):
    entry, parameter = task(tmp_path)
    cfg = yaml.safe_load(entry.read_text())
    cfg["parameters"] = "other.yaml"
    entry.write_text(yaml.safe_dump(cfg))
    assert context.task_config(parameter) == parameter
    entry.write_text("bad: [yaml")
    assert context.task_config(parameter) == parameter


@pytest.mark.parametrize("selection", [None, "INPUT", "compare.yaml"])
def test_context_supports_folder_input_and_parameter(tmp_path, monkeypatch, selection):
    entry, parameter = task(tmp_path)
    cfg = {"models": [{"id": "mc", "file": "model.model"}],
           "test_sets": [{"id": "test", "path": "test.xyz"}]}
    seen = []
    def eligible(path, models):
        seen.append(path)
        return cfg
    monkeypatch.setattr(context, "_eligible", eligible)
    monkeypatch.setattr(context, "_history", lambda *a: None)
    result = context.discover(tmp_path if selection is None else tmp_path / selection)
    assert result["status"] == "ready"
    assert result["options"][0]["config"] == str(entry)
    assert seen == [entry]


def test_launcher_uses_bound_input_without_running_it(tmp_path):
    entry, parameter = task(tmp_path)
    argv = catalog._compare_command("python", Path("run_compare_job.py"), tmp_path,
                                    "execute", {"config": "compare.yaml", "plots": "否"})
    assert argv[argv.index("--config") + 1] == str(entry)
    assert argv[-1] == "--execute"


def test_launcher_keeps_full_legacy_config(tmp_path):
    entry, parameter = task(tmp_path)
    parameter.write_text("test_sets: []\nmodels: []\nmethods: []\n")
    argv = catalog._compare_command("python", Path("run_compare_job.py"), tmp_path,
                                    "check", {"config": "compare.yaml", "plots": "否"})
    assert argv[argv.index("--config") + 1] == str(parameter)
