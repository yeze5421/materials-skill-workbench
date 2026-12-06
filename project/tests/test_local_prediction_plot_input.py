"""Workdir INPUT picker drafts, file references and review-before-save."""
from pathlib import Path
import sys

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fileops import ConflictError
from input_agent import fit
from input_writer import input_refs, local_draft
from input_writer_store import save


@pytest.fixture
def skills():
    root = Path(__file__).resolve().parents[2]
    return [
        {"id": skill, "name": skill, "path": str(root / skill), "kind": "runnable",
         "actions": [{"id": action}]}
        for skill, action in (("mlip-compare", "execute"), ("pipeline", "run"))
    ]


def plot_task():
    return {"skill": "pipeline", "inputs": {"models": [
        {"name": "手动 CSV", "file": "old.csv"},
        {"name": "修正模型", "run": "new_run", "model_id": "m1", "test_id": "test"},
    ]}, "output": "./figures"}


def test_plot_draft_only_writes_on_save(tmp_path, skills):
    task = plot_task()
    (tmp_path / "old.csv").write_text("structure_id,property,component,reference,prediction,units\n")
    (tmp_path / "new_run").mkdir()
    draft = local_draft(tmp_path, skills, task)
    assert yaml.safe_load(draft["content"]) == task
    assert not draft["existing"] and draft["base_hash"] is None
    assert not (tmp_path / "INPUT").exists() and not (tmp_path / "figures").exists()
    save(tmp_path, {"skill": "pipeline", "content": draft["content"], "base_hash": None}, skills)
    assert yaml.safe_load((tmp_path / "INPUT").read_text()) == task
    assert not (tmp_path / "figures").exists()


def test_save_checks_consent_and_original_revision(tmp_path, skills):
    path = tmp_path / "INPUT"
    path.write_text("first version\n")
    draft = local_draft(tmp_path, skills, plot_task())
    assert draft["existing"] and draft["base_hash"]
    payload = {k: draft[k] for k in ("skill", "content", "base_hash")}
    with pytest.raises(ConflictError):
        save(tmp_path, payload, skills)
    assert path.read_text() == "first version\n"
    path.write_text("another editor saved\n")
    with pytest.raises(ConflictError):
        save(tmp_path, {**payload, "replace": True}, skills)
    assert path.read_text() == "another editor saved\n"


def test_plot_cannot_choose_both_a_file_and_a_run(tmp_path, skills):
    task = plot_task()
    task["inputs"]["models"][0]["run"] = "other"
    with pytest.raises(ValueError):
        local_draft(tmp_path, skills, task)
    assert not (tmp_path / "INPUT").exists()


def test_both_skills_match_without_parameters_and_keep_all_input_paths(skills):
    predict = {"skill": "mlip-compare", "inputs": {"models": [
        {"id": "one", "file": "weights/one.model"}, {"id": "two", "file": "weights/two.txt"},
    ], "test_set": "reference.xyz"}, "output": "./results"}
    matched = fit(yaml.safe_dump(predict), skills)
    assert (matched["skill"], matched["action"], matched["params"]) == (
        "mlip-compare", "execute", {"config": "INPUT"})
    assert list(input_refs("mlip-compare", predict)) == [
        ("模型", "weights/one.model"), ("模型", "weights/two.txt"), ("测试集", "reference.xyz")]
    plot = plot_task()
    matched = fit(yaml.safe_dump(plot), skills)
    assert (matched["status"], matched["skill"], matched["action"]) == ("match", "pipeline", "run")
    assert list(input_refs("pipeline", plot)) == [("预测表", "old.csv"), ("预测运行目录", "new_run")]


def test_draft_turns_explorer_paths_into_wsl_paths(tmp_path, skills):
    task = {"skill": "pipeline", "inputs": {"models": [
        {"name": "A", "file": r"H:\new data\results.csv"},
        {"name": "B", "file": "./local.csv"}]}, "output": "./pic"}
    draft = yaml.safe_load(local_draft(tmp_path, skills, task)["content"])
    assert [m["file"] for m in draft["inputs"]["models"]] == ["/mnt/h/new data/results.csv", "./local.csv"]


def test_default_compare_uses_unified_input_with_optional_parameters(tmp_path):
    from catalog import _compare_command
    task = tmp_path / "INPUT"
    script = Path("run_compare_job.py")
    task.write_text("skill: mlip-compare\ninputs: {model: weights.model, test_set: samples.xyz}\n")
    def selected(name):
        return _compare_command("python", script, tmp_path, "execute", {"config": name})[4]
    assert selected("compare.yaml") == str(task)
    with pytest.raises(ValueError):
        selected("other.yaml")
    config = tmp_path / "compare.yaml"
    config.write_text("model: other.model\ntest_set: other.xyz\n")
    assert selected("compare.yaml") == str(config)
    config.unlink()
    task.write_text("skill: pipeline\ninputs: {models: []}\n")
    with pytest.raises(ValueError):
        selected("compare.yaml")
