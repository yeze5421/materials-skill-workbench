import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import catalog
import guided_checks
import input_agent
import workflow_language


@pytest.mark.parametrize("action", ["check", "run"])
def test_manifest_batch_builds_the_requested_operation(tmp_path, monkeypatch, action):
    runner = tmp_path / "vasp-gpu-batch/scripts/run_batch.py"
    runner.parent.mkdir(parents=True)
    runner.touch()
    job = tmp_path / "正式 100"
    job.mkdir()
    config = job / "INPUT"
    config.write_text(json.dumps({"skill": "vasp-gpu-batch", "manifest": "frames.csv"}))
    (job / "frames.csv").touch()
    (job / "excluded.json").touch()
    monkeypatch.setattr(catalog, "ROOT", tmp_path)
    monkeypatch.setattr(catalog, "_python", lambda: sys.executable)
    skill = next(row for row in catalog.catalog() if row["id"] == "vasp-gpu-batch")
    assert skill["kind"] == "runnable"
    detection = input_agent.identify(job, [skill])
    assert (detection["skill"], detection["action"]) == ("vasp-gpu-batch", "run")
    argv, _ = catalog.build(skill["id"], action, job, detection["params"])
    assert argv == [sys.executable, "-u", str(runner), action, "--config", str(config)]
    matches, choices, _ = guided_checks.find_inputs(job, skill["id"], detection["params"], [])
    assert choices == {"config": ["INPUT"]}
    assert set(matches) == {"INPUT", "frames.csv"}


def test_vasp_single_points_then_conversion_are_two_distinct_steps():
    ids = ("vasp-gpu-batch", "mace-wsl-md", "vasp-to-train")
    skills = {key: {"name": catalog.TOOLS[key][0]} for key in ids}
    assert workflow_language.named_steps("VASP 静态单点计算，再提取训练数据", skills) == [
        "vasp-gpu-batch", "vasp-to-train"]
    assert workflow_language.named_steps("从 VASP 批量提取训练数据", skills) == ["vasp-to-train"]
