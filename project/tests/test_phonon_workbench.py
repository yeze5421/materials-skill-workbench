import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import catalog
import guided_checks
import input_agent
import workflow_language


@pytest.mark.parametrize("action", ["check", "execute"])
def test_phonon_action_uses_selected_config(tmp_path, monkeypatch, action):
    runner = tmp_path / "mlip-phonon/scripts/run_phonon.py"
    runner.parent.mkdir(parents=True)
    runner.touch()
    job = tmp_path / "job"
    job.mkdir()
    selected = job / "测试配置.yaml"
    selected.touch()
    monkeypatch.setattr(catalog, "ROOT", tmp_path)
    monkeypatch.setattr(catalog, "_python", lambda: sys.executable)
    argv, _ = catalog.build("mlip-phonon", action, job, {"config": selected.name})
    assert argv == [sys.executable, "-u", str(runner), "--config", str(selected), "--" + action]


def test_phonopy_reference_is_not_a_workbench_job_config(tmp_path):
    for name in ("phonon.yaml", "phonopy_params.yaml"):
        (tmp_path / name).touch()
    matches, candidates, _ = guided_checks.find_inputs(tmp_path, "mlip-phonon", {"config": "phonon.yaml"}, [])
    assert set(matches) == {"phonon.yaml", "phonopy_params.yaml"}
    assert candidates == {"config": ["phonon.yaml"]}


def test_phonon_input_goes_to_its_own_runner(tmp_path):
    text = "reference: phonopy_params.yaml\nmodels: [{id: test, file: best.model}]"
    config = tmp_path / "INPUT"
    config.write_text(text)
    skills = [{"id": key, "name": catalog.TOOLS[key][0]} for key in ("mlip-phonon", "mlip-compare")]
    detection = input_agent.fit(text, skills)
    assert (detection["skill"], detection["action"], detection["params"]) == ("mlip-phonon", "execute", {"config": "INPUT"})
    assert not guided_checks.comparison_candidate(config, "compare.yaml")


@pytest.mark.parametrize("text", ["用已有模型预测声子谱", "predict phonons", "运行声子色散计算"])
def test_phonon_prediction_is_one_job(text):
    skills = {key: {"name": catalog.TOOLS[key][0]} for key in ("mlip-compare", "mlip-phonon")}
    assert workflow_language.named_steps(text, skills) == ["mlip-phonon"]
