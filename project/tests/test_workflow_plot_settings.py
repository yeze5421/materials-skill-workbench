from pathlib import Path
import sys

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from input_agent import parsed
from workflow_bindings import plot_input


def connected_input(folder):
    models = [{"name": "new", "file": "/prediction/current.npz"}]
    fmt, cfg = parsed(plot_input(folder, models).decode())
    assert fmt == "toml"
    assert cfg["plot"]["models"] == models
    assert cfg["plot"]["out"] == "pic"
    return cfg


def test_canvas_uses_unified_style_and_rebases_relative_paths(tmp_path):
    style = tmp_path / "styles"
    style.mkdir()
    params = style / "custom.toml"
    params.write_text('[run]\nsteps=["plot","stitch"]\n'
                      '[plot]\nmodels=[{name="previous",file="old.csv"}]\nout="pictures"\n'
                      'figures=["overview","bars"]\nproperties=["forces"]\n'
                      'formats=["pdf","png"]\ndpi=321\ncmap="magma"\n'
                      '[plot.bars]\nsource="table"\nfile="table.csv"\n'
                      '[stitch]\nimages=["pictures/04_model_comparison.png","legend.png"]\n'
                      'output="pictures/stitched.png"\n')
    task = tmp_path / "INPUT"
    task.write_text(yaml.safe_dump({"skill": "pipeline", "parameters": "styles/custom.toml",
                                    "inputs": {"models": [{"file": "old-results.npz"}]},
                                    "output": "old-output"}))
    before = task.read_bytes(), params.read_bytes()
    cfg = connected_input(tmp_path)
    assert cfg["run"]["steps"] == ["plot", "stitch"]
    assert {k: cfg["plot"][k] for k in ("figures","properties","formats","dpi","cmap")} == {
        "figures": ["overview","bars"], "properties": ["forces"], "formats": ["pdf", "png"], "dpi": 321, "cmap": "magma"}
    assert cfg["plot"]["bars"]["file"] == str(style / "table.csv")
    assert cfg["stitch"]["images"] == ["pic/04_model_comparison.png", str(style / "legend.png")]
    assert cfg["stitch"]["output"] == "pic/stitched.png"
    assert (task.read_bytes(), params.read_bytes()) == before


def test_parameterless_unified_form_keeps_pipeline_defaults(tmp_path):
    (tmp_path / "INPUT").write_text(yaml.safe_dump({
        "skill": "pipeline", "inputs": {"models": [{"run": "last-run"}]}}))
    cfg = connected_input(tmp_path)
    assert cfg["plot"]["figures"] == ["overview", "bars"]
    assert cfg["plot"]["formats"] == ["png", "pdf"]


def test_native_settings_and_default_for_unrelated_input(tmp_path):
    entry = tmp_path / "INPUT"
    entry.write_text('[plot]\nfigures=["detail"]\nlanguage="en"\npoint_size=13\n')
    assert connected_input(tmp_path)["plot"]["point_size"] == 13
    entry.write_text("skill: mlip-compare\ninputs: {model: weights.model, test_set: test.xyz}")
    assert connected_input(tmp_path)["plot"]["figures"] == ["overview"]


def test_unified_style_errors_do_not_fall_back(tmp_path):
    (tmp_path / "INPUT").write_text("skill: pipeline\nparameters: wrong.toml\ninputs: {}\n")
    with pytest.raises(FileNotFoundError, match="wrong.toml"):
        connected_input(tmp_path)
    (tmp_path / "wrong.toml").write_text('[run]\nsteps=["stitch"]\n[stitch]\nimages=[]')
    with pytest.raises(ValueError, match="预测数据连线需要绘图"):
        connected_input(tmp_path)
