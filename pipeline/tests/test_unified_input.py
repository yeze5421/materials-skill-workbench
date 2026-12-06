from pathlib import Path
import runpy


RUNNER = Path(__file__).resolve().parents[1] / "run_figures.py"


def test_legacy_input_is_not_rewritten():
    runner = runpy.run_path(str(RUNNER))
    path = RUNNER.parent / "INPUT"
    with runner["effective_config"](path) as effective:
        assert effective == path
        assert runner["selected_steps"](effective) == ["plot", "stitch"]


def test_unified_input_uses_task_paths_and_parameter_styles(tmp_path):
    runner = runpy.run_path(str(RUNNER))
    parameter_dir = tmp_path / "settings"
    parameter_dir.mkdir()
    (parameter_dir / "plot.toml").write_text(
        '[run]\nsteps=["plot", "stitch"]\n[plot]\n'
        'figures=["overview"]\nout="old"\ndpi=120\n'
        '[stitch]\nimages=["old/04_model_comparison.png"]\noutput="old/joined.png"\n',
        encoding="utf-8",
    )
    task = tmp_path / "INPUT"
    task.write_text(
        'skill: pipeline\nparameters: settings/plot.toml\n'
        'inputs:\n  models:\n    - name: Model\n      file: predictions.csv\n'
        'output: output\n', encoding="utf-8",
    )
    with runner["effective_config"](task) as effective:
        import tomllib
        data = tomllib.loads(effective.read_text(encoding="utf-8"))
        assert data["plot"]["dpi"] == 120
        assert data["plot"]["models"][0]["file"] == str(tmp_path / "predictions.csv")
        assert data["plot"]["out"] == str(tmp_path / "output")
        assert data["stitch"]["images"] == [str(tmp_path / "output/04_model_comparison.png")]
        assert data["stitch"]["output"] == str(tmp_path / "output/joined.png")
