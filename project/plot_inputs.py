"""Read a prediction selection using the installed plotting skill's verifier."""
from functools import lru_cache
import importlib.util
from pathlib import Path

from paths import resolve_path


@lru_cache(maxsize=1)
def _prediction_runs():
    script = Path(__file__).resolve().parents[1] / "pipeline/plot_efs/prediction_runs.py"
    spec = importlib.util.spec_from_file_location("workbench_prediction_runs", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_choices(folder, run):
    root = resolve_path(run, base=folder)
    if not (root / "manifest.json").is_file():
        raise ValueError(f"请选择具体的一次预测结果目录，其中应有 manifest.json 和 prediction_report.json：{root}")
    return {"choices": _prediction_runs().prediction_choices(root)}


def selected_cache(folder, row):
    root = resolve_path(row["run"], base=folder)
    _, evidence = _prediction_runs().resolve_prediction(root, model_id=row.get("model_id"), test_id=row.get("test_id"))
    return evidence
