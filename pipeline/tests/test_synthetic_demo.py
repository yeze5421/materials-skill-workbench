"""Execute the actual isolated synthetic demo through every pipeline stage."""
import csv
from pathlib import Path
import os
import subprocess
import sys


def test_synthetic_demo_all_stages_and_labels(tmp_path):
    project = Path(__file__).resolve().parents[1]
    script = project / "scripts" / "make_synthetic_demo.py"
    root = tmp_path / "demo"
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "1"}
    preview = subprocess.run([sys.executable, str(script), "--out", str(root), "--dry-run"],
                             text=True, capture_output=True, env=env)
    assert preview.returncode == 0 and not root.exists()
    run = subprocess.run([sys.executable, str(script), "--out", str(root), "--execute", "--bootstrap", "5"],
                         text=True, capture_output=True, env=env, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
    files = [p for p in root.rglob("*") if p.is_file()]
    assert files and all("SYNTHETIC" in p.name for p in files)
    for table in root.rglob("*.csv"):
        with table.open(encoding="utf-8", newline="") as stream:
            header = next(csv.reader(stream))
        assert header and all(col.startswith("SYNTHETIC") for col in header)
    assert list(root.rglob("SYNTHETIC_README_report.md"))
    assert list(root.rglob("01_horizontal_comparison"))
    assert list(root.rglob("02_vertical_comparison"))
    assert list(root.rglob("03_rmse_test_prediction"))
    assert list(root.rglob("04_data_tables"))
    assert list(root.rglob("*.png"))
