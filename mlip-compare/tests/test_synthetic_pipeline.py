"""Synthetic full-pipeline and analytic surface checks; no real input touched."""
import csv
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from synthetic_demo import build_demo, harmonic_surface


def test_analytic_harmonic_force_and_stress():
    r = np.array([[.4, .5, .7], [.9, .2, .1]])
    cell = np.diag([4.7, 5.0, 5.3])
    energy, forces, stress = harmonic_surface(r, cell)
    step = 1e-5
    moved = r.copy()
    moved[0, 1] += step
    plus = harmonic_surface(moved, cell)[0]
    moved[0, 1] -= 2*step
    minus = harmonic_surface(moved, cell)[0]
    assert -(plus-minus)/(2*step) == pytest.approx(forces[0, 1], rel=1e-7)
    deformation = np.eye(3)
    deformation[0, 0] += step
    plus = harmonic_surface(r @ deformation.T, cell @ deformation.T)[0]
    deformation[0, 0] -= 2*step
    minus = harmonic_surface(r @ deformation.T, cell @ deformation.T)[0]
    assert (plus-minus)/(2*step*np.linalg.det(cell)) == pytest.approx(stress[0], rel=1e-7)


def test_synthetic_complete_pipeline(tmp_path, monkeypatch):
    from mlip_compare_lib import config as compare_config
    monkeypatch.setattr(compare_config, "DEFAULT_OUTPUT_ROOT", tmp_path / "pic")
    root = tmp_path / "SYNTHETIC_demo"
    config, result, figures = build_demo(root, n_resamples=8)
    assert len(config["models"]) == 8  # 2 model types, 2 sources, 2 sizes
    assert {x["test_subset"] for x in result["metrics"]} == {"SYNTHETIC_unified", "pooled", "macro"}
    assert len(result["metrics"]) == 8*3*3
    assert result["paired_differences"]
    assert not result["failed_predictions"]
    assert len(result["virial_metrics"]) == 8*3
    assert len(result["virial_prediction_values"]) == 8*2*5*6
    assert not result["virial_unavailable"]
    assert figures["figures"] and not figures["warnings"]
    with (root / "04_data_tables" / "SYNTHETIC_data_efficiency.csv").open(encoding="utf-8", newline="") as handle:
        assert {row["SYNTHETIC_metric"] for row in csv.DictReader(handle)} == {"R2", "RMSE"}
    with (root / "04_data_tables" / "SYNTHETIC_wide_summary.csv").open(encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == len(config["models"])
    assert any((root / "04_data_tables").iterdir())
    assert not list(root.rglob("*.png"))
    for picture in figures["figures"]:
        path = Path(picture)
        assert "analysis" in path.parts and path.with_suffix(".pdf").is_file()
        with Image.open(path) as image:
            assert image.info["dpi"][0] >= 300
            assert min(image.size) >= 1000
    for file in ("SYNTHETIC_README_report.md", "SYNTHETIC_OPEN_QUESTIONS.md", "SYNTHETIC_manifest.json"):
        assert (root / file).is_file()
    for file in root.rglob("*"):
        if not file.is_file():
            continue
        assert "SYNTHETIC" in file.name
        if file.suffix == ".csv":
            with file.open(encoding="utf-8", newline="") as handle:
                assert all(x.startswith("SYNTHETIC_") for x in next(csv.reader(handle)))
        if file.suffix == ".png":
            with Image.open(file) as image:
                assert image.info.get("Title", "").startswith("SYNTHETIC")
                assert image.info["dpi"][0] == pytest.approx(300, abs=1)
