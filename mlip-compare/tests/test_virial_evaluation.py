"""Derived virial must use verified per-structure volume and stress."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from ase import Atoms
from ase.io import write
from ase.stress import voigt_6_to_full_3x3_stress

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mlip_compare_lib.evaluation import evaluate, write_evaluation


def fixture_data(tmp_path):
    model = {"id": "SYNTHETIC_model", "type": "mace", "method": "source", "N": 10, "seed": 1}
    config = {"analysis": {"synthetic": True, "bootstrap": {"n_resamples": 8, "seed": 2}},
              "conventions": {"energy_key": "REF_energy", "forces_key": "REF_force",
                              "stress_key": "REF_stress", "stress_sign": "tensile_positive",
                              "stress_unit": "eV/angstrom^3"},
              "models": [model], "methods": [{"id": "source"}], "test_sets": []}
    caches = []
    for subset, sides in (("test_a", (2., 3.)), ("test_b", (4., 5.))):
        xyz = tmp_path / (subset + ".xyz")
        frames, reference = [], []
        for side in sides:
            stress = np.array([.01, .02, .03, .04, .05, .06]) * side
            atoms = Atoms("H", positions=[[0, 0, 0]], cell=np.eye(3)*side, pbc=True)
            atoms.info.update(REF_energy=-side, REF_stress=voigt_6_to_full_3x3_stress(stress),
                              electronic_converged=True, energy_kind="free")
            atoms.arrays["REF_force"] = np.zeros((1, 3))
            frames.append(atoms)
            reference.append(stress)
        write(xyz, frames, format="extxyz")
        config["test_sets"].append({"id": subset, "path": str(xyz), "kind": "external"})
        cache = tmp_path / (subset + ".npz")
        meta = dict(model_id=model["id"], test_id=subset, synthetic=True, failed=[],
                    method="source", N=10, seed=1, type="mace", energy_unit="eV",
                    force_unit="eV/angstrom", stress_unit="eV/angstrom^3",
                    stress_sign="tensile_positive", stress_order="xx yy zz yz xz xy")
        ref = np.asarray(reference)
        np.savez_compressed(cache, metadata_json=np.array(json.dumps(meta)),
                            ids=np.array([f"{xyz}#{i}" for i in range(2)]), numbers_counts=np.ones(2, dtype=int),
                            reference_energy=-np.asarray(sides), predicted_energy=-np.asarray(sides)+.2,
                            reference_forces=np.zeros((2, 3)), predicted_forces=np.ones((2, 3))*.2,
                            reference_stress=ref, predicted_stress=ref+.1)
        caches.append(cache)
    return config, caches


def test_virial_uses_per_structure_volume_and_pooled_components(tmp_path):
    config, caches = fixture_data(tmp_path)
    result = evaluate(config, caches)
    assert not result["virial_unavailable"]
    assert {r["property"] for r in result["metrics"]} == {"energy", "forces", "stress"}
    assert {r["test_subset"] for r in result["virial_metrics"]} == {"test_a", "test_b", "pooled", "macro"}
    pooled = next(r for r in result["virial_metrics"] if r["test_subset"] == "pooled")
    assert pooled["n_structs"] == 4 and pooled["n_values"] == 24
    assert pooled["RMSE"] == pytest.approx(np.sqrt(np.mean((np.array([8., 27., 64., 125.])*.1)**2)))
    first = next(r for r in result["virial_prediction_values"]
                 if r["test_subset"] == "test_a" and r["structure_id"].endswith("#0") and r["component"] == 0)
    assert first["units"] == "eV" and first["reference"] == pytest.approx(-8*.02)
    assert first["prediction"] == pytest.approx(-8*.12)
    assert len(result["virial_prediction_values"]) == 24


def test_mismatched_stress_is_reported_without_affecting_other_quantities(tmp_path):
    config, caches = fixture_data(tmp_path)
    with np.load(caches[0], allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files}
    data["reference_stress"] = data["reference_stress"].copy()
    data["reference_stress"][0, 0] += .3
    np.savez_compressed(caches[0], **data)
    result = evaluate(config, caches)
    assert not result["failed_predictions"]
    assert any(r["test_subset"] == "test_a" and "reference stress differs" in r["reason"]
               for r in result["virial_unavailable"])
    assert {r["test_subset"] for r in result["virial_metrics"]} == {"test_b"}
    assert {r["test_subset"] for r in result["virial_prediction_values"]} == {"test_b"}
    assert any(r["property"] == "stress" and r["test_subset"] == "pooled" for r in result["metrics"])


def test_unavailable_geometry_and_prefixed_sidecars_are_explicit(tmp_path):
    config, caches = fixture_data(tmp_path)
    config["test_sets"][0].pop("path")
    out = tmp_path / "SYNTHETIC_output"
    result = write_evaluation(config, caches, out)
    assert not result["failed_predictions"]
    assert any(r["test_subset"] == "test_a" and "no configured structure path" in r["reason"]
               for r in result["virial_unavailable"])
    root = out / "04_data_tables"
    for name in ("virial_metrics", "virial_prediction_values", "virial_unavailable"):
        with (root / f"SYNTHETIC_{name}.csv").open(encoding="utf-8", newline="") as handle:
            assert all(field.startswith("SYNTHETIC_") for field in next(csv.reader(handle)))


def test_synthetic_demo_persists_cells_without_changing_analytic_predictions(tmp_path, monkeypatch):
    import synthetic_demo

    # Test the demonstration's data generation independently of figure rendering.
    monkeypatch.setattr(synthetic_demo, "plot_results", lambda *a, **k: {"figures": [], "warnings": []})
    monkeypatch.setattr(synthetic_demo, "write_report", lambda *a, **k: {"open_questions": []})
    root = tmp_path / "SYNTHETIC_demo"
    config, result, _ = synthetic_demo.build_demo(root, n_resamples=8)
    assert len(result["metrics"]) == 72 and not result["failed_predictions"]
    assert len(result["virial_metrics"]) == 24 and not result["virial_unavailable"]
    assert len(result["virial_prediction_values"]) == 8 * 2 * 5 * 6
    assert len(config["test_sets"]) == 1
    assert all(Path(subset["path"]).is_file() for subset in config["test_sets"])

    # Reconstruct the former RNG/analytic loop and check that all pre-existing
    # energy, force and stress cache values are bit-for-bit unchanged.
    expected = {key: [] for key in ("reference_energy", "predicted_energy", "reference_forces",
                                    "predicted_forces", "reference_stress", "predicted_stress")}
    for seed in (19, 20):
        rng = np.random.default_rng(seed)
        for index, count in enumerate((2, 3, 2, 3, 2)):
            positions = rng.uniform(.1, 2.0, size=(count, 3))
            cell = np.diag([4.7 + index*.05, 5.0, 5.3])
            energy, forces, stress = synthetic_demo.harmonic_surface(positions, cell)
            pred_energy, pred_forces, pred_stress = synthetic_demo.harmonic_surface(
                positions, cell, k=.4*(1+.15), beta=.0002*(1-.15/2), offset=.15*count*.2)
            for key, value in (("reference_energy", energy), ("predicted_energy", pred_energy),
                               ("reference_forces", forces), ("predicted_forces", pred_forces),
                               ("reference_stress", stress), ("predicted_stress", pred_stress)):
                expected[key].append(value)
    cache = root / "SYNTHETIC_caches" / "SYNTHETIC_SYNTHETIC_nep_method_a_10_SYNTHETIC_unified.npz"
    with np.load(cache, allow_pickle=False) as data:
        for name, values in expected.items():
            array = np.vstack(values) if name.endswith("forces") else np.asarray(values)
            np.testing.assert_array_equal(data[name], array)
