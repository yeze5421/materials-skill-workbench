"""Create and evaluate an isolated synthetic MLIP comparison demonstration."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

from mlip_compare_lib.evaluation import write_evaluation
from mlip_compare_lib.plotting import plot_results
from mlip_compare_lib.report import write_report


def harmonic_surface(positions, cell, k=0.4, beta=0.0002, v0=100.0, offset=0.0):
    """Analytic toy surface E=0.5*k*sum(r²)+0.5*beta*(V-v0)²+offset.

    Forces are -dE/dr; tensile stress is (1/V)*dE/d(strain),
    including the affine coordinate and cell-volume contributions.
    This non-periodic toy surface is solely a numerical illustration.
    """
    r = np.asarray(positions, dtype=float)
    volume = float(np.linalg.det(cell))
    energy = .5*k*np.sum(r*r) + .5*beta*(volume-v0)**2 + offset
    force = -k*r
    stress = (k*(r.T @ r) + beta*(volume-v0)*volume*np.eye(3)) / volume
    return energy, force, stress[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]


def build_demo(root, *, n_resamples=50, model_types=("nep", "mace")):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    cache_dir = root / "SYNTHETIC_caches"
    cache_dir.mkdir()
    tests = [{"id": "SYNTHETIC_a", "label": "SYNTHETIC A", "kind": "in_distribution_candidate",
              "in_distribution_methods": ["method_a"]},
             {"id": "SYNTHETIC_b", "label": "SYNTHETIC B", "kind": "in_distribution_candidate",
              "in_distribution_methods": ["method_b"]}]
    methods = [{"id": "method_a", "label": "SYNTHETIC A", "color": "auto"},
               {"id": "method_b", "label": "SYNTHETIC B", "color": "auto"}]
    config = {"analysis": {"synthetic": True, "bootstrap": {"n_resamples": n_resamples, "seed": 12345, "unit": "structure"},
                           "thresholds": {"energy": {"RMSE_max": .25, "R2_min": .5}}},
              "test_sets": tests, "methods": methods, "models": []}
    caches = []
    for typ in model_types:
        for method in methods:
            for n in (10, 20):
                mid = "SYNTHETIC_%s_%s_%s" % (typ, method["id"], n)
                model = {"id": mid, "type": typ, "method": method["id"], "N": n, "seed": 0}
                config["models"].append(model)
                for subset in tests:
                    rng = np.random.default_rng(19 if subset["id"].endswith("a") else 20)
                    counts = np.array([2, 3, 2, 3, 2])
                    ids = np.array([subset["id"] + "_s" + str(i) for i in range(len(counts))])
                    # The same analytic reference surface is shared by every model.
                    # Predictions use a deliberately perturbed analytic surface.
                    scale = (0.15 if method["id"] == "method_a" else .2) * (10 / n)
                    ref_e, pred_e, ref_f, pred_f, ref_s, pred_s = [], [], [], [], [], []
                    for i, count in enumerate(counts):
                        positions = rng.uniform(.1, 2.0, size=(count, 3))
                        cell = np.diag([4.7+i*.05, 5.0, 5.3])
                        e, f, s = harmonic_surface(positions, cell)
                        pe, pf, ps = harmonic_surface(positions, cell, k=.4*(1+scale),
                                                       beta=.0002*(1-scale/2),
                                                       offset=scale*count*.2)
                        ref_e.append(e); pred_e.append(pe); ref_f.append(f); pred_f.append(pf)
                        ref_s.append(s); pred_s.append(ps)
                    meta = {"model_id": mid, "test_id": subset["id"], "method": method["id"],
                            "N": n, "seed": 0, "type": typ, "synthetic": True, "failed": [],
                            "energy_unit": "eV", "force_unit": "eV/angstrom", "stress_unit": "eV/angstrom^3",
                            "stress_sign": "tensile_positive", "stress_order": "xx yy zz yz xz xy"}
                    path = cache_dir / ("SYNTHETIC_%s_%s.npz" % (mid, subset["id"]))
                    np.savez_compressed(path, metadata_json=np.array(json.dumps(meta)),
                                        ids=ids, numbers_counts=counts,
                                        reference_energy=np.array(ref_e), predicted_energy=np.array(pred_e),
                                        reference_forces=np.vstack(ref_f), predicted_forces=np.vstack(pred_f),
                                        reference_stress=np.array(ref_s), predicted_stress=np.array(pred_s))
                    caches.append(path)
    (root / "SYNTHETIC_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    result = write_evaluation(config, caches, root)
    if result["failed_predictions"]:
        raise ValueError("Synthetic evaluation failures: " + str(result["failed_predictions"]))
    figures = plot_results(config, root)
    # This report labels simulated data explicitly and makes no claim about VASP.
    validation = {"test_sets": [{"id": t["id"], "total": 5, "accepted": 5, "excluded": 0,
                                 "electronic_convergence": "SYNTHETIC analytic surface; not VASP"} for t in tests],
                  "train_sets": [{"method": m["id"], "N": n,
                                   "split": {"counts": {"train": int(n*.8), "valid": int(n*.2)}}}
                                  for m in methods for n in (10, 20)],
                  "leakage": {"exact": [], "near": [], "unverified_pairs": 0,
                              "method": {"near_rmsd_threshold": None}},
                  "seed_checks": [{"status": "unverified"}],
                  "open_questions": ["SYNTHETIC illustration only; it is not a real DFT comparison."]}
    table_root = root / "04_data_tables"
    (table_root / "SYNTHETIC_validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    (root / "SYNTHETIC_config_snapshot.yaml").write_text(
        __import__("yaml").safe_dump(config, sort_keys=False), encoding="utf-8")
    report = write_report(config, validation, root, synthetic=True)
    (root / "SYNTHETIC_OPEN_QUESTIONS.md").write_text(
        "# SYNTHETIC Open questions\n\n" + "\n".join("- " + q for q in report["open_questions"]) + "\n", encoding="utf-8")
    manifest = {"synthetic": True, "method": "analytic harmonic position and volume toy potential",
                "cache_files": [{"path": str(path.relative_to(root)),
                                 "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in caches]}
    (root / "SYNTHETIC_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return config, result, figures


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="Parent output folder; demonstration uses a new subdirectory")
    p.add_argument("--n-resamples", type=int, default=50)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    name = "SYNTHETIC_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = args.out / name
    _, result, figures = build_demo(target, n_resamples=args.n_resamples)
    print("SYNTHETIC output:", target)
    print("metric rows:", len(result["metrics"]), "figures:", len(figures["figures"]))


if __name__ == "__main__":
    main()
