#!/usr/bin/env python3
"""Create an explicitly SYNTHETIC, isolated reproducible MLIP comparison demo.

This creates inputs and a configuration only. With --execute it starts the
small demonstration through the ordinary CLI; no actual MLIP model is loaded.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml
from ase import Atoms
from ase.io import write


def frame(delta, index, test):
    positions = np.array([[1.1 + delta, 2., 3.], [2., 1.3 + delta, 4.]])
    atoms = Atoms("H2", positions=positions, cell=[5, 5, 5], pbc=True)
    atoms.info.update(REF_energy=float(.6 * np.sum(positions**2)),
                      REF_stress=1.2 * positions.T @ positions / atoms.get_volume(),
                      source_dir="SYNTHETIC_%d" % index, energy_kind="free",
                      SYNTHETIC=True)
    if test:
        atoms.info["electronic_converged"] = True
    atoms.arrays["force"] = -1.2 * positions
    return atoms


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Directory for a new isolated SYNTHETIC demo")
    parser.add_argument("--methods", type=int, default=2)
    parser.add_argument("--subsets", type=int, default=1, help="Number of source portions physically combined into one test file")
    parser.add_argument("--train-size", type=int, default=5)
    parser.add_argument("--test-size", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=32)
    parser.add_argument("--execute", action="store_true", help="Run the small demo after creating inputs")
    parser.add_argument("--dry-run", action="store_true", help="Preview only; write nothing")
    args = parser.parse_args(argv)
    if min(args.methods, args.subsets, args.train_size, args.test_size, args.bootstrap) < 1:
        parser.error("all counts must be positive integers")
    out = args.out.expanduser().resolve()
    print("SYNTHETIC demo root:", out)
    if args.dry_run:
        print("DRY RUN: no files created or calculations started.")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    base = "SYNTHETIC_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for counter in range(10000):
        run = out / (base if counter == 0 else "%s_%03d" % (base, counter))
        try:
            run.mkdir()
            break
        except FileExistsError:
            continue
    else:
        raise RuntimeError("Cannot allocate a unique SYNTHETIC directory")
    inputs = run / "SYNTHETIC_inputs"
    inputs.mkdir()
    config = {
        "output_root": str(run / "SYNTHETIC_outputs"),
        "test_sets": [], "methods": [], "models": [],
        "conventions": {"energy_key": "REF_energy", "forces_key": "force",
                        "stress_key": "REF_stress", "stress_unit": "eV/angstrom^3",
                        "stress_sign": "tensile_positive", "energy_reference": "absolute",
                        "vasp_energy_kind": "free"},
        "analysis": {"synthetic": True, "threads": 1,
                     "bootstrap": {"n_resamples": args.bootstrap, "seed": 12345, "unit": "structure"},
                     "thresholds": {},
                     "selfcheck": {"stress_atol": 1.e-6, "force_atol": 1.e-5}}
    }
    for i in range(args.methods):
        mid = "SYNTHETIC_method%d" % i
        model = inputs / ("SYNTHETIC_model%d.json" % i)
        model.write_text(json.dumps({"spring_constant": 1.1 + .05 * i, "energy_offset": .3 * i}) + "\n", encoding="utf-8")
        train = inputs / ("SYNTHETIC_train%d.xyz" % i)
        write(train, [frame(.11*i + .3*j, j, False) for j in range(args.train_size)], format="extxyz")
        config["methods"].append({"id": mid, "label": mid, "color": "auto", "aliases": [],
                                  "train_sets": [{"N": args.train_size, "path": str(train)}]})
        config["models"].append({"id": "SYNTHETIC_model%d" % i, "type": "custom", "method": mid,
                                 "N": args.train_size, "seed": i, "file": str(model),
                                 "backend": "synthetic_harmonic"})
    # 先物理合并，再由全部模型预测同一个测试文件。
    test = inputs / "SYNTHETIC_unified.xyz"
    write(test, [frame(2 + i*.2 + j*.3, i*args.test_size+j, True)
                 for i in range(args.subsets) for j in range(args.test_size)], format="extxyz")
    config["test_sets"].append({"id": "SYNTHETIC_unified", "label": "SYNTHETIC unified test", "kind": "external",
                                "in_distribution_methods": [], "path": str(test)})
    config_file = run / "SYNTHETIC_config.yaml"
    config_file.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    cli = Path(__file__).resolve().parent / "mlip_compare.py"
    print("SYNTHETIC config:", config_file)
    print("Run: %s %s all --config %s --execute" % (sys.executable, cli, config_file))
    if args.execute:
        return subprocess.run([sys.executable, str(cli), "all", "--config", str(config_file), "--execute"],
                              check=False).returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
