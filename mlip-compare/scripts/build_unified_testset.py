#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build one unified test set from the benchmark VASP test subsets.

Reads each subset read-only through the reviewed VASP converter, merges all
frames, keeps the label of every originating test subset, and merges only
structures whose geometry and reference targets are identical.  A derived
"overlap excluded" file can afterwards be written from a validation report;
the unified file itself is never modified.

Usage:
  build_unified_testset.py --test-root <test dir> --output-dir <pic/unified_testset> \
      --converter <vasp_to_train.py>
  build_unified_testset.py --filter-unified <unified.xyz> \
      --filter-from <run>/04_data_tables/validation.json --output <filtered.xyz>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from ase.io import read, write

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlip_compare_lib.data_validation import fingerprint  # noqa: E402

SUBSETS = ("ase", "mc_rattle", "mivs", "pymatgent", "strain")
TARGET_ATOL = 1e-6


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _structure_key(atoms) -> tuple:
    cell = np.round(np.asarray(atoms.cell.array, dtype=float), 8)
    return (fingerprint(atoms, 6), cell.tobytes(), np.asarray(atoms.pbc).tobytes())


def _targets(atoms) -> tuple:
    energy = float(np.asarray(atoms.info["REF_energy"], dtype=float).reshape(-1)[0])
    forces = np.asarray(atoms.arrays["force"], dtype=float)
    stress = np.asarray(atoms.info["REF_stress"], dtype=float).reshape(-1)
    return energy, forces, stress


def _targets_equal(left, right) -> bool:
    return (abs(left[0] - right[0]) <= TARGET_ATOL
            and np.allclose(left[1], right[1], rtol=0., atol=TARGET_ATOL)
            and np.allclose(left[2], right[2], rtol=0., atol=TARGET_ATOL))


def _convert(subset_root: Path, converter: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(converter), "--root", str(subset_root),
               "--output", str(target), "--energy", "free"]
    completed = subprocess.run(command, capture_output=True, text=True)
    print(completed.stdout.rstrip())
    if completed.returncode != 0:
        raise SystemExit("Converter failed for %s (exit %d):\n%s"
                         % (subset_root, completed.returncode, completed.stderr.strip()))


def build(args) -> int:
    test_root = args.test_root.resolve()
    output_dir = args.output_dir.resolve()
    converter = args.converter.resolve()
    if not test_root.is_dir():
        raise SystemExit("Missing test root: %s" % test_root)
    if not converter.is_file():
        raise SystemExit("Missing converter: %s" % converter)
    output_dir.mkdir(parents=True, exist_ok=True)
    converted_dir = output_dir / "_converted"
    merged: list = []
    labels: list[list[str]] = []
    index: dict[tuple, int] = {}
    per_source: list[dict] = []
    conflicts: list[dict] = []
    for name in SUBSETS:
        subset = test_root / name / "selected"
        if not subset.is_dir():
            raise SystemExit("Missing test subset: %s" % subset)
        converted = converted_dir / (name + ".xyz")
        _convert(subset, converter, converted)
        frames = read(str(converted), index=":")
        kept = dropped = conflict = 0
        for atoms in frames:
            atoms.info["source_test_sets"] = name
            atoms.info["electronic_converged"] = True
            key = _structure_key(atoms)
            current = _targets(atoms)
            existing = index.get(key)
            if existing is None:
                index[key] = len(merged)
                merged.append(atoms)
                labels.append([name])
                kept += 1
            elif _targets_equal(_targets(merged[existing]), current):
                if name not in labels[existing]:
                    labels[existing].append(name)
                dropped += 1
            else:
                # Same geometry but different reference targets: never discard
                # or merge silently, keep both and record the conflict.
                conflicts.append({"source_test_set": name, "kept_index": existing})
                merged.append(atoms)
                labels.append([name])
                conflict += 1
        per_source.append({"source_test_set": name, "frames_read": len(frames),
                           "unique_kept": kept, "duplicates_merged": dropped,
                           "target_conflicts": conflict})
        print("[%s] frames=%d unique=%d merged=%d conflicts=%d"
              % (name, len(frames), kept, dropped, conflict))
    for atoms, names in zip(merged, labels):
        atoms.info["source_test_sets"] = ";".join(names)
    unified = output_dir / "unified_test.xyz"
    write(str(unified), merged, format="extxyz")
    reports = output_dir / "reports"
    reports.mkdir(exist_ok=True)
    with (reports / "dedup_report.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_source[0]))
        writer.writeheader()
        writer.writerows(per_source)
    with (reports / "frames.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame_index", "source_test_sets", "natoms", "REF_energy_eV"])
        for i, (atoms, names) in enumerate(zip(merged, labels)):
            writer.writerow([i, ";".join(names), len(atoms),
                             repr(float(np.asarray(atoms.info["REF_energy"]).reshape(-1)[0]))])
    with (reports / "target_conflicts.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["source_test_set", "kept_index"])
        writer.writeheader()
        writer.writerows(conflicts)
    provenance = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "test_root": str(test_root),
        "subsets": list(SUBSETS),
        "converter": {"path": str(converter), "sha256": _sha256(converter)},
        "unified_file": str(unified),
        "frames": len(merged),
        "dedup_method": ("identical species + 6-decimal Cartesian positions + cell + PBC; "
                         "merged only when reference energy/forces/stress also match within 1e-6"),
        "labels": "source_test_sets lists every originating subset",
    }
    (reports / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Unified file: %s | frames: %d" % (unified, len(merged)))
    return 0


def filter_overlap(args) -> int:
    unified = args.filter_unified.resolve()
    report = json.loads(args.filter_from.read_text(encoding="utf-8"))
    frames = read(str(unified), index=":")
    excluded: list[dict] = []
    seen: set[int] = set()
    for record in report.get("leakage", {}).get("exact", []):
        label = str(record.get("test", ""))
        path_part, separator, number = label.rpartition("#")
        if not separator or not number.isdigit():
            raise SystemExit("Unsupported test identifier in validation report: %s" % label)
        if Path(path_part).resolve() != unified:
            continue
        position = int(number)
        if position not in seen:
            seen.add(position)
            excluded.append(record)
    remaining = [atoms for i, atoms in enumerate(frames) if i not in seen]
    if not remaining:
        raise SystemExit("Exclusion would remove every frame; refusing to write an empty test set")
    destination = args.output.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    write(str(destination), remaining, format="extxyz")
    table = destination.with_suffix(".excluded.csv")
    with table.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame_index", "source_test_sets", "method", "N", "train"])
        for record in excluded:
            position = int(str(record["test"]).rpartition("#")[2])
            writer.writerow([position, frames[position].info.get("source_test_sets", ""),
                             record.get("method", ""), record.get("N", ""), record.get("train", "")])
    summary = {"unified_file": str(unified), "output": str(destination),
               "frames_input": len(frames), "frames_excluded": len(seen),
               "frames_written": len(remaining), "validation_report": str(args.filter_from.resolve())}
    (destination.parent / "reports" / "exclusion_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Excluded file: %s | input %d | excluded %d | written %d"
          % (destination, len(frames), len(seen), len(remaining)))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--converter", type=Path)
    parser.add_argument("--filter-unified", type=Path)
    parser.add_argument("--filter-from", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.filter_unified or args.filter_from or args.output:
        if not (args.filter_unified and args.filter_from and args.output):
            parser.error("--filter-unified, --filter-from and --output are required together")
        return filter_overlap(args)
    if not (args.test_root and args.output_dir and args.converter):
        parser.error("--test-root, --output-dir and --converter are required together")
    return build(args)


if __name__ == "__main__":
    sys.exit(main())
