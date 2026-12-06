#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prepare arbitrary ordered structure prefixes and deterministic held-out splits.

N counts structures before validation holdout. Validation counts are rounded
half-up, then clamped to keep at least one training and one validation frame.
Uses only the standard library; no model loading, training or submission.
"""
import argparse
import csv
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import sys


ELEMENTS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba "
    "La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb "
    "Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh "
    "Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og"
).split()
atomic_numbers = {symbol: i + 1 for i, symbol in enumerate(ELEMENTS)}


def software_defaults():
    spec = importlib.util.find_spec("mace")
    return {
        "python": sys.executable,
        "mace": os.environ.get("MACE_BIN") or shutil.which("mace_run_train"),
        "mace_package": os.environ.get("MACE_PACKAGE") or (Path(spec.origin).parent if spec and spec.origin else None),
        "nep": os.environ.get("NEP_BIN") or shutil.which("nep"),
        "foundation_model": os.environ.get("MACE_FOUNDATION_MODEL"),
    }


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_text(path, value):
    with Path(path).open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(value)


def header_values(line):
    """Read the quoted key=value format written by vasp_to_train.py.

    Also accept optional whitespace around '='. This is deliberately not a
    replacement for ASE's general JSON/bracket extension parser.
    """
    lexer = shlex.shlex(line, posix=True, punctuation_chars="=")
    lexer.whitespace_split = True
    lexer.commenters = ""
    tokens = list(lexer)
    values = {}
    i = 0
    while i < len(tokens):
        key = tokens[i]
        i += 1
        if i < len(tokens) and tokens[i] == "=":
            i += 1
            if i == len(tokens):
                raise ValueError("empty header value for " + key)
            value = tokens[i]
            i += 1
        else:
            value = "T"  # Unvalued metadata flags are allowed.
        if not key or "=" in key or key in values:
            raise ValueError("empty or repeated header key: " + key)
        values[key] = value
    return values


def finite_number(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite number: " + value)
    return number


def geometry_metadata(header, atom_lines):
    """Validate labels needed by both trainers; preserve all original text."""
    info = header_values(header)
    required = {"Lattice", "Properties", "energy", "REF_energy"}
    if not required.issubset(info):
        raise ValueError("missing %s; use vasp_to_train.py's common NEP/MACE format"
                         % ", ".join(sorted(required - set(info))))
    energy = finite_number(info["energy"])
    reference = finite_number(info["REF_energy"])
    if not math.isclose(energy, reference, abs_tol=1e-8, rel_tol=0):
        raise ValueError("energy and REF_energy disagree")
    cell = [finite_number(x) for x in info["Lattice"].split()]
    if len(cell) != 9:
        raise ValueError("Lattice must contain 9 numbers in a quoted value")
    a, b, c, d, e, f, g, h, j = cell
    volume = abs(a * (e * j - f * h) - b * (d * j - f * g) + c * (d * h - e * g))
    if not math.isfinite(volume) or volume <= 0:
        raise ValueError("expected a nonzero finite cell volume")
    # ASE assumes full periodicity when Lattice is present but pbc is omitted.
    pbc = info.get("pbc", "T T T").lower().split()
    if len(pbc) == 1:
        pbc *= 3
    if len(pbc) != 3 or any(value not in ("t", "true", "1") for value in pbc):
        raise ValueError("expected a fully periodic VASP structure (pbc=\"T T T\")")

    parts = info["Properties"].split(":")
    if len(parts) % 3:
        raise ValueError("Properties must contain name:type:count triples")
    columns = {}
    width = 0
    for i in range(0, len(parts), 3):
        name, kind, count_text = parts[i:i + 3]
        count = int(count_text)
        if not name or name in columns or kind not in ("S", "R", "I", "L") or count < 1:
            raise ValueError("invalid/repeated property: " + name)
        columns[name] = (width, count, kind)
        width += count
    for name, kind, count in (("species", "S", 1), ("pos", "R", 3), ("force", "R", 3)):
        if name not in columns or columns[name][1:] != (count, kind):
            raise ValueError("Properties needs %s:%s:%d; use vasp_to_train.py" % (name, kind, count))
    symbols, positions = [], []
    for row_number, line in enumerate(atom_lines, 1):
        values = shlex.split(line, comments=False, posix=True)
        if len(values) != width:
            raise ValueError("atom row %d has %d columns, Properties declares %d"
                             % (row_number, len(values), width))
        for offset, count, kind in columns.values():
            for value in values[offset:offset + count]:
                if kind == "R":
                    finite_number(value)
                elif kind == "I":
                    int(value)
                elif kind == "L" and value.lower() not in ("t", "f", "true", "false", "1", "0"):
                    raise ValueError("invalid logical property: " + value)
        symbol = values[columns["species"][0]]
        if symbol not in atomic_numbers:
            raise ValueError("unrecognized chemical symbol: " + symbol)
        symbols.append(symbol)
        offset = columns["pos"][0]
        positions.extend(finite_number(value) for value in values[offset:offset + 3])
    geom = hashlib.sha256()
    for symbol in symbols:
        geom.update(struct.pack("<q", atomic_numbers[symbol]))
    for value in cell + positions:
        rounded = round(value, 10)
        geom.update(struct.pack("<d", 0.0 if rounded == 0 else rounded))
    return info, set(symbols), geom.hexdigest()


def read_blocks(path):
    """Keep label precision and original atom ordering without third-party imports."""
    frames = []
    with path.open(encoding="utf-8-sig") as handle:
        while True:
            first = handle.readline()
            if not first:
                break
            if not first.strip():
                continue
            natoms = int(first.strip())
            if natoms <= 0:
                raise ValueError("nonpositive atom count in %s" % path)
            rest = [handle.readline() for _ in range(natoms + 1)]
            if any(not line for line in rest):
                raise ValueError("truncated frame %d in %s" % (len(frames) + 1, path))
            block = first + "".join(rest)
            if not block.endswith("\n"):
                block += "\n"
            try:
                info, elements, geometry = geometry_metadata(rest[0], rest[1:])
            except (ValueError, OverflowError) as exc:
                raise ValueError("%s frame %d: %s" % (path, len(frames) + 1, exc)) from exc
            source = info.get("source_dir", "frame_%06d" % (len(frames) + 1))
            frames.append({"text": block, "source": source,
                           "elements": elements,
                           "energy_kind": info.get("energy_kind", "unspecified"),
                           "geometry": geometry, "original_frame": len(frames) + 1})
    if not frames:
        raise ValueError("empty dataset: %s" % path)
    return frames


def split_indices(size, fraction):
    # Spread the rounded validation count uniformly through the prefix.
    # For an exact 20% split this preserves original indices 5,10,... (1-based).
    if size < 2 or not 0 < fraction < 1:
        raise ValueError("Need size >= 2 and 0 < validation fraction < 1")
    valid_count = (2 * size * fraction.numerator + fraction.denominator) // (2 * fraction.denominator)
    valid_count = max(1, min(size - 1, valid_count))
    valid = [i for i in range(size)
             if ((i + 1) * valid_count // size > i * valid_count // size)]
    valid_set = set(valid)
    train = [i for i in range(size) if i not in valid_set]
    return train, valid


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                    formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=Path("train.xyz"))
    parser.add_argument("--out", type=Path, default=Path("benchmark_runs"))
    parser.add_argument("--sizes", nargs="+", default=["all"],
                        help="Structure prefix counts >=2, or all (default)")
    parser.add_argument("--methods", nargs="+", choices=("nep", "mace", "mace_mp0"),
                        default=["nep", "mace", "mace_mp0"], help="Only create these method folders")
    parser.add_argument("--mace-template", type=Path, help="MACE YAML template (default: package root)")
    parser.add_argument("--nep-template", type=Path, help="NEP template (default: package root)")
    parser.add_argument("--valid-fraction", default="0.2", help="Fraction of each prefix held out; default 0.2 (train:valid=8:2)")
    parser.add_argument("--test", type=Path, help="Independent final-test data, stored but not used for training/model selection")
    defaults = software_defaults()
    for key, default in defaults.items():
        parser.add_argument("--" + key.replace("_", "-"), default=default,
                            help="Path recorded in the manifest (default: %(default)s)")
    args = parser.parse_args()
    software = {}
    for key in defaults:
        value = getattr(args, key)
        software[key] = str(Path(value).expanduser().resolve()) if value else ""
    root = args.out.resolve()
    if root.exists():
        parser.error("Output exists; select a new --out. No files overwritten: %s" % root)
    try:
        code_dir = Path(__file__).resolve().parent
        mace_template = args.mace_template or code_dir.parent / "mace.yaml"
        nep_template = args.nep_template or code_dir.parent / "nep.in"
        required_templates = ([nep_template] if "nep" in args.methods else []) + (
            [mace_template] if any(method != "nep" for method in args.methods) else [])
        missing = [str(path) for path in required_templates if not path.is_file()]
        if missing:
            raise ValueError("Missing config templates beside prepare_benchmark.py: %s. "
                             "Copy/extract the full script bundle into this directory."
                             % ", ".join(missing))
        fraction = Fraction(args.valid_fraction)
        if not 0 < fraction < 1:
            raise ValueError("valid fraction must lie between 0 and 1")
        frames = read_blocks(args.input.resolve())
        if any(value.lower() == "all" for value in args.sizes):
            if len(args.sizes) != 1:
                raise ValueError("Use all alone, or supply integer structure counts")
            sizes = [len(frames)]
        else:
            sizes = sorted(set(int(value) for value in args.sizes))
        if not sizes or sizes[0] < 2:
            raise ValueError("Each size must be at least 2")
        methods = list(dict.fromkeys(args.methods))
        if len(frames) < max(sizes):
            raise ValueError("Need %d source frames but found %d; do not silently substitute failed directories"
                             % (max(sizes), len(frames)))
        has_ids = all(re.fullmatch(r"dir_[0-9]{6}", frame["source"]) for frame in frames)
        if has_ids:
            if len(set(frame["source"] for frame in frames)) != len(frames):
                raise ValueError("duplicate numbered source directory labels")
            frames.sort(key=lambda f: int(f["source"].split("_")[-1]))
        frames = frames[:max(sizes)]
        kinds = {f["energy_kind"] for f in frames} - {"unspecified"}
        if len(kinds) > 1:
            raise ValueError("mixed energy conventions in training pool")
        elements = set().union(*(f["elements"] for f in frames))
        plans = []
        for size in sizes:
            train_idx, valid_idx = split_indices(size, fraction)
            if not train_idx or not valid_idx:
                raise ValueError("empty train or validation split at size %d" % size)
            prefix_elements = set().union(*(f["elements"] for f in frames[:size]))
            if set().union(*(frames[i]["elements"] for i in train_idx)) != prefix_elements:
                raise ValueError("training prefix %d does not include every element; ordered comparison is not valid" % size)
            if {frames[i]["geometry"] for i in train_idx} & {frames[i]["geometry"] for i in valid_idx}:
                raise ValueError("identical geometry appears in both train and validation at size %d" % size)
            plans.append((size, train_idx, valid_idx))
        final_test = read_blocks(args.test.resolve()) if args.test else []
        if final_test:
            if {f["geometry"] for f in frames} & {f["geometry"] for f in final_test}:
                raise ValueError("final test overlaps the training/validation pool")
            for size, train_idx, valid_idx in plans:
                trained_elements = set().union(*(frames[i]["elements"] for i in train_idx))
                if not set().union(*(f["elements"] for f in final_test)) <= trained_elements:
                    raise ValueError("final test has elements absent from N%d training" % size)
            if len(kinds | ({f["energy_kind"] for f in final_test} - {"unspecified"})) > 1:
                raise ValueError("final test uses a different energy convention")
        symbols = sorted(elements, key=atomic_numbers.get)
        nep_template_text = nep_template.read_text(encoding="utf-8") if "nep" in methods else ""
        nep_config = nep_template_text.replace("{num_types}", str(len(symbols))).replace("{elements}", " ".join(symbols))
        mace_config = mace_template.read_text(encoding="utf-8") if any(method != "nep" for method in methods) else ""
    except Exception as exc:
        parser.error(str(exc))

    root.mkdir(parents=True)
    if "nep" in methods:
        write_text(root / "nep.in", nep_config)
    if any(method != "nep" for method in methods):
        write_text(root / "mace.yaml", mace_config)
    manifest = {
        "schema_version": 1, "paths": software,
        "source": str(args.input.resolve()), "source_sha256": sha256(args.input),
        "ordering": "numeric source_dir" if has_ids else "input frame order",
        "size_meaning": "prefix count before validation holdout",
        "valid_fraction": float(fraction), "requested_valid_fraction": float(fraction),
        "validation_rounding": "floor(N * requested_fraction + 0.5), clamped to [1,N-1]",
        "split_policy": "uniform cumulative rounded validation count; deterministic; not necessarily nested across sizes",
        "elements": symbols, "energy_kind": sorted(kinds),
        "datasets": [], "experiments": [], "input_checksums": {}, "methods": methods,
        "targets": ["energy", "forces"], "seed_mace": "external MACE configuration",
        "nep_seed": "installed default (older versions use clock seed)",
    }
    for size, train_idx, valid_idx in plans:
        prefix_symbols = sorted(set().union(*(f["elements"] for f in frames[:size])), key=atomic_numbers.get)
        prefix_nep_config = nep_template_text.replace("{num_types}", str(len(prefix_symbols))).replace("{elements}", " ".join(prefix_symbols))
        ds = root / "datasets" / ("N%03d" % size)
        ds.mkdir(parents=True)
        for name, indices in (("train.xyz", range(size)), ("fit_train.xyz", train_idx), ("valid.xyz", valid_idx)):
            write_text(ds / name, "".join(frames[i]["text"] for i in indices))
        with (ds / "frame_map.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["ordered_index", "source_dir", "original_file_frame", "role"])
            for i in range(size):
                writer.writerow([i + 1, frames[i]["source"], frames[i]["original_frame"],
                                 "valid" if i in valid_idx else "train"])
        relative = ds.relative_to(root).as_posix()
        manifest["datasets"].append({"size": size, "prefix": relative + "/train.xyz",
                                     "train": relative + "/fit_train.xyz", "valid": relative + "/valid.xyz",
                                     "train_count": len(train_idx), "valid_count": len(valid_idx),
                                     "requested_valid_fraction": float(fraction),
                                     "actual_valid_fraction": len(valid_idx) / size, "elements": prefix_symbols})
        for method in methods:
            run = root / "runs" / ("N%03d" % size) / method
            run.mkdir(parents=True)
            shutil.copyfile(ds / "fit_train.xyz", run / "train.xyz")
            # NEP calls its in-training validation monitor test.xyz.
            shutil.copyfile(ds / "valid.xyz", run / ("test.xyz" if method == "nep" else "valid.xyz"))
            write_text(run / ("nep.in" if method == "nep" else "mace.yaml"),
                       prefix_nep_config if method == "nep" else mace_config)
            if final_test:
                write_text(run / "final_test.xyz", "".join(f["text"] for f in final_test))
            manifest["experiments"].append({"id": "N%03d_%s" % (size, method), "size": size,
                                            "method": method, "directory": run.relative_to(root).as_posix(),
                                            "train_count": len(train_idx), "valid_count": len(valid_idx)})
    # Protect the data and initial common settings between preparation and execution.
    for path in sorted(root.rglob("*")):
        if path.is_file() and (path.suffix in (".xyz", ".csv") or path.name == "nep.in"
                               or path == root / "mace.yaml"):
            manifest["input_checksums"][path.relative_to(root).as_posix()] = sha256(path)
    write_text(root / "benchmark_manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    with (root / "experiment_table.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "size", "method", "directory", "train_count", "valid_count"])
        writer.writeheader()
        writer.writerows(manifest["experiments"])
    print("Output: %s" % root)
    print("PREFIX  ACTUAL_TRAIN  VALIDATION")
    for size, train_idx, valid_idx in plans:
        print("%6d  %12d  %10d" % (size, len(train_idx), len(valid_idx)))
    print("Each datasets/Nxxx/train.xyz retains exactly the first N structures.")
    print("Each real run/train.xyz contains ONLY the actual training subset above.")
    print("Created %d experiment directories; no training/job submission performed." % len(manifest["experiments"]))
    if any(method != "nep" for method in methods):
        print("MACE run configs must be analyzed from the external YAML before training.")


if __name__ == "__main__":
    main()
