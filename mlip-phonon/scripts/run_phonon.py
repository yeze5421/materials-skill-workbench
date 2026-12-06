#!/usr/bin/env python3
"""Evaluate local MACE models on the same finite-displacement phonon benchmark."""
import argparse
import csv
import hashlib
import json
import os
import re
import tempfile
from contextlib import chdir
from importlib.metadata import version
from pathlib import Path

import numpy as np
import phonopy
import seekpath
import yaml
from filelock import FileLock, Timeout


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def json_file(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def config_for(path):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("The configuration must be a YAML mapping")
    base = path.resolve().parent
    data["reference"] = str((base / data["reference"]).resolve(strict=True))
    if not Path(data["reference"]).is_file():
        raise ValueError("The Phonopy reference must be a regular file")
    data["output_root"] = str((base / data["output_root"]).resolve())
    data.setdefault("dtype", "float64")
    data.setdefault("device", "cuda")
    data.setdefault("nac", "off")
    if data["nac"] is False:
        data["nac"] = "off"
    if data["nac"] not in ("off", "reference"):
        raise ValueError("nac must be off or reference")
    if data["dtype"] not in ("float32", "float64") or not re.fullmatch(r"cpu|cuda(:\d+)?", data["device"]):
        raise ValueError("Unsupported device or dtype")
    for k, v in (("mesh", [8,8,8]), ("band_points", 51), ("low_frequency_thz", 3.0),
                 ("imaginary_threshold_thz", -0.1), ("displacement_angstrom", 0.01)):
        data.setdefault(k, v)
    if (not isinstance(data["mesh"], list) or len(data["mesh"]) != 3
            or any(type(n) is not int or n < 1 for n in data["mesh"])):
        raise ValueError("mesh must contain three positive integers")
    if not isinstance(data["band_points"], int) or data["band_points"] < 2:
        raise ValueError("band_points must be at least 2")
    if not (0 < data["low_frequency_thz"] < np.inf and -np.inf < data["imaginary_threshold_thz"] < 0
            and 0 < data["displacement_angstrom"] < np.inf):
        raise ValueError("Invalid frequency thresholds or displacement")
    if not isinstance(data.get("models"), list) or not data["models"]:
        raise ValueError("At least one model is required")
    ids = set()
    for model in data["models"]:
        ident = model["id"]
        if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", ident)
                or ident.lower() in ids or ident.lower() == "dft"):
            raise ValueError(f"Unsafe or duplicate model ID: {ident}")
        if model.get("trusted") is not True:
            raise ValueError(f"Only explicitly trusted local MACE model files are supported: {ident}")
        ids.add(ident.lower())
        model["file"] = str((base / model["file"]).resolve(strict=True))
        if not Path(model["file"]).is_file():
            raise ValueError(f"The weight for {ident} must be a regular file")
        model.setdefault("label", ident)
    return data


def finite(a, desc):
    arr = np.asarray(a, dtype=float)
    if not arr.size or not np.isfinite(arr).all():
        raise ValueError(f"Nonfinite or empty {desc}")
    return arr


def has_displacement_forces(ph):
    dataset = ph.dataset or {}
    if "first_atoms" not in dataset:
        return "forces" in dataset
    present = ["forces" in item for item in dataset["first_atoms"]]
    if any(present) and not all(present):
        raise ValueError("Incomplete DFT forces in the reference displacement set")
    return bool(present) and all(present)


def load_reference(cfg):
    # Phonopy can otherwise discover stray BORN/FORCE_SETS/FORCE_CONSTANTS in cwd.
    with tempfile.TemporaryDirectory() as temp, chdir(temp):
        ph = phonopy.load(cfg["reference"], produce_fc=False, is_nac=False,
                          symmetrize_fc=False, is_compact_fc=False)
    if ph.calculator not in (None, "vasp"):
        raise ValueError("Only VASP-compatible Å / eV / amu Phonopy input is supported")
    if cfg["nac"] == "reference":
        if ph.nac_params is None:
            # Phonopy versions differ on whether is_nac=False keeps embedded NAC.
            with tempfile.TemporaryDirectory() as temp, chdir(temp):
                nac_ref = phonopy.load(cfg["reference"], produce_fc=False, is_nac=True,
                                       symmetrize_fc=False, is_compact_fc=False)
            if nac_ref.nac_params is None:
                raise ValueError("reference NAC requested but the YAML contains no Born/dielectric data")
            ph.nac_params = nac_ref.nac_params
    else:
        ph.nac_params = None
    if ph.force_constants is None and not has_displacement_forces(ph):
        raise ValueError("The reference YAML must include DFT displacements+forces or force constants")
    if not ph.dataset:
        ph.generate_displacements(distance=cfg["displacement_angstrom"], is_plusminus=True)
    if "first_atoms" not in ph.dataset:
        raise ValueError("This runner expects symmetry-reduced single-atom finite displacements (type 1)")
    if not ph.supercells_with_displacements or any(c is None for c in ph.supercells_with_displacements):
        raise ValueError("No valid displacement supercells in the reference")
    return ph


def q_sampling(ph, cfg):
    # Seekpath converts from its standardized crystal back to the supplied primitive basis.
    p = ph.primitive
    path = seekpath.get_path_orig_cell((p.cell, p.scaled_positions, p.numbers))
    segments = path["path"]
    nodes = path["point_coords"]
    bands = [np.linspace(nodes[a], nodes[b], cfg["band_points"]) for a, b in segments]
    mesh = np.array(cfg["mesh"])
    grid = (np.indices(mesh).reshape(3, -1).T + 0.5) / mesh
    grid -= np.floor(grid + 0.5)
    return segments, bands, grid


def get_forces(cell, calculator):
    from ase import Atoms
    atoms = Atoms(numbers=cell.numbers, masses=cell.masses, scaled_positions=cell.scaled_positions,
                  cell=cell.cell, pbc=True)
    atoms.calc = calculator
    forces = finite(atoms.get_forces(), "predicted forces")
    if forces.shape != (len(atoms), 3):
        raise ValueError("Wrong shape for predicted forces")
    return forces


def mace_forces(ph, model, cfg):
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import torch
    from mace.calculators import MACECalculator
    if cfg["device"].startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    calculator = MACECalculator(model_paths=model["file"], device=cfg["device"],
                                default_dtype=cfg["dtype"])
    f0 = get_forces(ph.supercell, calculator)
    results = []
    cells = ph.supercells_with_displacements
    for i, cell in enumerate(cells, start=1):
        results.append(get_forces(cell, calculator))
        print(f"[{model['id']}] forces {i}/{len(cells)}", flush=True)
    return np.stack(results), f0


def fit(ph, forces):
    # The same translational drift removal and single-atom symmetry solver are used for DFT/ML.
    centered = forces - forces.mean(axis=1, keepdims=True)
    ph.forces = np.ascontiguousarray(centered)
    ph.produce_force_constants(calculate_full_force_constants=True, fc_calculator="traditional",
                               show_drift=False)


def spectrum(ph, bands, mesh):
    ph.run_qpoints(mesh)
    mesh_freq = finite(ph.qpoints.frequencies, "mesh frequencies").copy()
    ph.run_band_structure(bands, is_band_connection=False)
    band_freq = finite(ph.band_structure.frequencies, "band frequencies").copy()
    return mesh_freq, band_freq


def complete(directory):
    marker = directory / "complete.json"
    if not marker.exists():
        return False
    hashes = json.loads(marker.read_text(encoding="utf-8"))
    for name, expected in hashes.items():
        if digest(directory / name) != expected:
            raise ValueError(f"Stored output changed: {directory/name}")
    return True


def save_arrays(folder, arrays):
    folder.mkdir(exist_ok=True)
    files = {}
    for key, arr in arrays.items():
        name = f"{key}.npy"
        target = folder / name
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as out:
            tmp = Path(out.name)
            np.save(out, arr, allow_pickle=False)
        tmp.replace(target)
        files[name] = digest(target)
    json_file(folder/"complete.json", files)


def evaluate_one(root, cfg, model, mesh, bands):
    ident = "DFT" if model is None else model["id"]
    folder = root / ident
    if complete(folder):
        print(f"[{ident}] reusing verified arrays", flush=True)
        return
    ph = load_reference(cfg)
    arrays = {}
    if model is None:
        if has_displacement_forces(ph):
            raw = finite(ph.forces, "DFT forces")
            arrays["displacement_forces"] = raw.copy()
            fit(ph, raw)
    else:
        raw, f0 = mace_forces(ph, model, cfg)
        arrays["displacement_forces"] = raw
        arrays["undisplaced_forces"] = f0
        fit(ph, raw - f0[None, :, :])
    ph.symmetrize_force_constants(level=1, show_drift=False)
    arrays["force_constants"] = finite(ph.force_constants, "harmonic FC")
    arrays["mesh_frequencies"], arrays["band_frequencies"] = spectrum(ph, bands, mesh)
    save_arrays(folder, arrays)


def summary(freq, ref, cfg):
    low = (ref > 0) & (ref <= cfg["low_frequency_thz"])
    difference = np.abs(freq - ref)
    return [int(freq.size), float(difference.mean()), int(low.sum()),
            float(difference[low].mean()) if low.any() else None,
            int(np.sum(freq < cfg["imaginary_threshold_thz"])),
            float(np.mean(freq < cfg["imaginary_threshold_thz"])), float(freq.min())]


def csv_rows(path, header, rows):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as output:
        w = csv.writer(output)
        w.writerow(header)
        w.writerows(rows)
    temp.replace(path)


def plot_and_report(root, cfg, ph, segments, bands, mesh):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    ids = ["DFT"] + [m["id"] for m in cfg["models"]]
    names = {m["id"]: m["label"] for m in cfg["models"]}
    names["DFT"] = "DFT"
    mesh_freqs = {i:np.load(root/i/"mesh_frequencies.npy") for i in ids}
    band_freqs = {i:np.load(root/i/"band_frequencies.npy") for i in ids}
    rows = [[i, names[i], *summary(mesh_freqs[i], mesh_freqs["DFT"], cfg)] for i in ids]
    csv_rows(root/"phonon_metrics.csv",
             ["id","model","mode_q_count","frequency_mae_THz","low_mode_q_count",
              "low_frequency_mae_THz","imaginary_count","imaginary_fraction","minimum_frequency_THz"], rows)
    csv_rows(root/"mesh_frequencies.csv", ["q1","q2","q3","branch_sorted_1based",*ids],
             ([*q, branch+1, *[mesh_freqs[i][iq,branch] for i in ids]]
              for iq,q in enumerate(mesh) for branch in range(mesh_freqs["DFT"].shape[-1])))
    rec = 2*np.pi*np.linalg.inv(ph.primitive.cell).T
    distance = []
    labels = []
    ticks = []
    offset = 0.
    for idx, ((start,end), qs) in enumerate(zip(segments, bands)):
        xs = np.linalg.norm((qs - qs[0]) @ rec, axis=1) + offset
        if idx == 0:
            ticks.append(offset); labels.append(start)
        elif start != segments[idx-1][1]:
            labels[-1] += "|" + start
        ticks.append(xs[-1]); labels.append(end)
        distance.append(xs)
        offset = xs[-1]
    csv_rows(root/"band_frequencies.csv",
             ["segment","start","end","q1","q2","q3","distance_A^-1","branch_sorted_1based",*ids],
             ([s+1, *segments[s], *q, distance[s][j], b+1, *[band_freqs[i][s,j,b] for i in ids]]
              for s, qs in enumerate(bands) for j,q in enumerate(qs)
              for b in range(band_freqs["DFT"].shape[-1])))
    ncol = min(2, len(cfg["models"]))
    nrow = (len(cfg["models"])+ncol-1)//ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.4*ncol, 3.6*nrow), sharey=True, squeeze=False,
                             constrained_layout=True)
    for ax, model in zip(axes.flat, cfg["models"]):
        ident = model["id"]
        for j, xs in enumerate(distance):
            ax.plot(xs, band_freqs[ident][j], color="#1d8694", lw=0.85, alpha=0.9)
            ax.plot(xs, band_freqs["DFT"][j], color="#343640", lw=0.65, ls="--", alpha=0.9)
        ax.axhline(0, color="#888", lw=0.6)
        ax.set_xticks(ticks, [s.replace("GAMMA","Γ") for s in labels], fontsize=8)
        ax.grid(axis="x", lw=0.5, alpha=0.45)
        ax.set_xlim(ticks[0], ticks[-1]); ax.set_title(names[ident])
        ax.set_ylabel("Frequency (THz)")
    for ax in list(axes.flat)[len(cfg["models"]):]:
        ax.remove()
    handles = [Line2D([0],[0],color="#343640",ls="--",label="DFT"),
               Line2D([0],[0],color="#1d8694",label="MACE")]
    axes.flat[0].legend(handles=handles, loc="best", frameon=False)
    fig.savefig(root/"phonon_bands.png",dpi=185)
    cutoff = cfg["low_frequency_thz"]
    lower = min(-0.08*cutoff, cfg["imaginary_threshold_thz"],
                1.05*min(float(f.min()) for f in band_freqs.values()))
    for ax in list(axes.flat)[:len(cfg["models"])]:
        ax.set_ylim(lower, cutoff)
    fig.suptitle(f"Low-frequency phonon bands (up to {cutoff:g} THz)")
    fig.savefig(root/"phonon_bands_low.png", dpi=185)
    plt.close(fig)


def run(cfg, execute):
    if cfg["device"].startswith("cuda"):
        import torch
        index = int(cfg["device"].split(":")[1]) if ":" in cfg["device"] else 0
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise RuntimeError(f"Requested CUDA device is unavailable: {cfg['device']}")
    ph = load_reference(cfg)
    segments, bands, mesh = q_sampling(ph, cfg)
    print(f"Benchmark: primitive={len(ph.primitive)} atoms, supercell={len(ph.supercell)} atoms, "
          f"displacements={len(ph.supercells_with_displacements)}, mesh={len(mesh)} unique q, "
          f"NAC={cfg['nac']}, models={len(cfg['models'])}", flush=True)
    if not execute:
        return
    package_names = ("phonopy","seekpath","numpy","spglib","mace-torch","torch","ase")
    identity = dict(reference_sha256=digest(Path(cfg["reference"])),
                    model_sha256={m["id"]:digest(Path(m["file"])) for m in cfg["models"]},
                    runner_sha256=digest(Path(__file__)), config=cfg,
                    versions={n:version(n) for n in package_names})
    token = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    root = Path(cfg["output_root"])/f"phonon_{token}"
    root.mkdir(parents=True,exist_ok=True)
    print(f"Output: {root}", flush=True)
    with FileLock(str(root/"run.lock"), timeout=0):
        manifest = dict(**identity, primitive_atoms=len(ph.primitive), supercell_atoms=len(ph.supercell),
                        displacements=len(ph.supercells_with_displacements), q_points=len(mesh),
                        segments=segments, supercell_matrix=ph.supercell_matrix.tolist(),
                        primitive_matrix=ph.primitive_matrix.tolist(),
                        force_processing="ML subtracts own undisplaced residual. DFT displacement forces as published; "
                        "no unpublished equilibrium forces assumed available. For finite datasets both remove "
                        "supercell mean force, solve traditional finite-displacement FC, then one Phonopy "
                        "translational/permutation symmetrization. FC-only references receive symmetrization only.",
                        reference_force_data="forces" if has_displacement_forces(ph) else "force_constants",
                        sampling="Uniform full half-grid-shifted reciprocal mesh, equal q weights, no Gamma on mesh. "
                        "At each q frequencies are paired by ascending signed frequency; no eigenvector tracking. "
                        "Low window is 0 < reference frequency <= cutoff. Imaginary fraction is signed f < threshold. "
                        "Band paths are SEEKPATH in reference primitive coordinates. Directional NAC on bands only if requested.")
        json_file(root/"manifest.json", manifest)
        try:
            for model in [None, *cfg["models"]]:
                evaluate_one(root, cfg, model, mesh, bands)
            plot_and_report(root,cfg,ph,segments,bands,mesh)
        except Exception as exc:
            json_file(root/"status.json",dict(status="failed",message=str(exc)))
            raise
        json_file(root/"status.json",dict(status="completed",models=len(cfg["models"]),mesh_points=len(mesh)))
        print(f"Completed: {root/'phonon_metrics.csv'}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = ap.parse_args()
    try:
        run(config_for(args.config),args.execute)
    except Timeout:
        ap.exit(2, "The same benchmark is already running.\n")

