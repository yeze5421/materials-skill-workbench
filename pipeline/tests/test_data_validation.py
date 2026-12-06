"""Behavior tests use synthetic, temporary structures only."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.io import read, write

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import mlip_compare_lib.data_validation as data_validation
from mlip_compare_lib.data_validation import fingerprint, validate_data


def frame(distance, *, sid=None, seed=None, convergence=True, force=True):
    atoms = Atoms("H2", positions=[[0, 0, 0], [distance, 0, 0]], cell=[10, 10, 10], pbc=True)
    atoms.info.update(REF_energy=-1.0, REF_stress=np.eye(3) * 0.01)
    if force:
        atoms.new_array("force", np.ones((2, 3)))
    if sid is not None:
        atoms.info["source_dir"] = sid
    if seed is not None:
        atoms.info["gen_seed"] = seed
    if convergence is not None:
        atoms.info["electronic_converged"] = convergence
    return atoms


def make_config(tmp_path, test_frames, *, threshold=None, split=True, train_seed=False):
    train = tmp_path / "train.xyz"
    test = tmp_path / "test.xyz"
    seeds = [1, 2, 3, 4, 5] if train_seed else [None] * 5
    write(train, [frame(0.7 + 0.3*i, sid=f"s{i}", seed=seeds[i]) for i in range(5)], format="extxyz")
    write(test, test_frames, format="extxyz")
    split_path = tmp_path / "frame_map.csv"
    if split:
        with split_path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["source_dir", "role"])
            for i in range(5):
                writer.writerow([f"s{i}", "valid" if i == 4 else "train"])
    return {"test_sets": [{"id": "test", "path": str(test)}],
        "methods": [{"id": "method", "train_sets": [{"N": 5, "path": str(train),
             "split_record": str(split_path) if split else None}]}],
        "conventions": {"energy_key": "REF_energy", "forces_key": "force", "stress_key": "REF_stress",
                        "stress_unit": "eV/angstrom^3", "stress_sign": "tensile_positive"},
        "analysis": {"near_duplicate": {"rmsd_threshold": threshold}, "generation_seed_key": "gen_seed"}}


def test_exact_overlap_is_error_and_near_matches_listed(tmp_path):
    conf = make_config(tmp_path, [frame(0.7, seed=9), frame(0.72, seed=10)],
                       threshold=0.03, train_seed=True)
    result = validate_data(conf)
    assert result["train_sets"][0]["split"]["status"] == "record_verified"
    assert any("actual fit/valid files not yet verified" in q for q in result["open_questions"])
    assert result["test_sets"][0]["accepted"] == 2
    assert len(result["leakage"]["exact"]) == 1
    assert len(result["leakage"]["near"]) == 1
    assert result["leakage"]["near"][0]["rmsd_A"] == pytest.approx(0.02 / np.sqrt(2))
    assert any("Exact" in message for message in result["errors"])
    assert result["seed_checks"][0]["status"] == "disjoint"
    json.dumps(result, allow_nan=False)


def test_missing_convergence_and_force_are_reported_not_silently_dropped(tmp_path):
    conf = make_config(tmp_path, [frame(1.23, convergence=None), frame(1.25, force=False)])
    result = validate_data(conf)
    subset = result["test_sets"][0]
    assert subset["total"] == 2 and subset["accepted"] == 0 and subset["excluded"] == 2
    reasons = " ".join(x["reason"] for x in subset["excluded_structures"])
    assert "convergence unverified" in reasons and "forces_key" in reasons
    assert result["seed_checks"][0]["status"] == "unverified"
    assert any("no accepted structures" in e for e in result["errors"])


def test_nonfinite_optional_training_stress_is_not_ignored(tmp_path):
    conf = make_config(tmp_path, [frame(3.5)])
    source = conf["methods"][0]["train_sets"][0]["path"]
    frames = read(source, index=":", format="extxyz")
    frames[0].info["REF_stress"][0, 0] = np.nan
    write(source, frames, format="extxyz")
    result = validate_data(conf)
    assert result["train_sets"][0]["excluded"] == 1
    assert "non-finite stress_key" in result["train_sets"][0]["excluded_structures"][0]["reason"]
    assert result["errors"]


def test_invalid_split_and_missing_near_threshold_are_explicit(tmp_path):
    conf = make_config(tmp_path, [frame(2.9)], split=False)
    result = validate_data(conf)
    assert result["train_sets"][0]["split"]["status"] == "unverified"
    assert any("Near-duplicate check not run" in q for q in result["open_questions"])
    conf["methods"][0]["train_sets"][0]["N"] = 10
    result = validate_data(conf)
    assert any("expected 10" in e for e in result["errors"])


def test_split_verification_uses_explicit_fit_valid_files(tmp_path):
    conf = make_config(tmp_path, [frame(3.5)])
    train_set = conf["methods"][0]["train_sets"][0]
    frames = read(train_set["path"], index=":", format="extxyz")
    fit, valid = tmp_path / "fit.xyz", tmp_path / "valid.xyz"
    write(fit, frames[:4], format="extxyz")
    write(valid, frames[4:], format="extxyz")
    train_set.update(fit_path=str(fit), valid_path=str(valid))
    assert validate_data(conf)["train_sets"][0]["split"]["status"] == "verified"
    frames[4].info["REF_energy"] += 1
    write(valid, frames[4:], format="extxyz")
    bad = validate_data(conf)
    assert bad["train_sets"][0]["split"]["status"] == "invalid"
    assert any("target values" in e for e in bad["errors"])


def test_element_coverage_uses_fit_not_held_out_validation(tmp_path):
    conf = make_config(tmp_path, [frame(3.5)])
    train_set = conf["methods"][0]["train_sets"][0]
    frames = read(train_set["path"], index=":", format="extxyz")
    frames[-1].symbols[0] = "O"  # only the validation frame contains oxygen
    write(train_set["path"], frames, format="extxyz")
    probe = frame(4.1)
    probe.symbols[0] = "O"
    write(conf["test_sets"][0]["path"], [probe], format="extxyz")
    unverified = validate_data(conf)
    assert any("fit-set element coverage unverified" in q for q in unverified["open_questions"])
    assert not any("unseen fit-set elements" in w for w in unverified["warnings"])
    fit, valid = tmp_path / "fit.xyz", tmp_path / "valid.xyz"
    write(fit, frames[:4], format="extxyz")
    write(valid, frames[4:], format="extxyz")
    train_set.update(fit_path=str(fit), valid_path=str(valid))
    report = validate_data(conf)
    assert any("unseen fit-set elements: O" in w for w in report["warnings"])


def test_energy_kind_missing_is_unverified_mixing_and_mismatch_are_errors(tmp_path):
    conf = make_config(tmp_path, [frame(3.5)])
    conf["conventions"]["vasp_energy_kind"] = "free"
    initial = validate_data(conf)
    assert any("frame(s) lack energy_kind" in x for x in initial["open_questions"])
    source = conf["methods"][0]["train_sets"][0]["path"]
    frames = read(source, index=":", format="extxyz")
    for atoms in frames:
        atoms.info["energy_kind"] = "free"
    frames[-1].info["energy_kind"] = "sigma0"
    write(source, frames, format="extxyz")
    result = validate_data(conf)
    assert any("Mixed energy_kind" in x for x in result["errors"])
    assert any("conflicts with conventions.vasp_energy_kind" in x for x in result["errors"])


def test_rounded_fingerprint_is_permutation_invariant():
    a = frame(0.7)
    b = a[[1, 0]]
    assert fingerprint(a) == fingerprint(b)


def test_periodic_cell_mismatch_is_unverified(tmp_path):
    target = frame(0.71)
    target.set_cell([11, 10, 10])
    result = validate_data(make_config(tmp_path, [target], threshold=0.1))
    assert result["leakage"]["unverified_pairs"] == 5
    assert any("incompatible PBC or cells" in x for x in result["open_questions"])


def test_equal_positions_with_different_cell_are_candidates_not_confirmed_overlap(tmp_path):
    target = frame(0.7)
    target.set_cell([11, 10, 10])
    result = validate_data(make_config(tmp_path, [target]))
    assert not result["leakage"]["exact"]
    assert len(result["leakage"]["position_matches_unverified"]) == 1
    assert not any("Exact train/test" in e for e in result["errors"])
    assert any("position matches have different cells or PBC" in q for q in result["open_questions"])


def test_converter_required_for_vasp_directories(tmp_path):
    conf = make_config(tmp_path, [frame(5.0)])
    vasp = tmp_path / "VASP"
    vasp.mkdir()
    conf["test_sets"][0]["path"] = str(vasp)
    result = validate_data(conf)
    assert result["test_sets"][0]["electronic_convergence"] == "unverified"
    assert any("requires converter" in e for e in result["errors"])


def test_converter_failures_preserve_reasons_and_never_write_inputs(tmp_path, monkeypatch):
    conf = make_config(tmp_path, [frame(5.0)])
    root = tmp_path / "vasp"
    for name in ("ok", "bad"):
        (root / name).mkdir(parents=True)
        (root / name / "POSCAR").write_text("synthetic placeholder")
    converter = tmp_path / "converter.py"
    converter.write_text("synthetic converter placeholder")
    def fake_loader(folder, energy_kind):
        if folder.name == "bad":
            raise ValueError("electronic convergence not confirmed")
        return dict(symbols=["H", "H"], positions=[[0,0,0],[5,0,0]],
                    cell=[[10,0,0],[0,10,0],[0,0,10]], energy=-1,
                    forces=[[1,1,1],[1,1,1]], stress=[[1,0,0],[0,1,0],[0,0,1]])
    monkeypatch.setattr(data_validation, "_read_converter", lambda path: fake_loader)
    conf["test_sets"][0]["path"] = str(root)
    conf["conventions"]["vasp_energy_kind"] = "free"
    before = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))
    result = validate_data(conf, converter_path=str(converter))
    after = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))
    assert before == after
    summary = result["test_sets"][0]
    assert (summary["total"], summary["accepted"], summary["excluded"]) == (2, 1, 1)
    assert "electronic convergence not confirmed" in summary["excluded_structures"][0]["reason"]


@pytest.mark.parametrize("unit,sign", [("GPa", "tensile_positive"),
                                       ("eV/angstrom^3", "compressive_positive")])
def test_vasp_converter_stress_mismatch_is_rejected(tmp_path, unit, sign, monkeypatch):
    conf = make_config(tmp_path, [frame(5.0)])
    root = tmp_path / "vasp"
    root.mkdir()
    converter = tmp_path / "converter.py"
    converter.write_text("synthetic converter placeholder")
    def should_not_load(folder, energy_kind):
        raise AssertionError("must not read before conventions match")
    monkeypatch.setattr(data_validation, "_read_converter", lambda path: should_not_load)
    conf["test_sets"][0]["path"] = str(root)
    conf["conventions"].update(vasp_energy_kind="free", stress_unit=unit, stress_sign=sign)
    report = validate_data(conf, converter_path=str(converter))
    assert any("declared stress unit and sign must match" in e for e in report["errors"])


def test_nested_vasp_candidates_produce_ambiguity_error(tmp_path, monkeypatch):
    conf = make_config(tmp_path, [frame(5.0)])
    root = tmp_path / "vasp"
    child = root / "nested"
    child.mkdir(parents=True)
    for folder in (root, child):
        (folder / "POSCAR").write_text("synthetic placeholder")
    converter = tmp_path / "converter.py"
    converter.write_text("synthetic converter placeholder")
    def should_not_load(folder, energy_kind):
        raise AssertionError("ambiguous candidates must be refused")
    monkeypatch.setattr(data_validation, "_read_converter", lambda path: should_not_load)
    conf["test_sets"][0]["path"] = str(root)
    conf["conventions"]["vasp_energy_kind"] = "free"
    result = validate_data(conf, converter_path=str(converter))
    assert any("ambiguous nested VASP candidates" in e for e in result["errors"])


def test_unreviewed_converter_is_not_executed(tmp_path):
    converter = tmp_path / "unreviewed.py"
    marker = tmp_path / "would_have_been_written"
    converter.write_text("from pathlib import Path\nPath(%r).write_text('bad')\n" % str(marker))
    with pytest.raises(ValueError, match="has not been reviewed"):
        data_validation._read_converter(converter)
    assert not marker.exists()
