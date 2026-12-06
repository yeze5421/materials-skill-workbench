"""Regressions for byte-different but scientifically equivalent test files."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from ase import Atoms
from ase.io import write

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plot_efs"))
from load_predictions import load_models


CONVENTIONS = dict(energy_key="REF_energy", forces_key="force", stress_key="REF_stress",
                   stress_unit="eV/angstrom^3", stress_sign="tensile_positive")


def structures(tag):
    rows = []
    for i in range(2):
        a = Atoms("HO", positions=[[0, 0, 0], [.7 + .1*i, .2, .3]], cell=[5, 6, 7], pbc=True)
        a.info.update(REF_energy=-2. + i, REF_stress=np.diag([.01, .02, .03]), frame_id=f"{tag}-{i}")
        a.arrays["force"] = np.array([[.1, .2, .3], [-.1, -.2, -.3]]) * (i+1)
        rows.append(a)
    return rows


def make_run(root, tag, *, native=False, change=None, mutate_cache=False):
    import yaml
    run = root / tag
    run.mkdir()
    frames = structures(tag)
    if change:
        change(frames)
    source = run / "test.xyz"
    write(source, frames, format="extxyz")
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if native:
        path = run / "predictions.npz"
        manifest = {"dataset": {"file": str(source), "sha256": sha,
                                "reference_keys": CONVENTIONS}}
    else:
        folder = run / "predictions"
        folder.mkdir()
        path = folder / "cache.npz"
        manifest = {"input_files": [{"path": str(source), "sha256": sha}]}
        (run / "config_snapshot.yaml").write_text(yaml.safe_dump({"conventions": CONVENTIONS}))
    (run / "manifest.json").write_text(json.dumps(manifest))
    units = {"energy": "eV", "forces": "eV/angstrom", "stress": "eV/angstrom^3"}
    meta = dict(stress_order=["xx", "yy", "zz", "yz", "xz", "xy"], stress_sign="tensile_positive",
                status="complete", total=2, failed=[])
    arrays = {}
    if native:
        arrays.update(frame_ids=np.array([a.info["frame_id"] for a in frames]), natoms=np.array([2, 2]),
                      frame_indices=np.arange(2), status=np.array(["success", "success"]))
        meta["units"] = units
    else:
        arrays.update(ids=np.array([f"{source}#{i}" for i in range(2)]), numbers_counts=np.array([2, 2]))
        meta.update(energy_unit=units["energy"], force_unit=units["forces"], stress_unit=units["stress"])
    values = dict(energy=np.array([a.info["REF_energy"] for a in frames]),
                  forces=np.concatenate([a.arrays["force"] for a in frames]),
                  stress=np.array([np.asarray(a.info["REF_stress"])[[0,1,2,1,0,0],[0,1,2,2,2,1]] for a in frames]))
    if mutate_cache:
        values["energy"] = values["energy"] + 1
    for prop, array in values.items():
        arrays["reference_"+prop] = array
        arrays["predicted_"+prop] = array + .001
    arrays["metadata_json"] = np.array(json.dumps(meta))
    np.savez(path, **arrays)
    return path, source


@pytest.mark.parametrize("native", [False, True])
def test_metadata_only_differences_keep_hashes_and_verify_all_frames(tmp_path, native):
    first, _ = make_run(tmp_path, "first", native=native)
    second, _ = make_run(tmp_path, "second")
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.rglob("*") if p.is_file()}
    audit = []
    data = load_models([first, second], identity_audit=audit)
    assert data["forces"].n_frames == 2
    assert len(audit) == 1
    assert audit[0]["left_original_sha256"] != audit[0]["right_original_sha256"]
    assert audit[0]["frames"] == 2
    assert audit[0]["atom_and_frame_order"] == "unchanged"
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == h for p, h in before.items())


def test_energy_only_plot_still_proves_all_dataset_targets(tmp_path):
    first, _ = make_run(tmp_path, "first")
    second, _ = make_run(tmp_path, "second")
    assert list(load_models([first, second], properties=["energy"])) == ["energy"]


@pytest.mark.parametrize("change", [
    lambda rows: rows[0].positions.__setitem__((0, 0), .01),
    lambda rows: rows[0].set_cell([5.1, 6, 7]),
    lambda rows: rows[0].set_pbc(False),
    lambda rows: rows[0].set_atomic_numbers([8, 1]),
    lambda rows: rows[0].info.__setitem__("REF_energy", -2.1),
    lambda rows: rows[0].arrays["force"].__setitem__((0, 0), .9),
    lambda rows: rows[0].info.__setitem__("REF_stress", np.diag([.02, .02, .03])),
    lambda rows: rows.reverse(),
    lambda rows: rows.pop(),
])
def test_real_physical_or_order_change_is_blocked(tmp_path, change):
    first, _ = make_run(tmp_path, "first")
    # The removed-frame case does not need a valid new cache to prove refusal.
    if change.__code__.co_names == ("pop",):
        second, source = make_run(tmp_path, "second")
        rows = structures("second")
        change(rows)
        write(source, rows, format="extxyz")
        manifest = source.parent / "manifest.json"
        doc = json.loads(manifest.read_text())
        doc["input_files"][0]["sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        manifest.write_text(json.dumps(doc))
    else:
        second, _ = make_run(tmp_path, "second", change=change)
    with pytest.raises(ValueError):
        load_models([first, second], properties=["energy"])


def test_unbound_changed_file_cannot_supply_geometry_proof(tmp_path):
    first, _ = make_run(tmp_path, "first")
    second, source = make_run(tmp_path, "second")
    source.write_text(source.read_text() + "\n")
    with pytest.raises(ValueError, match="哈希匹配"):
        load_models([first, second])


def test_missing_geometry_is_not_accepted_on_frame_count_or_reference_match(tmp_path):
    first, _ = make_run(tmp_path, "first")
    second, source = make_run(tmp_path, "second")
    source.unlink()
    with pytest.raises(ValueError, match="哈希匹配"):
        load_models([first, second])


def test_cache_references_must_match_bound_dataset(tmp_path):
    first, _ = make_run(tmp_path, "first", mutate_cache=True)
    second, _ = make_run(tmp_path, "second", mutate_cache=True)
    with pytest.raises(ValueError, match="缓存结构"):
        load_models([first, second])


def test_native_snapshot_works_when_original_path_is_missing(tmp_path):
    first, source = make_run(tmp_path, "first", native=True)
    source.rename(source.parent / "test_input_snapshot.xyz")
    second, _ = make_run(tmp_path, "second")
    assert load_models([first, second])["energy"].n_frames == 2


def test_same_test_file_old_path_still_works(tmp_path):
    first, _ = make_run(tmp_path, "first")
    assert load_models([first, first])["energy"].n_frames == 2


def test_tensor_storage_shape_difference_is_equivalent(tmp_path):
    first, _ = make_run(tmp_path, "first")
    second, source = make_run(tmp_path, "second")
    rows = structures("second")
    for row in rows:
        row.info["REF_stress"] = row.info["REF_stress"].reshape(9)
    write(source, rows, format="extxyz")
    manifest = source.parent / "manifest.json"
    doc = json.loads(manifest.read_text())
    doc["input_files"][0]["sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(doc))
    assert load_models([first, second])["stress"].n_frames == 2


def test_different_declared_energy_kind_is_blocked(tmp_path):
    first, _ = make_run(tmp_path, "first", change=lambda rows: [r.info.update(energy_kind="free") for r in rows])
    second, _ = make_run(tmp_path, "second", change=lambda rows: [r.info.update(energy_kind="zero") for r in rows])
    with pytest.raises(ValueError, match="能量定义"):
        load_models([first, second])


def test_missing_conventions_do_not_approve_equivalence(tmp_path):
    first, _ = make_run(tmp_path, "first")
    second, source = make_run(tmp_path, "second")
    (source.parent / "config_snapshot.yaml").write_text("{}")
    with pytest.raises(ValueError, match="缺少参考字段"):
        load_models([first, second])


def test_export_includes_original_hash_audit(tmp_path):
    import plot_omat_comparison as plotting
    first, _ = make_run(tmp_path, "first")
    second, _ = make_run(tmp_path, "second")
    output = tmp_path / "figures"
    args = plotting.parser_for_cli().parse_args([
        "--model", "one", str(first), "--model", "two", str(second),
        "--out", str(output), "--figures", "bars", "--formats", "png", "--language", "en", "--dpi", "40"])
    plotting.run(args)
    audit = json.loads((output / "input_identity_audit.json").read_text())
    assert audit["status"] == "passed"
    assert len(audit["verified_equivalences"]) == 1
    assert (output / "07_bars.png").is_file()
    assert (output / "08_metrics.csv").is_file()
    assert (output / "08_metrics_summary.csv").is_file()
    assert (output / "08_metrics_summary.md").is_file()
