import json
import os
from pathlib import Path
import sys
import types

import numpy as np
import pytest
from ase import Atoms

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE), str(BASE / "scripts")]
from adapters.nep import nep_virial_to_ase_stress
from mlip_compare_lib.prediction import finite_difference, _write_npz, _load_cache, _read_converter
from mlip_compare_lib.data_validation import _read_converter as trusted_converter


class Harmonic:
    backend_versions = {"backend": "synthetic"}

    def __init__(self, reverse_stress=False, reverse_force=False):
        self.reverse_stress = reverse_stress
        self.reverse_force = reverse_force

    def predict(self, atoms):
        p = atoms.positions
        tensor = p.T @ p / atoms.get_volume()
        s = np.array([tensor[0, 0], tensor[1, 1], tensor[2, 2],
                      tensor[1, 2], tensor[0, 2], tensor[0, 1]])
        return {"energy": float(np.sum(p * p) / 2),
                "forces": p if self.reverse_force else -p,
                "stress": -s if self.reverse_stress else s}


def sample():
    return Atoms("H2", positions=[[1., 2., 3.], [1.5, 2.5, 4.]], cell=[5, 5, 5], pbc=True)


def test_finite_difference_accepts_consistent_force_and_stress():
    result = finite_difference(Harmonic(), sample(), force_atol=1e-5, stress_atol=1e-6, rtol=1e-5)
    assert result["passed"] is True
    assert max(result["stress"]["abs_error"]) < 1e-6


def test_finite_difference_rejects_sign_errors():
    assert not finite_difference(Harmonic(reverse_stress=True), sample(),
                                 force_atol=1e-5, stress_atol=1e-6)["passed"]
    assert not finite_difference(Harmonic(reverse_force=True), sample(),
                                 force_atol=1e-5, stress_atol=1e-6)["passed"]


def test_nep_virial_conversion_order_sign_and_units():
    actual = nep_virial_to_ase_stress([1, 2, 3, 4, 5, 6], 2, 4)
    np.testing.assert_allclose(actual, [-.5, -1, -1.5, -2.5, -3, -2])


def test_vasp_kbar_to_ev_angstrom_and_sign_on_confirmed_converter():
    import re
    sample = os.environ.get("VASP_TEST_SAMPLE")
    if not sample:
        pytest.skip("Set VASP_TEST_SAMPLE to run the optional converter comparison")
    path = Path(os.environ.get("VASP_CONVERTER", BASE.parent / "vasp-to-train" / "scripts" / "vasp_to_train.py"))
    folder = Path(sample)
    if not path.exists() or not (folder / "OUTCAR").exists():
        pytest.skip("user's confirmed converter or sample unavailable")
    convert = trusted_converter(path)
    record = convert(folder, "free")
    rows = [line for line in (folder / "OUTCAR").read_text(errors="replace").splitlines()
            if re.match(r"\s*in\s+kB\b", line)]
    assert rows
    values = [float(x) for x in rows[-1].split()[2:8]]  # xx yy zz xy yz zx, compression positive
    xx, yy, zz, xy, yz, zx = (-np.asarray(values) / 1602.176634)
    expected = np.array([[xx, xy, zx], [xy, yy, yz], [zx, yz, zz]])
    np.testing.assert_allclose(record["stress"], expected, atol=1e-12, rtol=1e-12)


def test_cache_npz_no_pickle_and_resumable(tmp_path):
    data = {"SYNTHETIC_1": {"reference_energy": -1., "predicted_energy": -1.1,
            "reference_forces": np.ones((2, 3)), "predicted_forces": np.ones((2, 3)) * 2,
            "reference_stress": np.arange(6.), "predicted_stress": np.arange(6.) + 1}}
    path = tmp_path / "SYNTHETIC_cache.npz"
    _write_npz(path, data, {"cache_key": "a", "status": "partial", "synthetic": True})
    with np.load(path, allow_pickle=False) as f:
        assert f["ids"].tolist() == ["SYNTHETIC_1"]
        assert json.loads(f["metadata_json"].item())["status"] == "partial"
    loaded = _load_cache(path, "a")
    np.testing.assert_allclose(loaded["SYNTHETIC_1"]["predicted_forces"], 2)
    with pytest.raises(ValueError):
        _load_cache(path, "different")


def test_pynep_adapter_fails_clearly_if_missing(tmp_path, monkeypatch):
    from adapters.ase_adapter import ASEAdapter
    monkeypatch.setitem(sys.modules, "pynep", None)
    model = tmp_path / "model"
    model.write_text("SYNTHETIC")
    with pytest.raises(RuntimeError, match="not installed"):
        ASEAdapter({"file": str(model), "type": "nep", "backend": "pynep"}, tmp_path)


def test_inconclusive_finite_difference_is_not_accepted():
    class Zero(Harmonic):
        def predict(self, atoms):
            return {"energy": 0., "forces": np.zeros((len(atoms), 3)), "stress": np.zeros(6)}
    with pytest.raises(ValueError, match="inconclusive"):
        finite_difference(Zero(), sample())


def test_nep_exec_prediction_only_synthetic(tmp_path):
    from adapters.nep import NEPExecutableAdapter
    model = tmp_path / "SYNTHETIC_model"
    model.write_text("nep4 1 H\n")
    executable = tmp_path / "SYNTHETIC_nep"
    executable.write_text("""#!/usr/bin/env python3
from pathlib import Path
assert Path("nep.in").read_text() == "type 1 H\\nprediction 1\\n"
assert Path("nep.txt").is_file()
Path("energy_train.out").write_text("1.5 0\\n")
Path("force_train.out").write_text("1 2 3 0 0 0\\n4 5 6 0 0 0\\n")
Path("virial_train.out").write_text("1 2 3 4 5 6 0 0 0 0 0 0\\n")
""")
    executable.chmod(0o755)
    model_hash = model.read_bytes()
    adapter = NEPExecutableAdapter({"type": "nep", "backend": "nep_exe",
                                   "file": str(model), "executable": str(executable)}, tmp_path / "scratch")
    output = adapter.predict(sample())
    assert output["energy"] == 3.0
    np.testing.assert_array_equal(output["forces"], [[1, 2, 3], [4, 5, 6]])
    np.testing.assert_allclose(output["stress"], [-.016, -.032, -.048, -.08, -.096, -.064])
    assert model.read_bytes() == model_hash
    assert list((tmp_path / "scratch").iterdir()) == []


def test_verification_selfcheck_prediction_cache_and_staleness(tmp_path, monkeypatch):
    from test_cli import synthetic_config, run_cli
    from mlip_compare_lib.config import load_config
    from mlip_compare_lib import prediction
    config_path, inputs = synthetic_config(tmp_path)
    from ase.io import read, write
    training_frames = read(inputs / "train.xyz", index=":", format="extxyz")
    for atoms in training_frames:
        atoms.positions[1, 1:] = [0.3, 0.4]
    write(inputs / "train.xyz", training_frames, format="extxyz")
    config_data = __import__("yaml").safe_load(config_path.read_text())
    config_data["analysis"]["selfcheck"] = {"stress_atol": 0.000001}
    config_path.write_text(__import__("yaml").safe_dump(config_data))
    result = run_cli("--config", config_path)
    assert result.returncode == 0, result.stdout + result.stderr
    validation_run = next((tmp_path / "results" / "SYNTHETIC").iterdir())
    config = load_config(config_path, check_paths=True)
    monkeypatch.setattr(prediction, "create_adapter", lambda model, workdir: Harmonic())
    selfcheck_run = tmp_path / "SYNTHETIC_selfcheck"
    check = prediction.run_selfcheck(config, config_path, validation_run, selfcheck_run)
    assert check["status"] == "passed", check
    prediction_run = tmp_path / "SYNTHETIC_predict"
    first = prediction.run_predict(config, config_path, validation_run, selfcheck_run, prediction_run)
    assert first["status"] == "complete"
    paths = prediction.verify_prediction_run(config, config_path, validation_run, selfcheck_run, prediction_run)
    assert len(paths) == 1
    second_run = tmp_path / "SYNTHETIC_predict2"
    second = prediction.run_predict(config, config_path, validation_run, selfcheck_run, second_run, [prediction_run])
    assert second["outputs"][0]["cache_source"] is not None
    prediction.verify_prediction_run(config, config_path, validation_run, selfcheck_run, second_run)
    second_path = Path(second["outputs"][0]["file"])
    good_bytes = second_path.read_bytes()
    second_path.write_bytes(good_bytes + b"tamper")
    with pytest.raises(ValueError, match="hash changed"):
        prediction.verify_prediction_run(config, config_path, validation_run, selfcheck_run, second_run)
    second_path.write_bytes(good_bytes)
    with (inputs / "test.xyz").open("a") as stream:
        stream.write("\\n")
    with pytest.raises(ValueError, match="Inputs changed"):
        prediction.verify_prediction_run(config, config_path, validation_run, selfcheck_run, prediction_run)


def test_pynep_ase_backend_receives_local_model_without_fallback(tmp_path, monkeypatch):
    from adapters.ase_adapter import ASEAdapter
    from ase.calculators.calculator import Calculator, all_changes
    import importlib.metadata
    used = []
    class SyntheticNEP(Calculator):
        implemented_properties = ["energy", "forces", "stress"]
        def __init__(self, model_file):
            super().__init__()
            used.append(model_file)
        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results = {"energy": 1., "forces": np.ones((len(atoms), 3)), "stress": np.ones(6)}
    module = types.ModuleType("pynep")
    submodule = types.ModuleType("pynep.calculate")
    submodule.NEP = SyntheticNEP
    module.calculate = submodule
    monkeypatch.setitem(sys.modules, "pynep", module)
    monkeypatch.setitem(sys.modules, "pynep.calculate", submodule)
    original_version = importlib.metadata.version
    monkeypatch.setattr(importlib.metadata, "version",
        lambda name: "SYNTHETIC" if name == "pynep" else original_version(name))
    model = tmp_path / "SYNTHETIC_model"
    model.write_text("SYNTHETIC")
    adapter = ASEAdapter({"file": str(model), "type": "nep", "backend": "pynep"}, tmp_path)
    result = adapter.predict(sample())
    assert used == [str(model)] and result["energy"] == 1.
    assert result["stress"].shape == (6,) and result["forces"].shape == (2, 3)


def test_synthetic_harmonic_cannot_run_as_real_data(tmp_path):
    from mlip_compare_lib.prediction import _construct_adapter
    model_file = tmp_path / "SYNTHETIC_model.json"
    model_file.write_text(json.dumps({"spring_constant": 1., "energy_offset": 2.}))
    model = {"file": str(model_file), "type": "custom", "backend": "synthetic_harmonic"}
    for config in ({}, {"analysis": {"synthetic": False}}):
        with pytest.raises(ValueError, match="requires analysis.synthetic"):
            _construct_adapter(model, tmp_path, config)
    adapter = _construct_adapter(model, tmp_path, {"analysis": {"synthetic": True}})
    result = finite_difference(adapter, sample(), force_atol=1e-5, stress_atol=1e-6)
    assert result["passed"]
