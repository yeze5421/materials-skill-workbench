from pathlib import Path
import hashlib
import json
import sys

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_compare_job import validate_job
from mlip_compare_lib.config import ConfigError


def recorded_model(root, name, seed):
    run = root / name
    for directory in ("models", "inputs"):
        (run / directory).mkdir(parents=True)
    def save(path, content):
        path.write_text(content, encoding="utf8")
        return hashlib.sha256(path.read_bytes()).hexdigest()
    final = run / "models" / "final.model"
    manifest = {
        "status": "complete",
        "final_model": {"path": str(final), "sha256": save(final, name)},
        "resolved_config_sha256": save(run / "config_resolved.json", json.dumps(
            {"training": {"seed": seed, "foundation_model_elements": True}})),
        "data": {},
    }
    for material, frames in (("pool", 8), ("train", 6), ("valid", 2)):
        manifest["data"][material] = {"sha256": save(run / "inputs" / (material + ".xyz"), name),
                                      "frames": frames}
    manifest["frame_map"] = {"sha256": save(run / "inputs/frame_map.csv", name)}
    save(run / "manifest.json", json.dumps(manifest))
    return str(final.relative_to(root))


@pytest.fixture
def task(tmp_path):
    models = [{"id": n, "file": recorded_model(tmp_path, n, s), "label": n.title()}
              for n, s in (("mc", 123), ("ase", 45))]
    (tmp_path / "test.xyz").write_text(
        "1\nProperties=species:S:1:pos:R:3:force:R:3 REF_energy=0 REF_stress=0 "
        "energy_reference=absolute stress_sign=tensile_positive energy_unit=eV "
        "force_unit=eV/angstrom stress_unit=eV/angstrom^3\nH 0 0 0 0 0 0\n")
    return {"skill": "mlip-compare", "inputs": {"models": models, "test_set": "test.xyz"},
            "output": "results"}


def ready(root, task):
    path = root / "INPUT"
    path.write_text(yaml.safe_dump(task), encoding="utf8")
    return validate_job(path)


def test_sources_verified_per_entry_and_settings_applied_by_id(tmp_path, task):
    task["parameters"] = "settings.yaml"
    task["inputs"]["models"][0]["device"] = "cpu"
    task["overrides"] = {"models": [{"id": "ase", "dtype": "float64"}]}
    (tmp_path / "settings.yaml").write_text(yaml.safe_dump({
        "device": "cuda", "dtype": "float32", "models": [{"id": "ase", "label": "settings label"}]}))
    cfg = ready(tmp_path, task)
    rows = cfg["models"]
    assert [(m["id"], m["method"], m["seed"], m["device"], m["dtype"], m["label"]) for m in rows] == [
        ("mc", "source_mc", 123, "cpu", "float32", "Mc"),
        ("ase", "source_ase", 45, "cuda", "float64", "Ase")]
    assert [(s["id"], s["train_sets"][0]["path"]) for s in cfg["methods"]] == [
        ("source_mc", str(tmp_path / "mc/inputs/pool.xyz")),
        ("source_ase", str(tmp_path / "ase/inputs/pool.xyz"))]
    (tmp_path / "ase/inputs/valid.xyz").write_text("changed")
    with pytest.raises(ConfigError, match="校验不一致"):
        ready(tmp_path, task)


def test_verified_and_explicit_nep_train_pools_coexist(tmp_path, task):
    (tmp_path / "nep.txt").write_text("nep4 1 H\n")
    (tmp_path / "nep.xyz").touch()
    task["inputs"]["models"].append({"id": "third", "file": "nep.txt", "method": "manual",
                                     "N": 10, "backend": "calorine"})
    task["methods"] = [{"id": "manual", "label": "manual", "train_sets": [{"N": 10, "path": "nep.xyz"}]}]
    cfg = ready(tmp_path, task)
    assert [m["method"] for m in cfg["models"]] == ["source_mc", "source_ase", "manual"]
    assert cfg["models"][-1]["type"] == "nep"
    assert {m["id"] for m in cfg["methods"]} == {"source_mc", "source_ase", "manual"}


@pytest.mark.parametrize("overrides", [
    [{"id": "absent", "device": "cpu"}], [{"id": "ase"}, {"id": "ase"}],
    [{"id": "mc"}, {"device": "cuda"}], [{"file": "foo.model"}], [{}, {}, {}]])
def test_ambiguous_or_unbound_settings_rejected(tmp_path, task, overrides):
    task["overrides"] = {"models": overrides}
    with pytest.raises(ConfigError, match="models"):
        ready(tmp_path, task)


def test_one_and_many_are_mutually_exclusive(tmp_path, task):
    task["inputs"]["model"] = "file"
    with pytest.raises(ConfigError, match="同时"):
        ready(tmp_path, task)


def test_unknown_model_is_identified_in_missing_metadata(tmp_path, task):
    (tmp_path / "unrecorded").touch()
    task["inputs"]["models"].append({"id": "new_model", "file": "unrecorded"})
    with pytest.raises(ConfigError, match="new_model.*backend"):
        ready(tmp_path, task)


def test_shared_method_requires_user_to_declare_pool(tmp_path, task):
    for model in task["inputs"]["models"]:
        model["method"] = "same"
    with pytest.raises(ConfigError, match="共用"):
        ready(tmp_path, task)


def test_unverified_model_cannot_borrow_another_models_inferred_pool(tmp_path, task):
    (tmp_path / "nep.txt").write_text("nep4 1 H\n")
    task["inputs"]["models"].append({"id": "third", "file": "nep.txt", "backend": "calorine",
                                     "method": "source_mc", "N": 8})
    with pytest.raises(ConfigError, match="third.*methods"):
        ready(tmp_path, task)
