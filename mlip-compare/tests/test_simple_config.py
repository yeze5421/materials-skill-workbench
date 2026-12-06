import copy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mlip_compare_lib.config import ConfigError
from mlip_compare_lib.simple_config import expand


def test_full_config_passes_through():
    config = {"models": [{"id": "a"}, {"id": "b"}], "methods": [{"id": "x"}, {"id": "y"}],
              "test_sets": [{"id": "one"}, {"id": "two"}], "analysis": {"plot": {"language": "zh"}}}
    original = copy.deepcopy(config)
    assert expand(config, Path(".")) == original
    assert config == original


def test_advanced_override_preserves_lists_and_nested_analysis():
    config = {"output": "out", "models": [{"id": "one"}, {"id": "two"}],
              "methods": [{"id": "m1"}, {"id": "m2"}], "test_sets": [{"id": "a"}, {"id": "b"}],
              "conventions": {"energy_key": "E", "forces_key": "F", "stress_key": "S",
                              "stress_unit": "GPa", "stress_sign": "compressive_positive",
                              "energy_reference": "absolute"},
              "analysis": {"bootstrap": {"seed": 42}, "plot": {"language": "zh"}}}
    # Fully specified advanced models are passed to native validation.
    config["models"] = [{"id": x, "type": "custom", "backend": "my_backend", "method": "m1", "N": 10}
                        for x in ("one", "two")]
    result = expand(config, Path("."))
    assert result["models"] == config["models"]
    assert result["methods"] == config["methods"]
    assert result["test_sets"] == config["test_sets"]
    assert result["analysis"]["bootstrap"]["seed"] == 42
    assert result["analysis"]["bootstrap"]["n_resamples"] == 1000
    assert result["analysis"]["plot"] == {"language": "zh"}
    assert result["output_root"] == "out"


def test_unknown_information_is_reported_together(tmp_path):
    model = tmp_path / "unknown.bin"
    model.write_bytes(b"not a model")
    with pytest.raises(ConfigError) as error:
        expand({"model": str(model)}, tmp_path)
    for key in ("methods", "type", "backend", "stress_sign", "energy_key"):
        assert key in str(error.value)


def test_ambiguous_shortcut_and_list_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="model 或 models"):
        expand({"model": "x", "models": []}, tmp_path)


def test_overrides_patch_lists_without_dropping_other_models():
    data = {"output": "results", "models": [
        {"id": "a", "type": "nep", "backend": "pynep", "method": "m", "N": 3},
        {"id": "b", "type": "nep", "backend": "calorine", "method": "m", "N": 3}],
        "methods": [{"id": "m"}], "conventions": {"energy_key": "e", "forces_key": "f",
        "stress_key": "s", "stress_unit": "GPa", "stress_sign": "tensile_positive",
        "energy_reference": "absolute"},
        "overrides": {"models": [{"backend": "nep_exe", "executable": "/opt/nep"}]}}
    result = expand(data, Path("."))
    assert result["models"][0]["id"] == "a"
    assert result["models"][0]["backend"] == "nep_exe"
    assert result["models"][1] == data["models"][1]


def test_two_layer_input_and_parameter_provenance(tmp_path, monkeypatch):
    from mlip_compare_lib import simple_config
    from mlip_compare_lib.config import load_config
    from mlip_compare_lib.provenance import input_paths
    model, test, pool = (tmp_path / name for name in ("model.model", "test.xyz", "pool.xyz"))
    for path in (model, test, pool):
        path.write_text("fixture", encoding="utf-8")
    monkeypatch.setattr(simple_config, "_training_record", lambda _: (
        {"N": 1, "path": str(pool)}, {"training": {"seed": 123}}, tmp_path / "manifest.json"))
    monkeypatch.setattr(simple_config, "_conventions", lambda _: {
        "energy_key": "REF_energy", "forces_key": "force", "stress_key": "REF_stress",
        "energy_unit": "eV", "forces_unit": "eV/angstrom", "stress_unit": "eV/angstrom^3",
        "stress_sign": "tensile_positive", "energy_reference": "absolute"})
    params = tmp_path / "compare.yaml"
    params.write_text("device: cuda\nanalysis:\n  threads: 2\n", encoding="utf-8")
    source = tmp_path / "INPUT"
    source.write_text("skill: mlip-compare\ninputs:\n  model: model.model\n  test_set: test.xyz\n"
                      "parameters: compare.yaml\noutput: results\n"
                      "overrides:\n  analysis:\n    threads: 3\n", encoding="utf-8")
    expanded = load_config(source, check_paths=True)
    assert expanded["models"][0]["file"] == str(model)
    assert expanded["models"][0]["device"] == "cuda"
    assert expanded["analysis"]["threads"] == 3
    assert params in list(input_paths(expanded, source))
    params.write_text("device: cpu\n", encoding="utf-8")
    with pytest.raises(ValueError, match="参数文件已变更"):
        list(input_paths(expanded, source))


def test_two_layer_rejects_parameter_file_input_paths(tmp_path):
    from mlip_compare_lib.simple_config import _parameters
    path = tmp_path / "compare.yaml"
    path.write_text("overrides:\n  models:\n    - file: other.model\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="模型路径"):
        _parameters(path)


def test_parameter_file_rejects_duplicate_keys(tmp_path):
    from mlip_compare_lib.simple_config import _parameters
    path = tmp_path / "compare.yaml"
    path.write_text("device: cpu\ndevice: cuda\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="重复字段"):
        _parameters(path)


def test_parameter_model_overrides_do_not_remove_other_models(tmp_path):
    params = tmp_path / "compare.yaml"
    params.write_text("models:\n  - device: cuda\n", encoding="utf-8")
    data = {"parameters": "compare.yaml", "output": "results", "models": [
        {"id": "a", "type": "nep", "backend": "pynep", "method": "m", "N": 3},
        {"id": "b", "type": "nep", "backend": "calorine", "method": "m", "N": 3}],
        "methods": [{"id": "m"}], "conventions": {"energy_key": "e", "forces_key": "f",
        "stress_key": "s", "stress_unit": "GPa", "stress_sign": "tensile_positive",
        "energy_reference": "absolute"}}
    result = expand(data, tmp_path)
    assert result["models"][0]["device"] == "cuda"
    assert result["models"][1] == data["models"][1]
