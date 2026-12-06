"""Meaningful checks of explicit configuration and path handling."""
import copy
from pathlib import Path
import sys

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mlip_compare_lib.config import ConfigError, load_config, validate_config


def sample():
    return {
        "output_root": "results", "vasp_to_train": "vasp_to_train.py",
        "test_sets": [{"id": "test", "path": "test.xyz", "label": "Test",
                       "kind": "in_distribution_candidate", "in_distribution_methods": ["method"]}],
        "methods": [{"id": "method", "label": "Method", "aliases": ["explicit_alias"],
                     "train_sets": [{"N": 7, "path": "train.xyz", "split_record": "split.csv"}]}],
        "models": [{"id": "trained", "type": "nep", "method": "method", "N": 7,
                    "seed": None, "file": "model.txt", "backend": "calorine"}],
        "conventions": {"energy_key": "REF_energy", "forces_key": "force",
                        "stress_key": "REF_stress", "stress_unit": "eV/angstrom^3",
                        "stress_sign": "tensile_positive", "energy_reference": "absolute",
                        "vasp_energy_kind": "free"},
        "analysis": {"bootstrap": {"n_resamples": 15, "seed": 4, "unit": "structure"},
                     "thresholds": {}, "near_duplicate": {"rmsd_threshold": 0.03,
                                                           "round_decimals": 6}}
    }


def test_valid_config_expands_paths_relative_to_config_file_without_writing(tmp_path):
    d = sample()
    for path in ("vasp_to_train.py", "test.xyz", "train.xyz", "split.csv", "model.txt"):
        (tmp_path / path).touch()
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump(d), encoding="utf-8")
    result = load_config(cfg, check_paths=True)
    assert result["test_sets"][0]["path"] == str(tmp_path / "test.xyz")
    assert result["methods"][0]["train_sets"][0]["split_record"] == str(tmp_path / "split.csv")
    assert result["output_root"] == str(tmp_path / "results")
    assert not (tmp_path / "results").exists()


def test_unknown_or_missing_conventions_do_not_get_guessed():
    d = sample()
    d["conventions"]["stress_sign"] = None
    assert any("stress_sign" in e for e in validate_config(d))
    d["conventions"]["stress_sign"] = "probably tensile"
    assert any("stress_sign" in e for e in validate_config(d))
    d["conventions"]["vasp_energy_kind"] = "guessed"
    assert any("vasp_energy_kind" in e for e in validate_config(d))


def test_no_implicit_alias_merging_and_explicit_mappings_must_exist():
    d = sample()
    d["test_sets"][0]["in_distribution_methods"] = ["explicit_alias"]
    assert any("unknown method" in e for e in validate_config(d))
    d = sample()
    second = copy.deepcopy(d["methods"][0])
    second["id"] = "different"
    d["methods"].append(second)
    assert any("also belongs" in e for e in validate_config(d))


def test_arbitrary_method_and_size_require_no_code_change():
    d = sample()
    second = copy.deepcopy(d["methods"][0])
    second.update(id="new_source", label="New Source", aliases=[])
    second["train_sets"][0]["N"] = 37
    d["methods"].append(second)
    model = copy.deepcopy(d["models"][0])
    model.update(id="new_model", method="new_source", N=37, seed=3)
    d["models"].append(model)
    assert not validate_config(d)


def test_zeroshot_allows_absent_training_set_but_not_implicit_method():
    d = sample()
    d["models"][0].update(type="mace_mp0_zeroshot", method=None, N=None, backend="mace_torch")
    assert not validate_config(d)
    d["models"][0].update(method="missing", N=3)
    assert any("unknown or missing method" in e for e in validate_config(d))


def test_bad_bootstrap_and_nonfinite_threshold_are_reported():
    d = sample()
    d["analysis"]["bootstrap"]["unit"] = "atom"
    d["analysis"]["near_duplicate"]["rmsd_threshold"] = float("nan")
    errors = validate_config(d)
    assert any("unit" in e for e in errors)
    assert any("rmsd_threshold" in e for e in errors)


def test_extxyz_only_does_not_require_vasp_converter(tmp_path):
    d = sample()
    del d["vasp_to_train"]
    del d["conventions"]["vasp_energy_kind"]
    for path in ("test.xyz", "train.xyz", "split.csv", "model.txt"):
        (tmp_path / path).touch()
    assert validate_config(d, config_dir=tmp_path, check_paths=True) == []
    (tmp_path / "test_dir").mkdir()
    d["test_sets"][0]["path"] = "test_dir"
    errors = validate_config(d, config_dir=tmp_path, check_paths=True)
    assert any("vasp_to_train" in e for e in errors)
    assert any("vasp_energy_kind" in e for e in errors)


def test_threads_and_bootstrap_seed_cannot_be_invalid():
    d = sample()
    d["analysis"]["threads"] = 0
    d["analysis"]["bootstrap"]["seed"] = -1
    errors = validate_config(d)
    assert any("threads" in e for e in errors)
    assert any("bootstrap.seed" in e for e in errors)


@pytest.mark.parametrize("value", ["true", 0, 1, None, [], {}])
def test_synthetic_flag_must_be_boolean(value):
    d = sample()
    d["analysis"]["synthetic"] = value
    assert any("analysis.synthetic" in e for e in validate_config(d))


def test_synthetic_defaults_to_false_when_paths_are_resolved(tmp_path):
    from mlip_compare_lib.config import resolve_paths
    result = resolve_paths(sample(), tmp_path)
    assert result["analysis"]["synthetic"] is False
    d = sample()
    d["analysis"]["synthetic"] = True
    assert resolve_paths(d, tmp_path)["analysis"]["synthetic"] is True


def test_real_split_paths_must_be_paired_and_resolved(tmp_path):
    d = sample()
    ts = d["methods"][0]["train_sets"][0]
    ts["fit_path"] = "fit.xyz"
    assert any("together" in e for e in validate_config(d))
    ts["valid_path"] = "valid.xyz"
    from mlip_compare_lib.config import resolve_paths
    result = resolve_paths(d, tmp_path)
    assert result["methods"][0]["train_sets"][0]["fit_path"] == str(tmp_path / "fit.xyz")
    assert result["methods"][0]["train_sets"][0]["valid_path"] == str(tmp_path / "valid.xyz")


def test_near_duplicate_threshold_and_precision_are_bounded():
    d = sample()
    d["analysis"]["near_duplicate"] = {"rmsd_threshold": 0, "round_decimals": 13}
    errors = validate_config(d)
    assert any("rmsd_threshold" in e for e in errors)
    assert any("round_decimals" in e for e in errors)


def test_load_errors_are_explained_without_creating_result_directory(tmp_path):
    cfg = tmp_path / "bad.yaml"
    cfg.write_text(yaml.safe_dump(sample()), encoding="utf-8")
    with pytest.raises(ConfigError, match="missing file path"):
        load_config(cfg, check_paths=True)
    assert not (tmp_path / "results").exists()


def test_duplicate_yaml_keys_cannot_silently_override_scientific_conventions(tmp_path):
    cfg = tmp_path / "ambiguous.yaml"
    cfg.write_text("conventions:\n  stress_sign: tensile_positive\n  stress_sign: compressive_positive\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="duplicate key"):
        load_config(cfg)


@pytest.mark.parametrize("value", [None, [], "text", 42])
def test_top_level_requires_mapping(value):
    assert validate_config(value) == ["configuration: expected a mapping"]


@pytest.mark.parametrize("name", ["pooled", "macro"])
def test_test_set_reserved_names_are_rejected(name):
    d = sample()
    d["test_sets"][0]["id"] = name
    assert any("reserved aggregate" in error for error in validate_config(d))


def test_explicit_valid_plot_and_selfcheck_settings():
    d = sample()
    d["analysis"]["plot"] = {"language": "zh", "formats": ["svg", "pdf"]}
    d["analysis"]["selfcheck"] = {"displacement": 0.01, "strain": .001,
                                    "force_atol": 0.05, "stress_atol": .005,
                                    "rtol": .05, "seed": 0, "max_atoms": 16}
    assert validate_config(d) == []


@pytest.mark.parametrize("plot", [None, [], "text", {"language": "fr"},
                                  {"language": None}, {"language": []},
                                  {"formats": None}, {"formats": "svg"},
                                  {"formats": ["png"]}, {"formats": ["svg", "svg"]},
                                  {"formats": [["svg"]]}, {"langauge": "en"}])
def test_invalid_plot_settings_are_rejected(plot):
    d = sample()
    d["analysis"]["plot"] = plot
    assert any("analysis.plot" in error for error in validate_config(d))


@pytest.mark.parametrize("key,value", [
    ("displacement", 0), ("displacement", -1), ("displacement", float("nan")),
    ("displacement", True), ("displacement", float("inf")),
    ("strain", 0), ("strain", 1), ("strain", float("-inf")),
    ("force_atol", -1), ("force_atol", None), ("stress_atol", float("nan")),
    ("rtol", -0.01), ("rtol", 1), ("rtol", float("nan")),
    ("seed", -1), ("seed", True), ("seed", 1.2),
    ("max_atoms", 0), ("max_atoms", True), ("max_atoms", 4.2),
    ("dispacement", 0.01),
])
def test_invalid_selfcheck_settings_are_rejected(key, value):
    d = sample()
    d["analysis"]["selfcheck"] = {key: value}
    assert any("analysis.selfcheck" in error for error in validate_config(d))


@pytest.mark.parametrize("value", [None, [], "text", 1])
def test_selfcheck_settings_require_mapping(value):
    d = sample()
    d["analysis"]["selfcheck"] = value
    assert any("analysis.selfcheck" in error for error in validate_config(d))


def test_duplicate_method_size_is_rejected_without_explicit_dataset_identity():
    data = sample()
    data["methods"][0]["train_sets"].append({"N": 7, "path": "other.xyz"})
    assert any("duplicate size" in message for message in validate_config(data))
