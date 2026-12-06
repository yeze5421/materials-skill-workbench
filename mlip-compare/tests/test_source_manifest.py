"""Source-manifest provenance is bound to validation, never silently ignored."""
import json
from pathlib import Path
import sys

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mlip_compare_lib.config import ConfigError, load_config
from mlip_compare_lib.prediction import _verify_validation
from mlip_compare_lib.provenance import fingerprints, input_paths, runtime_metadata
from test_config import sample


def _configured_source(tmp_path):
    cfg_dir = tmp_path / "configuration"
    cfg_dir.mkdir()
    for filename in ("vasp_to_train.py", "test.xyz", "train.xyz", "split.csv", "model.txt"):
        (cfg_dir / filename).write_text("local test input\n", encoding="utf-8")
    lineage = cfg_dir / "lineage"
    lineage.mkdir()
    manifest = lineage / "merged_sources.json"
    manifest.write_text('{"sources": ["a", "b"]}\n', encoding="utf-8")
    raw = sample()
    raw["source_manifest"] = "lineage/merged_sources.json"
    config_path = cfg_dir / "compare.yaml"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return config_path, manifest


def test_source_manifest_is_resolved_fingerprinted_and_modification_rejected(tmp_path):
    config_path, source_manifest = _configured_source(tmp_path)
    config = load_config(config_path, check_paths=True)
    assert config["source_manifest"] == str(source_manifest.resolve())
    original = fingerprints(list(input_paths(config, config_path)))
    record = next(row for row in original if row["path"] == str(source_manifest.resolve()))
    assert record["size_bytes"] == source_manifest.stat().st_size
    assert record.get("sha256")

    validation = tmp_path / "validation"
    (validation / "04_data_tables").mkdir(parents=True)
    (validation / "manifest.json").write_text(json.dumps({
        "runtime": runtime_metadata(), "validation_status": "passed", "input_files": original,
    }), encoding="utf-8")
    (validation / "04_data_tables" / "validation.json").write_text(json.dumps({
        "errors": [], "approved_overrides": [],
    }), encoding="utf-8")
    (validation / "config_snapshot.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    assert _verify_validation(config, config_path, validation)

    source_manifest.write_text('{"sources": ["changed"]}\n', encoding="utf-8")
    changed = fingerprints(list(input_paths(config, config_path)))
    updated = next(row for row in changed if row["path"] == str(source_manifest.resolve()))
    assert updated["sha256"] != record["sha256"]
    with pytest.raises(ValueError, match="Inputs changed since validation"):
        _verify_validation(config, config_path, validation)


def test_source_manifest_missing_is_rejected_when_checking_paths(tmp_path):
    config_path, source_manifest = _configured_source(tmp_path)
    source_manifest.unlink()
    with pytest.raises(ConfigError, match="source_manifest"):
        load_config(config_path, check_paths=True)
    unchecked = load_config(config_path, check_paths=False)
    records = fingerprints(list(input_paths(unchecked, config_path)))
    assert any(row["path"] == str(source_manifest.resolve()) and "error" in row for row in records)
