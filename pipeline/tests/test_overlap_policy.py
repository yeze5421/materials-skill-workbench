"""Regression tests for an explicit and evidence-bound overlap exception."""
import copy
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mlip_compare_lib.overlap_policy import OVERLAP_ERROR, assess, overlap_digest


def sample():
    return [{"test_set":"ase", "test":"test/1", "method":"ase", "N":10, "train":"train#0"},
            {"test_set":"ase", "test":"test/2", "method":"ase", "N":20, "train":"train#1"}]


def cfg(records):
    return {"analysis":{"approved_overlap_pairs":[{"test_set":"ase", "method":"ase"}],
                         "approved_overlap_sha256":overlap_digest(records)}}


def test_only_previously_approved_records_are_exempted():
    rec = sample(); raw = {"errors":[OVERLAP_ERROR], "leakage":{"exact":rec}}
    before=copy.deepcopy(raw)
    blocked, approved = assess(raw, cfg(rec))
    assert not blocked and approved[0]["count"] == 2 and raw == before
    changed = copy.deepcopy(raw); changed["leakage"]["exact"].append(dict(rec[0], test="test/3"))
    assert assess(changed, cfg(rec))[0] == [OVERLAP_ERROR]
    changed = copy.deepcopy(raw); changed["leakage"]["exact"][0]["method"]="mc"
    assert assess(changed, cfg(rec))[0] == [OVERLAP_ERROR]


def test_other_errors_and_nonapproved_overlap_remain_blocking():
    rec = sample(); raw = {"errors":[OVERLAP_ERROR,"incomplete structure"], "leakage":{"exact":rec}}
    blocked, approval = assess(raw, cfg(rec))
    assert blocked == ["incomplete structure"] and approval
    assert assess(raw, {"analysis":{}})[0] == [OVERLAP_ERROR,"incomplete structure"]
    bad = {"errors":[OVERLAP_ERROR], "leakage":{"exact":[]}}
    assert assess(bad, cfg(rec))[0] == [OVERLAP_ERROR]


def test_cli_approval_requires_evidence_and_preserves_original_error(tmp_path):
    import json
    from test_cli import synthetic_config, run_cli
    config, _ = synthetic_config(tmp_path, overlapping=True)
    first = run_cli("--config", config)
    assert first.returncode == 1, first.stdout + first.stderr
    roots = tmp_path / "results" / "SYNTHETIC"
    prior, = roots.iterdir()
    no_evidence = run_cli("--config", config, "--allow-known-overlap", "t:m")
    assert no_evidence.returncode == 2
    second = run_cli("--config", config, "--allow-known-overlap", "t:m", "--approve-overlap-from", prior)
    assert second.returncode == 0, second.stdout + second.stderr
    fresh, = set(roots.iterdir()) - {prior}
    report = json.loads((fresh / "04_data_tables/SYNTHETIC_validation.json").read_text())
    manifest = json.loads((fresh / "SYNTHETIC_manifest.json").read_text())
    assert report["errors"] == [OVERLAP_ERROR] and report["blocking_errors"] == []
    assert len(report["leakage"]["exact"]) == 1
    assert report["approved_overrides"][0]["count"] == 1
    assert manifest["validation_status"] == "passed_with_warnings"
    assert "仅供探索" in (fresh / "SYNTHETIC_OPEN_QUESTIONS.md").read_text()
