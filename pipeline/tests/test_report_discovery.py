import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mlip_compare_lib.discovery import discover
from mlip_compare_lib.report import build_report, write_report


def csv_file(path, rows, synthetic=False):
    fields = list(rows[0])
    if synthetic:
        keys = ["SYNTHETIC_" + k for k in fields]
        rows = [{"SYNTHETIC_" + k: v for k, v in row.items()} for row in rows]
    else:
        keys = fields
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def row(model, method, r2, low, high, rmse, rlo, rhi):
    return {"model": model, "model_type": "nep", "method": method, "N": 10, "seed": 0,
            "test_subset": "sample", "property": "force", "n_structs": 20,
            "n_values": 10, "R2": r2, "R2_ci_low": low, "R2_ci_high": high,
            "RMSE": rmse, "RMSE_ci_low": rlo, "RMSE_ci_high": rhi,
            "test_std": 1, "in_distribution": ""}


def test_discovery_never_merges_aliases_and_preserves_sources(tmp_path):
    for name in ("mc", "mc_rattle", "pymatgen", "pymatgent"):
        (tmp_path / name).mkdir()
    (tmp_path / "mc" / "train.xyz").write_text("input unchanged")
    (tmp_path / "mc" / "nep.txt").write_text("model unchanged")
    result = discover(tmp_path)
    assert {x["directory_name"] for x in result["mapping_suggestions"]} == {"mc", "mc_rattle", "pymatgen", "pymatgent"}
    assert all(x["proposed_method_id"] == x["directory_name"] and not x["confirmed"] for x in result["mapping_suggestions"])
    assert result["draft_config"]["methods"] == []
    assert (tmp_path / "mc" / "train.xyz").read_text() == "input unchanged"


def test_discovery_reports_symlinks_and_truncation(tmp_path):
    outside = tmp_path / "target"
    outside.mkdir()
    (outside / "POSCAR").write_text("SYNTHETIC")
    (outside / "OUTCAR").write_text("SYNTHETIC")
    link = tmp_path / "link"
    link.symlink_to(outside, target_is_directory=True)
    found = discover(tmp_path)
    assert str(link) in found["inventory"]["skipped_symlinks"]
    assert str(link) not in found["inventory"]["vasp_candidates"]
    assert discover(tmp_path, max_entries=1)["inventory"]["truncated"]


def test_report_marks_overlap_separately_and_checks_threshold_direction(tmp_path):
    tables = tmp_path / "04_data_tables"
    tables.mkdir()
    csv_file(tables / "metrics.csv", [row("a", "x", 0.8, 0.7, 0.9, 0.4, 0.2, 0.6),
                                      row("b", "y", 0.9, 0.8, 0.95, 0.2, 0.1, 0.3)])
    csv_file(tables / "paired_differences.csv", [{"model_a":"a", "model_b":"b", "metric":"RMSE", "test_subset":"sample", "ci_low":-0.1, "ci_high":0.2}])
    config = {"analysis": {"thresholds": {"R2": 0.75, "RMSE": 0.35}}, "models": [
        {"type":"nep", "method":"x", "N":10, "seed":0}]}
    val = {"test_sets":[{"id":"sample", "total":20, "accepted":20, "excluded":0,
                          "electronic_convergence":"verified"}], "seed_checks":[]}
    report, questions = build_report(config, val, tables)
    assert "区间重叠" in report and "包含 0" in report
    assert "RMSE 阈值 0.35，区间界限 0.6：未通过" in report
    assert "R2 阈值 0.75，区间界限 0.8：通过" in report
    assert "种子数不足" in report
    assert "未确认" in report
    assert any("种子" in q for q in questions)
    result = write_report(config, val, tmp_path)
    assert Path(result["report"]).is_file()
    with pytest.raises(FileExistsError):
        write_report(config, val, tmp_path)


def test_synthetic_report_rejects_unlabelled_tables_and_labels_header(tmp_path):
    tables = tmp_path / "04_data_tables"
    tables.mkdir()
    metrics = tables / "SYNTHETIC_metrics.csv"
    rows = [row("a", "x", .8, .7, .9, .2, .1, .3)]
    csv_file(metrics, rows, synthetic=False)
    with pytest.raises(ValueError):
        build_report({}, {}, tables, synthetic=True)
    csv_file(metrics, rows, synthetic=True)
    report, _ = build_report({}, {}, tables, synthetic=True)
    assert report.startswith("# SYNTHETIC")
    assert "| SYNTHETIC_模型 |" in report
    result = write_report({}, {}, tmp_path, synthetic=True)
    assert Path(result["report"]).name == "SYNTHETIC_README_report.md"


def test_report_supports_property_first_thresholds_and_preserves_unknown(tmp_path):
    tables = tmp_path / "04_data_tables"
    tables.mkdir()
    csv_file(tables / "metrics.csv", [row("a", "x", .8, .7, .9, .4, .2, .6)])
    cfg = {"models": [], "analysis": {"thresholds": {"force": {"R2_min": .6, "RMSE_max": .3}, "mystery": True}}}
    text, questions = build_report(cfg, {}, tables)
    assert "R2 阈值 0.6，区间界限 0.7：通过" in text
    assert "RMSE 阈值 0.3，区间界限 0.6：未通过" in text
    assert any("mystery" in q for q in questions)
    assert "泄漏检查尚无有效结果" in text


def test_report_surfaces_stress_diagnostic_without_modifying_sign(tmp_path):
    tables = tmp_path / "04_data_tables"
    tables.mkdir()
    csv_file(tables / "metrics.csv", [row("a", "x", -.8, -1, -.5, .4, .2, .6)])
    csv_file(tables / "stress_sign_diagnostics.csv", [{"model":"a", "test_subset":"sample", "n_structs":20,
              "R2":-2, "RMSE":1.5, "test_std":.9, "flipped_R2":.9, "flipped_RMSE":.1, "flagged":True, "rule":"x"}])
    text, questions = build_report({}, {}, tables)
    assert "应力符号诊断" in text and "反号诊断" in text and "没有自动修改" in text
    assert any("未自动修正" in q for q in questions)
