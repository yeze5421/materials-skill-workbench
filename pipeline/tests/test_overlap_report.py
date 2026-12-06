"""Known overlap must remain conspicuous throughout exploratory output."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mlip_compare_lib.plotting import _save
from mlip_compare_lib.report import build_report


def test_known_overlap_warning_names_affected_pairs_and_unique_structures(tmp_path):
    records = [
        {"method": "ase", "test_set": "ase", "test": "000001", "N": 10},
        {"method": "ase", "test_set": "ase", "test": "000001", "N": 20},
        {"method": "ase", "test_set": "ase", "test": "000002", "N": 20},
    ]
    validation = {"leakage": {"exact": records},
                  "approved_overrides": [{"code": "known_exact_overlap", "count": 3}]}
    cfg = {"analysis": {"approved_overlap_pairs": [{"method": "ase", "test_set": "ase"}]}}
    text, questions = build_report(cfg, validation, tmp_path)
    assert "数据泄漏警告" in text and "ase → ase" in text
    assert "记录 3 条" in text and "测试结构 2 个" in text
    assert text.index("数据泄漏警告") < text.index("## 测试数据和检查")
    assert "仅供探索" in text and "不是独立测试结果" in text
    assert any("数据泄漏警告" in question for question in questions)
    assert "不将测试集用于训练、验证" not in text


def test_declared_overlap_without_detail_is_not_claimed_clear(tmp_path):
    cfg = {"analysis": {"approved_overlap_pairs": [{"method": "ase", "test_set": "ase"}]}}
    text, questions = build_report(cfg, {}, tmp_path)
    assert "探索性分析警告" in text and "未获得具体匹配明细" in text
    assert any("不能声称独立测试" in question for question in questions)


def test_each_exported_plot_gets_visible_and_metadata_warning(tmp_path):
    fig, ax = plt.subplots()
    fig.suptitle("RMSE | demo")
    ax.plot([0, 1], [0, 1])
    path = tmp_path / "plot.png"
    _save(fig, path, False, overlap_pairs=[{"method": "ase", "test_set": "ase"}])
    assert any("EXPLORATORY ONLY" in text.get_text() and "ase → ase" in text.get_text()
               for text in fig.texts)
    with Image.open(path) as image:
        assert "EXPLORATORY: TRAIN/TEST OVERLAP" in image.info.get("Title", "")


def test_known_overlap_threshold_pass_is_not_presented_as_independent(tmp_path):
    import csv
    with (tmp_path / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "method", "N", "seed", "test_subset", "property", "R2", "RMSE", "test_std", "R2_ci_low", "R2_ci_high", "RMSE_ci_low", "RMSE_ci_high"])
        writer.writeheader()
        writer.writerow({"model": "m", "method": "ase", "N": 10, "seed": 1, "test_subset": "ase", "property": "energy", "R2": .99, "RMSE": .01, "test_std": 1, "R2_ci_low": .95, "R2_ci_high": 1, "RMSE_ci_low": 0, "RMSE_ci_high": .02})
    cfg = {"analysis": {"approved_overlap_pairs": [{"method":"ase", "test_set":"ase"}], "thresholds": {"R2": .9}}}
    validation = {"leakage": {"exact": [{"method":"ase", "test_set":"ase", "test":"000001"}]}}
    text, _ = build_report(cfg, validation, tmp_path)
    assert "数值满足（探索性，不能作为独立测试达标）" in text
