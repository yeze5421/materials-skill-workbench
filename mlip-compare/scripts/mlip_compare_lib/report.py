"""Conservative, evidence-linked reports from persisted comparison tables."""
from __future__ import annotations

import csv
from collections import defaultdict
from itertools import combinations
import math
from pathlib import Path


def _read_rows(path: Path, synthetic: bool):
    if not path.is_file():
        return None
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = reader.fieldnames or []
        if synthetic:
            if not headers or any(not h.startswith("SYNTHETIC_") for h in headers):
                raise ValueError("Synthetic tables must label every column SYNTHETIC_: %s" % path)
            return [{k[len("SYNTHETIC_"):]: v for k, v in row.items()} for row in reader]
        if any(h.startswith("SYNTHETIC_") for h in headers):
            raise ValueError("Synthetic table cannot be included in a real-data report: %s" % path)
        return list(reader)


def _number(value):
    if isinstance(value, bool):
        return None
    if value is None or value == "":
        return None
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def _text(value, fallback="unverified"):
    if value is None or str(value).strip() == "":
        return fallback
    return str(value).replace("\n", " ").replace("|", "\\|")


def _format(value):
    x = _number(value)
    return "未定义/未验证" if x is None else format(x, ".5g")


def _key(row):
    return (row.get("model_type"), row.get("N"), row.get("test_subset"), row.get("property"))


def _thresholds(config, row):
    """Interpret only explicit threshold forms and never invent objectives.

    Accept {RMSE: {energy: value}} and {energy: {RMSE_max: value}};
    the corresponding R2 bound uses R2 or R2_min.
    """
    thresholds = config.get("analysis", {}).get("thresholds", {}) or {}
    for name, spec in thresholds.items():
        metric = str(name).upper()
        if metric in ("R2", "RMSE"):
            value = _number(spec.get(row.get("property")) if isinstance(spec, dict) else spec)
            if value is not None:
                yield metric, value
        elif str(name) == str(row.get("property")) and isinstance(spec, dict):
            for attr, metric in (("R2_min", "R2"), ("RMSE_max", "RMSE")):
                value = _number(spec.get(attr))
                if value is not None:
                    yield metric, value


def build_report(config, validation, table_dir, *, synthetic=False):
    """Build report and unresolved questions, reading only existing evidence.

    Returns (markdown, open_questions). No source is modified. Confidence
    interval overlap is descriptive and not a substitute for paired bootstrap.
    Threshold rule is conservative: lower R² bound must reach its minimum;
    upper RMSE bound must meet its maximum. Missing bounds are unverified.
    """
    table_dir = Path(table_dir)
    prefix = "SYNTHETIC_" if synthetic else ""
    metric_file = table_dir / (prefix + "metrics.csv")
    paired_file = table_dir / (prefix + "paired_differences.csv")
    seed_file = table_dir / (prefix + "seed_summary.csv")
    stress_file = table_dir / (prefix + "stress_sign_diagnostics.csv")
    metrics = _read_rows(metric_file, synthetic)
    paired = _read_rows(paired_file, synthetic)
    seed_rows = _read_rows(seed_file, synthetic)
    stress_diagnostics = _read_rows(stress_file, synthetic)
    failures = _read_rows(table_dir / (prefix + "failed_predictions.csv"), synthetic)
    questions = [str(x) for x in (validation or {}).get("open_questions", [])]
    title = "SYNTHETIC 模拟数据比较报告" if synthetic else "模型比较报告"
    lines = ["# " + title, "", "本报告只描述给定测试集上的结果；不对测试体系以外的体系作推断。",
             "R² 为决定系数；pooled 合并结构后计算，macro 对各子集指标等权平均。",
             "置信区间基于结构级重采样；区间重叠只作描述，方法差异应看配对 bootstrap。", ""]
    failed_checks = [row for row in (failures or []) if row.get("stage") == "selfcheck"]
    if failed_checks:
        requested = len(config.get("models", []))
        model_ids = {str(x.get("model")) for x in failed_checks}
        headline = ("PARTIAL：%d 个配置模型中有 %d 个未通过自检，未参与预测；"
                    "下列结果仅覆盖其余模型，不能表述为全部模型的比较。" % (requested, len(model_ids)))
        lines += ["**" + headline + "**", ""]
        questions.append(headline)
        for row in failed_checks:
            detail = "未预测模型 %s：%s" % (_text(row.get("model")), _text(row.get("reason")))
            lines.append("- " + detail)
            questions.append(detail)
        lines.append("")
    # An explicitly approved overlap is scientifically different from an
    # independent test. Put this before all performance numbers and preserve
    # it in both the report and unresolved-questions output.
    leakage_info = (validation or {}).get("leakage") or {}
    exact = leakage_info.get("exact") or []
    approvals = (validation or {}).get("approved_overrides") or []
    pairs = config.get("analysis", {}).get("approved_overlap_pairs") or []
    has_approval = bool(pairs or any(x.get("code") == "known_exact_overlap" for x in approvals if isinstance(x, dict)))
    if exact or has_approval:
        affected_pairs = sorted({(str(x.get("method", "unknown")), str(x.get("test_set", "unknown")))
                                 for x in exact if isinstance(x, dict)})
        unique_test_structures = {(str(x.get("test_set", "unknown")), str(x.get("test", "unknown")))
                                  for x in exact if isinstance(x, dict)}
        scope = "、".join("%s → %s" % x for x in affected_pairs) if affected_pairs else "明细未确认"
        warning = ("数据泄漏警告：测试结构与训练／验证数据存在已知几何重叠；"
                   "受影响的方法 → 测试子集：%s。重复匹配记录 %d 条，涉及测试结构 %d 个。"
                   "这些结果仅供探索，不是独立测试结果，不能据此判断未见结构的泛化能力。" %
                   (scope, len(exact), len(unique_test_structures)))
        if not exact:
            warning = ("探索性分析警告：配置允许已知训练／测试重叠，但本报告未获得具体匹配明细；"
                       "不能声称独立测试或泄漏检查通过。")
        lines += ["**" + warning + "**", ""]
        questions.append(warning)
    lines += ["数据、配置与环境记录：`%smanifest.json`、`%sconfig_snapshot.yaml`、`04_data_tables/%svalidation.json`。" %
              (prefix, prefix, prefix), ""]
    if not validation:
        questions.append("没有可用的数据验证报告，不能确认收敛、划分或泄漏检查。")
    lines += ["## 测试数据和检查", "", ("| SYNTHETIC_测试子集 | SYNTHETIC_总数 | SYNTHETIC_已接受 | SYNTHETIC_排除 | SYNTHETIC_收敛状态 |" if synthetic else "| 测试子集 | 总数 | 已接受 | 排除 | 收敛状态 |"), "|---|---:|---:|---:|---|"]
    for test in (validation or {}).get("test_sets", []):
        lines.append("| %s | %s | %s | %s | %s |" % tuple(_text(test.get(k)) for k in
                     ("id", "total", "accepted", "excluded", "electronic_convergence")))
        n = _number(test.get("accepted"))
        if n is not None and n <= 20:
            questions.append("测试集 %s 仅 %d 个已接受结构，区间不确定性可能较大。" % (test.get("id"), n))
        if test.get("excluded"):
            questions.append("测试集 %s 有 %s 项被排除；须查看验证报告中的逐项原因。" %
                             (test.get("id"), test.get("excluded")))
    if not (validation or {}).get("test_sets"):
        lines.append("| 未提供验证数据 | — | — | — | 未验证 |")
    for error in (validation or {}).get("errors", []):
        questions.append("验证错误：" + str(error))
    for warning in (validation or {}).get("warnings", []):
        questions.append("验证警告：" + str(warning))
    leakage = (validation or {}).get("leakage")
    if isinstance(leakage, dict) and "exact" in leakage:
        near_done = (leakage.get("method") or {}).get("near_rmsd_threshold") is not None
        near_count = str(len(leakage.get("near", []))) if near_done else "未执行"
        lines += ["", "泄漏检查：精确重复 %d 项，近重复 %s，未验证的近重复组合 %s。" %
                  (len(leakage.get("exact", [])), near_count, leakage.get("unverified_pairs", "unverified")), ""]
        if not near_done:
            questions.append("近重复检查未执行；不能将其视为通过。")
    else:
        lines += ["", "泄漏检查尚无有效结果；不能声称已通过。", ""]
        questions.append("泄漏检查结果不可用。")
    for train in (validation or {}).get("train_sets", []):
        split = train.get("split") or {}
        count = (split.get("counts") or {}).get("valid")
        if _number(count) is not None and int(count) <= 2:
            questions.append("%s N=%s 的验证集仅 %s 个结构。" % (train.get("method"), train.get("N"), count))
    checks = (validation or {}).get("seed_checks", [])
    if not checks or any(item.get("status") == "unverified" for item in checks):
        questions.append("至少部分训练/测试生成随机种子关系未验证。")
    lines += ["## 指标和域内标记", "", "数据来源：`04_data_tables/%smetrics.csv`。" % prefix, ""]
    if metrics is None:
        lines.append("未找到指标表，不能报告性能或比较结论。")
        questions.append("尚无评估指标表。")
        metrics = []
    elif not metrics:
        lines.append("指标表没有数据行，不能报告性能或比较结论。")
        questions.append("评估指标表为空，不能据此判断模型性能。")
    else:
        required = {"model", "method", "N", "seed", "test_subset", "property", "R2", "RMSE", "test_std"}
        missing = required - set(metrics[0])
        if missing:
            raise ValueError("Metrics table missing required columns: " + ", ".join(sorted(missing)))
        lines += [("| SYNTHETIC_模型 | SYNTHETIC_方法 | SYNTHETIC_N | SYNTHETIC_种子 | SYNTHETIC_测试集 | SYNTHETIC_性质 | SYNTHETIC_域内 | SYNTHETIC_R² | SYNTHETIC_RMSE | SYNTHETIC_测试集标准差 |" if synthetic else "| 模型 | 方法 | N | 种子 | 测试集 | 性质 | 域内 | R² | RMSE | 测试集标准差 |"), "|---|---|---:|---|---|---|---|---:|---:|---:|"]
        for row in metrics:
            failures = _number(row.get("failed_predictions"))
            if failures:
                questions.append("模型 %s / 测试集 %s 有 %d 次预测失败；检查失败预测明细。" %
                                 (row.get("model"), row.get("test_subset"), int(failures)))
            ind = str(row.get("in_distribution", "")).lower()
            domain = "是" if ind in ("true", "1", "yes") else "否" if ind in ("false", "0", "no") else "未确认"
            if domain == "未确认":
                questions.append("域内关系未确认：方法 %s 与测试集 %s。" % (row.get("method"), row.get("test_subset")))
            lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" %
                         tuple([_text(row.get(k)) for k in ("model", "method", "N", "seed", "test_subset", "property")] +
                               [domain, _format(row.get("R2")), _format(row.get("RMSE")), _format(row.get("test_std"))]))
    groups = defaultdict(list)
    for row in metrics:
        groups[_key(row)].append(row)
    lines += ["", "## 区间重叠和配对差异", ""]
    overlaps = []
    for group, rows in groups.items():
        for a, b in combinations(rows, 2):
            if a.get("model") == b.get("model"):
                continue
            for metric in ("R2", "RMSE"):
                ab = [_number(a.get(metric + suffix)) for suffix in ("_ci_low", "_ci_high")]
                bb = [_number(b.get(metric + suffix)) for suffix in ("_ci_low", "_ci_high")]
                if None not in ab + bb and max(ab[0], bb[0]) <= min(ab[1], bb[1]):
                    overlaps.append((group, a.get("model"), b.get("model"), metric))
    if overlaps:
        for group, a, b, metric in overlaps:
            lines.append("- %s，%s 与 %s 的 %s 区间重叠。" % (" / ".join(_text(x) for x in group), _text(a), _text(b), metric))
    else:
        lines.append("未记录到可比较的重叠区间；缺失区间不代表不重叠。")
    if paired is None:
        questions.append("配对 bootstrap 差异表缺失，不能判断同批结构的差异区间。")
        lines.append("\n未找到配对差异表。")
    else:
        lines.append("\n配对差异来源：`04_data_tables/%spaired_differences.csv`。" % prefix)
        if not paired and len(metrics) > 1:
            questions.append("配对差异表为空，不能据此比较不同方法。")
        for row in paired:
            lo, hi = _number(row.get("ci_low")), _number(row.get("ci_high"))
            if lo is None or hi is None:
                questions.append("配对差异区间不可用：%s / %s。" % (row.get("model_a"), row.get("model_b")))
            elif lo <= 0 <= hi:
                lines.append("- %s 与 %s，%s 在 %s 的差异区间 [%s, %s] 包含 0；不作优劣判断。" %
                             (_text(row.get("model_a")), _text(row.get("model_b")), _text(row.get("metric")),
                              _text(row.get("test_subset")), _format(lo), _format(hi)))
    lines += ["", "## 应力符号诊断", ""]
    if stress_diagnostics is None:
        questions.append("应力符号诊断表缺失；尚不能核查符号诊断。")
        lines.append("未找到应力符号诊断表。")
    else:
        flagged = [item for item in stress_diagnostics
                   if str(item.get("flagged", "")).lower() in {"true", "1", "yes"}]
        if not flagged:
            lines.append("已生成符号诊断记录；没有记录触发警告。诊断未触发不等于有限差分自检通过。")
        for item in flagged:
            lines.append("- 警告：%s / %s 应力预测的原始 R²=%s、RMSE=%s，测试集标准差=%s；反号诊断 R²=%s、RMSE=%s。可能存在符号不一致，必须检查自检和单位；没有自动修改结果。" %
                         (_text(item.get("model")), _text(item.get("test_subset")), _format(item.get("R2")),
                          _format(item.get("RMSE")), _format(item.get("test_std")), _format(item.get("flipped_R2")),
                          _format(item.get("flipped_RMSE"))))
            questions.append("检查模型 %s 在 %s 的应力符号诊断警告；未自动修正。" %
                             (item.get("model"), item.get("test_subset")))
        lines.append("诊断表：`04_data_tables/%sstress_sign_diagnostics.csv`。" % prefix)
    lines += ["", "## 训练种子", ""]
    seed_groups = defaultdict(set)
    unknown = set()
    for model in config.get("models", []):
        group = (model.get("type"), model.get("method"), model.get("N"))
        seed = model.get("seed")
        if seed is None:
            unknown.add(group)
        else:
            seed_groups[group].add(seed)
    for group in sorted(set(seed_groups) | unknown, key=str):
        count = len(seed_groups[group])
        extra = "；存在未知种子" if group in unknown else ""
        lines.append("- %s：已知不同种子 %d%s%s。" % (" / ".join(_text(x) for x in group), count,
                     "；种子数不足，不报告标准差" if count < 3 else "", extra))
        if count < 3 or group in unknown:
            questions.append("%s 的已知种子数不足或存在未知种子。" % (" / ".join(_text(x) for x in group)))
    lines.append("种子汇总表：`04_data_tables/%sseed_summary.csv`。" % prefix if seed_rows is not None else "未找到种子汇总表。")
    lines += ["", "## 阈值检查", ""]
    if not (config.get("analysis", {}).get("thresholds") or {}):
        lines.append("未配置阈值；未评判是否达标。")
    else:
        lines.append("R² 检查置信区间下界；RMSE 为越小越好，检查置信区间上界。区间缺失时为未验证。")
        property_names = {str(row.get("property")) for row in metrics}
        for metric_name, spec in config.get("analysis", {}).get("thresholds", {}).items():
            if str(metric_name).upper() in {"R2", "RMSE"}:
                if isinstance(spec, dict):
                    for prop, value in spec.items():
                        if _number(value) is None or str(prop) not in property_names:
                            questions.append("%s / %s 的阈值无效或无对应指标，未评判。" % (metric_name, prop))
                elif _number(spec) is None:
                    questions.append("%s 的阈值不是有效数值，未评判。" % metric_name)
            elif isinstance(spec, dict):
                if str(metric_name) not in property_names:
                    questions.append("阈值性质 %s 没有对应指标，未评判。" % metric_name)
                for bound, value in spec.items():
                    if bound not in {"R2_min", "RMSE_max"} or _number(value) is None:
                        questions.append("%s / %s 的阈值不支持或无效，未评判。" % (metric_name, bound))
            else:
                questions.append("不支持的阈值指标 %s，未评判。" % metric_name)
        n_claims = 0
        for row in metrics:
            for metric, target in _thresholds(config, row):
                n_claims += 1
                bound = _number(row.get(metric + ("_ci_low" if metric == "R2" else "_ci_high")))
                status = "未验证" if bound is None else "通过" if (bound >= target if metric == "R2" else bound <= target) else "未通过"
                if status == "通过" and (exact or has_approval):
                    status = "数值满足（探索性，不能作为独立测试达标）"
                lines.append("- %s / %s / %s：%s 阈值 %s，区间界限 %s：%s。" %
                             (_text(row.get("model")), _text(row.get("test_subset")), _text(row.get("property")),
                              metric, _format(target), _format(bound), status))
        if not n_claims:
            questions.append("配置的阈值无法与现有指标匹配，未做达标判断。")
            lines.append("没有找到可与阈值匹配的指标。")
    from .provenance import figure_artifacts
    figures = figure_artifacts(config, table_dir, synthetic=synthetic)
    lines += ["", "## 图片位置", "", "图片只保存在训练来源或其共同父目录的 analysis 下，不复制到报告目录。", ""]
    if figures:
        lines.append("图片路径及 SHA-256：`04_data_tables/%sfigure_index.csv`。" % prefix)
        lines.extend("- [%s](%s)" % (Path(path).name, Path(path).as_uri()) for path in figures)
    else:
        lines.append("未提供可核验的图片索引；不能声称图片已生成。")
    lines += ["", "## 局限", "", "- 去常数偏移能量仅为辅助指标，不替代原始能量指标。",
              "- 训练种子不足、测试结构有限和泄漏检查未完成都会限制结论。",
              ("- 此报告不修改势函数；已发现部分测试结构与既有训练／验证结构重叠。" if (exact or has_approval)
               else "- 此报告不修改势函数，也不将测试集用于训练、验证或超参数选择。"), ""]
    # Stable deduplication keeps the report inspectable without losing distinct causes.
    questions = list(dict.fromkeys(questions))
    return "\n".join(lines), questions


def write_report(config, validation, output_dir, *, synthetic=False):
    """Create a report once in a new run; return its path and unresolved questions."""
    output_dir = Path(output_dir)
    table_dir = output_dir / "04_data_tables"
    text, questions = build_report(config, validation, table_dir, synthetic=synthetic)
    path = output_dir / (("SYNTHETIC_" if synthetic else "") + "README_report.md")
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return {"report": str(path), "open_questions": questions}
