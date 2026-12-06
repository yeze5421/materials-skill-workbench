"""Export pooled prediction errors from the same aligned arrays as the figures."""
import csv
import html
from pathlib import Path

import numpy as np

from figures import PROPS


DETAIL = "08_metrics.csv"
SUMMARY = "08_metrics_summary.csv"
MARKDOWN = "08_metrics_summary.md"
FIELDS = ("model", "property", "aggregation", "n_structures", "n_values", "unit",
          "RMSE", "MAE", "R2", "R2_status", "reference_std", "mean_error", "max_abs_error")


def metric_rows(data, labels):
    """Keep model/property order; no energy shift or constant-target R² coercion."""
    rows = []
    for model_index, label in enumerate(labels):
        for key, prop in data.items():
            if len(prop.preds) != len(labels):
                raise ValueError("误差表的模型名称与预测数组数量不一致。")
            ref = np.asarray(prop.ref, dtype=float)
            pred = np.asarray(prop.preds[model_index], dtype=float)
            if (ref.ndim != 1 or not ref.size or ref.shape != pred.shape
                    or not np.isfinite(ref).all() or not np.isfinite(pred).all()):
                raise ValueError(f"{label}: {key} 的误差表输入须为同形状、非空的有限数值。")
            factor = PROPS[key][4]
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    errors = (pred - ref) * factor
                    centered = (ref - ref.mean()) * factor
                    mse = float(np.mean(errors**2))
                    variance = float(np.mean(centered**2))
                    if ref.size < 2:
                        score, status = None, "fewer_than_two_values"
                    elif np.all(ref == ref[0]):
                        score, status = None, "constant_reference"
                    else:
                        score, status = float(1 - mse / variance), "defined"
                    row = dict(model=label, property=key, aggregation="pooled",
                               n_structures=prop.n_frames, n_values=int(ref.size), unit=PROPS[key][3],
                               RMSE=float(np.sqrt(mse)), MAE=float(np.mean(np.abs(errors))),
                               R2=score, R2_status=status, reference_std=float(np.sqrt(variance)),
                               mean_error=float(np.mean(errors)), max_abs_error=float(np.max(np.abs(errors))))
            except (FloatingPointError, ZeroDivisionError) as exc:
                raise ValueError(f"{label}: {key} 的误差计算超出数值范围。") from exc
            rows.append(row)
    return rows


def _csv(path, fields, rows):
    # BOM lets Windows Excel recognize Chinese model names without import options.
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _cell(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return format(value, ".8g")
    return html.escape(str(value)).replace("|", "&#124;").replace("\r\n", "\n").replace("\n", "<br>")


def export_tables(data, labels, output):
    """Write a long CSV, a model-per-row CSV and a copyable Markdown table.

    Caller stages these alongside figures, so failed rendering publishes neither.
    Table-only bar inputs have no underlying prediction arrays and get no metrics.
    """
    if not data:
        return []
    output = Path(output)
    rows = metric_rows(data, labels)
    fields, headings = ["model"], ["模型"]
    for key in data:
        zh, _, _, unit, _ = PROPS[key]
        for metric in ("RMSE", "MAE", "R2"):
            fields.append(f"{key}_{metric}" + (f" ({unit})" if metric != "R2" else ""))
            headings.append(f"{zh} {metric}" + (f"（{unit}）" if metric != "R2" else ""))
    wide = []
    for index, label in enumerate(labels):
        row = {"model": label}
        for result in rows[index*len(data):(index+1)*len(data)]:
            for metric in ("RMSE", "MAE", "R2"):
                column = f"{result['property']}_{metric}" + (f" ({result['unit']})" if metric != "R2" else "")
                row[column] = result[metric]
        wide.append(row)
    output.mkdir(parents=True, exist_ok=True)
    _csv(output / DETAIL, FIELDS, rows)
    _csv(output / SUMMARY, fields, wide)
    lines = ["# 模型误差对比", "", "| " + " | ".join(headings) + " |",
             "| " + " | ".join(["---", *(["---:"] * (len(fields)-1))]) + " |"]
    lines.extend("| " + " | ".join(_cell(row.get(k)) for k in fields) + " |" for row in wide)
    lines.extend(["", "统计口径：pooled；能量按结构的每原子能量计算，力和应力按全部分量计算；应力为拉伸正的六分量。",
                  "使用原始能量差，不做能量平移。R² = 1 − SSE/SST，负值保留；参考值恒定或少于两个数值时留空（—），原因见明细 CSV。",
                  "CSV 保留浮点精度，Markdown 显示 8 位有效数字；结构数和分量数、参考标准差见明细 CSV。",
                  "这些表使用与图一致的已对齐缓存，不重新预测，不额外计算置信区间，也不代替覆盖率、自检或训练/测试重叠检查。", ""])
    (output / MARKDOWN).write_text("\n".join(lines), encoding="utf-8")
    return [output / name for name in (DETAIL, SUMMARY, MARKDOWN)]
