"""Read a tidy category/series/value table for bar charts."""

import csv
from collections.abc import Mapping
from numbers import Real
from pathlib import Path

import numpy as np


def _label(value, field):
    if isinstance(value, bool) or not isinstance(value, (str, Real)):
        raise ValueError(f"{field} 应填写文字或数字。")
    if isinstance(value, Real) and not np.isfinite(float(value)):
        raise ValueError(f"{field} 不能是 NaN 或无穷。")
    result = str(value).strip()
    if not result:
        raise ValueError(f"{field} 不能为空。")
    return result


def _labels(values, field):
    names = [_label(value, field) for value in values]
    if not names or len(set(names)) != len(names):
        raise ValueError(f"{field} 需要一组非空且不重复的名称。")
    return names


def _selection(available, options, key):
    if key not in options:
        return available
    selected = options[key]
    if not isinstance(selected, (tuple, list)):
        raise ValueError(f"{key} 应为列表。")
    names = _labels(selected, key)
    unknown = [name for name in names if name not in available]
    if unknown:
        raise ValueError(f"{key} 中未找到的名称：{', '.join(unknown)}。")
    return names


def reorder(categories, series, values, options):
    """Order/filter either dimension; unspecified dimensions retain source order."""
    categories = _labels(categories, "categories")
    series = _labels(series, "series")
    matrix = np.asarray(values, dtype=float)
    if matrix.shape != (len(categories), len(series)):
        raise ValueError("数值矩阵的行数应等于类别数，列数应等于系列数。")
    if np.isinf(matrix).any():
        raise ValueError("数值矩阵不能含无穷值。")
    selected_categories = _selection(categories, options, "categories")
    selected_series = _selection(series, options, "series")
    category_index = {name: i for i, name in enumerate(categories)}
    series_index = {name: i for i, name in enumerate(series)}
    row_indices = [category_index[name] for name in selected_categories]
    col_indices = [series_index[name] for name in selected_series]
    return selected_categories, selected_series, matrix[np.ix_(row_indices, col_indices)]


def _read_rows(rows, fields, options):
    category_col, series_col, value_col = [
        _label(options.get(key + "_column", key), key + "_column")
        for key in ("category", "series", "value")
    ]
    has_series = series_col in fields or "series_column" in options
    required = [category_col, value_col]
    if has_series:
        required.append(series_col)
    if len(set(required)) != len(required):
        raise ValueError("类别、系列和值需要使用不同的列。")
    missing = [column for column in required if column not in fields]
    if missing:
        raise ValueError("柱状图数据缺少列：" + ", ".join(missing))

    categories, series, cells = {}, {}, {}
    for index, row in enumerate(rows, 1):
        if None in row:
            raise ValueError(f"第 {index} 条记录的字段数量超过 CSV 表头列数。")
        category = _label(row.get(category_col), f"第 {index} 条记录的 {category_col}")
        group = _label(row.get(series_col), f"第 {index} 条记录的 {series_col}") if has_series else value_col
        raw = row.get(value_col)
        try:
            if isinstance(raw, bool):
                raise ValueError
            value = float(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"第 {index} 条记录的 {value_col} 需要填写有限数值。") from exc
        if not np.isfinite(value):
            raise ValueError(f"第 {index} 条记录的 {value_col} 需要填写有限数值。")
        if (category, group) in cells:
            raise ValueError(f"类别 {category!r}、系列 {group!r} 出现多次。")
        categories.setdefault(category, len(categories))
        series.setdefault(group, len(series))
        cells[category, group] = value
    if not cells:
        raise ValueError("柱状图数据表中没有数据行。")

    matrix = np.full((len(categories), len(series)), np.nan)
    for (category, group), value in cells.items():
        matrix[categories[category], series[group]] = value
    return reorder(list(categories), list(series), matrix, options)


def load_table(options, base_dir):
    """Read one UTF-8 CSV file or INPUT's inline rows, preserving first-seen order.

    The result is (category names, series names, float matrix). A missing pair
    is NaN. When no series column is supplied, the sole series takes the value
    column's name. Relative file paths are resolved against base_dir.
    """
    if ("file" in options) == ("rows" in options):
        raise ValueError("柱状图数据需要在 file 和 rows 中选择一项。")
    if "rows" in options:
        rows = options["rows"]
        if not isinstance(rows, list) or not rows or not all(isinstance(row, Mapping) for row in rows):
            raise ValueError("rows 应为包含至少一条记录的表格数组。")
        fields = {name for row in rows for name in row}
        return _read_rows(rows, fields, options)

    filename = options["file"]
    if not isinstance(filename, (str, Path)) or not str(filename).strip():
        raise ValueError("file 应填写 CSV 文件路径。")
    path = Path(base_dir) / Path(filename).expanduser()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError(f"{path} 缺少 CSV 表头。")
        fields = [name.strip() for name in reader.fieldnames]
        if not all(fields) or len(set(fields)) != len(fields):
            raise ValueError(f"{path} 的 CSV 表头含空列名或重复列名。")
        reader.fieldnames = fields
        return _read_rows(reader, fields, options)
