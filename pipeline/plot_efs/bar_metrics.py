"""Component-wise RMSE/MAE for grouped bars, using load_models' aligned units."""
import numpy as np

from bar_data import reorder
from figures import PROPS, word


def prediction_panels(data, labels, opts, language):
    """Make one (property, unit, categories, models, values) panel per property.

    The all category includes values whose source is unknown. A source absent for
    one property leaves an empty cell (NaN). The matrix is category × model.
    """
    metric = opts.get("metric", "rmse")
    grouping = opts.get("group_by", "source")
    if metric not in ("rmse", "mae"):
        raise ValueError("[plot.bars].metric 可填 rmse 或 mae。")
    if grouping not in ("all", "source"):
        raise ValueError("[plot.bars].group_by 可填 all 或 source。")

    categories = ["all"]
    if grouping == "source":
        sources = dict.fromkeys(str(s) for prop in data.values() for s in prop.sources if s)
        if "all" in sources:
            raise ValueError("测试来源名 all 与汇总类名重复，请重命名该来源或设置 group_by='all'。")
        categories.extend(sources)

    panels = []
    for key, prop in data.items():
        if len(labels) != len(prop.preds):
            raise ValueError("模型名称数量与预测数组数量不一致。")
        zh, en, _, unit, factor = PROPS[key]
        values = np.full((len(categories), len(labels)), np.nan, dtype=float)
        for column, prediction in enumerate(prop.preds):
            errors = prediction - prop.ref
            for row, category in enumerate(categories):
                subset = errors if category == "all" else errors[prop.sources == category]
                if not subset.size:
                    continue
                if metric == "rmse":
                    score = np.sqrt(np.mean(np.square(subset)))
                else:
                    score = np.mean(np.abs(subset))
                values[row, column] = score * factor

        ordered, models, values = reorder(categories, list(labels), values, opts)
        all_label = word(language, "全部", "All")
        display = [all_label if name == "all" else name for name in ordered]
        if len(set(display)) != len(display):
            raise ValueError(f"来源名与当前语言的汇总标签 {all_label!r} 重复，请改名或筛选类别。")
        title = f"{word(language, zh, en)} {metric.upper()}"
        panels.append((title, unit, display, models, values))
    return panels
