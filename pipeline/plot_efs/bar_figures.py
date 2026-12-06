"""Grouped bars with independent units and value scales for each property."""

import math

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator


def _value_limits(ax, values, horizontal, labels, decimals):
    finite = values[np.isfinite(values)]
    low = min(0.0, float(finite.min())) if finite.size else 0.0
    high = max(0.0, float(finite.max())) if finite.size else 0.0
    span = high - low
    if span == 0:
        bounds = (0.0, 1.0)
    else:
        margin = .07
        if labels:
            longest = max(len(f"{v:.{decimals}f}") for v in (low, high))
            margin = max(.15, .031 * longest) if horizontal else .14
        bounds = (low - span * margin if low < 0 else 0.0,
                  high + span * margin if high > 0 else 0.0)
    if horizontal:
        ax.set_xlim(*bounds)
    else:
        ax.set_ylim(*bounds)


def bars_figure(panels, *, options, language, style, text_mode="minimal"):
    """Draw a category-by-series value matrix for each supplied property."""
    if not panels:
        raise ValueError("At least one bar panel is required.")
    orientation = options.get("orientation", "vertical")
    if orientation not in ("vertical", "horizontal"):
        raise ValueError("Bar orientation must be vertical or horizontal.")
    horizontal = orientation == "horizontal"
    with_text = text_mode != "none"
    with_values = with_text and options.get("show_values", False)
    with_legend = with_text and options.get("show_legend", True)
    decimals = options.get("decimals", 3)
    group_width = options.get("bar_width", .78)
    if not 0 < group_width <= 1:
        raise ValueError("bar_width must be in (0, 1].")

    series_names = list(dict.fromkeys(name for _, _, _, series, _ in panels for name in series))
    color = {name: style.model_color(i) for i, name in enumerate(series_names)}
    ncols = min(len(panels), 3)
    nrows = math.ceil(len(panels) / ncols)
    max_categories = max(len(panel[2]) for panel in panels)
    max_series = max(len(panel[3]) for panel in panels)
    panel_width = 4.1 if horizontal else max(3.3, max_categories * (.38 + .105*max_series))
    panel_height = max(2.75, max_categories*(.32 + .17*max_series)) if horizontal else 3.05
    legend_cols = min(max(1, ncols*2), max(1, len(series_names)))
    legend_height = .32 * math.ceil(len(series_names)/legend_cols) if with_legend else 0
    width, height = style.size((panel_width*ncols, panel_height*nrows + legend_height))
    fig = plt.figure(figsize=(width, height), layout="constrained")
    ratios = [panel_height] * nrows + ([legend_height] if with_legend else [])
    grid = fig.add_gridspec(len(ratios), ncols, height_ratios=ratios)
    fs = style.font_size
    if with_text and options.get("title"):
        fig.suptitle(options["title"], fontsize=fs*1.12, fontweight="semibold")

    for index, (name, unit, categories, series, raw) in enumerate(panels):
        values = np.asarray(raw, dtype=float)
        if not len(categories) or not len(series) or values.shape != (len(categories), len(series)):
            raise ValueError(f"Invalid category/series shape for {name!r}.")
        if np.isinf(values).any():
            raise ValueError(f"Infinite bar value in {name!r}.")
        ax = fig.add_subplot(grid[index//ncols, index%ncols])
        positions = np.arange(len(categories))
        slot = group_width / len(series)
        for j, series_name in enumerate(series):
            column = values[:, j]
            present = np.isfinite(column)
            coords = positions[present] + (j - (len(series)-1)/2) * slot
            numbers = column[present]
            plot_bars = ax.barh if horizontal else ax.bar
            artists = plot_bars(coords, numbers, slot*.94, color=color[series_name], zorder=2)
            # A genuine zero has a short, coloured baseline mark. A missing cell stays empty.
            zero = coords[numbers == 0]
            if zero.size:
                draw_zeros = ax.vlines if horizontal else ax.hlines
                draw_zeros(np.zeros(len(zero)), zero-slot*.42, zero+slot*.42,
                           color=color[series_name], lw=1.45, zorder=4, clip_on=False)
            if with_values:
                ax.bar_label(artists, labels=[f"{number:.{decimals}f}" for number in numbers],
                             padding=2.5, fontsize=fs*.76, color="#2D434E")
        _value_limits(ax, values, horizontal, with_values, decimals)
        value_axis = ax.xaxis if horizontal else ax.yaxis
        value_axis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=2))
        value_axis.grid(color="#DEE5E8", linewidth=.65)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color("#A0ADB3")
            ax.spines[side].set_linewidth(.7)
        ax.tick_params(length=3, width=.65, color="#A0ADB3", labelsize=fs*.84)
        label = " ".join(s for s in (options.get("value_label") or name, f"({unit})" if unit else "") if s)
        category_label = options.get("category_label", "")
        if horizontal:
            ax.axvline(0, color="#798991", linewidth=.8, zorder=1)
            ax.set_ylim(len(categories)-.5, -.5)
            ax.set_yticks(positions, labels=categories)
            first_in_row = panels[(index//ncols)*ncols]
            if index % ncols and categories == first_in_row[2]:
                ax.tick_params(axis="y", labelleft=False)
            ax.set_xlabel(label if with_text else "", fontsize=fs)
            ax.set_ylabel(category_label if with_text else "", fontsize=fs)
        else:
            ax.axhline(0, color="#798991", linewidth=.8, zorder=1)
            ax.set_xlim(-.5, len(categories)-.5)
            turn = 32 if len(categories)>5 or max(map(len, categories))>12 else 0
            ax.set_xticks(positions, labels=categories, rotation=turn, ha="right" if turn else "center")
            ax.set_xlabel(category_label if with_text else "", fontsize=fs)
            ax.set_ylabel(label if with_text else "", fontsize=fs)
        ax.tick_params(axis="y" if horizontal else "x", length=0, pad=4)
        if not with_text:
            ax.tick_params(labelbottom=False, labelleft=False)
            ax.xaxis.get_offset_text().set_visible(False)
            ax.yaxis.get_offset_text().set_visible(False)
    if with_legend:
        handles = [Patch(facecolor=color[name], label=name) for name in series_names]
        legend_ax = fig.add_subplot(grid[-1, :])
        legend_ax.set_axis_off()
        legend_ax.legend(handles=handles, loc="center", ncol=legend_cols, frameon=False,
                         handlelength=1.2, columnspacing=1.4, fontsize=fs*.88)
    return fig

