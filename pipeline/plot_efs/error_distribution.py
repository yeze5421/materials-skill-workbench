"""Empirical distributions of absolute error for aligned model predictions."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, NullLocator, PercentFormatter


AXIS_LABELS = {
    "zh": {"energy": "能量绝对误差 (meV/atom)", "forces": "力分量绝对误差 (eV/Å)",
           "stress": "应力分量绝对误差 (GPa)", "cdf": "累积比例"},
    "en": {"energy": "Absolute energy error (meV/atom)",
           "forces": "Absolute force component error (eV/Å)",
           "stress": "Absolute stress component error (GPa)", "cdf": "Cumulative fraction"},
}
LINE_STYLES = ("-", "--", "-.", ":")


def _axis_range(ax, sorted_errors):
    largest = max(float(values[-1]) for values in sorted_errors)
    right = largest * 1.08 if largest > 0 else 1.0
    # Use the median positive error of each model. A narrow central distribution
    # stays visible when outliers or differences between models span decades.
    medians = []
    for values in sorted_errors:
        first = np.searchsorted(values, 0.0, side="right")
        if first < len(values):
            medians.append(float(values[(first + len(values)) // 2]))
    if medians and min(medians) < largest / 50:
        lower_power = int(np.floor(np.log10(min(medians))))
        upper_power = int(np.floor(np.log10(right)))
        threshold = 10.0 ** lower_power or min(medians)
        ax.set_xscale("symlog", linthresh=threshold, linscale=.8)
        # Limit tick count even when a model makes almost exact predictions.
        step = max(1, int(np.ceil((upper_power - lower_power) / 3)))
        ticks = [0.0] + [10.0**power for power in range(lower_power, upper_power+1, step)]
        ax.set_xticks(ticks, labels=[f"{value:.3g}" for value in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=2))
    ax.set_xlim(0, right)
    return right


def error_distribution(data, labels, *, language="zh", style):
    """Plot P(|prediction − reference| ≤ x), weighted by individual property values."""
    text = AXIS_LABELS[language]
    ncols = len(data)
    legend_cols = min(len(labels), max(1, ncols * 2))
    legend_rows = (len(labels) + legend_cols - 1) // legend_cols
    fs = style.font_size
    fig = plt.figure(figsize=style.size((3.4*ncols + .45, 3.1 + .27*legend_rows)),
                     layout="constrained")
    grid = fig.add_gridspec(2, ncols, height_ratios=(2.65, .29*legend_rows))
    handles = []
    for col, (prop, values) in enumerate(data.items()):
        ax = fig.add_subplot(grid[0, col])
        scale = 1000.0 if prop == "energy" else 1.0
        errors = [np.sort(np.abs(pred - values.ref) * scale) for pred in values.preds]
        right = _axis_range(ax, errors)
        for model, sample in enumerate(errors):
            unique, counts = np.unique(sample, return_counts=True)
            probability = np.cumsum(counts) / sample.size
            # Duplicate x=0 preserves a jump for exact matches. The last
            # plateau extends to the same right edge for every model.
            line, = ax.step(np.r_[0.0, unique, right], np.r_[0.0, probability, 1.0],
                            where="post", lw=1.65, color=style.model_color(model),
                            ls=LINE_STYLES[model % len(LINE_STYLES)], label=labels[model],
                            rasterized=unique.size > 8192, zorder=3)
            if col == 0:
                handles.append(line)
        ax.set_ylim(-.025, 1.03)
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(length=3, width=.65, color="#9CAAAF", labelsize=fs*.83,
                       labelleft=col == 0)
        if col == 0:
            ax.set_ylabel(text["cdf"], fontsize=fs)
        ax.set_xlabel(text[prop], fontsize=fs, labelpad=6)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color="#DCE3E6", lw=.65)
        ax.spines[["top", "right"]].set_visible(False)
        for edge in ("bottom", "left"):
            ax.spines[edge].set_color("#A6B2B6")
            ax.spines[edge].set_linewidth(.7)
    legend = fig.add_subplot(grid[1, :])
    legend.set_axis_off()
    legend.legend(handles=handles, loc="center", ncol=legend_cols, frameon=False,
                  handlelength=2.3, columnspacing=1.3, fontsize=fs*.9)
    return fig

