"""Model parity, signed residuals, and per-source error figures."""
import numpy as np
from matplotlib import colors, pyplot as plt, ticker

from appearance import Appearance

PROPS = {
    "energy": ("每原子能量", "Energy per atom", "eV/atom", "meV/atom", 1000.),
    "forces": ("力分量", "Force component", "eV/Å", "eV/Å", 1.),
    "stress": ("应力分量", "Stress component", "GPa", "GPa", 1.),
}


def word(language, zh, en):
    return zh if language == "zh" else en


def prop_label(key, lang, *, error=False):
    zh, en, unit, err_unit, _ = PROPS[key]
    return f"{word(lang, zh, en)} ({err_unit if error else unit})"


def bounds(d):
    lo = min(v.min() for v in (d.ref, *d.preds))
    hi = max(v.max() for v in (d.ref, *d.preds))
    pad = (hi-lo) * .045 if hi > lo else max(abs(lo)*.04, 1.e-6)
    return lo-pad, hi+pad


def axes_style(ax):
    ax.spines[["right", "top"]].set_visible(False)
    for edge in ("left", "bottom"):
        ax.spines[edge].set_color("#8597A0")
        ax.spines[edge].set_linewidth(.68)
    ax.tick_params(color="#8B9AA1", length=3.4, width=.7, pad=4)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(5))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(5))
    ax.set_axisbelow(True)


def scatter(ax, key, d, index, style, *, residual=False):
    axes_style(ax)
    xlim = bounds(d)
    if residual:
        factor = PROPS[key][4]
        span = max(float(np.max(np.abs(p-d.ref))) for p in d.preds) * factor
        bound = max(span*1.055, 1.e-6)
        ylim = (-bound, bound)
        y = (d.preds[index] - d.ref) * factor
        ax.axhline(0, color="#637B87", lw=.9, zorder=1)
        ax.yaxis.set_major_locator(ticker.MaxNLocator(3, symmetric=True))
    else:
        ylim = xlim
        y = d.preds[index]
        ax.plot(xlim, xlim, ls=(0, (4, 3)), color="#718894", lw=.95, zorder=1)
        ax.set_aspect("equal", adjustable="box")
    ax.set(xlim=xlim, ylim=ylim)
    if len(y) >= 8000:
        # All values, including outliers, fall into the common full-range grid.
        mesh = ax.hexbin(d.ref, y, extent=(*xlim, *ylim), gridsize=(142, 49 if residual else 91),
                         mincnt=1, cmap=style.density_cmap, edgecolors="face", linewidths=.12, zorder=2)
        if round(mesh.get_array().sum()) != len(y):
            raise ValueError("密度图的分箱漏掉了数据。")
        return mesh
    ax.scatter(d.ref, y, s=style.point_size, lw=.22, edgecolors="white",
               color=style.model_color(index), alpha=.83 if len(y) < 250 else .7, zorder=2)
    return None


def density_key(fig, meshes, axis, lang, style):
    high = max(int(mesh.get_array().max()) for mesh in meshes)
    norm = colors.LogNorm(vmin=1, vmax=max(2, high))
    for mesh in meshes:
        mesh.set_norm(norm)
    bar = fig.colorbar(meshes[0], cax=axis, orientation="horizontal")
    ticks = [10**i for i in range(len(str(high)))]
    bar.set_ticks(ticks, labels=[f"{t:,}" for t in ticks])
    bar.minorticks_off()
    bar.outline.set_visible(False)
    bar.solids.set_rasterized(False)
    axis.tick_params(labelsize=style.font_size*.73, length=2.5, width=.55)
    axis.set_xlabel(word(lang, "每格点数", "Count per bin"), fontsize=style.font_size*.82, labelpad=2)


def overview(data, labels, *, language="zh", style=None):
    style = style or Appearance.for_models(len(labels))
    rows, cols = len(labels), len(data)
    large = any(len(d.ref) >= 8000 for d in data.values())
    natural = (max(4., 3.8*cols+.6), 3.35*rows+(1.3 if large else .8))
    fig = plt.figure(figsize=style.size(natural), layout="constrained")
    fig.get_layout_engine().set(w_pad=.11, h_pad=.08, wspace=.06, hspace=.045)
    grid = fig.add_gridspec(rows+int(large), cols, height_ratios=[1]*rows+([.036] if large else []))
    for col, (key, d) in enumerate(data.items()):
        meshes = []
        for i, label in enumerate(labels):
            ax = fig.add_subplot(grid[i, col])
            mesh = scatter(ax, key, d, i, style)
            if mesh is not None:
                meshes.append(mesh)
            if i == rows-1:
                ax.set_xlabel(word(language, "参考值 · ", "Reference · ")+prop_label(key,language), labelpad=6)
            else:
                ax.tick_params(labelbottom=False)
            if col == 0:
                ax.set_ylabel(label+"\n"+word(language, "预测值", "Prediction"), labelpad=9)
        if meshes:
            density_key(fig, meshes, fig.add_subplot(grid[rows, col]), language, style)
    return fig


def detail(key, data, labels, *, language="zh", style=None):
    style = style or Appearance.for_models(len(labels))
    d = data[key]
    cols = min(len(labels), 3)
    bands = (len(labels)+cols-1)//cols
    large = len(d.ref) >= 8000
    heights = [1, .34]*bands + ([.04] if large else [])
    natural = (3.95*cols+.65, 5.1*bands+(.76 if large else .15))
    fig = plt.figure(figsize=style.size(natural), layout="constrained")
    fig.get_layout_engine().set(w_pad=.12, h_pad=.065, wspace=.07, hspace=.035)
    grid = fig.add_gridspec(len(heights), cols, height_ratios=heights)
    pairs, meshes = [], []
    for i, label in enumerate(labels):
        row, col = divmod(i, cols)
        top = fig.add_subplot(grid[2*row, col])
        bottom = fig.add_subplot(grid[2*row+1, col], sharex=top)
        pairs.append((top, bottom))
        for ax, is_residual in ((top, False), (bottom, True)):
            mesh = scatter(ax, key, d, i, style, residual=is_residual)
            if mesh is not None:
                meshes.append(mesh)
        top.tick_params(labelbottom=False)
        bottom.set_xlabel(word(language, "参考值 · ", "Reference · ")+prop_label(key,language)+"\n"+label)
        if col == 0:
            top.set_ylabel(word(language, "预测值", "Prediction")+f" ({PROPS[key][2]})")
            bottom.set_ylabel(word(language, "误差", "Error")+f" ({PROPS[key][3]})")
    if meshes:
        density_key(fig, meshes, fig.add_subplot(grid[-1, 0]), language, style)
    # Share the physical x scale as well as the numerical limits.
    fig.canvas.draw()
    fig.set_layout_engine("none")
    for top, bottom in pairs:
        square, strip = top.get_position(), bottom.get_position()
        bottom.set_position([square.x0, strip.y0, square.width, strip.height])
    return fig


def summary(data, labels, *, language="zh", style=None):
    style = style or Appearance.for_models(len(labels))
    sources = list(dict.fromkeys(str(s) for d in data.values() for s in d.sources if s))
    groups = [None, *sources]
    natural = (3.45*len(data)+1.1, max(2.7,.51*len(groups)+1.9))
    fig, axes = plt.subplots(1, len(data), squeeze=False, figsize=style.size(natural), layout="constrained")
    fig.get_layout_engine().set(w_pad=.09, h_pad=.08, wspace=.055, hspace=.05)
    handles = []
    points = np.arange(len(groups))[::-1]
    for col, (key, d) in enumerate(data.items()):
        ax = axes[0, col]
        axes_style(ax)
        if sources:
            ax.axhspan(points[0]-.43, points[0]+.43, color="#EFF4F6", lw=0, zorder=0)
        ax.grid(axis="x", lw=.55, color="#DCE4E8")
        by_model = []
        for i, (label, pred) in enumerate(zip(labels, d.preds)):
            errors = (pred-d.ref)*PROPS[key][4]
            values = []
            for group in groups:
                selected = errors if group is None else errors[d.sources == group]
                values.append(np.sqrt(np.mean(selected**2)) if selected.size else np.nan)
            by_model.append(values)
            offset = 0 if len(labels) <= 2 else .43*(.5-i/(len(labels)-1))
            color = style.model_color(i)
            mark = ax.scatter(values, points+offset, s=style.point_size*2.6,
                              marker=("o","D","^","s","v","P")[i%6],
                              facecolor="white" if i==0 else color,
                              edgecolor=color, linewidth=.95, zorder=3, label=label)
            if col == 0:
                handles.append(mark)
        if len(by_model) == 2:
            ax.hlines(points, by_model[0], by_model[1], color="#A3B2B9", lw=1.2, zorder=2)
        ax.set(yticks=points, yticklabels=[word(language,"全部","All"), *sources],
               ylim=(-.55, len(groups)-.45))
        ax.tick_params(axis="y", labelleft=(col==0), length=0)
        ax.set_xlabel(prop_label(key,language,error=True)+"\nRMSE", labelpad=5)
        high = max(ax.get_xlim()[1], .01)
        ax.set_xlim(-.04*high, 1.02*high)
    fig.legend(handles, labels, loc="outside lower center", ncols=min(4,len(labels)),
               frameon=False, columnspacing=1.7)
    return fig
