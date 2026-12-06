"""User-adjustable appearance shared by the scientific figures."""
from dataclasses import dataclass
import math
from numbers import Real

import matplotlib as mpl
from matplotlib import colors as mcolors


DEFAULT_COLORS = ("#276487", "#C05331", "#397C68", "#79639C", "#A57928", "#5D6175")
DEFAULT_DENSITY = mcolors.LinearSegmentedColormap.from_list(
    "mlip_density", ["#A5BBC9", "#6696AA", "#316E89", "#0A3B55", "#092B42"]
)


@dataclass(frozen=True)
class Appearance:
    colors: tuple
    density_cmap: object
    width: float | None = None
    height: float | None = None
    point_size: float = 15
    font_size: float = 11

    @classmethod
    def for_models(cls, n_models, *, colors=None, cmap=None, width=None, height=None,
                   point_size=15, font_size=11):
        for key, value in (("width", width), ("height", height), ("point_size", point_size),
                           ("font_size", font_size)):
            if value is None and key in ("width", "height"):
                continue
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{key} 必须是大于零的有限数值。")
        if colors is not None:
            if not isinstance(colors, (tuple, list)) or len(colors) != n_models:
                raise ValueError(f"colors 须按模型顺序提供 {n_models} 个颜色。")
            if any(not isinstance(c, str) or not mcolors.is_color_like(c) for c in colors):
                raise ValueError("颜色可以使用十六进制色号（如 #276487）或 Matplotlib 颜色名。")
            palette = tuple(colors)
        elif n_models <= len(DEFAULT_COLORS):
            palette = DEFAULT_COLORS[:n_models]
        else:
            # Reuse this order for every figure, including grouped RMSE and error curves.
            palette = tuple(mpl.colormaps["turbo"]((i+.5)/n_models) for i in range(n_models))
        if cmap is None:
            density = DEFAULT_DENSITY
        elif isinstance(cmap, str) and cmap in mpl.colormaps:
            density = mpl.colormaps[cmap]
        else:
            raise ValueError("cmap 应为 Matplotlib 色带名称，例如 cividis、viridis 或 Blues。")
        return cls(palette, density, width, height, point_size, font_size)

    def model_color(self, index):
        return self.colors[index]

    def size(self, natural):
        w, h = natural
        if self.width is not None and self.height is not None:
            return self.width, self.height
        if self.width is not None:
            return self.width, self.width*h/w
        if self.height is not None:
            return self.height*w/h, self.height
        return w, h

    def rc(self):
        return {
            "font.size": self.font_size,
            "axes.labelsize": self.font_size,
            "xtick.labelsize": self.font_size*.86,
            "ytick.labelsize": self.font_size*.86,
            "legend.fontsize": self.font_size*.88,
            "axes.labelcolor": "#233947",
            "text.color": "#233947",
            "xtick.color": "#48606B",
            "ytick.color": "#48606B",
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
