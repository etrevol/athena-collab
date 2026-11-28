"""One look for every figure ath draws."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
from matplotlib.colors import LinearSegmentedColormap              # noqa: E402

# categorical slots, assigned in this order and never cycled (validated for CVD)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
STATUS = {"ok": "#0ca30c", "warn": "#fab219", "FAIL": "#d03b3b"}

SEQUENTIAL = LinearSegmentedColormap.from_list(
    "ath_blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DIVERGING = LinearSegmentedColormap.from_list(
    "ath_div", ["#104281", "#3987e5", "#9ec5f4", "#f0efec", "#f2a3a2", "#e34948", "#9c2b2a"])


def apply() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 10, "axes.labelsize": 9, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "lines.linewidth": 1.6, "legend.fontsize": 8, "legend.frameon": False,
        "axes.prop_cycle": matplotlib.cycler(color=SERIES),
        "font.size": 9, "figure.dpi": 110, "savefig.dpi": 150,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def log_ok(values) -> bool:
    """A log axis is safe only for finite positive data within a sane range.

    dt_parabolic is ~1e308 when viscosity is off: finite and positive, and enough to
    overflow the tick locator once padded.
    """
    import numpy as np
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return v.size > 0 and bool(np.all(v > 0)) and float(v.max()) < 1e100
