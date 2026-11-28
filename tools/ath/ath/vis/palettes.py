"""Colour maps by preset, and line colours.

    classic  per variable, as vis2d drew them: inferno for density, plasma for pressure,
             RdBu_r / coolwarm / PuOr for the velocities, RdBu_r for any deviation
    ath      one blue ramp for magnitudes, blue-red around a grey zero for signed fields
    <name>   any matplotlib or pypalettes map for magnitudes; signed fields keep RdBu_r

Magnitude maps are perceptually uniform; a signed field always gets a diverging map
centred on zero.
"""

from __future__ import annotations

import matplotlib
from matplotlib.colors import LinearSegmentedColormap

from .. import style

CLASSIC = {"rho": "inferno", "press": "plasma", "vel1": "RdBu_r", "vel2": "coolwarm",
           "vel3": "PuOr", "mom1": "RdBu_r", "mom2": "coolwarm", "mom3": "PuOr",
           "T": "magma", "entropy": "cividis", "cs": "viridis", "mach": "viridis",
           "speed": "viridis", "l": "viridis", "omega": "viridis"}
SIGNED = {"vel1", "vel2", "vel3", "mom1", "mom2", "mom3", "f_grav", "f_centr", "f_press", "f_sum",
          "resid_r", "T_rphi"}


def _named(name: str):
    try:
        return matplotlib.colormaps[name]
    except KeyError:
        pass
    try:
        from pypalettes import load_cmap
        return load_cmap(name, cmap_type="continuous")
    except Exception as exc:                                  # noqa: BLE001
        raise ValueError(f"no colour map '{name}' in matplotlib or pypalettes") from exc


def cmap(field: str, preset: str = "classic", signed: bool | None = None):
    signed = (field in SIGNED) if signed is None else signed
    if preset == "classic":
        if signed and field not in CLASSIC:
            return _named("RdBu_r")
        return _named(CLASSIC.get(field, "RdBu_r" if signed else "viridis"))
    if preset == "ath":
        return style.DIVERGING if signed else style.SEQUENTIAL
    return _named("RdBu_r") if signed else _named(preset)


def deviation_cmap(preset: str = "classic"):
    return style.DIVERGING if preset == "ath" else _named("RdBu_r")


def lines(n: int, palette: str | None = None) -> list:
    """n categorical colours: the validated default order, or a pypalettes palette."""
    if palette:
        try:
            from pypalettes import load_cmap
            cols = [c[:7] for c in load_cmap(palette).hex]
            return [cols[i % len(cols)] for i in range(n)]
        except Exception:                                     # noqa: BLE001
            pass
    return [style.SERIES[i % len(style.SERIES)] for i in range(n)]


def vector_background():
    """Grey backdrop under vectors: arrows stay legible without alpha on the mesh."""
    return LinearSegmentedColormap.from_list("vecbg", ["#ffffff", "#a8a8a8"])
