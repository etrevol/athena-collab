"""The figures. Every function takes a View and an Opts and returns a matplotlib figure.

map        fields on the plane of the run's own geometry: a disk for cylindrical (r, phi),
           a meridional plane for spherical (r, theta), x-y for Cartesian; 3D is cut first
profile    fields along one coordinate at several times (mean over the others, or a cut)
spacetime  one field against radius and time
history    history columns, the timestep and its constraints
modes      azimuthal Fourier amplitudes, with the growth rate fitted where it is linear
forces     the output-2 (uov) fields as radial profiles
summary    history, profile, map, deviation map in one figure
"""

from __future__ import annotations

import functools
import math
import pathlib
from dataclasses import dataclass, field

import numpy as np

from .. import style
from . import data as D
from . import look as LK
from . import palettes as P

style.apply()
import matplotlib.pyplot as plt                                      # noqa: E402
from matplotlib.colors import LogNorm, Normalize, SymLogNorm, TwoSlopeNorm  # noqa: E402


@dataclass
class Opts:
    fields: list | None = None
    frames: str | None = None
    norm: str = "none"             # none | azimuthal | initial
    scale: str = "auto"            # auto | log | linear | symlog
    cmap: str | None = None        # None: the style's
    pct: tuple = (2.0, 98.0)
    vmin: float | None = None
    vmax: float | None = None
    r: tuple | None = None
    phi: tuple | None = None
    cut: str | None = None
    unwrap: bool = False
    vectors: str | None = None     # velocity | momentum
    vec_frame: str = "perturbation"
    vec_style: str = "quiver"
    vec_comp: str = "both"
    vec_density: float = 0.8
    vec_clip: float = 92.0
    vec_arrows: int = 18
    contour: str | None = None
    along: str = "x1"
    at: str | None = None
    palette: str | None = None
    fixed: dict = field(default_factory=dict)   # field -> (vmin, vmax): colour limits held over a movie
    fixed_y: dict = field(default_factory=dict) # field -> (lo, hi, log): y axes held over a movie
    ylim: tuple | None = None
    legend: str = "best"
    # text; None takes the style's (look.py)
    style: str | None = None
    look: dict | None = None       # the resolved style, set on first use
    title: str | None = None
    panel_title: str | None = None
    info: str | None = None
    info_pos: str | None = None
    xlabel: str | None = None
    ylabel: str | None = None
    clabel: str | None = None
    labels: dict = field(default_factory=dict)  # field, column or coordinate -> label
    mode: str = "auto"             # cube: auto | threshold | mip | surface
    level: float | None = None     # cube: threshold / surface level on the colour scale, 0..1
    opacity: float = 1.0           # cube
    view: str | None = None        # cube: "azimuth,elevation" in degrees
    res: int = 420                 # cube: image size in pixels
    spin: float = 0.0              # cube movie: degrees the camera turns per frame
    bg: str = "dark"               # cube: dark | light


POSITIVE = LK.POSITIVE


def prepare(opts: Opts) -> Opts:
    """Resolve the style once; the options given explicitly win over it."""
    if opts.look is None:
        opts.look = LK.resolve(opts.style)
        for k in ("title", "panel_title", "info", "info_pos"):
            if getattr(opts, k) is not None:
                opts.look[k] = getattr(opts, k)
    if opts.cmap is None:
        opts.cmap = opts.look.get("cmap", "classic")
    return opts


def _figure(fn):
    """Build the figure under its style's rcParams and remember the style for savefig."""
    @functools.wraps(fn)
    def build(*args, **kw):
        opts = next(a for a in (*args, *kw.values()) if isinstance(a, Opts))
        prepare(opts)
        with LK.context(opts.look):
            fig = fn(*args, **kw)
        fig._ath_look = opts.look
        return fig
    return build


def save(fig, path, dpi=None, preview=False):
    """savefig under the figure's style; preview also writes a PNG beside a PDF or SVG."""
    path = pathlib.Path(path)
    look = getattr(fig, "_ath_look", None) or LK.BUILTIN["screen"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with LK.context(look):
        fig.savefig(path, dpi=dpi or look.get("dpi", 150), facecolor=fig.get_facecolor())
        if preview and path.suffix != ".png":
            fig.savefig(path.with_suffix(".png"), dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def _size(opts, w, h):
    s = float(opts.look.get("size", 1.0))
    return (w * s, h * s)


def _labels(view, opts) -> LK.Labels:
    return LK.Labels(view, opts.look, opts)


def _ptitle(lab, index, n, text, field_name=""):
    """A panel's title: the style's template, with the panel's own text where it has one."""
    tpl = lab.look.get("panel_title", "{name}") or ""
    if "{letter}" in tpl:
        if n == 1:
            return text if "{name}" in tpl else ""
        letter = "abcdefghijklmnopqrstuvwxyz"[index % 26]
        return f"({letter})" + (f" {text}" if text and "{name}" in tpl else "")
    return text if tpl else ""


def _overrides(fig, axs, opts, cbars=()):
    """--xlabel, --ylabel, --clabel replace the generated ones on every panel."""
    for ax in getattr(axs, "flat", axs if isinstance(axs, (list, tuple)) else [axs]):
        if not ax.get_visible():
            continue
        if opts.xlabel is not None and ax.get_xlabel():
            ax.set_xlabel(opts.xlabel)
        if opts.ylabel is not None and ax.get_ylabel():
            ax.set_ylabel(opts.ylabel)
    if opts.clabel is not None:
        for cb in cbars:
            cb.set_label(opts.clabel)


def _legend(ax, opts, **kw):
    if opts.legend != "none":
        ax.legend(loc=opts.legend, **kw)


# -- helpers -----------------------------------------------------------------------------

def _azimuthal_axis(frame, axes):
    """Which axis of a plane array is azimuthal (0 = rows), or None."""
    g = frame.mesh.geometry
    if (g == "cylindrical" and axes == (0, 1)) or (g == "spherical" and axes == (0, 2)):
        return 0
    return None


def _normalise(v, frame, axes, name, opts, v0=None):
    if opts.norm == "azimuthal":
        ax = _azimuthal_axis(frame, axes)
        if ax is None:
            raise ValueError("--norm azimuthal needs a plane that contains the azimuth")
        mean = np.nanmean(v, axis=ax, keepdims=True)
        return v / mean - 1.0 if name in POSITIVE else v - mean
    if opts.norm == "initial" and v0 is not None:
        return v / v0 - 1.0 if name in POSITIVE else v - v0
    return v


def _roundoff(dev, raw, name, norm) -> str:
    """A deviation at machine precision is noise the colour map would dress up as structure."""
    if norm == "none" or not np.isfinite(dev).any():
        return ""
    scale = 1.0 if name in POSITIVE else (np.nanmax(np.abs(raw)) or 1.0)
    a = np.nanmax(np.abs(dev)) / scale
    return f" (round-off only: {a:.0e})" if a < 1e-10 else ""


def _limits(v, name, opts, signed):
    fixed = opts.fixed.get(name)
    if fixed:
        return fixed
    finite = v[np.isfinite(v)]
    if finite.size == 0:
        return (0.0, 1.0)
    if signed:
        lim = float(np.percentile(np.abs(finite), opts.pct[1])) or float(np.max(np.abs(finite))) or 1.0
        return (opts.vmin if opts.vmin is not None else -lim, opts.vmax if opts.vmax is not None else lim)
    lo = opts.vmin if opts.vmin is not None else float(np.percentile(finite, opts.pct[0]))
    hi = opts.vmax if opts.vmax is not None else float(np.percentile(finite, opts.pct[1]))
    return (lo, hi if hi > lo else lo + 1e-30)


def _norm_for(v, name, opts, signed, limits):
    lo, hi = limits
    scale = opts.scale
    if scale == "auto":
        pos = v[np.isfinite(v) & (v > 0)]
        scale = "log" if (not signed and name in POSITIVE and pos.size and
                          pos.max() / max(pos.min(), 1e-300) > 100) else "linear"
    if scale == "log" and not signed:
        pos = v[np.isfinite(v) & (v > 0)]
        lo = opts.vmin or (limits[0] if limits[0] > 0 else float(pos.min()) if pos.size else 1e-30)
        hi = opts.vmax or (limits[1] if opts.fixed.get(name) else float(pos.max()) if pos.size else 1.0)
        return LogNorm(max(lo, 1e-300), max(hi, lo * 1.0001))
    if scale == "symlog" or (scale == "log" and signed):
        lt = max(abs(hi), abs(lo)) * 1e-3 or 1e-12
        return SymLogNorm(lt, vmin=lo, vmax=hi)
    if signed:
        return TwoSlopeNorm(0.0, min(lo, -1e-300), max(hi, 1e-300))
    return Normalize(lo, hi)


def _mask_ranges(v, frame, axes, opts):
    if not (opts.r or opts.phi):
        return v
    v = np.array(v, dtype=float)
    ca, cb = frame.x[axes[0]], frame.x[axes[1]]
    if opts.r:
        v[:, (ca < opts.r[0]) | (ca > opts.r[1])] = np.nan
    if opts.phi:
        v[(cb < opts.phi[0]) | (cb > opts.phi[1]), :] = np.nan
    return v


def _plane_labels(lab, frame, axes, drawn, unwrap):
    """Axis labels of a plane: the real-space names it is drawn in, or its coordinates."""
    if unwrap or drawn[0] not in ("x", "y", "z", "R"):
        return lab.coordinate(axes[0]), lab.coordinate(axes[1])
    return lab.coordinate(axes[0], drawn[0]), lab.coordinate(axes[1], drawn[1])


def _decorate_plane(ax, frame, axes, drawn, opts, lab, unwrap=False):
    ax.grid(False)
    if drawn[0] in ("x", "R") and not unwrap:
        ax.set_aspect("equal")
        disk = frame.mesh.geometry in ("cylindrical", "spherical") and drawn == ("x", "y")
        if disk:                                               # rings every so often
            rmax = frame.mesh.bounds[axes[0]][1]
            for rr in _nice_rings(frame.mesh.bounds[axes[0]][0], rmax):
                ax.add_patch(plt.Circle((0, 0), rr, fill=False, lw=0.5, alpha=0.3, color=style.MUTED))
        if opts.r:
            R = opts.r[1]
            if drawn == ("x", "y"):
                ax.set_xlim(-R, R)
                ax.set_ylim(-R, R)
            else:
                ax.set_xlim(0, R)
                ax.set_ylim(-R, R)
    xl, yl = _plane_labels(lab, frame, axes, drawn, unwrap)
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)


def _nice_rings(rmin, rmax):
    step = 10 ** math.floor(math.log10(max(rmax, 1e-30)))
    if rmax / step < 3:
        step /= 2
    return [k * step for k in range(1, int(rmax / step) + 1)]


# -- map ------------------------------------------------------------------------------------

def _plane_vectors(frame, axes, opts):
    """(Xc, Yc, U, V) at cell centres in the plotting plane, Cartesian components."""
    comp = {0: "vel1", 1: "vel2", 2: "vel3"}
    ua, _ = D.plane(frame, comp[axes[0]], opts.cut)
    ub, _ = D.plane(frame, comp[axes[1]], opts.cut)
    if opts.vectors == "momentum":
        rho, _ = D.plane(frame, "rho", opts.cut)
        ua, ub = ua * rho, ub * rho
    if opts.vec_frame == "perturbation":
        ax = _azimuthal_axis(frame, axes)
        if ax is not None:
            ua = ua - np.nanmean(ua, axis=ax, keepdims=True)
            ub = ub - np.nanmean(ub, axis=ax, keepdims=True)
    if opts.vec_comp == "radial":
        ub = np.zeros_like(ub)
    elif opts.vec_comp == "azimuthal":
        ua = np.zeros_like(ua)
    A, B = np.meshgrid(frame.x[axes[0]], frame.x[axes[1]])
    g = frame.mesh.geometry
    if (g == "cylindrical" and axes == (0, 1)) or (g == "spherical" and axes == (0, 2)):
        X, Y = A * np.cos(B), A * np.sin(B)
        U = ua * np.cos(B) - ub * np.sin(B)
        V = ua * np.sin(B) + ub * np.cos(B)
    elif g == "spherical" and axes == (0, 1):
        X, Y = A * np.sin(B), A * np.cos(B)
        U = ua * np.sin(B) + ub * np.cos(B)
        V = ua * np.cos(B) - ub * np.sin(B)
    else:
        X, Y, U, V = A, B, ua, ub
    return X, Y, U, V


def _draw_vectors(ax, frame, axes, opts):
    X, Y, U, V = _plane_vectors(frame, axes, opts)
    mag = np.hypot(U, V)
    if not np.isfinite(mag).any() or np.nanmax(mag) == 0:
        ax.text(0.02, 0.02, "no flow to draw (axisymmetric)", transform=ax.transAxes, fontsize=7,
                color=style.INK2)
        return
    if opts.vec_style == "stream":
        from scipy.interpolate import griddata
        n = 120
        xs = np.linspace(np.nanmin(X), np.nanmax(X), n)
        ys = np.linspace(np.nanmin(Y), np.nanmax(Y), n)
        GX, GY = np.meshgrid(xs, ys)
        pts = np.column_stack([X.ravel(), Y.ravel()])
        GU = griddata(pts, U.ravel(), (GX, GY), method="linear")
        GV = griddata(pts, V.ravel(), (GX, GY), method="linear")
        ax.streamplot(xs, ys, GU, GV, density=opts.vec_density, color="black", linewidth=0.6,
                      arrowsize=0.7)
        return
    sb = max(1, X.shape[0] // opts.vec_arrows)
    sa = max(1, X.shape[1] // opts.vec_arrows)
    Xs, Ys, Us, Vs = X[::sb, ::sa], Y[::sb, ::sa], U[::sb, ::sa], V[::sb, ::sa]
    m = np.hypot(Us, Vs)
    cap = np.nanpercentile(m, opts.vec_clip) if np.isfinite(m).any() else 1.0
    shrink = np.where(m > cap, cap / np.maximum(m, 1e-300), 1.0)
    q = ax.quiver(Xs, Ys, Us * shrink, Vs * shrink, color="black", width=0.0025, scale_units="xy",
                  angles="xy", scale=cap / (0.9 * _spacing(Xs, Ys)) if cap else None)
    ax.quiverkey(q, 0.86, 1.02, cap, f"{cap:.2g}", labelpos="E", fontproperties={"size": 7})


def _spacing(X, Y):
    d = np.hypot(np.diff(X, axis=1), np.diff(Y, axis=1))
    return float(np.nanmedian(d)) if d.size else 1.0


@_figure
def map_figure(view, k: int, opts: Opts):
    frame = view.frame(k)
    if frame.mesh.dims < 2:
        raise ValueError("a map needs a 2D or 3D run; use `ath vis <run> profile`")
    lab = _labels(view, opts)
    fields = opts.fields or [f for f in ("rho", "press", "vel1", "vel2") if f in frame.fields]
    ncol = 1 if len(fields) == 1 else (2 if len(fields) <= 4 else 3)
    nrow = math.ceil(len(fields) / ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=_size(opts, 5.2 * ncol, 4.6 * nrow), squeeze=False)
    v0frame = view.frame(0) if opts.norm == "initial" else None
    cbars = []
    for i, (ax, name) in enumerate(zip(axs.flat, fields)):
        raw, axes = D.plane(frame, name, opts.cut)
        v0 = D.plane(v0frame, name, opts.cut)[0] if v0frame is not None else None
        v = _normalise(raw, frame, axes, name, opts, v0)
        v = _mask_ranges(v, frame, axes, opts)
        # diverging around zero only when the values change sign
        signed = opts.norm != "none" or bool(np.nanmin(v) < 0 < np.nanmax(v))
        cm = P.deviation_cmap(opts.cmap) if opts.norm != "none" else P.cmap(name, opts.cmap, signed)
        norm = _norm_for(v, name, opts, signed, _limits(v, name if opts.norm == "none" else "dev_" + name,
                                                         opts, signed))
        if opts.unwrap:
            A, B = np.meshgrid(frame.mesh.faces(axes[0]), frame.mesh.faces(axes[1]))
            drawn = (None, None)
            m = ax.pcolormesh(A, B, v, cmap=cm, norm=norm, shading="flat", rasterized=True)
        else:
            X, Y, drawn = D.corners(frame, axes)
            m = ax.pcolormesh(X, Y, v, cmap=cm, norm=norm, shading="flat", rasterized=True)
        if opts.contour:
            cv, _ = D.plane(frame, opts.contour, opts.cut)
            if opts.unwrap:
                CX, CY = np.meshgrid(frame.x[axes[0]], frame.x[axes[1]])
            else:
                CX, CY, _, _ = _plane_vectors(frame, axes, Opts(vectors="velocity"))
            pos = cv[np.isfinite(cv) & (cv > 0)]
            levels = np.logspace(np.log10(pos.min()), np.log10(pos.max()), 8)[1:-1] if pos.size else 6
            ax.contour(CX, CY, cv, levels=levels, colors="white", linewidths=0.5, alpha=0.8)
        if opts.vectors and not opts.unwrap:
            _draw_vectors(ax, frame, axes, opts)
        _decorate_plane(ax, frame, axes, drawn, opts, lab, opts.unwrap)
        cbars.append(fig.colorbar(m, ax=ax, shrink=0.85, label=lab.field(name, opts.norm)))
        ax.set_title(_ptitle(lab, i, len(fields), lab.name(name)) + _roundoff(v, raw, name, opts.norm), loc="left")
    for ax in list(axs.flat)[len(fields):]:
        ax.set_visible(False)
    _overrides(fig, axs, opts, cbars)
    LK.finish(fig, axs, lab, frame, "map", fields[0] if len(fields) == 1 else "")
    return fig


# -- profiles --------------------------------------------------------------------------------

def _reduce(frame, name, along: str, at: str | None):
    """(coordinate, value) of a field along one axis: the mean over the others, or a cut.

    along: 'x1' | 'x2' | 'x3'; at: None, or 'x2=<value>' to cut through that coordinate.
    """
    array_axis = {0: 2, 1: 1, 2: 0}                           # coordinate -> array axis
    a = int(along[1]) - 1
    v = frame.get(name)                                       # (n3, n2, n1)
    keep = array_axis[a]
    if at:
        b, where = at.split("=")
        bi = int(b[1]) - 1
        k = int(np.argmin(np.abs(frame.x[bi] - D._num(where))))
        v = np.take(v, k, axis=array_axis[bi])
        if array_axis[bi] < keep:
            keep -= 1
    other = tuple(i for i in range(v.ndim) if i != keep)
    return frame.x[a], (np.nanmean(v, axis=other) if other else v)


def _profile_label(lab, name, frame, along, at):
    """<rho>_phi / rho_0 for a mean, rho / rho_0 at phi = 1.2 for a cut."""
    if name in lab.overrides and not LK._math(lab.overrides[name]):
        return lab.overrides[name]
    if frame.mesh.dims < 2:
        return lab.field(name)
    coords = LK.COORDINATES.get(lab.geometry, LK.COORDINATES["box"])
    a = int(along[1]) - 1
    if at:
        b, where = at.split("=")
        return lab.field(name) + f",  ${coords[int(b[1]) - 1]}$ = {where}"
    over = "".join(coords[i] for i in range(3) if i != a and frame.mesh.bounds[i][2] > 1)
    s = lab.symbol(name)
    unit = lab._unit(LK.DIMENSION.get(name))
    return rf"$\langle {s}\rangle_{{{over}}}$" + (f" / ${unit}$" if unit else "")


def _y_axis(ax, name, ys, opts):
    fixed = opts.fixed_y.get(name)
    if fixed:
        lo, hi, log = fixed
        if log:
            ax.set_yscale("log")
        ax.set_ylim(lo, hi)
    elif opts.scale == "log" or (opts.scale == "auto" and name in POSITIVE and style.log_ok(ys)
                                 and ys.max() / max(ys[ys > 0].min(), 1e-300) > 100):
        ax.set_yscale("log")
    elif opts.scale == "symlog":
        ax.set_yscale("symlog", linthresh=max(np.abs(ys).max() * 1e-3, 1e-300))
    if opts.ylim:
        ax.set_ylim(*opts.ylim)


@_figure
def profile_figure(view, opts: Opts):
    ks = view.pick(opts.frames or "0,mid,-1")
    first = view.frame(ks[-1])
    lab = _labels(view, opts)
    fields = opts.fields or ([f for f in ("rho", "press", "vel2", "vel1") if f in first.fields]
                             if first.mesh.dims > 1 else list(first.fields))
    ncol = 1 if len(fields) == 1 else 2
    nrow = math.ceil(len(fields) / ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=_size(opts, 4.8 * ncol, 3.2 * nrow), squeeze=False, sharex=True)
    colours = P.lines(len(ks), opts.palette)
    model = _analytic(view) if opts.along == "x1" and not opts.at else None
    for ci, k in enumerate(ks):
        f = view.frame(k)
        for ax, name in zip(axs.flat, fields):
            x, y = _reduce(f, name, opts.along, opts.at)
            ax.plot(x, y, color=colours[ci], label=lab.time(f.time))
    if model:
        mod, p, d = model
        x = first.x[0]
        prof = mod.profiles(p, d, x)
        for ax, name in zip(axs.flat, fields):
            if name in prof:
                ax.plot(x, prof[name], color=style.MUTED, lw=1.0, ls="--", label="initial, analytic")
    for i, (ax, name) in enumerate(zip(axs.flat, fields)):
        ys = np.concatenate([ln.get_ydata() for ln in ax.get_lines()])
        _y_axis(ax, name, ys, opts)
        ax.set_ylabel(_profile_label(lab, name, first, opts.along, opts.at))
        if len(fields) > 1:
            ax.set_title(_ptitle(lab, i, len(fields), lab.name(name)), loc="left")
        if opts.r and opts.along == "x1":
            ax.set_xlim(*opts.r)
    for ax in axs[-1]:
        ax.set_xlabel(lab.coordinate(int(opts.along[1]) - 1))
    _legend(axs.flat[0], opts)
    for ax in list(axs.flat)[len(fields):]:
        ax.set_visible(False)
    _overrides(fig, axs, opts)
    LK.finish(fig, axs, lab, first if len(ks) == 1 else None, "profile", fields[0] if len(fields) == 1 else "")
    return fig


def _analytic(view):
    try:
        pr = view.run.problem(D._tree(view.run))
        p = view.spec["params"]
        if hasattr(pr.model, "profiles"):
            return pr.model, p, pr.derive(p)
    except Exception:                                         # noqa: BLE001
        pass
    return None


# -- space-time ------------------------------------------------------------------------------

@_figure
def spacetime_figure(view, opts: Opts):
    n = len(view.index())
    if n < 2:
        raise ValueError("space-time needs at least two snapshots")
    lab = _labels(view, opts)
    ks = list(range(0, n, max(1, n // 300)))
    name = (opts.fields or ["rho"])[0]
    rows, times = [], []
    for k in ks:
        f = view.frame(k)
        x, y = _reduce(f, name, "x1", None)
        rows.append(y)
        times.append(f.time / view.unit)
    Z = np.array(rows)
    if opts.norm == "initial":
        Z = Z / Z[0] - 1.0 if name in POSITIVE else Z - Z[0]
    signed = opts.norm != "none" or (np.nanmin(Z) < 0 < np.nanmax(Z))
    cm = P.deviation_cmap(opts.cmap) if signed else P.cmap(name, opts.cmap, False)
    norm = _norm_for(Z, name, opts, signed, _limits(Z, name, opts, signed))
    fig, ax = plt.subplots(figsize=_size(opts, 7.5, 4.6))
    xf = view.mesh.faces(0)
    tf = np.concatenate([[times[0]], 0.5 * (np.array(times[1:]) + np.array(times[:-1])), [times[-1]]])
    m = ax.pcolormesh(xf, tf, Z, cmap=cm, norm=norm, shading="flat", rasterized=True)
    ax.grid(False)
    label = lab.field(name, "initial" if opts.norm == "initial" else "none")
    if view.mesh.dims > 1 and not (name in lab.overrides and not LK._math(lab.overrides[name])):
        label = _profile_label(lab, name, view.frame(0), "x1", None) if opts.norm == "none" else label
    cb = fig.colorbar(m, ax=ax, label=label)
    ax.set_xlabel(lab.coordinate(0))
    ax.set_ylabel(lab.time_axis())
    if opts.r:
        ax.set_xlim(*opts.r)
    ax.set_title(_ptitle(lab, 0, 1, lab.name(name)), loc="left")
    _overrides(fig, ax, opts, [cb])
    LK.finish(fig, ax, lab, None, "spacetime", name)
    return fig


# -- history ---------------------------------------------------------------------------------

@_figure
def history_figure(views, opts: Opts):
    h0 = views[0].rd.hst
    if h0 is None and not len(views[0].rd.log):
        raise ValueError("no history file and no cycle summaries")
    lab = _labels(views[0], opts)
    cols = opts.fields
    if not cols:
        cols = [c for c in ("disk_mass", "mass", "mdot_in", "mdot_out", "tot-E") if h0 is not None and c in h0]
        cols += ["dt"]
    colours = P.lines(len(views), opts.palette)
    fig, axs = plt.subplots(len(cols), 1, figsize=_size(opts, 7.8, 2.1 * len(cols)), sharex=True, squeeze=False)
    for ax, c in zip(axs[:, 0], cols):
        for i, v in enumerate(views):
            if c == "dt":
                lg = v.rd.log
                if not len(lg):
                    continue
                t = lg[:, 1] / v.unit
                ax.plot(t, lg[:, 2], color=colours[i], label=r"$\Delta t$" if len(views) == 1 else v.run.id)
                if len(views) == 1:
                    for kk, nm, col in ((3, r"$\Delta t_\mathrm{hyp}$", style.SERIES[1]),
                                        (4, r"$\Delta t_\mathrm{par}$", style.SERIES[2])):
                        if style.log_ok(lg[:, kk]):
                            ax.plot(t, lg[:, kk], color=col, lw=1.0, label=nm)
                if style.log_ok(lg[:, 2]):
                    ax.set_yscale("log")
                continue
            h = v.rd.hst
            if h is None or c not in h:
                continue
            y = h[c]
            rel = c in LK.RELATIVE and y[0]
            ax.plot(h["time"] / v.unit, y / y[0] - 1.0 if rel else y, color=colours[i],
                    label=v.run.id if len(views) > 1 else lab.column_symbol(c))
        ax.set_ylabel(lab.column(c, relative=c in LK.RELATIVE))
        if ax.get_lines() and (len(views) > 1 or c == "dt"):
            _legend(ax, opts)
    axs[-1, 0].set_xlabel(lab.time_axis())
    _overrides(fig, axs, opts)
    LK.finish(fig, axs, lab, None, "history", template=None if len(views) == 1 else "")
    return fig


@_figure
def diagnostics_figure(view, opts: Opts):
    """The generator's own health columns, one question per panel: where the mass went,
    the accretion rate, the floors and the margin above them, the timestep limits."""
    h = view.rd.hst
    need = ("m_in", "mdot_in", "n_dfloor", "rho_min", "dt_hyd")
    if h is None or not any(c in h for c in need):
        raise ValueError("this generator writes no diagnostic columns (m_in, mdot_in, n_dfloor, ...)")
    lab = _labels(view, opts)
    t = h["time"] / view.unit
    scale = view.spec.get("derived", {}).get("mass_scale")
    fig, axs = plt.subplots(3, 2, figsize=_size(opts, 11, 8.4), sharex=True)
    S = style.SERIES
    sym = lab.column_symbol
    fs = float(opts.look.get("font_size", 9)) - 1

    ax = axs[0, 0]
    if "m_in" in h:
        ax.plot(t, h["m_in"], color=S[0], label=f"{sym('m_in')}, through the inner boundary")
        ax.plot(t, h["m_out"], color=S[1], label=f"{sym('m_out')}, through the outer boundary")
        if scale and "mass" in h:
            lost = -(h["mass"] - h["mass"][0]) * scale
            ax.plot(t, lost, color=S[2], lw=1.0, ls="--", label=r"$-\Delta M_\mathrm{domain}$")
            res = np.max(np.abs(lost - h["m_in"] - h["m_out"])) / (h["mass"][0] * scale)
            ax.set_title(_ptitle(lab, 0, 6, f"where the mass went; the budget closes to {res:.0e} of $M(0)$"),
                         loc="left")
        else:
            ax.set_title(_ptitle(lab, 0, 6, "mass through the boundaries"), loc="left")
        ax.set_ylabel(lab._with_unit("M", lab._unit("mass")))
        _legend(ax, opts, fontsize=fs)

    ax = axs[0, 1]
    if "mdot_in" in h:
        ax.plot(t, h["mdot_in"], color=S[0], label=f"{sym('mdot_in')}, into the hole")
        if "mdot_out" in h:
            ax.plot(t, h["mdot_out"], color=S[1], label=f"{sym('mdot_out')}, outwards")
        lim = np.max(np.abs(np.r_[h["mdot_in"], h.get("mdot_out", h["mdot_in"])]))
        if lim > 0:
            ax.set_yscale("symlog", linthresh=max(lim * 1e-4, 1e-300))
        ax.axhline(0, color="#999999", lw=0.6)
        ax.set_ylabel(lab._with_unit(r"\dot M", lab._unit("mass_rate")))
        ax.set_title(_ptitle(lab, 1, 6, "accretion and outflow rate; negative is inflow"), loc="left")
        _legend(ax, opts, fontsize=fs)

    ax = axs[1, 0]
    if "n_dfloor" in h:
        ax.step(t, h["n_dfloor"], where="post", color=S[0], label=sym("n_dfloor"))
        ax.step(t, h["n_pfloor"], where="post", color=S[1], label=sym("n_pfloor"))
        ax.set_ylabel("cells on a floor")
        first = np.nonzero((h["n_dfloor"] + h["n_pfloor"]) > 0)[0]
        ax.set_title(_ptitle(lab, 2, 6, "floors: none, as in a healthy run" if not first.size else
                              f"floors: first at {lab.time(t[first[0]] * view.unit)}"), loc="left")
        _legend(ax, opts, fontsize=fs)

    ax = axs[1, 1]
    if "rho_min" in h and view.rd.dfloor and view.rd.pfloor:
        ax.plot(t, h["rho_min"] / view.rd.dfloor, color=S[0], label=r"$\rho_\mathrm{min}/\rho_\mathrm{floor}$")
        ax.plot(t, h["p_min"] / view.rd.pfloor, color=S[1], label=r"$p_\mathrm{min}/p_\mathrm{floor}$")
        ax.axhline(1, color=S[7], lw=1.0)
        ax.axhline(10, color=S[7], lw=0.8, ls=":")
        ax.set_yscale("log")
        ax.set_ylabel("margin above the floor")
        ax.set_title(_ptitle(lab, 3, 6, "margin: the floor is 1, below 10 is one fluctuation away"), loc="left")
        _legend(ax, opts, fontsize=fs)

    ax = axs[2, 0]
    if "dt_hyd" in h:
        ax.plot(t, h["dt_hyd"], color=S[0], label=f"{sym('dt_hyd')}, Courant")
        vis = h["dt_visc"] < 1e300 if "dt_visc" in h else np.zeros_like(t, bool)
        if np.any(vis):
            ax.plot(t[vis], h["dt_visc"][vis], color=S[1], label=f"{sym('dt_visc')}, viscous")
        ax.set_yscale("log")
        ax.set_ylabel(lab._with_unit(r"\Delta t", lab._unit("time_code")))
        ax.set_title(_ptitle(lab, 4, 6, "timestep limits; the smaller one is taken"
                              + ("" if np.any(vis) else " (inviscid)")), loc="left")
        _legend(ax, opts, fontsize=fs)

    ax = axs[2, 1]
    for i, c in enumerate(("disk_mass", "mass")):
        if c in h and h[c][0]:
            ax.plot(t, h[c] / h[c][0] - 1.0, color=S[i], label=sym(c))
    ax.axhline(0, color="#999999", lw=0.6)
    ax.set_ylabel(r"$M/M(0) - 1$")
    ax.set_title(_ptitle(lab, 5, 6, "torus body and the whole domain"), loc="left")
    if ax.get_lines():
        _legend(ax, opts, fontsize=fs)

    for ax in axs[2]:
        ax.set_xlabel(lab.time_axis())
    for ax in axs.flat:
        if not ax.get_lines():
            ax.set_visible(False)
    _overrides(fig, axs, opts)
    LK.finish(fig, axs, lab, None, "diagnostics")
    return fig


# -- cube -----------------------------------------------------------------------------------

_VOLUMES: dict = {}


def _view_angles(opts, turn=0.0):
    az, el = (35.0, 25.0) if not opts.view else (float(v) for v in opts.view.split(","))
    return (az + turn, el)


@_figure
def cube_figure(view, k: int, opts: Opts, turn: float = 0.0):
    """A 3D frame as a volume in a box: athena-desktop's cube, still."""
    from . import volume as V
    frame = view.frame(k)
    lab = _labels(view, opts)
    name = (opts.fields or ["rho"])[0]
    v = frame.get(name)
    signed = bool(np.nanmin(v) < 0 < np.nanmax(v))
    lims = _limits(v, name, opts, signed)
    nrm = _norm_for(v, name, opts, signed, lims)
    log = isinstance(nrm, LogNorm)
    lo, hi = (nrm.vmin, nrm.vmax)
    cm = P.cmap(name, opts.cmap, signed)
    key = (view.run.dir, frame.time, name, lo, hi, log, opts.unwrap, opts.r)
    vol = _VOLUMES.get(key)
    if vol is None:
        vol = V.Volume(frame, v, lo, hi, log, unwrap=opts.unwrap, crop=opts.r)
        _VOLUMES.clear()                     # one volume kept: a turntable reuses it
        _VOLUMES[key] = vol
    ang = _view_angles(opts, turn)
    bg = V.BG_DARK if opts.bg == "dark" else V.BG_LIGHT
    img, R, tf = V.render(vol, cm, opts.mode, opts.level, opts.opacity, ang, opts.res, background=bg)
    fig, ax = plt.subplots(figsize=_size(opts, 7.6, 6.6))
    fig.patch.set_facecolor(bg if opts.bg == "dark" else style.SURFACE)
    ink = "#c9ccd1" if opts.bg == "dark" else style.INK2
    ax.imshow(img, extent=(-R, R, -R, R), interpolation="bilinear")
    edges = V.box_edges(vol, ang)
    for p0, p1, depth, _, _, _ in edges:
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=ink, lw=0.8,
                alpha=0.8 if depth >= -1e-9 else 0.35, ls="-" if depth >= -1e-9 else (0, (3, 3)))
    fs = float(opts.look.get("font_size", 9)) - 1
    for a in range(3):
        cand = [e for e in edges if e[3] == a]
        e = min(cand, key=lambda e: (e[0][1] + e[1][1]) if a < 2 else (e[0][0] + e[1][0]))
        mx, my = (e[0][0] + e[1][0]) / 2, (e[0][1] + e[1][1]) / 2
        push = 0.05 * R
        mx, my = (mx, my - push) if a < 2 else (mx - push, my)
        lo_w, hi_w = vol.lo_w[a], vol.hi_w[a]
        sym = {"x1": "x_1", "x2": "x_2", "x3": "x_3", "phi": r"\phi", "theta": r"\theta"}.get(vol.labels[a], vol.labels[a])
        ax.text(mx, my, f"${sym}$:  {lo_w:.3g} .. {hi_w:.3g}", color=ink, fontsize=fs,
                ha="center" if a < 2 else "right", va="top" if a < 2 else "center",
                rotation=0 if a < 2 else 90, rotation_mode="anchor")
    ax.set_xlim(-R * 1.08, R * 1.08)
    ax.set_ylim(-R * 1.08, R * 1.08)
    ax.set_aspect("equal")
    ax.set_axis_off()
    from matplotlib.cm import ScalarMappable
    cb = fig.colorbar(ScalarMappable(norm=nrm, cmap=cm), ax=ax, shrink=0.75, pad=0.02)
    cb.set_label(opts.clabel if opts.clabel is not None else lab.field(name), color=ink)
    cb.ax.tick_params(colors=ink, which="both")
    cb.outline.set_edgecolor(ink)
    LK.finish(fig, ax, lab, frame, "cube", name, color=ink)
    return fig


# -- modes ----------------------------------------------------------------------------------

@_figure
def modes_figure(view, opts: Opts, mmax: int = 4):
    # the mode analysis takes x2 as the azimuth: cylindrical (r, phi) only
    if view.mesh.geometry != "cylindrical" or view.mesh.bounds[1][2] < 8:
        raise ValueError("azimuthal modes need a cylindrical (r, phi) run with a resolved azimuth")
    lab = _labels(view, opts)
    md = view.rd.modes(mmax=mmax)
    colours = P.lines(mmax, opts.palette)
    fig, ax = plt.subplots(figsize=_size(opts, 7.8, 3.8))
    unit = lab._unit("time")
    for m in range(mmax):
        a = md["A"][:, m]
        g = view.rd.growth(m + 1)
        label = f"$m = {m + 1}$"
        if g["efolds"] >= 2:
            label += rf",  $\sigma$ = {g['rate']:.3g}" + (f" ${unit}^{{-1}}$" if unit else "")
        ax.plot(md["orbits"], np.where(a > 0, a, np.nan), color=colours[m], label=label)
        if g["efolds"] >= 2:
            t0, t1 = g["window"]
            tt = np.linspace(t0, t1, 20)
            sel = (md["orbits"] >= t0) & (md["orbits"] <= t1)
            c = np.mean(np.log(a[sel]) - g["rate"] * md["orbits"][sel])
            ax.plot(tt, np.exp(c + g["rate"] * tt), color=colours[m], ls=":", lw=1.2)
    if style.log_ok(md["A"][md["A"] > 0]):
        ax.set_yscale("log")
    ax.set_xlabel(lab.time_axis())
    ax.set_ylabel(r"$|A_m|/A_0$")
    _legend(ax, opts, ncol=2)
    ax.set_title(_ptitle(lab, 0, 1, r"azimuthal modes, L2 over radius; dotted: the fitted growth $e^{\sigma t}$"),
                 loc="left")
    _overrides(fig, ax, opts)
    LK.finish(fig, ax, lab, None, "modes")
    return fig


# -- forces (the uov output) ------------------------------------------------------------------

@_figure
def forces_figure(view, opts: Opts):
    o = view.out_with("f_grav")
    if o is None:
        raise ValueError("no uov snapshots with f_grav; run with uov_frames > 0")
    lab = _labels(view, opts)
    ks = view.pick(opts.frames, out=o)
    f = view.frame(ks[-1], out=o)
    names = opts.fields or list(f.fields)
    fig, ax = plt.subplots(figsize=_size(opts, 7.8, 4.2))
    colours = P.lines(len(names), opts.palette)
    for i, n in enumerate(names):
        x, y = _reduce(f, n, "x1", None)
        ax.plot(x, y, color=colours[i], label=f"${lab.symbol(n)}$", lw=2.0 if n.endswith("sum") else 1.4)
    fixed = opts.fixed_y.get("forces")
    if fixed:
        ax.set_yscale("symlog", linthresh=fixed[2])
        ax.set_ylim(fixed[0], fixed[1])
    else:
        ys = np.concatenate([ln.get_ydata() for ln in ax.get_lines()])
        ax.set_yscale("symlog", linthresh=max(float(np.nanpercentile(np.abs(ys), 20)), 1e-300))
    if opts.ylim:
        ax.set_ylim(*opts.ylim)
    ax.axhline(0, color=style.AXIS, lw=0.8)
    ax.set_xlabel(lab.coordinate(0))
    ax.set_ylabel(rf"$\langle f\rangle_{{{lab.azimuth()}}}$, per unit mass")
    if opts.r:
        ax.set_xlim(*opts.r)
    _legend(ax, opts, ncol=2)
    ax.set_title(_ptitle(lab, 0, 1, "radial force balance"), loc="left")
    _overrides(fig, ax, opts)
    LK.finish(fig, ax, lab, f, "forces")
    return fig


# -- summary --------------------------------------------------------------------------------

@_figure
def summary_figure(view, opts: Opts):
    frame = view.frame(-1)
    lab = _labels(view, opts)
    fig = plt.figure(figsize=_size(opts, 10, 8.6))
    n = 4 if frame.mesh.dims >= 2 else 2
    ax = fig.add_subplot(221)
    h = view.rd.hst
    if h is not None:
        for i, c in enumerate([c for c in ("disk_mass", "mass") if c in h and h[c][0]]):
            ax.plot(h["time"] / view.unit, h[c] / h[c][0] - 1.0, color=style.SERIES[i], label=lab.column_symbol(c))
        _legend(ax, opts)
    ax.set_xlabel(lab.time_axis())
    ax.set_ylabel(r"$M/M(0) - 1$")
    ax.set_title(_ptitle(lab, 0, n, "mass"), loc="left")
    ax = fig.add_subplot(222)
    for i, k in enumerate(view.pick("0,-1")):
        fk = view.frame(k)
        x, y = _reduce(fk, "rho", "x1", None)
        ax.plot(x, y, color=style.SERIES[i], label=lab.time(fk.time))
    ax.set_yscale("log")
    ax.set_xlabel(lab.coordinate(0))
    ax.set_ylabel(_profile_label(lab, "rho", frame, "x1", None))
    _legend(ax, opts)
    ax.set_title(_ptitle(lab, 1, n, "radial profile"), loc="left")
    axes_all = fig.axes
    if frame.mesh.dims >= 2:
        for j, norm in enumerate(("none", "azimuthal")):
            ax = fig.add_subplot(223 + j)
            v, axes = D.plane(frame, "rho", opts.cut)
            o = Opts(**{**opts.__dict__, "norm": norm})
            if norm == "azimuthal" and _azimuthal_axis(frame, axes) is None:
                o.norm = "none"
            vv = _normalise(v, frame, axes, "rho", o)
            vv = _mask_ranges(vv, frame, axes, o)
            signed = o.norm != "none"
            cm = P.deviation_cmap(o.cmap) if signed else P.cmap("rho", o.cmap, False)
            nm = _norm_for(vv, "rho", o, signed, _limits(vv, "rho" if not signed else "dev", o, signed))
            X, Y, drawn = D.corners(frame, axes)
            m = ax.pcolormesh(X, Y, vv, cmap=cm, norm=nm, shading="flat", rasterized=True)
            _decorate_plane(ax, frame, axes, drawn, o, lab)
            fig.colorbar(m, ax=ax, shrink=0.8, label=lab.field("rho", o.norm))
            ax.set_title(_ptitle(lab, 2 + j, n, "density" if not signed else
                                 "deviation from the azimuthal mean" + _roundoff(vv, v, "rho", o.norm)), loc="left")
        axes_all = fig.axes
    _overrides(fig, axes_all, opts)
    LK.finish(fig, axes_all, lab, frame, "summary")
    return fig


def compare_history(runs, out_path):
    views = [D.View(r) for r in runs]
    fig = history_figure(views, Opts())
    return save(fig, out_path)
