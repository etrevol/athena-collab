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

import math
from dataclasses import dataclass, field

import numpy as np

from .. import style
from . import data as D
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
    cmap: str = "classic"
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
    info: str = "short"
    title: str | None = None
    palette: str | None = None
    fixed: dict = field(default_factory=dict)   # field -> (vmin, vmax), for movies
    mode: str = "auto"             # cube: auto | threshold | mip | surface
    level: float | None = None     # cube: threshold / surface level on the colour scale, 0..1
    opacity: float = 1.0           # cube
    view: str | None = None        # cube: "azimuth,elevation" in degrees
    res: int = 420                 # cube: image size in pixels
    spin: float = 0.0              # cube movie: degrees the camera turns per frame
    bg: str = "dark"               # cube: dark | light


# drawn in log when they span decades; |B| and pmag are zero outside the field, so linear
POSITIVE = {"rho", "press", "T", "entropy", "cs", "mach", "speed", "W", "beta"}


# -- helpers -----------------------------------------------------------------------------

def _title(view, frame, opts, what=""):
    t = frame.time / view.unit
    unit = "" if view.unit_label == "t" else f" {view.unit_label}"
    base = f"{view.run.id}  t = {t:.3g}{unit}"
    if opts.title:
        try:
            return opts.title.format(time=frame.time, orbits=t, t=t, cycle=frame.cycle,
                                     run=view.run.id, what=what)
        except (KeyError, IndexError, ValueError):
            return opts.title
    return base + (f"  {what}" if what else "")


def _info_box(fig, view, opts):
    text = view.info(opts.info)
    if text:
        fig.text(0.995, 0.005, text, ha="right", va="bottom", fontsize=7, color=style.INK2,
                 family="monospace", bbox=dict(boxstyle="round,pad=0.4", fc=style.SURFACE,
                                               ec=style.GRID, lw=0.6))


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
        if name in POSITIVE:
            return v / mean - 1.0, f"{name} / <{name}>_phi - 1"
        return v - mean, f"{name} - <{name}>_phi"
    if opts.norm == "initial" and v0 is not None:
        if name in POSITIVE:
            return v / v0 - 1.0, f"{name} / {name}(0) - 1"
        return v - v0, f"{name} - {name}(0)"
    return v, name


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
        hi = opts.vmax or float(pos.max()) if pos.size else 1.0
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


def _decorate_plane(ax, frame, axes, labels, opts):
    ax.grid(False)
    geometric = labels[0] in ("x", "R")
    if geometric:
        ax.set_aspect("equal")
        ax.grid(False)
        disk = frame.mesh.geometry in ("cylindrical", "spherical") and labels == ("x", "y")
        if disk:                                               # rings every so often
            rmax = frame.mesh.bounds[axes[0]][1]
            for rr in _nice_rings(frame.mesh.bounds[axes[0]][0], rmax):
                ax.add_patch(plt.Circle((0, 0), rr, fill=False, lw=0.5, alpha=0.3, color=style.MUTED))
        if opts.r:
            R = opts.r[1]
            if labels == ("x", "y"):
                ax.set_xlim(-R, R)
                ax.set_ylim(-R, R)
            else:
                ax.set_xlim(0, R)
                ax.set_ylim(-R, R)
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])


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


def map_figure(view, k: int, opts: Opts):
    frame = view.frame(k)
    if frame.mesh.dims < 2:
        raise ValueError("a map needs a 2D or 3D run; use `ath vis <run> profile`")
    fields = opts.fields or [f for f in ("rho", "press", "vel1", "vel2") if f in frame.fields]
    ncol = 1 if len(fields) == 1 else (2 if len(fields) <= 4 else 3)
    nrow = math.ceil(len(fields) / ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 4.6 * nrow), squeeze=False)
    v0frame = view.frame(0) if opts.norm == "initial" else None
    for ax, name in zip(axs.flat, fields):
        v, axes = D.plane(frame, name, opts.cut)
        v0 = D.plane(v0frame, name, opts.cut)[0] if v0frame is not None else None
        raw = v
        v, label = _normalise(v, frame, axes, name, opts, v0)
        v = _mask_ranges(v, frame, axes, opts)
        # diverging around zero only when the values change sign
        signed = opts.norm != "none" or bool(np.nanmin(v) < 0 < np.nanmax(v))
        cm = P.deviation_cmap(opts.cmap) if opts.norm != "none" else P.cmap(name, opts.cmap, signed)
        norm = _norm_for(v, name, opts, signed, _limits(v, name if opts.norm == "none" else "dev_" + name,
                                                         opts, signed))
        if opts.unwrap:
            A, B = np.meshgrid(frame.mesh.faces(axes[0]), frame.mesh.faces(axes[1]))
            labels = (D.path_label(frame)[axes[0]], D.path_label(frame)[axes[1]])
            m = ax.pcolormesh(A, B, v, cmap=cm, norm=norm, shading="flat", rasterized=True)
        else:
            X, Y, labels = D.corners(frame, axes)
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
        _decorate_plane(ax, frame, axes, labels, opts)
        fig.colorbar(m, ax=ax, shrink=0.85, label=D.LABELS.get(label, label) if label == name else label)
        ax.set_title(D.LABELS.get(name, name) + _roundoff(v, raw, name, opts.norm), loc="left")
    for ax in list(axs.flat)[len(fields):]:
        ax.set_visible(False)
    fig.suptitle(_title(view, frame, opts), fontsize=10)
    _info_box(fig, view, opts)
    fig.tight_layout(rect=(0, 0.03 if opts.info != "none" else 0, 1, 0.97))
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


def profile_figure(view, opts: Opts):
    ks = view.pick(opts.frames or "0,mid,-1")
    first = view.frame(ks[-1])
    fields = opts.fields or ([f for f in ("rho", "press", "vel2", "vel1") if f in first.fields]
                             if first.mesh.dims > 1 else list(first.fields))
    ncol = 1 if len(fields) == 1 else 2
    nrow = math.ceil(len(fields) / ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.8 * ncol, 3.2 * nrow), squeeze=False, sharex=True)
    colours = P.lines(len(ks), opts.palette)
    model = _analytic(view) if opts.along == "x1" and not opts.at else None
    for ci, k in enumerate(ks):
        f = view.frame(k)
        for ax, name in zip(axs.flat, fields):
            x, y = _reduce(f, name, opts.along, opts.at)
            ax.plot(x, y, color=colours[ci], label=f"{f.time / view.unit:.3g} {view.unit_label}")
    if model:
        mod, p, d = model
        x = first.x[0]
        prof = mod.profiles(p, d, x)
        for ax, name in zip(axs.flat, fields):
            if name in prof:
                ax.plot(x, prof[name], color=style.MUTED, lw=1.0, ls="--", label="initial, analytic")
    for ax, name in zip(axs.flat, fields):
        ys = np.concatenate([ln.get_ydata() for ln in ax.get_lines()])
        if opts.scale == "log" or (opts.scale == "auto" and name in POSITIVE and style.log_ok(ys)
                                    and ys.max() / max(ys[ys > 0].min(), 1e-300) > 100):
            ax.set_yscale("log")
        elif opts.scale == "symlog":
            ax.set_yscale("symlog", linthresh=max(np.abs(ys).max() * 1e-3, 1e-300))
        reduce_label = f" at {opts.at}" if opts.at else " (mean)"
        ax.set_ylabel(D.LABELS.get(name, name) + ("" if first.mesh.dims < 2 else reduce_label))
        if opts.r and opts.along == "x1":
            ax.set_xlim(*opts.r)
    for ax in axs[-1]:
        ax.set_xlabel(D.path_label(first)[int(opts.along[1]) - 1])
    axs.flat[0].legend(loc="best")
    for ax in list(axs.flat)[len(fields):]:
        ax.set_visible(False)
    fig.suptitle(_title(view, first, opts, "profiles"), fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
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

def spacetime_figure(view, opts: Opts):
    n = len(view.index())
    if n < 2:
        raise ValueError("space-time needs at least two snapshots")
    ks = list(range(0, n, max(1, n // 300)))
    name = (opts.fields or ["rho"])[0]
    rows, times = [], []
    for k in ks:
        f = view.frame(k)
        x, y = _reduce(f, name, "x1", None)
        rows.append(y)
        times.append(f.time / view.unit)
    Z = np.array(rows)
    label = D.LABELS.get(name, name)
    if opts.norm == "initial":
        Z = Z / Z[0] - 1.0 if name in POSITIVE else Z - Z[0]
        label += " relative to t = 0"
    signed = opts.norm != "none" or (np.nanmin(Z) < 0 < np.nanmax(Z))
    cm = P.deviation_cmap(opts.cmap) if signed else P.cmap(name, opts.cmap, False)
    norm = _norm_for(Z, name, opts, signed, _limits(Z, name, opts, signed))
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    xf = view.mesh.faces(0)
    tf = np.concatenate([[times[0]], 0.5 * (np.array(times[1:]) + np.array(times[:-1])), [times[-1]]])
    m = ax.pcolormesh(xf, tf, Z, cmap=cm, norm=norm, shading="flat", rasterized=True)
    ax.grid(False)
    fig.colorbar(m, ax=ax, label=label)
    ax.set_xlabel(D.path_label(view.frame(0))[0])
    ax.set_ylabel(view.unit_label)
    if opts.r:
        ax.set_xlim(*opts.r)
    ax.set_title(f"{view.run.id}  {label}, mean over the other coordinates", loc="left")
    fig.tight_layout()
    return fig


# -- history ---------------------------------------------------------------------------------

def history_figure(views, opts: Opts):
    h0 = views[0].rd.hst
    if h0 is None and not len(views[0].rd.log):
        raise ValueError("no history file and no cycle summaries")
    cols = opts.fields
    if not cols:
        cols = [c for c in ("disk_mass", "mass", "mdot_in", "mdot_out", "tot-E") if h0 is not None and c in h0]
        cols += ["dt"]
    colours = P.lines(len(views), opts.palette)
    fig, axs = plt.subplots(len(cols), 1, figsize=(7.8, 2.1 * len(cols)), sharex=True, squeeze=False)
    for ax, c in zip(axs[:, 0], cols):
        for i, v in enumerate(views):
            if c == "dt":
                lg = v.rd.log
                if not len(lg):
                    continue
                t = lg[:, 1] / v.unit
                ax.plot(t, lg[:, 2], color=colours[i], label="dt" if len(views) == 1 else v.run.id)
                if len(views) == 1:
                    for kk, nm, col in ((3, "dt_hyperbolic", style.SERIES[1]), (4, "dt_parabolic", style.SERIES[2])):
                        if style.log_ok(lg[:, kk]):
                            ax.plot(t, lg[:, kk], color=col, lw=1.0, label=nm)
                if style.log_ok(lg[:, 2]):
                    ax.set_yscale("log")
                continue
            h = v.rd.hst
            if h is None or c not in h:
                continue
            y = h[c]
            rel = c in ("disk_mass", "mass", "tot-E", "1-mom", "2-mom", "3-mom") and y[0]
            ax.plot(h["time"] / v.unit, y / y[0] - 1.0 if rel else y, color=colours[i],
                    label=v.run.id if len(views) > 1 else c)
        rel = c in ("disk_mass", "mass", "tot-E", "1-mom", "2-mom", "3-mom")
        ax.set_ylabel(f"{c} / {c}_0 - 1" if rel else c)
        if ax.get_lines() and (len(views) > 1 or c == "dt"):
            ax.legend(loc="best")
    axs[-1, 0].set_xlabel(views[0].unit_label)
    axs[0, 0].set_title(f"{views[0].run.id}  history" if len(views) == 1 else "history", loc="left")
    fig.tight_layout()
    return fig


def diagnostics_figure(view, opts: Opts):
    """The generator's own health columns, one question per panel: where the mass went,
    the accretion rate, the floors and the margin above them, the timestep limits."""
    h = view.rd.hst
    need = ("m_in", "mdot_in", "n_dfloor", "rho_min", "dt_hyd")
    if h is None or not any(c in h for c in need):
        raise ValueError("this generator writes no diagnostic columns (m_in, mdot_in, n_dfloor, ...)")
    t = h["time"] / view.unit
    scale = view.spec.get("derived", {}).get("mass_scale")
    fig, axs = plt.subplots(3, 2, figsize=(11, 8.4), sharex=True)
    S = style.SERIES

    ax = axs[0, 0]
    if "m_in" in h:
        ax.plot(t, h["m_in"], color=S[0], label="m_in: through x1min")
        ax.plot(t, h["m_out"], color=S[1], label="m_out: through x1max")
        if scale and "mass" in h:
            lost = -(h["mass"] - h["mass"][0]) * scale
            ax.plot(t, lost, color=S[2], lw=1.0, ls="--", label="domain mass lost = m_in + m_out")
            res = np.max(np.abs(lost - h["m_in"] - h["m_out"])) / (h["mass"][0] * scale)
            ax.set_title(f"where the mass went (budget closes to {res:.0e} of M0)", loc="left")
        else:
            ax.set_title("mass through the boundaries", loc="left")
        ax.set_ylabel("M_sun")
        ax.legend(loc="best", fontsize=8)

    ax = axs[0, 1]
    if "mdot_in" in h:
        ax.plot(t, h["mdot_in"], color=S[0], label="mdot_in (into the hole)")
        if "mdot_out" in h:
            ax.plot(t, h["mdot_out"], color=S[1], label="mdot_out (outwards)")
        lim = np.max(np.abs(np.r_[h["mdot_in"], h.get("mdot_out", h["mdot_in"])]))
        if lim > 0:
            ax.set_yscale("symlog", linthresh=max(lim * 1e-4, 1e-300))
        ax.axhline(0, color="#999999", lw=0.6)
        ax.set_ylabel("M_sun / yr")
        ax.set_title("accretion and outflow rate; < 0: inflow through the boundary", loc="left")
        ax.legend(loc="best", fontsize=8)

    ax = axs[1, 0]
    if "n_dfloor" in h:
        ax.step(t, h["n_dfloor"], where="post", color=S[0], label="n_dfloor")
        ax.step(t, h["n_pfloor"], where="post", color=S[1], label="n_pfloor")
        ax.set_ylabel("cells on a floor")
        first = np.nonzero((h["n_dfloor"] + h["n_pfloor"]) > 0)[0]
        ax.set_title("floors: none, as in a healthy run" if not first.size else
                     f"floors: first at {t[first[0]]:.2f} {view.unit_label}", loc="left")
        ax.legend(loc="best", fontsize=8)

    ax = axs[1, 1]
    if "rho_min" in h and view.rd.dfloor and view.rd.pfloor:
        ax.plot(t, h["rho_min"] / view.rd.dfloor, color=S[0], label="min rho / dfloor")
        ax.plot(t, h["p_min"] / view.rd.pfloor, color=S[1], label="min p / pfloor")
        ax.axhline(1, color=S[7], lw=1.0)
        ax.axhline(10, color=S[7], lw=0.8, ls=":")
        ax.set_yscale("log")
        ax.set_ylabel("margin above the floor")
        ax.set_title("margin: the floor is 1, under 10 is one fluctuation away", loc="left")
        ax.legend(loc="best", fontsize=8)

    ax = axs[2, 0]
    if "dt_hyd" in h:
        ax.plot(t, h["dt_hyd"], color=S[0], label="dt_hyd (Courant)")
        vis = h["dt_visc"] < 1e300 if "dt_visc" in h else np.zeros_like(t, bool)
        if np.any(vis):
            ax.plot(t[vis], h["dt_visc"][vis], color=S[1], label="dt_visc (viscous)")
        ax.set_yscale("log")
        ax.set_ylabel("code time")
        ax.set_title("timestep limits; the smaller one is taken"
                     + ("" if np.any(vis) else " (inviscid)"), loc="left")
        ax.legend(loc="best", fontsize=8)

    ax = axs[2, 1]
    for i, c in enumerate(("disk_mass", "mass")):
        if c in h and h[c][0]:
            ax.plot(t, h[c] / h[c][0] - 1.0, color=S[i], label=c)
    ax.axhline(0, color="#999999", lw=0.6)
    ax.set_ylabel("m / m0 - 1")
    ax.set_title("torus body and whole domain", loc="left")
    if ax.get_lines():
        ax.legend(loc="best", fontsize=8)

    for ax in axs[2]:
        ax.set_xlabel(view.unit_label)
    for ax in axs.flat:
        if not ax.get_lines():
            ax.set_visible(False)
    fig.suptitle(f"{view.run.id}  diagnostics", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


# -- cube -----------------------------------------------------------------------------------

_VOLUMES: dict = {}


def _view_angles(opts, turn=0.0):
    az, el = (35.0, 25.0) if not opts.view else (float(v) for v in opts.view.split(","))
    return (az + turn, el)


def cube_figure(view, k: int, opts: Opts, turn: float = 0.0):
    """A 3D frame as a volume in a box: athena-desktop's cube, still."""
    from . import volume as V
    frame = view.frame(k)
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
    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    fig.patch.set_facecolor(bg if opts.bg == "dark" else style.SURFACE)
    ink = "#c9ccd1" if opts.bg == "dark" else style.INK2
    ax.imshow(img, extent=(-R, R, -R, R), interpolation="bilinear")
    edges = V.box_edges(vol, ang)
    for p0, p1, depth, _, _, _ in edges:
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=ink, lw=0.8,
                alpha=0.8 if depth >= -1e-9 else 0.35, ls="-" if depth >= -1e-9 else (0, (3, 3)))
    for a in range(3):
        cand = [e for e in edges if e[3] == a]
        e = min(cand, key=lambda e: (e[0][1] + e[1][1]) if a < 2 else (e[0][0] + e[1][0]))
        mx, my = (e[0][0] + e[1][0]) / 2, (e[0][1] + e[1][1]) / 2
        push = 0.05 * R
        mx, my = (mx, my - push) if a < 2 else (mx - push, my)
        lo_w, hi_w = vol.lo_w[a], vol.hi_w[a]
        ax.text(mx, my, f"{vol.labels[a]}  {lo_w:.3g} .. {hi_w:.3g}", color=ink, fontsize=8,
                ha="center" if a < 2 else "right", va="top" if a < 2 else "center", family="monospace",
                rotation=0 if a < 2 else 90, rotation_mode="anchor")
    ax.set_xlim(-R * 1.08, R * 1.08)
    ax.set_ylim(-R * 1.08, R * 1.08)
    ax.set_aspect("equal")
    ax.set_axis_off()
    from matplotlib.cm import ScalarMappable
    cb = fig.colorbar(ScalarMappable(norm=nrm, cmap=cm), ax=ax, shrink=0.75, pad=0.02)
    cb.set_label(D.LABELS.get(name, name) + (" (log)" if log else ""), color=ink)
    cb.ax.tick_params(colors=ink)
    cb.outline.set_edgecolor(ink)
    what = f"{name}, {opts.mode}" + (", revolved" if vol.revolve else "") + (", unwrapped" if opts.unwrap else "")
    ax.set_title(_title(view, frame, opts, what), loc="left", color=ink, fontsize=10)
    if opts.info != "none":
        text = view.info(opts.info)
        if text:
            fig.text(0.99, 0.01, text, ha="right", va="bottom", fontsize=7, color=ink, family="monospace")
    fig.tight_layout()
    return fig


# -- modes ----------------------------------------------------------------------------------

def modes_figure(view, opts: Opts, mmax: int = 4):
    # the mode analysis takes x2 as the azimuth: cylindrical (r, phi) only
    if view.mesh.geometry != "cylindrical" or view.mesh.bounds[1][2] < 8:
        raise ValueError("azimuthal modes need a cylindrical (r, phi) run with a resolved azimuth")
    md = view.rd.modes(mmax=mmax)
    colours = P.lines(mmax, opts.palette)
    fig, ax = plt.subplots(figsize=(7.8, 3.8))
    for m in range(mmax):
        a = md["A"][:, m]
        ax.plot(md["orbits"], np.where(a > 0, a, np.nan), color=colours[m], label=f"m = {m + 1}")
        g = view.rd.growth(m + 1)
        if g["efolds"] >= 2:
            t0, t1 = g["window"]
            tt = np.linspace(t0, t1, 20)
            sel = (md["orbits"] >= t0) & (md["orbits"] <= t1)
            c = np.mean(np.log(a[sel]) - g["rate"] * md["orbits"][sel])
            ax.plot(tt, np.exp(c + g["rate"] * tt), color=colours[m], ls=":", lw=1.2)
            ax.annotate(f"{g['rate']:.3g}/{view.unit_label[:-1] or 't'}", (t1, np.exp(c + g["rate"] * t1)),
                        fontsize=7, color=style.INK2, xytext=(3, 0), textcoords="offset points")
    if style.log_ok(md["A"][md["A"] > 0]):
        ax.set_yscale("log")
    ax.set_xlabel(view.unit_label)
    ax.set_ylabel("|A_m| / A_0  (L2 over radius)")
    ax.legend(loc="best", ncol=4)
    ax.set_title(f"{view.run.id}  azimuthal modes; dotted: fitted growth", loc="left")
    fig.tight_layout()
    return fig


# -- forces (the uov output) ------------------------------------------------------------------

def forces_figure(view, opts: Opts):
    o = view.out_with("f_grav")
    if o is None:
        raise ValueError("no uov snapshots with f_grav; run with uov_frames > 0")
    ks = view.pick(opts.frames, out=o)
    f = view.frame(ks[-1], out=o)
    names = opts.fields or list(f.fields)
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    colours = P.lines(len(names), opts.palette)
    for i, n in enumerate(names):
        x, y = _reduce(f, n, "x1", None)
        ax.plot(x, y, color=colours[i], label=n, lw=2.0 if n.endswith("sum") else 1.4)
    ys = np.concatenate([ln.get_ydata() for ln in ax.get_lines()])
    lt = max(float(np.nanpercentile(np.abs(ys), 20)), 1e-300)
    ax.set_yscale("symlog", linthresh=lt)
    ax.axhline(0, color=style.AXIS, lw=0.8)
    ax.set_xlabel(D.path_label(f)[0])
    ax.set_ylabel("per unit mass (mean over phi)")
    if opts.r:
        ax.set_xlim(*opts.r)
    ax.legend(loc="best", ncol=2)
    ax.set_title(_title(view, f, opts, "radial forces"), loc="left")
    fig.tight_layout()
    return fig


# -- summary --------------------------------------------------------------------------------

def summary_figure(view, opts: Opts):
    frame = view.frame(-1)
    fig = plt.figure(figsize=(10, 8.6))
    ax = fig.add_subplot(221)
    h = view.rd.hst
    if h is not None:
        for i, c in enumerate([c for c in ("disk_mass", "mass") if c in h and h[c][0]]):
            ax.plot(h["time"] / view.unit, h[c] / h[c][0] - 1.0, color=style.SERIES[i], label=c)
        ax.legend(loc="best")
    ax.set_xlabel(view.unit_label)
    ax.set_ylabel("relative mass change")
    ax.set_title("history", loc="left")
    ax = fig.add_subplot(222)
    for i, k in enumerate(view.pick("0,-1")):
        fk = view.frame(k)
        x, y = _reduce(fk, "rho", "x1", None)
        ax.plot(x, y, color=style.SERIES[i], label=f"{fk.time / view.unit:.3g} {view.unit_label}")
    ax.set_yscale("log")
    ax.set_xlabel(D.path_label(frame)[0])
    ax.set_ylabel("rho (mean)")
    ax.legend(loc="best")
    ax.set_title("radial profile", loc="left")
    if frame.mesh.dims >= 2:
        for j, norm in enumerate(("none", "azimuthal")):
            ax = fig.add_subplot(223 + j)
            v, axes = D.plane(frame, "rho", opts.cut)
            o = Opts(**{**opts.__dict__, "norm": norm})
            if norm == "azimuthal" and _azimuthal_axis(frame, axes) is None:
                o.norm = "none"
            vv, label = _normalise(v, frame, axes, "rho", o)
            vv = _mask_ranges(vv, frame, axes, o)
            signed = o.norm != "none"
            cm = P.deviation_cmap(o.cmap) if signed else P.cmap("rho", o.cmap, False)
            nm = _norm_for(vv, "rho", o, signed, _limits(vv, "rho" if not signed else "dev", o, signed))
            X, Y, labels = D.corners(frame, axes)
            m = ax.pcolormesh(X, Y, vv, cmap=cm, norm=nm, shading="flat", rasterized=True)
            _decorate_plane(ax, frame, axes, labels, o)
            fig.colorbar(m, ax=ax, shrink=0.8, label=label)
            ax.set_title("density" if not signed else "deviation from the azimuthal mean" + _roundoff(vv, v, "rho", o.norm),
                         loc="left")
    fig.suptitle(_title(view, frame, opts), fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


def compare_history(runs, out_path):
    views = [D.View(r) for r in runs]
    fig = history_figure(views, Opts())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
