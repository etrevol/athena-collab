"""The standard figures of a run, drawn into <run>/figs/.

history   mass drift, accretion, timestep constraints, energy - one panel each
profiles  azimuthal means of rho, p, v_phi, v_r against the initial state
polar     density, and its deviation from the azimuthal mean; without the second a
          percent-level mode on a background spanning eight decades is invisible
modes     azimuthal Fourier amplitudes A_m(t)
summary   2x2: mass, rho profile, polar density, polar deviation
"""

from __future__ import annotations

import pathlib

import numpy as np

from . import style
from .analysis import RunData

style.apply()
import matplotlib.pyplot as plt                                     # noqa: E402
from matplotlib.colors import LogNorm, TwoSlopeNorm                 # noqa: E402

ALL = ("history", "profiles", "polar", "modes", "summary")


def draw(tree, run, which=None, frame: int = -1) -> list[pathlib.Path]:
    rd = RunData(run)
    out = run.dir / "figs"
    out.mkdir(exist_ok=True)
    which = list(which or _default(tree, run))
    made = []
    for name in which:
        fn = globals()[f"_{name}"]
        path = fn(rd, out, frame) if name in ("polar", "profiles", "summary") else fn(rd, out)
        if path:
            made.append(path)
    return made


def _default(tree, run):
    try:
        figs = list(run.problem(tree).figures)
    except Exception:                                         # noqa: BLE001
        figs = ["history"]
    return [*figs, "summary"] if "polar" in figs else figs


def _title(rd, extra=""):
    return f"{rd.run.id}{extra}"


# -- history -----------------------------------------------------------------------------------

def _history(rd: RunData, out):
    h, lg = rd.hst, rd.log
    if h is None and len(lg) == 0:
        return None
    panels = []
    if h is not None:
        t = h["time"] / rd.unit
        mass_cols = [c for c in ("disk_mass", "mass") if c in h and h[c][0]]
        if mass_cols:
            panels.append(("relative mass change", [(t, h[c] / h[c][0] - 1.0, c) for c in mass_cols], False))
        if "mdot_in" in h:
            panels.append(("mdot_in [M_sun/yr]", [(t, h["mdot_in"], "mdot_in")], False))
        if "tot-E" in h and h["tot-E"][0]:
            panels.append(("relative energy change", [(t, h["tot-E"] / h["tot-E"][0] - 1.0, "tot-E")], False))
    if len(lg):
        tl = lg[:, 1] / rd.unit
        series = [(tl, lg[:, 2], "dt")]
        for k, name in ((3, "dt_hyperbolic"), (4, "dt_parabolic")):
            if style.log_ok(lg[:, k]):
                series.append((tl, lg[:, k], name))
        panels.append(("timestep", series, all(style.log_ok(s[1]) for s in series)))
    fig, axes = plt.subplots(len(panels), 1, figsize=(7.5, 2.1 * len(panels)), sharex=True,
                             squeeze=False)
    for ax, (label, series, logy) in zip(axes[:, 0], panels):
        for i, (x, y, name) in enumerate(series):
            ax.plot(x, y, color=style.SERIES[i], label=name)
        ax.set_ylabel(label)
        if logy:
            ax.set_yscale("log")
        if len(series) > 1:
            ax.legend(loc="best")
    axes[-1, 0].set_xlabel(rd.unit_label)
    axes[0, 0].set_title(_title(rd, "  history"))
    fig.tight_layout()
    path = out / "history.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# -- profiles ---------------------------------------------------------------------------------

def _analytic(rd):
    try:
        from .problem import Problem
        spec = rd.spec
        pr = Problem(_tree_of(rd), spec["problem"], spec.get("variant"))
        if hasattr(pr.model, "profiles"):
            return pr.model, spec["params"], pr.derive(spec["params"])
    except Exception:                                         # noqa: BLE001
        pass
    return None


def _tree_of(rd):
    from .paths import Tree
    return Tree(rd.run.dir)


def _profiles(rd: RunData, out, frame=-1):
    idx = rd.frame_index()
    if not idx:
        return None
    picks = sorted(set([0, len(idx) // 2, len(idx) - 1 if frame == -1 else frame]))
    names = [("rho", "density", True), ("press", "pressure", True),
             ("vel2", "v_phi", False), ("vel1", "v_r", False)]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
    model = _analytic(rd)
    for i, k in enumerate(picks):
        f = rd.frame(k)
        r = f["x1v"]
        for ax, (key, label, logy) in zip(axes.flat, names):
            if key not in f:
                continue
            ax.plot(r, rd.azimuthal_mean(f, key), color=style.SERIES[i],
                    label=f"{f['time'] / rd.unit:.1f} {rd.unit_label}")
    if model:
        mod, p, d = model
        r = rd.frame(0)["x1v"]
        prof = mod.profiles(p, d, r)
        for ax, (key, _, _) in zip(axes.flat, names):
            if key in prof:
                ax.plot(r, prof[key], color=style.MUTED, lw=1.0, ls="--", label="initial, analytic")
    for ax, (key, label, logy) in zip(axes.flat, names):
        ax.set_ylabel(f"<{label}>_phi")
        if logy:
            ax.set_yscale("log")
    for ax in axes[1]:
        ax.set_xlabel("r")
    axes[0, 0].legend(loc="best")
    axes[0, 0].set_title(_title(rd, "  azimuthal means"), loc="left")
    fig.tight_layout()
    path = out / "profiles.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# -- polar ----------------------------------------------------------------------------------------

def _polar_axes(fig, pos):
    return fig.add_subplot(pos, projection="polar")


def _draw_field(rd, ax, f, deviation: bool):
    rho = f["rho"]
    nx1, nx2 = len(f["x1v"]), len(f["x2v"])
    r_f = np.linspace(rd.x1min, rd.x1max, nx1 + 1)
    p_f = np.linspace(rd.x2min, rd.x2max, nx2 + 1)
    if deviation:
        mean = np.nanmean(rho, axis=0, keepdims=True)
        val = rho / mean - 1.0
        lim = float(np.nanpercentile(np.abs(val), 99.5)) or 1e-16
        norm, cmap = TwoSlopeNorm(0.0, -lim, lim), style.DIVERGING
        label = "rho / <rho>_phi - 1"
    else:
        val = rho
        lo = max(float(np.nanmin(rho)), 1e-30)
        norm, cmap = LogNorm(lo, float(np.nanmax(rho))), style.SEQUENTIAL
        label = "rho"
    if rd.cylindrical:
        m = ax.pcolormesh(p_f, r_f, val.T, norm=norm, cmap=cmap, shading="flat",
                          rasterized=True)
        ax.set_ylim(0, rd.x1max)
        ax.grid(alpha=0.3)
        ax.set_yticklabels([])
        ax.set_xticklabels([])
    else:
        m = ax.pcolormesh(r_f, p_f, val, norm=norm, cmap=cmap, shading="flat", rasterized=True)
    return m, label


def _polar(rd: RunData, out, frame=-1):
    idx = rd.frame_index()
    if not idx:
        return None
    k = len(idx) - 1 if frame == -1 else frame
    f = rd.frame(k)
    fig = plt.figure(figsize=(10, 4.8))
    for j, dev in enumerate((False, True)):
        ax = _polar_axes(fig, 121 + j) if rd.cylindrical else fig.add_subplot(121 + j)
        m, label = _draw_field(rd, ax, f, dev)
        fig.colorbar(m, ax=ax, shrink=0.8, pad=0.08, label=label)
        ax.set_title("density" if not dev else "deviation from the azimuthal mean")
    fig.suptitle(_title(rd, f"  t = {f['time'] / rd.unit:.2f} {rd.unit_label}"), fontsize=10)
    fig.tight_layout()
    path = out / ("polar.png" if frame == -1 else f"polar_{k:05d}.png")
    fig.savefig(path)
    plt.close(fig)
    return path


# -- modes --------------------------------------------------------------------------------------

def _modes(rd: RunData, out):
    if not rd.frame_index():
        return None
    md = rd.modes()
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for m in range(md["A"].shape[1]):
        a = md["A"][:, m]
        ax.plot(md["orbits"], np.where(a > 0, a, np.nan), color=style.SERIES[m], label=f"m = {m + 1}")
    if style.log_ok(md["A"][md["A"] > 0]):
        ax.set_yscale("log")
    ax.set_xlabel(rd.unit_label)
    ax.set_ylabel("|A_m| / A_0")
    ax.legend(loc="best", ncol=4)
    ax.set_title(_title(rd, "  azimuthal mode amplitudes"), loc="left")
    fig.tight_layout()
    path = out / "modes.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# -- summary ------------------------------------------------------------------------------------

def _summary(rd: RunData, out, frame=-1):
    idx = rd.frame_index()
    h = rd.hst
    if not idx or h is None:
        return None
    fig = plt.figure(figsize=(10, 8.4))
    ax = fig.add_subplot(221)
    t = h["time"] / rd.unit
    for i, c in enumerate([c for c in ("disk_mass", "mass") if c in h and h[c][0]]):
        ax.plot(t, h[c] / h[c][0] - 1.0, color=style.SERIES[i], label=c)
    ax.set_xlabel(rd.unit_label)
    ax.set_ylabel("relative mass change")
    ax.legend(loc="best")
    ax.set_title("history", loc="left")
    ax = fig.add_subplot(222)
    picks = sorted(set([0, len(idx) - 1 if frame == -1 else frame]))
    for i, k in enumerate(picks):
        f = rd.frame(k)
        ax.plot(f["x1v"], rd.azimuthal_mean(f, "rho"), color=style.SERIES[i],
                label=f"{f['time'] / rd.unit:.1f} {rd.unit_label}")
    ax.set_yscale("log")
    ax.set_xlabel("r")
    ax.set_ylabel("<rho>_phi")
    ax.legend(loc="best")
    ax.set_title("radial profile", loc="left")
    f = rd.frame(len(idx) - 1 if frame == -1 else frame)
    for j, dev in enumerate((False, True)):
        axp = _polar_axes(fig, 223 + j) if rd.cylindrical else fig.add_subplot(223 + j)
        m, label = _draw_field(rd, axp, f, dev)
        fig.colorbar(m, ax=axp, shrink=0.75, pad=0.1, label=label)
        axp.set_title("density" if not dev else "deviation from azimuthal mean")
    fig.suptitle(_title(rd, f"  t = {f['time'] / rd.unit:.2f} {rd.unit_label}"), fontsize=10)
    fig.tight_layout()
    path = out / "summary.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# -- animation -----------------------------------------------------------------------------------

def movie(tree, run, every: int = 1, fps: int = 12, deviation: bool = True) -> pathlib.Path | None:
    """Polar density and deviation over time, as mp4 (ffmpeg)."""
    from matplotlib.animation import FFMpegWriter
    rd = RunData(run)
    idx = rd.frame_index()
    if not idx:
        return None
    ks = list(range(0, len(idx), max(every, 1)))
    out = run.dir / "figs" / ("polar_deviation.mp4" if deviation else "polar.mp4")
    out.parent.mkdir(exist_ok=True)
    fig = plt.figure(figsize=(10, 4.8))
    writer = FFMpegWriter(fps=fps, bitrate=2400)
    with writer.saving(fig, str(out), dpi=110):
        for k in ks:
            fig.clf()
            f = rd.frame(k)
            for j, dev in enumerate((False, True)):
                ax = _polar_axes(fig, 121 + j) if rd.cylindrical else fig.add_subplot(121 + j)
                m, label = _draw_field(rd, ax, f, dev)
                fig.colorbar(m, ax=ax, shrink=0.8, pad=0.08, label=label)
            fig.suptitle(_title(rd, f"  t = {f['time'] / rd.unit:.2f} {rd.unit_label}"), fontsize=10)
            writer.grab_frame()
    plt.close(fig)
    return out


def compare(runs, out_path: pathlib.Path, column: str | None = None) -> pathlib.Path | None:
    """History of several runs on one set of panels, for ath compare."""
    datas = [RunData(r) for r in runs]
    cols = []
    for c in ("disk_mass", "mass", "mdot_in", "tot-E"):
        if all(d.hst is not None and c in d.hst for d in datas):
            cols.append(c)
    if column:
        cols = [column]
    if not cols:
        return None
    fig, axes = plt.subplots(len(cols), 1, figsize=(7.5, 2.2 * len(cols)), sharex=True, squeeze=False)
    for ax, c in zip(axes[:, 0], cols):
        for i, d in enumerate(datas):
            y = d.hst[c]
            if c in ("disk_mass", "mass", "tot-E") and y[0]:
                y = y / y[0] - 1.0
            ax.plot(d.hst["time"] / d.unit, y, color=style.SERIES[i % len(style.SERIES)],
                    label=d.run.id)
        ax.set_ylabel(c if c == "mdot_in" else f"{c} / {c}_0 - 1")
    axes[0, 0].legend(loc="best")
    axes[-1, 0].set_xlabel(datas[0].unit_label)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path

