"""Helpers that keep a problem's theory notebook to a few lines per section.

    from ath import nb
    pr, p, d = nb.load("acc_disk_visc", alpha=0.01)
    nb.checks(pr, p, d); nb.profiles(pr, p, d); nb.predictions(pr, p, d)

Everything here reads the problem's own model.py and theory.py, so a notebook cannot
disagree with what `ath run` will do.
"""

from __future__ import annotations

import html
import math
import pathlib

import numpy as np

from . import style
from .paths import Tree
from .problem import Problem

style.apply()
import matplotlib.pyplot as plt                                     # noqa: E402

MARK = {"ok": "#0ca30c", "warn": "#b88200", "FAIL": "#d03b3b", "info": "#52514e"}


def load(problem: str, variant: str | None = None, **overrides):
    """(problem, params, derived) for a parameter set."""
    tree = Tree(_root())
    pr = Problem(tree, problem, variant)
    p, _ = pr.resolve(overrides)
    return pr, p, pr.derive(p)


def _root():
    here = pathlib.Path.cwd().resolve()
    for d in [here, *here.parents]:
        if (d / "tools" / "ath").is_dir() and (d / "configure.py").is_file():
            return d
    raise FileNotFoundError("run the notebook from inside the Athena++ tree")


def _show(obj):
    try:
        from IPython.display import HTML, display
        display(HTML(obj) if isinstance(obj, str) else obj)
    except ImportError:
        print(obj)


def table(rows, head=None, colour_col=None):
    """An HTML table in a notebook, plain text elsewhere."""
    try:
        import IPython                                              # noqa: F401
    except ImportError:
        for r in ([head] if head else []) + rows:
            print("  ".join(str(c) for c in r))
        return
    cells = []
    if head:
        cells.append("<tr>" + "".join(f"<th style='text-align:left'>{html.escape(str(h))}</th>"
                                      for h in head) + "</tr>")
    for r in rows:
        tds = []
        for i, c in enumerate(r):
            style_ = ""
            if colour_col is not None and i == colour_col and str(c) in MARK:
                style_ = f" style='color:{MARK[str(c)]};font-weight:600'"
            tds.append(f"<td{style_}>{html.escape(str(c))}</td>")
        cells.append("<tr>" + "".join(tds) + "</tr>")
    _show("<table>" + "".join(cells) + "</table>")


def summary(pr, p, d):
    print("\n".join(pr.model.summary(p, d)))


def checks(pr, p, d):
    inp = pr.render(p, d)
    rows = [list(c) for c in pr.checks(p, d) + pr.validate(inp)]
    table(rows, ["", "check", "detail"], colour_col=0)


def profiles(pr, p, d, fields=("rho", "press", "vel2"), mach=True):
    """Initial profiles over the grid, with the torus edges and the domain marked."""
    r = np.linspace(d.get("x1min", 0.5), d.get("x1max", 2.0), 1200)
    prof = pr.model.profiles(p, d, r)
    extra = 1 if (mach and "press" in prof) else 0
    n = len(fields) + extra
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.1), squeeze=False)
    labels = {"rho": "rho", "press": "p", "vel2": "v_phi", "vel1": "v_r"}
    for ax, key in zip(axes[0], fields):
        ax.plot(r, prof[key], color=style.SERIES[0])
        if key in ("rho", "press"):
            ax.set_yscale("log")
        ax.set_title(labels.get(key, key), loc="left")
    if extra:
        cs = np.sqrt(p["gamma"] * prof["press"] / prof["rho"])
        ax = axes[0, -1]
        ax.plot(r, prof["vel2"] / cs, color=style.SERIES[1])
        ax.set_title("v_phi / c_s", loc="left")
    for ax in axes[0]:
        for key, ls in (("r_in", "--"), ("r_out", "--")):
            if key in d:
                ax.axvline(d[key], color=style.MUTED, lw=0.8, ls=ls)
        ax.set_xlabel("r")
    fig.tight_layout()
    plt.show()


def predictions(pr, p, d):
    from .theory_cmd import predictions as _pred
    rows = _pred(Tree(_root()), pr, p, d)
    table([[r["name"], f"{r['value']:.5g}", r["unit"], r["status"], r.get("note", "")]
           for r in rows], ["prediction", "value", "unit", "status", "note"])


def spectrum(pr, p, d, ms=(1, 2, 3, 4), n_cells=200):
    """Eigenfrequencies of the linear problem: pattern speed against growth, per m."""
    th = pr.theory
    if th is None or not hasattr(th, "ppi_modes"):
        print("this problem has no linear solver")
        return
    om_c = math.sqrt(d["beta"] / p["r_center"]**3)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for i, m in enumerate(ms):
        w = th.ppi_modes(p, d, m, n_cells)
        w = w[np.abs(w) < 50 * m * om_c]
        ax.scatter(w.real / m / om_c, w.imag * d["P_orb"], s=9, color=style.SERIES[i],
                   label=f"m = {m}", alpha=0.8)
    ax.axhline(0, color=style.AXIS, lw=0.8)
    # corotation inside the torus: from Omega(r_out) to Omega(r_in)
    ell = math.sqrt(d["beta"] * p["r_center"])
    ax.set_xlim(0.0, 1.1 * ell / d["r_in"]**2 / om_c)
    ax.set_xlabel("pattern speed / Omega(r_c)")
    ax.set_ylabel("growth [e-folds / orbit]")
    ax.set_ylim(bottom=-0.1)
    ax.legend(loc="upper right")
    fig.tight_layout()
    plt.show()


def cost(pr, p, grids=(64, 128, 256, 512), orbits=(10, 100)):
    from .disk import human
    rows = []
    for n in grids:
        for T in orbits:
            q = dict(p, nx1=n, nx2=n, orbits=float(T))
            c = pr.cost(q, pr.derive(q))
            s = int(c.get("seconds", 0))
            rows.append([f"{n}^2", T, f"{c.get('cycles', 0):.3g}",
                         f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}", human(c.get("bytes", 0))])
    table(rows, ["grid", "orbits", "cycles", "time alone", "output"])


def explore(pr, keys=("C_prime", "gamma", "alpha")):
    """Sliders over physical parameters; the profiles and summary follow."""
    base = pr.defaults()
    try:
        import ipywidgets as w
    except ImportError:
        profiles(pr, base, pr.derive(base))
        return
    ranges = {"C_prime": (0.05, 0.45, 0.01), "gamma": (1.05, 1.9, 0.01),
              "alpha": (0.0, 0.1, 0.001), "r_center": (0.5, 2.0, 0.05)}
    sliders = {k: w.FloatSlider(value=float(base[k]), min=ranges.get(k, (0, 1, 0.01))[0],
                                max=ranges.get(k, (0, 1, 0.01))[1], step=ranges.get(k, (0, 1, 0.01))[2],
                                description=k, continuous_update=False) for k in keys}

    def update(**kw):
        q = dict(base, **kw)
        try:
            dq = pr.derive(q)
        except (ValueError, ZeroDivisionError) as exc:
            print(exc)
            return
        summary(pr, q, dq)
        profiles(pr, q, dq)
    w.interact(update, **sliders)
