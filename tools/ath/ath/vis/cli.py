"""The `ath vis` command."""

from __future__ import annotations

import pathlib

from . import STANDARD, _save, data, plots

KINDS = ("standard", "map", "deviation", "profile", "spacetime", "history", "diagnostics", "modes", "forces",
         "summary")


def _pair(s):
    if not s:
        return None
    a, b = s.split(",")
    return (data._num(a), data._num(b))


def options(a) -> plots.Opts:
    return plots.Opts(
        fields=[f.strip() for f in a.field.split(",")] if a.field else None,
        frames=a.frames, norm=a.norm, scale=a.scale, cmap=a.cmap,
        pct=_pair(a.pct) or (2.0, 98.0), vmin=a.vmin, vmax=a.vmax, r=_pair(a.r), phi=_pair(a.phi),
        cut=a.cut, unwrap=a.unwrap, vectors=a.vectors, vec_frame=a.vec_frame, vec_style=a.vec_style,
        vec_comp=a.vec_comp, vec_density=a.vec_density, vec_clip=a.vec_clip, vec_arrows=a.vec_arrows,
        contour=a.contour, along=a.along, at=a.at, info=a.info, title=a.title, palette=a.palette)


def _name(kind, o, extra=""):
    parts = [kind]
    if o.fields:
        parts.append("-".join(o.fields))
    if o.norm != "none":
        parts.append(o.norm)
    if o.frames:
        parts.append("f" + o.frames.replace(",", "-").replace(":", "").replace("=", ""))
    return "_".join(parts) + extra


def one(tree, run, a) -> list:
    view = data.View(run)
    o = options(a)
    figs = run.dir / "figs"
    kind = a.kind
    if a.movie:
        from .movie import movie
        mk = {"map": "map", "deviation": "map", "profile": "profile", "forces": "forces"}.get(kind, "map")
        if kind == "deviation":
            o.norm, o.fields = "azimuthal", o.fields or ["rho"]
        path = movie(view, mk, o, every=a.every, fps=a.fps, workers=a.workers or int(tree.config.get("jobs") or 4),
                     out=pathlib.Path(a.out) if a.out else None)
        return [path]
    if kind == "standard":
        from . import standard
        return standard(tree, run, a.only.split(",") if a.only else None)
    if kind == "history":
        fig = plots.history_figure([view], o)
    elif kind in ("map", "deviation"):
        if kind == "deviation":
            o.norm = "azimuthal" if o.norm == "none" else o.norm
            o.fields = o.fields or ["rho", "vel1"]
        ks = view.pick(o.frames)
        out = []
        for k in ks:
            fig = plots.map_figure(view, k, o)
            suffix = f"_{k:05d}" if len(ks) > 1 or o.frames else ""
            out.append(_save(fig, _target(a, figs, _name(kind, plots.Opts(**{**o.__dict__, "frames": None}), suffix)),
                             a.dpi))
        return out
    elif kind == "profile":
        fig = plots.profile_figure(view, o)
    elif kind == "spacetime":
        fig = plots.spacetime_figure(view, o)
    elif kind == "diagnostics":
        fig = plots.diagnostics_figure(view, o)
    elif kind == "modes":
        fig = plots.modes_figure(view, o)
    elif kind == "forces":
        fig = plots.forces_figure(view, o)
    else:
        fig = plots.summary_figure(view, o)
    return [_save(fig, _target(a, figs, _name(kind, o)), a.dpi)]


def _target(a, figs, stem):
    if a.out and not a.movie:
        p = pathlib.Path(a.out)
        return p if p.suffix else p / f"{stem}.{a.format}"
    return figs / f"{stem}.{a.format}"


def add_arguments(p):
    p.add_argument("ref", help="run or sweep: id, part of it, path, 'last'")
    p.add_argument("kind", nargs="?", default="standard", choices=KINDS,
                   help="standard (default): the problem's figure set")
    g = p.add_argument_group("what")
    g.add_argument("--field", "-f", help="comma-separated: rho,press,vel1,vel2,vel3; derived: cs, mach, "
                                         "speed, T, entropy, l, omega, mom1..3; history: column names")
    g.add_argument("--frames", help="0 | -1 | 0,mid,-1 | every:5 | t=0.5 | o=10 (in run units)")
    g.add_argument("--only", help="standard: a subset of " + ",".join(STANDARD))
    g = p.add_argument_group("how")
    g.add_argument("--norm", default="none", choices=["none", "azimuthal", "initial"],
                   help="azimuthal: deviation from the azimuthal mean (makes modes visible); "
                        "initial: change since t = 0")
    g.add_argument("--scale", default="auto", choices=["auto", "log", "linear", "symlog"])
    g.add_argument("--cmap", default="classic", help="classic (vis2d's per-variable maps), ath, or any "
                                                      "matplotlib / pypalettes map name")
    g.add_argument("--palette", help="pypalettes palette for lines")
    g.add_argument("--pct", help="percentile colour limits, e.g. 2,98")
    g.add_argument("--vmin", type=float)
    g.add_argument("--vmax", type=float)
    g.add_argument("--r", help="radial range a,b")
    g.add_argument("--phi", help="azimuthal range a,b (pi allowed: 0,pi/2)")
    g.add_argument("--cut", help="3D: the plane, x3=mid (default), x2=pi/2, x1=1.0")
    g.add_argument("--unwrap", action="store_true", help="draw in coordinate space (r-phi rectangle)")
    g.add_argument("--along", default="x1", choices=["x1", "x2", "x3"], help="profile: the coordinate")
    g.add_argument("--at", help="profile: cut through a coordinate instead of averaging, e.g. x1=1.5")
    g.add_argument("--contour", help="overlay contour lines of this field")
    g.add_argument("--info", default="short", help="annotation: none | short | physics | full | a,b,c")
    g.add_argument("--title", help="format with {time} {orbits} {cycle} {run}")
    g = p.add_argument_group("vectors")
    g.add_argument("--vectors", nargs="?", const="velocity", choices=["velocity", "momentum"])
    g.add_argument("--vec-frame", default="perturbation", choices=["perturbation", "full"])
    g.add_argument("--vec-style", default="quiver", choices=["quiver", "stream"])
    g.add_argument("--vec-comp", default="both", choices=["both", "radial", "azimuthal"])
    g.add_argument("--vec-density", type=float, default=0.8)
    g.add_argument("--vec-clip", type=float, default=92.0)
    g.add_argument("--vec-arrows", type=int, default=18)
    g = p.add_argument_group("output")
    g.add_argument("--movie", action="store_true", help="animate (map, deviation, profile, forces)")
    g.add_argument("--every", type=int, default=1, help="movie: every Nth snapshot")
    g.add_argument("--fps", type=int, default=12)
    g.add_argument("--workers", type=int)
    g.add_argument("--format", default="png", choices=["png", "pdf", "svg"])
    g.add_argument("--dpi", type=int, default=150)
    g.add_argument("--out", help="file or directory instead of <run>/figs/")


def run(tree, a, out):
    from ..cli import _target as target
    from .. import sweep
    kind, t = target(tree, a.ref)
    runs = [r for _, r in sweep.run_objects(t)] if kind == "sweep" else [t]
    made = []
    for r in runs:
        made += one(tree, r, a)
    for m in made:
        out.say(tree.rel(m))
    out.put("figures", [str(m) for m in made])
    return out.done()
