"""The `ath vis` and `ath presets` commands."""

from __future__ import annotations

import pathlib
import sys

from . import STANDARD, data, look, plots

KINDS = ("standard", "map", "deviation", "cube", "profile", "spacetime", "history", "diagnostics", "modes",
         "forces", "summary")
# the options that make a style, as `ath vis` takes them
STYLE_ARGS = {"title": "title", "panel_title": "panel_title", "info": "info", "info_pos": "info_pos",
              "font": "font", "font_size": "font_size", "cmap": "cmap", "format": "format", "dpi": "dpi",
              "title_align": "title_align", "size": "size"}


def _pair(s):
    if not s:
        return None
    a, b = s.split(",")
    return (data._num(a), data._num(b))


def _labels(items) -> dict:
    out = {}
    for item in items or []:
        key, sep, text = item.partition("=")
        if not sep:
            raise ValueError(f"--label takes field=text, not {item!r}")
        out[key.strip()] = text
    return out


def _look(a) -> dict | None:
    """The style named by --style with the text options of this command on top."""
    over = {k: getattr(a, k) for k in STYLE_ARGS if getattr(a, k, None) is not None}
    labels = _labels(a.label)
    if not over and not labels and a.style is None:
        return None
    lk = look.resolve(a.style)
    lk.update(over)
    if labels:
        lk["labels"] = {**lk.get("labels", {}), **labels}
    return lk


def options(a) -> plots.Opts:
    o = plots.Opts(
        fields=[f.strip() for f in a.field.split(",")] if a.field else None,
        frames=a.frames, norm=a.norm, scale=a.scale, cmap=a.cmap,
        pct=_pair(a.pct) or (2.0, 98.0), vmin=a.vmin, vmax=a.vmax, r=_pair(a.r), phi=_pair(a.phi),
        cut=a.cut, unwrap=a.unwrap, vectors=a.vectors, vec_frame=a.vec_frame, vec_style=a.vec_style,
        vec_comp=a.vec_comp, vec_density=a.vec_density, vec_clip=a.vec_clip, vec_arrows=a.vec_arrows,
        contour=a.contour, along=a.along, at=a.at, palette=a.palette, ylim=_pair(a.ylim), legend=a.legend,
        style=a.style, look=_look(a), xlabel=a.xlabel, ylabel=a.ylabel, clabel=a.clabel, labels=_labels(a.label),
        mode=a.mode, level=a.level, opacity=a.opacity, view=a.view, res=a.res, spin=a.spin, bg=a.bg)
    return plots.prepare(o)


def entry(a) -> dict:
    """This command as a preset entry: the kind and every option given explicitly."""
    e = {"kind": "profiles" if a.kind == "profile" else a.kind}
    for k in ("frames", "norm", "scale", "cmap", "cut", "contour", "along", "at", "title", "panel_title",
              "info", "info_pos", "xlabel", "ylabel", "clabel", "mode", "level", "view", "spin", "bg", "vmin", "vmax"):
        v = getattr(a, k, None)
        if v is not None and v != DEFAULTS.get(k):
            e[k] = v
    if a.field:
        e["fields"] = [f.strip() for f in a.field.split(",")]
    for k in ("r", "phi", "ylim"):
        if getattr(a, k):
            e[k] = list(_pair(getattr(a, k)))
    if a.unwrap:
        e["unwrap"] = True
    if a.label:
        e["labels"] = _labels(a.label)
    if a.movie:
        e["movie"] = True
        if a.every != 1:
            e["every"] = a.every
    return e


DEFAULTS = {"norm": "none", "scale": "auto", "along": "x1", "mode": "auto", "spin": 0.0, "bg": "dark"}


def one(tree, run, a, job=None) -> list:
    from . import draw
    view = data.View(run)
    o = options(a)
    fmt = a.format or o.look.get("format", "png")
    if a.movie:
        from .movie import movie
        mk = {"map": "map", "deviation": "map", "cube": "cube", "profile": "profile", "forces": "forces"}.get(a.kind)
        if mk is None:
            raise ValueError(f"a movie is of a map, deviation, cube, profile or forces, not {a.kind}")
        if a.kind == "deviation":
            o.norm, o.fields = "azimuthal", o.fields or ["rho"]
        path = movie(view, mk, o, every=a.every, fps=a.fps, workers=a.workers or int(tree.config.get("jobs") or 2),
                     out=pathlib.Path(a.out) if a.out else None, job=job, free_axes=a.free_axes)
        return [path]
    if a.kind == "standard":
        if a.only:
            entries, style = [k.strip() for k in a.only.split(",")], a.style
        elif a.preset:
            pr = _problem(tree, run)
            p = look.preset(a.preset, pr)
            entries, style = p["figures"], a.style or p.get("style")
        else:
            entries, style = None, a.style
        out_dir = pathlib.Path(a.out) if a.out else None
        skipped = []
        made = draw(tree, run, entries, style, job=job, out_dir=out_dir, fmt=a.format, skipped=skipped)
        for s in skipped:
            print(f"  skipped {s}", file=sys.stderr)
        return made
    from . import figures, stem
    e = entry(a)
    out = []
    for suffix, fig in figures(view, e, o):
        out.append(plots.save(fig, _target(a, run.dir / "figs", stem(e) + suffix, fmt), a.dpi))
        if job is not None:
            job.step(out[-1])
    return out


def _problem(tree, run):
    try:
        return run.problem(tree)
    except Exception:                                          # noqa: BLE001
        return None


def _target(a, figs, name, fmt):
    if a.out and not a.movie:
        p = pathlib.Path(a.out)
        return p if p.suffix else p / f"{name}.{fmt}"
    return figs / f"{name}.{fmt}"


def add_arguments(p):
    p.add_argument("ref", help="run or sweep: id, part of it, path, 'last'; or any folder of Athena++ output")
    p.add_argument("kind", nargs="?", default="standard", choices=KINDS,
                   help="standard (default): the run's figure set, or --preset's")
    p.add_argument("--coord", help="a folder without a configure line: its coordinates (cartesian, cylindrical, "
                                   "spherical_polar, minkowski, schwarzschild, kerr-schild)")
    g = p.add_argument_group("what")
    g.add_argument("--field", "-f", help="comma-separated: rho,press,vel1,vel2,vel3; derived: cs, mach, "
                                         "speed, T, entropy, l, omega, mom1..3; history: column names")
    g.add_argument("--frames", help="0 | -1 | 0,mid,-1 | every:5 | t=0.5 | o=10 (in run units)")
    g.add_argument("--preset", help="standard: draw this preset (ath presets lists them)")
    g.add_argument("--only", help="standard: just these kinds, e.g. history,map")
    g = p.add_argument_group("how")
    g.add_argument("--norm", default="none", choices=["none", "azimuthal", "initial"],
                   help="azimuthal: deviation from the azimuthal mean (makes modes visible); "
                        "initial: change since t = 0")
    g.add_argument("--scale", default="auto", choices=["auto", "log", "linear", "symlog"])
    g.add_argument("--cmap", help="classic (vis2d's per-variable maps), ath, or any matplotlib / pypalettes name")
    g.add_argument("--palette", help="pypalettes palette for lines")
    g.add_argument("--pct", help="percentile colour limits, e.g. 2,98")
    g.add_argument("--vmin", type=float)
    g.add_argument("--vmax", type=float)
    g.add_argument("--ylim", help="profile, forces: y limits a,b")
    g.add_argument("--r", help="radial range a,b")
    g.add_argument("--phi", help="azimuthal range a,b (pi allowed: 0,pi/2)")
    g.add_argument("--cut", help="3D: the plane, x3=mid (default), x2=pi/2, x1=1.0")
    g.add_argument("--unwrap", action="store_true", help="draw in coordinate space (r-phi rectangle)")
    g.add_argument("--along", default="x1", choices=["x1", "x2", "x3"], help="profile: the coordinate")
    g.add_argument("--at", help="profile: cut through a coordinate instead of averaging, e.g. x1=1.5")
    g.add_argument("--contour", help="overlay contour lines of this field")
    g = p.add_argument_group("text and style (ath presets: saved styles)")
    g.add_argument("--style", help="screen | paper | talk | a saved style")
    g.add_argument("--title", help="template: {run} {time} {t} {field} {name} {cycle} {problem} {<parameter>}; "
                                   "'' for none")
    g.add_argument("--panel-title", help="template per panel: {name} {field} {letter}; '' for none")
    g.add_argument("--xlabel")
    g.add_argument("--ylabel")
    g.add_argument("--clabel", help="colour-bar label")
    g.add_argument("--label", action="append", metavar="KEY=TEXT",
                   help="rename a field, column or coordinate: rho='$\\Sigma$' (a symbol: units stay) or "
                        "rho='surface density' (the whole label); repeatable")
    g.add_argument("--info", help="parameter block: none | short | physics | full | alpha,C_prime,...")
    g.add_argument("--info-pos", choices=look.INFO_POSITIONS, help="where the parameter block goes")
    g.add_argument("--legend", default="best", help="legend location: best, upper right, ..., none")
    g.add_argument("--font", choices=["sans", "serif"])
    g.add_argument("--font-size", type=float)
    g.add_argument("--save-style", metavar="NAME", help="also save --style and the text options above as a style")
    g.add_argument("--add-to-preset", metavar="NAME", help="also add this figure to a preset (made if new)")
    g = p.add_argument_group("vectors")
    g.add_argument("--vectors", nargs="?", const="velocity", choices=["velocity", "momentum"])
    g.add_argument("--vec-frame", default="perturbation", choices=["perturbation", "full"])
    g.add_argument("--vec-style", default="quiver", choices=["quiver", "stream"])
    g.add_argument("--vec-comp", default="both", choices=["both", "radial", "azimuthal"])
    g.add_argument("--vec-density", type=float, default=0.8)
    g.add_argument("--vec-clip", type=float, default=92.0)
    g.add_argument("--vec-arrows", type=int, default=18)
    g = p.add_argument_group("cube (3D volume, or a 2D axisymmetric run revolved)")
    g.add_argument("--mode", default="auto", choices=["auto", "threshold", "mip", "surface"],
                   help="auto: the bulk see-through; threshold: above a level; mip: brightest along a ray; "
                        "surface: the level as a lit surface")
    g.add_argument("--level", type=float, help="threshold/surface level on the colour scale, 0..1 (default: automatic)")
    g.add_argument("--opacity", type=float, default=1.0)
    g.add_argument("--view", help="camera azimuth,elevation in degrees (default 35,25)")
    g.add_argument("--res", type=int, default=420, help="image size in pixels")
    g.add_argument("--spin", type=float, default=0.0, help="movie: degrees per frame; with one snapshot a turntable")
    g.add_argument("--bg", default="dark", choices=["dark", "light"])
    g = p.add_argument_group("output")
    g.add_argument("--movie", action="store_true", help="animate (map, deviation, cube, profile, forces)")
    g.add_argument("--free-axes", action="store_true", help="movie: let each frame scale its own axes")
    g.add_argument("--every", type=int, default=1, help="movie: every Nth snapshot")
    g.add_argument("--fps", type=int, default=12)
    g.add_argument("--workers", type=int)
    g.add_argument("--format", choices=["png", "pdf", "svg"], help="default: the style's (png; paper: pdf)")
    g.add_argument("--dpi", type=int)
    g.add_argument("--out", help="file or directory instead of <run>/figs/")


def _saves(tree, a, out):
    if a.save_style:
        values = {k: getattr(a, k) for k in STYLE_ARGS if getattr(a, k, None) is not None}
        values = {"base": a.style or look.user().get("default_style") or "screen", **values}
        if a.label:
            values["labels"] = _labels(a.label)
        path = look.save_style(a.save_style, values)
        out.say(f"saved style {a.save_style} in {path}")
    if a.add_to_preset:
        if a.kind == "standard":
            raise ValueError("--add-to-preset takes one figure kind (map, profile, ...), not standard")
        p = look.presets().get(a.add_to_preset, {"figures": [], "style": None})
        path = look.save_preset(a.add_to_preset, [*p["figures"], entry(a)], p.get("style"))
        out.say(f"added {a.kind} to preset {a.add_to_preset} in {path}")


def run(tree, a, out):
    from ..cli import _target as target
    from .. import jobs, sweep
    try:
        kind, t = target(tree, a.ref)
    except LookupError:
        if not pathlib.Path(a.ref).is_dir():
            raise
        kind, t = "folder", data.Loose(a.ref, a.coord)
    _saves(tree, a, out)
    runs = [r for _, r in sweep.run_objects(t)] if kind == "sweep" else [t]
    what = f"{a.kind} movie" if a.movie else (a.preset or a.only or "figure set") if a.kind == "standard" else a.kind
    title = f"{what}{' ' + a.field if a.field else ''}"
    made = []
    for r in runs:
        unit = "frames" if a.movie else "figures"
        total = 0 if a.movie else (len(look.specs(_entries(tree, r, a))) if a.kind == "standard" else 1)
        with jobs.Job(tree, "movie" if a.movie else "figures", title, r, total, unit) as job:
            made += one(tree, r, a, job)
    for m in made:
        out.say(tree.rel(m))
    out.put("figures", [str(m) for m in made])
    return out.done()


def _entries(tree, r, a):
    from . import run_set
    if a.only:
        return [k.strip() for k in a.only.split(",")]
    if a.preset:
        return look.preset(a.preset, _problem(tree, r))["figures"]
    return run_set(tree, r)[0]


# -- ath presets ------------------------------------------------------------------------------

def presets_cmd(tree, a, out):
    from ..problem import Problem
    pr = None
    if a.problem:
        pr = Problem(tree, a.problem)
    action = a.action or "list"
    if action == "path":
        out.say(str(look.config_path()))
        out.put("path", str(look.config_path()))
        return out.done()
    if action == "default":
        if len(a.args) != 2 or a.args[0] not in ("style", "preset"):
            raise ValueError("ath presets default style|preset NAME")
        path = look.set_default(a.args[0], a.args[1], pr)
        out.say(f"default {a.args[0]} is {a.args[1]} ({path})")
        return out.done()
    if action == "style":                       # ath presets style NAME [base=paper] key=value ...
        if not a.args:
            raise ValueError("ath presets style NAME [key=value ...]")
        name, values = a.args[0], {}
        for kv in a.args[1:]:
            k, _, v = kv.partition("=")
            values[k] = _value(v)
        values.setdefault("base", "screen")
        path = look.save_style(name, values)
        out.say(f"saved style {name} in {path}")
        return out.done()
    if action == "preset":                      # ath presets preset NAME kind,kind,... [style=NAME]
        if len(a.args) < 2:
            raise ValueError("ath presets preset NAME history,map,... [style=NAME]")
        style = next((x.split("=", 1)[1] for x in a.args[2:] if x.startswith("style=")), None)
        path = look.save_preset(a.args[0], [k.strip() for k in a.args[1].split(",") if k.strip()], style)
        out.say(f"saved preset {a.args[0]} in {path}")
        return out.done()
    if action == "rm":
        data_ = look.user()
        for table in ("styles", "presets"):
            for name in a.args:
                (data_.get(table) or {}).pop(name, None)
        look._write(data_)
        out.say(f"removed {', '.join(a.args)}")
        return out.done()
    u = look.user()
    ds, dp = u.get("default_style") or "screen", u.get("default_preset") or "standard"
    styles = [{"name": n, "default": n == ds, "builtin": n in look.BUILTIN, **look.resolve(n)}
              for n in look.style_names()]
    sets = [{"name": n, "default": n == dp, **p} for n, p in look.presets(pr).items()]
    out.put("styles", styles)
    out.put("presets", sets)
    out.put("path", str(look.config_path()))
    out.put("kinds", list(STANDARD))
    out.say("styles" + ("" if look.config_path().is_file() else f"  (none saved yet; {look.config_path()})"))
    for s in styles:
        out.say(f"  {'*' if s['default'] else ' '} {s['name']:12} {s['font']} {s['font_size']:g}pt, {s['format']}, "
                f"title {s['title']!r}, info {s['info']} ({s['info_pos']})")
    out.say("presets" + ("" if pr else "  (--problem shows a problem's standard set)"))
    for s in sets:
        figs = ", ".join(f if isinstance(f, str) else f.get("name") or f["kind"] + (" movie" if f.get("movie") else "")
                         for f in s["figures"])
        out.say(f"  {'*' if s['default'] else ' '} {s['name']:12} {figs or '-'}" + (f"  [{s['style']}]" if s.get("style") else ""))
    return out.done()


def _value(v: str):
    from ..athinput import parse_value
    if v.startswith("{") or v.startswith("["):
        import json
        return json.loads(v)
    return parse_value(v)


def add_presets_arguments(p):
    p.add_argument("action", nargs="?", choices=["list", "style", "preset", "default", "rm", "path"])
    p.add_argument("args", nargs="*")
    p.add_argument("--problem", "-p", help="show this problem's standard set too")
