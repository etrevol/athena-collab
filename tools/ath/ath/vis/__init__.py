"""ath vis: figures and movies of runs, for 1D, 2D and 3D output in Cartesian, cylindrical
and spherical-polar coordinates.

A figure set is a list of entries, each a kind or a table of options (look.py, presets);
`draw` makes one, and is what every run gets when it ends."""

from __future__ import annotations

import pathlib

from . import look

STANDARD = look.KINDS
_OWN = ("kind", "name", "movie", "every", "fps", "style")


def _save(fig, path, dpi=None, preview=False):
    from . import plots
    return plots.save(fig, path, dpi, preview)


def options(entry: dict, style: str | None = None):
    """A figure entry of a preset as Opts."""
    from . import data, plots
    o = plots.Opts(style=entry.get("style") or style)
    for k, v in entry.items():
        if k in _OWN:
            continue
        if k == "fields" and isinstance(v, str):
            v = [x.strip() for x in v.split(",") if x.strip()]
        if k in ("r", "phi", "ylim") and v is not None:
            v = tuple(data._num(x) if isinstance(x, str) else x for x in v)
        setattr(o, k, v)
    return o


def stem(entry: dict) -> str:
    """The file name of an entry: its name, the bare kind, or the kind and what differs."""
    if entry.get("name"):
        return entry["name"]
    parts = [entry["kind"]]
    f = entry.get("fields")
    if f:
        parts.append("-".join(f if isinstance(f, list) else f.split(",")))
    if entry.get("norm", "none") != "none":
        parts.append(entry["norm"])
    if entry.get("mode"):
        parts.append(entry["mode"])
    if entry.get("frames"):
        parts.append("f" + str(entry["frames"]).replace(",", "-").replace(":", "").replace("=", ""))
    if entry.get("spin"):
        parts.append("spin")
    return "_".join(parts)


def figures(view, entry: dict, o) -> list:
    """(suffix, figure) for one entry; maps and cubes draw one figure per frame asked for."""
    from . import plots
    kind = entry["kind"]
    if kind == "history":
        return [("", plots.history_figure([view], o))]
    if kind == "diagnostics":
        return [("", plots.diagnostics_figure(view, o))]
    if kind in ("profiles", "profile"):
        return [("", plots.profile_figure(view, o))]
    if kind in ("map", "deviation", "cube"):
        if kind == "deviation":
            o.norm = "azimuthal" if o.norm == "none" else o.norm
            o.fields = o.fields or ["rho", "vel1"]
        if kind == "cube":
            o.fields = (o.fields or ["rho"])[:1]
        ks = view.pick(o.frames) if o.frames else [len(view.index()) - 1]
        out = []
        for k in ks:
            fig = plots.cube_figure(view, k, o) if kind == "cube" else plots.map_figure(view, k, o)
            out.append((f"_{k:05d}" if len(ks) > 1 else "", fig))
        return out
    if kind == "modes":
        return [("", plots.modes_figure(view, o))]
    if kind == "forces":
        return [("", plots.forces_figure(view, o))]
    if kind == "spacetime":
        o.fields = o.fields or ["rho"]
        return [("", plots.spacetime_figure(view, o))]
    return [("", plots.summary_figure(view, o))]


def run_set(tree, run) -> tuple[list, str | None]:
    """The figure set a run asked for at launch (run.json `figures`), else the default preset."""
    rec = (run.spec() or {}).get("figures") if hasattr(run, "spec") else None
    if isinstance(rec, dict):
        return rec.get("list", []), rec.get("style")
    try:
        pr = run.problem(tree)
    except Exception:                                          # noqa: BLE001
        return ["history", "profiles", "map", "summary"], None
    p = look.preset(None, pr)
    return p["figures"], p.get("style")


def draw(tree, run, entries=None, style=None, job=None, out_dir=None, fmt=None, workers=None,
         skipped: list | None = None) -> list:
    """Draw a figure set into <run>/figs (or out_dir). What cannot apply to this run is skipped,
    with the reason appended to skipped. A PDF or SVG gets a PNG beside it, for the dashboard."""
    from .. import jobs
    from . import data, plots
    if entries is None:
        entries, own_style = run_set(tree, run)
        style = style or own_style
    entries = look.specs(entries)
    view = data.View(run)
    out_dir = pathlib.Path(out_dir) if out_dir else run.dir / "figs"
    made = []
    job = job or jobs._Quiet()
    for entry in entries:
        o = options(entry, style)
        plots.prepare(o)
        ext = fmt or o.look.get("format", "png")
        before = len(made)
        try:
            if entry.get("movie"):
                from .movie import movie
                kind = {"deviation": "map", "profiles": "profile"}.get(entry["kind"], entry["kind"])
                if entry["kind"] == "deviation":
                    o.norm, o.fields = "azimuthal", o.fields or ["rho"]
                made.append(movie(view, kind, o, every=int(entry.get("every", 1)), fps=int(entry.get("fps", 12)),
                                  workers=workers, out=out_dir / f"{stem(entry)}.mp4", job=job))
            else:
                for suffix, fig in figures(view, entry, o):
                    made.append(plots.save(fig, out_dir / f"{stem(entry)}{suffix}.{ext}", preview=True))
        except (ValueError, LookupError, KeyError) as exc:     # does not apply to this run
            if skipped is not None:
                skipped.append(f"{stem(entry)}: {str(exc).strip().splitlines()[-1] if str(exc).strip() else type(exc).__name__}")
        job.step(made[-1] if len(made) > before else None, detail=stem(entry))
    return made


def record(problem, preset: str | None = None, style: str | None = None) -> dict:
    """What a run will draw when it ends, fixed at launch: run.json `figures`."""
    p = look.preset(preset, problem)
    look.specs(p["figures"])
    style = style or p.get("style")
    if style:
        look.resolve(style)
    return {"preset": p["name"], "style": style, "list": p["figures"]}


def standard(tree, run, which=None) -> list:
    """The run's own figure set, or the kinds named in which."""
    return draw(tree, run, list(which) if which else None)
