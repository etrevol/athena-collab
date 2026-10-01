"""Animations: every frame drawn in parallel to PNG, then joined by ffmpeg.

Colour limits are fixed from a sample of frames before drawing, so a colour means the
same value from the first frame to the last.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import data as D
from . import plots


def _fixed_limits(view, opts, ks):
    """(vmin, vmax) per field over a sample of frames."""
    sample = ks[:: max(1, len(ks) // 12)] + [ks[-1]]
    out = {}
    fields = opts.fields or ["rho", "press", "vel1", "vel2"]
    v0frame = view.frame(0) if opts.norm == "initial" else None
    for name in fields:
        lo, hi, signed = [], [], False
        for k in sample:
            f = view.frame(k)
            if name not in f.fields and name not in ("cs", "mach", "speed", "T", "entropy", "l", "omega"):
                continue
            v, axes = D.plane(f, name, opts.cut)
            v0 = D.plane(v0frame, name, opts.cut)[0] if v0frame is not None else None
            v, _ = plots._normalise(v, f, axes, name, opts, v0)
            fin = v[np.isfinite(v)]
            if not fin.size:
                continue
            signed = signed or opts.norm != "none" or bool(fin.min() < 0 < fin.max())
            if signed:
                m = float(np.percentile(np.abs(fin), opts.pct[1]))
                lo.append(-m)
                hi.append(m)
            else:
                pos = fin[fin > 0]
                lo.append(float(pos.min()) if (pos.size and name in plots.POSITIVE) else float(np.percentile(fin, opts.pct[0])))
                hi.append(float(fin.max()) if name in plots.POSITIVE else float(np.percentile(fin, opts.pct[1])))
        if lo:
            key = name if opts.norm == "none" else "dev_" + name
            out[key] = (min(lo), max(hi))
    return out


def _source(run):
    """What a worker process needs to open the same run again."""
    if isinstance(run, D.Loose):
        return ("loose", str(run.dir), run.coord)
    return ("run", str(run.dir), None)


def _view(src):
    from ..runs import Run
    kind, path, coord = src
    return D.View(D.Loose(path, coord) if kind == "loose" else Run(path))


def _render(job):
    src, kind, k, opts, path, turn = job
    import matplotlib.pyplot as plt
    view = _view(src)
    if kind == "map":
        fig = plots.map_figure(view, k, opts)
    elif kind == "cube":
        fig = plots.cube_figure(view, k, opts, turn)
    elif kind == "profile":
        o = plots.Opts(**{**opts.__dict__, "frames": str(k)})
        fig = plots.profile_figure(view, o)
    else:
        o = plots.Opts(**{**opts.__dict__, "frames": str(k)})
        fig = plots.forces_figure(view, o)
    fig.savefig(path, dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def _cube_limits(view, opts, ks):
    """(vmin, vmax) of the 3D field over a sample of frames."""
    name = (opts.fields or ["rho"])[0]
    sample = ks[:: max(1, len(ks) // 12)] + [ks[-1]]
    vals = [view.frame(k).get(name) for k in sorted(set(sample))]
    fin = np.concatenate([v[np.isfinite(v)].ravel() for v in vals])
    if not fin.size:
        return {}
    if fin.min() < 0 < fin.max():
        m = float(np.percentile(np.abs(fin), opts.pct[1]))
        return {name: (-m, m)}
    pos = fin[fin > 0]
    lo = float(pos.min()) if (pos.size and name in plots.POSITIVE) else float(np.percentile(fin, opts.pct[0]))
    return {name: (lo, float(fin.max()))}


def movie(view, kind: str, opts, every: int = 1, fps: int = 12, workers: int | None = None,
          out: pathlib.Path | None = None) -> pathlib.Path:
    """Over time, or for a cube with spin also around it; one snapshot and spin is a turntable."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is not installed")
    o_ = view.out_with("f_grav") if kind == "forces" else None
    n = len(view.index(o_))
    ks = view.pick(opts.frames, out=o_) if opts.frames else list(range(0, n, max(every, 1)))
    if kind == "cube" and opts.spin and len(ks) == 1:
        ks = ks * max(2, int(round(360.0 / abs(opts.spin))))
    if len(ks) < 2:
        raise ValueError("a movie needs at least two snapshots (or a cube with --spin)")
    if kind == "map":
        opts.fixed = _fixed_limits(view, opts, ks)
    elif kind == "cube":
        opts.fixed = _cube_limits(view, opts, ks)
        opts.res = min(opts.res, 320)
    stem = "_".join([kind] + (["-".join(opts.fields)] if opts.fields else [])
                    + ([opts.norm] if opts.norm != "none" else [])
                    + ([opts.mode] if kind == "cube" else []) + (["spin"] if kind == "cube" and opts.spin else []))
    out = out or view.run.dir / "figs" / f"{stem}.mp4"
    out.parent.mkdir(exist_ok=True)
    workers = workers or 2
    src = _source(view.run)
    with tempfile.TemporaryDirectory() as tmp:
        jobs = [(src, kind, k, opts, f"{tmp}/f{i:05d}.png", i * opts.spin) for i, k in enumerate(ks)]
        with ProcessPoolExecutor(max_workers=workers, initializer=os.nice, initargs=(10,)) as ex:
            list(ex.map(_render, jobs))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{tmp}/f%05d.png",
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        str(out)], check=True)
    return out
