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


def _render(job):
    run_dir, kind, k, opts, path = job
    from ..runs import Run
    import matplotlib.pyplot as plt
    view = D.View(Run(run_dir))
    if kind == "map":
        fig = plots.map_figure(view, k, opts)
    elif kind == "profile":
        o = plots.Opts(**{**opts.__dict__, "frames": str(k)})
        fig = plots.profile_figure(view, o)
    else:
        o = plots.Opts(**{**opts.__dict__, "frames": str(k)})
        fig = plots.forces_figure(view, o)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def movie(view, kind: str, opts, every: int = 1, fps: int = 12, workers: int | None = None,
          out: pathlib.Path | None = None) -> pathlib.Path:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is not installed")
    n = len(view.index(2 if kind == "forces" else 1))
    if n < 2:
        raise ValueError("a movie needs at least two snapshots")
    ks = view.pick(opts.frames, out=2 if kind == "forces" else 1) if opts.frames else list(range(0, n, max(every, 1)))
    if kind == "map":
        opts.fixed = _fixed_limits(view, opts, ks)
    stem = "_".join([kind] + (["-".join(opts.fields)] if opts.fields else [])
                    + ([opts.norm] if opts.norm != "none" else []))
    out = out or view.run.dir / "figs" / f"{stem}.mp4"
    out.parent.mkdir(exist_ok=True)
    workers = workers or 4
    with tempfile.TemporaryDirectory() as tmp:
        jobs = [(str(view.run.dir), kind, k, opts, f"{tmp}/f{i:05d}.png") for i, k in enumerate(ks)]
        with ProcessPoolExecutor(max_workers=workers, initializer=os.nice, initargs=(10,)) as ex:
            list(ex.map(_render, jobs))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{tmp}/f%05d.png",
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        str(out)], check=True)
    return out
