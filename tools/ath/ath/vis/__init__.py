"""ath vis: figures and movies of runs, for 1D, 2D and 3D output in Cartesian, cylindrical
and spherical-polar coordinates. `standard` is what every run gets when it ends."""

from __future__ import annotations

from . import data, plots

STANDARD = ("history", "diagnostics", "profiles", "map", "deviation", "modes", "forces", "spacetime", "summary")


def _save(fig, path, dpi=150):
    import matplotlib.pyplot as plt
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def standard(tree, run, which=None) -> list:
    """The figures a problem asks for (problem.toml `figures`), skipping what cannot apply."""
    view = data.View(run)
    try:
        wanted = list(run.problem(tree).figures)
    except Exception:                                          # noqa: BLE001
        wanted = ["history", "profiles", "map", "summary"]
    wanted = list(which or wanted)
    out, figs = [], run.dir / "figs"
    o = plots.Opts()
    for name in wanted:
        try:
            if name == "history":
                fig = plots.history_figure([view], o)
            elif name == "diagnostics":
                fig = plots.diagnostics_figure(view, o)
            elif name == "profiles":
                fig = plots.profile_figure(view, o)
            elif name == "map":
                fig = plots.map_figure(view, -1, o)
            elif name == "deviation":
                fig = plots.map_figure(view, -1, plots.Opts(fields=["rho", "vel1"], norm="azimuthal"))
            elif name == "modes":
                fig = plots.modes_figure(view, o)
            elif name == "forces":
                fig = plots.forces_figure(view, o)
            elif name == "spacetime":
                fig = plots.spacetime_figure(view, plots.Opts(fields=["rho"]))
            elif name == "summary":
                fig = plots.summary_figure(view, o)
            else:
                continue
        except (ValueError, LookupError, KeyError):
            continue                                            # does not apply to this run
        out.append(_save(fig, figs / f"{name}.png"))
    return out
