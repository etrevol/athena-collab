"""Styles, presets and the text on a figure (vis/look.py), and every figure kind drawn once.

    python3 -m pytest tools/ath/tests -q
"""

import pathlib
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "ath"))

from ath.vis import data, look                              # noqa: E402


def _view(geometry="cylindrical", times=(0.0, 2.5, 5.0), unit=1.0, unit_label="orbits", params=None):
    coord = {"cylindrical": "cylindrical", "spherical": "spherical_polar"}.get(geometry, "cartesian")
    mesh = data.Mesh(coord, [(0.4, 9.0, 128, 1.0), (0.0, 6.28, 64, 1.0), (0.0, 1.0, 1, 1.0)])

    def problem(tree):
        raise LookupError("no plugin")
    run = types.SimpleNamespace(id="run-a", problem=problem)
    return types.SimpleNamespace(run=run, spec={"params": params or {"alpha": 0.01}, "problem": "p"}, mesh=mesh,
                                 unit=unit, unit_label=unit_label, index=lambda: list(times),
                                 time_of=lambda k: times[k])


def _labels(view=None, **style):
    lk = look.resolve("screen")
    lk.update(style)
    return look.Labels(view or _view(), lk)


@pytest.fixture
def config(tmp_path, monkeypatch):
    import ath.paths
    monkeypatch.setattr(ath.paths, "USER_CONFIG", tmp_path / "ath" / "config.toml")
    return tmp_path / "ath" / "vis.toml"


def test_symbols_follow_the_coordinates():
    assert _labels(_view("cylindrical")).symbol("vel2") == r"v_{\phi}"
    assert _labels(_view("spherical")).symbol("vel2") == r"v_{\theta}"
    assert _labels(_view("cartesian")).symbol("vel1") == "v_{x}"
    assert _labels(_view("spherical")).name("vel3") == "azimuthal velocity"


def test_units_from_the_problem_and_overrides():
    lab = _labels()
    lab.units.update({"density": r"\rho_0", "length": "r_0"})
    assert lab.field("rho") == r"$\rho$ / $\rho_0$"
    assert lab.coordinate(0) == "$r$ / $r_0$"
    assert lab.coordinate(1) == r"$\phi$"                    # an angle has no unit
    assert lab.field("rho", "azimuthal") == r"$\rho/\langle \rho\rangle_{\phi} - 1$"
    lab.overrides["rho"] = r"$\Sigma$"                       # a bare symbol renames, the unit stays
    assert lab.field("rho") == r"$\Sigma$ / $\rho_0$"
    lab.overrides["rho"] = "surface density"                 # anything else is the whole label
    assert lab.field("rho") == "surface density"


def test_initial_value_is_written_with_its_argument():
    assert _labels().column("disk_mass", relative=True) == r"$M_\mathrm{torus}/M_\mathrm{torus}(0) - 1$"


def test_time_keeps_its_decimals_and_slot():
    lab = _labels(_view(times=(0.0, 0.05, 5.0)))
    lab._time_fmt = None
    v = _view(times=tuple(0.05 * k for k in range(101)))
    lab = _labels(v)
    assert lab.time_value(0.0) == "0.00" and lab.time_value(5.0) == "5.00"
    assert lab.widest_time() == "0.00"
    v = _view(times=tuple(0.5 * k for k in range(41)))       # up to 20 orbits in halves
    lab = _labels(v)
    assert lab.time_value(1.0) == "1.0" and lab.widest_time() == "00.0"


def test_title_splits_around_the_time():
    v = _view(times=tuple(0.1 * k for k in range(51)))
    lab = _labels(v, title="{run}   {time}")
    lab.units["time"] = r"P_\mathrm{orb}"
    frame = types.SimpleNamespace(time=2.5, cycle=10)
    before, value, after = lab.title_parts(None, frame)
    assert (before, value, after) == ("run-a   $t$ = ", "2.5", r" $P_\mathrm{orb}$")
    assert lab.title_parts("{alpha}", None) == ("0.01", "", "")
    lab.look["info_pos"] = "title"
    assert lab.title_parts("{run}", None)[0].startswith("run-a,   alpha = 0.01")


def test_styles_inherit_and_save(config):
    look.save_style("thesis", {"base": "paper", "font_size": 10, "labels": {"rho": r"$\Sigma$"}})
    look.save_style("thesis-wide", {"base": "thesis", "info_pos": "below"})
    s = look.resolve("thesis-wide")
    assert s["font"] == "serif" and s["font_size"] == 10 and s["info_pos"] == "below"
    assert s["labels"] == {"rho": r"$\Sigma$"}
    with pytest.raises(ValueError):
        look.save_style("paper", {})
    with pytest.raises(ValueError):
        look.save_style("x", {"colour": "red"})
    with pytest.raises(ValueError):
        look.resolve("nope")
    import ath.paths
    assert ath.paths.load_toml(config)["styles"]["thesis"]["labels"]["rho"] == r"$\Sigma$"


def test_presets_and_defaults(config):
    pr = types.SimpleNamespace(figures=["history", "map"])
    assert look.preset(None, pr)["figures"] == ["history", "map"]
    look.save_preset("quick", ["diagnostics", {"kind": "map", "fields": ["rho"], "movie": True}], "paper")
    look.set_default("preset", "quick", pr)
    p = look.preset(None, pr)
    assert p["name"] == "quick" and p["style"] == "paper" and p["figures"][1]["movie"] is True
    assert look.preset("history,modes", pr)["figures"] == ["history", "modes"]
    with pytest.raises(ValueError):
        look.preset("histroy", pr)
    with pytest.raises(ValueError):
        look.specs([{"kind": "map", "feilds": ["rho"]}])


def _a_run():
    runs = sorted((ROOT / "results" / "runs").glob("*acc_disk_visc*"))
    for r in runs:
        if (r / "run.json").is_file() and any((r / "data").glob("*.hst")):
            return r
    return None


@pytest.mark.skipif(_a_run() is None, reason="no acc_disk_visc run under results/runs")
@pytest.mark.parametrize("style", ["screen", "paper", "talk"])
def test_every_kind_draws(style, tmp_path):
    from ath.paths import Tree
    from ath.runs import Run
    from ath.vis import draw
    skipped = []
    made = draw(Tree(ROOT), Run(_a_run()), list(look.KINDS), style, out_dir=tmp_path, skipped=skipped)
    # forces needs uov output, which these runs do not write, and a cube 3D or (r, theta) data;
    # nothing else may be skipped
    assert all(s.startswith(("forces", "cube")) for s in skipped), skipped
    assert len(made) >= len(look.KINDS) - 2
