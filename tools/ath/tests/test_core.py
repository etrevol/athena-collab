"""Fast tests of the pieces that decide what reaches Athena++ and when a run is stopped.

    python3 -m pytest tools/ath/tests -q
"""

import pathlib
import sys
import time

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "ath"))

from ath import athinput, hst, logparse, pgen, sweep       # noqa: E402
from ath.paths import Tree                                  # noqa: E402
from ath.problem import Problem, ProblemError               # noqa: E402
from ath.runs import Watch                                  # noqa: E402

TEXT = """<comment>
problem = test

<time>
tlim = 1.0        # time limit
nlim = -1

<problem>
alpha = 0.0       # viscosity
"""


def test_athinput_set_keeps_comment_and_refuses_unknown():
    inp = athinput.AthInput.parse(TEXT)
    inp.set("time", "tlim", 2.5)
    assert inp.get("time", "tlim") == "2.5"
    assert "# time limit" in inp.render()
    with pytest.raises(athinput.UnknownKey):
        inp.set("time", "tlmi", 1.0)
    with pytest.raises(athinput.UnknownKey):
        inp.set("problem", "tlim", 1.0)


def test_athinput_drop_block():
    inp = athinput.AthInput.parse(TEXT)
    inp.drop_block("problem")
    assert "problem" not in inp.blocks()
    assert inp.get("time", "nlim") == "-1"


def test_parse_value():
    assert athinput.parse_value("128") == 128
    assert athinput.parse_value("1e-3") == 1e-3
    assert athinput.parse_value("true") is True
    assert athinput.parse_value("vl2") == "vl2"


def test_pgen_scan_reads_defaults_and_outputs(tmp_path):
    src = tmp_path / "p.cpp"
    src.write_text('''
    // pin->GetReal("problem", "commented");
    Real a = pin->GetReal("problem", "a");
    Real b = pin->GetOrAddReal("problem", "b", 1.0e-6);
    /* pin->GetReal("problem", "block_comment"); */
    EnrollUserHistoryOutput(0, Fn, "disk_mass", UserHistoryOperation::sum);
    SetUserOutputVariableName(0, "f_grav");
    ''')
    info = pgen.scan(src)
    names = {r.name: r for r in info.reads}
    assert set(names) == {"a", "b"}
    assert names["a"].required and names["b"].default == "1.0e-6"
    assert info.history == ["disk_mass"] and info.uov == ["f_grav"]


def test_problem_refuses_unknown_parameter_and_raw_key():
    pr = Problem(Tree(ROOT), "acc_disk_visc")
    with pytest.raises(ProblemError, match="did you mean alpha"):
        pr.resolve({"alpah": 0.1})
    params, raw = pr.resolve({"time/cfl_numbr": 0.3})
    with pytest.raises(ProblemError, match="not in the rendered input"):
        pr.render(params, pr.derive(params), raw)


def test_problem_validate_catches_keys_the_generator_ignores():
    pr = Problem(Tree(ROOT), "acc_disk_visc")
    p, _ = pr.resolve({})
    inp = pr.render(p, pr.derive(p))
    inp.lines.insert(inp.lines.index("<problem>") + 1, "ix1_mode = ambient")
    bad = [c for c in pr.validate(inp) if c[0] == "FAIL"]
    assert any("ix1_mode" in c[1] for c in bad)


def test_alpha_sets_nu_iso():
    pr = Problem(Tree(ROOT), "acc_disk_visc")
    for alpha, nu in ((0.0, "0"), (0.01, "1")):
        p, _ = pr.resolve({"alpha": alpha})
        assert pr.render(p, pr.derive(p)).get("problem", "nu_iso") == nu


def test_sweep_expand_grid_runs_and_dependencies():
    plan = {"problem": "x", "base": {"orbits": 1},
            "grid": {"alpha": [0.0, 0.01], "nx1": [64]},
            "run": [{"name": "late", "alpha": 0.1, "after": ["alpha-0_nx1-64"]}]}
    items, varying = sweep.expand(plan)
    assert [i["name"] for i in items] == ["alpha-0_nx1-64", "alpha-0.01_nx1-64", "late"]
    assert varying == ["alpha", "nx1"]      # "late" keeps the default nx1
    assert all(i["overrides"]["orbits"] == 1 for i in items)
    with pytest.raises(sweep.PlanError):
        sweep.expand({"problem": "x", "run": [{"name": "a", "after": ["nope"]}]})


def _cfg(**kw):
    cfg = {"stall_seconds": 1.0, "soft_collapse_factor": 100.0, "soft_collapse_seconds": 1.0}
    cfg.update(kw)
    return cfg


def test_watch_hard_collapse():
    w = Watch({"tlim": 1.0, "time_unit": 0.1}, _cfg())
    for k in range(12):
        w.add((100 * k, 1e-3 * k, 1e-4, 1e-4, 1e300))
    for k in range(3):
        w.add((1300 + k, 1.1e-2, 1e-88, 1e-88, 1e300))   # time frozen, cycles running
    w.t_last_advance -= 5.0
    v = w.verdict()
    assert v and v["status"] == "collapsed" and "hard" in v["reason"]


def test_watch_soft_collapse_and_recovery():
    w = Watch({"tlim": 1.0, "time_unit": 0.1}, _cfg())
    t = 0.0
    for k in range(12):
        t += 1e-4
        w.add((k, t, 1e-4, 1e-4, 1e300))
    t += 1e-7
    w.add((13, t, 1e-7, 1e-7, 1e300))                     # 1000x below dt0
    assert w.verdict() is None                            # not yet sustained
    w.t_soft_since -= 5.0
    t += 1e-7
    w.add((14, t, 1e-7, 1e-7, 1e300))
    v = w.verdict()
    assert v and "soft" in v["reason"]
    w2 = Watch({"tlim": 1.0}, _cfg())
    for k in range(12):
        w2.add((k, 1e-4 * (k + 1), 1e-4, 1e-4, 1e300))
    w2.add((13, 2e-3, 1e-7, 1e-7, 1e300))
    w2.verdict()
    w2.add((14, 3e-3, 1e-4, 1e-4, 1e300))                 # recovered
    assert w2.verdict() is None and w2.t_soft_since is None


def test_log_parsing():
    line = ("cycle=100 time=1.18e-03 dt=1.18e-05 dt_hyperbolic=1.18e-05 (ratio=1.000e+00) "
            "dt_parabolic=7.191e+307 (ratio=1.659e-313)")
    c = logparse.parse_cycle(line)
    assert c[0] == 100 and c[2] == pytest.approx(1.18e-5) and c[4] > 1e300
    text = "...\nTerminating on time limit\ntime=3.964e-02 cycle=3332\ntlim=3.964e-02 nlim=-1\n"
    assert logparse.termination(text) == "time limit"
    assert logparse.final_state(text) == (pytest.approx(3.964e-2), 3332)
    assert logparse.fatal("### FATAL ERROR in x\nbad thing\n").startswith("FATAL ERROR")


def test_hst_restart_join_and_nul_tail(tmp_path):
    f = tmp_path / "a.hst"
    f.write_bytes(b"# Athena++ history data\n# [1]=time [2]=dt [3]=mass\n"
                  b" 0.0 1.0 10.0\n 1.0 1.0 11.0\n 2.0 1.0 12.0\n"
                  b" 1.0 1.0 11.5\n 2.0 1.0 12.5\n 3.0 1.0 13.0\n 4.0 1.0\x00\x00\x00")
    d = hst.read(f)
    assert list(d["time"]) == [0.0, 1.0, 2.0, 3.0]
    assert list(d["mass"]) == [10.0, 11.5, 12.5, 13.0]


def test_watch_progress_rate():
    w = Watch({"tlim": 1.0, "time_unit": 0.5}, _cfg())
    now = time.time()
    w.samples = [(now - 10, 0, 0.0, 1e-3, 1e-3, 1e300), (now, 1000, 0.1, 1e-3, 1e-3, 1e300)]
    pg = w.progress()
    assert pg["orbits"] == pytest.approx(0.2) and pg["eta_s"] == pytest.approx(90, rel=0.01)
