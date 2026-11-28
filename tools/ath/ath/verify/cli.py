"""The `ath verify` command."""

from __future__ import annotations

import pathlib

from . import cases as cat
from . import engine


def run(tree, a, out):
    from ..problem import Problem
    profile = cat.FULL if a.full else cat.QUICK
    only = a.only.split(",") if a.only else None
    if a.reuse:
        vdir = pathlib.Path(a.reuse).resolve()
        result = engine.finish(tree, vdir)
        return _print(tree, out, vdir, result)
    if a.dry_run:
        pr = Problem(tree, a.problem)
        plan = [c for c in cat.plan(pr.spec.get("verify", {}), profile,
                                 lambda v: set(Problem(tree, a.problem, v).params)) if not only or c.group in only]
        rows, total = [], 0.0
        for c in plan:
            q, _ = Problem(tree, a.problem, c.variant).resolve(
                {k: v for k, v in c.overrides.items() if "/" not in k})
            est = Problem(tree, a.problem, c.variant).cost(q, Problem(tree, a.problem, c.variant).derive(q))
            total += est.get("seconds", 0)
            rows.append([c.group, c.name, ", ".join(f"{k}={v}" for k, v in c.overrides.items()),
                         f"{est.get('seconds', 0):.0f} s"])
        out.table(rows, ["group", "case", "overrides", "time alone"])
        out.say(f"\n{len(plan)} cases, ~{total / 60:.0f} min single-process")
        out.put("cases", rows)
        return out.done()
    vdir = engine.create(tree, a.problem, profile, only, log=lambda *x: None)
    out.say(f"verification {vdir.name}")
    out.say(f"  {tree.rel(vdir)}")
    if profile == cat.FULL and not a.wait:
        pid = engine.launch_detached(tree, vdir)
        out.say(f"  running detached (pid {pid}); REPORT.md appears when it ends; ath status shows the cases")
        out.put("verify", vdir.name)
        out.put("dir", str(vdir))
        return out.done()

    def progress(st):
        if out.as_json:
            return
        done = sum(v in ("completed", "failed", "collapsed", "stopped", "killed") for v in st.values())
        print(f"\r  {done}/{len(st)} cases finished", end="", flush=True)
    engine.orchestrate(tree, vdir, progress, own_slots=2 if profile == cat.QUICK else None)
    if not out.as_json:
        print()
    result = engine.finish(tree, vdir)
    engine._state(vdir, status="done", ended=engine.runs.now())
    return _print(tree, out, vdir, result)


def _print(tree, out, vdir, result):
    out.put("result", result)
    rows = [[r["status"], r["group"], r["name"], r["detail"]] for r in result["rows"]]
    out.table(rows, ["", "group", "check", "detail"])
    out.say(f"\nverdict {result['verdict']}   {tree.rel(vdir / 'REPORT.md')}")
    return out.done(1 if result["verdict"] == "FAIL" else 0)


def main_detached(tree, vdir):
    engine.run_detached(tree, pathlib.Path(vdir))
    return 0

