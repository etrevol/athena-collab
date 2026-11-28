"""Campaigns: a plan.toml turned into runs, run on a fixed pool of slots.

    problem = "acc_disk_visc"
    tag     = "alpha-scan"
    note    = "why this campaign exists"

    [base]                 # every run
    orbits = 100
    frames = 11

    [grid]                 # every combination
    alpha = [0.0, 1e-3, 1e-2]
    nx1   = [128, 256]

    [[run]]                # explicit runs, alongside or instead of the grid
    name  = "long"
    alpha = 1e-3
    orbits = 300
    after = ["alpha-0.001_nx1-128"]   # start only when these have completed

A detached scheduler owns the queue, so a campaign never waits for anyone to wake up;
each run is checked, drawn and described the moment it ends, and the campaign's
REPORT.md and GALLERY.md are written when the last one does.
"""

from __future__ import annotations

import datetime
import itertools
import json
import os
import pathlib
import signal
import subprocess
import sys
import time

from . import report, runs
from .paths import Tree, load_toml
from .problem import Problem, ProblemError

RESERVED = {"name", "after", "variant"}


class PlanError(ValueError):
    pass


def _value_tag(v) -> str:
    if isinstance(v, float):
        s = f"{v:g}"
    else:
        s = str(v)
    return s.replace("+", "").replace("/", "-")


def expand(plan: dict) -> tuple[list[dict], list[str]]:
    """[{name, overrides, variant, after}], and the keys that vary between runs."""
    base = dict(plan.get("base", {}))
    base_variant = base.pop("variant", plan.get("variant"))
    grid = plan.get("grid", {})
    out = []
    keys = list(grid)
    for combo in itertools.product(*[grid[k] if isinstance(grid[k], list) else [grid[k]]
                                     for k in keys]) if keys else []:
        ov = {**base, **dict(zip(keys, combo))}
        name = "_".join(f"{k}-{_value_tag(v)}" for k, v in zip(keys, combo))
        out.append({"name": name, "overrides": ov, "variant": base_variant, "after": []})
    for i, r in enumerate(plan.get("run", [])):
        r = dict(r)
        name = r.pop("name", None) or f"run{i + 1}"
        after = r.pop("after", [])
        variant = r.pop("variant", base_variant)
        out.append({"name": name, "overrides": {**base, **r}, "variant": variant,
                    "after": after if isinstance(after, list) else [after]})
    if not out:
        raise PlanError("the plan defines no runs: add a [grid] or [[run]] entries")
    names = [r["name"] for r in out]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        raise PlanError(f"duplicate run names: {', '.join(sorted(dup))}")
    for r in out:
        for a in r["after"]:
            if a not in names:
                raise PlanError(f"{r['name']}: after = '{a}' is not a run in this plan")
    varying = [k for k in dict.fromkeys(k for r in out for k in r["overrides"])
               if len({json.dumps(r["overrides"].get(k), sort_keys=True) for r in out}) > 1]
    return out, varying


def assess(tree: Tree, plan: dict) -> list[dict]:
    """Resolve and check every run without building or running anything."""
    items, varying = expand(plan)
    rows = []
    for it in items:
        row = {**it, "checks": [], "estimate": {}, "error": None}
        try:
            pr = Problem(tree, plan["problem"], it["variant"])
            params, raw = pr.resolve(it["overrides"])
            d = pr.derive(params)
            inp = pr.render(params, d, raw)
            row["checks"] = pr.checks(params, d) + pr.validate(inp)
            row["estimate"] = pr.cost(params, d)
            row["params"] = params
        except ProblemError as exc:
            row["error"] = str(exc)
        rows.append(row)
    for r in rows:
        r["varying"] = varying
    return rows


def create(tree: Tree, plan_path: pathlib.Path, log=print) -> pathlib.Path:
    plan = load_toml(plan_path)
    if "problem" not in plan:
        raise PlanError("the plan has no 'problem ='")
    rows = assess(tree, plan)
    errors = [f"  {r['name']}: {r['error']}" for r in rows if r["error"]]
    errors += [f"  {r['name']}: FAIL {n}: {d}" for r in rows for s, n, d in r["checks"] if s == "FAIL"]
    if errors:
        raise PlanError("the plan does not pass its checks:\n" + "\n".join(errors))
    from . import disk
    need = sum(r["estimate"].get("bytes", 0) for r in rows)
    disk.require(tree, need)

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    tag = runs.slug(plan.get("tag", plan_path.stem))
    sdir = tree.sweeps_dir / f"{stamp}-{tag}"
    (sdir / "runs").mkdir(parents=True)
    (sdir / "plan.toml").write_text(plan_path.read_text())
    items, varying = expand(plan)
    from .problem import Problem
    from .vis import record
    opt = plan.get("options", {})
    figs = record(Problem(tree, plan["problem"]), opt.get("figures"), opt.get("style"))
    meta = {"id": sdir.name, "problem": plan["problem"], "tag": tag, "note": plan.get("note", ""),
            "varying": varying, "created": runs.now(), "study": plan.get("study"),
            "slots": plan.get("options", {}).get("slots"),
            "runs": [{"name": it["name"], "after": it["after"]} for it in items]}
    (sdir / "sweep.json").write_text(json.dumps(meta, indent=2) + "\n")
    for it in items:
        runs.prepare(tree, plan["problem"], it["overrides"], variant=it["variant"],
                     parent=sdir / "runs", name=it["name"],
                     extra={"sweep": sdir.name, "name": it["name"], "figures": figs}, log=log)
    if plan.get("study"):
        from . import study
        study.attach(tree, plan["study"], sdir)
    return sdir


def launch_scheduler(tree: Tree, sdir: pathlib.Path) -> int:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tree.root / "tools" / "ath") + os.pathsep + env.get("PYTHONPATH", "")
    with open(sdir / "scheduler.log", "a") as out:
        proc = subprocess.Popen([sys.executable, "-m", "ath", "_schedule", str(sdir)],
                                cwd=sdir, stdout=out, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True, env=env)
    _state(sdir, scheduler_pid=proc.pid, status="running", launched=runs.now())
    return proc.pid


def _state(sdir: pathlib.Path, **fields) -> dict:
    p = sdir / "status.json"
    st = json.loads(p.read_text()) if p.is_file() else {}
    st.update(fields)
    p.write_text(json.dumps(st, indent=2) + "\n")
    return st


def state(sdir: pathlib.Path) -> dict:
    p = sdir / "status.json"
    return json.loads(p.read_text()) if p.is_file() else {}


def run_objects(sdir: pathlib.Path) -> list[tuple[dict, runs.Run]]:
    meta = json.loads((sdir / "sweep.json").read_text())
    return [(m, runs.Run(sdir / "runs" / m["name"])) for m in meta["runs"]]


def schedule(tree: Tree, sdir: pathlib.Path) -> None:
    meta = json.loads((sdir / "sweep.json").read_text())
    slots = int(meta.get("slots") or tree.config["slots"])
    stopping = {}

    def on_term(signum, frame):
        stopping["now"] = True
    signal.signal(signal.SIGTERM, on_term)
    _state(sdir, status="running", scheduler_pid=os.getpid())
    while not stopping:
        pairs = run_objects(sdir)
        status = {m["name"]: r.status().get("status") for m, r in pairs}
        queued = []
        for m, r in pairs:
            if status[m["name"]] != "queued":
                continue
            deps = [status.get(a) for a in m["after"]]
            if any(d in runs.FINISHED and d != "completed" for d in deps):
                r.set_status(status="stopped", reason="a run it depends on did not complete",
                             ended=runs.now())
                continue
            if all(d == "completed" for d in deps):
                queued.append((m, r))
        live = [r for m, r in pairs if status[m["name"]] == "running" and r.is_live()]
        for m, r in pairs:          # a supervisor that died without a verdict
            if status[m["name"]] == "running" and not r.is_live():
                r.set_status(status="killed", reason="supervisor disappeared", ended=runs.now())
        if not queued and not live:
            if not any(s == "queued" for s in status.values()):
                break
        free = slots - runs.active_count(tree)
        queued.sort(key=lambda mr: -mr[1].spec().get("estimate", {}).get("seconds", 0.0))
        for m, r in queued[:max(free, 0)]:
            if r.status().get("resume"):
                r.set_status(resume=False)
                runs.resume(tree, r, from_scratch=True)
            else:
                runs.launch(tree, r)
            time.sleep(1.0)
        time.sleep(10.0)
    finalize(tree, sdir)
    _state(sdir, status="stopped" if stopping else "done", ended=runs.now())
    if not stopping:
        from . import notify
        entries = collect(sdir)
        done = sum(e["status"] == "completed" for e in entries)
        notify.sweep_finished(tree, sdir, f"{done}/{len(entries)} completed, "
                                          f"overall {report.overall(entries)}")


def collect(sdir: pathlib.Path) -> list[dict]:
    out = []
    for m, r in run_objects(sdir):
        st = r.status()
        e = {"name": m["name"], "status": st.get("status", "unknown"), "reason": st.get("reason"),
             "params": r.spec().get("params", {}), "duration": report._duration(st)}
        hp = r.dir / "health.json"
        if hp.is_file():
            h = json.loads(hp.read_text())
            e["verdict"] = h.get("verdict")
            e["metrics"] = h.get("metrics", {})
        if (r.dir / "figs" / "summary.png").is_file():
            e["summary_png"] = f"runs/{m['name']}/figs/summary.png"
        out.append(e)
    return out


def finalize(tree: Tree, sdir: pathlib.Path) -> None:
    entries = collect(sdir)
    (sdir / "REPORT.md").write_text(report.sweep_report(tree, sdir, entries))
    (sdir / "GALLERY.md").write_text(report.gallery(entries))


def stop(sdir: pathlib.Path) -> list[str]:
    stopped = []
    pid = state(sdir).get("scheduler_pid")
    if pid and runs._alive(pid):
        os.kill(pid, signal.SIGTERM)
        stopped.append("scheduler")
    for m, r in run_objects(sdir):
        if r.is_live() and runs.stop(r):
            stopped.append(m["name"])
    return stopped


def resume(tree: Tree, sdir: pathlib.Path, include_collapsed: bool = False) -> list[str]:
    """Requeue every run that did not complete; those with a restart dump continue from it."""
    pid = state(sdir).get("scheduler_pid")
    if pid and runs._alive(pid):
        raise runs.RunError(f"{sdir.name} is still being scheduled (pid {pid})")
    again = ("failed", "stopped", "killed", "lost", "running")
    if include_collapsed:
        again += ("collapsed",)
    requeued = []
    for m, r in run_objects(sdir):
        st = r.status().get("status")
        if st == "running" and r.is_live():
            continue
        if st in again:
            r.set_status(status="queued", resume=True, reason=None)
            requeued.append(m["name"])
    launch_scheduler(tree, sdir)
    return requeued


def resolve(tree: Tree, ref: str) -> pathlib.Path:
    p = pathlib.Path(ref).expanduser()
    if (p / "sweep.json").is_file():
        return p.resolve()
    base = tree.sweeps_dir
    if not base.is_dir():
        raise LookupError("no sweeps yet")
    all_ = sorted([d for d in base.iterdir() if (d / "sweep.json").is_file()])
    if ref in ("last", "latest") and all_:
        return all_[-1]
    hits = [d for d in all_ if ref in d.name]
    if len(hits) == 1:
        return hits[0]
    raise LookupError(f"no single sweep matches '{ref}'" + (f" ({len(hits)} do)" if hits else ""))


def is_sweep(path: pathlib.Path) -> bool:
    return (path / "sweep.json").is_file()

