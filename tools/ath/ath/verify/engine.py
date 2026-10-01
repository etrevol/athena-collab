"""Running a verification: its cases on the shared slots, then the analysis and the report.

    results/verify/<YYYYMMDD-HHMMSS>-<problem>-<profile>/
      verify.json    problem, profile, the cases and their dependencies
      status.json    the orchestrating process and whether it is still at work
      cases/<name>/  one ath run per case, in the usual format (no figures)
      REPORT.md      verdict per check, in Ukrainian; results.json for machines
"""

from __future__ import annotations

import datetime
import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import time

from .. import runs
from ..paths import Tree
from ..problem import Problem
from . import cases as cat

GROUPS = ["consistency", "equilibrium", "invariance", "symmetry", "convergence", "temporal",
          "sensitivity", "conservation", "viscous", "instability"]
TITLES = {"consistency": "Узгодженість C++ і моделі", "equilibrium": "Рівновага",
          "invariance": "Інваріантність", "symmetry": "Симетрія",
          "convergence": "Збіжність за сіткою", "temporal": "Збіжність за часом",
          "sensitivity": "Чутливість до чисельних параметрів", "conservation": "Збереження",
          "viscous": "В'язкість", "instability": "Нестійкість Папалоізу-Прінгла"}


def create(tree: Tree, problem: str, profile: str, only: list[str] | None = None,
           log=print) -> pathlib.Path:
    pr = Problem(tree, problem)
    decl = pr.spec.get("verify", {})
    plan = [c for c in cat.plan(decl, profile, lambda v: set(Problem(tree, problem, v).params)) if not only or c.group in only]
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    vdir = tree.verify_dir / f"{stamp}-{problem}-{profile}"
    (vdir / "cases").mkdir(parents=True)
    meta = {"id": vdir.name, "problem": problem, "profile": profile, "created": runs.now(),
            "cases": [{"name": c.name, "group": c.group, "after": c.after,
                       "restart_from": c.restart_from, "variant": c.variant} for c in plan]}
    (vdir / "verify.json").write_text(json.dumps(meta, indent=2) + "\n")
    for c in plan:
        try:
            runs.prepare(tree, problem, c.overrides, variant=c.variant, parent=vdir / "cases",
                         name=c.name, extra={"verify": vdir.name, "group": c.group, "figures": False},
                         log=log)
        except Exception as exc:                               # noqa: BLE001
            cdir = vdir / "cases" / c.name
            cdir.mkdir(parents=True, exist_ok=True)
            (cdir / "run.json").write_text(json.dumps({"id": c.name, "problem": problem,
                                                       "params": {}, "overrides": c.overrides}))
            runs.Run(cdir).set_status(status="failed", reason=f"could not prepare: {exc}"[:300])
    return vdir


def _state(vdir: pathlib.Path, **fields) -> dict:
    p = vdir / "status.json"
    st = json.loads(p.read_text()) if p.is_file() else {}
    st.update(fields)
    p.write_text(json.dumps(st, indent=2))
    return st


def stop(vdir: pathlib.Path) -> list[str]:
    """Stop the orchestrator first, so it starts nothing new, then every live case."""
    p = vdir / "status.json"
    pid = (json.loads(p.read_text()) if p.is_file() else {}).get("pid")
    if pid and pid != os.getpid() and runs._alive(pid):
        os.kill(pid, signal.SIGTERM)
    stopped = []
    for n, r in case_runs(vdir).items():
        s = r.status().get("status")
        if s == "running" and runs.stop(r):
            stopped.append(n)
        elif s == "queued":
            r.set_status(status="stopped", reason="verification stopped", ended=runs.now())
            stopped.append(n)
    _state(vdir, status="stopped", ended=runs.now())
    return stopped


def case_runs(vdir: pathlib.Path) -> dict:
    meta = json.loads((vdir / "verify.json").read_text())
    return {c["name"]: runs.Run(vdir / "cases" / c["name"]) for c in meta["cases"]}


def orchestrate(tree: Tree, vdir: pathlib.Path, progress=None, own_slots: int | None = None) -> None:
    """Run the cases. With own_slots the verification does not queue behind the shared
    pool: the quick profile's cases last seconds and gate a commit, so they may briefly
    oversubscribe the machine rather than wait hours behind a campaign."""
    meta = json.loads((vdir / "verify.json").read_text())
    by_name = {c["name"]: c for c in meta["cases"]}
    slots = int(own_slots or tree.config["slots"])
    _state(vdir, status="running", pid=os.getpid(), started=runs.now())
    while True:
        rs = case_runs(vdir)
        st = {n: r.status().get("status") for n, r in rs.items()}
        for n, r in rs.items():
            if st[n] == "running" and not r.is_live():
                r.set_status(status="killed", reason="supervisor disappeared", ended=runs.now())
                st[n] = "killed"
        ready = []
        for n, r in rs.items():
            if st[n] != "queued":
                continue
            deps = [st.get(a) for a in by_name[n]["after"]]
            if any(x in runs.FINISHED and x != "completed" for x in deps):
                r.set_status(status="stopped", reason="a case it depends on did not complete",
                             ended=runs.now())
                continue
            if all(x == "completed" for x in deps):
                ready.append(n)
        live = [n for n in rs if st[n] == "running"]
        if progress:
            progress(st)
        if not ready and not live:
            break
        free = slots - (len(live) if own_slots else runs.active_count(tree))
        ready.sort(key=lambda n: -_estimate(rs[n]))           # the longest must not start last
        for n in ready[:max(free, 0)]:
            src = by_name[n].get("restart_from")
            if src:
                dumps = sorted(p for p in rs[src[0]].data.glob("*.rst") if "final" not in p.name)
                if len(dumps) <= src[1]:
                    rs[n].set_status(status="failed", reason=f"{src[0]} wrote no restart dump {src[1]}")
                    continue
                target = rs[n].data / dumps[src[1]].name
                shutil.copy2(dumps[src[1]], target)
                # a continued run finds its history beside the dump and appends to it
                for h in rs[src[0]].data.glob("*.hst"):
                    shutil.copy2(h, rs[n].data / h.name)
                runs.launch(tree, rs[n], restart=str(target))
            else:
                runs.launch(tree, rs[n])
            time.sleep(0.5)
        time.sleep(2.0)


def _estimate(run) -> float:
    try:
        return float(run.spec().get("estimate", {}).get("seconds", 0.0))
    except (OSError, ValueError):
        return 0.0


def finish(tree: Tree, vdir: pathlib.Path) -> dict:
    meta = json.loads((vdir / "verify.json").read_text())
    pr = Problem(tree, meta["problem"])
    params = pr.defaults()
    ctx = {"problem": pr, "decl": pr.spec.get("verify", {}), "params": params,
           "derived": pr.derive(params)}
    rows = cat.analyse(ctx, case_runs(vdir), meta["profile"])
    order = {"FAIL": 0, "warn": 1, "no data": 2, "ok": 3, "info": 4}
    # a check that could not be made is not a pass
    graded = [r["status"] for r in rows if r["status"] in ("FAIL", "warn", "no data", "ok")]
    verdict = min(graded, key=order.get) if graded else "no data"
    result = {"id": vdir.name, "problem": meta["problem"], "profile": meta["profile"],
              "verdict": verdict, "rows": rows, "finished": runs.now()}
    (vdir / "results.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
    (vdir / "REPORT.md").write_text(report(result, vdir))
    return result


def report(result: dict, vdir: pathlib.Path) -> str:
    from ..report import MARK, fmt
    L = [f"# Верифікація {result['problem']}: {result['profile']}", "",
         f"**Вердикт:** {MARK.get(result['verdict'], result['verdict'])}  ",
         f"**Прогони:** [`cases/`](cases/), кожен зі своїм README  ", ""]
    for g in GROUPS:
        rows = [r for r in result["rows"] if r["group"] == g]
        if not rows:
            continue
        L += [f"## {TITLES.get(g, g)}", "", "| | перевірка | значення | деталі |", "|---|---|---|---|"]
        L += [f"| {MARK.get(r['status'], r['status'])} | {r['name']} | {fmt(r['value'])} | {r['detail']} |"
              for r in rows]
        L.append("")
    return "\n".join(L)


def launch_detached(tree: Tree, vdir: pathlib.Path) -> int:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tree.root / "tools" / "ath") + os.pathsep + env.get("PYTHONPATH", "")
    with open(vdir / "orchestrator.log", "a") as out:
        proc = subprocess.Popen([sys.executable, "-m", "ath", "_verify", str(vdir)], cwd=vdir,
                                stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True, env=env)
    return proc.pid


def run_detached(tree: Tree, vdir: pathlib.Path) -> None:
    orchestrate(tree, vdir)
    result = finish(tree, vdir)
    _state(vdir, status="done", ended=runs.now())
    from .. import notify
    if notify.enabled(tree):
        notify.send(f"ath verify: {result['problem']} {result['profile']}", f"verdict {result['verdict']}")
