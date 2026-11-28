"""ath - build, run, watch and judge Athena++ simulations.

Every command takes --json for machine-readable output. Parameters are given as
key=value: a problem parameter (alpha=0.01, orbits=50) or a raw input key
(time/cfl_number=0.3). `ath info <problem>` lists what exists.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys
import time

from . import __version__
from .athinput import parse_value
from .paths import NotInTree, Tree

EXIT_FAIL = 1


class Out:
    """Print for people, or collect for --json."""

    def __init__(self, as_json: bool):
        self.as_json = as_json
        self.data: dict = {}

    def say(self, *parts):
        if not self.as_json:
            print(*parts)

    def put(self, key, value):
        self.data[key] = value

    def table(self, rows: list[list], head: list[str]):
        if self.as_json:
            return
        cells = [[str(c) for c in r] for r in [head, *rows]]
        widths = [max(len(r[i]) for r in cells) for i in range(len(head))]
        for j, r in enumerate(cells):
            print("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip())
            if j == 0:
                print("  ".join("-" * w for w in widths))

    def done(self, code=0):
        if self.as_json:
            print(json.dumps(self.data, indent=2, default=str))
        return code


def overrides(pairs: list[str]) -> dict:
    out = {}
    for p in pairs:
        if "=" not in p:
            raise SystemExit(f"ath: '{p}' is not key=value")
        k, _, v = p.partition("=")
        out[k.strip()] = parse_value(v.strip())
    return out


def fmt_s(seconds) -> str:
    if seconds is None:
        return "-"
    s = int(seconds)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def mark(status: str) -> str:
    return {"ok": "ok", "warn": "warn", "FAIL": "FAIL", "info": "info"}.get(status, status)


# -- info, input, build ------------------------------------------------------------------

def cmd_info(tree, a, out):
    from .problem import Problem
    if not a.problem:
        rows = []
        for name in tree.problem_names():
            pr = Problem(tree, name)
            rows.append([name, pr.pgen_name, pr.title, ", ".join(pr.variants) or "-"])
        out.put("problems", rows)
        out.table(rows, ["problem", "pgen", "title", "variants"])
        return out.done()
    pr = Problem(tree, a.problem, a.variant)
    info = pr.pgen_info()
    p = pr.defaults()
    d = pr.derive(p)
    out.put("problem", pr.label)
    out.put("params", {k: vars(v) for k, v in pr.params.items()})
    out.put("reads", [vars(r) for r in info.reads])
    out.put("history", info.history)
    out.put("uov", info.uov)
    out.say(f"{pr.label}: {pr.title}")
    out.say(f"generator  {tree.rel(pr.pgen_path)}")
    out.say(f"configure  {' '.join(pr.configure_line(p))}")
    if pr.variants:
        out.say(f"variants   {', '.join(pr.variants)}")
    out.say("")
    for kind in ("physical", "numerical", "run", "build"):
        rows = [[k, v.default, v.unit, v.doc] for k, v in pr.params.items() if v.kind == kind]
        if rows:
            out.say(f"{kind} parameters")
            out.table(rows, ["name", "default", "unit", "meaning"])
            out.say("")
    out.say(f"what {pr.pgen_path.name} reads (block/name, C++ default, line)")
    rows = [[f"<{r.block}>/{r.name}", "required" if r.required else r.default, r.line]
            for r in info.reads]
    out.table(rows, ["parameter", "default in C++", "line"])
    out.say("")
    out.say(f"history columns   built-in + {', '.join(info.history) or 'none'}")
    out.say(f"uov fields        {', '.join(info.uov) or 'none'}")
    # defaults that disagree between the model and the C++ fallbacks
    inp = pr.render(p, d)
    findings = pr.validate(inp)
    if findings:
        out.say("")
        out.say("input vs generator")
        for s, n, detail in findings:
            out.say(f"  {s:4}  {n}: {detail}")
    silent = [r for r in info.reads if r.default is not None and r.name in p
              and _num(r.default) is not None and _num(r.default) != _num(p[r.name])]
    if silent:
        out.say("")
        out.say("C++ fallbacks that differ from the model default (ath always writes the value,")
        out.say("so these matter only for an input written by hand without the key)")
        for r in silent:
            out.say(f"  <{r.block}>/{r.name}: C++ {r.default}, model {p[r.name]}")
    out.say("")
    for line in getattr(pr.model, "summary", lambda p, d: [])(p, d):
        out.say(line)
    return out.done()


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _resolve_problem(tree, a):
    from .problem import Problem
    pr = Problem(tree, a.problem, getattr(a, "variant", None))
    params, raw = pr.resolve(overrides(a.set))
    d = pr.derive(params)
    return pr, params, raw, d


def cmd_input(tree, a, out):
    pr, params, raw, d = _resolve_problem(tree, a)
    inp = pr.render(params, d, raw)
    checks = pr.checks(params, d) + pr.validate(inp)
    target = a.output
    if a.default:
        target = tree.root / "inputs" / "hydro" / f"athinput.{pr.name}"
    if target:
        inp.write(target)
        out.say(f"wrote {tree.rel(target)}")
    else:
        sys.stdout.write(inp.render()) if not out.as_json else None
    bad = [c for c in checks if c[0] != "ok"]
    for s, n, detail in bad:
        print(f"  {s:4}  {n}: {detail}", file=sys.stderr)
    out.put("checks", checks)
    return out.done(EXIT_FAIL if any(c[0] == "FAIL" for c in checks) else 0)


def cmd_build(tree, a, out):
    from . import build
    pr, params, raw, d = _resolve_problem(tree, a)
    rec = build.build(tree, pr.pgen_name, pr.configure_line(params), log=out.say)
    out.put("build", rec)
    out.say(f"binary {tree.rel(rec['binary'])}")
    return out.done()


def cmd_builds(tree, a, out):
    from . import build
    recs = build.list_builds(tree)
    out.put("builds", recs)
    rows = [[pathlib.Path(r["binary"]).parent.name, " ".join(r["configure"]), r["built"],
             r["git"]["commit"][:10] + ("+" if r["git"]["dirty"] else "")] for r in recs]
    out.table(rows, ["binary", "configure", "built", "commit"])
    return out.done()


# -- run -------------------------------------------------------------------------------------

def cmd_run(tree, a, out):
    from . import disk, runs
    pr, params, raw, d = _resolve_problem(tree, a)
    inp = pr.render(params, d, raw)
    checks = pr.checks(params, d) + pr.validate(inp)
    est = pr.cost(params, d)
    out.put("checks", checks)
    out.put("estimate", est)
    for s, n, detail in checks:
        if s != "ok" or a.dry_run:
            out.say(f"  {s:4}  {n}: {detail}")
    if est:
        out.say(f"estimate: {est.get('cycles', 0):.3g} cycles, ~{fmt_s(est.get('seconds'))} "
                f"alone, {disk.human(est.get('bytes', 0))} of output")
    if a.dry_run:
        return out.done(EXIT_FAIL if any(c[0] == "FAIL" for c in checks) else 0)
    disk.require(tree, est.get("bytes", 0))
    from .vis import record
    figs = record(pr, a.figures, a.style)
    run = runs.prepare(tree, a.problem, overrides(a.set), tag=a.tag or "", variant=a.variant,
                       force=a.force, log=out.say, extra={"figures": figs})
    runs.launch(tree, run)
    out.put("run", run.id)
    out.put("dir", str(run.dir))
    out.say(f"started {run.id}")
    out.say(f"  {tree.rel(run.dir)}")
    out.say(f"  ath status        watch it;  ath show {run.id}  when it ends")
    if a.wait:
        return _wait(tree, [run], out)
    return out.done()


def _wait(tree, run_list, out):
    last = ""
    while True:
        # the supervisor writes health.json, figures and README after the run ends
        if all(not r.is_live() and r.status().get("status") != "queued" for r in run_list):
            break
        if not out.as_json and len(run_list) == 1:
            pg = run_list[0].progress()
            unit = "orbits" if run_list[0].spec().get("time_unit_name", "orbit") == "orbit" else "t"
            line = (f"\r  {100 * (pg.get('fraction') or 0):5.1f}%  {pg.get('orbits', 0):7.2f} {unit}"
                    f"  dt {pg.get('dt', 0):.3g}  ETA {fmt_s(pg.get('eta_s'))}   ")
            if line != last:
                print(line, end="", flush=True)
                last = line
        time.sleep(3)
    if not out.as_json:
        print()
    for r in run_list:
        st = r.status()
        h = json.loads((r.dir / "health.json").read_text()) if (r.dir / "health.json").is_file() else {}
        out.say(f"{r.id}: {st.get('status')} ({st.get('reason')}), verdict {h.get('verdict', '-')}")
        out.say(f"  README {tree.rel(r.dir / 'README.md')}")
    return out.done()


def cmd_status(tree, a, out):
    from . import registry, runs, sweep
    while True:
        rows, data = [], []
        for e in registry.entries(tree):
            st = e.run.status()
            s = st.get("status")
            if s not in ("running", "queued") and not a.all:
                continue
            live = e.run.is_live()
            pg = e.run.progress()
            dt_drop = (pg["dt0"] / pg["dt"]) if pg.get("dt0") and pg.get("dt") else None
            spec = e.run.spec()
            parent = spec.get("sweep") or spec.get("verify")
            row = [f"{parent}/{e.id}" if parent else e.id,
                   s if (live or s != "running") else "lost",
                   f"{100 * pg['fraction']:.1f}%" if pg.get("fraction") is not None else "-",
                   f"{pg['orbits']:.2f}" if pg.get("orbits") is not None else "-",
                   f"{dt_drop:.1f}x" if dt_drop else "-",
                   f"{pg['cycles_per_time'] * spec.get('time_unit', 1):.3g}"
                   if pg.get("cycles_per_time") else "-",
                   fmt_s(pg.get("eta_s"))]
            rows.append(row)
            data.append({"id": e.id, "status": row[1], "progress": pg})
        sweeps = []
        if tree.sweeps_dir.is_dir():
            for sd in sorted(tree.sweeps_dir.iterdir()):
                if not sweep.is_sweep(sd):
                    continue
                stt = sweep.state(sd)
                if stt.get("status") == "running" or a.all:
                    alive = runs._alive(stt.get("scheduler_pid") or 0)
                    ents = sweep.collect(sd)
                    counts = {}
                    for x in ents:
                        counts[x["status"]] = counts.get(x["status"], 0) + 1
                    sweeps.append([sd.name, stt.get("status") if alive or stt.get("status") != "running"
                                   else "scheduler lost",
                                   " ".join(f"{k}:{v}" for k, v in sorted(counts.items()))])
        out.put("runs", data)
        out.put("sweeps", sweeps)
        if a.watch and not out.as_json:
            print("\033[2J\033[H", end="")
            print(time.strftime("%H:%M:%S"), f"  active slots {runs.active_count(tree)}/{tree.config['slots']}")
        if rows:
            out.table(rows, ["run", "status", "done", "t (orbits)", "dt drop", "cycles/orbit", "ETA"])
        elif not out.as_json:
            print("no active runs" if not a.all else "no runs")
        if sweeps:
            out.say("")
            out.table(sweeps, ["sweep", "state", "runs"])
        if not a.watch or out.as_json:
            break
        time.sleep(a.watch)
    return out.done()


def cmd_ls(tree, a, out):
    from . import registry
    filters = overrides(a.filters)
    if a.problem:
        filters["problem"] = a.problem
    ents = [e for e in registry.entries(tree, legacy=a.legacy) if e.matches(filters)]
    if a.limit:
        ents = ents[-a.limit:]
    show = a.show.split(",") if a.show else [k for k in filters if k not in ("status", "problem")]
    rows = []
    for e in ents:
        p = e.params()
        rows.append([tree.rel(e.path), e.spec().get("problem") or "-", e.status(), e.verdict() or "-",
                     *[p.get(k, "-") for k in show]])
    out.put("runs", [{"path": str(e.path), "status": e.status(), "verdict": e.verdict(),
                      "params": e.params(), "legacy": e.legacy} for e in ents])
    out.table(rows, ["run", "problem", "status", "verdict", *show])
    if not out.as_json:
        print(f"\n{len(rows)} run(s)" + ("" if a.legacy else "; --legacy includes runs made before ath"))
    return out.done()


def _target(tree, ref):
    """A run or a sweep, by reference."""
    from . import registry, sweep
    if ref in ("last", "latest"):
        return "run", registry.resolve(tree, ref)
    if ref == "last-sweep":
        return "sweep", sweep.resolve(tree, "last")
    try:
        return "sweep", sweep.resolve(tree, ref)
    except LookupError:
        pass
    return "run", registry.resolve(tree, ref)


def cmd_show(tree, a, out):
    from . import disk, report
    kind, t = _target(tree, a.ref)
    if kind == "sweep":
        from . import sweep
        ents = sweep.collect(t)
        out.put("sweep", t.name)
        out.put("runs", ents)
        out.say(f"{t.name}   ({sweep.state(t).get('status', '?')})")
        out.say(f"  {tree.rel(t)}")
        rows = [[e["name"], e["status"], e.get("verdict", "-"), e.get("duration", "-")] for e in ents]
        out.table(rows, ["run", "status", "verdict", "duration"])
        return out.done()
    run = t
    spec, st, pg = run.spec(), run.status(), run.progress()
    h = json.loads((run.dir / "health.json").read_text()) if (run.dir / "health.json").is_file() else None
    out.put("spec", spec)
    out.put("status", st)
    out.put("progress", pg)
    out.put("health", h)
    try:
        pr = run.problem(tree)
        diff = report.changed(spec, pr)
    except Exception:                                          # noqa: BLE001
        diff = spec.get("overrides", {})
    out.say(f"{run.id}")
    out.say(f"  {tree.rel(run.dir)}")
    out.say(f"  problem   {spec['problem']}" + (f" ({spec['variant']})" if spec.get("variant") else ""))
    out.say(f"  changed   {', '.join(f'{k}={v}' for k, v in diff.items()) or 'nothing (defaults)'}")
    out.say(f"  status    {st.get('status')}  {st.get('reason') or ''}")
    if pg.get("time") is not None:
        out.say(f"  progress  {pg.get('orbits', 0):.2f} orbits of {spec['tlim'] / spec['time_unit']:.2f}, "
                f"cycle {pg.get('cycle')}, dt {pg.get('dt'):.3g}")
    size = sum(f.stat().st_size for f in run.data.glob("*") if f.is_file())
    out.say(f"  data      {disk.human(size)}")
    b, src = spec.get("build", {}), spec.get("source", {})
    g = b.get("git", {})
    out.say(f"  build     {pathlib.Path(b.get('binary', '?')).parent.name}, commit {g.get('commit', '?')[:10]}"
            f"{' + uncommitted changes' if g.get('dirty') else ''}, {' '.join(b.get('configure', []))}")
    if src:
        kept = "source/ keeps the generator, the problem plugin" + (" and the uncommitted diff" if src.get("uncommitted") else "")
        out.say(f"  source    {src.get('pgen')} {src.get('pgen_sha1', '')[:10]}; {kept}")
    if spec.get("exact") or spec.get("rerun_of"):
        out.say(f"  rerun of  {spec.get('rerun_of')}" + (" (exact: same binary, same input)" if spec.get("exact") else ""))
    figs = spec.get("figures")
    if isinstance(figs, dict):
        out.say(f"  figures   preset {figs.get('preset')}" + (f", style {figs['style']}" if figs.get("style") else ""))
    if spec.get("note"):
        out.say(f"  note      {spec['note']}")
    if h:
        out.say(f"  verdict   {h['verdict']}")
        for c in h["checks"]:
            out.say(f"    {mark(c['status']):7} {c['name']}: {c['detail']}")
    return out.done()


def cmd_check(tree, a, out):
    from . import health, report, sweep
    kind, t = _target(tree, a.ref)
    targets = [r for _, r in sweep.run_objects(t)] if kind == "sweep" else [t]
    code = 0
    results = {}
    for run in targets:
        h = health.check(tree, run)
        (run.dir / "README.md").write_text(report.run_readme(tree, run, h))
        results[run.id] = h
        out.say(f"{run.id}: {h['verdict']}")
        for c in h["checks"]:
            v = c["value"]
            vs = f"{v:.4g}" if isinstance(v, float) else str(v)
            out.say(f"  {mark(c['status']):7} {c['name']:<20} {vs:<12} {c['detail']}")
        if h["verdict"] == "FAIL":
            code = EXIT_FAIL
    if kind == "sweep":
        sweep.finalize(tree, t)
    out.put("results", results)
    return out.done(code)


def cmd_vis(tree, a, out):
    from .vis import cli as vcli
    return vcli.run(tree, a, out)


def cmd_report(tree, a, out):
    from . import health, report, sweep
    kind, t = _target(tree, a.ref)
    if kind == "sweep":
        sweep.finalize(tree, t)
        out.say(tree.rel(t / "REPORT.md"))
    else:
        h = health.check(tree, t)
        (t.dir / "README.md").write_text(report.run_readme(tree, t, h))
        out.say(tree.rel(t.dir / "README.md"))
    return out.done()


def cmd_compare(tree, a, out):
    from . import hst, registry
    from .athinput import AthInput
    runs_ = [registry.resolve(tree, r) for r in a.refs]
    base = AthInput.read(runs_[0].dir / "athinput").as_dict()
    diffs = []
    for r in runs_[1:]:
        other = AthInput.read(r.dir / "athinput").as_dict()
        for block in sorted(set(base) | set(other)):
            for k in sorted(set(base.get(block, {})) | set(other.get(block, {}))):
                va, vb = base.get(block, {}).get(k), other.get(block, {}).get(k)
                if va != vb:
                    diffs.append([f"<{block}>/{k}", va, vb, r.id])
    out.say("build and generator")
    brows = []
    for r in runs_:
        sp = r.spec()
        b, src = sp.get("build", {}), sp.get("source", {})
        brows.append([r.id[:40], pathlib.Path(b.get("binary", "?")).parent.name,
                      b.get("git", {}).get("commit", "?")[:10] + ("+" if b.get("git", {}).get("dirty") else ""),
                      (b.get("pgen_sha1") or "?")[:10], (src.get("problem_sha1") or "-")[:10]])
    out.table(brows, ["run", "binary", "commit", "pgen sha1", "plugin sha1"])
    out.put("builds", brows)
    gens = [r.dir / "source" / r.spec().get("source", {}).get("pgen", "-") for r in runs_]
    if len(runs_) == 2 and all(p.is_file() for p in gens) and gens[0].read_bytes() != gens[1].read_bytes():
        import difflib
        diff = list(difflib.unified_diff(gens[0].read_text().splitlines(), gens[1].read_text().splitlines(),
                                         runs_[0].id, runs_[1].id, lineterm="", n=2))
        out.say(f"  the generators differ in {sum(1 for l in diff if l[:1] in '+-' and l[:3] not in ('+++', '---'))} lines:")
        for line in diff[:60]:
            out.say("    " + line)
        out.put("pgen_diff", diff)
    elif brows and len({r[1] for r in brows}) == 1:
        out.say("  the same binary")
    out.say("input differences (first run against each other)")
    out.table(diffs, ["key", runs_[0].id[:40], "other", "run"]) if diffs else out.say("  none")
    out.put("input_diff", diffs)
    # bitwise comparison of the history files over their common rows
    h0 = hst.read(hst.find(runs_[0].data)) if hst.find(runs_[0].data) else None
    for r in runs_[1:]:
        h1 = hst.read(hst.find(r.data)) if hst.find(r.data) else None
        if h0 is None or h1 is None:
            continue
        n = min(len(h0["time"]), len(h1["time"]))
        worst_col, worst = None, 0.0
        for c in h0:
            if c in h1:
                import numpy as np
                a0, a1 = h0[c][:n], h1[c][:n]
                scale = np.maximum(np.abs(a0), 1e-300)
                d = float(np.max(np.abs(a0 - a1) / scale)) if n else 0.0
                if d > worst:
                    worst, worst_col = d, c
        verdict = "bitwise identical" if worst == 0.0 else f"max relative difference {worst:.3g} in {worst_col}"
        out.say(f"history {runs_[0].id} vs {r.id}: {verdict} over {n} rows")
        out.put(f"hst_vs_{r.id}", {"rows": n, "max_rel": worst, "column": worst_col})
    target = tree.results / "analysis" / ("compare-" + "-vs-".join(r.id[:24] for r in runs_)) / "history.png"
    from .vis.plots import compare_history
    path = compare_history(runs_, target)
    if path:
        out.say(f"figure {tree.rel(path)}")
        out.put("figure", str(path))
    return out.done()


def cmd_path(tree, a, out):
    kind, t = _target(tree, a.ref)
    base = t if kind == "sweep" else t.dir
    if a.readme:
        base = base / ("REPORT.md" if kind == "sweep" else "README.md")
    elif a.figure:
        base = (base / "figs" / "summary.png") if kind == "run" else (base / "GALLERY.md")
    out.put("path", str(base))
    if not out.as_json:
        print(base)
    return out.done()


def cmd_stop(tree, a, out):
    from . import runs, sweep
    if (pathlib.Path(a.ref) / "verify.json").is_file():
        from .verify import engine
        stopped = engine.stop(pathlib.Path(a.ref).resolve())
        out.say("stopped: " + (", ".join(stopped) or "nothing was running"))
        out.put("stopped", stopped)
        return out.done()
    kind, t = _target(tree, a.ref)
    if kind == "sweep":
        stopped = sweep.stop(t)
    else:
        stopped = [t.id] if runs.stop(t) else []
    out.say("stopped: " + (", ".join(stopped) or "nothing was running"))
    out.put("stopped", stopped)
    return out.done()


def cmd_resume(tree, a, out):
    from . import runs, sweep
    kind, t = _target(tree, a.ref)
    if kind == "sweep":
        requeued = sweep.resume(tree, t, include_collapsed=a.collapsed)
        out.say(f"requeued: {', '.join(requeued) or 'nothing'}; scheduler relaunched")
        out.put("requeued", requeued)
    else:
        runs.resume(tree, t, from_scratch=a.from_scratch)
        out.say(f"resumed {t.id}")
    return out.done()


def cmd_rerun(tree, a, out):
    from . import registry, runs
    old = registry.resolve(tree, a.ref)
    spec = old.spec()
    if a.exact:
        if a.set:
            raise ValueError("--exact repeats the run as it was; changes need a plain rerun")
        run = runs.prepare_exact(tree, old, tag=a.tag or "")
        runs.launch(tree, run)
        out.say(f"started {run.id}: the binary and input of {old.id}, unchanged")
    else:
        ov = {**spec.get("overrides", {}), **overrides(a.set)}
        figs = spec.get("figures")
        if a.figures or a.style or not isinstance(figs, dict):
            from .vis import record
            figs = record(old.problem(tree), a.figures, a.style)
        run = runs.prepare(tree, spec["problem"], ov, tag=a.tag or f"rerun-{spec.get('name') or ''}".rstrip("-"),
                           variant=spec.get("variant"), log=out.say, extra={"figures": figs, "rerun_of": old.id})
        same = run.spec()["build"]["binary"] == spec["build"]["binary"]
        runs.launch(tree, run)
        out.say(f"started {run.id} with {'the same binary' if same else 'a rebuilt binary (sources changed)'}")
    out.put("run", run.id)
    out.put("dir", str(run.dir))
    return out.done()


def cmd_rm(tree, a, out):
    """Delete runs or sweeps; never one that is still going."""
    from . import disk, registry, sweep
    targets = []
    for ref in a.refs:
        vdir = _verify_dir(tree, ref)
        if vdir is not None:
            from .runs import Run
            if any(Run(c).is_live() for c in (vdir / "cases").iterdir() if (c / "run.json").is_file()):
                raise ValueError(f"{vdir.name} is running; ath stop {vdir.name} first")
            targets.append((vdir.name, vdir))
            continue
        kind, t = _target(tree, ref)
        if kind == "sweep":
            live = [r for _, r in sweep.run_objects(t) if r.is_live()]
            if live or sweep.state(t).get("status") == "running":
                raise ValueError(f"{t.name} is running; ath stop {t.name} first")
            targets.append((t.name, t))
        else:
            if t.is_live():
                raise ValueError(f"{t.id} is running; ath stop {t.id} first")
            targets.append((t.id, t.dir))
    size = sum(f.stat().st_size for _, d in targets for f in pathlib.Path(d).rglob("*") if f.is_file())
    for name, d in targets:
        out.say(f"  {name}  ({tree.rel(d)})")
    if not a.yes:
        if out.as_json or not sys.stdin.isatty():
            raise ValueError(f"would delete {len(targets)} ({disk.human(size)}); --yes deletes")
        if input(f"delete {len(targets)}, {disk.human(size)}? [y/N] ").strip().lower() not in ("y", "yes"):
            return out.done(EXIT_FAIL)
    for _, d in targets:
        if not str(pathlib.Path(d).resolve()).startswith(str(tree.results.resolve())):
            raise ValueError(f"{d} is not under {tree.results}; refusing")
        shutil.rmtree(d)
    out.say(f"deleted {len(targets)}, {disk.human(size)} freed")
    out.put("deleted", [n for n, _ in targets])
    return out.done()


def _verify_dir(tree, ref):
    """A verification session by path or by its whole name, else None; a fragment could
    name a run as well, and rm must not guess."""
    p = pathlib.Path(ref).expanduser()
    if (p / "verify.json").is_file():
        return p.resolve()
    d = tree.verify_dir / ref
    return d if (d / "verify.json").is_file() else None


def cmd_note(tree, a, out):
    """A line of your own on a run: why it exists, what it showed. Kept in run.json."""
    from . import registry, runs
    run = registry.resolve(tree, a.ref)
    spec = run.spec()
    if a.text:
        text = " ".join(a.text)
        spec["note"] = text if not a.append or not spec.get("note") else f"{spec['note']}\n{text}"
        runs._write_json(run.dir / "run.json", spec)
        out.say(f"{run.id}: noted")
    elif a.clear:
        spec.pop("note", None)
        runs._write_json(run.dir / "run.json", spec)
        out.say(f"{run.id}: note removed")
    else:
        out.say(spec.get("note") or "(no note)")
    out.put("note", spec.get("note"))
    return out.done()


def cmd_jobs(tree, a, out):
    """Figure sets and movies being drawn, and the ones that just ended."""
    from . import jobs
    if a.action == "stop":
        stopped = jobs.stop(tree, a.ref or "all")
        for j in stopped:
            out.say(f"stopping {j['id']}  ({j['title']}, {j.get('run') or '-'})")
        if not stopped:
            out.say("nothing to stop")
        out.put("stopped", [j["id"] for j in stopped])
        return out.done()
    recs = jobs.entries(tree, everything=a.all)
    out.put("jobs", recs)
    rows = [[j["id"], j["status"], j["title"], j.get("run") or "-",
             f"{j['done']}/{j['total'] or '?'} {j['unit']}", j.get("detail") or ""] for j in recs]
    out.table(rows, ["job", "status", "what", "run", "progress", "now"]) if rows else out.say("no jobs")
    return out.done()


def cmd_presets(tree, a, out):
    from .vis import cli as vcli
    return vcli.presets_cmd(tree, a, out)


def cmd_sweep(tree, a, out):
    from . import disk, sweep
    plan_path = pathlib.Path(a.plan)
    from .paths import load_toml
    plan = load_toml(plan_path)
    rows = sweep.assess(tree, plan)
    table, total_b, total_s = [], 0, 0
    for r in rows:
        est = r["estimate"]
        bad = [f"{s} {n}" for s, n, _ in r["checks"] if s != "ok"]
        total_b += est.get("bytes", 0)
        total_s += est.get("seconds", 0)
        table.append([r["name"], r.get("variant") or "-", fmt_s(est.get("seconds")),
                      disk.human(est.get("bytes", 0)), r["error"] or ("; ".join(bad) or "ok")])
    out.table(table, ["run", "variant", "time alone", "output", "checks"])
    slots = int(plan.get("options", {}).get("slots") or tree.config["slots"])
    out.say(f"\n{len(rows)} runs, {disk.human(total_b)} of output, {fmt_s(total_s)} of single-process time "
            f"(~{fmt_s(total_s * 1.8 / min(slots, max(len(rows), 1)))} on {slots} slots)")
    out.put("runs", [{k: v for k, v in r.items() if k != "params"} for r in rows])
    if a.dry_run:
        return out.done(EXIT_FAIL if any(r["error"] or any(c[0] == "FAIL" for c in r["checks"])
                                         for r in rows) else 0)
    sdir = sweep.create(tree, plan_path, log=out.say)
    pid = sweep.launch_scheduler(tree, sdir)
    out.say(f"\nstarted {sdir.name} (scheduler pid {pid})")
    out.say(f"  {tree.rel(sdir)}")
    out.say(f"  ath status   watch it;   {tree.rel(sdir / 'REPORT.md')}   when it ends")
    out.put("sweep", sdir.name)
    out.put("dir", str(sdir))
    return out.done()


def cmd_prune(tree, a, out):
    from . import prune
    kind, t = _target(tree, a.ref)
    from . import sweep
    targets = [r for _, r in sweep.run_objects(t)] if kind == "sweep" else [t]
    plan = prune.plan(targets, keep=a.keep)
    for item in plan:
        out.say(f"{item['run']}: {len(item['delete'])} files, {prune.human(item['bytes'])}")
    total = sum(i["bytes"] for i in plan)
    out.put("plan", plan)
    if a.apply:
        prune.apply(plan)
        out.say(f"freed {prune.human(total)}")
    else:
        out.say(f"would free {prune.human(total)}; --apply deletes (history, inputs, figures, "
                f"README and the last restart dump are always kept)")
    return out.done()


def cmd_doctor(tree, a, out):
    from . import disk, runs
    rows = []

    def add(ok, name, detail):
        rows.append(["ok" if ok is True else ("warn" if ok is None else "FAIL"), name, detail])

    add(sys.version_info >= (3, 10), "python", sys.version.split()[0])
    for mod in ("numpy", "matplotlib"):
        try:
            __import__(mod)
            add(True, mod, "importable")
        except ImportError:
            add(False, mod, "missing")
    for exe in ("g++", "make", "rsync"):
        add(bool(shutil.which(exe)), exe, shutil.which(exe) or "not found")
    add(bool(shutil.which("ccache")) or None, "ccache", shutil.which("ccache") or "not found (builds slower)")
    add(bool(shutil.which("ffmpeg")) or None, "ffmpeg", shutil.which("ffmpeg") or "not found (no movies)")
    f = disk.free(tree)
    host = tree.config.get("host_disk")
    if host:
        gb = f.get("host", 0) / disk.GB
        add(True if gb > 20 else (None if gb > tree.config["min_free_gb"] else False),
            "host disk", f"{host}: {gb:.1f} GB free")
    else:
        add(None, "host disk", "unknown: run `ath setup` to detect the drive that holds ext4.vhdx")
    for name in ("AGENTS.md", "CLAUDE.md", ".agents"):
        p = tree.root / name
        add(p.exists() or None, name, "linked" if p.exists() else "missing: run ~/athena-agents/install")
    fml = tree.config.get("formulary")
    add(bool(fml and pathlib.Path(fml).is_dir()) or None, "formulary", fml or "not configured")
    add(bool(tree.config.get("athenapp")) or None, "athenapp", tree.config.get("athenapp") or "not configured (optional)")
    dispatcher = pathlib.Path.home() / ".local" / "bin" / "ath"
    add(dispatcher.exists() or None, "ath on PATH", str(dispatcher) if dispatcher.exists() else "run ./ath setup")
    ext = tree.root / "tools" / "vscode-ath" / "package.json"
    if ext.is_file():
        want = json.loads(ext.read_text())["version"]
        have = sorted(p.name.rsplit("-", 1)[-1] for p in (pathlib.Path.home() / ".vscode-server" / "extensions")
                      .glob("etrevol.athena-workbench-*"))
        add(True if want in have else None, "VS Code extension",
            f"{want} installed" if want in have else
            f"{'has ' + have[-1] if have else 'not installed'}: tools/vscode-ath/install")
    from .problem import default_inputs
    for name, state, detail in default_inputs(tree):
        add(True if state == "current" else None, f"input {name}", f"{state}: {detail}")
    add(True, "active runs", f"{runs.active_count(tree)} of {tree.config['slots']} slots")
    out.table(rows, ["", "check", "detail"])
    out.put("checks", rows)
    return out.done(EXIT_FAIL if any(r[0] == "FAIL" for r in rows) else 0)


def cmd_setup(tree, a, out):
    from . import disk, setup
    cfg_path = tree.state / "config.toml"
    host = tree.config.get("host_disk") or disk.detect_host_disk()
    setup.write_user_config({"host_disk": host} if host else {})
    out.say(f"host disk: {host or 'unknown'}")
    out.say(setup.install_dispatcher())
    for line in setup.install_hooks(tree):
        out.say(line)
    out.say(f"local config: {cfg_path} (optional; ~/.config/ath/config.toml holds the rest)")
    return out.done()


# -- later phases, loaded on demand ---------------------------------------------------------

def cmd_theory(tree, a, out):
    from . import theory_cmd
    return theory_cmd.run(tree, a, out)


def cmd_verify(tree, a, out):
    from .verify import cli as vcli
    return vcli.run(tree, a, out)


def cmd_study(tree, a, out):
    from . import study
    return study.cli(tree, a, out)


def cmd_variant(tree, a, out):
    from . import variant
    return variant.cli(tree, a, out)


def cmd_new(tree, a, out):
    from . import scaffold
    return scaffold.cli(tree, a, out)


def cmd_explain(tree, a, out):
    from . import athenapp_bridge
    return athenapp_bridge.explain(tree, a, out)


def cmd_lint(tree, a, out):
    from . import lint
    return lint.cli(tree, a, out)


def cmd_keys(tree, a, out):
    from . import keys
    return keys.cli(tree, a, out)


def cmd_supervise(tree, a, out):
    from . import runs
    runs.supervise(tree, runs.Run(a.dir), restart=a.restart)
    return 0


def cmd_schedule(tree, a, out):
    from . import sweep
    sweep.schedule(tree, pathlib.Path(a.dir))
    return 0


def cmd_verify_detached(tree, a, out):
    from .verify import cli as vcli
    return vcli.main_detached(tree, a.dir)


def cmd_hook(tree, a, out):
    from . import hooks
    return hooks.run(tree, a.name, a.args)


# -- argument parsing --------------------------------------------------------------------

def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="ath", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"ath {__version__}")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    sub = ap.add_subparsers(dest="cmd", metavar="COMMAND")

    def add(name, fn, help_, **kw):
        p = sub.add_parser(name, help=help_, description=help_, **kw)
        p.set_defaults(fn=fn)
        p.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
        return p

    def problem_args(p, optional=False):
        p.add_argument("problem", nargs="?" if optional else None)
        p.add_argument("set", nargs="*", metavar="key=value")
        p.add_argument("--variant", "-v")

    p = add("info", cmd_info, "what a problem is: parameters, what its generator reads, outputs")
    p.add_argument("problem", nargs="?")
    p.add_argument("--variant", "-v")
    p = add("input", cmd_input, "render the input file for a problem and parameters")
    problem_args(p)
    p.add_argument("-o", "--output")
    p.add_argument("--default", action="store_true", help="write inputs/hydro/athinput.<problem>")
    p = add("build", cmd_build, "build the binary a problem needs (cached)")
    problem_args(p)
    add("builds", cmd_builds, "list the cached binaries")
    p = add("run", cmd_run, "check, build and start one run in the background")
    problem_args(p)
    p.add_argument("--tag", "-t", help="a few words for the run's name")
    p.add_argument("--dry-run", "-n", action="store_true", help="checks and estimate only")
    p.add_argument("--wait", "-w", action="store_true", help="stay attached until it ends")
    p.add_argument("--force", action="store_true", help="run despite failed checks")
    p.add_argument("--figures", "-F", help="what to draw when it ends: a preset (ath presets), a list of "
                                           "kinds (history,map), or none; default: your default preset")
    p.add_argument("--style", help="screen | paper | talk | a saved style")
    p = add("sweep", cmd_sweep, "start a campaign from a plan.toml")
    p.add_argument("plan")
    p.add_argument("--dry-run", "-n", action="store_true", help="table of runs, cost and checks only")
    p = add("status", cmd_status, "what is running now")
    p.add_argument("--all", "-a", action="store_true", help="include finished runs and sweeps")
    p.add_argument("--watch", type=float, nargs="?", const=10.0, help="refresh every N seconds")
    p = add("ls", cmd_ls, "find runs by parameter, e.g. ath ls alpha=0.01 status=completed")
    p.add_argument("filters", nargs="*", metavar="key=value")
    p.add_argument("--problem", "-p")
    p.add_argument("--legacy", action="store_true", help="include runs made before ath")
    p.add_argument("--show", help="comma-separated parameters to show as columns")
    p.add_argument("--limit", type=int)
    for name, fn, help_ in (("show", cmd_show, "one run or sweep: what, where, how it went"),
                            ("check", cmd_check, "health verdict of a run or of every run in a sweep"),
                            ("report", cmd_report, "regenerate README.md / REPORT.md")):
        p = add(name, fn, help_)
        p.add_argument("ref", help="run or sweep: id, fragment, path, 'last' (newest run) "
                                   "or 'last-sweep'")
    p = add("vis", cmd_vis, "figures and movies: the standard set, or a map, profile, space-time, "
                            "history, modes or forces figure, for 1D/2D/3D and any coordinates")
    from .vis.cli import add_arguments as _vis_args
    _vis_args(p)
    p = add("compare", cmd_compare, "input differences, history overlay, bitwise check")
    p.add_argument("refs", nargs="+")
    p = add("path", cmd_path, "print where a run or sweep is (for scripts and editors)")
    p.add_argument("ref")
    p.add_argument("--readme", action="store_true", help="its README.md / REPORT.md")
    p.add_argument("--figure", action="store_true", help="its summary figure / gallery")
    p = add("stop", cmd_stop, "stop a run or a whole sweep (gracefully)")
    p.add_argument("ref")
    p = add("resume", cmd_resume, "continue a run from its newest restart dump, or requeue a sweep")
    p.add_argument("ref")
    p.add_argument("--from-scratch", action="store_true", help="rerun from t = 0 if there is no dump")
    p.add_argument("--collapsed", action="store_true", help="sweeps: also requeue collapsed runs")
    p = add("rerun", cmd_rerun, "start a new run with the parameters of an old one")
    p.add_argument("ref")
    p.add_argument("set", nargs="*", metavar="key=value", help="changes on top")
    p.add_argument("--tag", "-t")
    p.add_argument("--exact", action="store_true", help="the old binary and input, unchanged (no rebuild)")
    p.add_argument("--figures", "-F", help="what to draw when it ends (default: what the old run drew)")
    p.add_argument("--style")
    p = add("rm", cmd_rm, "delete runs or sweeps (asks first; --yes does not)")
    p.add_argument("refs", nargs="+")
    p.add_argument("--yes", "-y", action="store_true")
    p = add("note", cmd_note, "read or write a note on a run")
    p.add_argument("ref")
    p.add_argument("text", nargs="*")
    p.add_argument("--append", "-a", action="store_true", help="add a line instead of replacing")
    p.add_argument("--clear", action="store_true")
    p = add("jobs", cmd_jobs, "figure sets and movies being drawn; ath jobs stop <id|all>")
    p.add_argument("action", nargs="?", choices=["list", "stop"], default="list")
    p.add_argument("ref", nargs="?")
    p.add_argument("--all", "-a", action="store_true", help="include those that ended more than an hour ago")
    p = add("presets", cmd_presets, "figure styles and presets: list, style, preset, default, rm, path")
    from .vis.cli import add_presets_arguments as _presets_args
    _presets_args(p)
    p = add("prune", cmd_prune, "free disk: drop snapshots of finished runs, keep what matters")
    p.add_argument("ref")
    p.add_argument("--keep", type=int, default=3, help="snapshots to keep, evenly spaced")
    p.add_argument("--apply", action="store_true")
    add("doctor", cmd_doctor, "check the environment, the disk and the links")
    add("setup", cmd_setup, "once per machine: detect the host disk, put ath on PATH, install git hooks")

    p = add("theory", cmd_theory, "a problem's predictions and the audit of each formula")
    problem_args(p)
    p.add_argument("--audit", action="store_true", help="re-run the symbolic checks and write the audit")
    p = add("verify", cmd_verify, "verification: invariance, convergence, balance, predictions")
    p.add_argument("problem")
    p.add_argument("--full", action="store_true", help="the overnight profile")
    p.add_argument("--only", help="comma-separated check groups")
    p.add_argument("--dry-run", "-n", action="store_true", help="list the cases and their cost")
    p.add_argument("--wait", "-w", action="store_true", help="stay attached (default for --quick)")
    p.add_argument("--reuse", help="analyse an existing verify directory again")
    p = add("study", cmd_study, "materials/studies: new, list, attach runs")
    p.add_argument("action", choices=["new", "ls", "show", "attach", "validate"])
    p.add_argument("args", nargs="*")
    p.add_argument("--kind", default="investigation",
                   choices=["investigation", "validation", "campaign", "verification", "report"])
    p.add_argument("--title")
    p = add("variant", cmd_variant, "variants of a problem generator: new, status, sync")
    p.add_argument("action", choices=["new", "status", "sync", "ls"])
    p.add_argument("problem")
    p.add_argument("name", nargs="?")
    p.add_argument("--apply", action="store_true", help="sync: write the merged file")
    p = add("new", cmd_new, "scaffold a new problem: generator, template, model, notebook")
    p.add_argument("name")
    p.add_argument("--from", dest="source", help="start from an existing problem")
    p.add_argument("--coord", default="cartesian")
    p = add("explain", cmd_explain, "where a parameter is read and what it does (athenapp)")
    p.add_argument("block")
    p.add_argument("name")
    p = add("lint", cmd_lint, "check an athinput file against the generator that will read it")
    p.add_argument("file")
    p.add_argument("--problem", "-p")
    p = add("keys", cmd_keys, "every input key the tree knows, with type, default and where it is read")
    p.add_argument("--problem", "-p", help="add what this problem's generator reads (name or name:variant)")

    p = sub.add_parser("_supervise")
    p.set_defaults(fn=cmd_supervise)
    p.add_argument("dir")
    p.add_argument("--restart")
    p = sub.add_parser("_schedule")
    p.set_defaults(fn=cmd_schedule)
    p.add_argument("dir")
    p = sub.add_parser("_verify")
    p.set_defaults(fn=cmd_verify_detached)
    p.add_argument("dir")
    p = sub.add_parser("_hook")
    p.set_defaults(fn=cmd_hook)
    p.add_argument("name")
    p.add_argument("args", nargs="*")
    return ap


def main(argv=None) -> int:
    import re
    ap = parser()
    a, extra = ap.parse_known_args(argv)
    # key=value may follow options (`ath run p --variant v alpha=1`); argparse stops at them
    kv = [t for t in extra if re.match(r"^[A-Za-z_][\w./-]*=", t)]
    rest = [t for t in extra if t not in kv]
    if rest:
        ap.error(f"unrecognized arguments: {' '.join(rest)}")
    if kv:
        if hasattr(a, "set"):
            a.set = [*(a.set or []), *kv]
        elif hasattr(a, "filters"):
            a.filters = [*(a.filters or []), *kv]
        elif hasattr(a, "args"):
            a.args = [*(a.args or []), *kv]
        else:
            ap.error(f"unrecognized arguments: {' '.join(kv)}")
    if not getattr(a, "fn", None):
        ap.print_help()
        return 0
    try:
        tree = Tree()
    except NotInTree as exc:
        print(f"ath: {exc}", file=sys.stderr)
        return 2
    out = Out(getattr(a, "json", False))
    try:
        return a.fn(tree, a, out) or 0
    except (ValueError, LookupError, RuntimeError, FileNotFoundError) as exc:
        if out.as_json:
            print(json.dumps({"error": str(exc)}))
        else:
            print(f"ath: {exc}", file=sys.stderr)
        return EXIT_FAIL
