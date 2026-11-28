"""One run: its directory, its record, its launch and its supervision.

    results/runs/<YYYYMMDD-HHMMSS>-<problem>[-<tag>]/
      run.json       what was asked for: problem, parameters, build, estimate (written once)
      status.json    where it stands: status, reason, times, pids (the supervisor's)
      progress.json  cycle, time, dt, dt_hyperbolic, dt_parabolic, rate, ETA
      athinput       exactly what Athena++ received
      log.txt        Athena++ standard output
      data/  figs/   health.json  README.md  NOTE.md (optional, by hand)

The supervisor is a detached process, so a run survives the terminal and the agent
session that started it; the analysis after it is part of the run, not a later chore.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import pathlib
import re
import shutil
import signal
import socket
import subprocess
import sys
import time

from . import build as build_mod
from . import logparse
from .paths import Tree
from .problem import Problem

ACTIVE = ("queued", "running")
FINISHED = ("completed", "failed", "collapsed", "stopped", "killed")


def now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._+-]+", "-", text).strip("-")


class RunError(RuntimeError):
    pass


class Run:
    def __init__(self, path):
        self.dir = pathlib.Path(path).resolve()

    @property
    def id(self) -> str:
        return self.dir.name

    @property
    def data(self) -> pathlib.Path:
        return self.dir / "data"

    def spec(self) -> dict:
        return json.loads((self.dir / "run.json").read_text())

    def status(self) -> dict:
        p = self.dir / "status.json"
        return json.loads(p.read_text()) if p.is_file() else {"status": "unknown"}

    def progress(self) -> dict:
        p = self.dir / "progress.json"
        try:
            return json.loads(p.read_text()) if p.is_file() else {}
        except json.JSONDecodeError:
            return {}

    def set_status(self, **fields) -> dict:
        st = self.status()
        st.update(fields)
        _write_json(self.dir / "status.json", st)
        return st

    def is_live(self) -> bool:
        pid = self.status().get("pid")
        return bool(pid) and _alive(pid)

    def problem(self, tree: Tree) -> Problem:
        spec = self.spec()
        return Problem(tree, spec["problem"], spec.get("variant"))


def _write_json(path: pathlib.Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n")
    os.replace(tmp, path)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    try:        # a zombie is not alive
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().split()[2] != "Z"
    except OSError:
        return False


# -- preparing a run ----------------------------------------------------------------------

def prepare(tree: Tree, problem_name: str, overrides: dict, tag: str = "", variant=None,
            parent: pathlib.Path | None = None, name: str | None = None,
            force: bool = False, extra: dict | None = None, log=print) -> Run:
    """Resolve, check, render and build; write the run directory. Nothing runs yet."""
    pr = Problem(tree, problem_name, variant)
    params, raw = pr.resolve(overrides)
    derived = pr.derive(params)
    checks = pr.checks(params, derived)
    inp = pr.render(params, derived, raw)
    checks += pr.validate(inp)
    failed = [c for c in checks if c[0] == "FAIL"]
    if failed and not force:
        lines = "\n".join(f"  FAIL {n}: {d}" for _, n, d in failed)
        raise RunError(f"refusing to run {pr.label}:\n{lines}\n(--force runs it anyway)")
    record = build_mod.build(tree, pr.pgen_name, pr.configure_line(params), log=log)

    rdir = new_dir(tree, pr.name, variant, tag, parent, name)
    inp.write(rdir / "athinput")
    tu = pr.time_unit(params, derived)
    spec = {
        "id": rdir.name,
        "problem": pr.name,
        "variant": variant,
        "overrides": overrides,
        "params": params,
        "raw": {f"{b}/{k}": v for (b, k), v in raw.items()},
        "derived": {k: v for k, v in derived.items() if isinstance(v, (int, float, str))},
        "time_unit": tu,
        "time_unit_name": pr.spec["problem"].get("time_unit", "code"),
        "tlim": float(inp.get("time", "tlim") or 0.0),
        "estimate": pr.cost(params, derived),
        "checks": checks,
        "build": record,
        "source": snapshot(tree, pr, rdir),
        "created": now(),
        "host": socket.gethostname(),
        **(extra or {}),
    }
    _write_json(rdir / "run.json", spec)
    Run(rdir).set_status(status="queued", created=spec["created"])
    return Run(rdir)


def new_dir(tree: Tree, problem: str, variant=None, tag: str = "", parent=None, name=None) -> pathlib.Path:
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    if parent is None:
        parent = tree.runs_dir
        run_id = "-".join(x for x in (stamp, problem, variant, slug(tag)) if x)
    else:
        run_id = slug(name or tag or stamp)
    rdir = parent / run_id
    k = 1
    while rdir.exists():
        k += 1
        rdir = parent / f"{run_id}-{k}"
    (rdir / "data").mkdir(parents=True)
    return rdir


def snapshot(tree: Tree, pr: Problem, rdir: pathlib.Path) -> dict:
    """What the run was made from, kept beside it: the generator, the problem plugin, and the
    changes to src/ that git does not have. A dirty build stays readable and rebuildable."""
    dest = rdir / "source"
    (dest / "problem").mkdir(parents=True)
    shutil.copy2(pr.pgen_path, dest / pr.pgen_path.name)
    h = hashlib.sha1()
    for f in sorted(pr.dir.iterdir()):
        if f.is_file() and f.suffix in (".toml", ".py", ".template"):
            shutil.copy2(f, dest / "problem" / f.name)
            h.update(f.name.encode())
            h.update(f.read_bytes())

    def git(*args):
        return subprocess.run(["git", "-C", str(tree.root), *args], capture_output=True, text=True).stdout
    diff = git("diff", "HEAD", "--", "src")
    untracked = [x for x in git("ls-files", "--others", "--exclude-standard", "--", "src").splitlines() if x]
    if diff:
        (dest / "uncommitted.diff").write_text(diff)
    return {"commit": git("rev-parse", "HEAD").strip(), "pgen": pr.pgen_path.name,
            "pgen_sha1": hashlib.sha1(pr.pgen_path.read_bytes()).hexdigest(),
            "problem_sha1": h.hexdigest(), "uncommitted": bool(diff), "untracked": untracked}


def prepare_exact(tree: Tree, old: Run, tag: str = "") -> Run:
    """A new run with the old one's binary and input, byte for byte."""
    spec = old.spec()
    binary = pathlib.Path(spec["build"]["binary"])
    if not binary.is_file():
        raise RunError(f"the binary of {old.id} is gone ({binary}); `ath rerun` without --exact builds "
                       f"from the current sources, and {old.id}/source/ holds what it was built from")
    rdir = new_dir(tree, spec["problem"], spec.get("variant"), tag or f"exact-{old.id[:15]}")
    shutil.copy2(old.dir / "athinput", rdir / "athinput")
    if (old.dir / "source").is_dir():
        shutil.copytree(old.dir / "source", rdir / "source")
    new = {**spec, "id": rdir.name, "created": now(), "host": socket.gethostname(), "rerun_of": old.id,
           "exact": True}
    for k in ("sweep", "name", "verify", "group", "note"):
        new.pop(k, None)
    _write_json(rdir / "run.json", new)
    Run(rdir).set_status(status="queued", created=new["created"])
    return Run(rdir)


# -- launching and supervising -----------------------------------------------------------

def launch(tree: Tree, run: Run, restart: str | None = None) -> int:
    """Start the detached supervisor; return its pid."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tree.root / "tools" / "ath") + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [sys.executable, "-m", "ath", "_supervise", str(run.dir)]
    if restart:
        cmd += ["--restart", restart]
    with open(run.dir / "supervisor.log", "a") as out:
        proc = subprocess.Popen(cmd, cwd=run.dir, stdout=out, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True, env=env)
    run.set_status(status="running", pid=proc.pid, launched=now())
    return proc.pid


def active_count(tree: Tree) -> int:
    d = tree.state / "active"
    if not d.is_dir():
        return 0
    n = 0
    for f in d.iterdir():
        try:
            pid = int(f.read_text().strip())
        except (ValueError, OSError):
            pid = 0
        if pid and _alive(pid):
            n += 1
        else:
            f.unlink(missing_ok=True)
    return n


def supervise(tree: Tree, run: Run, restart: str | None = None) -> str:
    spec = run.spec()
    cfg = tree.config
    binary = spec["build"]["binary"]
    if restart:
        args = ["-r", restart]
    else:
        args = ["-i", str(run.dir / "athinput")]
    cmd = [binary, *args]
    ranks = int(spec["params"].get("mpi") or 0)
    if ranks > 0:
        cmd = ["mpirun", "-np", str(ranks), *cmd]

    active = tree.state / "active"
    active.mkdir(parents=True, exist_ok=True)
    marker = active / run.id
    marker.write_text(str(os.getpid()))

    logf = open(run.dir / "log.txt", "a")
    if restart:
        logf.write(f"\n### ath: resumed from {pathlib.Path(restart).name} at {now()}\n")
        logf.flush()
    started = now()
    run.set_status(status="running", pid=os.getpid(), started=started, command=cmd,
                   reason=None)
    proc = subprocess.Popen(cmd, cwd=run.data, stdout=logf, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL)
    run.set_status(athena_pid=proc.pid)

    stop_reason = {}

    def on_term(signum, frame):
        stop_reason.setdefault("status", "stopped")
        stop_reason.setdefault("reason", f"stopped by signal {signum}")
        try:
            proc.send_signal(signal.SIGTERM)
        except ProcessLookupError:
            pass
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)

    watch = Watch(spec, cfg)
    tail = logparse.Tail(run.dir / "log.txt")
    t_prev_write = 0.0
    while proc.poll() is None:
        time.sleep(2.0)
        for line in tail.read():
            c = logparse.parse_cycle(line)
            if c:
                watch.add(c)
        verdict = watch.verdict()
        if time.time() - t_prev_write > 5.0:
            _write_json(run.dir / "progress.json", watch.progress())
            t_prev_write = time.time()
        if verdict and "status" not in stop_reason:
            stop_reason.update(verdict)
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
    for line in tail.read():
        c = logparse.parse_cycle(line)
        if c:
            watch.add(c)
    _write_json(run.dir / "progress.json", watch.progress())
    logf.close()

    text = (run.dir / "log.txt").read_text(errors="replace")
    final = logparse.final_state(text)
    if final:
        pg = watch.progress()
        pg.update(time=final[0], cycle=final[1], orbits=final[0] / watch.unit,
                  fraction=final[0] / watch.tlim if watch.tlim else None, eta_s=0.0)
        _write_json(run.dir / "progress.json", pg)
    ended = now()
    if "status" in stop_reason:
        status, reason = stop_reason["status"], stop_reason["reason"]
    elif logparse.fatal(text):
        status, reason = "failed", logparse.fatal(text)
    else:
        term = logparse.termination(text)
        if term in ("time limit", "cycle limit") and proc.returncode == 0:
            status, reason = "completed", f"terminated on {term}"
        elif term == "wall-time limit":
            status, reason = "stopped", "wall-time limit"
        else:
            status, reason = "failed", f"exit code {proc.returncode}, no termination line"
    run.set_status(status=status, reason=reason, ended=ended, returncode=proc.returncode)
    marker.unlink(missing_ok=True)

    try:
        from . import postprocess
        os.nice(10)                    # figures must not compete with the runs still going
        postprocess.finish(tree, run)
    except Exception as exc:                                   # noqa: BLE001
        run.set_status(postprocess_error=f"{type(exc).__name__}: {exc}")
    try:
        from . import notify
        notify.run_finished(tree, run)
    except Exception:                                          # noqa: BLE001
        pass
    return status


class Watch:
    """Decides, from the cycle summaries alone, whether a run has collapsed.

    A collapsed timestep freezes model time while cycles keep running, so neither the
    history file nor an ETA is a usable signal. Hard collapse: model time does not move
    for stall_seconds. Soft collapse: dt stays below dt0 / factor for soft_collapse_seconds
    while model time still creeps, which no stall detector notices.
    """

    def __init__(self, spec: dict, cfg: dict):
        self.tlim = spec.get("tlim") or 0.0
        self.unit = spec.get("time_unit") or 1.0
        self.stall = float(cfg["stall_seconds"])
        self.factor = float(cfg["soft_collapse_factor"])
        self.soft_seconds = float(cfg["soft_collapse_seconds"])
        self.samples: list[tuple] = []        # (wall, cycle, time, dt, dt_hyp, dt_par)
        self.dt0 = None
        self.t_last_advance = time.time()
        self.t_soft_since = None
        self.started = time.time()

    def add(self, c):
        wall = time.time()
        if self.samples and c[1] > self.samples[-1][2]:
            self.t_last_advance = wall
        self.samples.append((wall, *c))
        if len(self.samples) > 4000:
            self.samples = self.samples[:1000:2] + self.samples[1000:]
        if self.dt0 is None and len(self.samples) >= 10:
            self.dt0 = sorted(s[3] for s in self.samples[2:10])[4]

    def verdict(self) -> dict | None:
        wall = time.time()
        if self.samples and wall - self.t_last_advance > self.stall:
            s = self.samples[-1]
            return {"status": "collapsed",
                    "reason": f"hard collapse: model time frozen at {s[2]:.6g} for "
                              f"{wall - self.t_last_advance:.0f} s, dt = {s[3]:.3g}"}
        if not self.samples and wall - self.started > 10 * self.stall:
            return {"status": "failed", "reason": "no cycle summary ever appeared"}
        if self.dt0 and self.samples:
            dt = self.samples[-1][3]
            if dt < self.dt0 / self.factor:
                self.t_soft_since = self.t_soft_since or wall
                if wall - self.t_soft_since > self.soft_seconds:
                    return {"status": "collapsed",
                            "reason": f"soft collapse: dt = {dt:.3g}, {self.dt0 / dt:.0f}x "
                                      f"below its start, for {wall - self.t_soft_since:.0f} s"}
            else:
                self.t_soft_since = None
        return None

    def progress(self) -> dict:
        if not self.samples:
            return {"updated": now()}
        wall, cycle, t, dt, dth, dtp = self.samples[-1]
        out = {"updated": now(), "cycle": cycle, "time": t, "tlim": self.tlim,
               "orbits": t / self.unit, "dt": dt, "dt_hyperbolic": dth, "dt_parabolic": dtp,
               "dt0": self.dt0, "fraction": t / self.tlim if self.tlim else None}
        # rate over the last ~5 minutes of wall time
        recent = [s for s in self.samples if wall - s[0] < 300.0] or self.samples[-2:]
        if len(recent) >= 2 and recent[-1][0] > recent[0][0] and recent[-1][2] > recent[0][2]:
            rate = (recent[-1][2] - recent[0][2]) / (recent[-1][0] - recent[0][0])
            cps = (recent[-1][1] - recent[0][1]) / (recent[-1][2] - recent[0][2])
            out["model_time_per_s"] = rate
            out["cycles_per_time"] = cps
            if self.tlim:
                out["eta_s"] = max(self.tlim - t, 0.0) / rate
        return out


# -- stopping and resuming -----------------------------------------------------------------

def stop(run: Run) -> bool:
    st = run.status()
    pid = st.get("pid")
    if pid and _alive(pid):
        os.kill(pid, signal.SIGTERM)
        return True
    apid = st.get("athena_pid")
    if apid and _alive(apid):
        os.kill(apid, signal.SIGTERM)
        return True
    return False


def newest_restart(run: Run) -> pathlib.Path | None:
    files = sorted(run.data.glob("*.rst"), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def resume(tree: Tree, run: Run, from_scratch: bool = False) -> int:
    if run.is_live():
        raise RunError(f"{run.id} is still running")
    rst = newest_restart(run)
    if rst is None and not from_scratch:
        raise RunError(f"{run.id} has no restart dump; --from-scratch reruns it from t = 0")
    if rst is None:
        for f in run.data.iterdir():
            f.unlink()
        (run.dir / "log.txt").unlink(missing_ok=True)
        return launch(tree, run)
    st = run.status()
    run.set_status(resumed=[*st.get("resumed", []), now()])
    return launch(tree, run, restart=str(rst))
