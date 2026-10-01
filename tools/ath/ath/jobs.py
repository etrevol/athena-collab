"""Work that is not a simulation: figure sets and movies.

Each has a file in .ath/jobs/<id>.json with its progress, written while it goes, so that
`ath jobs` and the editor can show it and `ath jobs stop <id>` can end it:

    id, kind (figures | movie), title, run, run_dir, pid, started, updated, ended,
    status (running | completed | stopped | failed | died), done, total, unit, detail,
    outputs, error

Stopping sends SIGTERM; the job raises Stopped where it is, kills its frame workers and
writes what it finished.
"""

from __future__ import annotations

import datetime
import json
import os
import signal
import time

KEEP_DAYS = 2


class Stopped(RuntimeError):
    pass


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().split()[2] != "Z"
    except OSError:
        return True


class Job:
    """with Job(tree, "movie", "rho map movie", run, total=120, unit="frames") as job: job.step(...)"""

    def __init__(self, tree, kind: str, title: str, run=None, total: int = 0, unit: str = "figures"):
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.id = f"{stamp}-{kind}-{os.getpid()}"
        self.dir = tree.state / "jobs"
        self.path = self.dir / f"{self.id}.json"
        self.rec = {
            "id": self.id, "kind": kind, "title": title,
            "run": getattr(run, "id", None), "run_dir": str(run.dir) if run is not None else None,
            "pid": os.getpid(), "started": _now(), "updated": _now(), "ended": None,
            "status": "running", "done": 0, "total": int(total), "unit": unit, "detail": "",
            "outputs": [], "error": None,
        }
        self._last = 0.0
        self._old = None

    # progress
    def step(self, output=None, detail: str = "") -> None:
        self.rec["done"] += 1
        if output:
            self.rec["outputs"].append(str(output))
        self.rec["detail"] = detail
        self._write(force=True)

    def progress(self, done: int, total: int | None = None, detail: str | None = None) -> None:
        self.rec["done"] = done
        if total is not None:
            self.rec["total"] = total
        if detail is not None:
            self.rec["detail"] = detail
        self._write()

    def output(self, path) -> None:
        self.rec["outputs"].append(str(path))
        self._write(force=True)

    def _write(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last < 0.5:
            return
        self._last = now
        self.rec["updated"] = _now()
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.rec, indent=1))
        tmp.replace(self.path)

    # lifetime
    def _on_term(self, signum, frame):
        raise Stopped(f"stopped by signal {signum}")

    def __enter__(self):
        try:
            self._old = signal.signal(signal.SIGTERM, self._on_term)
        except ValueError:                                    # not the main thread
            self._old = None
        self._write(force=True)
        return self

    def __exit__(self, kind, exc, tb):
        if self._old is not None:
            signal.signal(signal.SIGTERM, self._old)
        if kind is None:
            self.rec["status"] = "completed"
            self.rec["detail"] = ""
        elif issubclass(kind, (Stopped, KeyboardInterrupt)):
            self.rec["status"] = "stopped"
        else:
            self.rec["status"] = "failed"
            self.rec["error"] = f"{kind.__name__}: {exc}"
        self.rec["ended"] = _now()
        self._write(force=True)
        return False


def maybe(tree, kind, title, run=None, total=0, unit="figures"):
    """A Job, or a stand-in that records nothing when there is no tree to write to."""
    if tree is None:
        return _Quiet()
    return Job(tree, kind, title, run, total, unit)


class _Quiet:
    rec = {"outputs": []}

    def step(self, *a, **k):
        pass

    def progress(self, *a, **k):
        pass

    def output(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


# -- reading and stopping --------------------------------------------------------------------

def entries(tree, everything: bool = False) -> list[dict]:
    """Jobs, newest first: running ones, and the finished ones of the last KEEP_DAYS days.
    A running job whose process is gone is reported as died."""
    d = tree.state / "jobs"
    if not d.is_dir():
        return []
    out = []
    cutoff = time.time() - KEEP_DAYS * 86400
    for f in sorted(d.glob("*.json"), reverse=True):
        try:
            rec = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if rec.get("status") == "running" and not _alive(int(rec.get("pid") or 0)):
            rec["status"] = "died"
            rec["ended"] = rec.get("updated")
            f.write_text(json.dumps(rec, indent=1))
        if rec.get("status") != "running" and f.stat().st_mtime < cutoff:
            f.unlink(missing_ok=True)
            continue
        if everything or rec.get("status") == "running" or f.stat().st_mtime > time.time() - 3600:
            out.append(rec)
    return out


def find(tree, ref: str) -> dict:
    jobs = entries(tree, everything=True)
    if ref in ("last", "all"):
        live = [j for j in jobs if j["status"] == "running"]
        if not live:
            raise LookupError("no job is running")
        return live[0]
    hits = [j for j in jobs if ref in j["id"] or ref == j.get("run")]
    if not hits:
        raise LookupError(f"no job matching '{ref}' (ath jobs --all lists them)")
    running = [j for j in hits if j["status"] == "running"]
    return (running or hits)[0]


def stop(tree, ref: str) -> list[dict]:
    """SIGTERM to one job, or to every running job with ref 'all'."""
    targets = [j for j in entries(tree) if j["status"] == "running"] if ref == "all" else [find(tree, ref)]
    done = []
    for j in targets:
        if j["status"] != "running":
            continue
        try:
            os.kill(int(j["pid"]), signal.SIGTERM)
            done.append(j)
        except ProcessLookupError:
            pass
    return done
