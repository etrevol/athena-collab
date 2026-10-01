"""Every run under results/, found and filtered by what it was run with.

A run in ath's format has run.json. Older runs (build.sh, sweep.sh, the night scripts) are
recognised by an input file beside a data/ directory and listed read-only, so the old
results stay searchable without being moved.
"""

from __future__ import annotations

import json
import os
import pathlib

from .athinput import AthInput, parse_value
from .runs import Run

LEGACY_INPUTS = ("athinput.in", "athinput")
SKIP = {"data", "figs", "figs_2d", "figs_hst", "materials", "__pycache__", "src", "gallery"}


def iter_run_dirs(root: pathlib.Path, legacy: bool = False):
    for dirpath, dirnames, filenames in os.walk(root):
        names = set(filenames)
        if "run.json" in names:
            dirnames[:] = [d for d in dirnames if d == "runs"]
            yield pathlib.Path(dirpath), False
            continue
        if legacy and "data" in dirnames and (names & set(LEGACY_INPUTS)
                                               or _materials_input(pathlib.Path(dirpath))):
            dirnames[:] = []
            yield pathlib.Path(dirpath), True
            continue
        dirnames[:] = [d for d in dirnames if d not in SKIP and not d.startswith(".")]


def _materials_input(path: pathlib.Path):
    m = path / "materials"
    if m.is_dir():
        found = sorted(m.glob("athinput.*"))
        return found[0] if found else None
    return None


class Entry:
    def __init__(self, path: pathlib.Path, legacy: bool):
        self.path = path
        self.legacy = legacy
        self.run = Run(path)
        self._spec = None

    @property
    def id(self):
        return self.path.name

    def spec(self) -> dict:
        if self._spec is None:
            if not self.legacy:
                self._spec = self.run.spec()
            else:
                self._spec = _legacy_spec(self.path)
        return self._spec

    def status(self) -> str:
        if self.legacy:
            st = self.path / "status"
            return st.read_text().strip().lower() if st.is_file() else "legacy"
        s = self.run.status().get("status", "unknown")
        if s == "running" and not self.run.is_live():
            return "lost"
        return s

    def verdict(self) -> str:
        hp = self.path / "health.json"
        if hp.is_file():
            try:
                return json.loads(hp.read_text()).get("verdict", "")
            except json.JSONDecodeError:
                return ""
        return ""

    def params(self) -> dict:
        return self.spec().get("params", {})

    def matches(self, filters: dict) -> bool:
        p = self.params()
        for k, want in filters.items():
            if k == "status":
                if self.status() != want:
                    return False
                continue
            if k == "problem":
                if self.spec().get("problem") != want:
                    return False
                continue
            have = p.get(k)
            if have is None:
                return False
            if isinstance(want, (int, float)) and isinstance(have, (int, float)):
                if abs(have - want) > 1e-9 * max(abs(want), 1e-300):
                    return False
            elif str(have) != str(want):
                return False
        return True


def _legacy_spec(path: pathlib.Path) -> dict:
    inp = None
    for name in LEGACY_INPUTS:
        if (path / name).is_file():
            inp = path / name
            break
    inp = inp or _materials_input(path)
    params = {}
    problem = None
    if inp:
        d = AthInput.read(inp).as_dict()
        problem = d.get("job", {}).get("problem_id")
        for block in ("problem", "hydro", "time"):
            for k, v in d.get(block, {}).items():
                params[k] = parse_value(v)
        mesh = d.get("mesh", {})
        for k in ("nx1", "nx2", "x1min", "x1max"):
            if k in mesh:
                params[k] = parse_value(mesh[k])
    return {"id": path.name, "problem": problem, "params": params, "legacy": True}


def entries(tree, legacy: bool = False) -> list[Entry]:
    roots = [tree.results]
    out = []
    for root in roots:
        if root.is_dir():
            out += [Entry(p, lg) for p, lg in iter_run_dirs(root, legacy)]
    return sorted(out, key=lambda e: e.path.stat().st_mtime)


def resolve(tree, ref: str) -> Run:
    """A run by path, by id, or by a unique fragment of its id; 'last' is the newest."""
    p = pathlib.Path(ref).expanduser()
    if (p / "run.json").is_file():
        return Run(p)
    candidates = [e for e in entries(tree) if not e.legacy]
    if ref in ("last", "latest"):
        if not candidates:
            raise LookupError("no runs yet")
        return max(candidates, key=lambda e: e.run.spec().get("created", "")).run
    exact = [e for e in candidates if e.id == ref]
    if exact:
        return exact[-1].run
    hits = [e for e in candidates if ref in str(e.path)]
    if len(hits) > 1:                                         # a whole tag beats a part of one
        tagged = [e for e in hits if e.id.endswith("-" + ref)]
        hits = tagged if len(tagged) == 1 else hits
    if len(hits) == 1:
        return hits[0].run
    if not hits:
        raise LookupError(f"no run matches '{ref}'")
    names = "\n  ".join(e.id for e in hits[-10:])
    raise LookupError(f"'{ref}' matches {len(hits)} runs; be more specific:\n  {names}")
