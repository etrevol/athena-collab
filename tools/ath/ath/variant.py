"""Variants of a problem generator: separate files that remember what they were forked from.

    problems/<problem>/variants.toml
      [<name>]
      file        = "<pgen>_<name>"        # src/pgen/<file>.cpp
      base_commit = "<sha>"                # the base generator as it was when forked or last synced
      doc         = "what the variant changes"
      [<name>.params]                      # parameters only the variant reads, written into <problem>
      pert_amp = { default = 0.0, doc = "..." }

`status` shows how far each variant and its base have moved since the fork; `sync` carries
the base's changes into the variant with a three-way merge (git merge-file), which is
mechanical when it applies cleanly and a judgement call when it conflicts.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile

from .paths import load_toml
from .problem import Problem


def _git(tree, *args, check=True):
    r = subprocess.run(["git", "-C", str(tree.root), *args], capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


def _path(pr, name):
    return pr.tree.root / "src" / "pgen" / f"{name}.cpp"


def load(pr) -> dict:
    f = pr.dir / "variants.toml"
    return load_toml(f) if f.is_file() else {}


def save(pr, data: dict) -> None:
    def val(v):
        if isinstance(v, str):
            return json.dumps(v)
        if isinstance(v, bool):
            return "true" if v else "false"
        return repr(v)
    L = []
    for name, v in data.items():
        L.append(f"[{name}]")
        for k in ("file", "base_commit", "doc"):
            if k in v:
                L.append(f"{k} = {val(v[k])}")
        if v.get("params"):
            L.append("")
            L.append(f"[{name}.params]")
            for pk, pv in v["params"].items():
                inner = ", ".join(f"{a} = {val(b)}" for a, b in pv.items())
                L.append(f"{pk} = {{ {inner} }}")
        L.append("")
    (pr.dir / "variants.toml").write_text("\n".join(L))


def new(tree, problem: str, name: str, doc: str = "") -> str:
    pr = Problem(tree, problem)
    base = pr.pgen_name
    target = f"{base}_{name}"
    if _path(pr, target).exists():
        raise FileExistsError(f"src/pgen/{target}.cpp exists")
    rel = f"src/pgen/{base}.cpp"
    if _git(tree, "status", "--porcelain", "--", rel).strip():
        raise RuntimeError(f"{rel} has uncommitted changes; commit them first so the fork point is a commit")
    shutil.copy2(_path(pr, base), _path(pr, target))
    data = load(pr)
    data[name] = {"file": target, "base_commit": _git(tree, "rev-parse", "HEAD").strip(),
                  "doc": doc or "(what this variant changes)", "params": {}}
    save(pr, data)
    return target


def status(tree, problem: str) -> list[dict]:
    pr = Problem(tree, problem)
    base_rel = f"src/pgen/{pr.pgen_name}.cpp"
    out = []
    for name, v in load(pr).items():
        commit = v["base_commit"]
        base_then = _git(tree, "show", f"{commit}:{base_rel}")
        base_now = _path(pr, pr.pgen_name).read_text()
        mine = _path(pr, v["file"]).read_text()
        out.append({"variant": name, "file": v["file"], "base_commit": commit[:10],
                    "base_changed": _count(base_then, base_now), "own_changes": _count(base_then, mine)})
    return out


def _count(a: str, b: str) -> int:
    import difflib
    return sum(1 for line in difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm="", n=0)
               if line[:1] in "+-" and not line.startswith(("+++", "---")))


def sync(tree, problem: str, name: str, apply: bool = False) -> dict:
    pr = Problem(tree, problem)
    data = load(pr)
    if name not in data:
        raise LookupError(f"{problem} has no variant '{name}'")
    v = data[name]
    base_rel = f"src/pgen/{pr.pgen_name}.cpp"
    if _git(tree, "status", "--porcelain", "--", base_rel).strip():
        raise RuntimeError(f"{base_rel} has uncommitted changes; the sync point must be a commit")
    base_then = _git(tree, "show", f"{v['base_commit']}:{base_rel}")
    with tempfile.TemporaryDirectory() as tmp:
        old = f"{tmp}/base_then.cpp"
        with open(old, "w") as fh:
            fh.write(base_then)
        mine = str(_path(pr, v["file"]))
        r = subprocess.run(["git", "merge-file", "-p", "-L", name, "-L", "fork point", "-L", "base now",
                            mine, old, str(_path(pr, pr.pgen_name))], capture_output=True, text=True)
    conflicts = r.returncode if r.returncode > 0 else 0
    result = {"variant": name, "conflicts": conflicts, "changed": r.stdout != _path(pr, v["file"]).read_text()}
    if not apply:
        return result
    if conflicts:
        merged = pr.tree.state / f"{v['file']}.merged.cpp"
        merged.parent.mkdir(parents=True, exist_ok=True)
        merged.write_text(r.stdout)
        result["merged"] = str(merged)
        return result
    _path(pr, v["file"]).write_text(r.stdout)
    v["base_commit"] = _git(tree, "rev-parse", "HEAD").strip()
    save(pr, data)
    return result


def cli(tree, a, out):
    if a.action in ("ls", "status"):
        rows = status(tree, a.problem)
        out.table([[r["variant"], r["file"], r["base_commit"], r["base_changed"], r["own_changes"]] for r in rows],
                  ["variant", "file", "forked at", "base lines changed since", "variant's own lines"])
        out.put("variants", rows)
        return out.done()
    if not a.name:
        raise ValueError(f"ath variant {a.action} <problem> <name>")
    if a.action == "new":
        target = new(tree, a.problem, a.name)
        out.say(f"created src/pgen/{target}.cpp from {Problem(tree, a.problem).pgen_name}.cpp")
        out.say(f"declare the parameters it reads in problems/{a.problem}/variants.toml [{a.name}.params];")
        out.say(f"run it with: ath run {a.problem} --variant {a.name} ...")
        return out.done()
    if a.action == "sync":
        r = sync(tree, a.problem, a.name, apply=a.apply)
        out.put("sync", r)
        if r["conflicts"]:
            out.say(f"{r['conflicts']} conflict(s)" + (f"; merged text with markers in {r['merged']}"
                                                         if r.get("merged") else "; nothing written"))
            out.say("resolving them is a judgement task: see the new-variant procedure")
            return out.done(1)
        if not r["changed"]:
            out.say("already up to date with its base")
        else:
            out.say("merged cleanly" + (" and written; commit it" if a.apply else "; --apply writes it"))
        return out.done()
    raise ValueError(a.action)
