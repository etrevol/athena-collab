"""athenapp, when it is there: deeper validation and parameter explanations.

Configured by `athenapp = "<command>"` in ~/.config/ath/config.toml, e.g.
`uv run --quiet --project /home/etrevol/athenapp athenapp`. Its bundled schema knows only
upstream's generators, so a schema is extracted from this tree once per source change and
cached in .ath/cache. Without the setting everything here returns nothing.
"""

from __future__ import annotations

import json
import shlex
import subprocess

from .build import _hash_files, _sources


def command(tree) -> list[str] | None:
    cmd = tree.config.get("athenapp") or ""
    return shlex.split(cmd) if cmd else None


def schema(tree):
    cmd = command(tree)
    if not cmd:
        return None
    key = _hash_files([p for p in _sources(tree.root) if "pgen" in p.parts or p.suffix == ".hpp"])[:12]
    path = tree.state / "cache" / f"athenapp-schema-{key}.json"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([*cmd, "schema", "build", "--root", str(tree.root), "-o", str(path)],
                           capture_output=True, text=True, timeout=600)
        if r.returncode or not path.is_file():
            return None
    return path


def validate(tree, file, configure_line: str | None = None) -> list[dict]:
    cmd = command(tree)
    sch = schema(tree) if cmd else None
    if not sch:
        return []
    args = [*cmd, "--root", str(tree.root), "--schema", str(sch), "validate", str(file), "--json"]
    if configure_line:
        args += ["--configure", configure_line]
    r = subprocess.run(args, capture_output=True, text=True, timeout=120)
    try:
        return json.loads(r.stdout).get("findings", [])
    except json.JSONDecodeError:
        return []


def explain_text(tree, block: str, name: str) -> str | None:
    cmd = command(tree)
    sch = schema(tree) if cmd else None
    if not sch:
        return None
    r = subprocess.run([*cmd, "--root", str(tree.root), "--schema", str(sch), "explain", block, name],
                       capture_output=True, text=True, timeout=60)
    return r.stdout.strip() or None


def explain(tree, a, out):
    """ath explain: the problem's own description first, then what the code does with it."""
    from .problem import Problem
    rows = {}
    for pname in ([a.problem] if getattr(a, "problem", None) else tree.problem_names()):
        pr = Problem(tree, pname)
        par = pr.params.get(a.name)
        reads = [r for r in pr.pgen_info().reads if r.block == a.block and r.name == a.name]
        if par or reads:
            rows[pname] = {
                "doc": par.doc if par else None, "unit": par.unit if par else None,
                "kind": par.kind if par else None, "default": par.default if par else None,
                "read_at": [f"src/pgen/{pr.pgen_name}.cpp:{r.line}" for r in reads],
                "cpp_default": reads[0].default if reads else None,
            }
    text = explain_text(tree, a.block, a.name)
    out.put("problems", rows)
    out.put("athenapp", text)
    for pname, r in rows.items():
        out.say(f"{pname}: <{a.block}>/{a.name}" + (f" - {r['doc']}" if r["doc"] else ""))
        if r["kind"]:
            out.say(f"  {r['kind']} parameter, default {r['default']} {r['unit'] or ''}".rstrip())
        for where in r["read_at"]:
            out.say(f"  read at {where}" + (f", C++ default {r['cpp_default']}" if r["cpp_default"] else
                                            ", required"))
    if text:
        out.say("")
        out.say(text)
    if not rows and not text:
        out.say(f"nothing known about <{a.block}>/{a.name}"
                + ("" if command(tree) else " (athenapp is not configured; ath doctor)"))
    return out.done()
