"""ath lint: findings on an athinput file, with line numbers, for people and for editors.

The generator is found from the file's configure line or <job>/problem_id; the file is then
checked against what that generator reads, and against athenapp when it is configured.
"""

from __future__ import annotations

import pathlib
import re

from . import athenapp_bridge
from .athinput import _BLOCK, _ENTRY, AthInput
from .problem import Problem

SEVERITY = {"FAIL": "error", "warn": "warning", "info": "info", "ok": None}


def _locate(lines):
    """(block, key) -> 1-based line number, and duplicates."""
    where, dups, block = {}, [], None
    for i, line in enumerate(lines, 1):
        m = _BLOCK.match(line)
        if m:
            block = m.group(1).strip()
            continue
        m = _ENTRY.match(line)
        if m and block and not line.lstrip().startswith("#"):
            key = (block, m.group(2))
            if key in where:
                dups.append((key, i, where[key]))
            where[key] = i
    return where, dups


def _find_problem(tree, inp: AthInput, explicit: str | None):
    if explicit:
        name, _, variant = explicit.partition(":")
        return Problem(tree, name, variant or None)
    configure = inp.get("comment", "configure") or ""
    m = re.search(r"--prob\s*=\s*(\w+)", configure)
    pgen = m.group(1) if m else inp.get("job", "problem_id")
    for name in tree.problem_names():
        pr = Problem(tree, name)
        if pr.pgen_name == pgen:
            return pr
        for vname, v in pr.variants.items():
            if v["file"] == pgen:
                return Problem(tree, name, vname)
    return None


def lint(tree, path, problem: str | None = None) -> dict:
    path = pathlib.Path(path)
    text = path.read_text()
    inp = AthInput.parse(text)
    where, dups = _locate(inp.lines)
    findings = []
    for (block, key), line, first in dups:
        findings.append({"line": line, "severity": "warning", "code": "duplicate",
                         "message": f"<{block}>/{key} is set again (first on line {first}); "
                                    f"the last value wins"})
    pr = _find_problem(tree, inp, problem)
    checked, checked_file, back = inp, path, None
    if pr is not None and path.resolve() == pr.template_path.resolve():
        # a template holds placeholders: check what it renders to with the defaults
        params, _ = pr.resolve({})
        checked = pr.render(params, pr.derive(params))
        checked_file = tree.state / "cache" / f"lint-{pr.name}.athinput"
        checked_file.parent.mkdir(parents=True, exist_ok=True)
        checked.write(checked_file)
        back = {line: where.get(key) for key, line in _locate(checked.lines)[0].items()}
    if pr is not None:
        for status, name, detail in pr.validate(checked):
            sev = SEVERITY.get(status)
            if not sev:
                continue
            m = re.match(r"<([^>]+)>/(\S+)", name)
            line = where.get((m.group(1), m.group(2))) if m else None
            findings.append({"line": line, "severity": sev, "code": "generator", "message": f"{name}: {detail}"})
    configure = inp.get("comment", "configure")
    for f in athenapp_bridge.validate(tree, checked_file, configure):
        if back is not None:
            if back.get(f.get("line")) is None:
                continue
            f["line"] = back[f["line"]]
        sev = {"error": "error", "warning": "warning"}.get(f.get("severity"), "info")
        if any(x["line"] == f.get("line") and x["severity"] == sev == "error" for x in findings):
            continue                               # the same dead key, already reported
        msg = f.get("message", "")
        if f.get("suggestion"):
            msg += f" ({f['suggestion']})"
        findings.append({"line": f.get("line"), "severity": sev, "code": f"athenapp:{f.get('kind')}",
                         "message": msg, "source": f.get("source")})
    return {"file": str(path), "problem": pr.label if pr else None, "findings":
            sorted(findings, key=lambda x: (x["line"] or 0))}


def cli(tree, a, out):
    res = lint(tree, a.file, a.problem)
    out.put("lint", res)
    if not out.as_json:
        print(f"{res['file']}  ({res['problem'] or 'problem unknown: pass --problem'})")
        if not res["findings"]:
            print("  no findings")
        for f in res["findings"]:
            print(f"  {f['line'] or '-':>4}  {f['severity']:7}  {f['message']}")
    code = 1 if any(f["severity"] == "error" for f in res["findings"]) else 0
    return out.done(code)
