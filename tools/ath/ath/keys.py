"""ath keys: every input key the tree knows, in one dictionary, for editors.

Core keys come from athenapp's schema when it is configured, otherwise from a scan of the
source outside src/pgen. A problem adds what its generator reads, and the description,
unit and kind of the parameter its template writes into the key.
"""

from __future__ import annotations

import json
import re

from . import athenapp_bridge, pgen
from .athinput import _BLOCK, _ENTRY
from .build import _hash_files, _sources
from .problem import Problem

_PLACEHOLDER = re.compile(r"^\{(\w+)\}$")


def _entry(d: dict, block: str, name: str) -> dict:
    return d.setdefault(block, {}).setdefault(
        name, {"type": None, "default": None, "required": False, "read_at": [], "origin": "core"})


def _core_scan(tree) -> dict:
    files = [p for p in _sources(tree.root) if "pgen" not in p.parts and p.suffix == ".cpp"]
    cache = tree.state / "cache" / f"keys-core-{_hash_files(files)[:12]}.json"
    if cache.is_file():
        return json.loads(cache.read_text())
    out: dict = {}
    for f in files:
        for r in pgen.scan(f).reads:
            e = _entry(out, r.block, r.name)
            e["type"] = e["type"] or r.kind
            e["required"] |= r.required
            e["default"] = e["default"] if e["default"] is not None else r.default
            e["read_at"].append(f"{f.relative_to(tree.root)}:{r.line}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


def _core_athenapp(path) -> dict:
    out: dict = {}
    for p in json.loads(path.read_text()).get("parameters", []):
        core = [s for s in p.get("sources", []) if not s.get("pgen")]
        if not core:
            continue
        e = _entry(out, p["block"], p["name"])
        e.update(type=p.get("type"), required=bool(p.get("required_anywhere")),
                 default=p.get("default_expr") if p.get("default") is None else p.get("default"),
                 doc=p.get("description"), legal=p.get("legal_values"),
                 read_at=[f"{s['file']}:{s['line']}" for s in core])
    return out


def dictionary(tree, problem: str | None = None) -> dict:
    sch = athenapp_bridge.schema(tree) if athenapp_bridge.command(tree) else None
    blocks = _core_athenapp(sch) if sch else _core_scan(tree)
    if problem:
        name, _, variant = problem.partition(":")
        pr = Problem(tree, name, variant or None)
        for r in pr.pgen_info().reads:
            e = _entry(blocks, r.block, r.name)
            if e["origin"] == "core" and e["read_at"]:
                e["origin"] = "core+generator"
            else:
                e["origin"] = "generator"
            e["type"] = e["type"] or r.kind
            e["required"] |= r.required
            e["default"] = e["default"] if e["default"] is not None else r.default
            e["read_at"].append(f"src/pgen/{pr.pgen_name}.cpp:{r.line}")
        block = None
        for line in pr.template_path.read_text().splitlines():
            m = _BLOCK.match(line)
            if m:
                block = m.group(1).strip()
                continue
            m = _ENTRY.match(line)
            if not (m and block):
                continue
            value = line.split("=", 1)[1].split("#", 1)[0].strip()
            ph = _PLACEHOLDER.match(value)
            key = m.group(2)
            par = pr.params.get(ph.group(1) if ph else "") or \
                (pr.params.get(key) if block == "problem" else None)
            if key in blocks.get(block, {}) or par:
                e = _entry(blocks, block, key)
                e["template"] = ph.group(1) if ph else value
                if par:
                    e.update(param=par.name, doc=par.doc or e.get("doc"), unit=par.unit,
                             kind=par.kind, param_default=par.default)
    return {"source": "athenapp" if sch else "scan", "problem": problem, "blocks": blocks}


def cli(tree, a, out):
    d = dictionary(tree, a.problem)
    out.put("keys", d)
    if not out.as_json:
        n = sum(len(v) for v in d["blocks"].values())
        print(f"{n} keys in {len(d['blocks'])} blocks (core from {d['source']}"
              + (f", generator of {a.problem})" if a.problem else ")"))
        for b in sorted(d["blocks"]):
            print(f"  <{b}>  {', '.join(sorted(d['blocks'][b]))}")
    return out.done()
