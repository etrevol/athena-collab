"""ath theory: a problem's predictions, and with --audit the independent check of each.

Predictions are cached by parameter set, because the eigenvalue problems behind some of
them take seconds. The audit also calibrates against every finished run it can find,
including runs made before ath, and writes results/analysis/theory-<problem>/audit.md.
"""

from __future__ import annotations

import hashlib
import json

from . import hst as hst_mod
from . import registry
from .problem import Problem


def _cache_path(tree, pr, params):
    key = hashlib.sha1((pr.label + json.dumps(params, sort_keys=True, default=str)
                        + (pr.dir / "theory.py").read_text()).encode()).hexdigest()[:12]
    return tree.state / "cache" / f"theory-{pr.name}-{key}.json"


def predictions(tree, pr, params, derived) -> list[dict]:
    if pr.theory is None or not hasattr(pr.theory, "predictions"):
        return []
    cache = _cache_path(tree, pr, params)
    if cache.is_file():
        return json.loads(cache.read_text())
    rows = pr.theory.predictions(params, derived)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(rows, default=str))
    return rows


def _runs_for_calibration(tree, pr):
    out = []
    roots = [tree.results]
    main = tree.root.parent / "athena-collab" / "results"
    if main.is_dir() and main.resolve() != tree.results.resolve():
        roots.append(main)
    for root in roots:
        for path, legacy in registry.iter_run_dirs(root, legacy=True):
            e = registry.Entry(path, legacy)
            spec = e.spec()
            if spec.get("problem") not in (pr.name, pr.pgen_name, None):
                continue
            params = dict(pr.defaults())
            params.update({k: v for k, v in e.params().items() if isinstance(v, (int, float))})
            # seeded runs drain through the instability and say nothing about viscosity
            name = str(path)
            if "noise" in name or "seed" in name or params.get("pert_amp"):
                continue
            f = hst_mod.find(path / "data")
            if not f:
                continue
            try:
                d = pr.derive(params)
            except Exception:                                  # noqa: BLE001
                continue
            out.append((f"{path.parent.name}/{path.name}", params, hst_mod.read(f), d["P_orb"]))
    return out


def run(tree, a, out):
    from .cli import overrides
    pr = Problem(tree, a.problem, a.variant)
    params, _ = pr.resolve(overrides(a.set))
    d = pr.derive(params)
    rows = predictions(tree, pr, params, d)
    out.put("predictions", rows)
    out.say(f"{pr.label}: predictions")
    table = [[r["name"], f"{r['value']:.6g}" if isinstance(r["value"], (int, float)) else r["value"],
              r["unit"], r["status"], r.get("note", "")] for r in rows]
    out.table(table, ["prediction", "value", "unit", "status", "note"])
    if not a.audit:
        out.say("\nstatus: exact = identity of the model; scale = sets the order of magnitude only;"
                " solved = numerical solution of the linear problem. --audit checks each.")
        return out.done()
    if not hasattr(pr.theory, "audit"):
        out.say("this problem has no audit")
        return out.done()
    calib = pr.theory.viscous_calibration(_runs_for_calibration(tree, pr)) \
        if hasattr(pr.theory, "viscous_calibration") else []
    out.say("\nauditing (the eigenvalue checks take a minute)...")
    audit = pr.theory.audit(params, d, calib)
    out.put("audit", audit)
    out.table([[r["status"], r["prediction"], r["detail"]] for r in audit],
              ["", "prediction", "check"])
    target = tree.results / "analysis" / f"theory-{pr.name}"
    target.mkdir(parents=True, exist_ok=True)
    lines = [f"# Theory audit: {pr.label}", "", "| | prediction | check |", "|---|---|---|"]
    lines += [f"| {r['status']} | {r['prediction']} | {r['detail']} |" for r in audit]
    (target / "audit.md").write_text("\n".join(lines) + "\n")
    (target / "audit.json").write_text(json.dumps({"predictions": rows, "audit": audit},
                                                  indent=2, default=str))
    out.say(f"\nwritten {tree.rel(target / 'audit.md')}")
    return out.done(1 if any(r["status"] == "FAIL" for r in audit) else 0)
