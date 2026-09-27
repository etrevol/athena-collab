"""ath check: is this run fit to be used? Every answer is a number and a verdict.

ok / warn / FAIL / info, and "no data" when the run cannot answer - an unfinished run is
unanswered, never passed.
"""

from __future__ import annotations

import json

import numpy as np

from .analysis import RunData

ORDER = {"FAIL": 0, "warn": 1, "no data": 2, "ok": 3, "info": 4}


def worst(checks) -> str:
    graded = [c["status"] for c in checks if c["status"] in ("FAIL", "warn", "ok")]
    return min(graded, key=ORDER.get) if graded else "no data"


def _row(status, name, value, detail):
    return {"status": status, "name": name, "value": value, "detail": detail}


def check(tree, run) -> dict:
    rd = RunData(run)
    st = run.status()
    rows = []
    status = st.get("status", "unknown")
    if status == "completed":
        rows.append(_row("ok", "finished", status, st.get("reason") or ""))
    elif status in ("running", "queued"):
        rows.append(_row("no data", "finished", status, "still " + status))
    elif status == "stopped":
        rows.append(_row("warn", "finished", status, st.get("reason") or ""))
    else:
        rows.append(_row("FAIL", "finished", status, st.get("reason") or ""))

    expect = {}
    pr = None
    try:
        pr = run.problem(tree)
        spec = rd.spec
        expect = pr.model.health(spec["params"], pr.derive(spec["params"])) \
            if hasattr(pr.model, "health") else {}
    except Exception:                                         # noqa: BLE001
        pass

    # floors and finiteness, by scanning snapshots
    fl = rd.floors()
    if fl:
        bad = [f for f in fl if f["n_dfloor"] or f["n_pfloor"]]
        finite = all(f["finite"] for f in fl)
        if bad:
            b = bad[0]
            rows.append(_row("FAIL", "floors", max(f["n_dfloor"] + f["n_pfloor"] for f in fl),
                             f"first at {b['orbits']:.2f} orbits: {b['n_dfloor']} cells on dfloor, "
                             f"{b['n_pfloor']} on pfloor ({len(fl)} snapshots scanned)"))
        else:
            rows.append(_row("ok", "floors", 0,
                             f"no cell on dfloor or pfloor in {len(fl)} snapshots; "
                             f"rho_min = {min(f['rho_min'] for f in fl):.3g}"))
        rows.append(_row("ok" if finite else "FAIL", "finite", finite,
                         "all sampled snapshots finite" if finite else "NaN or Inf in a snapshot"))
    else:
        rows.append(_row("no data", "floors", None, "no snapshots"))

    # mass
    h = rd.hst
    col = expect.get("mass_column", "mass")
    if h is not None and col in h and len(h[col]) > 1 and h[col][0]:
        drift = float(h[col][-1] / h[col][0] - 1.0)
        warn, fail = expect.get("mass_drift_warn"), expect.get("mass_drift_fail")
        if warn is None:
            rows.append(_row("info", f"{col} change", drift, "not conserved here (viscous or open)"))
        else:
            s = "FAIL" if abs(drift) > fail else ("warn" if abs(drift) > warn else "ok")
            rows.append(_row(s, f"{col} drift", drift, f"|dm/m0| {abs(drift):.2e}; warn above "
                             f"{warn:.0e}, fail above {fail:.0e}"))
    else:
        rows.append(_row("no data", "mass", None, f"no '{col}' column in the history"))
    if h is not None and "mass" in h and col != "mass" and h["mass"][0]:
        rows.append(_row("info", "total mass change", float(h["mass"][-1] / h["mass"][0] - 1.0),
                         "built-in column: includes the ambient and boundary exchange"))

    # timestep
    lg = rd.log
    if len(lg) >= 10:
        dt = lg[:-1, 2] if len(lg) > 11 else lg[:, 2]       # the last step is cut to tlim
        dt0 = float(np.median(lg[2:10, 2]))
        drop = dt0 / float(np.min(dt))
        s = "FAIL" if drop > 100 else ("warn" if drop > 10 else "ok")
        rows.append(_row(s, "timestep", drop, f"dt fell {drop:.1f}x below its start "
                         f"(dt0 = {dt0:.3g}, min {float(np.min(dt)):.3g})"))
        dth, dtp = lg[:, 3], lg[:, 4]
        if np.all(np.isfinite(dtp)) and np.any(dtp < 1e100):
            frac = float(np.mean(dtp < dth))
            rows.append(_row("info", "viscous-limited", frac,
                             f"{100 * frac:.0f}% of summaries have dt_parabolic < dt_hyperbolic"))
        span = lg[-1, 1] - lg[0, 1]
        if span > 0:
            rows.append(_row("info", "cycles per orbit", (lg[-1, 0] - lg[0, 0]) / span * rd.unit,
                             "a collapsed run shows this climbing"))
    else:
        rows.append(_row("no data", "timestep", None, "fewer than 10 cycle summaries in log.txt"))

    metrics = {}
    if pr is not None and hasattr(pr.model, "metrics"):
        try:
            metrics = pr.model.metrics(h, rd.spec["params"], pr.derive(rd.spec["params"]))
        except Exception:                                     # noqa: BLE001
            metrics = {}
    if rd.cylindrical and rd.frame_index():
        try:
            md = rd.modes()
            a1 = md["A"][:, 0]
            metrics["A1_final"] = float(a1[-1])
            metrics["A1_max"] = float(a1.max())
        except Exception:                                     # noqa: BLE001
            pass
    result = {"verdict": worst(rows), "checks": rows, "metrics": metrics}
    (run.dir / "health.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
    return result
