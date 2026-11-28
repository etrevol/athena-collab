"""The catalogue: which runs each check needs, and how each check reads them.

A check returns rows {group, name, status, value, detail}; status is ok, warn, FAIL,
info or "no data". "no data" is never a pass: it names what is missing and why.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from .. import frames as fr
from .. import hst as hst_mod
from .. import logparse

QUICK, FULL = "quick", "full"


@dataclass
class Case:
    name: str
    group: str
    overrides: dict
    after: list = field(default_factory=list)
    restart_from: tuple | None = None       # (case, n): start from that case's n-th restart dump
    variant: str | None = None


def row(group, name, status, value, detail):
    return {"group": group, "name": name, "status": status, "value": value, "detail": detail}


# -- reading case output ----------------------------------------------------------------------

def last_frame(run, out=1):
    idx = fr.index(run.data, out)
    return fr.read(idx[-1][1]) if idx else None


def frame_at(run, k, out=1):
    idx = fr.index(run.data, out)
    return fr.read(idx[k][1]) if len(idx) > k else None


def history(run):
    f = hst_mod.find(run.data)
    return hst_mod.read(f) if f else None


def max_rel_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Largest difference relative to the field's own largest magnitude.

    Cell by cell, two round-off values near zero (v_r in an equilibrium) differ by 100%.
    """
    if a.shape != b.shape:
        return math.inf
    scale = float(max(np.max(np.abs(a)), np.max(np.abs(b))))
    if scale == 0.0:
        return 0.0
    return float(np.max(np.abs(a - b)) / scale)


def compare_runs(ra, rb) -> tuple[float, str]:
    """Largest relative difference between two runs: history columns and last snapshot."""
    worst, where = 0.0, ""
    ha, hb = history(ra), history(rb)
    if ha is None or hb is None:
        return math.inf, "missing history"
    # rows at the same times: a run continued from a dump starts its history there
    ta, tb = np.round(ha["time"], 12), np.round(hb["time"], 12)
    common, ia, ib = np.intersect1d(ta, tb, return_indices=True)
    if len(common) < 2:
        return math.inf, "no common history times"
    for c in ha:
        if c in hb and c != "dt":
            d = max_rel_diff(ha[c][ia], hb[c][ib])
            if d > worst:
                worst, where = d, f"history {c}"
    fa, fb = last_frame(ra), last_frame(rb)
    if fa is None or fb is None:
        return math.inf, "missing snapshot"
    if abs(fa["time"] - fb["time"]) > 1e-12 * max(abs(fa["time"]), 1.0):
        return math.inf, f"last snapshots at different times ({fa['time']} vs {fb['time']})"
    for k in fa:
        if isinstance(fa[k], np.ndarray) and k in fb and fa[k].ndim == 2:
            d = max_rel_diff(fa[k], fb[k])
            if d > worst:
                worst, where = d, f"snapshot {k}"
    return worst, where


def bitwise_row(group, name, d, where):
    if d == 0.0:
        return row(group, name, "ok", 0.0, "bitwise identical (history and last snapshot)")
    if d < 1e-12:
        return row(group, name, "warn", d, f"round-off only: {d:.2e} in {where}")
    return row(group, name, "FAIL", d, f"differ by {d:.3g} in {where}")


def torus_moments(run, rho_atm, mass_column):
    """Grid-robust answers of a run: mass change, mass-weighted mean radius and width.

    Integrals over the torus do not depend on where the cell centres fall, so runs on
    different domains or grids compare without interpolation.
    """
    f = last_frame(run)
    h = history(run)
    x = f["x1v"]
    w = np.clip(radial_mean(f) - rho_atm, 0.0, None) * x          # cylindrical ring mass
    rbar = float((w * x).sum() / w.sum())
    width = float(np.sqrt((w * (x - rbar) ** 2).sum() / w.sum()))
    drift = float(h[mass_column][-1] / h[mass_column][0] - 1.0) if h is not None and mass_column in h else float("nan")
    return {"mass change": drift, "mean radius": rbar, "width": width}


def radial_mean(f, name="rho"):
    return np.nanmean(f[name], axis=0)


def restrict(fine: np.ndarray, r_fine: np.ndarray) -> np.ndarray:
    """Volume-weighted average of cell pairs onto the grid of half the resolution."""
    n = len(fine) // 2
    w = r_fine[: 2 * n].reshape(n, 2)
    v = fine[: 2 * n].reshape(n, 2)
    return (v * w).sum(axis=1) / w.sum(axis=1)


def observed_order(errors: list[float], ratio: float = 2.0) -> list[float]:
    return [math.log(errors[i] / errors[i + 1]) / math.log(ratio)
            if errors[i] > 0 and errors[i + 1] > 0 else float("nan")
            for i in range(len(errors) - 1)]


def gci(f1, f2, f3, ratio=2.0, fs=1.25):
    """Roache's grid convergence index on the finest grid; f1 finest."""
    e21, e32 = f2 - f1, f3 - f2
    if e21 == 0 or e32 == 0 or (e32 / e21) <= 0:
        return None
    p = math.log(abs(e32 / e21)) / math.log(ratio)
    g12 = fs * abs(e21 / f1 if f1 else e21) / (ratio**p - 1)
    g23 = fs * abs(e32 / f2 if f2 else e32) / (ratio**p - 1)
    return {"p": p, "gci_fine": g12, "asymptotic": g23 / (ratio**p * g12) if g12 else float("nan"),
            "extrapolated": f1 + e21 / (1 - ratio**p) if ratio**p != 1 else f1}


# -- the catalogue ---------------------------------------------------------------------------------

# output-only keys: a problem without them loses nothing by their absence
_OUTPUT_ONLY = {"digits", "uov_frames"}


def fit(cases: list[Case], params_of) -> list[Case]:
    """The cases a problem can run: output-only keys it lacks are dropped, and a case that
    needs any other parameter it does not declare is left out rather than run as another.
    params_of(variant) gives the parameters of the problem or of one of its variants."""
    if params_of is None:
        return cases
    out = []
    for c in cases:
        params = params_of(c.variant)
        missing = {k for k in c.overrides if "/" not in k and k not in params}
        missing -= _OUTPUT_ONLY
        if c.overrides.get("restart_every") == 0.0:
            missing.discard("restart_every")
        if missing:
            continue
        c.overrides = {k: v for k, v in c.overrides.items() if "/" in k or k in params}
        out.append(c)
    names = {c.name for c in out}
    return [c for c in out if all(a in names for a in c.after)]


def plan(decl: dict, profile: str, params_of=None) -> list[Case]:
    return fit(_plan(decl, profile), params_of)


def _plan(decl: dict, profile: str) -> list[Case]:
    inv = dict(decl.get("inviscid", {}))
    exact = {"digits": 17, "restart_every": 0.0, "uov_frames": 0}
    cases: list[Case] = []

    if decl.get("printed"):
        cases.append(Case("printed", "consistency",
                          {"nx1": 32, "nx2": 8, "time/nlim": 0, "orbits": 0.001, "frames": 1, **exact}))

    if decl.get("equilibrium"):
        for n in (64, 128, 256):
            cases.append(Case(f"residual{n}", "equilibrium",
                              {**inv, "nx1": n, "nx2": 16, "time/nlim": 1, "orbits": 0.001, "frames": 2,
                               "output1/dt": -1, "output1/dcycle": 1, **exact}))

    short = {**inv, "nx1": 64, "nx2": 64, "orbits": 0.2, "frames": 2, **exact}
    cases += [
        Case("blocks1", "invariance", dict(short)),
        Case("blocks4", "invariance", {**short, "mb1": 32, "mb2": 32}),
        Case("repeat", "invariance", dict(short)),
        Case("restart_full", "invariance", {**short, "restart_every": 0.1}),
        Case("restart_resumed", "invariance", {**short, "restart_every": 0.1},
             after=["restart_full"], restart_from=("restart_full", 0)),
    ]

    # 128 radial cells: at 64 the gap inside r_in has two and empties to the pressure floor
    if decl.get("symmetry") == "axisymmetric":
        cases.append(Case("symmetry", "symmetry",
                          {**inv, "nx1": 128, "nx2": 64, "orbits": 2.0, "frames": 9, **exact}))

    if profile != FULL:
        return cases

    base10 = {**inv, "orbits": 10.0, "frames": 2, "digits": 12, "restart_every": 0.0}
    for n in (64, 128, 256, 512):
        cases.append(Case(f"grid{n}", "convergence", {**base10, "nx1": n, "nx2": n}))
    for c in (0.4, 0.2, 0.1):
        cases.append(Case(f"cfl{c}", "temporal",
                          {**inv, "nx1": 128, "nx2": 128, "orbits": 2.0, "frames": 2,
                           "digits": 12, "restart_every": 0.0, "cfl": c}))
    for par, values in decl.get("scan", {}).items():
        for v in values:
            cases.append(Case(f"scan_{par}_{v}", "sensitivity",
                              {**base10, "nx1": 128, "nx2": 128, par: v}))
    cases.append(Case("long", "conservation",
                      {**inv, "nx1": 128, "nx2": 128, "orbits": 100.0, "frames": 11,
                       "restart_every": 25.0}))
    cases.append(Case("mpi4", "invariance", {**short, "mb1": 32, "mb2": 32, "mpi": 4}))
    if decl.get("viscous"):
        cases.append(Case("viscous", "viscous",
                          {"nx1": 128, "nx2": 128, **{k: v for k, v in decl["viscous"].items() if k != "ratio"},
                           "orbits": 100.0, "frames": 11, "restart_every": 25.0}))
    if decl.get("ppi_variant"):
        seed = decl.get("ppi_seed", {})
        for m in decl.get("ppi_modes", [1, 2, 3]):
            cases.append(Case(f"ppi_m{m}", "instability",
                              {**inv, "nx1": 128, "nx2": 128, "orbits": 7.0, "frames": 57,
                               "digits": 10, "restart_every": 0.0, **seed, "pert_m": m},
                              variant=decl["ppi_variant"]))
    return cases


# -- the analyses -----------------------------------------------------------------------------------

_PRINTED = re.compile(r"^\s*(?P<label>[A-Za-z][^:]*?):\s+(?P<value>[-+0-9.eE]+)")


def analyse(ctx, runs: dict, profile: str) -> list[dict]:
    """runs: case name -> Run (finished or not)."""
    out = []
    status = {k: r.status().get("status") for k, r in runs.items()}

    def done(*names):
        missing = [n for n in names if status.get(n) != "completed"]
        return missing

    decl, pr, d = ctx["decl"], ctx["problem"], ctx["derived"]

    # consistency: C++ against Python, and the input against the generator
    inp = pr.render(ctx["params"], d)
    bad = [c for c in pr.validate(inp) if c[0] == "FAIL"]
    out.append(row("consistency", "input vs generator", "FAIL" if bad else "ok", len(bad),
                   "; ".join(f"{n}: {x}" for _, n, x in bad) or
                   "every <problem> key is read, every required key is set"))
    if "printed" in runs:
        if done("printed"):
            out.append(row("consistency", "printed vs model", "no data", None,
                           f"case 'printed' is {status.get('printed')}"))
        else:
            text = (runs["printed"].dir / "log.txt").read_text(errors="replace")
            printed = {}
            for line in text.splitlines():
                m = _PRINTED.match(line)
                if m:
                    printed[m.group("label").strip()] = float(m.group("value"))
            dm = pr.derive(runs["printed"].spec()["params"])
            worst, name, rows_ = 0.0, "", []
            for label, key in decl["printed"].items():
                if label not in printed:
                    rows_.append(f"'{label}' not printed")
                    continue
                rel = abs(printed[label] - dm[key]) / max(abs(dm[key]), 1e-300)
                if rel > worst:
                    worst, name = rel, key
            # six significant digits are printed
            s = "ok" if worst < 1e-5 and not rows_ else "FAIL"
            out.append(row("consistency", "printed vs model", s, worst,
                           f"{len(decl['printed'])} quantities; worst {name} at {worst:.1e}"
                           + (f"; {', '.join(rows_)}" if rows_ else "")))

    # equilibrium: acceleration left after one step, by zone, on three grids
    names = [n for n in ("residual64", "residual128", "residual256") if n in runs]
    if names:
        missing = done(*names)
        if missing:
            out.append(row("equilibrium", "one-step residual", "no data", None,
                           f"not completed: {', '.join(missing)}"))
        else:
            zones = {"core": [], "surface": [], "ambient": []}
            for n in names:
                f0, f1 = frame_at(runs[n], 0), frame_at(runs[n], 1)
                dt = f1["time"] - f0["time"]
                x = f0["x1v"]
                dr = x[1] - x[0]
                accel = (np.abs(f1["vel1"] - f0["vel1"]) / dt).mean(axis=0) / (d["beta"] / x**2)
                rho0 = f0["rho"].mean(axis=0)
                # the reconstruction stencil reaches three cells: that far the edge is felt
                edge = (np.abs(x - d["r_in"]) <= 3 * dr) | (np.abs(x - d["r_out"]) <= 3 * dr)
                inner = (x > x[0] + 2 * dr) & (x < x[-1] - 2 * dr)
                # outside [r_in, r_out] by geometry: the torus's own tail is thinner than the
                # ambient near r_out, so a density criterion would count it as background
                outside = (x < d["r_in"]) | (x > d["r_out"])
                masks = {"core": rho0 > 0.1,
                         "surface": (edge | ~outside) & ~(rho0 > 0.1),
                         "ambient": outside & ~edge & inner}
                for z, m in masks.items():
                    agg = np.max if z == "ambient" else np.mean
                    zones[z].append(float(agg(accel[m])) if m.any() else float("nan"))
            for z, errs in zones.items():
                orders = observed_order(errs)
                val = orders[-1] if orders else float("nan")
                detail = (f"|a_r|/g = {' / '.join(f'{e:.2e}' for e in errs)} at 64 / 128 / 256")
                if z == "core":
                    detail += f"; order {' / '.join(f'{o:.2f}' for o in orders)}"
                    s = "ok" if val > 1.5 else ("warn" if val > 1.0 else "FAIL")
                elif z == "ambient":
                    val = max(errs)
                    s = "ok" if val < 1e-10 else "FAIL"
                    detail = (f"max |a_r|/g = {' / '.join(f'{e:.1e}' for e in errs)}: the background "
                              f"away from the torus and the boundaries must be a discrete equilibrium")
                else:
                    detail += (f"; order {' / '.join(f'{o:.2f}' for o in orders)} (everything in the torus "
                               f"below 0.1 of the peak, and three cells beyond its edges; a lower order is expected)")
                    s = "info"
                out.append(row("equilibrium", f"residual, {z}", s, val, detail))

    # invariance: the answer must not depend on how the work was cut up or interrupted
    for a, b, name in (("blocks1", "blocks4", "1 vs 4 MeshBlocks"),
                       ("blocks1", "repeat", "determinism (same run twice)"),
                       ("restart_full", "restart_resumed", "restart vs uninterrupted"),
                       ("blocks4", "mpi4", "MPI 4 ranks vs serial")):
        if a not in runs or b not in runs:
            continue
        missing = done(a, b)
        if missing:
            reason = runs[missing[0]].status().get("reason") or status.get(missing[0])
            out.append(row("invariance", name, "no data", None, f"{missing[0]}: {reason}"))
            continue
        dd, where = compare_runs(runs[a], runs[b])
        out.append(bitwise_row("invariance", name, dd, where))

    # symmetry: an axisymmetric start must stay axisymmetric
    if "symmetry" in runs:
        if done("symmetry"):
            out.append(row("symmetry", "axisymmetry kept", "no data", None, status.get("symmetry")))
        else:
            from ..analysis import RunData
            md = RunData(runs["symmetry"]).modes()
            a = float(np.max(md["A"]))
            out.append(row("symmetry", "axisymmetry kept", "ok" if a < 1e-10 else "FAIL", a,
                           f"max |A_m|/A_0 over m = 1..4 and {len(md['orbits'])} snapshots: {a:.1e}"))

    if profile != FULL:
        return out

    # spatial convergence of the radial profile and of the mass drift
    levels = [n for n in (64, 128, 256, 512) if f"grid{n}" in runs]
    missing = done(*[f"grid{n}" for n in levels])
    if not levels:
        pass
    elif missing:
        out.append(row("convergence", "spatial", "no data", None, f"not completed: {', '.join(missing)}"))
    else:
        profs = []
        for n in levels:
            f = last_frame(runs[f"grid{n}"])
            profs.append((f["x1v"], radial_mean(f)))
        errs = []
        for (rc, pc), (rf_, pf) in zip(profs[:-1], profs[1:]):
            errs.append(float(np.mean(np.abs(restrict(pf, rf_) - pc)) / np.mean(np.abs(pc))))
        orders = observed_order(errs)
        o = orders[-1] if orders else float("nan")
        out.append(row("convergence", "radial profile, self-convergence",
                       "ok" if 1.5 <= o <= 2.6 else "warn", o,
                       f"L1 differences {' / '.join(f'{e:.2e}' for e in errs)}; order "
                       f"{' / '.join(f'{x:.2f}' for x in orders)}"))
        col = decl.get("mass_column", "mass")
        drift = []
        for n in levels:
            h = history(runs[f"grid{n}"])
            drift.append(float(h[col][-1] / h[col][0] - 1.0))
        g = gci(drift[-1], drift[-2], drift[-3]) if len(drift) >= 3 else None
        detail = f"drift of {col} after 10 orbits: {' / '.join(f'{x:.2e}' for x in drift)}"
        if g:
            detail += (f"; order {g['p']:.2f}, GCI_fine {g['gci_fine']:.2e}, "
                       f"asymptotic ratio {g['asymptotic']:.2f}")
        out.append(row("convergence", f"{col} drift", "info", drift[-1], detail))
        # the error of each level against the next finer one; the scans run at 128^2
        ctx["discretisation_error"] = dict(zip(levels[:-1], errs)).get(128, errs[-1])

    cfls = [c for c in ("cfl0.4", "cfl0.2", "cfl0.1") if c in runs]
    if cfls:
        missing = done(*cfls)
        if missing:
            out.append(row("temporal", "CFL ladder", "no data", None, f"not completed: {', '.join(missing)}"))
        else:
            pr_ = [radial_mean(last_frame(runs[c])) for c in cfls]
            errs = [float(np.mean(np.abs(pr_[i] - pr_[i + 1])) / np.mean(np.abs(pr_[i + 1])))
                    for i in range(len(pr_) - 1)]
            orders = observed_order(errs)
            out.append(row("temporal", "CFL ladder", "info", orders[-1] if orders else None,
                           f"differences {' / '.join(f'{e:.2e}' for e in errs)}; order "
                           f"{' / '.join(f'{x:.2f}' for x in orders)} (spatial error unchanged "
                           f"between rungs, so this isolates the integrator)"))

    scans = sorted(n for n in runs if n.startswith("scan_"))
    if scans:
        col = decl.get("mass_column", "mass")
        ra = ctx["params"]["rho_atm"]
        need = ["grid128", "grid256"]
        if done(*need):
            out.append(row("sensitivity", "baseline", "no data", None, "grid128 and grid256 are needed"))
        else:
            m128 = torus_moments(runs["grid128"], ra, col)
            m256 = torus_moments(runs["grid256"], ra, col)
            # the discretisation uncertainty of each answer at the scans' resolution; a mass
            # change below the problem's own health threshold is no change at all
            tol = {k: abs(m128[k] - m256[k]) for k in m128}
            if hasattr(pr.model, "health"):
                p10 = dict(ctx["params"], orbits=runs["grid128"].spec()["params"].get("orbits", 10.0))
                floor = (pr.model.health(p10, d).get("mass_drift_warn") or 0.0) \
                    * min(p10["orbits"] / 100.0, 1.0)
                tol["mass change"] = max(tol["mass change"], floor)
            for n in scans:
                if done(n):
                    out.append(row("sensitivity", n[5:], "no data", None,
                                   runs[n].status().get("reason") or status.get(n)))
                    continue
                pn = runs[n].spec()["params"]
                m = torus_moments(runs[n], pn.get("rho_atm", ra), col)
                ratios = {k: abs(m[k] - m128[k]) / tol[k] if tol[k] else float("inf") for k in m}
                worst = max(ratios, key=ratios.get)
                s_ = "ok" if ratios[worst] <= 1.0 else "warn"
                out.append(row("sensitivity", n[5:], s_, ratios[worst],
                               "; ".join(f"{k} {m[k] - m128[k]:+.2e} (grid {tol[k]:.1e})" for k in m)
                               + f" - the largest is {ratios[worst]:.1f}x its grid uncertainty"))

    if "long" in runs:
        if done("long"):
            out.append(row("conservation", "100 orbits", "no data", None,
                           runs["long"].status().get("reason") or status.get("long")))
        else:
            col = decl.get("mass_column", "mass")
            h = history(runs["long"])
            drift = float(h[col][-1] / h[col][0] - 1.0)
            out.append(row("conservation", f"{col} over 100 orbits",
                           "ok" if abs(drift) < 1e-4 else "FAIL", drift,
                           f"|dm/m0| = {abs(drift):.2e} (healthy below 1e-4)"))
    # the domain's mass change against the mass that crossed its boundaries, accumulated
    # every cycle by the generator; a residual is mass a floor created
    for n in ("long", "viscous"):
        if n not in runs or done(n):
            continue
        h = history(runs[n])
        scale = runs[n].spec().get("derived", {}).get("mass_scale")
        if not all(c in h for c in ("mass", "m_in", "m_out")) or not scale:
            out.append(row("conservation", f"mass budget ({n})", "no data", None,
                           "needs mass, m_in and m_out in the history and mass_scale in the model"))
            continue
        res = (h["mass"] - h["mass"][0]) * scale + h["m_in"] + h["m_out"]
        rel = float(np.max(np.abs(res)) / (h["mass"][0] * scale))
        out.append(row("conservation", f"mass budget ({n})", "ok" if rel < 1e-10 else "FAIL", rel,
                       f"max |dM + m_in + m_out| / M0 = {rel:.2e}; m_in {h['m_in'][-1]:.3g}, "
                       f"m_out {h['m_out'][-1]:.3g}"))

    if "viscous" in runs:
        if done("viscous"):
            out.append(row("viscous", "accretion time scale", "no data", None, status.get("viscous")))
        else:
            h = history(runs["viscous"])
            col = decl.get("mass_column", "mass")
            p_ = runs["viscous"].spec()["params"]
            dv = pr.derive(p_)
            t = h["time"] / dv["P_orb"]
            m = h[col] / h[col][0]
            k = np.polyfit(t[m > 0.3], np.log(m[m > 0.3]), 1)[0]
            ratio = (-1.0 / k) / dv["tau_visc_orbits"] if k < 0 else float("inf")
            lo, hi = decl["viscous"]["ratio"]
            out.append(row("viscous", "mass e-folding / (r_c^2/nu)", "ok" if lo <= ratio <= hi else "warn",
                           ratio, f"{-1 / k:.0f} orbits against r_c^2/nu = {dv['tau_visc_orbits']:.0f}; "
                           f"expected {lo}-{hi}"))

    ppi = sorted(n for n in runs if n.startswith("ppi_m"))
    for n in ppi:
        m = int(n[5:])
        if done(n):
            out.append(row("instability", f"PP growth m = {m}", "no data", None, status.get(n)))
            continue
        from ..analysis import RunData
        g = RunData(runs[n]).growth(m)
        if g["efolds"] < 2:
            out.append(row("instability", f"PP growth m = {m}", "warn", g["rate"],
                           f"{g['efolds']:.1f} e-foldings below the linear ceiling: too few to fit"))
            continue
        rate = g["rate"]
        pn = runs[n].spec()["params"]
        th = pr.theory.ppi_fastest(pn, pr.derive(pn), m)["efolds_per_orbit"]
        err = rate / th - 1
        out.append(row("instability", f"PP growth m = {m}", "ok" if abs(err) < 0.1 else "FAIL", rate,
                       f"{rate:.4f} e-folds/orbit against {th:.4f} from the linear problem ({100 * err:+.1f}%)"))
    return out
