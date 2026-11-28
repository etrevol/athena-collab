"""The l = const torus around a point mass in 3D: geometry, pre-run checks, cost.

Code units GM = r_c = rho_max = 1: velocities in v_K(r_c), one orbit at r_c is 2 pi.
ath calls derive, inputs, checks, cost, health and summary.
"""

from __future__ import annotations

import math

import numpy as np


def derive(p: dict) -> dict:
    r_in, gamma = p["r_in"], p["gamma"]
    n = 1.0 / (gamma - 1.0)
    c = 0.5 / r_in**2 - 1.0 / r_in               # h(r_in, pi/2) = 0 with GM = r_c = 1
    h_max = c + 0.5
    # outer edge: c R^2 + R - 1/2 = 0 in the mid-plane
    r_out = (-1.0 - math.sqrt(1.0 + 2.0 * c)) / (2.0 * c) if c < 0 else math.inf
    # highest point of the surface, at R = 1: GM / r = 1/2 - c
    r_top = 1.0 / (0.5 - c) if c < 0.5 else math.inf
    z_top = math.sqrt(max(r_top**2 - 1.0, 0.0))
    return dict(n_poly=n, C=c, h_max=h_max, r_out=r_out, z_top=z_top,
                theta_top=math.atan2(z_top, 1.0), P_orb=2.0 * math.pi,
                cs_c=math.sqrt(gamma * h_max / (n + 1.0)), x1rat=(p["x1max"] / p["x1min"]) ** (1.0 / p["nx1"]))


def time_unit(p: dict, d: dict) -> float:
    return d["P_orb"]


def profiles(p: dict, d: dict, r) -> dict:
    """The mid-plane torus over the atmosphere, for the profile figures."""
    r = np.asarray(r, dtype=float)
    h = d["C"] + 1.0 / r - 0.5 / r**2
    rho_a = p["rho_atm"] * r**-1.5
    rho_t = np.where(h > 0, np.clip(h, 0, None) / d["h_max"], 0.0) ** d["n_poly"]
    inside = rho_t > rho_a
    return dict(rho=np.where(inside, rho_t, rho_a),
                press=np.where(inside, rho_t * np.clip(h, 0, None) / (d["n_poly"] + 1.0), rho_a / (2.5 * r)),
                vel3=np.where(inside, 1.0 / r, 0.0))


def inputs(p: dict, d: dict) -> dict:
    tlim = p["orbits"] * d["P_orb"]
    frames = max(int(p["frames"]), 2)
    return dict(
        tlim=tlim, out1_dt=tlim / (frames - 1), out2_dt=d["P_orb"] / 20.0, cfl=p["cfl"],
        nx1=p["nx1"], nx2=p["nx2"], nx3=p["nx3"], x1min=p["x1min"], x1max=p["x1max"],
        x1rat=round(d["x1rat"], 10), x2min=round(math.pi / 2 - p["theta_half"], 10),
        x2max=round(math.pi / 2 + p["theta_half"], 10), gamma=p["gamma"], dfloor=p["dfloor"],
        pfloor=p["pfloor"], r_in=p["r_in"], rho_atm=p["rho_atm"], pert_amp=p["pert_amp"],
        pert_m=p["pert_m"], _drop=[],
    )


def checks(p: dict, d: dict) -> list[tuple[str, str, str]]:
    out = []

    def add(ok, name, detail, warn=False):
        out.append(("ok" if ok else ("warn" if warn else "FAIL"), name, detail))

    add(0.0 < p["r_in"] < 1.0, "torus inside r_c", f"0 < r_in = {p['r_in']} < r_c = 1")
    add(p["x1min"] < p["r_in"] and p["x1max"] > d["r_out"], "domain encloses the torus radially",
        f"x1 = [{p['x1min']}, {p['x1max']}], torus [{p['r_in']}, {d['r_out']:.3f}]")
    add(p["theta_half"] > 1.2 * d["theta_top"], "domain encloses the torus in theta",
        f"pi/2 +- {p['theta_half']}, torus surface reaches pi/2 +- {d['theta_top']:.3f}")
    add(p["gamma"] > 1.0, "adiabatic index", f"gamma = {p['gamma']:.4g} > 1")
    add(p["rho_atm"] * p["x1max"]**-1.5 > p["dfloor"], "atmosphere above the floor",
        f"rho_atm (x1max / r_c)^(-3/2) = {p['rho_atm'] * p['x1max']**-1.5:.3g} > dfloor {p['dfloor']:.3g}")
    add(p["nx3"] >= 4 * max(int(p["pert_m"]), 1), "azimuth resolves the seed",
        f"{p['nx3']} cells for m = {p['pert_m']}", warn=True)
    return out


def cost(p: dict, d: dict) -> dict:
    """Cycles and bytes; the timestep is set by the atmosphere's sound speed at x1min."""
    r0 = p["x1min"]
    dth = 2.0 * p["theta_half"] / p["nx2"]
    dr = r0 * (d["x1rat"] - 1.0)
    cs_atm = math.sqrt(p["gamma"] / (2.5 * r0))
    v = max(cs_atm, 1.0 / p["r_in"] + d["cs_c"])
    dt = p["cfl"] * min(dr, r0 * dth) / v
    tlim = p["orbits"] * d["P_orb"]
    cells = p["nx1"] * p["nx2"] * p["nx3"]
    return dict(
        dt=dt, cycles=tlim / dt,
        bytes=int(p["frames"]) * cells * 5 * 4 + p["orbits"] * 20 * 300,
        # 3D spherical polar, vl2, one process: ~1.5e6 zone-cycles/s on this machine
        seconds=cells * tlim / dt / 1.5e6,
    )


def health(p: dict, d: dict) -> dict:
    """The seeded mode moves torus mass across the 10 rho_atm line: no drift threshold."""
    return dict(mass_column="torus_mass", mass_drift_warn=None, mass_drift_fail=None)


def summary(p: dict, d: dict) -> list[str]:
    return [
        f"torus      r = [{p['r_in']}, {d['r_out']:.3f}] r_c in the mid-plane, top at z = {d['z_top']:.3f}",
        f"grid       {p['nx1']} x {p['nx2']} x {p['nx3']}, r = [{p['x1min']}, {p['x1max']}] "
        f"(ratio {d['x1rat']:.4f}), theta = pi/2 +- {p['theta_half']}",
        f"thermal    c_s at r_c = {d['cs_c']:.3f} v_K, Mach {1.0 / d['cs_c']:.1f}",
        f"seed       rho (1 + {p['pert_amp']} cos({p['pert_m']} phi)) inside the torus",
    ]
