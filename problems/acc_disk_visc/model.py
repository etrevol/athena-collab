"""The l = const torus in 2D (r, phi): scalings, profiles, pre-run checks, predictions.

Everything is in the thermodynamic scaling: lengths in r_0 = chi r_g, velocities in
c_s0 = sqrt(gamma k T_0 / (mu m_p)), densities in rho_0. The run is 2D, so there is no
vertical structure: c_s / v_K is the inverse rotational Mach number here, not a thickness.

ath calls derive, inputs, checks, cost, health, summary, profiles and metrics.
Closed-form predictions live in theory.py.
"""

from __future__ import annotations

import math

import numpy as np

C_LIGHT = 2.99792458e10     # cm/s
K_B = 1.380649e-16          # erg/K
M_P = 1.67262192e-24        # g
G_GRAV = 6.67430e-8         # cm^3 g^-1 s^-2
M_SUN = 1.98841e33          # g
PC = 3.0856775814913673e18  # cm
YR = 3.15576e7              # s


def derive(p: dict) -> dict:
    gamma, cp, rc = p["gamma"], p["C_prime"], p["r_center"]
    n = 1.0 / (gamma - 1.0)
    cs0 = math.sqrt(gamma * K_B * p["T_0"] / (p["mu"] * M_P))
    r_g = 2.0 * G_GRAV * p["M_bh"] * M_SUN / C_LIGHT**2
    L_0 = p["chi"] * r_g
    beta = C_LIGHT**2 / (2.0 * p["chi"] * cs0**2)
    disc = max(1.0 - 2.0 * cp, 0.0)
    r_in = rc * (1.0 - math.sqrt(disc)) / (2.0 * cp)
    r_out = rc * (1.0 + math.sqrt(disc)) / (2.0 * cp)
    f_c = 0.5 - cp
    P_orb = 2.0 * math.pi * math.sqrt(rc**3 / beta)
    cs2_atm = p["t_atm_frac"] * beta * f_c / (rc * (n + 1.0))
    x1min = round(r_in * p["pad_in"], 2)
    x1max = round(r_out * p["pad_out"], 2)
    dr = (x1max - x1min) / p["nx1"]
    # nu(r) = alpha gamma / sqrt(beta) * (p/rho) * r^(3/2); at r_center p/rho = beta f_c / (r_c (n+1))
    nu_c = p["alpha"] * gamma * math.sqrt(beta) * f_c * math.sqrt(rc) / (n + 1.0)
    return dict(
        n_poly=n, cs0=cs0, beta=beta, r_g=r_g, L_0=L_0, t_0=L_0 / cs0,
        mass_scale=p["rho_0"] * L_0**3 / M_SUN,
        mdot_scale=p["rho_0"] * L_0**2 * cs0 * YR / M_SUN,
        r_in=r_in, r_out=r_out, f_c=f_c, P_orb=P_orb, P_orb_yr=P_orb * L_0 / cs0 / YR,
        cs2_atm=cs2_atm, p_atm=p["rho_atm"] * cs2_atm,
        mach_c=1.0 / math.sqrt((gamma - 1.0) * f_c),
        x1min=x1min, x1max=x1max, dr=dr,
        cells_inside=int((r_in - x1min) / dr), cells_outside=int((x1max - r_out) / dr),
        visc_rho_cut=p["visc_rho_cut"] or 10.0 * p["rho_atm"],
        nu_c=nu_c,
        tau_visc_orbits=(rc**2 / nu_c) / P_orb if nu_c > 0 else math.inf,
    )


def time_unit(p: dict, d: dict) -> float:
    return d["P_orb"]


# -- profiles, as the problem generator builds them --------------------------------

def _f(p, r):
    x = p["r_center"] / np.asarray(r, dtype=float)
    return x - 0.5 * x * x - p["C_prime"]


def _p_norm(p, d):
    return d["beta"] / (p["r_center"] * (d["n_poly"] + 1.0) * d["f_c"]**d["n_poly"])


def profiles(p: dict, d: dict, r) -> dict:
    """Initial rho, press, v_phi at radii r (code units)."""
    r = np.asarray(r, dtype=float)
    f = np.clip(_f(p, r), 0.0, None)
    n = d["n_poly"]
    rho = (f / d["f_c"])**n + p["rho_atm"]
    press = _p_norm(p, d) * f**(n + 1.0) + d["p_atm"]
    fp = -p["r_center"] / r**2 + p["r_center"]**2 / r**3
    dp = _p_norm(p, d) * (n + 1.0) * f**n * fp
    v2 = d["beta"] / r + (r / rho) * dp
    return dict(rho=rho, press=press, vel2=np.sqrt(np.clip(v2, 0.0, None)))


# -- the input file ----------------------------------------------------------------

def inputs(p: dict, d: dict) -> dict:
    """Values for the {placeholders} of athinput.template, plus blocks to drop."""
    P = d["P_orb"]
    tlim = p["orbits"] * P
    frames = max(int(p["frames"]), 1)
    out = dict(
        tlim=tlim,
        out1_dt=tlim / max(frames - 1, 1) if frames > 1 else 10.0 * tlim,
        out2_dt=tlim / max(int(p["uov_frames"]) - 1, 1),
        out3_dt=P / p["hst_per_orbit"],
        out4_dt=p["restart_every"] * P,
        tab_format=f"%.{int(p['digits']) - 1}e",
        cfl=p["cfl"], integrator=p["integrator"], xorder=p["xorder"],
        nx1=p["nx1"], nx2=p["nx2"], x1min=d["x1min"], x1max=d["x1max"],
        mb1=p["mb1"] or p["nx1"], mb2=p["mb2"] or p["nx2"],
        gamma=p["gamma"], dfloor=p["dfloor"], pfloor=p["pfloor"],
        r_center=p["r_center"], C_prime=p["C_prime"], alpha=p["alpha"],
        # the value is overwritten by the enrolled alpha law; it only has to be > 0,
        # because Athena++ applies viscous fluxes only when nu_iso > 0
        nu_iso=1.0 if p["alpha"] > 0 else 0.0,
        rho_atm=p["rho_atm"], t_atm_frac=p["t_atm_frac"], visc_rho_cut=d["visc_rho_cut"],
        M_bh=p["M_bh"], rho_0=p["rho_0"], T_0=p["T_0"], mu=p["mu"], chi=p["chi"],
    )
    drop = []
    if int(p["uov_frames"]) <= 0:
        drop.append("output2")
    if p["restart_every"] <= 0:
        drop.append("output4")
    out["_drop"] = drop
    return out


# -- checks before anything runs ---------------------------------------------------

def checks(p: dict, d: dict) -> list[tuple[str, str, str]]:
    out = []

    def add(ok, name, detail, warn=False):
        out.append(("ok" if ok else ("warn" if warn else "FAIL"), name, detail))

    add(0.0 < p["C_prime"] < 0.5, "closed torus", f"0 < C' = {p['C_prime']} < 0.5")
    add(p["gamma"] > 1.0, "adiabatic index", f"gamma = {p['gamma']} > 1")
    # mu is not free: it follows from the ionisation state at T_0, and cs0 ~ 1/sqrt(mu)
    # enters beta and every conversion to physical units.
    molecular, ionised = p["mu"] > 1.0, p["mu"] < 1.0
    consistent = not (molecular and p["T_0"] > 1.0e4) and not (ionised and p["T_0"] < 3.0e3)
    add(consistent, "mu matches T_0",
        f"mu = {p['mu']}, T_0 = {p['T_0']:.3g} K (0.6 above ~1e4 K, 2.3 below ~2e3 K)")
    # a torus surface on the boundary is ill posed and drains the disk
    add(d["x1min"] < d["r_in"] and d["x1max"] > d["r_out"], "domain encloses the torus",
        f"x1 = [{d['x1min']}, {d['x1max']}], torus [{d['r_in']:.4f}, {d['r_out']:.4f}]")
    add(d["cells_inside"] >= 4, "cells inside r_in",
        f"{d['cells_inside']} (want >= 4)", warn=True)
    add(d["cells_outside"] >= 8, "cells outside r_out",
        f"{d['cells_outside']} (want >= 8)", warn=True)
    add(p["rho_atm"] > p["dfloor"] and d["p_atm"] > p["pfloor"], "ambient above the floors",
        f"rho_atm {p['rho_atm']:.3g} > dfloor {p['dfloor']:.3g}, "
        f"p_atm {d['p_atm']:.3g} > pfloor {p['pfloor']:.3g}")
    add(d["visc_rho_cut"] > p["rho_atm"], "viscosity off in the ambient",
        f"visc_rho_cut {d['visc_rho_cut']:.3g} > rho_atm {p['rho_atm']:.3g}", warn=True)
    add(p["alpha"] >= 0.0, "alpha", f"alpha = {p['alpha']} >= 0")
    # viscous, measured at alpha = 0.01 over 3 orbits: with rho_atm = 1e-4 the gap inside
    # r_in empties to the pressure floor by 1.55 orbits; with pad_out = 1.25 the torus
    # pushes 0.09 M_sun out through x1max from 1.5 orbits. rho_atm=1e-3 visc_rho_cut=1e-2
    # pad_out=2 nx1=200 has neither (nx1 keeps four cells inside r_in).
    # seeded, the saturated Papaloizou-Pringle mode sloshes into the same gap: measured with
    # m = 1, rho_atm = 1e-4, the pressure floor at 5.85 orbits and a collapse at 6.2; with
    # 1e-3 clean, and the growth rate within 0.5% of the 1e-4 run
    if p.get("pert_amp", 0.0) > 0.0:
        add(p["rho_atm"] >= 1e-3, "ambient dense enough for a saturating mode",
            f"rho_atm = {p['rho_atm']:.3g}; below 1e-3 the saturated mode empties the gap inside "
            f"r_in and the run collapses near 6 orbits (use rho_atm=1e-3 visc_rho_cut=1e-2)", warn=True)
    if p["alpha"] > 0.0:
        add(p["rho_atm"] >= 1e-3, "ambient dense enough for a viscous torus",
            f"rho_atm = {p['rho_atm']:.3g}; below 1e-3 the gap inside r_in empties to the "
            f"pressure floor within two orbits (use rho_atm=1e-3 visc_rho_cut=1e-2)", warn=True)
        add(p["pad_out"] >= 2.0, "outer boundary clear of a viscous torus",
            f"pad_out = {p['pad_out']}; at 1.25 the spreading torus pushes gas out through "
            f"x1max within two orbits (use pad_out=2 nx1=200)", warn=True)
    mb1, mb2 = p["mb1"] or p["nx1"], p["mb2"] or p["nx2"]
    add(p["nx1"] % mb1 == 0 and p["nx2"] % mb2 == 0, "MeshBlocks tile the grid",
        f"{p['nx1']}x{p['nx2']} by {mb1}x{mb2}")
    add(int(p["xorder"]) == 2 or p["nghost"] > 2, "reconstruction vs ghost zones",
        f"xorder = {p['xorder']} with nghost = {p['nghost']}; PPM needs nghost > 2")
    if int(p["mpi"]) > 0:
        nblocks = (p["nx1"] // mb1) * (p["nx2"] // mb2)
        add(nblocks >= int(p["mpi"]), "a block per rank",
            f"{nblocks} MeshBlocks for {p['mpi']} ranks")
    return out


# -- what a run will cost ----------------------------------------------------------

def cost(p: dict, d: dict) -> dict:
    """Cycles and bytes, from the CFL condition as Athena++ evaluates it."""
    r = np.linspace(d["x1min"] + 0.5 * d["dr"], d["x1max"] - 0.5 * d["dr"], p["nx1"])
    prof = profiles(p, d, r)
    cs = np.sqrt(p["gamma"] * prof["press"] / prof["rho"])
    dphi = 2.0 * math.pi / p["nx2"]
    dt_hyp = p["cfl"] * float(np.min(np.minimum(d["dr"] / cs, r * dphi / (prof["vel2"] + cs))))
    dt = dt_hyp
    if p["alpha"] > 0:
        w = prof["rho"]**2 / (prof["rho"]**2 + d["visc_rho_cut"]**2)
        nu = p["alpha"] * p["gamma"] / math.sqrt(d["beta"]) * prof["press"] / prof["rho"] * r**1.5 * w
        length = np.minimum(d["dr"], r * dphi)
        dt = min(dt, p["cfl"] * 0.25 * float(np.min(length**2 / np.maximum(nu, 1e-300))))
    tlim = p["orbits"] * d["P_orb"]
    cells = p["nx1"] * p["nx2"]
    bytes_frame = cells * (4 + 5 * (int(p["digits"]) + 7))
    bytes_uov = cells * (4 + 4 * (int(p["digits"]) + 7))
    n_rst = int(p["orbits"] / p["restart_every"]) if p["restart_every"] > 0 else 0
    return dict(
        dt=dt, dt_hyperbolic=dt_hyp, cycles=tlim / dt,
        bytes=int(p["frames"]) * bytes_frame + int(p["uov_frames"]) * bytes_uov
        + n_rst * cells * 5 * 8 + p["orbits"] * p["hst_per_orbit"] * 300,
        # measured on this machine, one process alone: 3.7e6 zone-cycles/s inviscid at
        # 128^2 and 256^2, a viscous cycle 1.7x dearer; six at once run ~1.8x slower each
        seconds=cells * tlim / dt / 3.7e6 * (1.7 if p["alpha"] > 0 else 1.0),
    )


# -- what a healthy run looks like -------------------------------------------------

def health(p: dict, d: dict) -> dict:
    """Thresholds for ath check. Inviscid, the torus mass is conserved to 1e-4 per
    100 orbits in a healthy run; viscous, it is accreted and only the floors apply."""
    budget = dict(mass_scale=d["mass_scale"], mass_unit="M_sun per r_0 of height")
    # viscous, the torus accretes; seeded, the instability it was seeded for moves its mass
    if p["alpha"] > 0 or p.get("pert_amp", 0.0) > 0:
        return dict(mass_column="disk_mass", mass_drift_warn=None, mass_drift_fail=None, **budget)
    scale = max(p["orbits"] / 100.0, 1.0)
    return dict(mass_column="disk_mass", mass_drift_warn=1e-4 * scale,
                mass_drift_fail=1e-2 * scale, **budget)


def summary(p: dict, d: dict) -> list[str]:
    return [
        f"torus      r = [{d['r_in']:.4f}, {d['r_out']:.4f}] r_0, maximum at {p['r_center']}",
        f"grid       x1 = [{d['x1min']}, {d['x1max']}], {p['nx1']} x {p['nx2']}, "
        f"{d['cells_inside']} cells inside r_in, {d['cells_outside']} outside r_out",
        f"units      r_0 = {d['L_0']:.4e} cm ({d['L_0'] / PC:.4f} pc), "
        f"t_0 = {d['t_0'] / YR:.2f} yr, mass unit {d['mass_scale']:.4g} M_sun",
        f"orbit      P = {d['P_orb']:.6g} code = {d['P_orb_yr']:.3f} yr, beta = {d['beta']:.6g}",
        f"rotation   Mach number at r_center {d['mach_c']:.3f} (= 1/sqrt((gamma-1)(0.5-C')))",
        f"viscosity  alpha = {p['alpha']}"
        + (f", nu(r_c) = {d['nu_c']:.4g}, r_c^2/nu = {d['tau_visc_orbits']:.1f} orbits"
           if p["alpha"] > 0 else " (inviscid)"),
    ]


# -- numbers a run is judged by ----------------------------------------------------

def metrics(hst: dict | None, p: dict, d: dict) -> dict:
    """Headline numbers of a finished run, from its history file."""
    if not hst or "disk_mass" not in hst:
        return {}
    m = hst["disk_mass"]
    out = {"disk_mass_change": float(m[-1] / m[0] - 1.0) if m[0] else float("nan")}
    if "mdot_in" in hst:
        out["mdot_in_mean [M_sun/yr]"] = float(np.mean(hst["mdot_in"]))
    return out
