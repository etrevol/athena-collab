"""Closed-form predictions for the l = const torus, and the audit of each.

`predictions(p, d)` is what `ath theory` prints and `ath verify` compares runs against.
`audit(p, d)` re-derives every prediction independently and says whether it holds and how
far it can be trusted. `ref` is the formulary label of each (`fml check` keeps them valid).

The Papaloizou-Pringle growth rates come from the 2D linear problem, solved here as the
first-order system in (u_r, u_phi, dh) on a staggered grid: omega B x = A x, with the
torus surfaces (rho = 0) as natural boundaries. It shares nothing with earlier solvers,
which is what makes an agreement between them worth something.
"""

from __future__ import annotations

import math

import numpy as np

# measured with the instrumented generator (seeded, 128^2, fit window capped at |A_m| < 0.02)
MEASURED_PPI = {1: 1.0648, 2: 0.9830, 3: 0.7466}      # e-folds per orbit
# the earlier, independent solver of the same 2D problem (PP84 eq. 4.1 with d/dz -> 0)
EARLIER_SOLVER = {1: 1.0725, 2: 0.9710, 3: 0.7656}


# -- the linear problem ---------------------------------------------------------------------

def background(p: dict, d: dict, n_cells: int):
    """Torus body only: the ambient is a regularisation, not part of the eigenproblem."""
    r_in, r_out = d["r_in"], d["r_out"]
    rf = np.linspace(r_in, r_out, n_cells + 1)
    rc = 0.5 * (rf[1:] + rf[:-1])
    x = lambda r: p["r_center"] / r                            # noqa: E731
    f = lambda r: np.clip(x(r) - 0.5 * x(r)**2 - p["C_prime"], 0.0, None)  # noqa: E731
    n = d["n_poly"]
    rho = lambda r: (f(r) / d["f_c"])**n                       # noqa: E731
    cs2 = (p["gamma"] - 1.0) * d["beta"] * f(rc) / p["r_center"]
    ell = math.sqrt(d["beta"] * p["r_center"])
    return rf, rc, rho(rf), rho(rc), cs2, ell / rc**2, ell / rf**2


def ppi_modes(p: dict, d: dict, m: int, n_cells: int = 200):
    """All eigenfrequencies omega (perturbations ~ exp(i(m phi - omega t))) for mode m."""
    from scipy.linalg import eig
    rf, rc, rho_f, rho_c, cs2, om_c, om_f = background(p, d, n_cells)
    N = n_cells
    dr = rf[1] - rf[0]
    nf = N - 1                                   # interior faces carry u_r
    iu = np.arange(nf)                           # u_r on face k+1, between cells k and k+1
    iv = nf + np.arange(N)                       # u_phi at cell centres
    ih = nf + N + np.arange(N)                   # enthalpy perturbation at cell centres
    size = nf + 2 * N
    A = np.zeros((size, size), complex)
    B = np.zeros((size, size))
    for k in range(nf):                          # radial momentum on face k+1
        row, om = iu[k], om_f[k + 1]
        A[row, row] = m * om
        A[row, iv[k]] += 1j * om                 # 2 i Omega <u_phi>
        A[row, iv[k + 1]] += 1j * om
        A[row, ih[k + 1]] += -1j / dr
        A[row, ih[k]] += 1j / dr
        B[row, row] = 1.0
    for j in range(N):                           # azimuthal momentum; kappa^2 = 0 for l = const
        row = iv[j]
        A[row, row] = m * om_c[j]
        A[row, ih[j]] = m / rc[j]
        B[row, row] = 1.0
    for j in range(N):                           # continuity, rho/c^2 dh = drho
        row = ih[j]
        w = rho_c[j] / cs2[j]
        A[row, row] = m * om_c[j] * w
        A[row, iv[j]] = m * rho_c[j] / rc[j]
        if j < N - 1:                            # outward flux through face j+1
            A[row, iu[j]] += -1j * rf[j + 1] * rho_f[j + 1] / (rc[j] * dr)
        if j > 0:                                # inward flux through face j
            A[row, iu[j - 1]] += 1j * rf[j] * rho_f[j] / (rc[j] * dr)
        B[row, row] = w
    w = eig(A, B, right=False)
    return w[np.isfinite(w)]


def ppi_fastest(p: dict, d: dict, m: int, n_cells: int = 200) -> dict:
    """The most unstable mode m: growth in e-folds per orbit and the pattern speed."""
    w = ppi_modes(p, d, m, n_cells)
    # grid-scale modes grow without bound as the grid refines; keep those whose pattern
    # speed lies within the torus's range of angular velocity (corotation inside the body)
    om_c = math.sqrt(d["beta"] / p["r_center"]**3)
    omin = math.sqrt(d["beta"] * p["r_center"]) / d["r_out"]**2
    omax = math.sqrt(d["beta"] * p["r_center"]) / d["r_in"]**2
    ok = w[(w.real / m > omin) & (w.real / m < omax)]
    if ok.size == 0:
        return {"m": m, "rate": 0.0, "efolds_per_orbit": 0.0, "pattern": float("nan")}
    best = ok[np.argmax(ok.imag)]
    return {"m": m, "omega": complex(best), "rate": float(best.imag),
            "efolds_per_orbit": float(best.imag * d["P_orb"]),
            "pattern": float(best.real / m / om_c)}


# -- predictions ----------------------------------------------------------------------------

def predictions(p: dict, d: dict, n_cells: int = 200) -> list[dict]:
    out = [
        dict(name="inner edge", symbol="r_in", value=d["r_in"], unit="r_0",
             formula="r_c / (1 + sqrt(1 - 2C'))", ref="torus:eq:edges", status="exact"),
        dict(name="outer edge", symbol="r_out", value=d["r_out"], unit="r_0",
             formula="r_c / (1 - sqrt(1 - 2C'))", ref="torus:eq:edges", status="exact"),
        dict(name="orbital period at r_c", symbol="P_orb", value=d["P_orb"], unit="code time",
             formula="2 pi sqrt(r_c^3 / beta)", ref="torus:eq:period", status="exact"),
        dict(name="rotational Mach number at r_c", symbol="M_c", value=d["mach_c"], unit="",
             formula="1 / sqrt((gamma-1)(0.5-C'))", ref="torus:eq:mach", status="exact"),
    ]
    if p["alpha"] > 0:
        out.append(dict(name="viscous time at r_c", symbol="r_c^2/nu", value=d["tau_visc_orbits"],
                        unit="orbits", formula="1 / (2 pi alpha (gamma-1)(0.5-C'))",
                        ref="torus:eq:tvisc", status="scale",
                        note="the time scale of accretion, not its e-folding time; see audit"))
    for m in (1, 2, 3, 4):
        f = ppi_fastest(p, d, m, n_cells)
        out.append(dict(name=f"PP growth, m = {m}", symbol=f"s_{m}", value=f["efolds_per_orbit"],
                        unit="e-folds / orbit", formula="2D linear problem, alpha = 0",
                        ref="vv:eq:linearised", status="solved",
                        note=f"pattern speed {f['pattern']:.3f} Omega_c" if f["rate"] else "stable"))
    return out


# -- audit ----------------------------------------------------------------------------------

def audit(p: dict, d: dict, measured_viscous: list[dict] | None = None) -> list[dict]:
    """Each prediction re-derived independently of the code that computes it."""
    rows = []

    def add(name, ok, detail, status=None):
        rows.append({"prediction": name, "status": status or ("ok" if ok else "FAIL"), "detail": detail})

    rc, cp, g = p["r_center"], p["C_prime"], p["gamma"]
    beta, n = d["beta"], d["n_poly"]
    ell2 = beta * rc

    # edges: where the Bernoulli enthalpy h = beta/r - l^2/(2 r^2) - const vanishes, with
    # const fixed by h(r_c) = beta (0.5 - C') / r_c
    const = beta / rc - ell2 / (2 * rc * rc) - beta * (0.5 - cp) / rc
    hb = lambda r: beta / r - ell2 / (2 * r * r) - const          # noqa: E731
    res = max(abs(hb(d["r_in"])), abs(hb(d["r_out"]))) / (beta / rc)
    add("r_in, r_out", res < 1e-12, f"Bernoulli enthalpy at the edges {res:.1e} of beta/r_c")

    # force balance: -beta/r^2 + l^2/r^3 - (1/rho) dp/dr = 0 inside the torus
    r = np.linspace(d["r_in"] + 1e-3, d["r_out"] - 1e-3, 200)
    f = rc / r - 0.5 * (rc / r)**2 - cp
    rho = (f / d["f_c"])**n
    pn = beta / (rc * (n + 1) * d["f_c"]**n)
    eps = 1e-6
    fp = lambda rr: rc / rr - 0.5 * (rc / rr)**2 - cp                # noqa: E731
    dp = pn * (fp(r + eps)**(n + 1) - fp(r - eps)**(n + 1)) / (2 * eps)
    bal = -beta / r**2 + ell2 / r**3 - dp / rho
    rel = float(np.max(np.abs(bal) / (beta / r**2)))
    add("equilibrium (l = const, p = K rho^(1+1/n))", rel < 1e-6,
        f"radial force residual {rel:.1e} of gravity, 200 radii, finite-difference dp/dr")

    # Mach number at r_c
    cs2 = g * pn * d["f_c"]**(n + 1)                             # rho(r_c) = 1
    mach = math.sqrt((beta / rc) / cs2)
    add("M_c", abs(mach / d["mach_c"] - 1) < 1e-12,
        f"sqrt(v_K^2 / (gamma p/rho)) = {mach:.6f}, formula {d['mach_c']:.6f}")

    # viscous time: nu = alpha gamma/sqrt(beta) (p/rho) r^(3/2) at r_c, over the period
    if p["alpha"] > 0:
        nu = p["alpha"] * g / math.sqrt(beta) * (pn * d["f_c"]**n * d["f_c"]) * rc**1.5
        tau = rc**2 / nu / d["P_orb"]
        add("r_c^2/nu in orbits", abs(tau / d["tau_visc_orbits"] - 1) < 1e-12,
            f"direct {tau:.4f}, formula {d['tau_visc_orbits']:.4f}")
    if measured_viscous:
        for row in measured_viscous:
            add(f"mass e-folding vs r_c^2/nu, alpha = {row['alpha']:g}", True,
                f"{row['tau_measured']:.0f} orbits measured, r_c^2/nu = {row['tau_formula']:.0f} "
                f"(ratio {row['tau_measured'] / row['tau_formula']:.2f}), {row['run']}",
                status="info")

    # PP growth: convergence, and agreement with an earlier solver and with the runs
    for m in (1, 2, 3):
        s = [ppi_fastest(p, d, m, n)["efolds_per_orbit"] for n in (100, 200, 400)]
        conv = abs(s[2] - s[1]) / max(abs(s[2]), 1e-30)
        add(f"PP m = {m}: grid convergence", conv < 0.01,
            f"{s[0]:.4f} / {s[1]:.4f} / {s[2]:.4f} e-folds per orbit at 100 / 200 / 400 cells")
        if _default_physics(p):
            e, meas = EARLIER_SOLVER[m], MEASURED_PPI[m]
            add(f"PP m = {m}: against the earlier solver", abs(s[2] / e - 1) < 0.03,
                f"{s[2]:.4f} vs {e:.4f} ({100 * (s[2] / e - 1):+.1f}%)")
            add(f"PP m = {m}: against the seeded runs", abs(s[2] / meas - 1) < 0.05,
                f"{s[2]:.4f} vs measured {meas:.4f} ({100 * (s[2] / meas - 1):+.1f}%)")
    return rows


def viscous_calibration(runs) -> list[dict]:
    """Mass e-folding times of finished viscous runs against r_c^2/nu.

    Only runs that lost 5% or more of the torus are used: below that an exponential fit is
    dominated by the start-up transient. Seeded runs drain through the instability, not
    the viscosity, and are the caller's to exclude.
    """
    out = []
    for name, params, h, P in runs:
        a = params.get("alpha", 0.0)
        if a <= 0 or h is None or "disk_mass" not in h:
            continue
        t, m = h["time"] / P, h["disk_mass"] / h["disk_mass"][0]
        keep = m > 0.3
        if keep.sum() < 10 or m[keep][-1] > 0.95:
            continue
        k = np.polyfit(t[keep], np.log(m[keep]), 1)[0]
        tau_f = 1.0 / (2 * math.pi * a * (params["gamma"] - 1) * (0.5 - params["C_prime"]))
        out.append({"run": name, "alpha": a, "tau_measured": -1.0 / k, "tau_formula": tau_f})
    return sorted(out, key=lambda r: r["alpha"])


def _default_physics(p):
    return abs(p["gamma"] - 1.3) < 1e-12 and abs(p["C_prime"] - 0.2) < 1e-12 \
        and abs(p["r_center"] - 1.0) < 1e-12
