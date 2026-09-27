"""Quantities read off a run's outputs: history, log, snapshots, mode amplitudes, floors."""

from __future__ import annotations

import json
import math
from functools import cached_property

import numpy as np

from . import frames as fr
from . import hst as hst_mod
from . import logparse
from .athinput import AthInput


class RunData:
    def __init__(self, run):
        self.run = run
        self.spec = run.spec() if (run.dir / "run.json").is_file() else {}
        self.inp = AthInput.read(run.dir / "athinput").as_dict() if (run.dir / "athinput").is_file() else {}
        self.unit = self.spec.get("time_unit") or 1.0
        mesh = self.inp.get("mesh", {})
        self.x1min = float(mesh.get("x1min", 0.0))
        self.x1max = float(mesh.get("x1max", 1.0))
        self.x2min = float(mesh.get("x2min", 0.0))
        self.x2max = float(mesh.get("x2max", 2 * math.pi))
        hydro = self.inp.get("hydro", {})
        self.dfloor = float(hydro.get("dfloor", 0.0))
        self.pfloor = float(hydro.get("pfloor", 0.0))
        self.cylindrical = "--coord=cylindrical" in self.spec.get("build", {}).get("configure", [])
        self._cache = {}

    # -- time series ---------------------------------------------------------------------

    @cached_property
    def hst(self):
        path = hst_mod.find(self.run.data)
        return hst_mod.read(path) if path else None

    @cached_property
    def log(self) -> np.ndarray:
        """(n, 5): cycle, time, dt, dt_hyperbolic, dt_parabolic."""
        path = self.run.dir / "log.txt"
        if not path.is_file():
            return np.empty((0, 5))
        rows = [[np.nan if v is None else v for v in c]
                for c in logparse.series(path.read_text(errors="replace"))]
        return np.array(rows, dtype=float) if rows else np.empty((0, 5))

    # -- snapshots -------------------------------------------------------------------------

    def frame_index(self, out: int = 1):
        return fr.index(self.run.data, out)

    def frame(self, k: int, out: int = 1) -> dict:
        key = (out, k)
        if key not in self._cache:
            idx = self.frame_index(out)
            self._cache[key] = fr.read(idx[k][1])
            if len(self._cache) > 8:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[key]

    def sample(self, n: int, out: int = 1) -> list[int]:
        """Up to n frame positions, evenly spread, always including the first and last."""
        total = len(self.frame_index(out))
        if total == 0:
            return []
        return sorted(set(np.linspace(0, total - 1, min(n, total)).round().astype(int).tolist()))

    def volumes(self, f: dict) -> np.ndarray:
        nx1, nx2 = len(f["x1v"]), len(f["x2v"])
        x1f = np.linspace(self.x1min, self.x1max, nx1 + 1)
        dphi = (self.x2max - self.x2min) / nx2
        if self.cylindrical:
            return fr.volumes_cyl(x1f, nx2, dphi)
        return np.full((nx2, nx1), (x1f[1] - x1f[0]) * dphi)

    # -- derived quantities --------------------------------------------------------------

    def modes(self, mmax: int = 4) -> dict:
        """|sum rho exp(-i m phi) dV| / sum rho dV per frame; cached beside the run."""
        cache = self.run.dir / "figs" / "modes.json"
        n = len(self.frame_index())
        if cache.is_file():
            data = json.loads(cache.read_text())
            if data.get("frames") == n and data.get("mmax") == mmax:
                return {k: np.asarray(v) if isinstance(v, list) else v for k, v in data.items()}
        t, amps = [], []
        for k in range(n):
            f = self.frame(k)
            rho = f["rho"]
            w = rho * self.volumes(f)
            phi = f["x2v"][:, None]
            total = w.sum()
            t.append(f["time"] / self.unit)
            amps.append([abs((w * np.exp(-1j * m * phi)).sum()) / total for m in range(1, mmax + 1)])
        out = {"frames": n, "mmax": mmax, "orbits": np.asarray(t), "A": np.asarray(amps)}
        cache.parent.mkdir(exist_ok=True)
        cache.write_text(json.dumps({k: v.tolist() if isinstance(v, np.ndarray) else v
                                     for k, v in out.items()}))
        return out

    def floors(self, n: int = 40) -> list[dict]:
        """Cells on the density or pressure floor in a sample of frames.

        The floors are a safety net: in a healthy run no cell ever reaches them, and this
        scan is the most sensitive health check there is. The tolerance absorbs the
        rounding of the printed snapshot.
        """
        out = []
        for k in self.sample(n):
            f = self.frame(k)
            rho, p = f.get("rho"), f.get("press")
            if rho is None:
                continue
            nd = int(np.sum(rho <= self.dfloor * (1 + 1e-4))) if self.dfloor else 0
            npf = int(np.sum(p <= self.pfloor * (1 + 1e-4))) if (self.pfloor and p is not None) else 0
            out.append({"orbits": f["time"] / self.unit, "n_dfloor": nd, "n_pfloor": npf,
                        "rho_min": float(np.nanmin(rho)),
                        "finite": bool(np.all(np.isfinite(rho)))})
        return out

    def azimuthal_mean(self, f: dict, name: str) -> np.ndarray:
        return np.nanmean(f[name], axis=0)
