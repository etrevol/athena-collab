"""What a picture is drawn from: a snapshot as whole-mesh arrays, its geometry, and the
quantities derived from it.

Arrays are (nx3, nx2, nx1). A 3D snapshot is cut to a plane before it is drawn; a 1D one
has nx2 = nx3 = 1 and is only ever a profile.
"""

from __future__ import annotations

import math
import pathlib
import re
from dataclasses import dataclass, field

import numpy as np

from .. import frames as fr
from ..analysis import RunData
from ..athinput import AthInput

# names Athena++ writes, and the ones people say
ALIASES = {"density": "rho", "pressure": "press", "p": "press", "vr": "vel1", "v_r": "vel1",
           "vphi": "vel2", "v_phi": "vel2", "vz": "vel3", "vtheta": "vel2"}
LABELS = {"rho": "density", "press": "pressure", "vel1": "v_1", "vel2": "v_2", "vel3": "v_3",
          "cs": "sound speed", "mach": "Mach number |v|/c_s", "speed": "|v|", "T": "p / rho",
          "entropy": "p / rho^gamma", "l": "specific angular momentum", "omega": "angular velocity",
          "mom1": "rho v_1", "mom2": "rho v_2", "mom3": "rho v_3"}
COORD_LABELS = {"cartesian": ("x", "y", "z"), "cylindrical": ("r", "phi", "z"),
                "spherical_polar": ("r", "theta", "phi")}


def _faces(lo, hi, n, rat=1.0):
    if n <= 1:
        return np.array([lo, hi])
    if abs(rat - 1.0) < 1e-12:
        return np.linspace(lo, hi, n + 1)
    w = (hi - lo) * (rat - 1) / (rat**n - 1)
    return lo + np.concatenate([[0.0], np.cumsum(w * rat ** np.arange(n))])


@dataclass
class Mesh:
    coord: str
    bounds: list                      # [(min, max, n, rat)] for x1, x2, x3
    gamma: float | None = None

    @classmethod
    def of_run(cls, run, spec=None) -> "Mesh":
        inp = AthInput.read(run.dir / "athinput").as_dict() if (run.dir / "athinput").is_file() else {}
        m = inp.get("mesh", {})
        conf = " ".join((spec or {}).get("build", {}).get("configure", []))
        coord = re.search(r"--coord=(\w+)", conf)
        coord = coord.group(1) if coord else "cartesian"
        b = []
        for k in ("1", "2", "3"):
            b.append((float(m.get(f"x{k}min", 0.0)), float(m.get(f"x{k}max", 1.0)),
                      int(m.get(f"nx{k}", 1)), float(m.get(f"x{k}rat", 1.0))))
        gamma = inp.get("hydro", {}).get("gamma")
        return cls(coord, b, float(gamma) if gamma else None)

    def faces(self, axis: int) -> np.ndarray:
        lo, hi, n, rat = self.bounds[axis]
        return _faces(lo, hi, n, rat)

    @property
    def dims(self) -> int:
        return sum(1 for (_, _, n, _) in self.bounds if n > 1)


@dataclass
class Frame:
    time: float
    cycle: int
    mesh: Mesh
    x: list                                   # centres x1v, x2v, x3v
    fields: dict = field(default_factory=dict)

    def names(self) -> list:
        return list(self.fields)

    def get(self, name: str) -> np.ndarray:
        name = ALIASES.get(name, name)
        if name in self.fields:
            return self.fields[name]
        f = self.fields
        g = self.mesh.gamma or 5.0 / 3.0
        r = self._radius()
        if name == "cs":
            return np.sqrt(g * f["press"] / f["rho"])
        if name == "speed":
            return np.sqrt(sum(f[v] ** 2 for v in ("vel1", "vel2", "vel3") if v in f))
        if name == "mach":
            return self.get("speed") / self.get("cs")
        if name == "T":
            return f["press"] / f["rho"]
        if name == "entropy":
            return f["press"] / f["rho"] ** g
        if name.startswith("mom") and name[3:] in "123":
            return f["rho"] * f[f"vel{name[3:]}"]
        if name == "l":
            if self.mesh.coord == "cylindrical":
                return r * f["vel2"]
            if self.mesh.coord == "spherical_polar":
                th = self.x[1][None, :, None]
                return r * np.sin(th) * f["vel3"]
        if name == "omega":
            if self.mesh.coord == "cylindrical":
                return f["vel2"] / r
            if self.mesh.coord == "spherical_polar":
                th = self.x[1][None, :, None]
                return f["vel3"] / (r * np.sin(th))
        raise KeyError(f"no field '{name}' (have {', '.join(self.names())}; derived: cs, speed, mach, "
                       f"T, entropy, mom1..3, l, omega)")

    def _radius(self):
        return np.broadcast_to(self.x[0][None, None, :], next(iter(self.fields.values())).shape)

    def volumes(self) -> np.ndarray:
        f1, f2, f3 = (self.mesh.faces(a) for a in range(3))
        d1, d2, d3 = np.diff(f1), np.diff(f2), np.diff(f3)
        if self.mesh.coord == "cylindrical":
            v1 = 0.5 * np.diff(f1**2)
            v = v1[None, None, :] * d2[None, :, None] * d3[:, None, None]
        elif self.mesh.coord == "spherical_polar":
            v1 = np.diff(f1**3) / 3.0
            v2 = -np.diff(np.cos(f2))
            v = v1[None, None, :] * v2[None, :, None] * d3[:, None, None]
        else:
            v = d1[None, None, :] * d2[None, :, None] * d3[:, None, None]
        return np.broadcast_to(v, next(iter(self.fields.values())).shape)


def read_frame(files, mesh: Mesh) -> Frame:
    if files[0].suffix == ".athdf":
        raw = fr._read_athdf(files[0])
        x = [np.asarray(raw["x1v"]), np.asarray(raw["x2v"]), np.asarray(raw.get("x3v", [0.0]))]
        fields = {k: np.asarray(v).reshape(len(x[2]), len(x[1]), len(x[0]))
                  for k, v in raw.items() if isinstance(v, np.ndarray) and k not in ("x1v", "x2v", "x3v")}
        return Frame(raw["time"], raw.get("cycle", 0), mesh, x, fields)
    header, names, blocks = None, None, []
    for f in files:
        with open(f) as fh:
            first = fh.readline()
            cols = fh.readline().lstrip("#").split()
        if header is None:
            m = re.search(r"time=(\S+)\s+cycle=(\S+)", first)
            header, names = (float(m.group(1)), int(m.group(2))), cols
        blocks.append(np.loadtxt(f, comments="#", ndmin=2))
    arr = np.vstack(blocks)
    coords = [i + 1 for i in range(0, len(names) - 1, 2)
              if names[i] in ("i", "j", "k") and i + 1 < len(names)]
    ncoord = len(coords)
    axes = {"i": 0, "j": 1, "k": 2}
    xs = [np.array([0.0]), np.array([0.0]), np.array([0.0])]
    idx = [np.zeros(len(arr), int)] * 3
    for c in coords:
        a = axes[names[c - 1]]
        u, inv = np.unique(arr[:, c], return_inverse=True)
        xs[a], idx[a] = u, inv
    first_var = 2 * ncoord
    fields = {}
    shape = (len(xs[2]), len(xs[1]), len(xs[0]))
    for k, name in enumerate(names[first_var:]):
        a = np.full(shape, np.nan)
        a[idx[2], idx[1], idx[0]] = arr[:, first_var + k]
        fields[name] = a
    return Frame(header[0], header[1], mesh, xs, fields)


class View:
    """A run as the plotting code sees it."""

    def __init__(self, run):
        self.run = run
        self.rd = RunData(run)
        self.spec = self.rd.spec
        self.mesh = Mesh.of_run(run, self.spec)
        self.unit = self.rd.unit
        self.unit_label = self.rd.unit_label
        self._cache = {}

    def index(self, out: int = 1):
        return fr.index(self.run.data, out)

    def frame(self, k: int, out: int = 1) -> Frame:
        idx = self.index(out)
        if not idx:
            raise LookupError(f"{self.run.id} has no output{out} snapshots")
        k = k if k >= 0 else len(idx) + k
        key = (out, k)
        if key not in self._cache:
            self._cache[key] = read_frame(idx[k][1], self.mesh)
            if len(self._cache) > 6:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[key]

    def pick(self, spec: str | None, out: int = 1) -> list[int]:
        """Frames by '0,mid,-1', 'every:5', 't=0.5' (model time) or 'o=10' (in run units)."""
        n = len(self.index(out))
        if n == 0:
            return []
        if not spec:
            return [n - 1]
        out_ = []
        for part in spec.split(","):
            part = part.strip()
            if part == "mid":
                out_.append(n // 2)
            elif part.startswith("every:"):
                out_ += list(range(0, n, int(part[6:])))
            elif part.startswith(("t=", "o=")):
                target = float(part[2:]) * (self.unit if part[0] == "o" else 1.0)
                times = [self.time_of(k, out) for k in range(n)]
                out_.append(int(np.argmin(np.abs(np.asarray(times) - target))))
            else:
                k = int(part)
                out_.append(k if k >= 0 else n + k)
        return sorted(set(max(0, min(n - 1, k)) for k in out_))

    def time_of(self, k: int, out: int = 1) -> float:
        files = self.index(out)[k][1]
        if files[0].suffix == ".tab":
            with open(files[0]) as fh:
                m = re.search(r"time=(\S+)", fh.readline())
            return float(m.group(1))
        return self.frame(k, out).time

    def info(self, preset: str = "short") -> str:
        """Model parameters for an annotation box."""
        p = self.spec.get("params", {})
        if preset == "none" or not p:
            return ""
        keys = []
        try:
            pr = self.run.problem(_tree(self.run))
            phys = [k for k, v in pr.params.items() if v.kind == "physical"]
            changed = [k for k, v in pr.params.items() if pr.params[k].default != p.get(k)]
        except Exception:                                     # noqa: BLE001
            phys, changed = list(p)[:6], []
        if preset == "short":
            keys = [k for k in phys if k in changed][:6] or phys[:4]
        elif preset == "physics":
            keys = phys
        elif preset == "full":
            keys = list(p)
        else:
            keys = [k.strip() for k in preset.split(",")]
        dims = [str(b[2]) for b in self.mesh.bounds if b[2] > 1]
        grid = " x ".join(dims)
        parts = [f"{k} = {_fmt(p[k])}" for k in keys if k in p]
        if grid and preset in ("short", "physics"):
            parts.append(f"grid {grid}")
        return "\n".join(parts)


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def _tree(run):
    from ..paths import Tree
    return Tree()


def plane(frame: Frame, name: str, cut: str | None = None):
    """(values 2D, axis-a index, axis-b index) of a plane through a 3D (or 2D) frame.

    cut: None for the default plane, or 'x3=<value>' / 'x2=<value>' / 'x1=<value>'; for
    'x3=mid' the middle index. 2D frames ignore it.
    """
    v = frame.get(name)
    n3, n2, n1 = v.shape
    if n3 == 1:
        return v[0], (0, 1)                                  # (nx2, nx1): axes x1, x2
    axis, where = ("x3", "mid") if not cut else cut.split("=")
    a = int(axis[1]) - 1
    centres = frame.x[a]
    k = len(centres) // 2 if where == "mid" else int(np.argmin(np.abs(centres - _num(where))))
    if a == 2:
        return v[k], (0, 1)
    if a == 1:
        return v[:, k, :], (0, 2)                             # (nx3, nx1)
    return v[:, :, k], (1, 2)                                 # (nx3, nx2)


def _num(s: str) -> float:
    s = s.strip().replace("pi", str(math.pi))
    return float(eval(s, {"__builtins__": {}}, {}))              # noqa: S307  (numbers and pi only)


def corners(frame: Frame, axes: tuple, cut_value: float | None = None):
    """Cartesian corner coordinates (X, Y) of the plane spanned by the two axes."""
    mesh = frame.mesh
    fa, fb = mesh.faces(axes[0]), mesh.faces(axes[1])
    A, B = np.meshgrid(fa, fb)                                # (nb+1, na+1)
    c = mesh.coord
    if c == "cylindrical" and axes == (0, 1):                 # r, phi -> disk
        return A * np.cos(B), A * np.sin(B), ("x", "y")
    if c == "spherical_polar" and axes == (0, 1):             # r, theta -> meridional plane
        return A * np.sin(B), A * np.cos(B), ("R", "z")
    if c == "spherical_polar" and axes == (0, 2):             # r, phi at a theta -> equatorial
        return A * np.cos(B), A * np.sin(B), ("x", "y")
    labels = COORD_LABELS.get(c, ("x1", "x2", "x3"))
    return A, B, (labels[axes[0]], labels[axes[1]])


def path_label(frame: Frame) -> tuple:
    return COORD_LABELS.get(frame.mesh.coord, ("x1", "x2", "x3"))


def data_dir_of(run) -> pathlib.Path:
    return run.data
