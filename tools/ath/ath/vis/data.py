"""What a picture is drawn from: a snapshot as whole-mesh arrays, its geometry, and the
quantities derived from it.

Arrays are (nx3, nx2, nx1). A 3D snapshot is cut to a plane or rendered as a volume; a 1D
one has nx2 = nx3 = 1 and is only ever a profile. Snapshots are read from .tab, .vtk and
.athdf, from an ath run or from any folder of Athena++ output.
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
           "vphi": "vel2", "v_phi": "vel2", "vz": "vel3", "vtheta": "vel2", "lorentz": "W"}
LABELS = {"rho": "density", "press": "pressure", "vel1": "v_1", "vel2": "v_2", "vel3": "v_3",
          "cs": "sound speed", "mach": "Mach number |v|/c_s", "speed": "|v|", "T": "p / rho",
          "entropy": "p / rho^gamma", "l": "specific angular momentum", "omega": "angular velocity",
          "mom1": "rho v_1", "mom2": "rho v_2", "mom3": "rho v_3", "W": "Lorentz factor",
          "vmag": "|v| (normal frame)", "B": "|B|", "pmag": "B^2 / 2", "beta": "plasma beta p / pmag"}

# how each Athena++ coordinate system is laid out in space
GEOMETRY = {"cartesian": "cartesian", "minkowski": "cartesian", "tilted": "cartesian",
            "sinusoidal": "cartesian", "cylindrical": "cylindrical", "spherical_polar": "spherical",
            "schwarzschild": "spherical", "kerr-schild": "spherical", "gr_user": "box"}
COORD_LABELS = {"cartesian": ("x", "y", "z"), "cylindrical": ("r", "phi", "z"),
                "spherical": ("r", "theta", "phi"), "box": ("x1", "x2", "x3")}
DERIVED = "cs, speed, mach, T, entropy, mom1..3, l, omega; relativistic: W, vmag; MHD: B, pmag, beta"


def _faces(lo, hi, n, rat=1.0):
    if n <= 1:
        return np.array([lo, hi])
    if abs(rat - 1.0) < 1e-12:
        return np.linspace(lo, hi, n + 1)
    w = (hi - lo) * (rat - 1) / (rat**n - 1)
    return lo + np.concatenate([[0.0], np.cumsum(w * rat ** np.arange(n))])


def _configure_line(spec: dict, inp: dict) -> str:
    conf = " ".join((spec or {}).get("build", {}).get("configure", []))
    return conf or str(inp.get("comment", {}).get("configure", ""))


@dataclass
class Mesh:
    coord: str
    bounds: list                      # [(min, max, n, rat)] for x1, x2, x3
    gamma: float | None = None
    relativity: str = ""              # "", "sr" or "gr"
    spin: float = 0.0                 # <coord>/a, Kerr-Schild
    bh_mass: float = 1.0              # <coord>/m

    @classmethod
    def of_run(cls, run, spec=None) -> "Mesh":
        path = getattr(run, "input_path", None) or run.dir / "athinput"
        inp = AthInput.read(path).as_dict() if path and pathlib.Path(path).is_file() else {}
        m = inp.get("mesh", {})
        conf = _configure_line(spec or {}, inp)
        found = re.search(r"--coord[= ]\s*([\w-]+)", conf)
        coord = found.group(1) if found else "cartesian"
        rel = "gr" if re.search(r"(^|\s)-g(\s|$)", conf) else ("sr" if re.search(r"(^|\s)-s(\s|$)", conf) else "")
        b = []
        for k in ("1", "2", "3"):
            b.append((float(m.get(f"x{k}min", 0.0)), float(m.get(f"x{k}max", 1.0)),
                      int(m.get(f"nx{k}", 1)), float(m.get(f"x{k}rat", 1.0))))
        gamma = inp.get("hydro", {}).get("gamma")
        cp = inp.get("coord", {})
        return cls(coord, b, float(gamma) if gamma else None, rel,
                   float(cp.get("a", 0.0) or 0.0), float(cp.get("m", 1.0) or 1.0))

    @property
    def geometry(self) -> str:
        return GEOMETRY.get(self.coord, "box")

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
    xf: list | None = None                    # faces, when the file carries them

    def names(self) -> list:
        return list(self.fields)

    def faces(self, axis: int) -> np.ndarray:
        if self.xf is not None and len(self.xf[axis]) == len(self.x[axis]) + 1:
            return self.xf[axis]
        return self.mesh.faces(axis)

    def _shape(self):
        return next(iter(self.fields.values())).shape

    def _grid(self, axis):
        sh = [1, 1, 1]
        sh[2 - axis] = len(self.x[axis])
        return np.broadcast_to(np.asarray(self.x[axis]).reshape(sh), self._shape())

    def get(self, name: str) -> np.ndarray:
        name = ALIASES.get(name, name)
        if name in self.fields:
            return self.fields[name]
        f = self.fields
        g = self.mesh.gamma or 5.0 / 3.0
        geo = self.mesh.geometry
        vel = [f[v] for v in ("vel1", "vel2", "vel3") if v in f]
        if name == "cs":
            return np.sqrt(g * f["press"] / f["rho"])
        if name == "speed":
            return np.sqrt(sum(v ** 2 for v in vel))
        if name == "mach":
            return self.get("speed") / self.get("cs")
        if name == "T":
            return f["press"] / f["rho"]
        if name == "entropy":
            return f["press"] / f["rho"] ** g
        if name.startswith("mom") and name[3:] in "123":
            return f["rho"] * f[f"vel{name[3:]}"]
        if name in ("W", "vmag"):
            if not self.mesh.relativity:
                raise KeyError(f"'{name}' is relativistic; this run is not (no -s or -g in its configure line)")
            # Athena++ stores the normal-frame u^i = W v^i as vel1..3
            w = np.sqrt(1.0 + self._metric_square(vel))
            return w if name == "W" else np.sqrt(np.maximum(1.0 - 1.0 / w ** 2, 0.0))
        if name in ("B", "pmag", "beta"):
            if "Bcc1" not in f:
                raise KeyError(f"'{name}' needs a magnetic field (Bcc1..3); this output has none")
            b2 = sum(f[b] ** 2 for b in ("Bcc1", "Bcc2", "Bcc3") if b in f)
            if name == "B":
                return np.sqrt(b2)
            if name == "pmag":
                return 0.5 * b2
            if self.mesh.relativity:
                raise KeyError("beta here is the Newtonian p / (B^2/2); in a relativistic run use b^2 from the generator")
            # beta only where |B| is above 1e-3 of its peak: below, p / pmag measures no field
            pm = 0.5 * b2
            real = pm > 1e-6 * np.nanmax(pm) if np.nanmax(pm) > 0 else np.zeros_like(pm, bool)
            return np.where(real, f["press"] / np.where(real, pm, 1.0), np.nan)
        if name in ("l", "omega"):
            r = self._grid(0)
            if geo == "cylindrical":
                return r * f["vel2"] if name == "l" else f["vel2"] / r
            if geo == "spherical":
                s = np.sin(self._grid(1))
                return r * s * f["vel3"] if name == "l" else f["vel3"] / (r * s)
        raise KeyError(f"no field '{name}' (have {', '.join(self.names())}; derived: {DERIVED})")

    def _metric_square(self, u) -> np.ndarray:
        """g_ij u^i u^j with the spatial metric of the run's coordinates."""
        u = list(u) + [0.0] * (3 - len(u))
        c = self.mesh.coord
        if c in ("cartesian", "minkowski", "tilted", "sinusoidal", "gr_user") or self.mesh.relativity == "sr":
            return u[0] ** 2 + u[1] ** 2 + u[2] ** 2
        r, th = self._grid(0), self._grid(1)
        m = self.mesh.bh_mass
        if c == "schwarzschild":
            return u[0] ** 2 / (1 - 2 * m / r) + (r * u[1]) ** 2 + (r * np.sin(th) * u[2]) ** 2
        if c == "kerr-schild":
            a = self.mesh.spin
            sin2 = np.sin(th) ** 2
            sig = r ** 2 + a ** 2 * np.cos(th) ** 2
            grr = 1 + 2 * m * r / sig
            grp = -grr * a * sin2
            gpp = (r ** 2 + a ** 2 + 2 * m * r * a ** 2 * sin2 / sig) * sin2
            return grr * u[0] ** 2 + 2 * grp * u[0] * u[2] + sig * u[1] ** 2 + gpp * u[2] ** 2
        raise KeyError(f"no spatial metric known for {c}")

    def volumes(self) -> np.ndarray:
        f1, f2, f3 = (self.faces(a) for a in range(3))
        d1, d2, d3 = np.diff(f1), np.diff(f2), np.diff(f3)
        geo = self.mesh.geometry
        if geo == "cylindrical":
            v = (0.5 * np.diff(f1 ** 2))[None, None, :] * d2[None, :, None] * d3[:, None, None]
        elif geo == "spherical":
            v = (np.diff(f1 ** 3) / 3.0)[None, None, :] * (-np.diff(np.cos(f2)))[None, :, None] \
                * d3[:, None, None]
        else:
            v = d1[None, None, :] * d2[None, :, None] * d3[:, None, None]
        return np.broadcast_to(v, self._shape())


# -- readers -------------------------------------------------------------------------------

def read_frame(files, mesh: Mesh) -> Frame:
    suffix = files[0].suffix
    if suffix == ".athdf":
        return _read_athdf(files[0], mesh)
    if suffix == ".vtk":
        return _read_vtk(files, mesh)
    return _read_tab(files, mesh)


def _read_tab(files, mesh: Mesh) -> Frame:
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
    axes = {"i": 0, "j": 1, "k": 2}
    xs = [np.array([0.0]), np.array([0.0]), np.array([0.0])]
    idx = [np.zeros(len(arr), int)] * 3
    for c in coords:
        a = axes[names[c - 1]]
        u, inv = np.unique(arr[:, c], return_inverse=True)
        xs[a], idx[a] = u, inv
    first_var = 2 * len(coords)
    fields = {}
    shape = (len(xs[2]), len(xs[1]), len(xs[0]))
    for k, name in enumerate(names[first_var:]):
        a = np.full(shape, np.nan)
        a[idx[2], idx[1], idx[0]] = arr[:, first_var + k]
        fields[name] = a
    for a in range(3):                       # an unused axis sits at the middle of its range
        if len(xs[a]) == 1 and mesh.bounds[a][2] == 1:
            xs[a] = np.array([0.5 * (mesh.bounds[a][0] + mesh.bounds[a][1])])
    return Frame(header[0], header[1], mesh, xs, fields)


def _athena_read():
    import sys
    here = pathlib.Path(__file__).resolve()
    for d in here.parents:
        if (d / "vis" / "python" / "athena_read.py").is_file():
            if str(d / "vis" / "python") not in sys.path:
                sys.path.insert(0, str(d / "vis" / "python"))
            break
    import athena_read                                            # noqa: E402
    return athena_read


def _read_athdf(path, mesh: Mesh) -> Frame:
    raw = _athena_read().athdf(str(path))
    names = [n.decode() if isinstance(n, bytes) else n for n in raw["VariableNames"]]
    x = [np.asarray(raw[f"x{a}v"]) for a in (1, 2, 3)]
    xf = [np.asarray(raw[f"x{a}f"]) for a in (1, 2, 3)]
    fields = {n: np.asarray(raw[n]).reshape(len(x[2]), len(x[1]), len(x[0])) for n in names}
    return Frame(float(raw["Time"]), int(raw.get("NumCycles", 0)), mesh, x, fields, xf)


_VTK_HEAD = re.compile(rb"(SCALARS|VECTORS)\s+(\S+)\s+float")


def _vtk_block(path):
    """One legacy-VTK MeshBlock file as Athena++ writes it: faces and cell data."""
    raw = pathlib.Path(path).read_bytes()
    time = float(re.search(rb"time=(\S+)", raw[:400]).group(1))
    pos = raw.index(b"DIMENSIONS")
    dims = [int(v) for v in raw[pos:raw.index(b"\n", pos)].split()[1:4]]
    faces = []
    for tag in (b"X_COORDINATES", b"Y_COORDINATES", b"Z_COORDINATES"):
        p = raw.index(tag, pos)
        line_end = raw.index(b"\n", p)
        n = int(raw[p:line_end].split()[1])
        faces.append(np.frombuffer(raw, ">f4", n, line_end + 1).astype(float))
        pos = line_end + 1 + 4 * n
    cells = [max(d - 1, 1) for d in dims]
    ncell = cells[0] * cells[1] * cells[2]
    fields = {}
    for m in _VTK_HEAD.finditer(raw, pos):
        kind, name = m.group(1), m.group(2).decode()
        start = raw.index(b"\n", m.end()) + 1
        if kind == b"SCALARS":                    # a LOOKUP_TABLE line follows
            start = raw.index(b"\n", start) + 1
            fields[name] = np.frombuffer(raw, ">f4", ncell, start).reshape(cells[2], cells[1], cells[0])
        else:
            v = np.frombuffer(raw, ">f4", 3 * ncell, start).reshape(cells[2], cells[1], cells[0], 3)
            for c in range(3):
                fields[f"{name}{c + 1}"] = v[..., c]
    return time, faces, fields


def _read_vtk(files, mesh: Mesh) -> Frame:
    blocks = [_vtk_block(p) for p in files]
    gfaces = []
    for a in range(3):
        allf = np.concatenate([b[1][a] for b in blocks])
        gfaces.append(np.unique(np.round(allf, 7)))
    n = [max(len(f) - 1, 1) for f in gfaces]
    fields = {name: np.full((n[2], n[1], n[0]), np.nan) for name in blocks[0][2]}
    for _, faces, flds in blocks:
        s = [int(np.searchsorted(gfaces[a], round(faces[a][0], 7))) for a in range(3)]
        for name, arr in flds.items():
            k, j, i = arr.shape
            fields[name][s[2]:s[2] + k, s[1]:s[1] + j, s[0]:s[0] + i] = arr
    x = [0.5 * (f[:-1] + f[1:]) if len(f) > 1 else f for f in gfaces]
    return Frame(blocks[0][0], 0, mesh, x, {k: v.astype(float) for k, v in fields.items()}, gfaces)


def peek_time(path: pathlib.Path) -> float:
    """The time of a snapshot without reading its data."""
    if path.suffix == ".athdf":
        import h5py
        with h5py.File(path, "r") as h:
            return float(h.attrs["Time"])
    with open(path, "rb") as fh:
        head = fh.read(400)
    return float(re.search(rb"time=(\S+)", head).group(1))


# -- a run, or any folder of output ---------------------------------------------------------

class Loose:
    """Any folder of Athena++ output, read like an ath run: the snapshots in it (or in data/),
    and the input file beside them for the mesh, the coordinates and gamma."""

    INPUTS = ("athinput", "athinput.in")

    def __init__(self, path, coord: str | None = None):
        p = pathlib.Path(path).resolve()
        self.dir = p
        self.id = p.name
        self.data = p / "data" if (p / "data").is_dir() and not _has_snapshots(p) else p
        self.input_path = self._find_input()
        self.coord = coord

    def _find_input(self):
        for d in (self.dir, self.data, self.dir.parent):
            for name in self.INPUTS:
                if (d / name).is_file():
                    return d / name
            found = sorted(d.glob("athinput.*")) + sorted(d.glob("*.athinput"))
            if found:
                return found[0]
        return None

    def spec(self) -> dict:
        inp = AthInput.read(self.input_path).as_dict() if self.input_path else {}
        conf = str(inp.get("comment", {}).get("configure", ""))
        if self.coord:
            conf = re.sub(r"--coord[= ]\s*[\w-]+", "", conf) + f" --coord={self.coord}"
        elif "--coord" not in conf:
            athdf = sorted(self.data.glob("*.athdf"))
            if athdf:
                import h5py
                with h5py.File(athdf[0], "r") as h:
                    conf += f" --coord={h.attrs['Coordinates'].decode()}"
        return {"id": self.id, "problem": inp.get("job", {}).get("problem_id", self.id),
                "params": {}, "derived": {}, "build": {"configure": conf.split()},
                "time_unit": 1.0, "time_unit_name": "t"}

    def status(self) -> dict:
        return {}

    def problem(self, tree):
        raise LookupError(f"{self.id} is a folder of output, not an ath run")


def _has_density(path: pathlib.Path) -> bool:
    if path.suffix == ".athdf":
        import h5py
        with h5py.File(path, "r") as h:
            names = [n.decode() if isinstance(n, bytes) else n for n in h.attrs["VariableNames"]]
        return "rho" in names or "dens" in names
    with open(path, "rb") as fh:
        head = fh.read(4096)
    return b"rho" in head or b"dens" in head


def _has_snapshots(d: pathlib.Path) -> bool:
    return any(fr.SNAPSHOT.match(p.name) for p in d.iterdir() if p.is_file())


class View:
    """A run as the plotting code sees it."""

    def __init__(self, run):
        self.run = run
        self.rd = RunData(run)
        self.spec = self.rd.spec or (run.spec() if isinstance(run, Loose) else {})
        self.mesh = Mesh.of_run(run, self.spec)
        self.unit = self.rd.unit
        self.unit_label = self.rd.unit_label
        self._cache = {}
        self._main = None

    @property
    def out(self) -> int:
        """The output that holds the primitive snapshots: output1 for an ath run, the first
        with density in it for any other folder."""
        if self._main is None:
            outs = fr.outputs(self.run.data)
            self._main = next((o for o in outs if _has_density(self.index(o)[0][1][0])),
                              outs[0] if outs else 1)
        return self._main

    def out_with(self, name: str) -> int | None:
        """The output whose snapshots carry this variable (uov fields live in their own)."""
        for o in fr.outputs(self.run.data):
            try:
                if name in self.frame(0, o).fields:
                    return o
            except Exception:                                 # noqa: BLE001
                continue
        return None

    def index(self, out: int | None = None):
        return fr.index(self.run.data, out or self.out)

    def frame(self, k: int, out: int | None = None) -> Frame:
        out = out or self.out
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

    def pick(self, spec: str | None, out: int | None = None) -> list[int]:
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

    def time_of(self, k: int, out: int | None = None) -> float:
        return peek_time(self.index(out)[k][1][0])

    def info(self, preset: str = "short") -> str:
        """Model parameters for an annotation box."""
        p = self.spec.get("params", {})
        if preset == "none":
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
        if isinstance(self.run, Loose):                      # the input may predate command-line changes
            try:
                dims = [str(n) for n in reversed(next(iter(self.frame(-1).fields.values())).shape) if n > 1]
            except Exception:                                 # noqa: BLE001
                pass
        parts = [f"{k} = {_fmt(p[k])}" for k in keys if k in p]
        if dims and preset in ("short", "physics"):
            parts.append(f"grid {' x '.join(dims)}")
        if self.mesh.coord != "cartesian" and preset in ("short", "physics") and not p:
            parts.append(self.mesh.coord + (f", a = {self.mesh.spin:g}" if self.mesh.spin else ""))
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
        if n2 == 1 and n1 > 1:
            raise ValueError("a 1D run has no plane to draw; use profile")
        return v[0], (0, 1)                                  # (nx2, nx1): axes x1, x2
    if n2 == 1:
        return v[:, 0, :], (0, 2)                            # (nx3, nx1): an (x1, x3) run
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


def to_cartesian(mesh: Mesh, x1, x2, x3):
    """Coordinates to (x, y, z); Kerr-Schild with its spin, the others the usual way."""
    geo = mesh.geometry
    if geo == "cylindrical":
        return x1 * np.cos(x2), x1 * np.sin(x2), x3
    if geo == "spherical":
        if mesh.coord == "kerr-schild" and mesh.spin:
            a = mesh.spin
            s = np.sin(x2)
            return s * (x1 * np.cos(x3) - a * np.sin(x3)), s * (x1 * np.sin(x3) + a * np.cos(x3)), x1 * np.cos(x2)
        s = np.sin(x2)
        return x1 * s * np.cos(x3), x1 * s * np.sin(x3), x1 * np.cos(x2)
    return x1, x2, x3


def from_cartesian(mesh: Mesh, x, y, z):
    """(x, y, z) to the run's coordinates; the azimuth is wrapped into the mesh's range."""
    geo = mesh.geometry
    if geo == "cylindrical":
        phi = np.arctan2(y, x)
        return np.hypot(x, y), _wrap(phi, mesh.bounds[1]), z
    if geo == "spherical":
        if mesh.coord == "kerr-schild" and mesh.spin:
            a = mesh.spin
            rho2 = x * x + y * y + z * z
            q = rho2 - a * a
            r = np.sqrt(0.5 * q + np.sqrt(0.25 * q * q + a * a * z * z))
            th = np.arccos(np.clip(z / np.maximum(r, 1e-300), -1, 1))
            phi = np.arctan2(y, x) - np.arctan2(a, r)
        else:
            r = np.sqrt(x * x + y * y + z * z)
            th = np.arccos(np.clip(z / np.maximum(r, 1e-300), -1, 1))
            phi = np.arctan2(y, x)
        return r, th, _wrap(phi, mesh.bounds[2])
    return x, y, z


def _wrap(phi, bounds):
    lo = bounds[0]
    return lo + np.mod(phi - lo, 2 * np.pi)


def corners(frame: Frame, axes: tuple, cut_value: float | None = None):
    """Cartesian corner coordinates (X, Y) of the plane spanned by the two axes."""
    mesh = frame.mesh
    fa, fb = frame.faces(axes[0]), frame.faces(axes[1])
    A, B = np.meshgrid(fa, fb)                                # (nb+1, na+1)
    geo = mesh.geometry
    if geo == "cylindrical" and axes == (0, 1):               # r, phi -> disk
        return A * np.cos(B), A * np.sin(B), ("x", "y")
    if geo == "cylindrical" and axes == (0, 2):               # r, z -> meridional plane
        return A, B, ("R", "z")
    if geo == "spherical" and axes == (0, 1):                 # r, theta -> meridional plane
        if mesh.coord == "kerr-schild" and mesh.spin:
            return np.sqrt(A * A + mesh.spin ** 2) * np.sin(B), A * np.cos(B), ("R", "z")
        return A * np.sin(B), A * np.cos(B), ("R", "z")
    if geo == "spherical" and axes == (0, 2):                 # r, phi at a theta -> equatorial
        X, Y, _ = to_cartesian(mesh, A, np.full_like(A, np.pi / 2), B)
        return X, Y, ("x", "y")
    labels = COORD_LABELS.get(geo, ("x1", "x2", "x3"))
    return A, B, (labels[axes[0]], labels[axes[1]])


def path_label(frame: Frame) -> tuple:
    return COORD_LABELS.get(frame.mesh.geometry, ("x1", "x2", "x3"))


def data_dir_of(run) -> pathlib.Path:
    return run.data
