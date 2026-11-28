"""Snapshots: .tab (one file per MeshBlock per output) and .athdf, as whole-mesh arrays.

A frame is a dict with x1v (nx1,), x2v (nx2,), time, cycle, and one (nx2, nx1) array per
variable. Only one x3 layer is supported, which covers 1D and 2D runs.
"""

from __future__ import annotations

import pathlib
import re
import sys
from collections import defaultdict

import numpy as np

# <base>[.block<n>].<id>.<index>.<ext>; the id is out<N> unless the output block names one
_SNAP = re.compile(r"^(?P<base>.+?)(?:\.block(?P<block>\d+))?\.(?P<out>[A-Za-z]\w*)\.(?P<idx>\d+)"
                   r"\.(?P<ext>tab|vtk|athdf)$")
SNAPSHOT = _SNAP


def _oid(out) -> str:
    return f"out{out}" if isinstance(out, int) else str(out)


def index(data_dir, out=1) -> list[tuple[int, list[pathlib.Path]]]:
    """[(frame index, [files])] for one output (its number or its id), in order."""
    frames = defaultdict(list)
    want = _oid(out)
    for p in pathlib.Path(data_dir).iterdir():
        m = _SNAP.match(p.name)
        if m and m.group("out") == want:
            frames[int(m.group("idx"))].append(p)
    return [(k, sorted(v)) for k, v in sorted(frames.items())]


def outputs(data_dir) -> list:
    """The outputs that have snapshots: out<N> as N, in order, then named ids."""
    found = set()
    for p in pathlib.Path(data_dir).iterdir():
        m = _SNAP.match(p.name)
        if m:
            o = m.group("out")
            found.add(int(o[3:]) if re.fullmatch(r"out\d+", o) else o)
    return sorted(found, key=lambda o: (0, o, "") if isinstance(o, int) else (1, 0, o))


def read(files: list[pathlib.Path]) -> dict:
    if files[0].suffix == ".athdf":
        return _read_athdf(files[0])
    if files[0].suffix == ".vtk":
        from .vis import data as vd
        f = vd._read_vtk(files, vd.Mesh("cartesian", [(0, 1, 1, 1.0)] * 3))
        out = {"time": f.time, "cycle": f.cycle, "x1v": f.x[0], "x2v": f.x[1]}
        out.update({k: v[0] for k, v in f.fields.items()})
        return out
    return _read_tab(files)


def _read_tab(files) -> dict:
    header, names = None, None
    blocks = []
    for f in files:
        with open(f) as fh:
            first = fh.readline()
            cols = fh.readline().lstrip("#").split()
        if header is None:
            m = re.search(r"time=(\S+)\s+cycle=(\S+)", first)
            header = (float(m.group(1)), int(m.group(2)))
            names = cols
        blocks.append(np.loadtxt(f, comments="#", ndmin=2))
    arr = np.vstack(blocks)
    if names[0] == "i" and len(names) > 2 and names[2] == "j":
        x1, x2, first_var = arr[:, 1], arr[:, 3], 4
    else:
        x1, x2, first_var = arr[:, 1], np.zeros(len(arr)), 2
    # coordinates are printed with finite precision; merge on the printed values
    x1u, i1 = np.unique(x1, return_inverse=True)
    x2u, i2 = np.unique(x2, return_inverse=True)
    out = {"time": header[0], "cycle": header[1], "x1v": x1u, "x2v": x2u}
    for k, name in enumerate(names[first_var:]):
        field = np.full((len(x2u), len(x1u)), np.nan)
        field[i2, i1] = arr[:, first_var + k]
        out[name] = field
    return out


def _read_athdf(path) -> dict:
    root = pathlib.Path(__file__).resolve()
    for d in root.parents:
        if (d / "vis" / "python" / "athena_read.py").is_file():
            sys.path.insert(0, str(d / "vis" / "python"))
            break
    import athena_read                                            # noqa: E402
    raw = athena_read.athdf(str(path))
    out = {"time": float(raw["Time"]), "cycle": 0, "x1v": raw["x1v"], "x2v": raw["x2v"]}
    for name in raw["VariableNames"]:
        name = name.decode() if isinstance(name, bytes) else name
        out[name] = np.asarray(raw[name])[0]
    return out


def faces(x1v: np.ndarray, x1min: float, x1max: float) -> np.ndarray:
    """Uniform cell faces for the given centres and domain."""
    return np.linspace(x1min, x1max, len(x1v) + 1)


def volumes_cyl(x1f: np.ndarray, nx2: int, dphi: float) -> np.ndarray:
    """(nx2, nx1) cell volumes of a unit-height cylindrical grid."""
    v = 0.5 * (x1f[1:]**2 - x1f[:-1]**2) * dphi
    return np.tile(v, (nx2, 1))
