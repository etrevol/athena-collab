"""Geometry and reading in the plotting package: what decides where a cell is drawn.

    python3 -m pytest tools/ath/tests -q
"""

import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "ath"))

from ath.vis import data                                    # noqa: E402


def _mesh(coord, b1, b2, b3=(0.0, 1.0, 1, 1.0)):
    return data.Mesh(coord, [b1, b2, b3], gamma=1.3)


def test_ratio_faces_end_on_the_boundary():
    f = data._faces(0.4, 5.0, 64, 1.03)
    assert math.isclose(f[0], 0.4) and math.isclose(f[-1], 5.0)
    assert np.all(np.diff(f) > 0)
    assert math.isclose((f[-1] - f[-2]) / (f[1] - f[0]), 1.03 ** 63, rel_tol=1e-9)


def test_cylindrical_volumes_sum_to_the_annulus():
    m = _mesh("cylindrical", (1.0, 2.0, 16, 1.0), (0.0, 2 * math.pi, 32, 1.0))
    fr = data.Frame(0.0, 0, m, [np.zeros(16), np.zeros(32), np.zeros(1)],
                    {"rho": np.ones((1, 32, 16))})
    assert math.isclose(fr.volumes().sum(), math.pi * (4 - 1), rel_tol=1e-12)


def test_spherical_volumes_sum_to_the_shell():
    m = _mesh("spherical_polar", (1.0, 2.0, 8, 1.0), (0.0, math.pi, 8, 1.0),
              (0.0, 2 * math.pi, 4, 1.0))
    fr = data.Frame(0.0, 0, m, [np.zeros(8), np.zeros(8), np.zeros(4)],
                    {"rho": np.ones((4, 8, 8))})
    assert math.isclose(fr.volumes().sum(), 4 / 3 * math.pi * (8 - 1), rel_tol=1e-12)


def test_corners_put_a_disk_and_a_meridional_plane_in_real_space():
    m = _mesh("cylindrical", (1.0, 2.0, 4, 1.0), (0.0, 2 * math.pi, 8, 1.0))
    fr = data.Frame(0.0, 0, m, [np.zeros(4), np.zeros(8), np.zeros(1)], {})
    X, Y, labels = data.corners(fr, (0, 1))
    assert labels == ("x", "y")
    assert np.allclose(np.hypot(X, Y)[0], m.faces(0))
    m = _mesh("spherical_polar", (1.0, 2.0, 4, 1.0), (0.0, math.pi, 8, 1.0))
    fr = data.Frame(0.0, 0, m, [np.zeros(4), np.zeros(8), np.zeros(1)], {})
    X, Y, labels = data.corners(fr, (0, 1))
    assert labels == ("R", "z")
    assert np.all(X >= -1e-12)                                # theta in [0, pi] stays at R >= 0
    assert math.isclose(Y[0, -1], 2.0) and math.isclose(Y[-1, -1], -2.0)


def test_plane_cuts_a_3d_frame_along_the_named_axis():
    m = _mesh("cartesian", (0.0, 1.0, 4, 1.0), (0.0, 1.0, 3, 1.0), (0.0, 1.0, 5, 1.0))
    v = np.arange(5 * 3 * 4, dtype=float).reshape(5, 3, 4)
    x = [np.linspace(0.125, 0.875, 4), np.linspace(1 / 6, 5 / 6, 3), np.linspace(0.1, 0.9, 5)]
    fr = data.Frame(0.0, 0, m, x, {"rho": v})
    a, axes = data.plane(fr, "rho")
    assert axes == (0, 1) and np.array_equal(a, v[2])
    a, axes = data.plane(fr, "rho", "x2=0.5")
    assert axes == (0, 2) and np.array_equal(a, v[:, 1, :])
    a, axes = data.plane(fr, "rho", "x1=0")
    assert axes == (1, 2) and np.array_equal(a, v[:, :, 0])


def test_tab_blocks_are_stitched_into_one_mesh(tmp_path):
    m = _mesh("cylindrical", (1.0, 2.0, 4, 1.0), (0.0, 1.0, 2, 1.0))
    head = "# Athena++ data at time=2.5e-01  cycle=40  variables=prim \n" \
           "# i       x1v      j       x2v         rho          press\n"
    files = []
    for b, (i0, rows) in enumerate([(0, [(0, 0), (1, 0), (0, 1), (1, 1)]),
                                    (2, [(0, 0), (1, 0), (0, 1), (1, 1)])]):
        lines = [f"{i + i0 + 2:04d} {1.125 + 0.25 * (i + i0):.6e} {j + 2:04d} {0.25 + 0.5 * j:.6e} "
                 f"{10 * j + i + i0 + 1:.6e} 1.0" for i, j in rows]
        f = tmp_path / f"p.block{b}.out1.00003.tab"
        f.write_text(head + "\n".join(lines) + "\n")
        files.append(f)
    fr = data.read_frame(files, m)
    assert (fr.time, fr.cycle) == (0.25, 40)
    assert fr.get("density").shape == (1, 2, 4)
    assert np.array_equal(fr.get("rho")[0], [[1, 2, 3, 4], [11, 12, 13, 14]])
    assert np.allclose(fr.get("T"), 1.0 / fr.get("rho"))


class _Frames(data.View):
    def __init__(self, times):
        self._times, self.unit = times, 10.0

    def index(self, out=1):
        return list(range(len(self._times)))

    def time_of(self, k, out=1):
        return self._times[k]


def test_pick_reads_positions_strides_and_times():
    v = _Frames([0.0, 5.0, 10.0, 15.0, 20.0, 25.0])
    assert v.pick(None) == [5]
    assert v.pick("0,mid,-1") == [0, 3, 5]
    assert v.pick("every:2") == [0, 2, 4]
    assert v.pick("t=9") == [2]
    assert v.pick("o=1.6") == [3]                             # in run units: 16 model time
    assert v.pick("99") == [5]
