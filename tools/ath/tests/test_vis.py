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


def _write_vtk(path, x, y, z, fields, time=0.5):
    """A legacy-VTK MeshBlock file laid out as Athena++ writes it."""
    import struct
    head = (f"# vtk DataFile Version 2.0\n# Athena++ data at time={time:e}  level=0  domain=0  "
            f"variables=prim \nBINARY\nDATASET RECTILINEAR_GRID\nDIMENSIONS {len(x)} {len(y)} {len(z)}\n")
    out = head.encode()
    for tag, v in (("X", x), ("Y", y), ("Z", z)):
        out += f"{tag}_COORDINATES {len(v)} float\n".encode() + struct.pack(f">{len(v)}f", *v) + b"\n"
    n = max(len(x) - 1, 1) * max(len(y) - 1, 1) * max(len(z) - 1, 1)
    out += f"\nCELL_DATA {n}\n".encode()
    for name, arr in fields.items():
        a = np.asarray(arr, ">f4")
        if a.ndim == 4:
            out += f"\nVECTORS {name} float\n".encode() + a.tobytes()
        else:
            out += f"SCALARS {name} float\nLOOKUP_TABLE default\n".encode() + a.tobytes()
    path.write_bytes(out)


def test_vtk_blocks_are_stitched_and_vectors_split(tmp_path):
    m = _mesh("cartesian", (0.0, 1.0, 4, 1.0), (0.0, 1.0, 2, 1.0), (0.0, 1.0, 1, 1.0))
    files = []
    for b, x0 in enumerate((0.0, 0.5)):
        x = [x0, x0 + 0.25, x0 + 0.5]
        rho = np.arange(4, dtype=float).reshape(1, 2, 2) + 10 * b
        vel = np.zeros((1, 2, 2, 3))
        vel[..., 1] = 7.0
        f = tmp_path / f"Blast.block{b}.out2.00003.vtk"
        _write_vtk(f, x, [0.0, 0.5, 1.0], [0.0], {"rho": rho, "vel": vel})
        files.append(f)
    fr = data.read_frame(files, m)
    assert fr.time == 0.5
    assert fr.get("rho").shape == (1, 2, 4)
    assert np.array_equal(fr.get("rho")[0], [[0, 1, 10, 11], [2, 3, 12, 13]])
    assert np.all(fr.get("vel2") == 7.0)
    assert np.allclose(fr.faces(0), [0, 0.25, 0.5, 0.75, 1.0])


def test_snapshots_are_found_by_number_or_named_id(tmp_path):
    from ath import frames
    for n in ("disk.block0.out1.00000.tab", "disk.block1.out1.00000.tab", "fm.prim.00002.athdf",
              "fm.user.00002.athdf", "fm.00000.rst", "fm.hst"):
        (tmp_path / n).write_text("")
    assert frames.outputs(tmp_path) == [1, "prim", "user"]
    assert len(frames.index(tmp_path, 1)[0][1]) == 2
    assert frames.index(tmp_path, "prim")[0][0] == 2


def test_kerr_schild_coordinates_round_trip():
    m = _mesh("kerr-schild", (2.0, 30.0, 4, 1.0), (0.0, math.pi, 4, 1.0), (0.0, 2 * math.pi, 4, 1.0))
    m.spin = 0.9
    r, th, ph = np.array([3.0, 12.0]), np.array([0.4, 2.0]), np.array([0.3, 5.0])
    x, y, z = data.to_cartesian(m, r, th, ph)
    r2, th2, ph2 = data.from_cartesian(m, x, y, z)
    assert np.allclose(r2, r) and np.allclose(th2, th) and np.allclose(ph2, ph)


def test_lorentz_factor_and_plasma_beta():
    m = _mesh("minkowski", (0.0, 1.0, 2, 1.0), (0.0, 1.0, 1, 1.0))
    m.relativity = "gr"
    u = 0.9 / math.sqrt(1 - 0.81)                             # u = W v for v = 0.9
    fr = data.Frame(0.0, 0, m, [np.array([0.25, 0.75]), np.zeros(1), np.zeros(1)],
                    {"rho": np.ones((1, 1, 2)), "vel1": np.full((1, 1, 2), u), "vel2": np.zeros((1, 1, 2)),
                     "vel3": np.zeros((1, 1, 2))})
    assert np.allclose(fr.get("W"), 1 / math.sqrt(1 - 0.81))
    assert np.allclose(fr.get("vmag"), 0.9)
    m2 = _mesh("cartesian", (0.0, 1.0, 2, 1.0), (0.0, 1.0, 1, 1.0))
    b = np.array([[[0.0, 2.0]]])
    fr2 = data.Frame(0.0, 0, m2, [np.array([0.25, 0.75]), np.zeros(1), np.zeros(1)],
                     {"press": np.ones((1, 1, 2)), "Bcc1": b, "Bcc2": 0 * b, "Bcc3": 0 * b})
    beta = fr2.get("beta")[0, 0]
    assert np.isnan(beta[0]) and math.isclose(beta[1], 0.5)    # no field: no beta


def test_a_folder_of_output_reads_like_a_run(tmp_path):
    (tmp_path / "athinput").write_text("<comment>\nconfigure = -s --prob gr_shock_tube --coord cartesian\n\n"
                                       "<mesh>\nnx1 = 4\nx1min = 0\nx1max = 1\n\n<hydro>\ngamma = 1.333\n")
    loose = data.Loose(tmp_path)
    spec = loose.spec()
    assert "--coord=cartesian" not in spec["build"]["configure"]
    mesh = data.Mesh.of_run(loose, spec)
    assert (mesh.coord, mesh.relativity, mesh.gamma) == ("cartesian", "sr", 1.333)
    assert data.Loose(tmp_path, coord="minkowski").spec()["build"]["configure"][-1] == "--coord=minkowski"


def test_volume_renders_a_sphere_round():
    from ath.vis import volume
    import matplotlib
    n = 24
    m = _mesh("cartesian", (-1.0, 1.0, n, 1.0), (-1.0, 1.0, n, 1.0), (-1.0, 1.0, n, 1.0))
    c = np.linspace(-1 + 1 / n, 1 - 1 / n, n)
    Z, Y, X = np.meshgrid(c, c, c, indexing="ij")
    rho = np.where(X ** 2 + Y ** 2 + Z ** 2 < 0.5 ** 2, 2.0, 1.0)
    fr = data.Frame(0.0, 0, m, [c, c, c], {"rho": rho})
    vol = volume.Volume(fr, rho, 1.0, 2.0, False)
    img, R, tf = volume.render(vol, matplotlib.colormaps["inferno"], mode="mip", view=(0.0, 0.0), res=48)
    lit = img.sum(axis=2) > 1.5
    assert lit[24, 24] and not lit[2, 2]                       # the sphere is in the middle
    assert abs(lit[24].sum() - lit[:, 24].sum()) <= 2          # and as wide as it is tall
