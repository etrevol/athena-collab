"""Small outputs of upstream generators in results/samples/, one per coordinate system and
file format ath vis reads: something to point it at besides the torus.

    python3 tools/ath/tests/samples.py [name ...]

Sequential and niced (the laptop has shut down under parallel load); the binaries are
cached in .ath/bin, so a second call only reruns Athena++, seconds per sample.
"""

import os
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "ath"))
os.environ.setdefault("ATH_ROOT", str(ROOT))

from ath import build                                       # noqa: E402
from ath.paths import Tree                                  # noqa: E402

H5 = ["-hdf5", "--hdf5_path=/usr", "--include=/usr/include/hdf5/serial",
      "--lib_path=/usr/lib/x86_64-linux-gnu/hdf5/serial"]

# name: (generator, configure, input, overrides, what it shows)
SAMPLES = {
    "blast3d": ("blast", ["--prob=blast"], "inputs/hydro/athinput.blast",
                ["mesh/nx1=32", "mesh/nx2=32", "mesh/nx3=32", "mesh/x3min=-0.5", "mesh/x3max=0.5",
                 "output2/dt=0.04", "time/tlim=0.2"], "3D Cartesian, vtk"),
    "blast_sph": ("blast", ["--prob=blast", "--coord=spherical_polar"], "inputs/hydro/athinput.blast_sph",
                  ["mesh/nx1=32", "mesh/nx2=32", "mesh/nx3=48", "output1/dt=0.05", "time/tlim=0.2"],
                  "3D spherical-polar wedge, vtk"),
    "fm_torus": ("gr_torus", ["-g", "-b", "--prob=gr_torus", "--coord=kerr-schild", "--flux=hlle",
                              "--nghost=4", *H5],
                 "inputs/mhd_gr/athinput.fm_torus", ["time/nlim=1"], "3D GR MHD torus, Kerr-Schild, athdf"),
    "fm_torus2d": ("gr_torus", ["-g", "-b", "--prob=gr_torus", "--coord=kerr-schild", "--flux=hlle",
                                "--nghost=4", *H5],
                   "inputs/mhd_gr/athinput.fm_torus",
                   ["mesh/nx3=1", "meshblock/nx3=1", "mesh/ix2_bc=polar_wedge", "mesh/ox2_bc=polar_wedge",
                    "time/tlim=4.0", "output2/dt=2.0", "output3/dt=2.0"],
                   "2D axisymmetric GR MHD torus (r, theta), athdf"),
    "sr_shock": ("gr_shock_tube", ["-s", "--prob=gr_shock_tube", "--coord=cartesian"],
                 "inputs/hydro_sr/athinput.mb_1", ["output1/variable=prim", "output1/dt=0.1"],
                 "1D special-relativistic shock tube, tab"),
    "mink_shock": ("gr_shock_tube", ["-g", "--prob=gr_shock_tube", "--coord=minkowski", "--flux=hlle"],
                   "inputs/hydro_sr/athinput.mb_1", ["output1/variable=prim", "output1/dt=0.1"],
                   "1D shock tube in Minkowski coordinates, tab"),
    "field_loop": ("field_loop", ["-b", "--prob=field_loop"], "inputs/mhd/athinput.field_loop",
                   ["time/tlim=0.5", "output2/dt=0.1"], "2D MHD, vtk"),
}


def make(name: str, tree: Tree) -> None:
    pgen, conf, inp, over, what = SAMPLES[name]
    d = tree.results / "samples" / name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    rec = build.build(tree, pgen, conf, log=lambda *a: print(name, *a, flush=True), jobs=2)
    (d / "athinput").write_text((tree.root / inp).read_text())
    r = subprocess.run(["nice", "-n", "10", rec["binary"], "-i", "athinput", *over], cwd=d,
                       capture_output=True, text=True)
    (d / "log.txt").write_text(r.stdout + r.stderr)
    n = sum(1 for p in d.iterdir() if p.suffix in (".vtk", ".tab", ".athdf"))
    fatal = "FATAL" in r.stdout + r.stderr
    print(f"{name:11} {'FAILED' if fatal or not n else 'ok':6} {n:3} snapshots  {what}", flush=True)


if __name__ == "__main__":
    tree = Tree()
    for name in sys.argv[1:] or SAMPLES:
        make(name, tree)
