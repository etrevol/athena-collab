"""ath new: a problem that runs from the first minute.

    ath new <name> --from <problem>     copy a problem (definition, model, theory, generator)
    ath new <name> [--coord cylindrical] a minimal uniform-state problem to build on

Either way `ath info`, `ath run`, `ath verify` and the theory notebook work on it at once;
the physics is then written into the generator and model.py, which is the judgement part.
"""

from __future__ import annotations

import json
import pathlib
import re
import shutil

from .problem import Problem

PGEN = """// {title}

// C++ headers
#include <cmath>

// Athena++ headers
#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../coordinates/coordinates.hpp"
#include "../eos/eos.hpp"
#include "../hydro/hydro.hpp"
#include "../mesh/mesh.hpp"
#include "../parameter_input.hpp"

namespace {{
Real rho0, p0;

Real TotalMass(MeshBlock *pmb, int iout);
}}  // namespace

void Mesh::InitUserMeshData(ParameterInput *pin) {{
  rho0 = pin->GetReal("problem", "rho0");
  p0   = pin->GetReal("problem", "p0");
  AllocateUserHistoryOutput(1);
  EnrollUserHistoryOutput(0, TotalMass, "total_mass", UserHistoryOperation::sum);
}}

void MeshBlock::ProblemGenerator(ParameterInput *pin) {{
  Real gm1 = peos->GetGamma() - 1.0;
  for (int k=ks; k<=ke; ++k) {{
    for (int j=js; j<=je; ++j) {{
      for (int i=is; i<=ie; ++i) {{
        phydro->u(IDN,k,j,i) = rho0;
        phydro->u(IM1,k,j,i) = 0.0;
        phydro->u(IM2,k,j,i) = 0.0;
        phydro->u(IM3,k,j,i) = 0.0;
        phydro->u(IEN,k,j,i) = p0 / gm1;
      }}
    }}
  }}
}}

namespace {{
Real TotalMass(MeshBlock *pmb, int iout) {{
  Real m = 0.0;
  for (int k=pmb->ks; k<=pmb->ke; ++k)
    for (int j=pmb->js; j<=pmb->je; ++j)
      for (int i=pmb->is; i<=pmb->ie; ++i)
        m += pmb->phydro->u(IDN,k,j,i) * pmb->pcoord->GetCellVolume(k,j,i);
  return m;
}}
}}  // namespace
"""

PROBLEM_TOML = """[problem]
title = "{title}"
pgen = "{name}"
configure = [{configure}]
coordinates = "{coord}"
template = "athinput.template"
time_unit = "code"
figures = ["history", "profiles", "map", "summary"]

# kind: physical | numerical (must not change the answer) | run | build
[params]
rho0   = {{ default = 1.0, unit = "", kind = "physical",  doc = "background density" }}
p0     = {{ default = 1.0, unit = "", kind = "physical",  doc = "background pressure" }}
gamma  = {{ default = 1.6666666666666667, unit = "", kind = "physical", doc = "adiabatic index" }}
cfl    = {{ default = 0.4, unit = "", kind = "numerical", doc = "Courant number" }}
t_end  = {{ default = 1.0, unit = "code", kind = "run", doc = "run length" }}
frames = {{ default = 11,  unit = "", kind = "run", doc = "prim snapshots, evenly spaced, including t = 0" }}
nx1    = {{ default = 64,  unit = "", kind = "run", doc = "cells in x1" }}
nx2    = {{ default = 64,  unit = "", kind = "run", doc = "cells in x2 (1 for a 1D run)" }}
digits = {{ default = 8,   unit = "", kind = "run", doc = "significant digits in .tab snapshots" }}
flux   = {{ default = "hllc", unit = "", kind = "build", doc = "Riemann solver" }}
nghost = {{ default = 2, unit = "", kind = "build", doc = "ghost zones" }}
mpi    = {{ default = 0, unit = "", kind = "build", doc = "MPI ranks; 0 = serial build" }}

[verify]
symmetry = ""
"""

MODEL = '''"""{title}: derived quantities, the input file, and the checks before a run."""

from __future__ import annotations

import math


def derive(p: dict) -> dict:
    cs = math.sqrt(p["gamma"] * p["p0"] / p["rho0"])
    return dict(cs=cs, crossing_time={x1len} / cs)


def time_unit(p: dict, d: dict) -> float:
    return 1.0


def inputs(p: dict, d: dict) -> dict:
    frames = max(int(p["frames"]), 1)
    return dict(tlim=p["t_end"], out1_dt=p["t_end"] / max(frames - 1, 1), out3_dt=p["t_end"] / 100,
                tab_format=f"%.{{int(p['digits']) - 1}}e", cfl=p["cfl"], nx1=p["nx1"], nx2=p["nx2"],
                gamma=p["gamma"], rho0=p["rho0"], p0=p["p0"], _drop=[])


def checks(p: dict, d: dict) -> list:
    out = []
    out.append(("ok" if p["rho0"] > 0 and p["p0"] > 0 else "FAIL", "positive state",
                f"rho0 = {{p['rho0']}}, p0 = {{p['p0']}}"))
    out.append(("ok" if p["gamma"] > 1 else "FAIL", "adiabatic index", f"gamma = {{p['gamma']}}"))
    return out


def cost(p: dict, d: dict) -> dict:
    cells = p["nx1"] * max(p["nx2"], 1)
    dx = {x1len} / p["nx1"]
    dt = p["cfl"] * dx / d["cs"]
    cycles = p["t_end"] / dt
    return dict(dt=dt, cycles=cycles, seconds=cells * cycles / 3.7e6,
                bytes=int(p["frames"]) * cells * (4 + 5 * (int(p["digits"]) + 7)))


def health(p: dict, d: dict) -> dict:
    return dict(mass_column="total_mass", mass_drift_warn=1e-12, mass_drift_fail=1e-8)


def summary(p: dict, d: dict) -> list:
    return [f"state      rho0 = {{p['rho0']}}, p0 = {{p['p0']}}, gamma = {{p['gamma']:.4g}}",
            f"sound      c_s = {{d['cs']:.4g}}, domain crossing time {{d['crossing_time']:.4g}}"]


def profiles(p: dict, d: dict, r):
    import numpy as np
    r = np.asarray(r, dtype=float)
    return dict(rho=np.full_like(r, p["rho0"]), press=np.full_like(r, p["p0"]))
'''

DOMAINS = {
    "cartesian": dict(x1=(-0.5, 0.5), x2=(-0.5, 0.5), bc1="periodic", bc2="periodic", x1len=1.0),
    "cylindrical": dict(x1=(0.5, 2.0), x2=(0.0, 6.28318530718), bc1="outflow", bc2="periodic", x1len=1.5),
    "spherical_polar": dict(x1=(0.5, 2.0), x2=(0.1, 3.04159265359), bc1="outflow", bc2="reflecting", x1len=1.5),
}

TEMPLATE = """<comment>
problem   = {title}
configure = --prob={name}{coord_flag}

<job>
problem_id = {name}  # basename of output filenames

<output1>
file_type   = tab           # output format
variable    = prim          # variables to be output
dt          = {{out1_dt}}     # time increment between outputs
dcycle      = -1            # cycle increment between outputs (-1 = unused)
data_format = {{tab_format}}  # output format specifier

<output3>
file_type   = hst           # output format
dt          = {{out3_dt}}     # time increment between outputs
dcycle      = -1            # cycle increment between outputs (-1 = unused)
data_format = %24.16e       # output format specifier

<time>
cfl_number     = {{cfl}}   # Courant, Friedrichs & Lewy number
nlim           = -1        # cycle limit (-1 = unlimited)
tlim           = {{tlim}}  # time limit
integrator     = vl2       # time integration algorithm
xorder         = 2         # order of spatial reconstruction
ncycle_out     = 100       # interval for stdout summary info
dt_diagnostics = 0         # print dt_hyperbolic and dt_parabolic with each summary

<mesh>
nx1    = {{nx1}}   # number of zones in X1-direction
x1min  = {x1min}   # minimum value of X1
x1max  = {x1max}   # maximum value of X1
ix1_bc = {bc1}     # inner-X1 boundary condition flag
ox1_bc = {bc1}     # outer-X1 boundary condition flag

nx2    = {{nx2}}   # number of zones in X2-direction
x2min  = {x2min}   # minimum value of X2
x2max  = {x2max}   # maximum value of X2
ix2_bc = {bc2}     # inner-X2 boundary condition flag
ox2_bc = {bc2}     # outer-X2 boundary condition flag

nx3    = 1         # number of zones in X3-direction
x3min  = -0.5      # minimum value of X3
x3max  = 0.5       # maximum value of X3
ix3_bc = periodic  # inner-X3 boundary condition flag
ox3_bc = periodic  # outer-X3 boundary condition flag

<hydro>
gamma = {{gamma}}  # ratio of specific heats

<problem>
rho0 = {{rho0}}  # background density
p0   = {{p0}}    # background pressure
"""

KNOWLEDGE = """# {name}: what the checks cannot tell you

Read before designing runs for this problem. Parameters and what the generator reads:
`ath info {name}`. Write here only physical judgement the tool cannot enforce.
"""


def new(tree, name: str, source: str | None = None, coord: str = "cartesian") -> list[pathlib.Path]:
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError("a problem name is lower case letters, digits and _")
    pdir = tree.problems_dir / name
    pgen = tree.root / "src" / "pgen" / f"{name}.cpp"
    if pdir.exists() or pgen.exists():
        raise FileExistsError(f"{name} exists")
    made = []
    if source:
        src = Problem(tree, source)
        shutil.copytree(src.dir, pdir, ignore=shutil.ignore_patterns("variants.toml", "__pycache__"))
        shutil.copy2(src.pgen_path, pgen)
        for f in pdir.iterdir():
            if f.suffix in (".toml", ".template", ".ipynb", ".py"):
                text = f.read_text()
                text = text.replace(f'pgen = "{src.pgen_name}"', f'pgen = "{name}"')
                text = text.replace(f"--prob={src.pgen_name}", f"--prob={name}")
                text = text.replace(f"problem_id = {src.pgen_name}", f"problem_id = {name}")
                text = text.replace(f'"{source}"', f'"{name}"')
                f.write_text(text)
        made += [pdir, pgen]
    else:
        if coord not in DOMAINS:
            raise ValueError(f"--coord is one of {', '.join(DOMAINS)}")
        dom = DOMAINS[coord]
        title = f"{name}: uniform {coord} state (a starting point)"
        pdir.mkdir(parents=True)
        pgen.write_text(PGEN.format(title=title))
        configure = f'"--coord={coord}"' if coord != "cartesian" else ""
        (pdir / "problem.toml").write_text(PROBLEM_TOML.format(title=title, name=name, coord=coord,
                                                               configure=configure))
        (pdir / "model.py").write_text(MODEL.format(title=title, x1len=dom["x1len"]))
        (pdir / "athinput.template").write_text(TEMPLATE.format(
            title=title, name=name, coord_flag=f" --coord={coord}" if coord != "cartesian" else "",
            x1min=dom["x1"][0], x1max=dom["x1"][1], x2min=dom["x2"][0], x2max=dom["x2"][1],
            bc1=dom["bc1"], bc2=dom["bc2"]))
        nbk = json.loads((tree.problems_dir / "acc_disk_visc" / "theory.ipynb").read_text()) \
            if (tree.problems_dir / "acc_disk_visc" / "theory.ipynb").is_file() else None
        if nbk:
            keep = [c for c in nbk["cells"] if not any(k in "".join(c["source"])
                                                       for k in ("spectrum", "predictions", "## Predictions"))]
            for c in keep:
                c["source"] = [s.replace("acc_disk_visc", name) for s in c["source"]]
            nbk["cells"] = keep
            (pdir / "theory.ipynb").write_text(json.dumps(nbk, indent=1) + "\n")
        made += [pdir, pgen]
    agents = pathlib.Path.home() / "athena-agents" / "athena" / "knowledge"
    if agents.is_dir() and not (agents / f"{name}.md").exists():
        (agents / f"{name}.md").write_text(KNOWLEDGE.format(name=name))
        made.append(agents / f"{name}.md")
    return made


def cli(tree, a, out):
    made = new(tree, a.name, a.source, a.coord)
    for m in made:
        out.say(f"created {tree.rel(m)}")
    out.say(f"next: ath info {a.name};  ath run {a.name} --dry-run;  the physics goes into "
            f"src/pgen/{a.name}.cpp and problems/{a.name}/model.py (procedure: new-problem)")
    out.put("created", [str(m) for m in made])
    return out.done()
