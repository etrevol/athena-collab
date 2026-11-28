// Newtonian Papaloizou-Pringle torus (l = const) around a point mass, in 3D spherical
// polar coordinates (r, theta, phi). Gravity is Athena++'s own <problem>/GM source term.
//
// Torus: h = C + GM/r - l^2 / (2 R^2), R = r sin(theta), l^2 = GM r_c, h(r_in) = 0;
// rho = rho_max (h / h_max)^n, p = rho h / (n + 1), v_phi = l / R.
// Around it a static atmosphere in hydrostatic balance with the point mass:
// rho_a = rho_atm (r / r_c)^(-3/2), p_a = rho_a GM / (2.5 r).

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>
#include <stdexcept>

#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../bvals/bvals.hpp"
#include "../coordinates/coordinates.hpp"
#include "../eos/eos.hpp"
#include "../field/field.hpp"
#include "../hydro/hydro.hpp"
#include "../mesh/mesh.hpp"
#include "../parameter_input.hpp"

namespace {
Real gm, r_c, l2, c_torus, h_max, n_poly, gamma_gas, rho_atm, pert_amp;
int pert_m;

Real Enthalpy(Real r, Real theta) {
  Real big_r = r * std::sin(theta);
  return c_torus + gm / r - 0.5 * l2 / SQR(big_r);
}

void Atmosphere(Real r, Real *rho, Real *p) {
  *rho = rho_atm * std::pow(r / r_c, -1.5);
  *p = *rho * gm / (2.5 * r);
}

// The ghost zones hold the atmosphere; gas may leave through the boundary, never enter.
void HoldAtmosphere(Coordinates *pco, AthenaArray<Real> &prim, int i, int src, Real sign,
                    int jl, int ju, int kl, int ku) {
  for (int k=kl; k<=ku; ++k) {
    for (int j=jl; j<=ju; ++j) {
      Real rho, p;
      Atmosphere(pco->x1v(i), &rho, &p);
      prim(IDN,k,j,i) = rho;
      prim(IPR,k,j,i) = p;
      prim(IVX,k,j,i) = sign * std::max(sign * prim(IVX,k,j,src), 0.0);
      prim(IVY,k,j,i) = 0.0;
      prim(IVZ,k,j,i) = 0.0;
    }
  }
}

void InnerX1(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim, FaceField &b,
             Real time, Real dt, int il, int iu, int jl, int ju, int kl, int ku,
             int ngh) {
  for (int i=1; i<=ngh; ++i) HoldAtmosphere(pco, prim, il-i, il, -1.0, jl, ju, kl, ku);
}

void OuterX1(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim, FaceField &b,
             Real time, Real dt, int il, int iu, int jl, int ju, int kl, int ku,
             int ngh) {
  for (int i=1; i<=ngh; ++i) HoldAtmosphere(pco, prim, iu+i, iu, 1.0, jl, ju, kl, ku);
}

// Mass denser than ten times the local atmosphere: the torus body.
Real TorusMass(MeshBlock *pmb, int iout) {
  Real m = 0.0;
  for (int k=pmb->ks; k<=pmb->ke; ++k) {
    for (int j=pmb->js; j<=pmb->je; ++j) {
      for (int i=pmb->is; i<=pmb->ie; ++i) {
        Real rho_a, p_a;
        Atmosphere(pmb->pcoord->x1v(i), &rho_a, &p_a);
        Real rho = pmb->phydro->u(IDN,k,j,i);
        if (rho > 10.0 * rho_a) m += rho * pmb->pcoord->GetCellVolume(k,j,i);
      }
    }
  }
  return m;
}
}  // namespace

void Mesh::InitUserMeshData(ParameterInput *pin) {
  if (std::strcmp(COORDINATE_SYSTEM, "spherical_polar") != 0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in pp_torus3d: configure with --coord=spherical_polar"
        << std::endl;
    ATHENA_ERROR(msg);
  }
  gm = pin->GetReal("problem", "GM");
  r_c = pin->GetReal("problem", "r_c");
  Real r_in = pin->GetReal("problem", "r_in");
  rho_atm = pin->GetReal("problem", "rho_atm");
  pert_amp = pin->GetOrAddReal("problem", "pert_amp", 0.0);
  pert_m = pin->GetOrAddInteger("problem", "pert_m", 1);
  gamma_gas = pin->GetReal("hydro", "gamma");
  n_poly = 1.0 / (gamma_gas - 1.0);
  l2 = gm * r_c;
  c_torus = 0.5 * l2 / SQR(r_in) - gm / r_in;
  h_max = c_torus + gm / r_c - 0.5 * l2 / SQR(r_c);
  if (h_max <= 0.0 || r_in >= r_c) {
    std::stringstream msg;
    msg << "### FATAL ERROR in pp_torus3d: r_in = " << r_in << " must lie inside r_c = "
        << r_c << std::endl;
    ATHENA_ERROR(msg);
  }
  if (mesh_bcs[BoundaryFace::inner_x1] == GetBoundaryFlag("user"))
    EnrollUserBoundaryFunction(BoundaryFace::inner_x1, InnerX1);
  if (mesh_bcs[BoundaryFace::outer_x1] == GetBoundaryFlag("user"))
    EnrollUserBoundaryFunction(BoundaryFace::outer_x1, OuterX1);
  AllocateUserHistoryOutput(1);
  EnrollUserHistoryOutput(0, TorusMass, "torus_mass");
}

void MeshBlock::ProblemGenerator(ParameterInput *pin) {
  for (int k=ks; k<=ke; ++k) {
    for (int j=js; j<=je; ++j) {
      for (int i=is; i<=ie; ++i) {
        Real r = pcoord->x1v(i), theta = pcoord->x2v(j), phi = pcoord->x3v(k);
        Real rho, p, v_phi = 0.0;
        Atmosphere(r, &rho, &p);
        Real h = Enthalpy(r, theta);
        if (h > 0.0) {
          Real rho_t = std::pow(h / h_max, n_poly);
          if (rho_t > rho) {
            rho = rho_t * (1.0 + pert_amp * std::cos(pert_m * phi));
            p = rho_t * h / (n_poly + 1.0);
            v_phi = std::sqrt(l2) / (r * std::sin(theta));
          }
        }
        phydro->u(IDN,k,j,i) = rho;
        phydro->u(IM1,k,j,i) = 0.0;
        phydro->u(IM2,k,j,i) = 0.0;
        phydro->u(IM3,k,j,i) = rho * v_phi;
        phydro->u(IEN,k,j,i) = p / (gamma_gas - 1.0) + 0.5 * rho * SQR(v_phi);
      }
    }
  }
}
