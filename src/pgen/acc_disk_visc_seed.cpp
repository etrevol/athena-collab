//========================================================================================
// Papaloizou-Pringle torus with alpha-viscosity. Cylindrical (r, phi), 2.5D.
// Variant "seed": a non-axisymmetric radial-velocity perturbation inside the torus, so
// the Papaloizou-Pringle modes grow from a known amplitude instead of from round-off.
//========================================================================================

// C++ headers
#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

// Athena++ headers
#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../bvals/bvals.hpp"
#include "../coordinates/coordinates.hpp"
#include "../eos/eos.hpp"
#include "../hydro/hydro.hpp"
#include "../hydro/srcterms/hydro_srcterms.hpp"
#include "../hydro/hydro_diffusion/hydro_diffusion.hpp"
#include "../mesh/mesh.hpp"
#include "../parameter_input.hpp"

namespace {
  // Physical Constants (CGS units)
  const Real C_LIGHT = 2.99792458e10;  // Speed of light [cm/s]
  const Real K_B     = 1.380649e-16;   // Boltzmann constant [erg/K]
  const Real M_P     = 1.67262192e-24; // Proton mass [g]
  const Real G_GRAV  = 6.67430e-8;     // Gravitational constant [cm^3/(g s^2)]
  const Real M_SUN   = 1.98841e33;     // Solar mass [g]
  const Real YR_TO_S = 3.15576e7;      // Year to seconds conversion

  // Input Physical Parameters
  Real T_0;          // Reference temperature [K]
  Real mu_gas;       // Mean molecular weight
  Real chi_param;    // Scaling parameter (r_0 / r_g)
  Real M_bh;         // Black hole mass [M_sun]
  Real rho_0;        // Reference physical density [g/cm^3]

  // Derived Dimensionless Parameters
  Real beta_param;   // Dimensionless gravity (calculated internally)
  Real r_center;     // Dimensionless shifted center of the disk
  Real C_prime;      // Geometric disk thickness parameter
  Real gamma_gas;    // Adiabatic index
  Real n_poly;       // Polytropic index
  Real nu_iso;       // Kinematic viscosity (isotropic, Athena++ core parameter)
  Real alpha_visc;   // Alpha viscosity parameter
  Real rho_floor;    // Density floor (hard numerical safety net)
  Real press_floor;  // Pressure floor (hard numerical safety net)
  Real r_inner;      // Inner disk geometric boundary
  Real r_outer;      // Outer disk geometric boundary

  // Ambient medium: a balanced background, distinct from the floors
  Real rho_atm;      // Ambient density
  Real cs2_atm;      // Ambient p/rho
  Real p_atm;        // Ambient pressure
  Real visc_rho_cut; // Density below which alpha-viscosity is smoothly switched off
  Real pert_amp;     // Seed amplitude of v_r, in units of the local sound speed
  int pert_m;        // Seeded azimuthal mode; 0 seeds m = 1..4 together

  // Derived torus normalisation
  Real f_center;     // f at the density maximum = 0.5 - C'
  Real p_norm;       // beta / (r_center*(n+1)*f_center^n), so that p_d = p_norm*f^(n+1)

  // Physical Scaling Factors (for history output)
  Real r_g;          // Schwarzschild radius 2GM/c^2 [cm]
  Real L_0;          // Length scale [cm]
  Real V_0;          // Velocity scale (sound speed) [cm/s]
  Real T_scale;      // Time scale [s]
  Real mass_scale;   // Mass scale [M_sun]
  Real mdot_scale;   // Mass accretion rate scale [M_sun/yr]
}  // namespace

// Function declarations
void NewtonianGravity(MeshBlock *pmb, const Real time, const Real dt,
                 const AthenaArray<Real> &prim, const AthenaArray<Real> &prim_scalar,
                 const AthenaArray<Real> &bcc, AthenaArray<Real> &cons,
                 AthenaArray<Real> &cons_scalar);
void DiskViscosity(HydroDiffusion *phdif, MeshBlock *pmb,
                   const AthenaArray<Real> &prim, const AthenaArray<Real> &bcc,
                   int is, int ie, int js, int je, int ks, int ke);
void InnerX1OutflowBC(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim,
                   FaceField &b, Real time, Real dt,
                   int il, int iu, int jl, int ju, int kl, int ku, int ngh);
void OuterX1OutflowBC(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim,
                   FaceField &b, Real time, Real dt,
                   int il, int iu, int jl, int ju, int kl, int ku, int ngh);

// Diagnostics, defined at the end of the file
Real TotalDiskMass(MeshBlock *pmb, int iout);
Real InnerMassFlux(MeshBlock *pmb, int iout);
Real OuterMassFlux(MeshBlock *pmb, int iout);
Real InnerMassCrossed(MeshBlock *pmb, int iout);
Real OuterMassCrossed(MeshBlock *pmb, int iout);
Real CountDensityFloor(MeshBlock *pmb, int iout);
Real CountPressureFloor(MeshBlock *pmb, int iout);
Real MinimumDensity(MeshBlock *pmb, int iout);
Real MinimumPressure(MeshBlock *pmb, int iout);
Real TimeStepHyperbolic(MeshBlock *pmb, int iout);
Real TimeStepParabolic(MeshBlock *pmb, int iout);

// Shape function f(r) of the torus.
Real DiskFunction(Real r) {
  Real x = r_center / r;
  return x - 0.5 * x * x - C_prime;
}

// df/dr
Real DiskFunctionDeriv(Real r) {
  return -r_center / (r * r) + r_center * r_center / (r * r * r);
}

// Torus density; zero outside the surface f <= 0.
Real DiskDensity(Real r) {
  Real f = DiskFunction(r);
  if (f <= 0.0) return 0.0;
  return std::pow(f / f_center, n_poly);
}

// Torus pressure; zero outside the surface.
Real DiskPressure(Real r) {
  Real f = DiskFunction(r);
  if (f <= 0.0) return 0.0;
  return p_norm * std::pow(f, n_poly + 1.0);
}

// dp_torus/dr; zero outside the surface.
Real DiskPressureDeriv(Real r) {
  Real f = DiskFunction(r);
  if (f <= 0.0) return 0.0;
  return p_norm * (n_poly + 1.0) * std::pow(f, n_poly) * DiskFunctionDeriv(r);
}

// v_phi^2 from radial force balance: l = const inside the torus, Keplerian outside.
Real EquilibriumVphi2(Real r) {
  Real rho = DiskDensity(r) + rho_atm;
  Real v2 = beta_param / r + (r / rho) * DiskPressureDeriv(r);
  return (v2 > 0.0) ? v2 : 0.0;
}

void Mesh::InitUserMeshData(ParameterInput *pin) {
  C_prime    = pin->GetReal("problem", "C_prime");
  r_center   = pin->GetReal("problem", "r_center");
  nu_iso     = pin->GetOrAddReal("problem", "nu_iso", 0.0);
  alpha_visc = pin->GetOrAddReal("problem", "alpha", 0.0);
  gamma_gas  = pin->GetReal("hydro", "gamma");

  rho_floor   = pin->GetOrAddReal("hydro", "dfloor", 1.0e-9);
  press_floor = pin->GetOrAddReal("hydro", "pfloor", 1.0e-10);

  T_0       = pin->GetReal("problem", "T_0");
  mu_gas    = pin->GetReal("problem", "mu");
  chi_param = pin->GetReal("problem", "chi");
  M_bh      = pin->GetReal("problem", "M_bh");
  rho_0     = pin->GetReal("problem", "rho_0");

  n_poly = 1.0 / (gamma_gas - 1.0);

  // Adiabatic sound speed at the reference temperature [cm/s]
  Real cs0_sq = (gamma_gas * K_B * T_0) / (mu_gas * M_P);
  Real cs0    = std::sqrt(cs0_sq);

  // Physical scaling factors
  r_g = 2.0 * G_GRAV * M_bh * M_SUN / (C_LIGHT * C_LIGHT);
  L_0 = chi_param * r_g;
  V_0 = cs0;
  T_scale = L_0 / V_0;

  mass_scale = rho_0 * std::pow(L_0, 3.0) / M_SUN;

  mdot_scale = rho_0 * L_0 * L_0 * V_0 * YR_TO_S / M_SUN;

  // Dimensionless gravity parameter
  beta_param = (C_LIGHT * C_LIGHT) / (2.0 * chi_param * cs0_sq);

  // Disk boundaries r_inner, r_outer
  Real discriminant = 1.0 - 2.0 * C_prime;
  if (discriminant < 0.0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in acc_disk_visc.cpp" << std::endl
        << "Invalid C_prime = " << C_prime << ". Must satisfy 2*C' < 1." << std::endl;
    ATHENA_ERROR(msg);
  }
  r_inner = r_center * ( (1.0 - std::sqrt(discriminant)) / (2.0 * C_prime) );
  r_outer = r_center * ( (1.0 + std::sqrt(discriminant)) / (2.0 * C_prime) );

  // Torus normalisation:  p_d(r) = p_norm * f(r)^(n+1),  rho_d(r) = (f/f_c)^n
  f_center = 0.5 - C_prime;
  p_norm   = beta_param / (r_center * (n_poly + 1.0) * std::pow(f_center, n_poly));

  // Ambient medium: balanced background, above the floors
  rho_atm = pin->GetOrAddReal("problem", "rho_atm", 1.0e-6);
  Real t_atm_frac = pin->GetOrAddReal("problem", "t_atm_frac", 1.0);
  cs2_atm = t_atm_frac * beta_param * f_center / (r_center * (n_poly + 1.0));
  p_atm   = rho_atm * cs2_atm;

  // Viscosity tapers to zero in the ambient, so the boundaries carry no torque
  visc_rho_cut = pin->GetOrAddReal("problem", "visc_rho_cut", 10.0 * rho_atm);

  pert_amp = pin->GetOrAddReal("problem", "pert_amp", 0.0);
  pert_m   = pin->GetOrAddInteger("problem", "pert_m", 0);

  if (rho_atm <= rho_floor || p_atm <= press_floor) {
    std::stringstream msg;
    msg << "### FATAL ERROR in acc_disk_visc.cpp" << std::endl
        << "The ambient medium must sit strictly above the numerical floors." << std::endl
        << "  rho_atm = " << rho_atm << "  dfloor = " << rho_floor << std::endl
        << "  p_atm   = " << p_atm   << "  pfloor = " << press_floor << std::endl;
    ATHENA_ERROR(msg);
  }

  // Athena++ gates ViscousFluxIso on nu_iso, so alpha > 0 with nu_iso = 0 runs inviscid.
  // Conversely nu_iso > 0 with alpha = 0 applies a constant nu; not inviscid either.
  if (alpha_visc <= 0.0 && nu_iso > 0.0 && Globals::my_rank == 0) {
    std::cout << std::endl
              << "  *** WARNING: alpha = 0 but nu_iso = " << nu_iso << " > 0." << std::endl
              << "      This is NOT an inviscid run: Athena++ will apply a constant"
              << std::endl
              << "      kinematic viscosity nu = " << nu_iso << " everywhere." << std::endl
              << "      Set nu_iso = 0 for an inviscid control run." << std::endl
              << std::endl;
  }

  if (alpha_visc > 0.0 && nu_iso <= 0.0) {
    std::stringstream msg;
    msg << "### FATAL ERROR in acc_disk_visc.cpp" << std::endl
        << "alpha = " << alpha_visc << " > 0 requires <problem>/nu_iso > 0 as well."
        << std::endl
        << "Athena++ gates ViscousFluxIso() on nu_iso > 0; without it the enrolled"
        << std::endl
        << "DiskViscosity() coefficient is computed but never applied." << std::endl
        << "Set nu_iso to any positive placeholder (it is overwritten by DiskViscosity)."
        << std::endl;
    ATHENA_ERROR(msg);
  }

  // The torus surface must lie inside the domain; on a boundary outflow drains the disk
  if (Globals::my_rank == 0
      && (mesh_size.x1min >= r_inner || mesh_size.x1max <= r_outer)) {
    std::cout << std::endl
              << "  *** WARNING: the radial domain does not enclose the torus." << std::endl
              << "      x1min = " << mesh_size.x1min << " must be < r_inner = "
              << r_inner << std::endl
              << "      x1max = " << mesh_size.x1max << " must be > r_outer = "
              << r_outer << std::endl
              << "      A torus surface on the boundary drains the disk." << std::endl
              << std::endl;
  }

  // Output model parameters to console
  if (Globals::my_rank == 0) {
    std::cout << std::endl;
    std::cout << "===========================================================" << std::endl;
    std::cout << "  Papaloizou-Pringle Disk with Alpha Viscosity" << std::endl;
    std::cout << "===========================================================" << std::endl;
    std::cout << "  --- Physical Inputs ---" << std::endl;
    std::cout << "  Black Hole Mass (M_bh):         " << M_bh << " M_sun" << std::endl;
    std::cout << "  Reference Density (rho_0):      " << rho_0 << " g/cm^3" << std::endl;
    std::cout << "  Temperature (T_0):              " << T_0 << " K" << std::endl;
    std::cout << "  Mean molecular weight (mu):     " << mu_gas << std::endl;
    std::cout << "  Scaling parameter (chi):        " << chi_param << std::endl;
    std::cout << "  Calculated Sound Speed (cs_0):  " << cs0 << " cm/s" << std::endl;
    std::cout << "  --- Physical Scales ---" << std::endl;
    std::cout << "  Gravitational radius (r_g):     " << r_g << " cm" << std::endl;
    std::cout << "  Length scale (L_0):             " << L_0 << " cm" << std::endl;
    std::cout << "  Time scale (T_0):               " << T_scale << " s" << std::endl;
    std::cout << "  Mass scale:                     " << mass_scale << " M_sun" << std::endl;
    std::cout << "  Mdot scale:                     " << mdot_scale << " M_sun/yr" << std::endl;
    std::cout << "  --- Dimensionless Parameters ---" << std::endl;
    std::cout << "  Calculated Gravity (beta):      " << beta_param << std::endl;
    std::cout << "  Disk Center Shift (r_center):   " << r_center << std::endl;
    std::cout << "  Disk Width Parameter (C'):      " << C_prime << std::endl;
    std::cout << "  Adiabatic Index (gamma):        " << gamma_gas << std::endl;
    std::cout << "  Alpha Viscosity Parameter:      " << alpha_visc << std::endl;
    std::cout << "  Inner Geometric Boundary:       " << r_inner << std::endl;
    std::cout << "  Outer Geometric Boundary:       " << r_outer << std::endl;
    std::cout << "  --- Ambient Medium & Floors ---" << std::endl;
    std::cout << "  Ambient density (rho_atm):      " << rho_atm << std::endl;
    std::cout << "  Ambient pressure (p_atm):       " << p_atm << std::endl;
    std::cout << "  Ambient sound speed:            " << std::sqrt(gamma_gas*cs2_atm)
              << std::endl;
    std::cout << "  Density floor (dfloor):         " << rho_floor << std::endl;
    std::cout << "  Pressure floor (pfloor):        " << press_floor << std::endl;
    std::cout << "  Viscosity cut-off density:      " << visc_rho_cut << std::endl;
    std::cout << "===========================================================" << std::endl;
    std::cout << std::endl;
  }

  EnrollUserExplicitSourceFunction(NewtonianGravity);
  if (alpha_visc > 0.0) {
    EnrollViscosityCoefficient(DiskViscosity);
  }
  EnrollUserBoundaryFunction(BoundaryFace::inner_x1, InnerX1OutflowBC);
  EnrollUserBoundaryFunction(BoundaryFace::outer_x1, OuterX1OutflowBC);

  // Masses are per L_0 of height (x3 spans the unit length in 2D), rates per year
  AllocateUserHistoryOutput(11);
  EnrollUserHistoryOutput(0, TotalDiskMass, "disk_mass", UserHistoryOperation::sum);
  EnrollUserHistoryOutput(1, InnerMassFlux, "mdot_in", UserHistoryOperation::sum);
  EnrollUserHistoryOutput(2, OuterMassFlux, "mdot_out", UserHistoryOperation::sum);
  EnrollUserHistoryOutput(3, InnerMassCrossed, "m_in", UserHistoryOperation::sum);
  EnrollUserHistoryOutput(4, OuterMassCrossed, "m_out", UserHistoryOperation::sum);
  EnrollUserHistoryOutput(5, CountDensityFloor, "n_dfloor", UserHistoryOperation::sum);
  EnrollUserHistoryOutput(6, CountPressureFloor, "n_pfloor", UserHistoryOperation::sum);
  EnrollUserHistoryOutput(7, MinimumDensity, "rho_min", UserHistoryOperation::min);
  EnrollUserHistoryOutput(8, MinimumPressure, "p_min", UserHistoryOperation::min);
  EnrollUserHistoryOutput(9, TimeStepHyperbolic, "dt_hyd", UserHistoryOperation::min);
  EnrollUserHistoryOutput(10, TimeStepParabolic, "dt_visc", UserHistoryOperation::min);

  return;
}

void MeshBlock::ProblemGenerator(ParameterInput *pin) {
  for (int k=ks; k<=ke; ++k) {
    for (int j=js; j<=je; ++j) {
      for (int i=is; i<=ie; ++i) {
        // Volume-centroid radius, as in the geometric source term
        Real r = pcoord->x1v(i);

        Real rho   = DiskDensity(r)  + rho_atm;
        Real press = DiskPressure(r) + p_atm;
        Real v_r   = 0.0;
        if (pert_amp != 0.0 && DiskDensity(r) > 0.0) {
          Real phi = pcoord->x2v(j);
          Real shape = 0.0;
          if (pert_m > 0) {
            shape = std::cos(pert_m * phi);
          } else {
            // fixed phases: the seed is reproducible without a random generator
            for (int m = 1; m <= 4; ++m) shape += std::cos(m * phi + 0.7 * m);
          }
          v_r = pert_amp * std::sqrt(gamma_gas * press / rho) * shape;
        }
        Real v_phi = std::sqrt(EquilibriumVphi2(r));

        phydro->w(IDN,k,j,i) = rho;
        phydro->w(IVX,k,j,i) = v_r;
        phydro->w(IVY,k,j,i) = v_phi;
        phydro->w(IVZ,k,j,i) = 0.0;
        phydro->w(IPR,k,j,i) = press;

        phydro->u(IDN,k,j,i) = rho;
        phydro->u(IM1,k,j,i) = rho * v_r;
        phydro->u(IM2,k,j,i) = rho * v_phi;
        phydro->u(IM3,k,j,i) = 0.0;

        Real kinetic_energy = 0.5 * rho * (v_r*v_r + v_phi*v_phi);
        Real internal_energy = press / (gamma_gas - 1.0);
        phydro->u(IEN,k,j,i) = internal_energy + kinetic_energy;
      }
    }
  }
  return;
}

// Point-mass gravity with the geometric factor of the cylindrical source term, so a
// balanced ambient is a discrete equilibrium. Energy uses the mass flux, not rho*v_r.
void NewtonianGravity(MeshBlock *pmb, const Real time, const Real dt,
                 const AthenaArray<Real> &prim, const AthenaArray<Real> &prim_scalar,
                 const AthenaArray<Real> &bcc, AthenaArray<Real> &cons,
                 AthenaArray<Real> &cons_scalar) {
  const Real gm1 = gamma_gas - 1.0;
  AthenaArray<Real> &x1flux = pmb->phydro->flux[X1DIR];

  for (int k=pmb->ks; k<=pmb->ke; ++k) {
    for (int j=pmb->js; j<=pmb->je; ++j) {
      for (int i=pmb->is; i<=pmb->ie; ++i) {
        Real rm = pmb->pcoord->x1f(i);
        Real rp = pmb->pcoord->x1f(i+1);
        Real rv = pmb->pcoord->x1v(i);
        Real src1 = 2.0 / (rm + rp);   // == Coordinates::coord_src1_i_(i)

        // Radial momentum: -rho * beta * <1/r> / r_v
        cons(IM1,k,j,i) -= dt * prim(IDN,k,j,i) * beta_param * src1 / rv;

        // Total energy: work done by gravity on the numerical mass flux
        cons(IEN,k,j,i) -= dt * 0.5 * beta_param
                           * ( x1flux(IDN,k,j,i)   / (rv * rm)
                             + x1flux(IDN,k,j,i+1) / (rv * rp) );

        // Floor repair before SEND_HYD; a pressure violation corrects the energy only
        Real &d = cons(IDN,k,j,i);
        if (!std::isfinite(d) || d < rho_floor) {
          Real v_phi_atm = std::sqrt(beta_param / rv);
          d               = rho_floor;
          cons(IM1,k,j,i) = 0.0;
          cons(IM2,k,j,i) = rho_floor * v_phi_atm;
          cons(IM3,k,j,i) = 0.0;
          cons(IEN,k,j,i) = press_floor / gm1
                            + 0.5 * rho_floor * v_phi_atm * v_phi_atm;
        } else {
          Real e_k = 0.5 * ( SQR(cons(IM1,k,j,i)) + SQR(cons(IM2,k,j,i))
                           + SQR(cons(IM3,k,j,i)) ) / d;
          Real e_int = cons(IEN,k,j,i) - e_k;
          if (!std::isfinite(e_int) || e_int < press_floor / gm1) {
            cons(IEN,k,j,i) = press_floor / gm1 + e_k;
          }
        }
      }
    }
  }
  return;
}

// Alpha viscosity nu = alpha*(gamma/sqrt(beta))*(p/rho)*r^(3/2); zero in the ambient.
void DiskViscosity(HydroDiffusion *phdif, MeshBlock *pmb,
                   const AthenaArray<Real> &prim, const AthenaArray<Real> &bcc,
                   int is, int ie, int js, int je, int ks, int ke) {
  Real coeff = alpha_visc * gamma_gas / std::sqrt(beta_param);
  Real cut2  = visc_rho_cut * visc_rho_cut;

  for (int k=ks; k<=ke; ++k) {
    for (int j=js; j<=je; ++j) {
#pragma omp simd
      for (int i=is; i<=ie; ++i) {
        Real r = pmb->pcoord->x1v(i);
        Real rho = prim(IDN,k,j,i);
        Real press = prim(IPR,k,j,i);

        // Density weight: ~1 in the disk body, ~0 in the ambient
        Real w = (cut2 > 0.0) ? (rho*rho / (rho*rho + cut2)) : 1.0;

        // nu = alpha * (gamma/sqrt(beta)) * (p/rho) * r^(3/2)
        Real nu_func = coeff * (press / rho) * std::pow(r, 1.5) * w;

        phdif->nu(HydroDiffusion::DiffProcess::iso, k, j, i) = nu_func;
      }
    }
  }
  return;
}

// Inner radial boundary: outflow only. While the edge cell flows out, rho and p are
// copied and v_r with them. When it flows in, the ghosts mirror rho, p and v_r: the face
// states are then symmetric and the mass flux is exactly zero. A ghost with v_r = 0 and
// copied rho, p would not do: the rarefaction between it and the receding gas draws mass
// out of the ghost, an unlimited source. v_phi ~ r^(-1/2) keeps a Keplerian ambient
// balanced.
void InnerX1OutflowBC(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim,
                   FaceField &b, Real time, Real dt,
                   int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  for (int k=kl; k<=ku; ++k) {
    for (int j=jl; j<=ju; ++j) {
      const bool outflow = prim(IVX,k,j,il) < 0.0;
      for (int i=1; i<=ngh; ++i) {
        const int src = outflow ? il : il+i-1;
        Real scale = std::sqrt(pco->x1v(il) / pco->x1v(il-i));
        prim(IDN,k,j,il-i) = prim(IDN,k,j,src);
        prim(IVX,k,j,il-i) = outflow ? prim(IVX,k,j,il) : -prim(IVX,k,j,src);
        prim(IVY,k,j,il-i) = prim(IVY,k,j,il) * scale;
        prim(IVZ,k,j,il-i) = prim(IVZ,k,j,il);
        prim(IPR,k,j,il-i) = prim(IPR,k,j,src);
      }
    }
  }
  return;
}

// Outer radial boundary: as the inner, with outflow meaning v_r > 0.
void OuterX1OutflowBC(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim,
                   FaceField &b, Real time, Real dt,
                   int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  for (int k=kl; k<=ku; ++k) {
    for (int j=jl; j<=ju; ++j) {
      const bool outflow = prim(IVX,k,j,iu) > 0.0;
      for (int i=1; i<=ngh; ++i) {
        const int src = outflow ? iu : iu-i+1;
        Real scale = std::sqrt(pco->x1v(iu) / pco->x1v(iu+i));
        prim(IDN,k,j,iu+i) = prim(IDN,k,j,src);
        prim(IVX,k,j,iu+i) = outflow ? prim(IVX,k,j,iu) : -prim(IVX,k,j,src);
        prim(IVY,k,j,iu+i) = prim(IVY,k,j,iu) * scale;
        prim(IVZ,k,j,iu+i) = prim(IVZ,k,j,iu);
        prim(IPR,k,j,iu+i) = prim(IPR,k,j,src);
      }
    }
  }
  return;
}

// Diagnostics. Nothing below changes the solution.

namespace {
  // Indices into ruser_meshblock_data[0]: mass that left through each radial boundary
  // since t = 0 [code units]. User MeshBlock data is written to restart files, so the
  // totals survive a resume.
  const int IM_IN = 0;
  const int IM_OUT = 1;

  bool OnInnerX1(MeshBlock *pmb) {
    return pmb->pbval->block_bcs[BoundaryFace::inner_x1] == BoundaryFlag::user;
  }

  bool OnOuterX1(MeshBlock *pmb) {
    return pmb->pbval->block_bcs[BoundaryFace::outer_x1] == BoundaryFlag::user;
  }

  // Mass per unit time through the face x1f(i) [code units], positive towards +r. It is
  // the Riemann flux the integrator applied, not rho*v_r of the adjacent cell: the
  // latter, taken at x1v and multiplied by the face area, undercounts a steady inflow by
  // x1f/x1v (6% at x1min with nx1 = 128).
  Real FaceMassFlux(MeshBlock *pmb, int i) {
    AthenaArray<Real> &x1flux = pmb->phydro->flux[X1DIR];
    Real sum = 0.0;
    for (int k=pmb->ks; k<=pmb->ke; ++k) {
      for (int j=pmb->js; j<=pmb->je; ++j) {
        sum += x1flux(IDN,k,j,i) * pmb->pcoord->GetFace1Area(k,j,i);
      }
    }
    return sum;
  }
}  // namespace

void MeshBlock::InitUserMeshBlockData(ParameterInput *pin) {
  AllocateRealUserMeshBlockDataField(1);
  ruser_meshblock_data[0].NewAthenaArray(2);

  AllocateUserOutputVariables(4);
  SetUserOutputVariableName(0, "f_grav");
  SetUserOutputVariableName(1, "f_centr");
  SetUserOutputVariableName(2, "f_press");
  SetUserOutputVariableName(3, "f_sum");
}

// Called once per cycle after the last stage, when flux[X1DIR] holds the fluxes that
// made the update. With vl2 (and rk1) that is the whole update, so m_in and m_out close
// the mass budget exactly; with rk2/rk3 the stages mix and the last one is an estimate.
void MeshBlock::UserWorkInLoop() {
  const Real dt = pmy_mesh->dt;
  if (OnInnerX1(this)) ruser_meshblock_data[0](IM_IN) -= dt * FaceMassFlux(this, is);
  if (OnOuterX1(this)) ruser_meshblock_data[0](IM_OUT) += dt * FaceMassFlux(this, ie+1);
}

// Mass of the disk body [M_sun]: cells above 2 rho_atm, ambient subtracted.
Real TotalDiskMass(MeshBlock *pmb, int iout) {
  Real mass_sum = 0.0;
  const Real rho_cut = 2.0 * rho_atm;

  for (int k=pmb->ks; k<=pmb->ke; ++k) {
    for (int j=pmb->js; j<=pmb->je; ++j) {
      for (int i=pmb->is; i<=pmb->ie; ++i) {
        Real rho_code = pmb->phydro->w(IDN,k,j,i);
        if (rho_code <= rho_cut) continue;
        mass_sum += (rho_code - rho_atm) * pmb->pcoord->GetCellVolume(k,j,i);
      }
    }
  }
  return mass_sum * mass_scale;
}

// Accretion rate through x1min [M_sun/yr], positive into the hole.
Real InnerMassFlux(MeshBlock *pmb, int iout) {
  return OnInnerX1(pmb) ? -FaceMassFlux(pmb, pmb->is) * mdot_scale : 0.0;
}

// Outflow rate through x1max [M_sun/yr], positive outwards.
Real OuterMassFlux(MeshBlock *pmb, int iout) {
  return OnOuterX1(pmb) ? FaceMassFlux(pmb, pmb->ie+1) * mdot_scale : 0.0;
}

// Mass accreted through x1min since t = 0 [M_sun].
Real InnerMassCrossed(MeshBlock *pmb, int iout) {
  return pmb->ruser_meshblock_data[0](IM_IN) * mass_scale;
}

// Mass lost through x1max since t = 0 [M_sun].
Real OuterMassCrossed(MeshBlock *pmb, int iout) {
  return pmb->ruser_meshblock_data[0](IM_OUT) * mass_scale;
}

// Cells on a floor; zero in a healthy run. The window is 1e-6, not round-off: the floor
// is imposed on the energy and p comes back through E - e_kin, which in a cold fast
// flow loses digits, so a floored cell reads a few parts in 1e5 above pfloor.
Real CountDensityFloor(MeshBlock *pmb, int iout) {
  Real n = 0.0;
  const Real cut = rho_floor * (1.0 + 1.0e-6);
  for (int k=pmb->ks; k<=pmb->ke; ++k) {
    for (int j=pmb->js; j<=pmb->je; ++j) {
      for (int i=pmb->is; i<=pmb->ie; ++i) {
        if (pmb->phydro->w(IDN,k,j,i) <= cut) n += 1.0;
      }
    }
  }
  return n;
}

Real CountPressureFloor(MeshBlock *pmb, int iout) {
  Real n = 0.0;
  const Real cut = press_floor * (1.0 + 1.0e-6);
  for (int k=pmb->ks; k<=pmb->ke; ++k) {
    for (int j=pmb->js; j<=pmb->je; ++j) {
      for (int i=pmb->is; i<=pmb->ie; ++i) {
        if (pmb->phydro->w(IPR,k,j,i) <= cut) n += 1.0;
      }
    }
  }
  return n;
}

// The margin left above the floors [code units]: it shrinks long before a floor fires.
Real MinimumDensity(MeshBlock *pmb, int iout) {
  Real d_min = std::numeric_limits<Real>::max();
  for (int k=pmb->ks; k<=pmb->ke; ++k) {
    for (int j=pmb->js; j<=pmb->je; ++j) {
      for (int i=pmb->is; i<=pmb->ie; ++i) {
        d_min = std::min(d_min, pmb->phydro->w(IDN,k,j,i));
      }
    }
  }
  return d_min;
}

Real MinimumPressure(MeshBlock *pmb, int iout) {
  Real p_min = std::numeric_limits<Real>::max();
  for (int k=pmb->ks; k<=pmb->ke; ++k) {
    for (int j=pmb->js; j<=pmb->je; ++j) {
      for (int i=pmb->is; i<=pmb->ie; ++i) {
        p_min = std::min(p_min, pmb->phydro->w(IPR,k,j,i));
      }
    }
  }
  return p_min;
}

// The two limits on the next step [code time]; Athena++ applies the smaller one. dt_visc
// is the largest Real when viscosity is off.
Real TimeStepHyperbolic(MeshBlock *pmb, int iout) {
  return pmb->pmy_mesh->dt_hyperbolic;
}

Real TimeStepParabolic(MeshBlock *pmb, int iout) {
  return pmb->pmy_mesh->dt_parabolic;
}

// Radial force balance per unit mass, written as uov: gravity, centrifugal, pressure
// gradient and their sum.
void MeshBlock::UserWorkBeforeOutput(ParameterInput *pin) {
  for (int k=ks; k<=ke; ++k) {
    for (int j=js; j<=je; ++j) {
      for (int i=is; i<=ie; ++i) {
        Real r     = pcoord->x1v(i);
        Real rho   = phydro->w(IDN,k,j,i);
        Real press = phydro->w(IPR,k,j,i);
        Real v_phi = phydro->w(IVY,k,j,i);

        // Gravity
        Real f_grav = -beta_param / (r * r);

        // Centrifugal
        Real f_centr = v_phi * v_phi / r;

        // Pressure gradient -(1/rho) dp/dr, centred away from the block edges
        Real dPdr;
        if (i > is && i < ie) {
          Real r_p = pcoord->x1v(i+1);
          Real r_m = pcoord->x1v(i-1);
          Real P_p = phydro->w(IPR,k,j,i+1);
          Real P_m = phydro->w(IPR,k,j,i-1);
          dPdr = (P_p - P_m) / (r_p - r_m);
        } else if (i == is) {
          Real r_p = pcoord->x1v(i+1);
          Real P_p = phydro->w(IPR,k,j,i+1);
          dPdr = (P_p - press) / (r_p - r);
        } else {
          Real r_m = pcoord->x1v(i-1);
          Real P_m = phydro->w(IPR,k,j,i-1);
          dPdr = (press - P_m) / (r - r_m);
        }
        Real f_press = -(1.0 / std::max(rho, rho_floor)) * dPdr;

        // Net radial force
        Real f_sum = f_grav + f_centr + f_press;

        user_out_var(0,k,j,i) = f_grav;
        user_out_var(1,k,j,i) = f_centr;
        user_out_var(2,k,j,i) = f_press;
        user_out_var(3,k,j,i) = f_sum;
      }
    }
  }
}
