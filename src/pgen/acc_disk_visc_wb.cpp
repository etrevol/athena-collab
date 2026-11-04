//========================================================================================
// Papaloizou-Pringle torus with alpha-viscosity. Cylindrical (r, phi), 2.5D.
// Well-balanced variant of acc_disk_visc.cpp; bitwise identical to it with wb_mode = off.
//========================================================================================

// C++ headers
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

// Athena++ headers
#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../coordinates/coordinates.hpp"
#include "../eos/eos.hpp"
#include "../field/field.hpp"
#include "../hydro/hydro.hpp"
#include "../hydro/srcterms/hydro_srcterms.hpp"
#include "../hydro/hydro_diffusion/hydro_diffusion.hpp"
#include "../mesh/mesh.hpp"
#include "../parameter_input.hpp"
#include "../reconstruct/reconstruction.hpp"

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
  int wb_mode;       // Residual: 0 = off, 1 = measure, 2 = read from wb_file
  std::string wb_file;  // Basename of the residual file, one per MeshBlock
  int wb_recon;      // x1 face states, dw = w - w_eq: 0 = Rec(w),
                     // 1 = Rec(w_eq) + Rec(dw), 2 = w_eq(r_face) + Rec(dw)
  Real pert_vr;      // Initial v_r bump [local c_s]
  Real pert_r0;      // Bump centre
  Real pert_w;       // Bump width
  int pert_m;        // Azimuthal mode of the bump (0 = axisymmetric)

  // Which analytic equilibrium the generator builds and well-balances against
  const int EQ_TORUS = 0;      // Papaloizou-Pringle torus, l = const, with a free surface
  const int EQ_KEPLERIAN = 1;  // power-law disk, rho ~ r^dslope and p/rho ~ r^pslope
  int eq_profile;

  // Derived torus normalisation
  Real f_center;     // f at the density maximum = 0.5 - C'
  Real p_norm;       // beta / (r_center*(n+1)*f_center^n), so that p_d = p_norm*f^(n+1)

  // Keplerian disk. With kep_dslope + kep_pslope = 0 the pressure is uniform, the
  // pressure-gradient force is exactly zero and v_phi is exactly Keplerian: the
  // equilibrium is then gravity against the centrifugal term and nothing else.
  Real kep_rho0;     // disk density at kep_r0
  Real kep_r0;       // reference radius of both power laws
  Real kep_dslope;   // rho = kep_rho0 * (r/kep_r0)^kep_dslope
  Real kep_pslope;   // p/rho = kep_t0 * (r/kep_r0)^kep_pslope
  Real kep_hr;       // c_s/v_K at kep_r0, the scale height that fixes kep_t0
  Real kep_t0;       // (p/rho) at kep_r0, derived from kep_hr

  // Physical Scaling Factors (for history output)
  Real r_g;          // Schwarzschild radius 2GM/c^2 [cm]
  Real L_0;          // Length scale [cm]
  Real V_0;          // Velocity scale (sound speed) [cm/s]
  Real T_scale;      // Time scale [s]
  Real mass_scale;   // Mass scale [M_sun]
  Real mdot_scale;   // Mass accretion rate scale [M_sun/yr]
}

// Function declarations
void NewtonianGravity(MeshBlock *pmb, const Real time, const Real dt,
                 const AthenaArray<Real> &prim, const AthenaArray<Real> &prim_scalar,
                 const AthenaArray<Real> &bcc, AthenaArray<Real> &cons,
                 AthenaArray<Real> &cons_scalar);
void DiskViscosity(HydroDiffusion *phdif, MeshBlock *pmb,
                   const AthenaArray<Real> &prim, const AthenaArray<Real> &bcc,
                   int is, int ie, int js, int je, int ks, int ke);
Real TotalDiskMass(MeshBlock *pmb, int iout);
Real AccretionRate(MeshBlock *pmb, int iout);
void InnerX1OutflowBC(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim,
                   FaceField &b, Real time, Real dt,
                   int il, int iu, int jl, int ju, int kl, int ku, int ngh);
void OuterX1OutflowBC(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim,
                   FaceField &b, Real time, Real dt,
                   int il, int iu, int jl, int ju, int kl, int ku, int ngh);

// vl2 stage index: the predictor runs with half the mesh timestep.
int WbStage(MeshBlock *pmb, Real dt) {
  return (dt < 0.75 * pmb->pmy_mesh->dt) ? 0 : 1;
}

// Deviation-method x1 flux minus the core's inviscid x1 flux, for one row of cells.
// Faces carry the equilibrium plus the limited deviation, so the difference vanishes at
// the equilibrium. A face the deviation makes unphysical keeps the core's state.
void DeviationFluxDifference(MeshBlock *pmb, int k, int j, const AthenaArray<Real> &w,
                             bool donor, AthenaArray<Real> &dflx) {
  static AthenaArray<Real> dw, fd, wl, wr, wle, wre, dxw;
  AthenaArray<Real> &weq = pmb->ruser_meshblock_data[3];
  AthenaArray<Real> &wface = pmb->ruser_meshblock_data[4];
  AthenaArray<Real> &bcc = pmb->pfield->bcc;
  Reconstruction *prec = pmb->precon;
  const int is = pmb->is, ie = pmb->ie;
  if (!dw.IsAllocated()) {
    dw.NewAthenaArray(NHYDRO, pmb->ncells3, pmb->ncells2, pmb->ncells1);
    fd.NewAthenaArray(NHYDRO, pmb->ncells3, pmb->ncells2, pmb->ncells1 + 1);
    wl.NewAthenaArray(NWAVE, pmb->ncells1);
    wr.NewAthenaArray(NWAVE, pmb->ncells1);
    wle.NewAthenaArray(NWAVE, pmb->ncells1);
    wre.NewAthenaArray(NWAVE, pmb->ncells1);
    dxw.NewAthenaArray(pmb->ncells1);
  }
  for (int n=0; n<NHYDRO; ++n) {
    for (int i=is-NGHOST; i<=ie+NGHOST; ++i) {
      dw(n,k,j,i) = w(n,k,j,i) - weq(n,k,j,i);
    }
  }
  pmb->pcoord->CenterWidth1(k, j, is, ie+1, dxw);
  if (donor) {
    prec->DonorCellX1(k, j, is-1, ie+1, dw, bcc, wl, wr);
  } else {
    prec->PiecewiseLinearX1(k, j, is-1, ie+1, dw, bcc, wl, wr);
  }
  if (wb_recon == 2) {
    for (int n=0; n<NHYDRO; ++n) {
      for (int i=is; i<=ie+1; ++i) {
        wle(n,i) = wface(n,i);
        wre(n,i) = wface(n,i);
      }
    }
  } else if (donor) {
    prec->DonorCellX1(k, j, is-1, ie+1, weq, bcc, wle, wre);
  } else {
    prec->PiecewiseLinearX1(k, j, is-1, ie+1, weq, bcc, wle, wre);
  }
  bool unphysical = false;
  for (int i=is; i<=ie+1; ++i) {
    for (int n=0; n<NHYDRO; ++n) {
      wl(n,i) += wle(n,i);
      wr(n,i) += wre(n,i);
    }
    unphysical |= !(wl(IDN,i) > 0.0 && wl(IPR,i) > 0.0
                    && wr(IDN,i) > 0.0 && wr(IPR,i) > 0.0);
  }
  if (unphysical) {
    if (donor) {
      prec->DonorCellX1(k, j, is-1, ie+1, w, bcc, wle, wre);
    } else {
      prec->PiecewiseLinearX1(k, j, is-1, ie+1, w, bcc, wle, wre);
    }
    for (int i=is; i<=ie+1; ++i) {
      if (!(wl(IDN,i) > 0.0 && wl(IPR,i) > 0.0 && wr(IDN,i) > 0.0 && wr(IPR,i) > 0.0)) {
        for (int n=0; n<NHYDRO; ++n) {
          wl(n,i) = wle(n,i);
          wr(n,i) = wre(n,i);
        }
      }
    }
  }
  pmb->phydro->RiemannSolver(k, j, is, ie+1, IVX, wl, wr, fd, dxw);
  AthenaArray<Real> &fcore = pmb->phydro->flux[X1DIR];
  HydroDiffusion &hd = pmb->phydro->hdif;
  bool visc = hd.hydro_diffusion_defined && (hd.nu_iso > 0.0 || hd.nu_aniso > 0.0);
  for (int n=0; n<NHYDRO; ++n) {
    for (int i=is; i<=ie+1; ++i) {
      Real fs = fcore(n,k,j,i) - (visc ? hd.visflx[X1DIR](n,k,j,i) : 0.0);
      dflx(n,i) = fd(n,k,j,i) - fs;
    }
  }
}

// Shape function f(r) of the torus.
Real DiskFunction(Real r) {
  Real x = r_center / r;
  return x - 0.5 * x * x - C_prime;
}

// df/dr
Real DiskFunctionDeriv(Real r) {
  return -r_center / (r * r) + r_center * r_center / (r * r * r);
}

// Disk density above the ambient medium. The torus vanishes outside its surface; the
// Keplerian power law has no edge.
Real DiskDensity(Real r) {
  if (eq_profile == EQ_KEPLERIAN) return kep_rho0 * std::pow(r / kep_r0, kep_dslope);
  Real f = DiskFunction(r);
  if (f <= 0.0) return 0.0;
  return std::pow(f / f_center, n_poly);
}

// Disk pressure above the ambient medium; zero outside the torus surface.
Real DiskPressure(Real r) {
  if (eq_profile == EQ_KEPLERIAN)
    return kep_rho0 * kep_t0 * std::pow(r / kep_r0, kep_dslope + kep_pslope);
  Real f = DiskFunction(r);
  if (f <= 0.0) return 0.0;
  return p_norm * std::pow(f, n_poly + 1.0);
}

// dp_disk/dr; zero outside the torus surface, and exactly zero for a uniform pressure.
Real DiskPressureDeriv(Real r) {
  if (eq_profile == EQ_KEPLERIAN) {
    Real q = kep_dslope + kep_pslope;
    if (q == 0.0) return 0.0;      // uniform p: the force vanishes, v_phi is Keplerian
    return kep_rho0 * kep_t0 * q * std::pow(r / kep_r0, q - 1.0) / kep_r0;
  }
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
  std::string prof = pin->GetOrAddString("problem", "eq_profile", "torus");
  if (prof == "torus") {
    eq_profile = EQ_TORUS;
  } else if (prof == "keplerian") {
    eq_profile = EQ_KEPLERIAN;
  } else {
    std::stringstream msg;
    msg << "### FATAL ERROR in acc_disk_visc_wb.cpp" << std::endl
        << "Unknown <problem>/eq_profile = '" << prof << "'." << std::endl
        << "Expected one of: torus, keplerian." << std::endl;
    ATHENA_ERROR(msg);
  }

  // The torus parameters keep their defaults for a Keplerian run, which does not use
  // them; C_prime is still validated below, because f_center and p_norm are formed
  // unconditionally.
  C_prime    = pin->GetOrAddReal("problem", "C_prime", 0.2);
  r_center   = pin->GetOrAddReal("problem", "r_center", 1.0);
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

  // Keplerian disk: both power laws, and the scale height that fixes the normalisation
  // of p/rho. H/r = c_s/v_K at kep_r0, so (p/rho)_0 = (H/r)^2 * beta / (gamma * r_0).
  kep_rho0   = pin->GetOrAddReal("problem", "kep_rho0", 1.0);
  kep_r0     = pin->GetOrAddReal("problem", "kep_r0", 1.0);
  kep_dslope = pin->GetOrAddReal("problem", "kep_dslope", -2.0);
  kep_pslope = pin->GetOrAddReal("problem", "kep_pslope", 2.0);
  kep_hr     = pin->GetOrAddReal("problem", "kep_hr", 0.05);
  kep_t0     = kep_hr * kep_hr * beta_param / (gamma_gas * kep_r0);

  // Ambient medium: balanced background, above the floors. A constant added to the
  // pressure leaves a uniform-pressure disk uniform, so the Keplerian equilibrium is
  // exact with the ambient medium included.
  rho_atm = pin->GetOrAddReal("problem", "rho_atm", 1.0e-6);
  Real t_atm_frac = pin->GetOrAddReal("problem", "t_atm_frac", 1.0);
  cs2_atm = (eq_profile == EQ_KEPLERIAN)
            ? t_atm_frac * kep_t0
            : t_atm_frac * beta_param * f_center / (r_center * (n_poly + 1.0));
  p_atm   = rho_atm * cs2_atm;

  // Viscosity tapers to zero in the ambient, so the boundaries carry no torque
  visc_rho_cut = pin->GetOrAddReal("problem", "visc_rho_cut", 10.0 * rho_atm);

  // Well-balancing: the scheme's residual on the equilibrium is subtracted every stage;
  // 'measure' takes it on each stage's first visit, 'file' reads it back.
  std::string wb = pin->GetOrAddString("problem", "wb_mode", "off");
  wb_file = pin->GetOrAddString("problem", "wb_file", "wb_residual");
  if (wb == "off") {
    wb_mode = 0;
  } else if (wb == "measure") {
    wb_mode = 1;
  } else if (wb == "file") {
    wb_mode = 2;
  } else {
    std::stringstream msg;
    msg << "### FATAL ERROR in acc_disk_visc_wb.cpp" << std::endl
        << "Unknown <problem>/wb_mode = '" << wb << "'." << std::endl
        << "Expected one of: off, measure, file." << std::endl;
    ATHENA_ERROR(msg);
  }

  std::string rec = pin->GetOrAddString("problem", "wb_recon", "exact");
  if (rec == "state") {
    wb_recon = 0;
  } else if (rec == "deviation") {
    wb_recon = 1;
  } else if (rec == "exact") {
    wb_recon = 2;
  } else {
    std::stringstream msg;
    msg << "### FATAL ERROR in acc_disk_visc_wb.cpp" << std::endl
        << "Unknown <problem>/wb_recon = '" << rec << "'." << std::endl
        << "Expected one of: state, deviation, exact." << std::endl;
    ATHENA_ERROR(msg);
  }

  // Perturbation of v_r only; density and pressure stay at equilibrium
  pert_vr = pin->GetOrAddReal("problem", "pert_vr", 0.0);
  pert_r0 = pin->GetOrAddReal("problem", "pert_r0", r_center);
  pert_w  = pin->GetOrAddReal("problem", "pert_w", 0.1);
  pert_m  = pin->GetOrAddInteger("problem", "pert_m", 0);

  if (rho_atm <= rho_floor || p_atm <= press_floor) {
    std::stringstream msg;
    msg << "### FATAL ERROR in acc_disk_visc.cpp" << std::endl
        << "The ambient medium must sit strictly above the numerical floors." << std::endl
        << "  rho_atm = " << rho_atm << "  dfloor = " << rho_floor << std::endl
        << "  p_atm   = " << p_atm   << "  pfloor = " << press_floor << std::endl;
    ATHENA_ERROR(msg);
  }

  if (wb_mode > 0 && pin->GetString("time", "integrator") != "vl2") {
    std::stringstream msg;
    msg << "### FATAL ERROR in acc_disk_visc_wb.cpp" << std::endl
        << "wb_mode needs integrator = vl2: its stages are told apart"
        << std::endl << "by their share of the timestep." << std::endl;
    ATHENA_ERROR(msg);
  }

  if (wb_mode > 0 && wb_recon > 0 && pin->GetOrAddInteger("time", "xorder", 2) > 2) {
    std::stringstream msg;
    msg << "### FATAL ERROR in acc_disk_visc_wb.cpp" << std::endl
        << "wb_recon = deviation or exact rebuilds the x1 faces with donor cell or PLM;"
        << std::endl << "use xorder <= 2 or wb_recon = state." << std::endl;
    ATHENA_ERROR(msg);
  }

  // A residual measured with viscosity or a perturbation would freeze them in place
  if (wb_mode == 1 && (alpha_visc > 0.0 || pert_vr != 0.0)) {
    std::stringstream msg;
    msg << "### FATAL ERROR in acc_disk_visc_wb.cpp" << std::endl
        << "wb_mode = measure needs alpha = 0 and pert_vr = 0." << std::endl
        << "Measure on the same grid without them, then run with wb_mode = file."
        << std::endl;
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

  // The torus surface must lie inside the domain; on a boundary outflow drains the disk.
  // A power-law disk has no surface, and its boundaries are held at the equilibrium.
  if (Globals::my_rank == 0 && eq_profile == EQ_TORUS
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
    std::cout << "  Equilibrium (eq_profile):       "
              << (eq_profile == EQ_KEPLERIAN ? "Keplerian power-law disk" : "PP torus")
              << std::endl;
    std::cout << "  Adiabatic Index (gamma):        " << gamma_gas << std::endl;
    std::cout << "  Alpha Viscosity Parameter:      " << alpha_visc << std::endl;
    if (eq_profile == EQ_KEPLERIAN) {
      std::cout << "  rho slope (kep_dslope):         " << kep_dslope << std::endl;
      std::cout << "  p/rho slope (kep_pslope):       " << kep_pslope << std::endl;
      std::cout << "  p slope (sum):                  " << kep_dslope + kep_pslope;
      if (kep_dslope + kep_pslope == 0.0)
        std::cout << "  (uniform p, exactly Keplerian)";
      std::cout << std::endl;
      std::cout << "  Scale height at r_0 (kep_hr):   " << kep_hr << std::endl;
      std::cout << "  (p/rho) at r_0 (kep_t0):        " << kep_t0 << std::endl;
      std::cout << "  Density at r_0 (kep_rho0):      " << kep_rho0 << std::endl;
    } else {
      std::cout << "  Disk Center Shift (r_center):   " << r_center << std::endl;
      std::cout << "  Disk Width Parameter (C'):      " << C_prime << std::endl;
      std::cout << "  Inner Geometric Boundary:       " << r_inner << std::endl;
      std::cout << "  Outer Geometric Boundary:       " << r_outer << std::endl;
    }
    std::cout << "  --- Ambient Medium & Floors ---" << std::endl;
    std::cout << "  Ambient density (rho_atm):      " << rho_atm << std::endl;
    std::cout << "  Ambient pressure (p_atm):       " << p_atm << std::endl;
    std::cout << "  Ambient sound speed:            " << std::sqrt(gamma_gas*cs2_atm)
              << std::endl;
    std::cout << "  Density floor (dfloor):         " << rho_floor << std::endl;
    std::cout << "  Pressure floor (pfloor):        " << press_floor << std::endl;
    std::cout << "  Viscosity cut-off density:      " << visc_rho_cut << std::endl;
    if (wb_mode > 0) {
      std::cout << "  --- Well-balancing ---" << std::endl;
      std::cout << "  Residual (wb_mode):             "
                << (wb_mode == 1 ? "measured, written to " : "read from ") << wb_file
                << ".block*.bin" << std::endl;
      std::cout << "  Limiter acts on (wb_recon):     "
                << (wb_recon == 0 ? "w" : "w - w_eq") << ", equilibrium faces "
                << (wb_recon == 2 ? "exact" : "reconstructed") << std::endl;
    }
    std::cout << "===========================================================" << std::endl;
    std::cout << std::endl;
  }

  EnrollUserExplicitSourceFunction(NewtonianGravity);
  if (alpha_visc > 0.0) {
    EnrollViscosityCoefficient(DiskViscosity);
  }
  EnrollUserBoundaryFunction(BoundaryFace::inner_x1, InnerX1OutflowBC);
  EnrollUserBoundaryFunction(BoundaryFace::outer_x1, OuterX1OutflowBC);

  // Enroll user history output functions
  AllocateUserHistoryOutput(2);
  EnrollUserHistoryOutput(0, TotalDiskMass, "disk_mass", UserHistoryOperation::sum);
  EnrollUserHistoryOutput(1, AccretionRate, "mdot_in", UserHistoryOperation::sum);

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
        if (pert_vr != 0.0) {
          Real x = (r - pert_r0) / pert_w;
          v_r = pert_vr * std::sqrt(gamma_gas * press / rho) * std::exp(-x * x)
                * std::cos(pert_m * pcoord->x2v(j));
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
  static AthenaArray<Real> dflx;
  if (!dflx.IsAllocated()) dflx.NewAthenaArray(NHYDRO, pmb->ncells1 + 1);

  if (wb_mode == 1 && pmb->ruser_meshblock_data[2](2) == 0.0) {
    // Store the equilibrium from the first call, ghost zones included
    AthenaArray<Real> &weq = pmb->ruser_meshblock_data[3];
    for (int n=0; n<NHYDRO; ++n) {
      for (int k=0; k<pmb->ncells3; ++k) {
        for (int j=0; j<pmb->ncells2; ++j) {
          for (int i=0; i<pmb->ncells1; ++i) {
            weq(n,k,j,i) = prim(n,k,j,i);
          }
        }
      }
    }
    pmb->ruser_meshblock_data[2](2) = 1.0;
  }
  // Donor cell gives Rec(w_eq) + Rec(dw) = Rec(w): only exact faces change the predictor
  bool donor = (WbStage(pmb, dt) == 0 || pmb->precon->xorder == 1);
  bool deviation = (wb_mode > 0 && (wb_recon == 2 || (wb_recon == 1 && !donor)));

  for (int k=pmb->ks; k<=pmb->ke; ++k) {
    for (int j=pmb->js; j<=pmb->je; ++j) {
      if (deviation) DeviationFluxDifference(pmb, k, j, prim, donor, dflx);
      for (int i=pmb->is; i<=pmb->ie; ++i) {
        Real rm = pmb->pcoord->x1f(i);
        Real rp = pmb->pcoord->x1f(i+1);
        Real rv = pmb->pcoord->x1v(i);
        Real src1 = 2.0 / (rm + rp);   // == Coordinates::coord_src1_i_(i)

        // Radial momentum: -rho * beta * <1/r> / r_v
        cons(IM1,k,j,i) -= dt * prim(IDN,k,j,i) * beta_param * src1 / rv;

        // Total energy: work done by gravity on the numerical mass flux
        Real fm = x1flux(IDN,k,j,i), fp = x1flux(IDN,k,j,i+1);
        if (deviation) {
          // Swap the core's x1 flux for the deviation flux: divergence, phi-momentum
          // geometric term and gravity work
          Real am = pmb->pcoord->GetFace1Area(k,j,i);
          Real ap = pmb->pcoord->GetFace1Area(k,j,i+1);
          Real vol = pmb->pcoord->GetCellVolume(k,j,i);
          for (int n=0; n<NHYDRO; ++n) {
            cons(n,k,j,i) -= dt * (ap * dflx(n,i+1) - am * dflx(n,i)) / vol;
          }
          cons(IM2,k,j,i) -= dt * src1 / (rm + rp)
                             * (rm * dflx(IM2,i) + rp * dflx(IM2,i+1));
          fm += dflx(IDN,i);
          fp += dflx(IDN,i+1);
        }
        cons(IEN,k,j,i) -= dt * 0.5 * beta_param * (fm / (rv * rm) + fp / (rv * rp));

        if (wb_mode > 0) {
          AthenaArray<Real> &res = pmb->ruser_meshblock_data[WbStage(pmb, dt)];
          if (wb_mode == 1 && pmb->ruser_meshblock_data[2](WbStage(pmb, dt)) == 0.0) {
            // First visit of this stage starts from the equilibrium: the change is the
            // residual
            Real d0  = prim(IDN,k,j,i);
            Real m10 = d0 * prim(IVX,k,j,i);
            Real m20 = d0 * prim(IVY,k,j,i);
            Real m30 = d0 * prim(IVZ,k,j,i);
            Real e0  = prim(IPR,k,j,i) / gm1
                       + 0.5 * (m10*m10 + m20*m20 + m30*m30) / d0;
            res(IDN,k,j,i) = (cons(IDN,k,j,i) - d0 ) / dt;
            res(IM1,k,j,i) = (cons(IM1,k,j,i) - m10) / dt;
            res(IM2,k,j,i) = (cons(IM2,k,j,i) - m20) / dt;
            res(IM3,k,j,i) = (cons(IM3,k,j,i) - m30) / dt;
            res(IEN,k,j,i) = (cons(IEN,k,j,i) - e0 ) / dt;
          }
          for (int n=0; n<NHYDRO; ++n) {
            cons(n,k,j,i) -= dt * res(n,k,j,i);
          }
        }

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
  // Write the residual once both stages are measured
  if (wb_mode == 1 && pmb->ruser_meshblock_data[2](WbStage(pmb, dt)) == 0.0) {
    pmb->ruser_meshblock_data[2](WbStage(pmb, dt)) = 1.0;
    if (pmb->ruser_meshblock_data[2](0) > 0.0 && pmb->ruser_meshblock_data[2](1) > 0.0) {
      std::string name = wb_file + ".block" + std::to_string(pmb->gid) + ".bin";
      std::ofstream f(name.c_str(), std::ios::binary);
      for (int n : {0, 1, 3}) {
        f.write(reinterpret_cast<char*>(pmb->ruser_meshblock_data[n].data()),
                pmb->ruser_meshblock_data[n].GetSizeInBytes());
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

// Mass of the disk body [M_sun]; the ambient is excluded.
Real TotalDiskMass(MeshBlock *pmb, int iout) {
  Real mass_sum = 0.0;
  const Real rho_cut = 2.0 * rho_atm;

  for (int k=pmb->ks; k<=pmb->ke; ++k) {
    for (int j=pmb->js; j<=pmb->je; ++j) {
      for (int i=pmb->is; i<=pmb->ie; ++i) {
        Real rho_code = pmb->phydro->w(IDN,k,j,i);
        if (rho_code <= rho_cut) continue;
        Real vol = pmb->pcoord->GetCellVolume(k,j,i);

        mass_sum += (rho_code - rho_atm) * vol;
      }
    }
  }

  return mass_sum * mass_scale;
}

// Mass flux through the inner boundary [M_sun/yr], positive inward; counted by the
// MeshBlock that owns the boundary.
Real AccretionRate(MeshBlock *pmb, int iout) {
  Real mdot_sum = 0.0;

  const Real x1min_mesh = pmb->pmy_mesh->mesh_size.x1min;
  const Real tol = 1.0e-10 * std::max(1.0, std::fabs(x1min_mesh));
  if (std::fabs(pmb->block_size.x1min - x1min_mesh) > tol) return 0.0;

  int i = pmb->is;
  for (int k=pmb->ks; k<=pmb->ke; ++k) {
    for (int j=pmb->js; j<=pmb->je; ++j) {
      Real rho_code = pmb->phydro->w(IDN,k,j,i);
      Real vr_code = pmb->phydro->w(IVX,k,j,i);
      Real area = pmb->pcoord->GetFace1Area(k,j,i);

      mdot_sum += -rho_code * vr_code * area;
    }
  }
  return mdot_sum * mdot_scale;
}

void MeshBlock::InitUserMeshBlockData(ParameterInput *pin) {
  if (wb_mode > 0) {
    // [0], [1]: residual per vl2 stage; [2]: flags for [0], [1], [3]; [3]: equilibrium
    // primitives; [4]: analytic equilibrium on the x1 faces
    AllocateRealUserMeshBlockDataField(5);
    ruser_meshblock_data[0].NewAthenaArray(NHYDRO, ncells3, ncells2, ncells1);
    ruser_meshblock_data[1].NewAthenaArray(NHYDRO, ncells3, ncells2, ncells1);
    ruser_meshblock_data[2].NewAthenaArray(3);
    ruser_meshblock_data[3].NewAthenaArray(NHYDRO, ncells3, ncells2, ncells1);
    ruser_meshblock_data[4].NewAthenaArray(NHYDRO, ncells1 + 1);
    for (int i=0; i<=ncells1; ++i) {
      Real r = pcoord->x1f(i);
      ruser_meshblock_data[4](IDN,i) = DiskDensity(r) + rho_atm;
      ruser_meshblock_data[4](IVX,i) = 0.0;
      ruser_meshblock_data[4](IVY,i) = std::sqrt(EquilibriumVphi2(r));
      ruser_meshblock_data[4](IVZ,i) = 0.0;
      ruser_meshblock_data[4](IPR,i) = DiskPressure(r) + p_atm;
    }
    if (wb_mode == 2) {
      std::string name = wb_file + ".block" + std::to_string(gid) + ".bin";
      std::ifstream f(name.c_str(), std::ios::binary);
      for (int n : {0, 1, 3}) {
        f.read(reinterpret_cast<char*>(ruser_meshblock_data[n].data()),
               ruser_meshblock_data[n].GetSizeInBytes());
      }
      if (!f || f.peek() != std::ifstream::traits_type::eof()) {
        std::stringstream msg;
        msg << "### FATAL ERROR in acc_disk_visc_wb.cpp" << std::endl
            << name << " is missing or was measured on another grid or block layout."
            << std::endl;
        ATHENA_ERROR(msg);
      }
      ruser_meshblock_data[2](0) = 1.0;
      ruser_meshblock_data[2](1) = 1.0;
      ruser_meshblock_data[2](2) = 1.0;
    }
  }
  AllocateUserOutputVariables(7);
  SetUserOutputVariableName(0, "f_grav");
  SetUserOutputVariableName(1, "f_centr");
  SetUserOutputVariableName(2, "f_press");
  SetUserOutputVariableName(3, "f_sum");
  SetUserOutputVariableName(4, "wb_dn");     // Corrector-stage residual
  SetUserOutputVariableName(5, "wb_m1");
  SetUserOutputVariableName(6, "wb_en");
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

        bool known = (wb_mode > 0 && ruser_meshblock_data[2](1) > 0.0);
        user_out_var(4,k,j,i) = known ? ruser_meshblock_data[1](IDN,k,j,i) : 0.0;
        user_out_var(5,k,j,i) = known ? ruser_meshblock_data[1](IM1,k,j,i) : 0.0;
        user_out_var(6,k,j,i) = known ? ruser_meshblock_data[1](IEN,k,j,i) : 0.0;
      }
    }
  }
}

// Inner radial boundary. For the torus the domain edge lies in the uniform ambient
// medium, where a zero-gradient rho and p with v_phi ~ r^(-1/2) keeps the ghost zones
// balanced and a diode admits only inflow. A power-law disk has no such edge, so its
// ghost zones are held at the analytic equilibrium, as the stock disk.cpp does; anything
// else drives a flow at the boundary and the measured imbalance would be that, not the
// scheme's.
void InnerX1OutflowBC(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim,
                   FaceField &b, Real time, Real dt,
                   int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  for (int k=kl; k<=ku; ++k) {
    for (int j=jl; j<=ju; ++j) {
      for (int i=1; i<=ngh; ++i) {
        if (eq_profile == EQ_KEPLERIAN) {
          Real rg = pco->x1v(il-i);
          prim(IDN,k,j,il-i) = DiskDensity(rg) + rho_atm;
          prim(IVX,k,j,il-i) = 0.0;
          prim(IVY,k,j,il-i) = std::sqrt(EquilibriumVphi2(rg));
          prim(IVZ,k,j,il-i) = 0.0;
          prim(IPR,k,j,il-i) = DiskPressure(rg) + p_atm;
          continue;
        }
        Real scale = std::sqrt(pco->x1v(il) / pco->x1v(il-i));
        prim(IDN,k,j,il-i) = prim(IDN,k,j,il);
        prim(IVX,k,j,il-i) = std::min(prim(IVX,k,j,il), 0.0); // diode: only v_r <= 0
        prim(IVY,k,j,il-i) = prim(IVY,k,j,il) * scale;
        prim(IVZ,k,j,il-i) = prim(IVZ,k,j,il);
        prim(IPR,k,j,il-i) = prim(IPR,k,j,il);
      }
    }
  }
  return;
}

// Outer radial boundary: as the inner, with v_r >= 0.
void OuterX1OutflowBC(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim,
                   FaceField &b, Real time, Real dt,
                   int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  for (int k=kl; k<=ku; ++k) {
    for (int j=jl; j<=ju; ++j) {
      for (int i=1; i<=ngh; ++i) {
        if (eq_profile == EQ_KEPLERIAN) {
          Real rg = pco->x1v(iu+i);
          prim(IDN,k,j,iu+i) = DiskDensity(rg) + rho_atm;
          prim(IVX,k,j,iu+i) = 0.0;
          prim(IVY,k,j,iu+i) = std::sqrt(EquilibriumVphi2(rg));
          prim(IVZ,k,j,iu+i) = 0.0;
          prim(IPR,k,j,iu+i) = DiskPressure(rg) + p_atm;
          continue;
        }
        Real scale = std::sqrt(pco->x1v(iu) / pco->x1v(iu+i));
        prim(IDN,k,j,iu+i) = prim(IDN,k,j,iu);
        prim(IVX,k,j,iu+i) = std::max(prim(IVX,k,j,iu), 0.0); // diode: only v_r >= 0
        prim(IVY,k,j,iu+i) = prim(IVY,k,j,iu) * scale;
        prim(IVZ,k,j,iu+i) = prim(IVZ,k,j,iu);
        prim(IPR,k,j,iu+i) = prim(IPR,k,j,iu);
      }
    }
  }
  return;
}
