//! Atomic electrostatic screening potentials:
//! - `BareNuclearPotential` (unscreened bare nucleus, $Z_\infty = Z$)
//! - `MoliereScreenedPotential` (Thomas-Fermi-Molière 3-Yukawa screening with Latter tail)
//! - `DhfsPotential` (self-consistent relativistic Dirac-Hartree-Fock-Slater SCF with Latter tail)

use std::f64::consts::PI;

use bspc_math::CubicSpline;
use bspc_types::AtomicNumber;
use bspc_types::constants::FINE_STRUCTURE_ALPHA;

use crate::dirac::{BoundWavefunction, RadialPotential, solve_bound_dirac};
use crate::error::AtomicError;
use crate::nuclear_potential::NuclearChargeModel;

/// Relativistic electronic subshell occupation $(n, \kappa, \text{electrons})$.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubshellOccupation {
    /// Principal quantum number $n \ge 1$.
    pub n: u8,
    /// Relativistic quantum number $\kappa \ne 0$.
    pub kappa: i32,
    /// Number of electrons occupying this subshell ($1 \le q \le 2|\kappa|$).
    pub electrons: u8,
}

/// Standard relativistic Aufbau filling sequence `(n, kappa)` covering $Z = 1..=118$.
const AUFBAU_SUBSHELLS: [(u8, i32); 32] = [
    (1, -1), // 1s1/2 (2)
    (2, -1), // 2s1/2 (2)
    (2, 1),  // 2p1/2 (2)
    (2, -2), // 2p3/2 (4)
    (3, -1), // 3s1/2 (2)
    (3, 1),  // 3p1/2 (2)
    (3, -2), // 3p3/2 (4)
    (4, -1), // 4s1/2 (2)
    (3, 2),  // 3d3/2 (4)
    (3, -3), // 3d5/2 (6)
    (4, 1),  // 4p1/2 (2)
    (4, -2), // 4p3/2 (4)
    (5, -1), // 5s1/2 (2)
    (4, 2),  // 4d3/2 (4)
    (4, -3), // 4d5/2 (6)
    (5, 1),  // 5p1/2 (2)
    (5, -2), // 5p3/2 (4)
    (6, -1), // 6s1/2 (2)
    (4, 3),  // 4f5/2 (6)
    (4, -4), // 4f7/2 (8)
    (5, 2),  // 5d3/2 (4)
    (5, -3), // 5d5/2 (6)
    (6, 1),  // 6p1/2 (2)
    (6, -2), // 6p3/2 (4)
    (7, -1), // 7s1/2 (2)
    (5, 3),  // 5f5/2 (6)
    (5, -4), // 5f7/2 (8)
    (6, 2),  // 6d3/2 (4)
    (6, -3), // 6d5/2 (6)
    (7, 1),  // 7p1/2 (2)
    (7, -2), // 7p3/2 (4)
    (8, -1), // 8s1/2 (2)
];

/// Generate the ground-state relativistic electronic configuration for a neutral atom of charge `z`.
pub fn electronic_configuration(z: AtomicNumber) -> Vec<SubshellOccupation> {
    let mut remaining = z.value();
    let mut out = Vec::new();
    for &(n, kappa) in &AUFBAU_SUBSHELLS {
        if remaining == 0 {
            break;
        }
        let capacity = (2 * kappa.abs()) as u8;
        let fill = remaining.min(capacity);
        out.push(SubshellOccupation {
            n,
            kappa,
            electrons: fill,
        });
        remaining -= fill;
    }
    out
}

/// Unscreened bare nuclear potential wrapper implementing `RadialPotential`.
#[derive(Debug, Clone)]
pub struct BareNuclearPotential<N: NuclearChargeModel> {
    nucleus: N,
}

impl<N: NuclearChargeModel> BareNuclearPotential<N> {
    /// Wrap a `NuclearChargeModel` as an unscreened `RadialPotential`.
    pub const fn new(nucleus: N) -> Self {
        Self { nucleus }
    }
}

impl<N: NuclearChargeModel> RadialPotential for BareNuclearPotential<N> {
    #[inline]
    fn potential_electron(&self, r: f64) -> f64 {
        self.nucleus.potential_electron(r)
    }

    #[inline]
    fn z_origin(&self) -> f64 {
        self.nucleus.z().as_f64()
    }

    #[inline]
    fn z_asymptotic(&self) -> f64 {
        self.nucleus.z().as_f64()
    }

    #[inline]
    fn nuclear_radius_nat(&self) -> f64 {
        self.nucleus.nuclear_radius_nat()
    }

    #[inline]
    fn is_point_nucleus(&self) -> bool {
        self.nucleus.is_point_nucleus()
    }
}

/// Thomas-Fermi-Molière 3-Yukawa analytical atomic screening potential with Latter tail.
///
/// Outside the nucleus, $V_{\text{scr}}(r) = \min\!\bigl(V_{\text{nuc}}(r)\,\phi_{\text{Molière}}(r),\; -\alpha/r\bigr)$
/// where $\phi(r) = \sum_{i=1}^3 A_i e^{-b_i r / a_{\text{TF}}}$ with Thomas-Fermi radius
/// $a_{\text{TF}} = 0.88534\, a_0 Z^{-1/3}$.
#[derive(Debug, Clone)]
pub struct MoliereScreenedPotential<N: NuclearChargeModel> {
    nucleus: N,
    a_tf_nat: f64,
    z_asymp: f64,
}

impl<N: NuclearChargeModel> MoliereScreenedPotential<N> {
    /// Construct a Molière-screened neutral atomic potential ($Z_\infty = 1$).
    pub fn new(nucleus: N) -> Self {
        let z_f = nucleus.z().as_f64();
        let a0_nat = 1.0 / FINE_STRUCTURE_ALPHA;
        let a_tf_nat = 0.885_34 * a0_nat / z_f.cbrt();
        Self {
            nucleus,
            a_tf_nat,
            z_asymp: 1.0,
        }
    }

    /// Evaluate the Molière 3-Yukawa screening function $\phi(r) \in (0, 1]$.
    #[inline]
    pub fn screening_function(&self, r: f64) -> f64 {
        let x = r / self.a_tf_nat;
        0.35 * (-0.3 * x).exp() + 0.55 * (-1.2 * x).exp() + 0.10 * (-6.0 * x).exp()
    }
}

impl<N: NuclearChargeModel> RadialPotential for MoliereScreenedPotential<N> {
    #[inline]
    fn potential_electron(&self, r: f64) -> f64 {
        let v_nuc = self.nucleus.potential_electron(r);
        let z_f = self.nucleus.z().as_f64();
        // Screening reduces only the electron-cloud part: V(r) = V_nuc(r) + (Z - 1)*alpha/r * (1 - phi(r))
        let v_screened = v_nuc
            + ((z_f - self.z_asymp) * FINE_STRUCTURE_ALPHA / r)
                * (1.0 - self.screening_function(r));
        let v_latter = -self.z_asymp * FINE_STRUCTURE_ALPHA / r;
        v_screened.min(v_latter)
    }

    #[inline]
    fn z_origin(&self) -> f64 {
        self.nucleus.z().as_f64()
    }

    #[inline]
    fn z_asymptotic(&self) -> f64 {
        self.z_asymp
    }

    #[inline]
    fn nuclear_radius_nat(&self) -> f64 {
        self.nucleus.nuclear_radius_nat()
    }

    #[inline]
    fn is_point_nucleus(&self) -> bool {
        self.nucleus.is_point_nucleus()
    }
}

/// Self-consistent relativistic Dirac-Hartree-Fock-Slater (DHFS) atomic potential with Latter tail.
///
/// Stores the converged effective screening potential $r \cdot V_{\text{eff}}(r)$ on a logarithmic
/// radial spline grid along with all converged bound atomic orbitals.
#[derive(Debug, Clone)]
pub struct DhfsPotential<N: NuclearChargeModel> {
    nucleus: N,
    z_asymp: f64,
    r_min: f64,
    r_max: f64,
    /// Spline of the screening contribution $V_{\text{el}}(r) = V_{\text{Hartree}}(r) + V_{\text{Slater}}(r)$
    /// as a function of $t = \ln r$.
    v_el_spline: CubicSpline,
    /// Converged bound Dirac orbitals for all occupied subshells.
    pub orbitals: Vec<(SubshellOccupation, BoundWavefunction)>,
}

/// Evaluate a converged `BoundWavefunction`'s radial density $P^2 + Q^2$ at radius `r` by linear interpolation.
fn eval_orbital_density(wf: &BoundWavefunction, r: f64) -> f64 {
    let n = wf.r_grid.len();
    if r <= wf.r_grid[0] || r >= wf.r_grid[n - 1] {
        return 0.0;
    }
    let idx = match wf.r_grid.binary_search_by(|v| v.total_cmp(&r)) {
        Ok(i) => return wf.p_grid[i].powi(2) + wf.q_grid[i].powi(2),
        Err(i) => i - 1,
    };
    let t = (r - wf.r_grid[idx]) / (wf.r_grid[idx + 1] - wf.r_grid[idx]);
    let d0 = wf.p_grid[idx].powi(2) + wf.q_grid[idx].powi(2);
    let d1 = wf.p_grid[idx + 1].powi(2) + wf.q_grid[idx + 1].powi(2);
    d0 + t * (d1 - d0)
}

/// Temporary spline-backed potential used inside the DHFS SCF loop.
struct ScfTrialPotential<'a, N: NuclearChargeModel> {
    nucleus: &'a N,
    z_asymp: f64,
    t_min: f64,
    t_max: f64,
    v_el_spline: &'a CubicSpline,
}

impl<N: NuclearChargeModel> RadialPotential for ScfTrialPotential<'_, N> {
    fn potential_electron(&self, r: f64) -> f64 {
        let v_nuc = self.nucleus.potential_electron(r);
        let t = r.ln().clamp(self.t_min, self.t_max);
        let v_tot = v_nuc + self.v_el_spline.eval(t);
        let v_latter = -self.z_asymp * FINE_STRUCTURE_ALPHA / r;
        v_tot.min(v_latter)
    }

    fn z_origin(&self) -> f64 {
        self.nucleus.z().as_f64()
    }

    fn z_asymptotic(&self) -> f64 {
        self.z_asymp
    }

    fn nuclear_radius_nat(&self) -> f64 {
        self.nucleus.nuclear_radius_nat()
    }

    fn is_point_nucleus(&self) -> bool {
        self.nucleus.is_point_nucleus()
    }
}

/// Largest (and starting) linear mixing fraction of the DHFS SCF potential update.
const SCF_MAX_MIXING: f64 = 0.35;

/// Adaptive SCF mixing: halve it when the residual grows (open 4f/5f shells oscillate under a
/// fixed mix), and relax it back toward [`SCF_MAX_MIXING`] when the residual shrinks.
fn adapt_mixing(mixing: f64, max_diff: f64, prev_max_diff: f64) -> f64 {
    if max_diff > prev_max_diff {
        (mixing * 0.5).max(0.02)
    } else {
        (mixing * 1.1).min(SCF_MAX_MIXING)
    }
}

impl<N: NuclearChargeModel> DhfsPotential<N> {
    /// Solve the self-consistent relativistic DHFS equations for a neutral atom with `nucleus`.
    ///
    /// Uses Kohn-Sham/Slater exchange ($\alpha_{\text{ex}} = 2/3$) and Latter tail correction,
    /// converging until $\max_i |r_i \Delta V_i| < \text{tol}$.
    pub fn solve_scf(nucleus: N, max_iter: usize, tol: f64) -> Result<Self, AtomicError> {
        if max_iter == 0 || !tol.is_finite() || tol <= 0.0 {
            return Err(AtomicError::InvalidParameter(
                "solve_scf requires max_iter >= 1 and finite tol > 0".to_string(),
            ));
        }

        let z = nucleus.z();
        let config = electronic_configuration(z);
        let z_asymp = 1.0;

        // Logarithmic radial grid from r_min = 1e-3 * R_nuc to r_max = 60 Bohr radii
        let r_min = nucleus.nuclear_radius_nat() * 1.0e-3;
        let r_max = 60.0 / FINE_STRUCTURE_ALPHA;
        let t_min = r_min.ln();
        let t_max = r_max.ln();
        let n_pts = 200usize;
        let dt = (t_max - t_min) / (n_pts - 1) as f64;
        let t_grid: Vec<f64> = (0..n_pts).map(|i| t_min + dt * i as f64).collect();
        let r_grid: Vec<f64> = t_grid.iter().map(|&t| t.exp()).collect();

        // Initialize v_el(r) from Molière analytical screening
        let z_f = z.as_f64();
        let a_tf_nat = 0.885_34 / (FINE_STRUCTURE_ALPHA * z_f.cbrt());
        let mut v_el: Vec<f64> = r_grid
            .iter()
            .map(|&r| {
                let x = r / a_tf_nat;
                let phi =
                    0.35 * (-0.3 * x).exp() + 0.55 * (-1.2 * x).exp() + 0.10 * (-6.0 * x).exp();
                ((z_f - z_asymp) * FINE_STRUCTURE_ALPHA / r) * (1.0 - phi)
            })
            .collect();

        let mut mixing = SCF_MAX_MIXING;
        let mut prev_max_diff = f64::INFINITY;
        let mut orbitals: Vec<(SubshellOccupation, BoundWavefunction)> = Vec::new();
        let mut converged = false;

        for _ in 0..max_iter {
            let spline =
                CubicSpline::new(t_grid.clone(), v_el.clone()).expect("strictly increasing t_grid");
            let trial = ScfTrialPotential {
                nucleus: &nucleus,
                z_asymp,
                t_min,
                t_max,
                v_el_spline: &spline,
            };

            orbitals.clear();
            let mut four_pi_r2_rho = vec![0.0; n_pts];
            for &occ in &config {
                let wf = solve_bound_dirac(&trial, occ.n, occ.kappa)
                    .expect("valid neutral-atom SCF orbital");
                let q_occ = f64::from(occ.electrons);
                for (i, &r) in r_grid.iter().enumerate() {
                    four_pi_r2_rho[i] += q_occ * eval_orbital_density(&wf, r);
                }
                orbitals.push((occ, wf));
            }

            // Compute direct Hartree potential V_H(r) by inward/outward cumulative trapezoid integration
            let mut q_in = vec![0.0; n_pts];
            for i in 1..n_pts {
                let dr = r_grid[i] - r_grid[i - 1];
                q_in[i] =
                    q_in[i - 1] + f64::midpoint(four_pi_r2_rho[i - 1], four_pi_r2_rho[i]) * dr;
            }
            let mut u_out = vec![0.0; n_pts];
            for i in (0..(n_pts - 1)).rev() {
                let dr = r_grid[i + 1] - r_grid[i];
                let y0 = four_pi_r2_rho[i] / r_grid[i];
                let y1 = four_pi_r2_rho[i + 1] / r_grid[i + 1];
                u_out[i] = u_out[i + 1] + f64::midpoint(y0, y1) * dr;
            }

            let mut max_diff = 0.0_f64;
            for i in 0..n_pts {
                let r = r_grid[i];
                let v_hartree = FINE_STRUCTURE_ALPHA * (q_in[i] / r + u_out[i]);
                let rho_i = four_pi_r2_rho[i] / (4.0 * PI * r * r);
                let v_slater = -FINE_STRUCTURE_ALPHA * ((3.0 / PI) * rho_i).cbrt();
                let v_new = v_hartree + v_slater;
                let diff = (r * (v_new - v_el[i])).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
                v_el[i] = (1.0 - mixing) * v_el[i] + mixing * v_new;
            }

            if max_diff < tol {
                converged = true;
                break;
            }
            mixing = adapt_mixing(mixing, max_diff, prev_max_diff);
            prev_max_diff = max_diff;
        }

        if !converged {
            return Err(AtomicError::ConvergenceFailure(format!(
                "DHFS SCF for Z={} did not converge in {max_iter} iterations",
                z.value()
            )));
        }

        let v_el_spline = CubicSpline::new(t_grid, v_el).expect("strictly increasing t_grid");
        Ok(Self {
            nucleus,
            z_asymp,
            r_min,
            r_max,
            v_el_spline,
            orbitals,
        })
    }
}

impl<N: NuclearChargeModel> RadialPotential for DhfsPotential<N> {
    fn potential_electron(&self, r: f64) -> f64 {
        let v_nuc = self.nucleus.potential_electron(r);
        let t = r.clamp(self.r_min, self.r_max).ln();
        let v_tot = v_nuc + self.v_el_spline.eval(t);
        let v_latter = -self.z_asymp * FINE_STRUCTURE_ALPHA / r;
        v_tot.min(v_latter)
    }

    fn z_origin(&self) -> f64 {
        self.nucleus.z().as_f64()
    }

    fn z_asymptotic(&self) -> f64 {
        self.z_asymp
    }

    fn nuclear_radius_nat(&self) -> f64 {
        self.nucleus.nuclear_radius_nat()
    }

    fn is_point_nucleus(&self) -> bool {
        self.nucleus.is_point_nucleus()
    }
}

#[cfg(test)]
mod tests {
    use bspc_types::constants::ELECTRON_MASS_KEV;

    use crate::nuclear_potential::UniformSphereNucleus;

    use super::*;

    #[test]
    fn electronic_configuration_sums_to_z_for_all_elements() {
        for z_val in 1..=118u8 {
            let z = AtomicNumber::new(z_val).expect("valid");
            let cfg = electronic_configuration(z);
            let total: u16 = cfg.iter().map(|s| u16::from(s.electrons)).sum();
            assert_eq!(total, u16::from(z_val));
        }
    }

    #[test]
    fn bare_and_moliere_potentials_have_correct_asymptotics() {
        let z = AtomicNumber::new(26).expect("Fe");
        let nuc = UniformSphereNucleus::new(z, 4.7).expect("ok");
        let bare = BareNuclearPotential::new(nuc);
        let mol = MoliereScreenedPotential::new(nuc);

        assert_eq!(bare.z_origin(), 26.0);
        assert_eq!(bare.z_asymptotic(), 26.0);
        assert!(!bare.is_point_nucleus());
        assert!((bare.nuclear_radius_nat() - nuc.nuclear_radius_nat()).abs() < 1e-15);

        assert_eq!(mol.z_origin(), 26.0);
        assert_eq!(mol.z_asymptotic(), 1.0);
        assert!(!mol.is_point_nucleus());
        assert!((mol.nuclear_radius_nat() - nuc.nuclear_radius_nat()).abs() < 1e-15);

        // Near nucleus: Molière potential is close to bare nuclear potential
        let r_near = nuc.nuclear_radius_nat();
        assert!(
            (mol.potential_electron(r_near) / bare.potential_electron(r_near) - 1.0).abs() < 0.05
        );

        // Far from atom: Latter tail enforces -1*alpha/r
        let r_far = 50.0 / FINE_STRUCTURE_ALPHA;
        let expected_far = -FINE_STRUCTURE_ALPHA / r_far;
        assert!((mol.potential_electron(r_far) - expected_far).abs() / expected_far.abs() < 1e-12);
    }

    #[test]
    fn dhfs_scf_converges_for_helium_and_carbon_and_handles_errors() {
        let he = UniformSphereNucleus::new(AtomicNumber::new(2).expect("He"), 2.0).expect("ok");
        assert!(DhfsPotential::solve_scf(he, 0, 1e-4).is_err());
        assert!(DhfsPotential::solve_scf(he, 10, 0.0).is_err());
        assert!(DhfsPotential::solve_scf(he, 1, 1e-12).is_err());

        let dhfs_he = DhfsPotential::solve_scf(he, 40, 1.0e-5).expect("He SCF converges");
        assert_eq!(dhfs_he.orbitals.len(), 1);
        assert_eq!(dhfs_he.z_origin(), 2.0);
        assert_eq!(dhfs_he.z_asymptotic(), 1.0);
        assert!(!dhfs_he.is_point_nucleus());
        assert!(dhfs_he.nuclear_radius_nat() > 0.0);
        assert!(dhfs_he.potential_electron(1.0) < 0.0);

        // Carbon (Z=6): 1s1/2 binding energy ~ 284 eV (0.284 keV)
        let c = UniformSphereNucleus::new(AtomicNumber::new(6).expect("C"), 3.0).expect("ok");
        let dhfs_c = DhfsPotential::solve_scf(c, 50, 1.0e-4).expect("C SCF converges");
        assert_eq!(dhfs_c.orbitals.len(), 3); // 1s1/2, 2s1/2, 2p1/2
        let b_1s_kev = (1.0 - dhfs_c.orbitals[0].1.energy_w) * ELECTRON_MASS_KEV;
        assert!(
            b_1s_kev > 0.25 && b_1s_kev < 0.35,
            "Carbon 1s binding energy = {b_1s_kev:.4} keV"
        );
    }

    #[test]
    fn dhfs_scf_converges_for_open_f_shell_lanthanides() {
        // Ce (4f1 5d1 6s2) oscillated under fixed mixing; adaptive damping must converge it.
        let ce = UniformSphereNucleus::new(AtomicNumber::new(58).expect("Z"), 6.4).expect("R");
        assert!(DhfsPotential::solve_scf(ce, 60, 1.0e-4).is_ok());
    }
}
