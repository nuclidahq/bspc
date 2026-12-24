//! Self-consistent relativistic Dirac-Hartree-Fock-Slater (DHFS) atom.

use std::f64::consts::PI;

use bspc_math::CubicSpline;
use bspc_types::constants::FINE_STRUCTURE_ALPHA;

use super::{
    CHARGE_OUTSIDE_ATOM, MoliereScreenedPotential, SubshellOccupation, electronic_configuration,
    with_latter_tail,
};
use crate::dirac::{BoundWavefunction, RadialPotential, solve_bound_dirac};
use crate::error::AtomicError;
use crate::nuclear_potential::NuclearChargeModel;

/// Number of radii at which the potential of the electron cloud is calculated.
const RADIAL_POINTS: usize = 200;

/// Self-consistent relativistic Dirac-Hartree-Fock-Slater (DHFS) atomic potential with Latter tail.
#[derive(Debug, Clone)]
pub struct DhfsPotential<N: NuclearChargeModel> {
    nucleus: N,
    electron_cloud: ElectronCloud,
    /// Converged bound Dirac orbitals for all occupied subshells.
    pub orbitals: Vec<(SubshellOccupation, BoundWavefunction)>,
}

/// Potential $V_{\text{Hartree}}(r) + V_{\text{Slater}}(r)$ of the atomic electrons, as a spline in
/// $\ln r$.
#[derive(Debug, Clone)]
struct ElectronCloud {
    r_min: f64,
    r_max: f64,
    potential: CubicSpline,
}

impl ElectronCloud {
    fn new(radii: &LogarithmicGrid, potential: &[f64]) -> Self {
        Self {
            r_min: radii.r_min,
            r_max: radii.r_max,
            potential: CubicSpline::new(radii.ln_r.clone(), potential.to_vec())
                .expect("increasing radii"),
        }
    }

    fn potential_at(&self, r: f64) -> f64 {
        self.potential.eval(r.clamp(self.r_min, self.r_max).ln())
    }
}

/// Radii with equal steps in $\ln r$, from inside the nucleus to 60 Bohr radii.
struct LogarithmicGrid {
    r_min: f64,
    r_max: f64,
    ln_r: Vec<f64>,
    r: Vec<f64>,
}

impl LogarithmicGrid {
    fn around(nucleus: &impl NuclearChargeModel) -> Self {
        let r_min = nucleus.nuclear_radius_nat() * 1.0e-3;
        let r_max = 60.0 / FINE_STRUCTURE_ALPHA;
        let step = (r_max.ln() - r_min.ln()) / (RADIAL_POINTS - 1) as f64;
        let ln_r: Vec<f64> = (0..RADIAL_POINTS)
            .map(|i| r_min.ln() + step * i as f64)
            .collect();
        Self {
            r_min,
            r_max,
            r: ln_r.iter().map(|t| t.exp()).collect(),
            ln_r,
        }
    }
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

/// Number of electrons for each unit of radius, $4 \pi r^2 \rho(r)$, on the grid.
fn radial_electron_density(
    orbitals: &[(SubshellOccupation, BoundWavefunction)],
    radii: &LogarithmicGrid,
) -> Vec<f64> {
    let density_at = |&r: &f64| {
        orbitals.iter().fold(0.0, |total, (subshell, orbital)| {
            total + f64::from(subshell.electrons) * eval_orbital_density(orbital, r)
        })
    };
    radii.r.iter().map(density_at).collect()
}

/// Direct electrostatic (Hartree) potential of the electrons: the charge inside $r$ acts as a
/// point charge, and each shell outside $r$ gives a constant potential.
fn hartree_potential(radial_density: &[f64], radii: &LogarithmicGrid) -> Vec<f64> {
    let r = &radii.r;
    let points = r.len();
    let mut electrons_inside = vec![0.0; points];
    for i in 1..points {
        let electrons_between = f64::midpoint(radial_density[i - 1], radial_density[i]);
        electrons_inside[i] = electrons_inside[i - 1] + electrons_between * (r[i] - r[i - 1]);
    }
    let mut potential_from_outside = vec![0.0; points];
    for i in (0..(points - 1)).rev() {
        let between = f64::midpoint(radial_density[i] / r[i], radial_density[i + 1] / r[i + 1]);
        potential_from_outside[i] = potential_from_outside[i + 1] + between * (r[i + 1] - r[i]);
    }
    (0..points)
        .map(|i| FINE_STRUCTURE_ALPHA * (electrons_inside[i] / r[i] + potential_from_outside[i]))
        .collect()
}

/// Local (Kohn-Sham/Slater) approximation of the exchange between the atomic electrons.
fn slater_potential(radial_density: &[f64], radii: &LogarithmicGrid) -> Vec<f64> {
    let potential_at = |(&density, &r): (&f64, &f64)| {
        let electrons_per_volume = density / (4.0 * PI * r * r);
        -FINE_STRUCTURE_ALPHA * ((3.0 / PI) * electrons_per_volume).cbrt()
    };
    radial_density
        .iter()
        .zip(&radii.r)
        .map(potential_at)
        .collect()
}

/// Largest (and starting) linear mixing fraction of the DHFS SCF potential update.
const SCF_MAX_MIXING: f64 = 0.35;

/// Adaptive SCF mixing: halve it when the residual grows (open 4f/5f shells oscillate under a
/// fixed mix), and relax it back toward [`SCF_MAX_MIXING`] when the residual shrinks.
fn adapt_mixing(mixing: f64, residual: f64, previous_residual: f64) -> f64 {
    if residual > previous_residual {
        (mixing * 0.5).max(0.02)
    } else {
        (mixing * 1.1).min(SCF_MAX_MIXING)
    }
}

impl<N: NuclearChargeModel + Clone> DhfsPotential<N> {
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
        let radii = LogarithmicGrid::around(&nucleus);
        let first_guess = MoliereScreenedPotential::new(nucleus.clone());
        let mut cloud_potential: Vec<f64> = radii
            .r
            .iter()
            .map(|&r| first_guess.electron_cloud_potential(r))
            .collect();
        let mut atom = Self {
            nucleus,
            electron_cloud: ElectronCloud::new(&radii, &cloud_potential),
            orbitals: Vec::new(),
        };

        let mut mixing = SCF_MAX_MIXING;
        let mut previous_residual = f64::INFINITY;
        for _ in 0..max_iter {
            atom.orbitals = atom.solve_occupied_orbitals();
            let density = radial_electron_density(&atom.orbitals, &radii);
            let hartree = hartree_potential(&density, &radii);
            let slater = slater_potential(&density, &radii);

            let mut residual = 0.0_f64;
            for (i, old) in cloud_potential.iter_mut().enumerate() {
                let new = hartree[i] + slater[i];
                residual = residual.max((radii.r[i] * (new - *old)).abs());
                *old = (1.0 - mixing) * *old + mixing * new;
            }
            atom.electron_cloud = ElectronCloud::new(&radii, &cloud_potential);

            if residual < tol {
                return Ok(atom);
            }
            mixing = adapt_mixing(mixing, residual, previous_residual);
            previous_residual = residual;
        }
        Err(AtomicError::ConvergenceFailure(format!(
            "DHFS SCF for Z={} did not converge in {max_iter} iterations",
            z.value()
        )))
    }

    /// Orbitals of all occupied subshells in the present potential.
    fn solve_occupied_orbitals(&self) -> Vec<(SubshellOccupation, BoundWavefunction)> {
        electronic_configuration(self.nucleus.z())
            .into_iter()
            .map(|subshell| {
                let orbital = solve_bound_dirac(self, subshell.n, subshell.kappa)
                    .expect("valid neutral-atom SCF orbital");
                (subshell, orbital)
            })
            .collect()
    }
}

impl<N: NuclearChargeModel> RadialPotential for DhfsPotential<N> {
    fn potential_electron(&self, r: f64) -> f64 {
        let potential = self.nucleus.potential_electron(r) + self.electron_cloud.potential_at(r);
        with_latter_tail(potential, r)
    }

    fn z_origin(&self) -> f64 {
        self.nucleus.z().as_f64()
    }

    fn z_asymptotic(&self) -> f64 {
        CHARGE_OUTSIDE_ATOM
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
    use bspc_types::AtomicNumber;
    use bspc_types::constants::ELECTRON_MASS_KEV;

    use super::*;
    use crate::nuclear_potential::UniformSphereNucleus;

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
