//! Numerical radial Dirac equation solver for continuum ($\beta^\pm$) and bound atomic orbitals.
//!
//! - `radial_equation`: the coupled equations for $P_\kappa$ and $Q_\kappa$ and their integration
//! - `continuum`: states with $W > 1$, matched to Dirac-Coulomb waves far from the atom
//! - `bound`: states with $W < 1$, found by integration from both sides

mod bound;
mod continuum;
mod radial_equation;

pub use bound::{orbital_l_from_kappa, solve_bound_dirac, sommerfeld_dirac_energy};
pub use continuum::{solve_continuum_dirac, solve_continuum_dirac_to_radius};

/// Abstract radial potential seen by a Dirac electron ($V_{\text{elec}}(r) < 0$ in natural units).
pub trait RadialPotential: Send + Sync {
    /// Electron potential energy $V(r) < 0$ in natural relativistic units.
    fn potential_electron(&self, r: f64) -> f64;

    /// Nuclear charge $Z$ at the origin ($r \to 0$).
    fn z_origin(&self) -> f64;

    /// Effective asymptotic charge $Z_\infty$ where $V(r) \to -Z_\infty \alpha / r$ at large $r$.
    fn z_asymptotic(&self) -> f64;

    /// Nuclear radius $R$ in natural units ($\lambdabar_C = 1$).
    fn nuclear_radius_nat(&self) -> f64;

    /// Whether the potential has a $1/r$ point-Coulomb singularity at $r = 0$.
    fn is_point_nucleus(&self) -> bool;
}

/// Energy-normalized continuum radial Dirac wavefunction at key radii.
#[derive(Debug, Clone, PartialEq)]
pub struct ContinuumWavefunction {
    /// Relativistic total energy $W > 1$.
    pub energy_w: f64,
    /// Relativistic angular momentum quantum number $\kappa = \mp(j + 1/2) \ne 0$.
    pub kappa: i32,
    /// Phase shift $\delta_\kappa$ in radians, relative to the Coulomb wave of the charge that gives
    /// the same potential at the end of the grid.
    pub inner_phase_shift: f64,
    /// Normalized upper component $P_\kappa(R)$ at the nuclear radius $R$.
    pub p_at_r_nuc: f64,
    /// Normalized lower component $Q_\kappa(R)$ at the nuclear radius $R$.
    pub q_at_r_nuc: f64,
    /// Coulomb amplitude $\alpha_\kappa$.
    ///
    /// Finite nucleus: the leading coefficient at the origin, $\lim_{r \to 0} P_\kappa / r^{|\kappa|}$
    /// for $\kappa < 0$ and $\lim_{r \to 0} Q_\kappa / r^{|\kappa|}$ for $\kappa > 0$. Point nucleus:
    /// $\pm\sqrt{P_\kappa^2 + Q_\kappa^2} / R^{|\kappa|}$ at the nuclear radius $R$, because the
    /// wavefunction is singular at the origin.
    pub amplitude: f64,
    /// Radial grid points (natural units) from origin to matching radius.
    pub r_grid: Vec<f64>,
    /// Energy-normalized upper component $P_\kappa(r)$ on `r_grid`.
    pub p_grid: Vec<f64>,
    /// Energy-normalized lower component $Q_\kappa(r)$ on `r_grid`.
    pub q_grid: Vec<f64>,
}

/// Normalized bound-state radial Dirac orbital ($\int_0^\infty (P^2 + Q^2)\,dr = 1$).
#[derive(Debug, Clone, PartialEq)]
pub struct BoundWavefunction {
    /// Principal quantum number $n \ge 1$.
    pub n: u8,
    /// Relativistic quantum number $\kappa \ne 0$.
    pub kappa: i32,
    /// Relativistic total energy eigenvalue $W \in (0, 1)$ (binding energy $B = 1 - W$).
    pub energy_w: f64,
    /// Normalized upper component $P_{n\kappa}(R)$ at the nuclear radius $R$.
    pub p_at_r_nuc: f64,
    /// Normalized lower component $Q_{n\kappa}(R)$ at the nuclear radius $R$.
    pub q_at_r_nuc: f64,
    /// Coulomb amplitude, defined as for [`ContinuumWavefunction::amplitude`].
    pub amplitude: f64,
    /// Radial grid points (natural units).
    pub r_grid: Vec<f64>,
    /// Normalized upper component $P_{n\kappa}(r)$ on `r_grid`.
    pub p_grid: Vec<f64>,
    /// Normalized lower component $Q_{n\kappa}(r)$ on `r_grid`.
    pub q_grid: Vec<f64>,
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use bspc_types::constants::{ELECTRON_MASS_KEV, FINE_STRUCTURE_ALPHA};
    use bspc_types::{AtomicNumber, DecayMode};

    use crate::atomic_potential::MoliereScreenedPotential;
    use crate::nuclear_potential::{NuclearChargeModel, PointCoulombNucleus, UniformSphereNucleus};

    use super::*;

    struct BarePot<N: NuclearChargeModel>(N);

    impl<N: NuclearChargeModel> RadialPotential for BarePot<N> {
        fn potential_electron(&self, r: f64) -> f64 {
            self.0.potential_electron(r)
        }
        fn z_origin(&self) -> f64 {
            self.0.z().as_f64()
        }
        fn z_asymptotic(&self) -> f64 {
            self.0.z().as_f64()
        }
        fn nuclear_radius_nat(&self) -> f64 {
            self.0.nuclear_radius_nat()
        }
        fn is_point_nucleus(&self) -> bool {
            self.0.is_point_nucleus()
        }
    }

    #[test]
    fn tier1_bound_dirac_matches_exact_sommerfeld_eigenvalues() {
        // Test Z=1, 26, 80 across 1s1/2 (n=1,k=-1), 2s1/2 (n=2,k=-1), 2p1/2 (n=2,k=1), 2p3/2 (n=2,k=-2)
        for &(z_val, n, kappa) in &[
            (1u8, 1u8, -1i32),
            (26, 1, -1),
            (26, 2, -1),
            (26, 3, -1),
            (26, 2, 1),
            (26, 2, -2),
            (80, 1, -1),
            (80, 2, 1),
        ] {
            let z = AtomicNumber::new(z_val).expect("valid Z");
            let pot = BarePot(PointCoulombNucleus::new(z, 4.0).expect("valid"));
            let wf = solve_bound_dirac(&pot, n, kappa).expect("converges");
            let exact_w = sommerfeld_dirac_energy(f64::from(z_val), n, kappa);
            let rel_binding_err = ((1.0 - wf.energy_w) - (1.0 - exact_w)).abs() / (1.0 - exact_w);
            assert!(
                rel_binding_err < 1.0e-6,
                "Z={z_val}, n={n}, k={kappa}: binding rel err = {rel_binding_err:.3e}"
            );
            assert!(wf.p_at_r_nuc.is_finite());
            assert!(wf.q_at_r_nuc.is_finite());
        }

        // Validation errors
        let pot =
            BarePot(PointCoulombNucleus::new(AtomicNumber::new(1).expect("H"), 1.0).expect("ok"));
        assert!(solve_bound_dirac(&pot, 0, -1).is_err());
        assert!(solve_bound_dirac(&pot, 1, 0).is_err());
        assert!(solve_bound_dirac(&pot, 1, 1).is_err());
    }

    #[test]
    fn normalization_in_an_atom_does_not_depend_on_the_end_of_the_grid() {
        const OUTSIDE_ATOM_BOHR: f64 = 15.0;
        let outside_atom = OUTSIDE_ATOM_BOHR / FINE_STRUCTURE_ALPHA;

        for (z, radius_fm) in [(29, 5.0), (83, 7.1)] {
            let z = AtomicNumber::new(z).expect("z");
            let nucleus = UniformSphereNucleus::new(z, radius_fm).expect("nucleus");
            let atom = MoliereScreenedPotential::new(nucleus);
            for kinetic_energy_kev in [10.0, 30.0, 100.0, 300.0] {
                let w = 1.0 + kinetic_energy_kev / ELECTRON_MASS_KEV;
                for (kappa, mode) in [
                    (-1, DecayMode::BetaMinus),
                    (1, DecayMode::BetaMinus),
                    (-2, DecayMode::BetaMinus),
                    (-1, DecayMode::BetaPlus),
                ] {
                    let amplitude_with_grid_to = |least_radius: f64| {
                        solve_continuum_dirac_to_radius(&atom, w, kappa, mode, least_radius)
                            .expect("wave")
                            .amplitude
                    };
                    let error =
                        amplitude_with_grid_to(0.0) / amplitude_with_grid_to(outside_atom) - 1.0;
                    assert!(
                        error.abs() < 3.0e-5,
                        "Z={z:?}, {kinetic_energy_kev} keV, kappa={kappa}: {error:.1e}"
                    );
                }
            }
        }
    }

    #[test]
    fn tier1_continuum_dirac_matches_exact_point_coulomb_phase_and_fermi() {
        let z = AtomicNumber::new(29).expect("Cu");
        let pt_pot = BarePot(PointCoulombNucleus::new(z, 4.8).expect("ok"));
        let sph_pot = BarePot(UniformSphereNucleus::new(z, 4.8).expect("ok"));

        // Point Coulomb: inner non-Coulomb phase shift must be ~0 (mod pi) for both beta- and beta+
        for &(w, kappa, mode) in &[
            (2.0, -1, DecayMode::BetaMinus),
            (2.0, 1, DecayMode::BetaMinus),
            (1.8, -1, DecayMode::BetaPlus),
        ] {
            let wf = solve_continuum_dirac(&pt_pot, w, kappa, mode).expect("ok");
            let sin_delta = wf.inner_phase_shift.sin().abs();
            assert!(
                sin_delta < 1.0e-5,
                "point Coulomb inner phase shift should be 0: sin(delta)={sin_delta:.3e}"
            );
        }

        // Finite sphere nucleus (both kappa=-1 and kappa=+1)
        let wf_m1 = solve_continuum_dirac(&sph_pot, 2.0, -1, DecayMode::BetaMinus).expect("ok");
        let wf_p1 = solve_continuum_dirac(&sph_pot, 2.0, 1, DecayMode::BetaMinus).expect("ok");
        let r = sph_pot.nuclear_radius_nat();
        let p_mom = (4.0_f64 - 1.0).sqrt();
        let f0_l0_num = (PI / (2.0 * p_mom * 2.0 * r * r))
            * (wf_m1.p_at_r_nuc.powi(2)
                + wf_m1.q_at_r_nuc.powi(2)
                + wf_p1.p_at_r_nuc.powi(2)
                + wf_p1.q_at_r_nuc.powi(2));
        // Finite nucleus: P/r is largest at the origin, so the amplitude exceeds the surface value
        assert!(wf_m1.amplitude.abs() > (wf_m1.p_at_r_nuc / r).abs());
        assert!((wf_m1.amplitude * r / wf_m1.p_at_r_nuc - 1.0).abs() < 0.05);
        // Point nucleus: the amplitude uses both components at the surface
        let wf_pt = solve_continuum_dirac(&pt_pot, 2.0, 1, DecayMode::BetaMinus).expect("pt");
        let surface = wf_pt.p_at_r_nuc.hypot(wf_pt.q_at_r_nuc) / r;
        assert!((wf_pt.amplitude.abs() / surface - 1.0).abs() < 1e-12);
        assert!(wf_pt.amplitude * wf_pt.q_at_r_nuc > 0.0);
        // For Z=29, W=2.0, F0*L0 ~ 2.42
        assert!(f0_l0_num > 2.0 && f0_l0_num < 3.0, "F0*L0={f0_l0_num}");

        // Extended grid: reaches r_extent, keeps the same point-Coulomb phase and the same
        // nuclear-surface amplitude (matching radius does not change the normalization).
        let r_ext = 4000.0;
        let wf_ext = solve_continuum_dirac_to_radius(&pt_pot, 2.0, -1, DecayMode::BetaMinus, r_ext)
            .expect("extended");
        let wf_std = solve_continuum_dirac(&pt_pot, 2.0, -1, DecayMode::BetaMinus).expect("std");
        assert!(*wf_ext.r_grid.last().expect("grid") >= r_ext * (1.0 - 1e-12));
        // ~7000 rad of RK4 at 25 steps/rad: phase drift ~1e-4 rad, amplitude drift ~5e-6
        assert!(wf_ext.inner_phase_shift.sin().abs() < 1.0e-3);
        let rel = (wf_ext.p_at_r_nuc / wf_std.p_at_r_nuc - 1.0).abs();
        assert!(rel < 2.0e-5, "extended/std amplitude mismatch {rel:.3e}");
        assert!(
            solve_continuum_dirac_to_radius(&pt_pot, 2.0, -1, DecayMode::BetaMinus, -1.0).is_err()
        );
        assert!(
            solve_continuum_dirac_to_radius(&pt_pot, 2.0, -1, DecayMode::BetaMinus, f64::NAN)
                .is_err()
        );

        // Validation errors
        assert!(solve_continuum_dirac(&pt_pot, 1.0, -1, DecayMode::BetaMinus).is_err());
        assert!(solve_continuum_dirac(&pt_pot, 2.0, 0, DecayMode::BetaMinus).is_err());
        assert!(solve_continuum_dirac(&pt_pot, 2.0, -1, DecayMode::ElectronCapture).is_err());

        let free = CustomPot {
            z_orig: 0.0,
            z_asymp: 0.0,
            v_const: 0.0,
        };
        let wf_f1 = solve_continuum_dirac(&free, 2.0, -1, DecayMode::BetaMinus).expect("free -1");
        let wf_f2 = solve_continuum_dirac(&free, 2.0, 1, DecayMode::BetaMinus).expect("free +1");
        assert!(wf_f1.inner_phase_shift.sin().abs() < 1e-4);
        assert!(wf_f2.inner_phase_shift.sin().abs() < 1e-4);

        // Supercritical charge at the end of the grid triggers MathError propagation
        let supercrit = CustomPot {
            z_orig: 1.0,
            z_asymp: 1.0,
            v_const: -1.0,
        };
        assert!(solve_continuum_dirac(&supercrit, 2.0, -1, DecayMode::BetaMinus).is_err());

        // Zero potential has no bound states -> brent_root error propagation
        let no_bound = CustomPot {
            z_orig: 1.0,
            z_asymp: 1.0,
            v_const: 0.0,
        };
        assert!(solve_bound_dirac(&no_bound, 1, -1).is_err());
        assert!(solve_bound_dirac(&no_bound, 2, -1).is_err());
    }

    struct CustomPot {
        z_orig: f64,
        z_asymp: f64,
        v_const: f64,
    }

    impl RadialPotential for CustomPot {
        fn potential_electron(&self, _r: f64) -> f64 {
            self.v_const
        }
        fn z_origin(&self) -> f64 {
            self.z_orig
        }
        fn z_asymptotic(&self) -> f64 {
            self.z_asymp
        }
        fn nuclear_radius_nat(&self) -> f64 {
            0.01
        }
        fn is_point_nucleus(&self) -> bool {
            true
        }
    }
}
