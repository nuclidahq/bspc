//! Radial parts of the Dirac waves of the nucleons and leptons on a common grid.

use bspc_atomic::{ContinuumWavefunction, RadialPotential, solve_continuum_dirac};
use bspc_math::{CubicSpline, SpinAngularOperator};
use bspc_types::DecayMode;

use crate::error::PhysicsError;

/// Dirac wave with the large component $g\,\Omega_\kappa$ and the small component
/// $i f\,\Omega_{-\kappa}$.
#[derive(Debug, Clone)]
pub(super) struct DiracWave {
    pub kappa: i32,
    /// $g(r)$ at each radius of the grid.
    pub large: Vec<f64>,
    /// $f(r)$ at each radius of the grid.
    pub small: Vec<f64>,
}

impl DiracWave {
    /// Radial density of $\bar\psi_f\,O\,\psi_i$ for an operator that keeps large and small
    /// components apart ($1$ and $\Sigma$).
    pub fn even_density(&self, initial: &Self, operator: SpinAngularOperator) -> Vec<f64> {
        let large = operator.reduced_element(self.kappa, initial.kappa);
        let small = operator.reduced_element(-self.kappa, -initial.kappa);
        self.combine(initial, |final_wave, initial_wave| {
            large * final_wave.0 * initial_wave.0 + small * final_wave.1 * initial_wave.1
        })
    }

    /// Radial density, divided by $i$, for an operator that exchanges large and small components
    /// ($\gamma_5$ and $\alpha = \gamma_5 \Sigma$).
    pub fn odd_density(&self, initial: &Self, operator: SpinAngularOperator) -> Vec<f64> {
        let large_small = operator.reduced_element(self.kappa, -initial.kappa);
        let small_large = operator.reduced_element(-self.kappa, initial.kappa);
        self.combine(initial, |final_wave, initial_wave| {
            large_small * final_wave.0 * initial_wave.1
                - small_large * final_wave.1 * initial_wave.0
        })
    }

    /// Radial density, multiplied by $i$, of the current along the radius, $\alpha \cdot \hat r$,
    /// times the operator.
    pub fn radial_current_density(
        &self,
        initial: &Self,
        operator: SpinAngularOperator,
    ) -> Vec<f64> {
        let large = operator.reduced_element(self.kappa, initial.kappa);
        let small = operator.reduced_element(-self.kappa, -initial.kappa);
        self.combine(initial, |final_wave, initial_wave| {
            large * final_wave.0 * initial_wave.1 - small * final_wave.1 * initial_wave.0
        })
    }

    fn combine(&self, initial: &Self, density: impl Fn((f64, f64), (f64, f64)) -> f64) -> Vec<f64> {
        let final_wave = self.large.iter().copied().zip(self.small.iter().copied());
        let initial_wave = initial
            .large
            .iter()
            .copied()
            .zip(initial.small.iter().copied());
        final_wave
            .zip(initial_wave)
            .map(|(f, i)| density(f, i))
            .collect()
    }
}

/// Electron or positron wave with the total energy `w`, and its Coulomb amplitude at the origin.
pub(super) fn electron_wave(
    potential: &dyn RadialPotential,
    mode: DecayMode,
    w: f64,
    kappa: i32,
    radii: &[f64],
) -> Result<(DiracWave, f64), PhysicsError> {
    let solution = solve_continuum_dirac(potential, w, kappa, mode)?;
    let wave = DiracWave {
        kappa,
        large: radial_function(&solution, &solution.p_grid, radii),
        small: radial_function(&solution, &solution.q_grid, radii),
    };
    Ok((wave, solution.amplitude))
}

/// $P(r)/r$ or $Q(r)/r$ of `solution` at the radii of the nuclear grid.
fn radial_function(solution: &ContinuumWavefunction, component: &[f64], radii: &[f64]) -> Vec<f64> {
    let largest = radii[radii.len() - 1];
    let beyond_nucleus = solution.r_grid.partition_point(|&r| r <= largest) + 2;
    let len = beyond_nucleus.min(solution.r_grid.len());
    let spline = CubicSpline::new(solution.r_grid[..len].to_vec(), component[..len].to_vec())
        .expect("the electron grid increases");
    radii.iter().map(|&r| spline.eval(r) / r).collect()
}

/// Free massless neutrino wave with the energy `energy`.
///
/// The decay creates an antineutrino, which is a missing neutrino with negative energy.
pub(super) fn neutrino_wave(energy: f64, kappa: i32, radii: &[f64]) -> DiracWave {
    let orbital = |kappa: i32| if kappa > 0 { kappa } else { -kappa - 1 };
    let bessel = |kappa: i32| {
        let order = orbital(kappa);
        radii
            .iter()
            .map(move |&r| spherical_bessel(order, energy * r))
    };
    DiracWave {
        kappa,
        large: bessel(kappa).collect(),
        small: bessel(-kappa)
            .map(|j| -f64::from(kappa.signum()) * j)
            .collect(),
    }
}

/// Spherical Bessel function $j_\ell(x)$ from its power series, for the small $x$ inside a nucleus.
fn spherical_bessel(order: i32, x: f64) -> f64 {
    let leading: f64 = (1..=order).map(|k| x / f64::from(2 * k + 1)).product();
    let mut term = 1.0;
    let mut sum = 1.0;
    for n in 1..=8 {
        term *= -0.5 * x * x / f64::from(n * (2 * order + 2 * n + 1));
        sum += term;
    }
    leading * sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bessel_series_matches_the_closed_formulas() {
        let x = 0.8_f64;
        assert!((spherical_bessel(0, x) - x.sin() / x).abs() < 1e-14);
        let j1 = x.sin() / (x * x) - x.cos() / x;
        assert!((spherical_bessel(1, x) - j1).abs() < 1e-14);
        let j2 = (3.0 / x.powi(3) - 1.0 / x) * x.sin() - 3.0 * x.cos() / (x * x);
        assert!((spherical_bessel(2, x) - j2).abs() < 1e-13);
    }
}
