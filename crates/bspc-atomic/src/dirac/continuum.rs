//! Continuum states: the $\beta$ particle that leaves the atom.

use std::f64::consts::PI;

use bspc_math::dirac_coulomb_asymptotic;
use bspc_types::DecayMode;
use bspc_types::constants::FINE_STRUCTURE_ALPHA;

use super::radial_equation::{RadialEquation, RadialSolution};
use super::{ContinuumWavefunction, RadialPotential};
use crate::error::AtomicError;

/// Integration steps from the origin to the nuclear radius.
const STEPS_INSIDE_NUCLEUS: usize = 160;

/// Largest number of steps in the oscillatory region for the default range.
const MAX_OUTER_STEPS: usize = 12_000;

/// Largest number of steps in the oscillatory region when the caller sets the range.
const MAX_OUTER_STEPS_TO_RADIUS: usize = 400_000;

/// Solve the radial Dirac equation for a continuum $\beta^-$ or $\beta^+$ lepton at energy `w > 1`.
pub fn solve_continuum_dirac(
    pot: &dyn RadialPotential,
    w: f64,
    kappa: i32,
    mode: DecayMode,
) -> Result<ContinuumWavefunction, AtomicError> {
    solve_continuum(pot, w, kappa, mode, 0.0, MAX_OUTER_STEPS)
}

/// Solve the continuum radial Dirac equation and integrate at least out to radius `r_extent`.
///
/// The returned grid covers $[r_0, \max(r_{\text{match}}, r_{\text{extent}})]$, so overlap
/// integrals with bound orbitals that reach far into the atom are not truncated. Matching to the
/// asymptotic Dirac-Coulomb pair occurs at the end of the grid.
pub fn solve_continuum_dirac_to_radius(
    pot: &dyn RadialPotential,
    w: f64,
    kappa: i32,
    mode: DecayMode,
    r_extent: f64,
) -> Result<ContinuumWavefunction, AtomicError> {
    if !r_extent.is_finite() || r_extent < 0.0 {
        return Err(AtomicError::InvalidParameter(
            "solve_continuum_dirac_to_radius requires a finite r_extent >= 0".to_string(),
        ));
    }
    solve_continuum(pot, w, kappa, mode, r_extent, MAX_OUTER_STEPS_TO_RADIUS)
}

fn solve_continuum(
    potential: &dyn RadialPotential,
    energy_w: f64,
    kappa: i32,
    mode: DecayMode,
    r_extent: f64,
    max_outer_steps: usize,
) -> Result<ContinuumWavefunction, AtomicError> {
    if !energy_w.is_finite() || energy_w <= 1.0 || kappa == 0 {
        return Err(AtomicError::InvalidParameter(
            "solve_continuum_dirac requires finite W > 1 and kappa != 0".to_string(),
        ));
    }
    let equation = RadialEquation {
        energy_w,
        kappa,
        charge_sign: charge_sign(mode)?,
        potential,
    };
    let momentum = (energy_w * energy_w - 1.0).sqrt();
    let r_nucleus = potential.nuclear_radius_nat();
    let r_match = matching_radius(&equation, momentum).max(r_extent);
    // The wave oscillates beyond r ~ 1/p, where equal steps in r are better than in ln r.
    let r_oscillation = (1.0 / momentum).clamp(r_nucleus * 20.0, r_match * 0.4);

    let mut solution = RadialSolution::inside_nucleus(&equation, STEPS_INSIDE_NUCLEUS);
    let at_nuclear_radius = solution.last_index();

    // About 40 steps for each factor e in the radius
    let e_folds = r_oscillation.ln() - r_nucleus.ln();
    let atomic_steps = ((e_folds * 40.0).ceil() as usize).clamp(120, 800);
    solution.extend_logarithmic(&equation, r_nucleus, r_oscillation, atomic_steps);

    // About 25 steps for each radian of the wave
    let phase = momentum * (r_match - r_oscillation);
    let outer_steps = ((phase * 25.0).ceil() as usize).clamp(400, max_outer_steps);
    solution.extend_linear(&equation, r_oscillation, r_match, outer_steps);

    let (asymptotic_amplitude, inner_phase_shift) = match_to_coulomb_waves(&equation, &solution)?;
    solution.scale(1.0 / asymptotic_amplitude);

    Ok(ContinuumWavefunction {
        energy_w,
        kappa,
        inner_phase_shift,
        p_at_r_nuc: solution.p[at_nuclear_radius],
        q_at_r_nuc: solution.q[at_nuclear_radius],
        amplitude: solution.coulomb_amplitude(&equation, at_nuclear_radius),
        r_grid: solution.r,
        p_grid: solution.p,
        q_grid: solution.q,
    })
}

fn charge_sign(mode: DecayMode) -> Result<f64, AtomicError> {
    match mode {
        DecayMode::BetaMinus => Ok(1.0),
        DecayMode::BetaPlus => Ok(-1.0),
        DecayMode::ElectronCapture => Err(AtomicError::InvalidParameter(
            "ElectronCapture requires bound-state Dirac solver".to_string(),
        )),
    }
}

/// $\alpha Z_\infty$ that the particle sees far from the atom.
fn asymptotic_coupling(equation: &RadialEquation<'_>) -> f64 {
    equation.charge_sign * equation.potential.z_asymptotic() * FINE_STRUCTURE_ALPHA
}

/// $\alpha Z(r)$ of the point charge that has the same potential as the atom at the radius `r`.
fn local_coupling(equation: &RadialEquation<'_>, r: f64) -> f64 {
    -equation.charge_sign * equation.potential.potential_electron(r) * r
}

/// Radius at which the wave has many oscillations in a slowly changing potential:
/// $p\,r \ge 60$ and $p\,r \ge 12 |y| + 8 |\kappa|$ with the Sommerfeld parameter $y$.
fn matching_radius(equation: &RadialEquation<'_>, momentum: f64) -> f64 {
    let sommerfeld_parameter = asymptotic_coupling(equation) * equation.energy_w / momentum;
    let phase = 60.0_f64
        .max(12.0 * sommerfeld_parameter.abs() + 8.0 * f64::from(equation.kappa.abs()))
        .max(momentum * 25.0);
    (phase / momentum).max(equation.potential.nuclear_radius_nat() * 50.0)
}

/// Amplitude and phase shift of the solution relative to the energy-normalized regular and
/// irregular Dirac-Coulomb waves at the last grid point.
///
/// A fast electron is still inside the atom there. In a slowly changing potential, the amplitude of
/// a wave with unit flux depends only on the local potential (WKB approximation). Thus the Coulomb
/// waves are those of the charge that gives the potential at this radius, and not of the ion.
fn match_to_coulomb_waves(
    equation: &RadialEquation<'_>,
    solution: &RadialSolution,
) -> Result<(f64, f64), AtomicError> {
    let (p, q) = solution.last();
    let r_match = solution.r[solution.last_index()];
    let waves = dirac_coulomb_asymptotic(
        equation.energy_w,
        equation.kappa,
        local_coupling(equation, r_match),
        r_match,
    )?;
    let regular_part = PI * (p * waves.q_irreg - q * waves.p_irreg);
    let irregular_part = PI * (q * waves.p_reg - p * waves.q_reg);
    Ok((
        regular_part.hypot(irregular_part),
        irregular_part.atan2(regular_part),
    ))
}
