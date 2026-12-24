//! Bound atomic orbitals: energy eigenvalues found by integration from both sides.

use std::cmp::Ordering;

use bspc_math::{brent_root, integrate_trapezoid};
use bspc_types::constants::FINE_STRUCTURE_ALPHA;

use super::radial_equation::{RadialEquation, RadialSolution};
use super::{BoundWavefunction, RadialPotential};
use crate::error::AtomicError;

/// Integration steps from the origin to the nuclear radius.
const STEPS_INSIDE_NUCLEUS: usize = 80;

/// Integration steps from the nuclear radius to the classical turning point.
const STEPS_TO_TURNING_POINT: usize = 240;

/// Integration steps through the decaying tail, inward to the classical turning point.
const STEPS_IN_TAIL: usize = 240;

/// Exact Sommerfeld-Dirac bound-state total energy $W_{n\kappa}$ for a point-Coulomb nucleus.
pub fn sommerfeld_dirac_energy(z: f64, n: u8, kappa: i32) -> f64 {
    let k_abs = f64::from(kappa.abs());
    let za = z * FINE_STRUCTURE_ALPHA;
    let gamma = (k_abs * k_abs - za * za).sqrt();
    let nr = f64::from(n) - k_abs;
    let ratio = za / (nr + gamma);
    1.0 / (1.0 + ratio * ratio).sqrt()
}

/// Orbital angular momentum quantum number $l$ from relativistic $\kappa$.
#[inline]
pub const fn orbital_l_from_kappa(kappa: i32) -> u8 {
    if kappa < 0 {
        (-kappa - 1) as u8
    } else {
        kappa as u8
    }
}

/// Solution for a trial energy: integrated outward from the origin and inward from the tail, and
/// joined at the classical turning point.
struct TrialOrbital {
    solution: RadialSolution,
    /// Grid point at the nuclear radius.
    at_nuclear_radius: usize,
    /// Radial nodes of the outward part.
    nodes: usize,
    /// Normalized Wronskian of the two parts at the turning point. It is zero for an eigenvalue.
    mismatch: f64,
}

impl TrialOrbital {
    fn solve(equation: &RadialEquation<'_>) -> Self {
        let w = equation.energy_w;
        let decay_constant = (1.0 - w * w).max(1.0e-14).sqrt();
        let r_nucleus = equation.potential.nuclear_radius_nat();
        let r_turn = classical_turning_radius(equation, decay_constant);
        let r_max = (r_turn + 28.0 / decay_constant).max(r_turn * 4.0);

        let mut outward = RadialSolution::inside_nucleus(equation, STEPS_INSIDE_NUCLEUS);
        let at_nuclear_radius = outward.last_index();
        outward.extend_logarithmic(equation, r_nucleus, r_turn, STEPS_TO_TURNING_POINT);
        let nodes = outward.count_nodes();

        let tail_p = 1.0e-150;
        let tail_q = -tail_p * ((1.0 - w) / (1.0 + w)).sqrt();
        let mut inward = RadialSolution::starting_at(r_max, (tail_p, tail_q));
        inward.extend_logarithmic(equation, r_max, r_turn, STEPS_IN_TAIL);

        let (p_out, q_out) = outward.last();
        let (p_in, q_in) = inward.last();
        let mismatch =
            (p_out * q_in - q_out * p_in) / (p_out.hypot(q_out) * p_in.hypot(q_in)).max(1.0e-300);

        // Join: scale the inward part to the same P. The outward part has the turning point.
        inward.scale(p_out / p_in);
        for i in (0..inward.last_index()).rev() {
            outward.push(inward.r[i], (inward.p[i], inward.q[i]));
        }
        Self {
            solution: outward,
            at_nuclear_radius,
            nodes,
            mismatch,
        }
    }
}

/// Radius at which the kinetic energy is zero, $V(r) = -(1 - W)$, by bisection in $\ln r$.
fn classical_turning_radius(equation: &RadialEquation<'_>, decay_constant: f64) -> f64 {
    let potential = equation.potential;
    let binding = (1.0 - equation.energy_w).max(1.0e-12);
    let r_nucleus = potential.nuclear_radius_nat();
    let charge = potential.z_origin().max(potential.z_asymptotic()).max(1.0);
    let r_upper = (charge * FINE_STRUCTURE_ALPHA / binding * 2.0)
        .max(r_nucleus * 20.0)
        .min(25.0 / decay_constant);

    let mut ln_inside = (r_nucleus * 2.0).ln();
    let mut ln_outside = r_upper.max(r_nucleus * 4.0).ln();
    for _ in 0..24 {
        let ln_middle = f64::midpoint(ln_inside, ln_outside);
        if potential.potential_electron(ln_middle.exp()) < -binding {
            ln_inside = ln_middle;
        } else {
            ln_outside = ln_middle;
        }
    }
    f64::midpoint(ln_inside, ln_outside).exp()
}

/// Radial equation of an atomic electron with the trial energy `energy_w`.
fn electron_equation(
    potential: &dyn RadialPotential,
    kappa: i32,
    energy_w: f64,
) -> RadialEquation<'_> {
    RadialEquation {
        energy_w,
        kappa,
        charge_sign: 1.0,
        potential,
    }
}

/// Narrow energy interval that contains the eigenvalue of the orbital $(n, \kappa)$, from the
/// number of nodes and then from the sign of the mismatch.
fn bracket_eigenvalue(potential: &dyn RadialPotential, n: u8, kappa: i32) -> (f64, f64) {
    let target_nodes = usize::from(n - orbital_l_from_kappa(kappa) - 1);
    let has_even_nodes = target_nodes % 2 == 0;
    let unscreened_energy = sommerfeld_dirac_energy(potential.z_origin(), n, kappa);
    let mut lower = (1.0 - 1.3 * (1.0 - unscreened_energy)).max(0.05);
    let mut upper = 1.0 - 1.0e-8;

    for _ in 0..60 {
        let middle = f64::midpoint(lower, upper);
        let trial = TrialOrbital::solve(&electron_equation(potential, kappa, middle));
        let is_too_high = match trial.nodes.cmp(&target_nodes) {
            Ordering::Greater => true,
            Ordering::Less => false,
            Ordering::Equal => (trial.mismatch > 0.0) == has_even_nodes,
        };
        if is_too_high {
            upper = middle;
        } else {
            lower = middle;
        }
        if (upper - lower) < 1.0e-5 * (1.0 - middle).max(1.0e-7) {
            break;
        }
    }
    (lower, upper)
}

/// Solve for a bound atomic Dirac orbital $(n, \kappa)$ in `pot` (electron charge).
pub fn solve_bound_dirac(
    pot: &dyn RadialPotential,
    n: u8,
    kappa: i32,
) -> Result<BoundWavefunction, AtomicError> {
    if n == 0 || kappa == 0 {
        return Err(AtomicError::InvalidParameter(
            "solve_bound_dirac requires n >= 1 and kappa != 0".to_string(),
        ));
    }
    let l = orbital_l_from_kappa(kappa);
    if l >= n {
        return Err(AtomicError::InvalidParameter(format!(
            "invalid quantum numbers n={n}, kappa={kappa} (l={l} >= n)"
        )));
    }

    let (lower, upper) = bracket_eigenvalue(pot, n, kappa);
    let mismatch = |w: f64| TrialOrbital::solve(&electron_equation(pot, kappa, w)).mismatch;
    let energy_w = brent_root(&mismatch, lower, upper, 1.0e-12, 80)?;

    let equation = electron_equation(pot, kappa, energy_w);
    let TrialOrbital {
        mut solution,
        at_nuclear_radius,
        ..
    } = TrialOrbital::solve(&equation);
    normalize(&mut solution);

    Ok(BoundWavefunction {
        n,
        kappa,
        energy_w,
        p_at_r_nuc: solution.p[at_nuclear_radius],
        q_at_r_nuc: solution.q[at_nuclear_radius],
        amplitude: solution.coulomb_amplitude(&equation, at_nuclear_radius),
        r_grid: solution.r,
        p_grid: solution.p,
        q_grid: solution.q,
    })
}

/// Scale the solution to $\int (P^2 + Q^2)\,dr = 1$.
fn normalize(solution: &mut RadialSolution) {
    let components = solution.p.iter().zip(&solution.q);
    let density: Vec<f64> = components.map(|(p, q)| p * p + q * q).collect();
    let norm = integrate_trapezoid(&solution.r, &density).expect("grid has >= 2 points");
    solution.scale(1.0 / norm.sqrt());
}
