//! The coupled first-order radial Dirac equations and their numerical integration.
//!
//! $$\frac{dP_\kappa}{dr} = -\frac{\kappa}{r} P_\kappa + \bigl(W + 1 - V(r)\bigr) Q_\kappa$$
//! $$\frac{dQ_\kappa}{dr} = -\bigl(W - 1 - V(r)\bigr) P_\kappa + \frac{\kappa}{r} Q_\kappa$$

use bspc_types::constants::FINE_STRUCTURE_ALPHA;

use super::RadialPotential;

/// Radial Dirac equation of an electron or positron with total energy $W$ and quantum number
/// $\kappa$.
pub(super) struct RadialEquation<'a> {
    pub energy_w: f64,
    pub kappa: i32,
    /// $+1$ for an electron, and $-1$ for a positron, which the nucleus repels.
    pub charge_sign: f64,
    pub potential: &'a dyn RadialPotential,
}

impl RadialEquation<'_> {
    fn potential_energy(&self, r: f64) -> f64 {
        self.charge_sign * self.potential.potential_electron(r)
    }

    /// $(dP/dr, dQ/dr)$.
    #[inline]
    fn derivative(&self, r: f64, p: f64, q: f64) -> (f64, f64) {
        let (w, kappa, v) = (
            self.energy_w,
            f64::from(self.kappa),
            self.potential_energy(r),
        );
        (
            -(kappa / r) * p + (w + 1.0 - v) * q,
            -(w - 1.0 - v) * p + (kappa / r) * q,
        )
    }

    /// $(dP/dt, dQ/dt)$ with $t = \ln r$.
    #[inline]
    fn logarithmic_derivative(&self, ln_r: f64, p: f64, q: f64) -> (f64, f64) {
        let r = ln_r.exp();
        let (w, kappa, v) = (
            self.energy_w,
            f64::from(self.kappa),
            self.potential_energy(r),
        );
        (
            -kappa * p + r * (w + 1.0 - v) * q,
            -r * (w - 1.0 - v) * p + kappa * q,
        )
    }

    /// Regular solution $(P, Q)$ at a radius `r` much smaller than the nucleus, from the first two
    /// terms of the power series. The scale is arbitrary.
    fn regular_solution_near_origin(&self, r: f64) -> (f64, f64) {
        let zeta = self.charge_sign * self.potential.z_origin() * FINE_STRUCTURE_ALPHA;
        if !self.potential.is_point_nucleus() {
            self.series_in_constant_potential(r, self.potential_energy(r))
        } else if zeta.abs() < 1.0e-15 {
            self.series_in_constant_potential(r, 0.0)
        } else {
            self.series_in_point_coulomb_potential(r, zeta)
        }
    }

    /// Series for a finite potential `v0` at the origin.
    fn series_in_constant_potential(&self, r: f64, v0: f64) -> (f64, f64) {
        let w = self.energy_w;
        let denominator = 2.0 * f64::from(self.kappa.abs()) + 1.0;
        if self.kappa < 0 {
            (1.0, -(w - 1.0 - v0) * r / denominator)
        } else {
            ((w + 1.0 - v0) * r / denominator, 1.0)
        }
    }

    /// Frobenius series for $V(r) = -\zeta / r$.
    fn series_in_point_coulomb_potential(&self, r: f64, zeta: f64) -> (f64, f64) {
        let (w, kappa) = (self.energy_w, f64::from(self.kappa));
        let gamma = (kappa * kappa - zeta * zeta).sqrt();
        let p0 = 1.0;
        let q0 = (gamma + kappa) / zeta;
        // The next order solves ((gamma+1+k) p1 - zeta q1 = a1, zeta p1 + (gamma+1-k) q1 = b1)
        let a1 = (w + 1.0) * q0;
        let b1 = -(w - 1.0) * p0;
        let determinant = (gamma + 1.0) * (gamma + 1.0) - kappa * kappa + zeta * zeta;
        let p1 = ((gamma + 1.0 - kappa) * a1 + zeta * b1) / determinant;
        let q1 = (-zeta * a1 + (gamma + 1.0 + kappa) * b1) / determinant;
        (p0 + p1 * r, q0 + q1 * r)
    }
}

/// One classical 4th-order Runge-Kutta step of $(P, Q)$ from `x` to `x + step`.
#[inline]
fn runge_kutta_step(
    derivative: impl Fn(f64, f64, f64) -> (f64, f64),
    x: f64,
    step: f64,
    (p, q): (f64, f64),
) -> (f64, f64) {
    let half = 0.5 * step;
    let (p1, q1) = derivative(x, p, q);
    let (p2, q2) = derivative(x + half, p + half * p1, q + half * q1);
    let (p3, q3) = derivative(x + half, p + half * p2, q + half * q2);
    let (p4, q4) = derivative(x + step, p + step * p3, q + step * q3);
    (
        p + (step / 6.0) * (p1 + 2.0 * p2 + 2.0 * p3 + p4),
        q + (step / 6.0) * (q1 + 2.0 * q2 + 2.0 * q3 + q4),
    )
}

/// A solution $(P, Q)$ of the radial equation on a growing grid of radii.
pub(super) struct RadialSolution {
    pub r: Vec<f64>,
    pub p: Vec<f64>,
    pub q: Vec<f64>,
}

impl RadialSolution {
    /// Solution that starts with the values `(p, q)` at `r`.
    pub fn starting_at(r: f64, (p, q): (f64, f64)) -> Self {
        Self {
            r: vec![r],
            p: vec![p],
            q: vec![q],
        }
    }

    /// Regular solution from a small fraction of the nuclear radius to the nuclear radius, which
    /// is the last grid point.
    pub fn inside_nucleus(equation: &RadialEquation<'_>, steps: usize) -> Self {
        let r_nucleus = equation.potential.nuclear_radius_nat();
        let r_start = r_nucleus * 1.0e-4;
        let start = equation.regular_solution_near_origin(r_start);
        let mut solution = Self::starting_at(r_start, start);
        solution.extend_logarithmic(equation, r_start, r_nucleus, steps);
        solution
    }

    /// Integrate from the last point, which is at `r_start`, to `r_end` with equal steps in
    /// $\ln r$. The direction can be outward or inward.
    pub fn extend_logarithmic(
        &mut self,
        equation: &RadialEquation<'_>,
        r_start: f64,
        r_end: f64,
        steps: usize,
    ) {
        let ln_start = r_start.ln();
        let step = (r_end.ln() - ln_start) / steps as f64;
        let mut values = self.last();
        for i in 0..steps {
            let ln_r = ln_start + step * i as f64;
            let derivative = |ln_r, p, q| equation.logarithmic_derivative(ln_r, p, q);
            values = runge_kutta_step(derivative, ln_r, step, values);
            self.push((ln_r + step).exp(), values);
        }
    }

    /// Integrate from the last point, which is at `r_start`, to `r_end` with equal steps in $r$.
    pub fn extend_linear(
        &mut self,
        equation: &RadialEquation<'_>,
        r_start: f64,
        r_end: f64,
        steps: usize,
    ) {
        let step = (r_end - r_start) / steps as f64;
        let mut values = self.last();
        let mut r = r_start;
        for i in 0..steps {
            let derivative = |r, p, q| equation.derivative(r, p, q);
            values = runge_kutta_step(derivative, r, step, values);
            // Index-based radius avoids round-off drift over long outer grids
            r = r_start + step * (i + 1) as f64;
            self.push(r, values);
        }
    }

    pub fn push(&mut self, r: f64, (p, q): (f64, f64)) {
        self.r.push(r);
        self.p.push(p);
        self.q.push(q);
    }

    /// Position of the last grid point.
    pub fn last_index(&self) -> usize {
        self.r.len() - 1
    }

    /// $(P, Q)$ at the last grid point.
    pub fn last(&self) -> (f64, f64) {
        (self.p[self.last_index()], self.q[self.last_index()])
    }

    /// Number of radial nodes: changes of the sign of $P$.
    pub fn count_nodes(&self) -> usize {
        self.p.windows(2).filter(|p| p[0] * p[1] < 0.0).count()
    }

    pub fn scale(&mut self, factor: f64) {
        for value in self.p.iter_mut().chain(&mut self.q) {
            *value *= factor;
        }
    }

    /// Coulomb amplitude of this solution, which starts at $r_0 \ll R$.
    ///
    /// Behrens and Bühring define $F_0 L_0$, $\lambda_k$, and $\beta_x$ from the leading coefficient
    /// of the dominant component at the origin. A finite nucleus has such a coefficient. For a point
    /// nucleus the wavefunction is singular at the origin, so the conventional $F_{k-1}$ uses
    /// $\sqrt{P^2 + Q^2}$ at the nuclear radius (grid point `at_nuclear_radius`).
    pub fn coulomb_amplitude(
        &self,
        equation: &RadialEquation<'_>,
        at_nuclear_radius: usize,
    ) -> f64 {
        let is_point_nucleus = equation.potential.is_point_nucleus();
        let i = if is_point_nucleus {
            at_nuclear_radius
        } else {
            0
        };
        let dominant = if equation.kappa < 0 {
            self.p[i]
        } else {
            self.q[i]
        };
        let amplitude = if is_point_nucleus {
            self.p[i].hypot(self.q[i]).copysign(dominant)
        } else {
            dominant
        };
        amplitude / self.r[i].powi(equation.kappa.abs())
    }
}
