//! Numerical radial Dirac equation solver for continuum ($\beta^\pm$) and bound atomic orbitals.
//!
//! Integrates the coupled first-order radial Dirac equations:
//! $$\frac{dP_\kappa}{dr} = -\frac{\kappa}{r} P_\kappa + \bigl(W + 1 - V(r)\bigr) Q_\kappa$$
//! $$\frac{dQ_\kappa}{dr} = -\bigl(W - 1 - V(r)\bigr) P_\kappa + \frac{\kappa}{r} Q_\kappa$$
//! using 4th-order Runge-Kutta in logarithmic coordinates ($t = \ln r$) near the nucleus
//! and uniform linear steps in the outer oscillatory region, matching continuum solutions
//! to exact asymptotic Dirac-Coulomb functions $(F_\kappa, G_\kappa)$.

use std::f64::consts::PI;

use bspc_math::{brent_root, dirac_coulomb_asymptotic, integrate_trapezoid};
use bspc_types::DecayMode;
use bspc_types::constants::FINE_STRUCTURE_ALPHA;

use crate::error::AtomicError;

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
    /// Inner non-Coulomb phase shift $\delta_\kappa$ in radians.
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

/// Lightweight ODE context bundling energy, kappa, charge sign, and radial potential.
struct DiracOde<'a> {
    w: f64,
    kappa_f: f64,
    charge_sign: f64,
    pot: &'a dyn RadialPotential,
}

impl DiracOde<'_> {
    /// Single RK4 step in logarithmic coordinate $t = \ln r$.
    #[inline]
    fn rk4_step_log(&self, t: f64, dt: f64, p: f64, q: f64) -> (f64, f64) {
        let deriv = |t_cur: f64, p_cur: f64, q_cur: f64| -> (f64, f64) {
            let r = t_cur.exp();
            let v = self.charge_sign * self.pot.potential_electron(r);
            let dp = -self.kappa_f * p_cur + r * (self.w + 1.0 - v) * q_cur;
            let dq = -r * (self.w - 1.0 - v) * p_cur + self.kappa_f * q_cur;
            (dp, dq)
        };

        let (k1p, k1q) = deriv(t, p, q);
        let (k2p, k2q) = deriv(t + 0.5 * dt, p + 0.5 * dt * k1p, q + 0.5 * dt * k1q);
        let (k3p, k3q) = deriv(t + 0.5 * dt, p + 0.5 * dt * k2p, q + 0.5 * dt * k2q);
        let (k4p, k4q) = deriv(t + dt, p + dt * k3p, q + dt * k3q);

        (
            p + (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p),
            q + (dt / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q),
        )
    }

    /// Single RK4 step in linear coordinate $r$.
    #[inline]
    fn rk4_step_lin(&self, r: f64, dr: f64, p: f64, q: f64) -> (f64, f64) {
        let deriv = |r_cur: f64, p_cur: f64, q_cur: f64| -> (f64, f64) {
            let v = self.charge_sign * self.pot.potential_electron(r_cur);
            let dp = -(self.kappa_f / r_cur) * p_cur + (self.w + 1.0 - v) * q_cur;
            let dq = -(self.w - 1.0 - v) * p_cur + (self.kappa_f / r_cur) * q_cur;
            (dp, dq)
        };

        let (k1p, k1q) = deriv(r, p, q);
        let (k2p, k2q) = deriv(r + 0.5 * dr, p + 0.5 * dr * k1p, q + 0.5 * dr * k1q);
        let (k3p, k3q) = deriv(r + 0.5 * dr, p + 0.5 * dr * k2p, q + 0.5 * dr * k2q);
        let (k4p, k4q) = deriv(r + dr, p + dr * k3p, q + dr * k3q);

        (
            p + (dr / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p),
            q + (dr / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q),
        )
    }
}

/// Coulomb amplitude of the regular solution $\kappa$ sampled on a grid that starts at $r_0 \ll R$.
///
/// Behrens and Bühring define $F_0 L_0$, $\lambda_k$, and $\beta_x$ from the leading coefficient of
/// the dominant component at the origin. A finite nucleus has such a coefficient. For a point
/// nucleus the wavefunction is singular at the origin, so the conventional $F_{k-1}$ uses
/// $\sqrt{P^2 + Q^2}$ at the nuclear radius (`idx_nuc`).
fn coulomb_amplitude(
    is_point_nucleus: bool,
    kappa: i32,
    (r, p, q): (&[f64], &[f64], &[f64]),
    idx_nuc: usize,
) -> f64 {
    let i = if is_point_nucleus { idx_nuc } else { 0 };
    let dominant = if kappa < 0 { p[i] } else { q[i] };
    let value = if is_point_nucleus {
        p[i].hypot(q[i]).copysign(dominant)
    } else {
        dominant
    };
    value / r[i].powi(kappa.abs())
}

/// Frobenius origin boundary condition $(P(r_0), Q(r_0))$ at tiny radius $r_0 \ll R$.
fn origin_boundary(
    r0: f64,
    w: f64,
    kappa: i32,
    charge_sign: f64,
    pot: &dyn RadialPotential,
) -> (f64, f64) {
    let kf = f64::from(kappa);
    if pot.is_point_nucleus() {
        let zeta = charge_sign * pot.z_origin() * FINE_STRUCTURE_ALPHA;
        let gamma = (kf * kf - zeta * zeta).sqrt();
        if zeta.abs() < 1.0e-15 {
            if kappa < 0 {
                (1.0, -(w - 1.0) * r0 / (2.0 * (-kf) + 1.0))
            } else {
                ((w + 1.0) * r0 / (2.0 * kf + 1.0), 1.0)
            }
        } else {
            // Exact Frobenius leading + O(r0) terms for V(r) = -zeta/r
            let p0 = 1.0;
            let q0 = (gamma + kf) / zeta;
            let a1 = (w + 1.0) * q0;
            let b1 = -(w - 1.0) * p0;
            // Solve ((gamma+1+k) p1 - zeta q1 = a1, zeta p1 + (gamma+1-k) q1 = b1)
            let det = (gamma + 1.0) * (gamma + 1.0) - kf * kf + zeta * zeta;
            let p1 = ((gamma + 1.0 - kf) * a1 + zeta * b1) / det;
            let q1 = (-zeta * a1 + (gamma + 1.0 + kf) * b1) / det;
            (p0 + p1 * r0, q0 + q1 * r0)
        }
    } else {
        // Finite nucleus: V(r) ~ V0 near origin
        let v0 = charge_sign * pot.potential_electron(r0);
        if kappa < 0 {
            let k_abs = -kf;
            (1.0, -(w - 1.0 - v0) * r0 / (2.0 * k_abs + 1.0))
        } else {
            ((w + 1.0 - v0) * r0 / (2.0 * kf + 1.0), 1.0)
        }
    }
}

/// Solve the radial Dirac equation for a continuum $\beta^-$ or $\beta^+$ lepton at energy `w > 1`.
pub fn solve_continuum_dirac(
    pot: &dyn RadialPotential,
    w: f64,
    kappa: i32,
    mode: DecayMode,
) -> Result<ContinuumWavefunction, AtomicError> {
    solve_continuum_dirac_impl(pot, w, kappa, mode, 0.0, 12_000)
}

/// Solve the continuum radial Dirac equation and integrate at least out to radius `r_extent`.
///
/// The returned grid covers $[r_0, \max(r_{\text{match}}, r_{\text{extent}})]$, so overlap
/// integrals with bound orbitals that reach far into the atom are not truncated. Matching to the
/// asymptotic Dirac-Coulomb pair occurs at the end of the grid, where the screened potential has
/// reached its asymptotic $-Z_\infty \alpha / r$ form.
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
    solve_continuum_dirac_impl(pot, w, kappa, mode, r_extent, 400_000)
}

fn solve_continuum_dirac_impl(
    pot: &dyn RadialPotential,
    w: f64,
    kappa: i32,
    mode: DecayMode,
    r_extent: f64,
    max_outer_steps: usize,
) -> Result<ContinuumWavefunction, AtomicError> {
    if !w.is_finite() || w <= 1.0 || kappa == 0 {
        return Err(AtomicError::InvalidParameter(
            "solve_continuum_dirac requires finite W > 1 and kappa != 0".to_string(),
        ));
    }
    let charge_sign = match mode {
        DecayMode::BetaMinus => 1.0,
        DecayMode::BetaPlus => -1.0,
        DecayMode::ElectronCapture => {
            return Err(AtomicError::InvalidParameter(
                "ElectronCapture requires bound-state Dirac solver".to_string(),
            ));
        }
    };
    let p_mom = (w * w - 1.0).sqrt();
    let zeta_inf = charge_sign * pot.z_asymptotic() * FINE_STRUCTURE_ALPHA;
    let y_inf = zeta_inf * w / p_mom;

    let r_nuc = pot.nuclear_radius_nat();
    let r0 = r_nuc * 1.0e-4;
    // Choose matching radius well into asymptotic Coulomb regime (p*r >= 60 and >= 12*|y| + 8*|k|)
    let pr_target = 60.0_f64
        .max(12.0 * y_inf.abs() + 8.0 * f64::from(kappa.abs()))
        .max(p_mom * 25.0);
    let r_match = (pr_target / p_mom).max(r_nuc * 50.0).max(r_extent);
    // Transition from logarithmic to linear grid once r ~ 1/p (weak-field outer region)
    let r_switch = (1.0 / p_mom).clamp(r_nuc * 20.0, r_match * 0.4);

    let (mut p, mut q) = origin_boundary(r0, w, kappa, charge_sign, pot);
    let ode = DiracOde {
        w,
        kappa_f: f64::from(kappa),
        charge_sign,
        pot,
    };

    let mut r_grid = Vec::with_capacity(1200);
    let mut p_grid = Vec::with_capacity(1200);
    let mut q_grid = Vec::with_capacity(1200);
    r_grid.push(r0);
    p_grid.push(p);
    q_grid.push(q);

    // Stage 1a: logarithmic integration from r0 to r_nuc (exact landing on r_nuc!)
    let t0 = r0.ln();
    let t_nuc = r_nuc.ln();
    let n_inner = 160usize;
    let dt_inner = (t_nuc - t0) / n_inner as f64;
    for i in 0..n_inner {
        let t = t0 + dt_inner * i as f64;
        (p, q) = ode.rk4_step_log(t, dt_inner, p, q);
        r_grid.push((t + dt_inner).exp());
        p_grid.push(p);
        q_grid.push(q);
    }
    let idx_nuc = r_grid.len() - 1;

    // Stage 1b: logarithmic integration from r_nuc to r_switch (~40 steps per e-fold)
    let t_sw = r_switch.ln();
    let n_mid = (((t_sw - t_nuc) * 40.0).ceil() as usize).clamp(120, 800);
    let dt_mid = (t_sw - t_nuc) / n_mid as f64;
    for i in 0..n_mid {
        let t = t_nuc + dt_mid * i as f64;
        (p, q) = ode.rk4_step_log(t, dt_mid, p, q);
        r_grid.push((t + dt_mid).exp());
        p_grid.push(p);
        q_grid.push(q);
    }

    // Stage 2: linear integration from r_switch to r_match (~25 RK4 steps per radian)
    let phase_span = p_mom * (r_match - r_switch);
    let n_outer = ((phase_span * 25.0).ceil() as usize).clamp(400, max_outer_steps);
    let dr = (r_match - r_switch) / n_outer as f64;
    let mut r_cur = r_switch;
    for i in 0..n_outer {
        (p, q) = ode.rk4_step_lin(r_cur, dr, p, q);
        // Index-based radius avoids round-off drift over long outer grids
        r_cur = r_switch + dr * (i + 1) as f64;
        r_grid.push(r_cur);
        p_grid.push(p);
        q_grid.push(q);
    }

    // Match to exact asymptotic Dirac-Coulomb regular/irregular pair at r_match
    let asymp = dirac_coulomb_asymptotic(w, kappa, zeta_inf, r_cur)?;
    let c1 = PI * (p * asymp.q_irreg - q * asymp.p_irreg);
    let c2 = PI * (q * asymp.p_reg - p * asymp.q_reg);
    let amp = c1.hypot(c2);
    let norm = 1.0 / amp;
    let delta = c2.atan2(c1);

    for i in 0..p_grid.len() {
        p_grid[i] *= norm;
        q_grid[i] *= norm;
    }

    Ok(ContinuumWavefunction {
        energy_w: w,
        kappa,
        inner_phase_shift: delta,
        p_at_r_nuc: p_grid[idx_nuc],
        q_at_r_nuc: q_grid[idx_nuc],
        amplitude: coulomb_amplitude(
            pot.is_point_nucleus(),
            kappa,
            (&r_grid, &p_grid, &q_grid),
            idx_nuc,
        ),
        r_grid,
        p_grid,
        q_grid,
    })
}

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

struct ShootResult {
    wronskian: f64,
    nodes: usize,
    r_grid: Vec<f64>,
    p_grid: Vec<f64>,
    q_grid: Vec<f64>,
    idx_nuc: usize,
}

/// Integrate outward on `[t_start, t_end]` in `steps` logarithmic RK4 steps, returning node count of `P`.
fn integrate_outward_log(
    ode: &DiracOde<'_>,
    t_start: f64,
    t_end: f64,
    steps: usize,
    r_out: &mut Vec<f64>,
    p_out: &mut Vec<f64>,
    q_out: &mut Vec<f64>,
) -> usize {
    let dt = (t_end - t_start) / steps as f64;
    let mut p = *p_out.last().expect("non-empty");
    let mut q = *q_out.last().expect("non-empty");
    let mut nodes = 0usize;
    for i in 0..steps {
        let prev_p = p;
        let t = t_start + dt * i as f64;
        (p, q) = ode.rk4_step_log(t, dt, p, q);
        if prev_p * p < 0.0 {
            nodes += 1;
        }
        r_out.push((t + dt).exp());
        p_out.push(p);
        q_out.push(q);
    }
    nodes
}

/// Shoot outward from `r0` to `r_match` and inward from `r_max` to `r_match`.
fn bound_shoot(pot: &dyn RadialPotential, w: f64, kappa: i32) -> ShootResult {
    let ode = DiracOde {
        w,
        kappa_f: f64::from(kappa),
        charge_sign: 1.0,
        pot,
    };
    let binding = (1.0 - w).max(1.0e-12);
    let decay_k = (1.0 - w * w).max(1.0e-14).sqrt();

    let r_nuc = pot.nuclear_radius_nat();
    let r0 = r_nuc * 1.0e-4;
    // Locate exact classical turning point V(r_tp) = -(1 - W) via log-bisection
    let mut t_lo = (r_nuc * 2.0).ln();
    let r_hi = (pot.z_origin().max(pot.z_asymptotic()).max(1.0) * FINE_STRUCTURE_ALPHA / binding
        * 2.0)
        .max(r_nuc * 20.0)
        .min(25.0 / decay_k);
    let mut t_hi = r_hi.max(r_nuc * 4.0).ln();
    for _ in 0..24 {
        let t_mid = f64::midpoint(t_lo, t_hi);
        if pot.potential_electron(t_mid.exp()) < -binding {
            t_lo = t_mid;
        } else {
            t_hi = t_mid;
        }
    }
    let r_match = f64::midpoint(t_lo, t_hi).exp();
    let r_max = (r_match + 28.0 / decay_k).max(r_match * 4.0);

    let (t0, t_nuc, t_m, t_max) = (r0.ln(), r_nuc.ln(), r_match.ln(), r_max.ln());
    let (p0, q0) = origin_boundary(r0, w, kappa, 1.0, pot);
    let (mut r_out, mut p_out, mut q_out) = (vec![r0], vec![p0], vec![q0]);

    let mut nodes = integrate_outward_log(&ode, t0, t_nuc, 80, &mut r_out, &mut p_out, &mut q_out);
    let idx_nuc = r_out.len() - 1;
    nodes += integrate_outward_log(&ode, t_nuc, t_m, 240, &mut r_out, &mut p_out, &mut q_out);
    let p_m_out = *p_out.last().expect("non-empty");
    let q_m_out = *q_out.last().expect("non-empty");

    let n_out = 240usize;
    let dt_out = (t_m - t_max) / n_out as f64;
    let mut pi = 1.0e-150;
    let mut qi = -pi * ((1.0 - w) / (1.0 + w)).sqrt();
    let mut r_in = Vec::with_capacity(n_out + 1);
    let mut p_in = Vec::with_capacity(n_out + 1);
    let mut q_in = Vec::with_capacity(n_out + 1);
    r_in.push(r_max);
    p_in.push(pi);
    q_in.push(qi);

    for i in 0..n_out {
        let t = t_max + dt_out * i as f64;
        (pi, qi) = ode.rk4_step_log(t, dt_out, pi, qi);
        r_in.push((t + dt_out).exp());
        p_in.push(pi);
        q_in.push(qi);
    }

    let wronskian =
        (p_m_out * qi - q_m_out * pi) / (p_m_out.hypot(q_m_out) * pi.hypot(qi)).max(1.0e-300);

    let scale_in = p_m_out / pi;
    r_in.pop();
    p_in.pop();
    q_in.pop();
    r_in.reverse();
    p_in.reverse();
    q_in.reverse();

    for i in 0..r_in.len() {
        r_out.push(r_in[i]);
        p_out.push(p_in[i] * scale_in);
        q_out.push(q_in[i] * scale_in);
    }

    ShootResult {
        wronskian,
        nodes,
        r_grid: r_out,
        p_grid: p_out,
        q_grid: q_out,
        idx_nuc,
    }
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
    let target_nodes = usize::from(n - l - 1);

    let w_bare = sommerfeld_dirac_energy(pot.z_origin(), n, kappa);
    let mut w_lo = (1.0 - 1.3 * (1.0 - w_bare)).max(0.05);
    let mut w_hi = 1.0 - 1.0e-8;

    for _ in 0..60 {
        let w_mid = f64::midpoint(w_lo, w_hi);
        let shot = bound_shoot(pot, w_mid, kappa);
        match shot.nodes.cmp(&target_nodes) {
            std::cmp::Ordering::Greater => w_hi = w_mid,
            std::cmp::Ordering::Less => w_lo = w_mid,
            std::cmp::Ordering::Equal => {
                let sign_factor = if target_nodes % 2 == 0 { 1.0 } else { -1.0 };
                if shot.wronskian * sign_factor > 0.0 {
                    w_hi = w_mid;
                } else {
                    w_lo = w_mid;
                }
            }
        }
        if (w_hi - w_lo) < 1.0e-5 * (1.0 - w_mid).max(1.0e-7) {
            break;
        }
    }

    let w_star = brent_root(
        &|w| bound_shoot(pot, w, kappa).wronskian,
        w_lo,
        w_hi,
        1.0e-12,
        80,
    )?;

    let mut shot = bound_shoot(pot, w_star, kappa);
    let density: Vec<f64> = shot
        .p_grid
        .iter()
        .zip(shot.q_grid.iter())
        .map(|(&pv, &qv)| pv * pv + qv * qv)
        .collect();
    let norm_sq = integrate_trapezoid(&shot.r_grid, &density).expect("grid has >= 2 points");
    let inv_norm = 1.0 / norm_sq.sqrt();

    for i in 0..shot.p_grid.len() {
        shot.p_grid[i] *= inv_norm;
        shot.q_grid[i] *= inv_norm;
    }

    Ok(BoundWavefunction {
        n,
        kappa,
        energy_w: w_star,
        p_at_r_nuc: shot.p_grid[shot.idx_nuc],
        q_at_r_nuc: shot.q_grid[shot.idx_nuc],
        amplitude: coulomb_amplitude(
            pot.is_point_nucleus(),
            kappa,
            (&shot.r_grid, &shot.p_grid, &shot.q_grid),
            shot.idx_nuc,
        ),
        r_grid: shot.r_grid,
        p_grid: shot.p_grid,
        q_grid: shot.q_grid,
    })
}

#[cfg(test)]
mod tests {
    use bspc_types::AtomicNumber;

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

        // Supercritical asymptotic charge triggers MathError propagation
        let supercrit = CustomPot {
            z_orig: 1.0,
            z_asymp: 200.0,
            v_const: 0.0,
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
