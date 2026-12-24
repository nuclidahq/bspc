//! Radial Woods-Saxon + Thomas spin-orbit + uniform-sphere Coulomb nucleon solver.
//!
//! Solves the radial Schrödinger equation for single-particle proton or neutron bound states
//! $(n_r, \ell, j)$ in MeV / fm units ($\hbar^2 / (2 m_N) \approx 20.7355\text{ MeV}\cdot\text{fm}^2$)
//! using bidirectional RK4 shooting + node-counting bisection + Brent's method.

use std::cmp::Ordering;

use bspc_math::{brent_root, integrate_trapezoid};
use bspc_types::{AtomicNumber, MassNumber, Nuclide};

use crate::error::NuclearError;
use crate::shell_model::{Nucleon, NucleonOrbital};

/// $\hbar^2 / (2 m_N)$ in $\text{MeV}\cdot\text{fm}^2$ (average nucleon mass $m_N = 938.9187\text{ MeV}/c^2$).
pub const HBAR2_OVER_2MN_MEV_FM2: f64 = 20.735_53;

/// $e^2 / (4 \pi \varepsilon_0) = \alpha \hbar c$ in $\text{MeV}\cdot\text{fm}$.
pub const E2_MEV_FM: f64 = 1.439_964_5;

/// Woods-Saxon + spin-orbit + Coulomb nuclear mean-field parameters (MeV, fm).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WoodsSaxonParams {
    /// Central potential depth $V_0 > 0$ in MeV.
    pub v0_mev: f64,
    /// Spin-orbit strength $V_{so} > 0$ in MeV.
    pub v_so_mev: f64,
    /// Central radius $R_0 = r_0 A^{1/3}$ in fm.
    pub r0_fm: f64,
    /// Surface diffuseness $a > 0$ in fm.
    pub a_fm: f64,
    /// Effective core charge $Z_c$ seen by a proton (`0.0` for neutrons, `Z - 1` for protons).
    pub z_core: f64,
    /// Coulomb radius $R_c$ in fm.
    pub r_coulomb_fm: f64,
}

impl WoodsSaxonParams {
    /// Standard Blomqvist-Wahlborn / Bohr-Mottelson Woods-Saxon parameterization for `(z, a)`.
    pub fn for_nuclide(z: AtomicNumber, a: MassNumber, is_proton: bool) -> Self {
        let a_f = a.as_f64();
        let z_f = z.as_f64();
        let n_f = a_f - z_f;
        let asym = (n_f - z_f) / a_f;
        let sign = if is_proton { 1.0 } else { -1.0 };
        let v0_mev = 51.0 + sign * 33.0 * asym;
        let r0_fm = 1.27 * a_f.cbrt();
        Self {
            v0_mev,
            v_so_mev: 0.44 * v0_mev,
            r0_fm,
            a_fm: 0.67,
            z_core: if is_proton { (z_f - 1.0).max(0.0) } else { 0.0 },
            r_coulomb_fm: r0_fm,
        }
    }

    /// Evaluate the total radial potential $V_{\text{tot}}(r) = V_c(r) + V_{so}(r) + V_{\text{Coul}}(r)$ in MeV.
    #[inline]
    pub fn potential_mev(&self, r_fm: f64, l: u8, two_j: u8) -> f64 {
        let x = ((r_fm - self.r0_fm) / self.a_fm).clamp(-60.0, 60.0);
        let ex = x.exp();
        let f = 1.0 / (1.0 + ex);
        let v_central = -self.v0_mev * f;

        // 2 * (l . s) = j(j+1) - l(l+1) - 3/4
        let j = 0.5 * f64::from(two_j);
        let lf = f64::from(l);
        let two_ls = j * (j + 1.0) - lf * (lf + 1.0) - 0.75;
        let df_dr = -ex / (self.a_fm * (1.0 + ex) * (1.0 + ex));
        // Thomas spin-orbit: V_so(r) = V_so * r_0^2 * (1/r) * (df/dr) * (l.s), with r_0 = 1.27 fm
        let v_so = self.v_so_mev * (1.27 * 1.27) * (df_dr / r_fm.max(1.0e-6)) * (0.5 * two_ls);

        let v_coul = if self.z_core > 0.0 {
            if r_fm < self.r_coulomb_fm {
                let ratio = r_fm / self.r_coulomb_fm;
                self.z_core * E2_MEV_FM / (2.0 * self.r_coulomb_fm) * (3.0 - ratio * ratio)
            } else {
                self.z_core * E2_MEV_FM / r_fm
            }
        } else {
            0.0
        };

        v_central + v_so + v_coul
    }
}

/// Normalized bound single-particle radial nucleon wavefunction ($\int_0^\infty u(r)^2\,dr = 1$).
#[derive(Debug, Clone, PartialEq)]
pub struct NucleonWavefunction {
    /// Radial node count $n_r \ge 0$ (principal quantum number $n = n_r + 1$).
    pub n_radial: u8,
    /// Orbital angular momentum $\ell \ge 0$.
    pub l: u8,
    /// Doubled total angular momentum $2j = 2\ell \pm 1$.
    pub two_j: u8,
    /// Single-particle energy eigenvalue $E < 0$ in MeV.
    pub energy_mev: f64,
    /// Radial grid in fm.
    pub r_fm: Vec<f64>,
    /// Reduced radial wavefunction $u(r) = r R(r)$ in $\text{fm}^{-1/2}$.
    pub u_grid: Vec<f64>,
}

impl NucleonWavefunction {
    /// Quantum numbers of the state.
    pub const fn orbital(&self) -> NucleonOrbital {
        NucleonOrbital {
            n_radial: self.n_radial,
            l: self.l,
            two_j: self.two_j,
        }
    }

    /// Compute the radial expectation value $\langle r^k \rangle = \int_0^\infty r^k u(r)^2\,dr$ in $\text{fm}^k$.
    pub fn radial_moment(&self, power: i32) -> f64 {
        let integrand: Vec<f64> = self
            .r_fm
            .iter()
            .zip(self.u_grid.iter())
            .map(|(&r, &u)| r.powi(power) * u * u)
            .collect();
        integrate_trapezoid(&self.r_fm, &integrand).expect("grid has >= 2 points")
    }
}

/// Compute the radial overlap matrix element $\langle f | (r / R)^k | i \rangle$ between two
/// nucleon wavefunctions defined on the same or compatible radial grids.
pub fn radial_transition_integral(
    initial: &NucleonWavefunction,
    final_wf: &NucleonWavefunction,
    r_nuc_fm: f64,
    power: i32,
) -> f64 {
    let n = initial.r_fm.len().min(final_wf.r_fm.len());
    let mut integrand = Vec::with_capacity(n);
    for i in 0..n {
        let r = initial.r_fm[i];
        let weight = (r / r_nuc_fm).powi(power);
        integrand.push(weight * final_wf.u_grid[i] * initial.u_grid[i]);
    }
    integrate_trapezoid(&initial.r_fm[..n], &integrand).expect("grid has >= 2 points")
}

/// Number of points of the radial grid.
const RADIAL_POINTS: usize = 400;

/// Radial Schrödinger equation $u'' = k(r)\,u$ of a nucleon with the trial energy `energy_mev`.
struct SchrodingerEquation<'a> {
    potential: &'a WoodsSaxonParams,
    energy_mev: f64,
    l: u8,
    two_j: u8,
}

impl SchrodingerEquation<'_> {
    /// $k(r) = (V(r) - E) / (\hbar^2 / 2 m_N) + \ell(\ell + 1) / r^2$.
    fn curvature(&self, r_fm: f64) -> f64 {
        let potential = self.potential.potential_mev(r_fm, self.l, self.two_j);
        let centrifugal = f64::from(self.l) * f64::from(self.l + 1) / (r_fm * r_fm);
        (potential - self.energy_mev) / HBAR2_OVER_2MN_MEV_FM2 + centrifugal
    }

    /// One 4th-order Runge-Kutta step of $(u, u')$ from `r` to `r + step`.
    #[inline]
    fn runge_kutta_step(&self, r: f64, step: f64, (u, slope): (f64, f64)) -> (f64, f64) {
        let half = 0.5 * step;
        let curvature_middle = self.curvature(r + half);
        let (u1, slope1) = (slope, self.curvature(r) * u);
        let (u2, slope2) = (slope + half * slope1, curvature_middle * (u + half * u1));
        let (u3, slope3) = (slope + half * slope2, curvature_middle * (u + half * u2));
        let (u4, slope4) = (
            slope + step * slope3,
            self.curvature(r + step) * (u + step * u3),
        );
        (
            u + (step / 6.0) * (u1 + 2.0 * u2 + 2.0 * u3 + u4),
            slope + (step / 6.0) * (slope1 + 2.0 * slope2 + 2.0 * slope3 + slope4),
        )
    }
}

/// Solution for a trial energy: integrated outward from the center and inward from the tail, and
/// joined at the nuclear surface.
struct TrialState {
    r_fm: Vec<f64>,
    u: Vec<f64>,
    /// Radial nodes of the outward part.
    nodes: usize,
    /// Normalized Wronskian of the two parts at the surface. It is zero for an eigenvalue.
    mismatch: f64,
}

impl TrialState {
    fn solve(equation: &SchrodingerEquation<'_>) -> Self {
        let potential = equation.potential;
        let r_max = (potential.r0_fm + 14.0 * potential.a_fm).max(16.0);
        let step = r_max / RADIAL_POINTS as f64;
        let surface = ((potential.r0_fm / step).round() as usize).clamp(20, RADIAL_POINTS - 40);

        // Grid point i is at the radius i * step. Near the center, u ~ r^(l+1).
        let l = i32::from(equation.l);
        let mut outward = (step.powi(l + 1), f64::from(l + 1) * step.powi(l));
        let mut u = vec![outward.0];
        for i in 1..surface {
            outward = equation.runge_kutta_step(step * i as f64, step, outward);
            u.push(outward.0);
        }
        let nodes = u.windows(2).filter(|u| u[0] * u[1] < 0.0).count();

        let decay_constant = ((-equation.energy_mev).max(1.0e-6) / HBAR2_OVER_2MN_MEV_FM2).sqrt();
        let tail = 1.0e-30;
        let mut inward = (tail, -decay_constant * tail);
        let mut u_inward = vec![inward.0];
        for i in ((surface + 1)..=RADIAL_POINTS).rev() {
            inward = equation.runge_kutta_step(step * i as f64, -step, inward);
            u_inward.push(inward.0);
        }

        let mismatch = (outward.0 * inward.1 - outward.1 * inward.0)
            / (outward.0.hypot(outward.1) * inward.0.hypot(inward.1)).max(1.0e-300);

        // Join: scale the inward part to the same u. The outward part has the surface point.
        u_inward.pop();
        let scale = outward.0 / inward.0;
        u.extend(u_inward.iter().rev().map(|value| value * scale));
        Self {
            r_fm: (1..=RADIAL_POINTS).map(|i| step * i as f64).collect(),
            u,
            nodes,
            mismatch,
        }
    }
}

/// Nucleon state in the Woods-Saxon potential of a nucleus, or `None` when it is not bound.
pub(crate) fn bound_state(
    nuclide: Nuclide,
    nucleon: Nucleon,
    orbital: NucleonOrbital,
) -> Option<NucleonWavefunction> {
    let is_proton = nucleon == Nucleon::Proton;
    let potential = WoodsSaxonParams::for_nuclide(nuclide.z(), nuclide.a(), is_proton);
    solve_nucleon_state(&potential, orbital.n_radial, orbital.l, orbital.two_j).ok()
}

/// Solve for a bound Woods-Saxon single-particle nucleon state $(n_r, \ell, 2j)$.
pub fn solve_nucleon_state(
    params: &WoodsSaxonParams,
    n_radial: u8,
    l: u8,
    two_j: u8,
) -> Result<NucleonWavefunction, NuclearError> {
    let valid_j = (l == 0 && two_j == 1) || (l > 0 && (two_j == 2 * l - 1 || two_j == 2 * l + 1));
    if !valid_j {
        return Err(NuclearError::InvalidParameter(format!(
            "invalid angular momentum coupling l={l}, 2j={two_j}"
        )));
    }
    let trial_at = |energy_mev: f64| {
        TrialState::solve(&SchrodingerEquation {
            potential: params,
            energy_mev,
            l,
            two_j,
        })
    };
    let target_nodes = usize::from(n_radial);
    let has_even_nodes = target_nodes % 2 == 0;
    let mut lower = -params.v0_mev * 1.15;
    let mut upper = -0.05;
    for _ in 0..50 {
        let middle = f64::midpoint(lower, upper);
        let trial = trial_at(middle);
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
        if (upper - lower) < 1.0e-3 {
            break;
        }
    }
    let energy_mev = brent_root(&|e| trial_at(e).mismatch, lower, upper, 1.0e-9, 60)?;

    let TrialState { r_fm, mut u, .. } = trial_at(energy_mev);
    let density: Vec<f64> = u.iter().map(|u| u * u).collect();
    let norm = integrate_trapezoid(&r_fm, &density).expect("grid has >= 2 points");
    for value in &mut u {
        *value /= norm.sqrt();
    }
    Ok(NucleonWavefunction {
        n_radial,
        l,
        two_j,
        energy_mev,
        r_fm,
        u_grid: u,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn woods_saxon_reproduces_nuclear_shell_ordering_and_spin_orbit_splitting() {
        let z = AtomicNumber::new(40).expect("Zr");
        let a = MassNumber::new(90).expect("90");
        let n_params = WoodsSaxonParams::for_nuclide(z, a, false);
        let p_params = WoodsSaxonParams::for_nuclide(z, a, true);

        // Neutron 1s1/2 < 1p3/2 < 1p1/2 < 2s1/2 (spin-orbit lowers j = l + 1/2 relative to j = l - 1/2)
        let n_1s = solve_nucleon_state(&n_params, 0, 0, 1).expect("1s1/2");
        let n_1p3 = solve_nucleon_state(&n_params, 0, 1, 3).expect("1p3/2");
        let n_1p1 = solve_nucleon_state(&n_params, 0, 1, 1).expect("1p1/2");
        let n_2s = solve_nucleon_state(&n_params, 1, 0, 1).expect("2s1/2");
        assert!(n_1s.energy_mev < n_1p3.energy_mev);
        assert!(n_1p3.energy_mev < n_1p1.energy_mev);
        assert!(n_1p1.energy_mev < n_2s.energy_mev);
        assert!(n_2s.energy_mev < 0.0);

        // Proton 1s1/2 is less deeply bound than neutron 1s1/2 due to Coulomb repulsion
        let p_1s = solve_nucleon_state(&p_params, 0, 0, 1).expect("p 1s1/2");
        assert!(p_1s.energy_mev > n_1s.energy_mev && p_1s.energy_mev < 0.0);

        // Normalization <r^0> == 1 and RMS radius is physically ~3-4 fm
        assert!((n_1s.radial_moment(0) - 1.0).abs() < 1e-10);
        let r_rms = n_1s.radial_moment(2).sqrt();
        assert!(r_rms > 2.0 && r_rms < 5.0, "r_rms={r_rms}");

        // Transition integral <1p3/2 | (r/R)^1 | 1s1/2> is finite and non-zero
        let ov = radial_transition_integral(&n_1s, &n_1p3, n_params.r0_fm, 1);
        assert!(ov.abs() > 0.1 && ov.is_finite(), "ov={ov}");

        // Invalid angular momentum coupling and unbound state return Err
        assert!(solve_nucleon_state(&n_params, 0, 0, 3).is_err());
        assert!(solve_nucleon_state(&n_params, 0, 1, 5).is_err());
        assert!(solve_nucleon_state(&n_params, 10, 0, 1).is_err());
    }
}
