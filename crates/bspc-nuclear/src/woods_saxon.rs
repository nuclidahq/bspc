//! Radial Woods-Saxon + Thomas spin-orbit + uniform-sphere Coulomb nucleon solver.
//!
//! Solves the radial Schrödinger equation for single-particle proton or neutron bound states
//! $(n_r, \ell, j)$ in MeV / fm units ($\hbar^2 / (2 m_N) \approx 20.7355\text{ MeV}\cdot\text{fm}^2$)
//! using bidirectional RK4 shooting + node-counting bisection + Brent's method.

use bspc_math::{brent_root, integrate_trapezoid};
use bspc_types::{AtomicNumber, MassNumber};

use crate::error::NuclearError;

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

struct WsShoot {
    wronskian: f64,
    nodes: usize,
    r_fm: Vec<f64>,
    u_grid: Vec<f64>,
}

struct SchrodingerOde<'a> {
    params: &'a WoodsSaxonParams,
    e_mev: f64,
    l: u8,
    two_j: u8,
    l_term: f64,
}

impl SchrodingerOde<'_> {
    /// Single RK4 step for the 2nd-order radial Schrödinger equation $u'' = k(r) u$.
    #[inline]
    fn rk4_step(&self, r: f64, dr: f64, u: f64, du: f64) -> (f64, f64) {
        let k_of = |rv: f64| -> f64 {
            let v = self.params.potential_mev(rv, self.l, self.two_j);
            (v - self.e_mev) / HBAR2_OVER_2MN_MEV_FM2 + self.l_term / (rv * rv)
        };
        let k1u = du;
        let k1v = k_of(r) * u;
        let r_mid = r + 0.5 * dr;
        let k_mid = k_of(r_mid);
        let k2u = du + 0.5 * dr * k1v;
        let k2v = k_mid * (u + 0.5 * dr * k1u);
        let k3u = du + 0.5 * dr * k2v;
        let k3v = k_mid * (u + 0.5 * dr * k2u);
        let k4u = du + dr * k3v;
        let k4v = k_of(r + dr) * (u + dr * k3u);
        (
            u + (dr / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u),
            du + (dr / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v),
        )
    }
}

fn shoot_nucleon(params: &WoodsSaxonParams, e_mev: f64, l: u8, two_j: u8) -> WsShoot {
    let ode = SchrodingerOde {
        params,
        e_mev,
        l,
        two_j,
        l_term: f64::from(l) * f64::from(l + 1),
    };
    let r_max = (params.r0_fm + 14.0 * params.a_fm).max(16.0);
    let n_pts = 400usize;
    let dr = r_max / n_pts as f64;
    let idx_match = ((params.r0_fm / dr).round() as usize).clamp(20, n_pts - 40);

    // Outward from r0 = dr: u(r) ~ r^{l+1}, du/dr ~ (l+1) r^l
    let mut r_grid = Vec::with_capacity(n_pts);
    let mut u_out = Vec::with_capacity(idx_match);
    let mut u = dr.powi(i32::from(l) + 1);
    let mut du = f64::from(l + 1) * dr.powi(i32::from(l));
    r_grid.push(dr);
    u_out.push(u);

    let mut nodes = 0usize;
    for i in 1..idx_match {
        let r_cur = dr * i as f64;
        let prev_u = u;
        (u, du) = ode.rk4_step(r_cur, dr, u, du);
        if prev_u * u < 0.0 {
            nodes += 1;
        }
        r_grid.push(r_cur + dr);
        u_out.push(u);
    }
    let u_m_out = u;
    let du_m_out = du;

    // Inward from r_max to r_match
    let kappa = ((-e_mev).max(1.0e-6) / HBAR2_OVER_2MN_MEV_FM2).sqrt();
    let mut ui = 1.0e-30;
    let mut dui = -kappa * ui;
    let n_in = n_pts - idx_match;
    let mut u_in = Vec::with_capacity(n_in + 1);
    u_in.push(ui);
    for step in 0..n_in {
        let r_cur = dr * (n_pts - step) as f64;
        (ui, dui) = ode.rk4_step(r_cur, -dr, ui, dui);
        u_in.push(ui);
    }

    let wronskian =
        (u_m_out * dui - du_m_out * ui) / (u_m_out.hypot(du_m_out) * ui.hypot(dui)).max(1.0e-300);

    let scale = u_m_out / ui;
    u_in.pop();
    u_in.reverse();
    for (idx, &val) in u_in.iter().enumerate() {
        r_grid.push(dr * (idx_match + 1 + idx) as f64);
        u_out.push(val * scale);
    }

    WsShoot {
        wronskian,
        nodes,
        r_fm: r_grid,
        u_grid: u_out,
    }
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
    let target_nodes = usize::from(n_radial);
    let mut e_lo = -params.v0_mev * 1.15;
    let mut e_hi = -0.05;

    for _ in 0..50 {
        let e_mid = f64::midpoint(e_lo, e_hi);
        let shot = shoot_nucleon(params, e_mid, l, two_j);
        match shot.nodes.cmp(&target_nodes) {
            std::cmp::Ordering::Greater => e_hi = e_mid,
            std::cmp::Ordering::Less => e_lo = e_mid,
            std::cmp::Ordering::Equal => {
                let sign = if target_nodes % 2 == 0 { 1.0 } else { -1.0 };
                if shot.wronskian * sign > 0.0 {
                    e_hi = e_mid;
                } else {
                    e_lo = e_mid;
                }
            }
        }
        if (e_hi - e_lo) < 1.0e-3 {
            break;
        }
    }

    let e_star = brent_root(
        &|e| shoot_nucleon(params, e, l, two_j).wronskian,
        e_lo,
        e_hi,
        1.0e-9,
        60,
    )?;

    let mut shot = shoot_nucleon(params, e_star, l, two_j);
    let u_sq: Vec<f64> = shot.u_grid.iter().map(|&u| u * u).collect();
    let norm = integrate_trapezoid(&shot.r_fm, &u_sq)
        .expect("grid >= 2")
        .sqrt();
    for u in &mut shot.u_grid {
        *u /= norm;
    }

    Ok(NucleonWavefunction {
        n_radial,
        l,
        two_j,
        energy_mev: e_star,
        r_fm: shot.r_fm,
        u_grid: shot.u_grid,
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
