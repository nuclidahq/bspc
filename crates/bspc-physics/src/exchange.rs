//! Atomic exchange correction $1 + \eta_T(W)$ for $\beta^-$ decay and atomic binding mismatch.
//!
//! Implements both Harston-Pyper (1992) / Mougeot (2014) orthogonalized overlap and
//! Nitescu et al. (2023) Löwdin non-orthogonal overlap schemes.

use bspc_atomic::{
    BoundWavefunction, RadialPotential, electronic_configuration, solve_bound_dirac,
    solve_continuum_dirac,
};
use bspc_math::{CubicSpline, integrate_trapezoid};
use bspc_types::{AtomicNumber, DecayMode};

use crate::error::PhysicsError;
use crate::numerical_dirac::stretched_u_nodes;
use crate::traits::ExchangeModel;

/// Disabled atomic exchange model ($1 + \eta_T(W) = 1$).
#[derive(Debug, Clone, Copy, Default)]
pub struct NoExchange;

impl ExchangeModel for NoExchange {
    fn evaluate(&self, _w: f64) -> f64 {
        1.0
    }

    fn name(&self) -> &'static str {
        "None"
    }
}

/// Atomic exchange overlap formalism for $\beta^-$ decay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExchangeScheme {
    /// Harston-Pyper (1992) / Mougeot (2014) orthogonalized continuum-bound overlap.
    MougeotOrthogonal,
    /// Nitescu et al. (2023) Löwdin non-orthogonal parent-daughter overlap ($S^{-1}$ cofactor).
    LowdinNonOrthogonal,
}

/// Linearly interpolate `(p_grid, q_grid)` defined on strictly increasing `r_grid` at radius `r`.
fn interp_pq(r_grid: &[f64], p_grid: &[f64], q_grid: &[f64], r: f64) -> (f64, f64) {
    let idx = r_grid.partition_point(|&rv| rv < r);
    if idx == 0 {
        return (p_grid[0], q_grid[0]);
    }
    if idx >= r_grid.len() {
        let last = r_grid.len() - 1;
        return (p_grid[last], q_grid[last]);
    }
    let r0 = r_grid[idx - 1];
    let r1 = r_grid[idx];
    let t = (r - r0) / (r1 - r0);
    let p = p_grid[idx - 1] + t * (p_grid[idx] - p_grid[idx - 1]);
    let q = q_grid[idx - 1] + t * (q_grid[idx] - q_grid[idx - 1]);
    (p, q)
}

/// Compute radial Dirac overlap integral $\int_0^{r_{\max}} (P_a P_b + Q_a Q_b)\,dr$.
pub(crate) fn radial_overlap(
    r_a: &[f64],
    p_a: &[f64],
    q_a: &[f64],
    r_b: &[f64],
    p_b: &[f64],
    q_b: &[f64],
) -> f64 {
    let r_lim = (*r_a.last().expect("non-empty")).min(*r_b.last().expect("non-empty"));
    let mut r_sub = Vec::with_capacity(r_a.len());
    let mut integrand = Vec::with_capacity(r_a.len());
    for i in 0..r_a.len() {
        let r = r_a[i];
        if r > r_lim {
            break;
        }
        let (pb, qb) = interp_pq(r_b, p_b, q_b, r);
        r_sub.push(r);
        integrand.push(p_a[i] * pb + q_a[i] * qb);
    }
    integrate_trapezoid(&r_sub, &integrand).expect("overlap grid has >= 2 points")
}

/// Compute exact continuum-bound Dirac overlap $\langle \psi_c | \psi_b \rangle$ using the
/// Dirac Green's / Wronskian identity (Harston & Pyper 1992; Mougeot & Bisch 2014):
/// $$\langle \psi_c | \psi_b \rangle = -\frac{1}{W_c - W_b} \int_0^\infty (V_p(r) - V_d(r))(P_b P_c + Q_b Q_c)\,dr$$
///
/// Integrated on the fine continuum radial grid `wf_c.r_grid` (~25 steps/radian) to eliminate
/// aliasing of the oscillating continuum wavefunction and preserve exact orthogonality when $V_p = V_d$.
fn continuum_bound_overlap(
    parent_pot: &dyn RadialPotential,
    daughter_pot: &dyn RadialPotential,
    orb: &BoundWavefunction,
    wf_c: &bspc_atomic::ContinuumWavefunction,
) -> f64 {
    let r_lim =
        (*orb.r_grid.last().expect("non-empty")).min(*wf_c.r_grid.last().expect("non-empty"));
    let mut r_sub = Vec::with_capacity(wf_c.r_grid.len());
    let mut integrand = Vec::with_capacity(wf_c.r_grid.len());
    for i in 0..wf_c.r_grid.len() {
        let r = wf_c.r_grid[i];
        if r > r_lim {
            break;
        }
        let (pb, qb) = interp_pq(&orb.r_grid, &orb.p_grid, &orb.q_grid, r);
        let dv = parent_pot.potential_electron(r) - daughter_pot.potential_electron(r);
        r_sub.push(r);
        integrand.push(dv * (pb * wf_c.p_grid[i] + qb * wf_c.q_grid[i]));
    }
    let integral = integrate_trapezoid(&r_sub, &integrand).expect("overlap grid has >= 2 points");
    -integral / (wf_c.energy_w - orb.energy_w)
}

/// Invert a small diagonally-dominant square matrix $S$ ($N \times N$, $N \ge 1$) via Gauss-Jordan.
fn invert_overlap_matrix(mat: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = mat.len();
    let mut a = mat.to_vec();
    let mut inv = vec![vec![0.0; n]; n];
    for (i, row) in inv.iter_mut().enumerate() {
        row[i] = 1.0;
    }

    for col in 0..n {
        let pivot = a[col][col];
        let inv_p = 1.0 / pivot;
        for j in 0..n {
            a[col][j] *= inv_p;
            inv[col][j] *= inv_p;
        }
        for row in 0..n {
            if row != col {
                let factor = a[row][col];
                for j in 0..n {
                    a[row][j] -= factor * a[col][j];
                    inv[row][j] -= factor * inv[col][j];
                }
            }
        }
    }
    inv
}

struct BoundChannel {
    /// Occupied subshells: `(parent_wf, daughter_p_at_r_nuc, daughter_q_at_r_nuc, occ_frac)`.
    orbitals: Vec<(BoundWavefunction, f64, f64, f64)>,
    s_inv: Option<Vec<Vec<f64>>>,
}

impl BoundChannel {
    fn build(
        parent_pot: &dyn RadialPotential,
        daughter_pot: &dyn RadialPotential,
        z_parent: AtomicNumber,
        kappa: i32,
        scheme: ExchangeScheme,
    ) -> Self {
        let cfg = electronic_configuration(z_parent);
        let mut orbitals = Vec::new();
        let mut daughter_orbs = Vec::new();
        for sub in cfg {
            if sub.kappa == kappa {
                let p_wf =
                    solve_bound_dirac(parent_pot, sub.n, kappa).expect("valid bound orbital");
                let d_wf =
                    solve_bound_dirac(daughter_pot, sub.n, kappa).expect("valid daughter orbital");
                let occ_frac = f64::from(sub.electrons) / 2.0;
                orbitals.push((p_wf, d_wf.p_at_r_nuc, d_wf.q_at_r_nuc, occ_frac));
                daughter_orbs.push(d_wf);
            }
        }

        let s_inv = if scheme == ExchangeScheme::LowdinNonOrthogonal && !orbitals.is_empty() {
            let n = orbitals.len();
            let mut s_mat = vec![vec![0.0; n]; n];
            for i in 0..n {
                for j in 0..n {
                    s_mat[i][j] = radial_overlap(
                        &daughter_orbs[i].r_grid,
                        &daughter_orbs[i].p_grid,
                        &daughter_orbs[i].q_grid,
                        &orbitals[j].0.r_grid,
                        &orbitals[j].0.p_grid,
                        &orbitals[j].0.q_grid,
                    );
                }
            }
            Some(invert_overlap_matrix(&s_mat))
        } else {
            None
        };

        Self { orbitals, s_inv }
    }

    /// Evaluate the exchange amplitude $T_\kappa(W)$ for either $\kappa = -1$ (use $P$) or $\kappa = +1$ (use $Q$).
    ///
    /// Uses the daughter bound-state amplitude $\psi'_{n\kappa}(R)$ at the nuclear radius
    /// per Harston & Pyper (1992) / Mougeot & Bisch (2014) Eq. (8).
    fn eval_t(
        &self,
        parent_pot: &dyn RadialPotential,
        daughter_pot: &dyn RadialPotential,
        wf_c: &bspc_atomic::ContinuumWavefunction,
        use_p: bool,
    ) -> f64 {
        if self.orbitals.is_empty() {
            return 0.0;
        }
        let wf_c_nuc = if use_p {
            wf_c.p_at_r_nuc
        } else {
            wf_c.q_at_r_nuc
        };
        let raw_overlaps: Vec<f64> = self
            .orbitals
            .iter()
            .map(|(orb, _, _, _)| continuum_bound_overlap(parent_pot, daughter_pot, orb, wf_c))
            .collect();

        let mut t_sum = 0.0;
        for (i, &(_, d_p_nuc, d_q_nuc, occ_frac)) in self.orbitals.iter().enumerate() {
            let eff_overlap = self.s_inv.as_ref().map_or_else(
                || raw_overlaps[i],
                |s_inv| {
                    let mut acc = 0.0;
                    for (j, &ov) in raw_overlaps.iter().enumerate() {
                        acc += ov * s_inv[j][i];
                    }
                    acc
                },
            );
            let wf_b_nuc = if use_p { d_p_nuc } else { d_q_nuc };
            t_sum += -occ_frac * (eff_overlap / wf_c_nuc) * wf_b_nuc;
        }
        t_sum
    }
}

/// Tabulated relativistic Dirac atomic exchange model $1 + \eta_T(W)$ for $\beta^-$ decay.
#[derive(Debug, Clone)]
pub struct DiracExchangeModel {
    scheme: ExchangeScheme,
    u_min: f64,
    u_max: f64,
    eta_spline: Option<CubicSpline>,
}

impl DiracExchangeModel {
    /// Precompute $1 + \eta_T(W)$ on `n_nodes` stretched-$u$ points over $(1, W_0]$.
    ///
    /// For $\beta^+$ decay, atomic exchange is zero ($\eta_T = 0$) and no bound-state solves
    /// are performed.
    pub fn build(
        parent_pot: &dyn RadialPotential,
        daughter_pot: &dyn RadialPotential,
        z_parent: AtomicNumber,
        mode: DecayMode,
        w0: f64,
        n_nodes: usize,
        scheme: ExchangeScheme,
    ) -> Result<Self, PhysicsError> {
        if mode != DecayMode::BetaMinus {
            return Ok(Self {
                scheme,
                u_min: 0.0,
                u_max: 1.0,
                eta_spline: None,
            });
        }

        let s_chan = BoundChannel::build(parent_pot, daughter_pot, z_parent, -1, scheme);
        let p_chan = BoundChannel::build(parent_pot, daughter_pot, z_parent, 1, scheme);

        let u_nodes = stretched_u_nodes(w0, n_nodes);
        let u_min = u_nodes[0];
        let u_max = *u_nodes.last().expect("n >= 8");

        let mut eta_vals = Vec::with_capacity(u_nodes.len());
        for &u in &u_nodes {
            let w = 1.0 + u * u;
            let wf_s = solve_continuum_dirac(daughter_pot, w, -1, DecayMode::BetaMinus)
                .expect("valid continuum w > 1");
            let wf_p = solve_continuum_dirac(daughter_pot, w, 1, DecayMode::BetaMinus)
                .expect("valid continuum w > 1");

            let ts = s_chan.eval_t(parent_pot, daughter_pot, &wf_s, true);
            let tp = p_chan.eval_t(parent_pot, daughter_pot, &wf_p, false);

            let ps_sq = wf_s.p_at_r_nuc * wf_s.p_at_r_nuc;
            let qp_sq = wf_p.q_at_r_nuc * wf_p.q_at_r_nuc;
            let denom = ps_sq + qp_sq;
            let f_s = ps_sq / denom;
            let f_p = qp_sq / denom;

            let eta = f_s * (2.0 * ts + ts * ts) + f_p * (2.0 * tp + tp * tp);
            eta_vals.push(eta);
        }

        let eta_spline =
            CubicSpline::new_pchip(u_nodes, eta_vals).expect("u_nodes strictly increasing");
        Ok(Self {
            scheme,
            u_min,
            u_max,
            eta_spline: Some(eta_spline),
        })
    }
}

impl ExchangeModel for DiracExchangeModel {
    fn evaluate(&self, w: f64) -> f64 {
        let Some(spline) = &self.eta_spline else {
            return 1.0;
        };
        let u = (w - 1.0).max(0.0).sqrt().clamp(self.u_min, self.u_max);
        (1.0 + spline.eval(u)).max(1.0e-6)
    }

    fn name(&self) -> &'static str {
        match self.scheme {
            ExchangeScheme::MougeotOrthogonal => "Mougeot (2014) Dirac atomic exchange",
            ExchangeScheme::LowdinNonOrthogonal => {
                "Nitescu (2023) Lowdin non-orthogonal Dirac exchange"
            }
        }
    }
}

/// Relativistic total atomic electron binding energy $B_{\text{tot}}(Z)$ in keV
/// (Huang, Aoyagi, Chen & Crasemann 1976 / AME2020 parameterization).
pub fn total_atomic_binding_kev(z: AtomicNumber) -> f64 {
    let zf = f64::from(z.value());
    (14.4381 * zf.powf(2.39) + 1.55468e-6 * zf.powf(5.35)) * 1.0e-3
}

/// Atomic electron binding energy mismatch $\Delta B_{\text{atom}} = B(Z_d) - B(Z_p)$ in keV.
pub fn atomic_binding_mismatch_kev(z_parent: AtomicNumber, z_daughter: AtomicNumber) -> f64 {
    total_atomic_binding_kev(z_daughter) - total_atomic_binding_kev(z_parent)
}

#[cfg(test)]
mod tests {
    use bspc_atomic::{MoliereScreenedPotential, UniformSphereNucleus};
    use bspc_types::constants::kev_to_total_w;

    use super::*;

    #[test]
    fn mougeot_and_lowdin_exchange_enhance_low_energy_beta_minus() {
        assert!((NoExchange.evaluate(1.5) - 1.0).abs() < 1e-15);
        assert_eq!(NoExchange.name(), "None");

        // 63Ni (Z=28) -> 63Cu (Z=29), E0 = 66.945 keV (classic strong atomic exchange case!)
        let zp = AtomicNumber::new(28).expect("Ni");
        let zd = AtomicNumber::new(29).expect("Cu");
        let r_fm = 5.0;
        let p_pot = MoliereScreenedPotential::new(UniformSphereNucleus::new(zp, r_fm).expect("p"));
        let d_pot = MoliereScreenedPotential::new(UniformSphereNucleus::new(zd, r_fm).expect("d"));
        let w0 = kev_to_total_w(66.945);

        let ex_m = DiracExchangeModel::build(
            &p_pot,
            &d_pot,
            zp,
            DecayMode::BetaMinus,
            w0,
            12,
            ExchangeScheme::MougeotOrthogonal,
        )
        .expect("mougeot");
        assert!(ex_m.name().contains("Mougeot"));

        let ex_l = DiracExchangeModel::build(
            &p_pot,
            &d_pot,
            zp,
            DecayMode::BetaMinus,
            w0,
            12,
            ExchangeScheme::LowdinNonOrthogonal,
        )
        .expect("lowdin");
        assert!(ex_l.name().contains("Lowdin"));

        // At E = 2 keV, 63Ni exchange enhances the beta spectrum (1 + eta_T > 1.05)
        let w_low = kev_to_total_w(2.0);
        let w_high = kev_to_total_w(50.0);
        let f_low_m = ex_m.evaluate(w_low);
        let f_high_m = ex_m.evaluate(w_high);
        assert!(f_low_m > 1.05 && f_low_m < 1.5, "f_low_m={f_low_m}");
        assert!(f_high_m < f_low_m && f_high_m > 1.0, "f_high_m={f_high_m}");

        // Analytical non-relativistic hydrogenic 1s check at 50 keV for Z=28:
        // T_1s(E) = (8/Z) * exp(-2*atan(x)/x) / (1 + x^2)^2, x = sqrt(E / B_1s)
        let b1s_kev = 0.5
            * (28.0 * bspc_types::constants::FINE_STRUCTURE_ALPHA).powi(2)
            * bspc_types::constants::ELECTRON_MASS_KEV;
        let x50 = (50.0 / b1s_kev).sqrt();
        let t1s_analytic =
            (8.0 / 28.0) * (-2.0 * x50.atan() / x50).exp() / (1.0 + x50 * x50).powi(2);
        let f50_analytic = 1.0 + 2.0 * t1s_analytic + t1s_analytic * t1s_analytic;
        assert!(
            (f_high_m - f50_analytic).abs() / f50_analytic < 0.005,
            "63Ni 50 keV: numeric={f_high_m:.6} vs analytic={f50_analytic:.6}"
        );

        let f_low_l = ex_l.evaluate(w_low);
        assert!(f_low_l > 1.05 && f_low_l < 1.5, "f_low_l={f_low_l}");

        // Tritium (Z=1) has no occupied p1/2 orbitals (exercises empty p-channel)
        let z1 = AtomicNumber::new(1).expect("H");
        let z2 = AtomicNumber::new(2).expect("He");
        let h_pot = MoliereScreenedPotential::new(UniformSphereNucleus::new(z1, 2.2).expect("h"));
        let he_pot = MoliereScreenedPotential::new(UniformSphereNucleus::new(z2, 2.5).expect("he"));
        let ex_h3 = DiracExchangeModel::build(
            &h_pot,
            &he_pot,
            z1,
            DecayMode::BetaMinus,
            kev_to_total_w(18.59),
            10,
            ExchangeScheme::MougeotOrthogonal,
        )
        .expect("h3");
        assert!(ex_h3.evaluate(kev_to_total_w(0.05)) > 1.0);

        // BetaPlus returns 1.0 with no bound solves
        let ex_bp = DiracExchangeModel::build(
            &p_pot,
            &d_pot,
            zp,
            DecayMode::BetaPlus,
            2.0,
            8,
            ExchangeScheme::MougeotOrthogonal,
        )
        .expect("bp");
        assert!((ex_bp.evaluate(1.5) - 1.0).abs() < 1e-15);

        // Atomic binding mismatch: B(Cu) - B(Ni) > 0 (~3.6 keV)
        let db = atomic_binding_mismatch_kev(zp, zd);
        assert!(db > 2.5 && db < 5.0, "dB={db}");

        // Cover interp_pq boundary branches (r < r_grid[0] and r > r_grid.last())
        let (p0, q0) = interp_pq(&[1.0, 2.0], &[10.0, 20.0], &[30.0, 40.0], 0.5);
        assert!((p0 - 10.0).abs() < 1e-15 && (q0 - 30.0).abs() < 1e-15);
        let (p1, q1) = interp_pq(&[1.0, 2.0], &[10.0, 20.0], &[30.0, 40.0], 3.0);
        assert!((p1 - 20.0).abs() < 1e-15 && (q1 - 40.0).abs() < 1e-15);
    }

    #[test]
    fn greens_identity_orthogonality_and_p32_monotonicity() {
        // Exact orthogonality: identical parent and daughter potentials yield eta_T == 0
        let zp = AtomicNumber::new(28).expect("Ni");
        let pot = MoliereScreenedPotential::new(UniformSphereNucleus::new(zp, 5.0).expect("ni"));
        let ex_zero = DiracExchangeModel::build(
            &pot,
            &pot,
            zp,
            DecayMode::BetaMinus,
            kev_to_total_w(66.945),
            8,
            ExchangeScheme::MougeotOrthogonal,
        )
        .expect("identical potentials");
        assert!((ex_zero.evaluate(kev_to_total_w(2.0)) - 1.0).abs() < 1e-14);
        assert!((ex_zero.evaluate(kev_to_total_w(50.0)) - 1.0).abs() < 1e-14);

        // 32P (E0 = 1710 keV): PCHIP interpolation must remain strictly monotonic >= 1.0
        // with zero cubic-spline ringing between 1 keV and 500 keV
        let zp_p = AtomicNumber::new(15).expect("P");
        let zd_p = AtomicNumber::new(16).expect("S");
        let ex_p = DiracExchangeModel::build(
            &MoliereScreenedPotential::new(UniformSphereNucleus::new(zp_p, 4.1).expect("p")),
            &MoliereScreenedPotential::new(UniformSphereNucleus::new(zd_p, 4.1).expect("d")),
            zp_p,
            DecayMode::BetaMinus,
            kev_to_total_w(1710.0),
            16,
            ExchangeScheme::MougeotOrthogonal,
        )
        .expect("p32");
        let mut prev_p = ex_p.evaluate(kev_to_total_w(1.0));
        assert!(prev_p > 1.02, "32P at 1 keV should be enhanced: {prev_p}");
        for &e_kev in &[5.0, 10.0, 20.0, 35.0, 50.0, 100.0, 200.0, 500.0] {
            let val = ex_p.evaluate(kev_to_total_w(e_kev));
            assert!(
                val >= 1.0,
                "32P exchange dipped below 1.0 at {e_kev} keV: {val}"
            );
            assert!(
                val <= prev_p + 1e-12,
                "32P exchange oscillated at {e_kev} keV: {val} > {prev_p}"
            );
            prev_p = val;
        }
    }
}
