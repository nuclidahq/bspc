//! Atomic exchange correction $1 + \eta_T(W)$ for $\beta^-$ decay and atomic binding mismatch.
//!
//! Implements both Harston-Pyper (1992) / Mougeot (2014) orthogonalized overlap and
//! Nitescu et al. (2023) Löwdin non-orthogonal overlap schemes.

use bspc_atomic::{
    BoundWavefunction, ContinuumWavefunction, RadialPotential, electronic_configuration,
    solve_bound_dirac, solve_continuum_dirac_to_radius,
};
use bspc_math::CubicSpline;
use bspc_types::constants::ELECTRON_MASS_KEV;
use bspc_types::{AtomicNumber, DecayMode};

use crate::error::{PhysicsError, require_positive_energy};
use crate::traits::ExchangeModel;

/// Disabled atomic exchange model ($1 + \eta_T(W) = 1$).
#[derive(Debug, Clone, Copy, Default)]
pub struct NoExchange;

impl ExchangeModel for NoExchange {
    fn evaluate(&self, _w: f64, _k: u32) -> f64 {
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

/// Bound-bound radial Dirac overlap $\int (P_a P_b + Q_a Q_b)\,dr$.
///
/// `b` is interpolated with cubic splines in $\ln r$ onto the grid of `a`, and the product is
/// integrated with Simpson's rule (the same method as the exchange overlaps).
pub(crate) fn bound_overlap(a: &BoundWavefunction, b: &BoundWavefunction) -> f64 {
    SplinedOrbital::new(b.clone()).overlap_with(&a.r_grid, &a.p_grid, &a.q_grid, None)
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

/// Lowest tabulated kinetic energy $W - 1$ for $\eta_T$ (about 5 eV).
const ETA_MIN_KINETIC: f64 = 1.0e-5;

/// Maximum continuum phase $p\,r$ (radians) integrated for one overlap. Beyond it the integrand
/// is a fast oscillation times a smooth bound tail, so a smooth taper ends the integral with an
/// error that falls off faster than any power of $p$ times the taper width.
const MAX_OVERLAP_PHASE: f64 = 800.0;

/// Fraction of the integration range used by the cosine-squared taper when the range is cut.
const TAPER_FRACTION: f64 = 0.25;

/// Relative amplitude below which a bound orbital tail is treated as zero when choosing how far
/// the continuum solution must extend.
const TAIL_AMPLITUDE_CUTOFF: f64 = 1.0e-8;

/// Composite Simpson rule on a non-uniform grid (trapezoid on a final odd interval).
fn integrate_simpson_nonuniform(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    let mut acc = 0.0;
    let mut i = 0;
    while i + 2 < n {
        let h0 = x[i + 1] - x[i];
        let h1 = x[i + 2] - x[i + 1];
        let hs = h0 + h1;
        acc += hs / 6.0
            * ((2.0 - h1 / h0) * y[i]
                + hs.powi(2) / (h0 * h1) * y[i + 1]
                + (2.0 - h0 / h1) * y[i + 2]);
        i += 2;
    }
    if i + 1 < n {
        acc += 0.5 * (x[i + 1] - x[i]) * (y[i] + y[i + 1]);
    }
    acc
}

/// Bound orbital with natural cubic-spline interpolants of $P$ and $Q$ in $t = \ln r$.
///
/// Bound orbitals are smooth on their logarithmic grid, so a spline in $\ln r$ can be evaluated
/// on the much finer, oscillation-resolving continuum grid without aliasing.
struct SplinedOrbital {
    wf: BoundWavefunction,
    r_min: f64,
    r_max: f64,
    p_spline: CubicSpline,
    q_spline: CubicSpline,
    /// Radius beyond which $|P| + |Q|$ is below `TAIL_AMPLITUDE_CUTOFF` of its peak.
    r_extent: f64,
}

impl SplinedOrbital {
    fn new(wf: BoundWavefunction) -> Self {
        let t: Vec<f64> = wf.r_grid.iter().map(|r| r.ln()).collect();
        let p_spline = CubicSpline::new(t.clone(), wf.p_grid.clone()).expect("bound grid valid");
        let q_spline = CubicSpline::new(t, wf.q_grid.clone()).expect("bound grid valid");
        let amp = |i: usize| wf.p_grid[i].abs() + wf.q_grid[i].abs();
        let peak = (0..wf.r_grid.len()).map(amp).fold(0.0, f64::max);
        let last_sig = (0..wf.r_grid.len())
            .rev()
            .find(|&i| amp(i) > TAIL_AMPLITUDE_CUTOFF * peak)
            .expect("normalized orbital has a peak");
        let r_extent = wf.r_grid[(last_sig + 1).min(wf.r_grid.len() - 1)];
        Self {
            r_min: wf.r_grid[0],
            r_max: *wf.r_grid.last().expect("non-empty"),
            p_spline,
            q_spline,
            r_extent,
            wf,
        }
    }

    /// Interpolated $(P(r), Q(r))$, taken as zero outside the solved grid.
    fn eval(&self, r: f64) -> (f64, f64) {
        if r < self.r_min || r > self.r_max {
            return (0.0, 0.0);
        }
        let t = r.ln();
        (self.p_spline.eval(t), self.q_spline.eval(t))
    }

    /// Overlap $\int w(r) (P_a P + Q_a Q)\,dr$ of this orbital with `(p_a, q_a)` sampled on `r_a`.
    ///
    /// `taper = Some((r_start, r_end))` applies $w(r) = \cos^2$ from 1 at `r_start` to 0 at
    /// `r_end`; `None` uses $w = 1$.
    fn overlap_with(
        &self,
        r_a: &[f64],
        p_a: &[f64],
        q_a: &[f64],
        taper: Option<(f64, f64)>,
    ) -> f64 {
        let integrand: Vec<f64> = r_a
            .iter()
            .zip(p_a.iter().zip(q_a.iter()))
            .map(|(&r, (&pa, &qa))| {
                let (pb, qb) = self.eval(r);
                (pa * pb + qa * qb) * taper_weight(r, taper)
            })
            .collect();
        integrate_simpson_nonuniform(r_a, &integrand)
    }
}

/// Cosine-squared taper weight (1 before `r_start`, 0 after `r_end`).
fn taper_weight(r: f64, taper: Option<(f64, f64)>) -> f64 {
    match taper {
        Some((r_start, r_end)) if r > r_start => {
            if r >= r_end {
                0.0
            } else {
                let x = (r - r_start) / (r_end - r_start);
                (0.5 * std::f64::consts::PI * x).cos().powi(2)
            }
        }
        _ => 1.0,
    }
}

/// Logarithmic kinetic-energy nodes $s_i = \ln(W_i - 1)$ over $[\max(10^{-4}(W_0 - 1), 5\,\text{eV}), W_0 - 1]$.
///
/// $\eta_T$ rises steeply as $E \to 0$ but is smooth in $\ln E$.
fn log_energy_nodes(w0: f64, n_nodes: usize) -> Vec<f64> {
    let s_max = (w0 - 1.0).ln();
    let s_min = ((w0 - 1.0) * 1.0e-4)
        .max(ETA_MIN_KINETIC)
        .ln()
        .min(s_max - 1.0);
    let n = n_nodes.max(8);
    (0..n)
        .map(|i| s_min + (s_max - s_min) * i as f64 / (n - 1) as f64)
        .collect()
}

/// Potential difference $V(r) - V'(r)$ (parent minus daughter) on the continuum grid.
fn potential_difference_on(
    cont: &ContinuumWavefunction,
    parent_pot: &dyn RadialPotential,
    daughter_pot: &dyn RadialPotential,
) -> Vec<f64> {
    cont.r_grid
        .iter()
        .map(|&r| parent_pot.potential_electron(r) - daughter_pot.potential_electron(r))
        .collect()
}

/// How the continuum-parent overlap $\langle E'|n\rangle$ is evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OverlapMethod {
    /// Dirac Green's identity (Harston & Pyper 1992; Mougeot & Bisch 2014). Because
    /// $H' \psi'_E = W \psi'_E$ and $H \psi_n = W_n \psi_n$, with $H - H' = V - V'$:
    /// $$\langle E'|n\rangle = -\frac{1}{W - W_n}\int (V(r) - V'(r))(P'_E P_n + Q'_E Q_n)\,dr.$$
    /// The small overlap is computed directly, not as a difference of two large integrals.
    GreensIdentity,
    /// Direct quadrature with the numerical daughter-bound components projected out.
    /// Kept as an independent cross-check of the Green's identity in the tests.
    #[cfg_attr(not(test), allow(dead_code))]
    DirectProjected,
}

struct BoundChannel {
    /// Occupied parent orbitals $|n\kappa\rangle$ and their fractional occupancy.
    parents: Vec<(SplinedOrbital, f64)>,
    /// Daughter orbitals $|n\kappa\rangle'$ with the same quantum numbers.
    daughters: Vec<SplinedOrbital>,
    /// $S_{mn} = \langle m' | n \rangle$ (daughter $m$, parent $n$).
    s_mat: Vec<Vec<f64>>,
    s_inv: Option<Vec<Vec<f64>>>,
    /// Radius the continuum must reach so that no bound-orbital overlap is truncated.
    r_extent: f64,
}

impl BoundChannel {
    fn build(
        parent_pot: &dyn RadialPotential,
        daughter_pot: &dyn RadialPotential,
        z_parent: AtomicNumber,
        kappa: i32,
        scheme: ExchangeScheme,
    ) -> Self {
        let mut parents = Vec::new();
        let mut daughters = Vec::new();
        for sub in electronic_configuration(z_parent) {
            if sub.kappa == kappa {
                let wf_p =
                    solve_bound_dirac(parent_pot, sub.n, kappa).expect("valid bound orbital");
                let wf_d =
                    solve_bound_dirac(daughter_pot, sub.n, kappa).expect("valid daughter orbital");
                let occ_frac = f64::from(sub.electrons) / f64::from(2 * kappa.abs());
                parents.push((SplinedOrbital::new(wf_p), occ_frac));
                daughters.push(SplinedOrbital::new(wf_d));
            }
        }

        let n = parents.len();
        let mut s_mat = vec![vec![0.0; n]; n];
        for (m, d) in daughters.iter().enumerate() {
            for (k, (p, _)) in parents.iter().enumerate() {
                s_mat[m][k] = p.overlap_with(&d.wf.r_grid, &d.wf.p_grid, &d.wf.q_grid, None);
            }
        }
        let s_inv = (scheme == ExchangeScheme::LowdinNonOrthogonal && n > 0)
            .then(|| invert_overlap_matrix(&s_mat));
        let r_extent = parents
            .iter()
            .map(|(o, _)| o.r_extent)
            .chain(daughters.iter().map(|o| o.r_extent))
            .fold(0.0, f64::max);

        Self {
            parents,
            daughters,
            s_mat,
            s_inv,
            r_extent,
        }
    }

    /// Outer radius of the overlap integrals and the taper used when the phase cap cuts the range.
    fn integration_range(&self, p_mom: f64) -> (f64, Option<(f64, f64)>) {
        let r_phase = MAX_OVERLAP_PHASE / p_mom;
        if self.r_extent > r_phase {
            (r_phase, Some(((1.0 - TAPER_FRACTION) * r_phase, r_phase)))
        } else {
            (self.r_extent, None)
        }
    }

    /// Solve the daughter continuum $(W, \kappa)$ far enough for this channel and return
    /// $T_\kappa(W)$ with the continuum wavefunction.
    fn amplitude_at(
        &self,
        parent_pot: &dyn RadialPotential,
        daughter_pot: &dyn RadialPotential,
        w: f64,
        p_mom: f64,
        kappa: i32,
    ) -> (f64, ContinuumWavefunction) {
        let (r_int, taper) = self.integration_range(p_mom);
        let wf =
            solve_continuum_dirac_to_radius(daughter_pot, w, kappa, DecayMode::BetaMinus, r_int)
                .expect("valid continuum w > 1");
        let t = self.eval_t(
            &wf,
            taper,
            OverlapMethod::GreensIdentity,
            &potential_difference_on(&wf, parent_pot, daughter_pot),
        );
        (t, wf)
    }

    /// Exchange amplitude $T_\kappa(W)$ (Harston & Pyper 1992; Nitescu & Šimkovic 2024, Eqs. 27-28):
    /// $$T = -\sum_n \frac{\langle E'|n\rangle\, \alpha'_n}{\langle n'|n\rangle\, \alpha'_E}$$
    /// with the Coulomb amplitudes $\alpha$ of the bound and continuum states. The bound amplitude
    /// is the daughter orbital's, because the $\beta$ electron is created in the daughter atom.
    /// `method` selects how the overlaps $\langle E'|n\rangle$ are evaluated (see
    /// [`OverlapMethod`]). `dv` is $V - V'$ on the continuum grid and is used only by the Green's
    /// identity.
    fn eval_t(
        &self,
        cont: &ContinuumWavefunction,
        taper: Option<(f64, f64)>,
        method: OverlapMethod,
        dv: &[f64],
    ) -> f64 {
        if self.parents.is_empty() {
            return 0.0;
        }
        let (r_c, p_c, q_c) = (&cont.r_grid, &cont.p_grid, &cont.q_grid);
        let ov_p: Vec<f64> = match method {
            OverlapMethod::GreensIdentity => {
                let dvp: Vec<f64> = dv.iter().zip(p_c).map(|(d, p)| d * p).collect();
                let dvq: Vec<f64> = dv.iter().zip(q_c).map(|(d, q)| d * q).collect();
                self.parents
                    .iter()
                    .map(|(o, _)| {
                        -o.overlap_with(r_c, &dvp, &dvq, taper) / (cont.energy_w - o.wf.energy_w)
                    })
                    .collect()
            }
            OverlapMethod::DirectProjected => {
                let ov_d: Vec<f64> = self
                    .daughters
                    .iter()
                    .map(|o| o.overlap_with(r_c, p_c, q_c, taper))
                    .collect();
                self.parents
                    .iter()
                    .enumerate()
                    .map(|(k, (o, _))| {
                        let raw = o.overlap_with(r_c, p_c, q_c, taper);
                        let spurious: f64 = ov_d
                            .iter()
                            .enumerate()
                            .map(|(m, &od)| od * self.s_mat[m][k])
                            .sum();
                        raw - spurious
                    })
                    .collect()
            }
        };

        let mut t_sum = 0.0;
        for (i, (_, occ_frac)) in self.parents.iter().enumerate() {
            let amp = self.s_inv.as_ref().map_or_else(
                || ov_p[i] / self.s_mat[i][i],
                |s_inv| {
                    ov_p.iter()
                        .enumerate()
                        .map(|(j, &ov)| ov * s_inv[j][i])
                        .sum()
                },
            );
            t_sum += -occ_frac * amp * self.daughters[i].wf.amplitude / cont.amplitude;
        }
        t_sum
    }
}

/// Exchange scheme and tabulation settings of a [`DiracExchangeModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExchangeSettings {
    /// Overlap formalism.
    pub scheme: ExchangeScheme,
    /// Number of kinetic-energy points in each table (at least 8 are used).
    pub n_nodes: usize,
    /// Highest electron partial wave $k$ that gets a table.
    pub max_partial_wave: u32,
}

/// Tabulated relativistic Dirac atomic exchange model $1 + \eta_k(W)$ for $\beta^-$ decay.
#[derive(Debug, Clone)]
pub struct DiracExchangeModel {
    scheme: ExchangeScheme,
    s_min: f64,
    s_max: f64,
    /// `eta_splines[k - 1]` stores $\eta_k$. It is `None` when no $|\kappa| = k$ orbital is occupied.
    eta_splines: Vec<Option<CubicSpline>>,
}

impl DiracExchangeModel {
    /// Precompute $1 + \eta_k(W)$ on logarithmic kinetic-energy points over $(1, W_0]$.
    ///
    /// An electron with $|\kappa| = k$ exchanges only with atomic electrons of the same $\kappa$
    /// (Mougeot 2023, *Appl. Radiat. Isot.* 201, 111018; Haselschwardt et al. 2020,
    /// arXiv:2007.13686, Eqs. 13-16). For $\beta^+$ decay, atomic exchange is zero and no
    /// bound-state solves are performed.
    ///
    /// # Errors
    ///
    /// Returns an error when $W_0 \le 1$.
    pub fn build(
        parent_pot: &dyn RadialPotential,
        daughter_pot: &dyn RadialPotential,
        z_parent: AtomicNumber,
        mode: DecayMode,
        w0: f64,
        settings: ExchangeSettings,
    ) -> Result<Self, PhysicsError> {
        require_positive_energy((w0 - 1.0) * ELECTRON_MASS_KEV)?;
        let s_nodes = log_energy_nodes(w0, settings.n_nodes);
        let eta_splines = if mode == DecayMode::BetaMinus {
            (1..=settings.max_partial_wave)
                .map(|k| {
                    tabulate_eta(
                        (parent_pot, daughter_pot),
                        z_parent,
                        k,
                        settings.scheme,
                        &s_nodes,
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        Ok(Self {
            scheme: settings.scheme,
            s_min: s_nodes[0],
            s_max: s_nodes[s_nodes.len() - 1],
            eta_splines,
        })
    }
}

/// Tabulate $\eta_k = \sum_{\kappa = \pm k} \alpha_\kappa^2 (2 T_\kappa + T_\kappa^2) /
/// (\alpha_{-k}^2 + \alpha_{+k}^2)$, or return `None` when no $|\kappa| = k$ orbital is occupied.
fn tabulate_eta(
    (parent_pot, daughter_pot): (&dyn RadialPotential, &dyn RadialPotential),
    z_parent: AtomicNumber,
    k: u32,
    scheme: ExchangeScheme,
    s_nodes: &[f64],
) -> Option<CubicSpline> {
    let kappas = [-(k as i32), k as i32];
    let channels =
        kappas.map(|kappa| BoundChannel::build(parent_pot, daughter_pot, z_parent, kappa, scheme));
    if channels.iter().all(|c| c.parents.is_empty()) {
        return None;
    }
    let eta_vals = s_nodes
        .iter()
        .map(|&s| {
            let w = 1.0 + s.exp();
            let p_mom = (w * w - 1.0).sqrt();
            let (mut weighted, mut total) = (0.0, 0.0);
            for (channel, kappa) in channels.iter().zip(kappas) {
                let (t, wf) = channel.amplitude_at(parent_pot, daughter_pot, w, p_mom, kappa);
                let alpha_sq = wf.amplitude * wf.amplitude;
                weighted += alpha_sq * (2.0 * t + t * t);
                total += alpha_sq;
            }
            weighted / total
        })
        .collect();
    Some(CubicSpline::new(s_nodes.to_vec(), eta_vals).expect("s_nodes strictly increasing"))
}

impl ExchangeModel for DiracExchangeModel {
    fn evaluate(&self, w: f64, k: u32) -> f64 {
        let table = (k as usize)
            .checked_sub(1)
            .and_then(|i| self.eta_splines.get(i));
        let Some(Some(spline)) = table else {
            return 1.0;
        };
        let s = (w - 1.0)
            .max(ETA_MIN_KINETIC)
            .ln()
            .clamp(self.s_min, self.s_max);
        (1.0 + spline.eval(s)).max(1.0e-6)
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

    const fn settings(
        n_nodes: usize,
        scheme: ExchangeScheme,
        max_partial_wave: u32,
    ) -> ExchangeSettings {
        ExchangeSettings {
            scheme,
            n_nodes,
            max_partial_wave,
        }
    }

    #[test]
    fn mougeot_and_lowdin_exchange_enhance_low_energy_beta_minus() {
        assert!((NoExchange.evaluate(1.5, 1) - 1.0).abs() < 1e-15);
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
            settings(12, ExchangeScheme::MougeotOrthogonal, 1),
        )
        .expect("exchange");
        assert!(ex_m.name().contains("Mougeot"));

        let ex_l = DiracExchangeModel::build(
            &p_pot,
            &d_pot,
            zp,
            DecayMode::BetaMinus,
            w0,
            settings(12, ExchangeScheme::LowdinNonOrthogonal, 1),
        )
        .expect("exchange");
        assert!(ex_l.name().contains("Lowdin"));

        // At E = 2 keV, 63Ni exchange enhances the beta spectrum (1 + eta_T > 1.05)
        let w_low = kev_to_total_w(2.0);
        let w_high = kev_to_total_w(50.0);
        let f_low_m = ex_m.evaluate(w_low, 1);
        let f_high_m = ex_m.evaluate(w_high, 1);
        assert!(f_low_m > 1.05 && f_low_m < 1.5, "f_low_m={f_low_m}");
        assert!(f_high_m < f_low_m && f_high_m > 0.99, "f_high_m={f_high_m}");

        let f_low_l = ex_l.evaluate(w_low, 1);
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
            settings(10, ExchangeScheme::MougeotOrthogonal, 1),
        )
        .expect("exchange");
        assert!(ex_h3.evaluate(kev_to_total_w(0.05), 1) > 1.0);

        // BetaPlus returns 1.0 with no bound solves
        let ex_bp = DiracExchangeModel::build(
            &p_pot,
            &d_pot,
            zp,
            DecayMode::BetaPlus,
            2.0,
            settings(8, ExchangeScheme::MougeotOrthogonal, 1),
        )
        .expect("exchange");
        assert!((ex_bp.evaluate(1.5, 1) - 1.0).abs() < 1e-15);

        let no_endpoint = settings(8, ExchangeScheme::MougeotOrthogonal, 1);
        let bad =
            DiracExchangeModel::build(&p_pot, &d_pot, zp, DecayMode::BetaMinus, 1.0, no_endpoint);
        assert!(matches!(bad, Err(PhysicsError::InvalidEndpoint(_))));

        // Atomic binding mismatch: B(Cu) - B(Ni) > 0 (~3.6 keV)
        let db = atomic_binding_mismatch_kev(zp, zd);
        assert!(db > 2.5 && db < 5.0, "dB={db}");
    }

    #[test]
    fn ni63_exchange_is_smooth_decreasing_and_node_converged() {
        let zp = AtomicNumber::new(28).expect("Ni");
        let zd = AtomicNumber::new(29).expect("Cu");
        let p_pot = MoliereScreenedPotential::new(UniformSphereNucleus::new(zp, 5.0).expect("p"));
        let d_pot = MoliereScreenedPotential::new(UniformSphereNucleus::new(zd, 5.0).expect("d"));
        let w0 = kev_to_total_w(66.945);

        // Exchange is a smooth, decreasing enhancement for 63Ni and is converged in node count
        let ex_fine = DiracExchangeModel::build(
            &p_pot,
            &d_pot,
            zp,
            DecayMode::BetaMinus,
            w0,
            settings(48, ExchangeScheme::MougeotOrthogonal, 1),
        )
        .expect("exchange");
        let ex_24 = DiracExchangeModel::build(
            &p_pot,
            &d_pot,
            zp,
            DecayMode::BetaMinus,
            w0,
            settings(24, ExchangeScheme::MougeotOrthogonal, 1),
        )
        .expect("exchange");
        let mut prev = f64::INFINITY;
        for i in 0..60 {
            let e_kev = 0.2 * (60.0_f64 / 0.2).powf(f64::from(i) / 59.0);
            let w = kev_to_total_w(e_kev);
            let f = ex_fine.evaluate(w, 1);
            assert!(
                f < prev && f > 1.0,
                "eta not decreasing at {e_kev} keV: {f}"
            );
            prev = f;
            let diff = (ex_24.evaluate(w, 1) - f).abs();
            assert!(diff < 2.0e-4, "24-node table off by {diff} at {e_kev} keV");
        }
    }

    #[test]
    fn unique_exchange_uses_the_orbitals_of_each_partial_wave() {
        let build = |z: u8, r_fm: f64, n_nodes: usize| {
            let zp = AtomicNumber::new(z).expect("zp");
            let zd = AtomicNumber::new(z + 1).expect("zd");
            let p = MoliereScreenedPotential::new(UniformSphereNucleus::new(zp, r_fm).expect("p"));
            let d = MoliereScreenedPotential::new(UniformSphereNucleus::new(zd, r_fm).expect("d"));
            let set = settings(n_nodes, ExchangeScheme::MougeotOrthogonal, 2);
            DiracExchangeModel::build(&p, &d, zp, DecayMode::BetaMinus, kev_to_total_w(687.0), set)
                .expect("exchange")
        };
        // 85Kr: 2p3/2, 3p3/2, 3d3/2 and 4p3/2 are occupied, so the k = 2 wave has its own correction
        let kr = build(36, 5.4, 24);
        let w = kev_to_total_w(2.0);
        let (eta1, eta2) = (kr.evaluate(w, 1), kr.evaluate(w, 2));
        assert!(
            eta2 > 1.0 && eta2 < 1.5 && (eta2 - eta1).abs() > 1e-3,
            "{eta1} {eta2}"
        );
        // Partial waves start at k = 1, and no table was built for k = 3
        for k in [0, 3] {
            assert!((kr.evaluate(w, k) - 1.0).abs() < 1e-15);
        }
        // Converged in the number of points
        let fine = build(36, 5.4, 48);
        for e_kev in [0.5, 2.0, 10.0, 100.0, 600.0] {
            let w = kev_to_total_w(e_kev);
            let diff = (kr.evaluate(w, 2) - fine.evaluate(w, 2)).abs();
            assert!(
                diff < 1.0e-3,
                "24-node k = 2 table off by {diff} at {e_kev} keV"
            );
        }
        // Carbon has no p3/2 or d3/2 electrons
        assert!((build(6, 3.0, 8).evaluate(w, 2) - 1.0).abs() < 1e-15);
        assert!((NoExchange.evaluate(w, 2) - 1.0).abs() < 1e-15);
    }

    #[test]
    fn greens_identity_matches_projected_direct_overlap() {
        // Two independent overlap evaluations must give the same exchange amplitude
        for (z, a_r, e0) in [(28u8, 5.0, 66.945), (82, 7.1, 63.5)] {
            let zp = AtomicNumber::new(z).expect("zp");
            let zd = AtomicNumber::new(z + 1).expect("zd");
            let p_pot =
                MoliereScreenedPotential::new(UniformSphereNucleus::new(zp, a_r).expect("p"));
            let d_pot =
                MoliereScreenedPotential::new(UniformSphereNucleus::new(zd, a_r).expect("d"));
            for (kappa, scheme) in [
                (-1, ExchangeScheme::MougeotOrthogonal),
                (1, ExchangeScheme::LowdinNonOrthogonal),
                (-2, ExchangeScheme::MougeotOrthogonal),
                (2, ExchangeScheme::LowdinNonOrthogonal),
            ] {
                let chan = BoundChannel::build(&p_pot, &d_pot, zp, kappa, scheme);
                for e_kev in [0.3, 2.0, 10.0, e0, 1500.0] {
                    let w = kev_to_total_w(e_kev);
                    let p_mom = (w * w - 1.0).sqrt();
                    let (t_green, wf) = chan.amplitude_at(&p_pot, &d_pot, w, p_mom, kappa);
                    let dv = potential_difference_on(&wf, &p_pot, &d_pot);
                    let taper = chan.integration_range(p_mom).1;
                    let t_direct = chan.eval_t(&wf, taper, OverlapMethod::DirectProjected, &dv);
                    assert!(
                        (t_green - t_direct).abs() < 2.0e-4 * t_green.abs() + 1.0e-7,
                        "Z={z} kappa={kappa} E={e_kev} keV: {t_green} vs {t_direct}"
                    );
                }
            }
        }
    }

    #[test]
    fn exchange_numerical_helpers() {
        // Non-uniform Simpson is exact for quadratics (even interval count)
        let x = [0.0, 1.0, 2.5];
        let y: Vec<f64> = x.iter().map(|v| v * v).collect();
        assert!((integrate_simpson_nonuniform(&x, &y) - 2.5_f64.powi(3) / 3.0).abs() < 1e-12);
        // Odd interval count closes with a trapezoid (exact for linear integrands)
        let x = [0.0, 0.5, 1.75, 3.0];
        assert!((integrate_simpson_nonuniform(&x, &x) - 4.5).abs() < 1e-12);

        // Taper weight
        assert!((taper_weight(5.0, None) - 1.0).abs() < 1e-15);
        assert!((taper_weight(1.0, Some((2.0, 4.0))) - 1.0).abs() < 1e-15);
        assert!((taper_weight(3.0, Some((2.0, 4.0))) - 0.5).abs() < 1e-12);
        assert!(taper_weight(4.0, Some((2.0, 4.0))).abs() < 1e-15);

        // Log nodes: 5 eV floor for low endpoints, 1e-4 * E0 otherwise
        let nodes = log_energy_nodes(1.01, 8);
        assert_eq!(nodes.len(), 8);
        assert!((nodes[0] - ETA_MIN_KINETIC.ln()).abs() < 1e-12);
        assert!((nodes[7] - 0.01_f64.ln()).abs() < 1e-12);
        let nodes = log_energy_nodes(3.0, 4);
        assert_eq!(nodes.len(), 8);
        assert!((nodes[0] - 2.0e-4_f64.ln()).abs() < 1e-12);

        // Splined orbital: zero outside its grid; spline reproduces the knots
        let zp = AtomicNumber::new(6).expect("C");
        let pot = MoliereScreenedPotential::new(UniformSphereNucleus::new(zp, 3.0).expect("p"));
        let orb = SplinedOrbital::new(solve_bound_dirac(&pot, 1, -1).expect("1s"));
        assert_eq!(orb.eval(orb.r_min * 0.5), (0.0, 0.0));
        assert_eq!(orb.eval(orb.r_max * 2.0), (0.0, 0.0));
        let k = orb.wf.r_grid.len() / 2;
        let (pk, qk) = orb.eval(orb.wf.r_grid[k]);
        assert!((pk - orb.wf.p_grid[k]).abs() < 1e-10 && (qk - orb.wf.q_grid[k]).abs() < 1e-10);
        assert!(orb.r_extent > orb.r_min && orb.r_extent <= orb.r_max);
        // Self-overlap of a normalized orbital is 1
        let norm = orb.overlap_with(&orb.wf.r_grid, &orb.wf.p_grid, &orb.wf.q_grid, None);
        assert!((norm - 1.0).abs() < 1e-4, "norm={norm}");
    }
}
