//! Numerical radial Dirac Behrens-Bühring lepton functions ($F_0 L_0$, $F_{k-1} L_{k-1}$,
//! $\lambda_k$) and a cubic-spline table of them.

use std::f64::consts::PI;

use bspc_atomic::{RadialPotential, solve_continuum_dirac};
use bspc_math::CubicSpline;
use bspc_types::constants::{ELECTRON_MASS_KEV, FINE_STRUCTURE_ALPHA};
use bspc_types::{AtomicNumber, DecayMode};

use crate::error::{PhysicsError, require_positive_energy};
use crate::traits::{CoulombRatioModel, FermiFunctionModel, TransitionContext};

/// Double factorial $(2k - 1)!!$ for $k \ge 1$.
pub(crate) fn odd_double_factorial(k: u32) -> f64 {
    let mut acc = 1.0;
    for j in 1..k {
        acc *= f64::from(2 * j + 1);
    }
    acc
}

/// Evaluate exact Behrens-Bühring $F_{k-1}(Z, W) L_{k-1}(Z, W)$ from the Coulomb amplitudes
/// $\alpha_{\pm k}$ of the numerical continuum Dirac wavefunctions with $|\kappa| = k \ge 1$.
///
/// The amplitudes are the leading coefficients at the origin (Behrens & Bühring 1982), so
/// $F_0 L_0 = (\alpha_{-1}^2 + \alpha_{+1}^2) / 2p^2$. This is the convention of the published $L_0$
/// (Wilkinson 1990) and of BetaShape. With per-unit-energy asymptotic normalization, a free
/// particle has $P_{-k}^2 + Q_{+k}^2 \to \frac{2 p W r^2}{\pi} \frac{(p r)^{2(k-1)}}{[(2k-1)!!]^2}$,
/// so $F_{k-1} L_{k-1} \to 1$ in the $Z \to 0$ limit.
pub fn numerical_fl_k(
    pot: &dyn RadialPotential,
    w: f64,
    k: u32,
    mode: DecayMode,
) -> Result<f64, PhysicsError> {
    let k_i32 = i32::try_from(k).expect("k fits in i32");
    let wf_neg = solve_continuum_dirac(pot, w, -k_i32, mode)?;
    let wf_pos = solve_continuum_dirac(pot, w, k_i32, mode).expect("same valid pot, w, mode");

    let p = (w * w - 1.0).sqrt();
    let amp_sq = wf_neg.amplitude.powi(2) + wf_pos.amplitude.powi(2);
    let df = odd_double_factorial(k);
    Ok(PI * df * df / (2.0 * p * w * p.powi(2 * (k_i32 - 1))) * amp_sq)
}

/// Evaluate the exact numerical Behrens-Bühring Coulomb ratio $\lambda_k(W) = (F_{k-1} L_{k-1}) / (F_0 L_0)$.
pub fn numerical_lambda_k(
    pot: &dyn RadialPotential,
    w: f64,
    k: u32,
    mode: DecayMode,
) -> Result<f64, PhysicsError> {
    if k <= 1 {
        return Ok(1.0);
    }
    let fl_1 = numerical_fl_k(pot, w, 1, mode)?;
    let fl_k = numerical_fl_k(pot, w, k, mode).expect("same valid pot, w, mode");
    Ok(fl_k / fl_1)
}

/// Stretched kinetic-momentum coordinate grid $u_i = \sqrt{W_i - 1}$ over $(1, W_0]$.
pub(crate) fn stretched_u_nodes(w0: f64, n_nodes: usize) -> Vec<f64> {
    let u_max = (w0 - 1.0).sqrt();
    let u_min = u_max * 2.0e-2;
    let n = n_nodes.max(8);
    let mut nodes = Vec::with_capacity(n);
    for i in 0..n {
        let frac = i as f64 / (n - 1) as f64;
        nodes.push(u_min + (u_max - u_min) * frac);
    }
    nodes
}

/// Scale $s = p^2 + (\alpha Z W)^2$ of $p^2 \lambda_2$ at total energy `w`.
fn coulomb_scale(alpha_z: f64, w: f64) -> f64 {
    w * w - 1.0 + (alpha_z * w).powi(2)
}

/// Numerical Dirac electron model, tabulated with cubic splines in $u = \sqrt{W - 1}$.
///
/// One set of Dirac solutions gives both the Fermi function (with finite nuclear size and
/// screening) and the Coulomb ratios. The table stores $p\,F_0 L_0$, which is finite and smooth as
/// $E \to 0$, and the slowly varying quotient $p^{2(k-1)} \lambda_k / s^{k-1}$ with
/// $s = p^2 + (\alpha Z W)^2$, which is the energy dependence of a point charge for $k = 2$.
#[derive(Debug, Clone)]
pub struct TabulatedDiracModel {
    u_min: f64,
    u_max: f64,
    /// $\alpha Z$ of the nucleus.
    alpha_z: f64,
    p_fl_spline: CubicSpline,
    /// `ratio_splines[i]` stores $p^{2(k-1)} \lambda_k / s^{k-1}$ with $k = i + 2$.
    ratio_splines: Vec<CubicSpline>,
    label: &'static str,
}

impl TabulatedDiracModel {
    /// Tabulate the partial waves $k = 1 \dots$ `max_partial_wave` at `n_nodes` energies
    /// (at least 8) over $(1, W_0]$.
    ///
    /// # Errors
    ///
    /// Returns an error when $W_0 \le 1$ or `mode` is not a $\beta^\pm$ decay.
    pub fn build(
        pot: &dyn RadialPotential,
        mode: DecayMode,
        w0: f64,
        max_partial_wave: u32,
        n_nodes: usize,
        label: &'static str,
    ) -> Result<Self, PhysicsError> {
        require_positive_energy((w0 - 1.0) * ELECTRON_MASS_KEV)?;
        let u_nodes = stretched_u_nodes(w0, n_nodes);
        let u_min = u_nodes[0];
        let u_max = u_nodes[u_nodes.len() - 1];
        let energies: Vec<f64> = u_nodes.iter().map(|u| 1.0 + u * u).collect();
        let fl_values = |k: u32| -> Result<Vec<f64>, PhysicsError> {
            energies
                .iter()
                .map(|&w| numerical_fl_k(pot, w, k, mode))
                .collect()
        };
        let spline = |y: Vec<f64>| CubicSpline::new(u_nodes.clone(), y).expect("increasing nodes");
        let p_sq = |w: f64| w * w - 1.0;
        let alpha_z = FINE_STRUCTURE_ALPHA * pot.z_origin();

        let fl_1 = fl_values(1)?;
        let p_fl = energies
            .iter()
            .zip(&fl_1)
            .map(|(&w, fl)| p_sq(w).sqrt() * fl);
        let p_fl_spline = spline(p_fl.collect());
        let ratio_splines = (2..=max_partial_wave)
            .map(|k| {
                let fl_k = fl_values(k).expect("same potential, energies and mode as k = 1");
                let quotients = energies.iter().zip(fl_k.iter().zip(&fl_1));
                let reduced = quotients.map(|(&w, (fl_k, fl_1))| {
                    (p_sq(w) / coulomb_scale(alpha_z, w)).powi(k as i32 - 1) * fl_k / fl_1
                });
                spline(reduced.collect())
            })
            .collect();
        Ok(Self {
            u_min,
            u_max,
            alpha_z,
            p_fl_spline,
            ratio_splines,
            label,
        })
    }

    /// Table coordinate of the total energy `w`, limited to the tabulated range.
    fn coordinate(&self, w: f64) -> f64 {
        (w - 1.0).max(0.0).sqrt().clamp(self.u_min, self.u_max)
    }
}

impl FermiFunctionModel for TabulatedDiracModel {
    fn evaluate(
        &self,
        _z_daughter: AtomicNumber,
        _mode: DecayMode,
        _nuclear_radius_nat: f64,
        w: f64,
    ) -> f64 {
        let p = (w * w - 1.0).max(1.0e-18).sqrt();
        (self.p_fl_spline.eval(self.coordinate(w)) / p).max(0.0)
    }

    fn name(&self) -> &'static str {
        self.label
    }
}

impl CoulombRatioModel for TabulatedDiracModel {
    /// # Panics
    ///
    /// Panics when `k` is larger than the `max_partial_wave` of the table.
    fn momentum_term(&self, _ctx: &TransitionContext, w: f64, k: u32) -> f64 {
        if k <= 1 {
            return 1.0;
        }
        let reduced = self.ratio_splines[k as usize - 2].eval(self.coordinate(w));
        reduced * coulomb_scale(self.alpha_z, w).powi(k as i32 - 1)
    }
}

#[cfg(test)]
mod tests {
    use bspc_atomic::{BareNuclearPotential, UniformSphereNucleus};
    use bspc_types::constants::{fm_to_natural, kev_to_total_w};
    use bspc_types::{MassNumber, TransitionClass};

    use crate::fermi::{AnalyticalFermiModel, analytical_lambda_k};

    use super::*;

    #[test]
    fn numerical_dirac_matches_analytical_fermi_and_lambda_k() {
        let z = AtomicNumber::new(29).expect("Cu");
        let r_fm = 4.9;
        let r_nat = fm_to_natural(r_fm);
        let pot = BareNuclearPotential::new(UniformSphereNucleus::new(z, r_fm).expect("nuc"));
        let mode = DecayMode::BetaMinus;

        let w = 2.0;
        let fl_num = numerical_fl_k(&pot, w, 1, mode).expect("fl1");
        let fl_ana = AnalyticalFermiModel {
            include_finite_size: true,
        }
        .evaluate(z, mode, r_nat, w);
        // Same Coulomb amplitudes as Wilkinson's L0. The value at the nuclear surface is 2% lower.
        let rel_err = (fl_num - fl_ana).abs() / fl_ana;
        assert!(
            rel_err < 1e-3,
            "F0*L0 mismatch: num={fl_num}, ana={fl_ana}, rel={rel_err}"
        );

        assert!((numerical_lambda_k(&pot, w, 1, mode).expect("l1") - 1.0).abs() < 1e-15);
        let lam2_num = numerical_lambda_k(&pot, w, 2, mode).expect("l2");
        let lam2_ana = analytical_lambda_k(f64::from(z.value()), r_nat, w, 2);
        assert!(
            (lam2_num - lam2_ana).abs() / lam2_ana < 0.02,
            "lambda_2 mismatch: num={lam2_num}, ana={lam2_ana}"
        );
        assert!(numerical_fl_k(&pot, w, 1, DecayMode::ElectronCapture).is_err());
        assert!(numerical_lambda_k(&pot, w, 2, DecayMode::ElectronCapture).is_err());
    }

    #[test]
    fn lambda_2_matches_an_independent_dirac_solution() {
        // Reference: Runge-Kutta integration (SciPy DOP853) for a uniformly charged sphere without
        // screening, with the amplitude from the average over eight periods.
        let references = [
            (40, 4.27, 45.57, 1.203_65),
            (40, 4.27, 2164.6, 0.931_64),
            (82, 5.48, 15.27, 2.992_91),
            (82, 5.48, 725.2, 0.662_45),
        ];
        for (z, rms_fm, kinetic_kev, expected) in references {
            let z = AtomicNumber::new(z).expect("z");
            let radius_fm = (5.0_f64 / 3.0).sqrt() * rms_fm;
            let nucleus = UniformSphereNucleus::new(z, radius_fm).expect("nucleus");
            let pot = BareNuclearPotential::new(nucleus);
            let w = kev_to_total_w(kinetic_kev);
            let lambda_2 = numerical_lambda_k(&pot, w, 2, DecayMode::BetaMinus).expect("lambda_2");
            let error = (lambda_2 / expected - 1.0).abs();
            assert!(
                error < 2e-4,
                "{z:?} {kinetic_kev} keV: {lambda_2} vs {expected}"
            );
        }
    }

    #[test]
    fn table_matches_direct_dirac_solutions() {
        let z = AtomicNumber::new(39).expect("Y");
        let pot = BareNuclearPotential::new(UniformSphereNucleus::new(z, 5.5).expect("nuc"));
        let ctx = TransitionContext {
            z_daughter: z,
            mass_number: MassNumber::new(90).expect("90"),
            mode: DecayMode::BetaMinus,
            transition_class: TransitionClass::UniqueForbidden(2),
            w0: 3.5,
            nuclear_radius_nat: pot.nuclear_radius_nat(),
        };
        // 20 points, as in the engine
        let table =
            TabulatedDiracModel::build(&pot, ctx.mode, ctx.w0, 3, 20, "Dirac bare").expect("table");
        assert_eq!(table.name(), "Dirac bare");
        for w in [1.002, 1.02, 1.3, 2.0, 3.2] {
            let fl = numerical_fl_k(&pot, w, 1, ctx.mode).expect("fl1");
            let fl_table = table.evaluate(z, ctx.mode, ctx.nuclear_radius_nat, w);
            let rel = (fl_table / fl - 1.0).abs();
            assert!(rel < 5e-4, "W={w}: F0 L0 off by {rel:.1e}");
            assert!((table.momentum_term(&ctx, w, 1) - 1.0).abs() < 1e-15);
            // Error of each term relative to its share q^2 + p^2 lambda_2 of the shape factor
            let q_sq = (ctx.w0 - w).powi(2);
            for k in [2, 3] {
                let lam = numerical_lambda_k(&pot, w, k, ctx.mode).expect("lambda_k");
                let direct = (w * w - 1.0).powi(k as i32 - 1) * lam;
                let err = (table.momentum_term(&ctx, w, k) - direct).abs();
                let limit = 1e-5 * (q_sq.powi(k as i32 - 1) + direct);
                assert!(err < limit, "W={w}, k={k}: {err:.1e} > {limit:.1e}");
            }
        }
    }

    #[test]
    fn table_rejects_an_invalid_endpoint_or_mode() {
        let z = AtomicNumber::new(29).expect("Cu");
        let pot = BareNuclearPotential::new(UniformSphereNucleus::new(z, 4.9).expect("nuc"));
        for w0 in [1.0, 0.9, f64::NAN] {
            let table = TabulatedDiracModel::build(&pot, DecayMode::BetaMinus, w0, 1, 8, "bad");
            assert!(matches!(table, Err(PhysicsError::InvalidEndpoint(_))));
        }
        assert!(
            TabulatedDiracModel::build(&pot, DecayMode::ElectronCapture, 3.5, 2, 8, "bad").is_err()
        );
    }
}
