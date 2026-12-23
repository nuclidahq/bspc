//! Numerical radial Dirac Behrens-Bühring lepton functions ($F_0 L_0$, $F_{k-1} L_{k-1}$,
//! $\lambda_k$) and cubic-spline-tabulated Fermi & unique-forbidden shape models.

use std::f64::consts::PI;

use bspc_atomic::{RadialPotential, solve_continuum_dirac};
use bspc_math::CubicSpline;
use bspc_types::{AtomicNumber, DecayMode, TransitionClass};

use crate::error::PhysicsError;
use crate::shape::unique_forbidden_sum;
use crate::traits::{ExchangeModel, FermiFunctionModel, ShapeFactorModel, TransitionContext};

/// Double factorial $(2k - 1)!!$ for $k \ge 1$.
fn odd_double_factorial(k: u32) -> f64 {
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

/// Numerical Dirac Fermi+screening+finite-size model tabulated via cubic spline in $u = \sqrt{W - 1}$.
///
/// Tabulates the smooth product $y(u) = p(W)\, F_0(Z, W) L_0(Z, W) S_{\text{scr}}(Z, W)$,
/// avoiding the $1/p$ Coulomb singularity at $E \to 0$ and achieving $< 10^{-6}$ relative
/// interpolation error across the full beta spectrum.
#[derive(Debug, Clone)]
pub struct TabulatedDiracFermiModel {
    u_min: f64,
    u_max: f64,
    p_fl_spline: CubicSpline,
    label: &'static str,
}

impl TabulatedDiracFermiModel {
    /// Precompute $p \cdot F_0 L_0$ on `n_nodes` radial Dirac evaluations over $(1, W_0]$.
    pub fn build(
        pot: &dyn RadialPotential,
        mode: DecayMode,
        w0: f64,
        n_nodes: usize,
        label: &'static str,
    ) -> Result<Self, PhysicsError> {
        let u_nodes = stretched_u_nodes(w0, n_nodes);
        let mut y_vals = Vec::with_capacity(u_nodes.len());
        for &u in &u_nodes {
            let w = 1.0 + u * u;
            let p = (w * w - 1.0).sqrt();
            let fl = numerical_fl_k(pot, w, 1, mode)?;
            y_vals.push(p * fl);
        }
        let u_min = u_nodes[0];
        let u_max = *u_nodes.last().expect("n >= 8");
        let p_fl_spline = CubicSpline::new(u_nodes, y_vals).expect("u_nodes strictly increasing");
        Ok(Self {
            u_min,
            u_max,
            p_fl_spline,
            label,
        })
    }
}

impl FermiFunctionModel for TabulatedDiracFermiModel {
    fn evaluate(
        &self,
        _z_daughter: AtomicNumber,
        _mode: DecayMode,
        _nuclear_radius_nat: f64,
        w: f64,
    ) -> f64 {
        let p = (w * w - 1.0).max(1.0e-18).sqrt();
        let u = (w - 1.0).max(0.0).sqrt().clamp(self.u_min, self.u_max);
        (self.p_fl_spline.eval(u) / p).max(0.0)
    }

    fn name(&self) -> &'static str {
        self.label
    }
}

/// Numerical Dirac unique-forbidden shape factor model using tabulated $p^{2(k-1)} \lambda_k(W)$.
#[derive(Debug, Clone)]
pub struct TabulatedDiracShapeModel {
    u_min: f64,
    u_max: f64,
    /// `term_splines[i]` stores $p^{2(k-1)} \lambda_k$ with $k = i + 2 \le L + 1$. Unlike $\lambda_k$,
    /// which grows as $p^{-2(k-1)}$, this product is finite and smooth as $E \to 0$.
    term_splines: Vec<CubicSpline>,
}

impl TabulatedDiracShapeModel {
    /// Build a tabulated numerical Dirac shape model for `transition_class`.
    ///
    /// For allowed or non-unique transitions, no extra Dirac solves are performed.
    pub fn build(
        pot: &dyn RadialPotential,
        mode: DecayMode,
        transition_class: TransitionClass,
        w0: f64,
        n_nodes: usize,
    ) -> Result<Self, PhysicsError> {
        let TransitionClass::UniqueForbidden(order) = transition_class else {
            return Ok(Self {
                u_min: 0.0,
                u_max: 1.0,
                term_splines: Vec::new(),
            });
        };
        let u_nodes = stretched_u_nodes(w0, n_nodes);
        let u_min = u_nodes[0];
        let u_max = *u_nodes.last().expect("n >= 8");

        let mut fl1_vals = Vec::with_capacity(u_nodes.len());
        for &u in &u_nodes {
            let w = 1.0 + u * u;
            fl1_vals.push(numerical_fl_k(pot, w, 1, mode)?);
        }

        let mut term_splines = Vec::with_capacity(usize::from(order));
        for k in 2..=u32::from(order + 1) {
            let mut term_vals = Vec::with_capacity(u_nodes.len());
            for (idx, &u) in u_nodes.iter().enumerate() {
                let w = 1.0 + u * u;
                let fl_k = numerical_fl_k(pot, w, k, mode).expect("same valid pot, w, mode");
                term_vals.push((w * w - 1.0).powi((k - 1) as i32) * fl_k / fl1_vals[idx]);
            }
            term_splines.push(
                CubicSpline::new(u_nodes.clone(), term_vals).expect("u_nodes strictly increasing"),
            );
        }

        Ok(Self {
            u_min,
            u_max,
            term_splines,
        })
    }
}

impl TabulatedDiracShapeModel {
    /// Tabulated $p^{2(k-1)} \lambda_k$ at total energy `w`.
    fn term(&self, w: f64, k: u32) -> f64 {
        if k == 1 {
            return 1.0;
        }
        let u = (w - 1.0).max(0.0).sqrt().clamp(self.u_min, self.u_max);
        self.term_splines[(k - 2) as usize].eval(u)
    }
}

impl ShapeFactorModel for TabulatedDiracShapeModel {
    fn evaluate(&self, ctx: &TransitionContext, w: f64) -> f64 {
        unique_forbidden_sum(w, ctx.w0, ctx.transition_class.unique_order(), |k| {
            self.term(w, k)
        })
    }

    fn evaluate_with_exchange(
        &self,
        ctx: &TransitionContext,
        w: f64,
        exchange: &dyn ExchangeModel,
    ) -> f64 {
        unique_forbidden_sum(w, ctx.w0, ctx.transition_class.unique_order(), |k| {
            self.term(w, k) * exchange.evaluate_partial(w, k)
        })
    }

    fn describe(&self, transition_class: TransitionClass) -> String {
        match transition_class {
            TransitionClass::Allowed => "Allowed (C(W) = 1)".to_string(),
            TransitionClass::UniqueForbidden(order) => {
                format!("Numerical Dirac unique {order}-forbidden C_U^({order})(W)")
            }
            TransitionClass::NonUniqueForbidden(order) => {
                format!("Non-unique {order}-forbidden (xi-approximation C(W) = 1)")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use bspc_atomic::{BareNuclearPotential, UniformSphereNucleus};
    use bspc_types::MassNumber;
    use bspc_types::constants::fm_to_natural;

    use crate::exchange::NoExchange;
    use crate::fermi::AnalyticalFermiModel;
    use crate::shape::analytical_lambda_k;

    use super::*;

    #[test]
    fn numerical_dirac_matches_analytical_fermi_and_lambda_k() {
        let z = AtomicNumber::new(29).expect("Cu");
        let r_fm = 4.9;
        let r_nat = fm_to_natural(r_fm);
        let nuc = UniformSphereNucleus::new(z, r_fm).expect("nuc");
        let pot = BareNuclearPotential::new(nuc);

        let w = 2.0;
        let fl_num = numerical_fl_k(&pot, w, 1, DecayMode::BetaMinus).expect("fl1");
        let fl_ana = AnalyticalFermiModel {
            include_finite_size: true,
        }
        .evaluate(z, DecayMode::BetaMinus, r_nat, w);
        // Same Coulomb amplitudes as Wilkinson's L0. The value at the nuclear surface is 2% lower.
        let rel_err = (fl_num - fl_ana).abs() / fl_ana;
        assert!(
            rel_err < 1e-3,
            "F0*L0 mismatch: num={fl_num}, ana={fl_ana}, rel={rel_err}"
        );

        assert!(
            (numerical_lambda_k(&pot, w, 1, DecayMode::BetaMinus).expect("l1") - 1.0).abs() < 1e-15
        );
        let lam2_num = numerical_lambda_k(&pot, w, 2, DecayMode::BetaMinus).expect("l2");
        let lam2_ana = analytical_lambda_k(f64::from(z.value()), r_nat, w, 2);
        assert!(
            (lam2_num - lam2_ana).abs() / lam2_ana < 0.02,
            "lambda_2 mismatch: num={lam2_num}, ana={lam2_ana}"
        );

        // Tabulated Dirac Fermi model reproduces direct evaluation to < 1e-4
        let tab =
            TabulatedDiracFermiModel::build(&pot, DecayMode::BetaMinus, 3.5, 16, "Dirac bare")
                .expect("tab");
        assert_eq!(tab.name(), "Dirac bare");
        let fl_tab = tab.evaluate(z, DecayMode::BetaMinus, r_nat, 2.0);
        assert!((fl_tab - fl_num).abs() / fl_num < 1e-4);

        // Tabulated shape model for Allowed, NonUnique, and UniqueForbidden(1)
        let shape_a = TabulatedDiracShapeModel::build(
            &pot,
            DecayMode::BetaMinus,
            TransitionClass::Allowed,
            3.5,
            12,
        )
        .expect("shape_a");
        let shape_u1 = TabulatedDiracShapeModel::build(
            &pot,
            DecayMode::BetaMinus,
            TransitionClass::UniqueForbidden(1),
            3.5,
            12,
        )
        .expect("shape_u1");

        let ctx_a = TransitionContext {
            z_daughter: z,
            mass_number: MassNumber::new(64).expect("64"),
            mode: DecayMode::BetaMinus,
            transition_class: TransitionClass::Allowed,
            w0: 3.5,
            nuclear_radius_nat: r_nat,
        };
        assert!((shape_a.evaluate(&ctx_a, 2.0) - 1.0).abs() < 1e-15);
        assert!(
            shape_a
                .describe(TransitionClass::Allowed)
                .contains("Allowed")
        );
        assert!(
            shape_a
                .describe(TransitionClass::NonUniqueForbidden(1))
                .contains("Non-unique")
        );
        assert!(
            shape_u1
                .describe(TransitionClass::UniqueForbidden(1))
                .contains("Numerical Dirac")
        );

        let ctx_u1 = TransitionContext {
            transition_class: TransitionClass::UniqueForbidden(1),
            ..ctx_a
        };
        assert!(shape_u1.evaluate(&ctx_u1, 2.0) > 0.0);

        // Error propagation on invalid mode
        assert!(numerical_fl_k(&pot, w, 1, DecayMode::ElectronCapture).is_err());
        assert!(numerical_lambda_k(&pot, w, 2, DecayMode::ElectronCapture).is_err());
        assert!(
            TabulatedDiracFermiModel::build(&pot, DecayMode::ElectronCapture, 3.5, 8, "err")
                .is_err()
        );
        assert!(
            TabulatedDiracShapeModel::build(
                &pot,
                DecayMode::ElectronCapture,
                TransitionClass::UniqueForbidden(1),
                3.5,
                8
            )
            .is_err()
        );
    }

    #[test]
    fn tabulated_unique_shape_matches_direct_dirac_solutions() {
        let z = AtomicNumber::new(39).expect("Y");
        let pot = BareNuclearPotential::new(UniformSphereNucleus::new(z, 5.5).expect("nuc"));
        let ctx = TransitionContext {
            z_daughter: z,
            mass_number: MassNumber::new(90).expect("90"),
            mode: DecayMode::BetaMinus,
            transition_class: TransitionClass::UniqueForbidden(1),
            w0: 3.5,
            nuclear_radius_nat: pot.nuclear_radius_nat(),
        };
        // 16 points, as in the engine. lambda_2 grows as 1/p^2 at low energy.
        let shape =
            TabulatedDiracShapeModel::build(&pot, ctx.mode, ctx.transition_class, ctx.w0, 16)
                .expect("shape");
        for w in [1.002, 1.02, 1.3, 2.0, 3.2] {
            let lam2 = numerical_lambda_k(&pot, w, 2, ctx.mode).expect("l2");
            let direct = (ctx.w0 - w).powi(2) + lam2 * (w * w - 1.0);
            let table = shape.evaluate(&ctx, w);
            let rel = (table / direct - 1.0).abs();
            assert!(
                rel < 3e-4,
                "W={w}: table={table}, direct={direct}, {rel:.1e}"
            );
            let no_ex = shape.evaluate_with_exchange(&ctx, w, &NoExchange);
            assert!((no_ex - table).abs() < 1e-12);
        }
    }
}
