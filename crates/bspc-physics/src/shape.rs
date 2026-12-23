//! Analytical nuclear shape factors $C(W)$ for allowed, unique $L$-th forbidden,
//! and $\xi$-approximation non-unique forbidden beta transitions.

use bspc_math::ln_factorial;
use bspc_nuclear::ShapeFactorEntry;
use bspc_types::TransitionClass;

use crate::fermi::{generalized_fermi_f, point_fermi_f0, signed_z};
use crate::traits::{ShapeFactorModel, TransitionContext};

/// Evaluate the analytical Coulomb ratio $\lambda_k(Z, W) = F_{k-1}(Z, W) / F_0(Z, W)$ ($k \ge 1$).
///
/// By definition $\lambda_1 \equiv 1$ and $\lim_{Z \to 0} \lambda_k(Z, W) = 1$ for all $k \ge 1$.
#[inline]
pub fn analytical_lambda_k(z_signed: f64, nuclear_radius_nat: f64, w: f64, k: u32) -> f64 {
    if k <= 1 {
        return 1.0;
    }
    let f_km1 = generalized_fermi_f(z_signed, nuclear_radius_nat, w, k);
    let f0 = point_fermi_f0(z_signed, nuclear_radius_nat, w);
    f_km1 / f0
}

/// Evaluate the exact unique $L$-th forbidden shape factor $C_U^{(L)}(W)$.
///
/// $$C_U^{(L)}(W) = (2L + 1)! \sum_{k=1}^{L+1} \lambda_k(Z, W)
///   \frac{p^{2(k-1)} q^{2(L+1-k)}}{(2k - 1)!\,\bigl(2(L + 1 - k) + 1\bigr)!}$$
///
/// Reduces to $1$ for $L=0$, $q^2 + \lambda_2 p^2$ for $L=1$,
/// $q^4 + \frac{10}{3}\lambda_2 p^2 q^2 + \lambda_3 p^4$ for $L=2$, and
/// $q^6 + 7\lambda_2 p^2 q^4 + 7\lambda_3 p^4 q^2 + \lambda_4 p^6$ for $L=3$.
pub fn unique_forbidden_shape(
    z_signed: f64,
    nuclear_radius_nat: f64,
    w: f64,
    w0: f64,
    order: u8,
) -> f64 {
    let l = u32::from(order);
    let p_sq = (w * w - 1.0).max(0.0);
    let q_sq = (w0 - w).max(0.0).powi(2);
    let ln_num = ln_factorial(2 * l + 1);

    let mut sum = 0.0;
    for k in 1..=(l + 1) {
        let m = l + 1 - k;
        let coeff = (ln_num - ln_factorial(2 * k - 1) - ln_factorial(2 * m + 1)).exp();
        let lam_k = analytical_lambda_k(z_signed, nuclear_radius_nat, w, k);
        sum += coeff * lam_k * p_sq.powi((k - 1) as i32) * q_sq.powi(m as i32);
    }
    sum
}

/// Analytical shape-factor model supporting allowed, exact unique $L$-th forbidden,
/// and $\xi$-approximation for non-unique forbidden transitions.
#[derive(Debug, Clone, Copy, Default)]
pub struct AnalyticalShapeModel;

impl ShapeFactorModel for AnalyticalShapeModel {
    fn evaluate(&self, ctx: &TransitionContext, w: f64) -> f64 {
        let zs = signed_z(ctx.z_daughter, ctx.mode);
        match ctx.transition_class {
            TransitionClass::Allowed | TransitionClass::NonUniqueForbidden(_) => 1.0,
            TransitionClass::UniqueForbidden(order) => {
                unique_forbidden_shape(zs, ctx.nuclear_radius_nat, w, ctx.w0, order)
            }
        }
    }

    fn describe(&self, transition_class: TransitionClass) -> String {
        match transition_class {
            TransitionClass::Allowed => "Allowed C(W) = 1".to_string(),
            TransitionClass::UniqueForbidden(l) => {
                format!("Analytical unique {l}-th forbidden C_U^{l}(W)")
            }
            TransitionClass::NonUniqueForbidden(l) => {
                format!("Xi-approximation C(W) = 1 for non-unique {l}-th forbidden")
            }
        }
    }
}

/// Nuclear shape-factor model backed by an experimental or microscopic `ShapeFactorEntry`.
#[derive(Debug, Clone)]
pub struct CustomNuclearShapeModel {
    entry: ShapeFactorEntry,
}

impl CustomNuclearShapeModel {
    /// Wrap a curated experimental or many-body `ShapeFactorEntry`.
    pub const fn new(entry: ShapeFactorEntry) -> Self {
        Self { entry }
    }
}

impl ShapeFactorModel for CustomNuclearShapeModel {
    fn evaluate(&self, ctx: &TransitionContext, w: f64) -> f64 {
        let zs = signed_z(ctx.z_daughter, ctx.mode);
        let lam2 = analytical_lambda_k(zs, ctx.nuclear_radius_nat, w, 2);
        let lam3 = analytical_lambda_k(zs, ctx.nuclear_radius_nat, w, 3);
        self.entry
            .param
            .evaluate(zs, ctx.nuclear_radius_nat, w, ctx.w0, lam2, lam3)
    }

    fn describe(&self, _transition_class: TransitionClass) -> String {
        self.entry.reference.clone()
    }
}

#[cfg(test)]
mod tests {
    use bspc_types::constants::fm_to_natural;
    use bspc_types::{AtomicNumber, DecayMode, MassNumber};

    use super::*;

    #[test]
    fn unique_forbidden_matches_closed_form_identities_at_z_zero() {
        let r = fm_to_natural(4.0);
        let w = 2.0_f64;
        let w0 = 3.5_f64;
        let p2 = w * w - 1.0;
        let q2 = (w0 - w).powi(2);

        // L=0 -> 1
        assert!((unique_forbidden_shape(0.0, r, w, w0, 0) - 1.0).abs() < 1e-14);
        // L=1 -> q^2 + p^2
        assert!((unique_forbidden_shape(0.0, r, w, w0, 1) - (q2 + p2)).abs() < 1e-13);
        // L=2 -> q^4 + (10/3) p^2 q^2 + p^4
        let c2 = q2 * q2 + (10.0 / 3.0) * p2 * q2 + p2 * p2;
        assert!((unique_forbidden_shape(0.0, r, w, w0, 2) - c2).abs() < 1e-12);
        // L=3 -> q^6 + 7 p^2 q^4 + 7 p^4 q^2 + p^6
        let c3 = q2.powi(3) + 7.0 * p2 * q2 * q2 + 7.0 * p2 * p2 * q2 + p2.powi(3);
        assert!((unique_forbidden_shape(0.0, r, w, w0, 3) - c3).abs() < 1e-11);
    }

    #[test]
    fn analytical_shape_model_covers_all_transition_classes() {
        let model = AnalyticalShapeModel;
        let mut ctx = TransitionContext {
            z_daughter: AtomicNumber::new(39).expect("Y"),
            mass_number: MassNumber::new(90).expect("90"),
            mode: DecayMode::BetaMinus,
            transition_class: TransitionClass::Allowed,
            w0: 2.07,
            nuclear_radius_nat: fm_to_natural(5.5),
        };
        assert!((model.evaluate(&ctx, 1.5) - 1.0).abs() < 1e-15);
        assert!(model.describe(ctx.transition_class).contains("Allowed"));

        ctx.transition_class = TransitionClass::UniqueForbidden(1);
        let c1u = model.evaluate(&ctx, 1.5);
        assert!(c1u > 0.0);
        assert!(model.describe(ctx.transition_class).contains("unique 1"));

        ctx.transition_class = TransitionClass::NonUniqueForbidden(1);
        assert!((model.evaluate(&ctx, 1.5) - 1.0).abs() < 1e-15);
        assert!(
            model
                .describe(ctx.transition_class)
                .contains("Xi-approximation")
        );

        let custom = CustomNuclearShapeModel::new(ShapeFactorEntry {
            parent_z: 83,
            parent_a: 210,
            daughter_level_kev: 0.0,
            reference: "Daniel (1968)".to_string(),
            param: bspc_nuclear::ShapeFactorParam::Polynomial {
                a: -0.453,
                b: 0.0,
                c: 0.056,
                d: 0.0,
            },
        });
        assert!(custom.evaluate(&ctx, 1.5) > 0.0);
        assert_eq!(custom.describe(ctx.transition_class), "Daniel (1968)");
    }
}
