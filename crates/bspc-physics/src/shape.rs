//! Nuclear shape factors $C(W)$: allowed, unique $L$-th forbidden, $\xi$-approximation, and
//! measured or microscopic non-unique forbidden shapes.

use bspc_math::ln_factorial;
use bspc_nuclear::ShapeFactorEntry;
use bspc_types::TransitionClass;
use bspc_types::constants::total_w_to_kev;

use crate::fermi::signed_z;
use crate::traits::{ShapeFactorModel, TransitionContext};

/// Coefficient $\frac{(2L + 1)!}{(2k - 1)!\,(2(L + 1 - k) + 1)!}$ of the partial wave $k$
/// ($1 \le k \le L + 1$) in the unique $L$-th forbidden shape factor.
pub(crate) fn unique_coefficient(order: u8, k: u32) -> f64 {
    let l = u32::from(order);
    let neutrino_order = 2 * (l + 1 - k) + 1;
    (ln_factorial(2 * l + 1) - ln_factorial(2 * k - 1) - ln_factorial(neutrino_order)).exp()
}

/// Evaluate the exact unique $L$-th forbidden shape factor $C_U^{(L)}(W)$.
///
/// $$C_U^{(L)}(W) = (2L + 1)! \sum_{k=1}^{L+1}
///   \frac{q^{2(L+1-k)}}{(2k - 1)!\,\bigl(2(L + 1 - k) + 1\bigr)!}\, t_k$$
///
/// `electron_term(k)` gives $t_k = p^{2(k-1)} \lambda_k$, optionally with the exchange correction
/// $1 + \eta_k$. Without exchange, the result is $1$ for $L=0$, $q^2 + \lambda_2 p^2$ for $L=1$,
/// $q^4 + \frac{10}{3}\lambda_2 p^2 q^2 + \lambda_3 p^4$ for $L=2$, and
/// $q^6 + 7\lambda_2 p^2 q^4 + 7\lambda_3 p^4 q^2 + \lambda_4 p^6$ for $L=3$.
pub fn unique_forbidden_shape(
    w: f64,
    w0: f64,
    order: u8,
    electron_term: impl Fn(u32) -> f64,
) -> f64 {
    let l = u32::from(order);
    let q_sq = (w0 - w).max(0.0).powi(2);
    (1..=(l + 1))
        .map(|k| unique_coefficient(order, k) * q_sq.powi((l + 1 - k) as i32) * electron_term(k))
        .sum()
}

/// Shape factors that need no nuclear matrix elements: $C(W) = 1$ for allowed transitions, the
/// exact unique $L$-th forbidden shape, and the $\xi$-approximation $C(W) = 1$ for non-unique ones.
#[derive(Debug, Clone, Copy, Default)]
pub struct StandardShapeModel;

impl ShapeFactorModel for StandardShapeModel {
    fn max_partial_wave(&self, transition_class: TransitionClass) -> u32 {
        u32::from(transition_class.unique_order()) + 1
    }

    fn evaluate(&self, ctx: &TransitionContext, w: f64, electron_term: &dyn Fn(u32) -> f64) -> f64 {
        let order = ctx.transition_class.unique_order();
        unique_forbidden_shape(w, ctx.w0, order, electron_term)
    }

    fn warning(&self, ctx: &TransitionContext) -> Option<(&'static str, String)> {
        matches!(ctx.transition_class, TransitionClass::NonUniqueForbidden(_)).then(|| {
            (
                "SHAPE_XI_APPROXIMATION",
                "Non-unique forbidden transition evaluated with analytical xi-approximation \
                 (C(W)=1)"
                    .to_string(),
            )
        })
    }

    fn describe(&self, transition_class: TransitionClass) -> String {
        match transition_class {
            TransitionClass::Allowed => "Allowed C(W) = 1".to_string(),
            TransitionClass::UniqueForbidden(l) => {
                format!("Exact unique {l}-th forbidden C_U^{l}(W)")
            }
            TransitionClass::NonUniqueForbidden(l) => {
                format!("Xi-approximation C(W) = 1 for non-unique {l}-th forbidden")
            }
        }
    }
}

/// A measured shape factor that covers less of the energy range than this gives a warning.
const MIN_MEASURED_FRACTION: f64 = 0.5;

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
    fn max_partial_wave(&self, _transition_class: TransitionClass) -> u32 {
        self.entry.param.max_partial_wave()
    }

    fn evaluate(&self, ctx: &TransitionContext, w: f64, electron_term: &dyn Fn(u32) -> f64) -> f64 {
        // The entry is written for lambda_1 = 1, so the k = 1 term is a common factor.
        let first = electron_term(1);
        let p_sq = w * w - 1.0;
        let lambda = |k: u32| electron_term(k) / (first * p_sq.powi(k as i32 - 1));
        let zs = signed_z(ctx.z_daughter, ctx.mode);
        first
            * self
                .entry
                .param
                .evaluate(zs, ctx.nuclear_radius_nat, w, ctx.w0, &lambda)
    }

    fn warning(&self, ctx: &TransitionContext) -> Option<(&'static str, String)> {
        self.entry
            .measured_fraction(total_w_to_kev(ctx.w0))
            .filter(|&fraction| fraction < MIN_MEASURED_FRACTION)
            .map(|fraction| {
                (
                    "SHAPE_EXTRAPOLATED",
                    format!(
                        "The measured shape factor covers only {:.0}% of the energy range",
                        100.0 * fraction
                    ),
                )
            })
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
        let (w, w0) = (2.0_f64, 3.5_f64);
        let p2 = w * w - 1.0;
        let q2 = (w0 - w).powi(2);
        let shape = |order| unique_forbidden_shape(w, w0, order, |k| p2.powi(k as i32 - 1));

        assert!((shape(0) - 1.0).abs() < 1e-14);
        assert!((shape(1) - (q2 + p2)).abs() < 1e-13);
        let c2 = q2 * q2 + (10.0 / 3.0) * p2 * q2 + p2 * p2;
        assert!((shape(2) - c2).abs() < 1e-12);
        let c3 = q2.powi(3) + 7.0 * p2 * q2 * q2 + 7.0 * p2 * p2 * q2 + p2.powi(3);
        assert!((shape(3) - c3).abs() < 1e-11);
    }

    fn context(transition_class: TransitionClass) -> TransitionContext {
        TransitionContext {
            z_daughter: AtomicNumber::new(39).expect("Y"),
            mass_number: MassNumber::new(90).expect("90"),
            mode: DecayMode::BetaMinus,
            transition_class,
            w0: 2.07,
            nuclear_radius_nat: fm_to_natural(5.5),
        }
    }

    #[test]
    fn standard_model_covers_all_transition_classes() {
        let model = StandardShapeModel;
        let w = 1.5_f64;
        let term = |k: u32| 0.9 * (w * w - 1.0).powi(k as i32 - 1);

        let allowed = TransitionClass::Allowed;
        assert!((model.evaluate(&context(allowed), w, &term) - 0.9).abs() < 1e-15);
        assert_eq!(model.max_partial_wave(allowed), 1);
        assert!(model.describe(allowed).contains("Allowed"));
        assert!(model.warning(&context(allowed)).is_none());

        let unique = TransitionClass::UniqueForbidden(1);
        let ctx = context(unique);
        let expected = 0.9 * ((ctx.w0 - w).powi(2) + w * w - 1.0);
        assert!((model.evaluate(&ctx, w, &term) - expected).abs() < 1e-12);
        assert_eq!(model.max_partial_wave(unique), 2);
        assert!(model.describe(unique).contains("unique 1"));
        assert!(model.warning(&ctx).is_none());

        let non_unique = TransitionClass::NonUniqueForbidden(1);
        assert!((model.evaluate(&context(non_unique), w, &term) - 0.9).abs() < 1e-15);
        assert_eq!(model.max_partial_wave(non_unique), 1);
        assert!(model.describe(non_unique).contains("Xi-approximation"));
        let (code, _) = model.warning(&context(non_unique)).expect("warning");
        assert_eq!(code, "SHAPE_XI_APPROXIMATION");
    }

    #[test]
    fn measured_shape_applies_each_partial_wave_term() {
        let class = TransitionClass::NonUniqueForbidden(2);
        let entry = ShapeFactorEntry {
            parent_z: 55,
            parent_a: 137,
            daughter_level_kev: 0.0,
            reference: "Measured".to_string(),
            param: bspc_nuclear::ShapeFactorParam::SecondNonUnique {
                c0: 2.0,
                c1: 3.0,
                constant: 0.0,
            },
            measured_range_kev: None,
            published_mean: None,
            note: None,
        };
        let model = CustomNuclearShapeModel::new(entry.clone());
        assert_eq!(model.max_partial_wave(class), 2);
        assert_eq!(model.describe(class), "Measured");

        // C = 2 q^2 (1 + eta_1) + 3 p^2 lambda_2 (1 + eta_2)
        let ctx = context(class);
        let c = model.evaluate(&ctx, 1.5, &|k| if k == 1 { 1.1 } else { 1.7 });
        let expected = 2.0 * (ctx.w0 - 1.5).powi(2) * 1.1 + 3.0 * 1.7;
        assert!((c - expected).abs() < 1e-12);

        // The endpoint is 547 keV: a range of 200 keV is less than half of it, 400 keV is not.
        let warning = |measured_range_kev| {
            CustomNuclearShapeModel::new(ShapeFactorEntry {
                measured_range_kev,
                ..entry.clone()
            })
            .warning(&ctx)
        };
        assert!(warning(None).is_none());
        assert!(warning(Some((100.0, 500.0))).is_none());
        let (code, message) = warning(Some((100.0, 300.0))).expect("warning");
        assert_eq!(code, "SHAPE_EXTRAPOLATED");
        assert!(message.contains("37%"), "{message}");
    }
}
