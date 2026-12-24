//! Relativistic point-nucleus Fermi function $F_0(Z, W)$, generalized Coulomb functions
//! $F_{k-1}(Z, W)$, and analytical finite nuclear size correction $L_0(Z, W)$.

use std::f64::consts::PI;

use bspc_math::{ln_factorial, ln_gamma_mod_sq, ln_gamma_real};
use bspc_types::constants::FINE_STRUCTURE_ALPHA;
use bspc_types::{AtomicNumber, DecayMode};

use crate::traits::{CoulombRatioModel, FermiFunctionModel, TransitionContext};

/// Signed daughter charge $Z_s = +Z_d$ for $\beta^-$ and $-Z_d$ for $\beta^+$.
#[inline]
pub const fn signed_z(z_daughter: AtomicNumber, mode: DecayMode) -> f64 {
    match mode {
        DecayMode::BetaMinus => z_daughter.as_f64(),
        DecayMode::BetaPlus | DecayMode::ElectronCapture => -z_daughter.as_f64(),
    }
}

/// Evaluate the generalized point-nucleus relativistic Fermi function $F_{k-1}(Z, W)$ ($k \ge 1$).
///
/// Normalized so that $\lim_{Z \to 0} F_{k-1}(Z, W) = 1$ for every $k \ge 1$:
/// $$F_{k-1}(Z, W) = \left[\frac{(2k)!}{(k-1)!}\right]^2 (2 p R)^{2(\gamma_k - k)} e^{\pi y}
///   \frac{|\Gamma(\gamma_k + i y)|^2}{\Gamma(2\gamma_k + 1)^2}$$
pub fn generalized_fermi_f(z_signed: f64, nuclear_radius_nat: f64, w: f64, k: u32) -> f64 {
    let p = (w * w - 1.0).max(1.0e-18).sqrt();
    let az = FINE_STRUCTURE_ALPHA * z_signed;
    let kf = f64::from(k);
    let gamma_k = (kf * kf - az * az).max(1.0e-12).sqrt();
    let sommerfeld_parameter = az * w / p;

    let ln_normalization = 2.0 * (ln_factorial(2 * k) - ln_factorial(k - 1));
    let ln_radius_factor = 2.0 * (gamma_k - kf) * (2.0 * p * nuclear_radius_nat).ln();
    let ln_gamma_denominator = 2.0 * ln_gamma_real(2.0 * gamma_k + 1.0).expect("2*gamma_k + 1 > 0");
    let ln_gamma_numerator = ln_gamma_mod_sq(gamma_k, sommerfeld_parameter);

    (ln_normalization + ln_radius_factor + PI * sommerfeld_parameter + ln_gamma_numerator
        - ln_gamma_denominator)
        .exp()
}

/// Evaluate the standard point-nucleus relativistic Fermi function $F_0(Z, W) \equiv F_{k=1}(Z, W)$.
#[inline]
pub fn point_fermi_f0(z_signed: f64, nuclear_radius_nat: f64, w: f64) -> f64 {
    generalized_fermi_f(z_signed, nuclear_radius_nat, w, 1)
}

/// Evaluate the analytical finite nuclear size correction $L_0(Z, W)$ (Wilkinson 1990 / Hayen et al. 2018).
///
/// Accounts for the finite uniformly-charged nuclear radius $R$ in the Coulomb amplitudes
/// $\alpha_{\mp 1}$, which are the leading coefficients of the radial wavefunctions at the origin.
pub fn finite_size_l0(z_signed: f64, nuclear_radius_nat: f64, w: f64) -> f64 {
    let az = FINE_STRUCTURE_ALPHA * z_signed;
    let gamma = (1.0 - az * az).max(1.0e-12).sqrt();
    let denom = 2.0 * gamma - 1.0;

    let charge_term = (13.0 / 60.0) * az * az;
    let energy_term = -w * nuclear_radius_nat * az * (41.0 - 26.0 * gamma) / (15.0 * denom);
    let inverse_energy_term =
        -az * nuclear_radius_nat * gamma * (17.0 - 2.0 * gamma) / (30.0 * w * denom);
    (1.0 + charge_term + energy_term + inverse_energy_term).max(1.0e-6)
}

/// Evaluate the analytical Coulomb ratio $\lambda_k(Z, W) = F_{k-1}(Z, W) / F_0(Z, W)$ ($k \ge 1$).
///
/// This is for a point nucleus. For a finite nucleus, use [`crate::numerical_lambda_k`].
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

/// Analytical electron model: $F_0(Z, W)$ with optional finite nuclear size $L_0(Z, W)$, and the
/// point-nucleus Coulomb ratios $\lambda_k$.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnalyticalFermiModel {
    /// Whether to include the analytical finite nuclear size correction $L_0(Z, W)$.
    pub include_finite_size: bool,
}

impl FermiFunctionModel for AnalyticalFermiModel {
    fn evaluate(
        &self,
        z_daughter: AtomicNumber,
        mode: DecayMode,
        nuclear_radius_nat: f64,
        w: f64,
    ) -> f64 {
        let zs = signed_z(z_daughter, mode);
        let f0 = point_fermi_f0(zs, nuclear_radius_nat, w);
        if self.include_finite_size {
            f0 * finite_size_l0(zs, nuclear_radius_nat, w)
        } else {
            f0
        }
    }

    fn name(&self) -> &'static str {
        if self.include_finite_size {
            "Analytical F0 * L0 (Wilkinson/Hayen)"
        } else {
            "Point-nucleus F0"
        }
    }
}

impl CoulombRatioModel for AnalyticalFermiModel {
    fn momentum_term(&self, ctx: &TransitionContext, w: f64, k: u32) -> f64 {
        let zs = signed_z(ctx.z_daughter, ctx.mode);
        let p_sq = (w * w - 1.0).max(0.0);
        p_sq.powi(k as i32 - 1) * analytical_lambda_k(zs, ctx.nuclear_radius_nat, w, k)
    }
}

#[cfg(test)]
mod tests {
    use bspc_types::constants::fm_to_natural;

    use super::*;

    #[test]
    fn generalized_fermi_converges_to_unity_as_z_approaches_zero() {
        let r = fm_to_natural(4.0);
        for k in 1..=4 {
            let f = generalized_fermi_f(0.0, r, 2.0, k);
            assert!((f - 1.0).abs() < 1e-13, "k={k}: f={f}");
        }
        assert!((finite_size_l0(0.0, r, 2.0) - 1.0).abs() < 1e-15);
    }

    #[test]
    fn fermi_enhances_beta_minus_and_suppresses_beta_plus() {
        let z = AtomicNumber::new(39).expect("Y");
        let r = fm_to_natural(5.5);
        let w = 1.5;

        let model_l0 = AnalyticalFermiModel {
            include_finite_size: true,
        };
        let model_pt = AnalyticalFermiModel {
            include_finite_size: false,
        };
        assert_eq!(model_l0.name(), "Analytical F0 * L0 (Wilkinson/Hayen)");
        assert_eq!(model_pt.name(), "Point-nucleus F0");

        let f_bm = model_l0.evaluate(z, DecayMode::BetaMinus, r, w);
        let f_bp = model_l0.evaluate(z, DecayMode::BetaPlus, r, w);
        let f_bm_pt = model_pt.evaluate(z, DecayMode::BetaMinus, r, w);
        assert!(f_bm > 2.0);
        assert!(f_bp < 0.5);
        // Finite size L0 introduces a small O(1%) correction relative to point-nucleus F0
        assert!((f_bm / f_bm_pt - 1.0).abs() < 0.05);
        assert!((f_bm - f_bm_pt).abs() > 1e-4);

        // High-Z, ultra-low energy (Z=95, E=1 eV => y ~ 350): log-space avoids Gamma underflow
        let w_1ev = bspc_types::constants::kev_to_total_w(1.0e-3);
        let f_extreme = point_fermi_f0(95.0, fm_to_natural(7.0), w_1ev);
        assert!(
            f_extreme.is_finite() && f_extreme > 1.0e3,
            "f_extreme={f_extreme}"
        );
    }
}
