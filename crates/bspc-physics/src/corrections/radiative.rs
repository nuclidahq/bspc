//! Outer radiative corrections: virtual photons and unobserved inner bremsstrahlung.

use std::f64::consts::PI;

use bspc_math::gauss_legendre_16;
use bspc_types::constants::{ELECTRON_MASS_KEV, FINE_STRUCTURE_ALPHA, PROTON_MASS_KEV};
use bspc_types::{AtomicNumber, DecayMode};

use crate::fermi::signed_z;
use crate::traits::RadiativeModel;

/// Disabled radiative correction model ($1 + \delta_R = 1$).
#[derive(Debug, Clone, Copy, Default)]
pub struct NoRadiative;

impl RadiativeModel for NoRadiative {
    fn evaluate(&self, _z_daughter: AtomicNumber, _mode: DecayMode, _w: f64, _w0: f64) -> f64 {
        1.0
    }

    fn name(&self) -> &'static str {
        "None"
    }
}

/// Evaluate Spence's dilogarithm $L(x) = \int_0^x \frac{\ln(1 - t)}{t}\,dt$ for $x \in [0, 1)$.
pub fn spence_l(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let x_clamped = x.min(1.0 - 1.0e-15);
    gauss_legendre_16(&|t| (1.0 - t).ln() / t, 0.0, x_clamped)
}

/// Sirlin (1967) universal outer radiative correction $1 + \frac{\alpha}{2\pi} g(W, W_0)$.
#[derive(Debug, Clone, Copy, Default)]
pub struct SirlinRadiativeModel;

impl RadiativeModel for SirlinRadiativeModel {
    fn evaluate(&self, _z_daughter: AtomicNumber, _mode: DecayMode, w: f64, w0: f64) -> f64 {
        let neutrino_energy = (w0 - w).max(1.0e-12);
        let momentum = (w * w - 1.0).max(1.0e-18).sqrt();
        let beta = (momentum / w).clamp(1.0e-9, 1.0 - 1.0e-15);
        let rapidity = beta.atanh();
        let rapidity_over_beta = rapidity / beta;

        let proton_mass_term = 3.0 * (PROTON_MASS_KEV / ELECTRON_MASS_KEV).ln() - 0.75;
        let bremsstrahlung_term = 4.0
            * (rapidity_over_beta - 1.0)
            * (neutrino_energy / (3.0 * w) - 1.5 + (2.0 * neutrino_energy).ln());
        let spence_term = (4.0 / beta) * spence_l(2.0 * beta / (1.0 + beta));
        let velocity_term = rapidity_over_beta
            * (2.0 * (1.0 + beta * beta) + (neutrino_energy * neutrino_energy) / (6.0 * w * w)
                - 4.0 * rapidity);

        let g = proton_mass_term + bremsstrahlung_term + spence_term + velocity_term;
        (1.0 + (FINE_STRUCTURE_ALPHA / (2.0 * PI)) * g).max(1.0e-6)
    }

    fn name(&self) -> &'static str {
        "Sirlin (1967) outer radiative"
    }
}

/// Higher-order radiative correction combining Sirlin (1967) $O(\alpha)$ with
/// Sirlin-Zucchini (1986) / Sirlin (1987) $O(Z\alpha^2)$ and Wilkinson / Hayen (2018)
/// $O(Z^2\alpha^3)$ terms.
#[derive(Debug, Clone, Copy, Default)]
pub struct SirlinHigherOrderRadiativeModel;

impl RadiativeModel for SirlinHigherOrderRadiativeModel {
    fn evaluate(&self, z_daughter: AtomicNumber, mode: DecayMode, w: f64, w0: f64) -> f64 {
        let first_order = SirlinRadiativeModel.evaluate(z_daughter, mode, w, w0);
        let z_signed = signed_z(z_daughter, mode);
        let z_abs = f64::from(z_daughter.value());
        let a = FINE_STRUCTURE_ALPHA;
        let ln_mp_me = (PROTON_MASS_KEV / ELECTRON_MASS_KEV).ln();
        let ln_2w = (2.0 * w).ln();
        // Sirlin & Zucchini (1986) / Sirlin (1987) Eq. (2) / Towner & Hardy (2008) /
        // Hayen et al. (2018) Sec. V.1.2:
        // delta_2 = +Z * alpha^2 * [ln(m_p/m_e) - (5/3)*ln(2W) + 43/18] for beta+ (z_s = -Z),
        // and opposite sign (-Z) for beta- (z_s = +Z).
        let delta_2 = -z_signed * a * a * (ln_mp_me - (5.0 / 3.0) * ln_2w + 43.0 / 18.0);
        // O(Z^2 * alpha^3): Wilkinson (1997) / Hayen et al. (2018) leading parameterization
        let delta_3 = z_abs * z_abs * a * a * a * (0.64 * ln_2w + 1.0);
        (first_order * (1.0 + delta_2 + delta_3)).max(1.0e-6)
    }

    fn name(&self) -> &'static str {
        "Sirlin (1967) + O(Za^2, Z^2a^3) higher-order radiative"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spence_function_matches_closed_form() {
        // L(0) = 0; L(0.5) = -pi^2/12 + 0.5*(ln 2)^2 ~ -0.582240526465
        assert!((spence_l(0.0)).abs() < 1e-15);
        let expected_half = -PI * PI / 12.0 + 0.5 * std::f64::consts::LN_2.powi(2);
        assert!((spence_l(0.5) - expected_half).abs() < 1e-13);
    }

    #[test]
    fn sirlin_corrections_have_the_published_size_and_sign() {
        let z = AtomicNumber::new(16).expect("S");
        assert!((NoRadiative.evaluate(z, DecayMode::BetaMinus, 1.5, 3.0) - 1.0).abs() < 1e-15);
        assert_eq!(NoRadiative.name(), "None");
        assert_eq!(SirlinRadiativeModel.name(), "Sirlin (1967) outer radiative");
        assert!(
            SirlinHigherOrderRadiativeModel
                .name()
                .contains("higher-order")
        );

        // Sirlin correction is ~1.01-1.03 at mid energy and decreases toward endpoint
        let r_low = SirlinRadiativeModel.evaluate(z, DecayMode::BetaMinus, 1.2, 4.0);
        let r_high = SirlinRadiativeModel.evaluate(z, DecayMode::BetaMinus, 3.8, 4.0);
        assert!(r_low > 1.0 && r_low < 1.1);
        assert!(r_high < r_low);

        // Superallowed 14O -> 14N (Z_d = 7, beta+, W = 3.5): Sirlin-Zucchini delta_2 ~ +0.25%
        let z7 = AtomicNumber::new(7).expect("N");
        let r_base_o14 = SirlinRadiativeModel.evaluate(z7, DecayMode::BetaPlus, 3.5, 4.54);
        let r_ho_o14 = SirlinHigherOrderRadiativeModel.evaluate(z7, DecayMode::BetaPlus, 3.5, 4.54);
        let frac_o14 = r_ho_o14 / r_base_o14 - 1.0;
        assert!(
            (frac_o14 - 0.0025).abs() < 4e-4,
            "14O delta_2+delta_3={frac_o14:.6}"
        );

        // Higher-order O(Z*alpha^2) shifts beta+ upward and beta- downward relative to O(alpha)
        let z26 = AtomicNumber::new(26).expect("Fe");
        let r_base_bp = SirlinRadiativeModel.evaluate(z26, DecayMode::BetaPlus, 4.0, 8.0);
        let r_ho_bp = SirlinHigherOrderRadiativeModel.evaluate(z26, DecayMode::BetaPlus, 4.0, 8.0);
        let r_base_bm = SirlinRadiativeModel.evaluate(z26, DecayMode::BetaMinus, 4.0, 8.0);
        let r_ho_bm = SirlinHigherOrderRadiativeModel.evaluate(z26, DecayMode::BetaMinus, 4.0, 8.0);
        assert!(r_ho_bp > r_base_bp);
        assert!(r_ho_bm < r_base_bm);
    }
}
