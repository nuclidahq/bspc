//! Screening of the nuclear charge by the atomic electrons.

use bspc_types::constants::FINE_STRUCTURE_ALPHA;
use bspc_types::{AtomicNumber, DecayMode};

use crate::fermi::{point_fermi_f0, signed_z};
use crate::traits::ScreeningModel;

/// Disabled screening model ($S_{\text{scr}} = 1$).
#[derive(Debug, Clone, Copy, Default)]
pub struct NoScreening;

impl ScreeningModel for NoScreening {
    fn evaluate(
        &self,
        _z_daughter: AtomicNumber,
        _mode: DecayMode,
        _nuclear_radius_nat: f64,
        _w: f64,
    ) -> f64 {
        1.0
    }

    fn name(&self) -> &'static str {
        "None"
    }
}

/// Smallest point-nucleus $F_0$ for which the screening ratio is evaluated.
const MIN_FERMI_F0: f64 = 1.0e-250;

/// Potential energy $V_0$ of the $\beta$ particle in the field of the atomic electrons (Rose 1936):
/// $V_0 = \pm 1.45 \, \alpha^2 Z_{\text{parent}}^{4/3}$, $+$ for $\beta^-$ and $-$ for $\beta^+$.
fn screening_energy_shift(z_daughter: AtomicNumber, mode: DecayMode) -> f64 {
    let (z_parent, sign) = match mode {
        DecayMode::BetaMinus => (z_daughter.value().saturating_sub(1).max(1), 1.0),
        DecayMode::BetaPlus | DecayMode::ElectronCapture => {
            (z_daughter.value().saturating_add(1), -1.0)
        }
    };
    let magnitude =
        1.45 * FINE_STRUCTURE_ALPHA * FINE_STRUCTURE_ALPHA * f64::from(z_parent).powf(4.0 / 3.0);
    sign * magnitude
}

/// Rose (1936) analytical atomic screening model via Thomas-Fermi potential shift $V_0$.
///
/// Near the nucleus, the total energy of the $\beta$ particle is $W - V_0$.
#[derive(Debug, Clone, Copy, Default)]
pub struct RoseScreeningModel;

impl ScreeningModel for RoseScreeningModel {
    fn evaluate(
        &self,
        z_daughter: AtomicNumber,
        mode: DecayMode,
        nuclear_radius_nat: f64,
        w: f64,
    ) -> f64 {
        let energy_in_nuclear_field = w - screening_energy_shift(z_daughter, mode);
        if energy_in_nuclear_field <= 1.0 + 1.0e-12 {
            return 1.0;
        }
        let z_signed = signed_z(z_daughter, mode);
        let unscreened_f0 = point_fermi_f0(z_signed, nuclear_radius_nat, w);
        // Very slow positrons: F0 underflows, so the ratio below would overflow. The product
        // F0 * S_scr is negligible there.
        if unscreened_f0 < MIN_FERMI_F0 {
            return 0.0;
        }
        let screened_f0 = point_fermi_f0(z_signed, nuclear_radius_nat, energy_in_nuclear_field);
        let momentum = (w * w - 1.0).max(1.0e-18).sqrt();
        let momentum_in_nuclear_field =
            (energy_in_nuclear_field * energy_in_nuclear_field - 1.0).sqrt();
        ((momentum_in_nuclear_field * energy_in_nuclear_field) / (momentum * w))
            * (screened_f0 / unscreened_f0)
    }

    fn name(&self) -> &'static str {
        "Rose (1936) analytical screening"
    }
}

#[cfg(test)]
mod tests {
    use bspc_types::constants::fm_to_natural;

    use super::*;

    #[test]
    fn screening_models_behave_physically() {
        let z = AtomicNumber::new(39).expect("Y");
        let r = fm_to_natural(5.0);

        assert!((NoScreening.evaluate(z, DecayMode::BetaMinus, r, 1.5) - 1.0).abs() < 1e-15);
        assert_eq!(NoScreening.name(), "None");
        assert_eq!(
            RoseScreeningModel.name(),
            "Rose (1936) analytical screening"
        );

        // For beta-, screening slightly reduces spectrum at low E (and clamps cleanly when W <= 1+V0)
        let s_bm_mid = RoseScreeningModel.evaluate(z, DecayMode::BetaMinus, r, 1.5);
        assert!((s_bm_mid - 1.0).abs() < 0.05);
        let s_bm_tiny = RoseScreeningModel.evaluate(z, DecayMode::BetaMinus, r, 1.0 + 1e-6);
        assert!((s_bm_tiny - 1.0).abs() < 1e-15);

        // For beta+, screening enhances low-E positrons
        let s_bp_low = RoseScreeningModel.evaluate(z, DecayMode::BetaPlus, r, 1.05);
        assert!(s_bp_low > 1.0);
    }
}
