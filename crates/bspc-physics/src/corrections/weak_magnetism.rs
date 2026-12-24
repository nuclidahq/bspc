//! Weak magnetism: interference of the axial current with the magnetic part of the vector current.

use bspc_types::DecayMode;
use bspc_types::constants::{
    AXIAL_VECTOR_RATIO, ELECTRON_MASS_KEV, NEUTRON_MASS_KEV, PROTON_MASS_KEV,
};

/// Impulse-approximation CVC weak-magnetism ratio $b / (A c) = (\mu_p - \mu_n) / g_A \approx 3.69$
/// for a pure spin-flip Gamow-Teller transition (Holstein 1974; Hayen et al. 2018).
pub const CVC_WEAK_MAGNETISM_RATIO: f64 = 4.705_890_07 / AXIAL_VECTOR_RATIO;

/// Average nucleon mass $(m_p + m_n)/2$ in units of $m_e c^2$.
pub const NUCLEON_MASS_ME: f64 =
    f64::midpoint(PROTON_MASS_KEV, NEUTRON_MASS_KEV) / ELECTRON_MASS_KEV;

/// Leading-order weak-magnetism spectral shape correction $C_{\text{WM}}(W)$ for an allowed
/// Gamow-Teller transition.
///
/// Follows Holstein (1974) and Hayen et al. (2018, *Rev. Mod. Phys.* 90, 015008, Sec. VI.5.2):
/// $$C_{\text{WM}}(W) = 1 \pm \frac{2}{3 M} \left(\frac{b}{A c}\right) \left(2 W - W_0 - \frac{1}{W}\right)$$
/// with $+$ for $\beta^-$ and $-$ for $\beta^+$. Because the form factor ratio is normalized per
/// nucleon ($b/Ac$), $M$ is the nucleon mass, not the nuclear mass: the slope is
/// $\approx \pm\tfrac{4}{3}(b/Ac)/M \approx \pm 0.5\,\%/\text{MeV}$ for every $A$
/// (the classic $A = 12$ triplet result of Lee, Mo & Wu 1963).
pub fn weak_magnetism_correction(w: f64, w0: f64, mode: DecayMode, b_over_ac: f64) -> f64 {
    let sign = match mode {
        DecayMode::BetaMinus => 1.0,
        DecayMode::BetaPlus | DecayMode::ElectronCapture => -1.0,
    };
    (1.0 + sign * (2.0 / (3.0 * NUCLEON_MASS_ME)) * b_over_ac * (2.0 * w - w0 - 1.0 / w))
        .max(1.0e-6)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weak_magnetism_has_the_measured_slope_and_opposite_signs() {
        // Famous 12B (beta-) vs 12N (beta+) opposite-sign weak-magnetism slope
        let wm_b12 =
            weak_magnetism_correction(20.0, 27.2, DecayMode::BetaMinus, CVC_WEAK_MAGNETISM_RATIO);
        let wm_n12 =
            weak_magnetism_correction(20.0, 27.2, DecayMode::BetaPlus, CVC_WEAK_MAGNETISM_RATIO);
        assert!(((wm_b12 - 1.0) + (wm_n12 - 1.0)).abs() < 1e-14);
        // 12B (E0 = 13.37 MeV) at E = 10 MeV: about +1.9 %
        let w0_b12 = 1.0 + 13_369.0 / ELECTRON_MASS_KEV;
        let w10 = 1.0 + 10_000.0 / ELECTRON_MASS_KEV;
        let wm10 =
            weak_magnetism_correction(w10, w0_b12, DecayMode::BetaMinus, CVC_WEAK_MAGNETISM_RATIO);
        assert!((wm10 - 1.0186).abs() < 1.0e-3, "12B WM at 10 MeV: {wm10}");
        // Slope is about +0.52 %/MeV (Lee, Mo & Wu 1963; Hayen et al. 2018)
        let w9 = 1.0 + 9_000.0 / ELECTRON_MASS_KEV;
        let wm9 =
            weak_magnetism_correction(w9, w0_b12, DecayMode::BetaMinus, CVC_WEAK_MAGNETISM_RATIO);
        let slope = wm10 - wm9;
        assert!((slope - 0.0052).abs() < 2.0e-4, "WM slope per MeV: {slope}");
    }
}
