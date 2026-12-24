//! Weak magnetism: interference of the axial current with the magnetic part of the vector current.

use bspc_types::constants::{
    AXIAL_VECTOR_RATIO, ELECTRON_MASS_KEV, FINE_STRUCTURE_ALPHA, NEUTRON_MASS_KEV, PROTON_MASS_KEV,
};
use bspc_types::{AtomicNumber, DecayMode, MassNumber};

/// Impulse-approximation CVC weak-magnetism ratio $b / (A c) = (\mu_p - \mu_n) / g_A \approx 3.69$
/// for a pure spin-flip Gamow-Teller transition (Holstein 1974; Hayen et al. 2018).
const SPIN_FLIP_RATIO: f64 = 4.705_890_07 / AXIAL_VECTOR_RATIO;

/// $f t \cdot |M_{GT}|^2$ in seconds, where $M_{GT}$ includes $g_A$: two times the corrected $\mathcal{F}t$
/// of superallowed decays (Hardy & Towner 2020: 3072.24 s).
const FT_TIMES_GAMOW_TELLER_SQUARED_SEC: f64 = 2.0 * 3072.24;

/// The M1 gamma transition between the isobaric analogs of the two states of a beta decay.
///
/// The conserved vector current (CVC) theorem says that the magnetic part of the weak vector current
/// and the isovector M1 operator are the same. Thus the width of this gamma transition gives the
/// weak-magnetism matrix element without a nuclear model.
struct AnalogGammaTransition {
    width_ev: f64,
    energy_kev: f64,
}

impl AnalogGammaTransition {
    /// Magnitude of $b / (A c)$ for the beta decay with the given $\log_{10} ft$.
    ///
    /// The width is $\Gamma = \alpha E_\gamma^3 b^2 / (6 M^2)$ with the nuclear mass
    /// $M \approx A m_N$ (arXiv:2612.10633, equation 6), and $c$ is the Gamow-Teller matrix element.
    fn weak_magnetism_ratio(&self, log_ft: f64) -> f64 {
        let width = self.width_ev / (1000.0 * ELECTRON_MASS_KEV);
        let energy = self.energy_kev / ELECTRON_MASS_KEV;
        let magnetic_per_nucleon =
            (6.0 * width / (FINE_STRUCTURE_ALPHA * energy.powi(3))).sqrt() * NUCLEON_MASS_ME;
        let gamow_teller = (FT_TIMES_GAMOW_TELLER_SQUARED_SEC / 10.0_f64.powf(log_ft)).sqrt();
        magnetic_per_nucleon / gamow_teller
    }
}

/// Weak-magnetism ratio $b / (A c)$ of an allowed Gamow-Teller decay to the ground state of the
/// nuclide with the given charge and mass number.
///
/// The Gamow-Teller matrix element of ¹⁴C almost cancels, so that weak magnetism is about 70 times
/// stronger than usual. No beta spectrum is used here: CVC gives its magnitude from the 2313 keV gamma transition of ¹⁴N
/// ($\Gamma = 6.7(3)$ meV). The sign comes from shell-model wave functions
/// (see arXiv:2612.10633 for a summary of the calculations).
/// All other decays use the value for one nucleon that changes its spin.
pub fn weak_magnetism_ratio(
    z_daughter: AtomicNumber,
    mass_number: MassNumber,
    mode: DecayMode,
) -> f64 {
    const N14_ANALOG: AnalogGammaTransition = AnalogGammaTransition {
        width_ev: 6.7e-3,
        energy_kev: 2312.8,
    };
    const C14_LOG_FT: f64 = 9.04;
    match (z_daughter.value(), mass_number.value(), mode) {
        (7, 14, DecayMode::BetaMinus) => -N14_ANALOG.weak_magnetism_ratio(C14_LOG_FT),
        _ => SPIN_FLIP_RATIO,
    }
}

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
        let wm_b12 = weak_magnetism_correction(20.0, 27.2, DecayMode::BetaMinus, SPIN_FLIP_RATIO);
        let wm_n12 = weak_magnetism_correction(20.0, 27.2, DecayMode::BetaPlus, SPIN_FLIP_RATIO);
        assert!(((wm_b12 - 1.0) + (wm_n12 - 1.0)).abs() < 1e-14);
        // 12B (E0 = 13.37 MeV) at E = 10 MeV: about +1.9 %
        let w0_b12 = 1.0 + 13_369.0 / ELECTRON_MASS_KEV;
        let w10 = 1.0 + 10_000.0 / ELECTRON_MASS_KEV;
        let wm10 = weak_magnetism_correction(w10, w0_b12, DecayMode::BetaMinus, SPIN_FLIP_RATIO);
        assert!((wm10 - 1.0186).abs() < 1.0e-3, "12B WM at 10 MeV: {wm10}");
        // Slope is about +0.52 %/MeV (Lee, Mo & Wu 1963; Hayen et al. 2018)
        let w9 = 1.0 + 9_000.0 / ELECTRON_MASS_KEV;
        let wm9 = weak_magnetism_correction(w9, w0_b12, DecayMode::BetaMinus, SPIN_FLIP_RATIO);
        let slope = wm10 - wm9;
        assert!((slope - 0.0052).abs() < 2.0e-4, "WM slope per MeV: {slope}");
    }

    #[test]
    fn gamma_width_predicts_the_strong_weak_magnetism_of_c14() {
        let ratio = |z, a, mode| {
            let z = AtomicNumber::new(z).expect("z");
            weak_magnetism_ratio(z, MassNumber::new(a).expect("a"), mode)
        };
        let c14 = ratio(7, 14, DecayMode::BetaMinus);
        let at = |kinetic_kev: f64| {
            let w = 1.0 + kinetic_kev / ELECTRON_MASS_KEV;
            let w0 = 1.0 + 156.476 / ELECTRON_MASS_KEV;
            weak_magnetism_correction(w, w0, DecayMode::BetaMinus, c14)
        };
        // Calculated by hand from the gamma width and the half-life, for the term 2 W only
        let leading_slope_per_mev = 4.0 * c14 / (3.0 * NUCLEON_MASS_ME) / (ELECTRON_MASS_KEV / 1e3);
        assert!(
            (leading_slope_per_mev + 0.375).abs() < 0.005,
            "{leading_slope_per_mev}"
        );
        assert!(at(145.0) < at(25.0));

        assert_eq!(ratio(7, 14, DecayMode::BetaPlus), SPIN_FLIP_RATIO);
        assert_eq!(ratio(28, 60, DecayMode::BetaMinus), SPIN_FLIP_RATIO);
    }
}
