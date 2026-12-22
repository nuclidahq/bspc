//! Analytical atomic screening (Rose 1936), Sirlin (1967) outer radiative correction,
//! and leading-order kinematic nuclear recoil correction.

use std::f64::consts::PI;

use bspc_math::gauss_legendre_16;
use bspc_types::constants::{
    ATOMIC_MASS_UNIT_KEV, ELECTRON_MASS_KEV, FINE_STRUCTURE_ALPHA, NEUTRON_MASS_KEV,
    PROTON_MASS_KEV,
};
use bspc_types::{AtomicNumber, DecayMode, MassNumber};

use crate::fermi::{point_fermi_f0, signed_z};
use crate::traits::{RadiativeModel, ScreeningModel};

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

/// Rose (1936) analytical atomic screening model via Thomas-Fermi potential shift $V_0$.
///
/// Uses $V_0 = \pm 1.45 \, \alpha^2 Z_{\text{parent}}^{4/3}$ ($+$ for $\beta^-$, $-$ for $\beta^+$)
/// shifting the lepton total energy near the nucleus to $W_s = W - V_0$.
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
        let z_parent = match mode {
            DecayMode::BetaMinus => (z_daughter.value().saturating_sub(1)).max(1),
            DecayMode::BetaPlus | DecayMode::ElectronCapture => {
                z_daughter.value().saturating_add(1)
            }
        };
        let v0_mag = 1.45
            * FINE_STRUCTURE_ALPHA
            * FINE_STRUCTURE_ALPHA
            * f64::from(z_parent).powf(4.0 / 3.0);
        let w_s = match mode {
            DecayMode::BetaMinus => w - v0_mag,
            DecayMode::BetaPlus | DecayMode::ElectronCapture => w + v0_mag,
        };
        if w_s <= 1.0 + 1.0e-12 {
            return 1.0;
        }
        let p = (w * w - 1.0).max(1.0e-18).sqrt();
        let p_s = (w_s * w_s - 1.0).sqrt();
        let zs = signed_z(z_daughter, mode);
        let f_un = point_fermi_f0(zs, nuclear_radius_nat, w);
        // Very slow positrons: F0 underflows, so the ratio below would overflow. The product
        // F0 * S_scr is negligible there.
        if f_un < MIN_FERMI_F0 {
            return 0.0;
        }
        let f_sc = point_fermi_f0(zs, nuclear_radius_nat, w_s);
        ((p_s * w_s) / (p * w)) * (f_sc / f_un)
    }

    fn name(&self) -> &'static str {
        "Rose (1936) analytical screening"
    }
}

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
        let q = (w0 - w).max(1.0e-12);
        let p = (w * w - 1.0).max(1.0e-18).sqrt();
        let beta = (p / w).clamp(1.0e-9, 1.0 - 1.0e-15);
        let atanh_b = beta.atanh();
        let atanh_over_b = atanh_b / beta;

        let term_mp = 3.0 * (PROTON_MASS_KEV / ELECTRON_MASS_KEV).ln() - 0.75;
        let term_ir = 4.0 * (atanh_over_b - 1.0) * (q / (3.0 * w) - 1.5 + (2.0 * q).ln());
        let term_spence = (4.0 / beta) * spence_l(2.0 * beta / (1.0 + beta));
        let term_poly =
            atanh_over_b * (2.0 * (1.0 + beta * beta) + (q * q) / (6.0 * w * w) - 4.0 * atanh_b);

        let g = term_mp + term_ir + term_spence + term_poly;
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
        let base = SirlinRadiativeModel.evaluate(z_daughter, mode, w, w0);
        let z_s = signed_z(z_daughter, mode);
        let z_abs = f64::from(z_daughter.value());
        let a = FINE_STRUCTURE_ALPHA;
        let ln_mp_me = (PROTON_MASS_KEV / ELECTRON_MASS_KEV).ln();
        let ln_2w = (2.0 * w).ln();
        // Sirlin & Zucchini (1986) / Sirlin (1987) Eq. (2) / Towner & Hardy (2008) /
        // Hayen et al. (2018) Sec. V.1.2:
        // delta_2 = +Z * alpha^2 * [ln(m_p/m_e) - (5/3)*ln(2W) + 43/18] for beta+ (z_s = -Z),
        // and opposite sign (-Z) for beta- (z_s = +Z).
        let delta_2 = -z_s * a * a * (ln_mp_me - (5.0 / 3.0) * ln_2w + 43.0 / 18.0);
        // O(Z^2 * alpha^3): Wilkinson (1997) / Hayen et al. (2018) leading parameterization
        let delta_3 = z_abs * z_abs * a * a * a * (0.64 * ln_2w + 1.0);
        (base * (1.0 + delta_2 + delta_3)).max(1.0e-6)
    }

    fn name(&self) -> &'static str {
        "Sirlin (1967) + O(Za^2, Z^2a^3) higher-order radiative"
    }
}

/// Allowed-transition operator channel for kinematic nuclear recoil.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecoilChannel {
    /// Pure Fermi transition ($a_{\beta\nu} = +1$).
    Fermi,
    /// Pure Gamow-Teller transition ($a_{\beta\nu} = -1/3$).
    GamowTeller,
}

/// Nuclear rest mass $M_N \approx A u - Z m_e$ in units of $m_e c^2$.
#[inline]
pub fn nuclear_mass_me(mass_number: MassNumber, z_daughter: AtomicNumber) -> f64 {
    mass_number.as_f64() * (ATOMIC_MASS_UNIT_KEV / ELECTRON_MASS_KEV)
        - f64::from(z_daughter.value())
}

/// Leading-order kinematic nuclear recoil correction $R_N(W, W_0, M_N)$
/// (Wilkinson 1982; Hayen et al. 2018, *Rev. Mod. Phys.* 90, 015008, Sec. IV.2).
///
/// Uses the nuclear mass $M_N \approx A u - Z m_e$ and distinguishes Fermi ($a_{\beta\nu} = +1$)
/// from Gamow-Teller ($a_{\beta\nu} = -1/3$) three-body phase-space recoil:
/// $$R_N(W) = 1 + \frac{3 W - W_0 - a_{\beta\nu}(W - 1/W)}{M_N}$$
pub fn recoil_correction(
    w: f64,
    w0: f64,
    mass_number: MassNumber,
    z_daughter: AtomicNumber,
    channel: RecoilChannel,
) -> f64 {
    let m_n = nuclear_mass_me(mass_number, z_daughter);
    let corr = match channel {
        RecoilChannel::Fermi => 1.0 + (2.0 * w - w0 + 1.0 / w) / m_n,
        RecoilChannel::GamowTeller => 1.0 + (10.0 * w - 3.0 * w0 - 1.0 / w) / (3.0 * m_n),
    };
    corr.max(1.0e-6)
}

/// Impulse-approximation CVC weak-magnetism ratio $b / (A c) = (\mu_p - \mu_n) / g_A \approx 3.69$
/// for a pure spin-flip Gamow-Teller transition (Holstein 1974; Hayen et al. 2018).
pub const CVC_WEAK_MAGNETISM_RATIO: f64 = 4.705_890_07 / bspc_types::constants::AXIAL_VECTOR_RATIO;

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

    #[test]
    fn spence_sirlin_recoil_and_weak_magnetism_accuracy() {
        // L(0) = 0; L(0.5) = -pi^2/12 + 0.5*(ln 2)^2 ~ -0.582240526465
        assert!((spence_l(0.0)).abs() < 1e-15);
        let expected_half = -PI * PI / 12.0 + 0.5 * std::f64::consts::LN_2.powi(2);
        assert!((spence_l(0.5) - expected_half).abs() < 1e-13);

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

        // Distinct Fermi vs. Gamow-Teller recoil using nuclear mass M_N = A*u - Z*m_e
        let a32 = MassNumber::new(32).expect("32P");
        let rec_f = recoil_correction(2.0, 4.0, a32, z, RecoilChannel::Fermi);
        let rec_gt = recoil_correction(2.0, 4.0, a32, z, RecoilChannel::GamowTeller);
        assert!((rec_f - 1.0).abs() < 1e-3);
        assert!((rec_gt - 1.0).abs() < 1e-3);
        assert!(rec_gt > rec_f);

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
