//! CODATA 2022 physical constants in nuclear and natural relativistic units.

/// Electron rest mass energy $m_e c^2$ in keV (CODATA 2022).
pub const ELECTRON_MASS_KEV: f64 = 510.998_950_69;

/// Electron rest mass energy $m_e c^2$ in MeV (CODATA 2022).
pub const ELECTRON_MASS_MEV: f64 = ELECTRON_MASS_KEV * 1.0e-3;

/// Fine-structure constant $\alpha = e^2 / (4 \pi \varepsilon_0 \hbar c)$ (CODATA 2022).
pub const FINE_STRUCTURE_ALPHA: f64 = 7.297_352_564_3e-3;

/// Inverse fine-structure constant $\alpha^{-1}$ (CODATA 2022).
pub const INVERSE_ALPHA: f64 = 1.0 / FINE_STRUCTURE_ALPHA;

/// Reduced Planck constant times speed of light $\hbar c$ in MeV·fm (CODATA 2022).
pub const HBAR_C_MEV_FM: f64 = 197.326_980_4;

/// Reduced electron Compton wavelength $\lambdabar_C = \hbar / (m_e c)$ in fm (CODATA 2022).
pub const REDUCED_COMPTON_FM: f64 = 386.159_267_44;

/// Bohr radius $a_0 = \lambdabar_C / \alpha$ in fm (CODATA 2022).
pub const BOHR_RADIUS_FM: f64 = 52_917.721_054_4;

/// Unified atomic mass unit $u c^2$ in keV (CODATA 2022).
pub const ATOMIC_MASS_UNIT_KEV: f64 = 931_494.103_72;

/// Proton rest mass energy $m_p c^2$ in keV (CODATA 2022).
pub const PROTON_MASS_KEV: f64 = 938_272.089_43;

/// Neutron rest mass energy $m_n c^2$ in keV (CODATA 2022).
pub const NEUTRON_MASS_KEV: f64 = 939_565.421_94;

/// Axial-to-vector weak coupling ratio $|g_A / g_V|$ (PDG 2024).
pub const AXIAL_VECTOR_RATIO: f64 = 1.2754;

/// Convert kinetic energy in keV to relativistic total energy $W = E / (m_e c^2) + 1$.
#[inline]
pub fn kev_to_total_w(kinetic_kev: f64) -> f64 {
    kinetic_kev / ELECTRON_MASS_KEV + 1.0
}

/// Convert relativistic total energy $W$ to kinetic energy in keV.
#[inline]
pub fn total_w_to_kev(total_w: f64) -> f64 {
    (total_w - 1.0) * ELECTRON_MASS_KEV
}

/// Convert radius in fm to natural relativistic units ($\lambdabar_C = 1$).
#[inline]
pub fn fm_to_natural(radius_fm: f64) -> f64 {
    radius_fm / REDUCED_COMPTON_FM
}

/// Convert radius in natural relativistic units ($\lambdabar_C = 1$) to fm.
#[inline]
pub fn natural_to_fm(radius_nat: f64) -> f64 {
    radius_nat * REDUCED_COMPTON_FM
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_conversions_round_trip() {
        let e_kev = 546.0;
        let w = kev_to_total_w(e_kev);
        assert!((total_w_to_kev(w) - e_kev).abs() < 1e-12);

        let r_fm = 4.25;
        let r_nat = fm_to_natural(r_fm);
        assert!((natural_to_fm(r_nat) - r_fm).abs() < 1e-14);
    }

    #[test]
    fn codata_relations_hold() {
        assert!((INVERSE_ALPHA - 137.035_999).abs() < 1e-4);
        assert!((ELECTRON_MASS_MEV * REDUCED_COMPTON_FM - HBAR_C_MEV_FM).abs() < 1e-5);
        assert!((REDUCED_COMPTON_FM / FINE_STRUCTURE_ALPHA - BOHR_RADIUS_FM).abs() < 1e-3);
    }
}
