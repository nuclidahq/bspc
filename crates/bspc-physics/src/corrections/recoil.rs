//! Kinematic recoil of the daughter nucleus.

use bspc_types::constants::{ATOMIC_MASS_UNIT_KEV, ELECTRON_MASS_KEV};
use bspc_types::{AtomicNumber, MassNumber};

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fermi_and_gamow_teller_recoil_are_small_and_distinct() {
        let z = AtomicNumber::new(16).expect("S");
        // Distinct Fermi vs. Gamow-Teller recoil using nuclear mass M_N = A*u - Z*m_e
        let a32 = MassNumber::new(32).expect("32P");
        let rec_f = recoil_correction(2.0, 4.0, a32, z, RecoilChannel::Fermi);
        let rec_gt = recoil_correction(2.0, 4.0, a32, z, RecoilChannel::GamowTeller);
        assert!((rec_f - 1.0).abs() < 1e-3);
        assert!((rec_gt - 1.0).abs() < 1e-3);
        assert!(rec_gt > rec_f);
    }
}
