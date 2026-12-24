//! Finite nuclear size of the weak interaction in allowed decays.

use bspc_types::constants::FINE_STRUCTURE_ALPHA;

use super::RecoilChannel;

/// Factor that averages the lepton waves over the nuclear volume.
///
/// The Fermi function and $L_0$ describe the electron at the center of the nucleus, but the decay
/// can occur in the complete nuclear volume. There the electron wave is weaker, because the
/// Coulomb potential bends it ($\alpha Z R$ terms), and the phases of the electron and neutrino
/// waves change ($R^2$ terms). For a uniform sphere of radius $R$ (Wilkinson 1990, *Nucl. Instrum.
/// Methods A* 290, 509):
/// $$C(W) = 1 + C_0 + C_1 W + C_2 W^2$$
///
/// `z_signed` is $+Z$ of the daughter for $\beta^-$ and $-Z$ for $\beta^+$. The radius
/// `r` is in units of the reduced Compton wavelength of the electron.
pub fn nuclear_volume_correction(
    w: f64,
    w0: f64,
    z_signed: f64,
    r: f64,
    channel: RecoilChannel,
) -> f64 {
    let coulomb = FINE_STRUCTURE_ALPHA * z_signed;
    let (constant_slope, energy_slope, curvature) = match channel {
        RecoilChannel::Fermi => (-6.0 / 35.0, -13.0 / 35.0, 4.0 / 15.0),
        RecoilChannel::GamowTeller => (2.0 / 35.0, -21.0 / 35.0, 4.0 / 9.0),
    };
    let c0 = -(233.0 / 630.0) * coulomb * coulomb - (w0 * r).powi(2) / 5.0
        + constant_slope * w0 * r * coulomb;
    let c1 = energy_slope * r * coulomb + curvature * w0 * r * r;
    let c2 = -curvature * r * r;
    1.0 + c0 + c1 * w + c2 * w * w
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Change of the correction between two energies.
    fn change(from: f64, to: f64, w0: f64, z: f64, r: f64, channel: RecoilChannel) -> f64 {
        let at = |w| nuclear_volume_correction(w, w0, z, r, channel);
        at(to) / at(from) - 1.0
    }

    #[test]
    fn volume_average_agrees_with_numerical_dirac_waves() {
        // Independent solution: Dirac waves (SciPy DOP853) in a uniformly charged sphere with
        // Z = 28 and R = 1.2 * 60^(1/3) fm, massless neutrino waves, and a uniform weak density.
        let r = 0.012_165_6;
        let (w0, start, end) = (5.0, 1.3, 4.7);
        for (channel, numerical) in [
            (RecoilChannel::GamowTeller, -52.61e-4),
            (RecoilChannel::Fermi, -33.14e-4),
        ] {
            let formula = change(start, end, w0, 28.0, r, channel);
            assert!(
                (formula - numerical).abs() < 1.6e-4,
                "{channel:?}: {formula}"
            );
        }
    }

    #[test]
    fn coulomb_part_changes_sign_for_positrons() {
        let slope = |z| change(1.5, 3.5, 4.0, z, 0.012, RecoilChannel::GamowTeller);
        assert!(slope(30.0) < 0.0);
        assert!(slope(-30.0) > 0.0);
    }

    #[test]
    fn point_nucleus_without_charge_has_no_correction() {
        for channel in [RecoilChannel::Fermi, RecoilChannel::GamowTeller] {
            assert_eq!(nuclear_volume_correction(2.0, 4.0, 0.0, 0.0, channel), 1.0);
        }
    }
}
