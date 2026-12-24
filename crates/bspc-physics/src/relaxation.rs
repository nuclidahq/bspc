//! Post-electron-capture atomic vacancy relaxation: fluorescence X-rays and Auger electrons.
//!
//! Computes characteristic $K$- and $L$-shell fluorescence yields ($\omega_K$, $\bar{\omega}_L$),
//! $K_\alpha$/$K_\beta$/$L$ X-ray emission probabilities and energies, and $K$/$L$ Auger electron
//! intensities following orbital electron capture (Bambynek et al. 1972; Krause 1979; Hubbell et al. 1994).

use crate::ec::EcBranchResult;

/// Characteristic X-ray and Auger electron cascade summary per Electron Capture decay.
#[derive(Debug, Clone, PartialEq)]
pub struct AtomicRelaxationResult {
    /// Daughter atomic number $Z_d$ (atom in which the vacancy relaxes).
    pub z_daughter: u8,
    /// $K$-shell fluorescence yield $\omega_K(Z_d) \in [0, 1]$.
    pub omega_k: f64,
    /// Mean $L$-shell fluorescence yield $\bar{\omega}_L(Z_d) \in [0, 1]$.
    pub omega_l: f64,
    /// Total $K$ X-ray photons emitted per EC decay ($P_K \omega_K$).
    pub k_xray_per_ec: f64,
    /// $K_\alpha$ X-ray photons per EC decay.
    pub k_alpha_per_ec: f64,
    /// $K_\beta$ X-ray photons per EC decay.
    pub k_beta_per_ec: f64,
    /// Characteristic $K_\alpha$ energy in keV ($B_K - B_L$).
    pub k_alpha_energy_kev: f64,
    /// Characteristic $K_\beta$ energy in keV ($B_K - B_M$).
    pub k_beta_energy_kev: f64,
    /// $K$-Auger electrons emitted per EC decay ($P_K (1 - \omega_K)$).
    pub k_auger_per_ec: f64,
    /// Characteristic $K$-Auger kinetic energy in keV ($\approx B_K - 2 B_L$).
    pub k_auger_energy_kev: f64,
    /// Total $L$-shell vacancies per EC decay (primary $P_L$ + $K \to L$ vacancy transfer).
    pub total_l_vacancies_per_ec: f64,
    /// Total $L$ X-ray photons emitted per EC decay.
    pub l_xray_per_ec: f64,
    /// Total $L$-Auger electrons emitted per EC decay.
    pub l_auger_per_ec: f64,
}

/// Semi-empirical $K$-shell fluorescence yield $\omega_K(Z)$ (Bambynek et al. 1972, Rev. Mod. Phys. 44, 716).
///
/// Evaluates $(\omega_K / (1 - \omega_K))^{1/4} = B_0 + B_1 Z + B_3 Z^3$ with
/// $B_0 = 0.015$, $B_1 = 0.0327$, $B_3 = -6.4 \times 10^{-7}$.
pub fn k_fluorescence_yield(z: u8) -> f64 {
    if z < 4 {
        return 0.0;
    }
    let zf = f64::from(z);
    let x = 0.015 + 0.0327 * zf - 6.4e-7 * zf.powi(3);
    let r = x.max(0.0).powi(4);
    r / (1.0 + r)
}

/// Mean $L$-shell fluorescence yield $\bar{\omega}_L(Z)$ (Hubbell et al. 1994 / Krause 1979).
pub fn l_fluorescence_yield(z: u8) -> f64 {
    if z < 12 {
        return 0.0;
    }
    let zf = f64::from(z);
    let x = (-0.06 + 0.0110 * zf - 1.35e-7 * zf.powi(3)).max(0.0);
    let r = x.powi(4);
    r / (1.0 + r)
}

/// Approximate radiative $K_\beta / K_\alpha$ intensity ratio (Scofield 1974 parameterization).
pub fn k_beta_to_k_alpha_ratio(z: u8) -> f64 {
    if z < 13 {
        return 0.0;
    }
    let zf = f64::from(z);
    (0.01 + 0.0056 * (zf - 12.0) - 3.0e-5 * (zf - 12.0).powi(2)).clamp(0.0, 0.30)
}

/// $L$ vacancies that one $K$ vacancy makes: about 0.85 after an X-ray (the $K_\alpha$ part), and
/// about 1.5 after an Auger electron ($KLL$ makes two, $KLX$ makes one).
fn l_vacancies_per_k_vacancy(omega_k: f64) -> f64 {
    0.85 * omega_k + 1.50 * (1.0 - omega_k)
}

/// Binding energy in keV of the first captured subshell with one of the `labels`, or 0 when there
/// was no capture from them.
fn binding_energy_kev(ec: &EcBranchResult, labels: &[&str]) -> f64 {
    ec.shells
        .iter()
        .find(|shell| labels.contains(&shell.shell_label.as_str()))
        .map_or(0.0, |shell| shell.binding_energy_kev)
}

/// Compute post-EC atomic vacancy relaxation (X-rays and Auger electrons) from an [`EcBranchResult`].
pub fn compute_ec_relaxation(z_daughter: u8, ec: &EcBranchResult) -> AtomicRelaxationResult {
    let omega_k = k_fluorescence_yield(z_daughter);
    let omega_l = l_fluorescence_yield(z_daughter);

    let k_vacancies = ec.p_k;
    let k_xray_per_ec = k_vacancies * omega_k;
    let k_alpha_per_ec = k_xray_per_ec / (1.0 + k_beta_to_k_alpha_ratio(z_daughter));
    let l_vacancies = ec.p_l + k_vacancies * l_vacancies_per_k_vacancy(omega_k);

    let k_binding = binding_energy_kev(ec, &["K"]);
    let l_binding = binding_energy_kev(ec, &["L1", "L2", "L3"]);
    let m_binding = binding_energy_kev(ec, &["M1"]);

    AtomicRelaxationResult {
        z_daughter,
        omega_k,
        omega_l,
        k_xray_per_ec,
        k_alpha_per_ec,
        k_beta_per_ec: k_xray_per_ec - k_alpha_per_ec,
        k_alpha_energy_kev: (k_binding - l_binding).max(0.0),
        k_beta_energy_kev: (k_binding - m_binding).max(0.0),
        k_auger_per_ec: k_vacancies * (1.0 - omega_k),
        k_auger_energy_kev: (k_binding - 2.0 * l_binding).max(0.0),
        total_l_vacancies_per_ec: l_vacancies,
        l_xray_per_ec: l_vacancies * omega_l,
        l_auger_per_ec: l_vacancies * (1.0 - omega_l),
    }
}

#[cfg(test)]
mod tests {
    use bspc_atomic::{MoliereScreenedPotential, UniformSphereNucleus};
    use bspc_types::{AtomicNumber, MassNumber, TransitionClass};

    use super::*;
    use crate::ec::{EcTransitionInput, compute_ec_branch};

    #[test]
    fn fluorescence_yields_match_bambynek_ddep_reference() {
        assert_eq!(k_fluorescence_yield(2), 0.0);
        assert_eq!(l_fluorescence_yield(10), 0.0);
        assert_eq!(k_beta_to_k_alpha_ratio(10), 0.0);

        // 51Cr -> 51V (Z_d = 23): DDEP omega_K = 0.253
        assert!((k_fluorescence_yield(23) - 0.253).abs() < 0.01);
        // 55Fe -> 55Mn (Z_d = 25): DDEP omega_K = 0.319
        assert!((k_fluorescence_yield(25) - 0.319).abs() < 0.01);
        // 109Cd -> 109Ag (Z_d = 47): DDEP omega_K = 0.831
        assert!((k_fluorescence_yield(47) - 0.831).abs() < 0.01);
        // 125I -> 125Te (Z_d = 52): DDEP omega_K = 0.875
        assert!((k_fluorescence_yield(52) - 0.875).abs() < 0.01);

        // L-shell yield increases monotonically with Z
        assert!(l_fluorescence_yield(25) < l_fluorescence_yield(47));
        assert!(l_fluorescence_yield(47) < l_fluorescence_yield(80));
        assert!(k_beta_to_k_alpha_ratio(52) > 0.15);
    }

    #[test]
    fn fe55_ec_relaxation_conserves_vacancies_and_matches_mn_kx() {
        let z_p = AtomicNumber::new(26).expect("Fe");
        let z_d = AtomicNumber::new(25).expect("Mn");
        let pot_p =
            MoliereScreenedPotential::new(UniformSphereNucleus::new(z_p, 4.6).expect("nuc"));
        let pot_d =
            MoliereScreenedPotential::new(UniformSphereNucleus::new(z_d, 4.6).expect("nuc"));
        let ec = compute_ec_branch(
            &EcTransitionInput {
                z_parent: z_p,
                z_daughter: z_d,
                mass_number: MassNumber::new(55).expect("55"),
                q_ec_star_kev: 231.2,
                transition_class: TransitionClass::Allowed,
                nuclear_radius_fm: 4.6,
                half_life_sec: None,
                intensity_percent: Some(100.0),
            },
            &pot_p,
            &pot_d,
        )
        .expect("55Fe EC");

        let rel = compute_ec_relaxation(25, &ec);
        // K-vacancy conservation: I_KX + I_KA == P_K
        assert!((rel.k_xray_per_ec + rel.k_auger_per_ec - ec.p_k).abs() < 1.0e-12);
        assert!((rel.k_alpha_per_ec + rel.k_beta_per_ec - rel.k_xray_per_ec).abs() < 1.0e-12);
        // L-vacancy conservation: I_LX + I_LA == n_L
        assert!(
            (rel.l_xray_per_ec + rel.l_auger_per_ec - rel.total_l_vacancies_per_ec).abs() < 1.0e-12
        );
        // 55Fe Mn K X-ray intensity per decay: DDEP = 0.281 (0.880 * 0.319)
        assert!((rel.k_xray_per_ec - 0.281).abs() < 0.015);
        // Mn K_alpha ~ 5.9 keV
        assert!(rel.k_alpha_energy_kev > 4.5 && rel.k_alpha_energy_kev < 7.0);
        assert!(rel.k_beta_energy_kev > rel.k_alpha_energy_kev);
        assert!(rel.k_auger_energy_kev > 3.5);
    }
}
