//! Behrens-Bühring (1982) single-particle nuclear form factors ($^V F_{KLs}$, $^A F_{KLs}$),
//! conserved vector current ($\Lambda_{\text{CVC}}$), and non-unique forbidden shape factors.

use bspc_math::{wigner_3j, wigner_9j};
use bspc_types::constants::FINE_STRUCTURE_ALPHA;
use serde::{Deserialize, Serialize};

use crate::woods_saxon::{NucleonWavefunction, radial_transition_integral};

/// Axial-vector coupling constant $|g_A / g_V|$ (PDG 2024).
pub const FREE_GA_OVER_GV: f64 = 1.2754;

/// Behrens-Bühring nuclear form-factor set for a non-unique forbidden transition.
///
/// Stores dimensionless reduced form-factor coefficients $^V F_{KLs}$ and $^A F_{KLs}$
/// normalized at $q R = 0$, serializable to/from JSON for external many-body NME adapters
/// (shell model, IBM, QRPA).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FormFactorSet {
    /// Forbiddenness rank $K \ge 1$ ($K = 1$ for 1st forbidden, $K = 2$ for 2nd forbidden).
    pub rank_k: u8,
    /// Vector form factor $^V F_{K,K,0}$.
    pub vf_kk0: f64,
    /// Relativistic vector form factor $^V F_{K,K-1,1}$ (linked to $^V F_{K,K,0}$ by CVC).
    pub vf_km1_1: f64,
    /// Axial-vector form factor $^A F_{K,K,1}$.
    pub af_kk1: f64,
    /// Axial-vector form factor $^A F_{K,K+1,1}$ (unique-type component).
    pub af_kp1_1: f64,
    /// Relativistic axial-vector form factor $^A F_{K-1,K-1,0}$ (for $K = 1$, $^A F_{000}$).
    pub af_000: f64,
    /// Effective axial coupling $g_A^{\text{eff}}$ (typically $0.7\text{–}1.2754$).
    pub g_a_eff: f64,
}

/// Behrens-Bühring (1982) / Fujita-Eichler Conserved Vector Current ratio $\Lambda_{\text{CVC}}$.
///
/// Relates the relativistic vector matrix element $^V F_{K,K-1,1}$ to $^V F_{K,K,0}$ via
/// the Coulomb displacement energy $\Delta E_C \approx 1.2\,\alpha Z / R$:
/// $$\Lambda_{\text{CVC}} = 2.4 + \frac{(W_0 - 2.5)\,R}{\alpha Z_d}$$
pub fn lambda_cvc(z_daughter: f64, w0: f64, nuclear_radius_nat: f64) -> f64 {
    let az = (z_daughter * FINE_STRUCTURE_ALPHA).max(1.0e-6);
    2.4 + (w0 - 2.5) * nuclear_radius_nat / az
}

/// Exact single-particle angular-momentum coupling coefficient $G_{KLs}(j_f \ell_f; j_i \ell_i)$
/// using doubled-integer Wigner 3j and 9j symbols (Behrens & Bühring 1982 Eq. 8.33).
pub fn single_particle_coupling(
    two_ji: i32,
    l_i: i32,
    two_jf: i32,
    l_f: i32,
    k: i32,
    l: i32,
    s: i32,
) -> f64 {
    let parity_sum = l_f + l + l_i;
    if parity_sum % 2 != 0 {
        return 0.0;
    }
    let w3 = wigner_3j(2 * l_f, 2 * l, 2 * l_i, 0, 0, 0);
    let w9 = wigner_9j(2 * l_f, 1, two_jf, 2 * l_i, 1, two_ji, 2 * l, 2 * s, 2 * k);
    let phase = if l_f % 2 == 0 { 1.0 } else { -1.0 };
    let pre = (f64::from(two_jf + 1)
        * f64::from(two_ji + 1)
        * f64::from(2 * l_f + 1)
        * f64::from(2 * l_i + 1)
        * f64::from(2 * k + 1)
        * f64::from(2 * l + 1)
        * f64::from(2 * s + 1))
    .sqrt();
    phase * pre * w3 * w9
}

/// Compute single-particle Woods-Saxon Behrens-Bühring form factors for a 1st-forbidden
/// ($K = 1$) transition between `initial` and `final_wf`, using CVC for $^V F_{101}$.
pub fn single_particle_form_factors_k1(
    initial: &NucleonWavefunction,
    final_wf: &NucleonWavefunction,
    z_daughter: f64,
    w0: f64,
    r_nuc_fm: f64,
    r_nuc_nat: f64,
    g_a_eff: f64,
) -> FormFactorSet {
    let rad_1 = radial_transition_integral(initial, final_wf, r_nuc_fm, 1);
    let rad_2 = radial_transition_integral(initial, final_wf, r_nuc_fm, 2);

    let (tji, li) = (i32::from(initial.two_j), i32::from(initial.l));
    let (tjf, lf) = (i32::from(final_wf.two_j), i32::from(final_wf.l));

    let vf_110 = single_particle_coupling(tji, li, tjf, lf, 1, 1, 0) * rad_1;
    let af_111 = g_a_eff * single_particle_coupling(tji, li, tjf, lf, 1, 1, 1) * rad_1;
    let af_121 = g_a_eff * single_particle_coupling(tji, li, tjf, lf, 1, 2, 1) * rad_2;
    let lam = lambda_cvc(z_daughter, w0, r_nuc_nat);
    // CVC relation: ^V F_{101} = -(alpha Z / (sqrt(3) R)) * Lambda_CVC * ^V F_{110}
    let vf_101 = -(z_daughter * FINE_STRUCTURE_ALPHA / (3.0_f64.sqrt() * r_nuc_nat)) * lam * vf_110;

    FormFactorSet {
        rank_k: 1,
        vf_kk0: vf_110,
        vf_km1_1: vf_101,
        af_kk1: af_111,
        af_kp1_1: af_121,
        af_000: 0.0,
        g_a_eff,
    }
}

/// Evaluate the Behrens-Bühring (1982) non-unique forbidden shape factor $C(W)$ from `ff`.
///
/// Uses the leading $k_e = 1, 2$ combinations $M_K(1, 1)$, $m_K(1, 1)$, and $M_K(2, 1)$
/// with the provided Coulomb ratio $\lambda_2(W)$.
pub fn evaluate_form_factor_shape(
    ff: &FormFactorSet,
    z_signed: f64,
    r_nuc_nat: f64,
    w: f64,
    w0: f64,
    lambda_2: f64,
) -> f64 {
    let p = (w * w - 1.0).max(0.0).sqrt();
    let q = (w0 - w).max(0.0);
    let az = FINE_STRUCTURE_ALPHA * z_signed;
    let gamma_1 = (1.0 - az * az).max(1.0e-12).sqrt();
    let xi = az / (2.0 * r_nuc_nat);

    // Leading k_e = 1 combinations M_1(1,1) and m_1(1,1) (Behrens & Bühring 1982 Eq. 6.38)
    let m_big = ff.vf_km1_1 + xi * (ff.vf_kk0 + ff.af_kk1) - (q / 3.0) * (ff.vf_kk0 - ff.af_kk1)
        + (w / 3.0) * (ff.vf_kk0 + ff.af_kk1);
    let m_small = -(1.0 / 3.0) * (ff.vf_kk0 - ff.af_kk1) + ff.af_000;

    let term_k1 = m_big * m_big + m_small * m_small - (2.0 * gamma_1 / w) * m_big * m_small;
    // Unique / k_e = 2 contribution proportional to (q^2 + lambda_2 p^2)
    let term_k2 = (ff.af_kp1_1 * ff.af_kp1_1) * (q * q + lambda_2 * p * p) / 12.0;

    (term_k1 + term_k2).max(1.0e-12)
}

#[cfg(test)]
mod tests {
    use bspc_types::constants::fm_to_natural;
    use bspc_types::{AtomicNumber, MassNumber};

    use crate::woods_saxon::{WoodsSaxonParams, solve_nucleon_state};

    use super::*;

    #[test]
    fn cvc_coupling_and_form_factor_shape_are_physically_consistent() {
        let r_fm = 7.1;
        let r_nat = fm_to_natural(r_fm);
        let lam = lambda_cvc(84.0, 3.27, r_nat);
        // For 210Bi -> 210Po (Z=84, W0=3.27), Lambda_CVC ~ 2.42
        assert!(lam > 2.3 && lam < 2.6, "lam={lam}");

        // Parity-violating coupling vanishes (l_f + l + l_i odd)
        assert_eq!(single_particle_coupling(1, 0, 1, 0, 1, 1, 0), 0.0);
        // Parity-conserving 1st-forbidden coupling (1p3/2 -> 1s1/2 and 1s1/2 -> 1p3/2, L=1)
        let g = single_particle_coupling(3, 1, 1, 0, 1, 1, 0);
        let g_odd_lf = single_particle_coupling(1, 0, 3, 1, 1, 1, 0);
        assert!(
            g.abs() > 0.1 && g_odd_lf.abs() > 0.1,
            "g={g}, g_odd_lf={g_odd_lf}"
        );

        // Single-particle Woods-Saxon form factors on A=90
        let z = AtomicNumber::new(40).expect("Zr");
        let a = MassNumber::new(90).expect("90");
        let n_params = WoodsSaxonParams::for_nuclide(z, a, false);
        let p_params = WoodsSaxonParams::for_nuclide(z, a, true);
        let ni = solve_nucleon_state(&n_params, 0, 1, 3).expect("1p3/2");
        let pf = solve_nucleon_state(&p_params, 0, 0, 1).expect("1s1/2");

        let ff = single_particle_form_factors_k1(&ni, &pf, 40.0, 3.0, r_fm, r_nat, FREE_GA_OVER_GV);
        assert_eq!(ff.rank_k, 1);
        assert!(ff.vf_kk0.abs() > 0.0);
        assert!(ff.vf_km1_1.abs() > 0.0);

        let c_low = evaluate_form_factor_shape(&ff, 40.0, r_nat, 1.3, 3.0, 1.0);
        let c_high = evaluate_form_factor_shape(&ff, 40.0, r_nat, 2.7, 3.0, 1.0);
        assert!(c_low > 0.0 && c_high > 0.0);
    }
}
