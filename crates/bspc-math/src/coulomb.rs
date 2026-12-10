//! Asymptotic Dirac-Coulomb regular and irregular radial wavefunctions.
//!
//! Used for matching numerical continuum Dirac wavefunctions $(P_\kappa, Q_\kappa)$
//! to exact point-Coulomb asymptotics at $r_{\text{match}}$ to extract inner phase
//! shifts $\delta_\kappa$ and energy-scale normalization.

use std::f64::consts::FRAC_PI_2;

use num_complex::Complex64;

use crate::error::MathError;
use crate::gamma::ln_gamma_complex;

/// Asymptotic Dirac-Coulomb regular and irregular radial components at radius `r`.
///
/// Normalized on the energy scale so that the Wronskian satisfies:
/// $$P_{\text{reg}} Q_{\text{irreg}} - Q_{\text{reg}} P_{\text{irreg}} = \frac{1}{\pi}$$
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiracCoulombPair {
    /// Regular upper component $P_{\text{reg}}(r)$.
    pub p_reg: f64,
    /// Regular lower component $Q_{\text{reg}}(r)$.
    pub q_reg: f64,
    /// Irregular upper component $P_{\text{irreg}}(r)$.
    pub p_irreg: f64,
    /// Irregular lower component $Q_{\text{irreg}}(r)$.
    pub q_irreg: f64,
    /// Point-Coulomb phase shift $\Delta_\kappa$ (excluding $p r + y \ln(2 p r) - \frac{\pi}{2}\gamma$).
    pub coulomb_phase: f64,
}

/// Compute the point-Coulomb phase shift $\Delta_\kappa$ in natural units.
///
/// `zeta` is $+Z\alpha$ for electrons ($\beta^-$) and $-Z\alpha$ for positrons ($\beta^+$).
pub fn dirac_coulomb_phase(w: f64, kappa: i32, zeta: f64) -> Result<f64, MathError> {
    if !w.is_finite() || w <= 1.0 || kappa == 0 {
        return Err(MathError::InvalidDomain(
            "dirac_coulomb_phase requires W > 1 and kappa != 0".to_string(),
        ));
    }
    let k_sq = f64::from(kappa * kappa);
    let gamma_sq = k_sq - zeta * zeta;
    if gamma_sq <= 0.0 {
        return Err(MathError::InvalidDomain(format!(
            "supercritical zeta={zeta} for kappa={kappa}"
        )));
    }
    let p = (w * w - 1.0).sqrt();
    let y = zeta * w / p;
    let eta = zeta / p;
    let gamma = gamma_sq.sqrt();

    // exp(2 i delta_c) = -(kappa - i * eta) / (gamma + i * y) * Gamma(gamma + 1 - i y) / Gamma(gamma + 1 + i y)
    let arg_gamma = ln_gamma_complex(Complex64::new(gamma + 1.0, -y)).im;
    let factor = Complex64::new(-f64::from(kappa), eta) / Complex64::new(gamma, y);
    Ok(arg_gamma + 0.5 * factor.arg())
}

/// Evaluate asymptotic Dirac-Coulomb regular and irregular wavefunctions at radius `r` (natural units).
///
/// Uses the exact asymptotic power series in $1 / (p r)$ (stopping at optimal truncation
/// or $10^{-15}$ relative term size), valid when $p r \gg \max(|\kappa|, |y|)$.
pub fn dirac_coulomb_asymptotic(
    w: f64,
    kappa: i32,
    zeta: f64,
    r: f64,
) -> Result<DiracCoulombPair, MathError> {
    if !r.is_finite() || r <= 0.0 {
        return Err(MathError::InvalidDomain(format!(
            "radius r={r} must be finite and positive"
        )));
    }
    let delta_c = dirac_coulomb_phase(w, kappa, zeta)?;
    let p = (w * w - 1.0).sqrt();
    let x = p * r;
    let y = zeta * w / p;
    let eta = zeta / p;
    let gamma = (f64::from(kappa * kappa) - zeta * zeta).sqrt();

    let inv_x = 1.0 / x;
    let mut u_sum = Complex64::new(1.0, 0.0);
    let mut v_sum = Complex64::new(1.0, 0.0);

    let i_unit = Complex64::new(0.0, 1.0);
    let k_minus_i_eta = Complex64::new(f64::from(kappa), -eta);
    let k_plus_i_eta = Complex64::new(f64::from(kappa), eta);

    // n = 1 terms
    let mut d_n = (i_unit * k_plus_i_eta) * 0.5;
    let mut s_n = k_minus_i_eta * d_n;
    let mut x_pow = inv_x;
    let mut prev_norm = f64::INFINITY;

    for n in 1..=60 {
        if n > 1 {
            let nm1 = f64::from(n - 1);
            let num = (Complex64::new(nm1, -y) - gamma) * (Complex64::new(nm1, -y) + gamma);
            let den = Complex64::new(0.0, 2.0 * nm1);
            d_n *= num / den;
            s_n = (k_minus_i_eta / f64::from(n)) * d_n;
            x_pow *= inv_x;
        }
        let du = (s_n + d_n) * x_pow;
        let dv = (s_n - d_n) * x_pow;
        let term_norm = du.norm().max(dv.norm());
        if term_norm > prev_norm {
            break;
        }
        u_sum += du;
        v_sum += dv;
        prev_norm = term_norm;
        if term_norm < 1e-15 {
            break;
        }
    }

    let theta = x + y * (2.0 * x).ln() - FRAC_PI_2 * gamma + delta_c;
    let exp_i_theta = Complex64::from_polar(1.0, theta);
    let u_rot = exp_i_theta * u_sum;
    let v_rot = i_unit * exp_i_theta * v_sum;

    let norm_p = ((w + 1.0) / (std::f64::consts::PI * p)).sqrt();
    let norm_q = ((w - 1.0) / (std::f64::consts::PI * p)).sqrt();

    Ok(DiracCoulombPair {
        p_reg: norm_p * u_rot.re,
        q_reg: norm_q * v_rot.re,
        p_irreg: norm_p * u_rot.im,
        q_irreg: norm_q * v_rot.im,
        coulomb_phase: delta_c,
    })
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;

    #[test]
    fn dirac_coulomb_domain_validation() {
        assert!(dirac_coulomb_phase(1.0, -1, 0.1).is_err());
        assert!(dirac_coulomb_phase(2.0, 0, 0.1).is_err());
        assert!(dirac_coulomb_phase(2.0, -1, 1.2).is_err());
        assert!(dirac_coulomb_asymptotic(2.0, -1, 0.1, 0.0).is_err());
        assert!(dirac_coulomb_asymptotic(1.0, -1, 0.1, 10.0).is_err());
    }

    #[test]
    fn dirac_coulomb_wronskian_and_ode_satisfaction() {
        // Verify Wronskian = 1/pi and radial Dirac ODE satisfaction for both beta- (zeta > 0) and beta+ (zeta < 0)
        for &(w, kappa, zeta, r) in &[
            (2.0, -1, 0.2, 60.0),
            (1.5, 2, -0.15, 80.0),
            (3.0, -3, 0.5, 100.0),
            (1.2, -1, 0.0, 50.0),
        ] {
            let pair = dirac_coulomb_asymptotic(w, kappa, zeta, r).expect("valid");
            let wronskian = pair.p_reg * pair.q_irreg - pair.q_reg * pair.p_irreg;
            assert!(
                (wronskian - 1.0 / PI).abs() < 1e-12,
                "wronskian mismatch for w={w}, kappa={kappa}, zeta={zeta}: got {wronskian}"
            );

            // Central-difference check against radial Dirac ODE:
            // dP/dr = -(kappa/r) P + (W + 1 + zeta/r) Q
            // dQ/dr = -(W - 1 + zeta/r) P + (kappa/r) Q
            let h = 1.0e-5;
            let p_plus = dirac_coulomb_asymptotic(w, kappa, zeta, r + h).expect("valid");
            let p_minus = dirac_coulomb_asymptotic(w, kappa, zeta, r - h).expect("valid");
            let dp_num = (p_plus.p_reg - p_minus.p_reg) / (2.0 * h);
            let dq_num = (p_plus.q_reg - p_minus.q_reg) / (2.0 * h);
            let dp_ode = -(f64::from(kappa) / r) * pair.p_reg + (w + 1.0 + zeta / r) * pair.q_reg;
            let dq_ode = -(w - 1.0 + zeta / r) * pair.p_reg + (f64::from(kappa) / r) * pair.q_reg;
            assert!((dp_num - dp_ode).abs() < 1e-8);
            assert!((dq_num - dq_ode).abs() < 1e-8);
        }

        // Also exercise asymptotic optimal-truncation break (smaller r with high kappa)
        let small_r = dirac_coulomb_asymptotic(1.5, -5, 0.4, 8.0).expect("valid");
        assert!(small_r.p_reg.is_finite());
    }
}
