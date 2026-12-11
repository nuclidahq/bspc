//! High-precision real and complex Gamma functions and log-factorials.
//!
//! Uses the Paul Godfrey Lanczos approximation ($g = 7$, $N = 9$) with Euler's
//! reflection formula for $\operatorname{Re}(z) < 0.5$, achieving $\sim 10^{-15}$
//! relative accuracy across the complex plane.

use std::f64::consts::PI;

use num_complex::Complex64;

use crate::error::MathError;

/// Lanczos parameter $g = 7$.
const LANCZOS_G: f64 = 7.0;

/// Paul Godfrey Lanczos coefficients for $g = 7$, $N = 9$.
const LANCZOS_COEFFS: [f64; 9] = [
    0.999_999_999_999_809_9,
    676.520_368_121_885_1,
    -1_259.139_216_722_402_8,
    771.323_428_777_653_1,
    -176.615_029_162_140_6,
    12.507_343_278_686_905,
    -0.138_571_095_265_720_12,
    9.984_369_578_019_572e-6,
    1.505_632_735_149_311_6e-7,
];

/// Precomputed $\ln(n!)$ for $n = 0..=20$ for exact small-integer factorials.
const LN_FACTORIAL_TABLE: [f64; 21] = [
    0.0,
    0.0,
    std::f64::consts::LN_2,
    1.791_759_469_228_055,
    3.178_053_830_347_945_8,
    4.787_491_742_782_046,
    6.579_251_212_010_101,
    8.525_161_361_065_415,
    10.604_602_902_745_25,
    12.801_827_480_081_47,
    15.104_412_573_075_516,
    17.502_307_845_873_887,
    19.987_214_495_661_885,
    22.552_163_853_123_42,
    25.191_221_182_738_683,
    27.899_271_383_840_894,
    30.671_860_106_080_675,
    33.505_073_450_136_89,
    36.395_445_208_033_05,
    39.339_884_187_199_495,
    42.335_616_460_753_485,
];

/// Compute the principal-branch complex log-Gamma function $\ln \Gamma(z)$.
pub fn ln_gamma_complex(z: Complex64) -> Complex64 {
    if z.re < 0.5 {
        // Euler reflection: ln Gamma(z) = ln(pi) - ln(sin(pi * z)) - ln Gamma(1 - z)
        let pi_z = Complex64::new(PI, 0.0) * z;
        return Complex64::new(PI.ln(), 0.0)
            - pi_z.sin().ln()
            - ln_gamma_complex(Complex64::new(1.0, 0.0) - z);
    }

    let z_minus_1 = z - Complex64::new(1.0, 0.0);
    let mut x = Complex64::new(LANCZOS_COEFFS[0], 0.0);
    for (i, &c) in LANCZOS_COEFFS.iter().enumerate().skip(1) {
        x += Complex64::new(c, 0.0) / (z_minus_1 + Complex64::new(i as f64, 0.0));
    }

    let t = z_minus_1 + Complex64::new(LANCZOS_G + 0.5, 0.0);
    let half_ln_2pi = 0.5 * (2.0 * PI).ln();
    Complex64::new(half_ln_2pi, 0.0) + (z_minus_1 + Complex64::new(0.5, 0.0)) * t.ln() - t + x.ln()
}

/// Compute the real log-Gamma function $\ln \Gamma(x)$ for $x > 0$.
pub fn ln_gamma_real(x: f64) -> Result<f64, MathError> {
    if !x.is_finite() || x <= 0.0 {
        return Err(MathError::InvalidDomain(format!(
            "ln_gamma_real requires finite x > 0, got {x}"
        )));
    }
    Ok(ln_gamma_complex(Complex64::new(x, 0.0)).re)
}

/// Compute $\ln |\Gamma(a + i b)|^2 = 2 \operatorname{Re} \ln \Gamma(a + i b)$ directly in log-space.
///
/// Avoids floating-point underflow at large $|b|$ (e.g., high-$Z$, low-energy $\beta$ decay)
/// where $|\Gamma(\gamma + i y)|^2 \sim e^{-\pi |y|}$ would otherwise underflow before multiplying $e^{\pi y}$.
#[inline]
pub fn ln_gamma_mod_sq(a: f64, b: f64) -> f64 {
    2.0 * ln_gamma_complex(Complex64::new(a, b)).re
}

/// Compute $|\Gamma(a + i b)|^2$ directly via $\exp(2 \operatorname{Re} \ln \Gamma(a + i b))$.
///
/// Used directly in the relativistic Fermi function $F_0(Z, W) \propto |\Gamma(\gamma + i y)|^2$.
#[inline]
pub fn gamma_mod_sq(a: f64, b: f64) -> f64 {
    ln_gamma_mod_sq(a, b).exp()
}

/// Compute $\ln(n!)$ for any non-negative integer $n$.
#[inline]
pub fn ln_factorial(n: u32) -> f64 {
    if (n as usize) < LN_FACTORIAL_TABLE.len() {
        LN_FACTORIAL_TABLE[n as usize]
    } else {
        ln_gamma_complex(Complex64::new(f64::from(n) + 1.0, 0.0)).re
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_gamma_known_values_and_domain_errors() {
        assert!(ln_gamma_real(0.0).is_err());
        assert!(ln_gamma_real(-1.5).is_err());
        assert!(ln_gamma_real(f64::NAN).is_err());

        // Gamma(1) = 1 => ln = 0
        assert!(ln_gamma_real(1.0).expect("valid").abs() < 1e-14);
        // Gamma(0.5) = sqrt(pi)
        let lg_half = ln_gamma_real(0.5).expect("valid");
        assert!((lg_half.exp() - PI.sqrt()).abs() < 1e-14);
        // Gamma(0.25) exercises reflection branch (Re < 0.5)
        let lg_q = ln_gamma_real(0.25).expect("valid");
        assert!((lg_q.exp() - 3.625_609_908_221_908).abs() < 1e-13);
        // Gamma(6) = 120
        assert!((ln_gamma_real(6.0).expect("valid").exp() - 120.0).abs() < 1e-11);
    }

    #[test]
    fn complex_gamma_identities_to_machine_precision() {
        // |Gamma(1 + i y)|^2 = pi * y / sinh(pi * y)
        for &y in &[0.1, 0.5, 1.0, 2.5, 5.0, -1.7] {
            let exact = PI * y / (PI * y).sinh();
            let got = gamma_mod_sq(1.0, y);
            assert!(
                ((got - exact) / exact).abs() < 1e-13,
                "y={y}: got={got}, exact={exact}"
            );
        }

        // |Gamma(1/2 + i y)|^2 = pi / cosh(pi * y)
        for &y in &[0.2, 1.3, 3.0] {
            let exact = PI / (PI * y).cosh();
            let got = gamma_mod_sq(0.5, y);
            assert!(((got - exact) / exact).abs() < 1e-13);
        }

        // Functional equation Gamma(z + 1) = z * Gamma(z) in both half-planes
        for &z in &[Complex64::new(0.25, 1.5), Complex64::new(2.3, -0.8)] {
            let lhs = ln_gamma_complex(z + Complex64::new(1.0, 0.0)).exp();
            let rhs = z * ln_gamma_complex(z).exp();
            assert!((lhs - rhs).norm() / rhs.norm() < 1e-13);
        }
    }

    #[test]
    fn ln_factorial_table_and_large_n() {
        assert!((ln_factorial(0)).abs() < 1e-15);
        assert!((ln_factorial(5).exp() - 120.0).abs() < 1e-12);
        // n = 30 uses Lanczos branch
        let mut expected = 0.0;
        for k in 2..=30 {
            expected += f64::from(k).ln();
        }
        assert!((ln_factorial(30) - expected).abs() < 1e-13);
    }
}
