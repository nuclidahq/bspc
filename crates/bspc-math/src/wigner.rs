//! Wigner 3j, 6j, and 9j angular momentum recoupling symbols.
//!
//! All angular momentum arguments are passed as **doubled integers** (`two_j = 2*j`,
//! `two_m = 2*m`) so integer and half-integer spins are exact with zero floating-point
//! rounding error in triangle and parity selection rules.

use crate::gamma::ln_factorial;

/// Check the triangle inequality and integer-sum parity for doubled angular momenta `(2a, 2b, 2c)`.
#[inline]
const fn triangle_ok(two_a: i32, two_b: i32, two_c: i32) -> bool {
    if two_a < 0 || two_b < 0 || two_c < 0 {
        return false;
    }
    let sum = two_a + two_b + two_c;
    if sum % 2 != 0 {
        return false;
    }
    two_a + two_b >= two_c && two_a + two_c >= two_b && two_b + two_c >= two_a
}

/// Compute $\ln \Delta(a, b, c) = \frac{1}{2} \ln \frac{(a+b-c)!(a-b+c)!(-a+b+c)!}{(a+b+c+1)!}$.
#[inline]
fn ln_triangle_coeff(two_a: i32, two_b: i32, two_c: i32) -> f64 {
    let n1 = ((two_a + two_b - two_c) / 2) as u32;
    let n2 = ((two_a - two_b + two_c) / 2) as u32;
    let n3 = ((-two_a + two_b + two_c) / 2) as u32;
    let d = ((two_a + two_b + two_c) / 2 + 1) as u32;
    0.5 * (ln_factorial(n1) + ln_factorial(n2) + ln_factorial(n3) - ln_factorial(d))
}

/// Return $(-1)^n$ as `f64`.
#[inline]
pub(crate) const fn phase(n: i32) -> f64 {
    if n.rem_euclid(2) == 0 { 1.0 } else { -1.0 }
}

/// Compute the Wigner 3j symbol $\begin{pmatrix} j_1 & j_2 & j_3 \\ m_1 & m_2 & m_3 \end{pmatrix}$
/// using doubled integer arguments (`two_j = 2*j`, `two_m = 2*m`).
pub fn wigner_3j(
    two_j1: i32,
    two_j2: i32,
    two_j3: i32,
    two_m1: i32,
    two_m2: i32,
    two_m3: i32,
) -> f64 {
    if !triangle_ok(two_j1, two_j2, two_j3) {
        return 0.0;
    }
    if two_m1 + two_m2 + two_m3 != 0 {
        return 0.0;
    }
    if two_m1.abs() > two_j1 || two_m2.abs() > two_j2 || two_m3.abs() > two_j3 {
        return 0.0;
    }
    if (two_j1 - two_m1) % 2 != 0 || (two_j2 - two_m2) % 2 != 0 || (two_j3 - two_m3) % 2 != 0 {
        return 0.0;
    }

    let j1_p_m1 = ((two_j1 + two_m1) / 2) as u32;
    let j1_m_m1 = ((two_j1 - two_m1) / 2) as u32;
    let j2_p_m2 = ((two_j2 + two_m2) / 2) as u32;
    let j2_m_m2 = ((two_j2 - two_m2) / 2) as u32;
    let j3_p_m3 = ((two_j3 + two_m3) / 2) as u32;
    let j3_m_m3 = ((two_j3 - two_m3) / 2) as u32;

    let ln_pref = ln_triangle_coeff(two_j1, two_j2, two_j3)
        + 0.5
            * (ln_factorial(j1_p_m1)
                + ln_factorial(j1_m_m1)
                + ln_factorial(j2_p_m2)
                + ln_factorial(j2_m_m2)
                + ln_factorial(j3_p_m3)
                + ln_factorial(j3_m_m3));

    let a1 = (two_j1 + two_j2 - two_j3) / 2;
    let a2 = (two_j1 - two_m1) / 2;
    let a3 = (two_j2 + two_m2) / 2;
    let b1 = (two_j3 - two_j2 + two_m1) / 2;
    let b2 = (two_j3 - two_j1 - two_m2) / 2;

    let k_min = 0.max(-b1).max(-b2);
    let k_max = a1.min(a2).min(a3);

    let mut sum = 0.0;
    for k in k_min..=k_max {
        let ln_denom = ln_factorial(k as u32)
            + ln_factorial((a1 - k) as u32)
            + ln_factorial((a2 - k) as u32)
            + ln_factorial((a3 - k) as u32)
            + ln_factorial((b1 + k) as u32)
            + ln_factorial((b2 + k) as u32);
        sum += phase(k) * (ln_pref - ln_denom).exp();
    }

    phase((two_j1 - two_j2 - two_m3) / 2) * sum
}

/// Compute the Wigner 6j symbol $\begin{Bmatrix} j_1 & j_2 & j_3 \\ j_4 & j_5 & j_6 \end{Bmatrix}$
/// using doubled integer arguments (`two_j = 2*j`).
pub fn wigner_6j(
    two_j1: i32,
    two_j2: i32,
    two_j3: i32,
    two_j4: i32,
    two_j5: i32,
    two_j6: i32,
) -> f64 {
    if !triangle_ok(two_j1, two_j2, two_j3)
        || !triangle_ok(two_j1, two_j5, two_j6)
        || !triangle_ok(two_j4, two_j2, two_j6)
        || !triangle_ok(two_j4, two_j5, two_j3)
    {
        return 0.0;
    }

    let ln_pref = ln_triangle_coeff(two_j1, two_j2, two_j3)
        + ln_triangle_coeff(two_j1, two_j5, two_j6)
        + ln_triangle_coeff(two_j4, two_j2, two_j6)
        + ln_triangle_coeff(two_j4, two_j5, two_j3);

    let s1 = (two_j1 + two_j2 + two_j3) / 2;
    let s2 = (two_j1 + two_j5 + two_j6) / 2;
    let s3 = (two_j4 + two_j2 + two_j6) / 2;
    let s4 = (two_j4 + two_j5 + two_j3) / 2;

    let u1 = (two_j1 + two_j2 + two_j4 + two_j5) / 2;
    let u2 = (two_j2 + two_j3 + two_j5 + two_j6) / 2;
    let u3 = (two_j3 + two_j1 + two_j6 + two_j4) / 2;

    let k_min = s1.max(s2).max(s3).max(s4);
    let k_max = u1.min(u2).min(u3);

    let mut sum = 0.0;
    for k in k_min..=k_max {
        let ln_term = ln_pref + ln_factorial((k + 1) as u32)
            - ln_factorial((k - s1) as u32)
            - ln_factorial((k - s2) as u32)
            - ln_factorial((k - s3) as u32)
            - ln_factorial((k - s4) as u32)
            - ln_factorial((u1 - k) as u32)
            - ln_factorial((u2 - k) as u32)
            - ln_factorial((u3 - k) as u32);
        sum += phase(k) * ln_term.exp();
    }
    sum
}

/// Compute the Wigner 9j symbol
/// $\begin{Bmatrix} j_1 & j_2 & j_3 \\ j_4 & j_5 & j_6 \\ j_7 & j_8 & j_9 \end{Bmatrix}$
/// using doubled integer arguments (`two_j = 2*j`) via the 6j sum identity.
#[allow(clippy::too_many_arguments)]
pub fn wigner_9j(
    two_j1: i32,
    two_j2: i32,
    two_j3: i32,
    two_j4: i32,
    two_j5: i32,
    two_j6: i32,
    two_j7: i32,
    two_j8: i32,
    two_j9: i32,
) -> f64 {
    if !triangle_ok(two_j1, two_j2, two_j3)
        || !triangle_ok(two_j4, two_j5, two_j6)
        || !triangle_ok(two_j7, two_j8, two_j9)
        || !triangle_ok(two_j1, two_j4, two_j7)
        || !triangle_ok(two_j2, two_j5, two_j8)
        || !triangle_ok(two_j3, two_j6, two_j9)
    {
        return 0.0;
    }

    let two_x_min = (two_j1 - two_j9)
        .abs()
        .max((two_j4 - two_j8).abs())
        .max((two_j2 - two_j6).abs());
    let two_x_max = (two_j1 + two_j9).min(two_j4 + two_j8).min(two_j2 + two_j6);

    let mut sum = 0.0;
    let mut two_x = two_x_min;
    while two_x <= two_x_max {
        let term = f64::from(two_x + 1)
            * wigner_6j(two_j1, two_j4, two_j7, two_j8, two_j9, two_x)
            * wigner_6j(two_j2, two_j5, two_j8, two_j4, two_x, two_j6)
            * wigner_6j(two_j3, two_j6, two_j9, two_x, two_j1, two_j2);
        sum += phase(two_x) * term;
        two_x += 2;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wigner_3j_exact_values_and_selection_rules() {
        // Invalid triangle / negative / parity / m-sum / |m|>j
        assert!((wigner_3j(-1, 2, 2, 0, 0, 0)).abs() < 1e-15);
        assert!((wigner_3j(1, 2, 2, 0, 0, 0)).abs() < 1e-15); // odd sum
        assert!((wigner_3j(2, 2, 6, 0, 0, 0)).abs() < 1e-15); // triangle violated
        assert!((wigner_3j(2, 2, 2, 2, 0, 0)).abs() < 1e-15); // m sum != 0
        assert!((wigner_3j(2, 2, 2, 4, -2, -2)).abs() < 1e-15); // |m| > j
        assert!((wigner_3j(2, 2, 2, 1, -1, 0)).abs() < 1e-15); // j - m odd

        // (1 1 2; 0 0 0) = sqrt(2/15)
        let v1 = wigner_3j(2, 2, 4, 0, 0, 0);
        assert!((v1 - (2.0_f64 / 15.0).sqrt()).abs() < 1e-14);

        // (1/2 1/2 1; 1/2 -1/2 0) = 1/sqrt(6)
        let v2 = wigner_3j(1, 1, 2, 1, -1, 0);
        assert!((v2 - (1.0_f64 / 6.0).sqrt()).abs() < 1e-14);
    }

    #[test]
    fn wigner_3j_orthogonality() {
        // Sum_{m1, m2} (2 j3 + 1) (j1 j2 j3; m1 m2 m3)(j1 j2 j3'; m1 m2 m3) = delta(j3, j3')
        let two_j1 = 3; // 3/2
        let two_j2 = 5; // 5/2
        for two_j3 in [2, 4, 6, 8] {
            for two_j3p in [2, 4, 6, 8] {
                let two_m3 = 0;
                let mut sum = 0.0;
                let mut two_m1 = -two_j1;
                while two_m1 <= two_j1 {
                    let two_m2 = -two_m3 - two_m1;
                    sum += wigner_3j(two_j1, two_j2, two_j3, two_m1, two_m2, two_m3)
                        * wigner_3j(two_j1, two_j2, two_j3p, two_m1, two_m2, two_m3);
                    two_m1 += 2;
                }
                let lhs = f64::from(two_j3 + 1) * sum;
                let expected = if two_j3 == two_j3p { 1.0 } else { 0.0 };
                assert!((lhs - expected).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn wigner_6j_exact_values_and_orthogonality() {
        // Invalid triangles
        assert!((wigner_6j(2, 2, 6, 2, 2, 2)).abs() < 1e-15);

        // {1 1 1; 1 1 1} = 1/6
        assert!((wigner_6j(2, 2, 2, 2, 2, 2) - 1.0 / 6.0).abs() < 1e-14);
        // {1/2 1/2 1; 1/2 1/2 1} = 1/6
        assert!((wigner_6j(1, 1, 2, 1, 1, 2) - 1.0 / 6.0).abs() < 1e-14);

        // Orthogonality: sum_j (2j+1)(2j''+1) {j1 j2 j; j3 j4 j'} {j1 j2 j; j3 j4 j''} = delta
        let (two_j1, two_j2, two_j3, two_j4) = (3, 2, 3, 2); // 3/2, 1, 3/2, 1
        for two_jp in [1, 3, 5] {
            for two_jpp in [1, 3, 5] {
                let mut sum = 0.0;
                for two_j in [1, 3, 5] {
                    sum += f64::from(two_j + 1)
                        * f64::from(two_jpp + 1)
                        * wigner_6j(two_j1, two_j2, two_j, two_j3, two_j4, two_jp)
                        * wigner_6j(two_j1, two_j2, two_j, two_j3, two_j4, two_jpp);
                }
                let expected = if two_jp == two_jpp { 1.0 } else { 0.0 };
                assert!((sum - expected).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn wigner_9j_reduction_to_6j_and_invalid_triangles() {
        // Invalid triangles
        assert!((wigner_9j(2, 2, 6, 2, 2, 2, 2, 2, 2)).abs() < 1e-15);

        // Identity: {a b e; c d e; f f 0} = (-1)^(b+c+e+f) / sqrt((2e+1)(2f+1)) * {a b e; d c f}
        let (two_a, two_b, two_c, two_d, two_e, two_f) = (3, 2, 3, 2, 3, 2);
        let lhs = wigner_9j(two_a, two_b, two_e, two_c, two_d, two_e, two_f, two_f, 0);
        let sign = phase((two_b + two_c + two_e + two_f) / 2);
        let rhs = sign / (f64::from(two_e + 1) * f64::from(two_f + 1)).sqrt()
            * wigner_6j(two_a, two_b, two_e, two_d, two_c, two_f);
        assert!((lhs - rhs).abs() < 1e-13);
    }
}
