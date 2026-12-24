//! Numerical quadrature: 16-point Gauss-Legendre, composite/adaptive integration, and discrete rules.

use crate::error::MathError;

/// Positive abscissas for 16-point Gauss-Legendre quadrature on $[-1, 1]$.
const GL16_X: [f64; 8] = [
    0.095_012_509_837_637_44,
    0.281_603_550_779_258_9,
    0.458_016_777_657_227_37,
    0.617_876_244_402_643_8,
    0.755_404_408_355_003,
    0.865_631_202_387_831_8,
    0.944_575_023_073_232_6,
    0.989_400_934_991_649_9,
];

/// Corresponding weights for 16-point Gauss-Legendre quadrature on $[-1, 1]$.
const GL16_W: [f64; 8] = [
    0.189_450_610_455_068_5,
    0.182_603_415_044_923_58,
    0.169_156_519_395_002_54,
    0.149_595_988_816_576_74,
    0.124_628_971_255_533_88,
    0.095_158_511_682_492_79,
    0.062_253_523_938_647_894,
    0.027_152_459_411_754_096,
];

/// Integrate `f` on `[a, b]` using a single 16-point Gauss-Legendre panel (exact for degree $\le 31$).
#[inline]
pub fn gauss_legendre_16<F: Fn(f64) -> f64>(f: &F, a: f64, b: f64) -> f64 {
    let mid = f64::midpoint(a, b);
    let half = 0.5 * (b - a);
    let mut sum = 0.0;
    for (&xi, &wi) in GL16_X.iter().zip(GL16_W.iter()) {
        let dx = half * xi;
        sum += wi * (f(mid - dx) + f(mid + dx));
    }
    half * sum
}

/// Integrate `f` on `[a, b]` using `panels` uniform 16-point Gauss-Legendre panels.
pub fn integrate_gl<F: Fn(f64) -> f64>(
    f: &F,
    a: f64,
    b: f64,
    panels: usize,
) -> Result<f64, MathError> {
    integrate_gl_dyn(f, a, b, panels)
}

fn integrate_gl_dyn(
    f: &dyn Fn(f64) -> f64,
    a: f64,
    b: f64,
    panels: usize,
) -> Result<f64, MathError> {
    if panels == 0 {
        return Err(MathError::InvalidDomain(
            "panels must be at least 1".to_string(),
        ));
    }
    if !a.is_finite() || !b.is_finite() {
        return Err(MathError::InvalidDomain(
            "integration bounds must be finite".to_string(),
        ));
    }
    let h = (b - a) / panels as f64;
    let mut total = 0.0;
    for i in 0..panels {
        let x0 = a + h * i as f64;
        let x1 = if i + 1 == panels { b } else { x0 + h };
        total += gauss_legendre_16(&f, x0, x1);
    }
    Ok(total)
}

/// Adaptive recursive Gauss-Legendre quadrature on `[a, b]` to absolute/relative tolerance.
pub fn integrate_adaptive<F: Fn(f64) -> f64>(
    f: &F,
    a: f64,
    b: f64,
    abs_tol: f64,
    rel_tol: f64,
    max_depth: u32,
) -> Result<f64, MathError> {
    integrate_adaptive_dyn(f, a, b, abs_tol, rel_tol, max_depth)
}

fn integrate_adaptive_dyn(
    f: &dyn Fn(f64) -> f64,
    a: f64,
    b: f64,
    abs_tol: f64,
    rel_tol: f64,
    max_depth: u32,
) -> Result<f64, MathError> {
    if !a.is_finite() || !b.is_finite() || abs_tol < 0.0 || rel_tol < 0.0 {
        return Err(MathError::InvalidDomain(
            "invalid adaptive integration bounds or tolerances".to_string(),
        ));
    }
    let whole = gauss_legendre_16(&f, a, b);
    adaptive_step(f, a, b, whole, abs_tol, rel_tol, max_depth)
}

fn adaptive_step(
    f: &dyn Fn(f64) -> f64,
    a: f64,
    b: f64,
    whole: f64,
    abs_tol: f64,
    rel_tol: f64,
    depth: u32,
) -> Result<f64, MathError> {
    let mid = f64::midpoint(a, b);
    let left = gauss_legendre_16(&f, a, mid);
    let right = gauss_legendre_16(&f, mid, b);
    let refined = left + right;
    let err = (refined - whole).abs();
    let target = abs_tol.max(rel_tol * refined.abs());
    if err <= target {
        return Ok(refined);
    }
    if depth == 0 {
        return Err(MathError::ConvergenceFailure(format!(
            "adaptive quadrature reached max_depth on [{a}, {b}] with err={err:.3e}"
        )));
    }
    let l = adaptive_step(f, a, mid, left, 0.5 * abs_tol, rel_tol, depth - 1)?;
    let r = adaptive_step(f, mid, b, right, 0.5 * abs_tol, rel_tol, depth - 1)?;
    Ok(l + r)
}

/// Composite trapezoidal rule on a discrete `(x, y)` grid with at least 2 points.
pub fn integrate_trapezoid(x: &[f64], y: &[f64]) -> Result<f64, MathError> {
    if x.len() != y.len() || x.len() < 2 {
        return Err(MathError::InvalidDomain(
            "trapezoid integration requires equal-length slices with >= 2 points".to_string(),
        ));
    }
    let mut sum = 0.0;
    for i in 0..(x.len() - 1) {
        sum += f64::midpoint(y[i], y[i + 1]) * (x[i + 1] - x[i]);
    }
    Ok(sum)
}

/// Composite Simpson rule on a discrete `(x, y)` grid with unequal steps and at least 2 points.
///
/// An odd number of intervals ends with one trapezoid.
pub fn integrate_simpson(x: &[f64], y: &[f64]) -> Result<f64, MathError> {
    let n = x.len();
    if n != y.len() || n < 2 {
        return Err(MathError::InvalidDomain(
            "Simpson integration requires equal-length slices with >= 2 points".to_string(),
        ));
    }
    let mut sum = 0.0;
    let mut i = 0;
    while i + 2 < n {
        let left = x[i + 1] - x[i];
        let right = x[i + 2] - x[i + 1];
        let both = left + right;
        sum += both / 6.0
            * ((2.0 - right / left) * y[i]
                + both.powi(2) / (left * right) * y[i + 1]
                + (2.0 - left / right) * y[i + 2]);
        i += 2;
    }
    if i + 1 < n {
        sum += 0.5 * (x[i + 1] - x[i]) * (y[i] + y[i + 1]);
    }
    Ok(sum)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;

    #[test]
    fn gauss_legendre_exact_for_high_degree_polynomial() {
        // Integral of x^30 on [0, 1] = 1/31
        let val = gauss_legendre_16(&|x| x.powi(30), 0.0, 1.0);
        assert!((val - 1.0 / 31.0).abs() < 1e-14);

        // Composite GL on sin(x) over [0, pi] = 2
        let s = integrate_gl(&f64::sin, 0.0, PI, 4).expect("valid");
        assert!((s - 2.0).abs() < 1e-14);

        assert!(integrate_gl(&f64::sin, 0.0, PI, 0).is_err());
        assert!(integrate_gl(&f64::sin, f64::NAN, PI, 2).is_err());
    }

    #[test]
    fn adaptive_quadrature_handles_peaked_integrand_and_errors() {
        // Integral of 1 / sqrt(x) on [1e-10, 1] = 2 * (1 - 1e-5)
        let exact = 2.0 * (1.0 - 1.0e-5);
        let got = integrate_adaptive(&|x| x.powf(-0.5), 1.0e-10, 1.0, 1e-10, 1e-10, 40)
            .expect("converges");
        assert!((got - exact).abs() < 1e-9);

        // Bad domain
        assert!(integrate_adaptive(&f64::sin, 0.0, f64::INFINITY, 1e-6, 1e-6, 5).is_err());
        // Max depth exhaustion (depth=0, left-peaked depth=1, right-peaked depth=1)
        assert!(integrate_adaptive(&|x| x.powf(-0.5), 1.0e-10, 1.0, 1e-15, 1e-15, 0).is_err());
        assert!(integrate_adaptive(&|x| x.powf(-0.5), 1.0e-10, 1.0, 1e-15, 1e-15, 1).is_err());
        assert!(
            integrate_adaptive(
                &|x| (1.0 - x).powf(-0.5),
                0.0,
                1.0 - 1.0e-10,
                1e-15,
                1e-15,
                1
            )
            .is_err()
        );
    }

    #[test]
    fn trapezoid_rule_validation_and_accuracy() {
        assert!(integrate_trapezoid(&[0.0], &[1.0]).is_err());
        assert!(integrate_trapezoid(&[0.0, 1.0], &[1.0]).is_err());
        // Integral of 2*x on [0, 3] = 9 (exact for trapezoid)
        let got = integrate_trapezoid(&[0.0, 1.0, 3.0], &[0.0, 2.0, 6.0]).expect("valid");
        assert!((got - 9.0).abs() < 1e-14);
    }
    #[test]
    fn simpson_rule_on_unequal_steps() {
        assert!(integrate_simpson(&[0.0], &[1.0]).is_err());
        assert!(integrate_simpson(&[0.0, 1.0], &[1.0]).is_err());
        // Exact for quadratics with an even number of intervals
        let x = [0.0, 1.0, 2.5];
        let y = x.map(|v: f64| v * v);
        let got = integrate_simpson(&x, &y).expect("valid");
        assert!((got - 2.5_f64.powi(3) / 3.0).abs() < 1e-12);
        // An odd number of intervals ends with a trapezoid (exact for linear integrands)
        let x = [0.0, 0.5, 1.75, 3.0];
        assert!((integrate_simpson(&x, &x).expect("valid") - 4.5).abs() < 1e-12);
    }
}
