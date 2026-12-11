//! Bracketed 1D root finding via Brent's method.

use crate::error::MathError;

/// Find a root of `f(x) = 0` on the bracket `[a, b]` using Brent's method.
///
/// Requires `f(a)` and `f(b)` to have opposite signs (or either endpoint to be a root).
pub fn brent_root<F: Fn(f64) -> f64>(
    f: &F,
    a: f64,
    b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<f64, MathError> {
    brent_root_dyn(f, a, b, tol, max_iter)
}

fn brent_root_dyn(
    f: &dyn Fn(f64) -> f64,
    mut a: f64,
    mut b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<f64, MathError> {
    if !a.is_finite() || !b.is_finite() || tol <= 0.0 || max_iter == 0 {
        return Err(MathError::InvalidDomain(
            "invalid Brent root-finder arguments".to_string(),
        ));
    }

    let mut fa = f(a);
    let mut fb = f(b);

    if fa == 0.0 {
        return Ok(a);
    }
    if fb == 0.0 {
        return Ok(b);
    }
    if !fa.is_finite() || !fb.is_finite() || fa * fb > 0.0 {
        return Err(MathError::InvalidDomain(format!(
            "root is not bracketed: f({a})={fa:.3e}, f({b})={fb:.3e}"
        )));
    }

    let mut c = b;
    let mut fc = fb;
    let mut d = b - a;
    let mut e = d;

    for _ in 0..max_iter {
        if (fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0) {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if fc.abs() < fb.abs() {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }

        let tol1 = 2.0 * f64::EPSILON * b.abs() + 0.5 * tol;
        let xm = 0.5 * (c - b);
        if xm.abs() <= tol1 || fb == 0.0 {
            return Ok(b);
        }

        if e.abs() >= tol1 && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (mut p, mut q) = if (a - c).abs() < f64::EPSILON {
                (2.0 * xm * s, 1.0 - s)
            } else {
                let q0 = fa / fc;
                let r = fb / fc;
                (
                    s * (2.0 * xm * q0 * (q0 - r) - (b - a) * (r - 1.0)),
                    (q0 - 1.0) * (r - 1.0) * (s - 1.0),
                )
            };
            if p > 0.0 {
                q = -q;
            }
            p = p.abs();
            let bound1 = 3.0 * xm * q - (tol1 * q).abs();
            let bound2 = (e * q).abs();
            if 2.0 * p < bound1.min(bound2) {
                e = d;
                d = p / q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }

        a = b;
        fa = fb;
        if d.abs() > tol1 {
            b += d;
        } else {
            b += tol1.copysign(xm);
        }
        fb = f(b);
    }

    Err(MathError::ConvergenceFailure(format!(
        "Brent method did not converge in {max_iter} iterations"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brent_root_converges_and_handles_edge_cases() {
        // Invalid arguments, non-finite evaluations & unbracketed root
        assert!(brent_root(&f64::sin, f64::NAN, 1.0, 1e-12, 100).is_err());
        assert!(brent_root(&f64::sin, 0.0, 1.0, 0.0, 100).is_err());
        assert!(brent_root(&f64::sin, 0.0, 1.0, 1e-12, 0).is_err());
        assert!(brent_root(&|x| x * x + 1.0, -1.0, 1.0, 1e-12, 100).is_err());
        assert!(brent_root(&|_| f64::NAN, 0.0, 1.0, 1e-12, 100).is_err());
        assert!(
            brent_root(
                &|x| if x > 0.5 { f64::NAN } else { -1.0 },
                0.0,
                1.0,
                1e-12,
                100
            )
            .is_err()
        );

        // Exact endpoints
        assert!(
            (brent_root(&|x| x - 2.0, 2.0, 5.0, 1e-12, 10).expect("a=root") - 2.0).abs() < 1e-15
        );
        assert!(
            (brent_root(&|x| x - 5.0, 2.0, 5.0, 1e-12, 10).expect("b=root") - 5.0).abs() < 1e-15
        );

        // Smooth transcendental root: cos(x) - x = 0
        let r1 = brent_root(&|x| x.cos() - x, 0.0, 1.0, 1e-13, 100).expect("converges");
        assert!((r1.cos() - r1).abs() < 1e-12);

        // Steep polynomial triggering bisection fallback: x^9 - 0.5 = 0
        let r2 = brent_root(&|x| x.powi(9) - 0.5, 0.0, 2.0, 1e-13, 100).expect("converges");
        assert!((r2 - 0.5_f64.powf(1.0 / 9.0)).abs() < 1e-12);

        // Non-convergence with tiny iteration budget
        assert!(brent_root(&|x| x.powi(9) - 0.5, 0.0, 2.0, 1e-14, 1).is_err());
    }
}
