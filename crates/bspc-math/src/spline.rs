//! Natural cubic spline interpolation in $O(n)$ construction and $O(\log n)$ evaluation.

use crate::error::MathError;

/// Natural cubic spline ($S''(x_0) = S''(x_{n-1}) = 0$) over a strictly increasing grid.
#[derive(Debug, Clone, PartialEq)]
pub struct CubicSpline {
    x: Vec<f64>,
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    d: Vec<f64>,
}

/// Validate spline knots `x` and values `y`.
fn validate_knots(x: &[f64], y: &[f64]) -> Result<(), MathError> {
    if x.len() != y.len() || x.len() < 2 {
        return Err(MathError::InvalidDomain(
            "cubic spline requires equal-length x and y with >= 2 points".to_string(),
        ));
    }
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        if !xi.is_finite() || !yi.is_finite() {
            return Err(MathError::InvalidDomain(
                "spline knots and values must be finite".to_string(),
            ));
        }
    }
    for w in x.windows(2) {
        if w[1] <= w[0] {
            return Err(MathError::InvalidDomain(
                "spline x knots must be strictly increasing".to_string(),
            ));
        }
    }
    Ok(())
}

/// Non-centered three-point shape-preserving endpoint slope (Fritsch & Butland 1984 / Moler).
fn pchip_endpoint_slope(h0: f64, h1: f64, del0: f64, del1: f64) -> f64 {
    let mut d = ((2.0 * h0 + h1) * del0 - h0 * del1) / (h0 + h1);
    if d * del0 <= 0.0 {
        d = 0.0;
    } else if del0 * del1 <= 0.0 && d.abs() > 3.0 * del0.abs() {
        d = 3.0 * del0;
    }
    d
}

impl CubicSpline {
    /// Construct a natural cubic spline from strictly increasing knots `x` and values `y`.
    pub fn new(x: Vec<f64>, y: Vec<f64>) -> Result<Self, MathError> {
        validate_knots(&x, &y)?;
        let n = x.len();
        let m = n - 1;
        let mut h = Vec::with_capacity(m);
        for i in 0..m {
            h.push(x[i + 1] - x[i]);
        }

        // Solve tridiagonal system for second-derivative coefficients c_i
        let mut c = vec![0.0; n];
        if n > 2 {
            let mut l = vec![1.0; n];
            let mut mu = vec![0.0; n];
            let mut z = vec![0.0; n];

            for i in 1..m {
                let alpha = 3.0 / h[i] * (y[i + 1] - y[i]) - 3.0 / h[i - 1] * (y[i] - y[i - 1]);
                l[i] = 2.0 * (x[i + 1] - x[i - 1]) - h[i - 1] * mu[i - 1];
                mu[i] = h[i] / l[i];
                z[i] = (alpha - h[i - 1] * z[i - 1]) / l[i];
            }

            for j in (0..m).rev() {
                c[j] = z[j] - mu[j] * c[j + 1];
            }
        }

        let mut b = vec![0.0; m];
        let mut d = vec![0.0; m];
        for i in 0..m {
            b[i] = (y[i + 1] - y[i]) / h[i] - h[i] * (c[i + 1] + 2.0 * c[i]) / 3.0;
            d[i] = (c[i + 1] - c[i]) / (3.0 * h[i]);
        }

        Ok(Self { x, a: y, b, c, d })
    }

    /// Construct a shape-preserving monotonic piecewise cubic Hermite spline (PCHIP,
    /// Fritsch & Carlson 1980 / Fritsch & Butland 1984) that never introduces overshoot
    /// or Gibbs ringing on steeply varying data.
    pub fn new_pchip(x: Vec<f64>, y: Vec<f64>) -> Result<Self, MathError> {
        validate_knots(&x, &y)?;
        let n = x.len();
        let m = n - 1;
        let mut h = Vec::with_capacity(m);
        let mut delta = Vec::with_capacity(m);
        for i in 0..m {
            let hi = x[i + 1] - x[i];
            h.push(hi);
            delta.push((y[i + 1] - y[i]) / hi);
        }

        let mut slopes = vec![0.0; n];
        if n == 2 {
            slopes[0] = delta[0];
            slopes[1] = delta[0];
        } else {
            slopes[0] = pchip_endpoint_slope(h[0], h[1], delta[0], delta[1]);
            for i in 1..m {
                if delta[i - 1] * delta[i] > 0.0 {
                    let w1 = 2.0 * h[i] + h[i - 1];
                    let w2 = h[i] + 2.0 * h[i - 1];
                    slopes[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i]);
                }
            }
            slopes[n - 1] = pchip_endpoint_slope(h[m - 1], h[m - 2], delta[m - 1], delta[m - 2]);
        }

        let mut b = Vec::with_capacity(m);
        let mut c = Vec::with_capacity(m);
        let mut d = Vec::with_capacity(m);
        for i in 0..m {
            let hi = h[i];
            b.push(slopes[i]);
            c.push((3.0 * delta[i] - 2.0 * slopes[i] - slopes[i + 1]) / hi);
            d.push((slopes[i] + slopes[i + 1] - 2.0 * delta[i]) / (hi * hi));
        }

        Ok(Self { x, a: y, b, c, d })
    }

    /// Locate segment index `i` such that `x[i] <= x_eval <= x[i+1]`, clamping at endpoints.
    #[inline]
    fn segment_index(&self, x_eval: f64) -> usize {
        let last_seg = self.x.len() - 2;
        if x_eval <= self.x[0] {
            return 0;
        }
        if x_eval >= self.x[last_seg + 1] {
            return last_seg;
        }
        match self.x.binary_search_by(|v| v.total_cmp(&x_eval)) {
            Ok(idx) => idx.min(last_seg),
            Err(idx) => idx - 1,
        }
    }

    /// Evaluate the spline $S(x)$ at `x_eval` (uses end-segment polynomial outside knot range).
    pub fn eval(&self, x_eval: f64) -> f64 {
        let i = self.segment_index(x_eval);
        let dx = x_eval - self.x[i];
        self.a[i] + dx * (self.b[i] + dx * (self.c[i] + dx * self.d[i]))
    }

    /// Evaluate the first derivative $S'(x)$ at `x_eval`.
    pub fn eval_deriv(&self, x_eval: f64) -> f64 {
        let i = self.segment_index(x_eval);
        let dx = x_eval - self.x[i];
        self.b[i] + dx * (2.0 * self.c[i] + 3.0 * self.d[i] * dx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spline_validation_rejects_bad_inputs() {
        assert!(CubicSpline::new(vec![0.0], vec![1.0]).is_err());
        assert!(CubicSpline::new(vec![0.0, 1.0], vec![1.0]).is_err());
        assert!(CubicSpline::new(vec![0.0, f64::NAN], vec![1.0, 2.0]).is_err());
        assert!(CubicSpline::new(vec![1.0, 1.0], vec![1.0, 2.0]).is_err());
    }

    #[test]
    fn spline_two_point_linear_and_cubic_accuracy() {
        // 2-point spline is exact linear interpolation
        let lin = CubicSpline::new(vec![0.0, 2.0], vec![1.0, 5.0]).expect("valid");
        assert!((lin.eval(1.0) - 3.0).abs() < 1e-14);
        assert!((lin.eval_deriv(1.0) - 2.0).abs() < 1e-14);
        // Out-of-bounds clamping to end segments
        assert!((lin.eval(-1.0) - (-1.0)).abs() < 1e-14);
        assert!((lin.eval(3.0) - 7.0).abs() < 1e-14);

        // Interpolate sin(x) on [0, pi] with 17 knots
        let n = 17;
        let xs: Vec<f64> = (0..n)
            .map(|i| std::f64::consts::PI * f64::from(i) / f64::from(n - 1))
            .collect();
        let ys: Vec<f64> = xs.iter().map(|&v| v.sin()).collect();
        let sp = CubicSpline::new(xs.clone(), ys).expect("valid");

        // Exact at knots
        for &xk in &xs {
            assert!((sp.eval(xk) - xk.sin()).abs() < 1e-14);
        }
        // Accurate at midpoints for both value and derivative
        let mid = 1.234;
        assert!((sp.eval(mid) - mid.sin()).abs() < 1e-4);
        assert!((sp.eval_deriv(mid) - mid.cos()).abs() < 1e-3);
    }

    #[test]
    fn pchip_preserves_monotonicity_and_covers_endpoint_cases() {
        assert!(CubicSpline::new_pchip(vec![0.0], vec![1.0]).is_err());
        // 2-point PCHIP is exact linear interpolation
        let p2 = CubicSpline::new_pchip(vec![0.0, 2.0], vec![1.0, 5.0]).expect("valid");
        assert!((p2.eval(1.0) - 3.0).abs() < 1e-14);

        // Steeply decaying step-like data where natural cubic spline rings below 0
        let xs = vec![0.0, 0.1, 0.2, 0.5, 1.0, 2.0];
        let ys = vec![1.0, 0.2, 0.02, 0.001, 0.0, 0.0];
        let pchip = CubicSpline::new_pchip(xs, ys).expect("valid");
        let mut prev = pchip.eval(0.0);
        for i in 1..=200 {
            let x = 2.0 * f64::from(i) / 200.0;
            let v = pchip.eval(x);
            assert!(v >= -1e-15, "PCHIP must not ring negative: v({x})={v}");
            assert!(v <= prev + 1e-14, "PCHIP must stay monotonic: {v} > {prev}");
            prev = v;
        }

        // Endpoint slope branches: sign reversal (d * del0 <= 0) and 3x clamp (del0 * del1 <= 0)
        assert_eq!(pchip_endpoint_slope(1.0, 1.0, 0.1, 1.0), 0.0);
        assert!((pchip_endpoint_slope(1.0, 1.0, 1.0, -10.0) - 3.0).abs() < 1e-14);
        // Non-monotonic interior knot sets slope to zero
        let peak = CubicSpline::new_pchip(vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 0.0]).expect("valid");
        assert!(peak.eval_deriv(1.0).abs() < 1e-14);
    }
}
