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

impl CubicSpline {
    /// Construct a natural cubic spline from strictly increasing knots `x` and values `y`.
    pub fn new(x: Vec<f64>, y: Vec<f64>) -> Result<Self, MathError> {
        let n = x.len();
        if n != y.len() || n < 2 {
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
}
