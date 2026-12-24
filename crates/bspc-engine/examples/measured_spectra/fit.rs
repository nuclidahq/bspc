//! Least-squares fits of calculated spectra to measured counts.

use rayon::prelude::*;

/// Measured counts with their errors, and background spectra with an unknown scale.
pub struct Measurement {
    pub energies_kev: Vec<f64>,
    pub counts: Vec<f64>,
    pub errors: Vec<f64>,
    pub backgrounds: Vec<Vec<f64>>,
}

impl Measurement {
    /// Fit the scales of `signal` and of each background to the counts, and return the residual
    /// (counts minus fit) at each energy in standard deviations.
    pub fn fit_residuals(&self, signal: &[f64]) -> Vec<f64> {
        // The residual of a least-squares fit is the part of the counts that is orthogonal to all
        // fitted spectra (Gram-Schmidt).
        let mut residuals = self.in_standard_deviations(&self.counts);
        let mut fitted_directions: Vec<Vec<f64>> = Vec::new();
        for spectrum in std::iter::once(signal).chain(self.backgrounds.iter().map(Vec::as_slice)) {
            let mut direction = self.in_standard_deviations(spectrum);
            for earlier in &fitted_directions {
                subtract_projection(&mut direction, earlier);
            }
            let length = dot(&direction, &direction).sqrt();
            for x in &mut direction {
                *x /= length;
            }
            subtract_projection(&mut residuals, &direction);
            fitted_directions.push(direction);
        }
        residuals
    }

    fn in_standard_deviations(&self, values: &[f64]) -> Vec<f64> {
        let with_errors = values.iter().zip(&self.errors);
        with_errors.map(|(value, error)| value / error).collect()
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Remove the part of `vector` along `unit_vector`.
fn subtract_projection(vector: &mut [f64], unit_vector: &[f64]) {
    let projection = dot(vector, unit_vector);
    for (x, unit) in vector.iter_mut().zip(unit_vector) {
        *x -= projection * unit;
    }
}

/// Sum of the squared residuals.
pub fn chi_square(residuals: &[f64]) -> f64 {
    residuals.iter().map(|r| r * r).sum()
}

/// An endpoint energy with its statistical error (keV).
pub struct FittedEndpoint {
    pub energy_kev: f64,
    pub error_kev: f64,
}

/// Equally spaced endpoints at which chi-square is calculated.
pub struct EndpointScan {
    pub start_kev: f64,
    pub step_kev: f64,
    pub count: u32,
}

impl EndpointScan {
    /// Endpoint with the smallest chi-square: the vertex of the parabola through the smallest value
    /// and its two neighbours. Chi-square is larger by 1 at one standard error from it.
    pub fn best_endpoint(&self, chi_square_at: impl Fn(f64) -> f64 + Sync) -> FittedEndpoint {
        let endpoints: Vec<f64> = (0..self.count)
            .map(|i| self.start_kev + self.step_kev * f64::from(i))
            .collect();
        let values: Vec<f64> = endpoints.par_iter().map(|&e| chi_square_at(e)).collect();
        let lowest = (1..values.len() - 1)
            .min_by(|&a, &b| values[a].total_cmp(&values[b]))
            .expect("at least three endpoints");
        let (before, at_lowest, after) = (values[lowest - 1], values[lowest], values[lowest + 1]);
        let curvature = before - 2.0 * at_lowest + after;
        FittedEndpoint {
            energy_kev: endpoints[lowest] + self.step_kev * 0.5 * (before - after) / curvature,
            error_kev: self.step_kev * (2.0 / curvature).sqrt(),
        }
    }
}
