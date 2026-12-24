//! Comparative half-life $\log_{10}(f t)$, the measure of the strength of a transition.

/// $\log_{10}(f\,t)$ with the partial half-life $t = T_{1/2} / (I / 100)$ in seconds.
///
/// Returns `None` when the half-life or the intensity is unknown or not positive.
pub fn log_ft(
    phase_space_f: f64,
    half_life_sec: Option<f64>,
    intensity_percent: Option<f64>,
) -> Option<f64> {
    let half_life = half_life_sec.filter(|&t| t > 0.0)?;
    let intensity = intensity_percent.filter(|&i| i > 0.0)?;
    let partial_half_life = half_life * (100.0 / intensity);
    Some((phase_space_f * partial_half_life).log10())
}

#[cfg(test)]
mod tests {
    use super::log_ft;

    #[test]
    fn uses_the_partial_half_life_and_needs_positive_inputs() {
        // f = 10, t = 50 s / 5% = 1000 s
        let value = log_ft(10.0, Some(50.0), Some(5.0)).expect("known inputs");
        assert!((value - 4.0).abs() < 1e-12);
        for (half_life, intensity) in [
            (None, Some(5.0)),
            (Some(0.0), Some(5.0)),
            (Some(50.0), None),
            (Some(50.0), Some(0.0)),
        ] {
            assert!(log_ft(10.0, half_life, intensity).is_none());
        }
    }
}
