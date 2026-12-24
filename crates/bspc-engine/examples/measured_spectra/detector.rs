//! Response of a calorimeter to the energy of a beta particle.

use std::f64::consts::PI;

use bspc_engine::SpectrumEngine;
use bspc_ensdf::DecayDataset;

use crate::transition::CalculatedSpectrum;

/// A detector with a Gaussian energy resolution. All values are in keV.
pub struct Detector {
    /// Standard deviation of the resolution.
    pub sigma: f64,
    /// Step of the calculated spectrum before it is folded with the resolution.
    pub step: f64,
    /// Largest energy of the calculated spectrum.
    pub max: f64,
}

impl Detector {
    /// Calculated spectrum of a decay at the given energies, as this detector measures it.
    pub fn measured_spectrum(
        &self,
        engine: &SpectrumEngine,
        decay: &DecayDataset,
        energies_kev: &[f64],
    ) -> Vec<f64> {
        let steps = (self.max / self.step).round() as u32;
        let true_energies: Vec<f64> = (0..=steps).map(|i| f64::from(i) * self.step).collect();
        let true_density = CalculatedSpectrum::new(engine, decay, &true_energies).density;
        energies_kev
            .iter()
            .map(|&measured| self.fold_with_resolution(&true_density, measured))
            .collect()
    }

    /// Density at the energy `measured_kev`: the sum over all true energies, tabulated from 0 in
    /// steps of `step`, with the probability that the detector shows `measured_kev`.
    fn fold_with_resolution(&self, true_density: &[f64], measured_kev: f64) -> f64 {
        let sum: f64 = true_density
            .iter()
            .enumerate()
            .map(|(i, density)| {
                // The first point is the lower limit of the integral: trapezoid weight one half.
                let weight = if i == 0 { 0.5 } else { 1.0 };
                let true_kev = i as f64 * self.step;
                let deviation = (measured_kev - true_kev) / self.sigma;
                weight * density * (-0.5 * deviation * deviation).exp()
            })
            .sum();
        sum * self.step / (self.sigma * (2.0 * PI).sqrt())
    }
}
