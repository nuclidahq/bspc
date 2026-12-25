//! `241Pu`, measured with a magnetic micro-calorimeter (MAGNETO-ν).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::Arc;

use bspc_ensdf::ReferenceTable;
use rayon::prelude::*;
use serde::Deserialize;

use crate::atomic_models::{CHECKED_MODEL, MODELS};
use crate::betashape::BetaShape;
use crate::detector::Detector;
use crate::fit::{EndpointScan, FittedEndpoint, Measurement, chi_square};
use crate::transition::{SpectrumModel, non_unique_branch, nuclide};

/// Data file below `benchmarks/golden/`.
pub const FILE: &str = "measured/pu241_lee2026.json";
/// `BetaShape` 2.2 spectrum below `benchmarks/golden/`.
pub const BETASHAPE_FILE: &str = "livechart/241pu.json";
/// The authors fit a resolution of 0.736(14) keV for Channel 0.
const DETECTOR: Detector = Detector {
    sigma: 0.736,
    step: 0.05,
    max: 24.0,
};
/// Fitted energies (keV). The authors report systematic effects below 6.5 keV. Above 35 keV there
/// are few counts, all from the background.
const FITTED_ENERGIES: std::ops::Range<f64> = 6.5..35.0;
/// Endpoint (keV) that the authors find with the atomic overlap correction. Without it they find
/// 22.04 keV.
const PUBLISHED_ENDPOINT_KEV: f64 = 22.273;
/// Error (keV) that the authors give, which is the largest accepted difference.
const ENDPOINT_LIMIT_KEV: f64 = 0.033;
/// Largest accepted chi-square of the checked model (285 points; the published model gives 372).
const CHI2_LIMIT: f64 = 420.0;

/// Endpoints for the fit of the endpoint.
const ENDPOINT_SCAN: EndpointScan = EndpointScan {
    start_kev: 21.6,
    step_kev: 0.05,
    count: 17,
};
/// Name of the 241Pu signal in the published fit. All other components are backgrounds.
const SIGNAL: &str = "pu241";

#[derive(Debug, Deserialize)]
struct PublishedData {
    energy_kev: Vec<f64>,
    counts: Vec<f64>,
    components: BTreeMap<String, Vec<f64>>,
}

impl PublishedData {
    /// Values of one curve at the energies that the fit uses.
    fn fitted_part(&self, curve: &[f64]) -> Vec<f64> {
        let points = self.energy_kev.iter().zip(curve);
        points
            .filter(|(energy, _)| FITTED_ENERGIES.contains(*energy))
            .map(|(_, &value)| value)
            .collect()
    }

    fn measurement(&self) -> Measurement {
        let counts = self.fitted_part(&self.counts);
        let backgrounds = self.components.iter().filter(|(name, _)| *name != SIGNAL);
        Measurement {
            energies_kev: self.fitted_part(&self.energy_kev),
            errors: counts.iter().map(|n| n.sqrt()).collect(),
            counts,
            backgrounds: backgrounds
                .map(|(_, background)| self.fitted_part(background))
                .collect(),
        }
    }

    /// Residuals of the published fit in standard deviations.
    fn published_residuals(&self) -> Vec<f64> {
        let residual_at = |i: usize| {
            let fit: f64 = self.components.values().map(|component| component[i]).sum();
            (self.counts[i] - fit) / self.counts[i].sqrt()
        };
        let residuals: Vec<f64> = (0..self.counts.len()).map(residual_at).collect();
        self.fitted_part(&residuals)
    }
}

/// Fit of one calculation to the measurement.
struct FitResult {
    name: String,
    best_endpoint: FittedEndpoint,
    /// Chi-square with the best endpoint.
    chi_square: f64,
}

impl FitResult {
    fn new(name: String, model: &dyn SpectrumModel, measurement: &Measurement) -> Self {
        let chi_square_at = |endpoint_kev: f64| {
            let decay = non_unique_branch(nuclide(94, 241), 1, 0.0, endpoint_kev);
            let spectrum = DETECTOR.measured_spectrum(model, &decay, &measurement.energies_kev);
            chi_square(&measurement.fit_residuals(&spectrum))
        };
        let best_endpoint = ENDPOINT_SCAN.best_endpoint(chi_square_at);
        Self {
            name,
            chi_square: chi_square_at(best_endpoint.energy_kev),
            best_endpoint,
        }
    }
}

/// Comparison of all models with the measurement.
pub struct Comparison {
    points: usize,
    published_chi_square: f64,
    betashape: FitResult,
    models: Vec<FitResult>,
}

impl Comparison {
    pub fn new(json: &str, betashape: &BetaShape, radii: &Arc<ReferenceTable>) -> Self {
        let published: PublishedData = serde_json::from_str(json).expect("parse 241Pu data");
        let measurement = published.measurement();
        Self {
            points: measurement.counts.len(),
            published_chi_square: chi_square(&published.published_residuals()),
            betashape: FitResult::new("BetaShape 2.2".into(), betashape, &measurement),
            models: MODELS
                .par_iter()
                .map(|model| {
                    let name = format!("`bspc`: {}", model.name);
                    FitResult::new(name, &model.engine(radii), &measurement)
                })
                .collect(),
        }
    }

    /// Whether the checked model is within the limits.
    pub fn is_within_limits(&self) -> bool {
        let checked = &self.models[CHECKED_MODEL];
        let chi_square = checked.chi_square;
        let difference_kev = (checked.best_endpoint.energy_kev - PUBLISHED_ENDPOINT_KEV).abs();
        eprintln!(
            "241Pu gate: chi2 {chi_square:.1} (limit {CHI2_LIMIT}), endpoint difference \
             {difference_kev:.3} keV (limit {ENDPOINT_LIMIT_KEV})"
        );
        // Written so that a NaN result is a failure.
        chi_square <= CHI2_LIMIT && difference_kev <= ENDPOINT_LIMIT_KEV
    }

    /// Section of the report.
    pub fn render(&self) -> String {
        let mut md = format!(
            "## ²⁴¹Pu\n\n\
             The MAGNETO-ν experiment measured ²⁴¹Pu with a magnetic micro-calorimeter. This \
             comparison uses Channel 0 between {} and {} keV ({} bins, 104 million decays in the \
             complete spectrum). As in the fit of the authors, the scales of the \
             calculated spectrum and of the three published backgrounds, and the endpoint, are free. \
             Each calculated spectrum is folded with a Gaussian that has the published standard \
             deviation, {} keV.\n\n\
             | Model | χ² | Best endpoint (keV) |\n\
             |---|---:|---:|\n\
             | Published model, with atomic overlap | {:.0} | {PUBLISHED_ENDPOINT_KEV:.3} ± {ENDPOINT_LIMIT_KEV:.3} |\n\
             | Published model, without atomic overlap | not given | 22.04 |\n",
            FITTED_ENERGIES.start,
            FITTED_ENERGIES.end,
            self.points,
            DETECTOR.sigma,
            self.published_chi_square
        );
        for model in std::iter::once(&self.betashape).chain(&self.models) {
            let _ = writeln!(
                md,
                "| {} | {:.0} | {:.3} ± {:.3} |",
                model.name,
                model.chi_square,
                model.best_endpoint.energy_kev,
                model.best_endpoint.error_kev
            );
        }
        md.push_str(
            "\n- The measurement needs the exchange correction: without it, χ² is much larger.\n\
             - BetaShape 2.2 does not agree with this measurement. Its spectrum is almost the same \
             as a spectrum without exchange and with the shape factor 1 − 1.9582W + 0.96078W² of an \
             older measurement (1 to 21 keV). That shape factor increases the density near the \
             endpoint by 17%, which this measurement does not show.\n\
             - All `bspc` models include the atomic overlap correction: the daughter atom keeps \
             0.22 keV of the decay energy. The authors use the same approximation, so their endpoint \
             is not an independent test of it.\n\
             - The errors of the `bspc` endpoints are statistical only. The error of the authors \
             includes the energy calibration.\n\
             - The authors calibrated the energy of this channel with their own endpoint, and \
             simulated the backgrounds from two and three simultaneous decays with their own beta \
             spectrum. The shape of the spectrum is therefore a mostly independent test. The \
             endpoint is a comparison with their model.\n\
             - The authors report systematic effects below 6.5 keV, so this range is left out. \
             Channel 1 is left out because its published backgrounds do not add up to the \
             published fit.\n",
        );
        md
    }
}
