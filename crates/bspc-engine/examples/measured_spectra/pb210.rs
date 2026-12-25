//! `210Pb`, measured from 0 keV with a cryogenic micro-calorimeter.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::Arc;

use bspc_ensdf::{DecayDataset, ReferenceTable};
use rayon::prelude::*;
use serde::Deserialize;

use crate::atomic_models::{AtomicModel, CHECKED_MODEL, MODELS};
use crate::betashape::{BetaShape, SpectrumProperties};
use crate::detector::Detector;
use crate::fit::{EndpointScan, FittedEndpoint, Measurement, chi_square};
use crate::transition::{CalculatedSpectrum, SpectrumModel, non_unique_branch, nuclide};

/// Data file below `benchmarks/golden/`.
pub const FILE: &str = "measured/pb210_zhang2026.json";
/// `BetaShape` 2.2 spectrum below `benchmarks/golden/`.
pub const BETASHAPE_FILE: &str = "livechart/210pb.json";
/// The `BetaShape` spectrum ends at 63.19 keV, but `LiveChart` gives an endpoint of 63.5 keV.
const BETASHAPE_ENDPOINT_CORRECTION_KEV: f64 = -0.31;
/// Energy of the `210Bi` level (keV). The detector adds it to the energy of each beta particle.
const LEVEL_KEV: f64 = 46.539;
/// Endpoint of the branch to that level (keV), measured in the same experiment: 16.80(20) keV.
const ENDPOINT_KEV: f64 = 16.80;
/// The resolution is 142 eV (full width at half maximum).
const DETECTOR: Detector = Detector {
    sigma: 0.142 / 2.354_82,
    step: 0.01,
    max: 17.5,
};
/// Endpoints for the separate fit of the endpoint.
const ENDPOINT_SCAN: EndpointScan = EndpointScan {
    start_kev: 15.3,
    step_kev: 0.1,
    count: 21,
};
/// Energies (keV) that the authors leave out, because the 241Am calibration peak is there.
const CALIBRATION_PEAK: std::ops::RangeInclusive<f64> = 58.5..=60.5;
/// Name of the 210Pb signal in the published fit. All other components are backgrounds.
const SIGNAL: &str = "Pb210_ES";
/// Largest accepted chi-square of the checked model (193 points; the published model gives 215).
const CHI2_LIMIT: f64 = 250.0;
/// Largest accepted difference from the published exchange correction (percentage points).
const EXCHANGE_LIMIT: f64 = 0.3;
/// Energies (keV) at which the exchange correction is compared.
const EXCHANGE_AT: [f64; 7] = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0];

/// Properties of the `BetaShape` spectrum.
pub fn betashape_properties() -> SpectrumProperties {
    SpectrumProperties {
        endpoint_correction_kev: BETASHAPE_ENDPOINT_CORRECTION_KEV,
        ..SpectrumProperties::default()
    }
}

#[derive(Debug, Deserialize)]
struct PublishedData {
    energy_kev: Vec<f64>,
    counts: Vec<f64>,
    error_counts: Vec<f64>,
    components: BTreeMap<String, Vec<f64>>,
    exchange_energy_kev: Vec<f64>,
    exchange_percent: Vec<f64>,
}

impl PublishedData {
    /// Positions of the energies that the fit uses.
    ///
    /// Below 0 keV there is only the tail of the detector response, which is not a Gaussian.
    fn fitted_points(&self) -> Vec<usize> {
        let beta_range = LEVEL_KEV..LEVEL_KEV + DETECTOR.max;
        let is_fitted = |energy: f64| {
            energy > beta_range.start
                && energy < beta_range.end
                && !CALIBRATION_PEAK.contains(&energy)
        };
        (0..self.energy_kev.len())
            .filter(|&i| is_fitted(self.energy_kev[i]))
            .collect()
    }

    /// Measured beta spectrum: the counts minus the published background.
    fn measurement(&self) -> Measurement {
        let background_at = |i: usize| -> f64 {
            let components = self.components.iter();
            let backgrounds = components.filter(|(name, _)| *name != SIGNAL);
            backgrounds.map(|(_, counts)| counts[i]).sum()
        };
        let select = |value_at: &dyn Fn(usize) -> f64| -> Vec<f64> {
            self.fitted_points().into_iter().map(value_at).collect()
        };
        Measurement {
            energies_kev: select(&|i| self.energy_kev[i] - LEVEL_KEV),
            counts: select(&|i| self.counts[i] - background_at(i)),
            errors: select(&|i| self.error_counts[i]),
            backgrounds: Vec::new(),
        }
    }

    /// Beta spectrum that the authors calculated.
    fn published_spectrum(&self) -> Vec<f64> {
        let spectrum = &self.components[SIGNAL];
        self.fitted_points().iter().map(|&i| spectrum[i]).collect()
    }

    /// Published exchange correction (percent) at [`EXCHANGE_AT`].
    fn exchange_correction(&self) -> Vec<f64> {
        let correction_at = |energy: &f64| {
            let mut energies = self.exchange_energy_kev.iter();
            let i = energies.position(|x| (x - energy).abs() < 1e-6);
            self.exchange_percent[i.expect("tabulated energy")]
        };
        EXCHANGE_AT.iter().map(correction_at).collect()
    }
}

/// Agreement of a spectrum with the measured counts, after a fit of its scale.
struct Agreement {
    chi_square: f64,
    /// Chi-square of the points below 1 keV, where atomic exchange is strongest.
    chi_square_below_1_kev: f64,
}

impl Agreement {
    fn new(measurement: &Measurement, spectrum: &[f64]) -> Self {
        let residuals = measurement.fit_residuals(spectrum);
        let points_below_1_kev = measurement.energies_kev.partition_point(|&e| e < 1.0);
        Self {
            chi_square: chi_square(&residuals),
            chi_square_below_1_kev: chi_square(&residuals[..points_below_1_kev]),
        }
    }
}

/// Fits of one calculation to the measurement.
struct FitResult {
    /// Agreement with the endpoint [`ENDPOINT_KEV`].
    agreement: Agreement,
    best_endpoint: FittedEndpoint,
    chi_square_at_best_endpoint: f64,
}

impl FitResult {
    fn new(model: &dyn SpectrumModel, measurement: &Measurement) -> Self {
        let agreement_with_endpoint = |endpoint_kev: f64| {
            let decay = pb210_decay(endpoint_kev);
            let spectrum = DETECTOR.measured_spectrum(model, &decay, &measurement.energies_kev);
            Agreement::new(measurement, &spectrum)
        };
        let chi_square_at = |endpoint_kev| agreement_with_endpoint(endpoint_kev).chi_square;
        let best_endpoint = ENDPOINT_SCAN.best_endpoint(chi_square_at);
        Self {
            agreement: agreement_with_endpoint(ENDPOINT_KEV),
            chi_square_at_best_endpoint: chi_square_at(best_endpoint.energy_kev),
            best_endpoint,
        }
    }

    fn table_row(&self, name: &str) -> String {
        format!(
            "| {name} | {:.0} | {:.0} | {:.2} ± {:.2} | {:.0} |\n",
            self.agreement.chi_square,
            self.agreement.chi_square_below_1_kev,
            self.best_endpoint.energy_kev,
            self.best_endpoint.error_kev,
            self.chi_square_at_best_endpoint
        )
    }
}

/// Results of one atomic model.
struct ModelResult {
    name: &'static str,
    fit: FitResult,
    /// Exchange correction (percent) at [`EXCHANGE_AT`].
    exchange_correction: Vec<f64>,
}

impl ModelResult {
    fn new(model: &AtomicModel, measurement: &Measurement, radii: &Arc<ReferenceTable>) -> Self {
        Self {
            name: model.name,
            fit: FitResult::new(&model.engine(radii), measurement),
            exchange_correction: exchange_correction(model, radii),
        }
    }
}

/// Exchange correction (percent) at [`EXCHANGE_AT`]: the ratio of the spectra with and without
/// exchange, before their normalization.
fn exchange_correction(model: &AtomicModel, radii: &Arc<ReferenceTable>) -> Vec<f64> {
    let decay = pb210_decay(ENDPOINT_KEV);
    let with = CalculatedSpectrum::new(&model.engine(radii), &decay, &EXCHANGE_AT);
    let without =
        CalculatedSpectrum::new(&model.engine_without_exchange(radii), &decay, &EXCHANGE_AT);
    let densities = with.density.iter().zip(&without.density);
    densities
        .map(|(density_with, density_without)| {
            let ratio = density_with * with.phase_space_integral
                / (density_without * without.phase_space_integral);
            100.0 * (ratio - 1.0)
        })
        .collect()
}

fn pb210_decay(endpoint_kev: f64) -> DecayDataset {
    non_unique_branch(nuclide(82, 210), 1, LEVEL_KEV, endpoint_kev)
}

/// Comparison of all models with the measurement.
pub struct Comparison {
    points: usize,
    published_agreement: Agreement,
    published_exchange: Vec<f64>,
    betashape: FitResult,
    models: Vec<ModelResult>,
}

impl Comparison {
    pub fn new(json: &str, betashape: &BetaShape, radii: &Arc<ReferenceTable>) -> Self {
        let published: PublishedData = serde_json::from_str(json).expect("parse 210Pb data");
        let measurement = published.measurement();
        Self {
            points: measurement.counts.len(),
            published_agreement: Agreement::new(&measurement, &published.published_spectrum()),
            published_exchange: published.exchange_correction(),
            betashape: FitResult::new(betashape, &measurement),
            models: MODELS
                .par_iter()
                .map(|model| ModelResult::new(model, &measurement, radii))
                .collect(),
        }
    }

    /// Whether the checked model is within the limits.
    pub fn is_within_limits(&self) -> bool {
        let checked = &self.models[CHECKED_MODEL];
        let chi_square = checked.fit.agreement.chi_square;
        let corrections = checked
            .exchange_correction
            .iter()
            .zip(&self.published_exchange);
        let largest_difference = corrections
            .map(|(calculated, published)| (calculated - published).abs())
            .fold(0.0, f64::max);
        eprintln!(
            "210Pb gate: chi2 {chi_square:.1} (limit {CHI2_LIMIT}), exchange difference \
             {largest_difference:.2} points (limit {EXCHANGE_LIMIT})"
        );
        // Written so that a NaN result is a failure.
        chi_square <= CHI2_LIMIT && largest_difference <= EXCHANGE_LIMIT
    }

    /// Section of the report.
    pub fn render(&self) -> String {
        [self.render_agreement(), self.render_exchange_correction()].concat()
    }

    fn render_agreement(&self) -> String {
        let mut md = format!(
            "## ²¹⁰Pb from 0 keV\n\n\
             A cryogenic micro-calorimeter measured the ²¹⁰Pb branch to the 46.5 keV level of ²¹⁰Bi. \
             The detector adds the level energy to the beta energy, so the spectrum has no threshold. \
             The counts, errors, and background components are the published ones. Each calculated \
             spectrum is folded with a Gaussian of 142 eV (full width at half maximum), and only its \
             scale is fitted ({} points, endpoint {ENDPOINT_KEV:.2} keV from the same experiment).\n\n\
             | Model | χ² | χ² below 1 keV | Best endpoint (keV) | χ² with best endpoint |\n\
             |---|---:|---:|---:|---:|\n\
             | Published model of the authors | {:.0} | {:.0} | 16.80 ± 0.20 | |\n",
            self.points,
            self.published_agreement.chi_square,
            self.published_agreement.chi_square_below_1_kev
        );
        md.push_str(&self.betashape.table_row("BetaShape 2.2"));
        for model in &self.models {
            md.push_str(&model.fit.table_row(&format!("`bspc`: {}", model.name)));
        }
        md.push_str(
            "\nThe authors simulate the complete detector response. This comparison uses a Gaussian, \
             so a small difference in χ² from the published model is expected. Points below 0 keV \
             contain only the detector tail and are left out. The best endpoint is a separate fit; \
             its error is statistical only.\n\n\
             **BetaShape 2.2** gives almost the same result as `bspc` without exchange. Its LiveChart \
             spectrum ends 0.31 keV below the endpoint in the LiveChart table, and this comparison \
             corrects that difference. The χ² with the best endpoint does not depend on this \
             correction. BetaShape 2.3 and later versions have newer atomic corrections, which \
             LiveChart does not use.\n\n",
        );
        md
    }

    fn render_exchange_correction(&self) -> String {
        let mut md = String::from(
            "### Exchange correction (percent)\n\n\
             This part compares two calculations.\n\n| Energy (keV) |",
        );
        for energy in EXCHANGE_AT {
            let _ = write!(md, " {energy} |");
        }
        md.push_str("\n|---|");
        md.push_str(&"---:|".repeat(EXCHANGE_AT.len()));
        let mut add_row = |name: &str, corrections: &[f64]| {
            let _ = write!(md, "\n| {name} |");
            for correction in corrections {
                let _ = write!(md, " {correction:.1} |");
            }
        };
        add_row("Published", &self.published_exchange);
        let has_exchange = |model: &&ModelResult| model.exchange_correction[0] > 0.0;
        for model in self.models.iter().filter(has_exchange) {
            add_row(
                &format!("`bspc`: {}", model.name),
                &model.exchange_correction,
            );
        }
        md.push('\n');
        md
    }
}
