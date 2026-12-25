//! `99Tc`, measured by two laboratories with magnetic calorimeters.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::ops::Range;
use std::sync::Arc;

use bspc_ensdf::ReferenceTable;
use bspc_nuclear::ExperimentalShapeRegistry;
use rayon::prelude::*;
use serde::Deserialize;

use crate::atomic_models::{CHECKED_MODEL, MODELS};
use crate::betashape::BetaShape;
use crate::fit::{EndpointScan, FittedEndpoint, Measurement, chi_square};
use crate::transition::{SpectrumModel, non_unique_branch, nuclide};

/// Data file below `benchmarks/golden/`.
pub const FILE: &str = "measured/tc99_paulsen2024.json";
/// `BetaShape` 2.2 spectrum below `benchmarks/golden/`.
pub const BETASHAPE_FILE: &str = "livechart/99tc.json";
/// Fitted energies (keV). Below 6 keV the authors find more counts than they can explain. Above 280
/// keV the `BetaShape` spectrum is too near to its endpoint for a comparison.
const FITTED_ENERGIES: Range<f64> = 10.0..280.0;
/// Energy ranges (keV) below the fitted energies in which the counts are compared.
const LOW_ENERGY_RANGES: [Range<f64>; 5] = [1.0..2.0, 2.0..3.0, 3.0..4.0, 4.0..6.0, 6.0..10.0];
/// Endpoint (keV) and its error that the authors find.
const PUBLISHED_ENDPOINT_KEV: f64 = 295.82;
const PUBLISHED_ENDPOINT_ERROR_KEV: f64 = 0.16;
/// Largest accepted chi-square of the checked model for each measured point. It is larger than 1
/// because the LNHB counts between 12 and 20 keV are about 2% larger than the PTB counts.
const CHI2_PER_POINT_LIMIT: f64 = 1.5;
/// Endpoints for the fit of the endpoint.
const ENDPOINT_SCAN: EndpointScan = EndpointScan {
    start_kev: 291.0,
    step_kev: 0.5,
    count: 25,
};

/// A 1 keV bin is left out if its center is nearer than this (keV) to a calibration line.
const LINE_DISTANCE_KEV: f64 = 1.0;
/// Lines (keV) in both spectra: X-rays of gold and lead near the detectors.
const X_RAY_LINES_KEV: [f64; 7] = [66.99, 68.80, 77.98, 72.80, 74.97, 84.94, 87.3];
/// Lines (keV) in the PTB spectrum: gamma rays of `57Co`, then lines without the energy of a gold
/// X-ray that left the absorber.
const PTB_LINES_KEV: [f64; 8] = [14.42, 122.06, 136.47, 6.47, 6.96, 16.13, 53.26, 55.07];
/// Lines (keV) in the LNHB spectrum: caesium X-rays and gamma rays of `133Ba`, then lines without the
/// energy of a gold X-ray that left the absorber.
const LNHB_LINES_KEV: [f64; 16] = [
    30.63, 30.97, 35.05, 36.0, 53.16, 79.61, 81.00, 160.61, 223.24, 276.40, //
    224.87, 234.05, 235.86, 278.03, 287.21, 289.02,
];

#[derive(Debug, Deserialize)]
struct PublishedData {
    laboratories: BTreeMap<String, Histogram>,
}

/// Counts in bins of 1 keV.
#[derive(Debug, Deserialize)]
struct Histogram {
    energy_kev: Vec<f64>,
    counts: Vec<f64>,
    error_counts: Vec<f64>,
}

impl Histogram {
    /// The bins in an energy range that have no calibration line.
    fn measurement(&self, energies: &Range<f64>, lines_kev: &[f64]) -> Measurement {
        let is_free_of_lines = |energy: f64| {
            let mut lines = lines_kev.iter().chain(&X_RAY_LINES_KEV);
            lines.all(|line| (energy - line).abs() >= LINE_DISTANCE_KEV)
        };
        let bins: Vec<usize> = (0..self.energy_kev.len())
            .filter(|&i| energies.contains(&self.energy_kev[i]))
            .filter(|&i| is_free_of_lines(self.energy_kev[i]))
            .collect();
        let select = |values: &[f64]| bins.iter().map(|&i| values[i]).collect();
        Measurement {
            energies_kev: select(&self.energy_kev),
            counts: select(&self.counts),
            errors: select(&self.error_counts),
            backgrounds: Vec::new(),
        }
    }
}

/// Calculated density at the bin centers. The bins are much wider than the resolution of the
/// detectors (0.07 to 0.15 keV), so the resolution is not needed.
fn density(model: &dyn SpectrumModel, endpoint_kev: f64, energies_kev: &[f64]) -> Vec<f64> {
    let decay = non_unique_branch(nuclide(43, 99), 2, 0.0, endpoint_kev);
    model.density(&decay, energies_kev)
}

/// Fit of one calculation to the spectrum of one laboratory.
struct FitResult {
    chi_square: f64,
    points: usize,
    best_endpoint: FittedEndpoint,
}

impl FitResult {
    fn new(model: &dyn SpectrumModel, measurement: &Measurement) -> Self {
        let chi_square_at = |endpoint_kev: f64| {
            let spectrum = density(model, endpoint_kev, &measurement.energies_kev);
            chi_square(&measurement.fit_residuals(&spectrum))
        };
        let best_endpoint = ENDPOINT_SCAN.best_endpoint(chi_square_at);
        Self {
            chi_square: chi_square_at(best_endpoint.energy_kev),
            points: measurement.counts.len(),
            best_endpoint,
        }
    }

    fn chi_square_per_point(&self) -> f64 {
        self.chi_square / self.points as f64
    }

    /// Difference (keV) between the best endpoint and the published one.
    fn endpoint_difference(&self) -> f64 {
        (self.best_endpoint.energy_kev - PUBLISHED_ENDPOINT_KEV).abs()
    }

    fn is_within_limits(&self) -> bool {
        // Written so that a NaN result is a failure.
        self.chi_square_per_point() <= CHI2_PER_POINT_LIMIT
            && self.endpoint_difference() <= PUBLISHED_ENDPOINT_ERROR_KEV
    }
}

/// Results of one calculation for the spectrum of one laboratory.
struct LaboratoryResult {
    fit: FitResult,
    /// Measured excess (percent) over the calculation in each of [`LOW_ENERGY_RANGES`], where there
    /// are data.
    low_energy_excess: Vec<Option<f64>>,
}

/// Results of one calculation.
struct ModelResult {
    name: String,
    /// In the order of the names of the laboratories.
    laboratories: Vec<LaboratoryResult>,
}

impl ModelResult {
    fn new(name: String, model: &dyn SpectrumModel, published: &PublishedData) -> Self {
        let laboratories = published.laboratories.iter();
        let laboratories = laboratories
            .map(|(laboratory, histogram)| {
                let lines = calibration_lines(laboratory);
                LaboratoryResult {
                    fit: FitResult::new(model, &histogram.measurement(&FITTED_ENERGIES, lines)),
                    low_energy_excess: low_energy_excess(model, histogram, lines),
                }
            })
            .collect();
        Self { name, laboratories }
    }
}

/// The shape factor q² + 0.54p² (Reich and Schüpferling, 1974) that `BetaShape` 2.2 uses. It
/// contains the neutrino momentum q, so it depends on the endpoint.
pub fn betashape_shape_factors() -> ExperimentalShapeRegistry {
    let json = r#"{"entries": [{
        "parent_z": 43, "parent_a": 99, "daughter_level_kev": 0.0, "reference": "Reich (1974)",
        "param": {"Momentum": {"q2": 1.0, "p2": 0.54, "q4": 0.0, "q2p2": 0.0, "p4": 0.0}}
    }]}"#;
    ExperimentalShapeRegistry::from_json(json).expect("99Tc shape factor")
}

fn calibration_lines(laboratory: &str) -> &'static [f64] {
    match laboratory {
        "PTB" => &PTB_LINES_KEV,
        "LNHB" => &LNHB_LINES_KEV,
        _ => panic!("no calibration lines for {laboratory}"),
    }
}

/// Measured excess (percent) over the calculation in each of [`LOW_ENERGY_RANGES`]. The scale of
/// the calculation comes from [`FITTED_ENERGIES`], and the endpoint is the published one.
fn low_energy_excess(
    model: &dyn SpectrumModel,
    histogram: &Histogram,
    lines_kev: &[f64],
) -> Vec<Option<f64>> {
    let energies = LOW_ENERGY_RANGES[0].start..FITTED_ENERGIES.end;
    let measurement = histogram.measurement(&energies, lines_kev);
    let spectrum = density(model, PUBLISHED_ENDPOINT_KEV, &measurement.energies_kev);
    // Ratio of the measured to the calculated number of counts.
    let ratio_in = |range: &Range<f64>| {
        let bins = measurement.energies_kev.iter().enumerate();
        let bins = bins.filter(|(_, energy)| range.contains(energy));
        let (measured, calculated) = bins.fold((0.0, 0.0), |(measured, calculated), (i, _)| {
            (measured + measurement.counts[i], calculated + spectrum[i])
        });
        (calculated > 0.0).then_some(measured / calculated)
    };
    let scale = ratio_in(&FITTED_ENERGIES).expect("data in the fitted range");
    LOW_ENERGY_RANGES
        .iter()
        .map(|range| ratio_in(range).map(|ratio| 100.0 * (ratio / scale - 1.0)))
        .collect()
}

/// Comparison of all models with the measurements.
pub struct Comparison {
    laboratories: Vec<String>,
    betashape: ModelResult,
    models: Vec<ModelResult>,
}

impl Comparison {
    pub fn new(json: &str, betashape: &BetaShape, radii: &Arc<ReferenceTable>) -> Self {
        let published: PublishedData = serde_json::from_str(json).expect("parse 99Tc data");
        Self {
            laboratories: published.laboratories.keys().cloned().collect(),
            betashape: ModelResult::new("BetaShape 2.2".into(), betashape, &published),
            models: MODELS
                .par_iter()
                .map(|model| {
                    let name = format!("`bspc`: {}", model.name);
                    ModelResult::new(name, &model.engine(radii), &published)
                })
                .collect(),
        }
    }

    /// Whether the checked model is within the limits for both laboratories.
    pub fn is_within_limits(&self) -> bool {
        let results = &self.models[CHECKED_MODEL].laboratories;
        for (laboratory, LaboratoryResult { fit, .. }) in self.laboratories.iter().zip(results) {
            eprintln!(
                "99Tc gate, {laboratory}: chi2 per point {:.2} (limit {CHI2_PER_POINT_LIMIT}), \
                 endpoint difference {:.2} keV (limit {PUBLISHED_ENDPOINT_ERROR_KEV})",
                fit.chi_square_per_point(),
                fit.endpoint_difference()
            );
        }
        results.iter().all(|result| result.fit.is_within_limits())
    }

    fn all_models(&self) -> impl Iterator<Item = &ModelResult> {
        std::iter::once(&self.betashape).chain(&self.models)
    }

    /// Section of the report.
    pub fn render(&self) -> String {
        [self.render_fits(), self.render_low_energies()].concat()
    }

    fn render_fits(&self) -> String {
        let points: Vec<String> = self
            .laboratories
            .iter()
            .zip(&self.betashape.laboratories)
            .map(|(laboratory, result)| format!("{} for {laboratory}", result.fit.points))
            .collect();
        let mut md = format!(
            "## ⁹⁹Tc\n\n\
             Two laboratories, LNHB and PTB, measured ⁹⁹Tc with different magnetic calorimeters. \
             This comparison uses bins of 1 keV between {} and {} keV without the lines of the \
             calibration sources (number of points: {}). The scale and the endpoint of each \
             calculated spectrum are free. The authors find an endpoint of \
             {PUBLISHED_ENDPOINT_KEV:.2} ± {PUBLISHED_ENDPOINT_ERROR_KEV:.2} keV.\n\n\
             | Model |",
            FITTED_ENERGIES.start,
            FITTED_ENERGIES.end,
            points.join(", ")
        );
        for laboratory in &self.laboratories {
            let _ = write!(
                md,
                " χ², {laboratory} | Best endpoint (keV), {laboratory} |"
            );
        }
        md.push_str("\n|---|");
        md.push_str(&"---:|---:|".repeat(self.laboratories.len()));
        for model in self.all_models() {
            let _ = write!(md, "\n| {} |", model.name);
            for LaboratoryResult { fit, .. } in &model.laboratories {
                let endpoint = &fit.best_endpoint;
                let _ = write!(
                    md,
                    " {:.0} | {:.2} ± {:.2} |",
                    fit.chi_square, endpoint.energy_kev, endpoint.error_kev
                );
            }
        }
        md.push_str(
            "\n\n- Not independent: the shape factor q² + 0.644p² in `bspc` comes from fits of the \
             authors to these measurements above 70 keV. The spectrum from 10 to 70 keV tests the \
             exchange correction and the shape factor outside its fitted range.\n\
             - The measurement needs the exchange correction: without it, χ² is much larger.\n\
             - BetaShape 2.2 does not agree with these measurements. It uses q² + 0.54p² from a \
             measurement of 1974 (55 to 250 keV), and an endpoint of 297.5 keV. The authors \
             conclude that this shape is obsolete.\n\
             - The LNHB counts between 12 and 20 keV are about 2% larger than the PTB counts. This \
             increases χ² for LNHB in all models.\n\
             - χ² for PTB is smaller than the number of points, thus the errors are too large. The \
             article gives no errors. They are calculated here from the counts in the figure.\n\
             - The errors of the endpoints are statistical only.\n\n",
        );
        md
    }

    fn render_low_energies(&self) -> String {
        let mut md = format!(
            "### Measured excess below {} keV (percent)\n\n\
             Difference between the counts and each calculated spectrum, which has the published \
             endpoint and its scale from {} to {} keV. LNHB has no usable counts below 3 keV, \
             because the figure is cut off there.\n\n\
             | Model | Laboratory |",
            FITTED_ENERGIES.start, FITTED_ENERGIES.start, FITTED_ENERGIES.end
        );
        for range in &LOW_ENERGY_RANGES {
            let _ = write!(md, " {}–{} keV |", range.start, range.end);
        }
        md.push_str("\n|---|---|");
        md.push_str(&"---:|".repeat(LOW_ENERGY_RANGES.len()));
        for model in self.all_models() {
            for (laboratory, result) in self.laboratories.iter().zip(&model.laboratories) {
                let _ = write!(md, "\n| {} | {laboratory} |", model.name);
                for excess in &result.low_energy_excess {
                    let excess = excess.map_or("–".into(), |percent| format!("{percent:+.1}"));
                    let _ = write!(md, " {excess} |");
                }
            }
        }
        md.push_str(
            "\n\n- Both measured spectra are higher than each `bspc` spectrum below 6 keV. The \
             authors find the same with their own calculation, for ⁹⁹Tc and for ¹⁵¹Sm. They \
             suspect the calculation of the exchange correction.\n\
             - The size of the excess is not certain: between 3 and 9 keV the LNHB counts are 2% to \
             4% larger than the PTB counts. This difference is as large as the excess for PTB.\n\
             - The ²¹⁰Pb measurement above does not show such an excess.\n\
             - BetaShape is nearer to zero in part of this range because its shape factor gives \
             more electrons at low energy. It does not describe the spectrum above 10 keV.\n",
        );
        md
    }
}
