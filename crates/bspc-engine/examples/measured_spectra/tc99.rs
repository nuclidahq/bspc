//! `99Tc`, measured by two laboratories with magnetic calorimeters. Each one analysed both
//! measurements.

use std::fmt::Write as _;
use std::ops::Range;
use std::sync::Arc;

use bspc_engine::RadiativeKind;
use bspc_ensdf::ReferenceTable;
use bspc_nuclear::ExperimentalShapeRegistry;
use rayon::prelude::*;
use serde::Deserialize;

use crate::atomic_models::{CHECKED_MODEL, MODEL_WITHOUT_EXCHANGE, MODELS};
use crate::betashape::{BetaShape, SpectrumProperties};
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
const LOW_ENERGY_RANGES: [Range<f64>; 4] = [1.0..2.0, 2.0..4.0, 4.0..6.0, 6.0..10.0];
/// Endpoint (keV) and its error that the authors find.
const PUBLISHED_ENDPOINT_KEV: f64 = 295.82;
const PUBLISHED_ENDPOINT_ERROR_KEV: f64 = 0.16;
/// Largest accepted chi-square of the checked model for each measured point.
const CHI2_PER_POINT_LIMIT: f64 = 1.3;
/// Endpoints for the fit of the endpoint.
const ENDPOINT_SCAN: EndpointScan = EndpointScan {
    start_kev: 291.0,
    step_kev: 0.5,
    count: 25,
};

/// A 1 keV bin is left out if its center is nearer than this (keV) to a calibration line.
const LINE_DISTANCE_KEV: f64 = 1.0;
/// X-rays (keV) of the gold absorber. When one leaves the absorber, a gamma line has a second,
/// lower line without the energy of the X-ray.
const GOLD_X_RAYS_KEV: [f64; 3] = [66.99, 68.80, 77.98];
/// X-rays (keV) of the lead near the detectors.
const LEAD_X_RAYS_KEV: [f64; 4] = [72.80, 74.97, 84.94, 87.3];

/// The lines (keV) of one measurement that do not come from `99Tc`.
struct CalibrationLines {
    gamma_rays: &'static [f64],
    /// Other lines, without the X-rays of gold and lead.
    other: &'static [f64],
}

/// PTB used a `57Co` source. The other lines are lead X-rays without the energy of a gold X-ray.
const PTB_LINES: CalibrationLines = CalibrationLines {
    gamma_rays: &[14.42, 122.06, 136.47],
    other: &[6.47, 6.96, 16.13],
};
/// LNHB used a `133Ba` source. The other lines are caesium X-rays.
const LNHB_LINES: CalibrationLines = CalibrationLines {
    gamma_rays: &[53.16, 79.61, 81.00, 160.61, 223.24, 276.40, 302.85, 356.01],
    other: &[30.63, 30.97, 35.05, 36.0],
};

impl CalibrationLines {
    fn of_laboratory(name: &str) -> &'static Self {
        match name {
            "PTB" => &PTB_LINES,
            "LNHB" => &LNHB_LINES,
            _ => panic!("no calibration lines for {name}"),
        }
    }

    /// Whether a 1 keV bin at this energy (keV) is too near to a line.
    fn disturb(&self, energy: f64) -> bool {
        let is_near = |line: f64| (energy - line).abs() < LINE_DISTANCE_KEV;
        let is_near_gamma_ray_or_escape_line = |&gamma_ray: &f64| {
            is_near(gamma_ray)
                || GOLD_X_RAYS_KEV
                    .iter()
                    .any(|x_ray| is_near(gamma_ray - x_ray))
        };
        let mut other = [self.other, &GOLD_X_RAYS_KEV, &LEAD_X_RAYS_KEV]
            .into_iter()
            .flatten();
        self.gamma_rays.iter().any(is_near_gamma_ray_or_escape_line)
            || other.any(|&line| is_near(line))
    }
}

const FIT_NOTES: &str = "\
    - Not independent: the shape factor q² + 0.644p² in `bspc` comes from fits of the authors to \
    these measurements above 70 keV. The spectrum from 10 to 70 keV tests the exchange correction \
    and the shape factor outside its fitted range.\n\
    - The measurement needs the exchange correction: without it, χ² is much larger for each data \
    set.\n\
    - The LNHB analysis of the PTB data does not agree with the other three data sets, and no model \
    describes it well. The authors say that the PTB measurement stopped and was started again, \
    which caused inconsistencies in the data. PTB corrected them. LNHB used only the largest \
    continuous part, about three quarters of the data.\n\
    - BetaShape 2.2 does not agree with these measurements. It uses q² + 0.54p² from a measurement \
    of 1974 (55 to 250 keV), and an endpoint of 297.5 keV. The authors conclude that this shape is \
    obsolete.\n\
    - The article gives no errors. They are calculated here from the counts in the figure. For the \
    PTB analysis of the PTB data they are too large, because χ² per point is smaller than 1.\n\
    - The errors of the endpoints are statistical only.";

const LOW_ENERGY_NOTES: &str = "\
    - The excess below 6 keV depends more on the analysis than on the detector. From 4 to 6 keV it \
    is about 6% in both analyses of LNHB, and 1% to 3% in both analyses of PTB. These data thus \
    do not show clearly that the calculation is too low.\n\
    - The authors also find an excess below 6 keV with their own calculation, and a similar one for \
    ¹⁵¹Sm. They suggest that the calculation of the exchange correction can be the cause. The \
    ²¹⁰Pb measurement above does not show such an excess.\n\
    - BetaShape is nearer to zero in part of this range because its shape factor gives more \
    electrons at low energy. It does not describe the spectrum above 10 keV.";

#[derive(Debug, Deserialize)]
struct PublishedData {
    data_sets: Vec<DataSet>,
}

/// Data of one laboratory, analysed by the same or by the other laboratory.
#[derive(Debug, Deserialize)]
struct DataSet {
    measured_by: String,
    analysed_by: String,
    #[serde(flatten)]
    histogram: Histogram,
}

impl DataSet {
    fn name(&self) -> String {
        format!("{} data, {} analysis", self.measured_by, self.analysed_by)
    }

    /// Whether the laboratory analysed its own data.
    fn is_own_analysis(&self) -> bool {
        self.measured_by == self.analysed_by
    }

    /// The bins in an energy range without the calibration lines.
    fn measurement(&self, energies: &Range<f64>) -> Measurement {
        let lines = CalibrationLines::of_laboratory(&self.measured_by);
        let is_used = |energy: f64| energies.contains(&energy) && !lines.disturb(energy);
        self.histogram.measurement(is_used)
    }
}

/// Counts in bins of 1 keV.
#[derive(Debug, Deserialize)]
struct Histogram {
    energy_kev: Vec<f64>,
    counts: Vec<f64>,
    error_counts: Vec<f64>,
}

impl Histogram {
    /// The bins that are used, selected by the energy (keV) at their center.
    fn measurement(&self, is_used: impl Fn(f64) -> bool) -> Measurement {
        let bins: Vec<usize> = (0..self.energy_kev.len())
            .filter(|&i| is_used(self.energy_kev[i]))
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

/// Fit of one calculation to one data set.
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

/// Results of one calculation for one data set.
struct DataSetResult {
    fit: FitResult,
    /// Measured excess (percent) over the calculation in each of [`LOW_ENERGY_RANGES`], where there
    /// are data.
    low_energy_excess: Vec<Option<f64>>,
}

/// Results of one calculation.
struct ModelResult {
    name: String,
    /// In the order of the published data sets.
    data_sets: Vec<DataSetResult>,
}

impl ModelResult {
    fn new(name: String, model: &dyn SpectrumModel, published: &PublishedData) -> Self {
        let compare = |data_set: &DataSet| DataSetResult {
            fit: FitResult::new(model, &data_set.measurement(&FITTED_ENERGIES)),
            low_energy_excess: low_energy_excess(model, data_set),
        };
        Self {
            name,
            data_sets: published.data_sets.iter().map(compare).collect(),
        }
    }
}

/// The `BetaShape` spectrum has the shape factor q² + 0.54p² (Reich and Schüpferling, 1974). It
/// contains the neutrino momentum q, so it depends on the endpoint. The spectrum has no radiative
/// correction, like the other `LiveChart` spectra with a measured shape factor
/// (`docs/BETASHAPE.md`).
pub fn betashape_properties() -> SpectrumProperties {
    let shape_factor = r#"{"entries": [{
        "parent_z": 43, "parent_a": 99, "daughter_level_kev": 0.0, "reference": "Reich (1974)",
        "param": {"Momentum": {"q2": 1.0, "p2": 0.54, "q4": 0.0, "q2p2": 0.0, "p4": 0.0}}
    }]}"#;
    let shape_factors = ExperimentalShapeRegistry::from_json(shape_factor);
    SpectrumProperties {
        shape_factors: Some(shape_factors.expect("99Tc shape factor")),
        radiative: RadiativeKind::None,
        ..SpectrumProperties::default()
    }
}

/// Measured excess (percent) over the calculation in each of [`LOW_ENERGY_RANGES`]. The scale of
/// the calculation comes from [`FITTED_ENERGIES`], and the endpoint is the published one.
fn low_energy_excess(model: &dyn SpectrumModel, data_set: &DataSet) -> Vec<Option<f64>> {
    let energies = LOW_ENERGY_RANGES[0].start..FITTED_ENERGIES.end;
    let measurement = data_set.measurement(&energies);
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
    published: PublishedData,
    betashape: ModelResult,
    models: Vec<ModelResult>,
}

impl Comparison {
    pub fn new(json: &str, betashape: &BetaShape, radii: &Arc<ReferenceTable>) -> Self {
        let published: PublishedData = serde_json::from_str(json).expect("parse 99Tc data");
        Self {
            betashape: ModelResult::new("BetaShape 2.2".into(), betashape, &published),
            models: MODELS
                .par_iter()
                .map(|model| {
                    let name = format!("`bspc`: {}", model.name);
                    ModelResult::new(name, &model.engine(radii), &published)
                })
                .collect(),
            published,
        }
    }

    /// Whether the checked model is within the limits for the data sets that a laboratory made from
    /// its own data. The other two are cross-checks of the analysis.
    pub fn is_within_limits(&self) -> bool {
        let results = self.results_by_data_set(&self.models[CHECKED_MODEL]);
        let checked: Vec<_> = results
            .filter(|(data_set, _)| data_set.is_own_analysis())
            .collect();
        for (data_set, DataSetResult { fit, .. }) in &checked {
            eprintln!(
                "99Tc gate, {}: chi2 per point {:.2} (limit {CHI2_PER_POINT_LIMIT}), \
                 endpoint difference {:.2} keV (limit {PUBLISHED_ENDPOINT_ERROR_KEV})",
                data_set.name(),
                fit.chi_square_per_point(),
                fit.endpoint_difference()
            );
        }
        (checked.iter()).all(|(_, result)| result.fit.is_within_limits())
    }

    fn all_models(&self) -> impl Iterator<Item = &ModelResult> {
        std::iter::once(&self.betashape).chain(&self.models)
    }

    fn results_by_data_set<'a>(
        &'a self,
        model: &'a ModelResult,
    ) -> impl Iterator<Item = (&'a DataSet, &'a DataSetResult)> {
        self.published.data_sets.iter().zip(&model.data_sets)
    }

    /// Section of the report.
    pub fn render(&self) -> String {
        let fits = |value: fn(&FitResult) -> String| self.render_fits(value);
        format!(
            "## ⁹⁹Tc\n\n\
             Two laboratories, PTB and LNHB, measured ⁹⁹Tc with different magnetic calorimeters. \
             Each laboratory analysed its own data and the data of the other one. This comparison \
             uses bins of 1 keV between {} and {} keV without the lines of the calibration \
             sources. The scale and the endpoint of each calculated spectrum are free. The \
             authors find an endpoint of \
             {PUBLISHED_ENDPOINT_KEV:.2} ± {PUBLISHED_ENDPOINT_ERROR_KEV:.2} keV.\n\n\
             ### χ² per point\n\n{}\n\n\
             ### Best endpoint (keV)\n\n{}\n\n{FIT_NOTES}\n\n{}\n\n{LOW_ENERGY_NOTES}\n",
            FITTED_ENERGIES.start,
            FITTED_ENERGIES.end,
            fits(|fit| format!("{:.2}", fit.chi_square_per_point())),
            fits(|fit| {
                let endpoint = &fit.best_endpoint;
                format!("{:.2} ± {:.2}", endpoint.energy_kev, endpoint.error_kev)
            }),
            self.render_low_energies()
        )
    }

    /// Table with one value of each fit.
    fn render_fits(&self, value: fn(&FitResult) -> String) -> String {
        let mut md = String::from("| Model |");
        for (data_set, result) in self.results_by_data_set(&self.betashape) {
            let _ = write!(md, " {} ({} points) |", data_set.name(), result.fit.points);
        }
        md.push_str("\n|---|");
        md.push_str(&"---:|".repeat(self.published.data_sets.len()));
        for model in self.all_models() {
            let _ = write!(md, "\n| {} |", model.name);
            for result in &model.data_sets {
                let _ = write!(md, " {} |", value(&result.fit));
            }
        }
        md
    }

    fn render_low_energies(&self) -> String {
        let mut md = format!(
            "### Measured excess below {} keV (percent)\n\n\
             Difference between the counts and a calculated spectrum, which has the published \
             endpoint and its scale from {} to {} keV. The four models with exchange differ by \
             less than 0.5 points, so the table shows only one of them. A dash shows a range \
             without usable bins, because of calibration lines or because the figure is cut \
             off.\n\n\
             | Model | Data set |",
            FITTED_ENERGIES.start, FITTED_ENERGIES.start, FITTED_ENERGIES.end
        );
        for range in &LOW_ENERGY_RANGES {
            let _ = write!(md, " {}–{} keV |", range.start, range.end);
        }
        md.push_str("\n|---|---|");
        md.push_str(&"---:|".repeat(LOW_ENERGY_RANGES.len()));
        let without_exchange = &self.models[MODEL_WITHOUT_EXCHANGE];
        for model in [
            &self.betashape,
            without_exchange,
            &self.models[CHECKED_MODEL],
        ] {
            for (data_set, result) in self.results_by_data_set(model) {
                let _ = write!(md, "\n| {} | {} |", model.name, data_set.name());
                for excess in &result.low_energy_excess {
                    let excess = excess.map_or("–".into(), |percent| format!("{percent:+.1}"));
                    let _ = write!(md, " {excess} |");
                }
            }
        }
        md
    }
}
