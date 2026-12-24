//! `210Pb`, measured from 0 keV with a cryogenic micro-calorimeter.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::Arc;

use bspc_ensdf::{DecayDataset, ReferenceTable};
use rayon::prelude::*;
use serde::Deserialize;

use crate::model::{
    Detector, GATE_MODEL, MODELS, Measurement, Model, best_endpoint, chi_square, density,
    endpoint_scan, single_branch,
};

/// Data file below `benchmarks/golden/`.
pub const FILE: &str = "measured/pb210_zhang2026.json";
/// Energy of the `210Bi` level (keV). The detector adds it to the energy of each beta particle.
const LEVEL: f64 = 46.539;
/// Endpoint of the branch to that level (keV), measured in the same experiment: 16.80(20) keV.
const ENDPOINT: f64 = 16.80;
/// The resolution is 142 eV (full width at half maximum).
const DETECTOR: Detector = Detector {
    sigma: 0.142 / 2.354_82,
    step: 0.01,
    max: 17.5,
};
/// Largest accepted chi-square of the gate model (193 points; the published model gives 215).
const CHI2_LIMIT: f64 = 250.0;
/// Largest accepted difference from the published exchange correction (percentage points).
const EXCHANGE_LIMIT: f64 = 0.3;
/// Energies (keV) at which the exchange correction is compared.
const EXCHANGE_AT: [f64; 7] = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0];

#[derive(Debug, Deserialize)]
struct Data {
    energy_kev: Vec<f64>,
    counts: Vec<f64>,
    error_counts: Vec<f64>,
    components: BTreeMap<String, Vec<f64>>,
    exchange_energy_kev: Vec<f64>,
    exchange_percent: Vec<f64>,
}

impl Data {
    /// Measured counts minus the published background, and the published fit of the signal.
    fn signal(&self) -> (Measurement, Vec<f64>) {
        let published = &self.components["Pb210_ES"];
        let background = |i: usize| -> f64 {
            let others = self
                .components
                .iter()
                .filter(|(name, _)| *name != "Pb210_ES");
            others.map(|(_, v)| v[i]).sum()
        };
        // Below 0 keV there is only the tail of the detector response, which is not a Gaussian.
        // The authors leave out 58.5 to 60.5 keV, where the 241Am calibration peak is.
        let used: Vec<usize> = (0..self.energy_kev.len())
            .filter(|&i| {
                let e = self.energy_kev[i];
                e > LEVEL && e < LEVEL + DETECTOR.max && !(58.5..=60.5).contains(&e)
            })
            .collect();
        let measurement = Measurement {
            energies_kev: used.iter().map(|&i| self.energy_kev[i] - LEVEL).collect(),
            counts: used
                .iter()
                .map(|&i| self.counts[i] - background(i))
                .collect(),
            errors: used.iter().map(|&i| self.error_counts[i]).collect(),
            backgrounds: Vec::new(),
        };
        (measurement, used.iter().map(|&i| published[i]).collect())
    }

    /// Published exchange correction (percent) at [`EXCHANGE_AT`].
    fn exchange(&self) -> Vec<f64> {
        let at = |e: &f64| {
            let mut energies = self.exchange_energy_kev.iter();
            let i = energies.position(|x| (x - e).abs() < 1e-6);
            self.exchange_percent[i.expect("tabulated energy")]
        };
        EXCHANGE_AT.iter().map(at).collect()
    }
}

/// Result of a fit of the scale to the measured counts.
struct Fit {
    chi2: f64,
    /// Chi-square of the points below 1 keV, where atomic exchange is strongest.
    chi2_low: f64,
}

impl Fit {
    fn new(measurement: &Measurement, model: &[f64]) -> Self {
        let residuals = measurement.fit(model);
        let low = measurement
            .energies_kev
            .iter()
            .filter(|e| **e < 1.0)
            .count();
        Self {
            chi2: chi_square(&residuals),
            chi2_low: chi_square(&residuals[..low]),
        }
    }
}

/// One calculated spectrum.
struct Row {
    name: &'static str,
    fit: Fit,
    /// Endpoint with the smallest chi-square and its statistical error (keV).
    best_endpoint: (f64, f64),
    /// Exchange correction (percent) at [`EXCHANGE_AT`].
    exchange: Vec<f64>,
}

impl Row {
    fn new(model: &Model, measurement: &Measurement, table: &Arc<ReferenceTable>) -> Self {
        let engine = model.engine(table);
        let fit = |endpoint_kev: f64| {
            let ds = dataset(endpoint_kev);
            Fit::new(
                measurement,
                &DETECTOR.measure(&engine, &ds, &measurement.energies_kev),
            )
        };
        // The ratio of the spectra without normalization is the exchange correction.
        let ds = dataset(ENDPOINT);
        let (with, f_with) = density(&engine, &ds, &EXCHANGE_AT);
        let plain = model.engine_without_exchange(table);
        let (without, f_without) = density(&plain, &ds, &EXCHANGE_AT);
        let percent = |(a, b): (&f64, &f64)| 100.0 * (a * f_with / (b * f_without) - 1.0);
        Self {
            name: model.name,
            fit: fit(ENDPOINT),
            best_endpoint: best_endpoint(&endpoint_scan(15.3, 0.1, 21), |e| fit(e).chi2),
            exchange: with.iter().zip(&without).map(percent).collect(),
        }
    }
}

fn dataset(endpoint_kev: f64) -> DecayDataset {
    single_branch(82, 210, LEVEL, endpoint_kev)
}

/// Comparison of all models with the measurement.
pub struct Comparison {
    points: usize,
    published_fit: Fit,
    published_exchange: Vec<f64>,
    rows: Vec<Row>,
}

impl Comparison {
    pub fn new(json: &str, table: &Arc<ReferenceTable>) -> Self {
        let data: Data = serde_json::from_str(json).expect("parse 210Pb data");
        let (measurement, published) = data.signal();
        Self {
            points: measurement.counts.len(),
            published_fit: Fit::new(&measurement, &published),
            published_exchange: data.exchange(),
            rows: MODELS
                .par_iter()
                .map(|model| Row::new(model, &measurement, table))
                .collect(),
        }
    }

    /// Whether the gate model is within the limits.
    pub fn check(&self) -> bool {
        let row = &self.rows[GATE_MODEL];
        let gap = row
            .exchange
            .iter()
            .zip(&self.published_exchange)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        eprintln!(
            "210Pb gate: chi2 {:.1} (limit {CHI2_LIMIT}), exchange difference {gap:.2} points \
             (limit {EXCHANGE_LIMIT})",
            row.fit.chi2
        );
        // Written so that a NaN result is a failure.
        row.fit.chi2 <= CHI2_LIMIT && gap <= EXCHANGE_LIMIT
    }

    /// Section of the report.
    pub fn render(&self) -> String {
        let mut md = format!(
            "## ²¹⁰Pb from 0 keV\n\n\
             A cryogenic micro-calorimeter measured the ²¹⁰Pb branch to the 46.5 keV level of ²¹⁰Bi. \
             The detector adds the level energy to the beta energy, so the spectrum has no threshold. \
             The counts, errors, and background components are the published ones. Each calculated \
             spectrum is folded with a Gaussian of 142 eV (full width at half maximum), and only its \
             scale is fitted ({} points, endpoint {ENDPOINT:.2} keV from the same experiment).\n\n\
             | Model | χ² | χ² below 1 keV | Best endpoint (keV) |\n\
             |---|---:|---:|---:|\n\
             | Published model of the authors | {:.0} | {:.0} | 16.80 ± 0.20 |\n",
            self.points, self.published_fit.chi2, self.published_fit.chi2_low
        );
        for r in &self.rows {
            let _ = writeln!(
                md,
                "| `bspc`: {} | {:.0} | {:.0} | {:.2} ± {:.2} |",
                r.name, r.fit.chi2, r.fit.chi2_low, r.best_endpoint.0, r.best_endpoint.1
            );
        }
        md.push_str(
            "\nThe authors simulate the complete detector response. This comparison uses a Gaussian, \
             so a small difference in χ² from the published model is expected. Points below 0 keV \
             contain only the detector tail and are left out. The best endpoint is a separate fit; \
             its error is statistical only.\n\n\
             ### Exchange correction (percent)\n\n\
             This part compares two calculations.\n\n| Energy (keV) |",
        );
        for e in EXCHANGE_AT {
            let _ = write!(md, " {e} |");
        }
        md.push_str("\n|---|");
        md.push_str(&"---:|".repeat(EXCHANGE_AT.len()));
        let mut line = |name: &str, values: &[f64]| {
            let _ = write!(md, "\n| {name} |");
            for v in values {
                let _ = write!(md, " {v:.1} |");
            }
        };
        line("Published", &self.published_exchange);
        for r in self.rows.iter().filter(|r| r.exchange[0] > 0.0) {
            line(&format!("`bspc`: {}", r.name), &r.exchange);
        }
        md.push('\n');
        md
    }
}
