//! `241Pu`, measured with a magnetic micro-calorimeter (MAGNETO-ν).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::Arc;

use bspc_ensdf::ReferenceTable;
use rayon::prelude::*;
use serde::Deserialize;

use crate::model::{
    Detector, GATE_MODEL, MODELS, Measurement, Model, best_endpoint, chi_square, endpoint_scan,
    single_branch,
};

/// Data file below `benchmarks/golden/`.
pub const FILE: &str = "measured/pu241_lee2026.json";
/// The authors fit a resolution of 0.736(14) keV for Channel 0.
const DETECTOR: Detector = Detector {
    sigma: 0.736,
    step: 0.05,
    max: 24.0,
};
/// Fitted energies (keV). The authors report systematic effects below 6.5 keV. Above 35 keV there
/// are few counts, all from the background.
const RANGE: std::ops::Range<f64> = 6.5..35.0;
/// Endpoint (keV) that the authors find without the atomic overlap correction, which `bspc` does
/// not have. With this correction they find 22.273(33) keV.
const ENDPOINT: f64 = 22.04;
/// Largest accepted difference from that endpoint (keV): the error that the authors give.
const ENDPOINT_LIMIT: f64 = 0.033;
/// Largest accepted chi-square of the gate model (285 points; the published model gives 372).
const CHI2_LIMIT: f64 = 420.0;

#[derive(Debug, Deserialize)]
struct Data {
    energy_kev: Vec<f64>,
    counts: Vec<f64>,
    components: BTreeMap<String, Vec<f64>>,
}

impl Data {
    /// Measured counts with the background spectra, and the residuals of the published fit.
    fn measurement(&self) -> (Measurement, Vec<f64>) {
        let used: Vec<usize> = (0..self.energy_kev.len())
            .filter(|&i| RANGE.contains(&self.energy_kev[i]))
            .collect();
        let select = |v: &[f64]| -> Vec<f64> { used.iter().map(|&i| v[i]).collect() };
        let counts = select(&self.counts);
        let measurement = Measurement {
            energies_kev: select(&self.energy_kev),
            errors: counts.iter().map(|n| n.sqrt()).collect(),
            counts,
            backgrounds: self
                .components
                .iter()
                .filter(|(name, _)| *name != "pu241")
                .map(|(_, v)| select(v))
                .collect(),
        };
        let published = used
            .iter()
            .map(|&i| {
                let fit: f64 = self.components.values().map(|v| v[i]).sum();
                (self.counts[i] - fit) / self.counts[i].sqrt()
            })
            .collect();
        (measurement, published)
    }
}

/// One calculated spectrum with the endpoint that agrees best.
struct Row {
    name: &'static str,
    chi2: f64,
    /// Endpoint with the smallest chi-square and its statistical error (keV).
    endpoint: (f64, f64),
}

impl Row {
    fn new(model: &Model, measurement: &Measurement, table: &Arc<ReferenceTable>) -> Self {
        let engine = model.engine(table);
        let chi2 = |endpoint_kev: f64| {
            let ds = single_branch(94, 241, 0.0, endpoint_kev);
            let spectrum = DETECTOR.measure(&engine, &ds, &measurement.energies_kev);
            chi_square(&measurement.fit(&spectrum))
        };
        let endpoint = best_endpoint(&endpoint_scan(21.8, 0.05, 9), chi2);
        Self {
            name: model.name,
            chi2: chi2(endpoint.0),
            endpoint,
        }
    }
}

/// Comparison of all models with the measurement.
pub struct Comparison {
    points: usize,
    published_chi2: f64,
    rows: Vec<Row>,
}

impl Comparison {
    pub fn new(json: &str, table: &Arc<ReferenceTable>) -> Self {
        let data: Data = serde_json::from_str(json).expect("parse 241Pu data");
        let (measurement, published) = data.measurement();
        Self {
            points: measurement.counts.len(),
            published_chi2: chi_square(&published),
            rows: MODELS
                .par_iter()
                .map(|model| Row::new(model, &measurement, table))
                .collect(),
        }
    }

    /// Whether the gate model is within the limits.
    pub fn check(&self) -> bool {
        let row = &self.rows[GATE_MODEL];
        let gap = (row.endpoint.0 - ENDPOINT).abs();
        eprintln!(
            "241Pu gate: chi2 {:.1} (limit {CHI2_LIMIT}), endpoint difference {gap:.3} keV (limit \
             {ENDPOINT_LIMIT})",
            row.chi2
        );
        // Written so that a NaN result is a failure.
        row.chi2 <= CHI2_LIMIT && gap <= ENDPOINT_LIMIT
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
             | Published model, with atomic overlap | {:.0} | 22.273 ± 0.033 |\n\
             | Published model, without atomic overlap | not given | {ENDPOINT:.2} |\n",
            RANGE.start, RANGE.end, self.points, DETECTOR.sigma, self.published_chi2
        );
        for r in &self.rows {
            let _ = writeln!(
                md,
                "| `bspc`: {} | {:.0} | {:.3} ± {:.3} |",
                r.name, r.chi2, r.endpoint.0, r.endpoint.1
            );
        }
        md.push_str(
            "\n- The measurement needs the exchange correction: without it, χ² is much larger.\n\
             - `bspc` has no correction for atomic overlap, so compare its endpoint with 22.04 keV. \
             With the decay energy as the endpoint, the calculated spectrum ends about 0.2 keV too \
             high.\n\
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
