//! Calculated spectra at the measured energies, for a series of endpoints.
//!
//! The figure tool fits the scale and the endpoint. Data, models, resolutions and endpoints are
//! those of the `measured_spectra` example.

use std::fs;
use std::path::Path;
use std::sync::Arc;

use bspc_engine::RadiativeKind;
use bspc_ensdf::{DecayDataset, ReferenceTable};
use bspc_nuclear::ExperimentalShapeRegistry;
use rayon::prelude::*;
use serde_json::{Value, json};

use crate::atomic_models::{CHECKED_MODEL, MODEL_WITHOUT_EXCHANGE, MODELS};
use crate::betashape::{BetaShape, SpectrumProperties};
use crate::detector::Detector;
use crate::transition::{SpectrumModel, non_unique_branch, nuclide};

/// Energy of the daughter level (keV). The detector adds it to the energy of the electron.
const PB210_LEVEL_KEV: f64 = 46.539;

struct Experiment {
    name: &'static str,
    betashape_file: &'static str,
    betashape_properties: SpectrumProperties,
    /// `None` when the bins are much wider than the resolution.
    detector: Option<Detector>,
    decay: fn(f64) -> DecayDataset,
    energies_kev: Vec<f64>,
    endpoints_kev: Vec<f64>,
}

/// `count` values from `start` in equal steps.
fn equal_steps(start: f64, step: f64, count: u32) -> Vec<f64> {
    (0..count).map(|i| start + step * f64::from(i)).collect()
}

fn experiments(golden: &Path) -> [Experiment; 3] {
    let measured_energies = |file: &str| -> Vec<f64> {
        let text = fs::read_to_string(golden.join("measured").join(file)).expect("measured data");
        let data: Value = serde_json::from_str(&text).expect("parse measured data");
        serde_json::from_value(data["energy_kev"].clone()).expect("energies")
    };
    let pb210_energies = measured_energies("pb210_zhang2026.json").into_iter();
    let pb210_energies = pb210_energies.map(|e| e - PB210_LEVEL_KEV);
    let tc99_shape = r#"{"entries": [{
        "parent_z": 43, "parent_a": 99, "daughter_level_kev": 0.0, "reference": "Reich (1974)",
        "param": {"Momentum": {"q2": 1.0, "p2": 0.54, "q4": 0.0, "q2p2": 0.0, "p4": 0.0}}
    }]}"#;
    let mut pb210_endpoints = equal_steps(15.3, 0.1, 21);
    pb210_endpoints.push(16.80);
    let mut tc99_endpoints = equal_steps(291.0, 0.5, 25);
    tc99_endpoints.push(295.82);
    [
        Experiment {
            name: "210Pb",
            betashape_file: "210pb.json",
            betashape_properties: SpectrumProperties {
                endpoint_correction_kev: -0.31,
                ..SpectrumProperties::default()
            },
            detector: Some(Detector {
                sigma: 0.142 / 2.354_82,
                step: 0.01,
                max: 17.5,
            }),
            decay: |endpoint| non_unique_branch(nuclide(82, 210), 1, PB210_LEVEL_KEV, endpoint),
            energies_kev: pb210_energies.filter(|e| (0.0..17.5).contains(e)).collect(),
            endpoints_kev: pb210_endpoints,
        },
        Experiment {
            name: "241Pu",
            betashape_file: "241pu.json",
            betashape_properties: SpectrumProperties::default(),
            detector: Some(Detector {
                sigma: 0.736,
                step: 0.05,
                max: 24.0,
            }),
            decay: |endpoint| non_unique_branch(nuclide(94, 241), 1, 0.0, endpoint),
            energies_kev: measured_energies("pu241_lee2026.json"),
            endpoints_kev: equal_steps(21.6, 0.05, 17),
        },
        Experiment {
            name: "99Tc",
            betashape_file: "99tc.json",
            betashape_properties: SpectrumProperties {
                shape_factors: Some(
                    ExperimentalShapeRegistry::from_json(tc99_shape).expect("shape factor"),
                ),
                radiative: RadiativeKind::None,
                ..SpectrumProperties::default()
            },
            detector: None,
            decay: |endpoint| non_unique_branch(nuclide(43, 99), 2, 0.0, endpoint),
            energies_kev: equal_steps(0.5, 1.0, 303),
            endpoints_kev: tc99_endpoints,
        },
    ]
}

impl Experiment {
    /// Spectrum for each endpoint.
    fn spectra(&self, model: &dyn SpectrumModel) -> Vec<Vec<f64>> {
        let spectrum = |&endpoint: &f64| {
            let decay = (self.decay)(endpoint);
            self.detector.as_ref().map_or_else(
                || model.density(&decay, &self.energies_kev),
                |detector| detector.measured_spectrum(model, &decay, &self.energies_kev),
            )
        };
        self.endpoints_kev.par_iter().map(spectrum).collect()
    }
}

pub fn calculate(golden: &Path, radii: &Arc<ReferenceTable>) -> Vec<Value> {
    let calculate_one = |mut experiment: Experiment| {
        let path = golden.join("livechart").join(experiment.betashape_file);
        let livechart = fs::read_to_string(path).expect("read livechart");
        let properties = std::mem::take(&mut experiment.betashape_properties);
        let betashape = BetaShape::new(&livechart, properties, radii);
        let without_exchange = MODELS[MODEL_WITHOUT_EXCHANGE].engine(radii);
        let with_exchange = MODELS[CHECKED_MODEL].engine(radii);
        json!({
            "nuclide": experiment.name,
            "energy_kev": experiment.energies_kev,
            "endpoints_kev": experiment.endpoints_kev,
            "betashape": experiment.spectra(&betashape),
            "without_exchange": experiment.spectra(&without_exchange),
            "with_exchange": experiment.spectra(&with_exchange),
        })
    };
    experiments(golden).into_iter().map(calculate_one).collect()
}
