//! Spectra of all nuclides that the `LiveChart` calculates with `BetaShape` 2.2.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use bspc_engine::{ExchangeKind, PhysicsConfig, SpectrumEngine};
use bspc_ensdf::{DecayDataset, ReferenceTable};
use bspc_types::{DecayMode, EnergyGrid, TransitionClass};
use rayon::prelude::*;
use serde_json::{Value, json};

use crate::livechart::{LiveChartFile, build_dataset, read_reference};

/// Files with fewer energies are not compared.
const MIN_POINTS: usize = 10;

pub fn calculate(golden: &Path, radii: &Arc<ReferenceTable>) -> Vec<Value> {
    let engine = |config: PhysicsConfig| {
        // BetaShape 2.2 has no atomic overlap correction.
        let config = PhysicsConfig {
            atomic_overlap: false,
            ..config
        };
        SpectrumEngine::new(config).with_reference_table(Arc::clone(radii))
    };
    let standard = engine(PhysicsConfig::standard_dirac());
    let without_exchange = engine(PhysicsConfig {
        atomic_exchange: ExchangeKind::None,
        ..PhysicsConfig::standard_dirac()
    });
    let mut paths: Vec<_> = fs::read_dir(golden.join("livechart"))
        .expect("benchmark data is missing: run `python tools/harvest_benchmarks.py`")
        .map(|entry| entry.expect("entry").path())
        .collect();
    paths.sort();
    let modes = [("bm", DecayMode::BetaMinus), ("bp", DecayMode::BetaPlus)];
    let compare = |path: &std::path::PathBuf, (key, mode): (&str, DecayMode)| {
        let text = fs::read_to_string(path).expect("read livechart");
        let file: LiveChartFile = serde_json::from_str(&text).expect("parse livechart");
        let reference = read_reference(file.bin_beta.get(key)?);
        let decay = build_dataset(file.decay_rads.get(key)?, mode)?;
        if reference.energy_kev.len() < MIN_POINTS {
            return None;
        }
        let grid = EnergyGrid::from_vec(reference.energy_kev.clone()).expect("grid");
        let spectrum = |engine: &SpectrumEngine| {
            let result = engine.compute_dataset(&decay, &grid);
            result.expect("compute spectrum").total_beta_pdf
        };
        let endpoints = decay.branches.iter().filter_map(|b| b.endpoint_kev);
        Some(json!({
            "nuclide": file.nuclide,
            "mode": key,
            "z": decay.parent.nuclide.z().value(),
            "a": decay.parent.nuclide.a().value(),
            "class": dominant_class(&decay),
            "endpoint_kev": endpoints.map(|e| e.value).fold(0.0, f64::max),
            "bspc": spectrum(&standard),
            "bspc_without_exchange": spectrum(&without_exchange),
            "betashape": reference.density,
            "energy_kev": reference.energy_kev,
        }))
    };
    paths
        .par_iter()
        .flat_map_iter(|path| modes.into_iter().filter_map(|mode| compare(path, mode)))
        .collect()
}

/// Transition type that has the largest part of the intensity.
fn dominant_class(decay: &DecayDataset) -> String {
    let mut intensity: BTreeMap<String, f64> = BTreeMap::new();
    for branch in &decay.branches {
        let label = match branch.transition_class {
            TransitionClass::Allowed => "A".to_string(),
            TransitionClass::UniqueForbidden(order) => format!("{order}U"),
            TransitionClass::NonUniqueForbidden(order) => format!("{order}NU"),
        };
        *intensity.entry(label).or_default() += branch.intensity_percent.map_or(0.0, |i| i.value);
    }
    let largest = intensity.into_iter().max_by(|a, b| a.1.total_cmp(&b.1));
    largest.expect("at least one branch").0
}
