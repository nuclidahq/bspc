//! Decay datasets with one branch, and their calculated spectra.

use bspc_engine::SpectrumEngine;
use bspc_ensdf::{
    BranchContinuation, DecayBranch, DecayDataset, NormalizationRecord, ParentRecord,
};
use bspc_types::{
    AtomicNumber, DecayMode, EnergyGrid, MassNumber, Nuclide, TransitionClass, Uncertain,
};

pub fn nuclide(z: u8, a: u16) -> Nuclide {
    let mass = MassNumber::new(a).expect("mass number");
    Nuclide::new(AtomicNumber::new(z).expect("atomic number"), mass).expect("nuclide")
}

/// A dataset with one non-unique electron branch of the given order of forbiddenness.
pub fn non_unique_branch(
    parent: Nuclide,
    forbiddenness: u8,
    level_kev: f64,
    endpoint_kev: f64,
) -> DecayDataset {
    let daughter = nuclide(parent.z().value() + 1, parent.a().value());
    DecayDataset {
        dsid: "measured".to_string(),
        daughter,
        parent: ParentRecord {
            nuclide: parent,
            level_energy_kev: Uncertain::exact(0.0),
            energy_offset: None,
            spin_parities: Vec::new(),
            half_life_sec: None,
            q_value_kev: None,
        },
        normalization: NormalizationRecord::default(),
        branches: vec![DecayBranch {
            mode: DecayMode::BetaMinus,
            daughter_level_kev: Uncertain::exact(level_kev),
            daughter_level_offset: None,
            daughter_spin_parities: Vec::new(),
            endpoint_kev: Some(Uncertain::exact(endpoint_kev)),
            intensity_percent: Some(Uncertain::exact(100.0)),
            log_ft: None,
            transition_class: TransitionClass::NonUniqueForbidden(forbiddenness),
            ensdf_uniqueness: None,
            continuation: BranchContinuation::default(),
            diagnostics: Vec::new(),
        }],
    }
}

/// A code or a model that calculates beta spectra.
pub trait SpectrumModel: Sync {
    /// Density (1/keV) at the given energies. Its scale is arbitrary.
    fn density(&self, decay: &DecayDataset, energies_kev: &[f64]) -> Vec<f64>;
}

impl SpectrumModel for SpectrumEngine {
    fn density(&self, decay: &DecayDataset, energies_kev: &[f64]) -> Vec<f64> {
        CalculatedSpectrum::new(self, decay, energies_kev).density
    }
}

/// Calculated spectrum of a dataset.
pub struct CalculatedSpectrum {
    /// Density (1/keV), normalized to one decay.
    pub density: Vec<f64>,
    /// Phase-space integral of the first branch, which is the scale before the normalization.
    pub phase_space_integral: f64,
}

impl CalculatedSpectrum {
    pub fn new(engine: &SpectrumEngine, decay: &DecayDataset, energies_kev: &[f64]) -> Self {
        let grid = EnergyGrid::from_vec(energies_kev.to_vec()).expect("grid");
        let result = engine.compute_dataset(decay, &grid);
        let result = result.expect("compute spectrum");
        Self {
            density: result.total_beta_pdf,
            phase_space_integral: result.branches[0].spectrum.phase_space_f,
        }
    }
}
