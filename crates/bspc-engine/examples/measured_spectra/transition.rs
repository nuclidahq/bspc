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

/// A dataset with one first-forbidden non-unique electron branch.
pub fn first_forbidden_branch(z: u8, a: u16, level_kev: f64, endpoint_kev: f64) -> DecayDataset {
    DecayDataset {
        dsid: "measured".to_string(),
        daughter: nuclide(z + 1, a),
        parent: ParentRecord {
            nuclide: nuclide(z, a),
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
            transition_class: TransitionClass::NonUniqueForbidden(1),
            ensdf_uniqueness: None,
            continuation: BranchContinuation::default(),
            diagnostics: Vec::new(),
        }],
    }
}

/// Calculated spectrum of a dataset with one branch.
pub struct CalculatedSpectrum {
    /// Density (1/keV), normalized to one decay.
    pub density: Vec<f64>,
    /// Phase-space integral, which is the scale before the normalization.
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
