//! Calculated spectra and their fit to measured counts.

use std::sync::Arc;

use bspc_engine::{ExchangeKind, LeptonSolverKind, PhysicsConfig, RadiativeKind, SpectrumEngine};
use bspc_ensdf::{
    BranchContinuation, DecayBranch, DecayDataset, NormalizationRecord, ParentRecord,
    ReferenceTable,
};
use bspc_types::{
    AtomicNumber, DecayMode, EnergyGrid, MassNumber, Nuclide, TransitionClass, Uncertain,
};
use rayon::prelude::*;

/// One choice of the atomic model.
pub struct Model {
    pub name: &'static str,
    solver: LeptonSolverKind,
    exchange: ExchangeKind,
}

/// The atomic models that are compared with each measured spectrum.
pub const MODELS: [Model; 5] = [
    Model {
        name: "DHFS, no exchange",
        solver: LeptonSolverKind::DiracDhfs,
        exchange: ExchangeKind::None,
    },
    Model {
        name: "Molière, Mougeot exchange (`standard_dirac`)",
        solver: LeptonSolverKind::DiracMoliere,
        exchange: ExchangeKind::Mougeot,
    },
    Model {
        name: "Molière, Löwdin exchange (`high_precision`)",
        solver: LeptonSolverKind::DiracFermi2p,
        exchange: ExchangeKind::Lowdin,
    },
    Model {
        name: "DHFS, Mougeot exchange",
        solver: LeptonSolverKind::DiracDhfs,
        exchange: ExchangeKind::Mougeot,
    },
    Model {
        name: "DHFS, Löwdin exchange (`dhfs`)",
        solver: LeptonSolverKind::DiracDhfs,
        exchange: ExchangeKind::Lowdin,
    },
];

/// Position in [`MODELS`] of the model that the gates check.
pub const GATE_MODEL: usize = 3;

impl Model {
    pub fn engine(&self, table: &Arc<ReferenceTable>) -> SpectrumEngine {
        self.engine_with(self.exchange, table)
    }

    pub fn engine_without_exchange(&self, table: &Arc<ReferenceTable>) -> SpectrumEngine {
        self.engine_with(ExchangeKind::None, table)
    }

    fn engine_with(
        &self,
        atomic_exchange: ExchangeKind,
        table: &Arc<ReferenceTable>,
    ) -> SpectrumEngine {
        SpectrumEngine::new(PhysicsConfig {
            lepton_solver: self.solver,
            atomic_exchange,
            // A calorimeter also absorbs the photons, so this correction does not apply.
            radiative: RadiativeKind::None,
            ..PhysicsConfig::standard_dirac()
        })
        .with_reference_table(Arc::clone(table))
    }
}

pub fn nuclide(z: u8, a: u16) -> Nuclide {
    let mass = MassNumber::new(a).expect("mass number");
    Nuclide::new(AtomicNumber::new(z).expect("atomic number"), mass).expect("nuclide")
}

/// A dataset with one first-forbidden non-unique electron branch.
pub fn single_branch(z: u8, a: u16, level_kev: f64, endpoint_kev: f64) -> DecayDataset {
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

/// Density of a single-branch dataset and its phase-space integral.
pub fn density(engine: &SpectrumEngine, ds: &DecayDataset, grid: &[f64]) -> (Vec<f64>, f64) {
    let grid = EnergyGrid::from_vec(grid.to_vec()).expect("grid");
    let result = engine.compute_dataset(ds, &grid).expect("compute spectrum");
    let f = result.branches[0].spectrum.phase_space_f;
    (result.total_beta_pdf, f)
}

/// A detector with a Gaussian response. All values are in keV.
pub struct Detector {
    /// Standard deviation of the resolution.
    pub sigma: f64,
    /// Step of the calculated spectrum before it is folded with the resolution.
    pub step: f64,
    /// Largest energy of the calculated spectrum.
    pub max: f64,
}

impl Detector {
    /// Calculated spectrum of a dataset at the given energies, as this detector measures it.
    pub fn measure(
        &self,
        engine: &SpectrumEngine,
        ds: &DecayDataset,
        energies_kev: &[f64],
    ) -> Vec<f64> {
        let steps = (self.max / self.step).round() as u32;
        let grid: Vec<f64> = (0..=steps).map(|i| f64::from(i) * self.step).collect();
        let (pdf, _) = density(engine, ds, &grid);
        energies_kev.iter().map(|&e| self.fold(&pdf, e)).collect()
    }

    /// Fold a density, tabulated from 0 in steps of `step`, with the resolution.
    fn fold(&self, pdf: &[f64], at_kev: f64) -> f64 {
        let sum: f64 = pdf
            .iter()
            .enumerate()
            .map(|(i, y)| {
                // The first point is the lower limit of the integral: trapezoid weight one half.
                let weight = if i == 0 { 0.5 } else { 1.0 };
                let pull = (at_kev - i as f64 * self.step) / self.sigma;
                weight * y * (-0.5 * pull * pull).exp()
            })
            .sum();
        sum * self.step / (self.sigma * (2.0 * std::f64::consts::PI).sqrt())
    }
}

/// Measured counts with their errors, and background spectra with an unknown scale.
pub struct Measurement {
    pub energies_kev: Vec<f64>,
    pub counts: Vec<f64>,
    pub errors: Vec<f64>,
    pub backgrounds: Vec<Vec<f64>>,
}

impl Measurement {
    /// Weighted least-squares fit of the scales of `signal` and of each background.
    ///
    /// Returns the difference between counts and fit at each energy, in standard deviations.
    pub fn fit(&self, signal: &[f64]) -> Vec<f64> {
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let remove = |from: &mut [f64], unit: &[f64]| {
            let part = dot(from, unit);
            from.iter_mut().zip(unit).for_each(|(x, u)| *x -= part * u);
        };
        let weighted = |v: &[f64]| -> Vec<f64> {
            v.iter()
                .zip(&self.errors)
                .map(|(x, error)| x / error)
                .collect()
        };
        // Gram-Schmidt: the residual is the part of the counts orthogonal to all fitted spectra.
        let mut residual = weighted(&self.counts);
        let mut basis: Vec<Vec<f64>> = Vec::new();
        for spectrum in std::iter::once(signal).chain(self.backgrounds.iter().map(Vec::as_slice)) {
            let mut unit = weighted(spectrum);
            for b in &basis {
                remove(&mut unit, b);
            }
            let norm = dot(&unit, &unit).sqrt();
            for x in &mut unit {
                *x /= norm;
            }
            remove(&mut residual, &unit);
            basis.push(unit);
        }
        residual
    }
}

/// Sum of the squared residuals.
pub fn chi_square(residuals: &[f64]) -> f64 {
    residuals.iter().map(|r| r * r).sum()
}

/// Endpoint with the smallest chi-square, and its statistical error (keV).
///
/// `scan_kev` holds equally spaced endpoints. The result is the vertex of the parabola through the
/// smallest value and its two neighbours.
pub fn best_endpoint(scan_kev: &[f64], chi2: impl Fn(f64) -> f64 + Sync) -> (f64, f64) {
    let values: Vec<f64> = scan_kev.par_iter().map(|&e| chi2(e)).collect();
    let i = (1..values.len() - 1)
        .min_by(|&a, &b| values[a].total_cmp(&values[b]))
        .expect("at least three endpoints");
    let step = scan_kev[i + 1] - scan_kev[i];
    let (left, mid, right) = (values[i - 1], values[i], values[i + 1]);
    let curvature = left - 2.0 * mid + right;
    (
        scan_kev[i] + step * 0.5 * (left - right) / curvature,
        step * (2.0 / curvature).sqrt(),
    )
}

/// `count` equally spaced endpoints (keV).
pub fn endpoint_scan(start_kev: f64, step_kev: f64, count: u32) -> Vec<f64> {
    (0..count)
        .map(|i| start_kev + step_kev * f64::from(i))
        .collect()
}
