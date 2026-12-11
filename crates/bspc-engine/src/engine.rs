//! High-level `SpectrumEngine` orchestrating ENSDF decay datasets, reference charge radii,
//! branch summation, and parallel batch evaluation via `rayon`.

use std::sync::Arc;

use bspc_ensdf::{DecayDataset, ReferenceTable, elton_rms_radius_fm};
use bspc_physics::{
    AnalyticalFermiModel, AnalyticalModels, AnalyticalShapeModel, BetaTransitionInput,
    BranchSpectrum, NoRadiative, NoScreening, RadiativeModel, RoseScreeningModel, ScreeningModel,
    SirlinRadiativeModel, compute_beta_branch,
};
use bspc_types::{DecayMode, EnergyGrid, Nuclide, TransitionClass};
use rayon::prelude::*;

use crate::config::PhysicsConfig;
use crate::error::EngineError;

/// Computed result for an individual beta branch within a decay dataset.
#[derive(Debug, Clone, PartialEq)]
pub struct BranchResult {
    /// Decay mode (`BetaMinus` or `BetaPlus`).
    pub mode: DecayMode,
    /// Transition forbiddenness classification.
    pub transition_class: TransitionClass,
    /// Daughter level excitation energy in keV.
    pub daughter_level_kev: f64,
    /// Maximum kinetic energy (endpoint) in keV.
    pub endpoint_kev: f64,
    /// Absolute branching intensity in percent.
    pub intensity_percent: f64,
    /// Computed branch spectrum and observables.
    pub spectrum: BranchSpectrum,
}

/// Intensity-weighted total decay spectrum and per-branch breakdown.
#[derive(Debug, Clone, PartialEq)]
pub struct DecayResult {
    /// Dataset identification string.
    pub dsid: String,
    /// Parent nuclide.
    pub parent: Nuclide,
    /// Daughter nuclide.
    pub daughter: Nuclide,
    /// Evaluation energy grid in keV.
    pub energy_kev: Vec<f64>,
    /// Intensity-weighted total normalized $\beta^\pm$ PDF ($\int N_\beta(E)\,dE = 1$ across beta branches).
    pub total_beta_pdf: Vec<f64>,
    /// Intensity-weighted total normalized neutrino/antineutrino PDF.
    pub total_neutrino_pdf: Vec<f64>,
    /// Intensity-weighted mean $\beta^\pm$ kinetic energy $\langle E_\beta \rangle$ in keV.
    pub mean_energy_kev: f64,
    /// Intensity-weighted mean neutrino energy $\langle E_\nu \rangle$ in keV.
    pub neutrino_mean_energy_kev: f64,
    /// Sum of absolute beta branching intensities in percent.
    pub total_beta_intensity_percent: f64,
    /// Per-branch spectrum results.
    pub branches: Vec<BranchResult>,
}

/// High-level, thread-safe (`Send + Sync`) beta-spectrum calculation engine.
#[derive(Debug, Clone)]
pub struct SpectrumEngine {
    config: PhysicsConfig,
    reference_table: Option<Arc<ReferenceTable>>,
}

impl SpectrumEngine {
    /// Create a new `SpectrumEngine` with the given `PhysicsConfig`.
    pub const fn new(config: PhysicsConfig) -> Self {
        Self {
            config,
            reference_table: None,
        }
    }

    /// Attach an AME2020 / Angeli-Marinova (2013) `ReferenceTable` for experimental nuclear charge radii.
    #[must_use]
    pub fn with_reference_table(mut self, table: Arc<ReferenceTable>) -> Self {
        self.reference_table = Some(table);
        self
    }

    /// Resolve equivalent uniform nuclear radius $R = \sqrt{5/3}\,R_{\text{rms}}$ in fm and its source.
    fn resolve_nuclear_radius(&self, daughter: Nuclide) -> (f64, String) {
        let rms_to_uniform = (5.0_f64 / 3.0).sqrt();
        if let Some(tbl) = &self.reference_table
            && let Some(entry) = tbl.get(daughter)
            && let Some(r_rms) = entry.charge_radius_fm
        {
            return (
                rms_to_uniform * r_rms,
                "Angeli-Marinova (2013) experimental R_rms".to_string(),
            );
        }
        let r_rms = elton_rms_radius_fm(daughter.a());
        (
            rms_to_uniform * r_rms,
            "Elton (1961) parameterization".to_string(),
        )
    }

    /// Compute the total and per-branch beta spectrum for a parsed ENSDF `DecayDataset`.
    pub fn compute_dataset(
        &self,
        dataset: &DecayDataset,
        grid: &EnergyGrid,
    ) -> Result<DecayResult, EngineError> {
        let fermi = AnalyticalFermiModel {
            include_finite_size: self.config.finite_nuclear_size,
        };
        let rose = RoseScreeningModel;
        let no_scr = NoScreening;
        let screening: &dyn ScreeningModel = if self.config.atomic_screening {
            &rose
        } else {
            &no_scr
        };
        let sirlin = SirlinRadiativeModel;
        let no_rad = NoRadiative;
        let radiative: &dyn RadiativeModel = if self.config.radiative_correction {
            &sirlin
        } else {
            &no_rad
        };
        let shape = AnalyticalShapeModel;

        let models = AnalyticalModels {
            fermi: &fermi,
            screening,
            radiative,
            shape: &shape,
        };

        let (r_fm, r_source) = self.resolve_nuclear_radius(dataset.daughter);
        let half_life_sec = dataset.parent.half_life_sec.map(|u| u.value);

        let mut branch_results = Vec::new();
        for b in &dataset.branches {
            if b.mode == DecayMode::ElectronCapture {
                continue;
            }
            let Some(ep) = b.endpoint_kev else {
                continue;
            };
            let intensity = b.intensity_percent.map_or(0.0, |u| u.value);
            if intensity <= 0.0 {
                continue;
            }
            let input = BetaTransitionInput {
                z_daughter: dataset.daughter.z(),
                mass_number: dataset.daughter.a(),
                mode: b.mode,
                transition_class: b.transition_class,
                endpoint_kev: ep.value,
                nuclear_radius_fm: r_fm,
                nuclear_radius_source: r_source.clone(),
                half_life_sec,
                intensity_percent: Some(intensity),
                include_recoil: self.config.nuclear_recoil,
            };
            let spectrum = compute_beta_branch(&input, grid, &models)?;
            branch_results.push(BranchResult {
                mode: b.mode,
                transition_class: b.transition_class,
                daughter_level_kev: b.daughter_level_kev.value,
                endpoint_kev: ep.value,
                intensity_percent: intensity,
                spectrum,
            });
        }

        if branch_results.is_empty() {
            return Err(EngineError::NoBetaBranches(dataset.dsid.clone()));
        }

        let total_intensity: f64 = branch_results.iter().map(|b| b.intensity_percent).sum();
        let n_pts = grid.len();
        let mut total_beta_pdf = vec![0.0; n_pts];
        let mut total_neutrino_pdf = vec![0.0; n_pts];
        let mut mean_energy_kev = 0.0;
        let mut neutrino_mean_energy_kev = 0.0;

        for br in &branch_results {
            let weight = br.intensity_percent / total_intensity;
            mean_energy_kev += weight * br.spectrum.mean_energy_kev;
            neutrino_mean_energy_kev += weight * br.spectrum.neutrino_mean_energy_kev;
            for i in 0..n_pts {
                total_beta_pdf[i] += weight * br.spectrum.beta_pdf[i];
                total_neutrino_pdf[i] += weight * br.spectrum.neutrino_pdf[i];
            }
        }

        Ok(DecayResult {
            dsid: dataset.dsid.clone(),
            parent: dataset.parent.nuclide,
            daughter: dataset.daughter,
            energy_kev: grid.as_kev().to_vec(),
            total_beta_pdf,
            total_neutrino_pdf,
            mean_energy_kev,
            neutrino_mean_energy_kev,
            total_beta_intensity_percent: total_intensity,
            branches: branch_results,
        })
    }

    /// Evaluate a batch of ENSDF decay datasets in parallel using `rayon`.
    pub fn compute_batch(
        &self,
        datasets: &[DecayDataset],
        grid: &EnergyGrid,
    ) -> Vec<Result<DecayResult, EngineError>> {
        datasets
            .par_iter()
            .map(|ds| self.compute_dataset(ds, grid))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use bspc_ensdf::parse_first_decay;

    use super::*;

    const CO60_ENSDF: &str = concat!(
        " 60NI    60CO B- DECAY (5.2711 Y)                                               \n",
        " 60CO  P 0.0         5+                5.2711 Y  8              2823.07   21    \n",
        " 60NI  N 1.0         1.0       1         1.0                                    \n",
        " 60NI  L 1332.508  4 2+                                                         \n",
        " 60NI  B 1490.56   210.12     3          14.7                                2U \n",
        " 60NI  L 2505.748  5 4+                                                         \n",
        " 60NI  B 317.32    2199.88    3          7.51                                   \n",
    );

    const FE55_ENSDF: &str = concat!(
        " 55MN    55FE EC DECAY (2.75614 Y)                                              \n",
        " 55FE  P 0.0         3/2-              2.75614 Y 41             231.12    18    \n",
        " 55MN  N 1.0         1.0       1         1.0                                    \n",
        " 55MN  L 0           5/2-               STABLE                                  \n",
        " 55MN  E                       100       5.988                                  \n",
    );

    #[test]
    fn computes_co60_multi_branch_and_batch_and_reference_radius() {
        let co60 = parse_first_decay(CO60_ENSDF).expect("parse co60");
        let fe55 = parse_first_decay(FE55_ENSDF).expect("parse fe55");
        let grid = EnergyGrid::linear_kev(0.0, 1500.0, 301).expect("grid");

        let csv = "z,n,radius,unc_r,qbm,qec,atomic_mass\n28,32,3.8118,0.0016,,,\n";
        let tbl = Arc::new(ReferenceTable::from_livechart_csv(csv).expect("csv"));

        let engine = SpectrumEngine::new(PhysicsConfig::analytical()).with_reference_table(tbl);
        let res = engine.compute_dataset(&co60, &grid).expect("co60");
        assert_eq!(res.branches.len(), 2);
        assert!(
            res.branches[0]
                .spectrum
                .provenance
                .nuclear_radius_source
                .contains("Angeli-Marinova")
        );
        // 60Co <E_beta> ~ 96 keV
        assert!((res.mean_energy_kev - 96.0).abs() < 3.0);

        // Bare Fermi preset + batch evaluation (co60 succeeds, pure-EC fe55 returns NoBetaBranches)
        let bare_engine = SpectrumEngine::new(PhysicsConfig::bare_fermi());
        let batch = bare_engine.compute_batch(&[co60, fe55], &grid);
        assert!(batch[0].is_ok());
        assert!(matches!(batch[1], Err(EngineError::NoBetaBranches(_))));
    }

    #[test]
    fn skips_branches_without_endpoint_or_zero_intensity() {
        let mut ds = parse_first_decay(CO60_ENSDF).expect("parse");
        ds.branches[0].endpoint_kev = None;
        ds.branches[1].intensity_percent = Some(bspc_types::Uncertain::exact(0.0));
        let grid = EnergyGrid::linear_kev(0.0, 400.0, 41).expect("grid");
        let engine = SpectrumEngine::new(PhysicsConfig::analytical());
        assert!(matches!(
            engine.compute_dataset(&ds, &grid),
            Err(EngineError::NoBetaBranches(_))
        ));

        // Propagate PhysicsError when a branch has an invalid non-positive endpoint
        ds.branches[0].endpoint_kev = Some(bspc_types::Uncertain::exact(-5.0));
        assert!(matches!(
            engine.compute_dataset(&ds, &grid),
            Err(EngineError::Physics(_))
        ));
    }
}
