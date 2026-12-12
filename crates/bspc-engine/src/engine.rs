//! High-level `SpectrumEngine` orchestrating ENSDF decay datasets and parallel batch evaluation.
//!
//! Coordinates reference charge radii, numerical radial Dirac wavefunctions, atomic exchange,
//! Electron Capture, branch summation, and `rayon` batch execution.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use bspc_atomic::{
    DhfsPotential, FERMI_DIFFUSENESS_FM, Fermi2pNucleus, MoliereScreenedPotential, RadialPotential,
    UniformSphereNucleus,
};
use bspc_ensdf::{DecayDataset, ReferenceTable, elton_rms_radius_fm};
use bspc_nuclear::{
    ExperimentalShapeRegistry, NuclearMatrixElementProvider, ShapeFactorEntry,
    woods_saxon_first_non_unique_entry,
};
use bspc_physics::{
    AnalyticalFermiModel, AnalyticalModels, AnalyticalShapeModel, AtomicRelaxationResult,
    BetaTransitionInput, BranchSpectrum, CustomNuclearShapeModel, DiracExchangeModel,
    EcBranchResult, EcTransitionInput, ExchangeModel, ExchangeScheme, InternalBremsstrahlungResult,
    NoExchange, NoRadiative, NoScreening, RadiativeModel, RoseScreeningModel, ScreeningModel,
    ShapeFactorModel, SirlinHigherOrderRadiativeModel, SirlinRadiativeModel,
    TabulatedDiracFermiModel, TabulatedDiracShapeModel, atomic_binding_mismatch_kev,
    compute_beta_branch, compute_ec_branch, compute_ec_relaxation, compute_internal_bremsstrahlung,
};
use bspc_types::constants::kev_to_total_w;
use bspc_types::{AtomicNumber, DecayMode, EnergyGrid, Nuclide, TransitionClass};
use rayon::prelude::*;

use crate::config::{ExchangeKind, LeptonSolverKind, PhysicsConfig, RadiativeKind};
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

/// Computed result for an individual Electron Capture branch within a decay dataset.
#[derive(Debug, Clone, PartialEq)]
pub struct EcBranchOutput {
    /// Transition forbiddenness classification.
    pub transition_class: TransitionClass,
    /// Daughter level excitation energy in keV.
    pub daughter_level_kev: f64,
    /// Available EC transition energy $Q_{EC}^* = Q_{EC} - E_{\text{level}}$ in keV.
    pub q_ec_star_kev: f64,
    /// Absolute EC branching intensity in percent.
    pub intensity_percent: f64,
    /// Computed relativistic shell capture probabilities and optional $EC/\beta^+$ ratio.
    pub capture: EcBranchResult,
}

impl EcBranchOutput {
    /// Compute post-EC atomic relaxation (fluorescence X-rays & Auger electrons) for this branch.
    pub fn relaxation(&self, z_daughter: u8) -> AtomicRelaxationResult {
        compute_ec_relaxation(z_daughter, &self.capture)
    }
}

/// Intensity-weighted total decay spectrum and per-branch breakdown (beta and EC).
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
    /// Per-branch $\beta^\pm$ spectrum results.
    pub branches: Vec<BranchResult>,
    /// Per-branch Electron Capture results.
    pub ec_branches: Vec<EcBranchOutput>,
}

impl DecayResult {
    /// Compute the intensity-weighted internal bremsstrahlung (IB) photon spectrum
    /// (Knipp--Uhlenbeck--Bloch + Lewis--Ford) accompanying all $\beta^\pm$ branches.
    pub fn internal_bremsstrahlung(
        &self,
        photon_grid: &EnergyGrid,
    ) -> Result<InternalBremsstrahlungResult, EngineError> {
        if self.branches.is_empty() {
            return Err(EngineError::NoBetaBranches(self.dsid.clone()));
        }
        let n = photon_grid.len();
        let mut total_dn_dk = vec![0.0; n];
        let mut total_photons = 0.0;
        let mut total_e_ib = 0.0;
        let z_d = self.daughter.z().value();
        for br in &self.branches {
            let w = br.intensity_percent / self.total_beta_intensity_percent;
            let ib = compute_internal_bremsstrahlung(
                z_d,
                br.mode,
                br.endpoint_kev,
                &self.energy_kev,
                &br.spectrum.beta_pdf,
                photon_grid,
            )
            .expect("validated beta branch");
            for (acc, &val) in total_dn_dk.iter_mut().zip(&ib.dn_dk_per_kev) {
                *acc += w * val;
            }
            total_photons += w * ib.total_photons;
            total_e_ib += w * ib.total_energy_kev;
        }
        Ok(InternalBremsstrahlungResult {
            photon_energy_kev: photon_grid.as_kev().to_vec(),
            dn_dk_per_kev: total_dn_dk,
            total_photons,
            total_energy_kev: total_e_ib,
        })
    }
}

type DhfsCache = Arc<RwLock<HashMap<(u8, u64), Arc<DhfsPotential<UniformSphereNucleus>>>>>;

/// Build a screened atomic potential for `(z, r_uniform_fm, r_rms_fm)` matching the solver mode.
fn build_atomic_potential(
    solver: LeptonSolverKind,
    z: AtomicNumber,
    r_uniform_fm: f64,
    r_rms_fm: f64,
    dhfs_cache: &DhfsCache,
) -> Arc<dyn RadialPotential> {
    match solver {
        LeptonSolverKind::DiracFermi2p => {
            let nuc = Fermi2pNucleus::new(z, r_rms_fm, FERMI_DIFFUSENESS_FM)
                .expect("valid positive r_rms_fm");
            Arc::new(MoliereScreenedPotential::new(nuc))
        }
        LeptonSolverKind::DiracDhfs => {
            let key = (z.value(), r_uniform_fm.to_bits());
            if let Some(cached) = dhfs_cache.read().expect("dhfs cache read").get(&key) {
                return Arc::clone(cached) as Arc<dyn RadialPotential>;
            }
            let nuc =
                UniformSphereNucleus::new(z, r_uniform_fm).expect("valid positive r_uniform_fm");
            let dhfs =
                Arc::new(DhfsPotential::solve_scf(nuc, 60, 1.0e-4).expect("DHFS SCF converges"));
            dhfs_cache
                .write()
                .expect("dhfs cache write")
                .insert(key, Arc::clone(&dhfs));
            dhfs as Arc<dyn RadialPotential>
        }
        LeptonSolverKind::Analytical | LeptonSolverKind::DiracMoliere => {
            let nuc =
                UniformSphereNucleus::new(z, r_uniform_fm).expect("valid positive r_uniform_fm");
            Arc::new(MoliereScreenedPotential::new(nuc))
        }
    }
}

/// High-level, thread-safe (`Send + Sync`) beta-spectrum and EC calculation engine.
#[derive(Debug, Clone)]
pub struct SpectrumEngine {
    config: PhysicsConfig,
    reference_table: Option<Arc<ReferenceTable>>,
    nme_provider: Option<Arc<dyn NuclearMatrixElementProvider>>,
    dhfs_cache: DhfsCache,
}

impl SpectrumEngine {
    /// Create a new `SpectrumEngine` with the given `PhysicsConfig`.
    pub fn new(config: PhysicsConfig) -> Self {
        let nme_provider: Option<Arc<dyn NuclearMatrixElementProvider>> =
            if config.use_experimental_shapes {
                Some(Arc::new(ExperimentalShapeRegistry::builtin()))
            } else {
                None
            };
        Self {
            config,
            reference_table: None,
            nme_provider,
            dhfs_cache: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Attach an AME2020 / Angeli-Marinova (2013) `ReferenceTable` for experimental nuclear charge radii.
    #[must_use]
    pub fn with_reference_table(mut self, table: Arc<ReferenceTable>) -> Self {
        self.reference_table = Some(table);
        self
    }

    /// Attach a custom `NuclearMatrixElementProvider` (e.g., shell-model, IBM, QRPA, or custom JSON table).
    #[must_use]
    pub fn with_nme_provider(mut self, provider: Arc<dyn NuclearMatrixElementProvider>) -> Self {
        self.nme_provider = Some(provider);
        self
    }

    /// Look up a curated experimental or many-body shape factor for a non-unique transition,
    /// optionally falling back to Woods-Saxon + $\Lambda_{\text{CVC}}$ for unmeasured 1NU branches.
    fn lookup_custom_shape(
        &self,
        parent: Nuclide,
        daughter: Nuclide,
        transition_class: TransitionClass,
        daughter_level_kev: f64,
        w0: f64,
        r_nuc_fm: f64,
    ) -> Option<ShapeFactorEntry> {
        if matches!(transition_class, TransitionClass::NonUniqueForbidden(_)) {
            if let Some(entry) = self
                .nme_provider
                .as_ref()
                .and_then(|p| p.lookup(parent, daughter_level_kev))
            {
                return Some(entry);
            }
            if self.config.use_woods_saxon_fallback
                && transition_class == TransitionClass::NonUniqueForbidden(1)
            {
                return Some(woods_saxon_first_non_unique_entry(
                    parent,
                    daughter,
                    daughter_level_kev,
                    w0,
                    r_nuc_fm,
                ));
            }
        }
        None
    }

    /// Resolve `(r_uniform_fm, r_rms_fm, source)` for a nuclide.
    fn resolve_nuclear_radius(&self, nuclide: Nuclide) -> (f64, f64, String) {
        let rms_to_uniform = (5.0_f64 / 3.0).sqrt();
        if let Some(tbl) = &self.reference_table
            && let Some(entry) = tbl.get(nuclide)
            && let Some(r_rms) = entry.charge_radius_fm
        {
            return (
                rms_to_uniform * r_rms,
                r_rms,
                "Angeli-Marinova (2013) experimental R_rms".to_string(),
            );
        }
        let r_rms = elton_rms_radius_fm(nuclide.a());
        (
            rms_to_uniform * r_rms,
            r_rms,
            "Elton (1961) parameterization".to_string(),
        )
    }

    /// Evaluate a single $\beta^\pm$ branch using either analytical or numerical Dirac models.
    fn evaluate_beta_branch(
        &self,
        input: &BetaTransitionInput,
        grid: &EnergyGrid,
        parent_pot: Option<&dyn RadialPotential>,
        daughter_pot: Option<&dyn RadialPotential>,
        z_parent: AtomicNumber,
        custom_shape: Option<ShapeFactorEntry>,
    ) -> Result<BranchSpectrum, EngineError> {
        let sirlin = SirlinRadiativeModel;
        let sirlin_ho = SirlinHigherOrderRadiativeModel;
        let no_rad = NoRadiative;
        let radiative: &dyn RadiativeModel = match self.config.radiative {
            RadiativeKind::None => &no_rad,
            RadiativeKind::Sirlin => &sirlin,
            RadiativeKind::SirlinHigherOrder => &sirlin_ho,
        };
        let custom_model = custom_shape.map(CustomNuclearShapeModel::new);

        if self.config.lepton_solver == LeptonSolverKind::Analytical {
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
            let no_ex = NoExchange;
            let default_shape = AnalyticalShapeModel;
            let shape: &dyn ShapeFactorModel = custom_model
                .as_ref()
                .map_or(&default_shape as &dyn ShapeFactorModel, |m| m);
            let models = AnalyticalModels {
                fermi: &fermi,
                screening,
                exchange: &no_ex,
                radiative,
                shape,
            };
            return Ok(compute_beta_branch(input, grid, &models)?);
        }

        let d_pot = daughter_pot.expect("Dirac mode builds daughter potential");
        let p_pot = parent_pot.expect("Dirac mode builds parent potential");
        let w0 = kev_to_total_w(input.endpoint_kev);
        let label = match self.config.lepton_solver {
            LeptonSolverKind::DiracFermi2p => "Dirac (Fermi-2p + Moliere)",
            LeptonSolverKind::DiracDhfs => "Dirac (Uniform-sphere + DHFS SCF)",
            _ => "Dirac (Uniform-sphere + Moliere)",
        };
        let fermi = TabulatedDiracFermiModel::build(d_pot, input.mode, w0, 20, label)
            .expect("validated beta branch");
        let no_scr = NoScreening;
        let default_shape =
            TabulatedDiracShapeModel::build(d_pot, input.mode, input.transition_class, w0, 16)
                .expect("validated beta branch");
        let shape: &dyn ShapeFactorModel = custom_model
            .as_ref()
            .map_or(&default_shape as &dyn ShapeFactorModel, |m| m);
        let no_ex = NoExchange;
        let dirac_ex = match self.config.atomic_exchange {
            ExchangeKind::None => None,
            ExchangeKind::Mougeot => Some(
                DiracExchangeModel::build(
                    p_pot,
                    d_pot,
                    z_parent,
                    input.mode,
                    w0,
                    16,
                    ExchangeScheme::MougeotOrthogonal,
                )
                .expect("validated beta branch"),
            ),
            ExchangeKind::Lowdin => Some(
                DiracExchangeModel::build(
                    p_pot,
                    d_pot,
                    z_parent,
                    input.mode,
                    w0,
                    16,
                    ExchangeScheme::LowdinNonOrthogonal,
                )
                .expect("validated beta branch"),
            ),
        };
        let exchange: &dyn ExchangeModel = dirac_ex
            .as_ref()
            .map_or(&no_ex as &dyn ExchangeModel, |e| e);

        let models = AnalyticalModels {
            fermi: &fermi,
            screening: &no_scr,
            exchange,
            radiative,
            shape,
        };
        Ok(compute_beta_branch(input, grid, &models).expect("validated beta branch"))
    }

    /// Build optional `(parent_pot, daughter_pot)` when numerical Dirac or EC branches require them.
    fn build_dataset_potentials(
        &self,
        dataset: &DecayDataset,
        r_fm: f64,
        r_rms_fm: f64,
    ) -> Option<(Arc<dyn RadialPotential>, Arc<dyn RadialPotential>)> {
        let has_ec = dataset
            .branches
            .iter()
            .any(|b| b.mode == DecayMode::ElectronCapture);
        if self.config.lepton_solver != LeptonSolverKind::Analytical || has_ec {
            Some((
                build_atomic_potential(
                    self.config.lepton_solver,
                    dataset.parent.nuclide.z(),
                    r_fm,
                    r_rms_fm,
                    &self.dhfs_cache,
                ),
                build_atomic_potential(
                    self.config.lepton_solver,
                    dataset.daughter.z(),
                    r_fm,
                    r_rms_fm,
                    &self.dhfs_cache,
                ),
            ))
        } else {
            None
        }
    }

    /// Compute the total and per-branch beta & EC spectrum for a parsed ENSDF `DecayDataset`.
    pub fn compute_dataset(
        &self,
        dataset: &DecayDataset,
        grid: &EnergyGrid,
    ) -> Result<DecayResult, EngineError> {
        let (r_fm, r_rms_fm, r_source) = self.resolve_nuclear_radius(dataset.daughter);
        let half_life_sec = dataset.parent.half_life_sec.map(|u| u.value);
        let potentials = self.build_dataset_potentials(dataset, r_fm, r_rms_fm);
        let (parent_pot, daughter_pot) = match &potentials {
            Some((p, d)) => (Some(p.as_ref()), Some(d.as_ref())),
            None => (None, None),
        };

        let mut branch_results = Vec::new();
        let mut ec_branches = Vec::new();

        for b in &dataset.branches {
            let intensity = b.intensity_percent.map_or(0.0, |u| u.value);
            if intensity <= 0.0 {
                continue;
            }
            if b.mode == DecayMode::ElectronCapture {
                if let Some(ec_out) = evaluate_ec_branch(
                    dataset,
                    b,
                    r_fm,
                    half_life_sec,
                    intensity,
                    parent_pot.expect("ec builds parent pot"),
                    daughter_pot.expect("ec builds daughter pot"),
                )? {
                    ec_branches.push(ec_out);
                }
                continue;
            }

            let Some(ep) = b.endpoint_kev else {
                continue;
            };
            let endpoint_kev = if self.config.apply_binding_mismatch {
                let db =
                    atomic_binding_mismatch_kev(dataset.parent.nuclide.z(), dataset.daughter.z());
                (ep.value - db).max(0.1)
            } else {
                ep.value
            };
            let input = BetaTransitionInput {
                z_daughter: dataset.daughter.z(),
                mass_number: dataset.daughter.a(),
                mode: b.mode,
                transition_class: b.transition_class,
                endpoint_kev,
                nuclear_radius_fm: r_fm,
                nuclear_radius_source: r_source.clone(),
                half_life_sec,
                intensity_percent: Some(intensity),
                include_recoil: self.config.nuclear_recoil,
            };
            let custom_shape = self.lookup_custom_shape(
                dataset.parent.nuclide,
                dataset.daughter,
                b.transition_class,
                b.daughter_level_kev.value,
                kev_to_total_w(endpoint_kev),
                r_fm,
            );
            let spectrum = self.evaluate_beta_branch(
                &input,
                grid,
                parent_pot,
                daughter_pot,
                dataset.parent.nuclide.z(),
                custom_shape,
            )?;
            branch_results.push(BranchResult {
                mode: b.mode,
                transition_class: b.transition_class,
                daughter_level_kev: b.daughter_level_kev.value,
                endpoint_kev,
                intensity_percent: intensity,
                spectrum,
            });
        }

        if branch_results.is_empty() && ec_branches.is_empty() {
            return Err(EngineError::NoBetaBranches(dataset.dsid.clone()));
        }

        let (
            total_intensity,
            total_beta_pdf,
            total_neutrino_pdf,
            mean_energy_kev,
            neutrino_mean_energy_kev,
        ) = sum_beta_branches(&branch_results, grid.len());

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
            ec_branches,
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

/// Evaluate a single ENSDF Electron Capture branch if $Q_{EC}^* > 0$.
fn evaluate_ec_branch(
    dataset: &DecayDataset,
    branch: &bspc_ensdf::DecayBranch,
    r_fm: f64,
    half_life_sec: Option<f64>,
    intensity: f64,
    parent_pot: &dyn RadialPotential,
    daughter_pot: &dyn RadialPotential,
) -> Result<Option<EcBranchOutput>, EngineError> {
    let Some(q_val) = dataset.parent.q_value_kev else {
        return Ok(None);
    };
    let q_star =
        q_val.value + dataset.parent.level_energy_kev.value - branch.daughter_level_kev.value;
    if q_star <= 0.0 {
        return Ok(None);
    }
    let ec_in = EcTransitionInput {
        z_parent: dataset.parent.nuclide.z(),
        z_daughter: dataset.daughter.z(),
        mass_number: dataset.daughter.a(),
        transition_class: branch.transition_class,
        q_ec_star_kev: q_star,
        nuclear_radius_fm: r_fm,
        half_life_sec,
        intensity_percent: Some(intensity),
    };
    let capture = compute_ec_branch(&ec_in, parent_pot, daughter_pot)?;
    Ok(Some(EcBranchOutput {
        transition_class: branch.transition_class,
        daughter_level_kev: branch.daughter_level_kev.value,
        q_ec_star_kev: q_star,
        intensity_percent: intensity,
        capture,
    }))
}

/// Intensity-weighted summation of per-branch $\beta^\pm$ and neutrino PDFs and mean energies.
fn sum_beta_branches(
    branch_results: &[BranchResult],
    n_pts: usize,
) -> (f64, Vec<f64>, Vec<f64>, f64, f64) {
    let total_intensity: f64 = branch_results.iter().map(|b| b.intensity_percent).sum();
    let mut total_beta_pdf = vec![0.0; n_pts];
    let mut total_neutrino_pdf = vec![0.0; n_pts];
    let mut mean_energy_kev = 0.0;
    let mut neutrino_mean_energy_kev = 0.0;

    if total_intensity > 0.0 {
        for br in branch_results {
            let weight = br.intensity_percent / total_intensity;
            mean_energy_kev += weight * br.spectrum.mean_energy_kev;
            neutrino_mean_energy_kev += weight * br.spectrum.neutrino_mean_energy_kev;
            for i in 0..n_pts {
                total_beta_pdf[i] += weight * br.spectrum.beta_pdf[i];
                total_neutrino_pdf[i] += weight * br.spectrum.neutrino_pdf[i];
            }
        }
    }
    (
        total_intensity,
        total_beta_pdf,
        total_neutrino_pdf,
        mean_energy_kev,
        neutrino_mean_energy_kev,
    )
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
    fn computes_co60_fe55_and_dirac_presets() {
        let co60 = parse_first_decay(CO60_ENSDF).expect("parse co60");
        let fe55 = parse_first_decay(FE55_ENSDF).expect("parse fe55");
        let grid = EnergyGrid::linear_kev(0.0, 1500.0, 301).expect("grid");

        let csv = "z,n,radius,unc_r,qbm,qec,atomic_mass\n28,32,3.8118,0.0016,,,\n";
        let tbl = Arc::new(ReferenceTable::from_livechart_csv(csv).expect("csv"));

        let engine = SpectrumEngine::new(PhysicsConfig::analytical())
            .with_reference_table(tbl)
            .with_nme_provider(Arc::new(ExperimentalShapeRegistry::builtin()));
        let res = engine.compute_dataset(&co60, &grid).expect("co60");
        assert_eq!(res.branches.len(), 2);
        assert_eq!(res.ec_branches.len(), 0);
        assert!(
            res.branches[0]
                .spectrum
                .provenance
                .nuclear_radius_source
                .contains("Angeli-Marinova")
        );
        assert!((res.mean_energy_kev - 96.0).abs() < 3.0);

        // Bare Fermi preset + batch evaluation (co60 beta and pure-EC fe55 both succeed!)
        let bare_engine = SpectrumEngine::new(PhysicsConfig::bare_fermi());
        let batch = bare_engine.compute_batch(&[co60.clone(), fe55], &grid);
        assert!(batch[0].is_ok());
        let fe_res = batch[1].as_ref().expect("fe55 ec");
        assert_eq!(fe_res.branches.len(), 0);
        assert_eq!(fe_res.ec_branches.len(), 1);
        assert!((fe_res.ec_branches[0].capture.p_k - 0.8804).abs() < 0.02);
        let rel = fe_res.ec_branches[0].relaxation(fe_res.daughter.z().value());
        assert!((rel.k_xray_per_ec - 0.281).abs() < 0.02);
        assert!(matches!(
            fe_res.internal_bremsstrahlung(&grid),
            Err(EngineError::NoBetaBranches(_))
        ));

        // Internal Bremsstrahlung on 60Co
        let co_ib = batch[0]
            .as_ref()
            .expect("co60")
            .internal_bremsstrahlung(&grid)
            .expect("co60 ib");
        assert!(co_ib.total_energy_kev > 0.0);

        // StandardDirac and HighPrecision presets on 60Co
        let dirac_engine = SpectrumEngine::new(PhysicsConfig::standard_dirac());
        let d_res = dirac_engine.compute_dataset(&co60, &grid).expect("dirac");
        assert!((d_res.mean_energy_kev - 96.0).abs() < 3.0);

        let hp_engine = SpectrumEngine::new(PhysicsConfig::high_precision());
        let hp_res = hp_engine.compute_dataset(&co60, &grid).expect("hp");
        assert!((hp_res.mean_energy_kev - 96.0).abs() < 3.0);

        // Dirac with ExchangeKind::None
        let mut no_ex_cfg = PhysicsConfig::standard_dirac();
        no_ex_cfg.atomic_exchange = ExchangeKind::None;
        let no_ex_res = SpectrumEngine::new(no_ex_cfg)
            .compute_dataset(&co60, &grid)
            .expect("no_ex");
        assert!((no_ex_res.mean_energy_kev - 96.0).abs() < 3.0);

        // Self-consistent DHFS SCF preset on Tritium (3H -> 3He, <E_beta> ~ 5.68 keV) + cache hit
        let h3_ensdf = concat!(
            "  3HE     3H B- DECAY (12.32 Y)                                                 \n",
            "  3H   P 0.0         1/2+              12.32 Y   2              18.591    1     \n",
            "  3HE  N 1.0         1.0       1         1.0                                    \n",
            "  3HE  L 0           1/2+               STABLE                                  \n",
            "  3HE  B 18.591    1 100                 3.05                                   \n",
        );
        let h3 = parse_first_decay(h3_ensdf).expect("h3");
        let h3_grid = EnergyGrid::linear_kev(0.0, 19.0, 50).expect("h3 grid");
        let dhfs_engine = SpectrumEngine::new(PhysicsConfig::dhfs());
        let dhfs_res = dhfs_engine.compute_dataset(&h3, &h3_grid).expect("dhfs h3");
        let dhfs_res2 = dhfs_engine
            .compute_dataset(&h3, &h3_grid)
            .expect("dhfs h3 cached");
        assert!((dhfs_res.mean_energy_kev - 5.682).abs() < 0.2);
        assert_eq!(dhfs_res.mean_energy_kev, dhfs_res2.mean_energy_kev);
    }

    #[test]
    fn skips_invalid_branches_and_propagates_errors() {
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

        // EC branches with missing Q_EC or daughter_level >= Q_EC are skipped cleanly
        let mut fe = parse_first_decay(FE55_ENSDF).expect("fe");
        fe.parent.q_value_kev = None;
        assert!(matches!(
            engine.compute_dataset(&fe, &grid),
            Err(EngineError::NoBetaBranches(_))
        ));
        fe.parent.q_value_kev = Some(bspc_types::Uncertain::exact(10.0));
        fe.branches[0].daughter_level_kev = bspc_types::Uncertain::exact(20.0);
        assert!(matches!(
            engine.compute_dataset(&fe, &grid),
            Err(EngineError::NoBetaBranches(_))
        ));

        // Positive Q_EC* below all atomic binding energies propagates PhysicsError
        fe.branches[0].daughter_level_kev = bspc_types::Uncertain::exact(0.0);
        fe.parent.q_value_kev = Some(bspc_types::Uncertain::exact(1.0e-5));
        assert!(matches!(
            engine.compute_dataset(&fe, &grid),
            Err(EngineError::Physics(_))
        ));
    }

    #[test]
    fn woods_saxon_fallback_and_binding_mismatch_wiring() {
        let mut ds = parse_first_decay(CO60_ENSDF).expect("parse co60");
        ds.branches[0].transition_class = TransitionClass::NonUniqueForbidden(1);
        let grid = EnergyGrid::linear_kev(0.0, 400.0, 81).expect("grid");

        let mut cfg = PhysicsConfig::analytical();
        cfg.use_woods_saxon_fallback = true;
        cfg.apply_binding_mismatch = true;
        let engine = SpectrumEngine::new(cfg);
        let res = engine
            .compute_dataset(&ds, &grid)
            .expect("compute with ws+db");

        // Endpoint is lowered by atomic_binding_mismatch_kev(Co=27 -> Ni=28) > 0
        let db = atomic_binding_mismatch_kev(ds.parent.nuclide.z(), ds.daughter.z());
        assert!(db > 2.0 && db < 5.0, "dB={db}");
        let orig_ep = ds.branches[0].endpoint_kev.expect("ep").value;
        assert!((res.branches[0].endpoint_kev - (orig_ep - db)).abs() < 1e-12);
        assert!(
            res.branches[0]
                .spectrum
                .provenance
                .shape_factor_source
                .contains("Woods-Saxon")
        );

        // Cover lookup_custom_shape provider hit (210Bi) and fallback-disabled miss
        let bi210 = Nuclide::new(
            AtomicNumber::new(83).expect("Bi"),
            bspc_types::MassNumber::new(210).expect("210"),
        )
        .expect("bi210");
        let po210 = Nuclide::new(
            AtomicNumber::new(84).expect("Po"),
            bspc_types::MassNumber::new(210).expect("210"),
        )
        .expect("po210");
        assert!(
            engine
                .lookup_custom_shape(
                    bi210,
                    po210,
                    TransitionClass::NonUniqueForbidden(1),
                    0.0,
                    3.2,
                    7.2
                )
                .is_some()
        );
        let no_ws = SpectrumEngine::new(PhysicsConfig::analytical());
        assert!(
            no_ws
                .lookup_custom_shape(
                    ds.parent.nuclide,
                    ds.daughter,
                    TransitionClass::NonUniqueForbidden(1),
                    0.0,
                    2.0,
                    4.8
                )
                .is_none()
        );
    }
}
