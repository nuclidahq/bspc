//! High-level `SpectrumEngine` orchestrating ENSDF decay datasets and parallel batch evaluation.
//!
//! Coordinates reference charge radii, numerical radial Dirac wavefunctions, atomic exchange,
//! Electron Capture, branch summation, and `rayon` batch execution.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use bspc_atomic::{
    BareNuclearPotential, DhfsPotential, FERMI_DIFFUSENESS_FM, Fermi2pNucleus,
    MoliereScreenedPotential, NuclearChargeModel, PointCoulombNucleus, RadialPotential,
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
    EcBranchResult, EcTransitionInput, ExchangeModel, ExchangeScheme, ExchangeSettings,
    InternalBremsstrahlungResult, NoExchange, NoRadiative, NoScreening, PhysicsError,
    RadiativeModel, RecoilChannel, RoseScreeningModel, ScreeningModel, ShapeFactorModel,
    SirlinHigherOrderRadiativeModel, SirlinRadiativeModel, TabulatedDiracFermiModel,
    TabulatedDiracShapeModel, compute_beta_branch, compute_ec_branch, compute_ec_relaxation,
    compute_internal_bremsstrahlung,
};
use bspc_types::constants::kev_to_total_w;
use bspc_types::{AtomicNumber, DecayMode, EnergyGrid, Nuclide, SpinParity, TransitionClass};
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

/// `(parent, daughter)` atomic potentials of one decay dataset.
type PotentialPair = (Arc<dyn RadialPotential>, Arc<dyn RadialPotential>);

/// Maximum DHFS self-consistent-field iterations used by the engine.
const DHFS_MAX_ITER: usize = 60;

/// DHFS self-consistent-field convergence tolerance on $\max_i |r_i \Delta V_i|$.
const DHFS_TOL: f64 = 1.0e-4;

/// Wrap `nucleus` in the Molière screened potential, or leave it bare without `screening`.
fn bare_or_moliere<N: NuclearChargeModel + 'static>(
    nucleus: N,
    screening: bool,
) -> Arc<dyn RadialPotential> {
    if screening {
        Arc::new(MoliereScreenedPotential::new(nucleus))
    } else {
        Arc::new(BareNuclearPotential::new(nucleus))
    }
}

/// Build the atomic potential for `(z, r_uniform_fm, r_rms_fm)` that `config` selects.
///
/// `finite_nuclear_size = false` selects a point-Coulomb nucleus, and `atomic_screening = false`
/// selects the bare (unscreened) nucleus, for every lepton solver. With screening, the
/// `DiracDhfs` solver uses the self-consistent DHFS potential, the others the Molière potential.
fn build_atomic_potential(
    config: &PhysicsConfig,
    z: AtomicNumber,
    r_uniform_fm: f64,
    r_rms_fm: f64,
    dhfs_cache: &DhfsCache,
    dhfs_max_iter: usize,
) -> Result<Arc<dyn RadialPotential>, EngineError> {
    let screening = config.atomic_screening;
    let dhfs = config.lepton_solver == LeptonSolverKind::DiracDhfs && screening;
    if !config.finite_nuclear_size {
        let nuc = PointCoulombNucleus::new(z, r_uniform_fm).expect("valid positive r_uniform_fm");
        if dhfs {
            let pot = DhfsPotential::solve_scf(nuc, dhfs_max_iter, DHFS_TOL)
                .map_err(PhysicsError::from)?;
            return Ok(Arc::new(pot));
        }
        return Ok(bare_or_moliere(nuc, screening));
    }
    if config.lepton_solver == LeptonSolverKind::DiracFermi2p {
        let nuc = Fermi2pNucleus::new(z, r_rms_fm, FERMI_DIFFUSENESS_FM)
            .expect("valid positive r_rms_fm");
        return Ok(bare_or_moliere(nuc, screening));
    }
    let nuc = UniformSphereNucleus::new(z, r_uniform_fm).expect("valid positive r_uniform_fm");
    if !dhfs {
        return Ok(bare_or_moliere(nuc, screening));
    }
    // The finite-nucleus DHFS potential is the costly case: solve it once per (Z, R).
    let key = (z.value(), r_uniform_fm.to_bits());
    if let Some(cached) = dhfs_cache.read().expect("dhfs cache read").get(&key) {
        return Ok(Arc::clone(cached) as Arc<dyn RadialPotential>);
    }
    let dhfs = Arc::new(
        DhfsPotential::solve_scf(nuc, dhfs_max_iter, DHFS_TOL).map_err(PhysicsError::from)?,
    );
    dhfs_cache
        .write()
        .expect("dhfs cache write")
        .insert(key, Arc::clone(&dhfs));
    Ok(dhfs as Arc<dyn RadialPotential>)
}

/// High-level, thread-safe (`Send + Sync`) beta-spectrum and EC calculation engine.
#[derive(Debug, Clone)]
pub struct SpectrumEngine {
    config: PhysicsConfig,
    reference_table: Option<Arc<ReferenceTable>>,
    nme_provider: Option<Arc<dyn NuclearMatrixElementProvider>>,
    dhfs_cache: DhfsCache,
    dhfs_max_iter: usize,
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
            dhfs_max_iter: DHFS_MAX_ITER,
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
                return woods_saxon_first_non_unique_entry(
                    parent,
                    daughter,
                    daughter_level_kev,
                    w0,
                    r_nuc_fm,
                );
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

    /// Build the numerical atomic-exchange model that `atomic_exchange` selects, if any.
    fn build_exchange(
        &self,
        parent_pot: &dyn RadialPotential,
        daughter_pot: &dyn RadialPotential,
        z_parent: AtomicNumber,
        mode: DecayMode,
        w0: f64,
        transition_class: TransitionClass,
    ) -> Option<DiracExchangeModel> {
        let scheme = match self.config.atomic_exchange {
            ExchangeKind::None => return None,
            ExchangeKind::Mougeot => ExchangeScheme::MougeotOrthogonal,
            ExchangeKind::Lowdin => ExchangeScheme::LowdinNonOrthogonal,
        };
        let settings = ExchangeSettings {
            scheme,
            n_nodes: 24,
            unique_order: transition_class.unique_order(),
        };
        Some(
            DiracExchangeModel::build(parent_pot, daughter_pot, z_parent, mode, w0, settings)
                .expect("validated beta branch"),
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
            let dirac_ex = match (parent_pot, daughter_pot) {
                (Some(p_pot), Some(d_pot)) => self.build_exchange(
                    p_pot,
                    d_pot,
                    z_parent,
                    input.mode,
                    kev_to_total_w(input.endpoint_kev),
                    input.transition_class,
                ),
                _ => None,
            };
            let exchange: &dyn ExchangeModel = dirac_ex
                .as_ref()
                .map_or(&no_ex as &dyn ExchangeModel, |e| e);
            let default_shape = AnalyticalShapeModel;
            let shape: &dyn ShapeFactorModel = custom_model
                .as_ref()
                .map_or(&default_shape as &dyn ShapeFactorModel, |m| m);
            let models = AnalyticalModels {
                fermi: &fermi,
                screening,
                exchange,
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
        let dirac_ex = self.build_exchange(
            p_pot,
            d_pot,
            z_parent,
            input.mode,
            w0,
            input.transition_class,
        );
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

    /// Build the `(parent, daughter)` atomic potentials that `config` selects.
    fn build_potential_pair(
        &self,
        config: &PhysicsConfig,
        dataset: &DecayDataset,
        r_fm: f64,
        r_rms_fm: f64,
    ) -> Result<PotentialPair, EngineError> {
        let parent = build_atomic_potential(
            config,
            dataset.parent.nuclide.z(),
            r_fm,
            r_rms_fm,
            &self.dhfs_cache,
            self.dhfs_max_iter,
        )?;
        let daughter = build_atomic_potential(
            config,
            dataset.daughter.z(),
            r_fm,
            r_rms_fm,
            &self.dhfs_cache,
            self.dhfs_max_iter,
        )?;
        Ok((parent, daughter))
    }

    /// Build the optional atomic potentials for the beta branches and for the EC branches.
    ///
    /// Beta branches need potentials for numerical Dirac solvers or atomic exchange, and use the
    /// configured screening and nuclear-size options. EC branches always use the screened,
    /// finite-size atom: a bare or point-nucleus atom gives no physical capture probabilities.
    fn build_dataset_potentials(
        &self,
        dataset: &DecayDataset,
        r_fm: f64,
        r_rms_fm: f64,
    ) -> Result<(Option<PotentialPair>, Option<PotentialPair>), EngineError> {
        let beta = if self.config.lepton_solver != LeptonSolverKind::Analytical
            || self.config.atomic_exchange != ExchangeKind::None
        {
            Some(self.build_potential_pair(&self.config, dataset, r_fm, r_rms_fm)?)
        } else {
            None
        };
        let has_ec = dataset
            .branches
            .iter()
            .any(|b| b.mode == DecayMode::ElectronCapture);
        if !has_ec {
            return Ok((beta, None));
        }
        let ec_config = PhysicsConfig {
            atomic_screening: true,
            finite_nuclear_size: true,
            ..self.config
        };
        let ec = match &beta {
            Some(pair) if ec_config == self.config => pair.clone(),
            _ => self.build_potential_pair(&ec_config, dataset, r_fm, r_rms_fm)?,
        };
        Ok((beta, Some(ec)))
    }

    /// Compute the total and per-branch beta & EC spectrum for a parsed ENSDF `DecayDataset`.
    pub fn compute_dataset(
        &self,
        dataset: &DecayDataset,
        grid: &EnergyGrid,
    ) -> Result<DecayResult, EngineError> {
        let (r_fm, r_rms_fm, r_source) = self.resolve_nuclear_radius(dataset.daughter);
        let half_life_sec = dataset.parent.half_life_sec.map(|u| u.value);
        let (beta_pots, ec_pots) = self.build_dataset_potentials(dataset, r_fm, r_rms_fm)?;
        let (parent_pot, daughter_pot) = match &beta_pots {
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
                    ec_pots.as_ref().expect("ec builds potentials").0.as_ref(),
                    ec_pots.as_ref().expect("ec builds potentials").1.as_ref(),
                )? {
                    ec_branches.push(ec_out);
                }
                continue;
            }

            let Some(ep) = b.endpoint_kev else {
                continue;
            };
            let endpoint_kev = ep.value;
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
                allowed_channel: allowed_channel(
                    &dataset.parent.spin_parities,
                    &b.daughter_spin_parities,
                ),
                include_weak_magnetism: self.config.weak_magnetism,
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
/// Operator of an allowed transition: pure Fermi for $0^+ \to 0^+$, otherwise Gamow-Teller.
///
/// $J \to J$ ($J > 0$) transitions are mixed, but the Fermi part is isospin-forbidden except
/// between analog states, so Gamow-Teller is used for them.
const fn allowed_channel(parent: &[SpinParity], daughter: &[SpinParity]) -> RecoilChannel {
    match (parent.first(), daughter.first()) {
        (Some(p), Some(d)) if p.two_j == 0 && d.two_j == 0 => RecoilChannel::Fermi,
        _ => RecoilChannel::GamowTeller,
    }
}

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
    fn allowed_channel_is_fermi_only_for_zero_to_zero() {
        use bspc_types::Parity;
        let zero = SpinParity::new(0, Parity::Positive);
        let one = SpinParity::new(2, Parity::Positive);
        assert_eq!(allowed_channel(&[zero], &[zero]), RecoilChannel::Fermi);
        assert_eq!(allowed_channel(&[one], &[zero]), RecoilChannel::GamowTeller);
        assert_eq!(allowed_channel(&[zero], &[one]), RecoilChannel::GamowTeller);
        assert_eq!(allowed_channel(&[], &[zero]), RecoilChannel::GamowTeller);
    }

    #[test]
    fn every_physics_flag_changes_the_result() {
        let co60 = parse_first_decay(CO60_ENSDF).expect("parse co60");
        let grid = EnergyGrid::linear_kev(0.0, 1500.0, 301).expect("grid");
        let mean = |config: PhysicsConfig| {
            SpectrumEngine::new(config)
                .compute_dataset(&co60, &grid)
                .expect("co60")
                .mean_energy_kev
        };

        // Analytical mode: atomic exchange is applied (it lowers the low-energy spectrum).
        let an = mean(PhysicsConfig::analytical());
        let mut an_ex = PhysicsConfig::analytical();
        an_ex.atomic_exchange = ExchangeKind::Mougeot;
        assert!(mean(an_ex) < an);

        // Dirac modes: screening and the finite nuclear size are applied.
        let sd = mean(PhysicsConfig::standard_dirac());
        let mut sd_bare = PhysicsConfig::standard_dirac();
        sd_bare.atomic_screening = false;
        let mut sd_point = PhysicsConfig::standard_dirac();
        sd_point.finite_nuclear_size = false;
        let sd_bare_mean = mean(sd_bare);
        let sd_point_mean = mean(sd_point);
        assert!((sd_bare_mean - sd).abs() > 1.0e-6 * sd);
        assert!((sd_point_mean - sd).abs() > 1.0e-6 * sd);
        assert!((sd_bare_mean - sd).abs() < 0.02 * sd);
        assert!((sd_point_mean - sd).abs() < 0.02 * sd);

        // EC reuses the Dirac beta potentials when they already describe the screened atom.
        let fe55 = parse_first_decay(FE55_ENSDF).expect("parse fe55");
        let fe_sd = SpectrumEngine::new(PhysicsConfig::standard_dirac())
            .compute_dataset(&fe55, &grid)
            .expect("fe55 dirac");
        assert_eq!(fe_sd.ec_branches.len(), 1);
    }

    #[test]
    fn atomic_potential_builder_covers_every_option_and_reports_scf_failure() {
        let z = AtomicNumber::new(2).expect("Z");
        let cache: DhfsCache = Arc::new(RwLock::new(HashMap::new()));
        let v_at = |config: &PhysicsConfig| {
            build_atomic_potential(config, z, 1.9, 1.7, &cache, DHFS_MAX_ITER)
                .expect("potential")
                .potential_electron(1.0)
        };
        let mut dhfs = PhysicsConfig::dhfs();
        let screened = v_at(&dhfs);
        assert_eq!(cache.read().expect("cache").len(), 1);
        dhfs.atomic_screening = false;
        let bare = v_at(&dhfs);
        assert!(bare < screened);
        dhfs.atomic_screening = true;
        dhfs.finite_nuclear_size = false;
        assert!(v_at(&dhfs).is_finite());
        let mut point_bare = PhysicsConfig::standard_dirac();
        point_bare.finite_nuclear_size = false;
        point_bare.atomic_screening = false;
        assert!(v_at(&point_bare) < v_at(&PhysicsConfig::standard_dirac()));
        let mut fermi2p_bare = PhysicsConfig::high_precision();
        fermi2p_bare.atomic_screening = false;
        assert!(v_at(&fermi2p_bare).is_finite());
        assert_eq!(cache.read().expect("cache").len(), 1);

        // SCF failure is an error, not a panic, for both nucleus models.
        let empty: DhfsCache = Arc::new(RwLock::new(HashMap::new()));
        let point_err = build_atomic_potential(&dhfs, z, 1.9, 1.7, &empty, 1);
        assert!(matches!(point_err, Err(EngineError::Physics(_))));
        let finite_err = build_atomic_potential(&PhysicsConfig::dhfs(), z, 1.9, 1.7, &empty, 1);
        assert!(matches!(finite_err, Err(EngineError::Physics(_))));
        assert!(empty.read().expect("cache").is_empty());
    }

    #[test]
    fn dataset_reports_dhfs_failure_for_parent_or_daughter() {
        let co60 = parse_first_decay(CO60_ENSDF).expect("parse co60");
        let grid = EnergyGrid::linear_kev(0.0, 1500.0, 51).expect("grid");
        let mut engine = SpectrumEngine::new(PhysicsConfig::dhfs());
        engine.dhfs_max_iter = 1;
        assert!(matches!(
            engine.compute_dataset(&co60, &grid),
            Err(EngineError::Physics(_))
        ));
        // Parent potential cached, daughter SCF fails.
        let (r_fm, _, _) = engine.resolve_nuclear_radius(co60.daughter);
        let parent_z = co60.parent.nuclide.z();
        let nuc = UniformSphereNucleus::new(parent_z, r_fm).expect("R");
        let parent = DhfsPotential::solve_scf(nuc, DHFS_MAX_ITER, DHFS_TOL).expect("Co SCF");
        engine
            .dhfs_cache
            .write()
            .expect("cache")
            .insert((parent_z.value(), r_fm.to_bits()), Arc::new(parent));
        assert!(matches!(
            engine.compute_dataset(&co60, &grid),
            Err(EngineError::Physics(_))
        ));
        // Bare-atom beta potentials build, but the screened EC atom's SCF fails.
        let fe55 = parse_first_decay(FE55_ENSDF).expect("parse fe55");
        engine.config.atomic_screening = false;
        assert!(matches!(
            engine.compute_dataset(&fe55, &grid),
            Err(EngineError::Physics(_))
        ));
    }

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
    fn woods_saxon_fallback_wiring() {
        let nuc = |z: u8, a: u16| {
            Nuclide::new(
                AtomicNumber::new(z).expect("z"),
                bspc_types::MassNumber::new(a).expect("a"),
            )
            .expect("nuclide")
        };
        let nu1 = TransitionClass::NonUniqueForbidden(1);
        let mut cfg = PhysicsConfig::analytical();
        cfg.use_woods_saxon_fallback = true;
        let engine = SpectrumEngine::new(cfg);

        // Registry hit (210Bi) wins over the fallback
        let bi = engine
            .lookup_custom_shape(nuc(83, 210), nuc(84, 210), nu1, 0.0, 3.2, 7.2)
            .expect("210Bi registry entry");
        assert!(!bi.reference.contains("Woods-Saxon"));

        // Unmeasured 141Ce -> 141Pr (1f7/2 -> 1d5/2) uses the single-particle estimate
        let ce = engine
            .lookup_custom_shape(nuc(58, 141), nuc(59, 141), nu1, 145.4, 1.9, 6.2)
            .expect("141Ce estimate");
        assert!(ce.reference.contains("Woods-Saxon"));

        // 60Co -> 60Ni orbitals (0f5/2 -> 0f7/2) cannot form a 1NU pair: no estimate
        let mut ds = parse_first_decay(CO60_ENSDF).expect("parse co60");
        ds.branches[0].transition_class = nu1;
        assert!(
            engine
                .lookup_custom_shape(ds.parent.nuclide, ds.daughter, nu1, 0.0, 2.0, 4.8)
                .is_none()
        );
        let grid = EnergyGrid::linear_kev(0.0, 400.0, 81).expect("grid");
        let res = engine.compute_dataset(&ds, &grid).expect("compute");
        let orig_ep = ds.branches[0].endpoint_kev.expect("ep").value;
        assert!((res.branches[0].endpoint_kev - orig_ep).abs() < 1e-12);

        // Fallback disabled: no estimate
        let no_ws = SpectrumEngine::new(PhysicsConfig::analytical());
        assert!(
            no_ws
                .lookup_custom_shape(nuc(58, 141), nuc(59, 141), nu1, 145.4, 1.9, 6.2)
                .is_none()
        );
    }
}
