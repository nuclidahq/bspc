//! High-level `SpectrumEngine` orchestrating ENSDF decay datasets and parallel batch evaluation.
//!
//! Coordinates reference charge radii, numerical radial Dirac wavefunctions, atomic exchange,
//! Electron Capture, branch summation, and `rayon` batch execution.

use std::sync::Arc;

use bspc_ensdf::{DecayBranch, DecayDataset, ReferenceTable, elton_rms_radius_fm};
use bspc_nuclear::{
    ExperimentalShapeRegistry, NuclearLevel, NuclearMatrixElementProvider, ShapeFactorEntry,
    SingleParticleTransition,
};
use bspc_physics::{
    AnalyticalFermiModel, BetaTransitionInput, BranchSpectrum, CoulombRatioModel,
    CustomNuclearShapeModel, DiracExchangeModel, EcTransitionInput, ExchangeModel, ExchangeScheme,
    ExchangeSettings, FermiFunctionModel, NoExchange, NoRadiative, NoScreening, RadiativeModel,
    RecoilChannel, RoseScreeningModel, ScreeningModel, ShapeFactorModel, SingleParticleShapeModel,
    SirlinHigherOrderRadiativeModel, SirlinRadiativeModel, SpectrumModels, StandardShapeModel,
    TabulatedDiracModel, compute_beta_branch, compute_ec_branch, weak_magnetism_ratio,
};
use bspc_types::constants::kev_to_total_w;
use bspc_types::{AtomicNumber, DecayMode, EnergyGrid, Nuclide, SpinParity, TransitionClass};
use rayon::prelude::*;

use crate::config::{ExchangeKind, LeptonSolverKind, PhysicsConfig, RadiativeKind};
use crate::error::EngineError;
use crate::potentials::{NuclearRadius, PotentialFactory, PotentialPair};
use crate::results::{BranchResult, DecayResult, EcBranchOutput};

/// Number of energies in the table of numerical Dirac Fermi functions and Coulomb ratios.
const DIRAC_TABLE_NODES: usize = 20;

/// Number of energies in the table when it gives only the Coulomb ratios, which change slowly.
const COULOMB_RATIO_TABLE_NODES: usize = 10;

/// Number of energies in the table of atomic exchange corrections.
const EXCHANGE_TABLE_NODES: usize = 24;

/// High-level, thread-safe (`Send + Sync`) beta-spectrum and EC calculation engine.
#[derive(Debug, Clone)]
pub struct SpectrumEngine {
    config: PhysicsConfig,
    reference_table: Option<Arc<ReferenceTable>>,
    nme_provider: Option<Arc<dyn NuclearMatrixElementProvider>>,
    potentials: PotentialFactory,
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
            potentials: PotentialFactory::new(),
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

    /// Look up a measured or many-body shape factor for an allowed or a non-unique transition.
    fn supplied_shape(&self, parent: Nuclide, branch: &DecayBranch) -> Option<ShapeFactorEntry> {
        if matches!(branch.transition_class, TransitionClass::UniqueForbidden(_)) {
            return None;
        }
        let provider = self.nme_provider.as_ref()?;
        provider.lookup(parent, branch.daughter_level_kev.value)
    }

    /// One-nucleon model of a first-forbidden branch, if it is switched on and can describe the
    /// measured spins of the two levels.
    fn single_particle_transition(
        &self,
        dataset: &DecayDataset,
        branch: &DecayBranch,
    ) -> Option<SingleParticleTransition> {
        let is_first_forbidden = branch.transition_class == TransitionClass::NonUniqueForbidden(1);
        // The lepton waves are regular at the center only in a nucleus with a finite size.
        let can_calculate = self.config.use_woods_saxon_fallback && self.config.finite_nuclear_size;
        if !is_first_forbidden || !can_calculate {
            return None;
        }
        let parent = NuclearLevel {
            nuclide: dataset.parent.nuclide,
            spin_parity: *dataset.parent.spin_parities.first()?,
        };
        let daughter = NuclearLevel {
            nuclide: dataset.daughter,
            spin_parity: *branch.daughter_spin_parities.first()?,
        };
        SingleParticleTransition::between(parent, daughter)
    }

    /// Choose the shape factor: supplied if known, then the one-nucleon model, then the closed
    /// formulas.
    fn shape_model(
        &self,
        supplied: Option<ShapeFactorEntry>,
        dataset: &DecayDataset,
        branch: &DecayBranch,
        w0: f64,
        potentials: Option<&PotentialPair>,
    ) -> Box<dyn ShapeFactorModel> {
        if let Some(entry) = supplied {
            return Box::new(CustomNuclearShapeModel::new(entry));
        }
        let Some(transition) = self.single_particle_transition(dataset, branch) else {
            return Box::new(StandardShapeModel);
        };
        let potentials = potentials.expect("forbidden decays build the atomic potentials");
        let daughter = potentials.daughter.as_ref();
        let model = SingleParticleShapeModel::build(&transition, daughter, w0);
        Box::new(model.expect("validated beta branch"))
    }

    /// Resolve the nuclear charge radius: measured if known, otherwise parameterized.
    fn resolve_nuclear_radius(&self, nuclide: Nuclide) -> NuclearRadius {
        let measured = self
            .reference_table
            .as_ref()
            .and_then(|table| table.get(nuclide))
            .and_then(|entry| entry.charge_radius_fm);
        measured.map_or_else(
            || NuclearRadius {
                rms_fm: elton_rms_radius_fm(nuclide.a()),
                source: "Elton (1961) parameterization",
            },
            |rms_fm| NuclearRadius {
                rms_fm,
                source: "Angeli-Marinova (2013) experimental R_rms",
            },
        )
    }

    /// Build the atomic exchange model that `atomic_exchange` selects.
    fn exchange_model(
        &self,
        input: &BetaTransitionInput,
        z_parent: AtomicNumber,
        potentials: Option<&PotentialPair>,
        max_partial_wave: u32,
    ) -> Box<dyn ExchangeModel> {
        let scheme = match self.config.atomic_exchange {
            ExchangeKind::None => return Box::new(NoExchange),
            ExchangeKind::Mougeot => ExchangeScheme::MougeotOrthogonal,
            ExchangeKind::Lowdin => ExchangeScheme::LowdinNonOrthogonal,
        };
        let potentials = potentials.expect("exchange builds the atomic potentials");
        let model = DiracExchangeModel::build(
            potentials.parent.as_ref(),
            potentials.daughter.as_ref(),
            z_parent,
            input.mode,
            kev_to_total_w(input.endpoint_kev),
            ExchangeSettings {
                scheme,
                n_nodes: EXCHANGE_TABLE_NODES,
                max_partial_wave,
            },
        );
        Box::new(model.expect("validated beta branch"))
    }

    /// Whether a shape factor with these partial waves takes its Coulomb ratios $\lambda_k$ from the
    /// Dirac equation, also with the analytical Fermi function.
    ///
    /// The closed formula for $\lambda_k$ is for a point nucleus. For $\lambda_2$ it is 1% too low at
    /// $Z = 40$ and 8% too low at $Z = 82$.
    const fn needs_dirac_coulomb_ratios(&self, max_partial_wave: u32) -> bool {
        self.config.finite_nuclear_size && max_partial_wave > 1
    }

    /// Solve the Dirac equation for the electron, or return `None` when closed formulas are enough.
    fn dirac_model(
        &self,
        input: &BetaTransitionInput,
        potentials: Option<&PotentialPair>,
        max_partial_wave: u32,
    ) -> Option<TabulatedDiracModel> {
        let (label, n_nodes) = match self.config.lepton_solver {
            LeptonSolverKind::Analytical if !self.needs_dirac_coulomb_ratios(max_partial_wave) => {
                return None;
            }
            LeptonSolverKind::Analytical => ("Dirac Coulomb ratios", COULOMB_RATIO_TABLE_NODES),
            LeptonSolverKind::DiracFermi2p => ("Dirac (Fermi-2p + Moliere)", DIRAC_TABLE_NODES),
            LeptonSolverKind::DiracDhfs => ("Dirac (Uniform-sphere + DHFS SCF)", DIRAC_TABLE_NODES),
            LeptonSolverKind::DiracMoliere => {
                ("Dirac (Uniform-sphere + Moliere)", DIRAC_TABLE_NODES)
            }
        };
        let potentials = potentials.expect("Dirac solver builds the atomic potentials");
        let model = TabulatedDiracModel::build(
            potentials.daughter.as_ref(),
            input.mode,
            kev_to_total_w(input.endpoint_kev),
            max_partial_wave,
            n_nodes,
            label,
        );
        Some(model.expect("validated beta branch"))
    }

    /// Evaluate a validated $\beta^\pm$ branch with the models that the configuration selects.
    fn evaluate_beta_branch(
        &self,
        input: &BetaTransitionInput,
        grid: &EnergyGrid,
        z_parent: AtomicNumber,
        potentials: Option<&PotentialPair>,
        shape: &dyn ShapeFactorModel,
    ) -> BranchSpectrum {
        let max_partial_wave = shape.max_partial_wave(input.transition_class);
        let exchange = self.exchange_model(input, z_parent, potentials, max_partial_wave);
        let dirac = self.dirac_model(input, potentials, max_partial_wave);
        let analytical = AnalyticalFermiModel {
            include_finite_size: self.config.finite_nuclear_size,
        };
        let coulomb_ratios: &dyn CoulombRatioModel = match &dirac {
            Some(dirac) => dirac,
            None => &analytical,
        };
        // The Dirac solutions already contain the screening of the atomic potential.
        let (fermi, screening): (&dyn FermiFunctionModel, &dyn ScreeningModel) = match &dirac {
            Some(dirac) if self.config.lepton_solver != LeptonSolverKind::Analytical => {
                (dirac, &NoScreening)
            }
            _ if self.config.atomic_screening => (&analytical, &RoseScreeningModel),
            _ => (&analytical, &NoScreening),
        };
        let models = SpectrumModels {
            fermi,
            coulomb_ratios,
            screening,
            exchange: exchange.as_ref(),
            radiative: radiative_model(self.config.radiative),
            shape,
        };
        compute_beta_branch(input, grid, &models).expect("validated beta branch")
    }

    /// Whether a branch of `dataset` needs $\lambda_k$ of the finite nucleus.
    fn uses_dirac_coulomb_ratios(&self, dataset: &DecayDataset) -> bool {
        dataset.branches.iter().any(|branch| {
            let supplied_waves = self
                .nme_provider
                .as_ref()
                .and_then(|p| p.lookup(dataset.parent.nuclide, branch.daughter_level_kev.value))
                .map_or(1, |entry| entry.param.max_partial_wave());
            let is_forbidden = branch.transition_class != TransitionClass::Allowed;
            self.config.finite_nuclear_size && (is_forbidden || supplied_waves > 1)
        })
    }

    /// Build the optional atomic potentials for the beta branches and for the EC branches.
    ///
    /// Beta branches need potentials for numerical Dirac solutions or atomic exchange, and use the
    /// configured screening and nuclear-size options. EC branches always use the screened,
    /// finite-size atom: a bare or point-nucleus atom gives no physical capture probabilities.
    fn build_dataset_potentials(
        &self,
        dataset: &DecayDataset,
        radius: &NuclearRadius,
    ) -> Result<(Option<PotentialPair>, Option<PotentialPair>), EngineError> {
        let build = |config: &PhysicsConfig| {
            let (parent, daughter) = (dataset.parent.nuclide.z(), dataset.daughter.z());
            self.potentials.build_pair(config, parent, daughter, radius)
        };
        let beta = if self.config.lepton_solver != LeptonSolverKind::Analytical
            || self.config.atomic_exchange != ExchangeKind::None
            || self.uses_dirac_coulomb_ratios(dataset)
        {
            Some(build(&self.config)?)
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
            _ => build(&ec_config)?,
        };
        Ok((beta, Some(ec)))
    }

    /// Compute one $\beta^\pm$ branch, or return `None` when its endpoint is unknown.
    fn beta_branch(
        &self,
        dataset: &DecayDataset,
        branch: &DecayBranch,
        intensity_percent: f64,
        grid: &EnergyGrid,
        radius: &NuclearRadius,
        potentials: Option<&PotentialPair>,
    ) -> Result<Option<BranchResult>, EngineError> {
        let Some(endpoint) = branch.endpoint_kev else {
            return Ok(None);
        };
        let parent = dataset.parent.nuclide;
        let supplied_shape = self.supplied_shape(parent, branch);
        let input = BetaTransitionInput {
            z_daughter: dataset.daughter.z(),
            mass_number: dataset.daughter.a(),
            mode: branch.mode,
            transition_class: branch.transition_class,
            endpoint_kev: endpoint.value,
            nuclear_radius_fm: radius.uniform_fm(),
            nuclear_radius_source: radius.source.to_string(),
            half_life_sec: dataset.parent.half_life_sec.map(|u| u.value),
            intensity_percent: Some(intensity_percent),
            include_atomic_overlap: self.config.atomic_overlap,
            include_recoil: self.config.nuclear_recoil,
            allowed_channel: allowed_channel(
                &dataset.parent.spin_parities,
                &branch.daughter_spin_parities,
            ),
            // A supplied shape factor already contains the nuclear volume and weak magnetism.
            include_nuclear_volume: self.config.finite_nuclear_size && supplied_shape.is_none(),
            weak_magnetism_ratio: (self.config.weak_magnetism && supplied_shape.is_none()).then(
                || weak_magnetism_ratio(dataset.daughter.z(), dataset.daughter.a(), branch.mode),
            ),
        };
        input.validate()?;
        let w0 = kev_to_total_w(endpoint.value);
        let shape = self.shape_model(supplied_shape, dataset, branch, w0, potentials);
        let spectrum =
            self.evaluate_beta_branch(&input, grid, parent.z(), potentials, shape.as_ref());
        Ok(Some(BranchResult {
            mode: branch.mode,
            transition_class: branch.transition_class,
            daughter_level_kev: branch.daughter_level_kev.value,
            endpoint_kev: endpoint.value,
            intensity_percent,
            spectrum,
        }))
    }

    /// Compute the total and per-branch beta & EC spectrum for a parsed ENSDF `DecayDataset`.
    pub fn compute_dataset(
        &self,
        dataset: &DecayDataset,
        grid: &EnergyGrid,
    ) -> Result<DecayResult, EngineError> {
        let radius = self.resolve_nuclear_radius(dataset.daughter);
        let (beta_potentials, ec_potentials) = self.build_dataset_potentials(dataset, &radius)?;

        let mut branch_results = Vec::new();
        let mut ec_branches = Vec::new();
        for branch in &dataset.branches {
            let intensity = branch.intensity_percent.map_or(0.0, |u| u.value);
            if intensity <= 0.0 {
                continue;
            }
            if branch.mode == DecayMode::ElectronCapture {
                let potentials = ec_potentials.as_ref().expect("EC builds the potentials");
                ec_branches.extend(ec_branch(dataset, branch, intensity, &radius, potentials)?);
            } else {
                let potentials = beta_potentials.as_ref();
                let result =
                    self.beta_branch(dataset, branch, intensity, grid, &radius, potentials)?;
                branch_results.extend(result);
            }
        }

        if branch_results.is_empty() && ec_branches.is_empty() {
            return Err(EngineError::NoBetaBranches(dataset.dsid.clone()));
        }

        Ok(DecayResult::from_branches(
            dataset,
            grid,
            branch_results,
            ec_branches,
        ))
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

/// Radiative correction model that `kind` selects.
fn radiative_model(kind: RadiativeKind) -> &'static dyn RadiativeModel {
    match kind {
        RadiativeKind::None => &NoRadiative,
        RadiativeKind::Sirlin => &SirlinRadiativeModel,
        RadiativeKind::SirlinHigherOrder => &SirlinHigherOrderRadiativeModel,
    }
}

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

/// Compute one electron-capture branch, or return `None` when no capture energy is available.
fn ec_branch(
    dataset: &DecayDataset,
    branch: &DecayBranch,
    intensity_percent: f64,
    radius: &NuclearRadius,
    potentials: &PotentialPair,
) -> Result<Option<EcBranchOutput>, EngineError> {
    let Some(q_ec_star_kev) = available_ec_energy_kev(dataset, branch) else {
        return Ok(None);
    };
    let input = EcTransitionInput {
        z_parent: dataset.parent.nuclide.z(),
        z_daughter: dataset.daughter.z(),
        mass_number: dataset.daughter.a(),
        transition_class: branch.transition_class,
        q_ec_star_kev,
        nuclear_radius_fm: radius.uniform_fm(),
        half_life_sec: dataset.parent.half_life_sec.map(|u| u.value),
        intensity_percent: Some(intensity_percent),
    };
    let (parent, daughter) = (potentials.parent.as_ref(), potentials.daughter.as_ref());
    let capture = compute_ec_branch(&input, parent, daughter)?;
    Ok(Some(EcBranchOutput {
        transition_class: branch.transition_class,
        daughter_level_kev: branch.daughter_level_kev.value,
        q_ec_star_kev,
        intensity_percent,
        capture,
    }))
}

/// Energy $Q_{EC}^* = Q_{EC} + E_{\text{parent}} - E_{\text{level}}$ in keV of an electron-capture
/// branch, or `None` when $Q_{EC}$ is unknown or the energy is not positive.
fn available_ec_energy_kev(dataset: &DecayDataset, branch: &DecayBranch) -> Option<f64> {
    let q_ec = dataset.parent.q_value_kev?.value;
    let q_star = q_ec + dataset.parent.level_energy_kev.value - branch.daughter_level_kev.value;
    (q_star > 0.0).then_some(q_star)
}

#[cfg(test)]
mod tests {
    use bspc_ensdf::parse_first_decay;
    use bspc_types::MassNumber;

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
        // The atomic overlap takes energy from the electron and the neutrino.
        let mut an_no_overlap = PhysicsConfig::analytical();
        an_no_overlap.atomic_overlap = false;
        assert!(mean(an_no_overlap) > an);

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
    fn dataset_reports_dhfs_failure_for_beta_and_ec() {
        let grid = EnergyGrid::linear_kev(0.0, 1500.0, 51).expect("grid");
        let mut engine = SpectrumEngine::new(PhysicsConfig::dhfs());
        engine.potentials = PotentialFactory::with_max_iter(1);
        let co60 = parse_first_decay(CO60_ENSDF).expect("parse co60");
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

    /// Dataset with one non-unique forbidden branch, for a registry entry.
    fn entry_dataset(entry: &ShapeFactorEntry, mode: DecayMode, endpoint_kev: f64) -> DecayDataset {
        let mut ds = parse_first_decay(CO60_ENSDF).expect("parse co60");
        let mass = MassNumber::new(entry.parent_a).expect("a");
        let nuclide =
            |z: u8| Nuclide::new(AtomicNumber::new(z).expect("z"), mass).expect("nuclide");
        let positron = mode == DecayMode::BetaPlus;
        ds.parent.nuclide = nuclide(entry.parent_z);
        ds.daughter = nuclide(entry.parent_z + 1 - 2 * u8::from(positron));
        ds.branches.truncate(1);
        let branch = &mut ds.branches[0];
        branch.mode = mode;
        branch.transition_class = TransitionClass::NonUniqueForbidden(1);
        branch.daughter_level_kev = bspc_types::Uncertain::exact(entry.daughter_level_kev);
        branch.endpoint_kev = Some(bspc_types::Uncertain::exact(endpoint_kev));
        ds
    }

    #[test]
    fn builtin_shapes_give_their_published_mean_energies() {
        let registry = ExperimentalShapeRegistry::builtin();
        let engine = SpectrumEngine::new(PhysicsConfig::analytical());
        let mut checked = 0;
        for entry in registry.entries() {
            let Some(published) = entry.published_mean else {
                continue;
            };
            // 58Co is the only positron emitter in the registry.
            let mode = if entry.parent_z == 27 {
                DecayMode::BetaPlus
            } else {
                DecayMode::BetaMinus
            };
            let ds = entry_dataset(entry, mode, published.endpoint_kev);
            let grid = EnergyGrid::linear_kev(0.0, published.endpoint_kev, 3).expect("grid");
            let result = engine.compute_dataset(&ds, &grid).expect("spectrum");
            let ratio = result.mean_energy_kev / published.mean_energy_kev;
            assert!((ratio - 1.0).abs() < 5.0e-3, "{entry:?}: {ratio}");
            checked += 1;
        }
        assert_eq!(checked, 43);
    }

    /// ¹⁴C, an allowed decay with strong weak magnetism.
    fn c14_dataset() -> DecayDataset {
        let mut ds = parse_first_decay(CO60_ENSDF).expect("parse co60");
        let mass = MassNumber::new(14).expect("a");
        let nuclide =
            |z: u8| Nuclide::new(AtomicNumber::new(z).expect("z"), mass).expect("nuclide");
        ds.parent.nuclide = nuclide(6);
        ds.daughter = nuclide(7);
        ds.branches.truncate(1);
        let branch = &mut ds.branches[0];
        branch.transition_class = TransitionClass::Allowed;
        branch.daughter_level_kev = bspc_types::Uncertain::exact(0.0);
        branch.endpoint_kev = Some(bspc_types::Uncertain::exact(156.476));
        ds
    }

    #[test]
    fn c14_spectrum_has_strong_weak_magnetism() {
        let grid = EnergyGrid::linear_kev(0.0, 156.476, 3).expect("grid");
        let mean = |weak_magnetism| {
            let config = PhysicsConfig {
                weak_magnetism,
                ..PhysicsConfig::analytical()
            };
            let result = SpectrumEngine::new(config).compute_dataset(&c14_dataset(), &grid);
            result.expect("spectrum").mean_energy_kev
        };
        // The negative slope moves the mean energy down by about 1%.
        let change = mean(true) / mean(false) - 1.0;
        assert!((-0.02..-0.005).contains(&change), "{change}");
    }

    #[test]
    fn supplied_shape_factor_of_an_allowed_decay_replaces_the_calculated_one() {
        let supplied = |param: &str| {
            let json = format!(
                r#"{{"entries":[{{"parent_z":6,"parent_a":14,"daughter_level_kev":0.0,
                "reference":"user","param":{param}}}]}}"#
            );
            Arc::new(ExperimentalShapeRegistry::from_json(&json).expect("registry"))
        };
        let grid = EnergyGrid::linear_kev(0.0, 156.476, 3).expect("grid");
        let mean = |param: &str, weak_magnetism| {
            let config = PhysicsConfig {
                weak_magnetism,
                ..PhysicsConfig::analytical()
            };
            let engine = SpectrumEngine::new(config).with_nme_provider(supplied(param));
            let result = engine.compute_dataset(&c14_dataset(), &grid);
            result.expect("spectrum").mean_energy_kev
        };
        let constant = r#"{"Polynomial":{"a":0.0,"b":0.0,"c":0.0}}"#;
        assert_eq!(mean(constant, true), mean(constant, false));
        // This shape uses the second partial wave, so the engine needs the atomic potential.
        let second_wave = r#"{"SecondNonUnique":{"c0":1.0,"c1":0.5}}"#;
        assert!(mean(second_wave, true) > 0.0);
    }

    #[test]
    fn analytical_preset_uses_finite_nucleus_coulomb_ratios() {
        // 204Tl, where the point-nucleus lambda_2 gives a mean energy that is 1% too low
        let mut tl = parse_first_decay(CO60_ENSDF).expect("parse co60");
        let mass = MassNumber::new(204).expect("a");
        let nuclide =
            |z: u8| Nuclide::new(AtomicNumber::new(z).expect("z"), mass).expect("nuclide");
        tl.parent.nuclide = nuclide(81);
        tl.daughter = nuclide(82);
        tl.branches.truncate(1);
        tl.branches[0].transition_class = TransitionClass::UniqueForbidden(1);
        tl.branches[0].endpoint_kev = Some(bspc_types::Uncertain::exact(763.4));
        let grid = EnergyGrid::linear_kev(0.0, 763.4, 3).expect("grid");
        let mean_kev = |config| {
            let result = SpectrumEngine::new(config).compute_dataset(&tl, &grid);
            result.expect("spectrum").mean_energy_kev
        };
        let analytical = mean_kev(PhysicsConfig::analytical());
        let dirac = mean_kev(PhysicsConfig {
            atomic_exchange: ExchangeKind::None,
            radiative: RadiativeKind::Sirlin,
            ..PhysicsConfig::standard_dirac()
        });
        assert!(
            (analytical / dirac - 1.0).abs() < 3e-3,
            "{analytical} {dirac}"
        );
    }

    #[test]
    fn measured_shapes_give_no_approximation_warning() {
        let nuclide = |z: u8, a: u16| {
            let mass = MassNumber::new(a).expect("a");
            Nuclide::new(AtomicNumber::new(z).expect("z"), mass).expect("nuclide")
        };
        let grid = EnergyGrid::linear_kev(0.0, 1500.0, 51).expect("grid");
        let mut ds = parse_first_decay(CO60_ENSDF).expect("parse co60");
        ds.branches.truncate(1);
        ds.branches[0].transition_class = TransitionClass::NonUniqueForbidden(2);
        ds.branches[0].daughter_level_kev = bspc_types::Uncertain::exact(0.0);
        for config in [PhysicsConfig::analytical(), PhysicsConfig::standard_dirac()] {
            let warns = |ds: &DecayDataset| {
                let result = SpectrumEngine::new(config).compute_dataset(ds, &grid);
                let provenance = result.expect("dataset").branches[0]
                    .spectrum
                    .provenance
                    .clone();
                let codes: Vec<_> = provenance.diagnostics.iter().map(|d| &d.code).collect();
                codes.iter().any(|c| *c == "SHAPE_XI_APPROXIMATION")
            };
            // 60Co has no measured shape. 137Cs has one, and it needs lambda_2.
            assert!(warns(&ds));
            let mut cs = ds.clone();
            cs.parent.nuclide = nuclide(55, 137);
            cs.daughter = nuclide(56, 137);
            assert!(!warns(&cs));
        }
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
        let mut an_exchange = PhysicsConfig::analytical();
        an_exchange.atomic_exchange = ExchangeKind::Mougeot;
        for config in [an_exchange, PhysicsConfig::standard_dirac()] {
            for endpoint in [-5.0, 0.0, f64::NAN] {
                ds.branches[0].endpoint_kev = Some(bspc_types::Uncertain::exact(endpoint));
                assert!(matches!(
                    SpectrumEngine::new(config).compute_dataset(&ds, &grid),
                    Err(EngineError::Physics(_))
                ));
            }
        }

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

    /// Beta decay of 141Ce to the first excited state of 141Pr, 7/2- to 5/2+ or 7/2+.
    fn ce141_to(level_kev: &str, spin: &str) -> DecayDataset {
        let text = format!(
            concat!(
                "141PR   141CE B- DECAY (32.508 D)                                               \n",
                "141CE  P 0.0         7/2-              32.508 D  13             580.4     11    \n",
                "141PR  N 1.0         1.0       1         1.0                                    \n",
                "141PR  L {:<10}  {:<18}                                                \n",
                "141PR  B             100       7.0                                          1   \n",
            ),
            level_kev, spin
        );
        let mut dataset = parse_first_decay(&text).expect("parse ce141");
        dataset.branches[0].transition_class = TransitionClass::NonUniqueForbidden(1);
        dataset
    }

    #[test]
    fn single_particle_model_needs_its_switch_and_a_finite_nucleus() {
        let dataset = ce141_to("145.4434", "7/2+");
        let finds_model = |config: PhysicsConfig, dataset: &DecayDataset| {
            SpectrumEngine::new(config)
                .single_particle_transition(dataset, &dataset.branches[0])
                .is_some()
        };
        let mut config = PhysicsConfig::analytical();
        config.use_woods_saxon_fallback = false;
        assert!(!finds_model(config, &dataset));
        config.use_woods_saxon_fallback = true;
        assert!(finds_model(config, &dataset));
        config.finite_nuclear_size = false;
        assert!(!finds_model(config, &dataset));

        config.finite_nuclear_size = true;
        let mut allowed = dataset.clone();
        allowed.branches[0].transition_class = TransitionClass::Allowed;
        assert!(!finds_model(config, &allowed));
        let mut unknown_spin = dataset;
        unknown_spin.branches[0].daughter_spin_parities.clear();
        assert!(!finds_model(config, &unknown_spin));
        unknown_spin.parent.spin_parities.clear();
        assert!(!finds_model(config, &unknown_spin));
    }

    #[test]
    fn supplied_shape_wins_over_the_single_particle_model() {
        let dataset = ce141_to("145.4434", "7/2+");
        let grid = EnergyGrid::linear_kev(0.0, 440.0, 89).expect("grid");
        let mut config = PhysicsConfig::analytical();
        config.use_woods_saxon_fallback = true;
        let shape_of = |config: PhysicsConfig| {
            let result = SpectrumEngine::new(config).compute_dataset(&dataset, &grid);
            let branch = result.expect("compute").branches.remove(0);
            branch.spectrum.provenance.shape_factor_source
        };
        assert!(shape_of(config).contains("Beekhuis"));
        config.use_experimental_shapes = false;
        assert!(shape_of(config).contains("1f7/2 -> 0g7/2"));
    }
}
