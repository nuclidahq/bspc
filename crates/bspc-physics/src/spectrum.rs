//! Single-branch beta-decay spectrum evaluation, normalization, phase-space integral $f$,
//! mean energies $\langle E_\beta \rangle$ and $\langle E_\nu \rangle$, and $\log ft$.

use bspc_math::integrate_gl;
use bspc_types::constants::{ELECTRON_MASS_KEV, fm_to_natural, kev_to_total_w};
use bspc_types::{
    AtomicNumber, DecayMode, EnergyGrid, MassNumber, PhysicsProvenance, TransitionClass,
};

use crate::binding_energies::mean_atomic_excitation_kev;
use crate::corrections::{
    RecoilChannel, nuclear_volume_correction, recoil_correction, weak_magnetism_correction,
};
use crate::error::{PhysicsError, require_positive_energy};
use crate::fermi::signed_z;
use crate::log_ft::log_ft;
use crate::traits::{
    CoulombRatioModel, ExchangeModel, FermiFunctionModel, RadiativeModel, ScreeningModel,
    ShapeFactorModel, TransitionContext,
};

/// Input parameters required to evaluate a single $\beta^-$ or $\beta^+$ transition spectrum.
#[derive(Debug, Clone)]
pub struct BetaTransitionInput {
    /// Daughter atomic number $Z_d$.
    pub z_daughter: AtomicNumber,
    /// Mass number $A$.
    pub mass_number: MassNumber,
    /// Decay mode (`BetaMinus` or `BetaPlus`).
    pub mode: DecayMode,
    /// Transition forbiddenness classification.
    pub transition_class: TransitionClass,
    /// Maximum kinetic energy (endpoint) $E_0$ in keV.
    pub endpoint_kev: f64,
    /// Equivalent uniform nuclear charge radius $R$ in fm.
    pub nuclear_radius_fm: f64,
    /// Human-readable source of `nuclear_radius_fm` for provenance.
    pub nuclear_radius_source: String,
    /// Optional parent half-life in seconds (for $\log ft$).
    pub half_life_sec: Option<f64>,
    /// Optional branching intensity in percent `0..=100` (for partial half-life in $\log ft$).
    pub intensity_percent: Option<f64>,
    /// Whether the atom keeps a part of the decay energy, because the orbitals of the parent and
    /// the daughter atom do not overlap completely.
    pub include_atomic_overlap: bool,
    /// Whether to apply the leading-order kinematic nuclear recoil correction.
    pub include_recoil: bool,
    /// Operator of an allowed transition, which selects the recoil form and whether weak
    /// magnetism applies (ignored for forbidden transitions).
    pub allowed_channel: RecoilChannel,
    /// Whether to average the lepton waves of an allowed transition over the nuclear volume.
    pub include_nuclear_volume: bool,
    /// Weak-magnetism ratio $b / (A c)$ of an allowed Gamow-Teller transition, or `None` to leave
    /// this correction out.
    pub weak_magnetism_ratio: Option<f64>,
}

impl BetaTransitionInput {
    /// Check that this is a $\beta^\pm$ transition with a positive, finite endpoint.
    pub fn validate(&self) -> Result<(), PhysicsError> {
        if self.mode == DecayMode::ElectronCapture {
            return Err(PhysicsError::UnsupportedMode(
                "ElectronCapture is not a beta emission branch".to_string(),
            ));
        }
        require_positive_energy(self.endpoint_kev)
    }

    /// Mean energy in keV that stays in the electrons of the daughter atom.
    fn atomic_excitation_kev(&self) -> f64 {
        if !self.include_atomic_overlap {
            return 0.0;
        }
        mean_atomic_excitation_kev(self.z_daughter).min(MAX_EXCITATION_SHARE * self.endpoint_kev)
    }
}

/// Largest part of the decay energy that can go to the atom. When the decay energy is very small,
/// the inner electrons cannot be excited, and the mean value for all electrons is too large.
const MAX_EXCITATION_SHARE: f64 = 0.1;

/// Computed observables and normalized energy distributions for a single beta branch.
#[derive(Debug, Clone, PartialEq)]
pub struct BranchSpectrum {
    /// Evaluation grid in keV.
    pub energy_kev: Vec<f64>,
    /// Normalized $\beta^\pm$ PDF $N_\beta(E)$ in $\text{keV}^{-1}$ ($\int_0^{E_0} N_\beta(E)\,dE = 1$).
    pub beta_pdf: Vec<f64>,
    /// Normalized neutrino/antineutrino PDF $N_\nu(E_\nu) = N_\beta(E_0 - \Delta E_{\text{ex}} - E_\nu)$ in $\text{keV}^{-1}$.
    pub neutrino_pdf: Vec<f64>,
    /// Mean $\beta^\pm$ kinetic energy $\langle E_\beta \rangle$ in keV.
    pub mean_energy_kev: f64,
    /// Mean neutrino/antineutrino energy
    /// $\langle E_\nu \rangle = E_0 - \Delta E_{\text{ex}} - \langle E_\beta \rangle$ in keV.
    pub neutrino_mean_energy_kev: f64,
    /// Mean energy $\Delta E_{\text{ex}}$ in keV that stays in the electrons of the daughter atom.
    pub atomic_excitation_kev: f64,
    /// Dimensionless phase-space integral $f = \int_1^{W_0} p W (W_0 - W)^2 F_0 L_0 C S_{\text{scr}} (1+\eta_T) (1+\delta_R) R_{\text{rec}}\,dW$,
    /// where $W_0$ is the energy that the electron and the neutrino share.
    pub phase_space_f: f64,
    /// $\log_{10}(f t_{1/2}^{\text{partial}})$ when half-life and intensity are provided.
    pub log_ft: Option<f64>,
    /// Explicit provenance and diagnostics for this branch.
    pub provenance: PhysicsProvenance,
}

/// Trait bundle of physics sub-models injected into `compute_beta_branch` (Dependency Inversion).
pub struct SpectrumModels<'a> {
    /// Fermi + finite nuclear size model.
    pub fermi: &'a dyn FermiFunctionModel,
    /// Coulomb ratios $\lambda_k$ of the higher partial waves.
    pub coulomb_ratios: &'a dyn CoulombRatioModel,
    /// Atomic screening model.
    pub screening: &'a dyn ScreeningModel,
    /// Atomic exchange model $1 + \eta_k(W)$.
    pub exchange: &'a dyn ExchangeModel,
    /// Radiative correction model.
    pub radiative: &'a dyn RadiativeModel,
    /// Nuclear shape-factor model.
    pub shape: &'a dyn ShapeFactorModel,
}

/// Kinetic energy $W - 1$ (about 0.5 µeV) at which the $E = 0$ limit of the spectrum is evaluated.
const THRESHOLD_KINETIC: f64 = 1.0e-12;

/// Number of 16-point Gauss-Legendre panels in the integrals over the spectrum.
const INTEGRATION_PANELS: usize = 16;

/// The unnormalized spectrum $dN/dW$ of one transition: statistical phase space times one factor
/// for each physical effect. Energies are total electron energies $W$ in units of $m_e c^2$.
struct TransitionSpectrum<'a> {
    input: &'a BetaTransitionInput,
    models: &'a SpectrumModels<'a>,
    context: TransitionContext,
}

impl<'a> TransitionSpectrum<'a> {
    /// Spectrum of an electron and a neutrino that share the energy `lepton_energy_kev`.
    fn new(
        input: &'a BetaTransitionInput,
        models: &'a SpectrumModels<'a>,
        lepton_energy_kev: f64,
    ) -> Self {
        let context = TransitionContext {
            z_daughter: input.z_daughter,
            mass_number: input.mass_number,
            mode: input.mode,
            transition_class: input.transition_class,
            w0: kev_to_total_w(lepton_energy_kev),
            nuclear_radius_nat: fm_to_natural(input.nuclear_radius_fm),
        };
        Self {
            input,
            models,
            context,
        }
    }

    /// $dN/dW$ at the total electron energy `w`, or 0 outside $[1, W_0)$.
    fn density(&self, w: f64) -> f64 {
        if w < 1.0 || w >= self.context.w0 {
            return 0.0;
        }
        // At E = 0 the momentum is zero. The Coulomb repulsion then leaves no positrons. For
        // electrons the attraction makes F0 grow as 1/p, so p * F0 has a finite, non-zero limit.
        if w <= 1.0 && self.context.mode == DecayMode::BetaPlus {
            return 0.0;
        }
        let w = w.max(1.0 + THRESHOLD_KINETIC);
        let density = self.phase_space(w)
            * self.fermi_function(w)
            * self.screening(w)
            * self.radiative_correction(w)
            * self.nuclear_shape_with_exchange(w)
            * self.nuclear_volume(w)
            * self.recoil(w)
            * self.weak_magnetism(w);
        density.max(0.0)
    }

    /// Statistical factor $p W (W_0 - W)^2$ of an electron and a massless neutrino.
    fn phase_space(&self, w: f64) -> f64 {
        let electron_momentum = (w * w - 1.0).sqrt();
        let neutrino_energy = self.context.w0 - w;
        electron_momentum * w * neutrino_energy * neutrino_energy
    }

    /// Attraction or repulsion of the $\beta$ particle by the finite nucleus.
    fn fermi_function(&self, w: f64) -> f64 {
        let context = &self.context;
        let fermi = self.models.fermi;
        fermi.evaluate(
            context.z_daughter,
            context.mode,
            context.nuclear_radius_nat,
            w,
        )
    }

    fn screening(&self, w: f64) -> f64 {
        let context = &self.context;
        let screening = self.models.screening;
        screening.evaluate(
            context.z_daughter,
            context.mode,
            context.nuclear_radius_nat,
            w,
        )
    }

    fn radiative_correction(&self, w: f64) -> f64 {
        let context = &self.context;
        let radiative = self.models.radiative;
        radiative.evaluate(context.z_daughter, context.mode, w, context.w0)
    }

    /// Nuclear shape factor $C(W)$. Atomic exchange is part of it, because each electron partial
    /// wave $k$ exchanges with different atomic orbitals.
    fn nuclear_shape_with_exchange(&self, w: f64) -> f64 {
        let electron_term = |k: u32| {
            let coulomb_term = self
                .models
                .coulomb_ratios
                .momentum_term(&self.context, w, k);
            coulomb_term * self.models.exchange.evaluate(w, k)
        };
        let shape = self.models.shape;
        shape.evaluate(&self.context, w, &electron_term)
    }

    fn recoil(&self, w: f64) -> f64 {
        if !self.input.include_recoil {
            return 1.0;
        }
        // Forbidden transitions have no single a_beta_nu; use the Gamow-Teller form there.
        let channel = if self.is_allowed() {
            self.input.allowed_channel
        } else {
            RecoilChannel::GamowTeller
        };
        let context = &self.context;
        recoil_correction(
            w,
            context.w0,
            context.mass_number,
            context.z_daughter,
            channel,
        )
    }

    /// Average of the lepton waves over the nuclear volume. The shape factors of forbidden
    /// transitions have their own nuclear matrix elements for this.
    fn nuclear_volume(&self, w: f64) -> f64 {
        if !self.input.include_nuclear_volume || !self.is_allowed() {
            return 1.0;
        }
        let context = &self.context;
        nuclear_volume_correction(
            w,
            context.w0,
            signed_z(context.z_daughter, context.mode),
            context.nuclear_radius_nat,
            self.input.allowed_channel,
        )
    }

    /// Weak magnetism, which only allowed Gamow-Teller transitions have at leading order.
    fn weak_magnetism(&self, w: f64) -> f64 {
        let is_allowed_gamow_teller =
            self.is_allowed() && self.input.allowed_channel == RecoilChannel::GamowTeller;
        let context = &self.context;
        self.input
            .weak_magnetism_ratio
            .filter(|_| is_allowed_gamow_teller)
            .map_or(1.0, |ratio| {
                weak_magnetism_correction(w, context.w0, context.mode, ratio)
            })
    }

    fn is_allowed(&self) -> bool {
        self.context.transition_class == TransitionClass::Allowed
    }

    /// Phase-space integral $f = \int_1^{W_0} (dN/dW)\,dW$.
    fn phase_space_integral(&self) -> f64 {
        self.integrate(&|w| self.density(w))
    }

    /// Mean kinetic energy $\langle W - 1 \rangle$ of a spectrum with the integral `phase_space_f`.
    fn mean_kinetic_energy(&self, phase_space_f: f64) -> f64 {
        self.integrate(&|w| (w - 1.0) * self.density(w)) / phase_space_f
    }

    fn integrate(&self, integrand: &dyn Fn(f64) -> f64) -> f64 {
        integrate_gl(&integrand, 1.0, self.context.w0, INTEGRATION_PANELS)
            .expect("finite endpoint and at least one panel")
    }

    /// Names of the models that this spectrum uses, and a warning about the shape factor.
    fn provenance(&self) -> PhysicsProvenance {
        let models = self.models;
        let mut provenance = PhysicsProvenance::new(
            self.input.nuclear_radius_source.clone(),
            format!("{} + {}", models.fermi.name(), models.screening.name()),
            models.exchange.name(),
            models.shape.describe(self.context.transition_class),
        );
        provenance.push_info("RADIATIVE_MODEL", models.radiative.name());
        if self.input.include_atomic_overlap {
            provenance.push_info("ATOMIC_OVERLAP", "Mean excitation energy (Bahcall 1963)");
        }
        if let Some((code, message)) = models.shape.warning(&self.context) {
            provenance.push_warning(code, message);
        }
        provenance
    }
}

/// Evaluate a single $\beta^-$ or $\beta^+$ transition spectrum on `grid`.
pub fn compute_beta_branch(
    input: &BetaTransitionInput,
    grid: &EnergyGrid,
    models: &SpectrumModels<'_>,
) -> Result<BranchSpectrum, PhysicsError> {
    input.validate()?;
    let atomic_excitation_kev = input.atomic_excitation_kev();
    let lepton_energy_kev = input.endpoint_kev - atomic_excitation_kev;
    let spectrum = TransitionSpectrum::new(input, models, lepton_energy_kev);
    let phase_space_f = spectrum.phase_space_integral();
    let mean_energy_kev = spectrum.mean_kinetic_energy(phase_space_f) * ELECTRON_MASS_KEV;

    // The density in keV^-1 is dN/dE = (dN/dW) / (m_e c^2), normalized to one decay.
    let norm_kev = phase_space_f * ELECTRON_MASS_KEV;
    let density_per_kev =
        |kinetic_kev: f64| spectrum.density(kev_to_total_w(kinetic_kev)) / norm_kev;
    let energies = grid.as_kev();

    Ok(BranchSpectrum {
        energy_kev: energies.to_vec(),
        beta_pdf: energies.iter().map(|&e| density_per_kev(e)).collect(),
        // The neutrino takes the energy that the electron leaves.
        neutrino_pdf: energies
            .iter()
            .map(|&e| density_per_kev(lepton_energy_kev - e))
            .collect(),
        mean_energy_kev,
        neutrino_mean_energy_kev: (lepton_energy_kev - mean_energy_kev).max(0.0),
        atomic_excitation_kev,
        phase_space_f,
        log_ft: log_ft(phase_space_f, input.half_life_sec, input.intensity_percent),
        provenance: spectrum.provenance(),
    })
}

#[cfg(test)]
mod tests {
    use bspc_math::integrate_trapezoid;

    use crate::corrections::{NoRadiative, NoScreening, RoseScreeningModel, SirlinRadiativeModel};
    use crate::exchange::NoExchange;
    use crate::fermi::AnalyticalFermiModel;
    use crate::shape::StandardShapeModel;

    use super::*;

    fn standard_models() -> (
        AnalyticalFermiModel,
        RoseScreeningModel,
        NoExchange,
        SirlinRadiativeModel,
        StandardShapeModel,
    ) {
        (
            AnalyticalFermiModel {
                include_finite_size: true,
            },
            RoseScreeningModel,
            NoExchange,
            SirlinRadiativeModel,
            StandardShapeModel,
        )
    }

    #[test]
    fn rejects_ec_and_non_positive_endpoints() {
        let (fermi, screening, exchange, radiative, shape) = standard_models();
        let models = SpectrumModels {
            fermi: &fermi,
            coulomb_ratios: &fermi,
            screening: &screening,
            exchange: &exchange,
            radiative: &radiative,
            shape: &shape,
        };
        let grid = EnergyGrid::linear_kev(1.0, 100.0, 10).expect("grid");

        let mut input = BetaTransitionInput {
            z_daughter: AtomicNumber::new(25).expect("Mn"),
            mass_number: MassNumber::new(55).expect("55"),
            mode: DecayMode::ElectronCapture,
            transition_class: TransitionClass::Allowed,
            endpoint_kev: 231.0,
            nuclear_radius_fm: 4.8,
            nuclear_radius_source: "Elton".to_string(),
            half_life_sec: None,
            intensity_percent: None,
            include_atomic_overlap: false,
            include_recoil: true,
            allowed_channel: RecoilChannel::GamowTeller,
            include_nuclear_volume: false,
            weak_magnetism_ratio: None,
        };
        assert!(compute_beta_branch(&input, &grid, &models).is_err());

        input.mode = DecayMode::BetaMinus;
        input.endpoint_kev = 0.0;
        assert!(compute_beta_branch(&input, &grid, &models).is_err());
    }

    #[test]
    fn spectrum_has_the_physical_limit_at_zero_energy() {
        let (fermi, screening, exchange, radiative, shape) = standard_models();
        let models = SpectrumModels {
            fermi: &fermi,
            coulomb_ratios: &fermi,
            screening: &screening,
            exchange: &exchange,
            radiative: &radiative,
            shape: &shape,
        };
        // Grid points: the limit, two points just above it, and the endpoint
        let e0 = 66.98;
        let grid = EnergyGrid::from_vec(vec![0.0, 1.0e-6, 1.0e-3, e0]).expect("grid");
        let mut input = BetaTransitionInput {
            z_daughter: AtomicNumber::new(29).expect("Cu"),
            mass_number: MassNumber::new(63).expect("63"),
            mode: DecayMode::BetaMinus,
            transition_class: TransitionClass::Allowed,
            endpoint_kev: e0,
            nuclear_radius_fm: 5.0,
            nuclear_radius_source: "Elton".to_string(),
            half_life_sec: None,
            intensity_percent: None,
            include_atomic_overlap: false,
            include_recoil: true,
            allowed_channel: RecoilChannel::GamowTeller,
            include_nuclear_volume: false,
            weak_magnetism_ratio: None,
        };

        // Electrons: finite and continuous at E = 0, and the antineutrino has the same value at E0
        let bm = compute_beta_branch(&input, &grid, &models).expect("bm");
        let limit = bm.beta_pdf[0];
        assert!(limit > 0.04 && limit < 0.045, "63Ni N(0) = {limit}");
        assert!((limit / bm.beta_pdf[1] - 1.0).abs() < 1e-5);
        assert!((limit / bm.beta_pdf[2] - 1.0).abs() < 1e-3);
        assert!((bm.neutrino_pdf[3] / limit - 1.0).abs() < 1e-12);
        assert!(bm.beta_pdf[3].abs() < 1e-15);

        // Positrons: no emission at E = 0, and finite values just above it
        input.mode = DecayMode::BetaPlus;
        let bp = compute_beta_branch(&input, &grid, &models).expect("bp");
        assert!(bp.beta_pdf[0].abs() < 1e-300);
        assert!(bp.beta_pdf.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn electron_neutrino_and_daughter_atom_share_the_decay_energy() {
        let (fermi, screening, exchange, radiative, shape) = standard_models();
        let models = SpectrumModels {
            fermi: &fermi,
            coulomb_ratios: &fermi,
            screening: &screening,
            exchange: &exchange,
            radiative: &radiative,
            shape: &shape,
        };
        let without_overlap = BetaTransitionInput {
            z_daughter: AtomicNumber::new(29).expect("Cu"),
            mass_number: MassNumber::new(63).expect("63"),
            mode: DecayMode::BetaMinus,
            transition_class: TransitionClass::Allowed,
            endpoint_kev: 66.98,
            nuclear_radius_fm: 5.0,
            nuclear_radius_source: "Elton".to_string(),
            half_life_sec: None,
            intensity_percent: None,
            include_atomic_overlap: false,
            include_recoil: true,
            allowed_channel: RecoilChannel::GamowTeller,
            include_nuclear_volume: false,
            weak_magnetism_ratio: None,
        };
        let with_overlap = BetaTransitionInput {
            include_atomic_overlap: true,
            ..without_overlap.clone()
        };
        let excitation_kev = mean_atomic_excitation_kev(with_overlap.z_daughter);
        let last_kev = 66.98 - 0.5 * excitation_kev;
        let grid = EnergyGrid::from_vec(vec![0.0, last_kev]).expect("grid");
        let compute = |input| compute_beta_branch(input, &grid, &models).expect("63Ni");
        let (without, with) = (compute(&without_overlap), compute(&with_overlap));

        assert_eq!(without.atomic_excitation_kev, 0.0);
        assert_eq!(with.atomic_excitation_kev, excitation_kev);
        let reports_overlap = |spectrum: &BranchSpectrum| {
            let mut diagnostics = spectrum.provenance.diagnostics.iter();
            diagnostics.any(|diagnostic| diagnostic.code == "ATOMIC_OVERLAP")
        };
        assert!(reports_overlap(&with) && !reports_overlap(&without));
        for spectrum in [&without, &with] {
            let total_kev = spectrum.mean_energy_kev
                + spectrum.neutrino_mean_energy_kev
                + spectrum.atomic_excitation_kev;
            assert!((total_kev - 66.98).abs() < 1e-10);
        }
        assert!(with.mean_energy_kev < without.mean_energy_kev);
        assert!(with.phase_space_f < without.phase_space_f);
        // The spectrum ends before the decay energy
        assert!(without.beta_pdf[1] > 0.0);
        assert_eq!(with.beta_pdf[1], 0.0);

        // A very small decay energy cannot excite the inner electrons
        let small = BetaTransitionInput {
            endpoint_kev: 0.1,
            ..with_overlap
        };
        assert!((small.atomic_excitation_kev() - 0.01).abs() < 1e-15);
    }

    fn p32_input() -> BetaTransitionInput {
        BetaTransitionInput {
            z_daughter: AtomicNumber::new(16).expect("S"),
            mass_number: MassNumber::new(32).expect("32"),
            mode: DecayMode::BetaMinus,
            transition_class: TransitionClass::Allowed,
            endpoint_kev: 1710.66,
            nuclear_radius_fm: 4.2,
            nuclear_radius_source: "Elton".to_string(),
            half_life_sec: Some(14.268 * 86_400.0),
            intensity_percent: Some(100.0),
            include_atomic_overlap: false,
            include_recoil: true,
            allowed_channel: RecoilChannel::GamowTeller,
            include_nuclear_volume: false,
            weak_magnetism_ratio: None,
        }
    }

    #[test]
    fn computes_normalized_p32_and_sr90_and_non_unique_warning() {
        let (fermi, screening, exchange, radiative, shape) = standard_models();
        let models = SpectrumModels {
            fermi: &fermi,
            coulomb_ratios: &fermi,
            screening: &screening,
            exchange: &exchange,
            radiative: &radiative,
            shape: &shape,
        };

        // 32P -> 32S (Allowed, E0 = 1710.66 keV, <E_beta> ~ 694.9 keV, T1/2 = 14.268 d)
        let grid = EnergyGrid::linear_kev(0.0, 1720.0, 861).expect("grid");
        let p32 = p32_input();
        let res = compute_beta_branch(&p32, &grid, &models).expect("p32");
        let area_b = integrate_trapezoid(&res.energy_kev, &res.beta_pdf).expect("trap");
        let area_nu = integrate_trapezoid(&res.energy_kev, &res.neutrino_pdf).expect("trap");
        assert!((area_b - 1.0).abs() < 2e-3, "area_b={area_b}");
        assert!((area_nu - 1.0).abs() < 2e-3, "area_nu={area_nu}");
        assert!(
            (res.mean_energy_kev - 694.9).abs() < 4.0,
            "32P <E> = {}",
            res.mean_energy_kev
        );
        assert!(
            (res.log_ft.expect("log_ft") - 7.90).abs() < 0.05,
            "32P log_ft = {:?}",
            res.log_ft
        );

        // Weak magnetism (+0.5 %/MeV slope) hardens an allowed GT beta- spectrum slightly
        let p32_wm = BetaTransitionInput {
            weak_magnetism_ratio: Some(3.69),
            ..p32.clone()
        };
        let res_wm = compute_beta_branch(&p32_wm, &grid, &models).expect("p32 wm");
        let d_wm = res_wm.mean_energy_kev - res.mean_energy_kev;
        assert!(d_wm > 0.3 && d_wm < 3.0, "32P WM mean shift {d_wm} keV");

        // A pure Fermi transition takes the Fermi recoil form and no weak magnetism
        let p32_f = BetaTransitionInput {
            allowed_channel: RecoilChannel::Fermi,
            ..p32.clone()
        };
        let p32_f_wm = BetaTransitionInput {
            weak_magnetism_ratio: Some(3.69),
            ..p32_f.clone()
        };
        let res_f = compute_beta_branch(&p32_f, &grid, &models).expect("p32 F");
        let res_f_wm = compute_beta_branch(&p32_f_wm, &grid, &models).expect("p32 F wm");
        assert!((res_f_wm.mean_energy_kev - res_f.mean_energy_kev).abs() < 1e-12);
        assert!((res_f.mean_energy_kev - res.mean_energy_kev).abs() > 1e-4);
        assert!((res_f.mean_energy_kev - res.mean_energy_kev).abs() < 0.5);

        // Non-unique forbidden with recoil disabled and no half-life emits SHAPE_XI_APPROXIMATION warning
        let no_scr = NoScreening;
        let no_rad = NoRadiative;
        let bare = SpectrumModels {
            fermi: &fermi,
            coulomb_ratios: &fermi,
            screening: &no_scr,
            exchange: &exchange,
            radiative: &no_rad,
            shape: &shape,
        };
        let nu = BetaTransitionInput {
            transition_class: TransitionClass::NonUniqueForbidden(1),
            half_life_sec: None,
            intensity_percent: None,
            include_atomic_overlap: false,
            include_recoil: false,
            allowed_channel: RecoilChannel::GamowTeller,
            include_nuclear_volume: false,
            weak_magnetism_ratio: None,
            ..p32
        };
        let res_nu = compute_beta_branch(&nu, &grid, &bare).expect("nu");
        assert!(res_nu.log_ft.is_none());
        assert!(
            res_nu
                .provenance
                .diagnostics
                .iter()
                .any(|d| d.code == "SHAPE_XI_APPROXIMATION")
        );

        // Forbidden transition with recoil enabled skips allowed-only weak magnetism
        let nu_rec = BetaTransitionInput {
            include_atomic_overlap: false,
            include_recoil: true,
            allowed_channel: RecoilChannel::GamowTeller,
            include_nuclear_volume: false,
            weak_magnetism_ratio: None,
            ..nu
        };
        let res_nu_rec = compute_beta_branch(&nu_rec, &grid, &bare).expect("nu_rec");
        assert!((res_nu_rec.mean_energy_kev - res_nu.mean_energy_kev).abs() < 1.0);
    }

    #[test]
    fn nuclear_volume_lowers_the_mean_energy_of_an_allowed_electron_spectrum() {
        let grid = EnergyGrid::linear_kev(0.0, 1710.66, 3).expect("grid");
        let fermi = AnalyticalFermiModel {
            include_finite_size: true,
        };
        let models = SpectrumModels {
            fermi: &fermi,
            coulomb_ratios: &fermi,
            screening: &NoScreening,
            exchange: &NoExchange,
            radiative: &NoRadiative,
            shape: &StandardShapeModel,
        };
        let mean = |include_nuclear_volume, transition_class| {
            let input = BetaTransitionInput {
                transition_class,
                include_nuclear_volume,
                ..p32_input()
            };
            let spectrum = compute_beta_branch(&input, &grid, &models).expect("spectrum");
            spectrum.mean_energy_kev
        };
        let allowed = TransitionClass::Allowed;
        let change = mean(true, allowed) / mean(false, allowed) - 1.0;
        assert!((-1.0e-3..-1.0e-4).contains(&change), "{change}");
        let forbidden = TransitionClass::UniqueForbidden(1);
        assert_eq!(mean(true, forbidden), mean(false, forbidden));
    }
}
