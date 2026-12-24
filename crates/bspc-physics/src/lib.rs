//! Beta-decay and electron-capture physics: Fermi functions, radiative/recoil/screening corrections,
//! nuclear shape factors, and single-branch spectrum evaluation.

pub mod binding_energies;
pub mod bremsstrahlung;
pub mod corrections;
pub mod ec;
pub mod error;
pub mod exchange;
pub mod fermi;
mod first_forbidden;
mod log_ft;
pub mod numerical_dirac;
pub mod relaxation;
pub mod shape;
pub mod spectrum;
pub mod traits;

pub use binding_energies::{
    atomic_binding_mismatch_kev, experimental_binding_energy_kev, mean_atomic_excitation_kev,
    total_atomic_binding_kev,
};
pub use bremsstrahlung::{
    InternalBremsstrahlungResult, compute_internal_bremsstrahlung, kub_lewis_ford_kernel,
};

pub use corrections::{
    NoRadiative, NoScreening, RecoilChannel, RoseScreeningModel, SirlinHigherOrderRadiativeModel,
    SirlinRadiativeModel, nuclear_mass_me, nuclear_volume_correction, recoil_correction, spence_l,
    weak_magnetism_correction, weak_magnetism_ratio,
};
pub use ec::{EcBranchResult, EcShellCapture, EcTransitionInput, compute_ec_branch};
pub use error::PhysicsError;
pub use exchange::{DiracExchangeModel, ExchangeScheme, ExchangeSettings, NoExchange};
pub use fermi::{
    AnalyticalFermiModel, analytical_lambda_k, finite_size_l0, generalized_fermi_f, point_fermi_f0,
    signed_z,
};
pub use first_forbidden::{SingleParticleShapeModel, axial_charge_enhancement};
pub use numerical_dirac::{TabulatedDiracModel, numerical_fl_k, numerical_lambda_k};
pub use relaxation::{
    AtomicRelaxationResult, compute_ec_relaxation, k_beta_to_k_alpha_ratio, k_fluorescence_yield,
    l_fluorescence_yield,
};
pub use shape::{CustomNuclearShapeModel, StandardShapeModel, unique_forbidden_shape};
pub use spectrum::{BetaTransitionInput, BranchSpectrum, SpectrumModels, compute_beta_branch};
pub use traits::{
    CoulombRatioModel, ExchangeModel, FermiFunctionModel, RadiativeModel, ScreeningModel,
    ShapeFactorModel, TransitionContext,
};

/// Package version string for `bspc-physics`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::VERSION;

    #[test]
    fn version_is_non_empty() {
        assert_ne!(VERSION, "");
    }
}
