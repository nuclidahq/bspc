//! Beta-decay and electron-capture physics: Fermi functions, radiative/recoil/screening corrections,
//! nuclear shape factors, and single-branch spectrum evaluation.

pub mod corrections;
pub mod error;
pub mod fermi;
pub mod shape;
pub mod spectrum;
pub mod traits;

pub use corrections::{
    NoRadiative, NoScreening, RoseScreeningModel, SirlinRadiativeModel, recoil_correction, spence_l,
};
pub use error::PhysicsError;
pub use fermi::{
    AnalyticalFermiModel, finite_size_l0, generalized_fermi_f, point_fermi_f0, signed_z,
};
pub use shape::{AnalyticalShapeModel, analytical_lambda_k, unique_forbidden_shape};
pub use spectrum::{AnalyticalModels, BetaTransitionInput, BranchSpectrum, compute_beta_branch};
pub use traits::{
    FermiFunctionModel, RadiativeModel, ScreeningModel, ShapeFactorModel, TransitionContext,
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
