//! Nuclear structure models for non-unique forbidden beta transitions:
//! radial Woods-Saxon + spin-orbit + Coulomb nucleon solver, Behrens-Bühring
//! single-particle form factors, $\Lambda_{\text{CVC}}$, curated experimental
//! shape-factor registry, and pluggable many-body NME provider trait.

pub mod error;
pub mod form_factors;
pub mod registry;
mod shell_model;
mod single_particle_estimate;
pub mod woods_saxon;

pub use error::NuclearError;
pub use form_factors::{
    FREE_GA_OVER_GV, FormFactorSet, evaluate_form_factor_shape, lambda_cvc,
    single_particle_coupling, single_particle_form_factors_k1,
};
pub use registry::{
    ExperimentalShapeRegistry, NuclearMatrixElementProvider, ShapeFactorEntry, ShapeFactorParam,
};
pub use single_particle_estimate::woods_saxon_first_non_unique_entry;
pub use woods_saxon::{
    E2_MEV_FM, HBAR2_OVER_2MN_MEV_FM2, NucleonWavefunction, WoodsSaxonParams,
    radial_transition_integral, solve_nucleon_state,
};

/// Package version string for `bspc-nuclear`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::VERSION;

    #[test]
    fn version_is_non_empty() {
        assert_ne!(VERSION, "");
    }
}
