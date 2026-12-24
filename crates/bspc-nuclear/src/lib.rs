//! Nuclear structure for forbidden beta transitions: Woods-Saxon nucleon states, one-nucleon
//! transitions of the spherical shell model, matrix elements from other programs, and a registry of
//! measured shape factors.

pub mod error;
pub mod matrix_elements;
pub mod nuclear_core;
pub mod registry;
mod shell_model;
pub mod single_particle_transition;
pub mod woods_saxon;

pub use error::NuclearError;
pub use matrix_elements::FirstForbiddenMatrixElements;
pub use nuclear_core::{NuclearCore, OccupiedOrbital};
pub use registry::{
    ExperimentalShapeRegistry, NuclearMatrixElementProvider, ShapeFactorEntry, ShapeFactorParam,
};
pub use shell_model::NucleonOrbital;
pub use single_particle_transition::{NuclearLevel, SingleParticleTransition};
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
