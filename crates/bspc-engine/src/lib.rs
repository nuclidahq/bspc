//! High-level spectrum engine, physics presets, and parallel batch execution for `bspc`.

pub mod config;
pub mod engine;
pub mod error;
mod potentials;
mod random;
pub mod results;
pub mod uncertainty;

pub use config::{ExchangeKind, LeptonSolverKind, PhysicsConfig, RadiativeKind};
pub use engine::SpectrumEngine;
pub use error::EngineError;
pub use results::{BranchResult, DecayResult, EcBranchOutput};
pub use uncertainty::{
    UncertaintyResult, propagate_uncertainty_linear, propagate_uncertainty_mc, random_seed,
};

/// Package version string for `bspc-engine`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::VERSION;

    #[test]
    fn version_is_non_empty() {
        assert_ne!(VERSION, "");
    }
}
