//! High-level spectrum engine, physics presets, and parallel batch execution for `bspc`.

pub mod config;
pub mod engine;
pub mod error;

pub use config::PhysicsConfig;
pub use engine::{BranchResult, DecayResult, SpectrumEngine};
pub use error::EngineError;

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
