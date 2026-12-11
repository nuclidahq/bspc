//! Error types for the high-level `bspc-engine` orchestration crate.

use bspc_ensdf::EnsdfError;
use bspc_physics::PhysicsError;
use bspc_types::TypeError;
use thiserror::Error;

/// Top-level errors returned by `SpectrumEngine`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum EngineError {
    /// Domain type validation error.
    #[error("type error: {0}")]
    Type(#[from] TypeError),

    /// ENSDF parsing error.
    #[error("ENSDF error: {0}")]
    Ensdf(#[from] EnsdfError),

    /// Physics evaluation error.
    #[error("physics error: {0}")]
    Physics(#[from] PhysicsError),

    /// Dataset contains no computable beta-emission branches.
    #[error("dataset '{0}' has no computable beta-emission branches")]
    NoBetaBranches(String),
}
