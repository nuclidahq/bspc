//! Error types for atomic and nuclear radial potential and Dirac solvers.

use bspc_math::MathError;
use thiserror::Error;

/// Errors returned by potential builders and radial Dirac solvers in `bspc-atomic`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum AtomicError {
    /// Invalid physical or numerical parameter.
    #[error("invalid atomic solver parameter: {0}")]
    InvalidParameter(String),

    /// Bound-state or SCF iteration failed to converge.
    #[error("atomic solver failed to converge: {0}")]
    ConvergenceFailure(String),

    /// Underlying mathematical error.
    #[error("math error: {0}")]
    Math(#[from] MathError),
}
