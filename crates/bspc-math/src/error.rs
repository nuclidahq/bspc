//! Error types for mathematical primitives in `bspc-math`.

use thiserror::Error;

/// Errors returned by numerical and special-function routines.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MathError {
    /// Input argument lies outside the valid mathematical domain.
    #[error("invalid mathematical domain: {0}")]
    InvalidDomain(String),

    /// Iterative algorithm failed to converge within the iteration budget.
    #[error("failed to converge: {0}")]
    ConvergenceFailure(String),
}
