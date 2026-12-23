//! Error types for beta-decay and electron-capture physics calculations.

use bspc_atomic::AtomicError;
use bspc_math::MathError;
use thiserror::Error;

/// Errors returned by physics calculations in `bspc-physics`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PhysicsError {
    /// Transition endpoint energy must be strictly positive.
    #[error("invalid transition endpoint energy: {0} keV")]
    InvalidEndpoint(String),

    /// Decay mode is not supported by the requested spectrum calculator.
    #[error("unsupported decay mode for beta spectrum: {0}")]
    UnsupportedMode(String),

    /// Underlying numerical/mathematical error.
    #[error("math error: {0}")]
    Math(#[from] MathError),

    /// Underlying atomic or Dirac solver error.
    #[error("atomic solver error: {0}")]
    Atomic(#[from] AtomicError),
}

/// Check that a transition energy (endpoint or $Q_{EC}^*$) in keV is finite and positive.
pub(crate) fn require_positive_energy(energy_kev: f64) -> Result<(), PhysicsError> {
    if energy_kev.is_finite() && energy_kev > 0.0 {
        Ok(())
    } else {
        Err(PhysicsError::InvalidEndpoint(energy_kev.to_string()))
    }
}
