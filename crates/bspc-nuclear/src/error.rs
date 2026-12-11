//! Error types for nuclear structure, Woods-Saxon solver, and shape-factor registry.

use bspc_math::MathError;
use thiserror::Error;

/// Errors returned by `bspc-nuclear`.
#[derive(Debug, Error)]
pub enum NuclearError {
    /// Invalid physical or quantum-number parameter.
    #[error("invalid nuclear parameter: {0}")]
    InvalidParameter(String),

    /// Underlying mathematical solver error.
    #[error("math error: {0}")]
    Math(#[from] MathError),

    /// JSON serialization or deserialization error for NME / shape-factor tables.
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
}
