//! Error types for ENSDF parsing and reference-table loading.

use thiserror::Error;

/// Errors returned while parsing ENSDF datasets or reference nuclear/atomic tables.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum EnsdfError {
    /// Failed to parse an ENSDF 5-character NUCID field.
    #[error("invalid ENSDF NUCID '{0}'")]
    InvalidNucid(String),

    /// Failed to parse a numeric ENSDF field.
    #[error("invalid numeric field '{0}'")]
    InvalidNumber(String),

    /// Failed to parse an ENSDF half-life field or unit.
    #[error("invalid half-life field '{0}'")]
    InvalidHalfLife(String),

    /// Decay dataset is missing a Parent (`P`) record.
    #[error("ENSDF dataset '{0}' is missing a Parent (P) record")]
    MissingParent(String),

    /// Reference CSV table is malformed.
    #[error("invalid reference CSV row: {0}")]
    InvalidCsv(String),

    /// I/O error while reading or writing an ENSDF stream.
    #[error("ENSDF stream I/O error: {0}")]
    Io(String),
}
