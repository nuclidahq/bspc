//! Domain validation error types for `bspc-types`.

use thiserror::Error;

/// Validation errors for core nuclear and numerical domain types.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum TypeError {
    /// Atomic number outside valid range `1..=118`.
    #[error("atomic number Z={0} out of valid range 1..=118")]
    InvalidAtomicNumber(u8),

    /// Unknown chemical element symbol.
    #[error("unknown element symbol: '{0}'")]
    UnknownElementSymbol(String),

    /// Mass number outside valid range `1..=350`.
    #[error("mass number A={0} out of valid range 1..=350")]
    InvalidMassNumber(u16),

    /// Mass number smaller than atomic number.
    #[error("mass number A={a} cannot be smaller than atomic number Z={z}")]
    MassSmallerThanAtomicNumber {
        /// Atomic number.
        z: u8,
        /// Mass number.
        a: u16,
    },

    /// Energy grid must contain at least 2 strictly increasing finite points.
    #[error("invalid energy grid: {0}")]
    InvalidEnergyGrid(String),
}
