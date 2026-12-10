//! Core domain types, CODATA 2022 physical constants, and provenance tracking for `bspc`.

pub mod constants;
pub mod error;
pub mod grid;
pub mod nuclide;
pub mod provenance;
pub mod spin;
pub mod uncertain;

pub use error::TypeError;
pub use grid::EnergyGrid;
pub use nuclide::{AtomicNumber, MassNumber, Nuclide};
pub use provenance::{Diagnostic, DiagnosticLevel, PhysicsProvenance};
pub use spin::{DecayMode, Parity, SpinParity, TransitionClass};
pub use uncertain::{Qualifier, Uncertain};

/// Package version string for `bspc-types`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::VERSION;

    #[test]
    fn version_is_non_empty() {
        assert_ne!(VERSION, "");
    }
}
