//! Strict 80-column ENSDF parser, AME2020/Angeli-Marinova reference loaders, and decay-scheme resolver.

pub mod error;
pub mod fields;
pub mod model;
pub mod parser;
pub mod reference;

pub use error::EnsdfError;
pub use model::{DaughterLevel, DecayBranch, DecayDataset, NormalizationRecord, ParentRecord};
pub use parser::{expected_daughter_z, parse_ensdf, parse_first_decay};
pub use reference::{GroundStateRef, ReferenceTable, Subshell, elton_rms_radius_fm};

/// Package version string for `bspc-ensdf`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::VERSION;

    #[test]
    fn version_is_non_empty() {
        assert_ne!(VERSION, "");
    }
}
