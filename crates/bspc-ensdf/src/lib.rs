//! Strict 80-column ENSDF parser, AME2020/Angeli-Marinova reference loaders, and decay-scheme resolver.

pub mod error;
pub mod fields;
pub mod model;
pub mod parser;
pub mod reference;
pub mod stream;
pub mod writer;

pub use error::EnsdfError;
pub use model::{
    BranchContinuation, DaughterLevel, DecayBranch, DecayDataset, NormalizationRecord, ParentRecord,
};
pub use parser::{expected_daughter_z, parse_ensdf, parse_first_decay};
pub use reference::{GroundStateRef, ReferenceTable, Subshell, elton_rms_radius_fm};
pub use stream::{EnsdfReader, parse_ensdf_reader};
pub use writer::{
    format_ensdf, format_ensdf_dataset, format_nucid, format_spin_parities, write_ensdf,
    write_ensdf_dataset,
};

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
