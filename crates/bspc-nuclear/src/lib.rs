//! Nuclear structure models: Woods-Saxon nucleon states, Behrens-Bühring NMEs, CVC, and experimental shape factors.

/// Package version string for `bspc-nuclear`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::VERSION;

    #[test]
    fn version_is_non_empty() {
        assert_ne!(VERSION, "");
    }
}
