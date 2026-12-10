//! High-level spectrum engine, physics presets, uncertainty propagation, and parallel batch execution.

/// Package version string for `bspc-engine`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::VERSION;

    #[test]
    fn version_is_non_empty() {
        assert_ne!(VERSION, "");
    }
}
