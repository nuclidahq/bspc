//! ENSDF fixed-column parser, reference nuclear/atomic data loaders, and decay-scheme resolver.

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
