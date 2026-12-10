//! Nuclear charge distributions, self-consistent DHFS/DHF atomic potentials, radial Dirac solver, and atomic exchange.

/// Package version string for `bspc-atomic`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::VERSION;

    #[test]
    fn version_is_non_empty() {
        assert_ne!(VERSION, "");
    }
}
