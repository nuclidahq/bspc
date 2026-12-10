//! Mathematical primitives: complex Gamma, Dirac-Coulomb wavefunctions, Wigner 3j/6j/9j, and quadrature.

/// Package version string for `bspc-math`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::VERSION;

    #[test]
    fn version_is_non_empty() {
        assert_ne!(VERSION, "");
    }
}
