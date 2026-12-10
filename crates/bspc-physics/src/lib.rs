//! Beta-decay and electron-capture physics: Behrens-Bühring formalism, radiative/recoil corrections, and EC.

/// Package version string for `bspc-physics`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::VERSION;

    #[test]
    fn version_is_non_empty() {
        assert_ne!(VERSION, "");
    }
}
