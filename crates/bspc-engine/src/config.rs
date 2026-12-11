//! Composable physics configuration presets for `SpectrumEngine`.

/// Physics configuration controlling which analytical/numerical corrections are enabled.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysicsConfig {
    /// Include analytical finite nuclear size correction $L_0(Z, W)$.
    pub finite_nuclear_size: bool,
    /// Include atomic screening correction (Rose 1936 in analytical preset).
    pub atomic_screening: bool,
    /// Include Sirlin (1967) outer radiative correction.
    pub radiative_correction: bool,
    /// Include leading-order kinematic nuclear recoil correction.
    pub nuclear_recoil: bool,
}

impl PhysicsConfig {
    /// Fast analytical preset with finite nuclear size, Rose screening, Sirlin radiative, and recoil.
    pub const fn analytical() -> Self {
        Self {
            finite_nuclear_size: true,
            atomic_screening: true,
            radiative_correction: true,
            nuclear_recoil: true,
        }
    }

    /// Bare point-nucleus Fermi preset (no finite size, screening, radiative, or recoil).
    pub const fn bare_fermi() -> Self {
        Self {
            finite_nuclear_size: false,
            atomic_screening: false,
            radiative_correction: false,
            nuclear_recoil: false,
        }
    }
}

impl Default for PhysicsConfig {
    fn default() -> Self {
        Self::analytical()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_have_expected_flags() {
        let an = PhysicsConfig::default();
        assert_eq!(an, PhysicsConfig::analytical());
        assert!(an.finite_nuclear_size);
        assert!(an.atomic_screening);
        assert!(an.radiative_correction);
        assert!(an.nuclear_recoil);

        let bare = PhysicsConfig::bare_fermi();
        assert!(!bare.finite_nuclear_size);
        assert!(!bare.atomic_screening);
        assert!(!bare.radiative_correction);
        assert!(!bare.nuclear_recoil);
    }
}
