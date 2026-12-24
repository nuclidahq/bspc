//! Composable physics configuration presets for `SpectrumEngine`.

/// Radial lepton wavefunction solver and nuclear charge model selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeptonSolverKind {
    /// Fast analytical Fermi function $F_0 L_0$ with Rose (1936) screening.
    ///
    /// With a finite nucleus, the Coulomb ratios $\lambda_k$ of forbidden decays still come from the
    /// Dirac equation, because the closed formula is for a point nucleus.
    Analytical,
    /// Numerical radial Dirac solver with uniform-sphere nucleus and Molière screening.
    DiracMoliere,
    /// Numerical radial Dirac solver with 2-parameter Fermi nucleus and Molière screening.
    DiracFermi2p,
    /// Numerical radial Dirac solver with self-consistent relativistic DHFS atomic potential.
    DiracDhfs,
}

/// Atomic exchange correction scheme for $\beta^-$ decay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExchangeKind {
    /// Atomic exchange disabled ($1 + \eta_T = 1$).
    None,
    /// Harston-Pyper (1992) / Mougeot (2014) orthogonal Dirac exchange.
    Mougeot,
    /// Nitescu et al. (2023) Löwdin non-orthogonal Dirac exchange.
    Lowdin,
}

/// Outer and higher-order radiative correction model selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadiativeKind {
    /// Radiative corrections disabled.
    None,
    /// Sirlin (1967) universal $O(\alpha)$ outer radiative correction.
    Sirlin,
    /// Sirlin (1967) $O(\alpha)$ plus Sirlin-Zucchini / Wilkinson $O(Z\alpha^2, Z^2\alpha^3)$.
    SirlinHigherOrder,
}

/// Physics configuration controlling which analytical/numerical models and corrections are enabled.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysicsConfig {
    /// Lepton wavefunction solver (analytical vs. numerical radial Dirac).
    pub lepton_solver: LeptonSolverKind,
    /// Include finite nuclear size correction ($L_0$ in analytical mode; finite nucleus in Dirac mode),
    /// and average the lepton waves of allowed decays over the nuclear volume.
    ///
    /// Applies to beta branches. Electron Capture always uses a finite-size nucleus.
    pub finite_nuclear_size: bool,
    /// Include atomic screening (Rose in analytical mode; screened atomic potential in Dirac mode).
    ///
    /// Applies to beta branches. Electron Capture always uses a screened atom.
    pub atomic_screening: bool,
    /// Atomic exchange correction scheme for $\beta^-$ decay, in every lepton-solver mode.
    pub atomic_exchange: ExchangeKind,
    /// Include the energy that stays in the daughter atom, because the orbitals of the parent and
    /// the daughter atom do not overlap completely.
    ///
    /// Applies to beta branches. It lowers the end of the spectrum by about 30 to 230 eV. The
    /// endpoint must come from atomic masses, as in most evaluations. The $EC/\beta^+$ ratio always
    /// includes this correction.
    pub atomic_overlap: bool,
    /// Radiative correction model.
    pub radiative: RadiativeKind,
    /// Include leading-order kinematic nuclear recoil correction.
    pub nuclear_recoil: bool,
    /// Include the leading weak-magnetism correction for allowed Gamow-Teller transitions.
    ///
    /// Its strength comes from the conserved vector current (CVC) and the measured gamma width of the
    /// analog transition (¹⁴C), or from the spin flip of one nucleon ($b/Ac \approx 3.7$). The second
    /// value ignores the orbital motion of the nucleons, so it is an estimate for complex nuclei.
    pub weak_magnetism: bool,
    /// Apply curated experimental / many-body shape factors to allowed and
    /// non-unique forbidden transitions.
    pub use_experimental_shapes: bool,
    /// Calculate the shape factor of unmeasured first-forbidden non-unique transitions for one
    /// nucleon in a Woods-Saxon potential, with exact lepton waves in the finite nucleus.
    ///
    /// Off in every preset: without configuration mixing and meson-exchange currents, it is often
    /// further from the measured shapes than $C(W) = 1$ (`docs/FIRST_FORBIDDEN.md`).
    pub use_woods_saxon_fallback: bool,
}

impl PhysicsConfig {
    /// Fast analytical preset with finite nuclear size, Rose screening, Sirlin radiative, and recoil.
    pub const fn analytical() -> Self {
        Self {
            lepton_solver: LeptonSolverKind::Analytical,
            finite_nuclear_size: true,
            atomic_screening: true,
            atomic_exchange: ExchangeKind::None,
            atomic_overlap: true,
            radiative: RadiativeKind::Sirlin,
            nuclear_recoil: true,
            weak_magnetism: true,
            use_experimental_shapes: true,
            use_woods_saxon_fallback: false,
        }
    }

    /// Standard numerical Dirac preset: uniform-sphere + Molière screening, Mougeot atomic exchange,
    /// higher-order radiative corrections, experimental non-unique shape factors, and nuclear recoil.
    pub const fn standard_dirac() -> Self {
        Self {
            lepton_solver: LeptonSolverKind::DiracMoliere,
            finite_nuclear_size: true,
            atomic_screening: true,
            atomic_exchange: ExchangeKind::Mougeot,
            atomic_overlap: true,
            radiative: RadiativeKind::SirlinHigherOrder,
            nuclear_recoil: true,
            weak_magnetism: true,
            use_experimental_shapes: true,
            use_woods_saxon_fallback: false,
        }
    }

    /// High-precision numerical Dirac preset: 2-parameter Fermi nucleus + Molière screening,
    /// Löwdin non-orthogonal atomic exchange, higher-order radiative corrections, and nuclear recoil.
    pub const fn high_precision() -> Self {
        Self {
            lepton_solver: LeptonSolverKind::DiracFermi2p,
            finite_nuclear_size: true,
            atomic_screening: true,
            atomic_exchange: ExchangeKind::Lowdin,
            atomic_overlap: true,
            radiative: RadiativeKind::SirlinHigherOrder,
            nuclear_recoil: true,
            weak_magnetism: true,
            use_experimental_shapes: true,
            use_woods_saxon_fallback: false,
        }
    }

    /// Self-consistent relativistic DHFS preset: DHFS atomic potential, Löwdin non-orthogonal
    /// atomic exchange, higher-order radiative corrections, and nuclear recoil.
    pub const fn dhfs() -> Self {
        Self {
            lepton_solver: LeptonSolverKind::DiracDhfs,
            finite_nuclear_size: true,
            atomic_screening: true,
            atomic_exchange: ExchangeKind::Lowdin,
            atomic_overlap: true,
            radiative: RadiativeKind::SirlinHigherOrder,
            nuclear_recoil: true,
            weak_magnetism: true,
            use_experimental_shapes: true,
            use_woods_saxon_fallback: false,
        }
    }

    /// Bare point-nucleus Fermi preset (no finite size, screening, exchange, overlap, radiative, or recoil).
    pub const fn bare_fermi() -> Self {
        Self {
            lepton_solver: LeptonSolverKind::Analytical,
            finite_nuclear_size: false,
            atomic_screening: false,
            atomic_exchange: ExchangeKind::None,
            atomic_overlap: false,
            radiative: RadiativeKind::None,
            nuclear_recoil: false,
            weak_magnetism: false,
            use_experimental_shapes: false,
            use_woods_saxon_fallback: false,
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
        assert_eq!(an.lepton_solver, LeptonSolverKind::Analytical);
        assert!(an.finite_nuclear_size);
        assert!(an.atomic_screening);
        assert_eq!(an.atomic_exchange, ExchangeKind::None);
        assert_eq!(an.radiative, RadiativeKind::Sirlin);
        assert!(an.nuclear_recoil);

        let dirac = PhysicsConfig::standard_dirac();
        assert_eq!(dirac.lepton_solver, LeptonSolverKind::DiracMoliere);
        assert_eq!(dirac.atomic_exchange, ExchangeKind::Mougeot);
        assert_eq!(dirac.radiative, RadiativeKind::SirlinHigherOrder);

        let hp = PhysicsConfig::high_precision();
        assert_eq!(hp.lepton_solver, LeptonSolverKind::DiracFermi2p);
        assert_eq!(hp.atomic_exchange, ExchangeKind::Lowdin);

        let dhfs = PhysicsConfig::dhfs();
        assert_eq!(dhfs.lepton_solver, LeptonSolverKind::DiracDhfs);
        assert_eq!(dhfs.atomic_exchange, ExchangeKind::Lowdin);

        let bare = PhysicsConfig::bare_fermi();
        assert!(!bare.finite_nuclear_size);
        assert!(!bare.atomic_screening);
        assert_eq!(bare.radiative, RadiativeKind::None);
        assert!(!bare.nuclear_recoil);
        assert!(!bare.weak_magnetism);
    }
}
