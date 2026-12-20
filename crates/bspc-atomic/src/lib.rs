//! Nuclear charge distributions, self-consistent relativistic DHFS atomic potentials,
//! and numerical radial Dirac solvers (continuum & bound states).

pub mod atomic_potential;
pub mod dirac;
pub mod error;
pub mod nuclear_potential;

pub use atomic_potential::{
    BareNuclearPotential, DhfsPotential, MoliereScreenedPotential, SubshellOccupation,
    electronic_configuration,
};
pub use dirac::{
    BoundWavefunction, ContinuumWavefunction, RadialPotential, orbital_l_from_kappa,
    solve_bound_dirac, solve_continuum_dirac, solve_continuum_dirac_to_radius,
    sommerfeld_dirac_energy,
};
pub use error::AtomicError;
pub use nuclear_potential::{
    FERMI_DIFFUSENESS_FM, Fermi2pNucleus, NuclearChargeModel, PointCoulombNucleus,
    UniformSphereNucleus,
};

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
