//! Atomic potentials that a [`PhysicsConfig`] selects, with a shared cache of DHFS solutions.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use bspc_atomic::{
    BareNuclearPotential, DhfsPotential, FERMI_DIFFUSENESS_FM, Fermi2pNucleus,
    MoliereScreenedPotential, NuclearChargeModel, PointCoulombNucleus, RadialPotential,
    UniformSphereNucleus,
};
use bspc_physics::PhysicsError;
use bspc_types::AtomicNumber;

use crate::config::{LeptonSolverKind, PhysicsConfig};
use crate::error::EngineError;

/// Nuclear charge radius and the reference that it comes from.
#[derive(Debug, Clone, PartialEq)]
pub struct NuclearRadius {
    /// Root-mean-square charge radius in fm.
    pub rms_fm: f64,
    /// Human-readable source for provenance.
    pub source: &'static str,
}

impl NuclearRadius {
    /// Radius of the uniform sphere with the same root-mean-square radius, in fm.
    pub fn uniform_fm(&self) -> f64 {
        (5.0_f64 / 3.0).sqrt() * self.rms_fm
    }
}

/// Atomic potentials of the parent and daughter atoms in one decay dataset.
#[derive(Clone)]
pub struct PotentialPair {
    pub parent: Arc<dyn RadialPotential>,
    pub daughter: Arc<dyn RadialPotential>,
}

/// Finite-nucleus DHFS solutions, keyed by $Z$ and the bits of the nuclear radius.
type DhfsCache = RwLock<HashMap<(u8, u64), Arc<DhfsPotential<UniformSphereNucleus>>>>;

/// Maximum DHFS self-consistent-field iterations used by the engine.
const DHFS_MAX_ITER: usize = 60;

/// DHFS self-consistent-field convergence tolerance on $\max_i |r_i \Delta V_i|$.
const DHFS_TOL: f64 = 1.0e-4;

/// Wrap `nucleus` in the Molière screened potential, or leave it bare without `screening`.
fn bare_or_moliere<N: NuclearChargeModel + 'static>(
    nucleus: N,
    screening: bool,
) -> Arc<dyn RadialPotential> {
    if screening {
        Arc::new(MoliereScreenedPotential::new(nucleus))
    } else {
        Arc::new(BareNuclearPotential::new(nucleus))
    }
}

/// Builds atomic potentials. Clones share one DHFS cache.
#[derive(Debug, Clone)]
pub struct PotentialFactory {
    dhfs_cache: Arc<DhfsCache>,
    dhfs_max_iter: usize,
}

impl PotentialFactory {
    pub fn new() -> Self {
        Self::with_max_iter(DHFS_MAX_ITER)
    }

    /// Factory with a limit on the DHFS self-consistent-field iterations.
    pub fn with_max_iter(dhfs_max_iter: usize) -> Self {
        Self {
            dhfs_cache: Arc::default(),
            dhfs_max_iter,
        }
    }

    /// Build the potentials of the `parent` and `daughter` atoms.
    pub fn build_pair(
        &self,
        config: &PhysicsConfig,
        parent: AtomicNumber,
        daughter: AtomicNumber,
        radius: &NuclearRadius,
    ) -> Result<PotentialPair, EngineError> {
        Ok(PotentialPair {
            parent: self.build(config, parent, radius)?,
            daughter: self.build(config, daughter, radius)?,
        })
    }

    /// Build the atomic potential that `config` selects.
    ///
    /// `finite_nuclear_size = false` selects a point-Coulomb nucleus, and `atomic_screening = false`
    /// selects the bare (unscreened) nucleus, for every lepton solver. With screening, the
    /// `DiracDhfs` solver uses the self-consistent DHFS potential, the others the Molière potential.
    fn build(
        &self,
        config: &PhysicsConfig,
        z: AtomicNumber,
        radius: &NuclearRadius,
    ) -> Result<Arc<dyn RadialPotential>, EngineError> {
        let screening = config.atomic_screening;
        let dhfs = config.lepton_solver == LeptonSolverKind::DiracDhfs && screening;
        if !config.finite_nuclear_size {
            let nucleus = PointCoulombNucleus::new(z, radius.uniform_fm()).expect("radius > 0");
            return if dhfs {
                Ok(Arc::new(self.solve_dhfs(nucleus)?))
            } else {
                Ok(bare_or_moliere(nucleus, screening))
            };
        }
        if config.lepton_solver == LeptonSolverKind::DiracFermi2p {
            let nucleus =
                Fermi2pNucleus::new(z, radius.rms_fm, FERMI_DIFFUSENESS_FM).expect("radius > 0");
            return Ok(bare_or_moliere(nucleus, screening));
        }
        let nucleus = UniformSphereNucleus::new(z, radius.uniform_fm()).expect("radius > 0");
        if dhfs {
            Ok(self.cached_dhfs(z, nucleus)?)
        } else {
            Ok(bare_or_moliere(nucleus, screening))
        }
    }

    fn solve_dhfs<N: NuclearChargeModel + Clone>(
        &self,
        nucleus: N,
    ) -> Result<DhfsPotential<N>, PhysicsError> {
        Ok(DhfsPotential::solve_scf(
            nucleus,
            self.dhfs_max_iter,
            DHFS_TOL,
        )?)
    }

    /// Finite-nucleus DHFS potential, solved once per $(Z, R)$ because it is costly.
    fn cached_dhfs(
        &self,
        z: AtomicNumber,
        nucleus: UniformSphereNucleus,
    ) -> Result<Arc<DhfsPotential<UniformSphereNucleus>>, PhysicsError> {
        let key = (z.value(), nucleus.nuclear_radius_nat().to_bits());
        if let Some(cached) = self.dhfs_cache.read().expect("dhfs cache").get(&key) {
            return Ok(Arc::clone(cached));
        }
        let solved = Arc::new(self.solve_dhfs(nucleus)?);
        self.dhfs_cache
            .write()
            .expect("dhfs cache")
            .insert(key, Arc::clone(&solved));
        Ok(solved)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RADIUS: NuclearRadius = NuclearRadius {
        rms_fm: 1.7,
        source: "test",
    };

    fn helium() -> AtomicNumber {
        AtomicNumber::new(2).expect("He")
    }

    #[test]
    fn factory_covers_every_option_and_caches_finite_dhfs() {
        let factory = PotentialFactory::new();
        let v_at = |config: &PhysicsConfig| {
            factory
                .build(config, helium(), &RADIUS)
                .expect("potential")
                .potential_electron(1.0)
        };
        let cached = || factory.dhfs_cache.read().expect("cache").len();
        let mut dhfs = PhysicsConfig::dhfs();
        let screened = v_at(&dhfs);
        assert_eq!(cached(), 1);
        assert_eq!(v_at(&dhfs), screened);
        dhfs.atomic_screening = false;
        assert!(v_at(&dhfs) < screened);
        dhfs.atomic_screening = true;
        dhfs.finite_nuclear_size = false;
        assert!(v_at(&dhfs).is_finite());
        let mut point_bare = PhysicsConfig::standard_dirac();
        point_bare.finite_nuclear_size = false;
        point_bare.atomic_screening = false;
        assert!(v_at(&point_bare) < v_at(&PhysicsConfig::standard_dirac()));
        let mut fermi2p_bare = PhysicsConfig::high_precision();
        fermi2p_bare.atomic_screening = false;
        assert!(v_at(&fermi2p_bare).is_finite());
        assert_eq!(cached(), 1);
    }

    #[test]
    fn scf_failure_is_an_error_for_both_nucleus_models_and_both_atoms() {
        let failing = PotentialFactory::with_max_iter(1);
        let finite = PhysicsConfig::dhfs();
        let mut point = finite;
        point.finite_nuclear_size = false;
        for config in [&finite, &point] {
            let result = failing.build(config, helium(), &RADIUS);
            assert!(matches!(result, Err(EngineError::Physics(_))));
        }
        assert!(failing.dhfs_cache.read().expect("cache").is_empty());

        // The parent potential is in the shared cache, and the daughter solution fails
        let lithium = AtomicNumber::new(3).expect("Li");
        let good = PotentialFactory::new();
        good.build(&finite, lithium, &RADIUS).expect("Li potential");
        let shared = PotentialFactory {
            dhfs_max_iter: 1,
            ..good
        };
        let pair = shared.build_pair(&finite, lithium, helium(), &RADIUS);
        assert!(matches!(pair, Err(EngineError::Physics(_))));
        let pair = shared.build_pair(&finite, helium(), lithium, &RADIUS);
        assert!(matches!(pair, Err(EngineError::Physics(_))));
    }
}
