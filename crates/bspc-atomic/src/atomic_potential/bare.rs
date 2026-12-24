//! Bare nucleus without atomic electrons ($Z_\infty = Z$).

use crate::dirac::RadialPotential;
use crate::nuclear_potential::NuclearChargeModel;

/// Unscreened bare nuclear potential wrapper implementing `RadialPotential`.
#[derive(Debug, Clone)]
pub struct BareNuclearPotential<N: NuclearChargeModel> {
    nucleus: N,
}

impl<N: NuclearChargeModel> BareNuclearPotential<N> {
    /// Wrap a `NuclearChargeModel` as an unscreened `RadialPotential`.
    pub const fn new(nucleus: N) -> Self {
        Self { nucleus }
    }
}

impl<N: NuclearChargeModel> RadialPotential for BareNuclearPotential<N> {
    #[inline]
    fn potential_electron(&self, r: f64) -> f64 {
        self.nucleus.potential_electron(r)
    }

    #[inline]
    fn z_origin(&self) -> f64 {
        self.nucleus.z().as_f64()
    }

    #[inline]
    fn z_asymptotic(&self) -> f64 {
        self.nucleus.z().as_f64()
    }

    #[inline]
    fn nuclear_radius_nat(&self) -> f64 {
        self.nucleus.nuclear_radius_nat()
    }

    #[inline]
    fn is_point_nucleus(&self) -> bool {
        self.nucleus.is_point_nucleus()
    }
}
