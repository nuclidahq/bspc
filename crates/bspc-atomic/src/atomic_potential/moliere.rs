//! Analytical Thomas-Fermi-Molière screening.

use bspc_types::constants::FINE_STRUCTURE_ALPHA;

use super::{CHARGE_OUTSIDE_ATOM, with_latter_tail};
use crate::dirac::RadialPotential;
use crate::nuclear_potential::NuclearChargeModel;

/// Thomas-Fermi-Molière 3-Yukawa analytical atomic screening potential with Latter tail.
///
/// $V(r) = \min\!\bigl(V_{\text{nuc}}(r) + (Z - 1)\,\alpha\,(1 - \phi(r)) / r,\; -\alpha/r\bigr)$
/// where $\phi(r) = \sum_{i=1}^3 A_i e^{-b_i r / a_{\text{TF}}}$ with Thomas-Fermi radius
/// $a_{\text{TF}} = 0.88534\, a_0 Z^{-1/3}$.
#[derive(Debug, Clone)]
pub struct MoliereScreenedPotential<N: NuclearChargeModel> {
    nucleus: N,
    thomas_fermi_radius: f64,
}

impl<N: NuclearChargeModel> MoliereScreenedPotential<N> {
    /// Construct a Molière-screened neutral atomic potential ($Z_\infty = 1$).
    pub fn new(nucleus: N) -> Self {
        let bohr_radius = 1.0 / FINE_STRUCTURE_ALPHA;
        let thomas_fermi_radius = 0.885_34 * bohr_radius / nucleus.z().as_f64().cbrt();
        Self {
            nucleus,
            thomas_fermi_radius,
        }
    }

    /// Evaluate the Molière 3-Yukawa screening function $\phi(r) \in (0, 1]$.
    #[inline]
    pub fn screening_function(&self, r: f64) -> f64 {
        let x = r / self.thomas_fermi_radius;
        0.35 * (-0.3 * x).exp() + 0.55 * (-1.2 * x).exp() + 0.10 * (-6.0 * x).exp()
    }

    /// Repulsion by the $Z - 1$ other electrons, $(Z - 1)\,\alpha\,(1 - \phi(r)) / r$.
    #[inline]
    pub(super) fn electron_cloud_potential(&self, r: f64) -> f64 {
        let other_electrons = self.nucleus.z().as_f64() - CHARGE_OUTSIDE_ATOM;
        (other_electrons * FINE_STRUCTURE_ALPHA / r) * (1.0 - self.screening_function(r))
    }
}

impl<N: NuclearChargeModel> RadialPotential for MoliereScreenedPotential<N> {
    #[inline]
    fn potential_electron(&self, r: f64) -> f64 {
        let potential = self.nucleus.potential_electron(r) + self.electron_cloud_potential(r);
        with_latter_tail(potential, r)
    }

    #[inline]
    fn z_origin(&self) -> f64 {
        self.nucleus.z().as_f64()
    }

    #[inline]
    fn z_asymptotic(&self) -> f64 {
        CHARGE_OUTSIDE_ATOM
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

#[cfg(test)]
mod tests {
    use bspc_types::AtomicNumber;

    use super::*;
    use crate::atomic_potential::BareNuclearPotential;
    use crate::nuclear_potential::UniformSphereNucleus;

    #[test]
    fn bare_and_moliere_potentials_have_correct_asymptotics() {
        let z = AtomicNumber::new(26).expect("Fe");
        let nuc = UniformSphereNucleus::new(z, 4.7).expect("ok");
        let bare = BareNuclearPotential::new(nuc);
        let mol = MoliereScreenedPotential::new(nuc);

        assert_eq!(bare.z_origin(), 26.0);
        assert_eq!(bare.z_asymptotic(), 26.0);
        assert!(!bare.is_point_nucleus());
        assert!((bare.nuclear_radius_nat() - nuc.nuclear_radius_nat()).abs() < 1e-15);

        assert_eq!(mol.z_origin(), 26.0);
        assert_eq!(mol.z_asymptotic(), 1.0);
        assert!(!mol.is_point_nucleus());
        assert!((mol.nuclear_radius_nat() - nuc.nuclear_radius_nat()).abs() < 1e-15);

        // Near nucleus: Molière potential is close to bare nuclear potential
        let r_near = nuc.nuclear_radius_nat();
        assert!(
            (mol.potential_electron(r_near) / bare.potential_electron(r_near) - 1.0).abs() < 0.05
        );

        // Far from atom: Latter tail enforces -1*alpha/r
        let r_far = 50.0 / FINE_STRUCTURE_ALPHA;
        let expected_far = -FINE_STRUCTURE_ALPHA / r_far;
        assert!((mol.potential_electron(r_far) - expected_far).abs() / expected_far.abs() < 1e-12);
    }
}
