//! Shape factor of a first-forbidden decay from nuclear matrix elements that another program, for
//! example a shell-model code, has calculated.

use bspc_types::constants::FINE_STRUCTURE_ALPHA;
use serde::{Deserialize, Serialize};

/// Nuclear matrix elements of a first-forbidden decay in natural units.
///
/// The definitions, signs and symbols are those of Zhi et al., Phys. Rev. C 87, 025803 (2013),
/// eq. (8). The axial elements contain $g_A$.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct FirstForbiddenMatrixElements {
    /// $w$: position and spin coupled to rank 0.
    pub spin_dipole_rank_0: f64,
    /// $u$: position and spin coupled to rank 1.
    pub spin_dipole_rank_1: f64,
    /// $z$: position and spin coupled to rank 2.
    pub spin_dipole_rank_2: f64,
    /// $x$: position.
    pub dipole: f64,
    /// $w'$: as $w$, weighted with the Coulomb field of the nucleus.
    pub coulomb_spin_dipole_rank_0: f64,
    /// $u'$: as $u$, weighted with the Coulomb field of the nucleus.
    pub coulomb_spin_dipole_rank_1: f64,
    /// $x'$: as $x$, weighted with the Coulomb field of the nucleus.
    pub coulomb_dipole: f64,
    /// $\xi' v$: axial charge, from the velocity of the nucleons along their spin.
    pub axial_charge: f64,
    /// $\xi' y$: vector current, from the velocity of the nucleons.
    pub vector_current: f64,
}

impl FirstForbiddenMatrixElements {
    /// Shape factor $C(W)$ to leading order in the size of the nucleus (Behrens & Bühring 1982).
    ///
    /// `z_signed` is $Z$ of the daughter, negative for $\beta^+$, and `lambda_2` is the Coulomb ratio
    /// $\lambda_2(W)$. The neglected orders change the slope by several percent at high $Z$, and more
    /// when the matrix elements cancel each other.
    pub fn shape_factor(
        &self,
        z_signed: f64,
        nuclear_radius: f64,
        w: f64,
        w0: f64,
        lambda_2: f64,
    ) -> f64 {
        let alpha_z = FINE_STRUCTURE_ALPHA * z_signed;
        let kinematics = Kinematics {
            w,
            w0,
            coulomb_energy: alpha_z / (2.0 * nuclear_radius),
            gamma_1: (1.0 - alpha_z * alpha_z).sqrt(),
            lambda_2,
        };
        self.rank_0(&kinematics) + self.rank_1(&kinematics) + self.rank_2(&kinematics)
    }

    fn rank_0(&self, k: &Kinematics) -> f64 {
        let spin_dipole = self.spin_dipole_rank_0;
        let leading = self.axial_charge
            + k.coulomb_energy * self.coulomb_spin_dipole_rank_0
            + spin_dipole * k.w0 / 3.0;
        leading * leading + spin_dipole * spin_dipole / 9.0
            - 2.0 / 3.0 * k.gamma_1 * leading * spin_dipole / k.w
    }

    fn rank_1(&self, k: &Kinematics) -> f64 {
        let (x, u) = (self.dipole, self.spin_dipole_rank_1);
        let velocity = self.vector_current
            - k.coulomb_energy * (self.coulomb_spin_dipole_rank_1 + self.coulomb_dipole);
        let leading = velocity + (u - x) * k.w0 / 3.0;
        let (sum, difference) = ((2.0 * x + u).powi(2), (2.0 * x - u).powi(2));

        let constant = leading * leading + (x + u).powi(2) / 9.0
            - 4.0 / 9.0 * k.gamma_1 * u * (x + u)
            + (k.w0 * k.w0 * sum - k.lambda_2 * difference) / 18.0;
        let linear = -4.0 / 3.0 * u * velocity - k.w0 * (4.0 * x * x + 5.0 * u * u) / 9.0;
        let inverse = 2.0 / 3.0 * k.gamma_1 * leading * (x + u);
        let quadratic = (8.0 * u * u + sum + k.lambda_2 * difference) / 18.0;
        constant + linear * k.w + inverse / k.w + quadratic * k.w * k.w
    }

    /// The only part of a unique decay.
    fn rank_2(&self, k: &Kinematics) -> f64 {
        let neutrino_energy = k.w0 - k.w;
        let momenta_squared = neutrino_energy * neutrino_energy + k.lambda_2 * (k.w * k.w - 1.0);
        self.spin_dipole_rank_2.powi(2) / 12.0 * momenta_squared
    }
}

struct Kinematics {
    w: f64,
    w0: f64,
    /// $\xi = \alpha Z / 2R$.
    coulomb_energy: f64,
    gamma_1: f64,
    lambda_2: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHARGE: f64 = 10.0;
    const RADIUS: f64 = 0.008_804_657;
    const W0: f64 = 6.0;

    /// Largest relative difference from reference values at three energies.
    fn largest_error(elements: &FirstForbiddenMatrixElements, reference: [f64; 3]) -> f64 {
        [(1.3, 0.9967), (3.5, 0.9939), (5.7, 0.9958)]
            .into_iter()
            .zip(reference)
            .map(|((w, lambda_2), expected)| {
                let c = elements.shape_factor(CHARGE, RADIUS, w, W0, lambda_2);
                (c / expected - 1.0).abs()
            })
            .fold(0.0, f64::max)
    }

    /// Reference: sum of the V-A Hamiltonian over all Dirac spinors on a grid (SciPy), for a neutron
    /// p3/2 that becomes a proton d3/2 with oscillator wave functions.
    #[test]
    fn each_rank_matches_the_weak_hamiltonian_for_a_light_nucleus() {
        let none = FirstForbiddenMatrixElements::default();
        let rank_0 = FirstForbiddenMatrixElements {
            spin_dipole_rank_0: 0.008_070_607,
            coulomb_spin_dipole_rank_0: 0.006_913_414,
            axial_charge: 0.274_421_7,
            ..none
        };
        let rank_1 = FirstForbiddenMatrixElements {
            dipole: 0.001_633_857,
            spin_dipole_rank_1: 0.008_335_287,
            coulomb_dipole: 0.001_399_589,
            coulomb_spin_dipole_rank_1: 0.007_140_144,
            vector_current: -0.055_555_42,
            ..none
        };
        let rank_2 = FirstForbiddenMatrixElements {
            spin_dipole_rank_2: -0.005_893_938,
            ..none
        };
        assert!(largest_error(&rank_0, [1.001_04e-1, 1.008_82e-1, 1.010_12e-1]) < 0.01);
        assert!(largest_error(&rank_1, [6.939_32e-3, 9.324_95e-3, 1.190_71e-2]) < 0.01);
        assert!(largest_error(&rank_2, [6.398_26e-5, 4.904_72e-5, 8.869_96e-5]) < 0.04);
    }
}
