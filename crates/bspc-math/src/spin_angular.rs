//! Reduced matrix elements between spin-angular functions $\Omega_{\kappa m}$ (a spherical harmonic
//! coupled to spin 1/2). Dirac waves and nucleon orbitals both have this angular part.

use crate::wigner::{phase, wigner_3j, wigner_9j};

/// Tensor operator $[C_L \times s_S]^K$: a normalized spherical harmonic $C_L$ coupled to the unit
/// operator ($S = 0$) or to the Pauli spin ($S = 1$).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpinAngularOperator {
    /// Rank $L$ of the spherical harmonic.
    pub orbital_rank: i32,
    /// Rank $S$ of the spin operator, 0 or 1.
    pub spin_rank: i32,
    /// Rank $K$ of the coupled operator.
    pub total_rank: i32,
}

impl SpinAngularOperator {
    /// Reduced element $\langle \kappa_f \| [C_L \times s_S]^K \| \kappa_i \rangle$ in the convention
    /// of Edmonds. It is zero when parity or angular momentum forbids it.
    pub fn reduced_element(self, kappa_final: i32, kappa_initial: i32) -> f64 {
        let (l_f, two_j_f) = (orbital_momentum(kappa_final), doubled_spin(kappa_final));
        let (l_i, two_j_i) = (orbital_momentum(kappa_initial), doubled_spin(kappa_initial));
        let (l, s, k) = (self.orbital_rank, self.spin_rank, self.total_rank);
        let multiplicities = [two_j_f, two_j_i, 2 * l_f, 2 * l_i, 2 * k, 2 * s]
            .iter()
            .map(|&doubled| f64::from(doubled + 1))
            .product::<f64>();
        phase(l_f)
            * (2.0 * multiplicities).sqrt()
            * wigner_3j(2 * l_f, 2 * l, 2 * l_i, 0, 0, 0)
            * wigner_9j(
                2 * l_f,
                1,
                two_j_f,
                2 * l_i,
                1,
                two_j_i,
                2 * l,
                2 * s,
                2 * k,
            )
    }
}

/// Orbital angular momentum $\ell$ of the state $\kappa$.
const fn orbital_momentum(kappa: i32) -> i32 {
    if kappa > 0 { kappa } else { -kappa - 1 }
}

/// Doubled total angular momentum $2j$ of the state $\kappa$.
const fn doubled_spin(kappa: i32) -> i32 {
    2 * kappa.abs() - 1
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn operator(orbital: i32, spin: i32, total: i32) -> SpinAngularOperator {
        SpinAngularOperator {
            orbital_rank: orbital,
            spin_rank: spin,
            total_rank: total,
        }
    }

    #[test]
    fn unit_operator_and_spin_have_their_known_elements() {
        // <j||1||j> = sqrt(2j + 1), and <s1/2||sigma||s1/2> = sqrt(6)
        for kappa in [-3_i32, -1, 1, 2] {
            let expected = f64::from(2 * kappa.abs()).sqrt();
            assert!((operator(0, 0, 0).reduced_element(kappa, kappa) - expected).abs() < 1e-12);
        }
        assert!((operator(0, 1, 1).reduced_element(-1, -1) - 6.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn radial_spin_operator_exchanges_kappa_and_minus_kappa() {
        // [C_1 x sigma]^0 = -sigma_r / sqrt(3), and sigma_r changes Omega_kappa to -Omega_{-kappa}
        for kappa in [-3_i32, -1, 1, 2] {
            let expected = (f64::from(2 * kappa.abs()) / 3.0).sqrt();
            assert!((operator(1, 1, 0).reduced_element(-kappa, kappa) - expected).abs() < 1e-12);
        }
        // Parity
        assert_eq!(operator(1, 1, 0).reduced_element(-1, -1), 0.0);
    }
}
