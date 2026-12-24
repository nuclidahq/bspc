//! Naive spherical shell model of the nucleus.

/// Which kind of nucleon fills the orbitals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Nucleon {
    Proton,
    Neutron,
}

/// Spherical orbital $n_r \ell_j$ of a nucleon.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NucleonOrbital {
    /// Radial node count $n_r$.
    pub n_radial: u8,
    /// Orbital angular momentum $\ell$.
    pub l: u8,
    /// Doubled total angular momentum $2j$.
    pub two_j: u8,
}

impl NucleonOrbital {
    const fn capacity(self) -> u32 {
        self.two_j as u32 + 1
    }

    pub const fn has_same_parity(self, other: Self) -> bool {
        (self.l + other.l) % 2 == 0
    }
}

impl std::fmt::Display for NucleonOrbital {
    /// Spectroscopic notation, for example `1f7/2`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let letter = ['s', 'p', 'd', 'f', 'g', 'h', 'i', 'j'][usize::from(self.l)];
        write!(f, "{}{letter}{}/2", self.n_radial, self.two_j)
    }
}

const fn orbital(n_radial: u8, l: u8, two_j: u8) -> NucleonOrbital {
    NucleonOrbital { n_radial, l, two_j }
}

/// Spherical shell-model orbitals $(n_r, \ell, 2j)$ in filling order up to $N, Z = 82$
/// (Mayer & Jensen), each holding $2j + 1$ nucleons.
const SHELL_ORDER_TO_82: [NucleonOrbital; 16] = [
    orbital(0, 0, 1),
    orbital(0, 1, 3),
    orbital(0, 1, 1),
    orbital(0, 2, 5),
    orbital(1, 0, 1),
    orbital(0, 2, 3),
    orbital(0, 3, 7),
    orbital(1, 1, 3),
    orbital(0, 3, 5),
    orbital(1, 1, 1),
    orbital(0, 4, 9),
    orbital(0, 4, 7),
    orbital(1, 2, 5),
    orbital(1, 2, 3),
    orbital(2, 0, 1),
    orbital(0, 5, 11),
];

/// Proton orbitals above $Z = 82$.
const PROTON_ORDER_ABOVE_82: [NucleonOrbital; 6] = [
    orbital(0, 5, 9),
    orbital(1, 3, 7),
    orbital(0, 6, 13),
    orbital(1, 3, 5),
    orbital(2, 1, 3),
    orbital(2, 1, 1),
];

/// Neutron orbitals above $N = 82$ (through and beyond $N = 126$).
const NEUTRON_ORDER_ABOVE_82: [NucleonOrbital; 13] = [
    orbital(1, 3, 7),
    orbital(0, 5, 9),
    orbital(1, 3, 5),
    orbital(2, 1, 3),
    orbital(2, 1, 1),
    orbital(0, 6, 13),
    orbital(1, 4, 9),
    orbital(0, 6, 11),
    orbital(0, 7, 15),
    orbital(2, 2, 5),
    orbital(3, 0, 1),
    orbital(1, 4, 7),
    orbital(2, 2, 3),
];

/// Orbital of the last nucleon when `count` protons or neutrons fill the orbitals in order.
pub fn valence_orbital(count: u32, nucleon: Nucleon) -> Option<NucleonOrbital> {
    let above_82: &[NucleonOrbital] = match nucleon {
        Nucleon::Proton => &PROTON_ORDER_ABOVE_82,
        Nucleon::Neutron => &NEUTRON_ORDER_ABOVE_82,
    };
    let mut filled = 0;
    SHELL_ORDER_TO_82
        .iter()
        .chain(above_82)
        .copied()
        .find(|orbital| {
            filled += orbital.capacity();
            count <= filled
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protons_and_neutrons_fill_different_orbitals_above_82() {
        assert!(valence_orbital(10_000, Nucleon::Neutron).is_none());
        let proton = valence_orbital(83, Nucleon::Proton).expect("83rd proton");
        let neutron = valence_orbital(83, Nucleon::Neutron).expect("83rd neutron");
        assert_eq!(proton, orbital(0, 5, 9));
        assert_eq!(neutron, orbital(1, 3, 7));
        assert_eq!(proton.to_string(), "0h9/2");
        assert_eq!(neutron.to_string(), "1f7/2");
        assert!(proton.has_same_parity(neutron));
    }
}
