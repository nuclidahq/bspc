//! Naive spherical shell model of the nucleus.

use bspc_types::{Parity, SpinParity};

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
    /// Number of nucleons that fill the orbital.
    pub const fn capacity(self) -> u32 {
        self.two_j as u32 + 1
    }

    /// Parity $(-1)^\ell$ of the orbital.
    pub const fn parity(self) -> Parity {
        if self.l % 2 == 0 {
            Parity::Positive
        } else {
            Parity::Negative
        }
    }

    /// Relativistic angular quantum number $\kappa = \mp(j + 1/2)$ for $j = \ell \pm 1/2$.
    pub const fn kappa(self) -> i32 {
        let magnitude = (self.two_j as i32 + 1) / 2;
        if self.two_j > 2 * self.l {
            -magnitude
        } else {
            magnitude
        }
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

/// Major shells up to 82 nucleons in filling order (Mayer & Jensen). No two orbitals of one shell have the same spin and parity.
const SHELLS_TO_82: [&[NucleonOrbital]; 6] = [
    &[orbital(0, 0, 1)],
    &[orbital(0, 1, 3), orbital(0, 1, 1)],
    &[orbital(0, 2, 5), orbital(1, 0, 1), orbital(0, 2, 3)],
    &[orbital(0, 3, 7)],
    &[
        orbital(1, 1, 3),
        orbital(0, 3, 5),
        orbital(1, 1, 1),
        orbital(0, 4, 9),
    ],
    &[
        orbital(0, 4, 7),
        orbital(1, 2, 5),
        orbital(1, 2, 3),
        orbital(2, 0, 1),
        orbital(0, 5, 11),
    ],
];

/// Proton shell above $Z = 82$.
const PROTON_SHELLS_ABOVE_82: [&[NucleonOrbital]; 1] = [&[
    orbital(0, 5, 9),
    orbital(1, 3, 7),
    orbital(0, 6, 13),
    orbital(1, 3, 5),
    orbital(2, 1, 3),
    orbital(2, 1, 1),
]];

/// Neutron shells above $N = 82$ and above $N = 126$.
const NEUTRON_SHELLS_ABOVE_82: [&[NucleonOrbital]; 2] = [
    &[
        orbital(1, 3, 7),
        orbital(0, 5, 9),
        orbital(1, 3, 5),
        orbital(2, 1, 3),
        orbital(2, 1, 1),
        orbital(0, 6, 13),
    ],
    &[
        orbital(1, 4, 9),
        orbital(0, 6, 11),
        orbital(0, 7, 15),
        orbital(2, 2, 5),
        orbital(3, 0, 1),
        orbital(1, 4, 7),
        orbital(2, 2, 3),
    ],
];

/// The major shell of the last nucleon of one kind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValenceShell {
    /// Orbitals of the shell.
    pub orbitals: &'static [NucleonOrbital],
    /// Number of nucleons in the shell, at least 1.
    pub nucleons: u32,
    /// Orbitals of the full shells below this one.
    pub closed_orbitals: Vec<NucleonOrbital>,
}

impl ValenceShell {
    /// Fill the shells in order with `count` protons or neutrons. `None` when there are no
    /// nucleons, or more than the known shells hold.
    pub fn of(count: u32, nucleon: Nucleon) -> Option<Self> {
        let above_82: &[&'static [NucleonOrbital]] = match nucleon {
            Nucleon::Proton => &PROTON_SHELLS_ABOVE_82,
            Nucleon::Neutron => &NEUTRON_SHELLS_ABOVE_82,
        };
        let mut nucleons = count;
        let mut closed_orbitals = Vec::new();
        for &orbitals in SHELLS_TO_82.iter().chain(above_82) {
            let capacity = orbitals.iter().map(|orbital| orbital.capacity()).sum();
            if (1..=capacity).contains(&nucleons) {
                return Some(Self {
                    orbitals,
                    nucleons,
                    closed_orbitals,
                });
            }
            nucleons = nucleons.checked_sub(capacity)?;
            closed_orbitals.extend_from_slice(orbitals);
        }
        None
    }

    /// Orbital of this shell with the given spin and parity.
    pub fn orbital_with(&self, spin_parity: SpinParity) -> Option<NucleonOrbital> {
        self.orbitals.iter().copied().find(|orbital| {
            u16::from(orbital.two_j) == spin_parity.two_j && orbital.parity() == spin_parity.parity
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protons_and_neutrons_fill_different_orbitals_above_82() {
        assert!(ValenceShell::of(0, Nucleon::Proton).is_none());
        assert!(ValenceShell::of(10_000, Nucleon::Neutron).is_none());
        let shell = |count, nucleon| {
            let shell = ValenceShell::of(count, nucleon).expect("known shell");
            (shell.nucleons, shell.orbitals[0].to_string())
        };
        assert_eq!(shell(82, Nucleon::Proton), (32, "0g7/2".to_string()));
        assert_eq!(shell(83, Nucleon::Proton), (1, "0h9/2".to_string()));
        assert_eq!(shell(83, Nucleon::Neutron), (1, "1f7/2".to_string()));
        assert_eq!(shell(127, Nucleon::Neutron), (1, "1g9/2".to_string()));
    }

    #[test]
    fn spin_and_parity_select_the_orbital() {
        // 141Pr: 5/2+ ground state and 7/2+ first excited state
        let shell = ValenceShell::of(59, Nucleon::Proton).expect("shell");
        let orbital = |two_j, parity| shell.orbital_with(SpinParity::new(two_j, parity));
        let name = |two_j| orbital(two_j, Parity::Positive).map(|o| o.to_string());
        assert_eq!(name(5).as_deref(), Some("1d5/2"));
        assert_eq!(name(7).as_deref(), Some("0g7/2"));
        assert!(orbital(5, Parity::Negative).is_none());
    }

    #[test]
    fn kappa_distinguishes_the_two_spin_directions() {
        assert_eq!(orbital(1, 1, 1).kappa(), 1);
        assert_eq!(orbital(1, 1, 3).kappa(), -2);
    }
}
