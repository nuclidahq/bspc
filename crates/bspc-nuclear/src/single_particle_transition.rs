//! First-forbidden decay of one nucleon in the spherical shell model.
//!
//! The measured spins and parities of the two nuclear levels select the orbitals. No beta spectrum
//! and no half-life is used.

use bspc_types::constants::{ELECTRON_MASS_MEV, NEUTRON_MASS_KEV, PROTON_MASS_KEV};
use bspc_types::{DecayMode, Nuclide, SpinParity};

use crate::shell_model::{Nucleon, NucleonOrbital, ValenceShell};
use crate::woods_saxon::{NucleonWavefunction, WoodsSaxonParams, solve_nucleon_state};

/// Highest rank of a first-forbidden operator.
const MAX_RANK: u16 = 2;

/// A nuclear level that takes part in a beta decay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NuclearLevel {
    /// Nucleus.
    pub nuclide: Nuclide,
    /// Measured spin and parity of the level.
    pub spin_parity: SpinParity,
}

/// A nucleon that changes its orbital and its charge in a first-forbidden decay.
#[derive(Debug, Clone, PartialEq)]
pub struct SingleParticleTransition {
    /// $\beta^-$ or $\beta^+$ decay.
    pub mode: DecayMode,
    /// Wave function of the decaying nucleon.
    pub initial: NucleonWavefunction,
    /// Wave function of the created nucleon.
    pub final_state: NucleonWavefunction,
    /// Ranks $K$ of the operators that connect the two nuclear levels.
    pub ranks: Vec<u8>,
    /// Energy that goes into the change of the charge distribution, in $m_e c^2$: the Coulomb
    /// displacement energy less the neutron-proton mass difference.
    pub charge_exchange_energy: f64,
}

/// Neutron and proton orbital of the decaying and the created nucleon.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OrbitalPair {
    neutron: NucleonOrbital,
    proton: NucleonOrbital,
}

impl SingleParticleTransition {
    /// Transition between two levels, or `None` when one nucleon cannot describe it:
    ///
    /// - odd $A$: the orbital of the odd nucleon must have the spin and parity of the level
    /// - even $A$: one level must have spin 0, and the two odd nucleons must couple to the spin
    ///   of the other level
    pub fn between(parent: NuclearLevel, daughter: NuclearLevel) -> Option<Self> {
        if parent.spin_parity.parity == daughter.spin_parity.parity {
            return None;
        }
        let ranks = operator_ranks(parent.spin_parity.two_j, daughter.spin_parity.two_j);
        let has_odd_mass = parent.nuclide.a().value() % 2 == 1;
        let orbitals = if has_odd_mass {
            orbitals_of_odd_nucleons(parent, daughter)
        } else {
            orbitals_of_odd_pair(parent, daughter)
        }?;
        if ranks.is_empty() {
            return None;
        }

        let is_beta_minus = daughter.nuclide.z() > parent.nuclide.z();
        let (neutron_nucleus, proton_nucleus) = if is_beta_minus {
            (parent.nuclide, daughter.nuclide)
        } else {
            (daughter.nuclide, parent.nuclide)
        };
        let neutron = bound_state(neutron_nucleus, Nucleon::Neutron, orbitals.neutron)?;
        let proton = bound_state(proton_nucleus, Nucleon::Proton, orbitals.proton)?;
        let (mode, initial, final_state) = if is_beta_minus {
            (DecayMode::BetaMinus, neutron, proton)
        } else {
            (DecayMode::BetaPlus, proton, neutron)
        };
        Some(Self {
            mode,
            initial,
            final_state,
            ranks,
            charge_exchange_energy: charge_exchange_energy(parent.nuclide, daughter.nuclide),
        })
    }

    /// Difference between the nuclear energies of the two nucleon states without the Coulomb energy
    /// and the nucleon masses, for a decay with the total lepton energy `w0`.
    ///
    /// Conservation of the vector current makes the velocity of the decaying nucleon proportional
    /// to this energy and to its position.
    pub fn strong_interaction_energy(&self, w0: f64) -> f64 {
        match self.mode {
            DecayMode::BetaMinus => w0 + self.charge_exchange_energy,
            DecayMode::BetaPlus | DecayMode::ElectronCapture => w0 - self.charge_exchange_energy,
        }
    }

    /// The two orbitals, for example `1f7/2 -> 1d5/2`.
    pub fn describe_orbitals(&self) -> String {
        format!(
            "{} -> {}",
            self.initial.orbital(),
            self.final_state.orbital()
        )
    }
}

/// Ranks of the first-forbidden operators between levels with the doubled spins `a` and `b`.
fn operator_ranks(two_j_a: u16, two_j_b: u16) -> Vec<u8> {
    let lowest = two_j_a.abs_diff(two_j_b) / 2;
    let highest = u16::midpoint(two_j_a, two_j_b).min(MAX_RANK);
    (lowest..=highest).map(|rank| rank as u8).collect()
}

/// Major shell of the last neutron or proton of a nucleus.
fn valence_shell(nuclide: Nuclide, nucleon: Nucleon) -> Option<ValenceShell> {
    let protons = u32::from(nuclide.z().value());
    let count = match nucleon {
        Nucleon::Proton => protons,
        Nucleon::Neutron => u32::from(nuclide.a().value()) - protons,
    };
    ValenceShell::of(count, nucleon)
}

/// Odd mass: each level has one odd nucleon, a neutron in one level and a proton in the other.
fn orbitals_of_odd_nucleons(a: NuclearLevel, b: NuclearLevel) -> Option<OrbitalPair> {
    let has_odd_proton = |level: &NuclearLevel| level.nuclide.z().value() % 2 == 1;
    let (odd_proton, odd_neutron) = if has_odd_proton(&a) { (a, b) } else { (b, a) };
    let orbital_of = |level: NuclearLevel, nucleon| {
        valence_shell(level.nuclide, nucleon)?.orbital_with(level.spin_parity)
    };
    Some(OrbitalPair {
        proton: orbital_of(odd_proton, Nucleon::Proton)?,
        neutron: orbital_of(odd_neutron, Nucleon::Neutron)?,
    })
}

/// Even mass: the odd proton and the odd neutron of one nucleus couple to its spin, and all
/// nucleons of the other nucleus are in pairs with spin 0. Of the orbital pairs that can do this,
/// the one with the lowest excitation energy is used.
fn orbitals_of_odd_pair(a: NuclearLevel, b: NuclearLevel) -> Option<OrbitalPair> {
    let has_odd_proton = a.nuclide.z().value() % 2 == 1;
    let (odd_odd, even_even) = if has_odd_proton { (a, b) } else { (b, a) };
    if even_even.spin_parity.two_j != 0 {
        return None;
    }
    let protons = excitation_energies(odd_odd.nuclide, Nucleon::Proton)?;
    let neutrons = excitation_energies(odd_odd.nuclide, Nucleon::Neutron)?;
    let spin = odd_odd.spin_parity.two_j;
    let pairs = protons
        .iter()
        .flat_map(|proton| neutrons.iter().map(move |neutron| (proton, neutron)));
    pairs
        .filter(|((proton, _), (neutron, _))| {
            let (j_p, j_n) = (u16::from(proton.two_j), u16::from(neutron.two_j));
            let can_couple = (j_p.abs_diff(j_n)..=j_p + j_n).contains(&spin);
            can_couple && proton.parity() != neutron.parity()
        })
        .min_by(|a, b| (a.0.1 + a.1.1).total_cmp(&(b.0.1 + b.1.1)))
        .map(|(&(proton, _), &(neutron, _))| OrbitalPair { neutron, proton })
}

/// Bound orbitals of the valence shell, with the energy in MeV to move the last nucleon there.
fn excitation_energies(nuclide: Nuclide, nucleon: Nucleon) -> Option<Vec<(NucleonOrbital, f64)>> {
    let shell = valence_shell(nuclide, nucleon)?;
    let mut levels: Vec<(NucleonOrbital, f64)> = shell
        .orbitals
        .iter()
        .filter_map(|&orbital| {
            let state = bound_state(nuclide, nucleon, orbital)?;
            Some((orbital, state.energy_mev))
        })
        .collect();
    levels.sort_by(|a, b| a.1.total_cmp(&b.1));

    let mut filled = 0;
    let &(_, last_filled_energy) = levels.iter().find(|(orbital, _)| {
        filled += orbital.capacity();
        shell.nucleons <= filled
    })?;
    for (_, energy) in &mut levels {
        *energy = (*energy - last_filled_energy).abs();
    }
    Some(levels)
}

/// Nucleon state in the Woods-Saxon potential of a nucleus, or `None` when it is not bound.
fn bound_state(
    nuclide: Nuclide,
    nucleon: Nucleon,
    orbital: NucleonOrbital,
) -> Option<NucleonWavefunction> {
    let is_proton = nucleon == Nucleon::Proton;
    let potential = WoodsSaxonParams::for_nuclide(nuclide.z(), nuclide.a(), is_proton);
    solve_nucleon_state(&potential, orbital.n_radial, orbital.l, orbital.two_j).ok()
}

/// Coulomb displacement energy of analog states less the neutron-proton mass difference, in
/// $m_e c^2$ (Antony, Pape & Britz, At. Data Nucl. Data Tables 66, 1 (1997)).
fn charge_exchange_energy(parent: Nuclide, daughter: Nuclide) -> f64 {
    let mean_charge = f64::midpoint(
        f64::from(parent.z().value()),
        f64::from(daughter.z().value()),
    );
    let displacement_mev = 1.4136 * mean_charge / parent.a().as_f64().cbrt() - 0.91338;
    let mass_difference_mev = (NEUTRON_MASS_KEV - PROTON_MASS_KEV) * 1.0e-3;
    (displacement_mev - mass_difference_mev) / ELECTRON_MASS_MEV
}

#[cfg(test)]
mod tests {
    use bspc_types::{AtomicNumber, MassNumber, Parity};

    use super::*;

    fn level(z: u8, a: u16, two_j: u16, parity: Parity) -> NuclearLevel {
        let mass = MassNumber::new(a).expect("a");
        NuclearLevel {
            nuclide: Nuclide::new(AtomicNumber::new(z).expect("z"), mass).expect("nuclide"),
            spin_parity: SpinParity::new(two_j, parity),
        }
    }

    fn orbitals(parent: NuclearLevel, daughter: NuclearLevel) -> Option<(String, Vec<u8>)> {
        SingleParticleTransition::between(parent, daughter)
            .map(|t| (t.describe_orbitals(), t.ranks))
    }

    use Parity::{Negative, Positive};

    #[test]
    fn measured_spins_select_the_orbitals_of_odd_nuclei() {
        let case = |parent, daughter| orbitals(parent, daughter).expect("one-nucleon transition");
        // 141Ce to the ground state and to the first excited state of 141Pr
        let ce = level(58, 141, 7, Negative);
        let expected = |text: &str, ranks: &[u8]| (text.to_string(), ranks.to_vec());
        assert_eq!(
            case(ce, level(59, 141, 5, Positive)),
            expected("1f7/2 -> 1d5/2", &[1, 2])
        );
        assert_eq!(
            case(ce, level(59, 141, 7, Positive)),
            expected("1f7/2 -> 0g7/2", &[0, 1, 2])
        );
        // 207Tl: the odd proton is in the parent
        assert_eq!(
            case(level(81, 207, 1, Positive), level(82, 207, 1, Negative)),
            expected("2p1/2 -> 2s1/2", &[0, 1])
        );
        // Inverse decay: a proton becomes a neutron
        assert_eq!(
            case(level(59, 141, 5, Positive), ce),
            expected("1d5/2 -> 1f7/2", &[1, 2])
        );
    }

    #[test]
    fn odd_pair_couples_to_the_spin_of_the_odd_odd_nucleus() {
        let bi = orbitals(level(83, 210, 2, Negative), level(84, 210, 0, Positive));
        assert_eq!(bi, Some(("1g9/2 -> 0h9/2".to_string(), vec![1])));
        // The odd-odd nucleus can also be the daughter
        let ce = orbitals(level(58, 144, 0, Positive), level(59, 144, 0, Negative));
        assert_eq!(ce, Some(("1f7/2 -> 0g7/2".to_string(), vec![0])));
        let tl = orbitals(level(81, 206, 0, Negative), level(82, 206, 0, Positive));
        assert_eq!(tl, Some(("2p1/2 -> 2s1/2".to_string(), vec![0])));
    }

    #[test]
    fn transitions_beyond_one_nucleon_have_no_model() {
        let even = |two_j| level(82, 206, two_j, Positive);
        // Same parity
        assert!(orbitals(level(81, 206, 0, Positive), even(0)).is_none());
        // Excited state of an even-even nucleus
        assert!(orbitals(level(81, 206, 0, Negative), even(2)).is_none());
        // Spin change of 3
        assert!(orbitals(level(58, 141, 7, Negative), level(59, 141, 1, Positive)).is_none());
        // No orbital with this spin and parity
        assert!(orbitals(level(58, 141, 3, Positive), level(59, 141, 5, Negative)).is_none());
        // No pair of orbitals with this spin
        assert!(orbitals(level(81, 206, 60, Negative), even(0)).is_none());
    }

    #[test]
    fn unbound_and_unknown_orbitals_have_no_model() {
        // Neutron d5/2 of 13Be and proton d5/2 of 15F are not bound
        assert!(orbitals(level(4, 13, 5, Positive), level(5, 13, 3, Negative)).is_none());
        assert!(orbitals(level(9, 15, 5, Positive), level(8, 15, 1, Negative)).is_none());
        // The same for the odd neutron of 12Li and the odd proton of 14F
        assert!(orbitals(level(3, 12, 2, Negative), level(4, 12, 0, Positive)).is_none());
        assert!(orbitals(level(9, 14, 4, Negative), level(8, 14, 0, Positive)).is_none());
        // More than 184 neutrons
        assert!(orbitals(level(100, 287, 9, Positive), level(101, 287, 9, Negative)).is_none());
        assert!(orbitals(level(99, 286, 2, Negative), level(100, 286, 0, Positive)).is_none());
        // The proton orbital of 141Pr is known, but the shell of 141Ce has no neutron 9/2+
        assert!(orbitals(level(58, 141, 9, Positive), level(59, 141, 11, Negative)).is_none());
    }

    #[test]
    fn coulomb_energy_has_the_opposite_sign_for_positrons() {
        let (ce, pr) = (level(58, 141, 7, Negative), level(59, 141, 5, Positive));
        let electron = SingleParticleTransition::between(ce, pr).expect("electron");
        let positron = SingleParticleTransition::between(pr, ce).expect("positron");
        // 14.97 MeV displacement energy less 1.29 MeV
        let energy = electron.charge_exchange_energy;
        assert!(
            (energy * ELECTRON_MASS_MEV - 13.68).abs() < 0.01,
            "{energy}"
        );
        assert!((electron.strong_interaction_energy(2.0) - 2.0 - energy).abs() < 1e-12);
        assert!((positron.strong_interaction_energy(2.0) - 2.0 + energy).abs() < 1e-12);
    }
}
