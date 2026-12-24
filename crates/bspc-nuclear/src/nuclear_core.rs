//! The nucleons that take no direct part in a beta decay.

use bspc_types::Nuclide;

use crate::shell_model::{Nucleon, ValenceShell};
use crate::woods_saxon::{NucleonWavefunction, bound_state};

/// Occupied Woods-Saxon orbitals of the nucleons that are the same before and after the decay.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NuclearCore {
    /// Neutron orbitals.
    pub neutrons: Vec<OccupiedOrbital>,
    /// Proton orbitals.
    pub protons: Vec<OccupiedOrbital>,
}

/// A nucleon orbital that is full, or filled in part.
#[derive(Debug, Clone, PartialEq)]
pub struct OccupiedOrbital {
    /// Wave function.
    pub state: NucleonWavefunction,
    /// Part of the $2j + 1$ magnetic substates that is occupied, from 0 to 1.
    pub occupation: f64,
}

impl NuclearCore {
    /// Common nucleons of the parent and the daughter, or `None` when an occupied orbital is not
    /// bound or not in the shell model.
    pub(crate) fn between(parent: Nuclide, daughter: Nuclide) -> Option<Self> {
        let protons = |nuclide: Nuclide| u32::from(nuclide.z().value());
        let neutrons = |nuclide: Nuclide| u32::from(nuclide.a().value()) - protons(nuclide);
        let fill = |count, nucleon| fill_orbitals(parent, count, nucleon);
        Some(Self {
            neutrons: fill(neutrons(parent).min(neutrons(daughter)), Nucleon::Neutron)?,
            protons: fill(protons(parent).min(protons(daughter)), Nucleon::Proton)?,
        })
    }
}

/// Put `count` nucleons into the lowest orbitals of the potential of `nuclide`.
fn fill_orbitals(nuclide: Nuclide, count: u32, nucleon: Nucleon) -> Option<Vec<OccupiedOrbital>> {
    if count == 0 {
        return Some(Vec::new());
    }
    let shell = ValenceShell::of(count, nucleon)?;
    let bound = |orbital| bound_state(nuclide, nucleon, orbital);
    let mut states: Vec<NucleonWavefunction> = shell
        .closed_orbitals
        .iter()
        .map(|&orbital| bound(orbital))
        .collect::<Option<_>>()?;
    let mut valence: Vec<NucleonWavefunction> =
        shell.orbitals.iter().filter_map(|&o| bound(o)).collect();
    valence.sort_by(|a, b| a.energy_mev.total_cmp(&b.energy_mev));
    states.extend(valence);

    let mut remaining = count;
    let mut occupied = Vec::new();
    for state in states {
        let capacity = state.orbital().capacity();
        let nucleons = remaining.min(capacity);
        remaining -= nucleons;
        if nucleons > 0 {
            occupied.push(OccupiedOrbital {
                state,
                occupation: f64::from(nucleons) / f64::from(capacity),
            });
        }
    }
    (remaining == 0).then_some(occupied)
}

#[cfg(test)]
mod tests {
    use bspc_types::{AtomicNumber, MassNumber};

    use super::*;

    fn nuclide(z: u8, a: u16) -> Nuclide {
        let mass = MassNumber::new(a).expect("a");
        Nuclide::new(AtomicNumber::new(z).expect("z"), mass).expect("nuclide")
    }

    fn count(orbitals: &[OccupiedOrbital]) -> f64 {
        let nucleons = |o: &OccupiedOrbital| o.occupation * f64::from(o.state.orbital().capacity());
        orbitals.iter().map(nucleons).sum()
    }

    #[test]
    fn core_has_one_nucleon_less_than_the_two_nuclei() {
        for (parent, daughter) in [((81, 206), (82, 206)), ((82, 206), (81, 206))] {
            let core =
                NuclearCore::between(nuclide(parent.0, parent.1), nuclide(daughter.0, daughter.1))
                    .expect("core");
            assert!((count(&core.protons) - 81.0).abs() < 1e-12);
            assert!((count(&core.neutrons) - 124.0).abs() < 1e-12);
            // The last proton is alone in 3s1/2, the highest proton orbital below 208Pb
            let last = core.protons.last().expect("proton");
            assert_eq!(last.state.orbital().to_string(), "2s1/2");
            assert!((last.occupation - 0.5).abs() < 1e-12);
        }
    }

    #[test]
    fn core_can_have_no_protons_but_no_unbound_nucleons() {
        // Tritium: one neutron and one proton stay
        let core = NuclearCore::between(nuclide(1, 3), nuclide(2, 3)).expect("core");
        assert!((count(&core.neutrons) - 1.0).abs() < 1e-12);
        assert_eq!(
            fill_orbitals(nuclide(1, 3), 0, Nucleon::Proton),
            Some(vec![])
        );
        // The last neutron of the 25C core and the last proton of the 20S core are not bound
        assert!(NuclearCore::between(nuclide(6, 25), nuclide(7, 25)).is_none());
        assert!(NuclearCore::between(nuclide(16, 20), nuclide(15, 20)).is_none());
        // More nucleons than the potential or the shell model can hold
        assert!(fill_orbitals(nuclide(3, 12), 20, Nucleon::Neutron).is_none());
        assert!(fill_orbitals(nuclide(3, 12), 60, Nucleon::Neutron).is_none());
        assert!(fill_orbitals(nuclide(3, 12), 500, Nucleon::Neutron).is_none());
    }
}
