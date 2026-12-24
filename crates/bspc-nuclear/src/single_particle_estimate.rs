//! Single-particle estimate of the shape factor of an unmeasured transition.

use bspc_types::Nuclide;
use bspc_types::constants::fm_to_natural;

use crate::form_factors::{FREE_GA_OVER_GV, single_particle_form_factors_k1};
use crate::registry::{ShapeFactorEntry, ShapeFactorParam};
use crate::shell_model::{Nucleon, NucleonOrbital, valence_orbital};
use crate::woods_saxon::{NucleonWavefunction, WoodsSaxonParams, solve_nucleon_state};

/// The nucleon that takes part in the decay, in the parent or in the daughter nucleus.
struct ValenceNucleon {
    nuclide: Nuclide,
    nucleon: Nucleon,
    orbital: NucleonOrbital,
}

impl ValenceNucleon {
    fn new(nuclide: Nuclide, nucleon: Nucleon) -> Option<Self> {
        let protons = u32::from(nuclide.z().value());
        let count = match nucleon {
            Nucleon::Proton => protons,
            Nucleon::Neutron => u32::from(nuclide.a().value()) - protons,
        };
        Some(Self {
            nuclide,
            nucleon,
            orbital: valence_orbital(count, nucleon)?,
        })
    }

    /// Wavefunction in the Woods-Saxon potential, or `None` when the orbital is not bound.
    fn wavefunction(&self) -> Option<NucleonWavefunction> {
        let is_proton = self.nucleon == Nucleon::Proton;
        let potential =
            WoodsSaxonParams::for_nuclide(self.nuclide.z(), self.nuclide.a(), is_proton);
        let NucleonOrbital { n_radial, l, two_j } = self.orbital;
        solve_nucleon_state(&potential, n_radial, l, two_j).ok()
    }
}

/// Whether a nucleon that goes from one orbital to the other gives a first-forbidden non-unique
/// ($K = 1$) transition: parity change and $|\Delta j| \le 1$.
const fn is_first_forbidden_non_unique(
    initial_orbital: NucleonOrbital,
    final_orbital: NucleonOrbital,
) -> bool {
    !initial_orbital.has_same_parity(final_orbital)
        && initial_orbital.two_j.abs_diff(final_orbital.two_j) <= 2
}

/// Construct a Woods-Saxon + $\Lambda_{\text{CVC}}$ single-particle Behrens-Bühring shape-factor
/// estimate for an unmeasured first-forbidden non-unique ($K = 1$) transition.
///
/// The decaying nucleon is taken from the last filled parent orbital and placed in the first open
/// daughter orbital of the naive spherical shell model ($\beta^-$: neutron to proton; $\beta^+$/EC:
/// proton to neutron). Returns `None` when these orbitals cannot form a first-forbidden
/// non-unique pair (no parity change or $|\Delta j| > 1$), or when a Woods-Saxon state is not
/// bound.
///
/// The model is incomplete: a first-forbidden decay also has rank-0 and rank-2 operators, and this
/// estimate has only rank 1. It is also a rough single-particle estimate: it ignores deformation, pairing and
/// configuration mixing.
pub fn woods_saxon_first_non_unique_entry(
    parent: Nuclide,
    daughter: Nuclide,
    daughter_level_kev: f64,
    w0: f64,
    r_nuc_fm: f64,
) -> Option<ShapeFactorEntry> {
    let is_beta_minus = daughter.z().value() > parent.z().value();
    let (decaying, created) = if is_beta_minus {
        (Nucleon::Neutron, Nucleon::Proton)
    } else {
        (Nucleon::Proton, Nucleon::Neutron)
    };
    let initial_nucleon = ValenceNucleon::new(parent, decaying)?;
    let final_nucleon = ValenceNucleon::new(daughter, created)?;
    if !is_first_forbidden_non_unique(initial_nucleon.orbital, final_nucleon.orbital) {
        return None;
    }
    let form_factors = single_particle_form_factors_k1(
        &initial_nucleon.wavefunction()?,
        &final_nucleon.wavefunction()?,
        f64::from(daughter.z().value()),
        w0,
        r_nuc_fm,
        fm_to_natural(r_nuc_fm),
        FREE_GA_OVER_GV,
    );
    Some(ShapeFactorEntry {
        parent_z: parent.z().value(),
        parent_a: parent.a().value(),
        daughter_level_kev,
        reference: format!(
            "Woods-Saxon + CVC single-particle estimate (only K=1, incomplete; {} -> {})",
            initial_nucleon.orbital, final_nucleon.orbital
        ),
        param: ShapeFactorParam::BehrensBuhring(form_factors),
        measured_range_kev: None,
        published_mean: None,
        note: None,
    })
}

#[cfg(test)]
mod tests {
    use bspc_types::{AtomicNumber, MassNumber};

    use super::*;

    fn nuc(z: u8, a: u16) -> Nuclide {
        let mass = MassNumber::new(a).expect("a");
        Nuclide::new(AtomicNumber::new(z).expect("z"), mass).expect("nuclide")
    }

    #[test]
    fn estimate_exists_only_for_first_forbidden_non_unique_orbitals() {
        // 59Fe (N = 33, 0f5/2) -> 59Co (Z = 27, 0f7/2): no parity change
        assert!(
            woods_saxon_first_non_unique_entry(nuc(26, 59), nuc(27, 59), 0.0, 2.5, 4.9).is_none()
        );

        // 89Sr (N = 51, 1d5/2) -> 89Y (Z = 39, 1p1/2): parity change but |dj| = 2 -> unique
        assert!(
            woods_saxon_first_non_unique_entry(nuc(38, 89), nuc(39, 89), 0.0, 4.0, 5.4).is_none()
        );

        // 141Ce (N = 83, 1f7/2) -> 141Pr (Z = 59, 1d5/2): 1NU single-particle estimate exists
        let ws_entry =
            woods_saxon_first_non_unique_entry(nuc(58, 141), nuc(59, 141), 145.4, 1.9, 6.2)
                .expect("141Ce 1NU estimate");
        assert!(
            ws_entry.reference.contains("1f7/2 -> 1d5/2"),
            "{}",
            ws_entry.reference
        );
        assert!(ws_entry.param.evaluate(59.0, 0.016, 1.5, 1.9, &|_| 1.0) > 0.0);

        // beta+ direction: proton -> neutron
        let bp = woods_saxon_first_non_unique_entry(nuc(59, 141), nuc(58, 141), 0.0, 1.9, 6.2);
        assert!(bp.is_some());
        // No shell-model orbital for the initial (N = 210) or final (N = 201) nucleon
        assert!(
            woods_saxon_first_non_unique_entry(nuc(90, 300), nuc(91, 300), 0.0, 2.0, 7.5).is_none()
        );
        assert!(
            woods_saxon_first_non_unique_entry(nuc(100, 300), nuc(99, 300), 0.0, 2.0, 7.5)
                .is_none()
        );
        // Unbound Woods-Saxon state: initial 0p3/2 proton in 4Li, final 0p3/2 proton in 3Li
        assert!(woods_saxon_first_non_unique_entry(nuc(3, 4), nuc(2, 4), 0.0, 2.0, 2.0).is_none());
        assert!(woods_saxon_first_non_unique_entry(nuc(2, 3), nuc(3, 3), 0.0, 2.0, 2.0).is_none());
    }
}
