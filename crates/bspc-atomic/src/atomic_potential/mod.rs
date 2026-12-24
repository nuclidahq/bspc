//! Atomic electrostatic potentials, from the nucleus alone to the complete self-consistent atom.

mod bare;
mod configuration;
mod dhfs;
mod moliere;

pub use bare::BareNuclearPotential;
pub use configuration::{SubshellOccupation, electronic_configuration};
pub use dhfs::DhfsPotential;
pub use moliere::MoliereScreenedPotential;

use bspc_types::constants::FINE_STRUCTURE_ALPHA;

/// Charge that an electron sees far from a neutral atom: it does not screen itself (Latter 1955).
const CHARGE_OUTSIDE_ATOM: f64 = 1.0;

/// Apply the Latter tail: the potential is never weaker than $-\alpha / r$.
fn with_latter_tail(potential: f64, r: f64) -> f64 {
    potential.min(-CHARGE_OUTSIDE_ATOM * FINE_STRUCTURE_ALPHA / r)
}
