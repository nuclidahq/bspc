//! Multiplicative corrections to the shape of a $\beta$ spectrum, one physical effect in each module.

mod radiative;
mod recoil;
mod screening;
mod weak_magnetism;

pub use radiative::{NoRadiative, SirlinHigherOrderRadiativeModel, SirlinRadiativeModel, spence_l};
pub use recoil::{RecoilChannel, nuclear_mass_me, recoil_correction};
pub use screening::{NoScreening, RoseScreeningModel};
pub use weak_magnetism::{CVC_WEAK_MAGNETISM_RATIO, NUCLEON_MASS_ME, weak_magnetism_correction};
