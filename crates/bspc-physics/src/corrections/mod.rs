//! Multiplicative corrections to the shape of a $\beta$ spectrum, one physical effect in each module.

mod nuclear_volume;
mod radiative;
mod recoil;
mod screening;
mod weak_magnetism;

pub use nuclear_volume::nuclear_volume_correction;
pub use radiative::{NoRadiative, SirlinHigherOrderRadiativeModel, SirlinRadiativeModel, spence_l};
pub use recoil::{RecoilChannel, nuclear_mass_me, recoil_correction};
pub use screening::{NoScreening, RoseScreeningModel};
pub use weak_magnetism::{NUCLEON_MASS_ME, weak_magnetism_correction, weak_magnetism_ratio};
