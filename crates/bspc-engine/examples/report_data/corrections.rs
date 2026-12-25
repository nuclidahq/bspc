//! Each correction to the spectrum of an allowed decay, as a function of the energy.

use bspc_atomic::{BareNuclearPotential, DhfsPotential, UniformSphereNucleus};
use bspc_physics::exchange::{DiracExchangeModel, ExchangeScheme, ExchangeSettings};
use bspc_physics::{
    ExchangeModel, RadiativeModel, RecoilChannel, SirlinHigherOrderRadiativeModel,
    SirlinRadiativeModel, finite_size_l0, mean_atomic_excitation_kev, nuclear_volume_correction,
    numerical_fl_k, point_fermi_f0, recoil_correction, weak_magnetism_correction,
    weak_magnetism_ratio,
};
use bspc_types::constants::{fm_to_natural, kev_to_total_w};
use bspc_types::{DecayMode, MassNumber};
use rayon::prelude::*;
use serde_json::{Value, json};

use crate::verification::{atomic_number, typical_radius_fm};

struct Decay {
    name: &'static str,
    z_daughter: u8,
    mass: u16,
    mode: DecayMode,
    endpoint_kev: f64,
}

const fn decay(
    name: &'static str,
    (z_daughter, mass): (u8, u16),
    mode: DecayMode,
    endpoint_kev: f64,
) -> Decay {
    Decay {
        name,
        z_daughter,
        mass,
        mode,
        endpoint_kev,
    }
}

/// Allowed Gamow-Teller decays with low and high charge and endpoint.
const DECAYS: [Decay; 4] = [
    decay("63Ni", (29, 63), DecayMode::BetaMinus, 66.98),
    decay("32P", (16, 32), DecayMode::BetaMinus, 1710.66),
    decay("131I", (54, 131), DecayMode::BetaMinus, 606.3),
    decay("18F", (8, 18), DecayMode::BetaPlus, 633.9),
];
const POINTS: u32 = 160;
const LOWEST_ENERGY_KEV: f64 = 0.3;

pub fn calculate() -> Vec<Value> {
    DECAYS.par_iter().map(corrections).collect()
}

fn corrections(decay: &Decay) -> Value {
    let z = atomic_number(decay.z_daughter);
    let mass = MassNumber::new(decay.mass).expect("mass number");
    let radius_fm = typical_radius_fm(decay.z_daughter);
    let radius = fm_to_natural(radius_fm);
    let mode = decay.mode;
    let sign = if mode == DecayMode::BetaMinus {
        1.0
    } else {
        -1.0
    };
    let z_signed = sign * f64::from(decay.z_daughter);
    let channel = RecoilChannel::GamowTeller;
    let w0 = kev_to_total_w(decay.endpoint_kev);
    let energies: Vec<f64> = (0..POINTS)
        .map(|i| decay.endpoint_kev * ((f64::from(i) + 0.5) / f64::from(POINTS)).powi(2))
        .filter(|&e| e > LOWEST_ENERGY_KEV)
        .collect();

    let nucleus = |z| UniformSphereNucleus::new(atomic_number(z), radius_fm).expect("nucleus");
    let atom = |z| DhfsPotential::solve_scf(nucleus(z), 100, 1.0e-4).expect("converged atom");
    let z_parent = if mode == DecayMode::BetaMinus {
        decay.z_daughter - 1
    } else {
        decay.z_daughter + 1
    };
    let (parent, daughter) = (atom(z_parent), atom(decay.z_daughter));
    let bare = BareNuclearPotential::new(nucleus(decay.z_daughter));
    let settings = ExchangeSettings {
        scheme: ExchangeScheme::MougeotOrthogonal,
        n_nodes: 48,
        max_partial_wave: 1,
    };
    let exchange = DiracExchangeModel::build(
        &parent,
        &daughter,
        atomic_number(z_parent),
        mode,
        w0,
        settings,
    );
    let exchange = exchange.expect("exchange");
    let magnetism = weak_magnetism_ratio(z, mass, mode);

    // Change of the density in percent
    let percent = |factor: &(dyn Fn(f64) -> f64 + Sync)| -> Vec<f64> {
        let value = |&e: &f64| 100.0 * (factor(kev_to_total_w(e)) - 1.0);
        energies.par_iter().map(value).collect()
    };
    let bare_fermi = |w| numerical_fl_k(&bare, w, 1, mode).expect("solution");
    let excitation = mean_atomic_excitation_kev(z);
    let lepton_w0 = kev_to_total_w(decay.endpoint_kev - excitation);
    json!({
        "decay": decay.name,
        "z": decay.z_daughter,
        "endpoint_kev": decay.endpoint_kev,
        "energy_kev": energies,
        "finite_size_analytical": percent(&|w| finite_size_l0(z_signed, radius, w)),
        "finite_size": percent(&|w| bare_fermi(w) / point_fermi_f0(z_signed, radius, w)),
        "screening": percent(&|w| {
            numerical_fl_k(&daughter, w, 1, mode).expect("solution") / bare_fermi(w)
        }),
        "exchange": percent(&|w| exchange.evaluate(w, 1)),
        "radiative_first_order": percent(&|w| SirlinRadiativeModel.evaluate(z, mode, w, w0)),
        "radiative": percent(&|w| SirlinHigherOrderRadiativeModel.evaluate(z, mode, w, w0)),
        "nuclear_volume": percent(&|w| nuclear_volume_correction(w, w0, z_signed, radius, channel)),
        "recoil": percent(&|w| recoil_correction(w, w0, mass, z, channel)),
        "weak_magnetism": percent(&|w| weak_magnetism_correction(w, w0, mode, magnetism)),
        "atomic_overlap": percent(&|w| {
            let neutrino_ratio = (lepton_w0 - w).max(0.0) / (w0 - w);
            neutrino_ratio * neutrino_ratio
        }),
    })
}
