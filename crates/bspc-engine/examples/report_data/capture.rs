//! Electron-capture probabilities as a function of the decay energy and of the charge.

use bspc_atomic::DhfsPotential;
use bspc_physics::{
    EcTransitionInput, compute_ec_branch, k_fluorescence_yield, l_fluorescence_yield,
};
use bspc_types::{MassNumber, TransitionClass};
use rayon::prelude::*;
use serde_json::{Value, json};

use crate::logarithmic;
use crate::verification::{atomic_number, sphere, typical_radius_fm};

pub fn calculate() -> Value {
    let probabilities: Vec<Value> = [26_u8, 53, 81].into_par_iter().map(probabilities).collect();
    json!({
        "probabilities": probabilities,
        "exchange": (6_u8..=92).into_par_iter().step_by(4).map(exchange).collect::<Vec<_>>(),
        "k_yield": (1..=100).map(k_fluorescence_yield).collect::<Vec<f64>>(),
        "l_yield": (1..=100).map(l_fluorescence_yield).collect::<Vec<f64>>(),
    })
}

fn input(z_parent: u8, energy_kev: f64) -> EcTransitionInput {
    EcTransitionInput {
        z_parent: atomic_number(z_parent),
        z_daughter: atomic_number(z_parent - 1),
        mass_number: MassNumber::new(2 * u16::from(z_parent)).expect("mass number"),
        transition_class: TransitionClass::Allowed,
        q_ec_star_kev: energy_kev,
        nuclear_radius_fm: typical_radius_fm(z_parent - 1),
        half_life_sec: None,
        intensity_percent: None,
    }
}

fn probabilities(z_parent: u8) -> Value {
    let atom = |z| DhfsPotential::solve_scf(sphere(z), 100, 1.0e-4).expect("converged atom");
    let (parent, daughter) = (atom(z_parent), atom(z_parent - 1));
    let energies = logarithmic(3.0, 1000.0, 90);
    let rows: Vec<Value> = energies
        .iter()
        .filter_map(|&energy_kev| {
            let branch = compute_ec_branch(&input(z_parent, energy_kev), &parent, &daughter);
            let branch = branch.ok()?;
            Some(
                json!({"energy_kev": energy_kev, "k": branch.p_k, "l": branch.p_l,
                        "m": branch.p_m, "n_plus": branch.p_n_plus}),
            )
        })
        .collect();
    json!({"z": z_parent, "rows": rows})
}

/// Exchange and overlap factors of the inner s orbitals.
fn exchange(z_parent: u8) -> Value {
    let atom = |z| DhfsPotential::solve_scf(sphere(z), 100, 1.0e-4).expect("converged atom");
    let branch = compute_ec_branch(
        &input(z_parent, 900.0),
        &atom(z_parent),
        &atom(z_parent - 1),
    );
    let factors = branch.expect("capture").shells;
    let factors = factors
        .into_iter()
        .filter(|shell| shell.kappa == -1 && shell.n <= 3);
    let factors: Vec<Value> = factors
        .map(|shell| json!({"shell": shell.shell_label, "factor": shell.exchange_overlap_bx}))
        .collect();
    json!({"z": z_parent, "factors": factors})
}
