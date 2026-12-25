//! Fermi functions and Coulomb ratios of the finite, screened nucleus.

use bspc_atomic::{BareNuclearPotential, MoliereScreenedPotential, RadialPotential};
use bspc_physics::{
    analytical_lambda_k, numerical_fl_k, numerical_lambda_k, unique_forbidden_shape,
};
use bspc_types::DecayMode;
use bspc_types::constants::kev_to_total_w;
use rayon::prelude::*;
use serde_json::{Value, json};

use crate::logarithmic;
use crate::verification::sphere;

pub fn calculate() -> Value {
    json!({
        "fermi": fermi_functions(),
        "coulomb_ratios": coulomb_ratios(),
        "unique_shapes": unique_shapes(),
    })
}

fn fermi_functions() -> Vec<Value> {
    let energies = logarithmic(1.0, 3000.0, 60);
    [10_u8, 30, 50, 70, 90]
        .par_iter()
        .map(|&z| {
            let potential = MoliereScreenedPotential::new(sphere(z));
            let values = |mode| -> Vec<f64> {
                let value = |&e: &f64| {
                    numerical_fl_k(&potential, kev_to_total_w(e), 1, mode).expect("solution")
                };
                energies.iter().map(value).collect()
            };
            json!({
                "z": z,
                "energy_kev": energies,
                "electron": values(DecayMode::BetaMinus),
                "positron": values(DecayMode::BetaPlus),
            })
        })
        .collect()
}

fn coulomb_ratios() -> Vec<Value> {
    let energies = logarithmic(5.0, 3000.0, 50);
    let mode = DecayMode::BetaMinus;
    [20_u8, 40, 83]
        .par_iter()
        .flat_map(|&z| [2_u32, 3].into_par_iter().map(move |k| (z, k)))
        .map(|(z, k)| {
            let bare = BareNuclearPotential::new(sphere(z));
            let screened = MoliereScreenedPotential::new(sphere(z));
            let radius = bare.nuclear_radius_nat();
            let ratio = |potential: &dyn RadialPotential| -> Vec<f64> {
                let value = |&e: &f64| {
                    numerical_lambda_k(potential, kev_to_total_w(e), k, mode).expect("solution")
                };
                energies.iter().map(value).collect()
            };
            let point: Vec<f64> = energies
                .iter()
                .map(|&e| analytical_lambda_k(f64::from(z), radius, kev_to_total_w(e), k))
                .collect();
            json!({
                "z": z,
                "k": k,
                "energy_kev": energies,
                "point": point,
                "sphere": ratio(&bare),
                "screened": ratio(&screened),
            })
        })
        .collect()
}

fn unique_shapes() -> Vec<Value> {
    // Decay, daughter charge, endpoint (keV), order of forbiddenness
    let decays = [
        ("90Sr", 39_u8, 546.0, 1_u8),
        ("10Be", 5, 556.0, 2),
        ("40K", 20, 1310.9, 3),
    ];
    decays
        .par_iter()
        .map(|&(name, z, endpoint_kev, order)| {
            let potential = MoliereScreenedPotential::new(sphere(z));
            let w0 = kev_to_total_w(endpoint_kev);
            let energies: Vec<f64> = (1..=60)
                .map(|i| endpoint_kev * (f64::from(i) - 0.5) / 60.0)
                .collect();
            let shape = |with_coulomb: bool| -> Vec<f64> {
                let value = |&e: &f64| {
                    let w = kev_to_total_w(e);
                    let term = |k: u32| {
                        let ratio = if with_coulomb {
                            let mode = DecayMode::BetaMinus;
                            numerical_lambda_k(&potential, w, k, mode).expect("solution")
                        } else {
                            1.0
                        };
                        (w * w - 1.0).powi(k as i32 - 1) * ratio
                    };
                    unique_forbidden_shape(w, w0, order, term)
                };
                energies.iter().map(value).collect()
            };
            json!({
                "decay": name,
                "order": order,
                "endpoint_kev": endpoint_kev,
                "energy_kev": energies,
                "without_coulomb": shape(false),
                "with_coulomb": shape(true),
            })
        })
        .collect()
}
