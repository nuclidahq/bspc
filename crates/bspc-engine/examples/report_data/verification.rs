//! Error of the numerical Dirac solver, and convergence of its tables.

use bspc_atomic::{
    BareNuclearPotential, MoliereScreenedPotential, PointCoulombNucleus, RadialPotential,
    UniformSphereNucleus, solve_bound_dirac, solve_continuum_dirac,
    solve_continuum_dirac_to_radius, sommerfeld_dirac_energy,
};
use bspc_ensdf::elton_rms_radius_fm;
use bspc_physics::exchange::{DiracExchangeModel, ExchangeScheme, ExchangeSettings};
use bspc_physics::{
    ExchangeModel, FermiFunctionModel, TabulatedDiracModel, numerical_fl_k, point_fermi_f0,
};
use bspc_types::constants::{FINE_STRUCTURE_ALPHA, fm_to_natural, kev_to_total_w};
use bspc_types::{AtomicNumber, DecayMode, MassNumber};
use rayon::prelude::*;
use serde_json::{Value, json};

use crate::logarithmic;

/// A radius so small that the Fermi function at its surface is that of a point charge.
const POINT_RADIUS_FM: f64 = 0.001;
/// Radius (Bohr radii) beyond which the potential of an atom is that of a unit charge.
const OUTSIDE_ATOM_BOHR: f64 = 15.0;
const CHARGES: [u8; 5] = [1, 20, 50, 80, 92];

pub fn atomic_number(z: u8) -> AtomicNumber {
    AtomicNumber::new(z).expect("atomic number")
}

/// Mass number near the line of stability, and the radius of a uniform sphere for it.
pub fn typical_radius_fm(z: u8) -> f64 {
    let charge = f64::from(z);
    let mass = (2.0 * charge + 0.006 * charge.powf(2.05)).round() as u16;
    let mass = MassNumber::new(mass.max(1)).expect("mass number");
    (5.0_f64 / 3.0).sqrt() * elton_rms_radius_fm(mass)
}

pub fn sphere(z: u8) -> UniformSphereNucleus {
    UniformSphereNucleus::new(atomic_number(z), typical_radius_fm(z)).expect("nucleus")
}

pub fn calculate() -> Value {
    json!({
        "continuum": continuum(),
        "bound": bound(),
        "matching_radius": matching_radius(),
        "fermi_table": fermi_table_convergence(),
        "exchange_table": exchange_table_convergence(),
    })
}

fn continuum() -> Vec<Value> {
    let energies = logarithmic(1.0, 5000.0, 25);
    CHARGES
        .par_iter()
        .map(|&z| {
            let nucleus = PointCoulombNucleus::new(atomic_number(z), POINT_RADIUS_FM);
            let potential = BareNuclearPotential::new(nucleus.expect("nucleus"));
            let radius = fm_to_natural(POINT_RADIUS_FM);
            let fermi_error = |mode: DecayMode, sign: f64| -> Vec<f64> {
                let error = |&e: &f64| {
                    let w = kev_to_total_w(e);
                    let exact = point_fermi_f0(sign * f64::from(z), radius, w);
                    let numerical = numerical_fl_k(&potential, w, 1, mode).expect("solution");
                    (numerical / exact - 1.0).abs()
                };
                energies.iter().map(error).collect()
            };
            let phase_error: Vec<f64> = energies
                .iter()
                .map(|&e| {
                    let w = kev_to_total_w(e);
                    let wave = solve_continuum_dirac(&potential, w, -1, DecayMode::BetaMinus);
                    wave.expect("solution").inner_phase_shift.sin().abs()
                })
                .collect();
            json!({
                "z": z,
                "energy_kev": energies,
                "fermi_error_electron": fermi_error(DecayMode::BetaMinus, 1.0),
                "fermi_error_positron": fermi_error(DecayMode::BetaPlus, -1.0),
                "phase_error": phase_error,
            })
        })
        .collect()
}

/// Change of $F_0 L_0$ in a screened atom when the wave is compared with the Coulomb waves outside
/// the atom and not at the default radius.
fn matching_radius() -> Vec<Value> {
    let outside_atom = OUTSIDE_ATOM_BOHR / FINE_STRUCTURE_ALPHA;
    let energies = logarithmic(1.0, 3000.0, 160);
    let mode = DecayMode::BetaMinus;
    [29_u8, 54, 83]
        .par_iter()
        .map(|&z| {
            let potential = MoliereScreenedPotential::new(sphere(z));
            let change = |&e: &f64| {
                let intensity = |least_radius: f64| -> f64 {
                    let amplitude = |kappa| {
                        solve_continuum_dirac_to_radius(
                            &potential,
                            kev_to_total_w(e),
                            kappa,
                            mode,
                            least_radius,
                        )
                        .expect("solution")
                        .amplitude
                    };
                    amplitude(-1).powi(2) + amplitude(1).powi(2)
                };
                intensity(0.0) / intensity(outside_atom) - 1.0
            };
            json!({
                "z": z,
                "energy_kev": energies,
                "error": energies.iter().map(change).collect::<Vec<f64>>(),
            })
        })
        .collect()
}

fn bound() -> Vec<Value> {
    let orbitals = [
        (1, -1),
        (2, -1),
        (2, 1),
        (2, -2),
        (3, -1),
        (3, 1),
        (3, -2),
        (3, 2),
        (3, -3),
        (4, -1),
    ];
    CHARGES
        .par_iter()
        .map(|&z| {
            let nucleus = PointCoulombNucleus::new(atomic_number(z), 4.0).expect("nucleus");
            let potential = BareNuclearPotential::new(nucleus);
            let error = |&(n, kappa): &(u8, i32)| {
                let exact = 1.0 - sommerfeld_dirac_energy(f64::from(z), n, kappa);
                let orbital = solve_bound_dirac(&potential, n, kappa).expect("orbital");
                json!({"n": n, "kappa": kappa,
                       "error": ((1.0 - orbital.energy_w) / exact - 1.0).abs()})
            };
            json!({"z": z, "orbitals": orbitals.iter().map(error).collect::<Vec<_>>()})
        })
        .collect()
}

/// Largest value of `error` over a set of energies up to the endpoint.
fn largest_error(endpoint_kev: f64, error: impl Fn(f64) -> f64 + Sync) -> f64 {
    let energies = logarithmic(0.002 * endpoint_kev, 0.98 * endpoint_kev, 40);
    let errors: Vec<f64> = energies
        .par_iter()
        .map(|&e| error(kev_to_total_w(e)))
        .collect();
    errors.into_iter().fold(0.0, f64::max)
}

const NODES: [usize; 7] = [8, 12, 16, 20, 24, 32, 48];
/// Atomic number and endpoint (keV) of the convergence tests.
const CONVERGENCE_CASES: [(u8, f64); 3] = [(29, 66.9), (39, 2280.0), (83, 1000.0)];

fn fermi_table_convergence() -> Vec<Value> {
    let cases = CONVERGENCE_CASES.iter();
    let result = cases.map(|&(z, endpoint_kev)| {
        let potential = MoliereScreenedPotential::new(sphere(z));
        let w0 = kev_to_total_w(endpoint_kev);
        let mode = DecayMode::BetaMinus;
        let errors: Vec<f64> = NODES
            .iter()
            .map(|&nodes| {
                let table = TabulatedDiracModel::build(&potential, mode, w0, 1, nodes, "table");
                let table = table.expect("table");
                largest_error(endpoint_kev, |w| {
                    let direct = numerical_fl_k(&potential, w, 1, mode).expect("solution");
                    let radius = potential.nuclear_radius_nat();
                    let tabulated = table.evaluate(atomic_number(z), mode, radius, w);
                    (tabulated / direct - 1.0).abs()
                })
            })
            .collect();
        json!({"z": z, "endpoint_kev": endpoint_kev, "nodes": NODES, "error": errors})
    });
    result.collect()
}

fn exchange_table_convergence() -> Vec<Value> {
    let cases = CONVERGENCE_CASES.iter();
    let result = cases.map(|&(z, endpoint_kev)| {
        let (parent, daughter) = (sphere(z - 1), sphere(z));
        let parent = MoliereScreenedPotential::new(parent);
        let daughter = MoliereScreenedPotential::new(daughter);
        let build = |n_nodes| {
            let settings = ExchangeSettings {
                scheme: ExchangeScheme::MougeotOrthogonal,
                n_nodes,
                max_partial_wave: 1,
            };
            let w0 = kev_to_total_w(endpoint_kev);
            let mode = DecayMode::BetaMinus;
            DiracExchangeModel::build(&parent, &daughter, atomic_number(z - 1), mode, w0, settings)
                .expect("exchange")
        };
        let reference = build(192);
        let errors: Vec<f64> = NODES
            .iter()
            .map(|&nodes| {
                let table = build(nodes);
                largest_error(endpoint_kev, |w| {
                    (table.evaluate(w, 1) / reference.evaluate(w, 1) - 1.0).abs()
                })
            })
            .collect();
        json!({"z": z, "endpoint_kev": endpoint_kev, "nodes": NODES, "error": errors})
    });
    result.collect()
}
