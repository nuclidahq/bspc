//! Atomic potentials, orbitals, exchange corrections and excitation energies.

use bspc_atomic::{
    BoundWavefunction, DhfsPotential, MoliereScreenedPotential, RadialPotential,
    UniformSphereNucleus, electronic_configuration, solve_bound_dirac,
    solve_continuum_dirac_to_radius,
};
use bspc_physics::exchange::{DiracExchangeModel, ExchangeScheme, ExchangeSettings};
use bspc_physics::{ExchangeModel, experimental_binding_energy_kev, mean_atomic_excitation_kev};
use bspc_types::DecayMode;
use bspc_types::constants::{ELECTRON_MASS_KEV, FINE_STRUCTURE_ALPHA, kev_to_total_w};
use rayon::prelude::*;
use serde_json::{Value, json};

use crate::logarithmic;
use crate::verification::{atomic_number, sphere};

/// Endpoint (keV) for the tables of the exchange correction. They start at 0.0001 of the endpoint.
const HIGHEST_EXCHANGE_ENERGY_KEV: f64 = 300.0;

type DhfsAtom = DhfsPotential<UniformSphereNucleus>;

fn dhfs(z: u8) -> DhfsAtom {
    DhfsPotential::solve_scf(sphere(z), 100, 1.0e-4).expect("converged atom")
}

fn moliere(z: u8) -> MoliereScreenedPotential<UniformSphereNucleus> {
    MoliereScreenedPotential::new(sphere(z))
}

pub fn calculate() -> Value {
    let excitation = |z: u8| 1000.0 * mean_atomic_excitation_kev(atomic_number(z));
    let structures: Vec<Value> = [29_u8, 54, 83].into_par_iter().map(structure).collect();
    json!({
        "structure": structures,
        "binding": (10_u8..=92).into_par_iter().step_by(4).map(binding).collect::<Vec<_>>(),
        "waves": waves(83),
        "exchange": exchange_corrections(),
        "excitation_ev": (1..=100).map(excitation).collect::<Vec<f64>>(),
    })
}

/// Values of $P^2 + Q^2$ of an orbital at the given radii.
fn orbital_density(orbital: &BoundWavefunction, radii: &[f64]) -> Vec<f64> {
    let density_at = |&r: &f64| {
        let right = orbital.r_grid.partition_point(|&x| x < r);
        if right == 0 || right == orbital.r_grid.len() {
            return 0.0;
        }
        let at = |i: usize| orbital.p_grid[i].powi(2) + orbital.q_grid[i].powi(2);
        let (low, high) = (orbital.r_grid[right - 1], orbital.r_grid[right]);
        at(right - 1) + (r - low) / (high - low) * (at(right) - at(right - 1))
    };
    radii.iter().map(density_at).collect()
}

/// Effective charge and radial electron density in both atomic potentials.
fn structure(z: u8) -> Value {
    let radii_bohr = logarithmic(1.0e-3, 12.0, 220);
    let radii: Vec<f64> = radii_bohr
        .iter()
        .map(|r| r / FINE_STRUCTURE_ALPHA)
        .collect();
    let (dhfs, moliere) = (dhfs(z), moliere(z));
    let effective_charge = |potential: &dyn RadialPotential| -> Vec<f64> {
        let value = |&r: &f64| -r * potential.potential_electron(r) / FINE_STRUCTURE_ALPHA;
        radii.iter().map(value).collect()
    };
    let electron_density = |potential: &dyn RadialPotential| {
        let mut total = vec![0.0; radii.len()];
        for subshell in electronic_configuration(atomic_number(z)) {
            let orbital = solve_bound_dirac(potential, subshell.n, subshell.kappa);
            let density = orbital_density(&orbital.expect("orbital"), &radii);
            for (sum, value) in total.iter_mut().zip(density) {
                *sum += f64::from(subshell.electrons) * value / FINE_STRUCTURE_ALPHA;
            }
        }
        total
    };
    json!({
        "z": z,
        "radius_bohr": radii_bohr,
        "effective_charge_moliere": effective_charge(&moliere),
        "effective_charge_dhfs": effective_charge(&dhfs),
        "density_per_bohr_moliere": electron_density(&moliere),
        "density_per_bohr_dhfs": electron_density(&dhfs),
    })
}

/// Eigenvalues of both potentials, and the experimental binding energies (keV).
fn binding(z: u8) -> Value {
    let (dhfs, moliere) = (dhfs(z), moliere(z));
    let shells = [("K", 1_u8, -1), ("L1", 2, -1), ("L3", 2, -2), ("M1", 3, -1)];
    let occupied = electronic_configuration(atomic_number(z));
    let compared: Vec<Value> = shells
        .iter()
        .filter(|(_, n, kappa)| occupied.iter().any(|s| s.n == *n && s.kappa == *kappa))
        .filter_map(|&(name, n, kappa)| {
            let experiment = experimental_binding_energy_kev(atomic_number(z), n, kappa)?;
            let eigenvalue = |potential: &dyn RadialPotential| {
                let orbital = solve_bound_dirac(potential, n, kappa).expect("orbital");
                (1.0 - orbital.energy_w) * ELECTRON_MASS_KEV
            };
            Some(json!({
                "shell": name,
                "experiment": experiment,
                "dhfs": eigenvalue(&dhfs),
                "moliere": eigenvalue(&moliere),
            }))
        })
        .collect();
    json!({"z": z, "shells": compared})
}

/// Large components of s orbitals and of slow beta electrons in the same atom.
fn waves(z: u8) -> Value {
    let atom = dhfs(z);
    let largest_bohr = 1.2;
    let bohr = 1.0 / FINE_STRUCTURE_ALPHA;
    let sample = |radii: &[f64], values: &[f64], scale: f64| {
        let inside = radii.partition_point(|&r| r < largest_bohr * bohr);
        let stride = (inside / 1200).max(1);
        let points = (0..inside).step_by(stride);
        json!({
            "radius_bohr": points.clone().map(|i| radii[i] / bohr).collect::<Vec<_>>(),
            "large_component": points.map(|i| values[i] * scale).collect::<Vec<_>>(),
        })
    };
    let orbitals: Vec<Value> = [1_u8, 2, 3]
        .iter()
        .map(|&n| {
            let orbital = solve_bound_dirac(&atom, n, -1).expect("orbital");
            sample(&orbital.r_grid, &orbital.p_grid, bohr.sqrt())
        })
        .collect();
    let electrons: Vec<Value> = [0.5, 10.0]
        .iter()
        .map(|&energy_kev| {
            let w = kev_to_total_w(energy_kev);
            let extent = largest_bohr * bohr;
            let mode = DecayMode::BetaMinus;
            let wave = solve_continuum_dirac_to_radius(&atom, w, -1, mode, extent);
            let wave = wave.expect("solution");
            let largest = wave.p_grid.iter().fold(0.0, |a: f64, p| a.max(p.abs()));
            let mut value = sample(&wave.r_grid, &wave.p_grid, 1.0 / largest);
            value["energy_kev"] = json!(energy_kev);
            value
        })
        .collect();
    json!({"z": z, "orbitals": orbitals, "electrons": electrons})
}

fn exchange_corrections() -> Vec<Value> {
    let energies = logarithmic(0.05, HIGHEST_EXCHANGE_ENERGY_KEV, 70);
    [7_u8, 20, 29, 53, 83, 95]
        .par_iter()
        .map(|&z| {
            let correction = |potentials: (&dyn RadialPotential, &dyn RadialPotential), scheme| {
                let settings = ExchangeSettings {
                    scheme,
                    n_nodes: 48,
                    max_partial_wave: 2,
                };
                let model = DiracExchangeModel::build(
                    potentials.0,
                    potentials.1,
                    atomic_number(z - 1),
                    DecayMode::BetaMinus,
                    kev_to_total_w(HIGHEST_EXCHANGE_ENERGY_KEV),
                    settings,
                )
                .expect("exchange");
                let percent = |k: u32| -> Vec<f64> {
                    let value = |&e: &f64| 100.0 * (model.evaluate(kev_to_total_w(e), k) - 1.0);
                    energies.iter().map(value).collect()
                };
                [percent(1), percent(2)]
            };
            let (dhfs_parent, dhfs_daughter) = (dhfs(z - 1), dhfs(z));
            let (moliere_parent, moliere_daughter) = (moliere(z - 1), moliere(z));
            let self_consistent: (&dyn RadialPotential, &dyn RadialPotential) =
                (&dhfs_parent, &dhfs_daughter);
            let statistical: (&dyn RadialPotential, &dyn RadialPotential) =
                (&moliere_parent, &moliere_daughter);
            json!({
                "z": z,
                "energy_kev": energies,
                "dhfs_mougeot": correction(self_consistent, ExchangeScheme::MougeotOrthogonal),
                "dhfs_lowdin": correction(self_consistent, ExchangeScheme::LowdinNonOrthogonal),
                "moliere_mougeot": correction(statistical, ExchangeScheme::MougeotOrthogonal),
            })
        })
        .collect()
}
