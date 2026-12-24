//! Weak current of the nucleon that decays, as radial densities for each multipole.

use bspc_math::SpinAngularOperator;
use bspc_nuclear::{NucleonWavefunction, SingleParticleTransition};
use bspc_types::DecayMode;
use bspc_types::constants::{
    AXIAL_VECTOR_RATIO, ELECTRON_MASS_KEV, NEUTRON_MASS_KEV, PROTON_MASS_KEV, fm_to_natural,
};

use super::dirac_wave::DiracWave;
use super::pion_exchange::PionExchange;

/// Mean nucleon mass in units of the electron mass.
const NUCLEON_MASS: f64 = f64::midpoint(NEUTRON_MASS_KEV, PROTON_MASS_KEV) / ELECTRON_MASS_KEV;

/// Difference of the proton and neutron magnetic moments in nuclear magnetons (CODATA 2022).
const ISOVECTOR_MAGNETIC_MOMENT: f64 = 2.792_847_344_63 + 1.913_042_76;

/// Multipoles of the nuclear weak current on a radial grid.
///
/// All densities contain the factor $r^2$ of the volume element. The axial ones contain $g_A$, with
/// the sign for electrons or positrons.
pub(super) struct NuclearCurrent {
    /// Radii in natural units.
    pub radii: Vec<f64>,
    /// Statistical weight $2 J_i + 1$ of the decaying nucleon.
    pub initial_multiplicity: f64,
    /// Vector charge.
    pub charge: Multipole,
    /// Vector current of the moving charge along the radius, divided by $-i$. It follows from the
    /// conservation of the vector current.
    pub convection: Multipole,
    /// Vector current of the magnetic moment, divided by $i$.
    pub magnetization: Vec<Multipole>,
    /// Axial current $g_A \Sigma$ of the nucleon spin.
    pub spin: Vec<Multipole>,
    /// Axial charge $g_A \gamma_5$, divided by $i$.
    pub axial_charge: Vec<Multipole>,
}

/// Radial density of one tensor operator.
pub(super) struct Multipole {
    pub operator: SpinAngularOperator,
    pub density: Vec<f64>,
}

impl Multipole {
    /// The same operator with the density `function(i, density[i])`.
    fn map(&self, function: impl Fn(usize, f64) -> f64) -> Self {
        Self {
            operator: self.operator,
            density: weighted(&self.density, function),
        }
    }
}

impl NuclearCurrent {
    /// Current of the transition when the leptons take the total energy `w0`.
    pub fn new(transition: &SingleParticleTransition, w0: f64) -> Self {
        let radii: Vec<f64> = transition
            .initial
            .r_fm
            .iter()
            .map(|&r| fm_to_natural(r))
            .collect();
        let pions = PionExchange::new(&transition.core, transition.mode, &transition.initial.r_fm);
        let initial = nucleon_wave(&transition.initial, &radii, &pions);
        let final_wave = nucleon_wave(&transition.final_state, &radii, &pions);
        let axial_coupling = match transition.mode {
            DecayMode::BetaMinus => AXIAL_VECTOR_RATIO,
            DecayMode::BetaPlus | DecayMode::ElectronCapture => -AXIAL_VECTOR_RATIO,
        };

        // The large components only: the small ones would add terms of the order (v/c)^2.
        let overlap = weighted(&initial.large, |i, large| {
            radii[i] * radii[i] * large * final_wave.large[i]
        });
        let multipole = |operator: SpinAngularOperator| {
            let element = operator.reduced_element(final_wave.kappa, initial.kappa);
            Multipole {
                operator,
                density: weighted(&overlap, |_, density| element * density),
            }
        };
        let axial_multipole = |operator, density: &[f64]| Multipole {
            operator,
            density: weighted(density, |i, d| axial_coupling * radii[i] * radii[i] * d),
        };
        let axial_charge = |rank| {
            let operator = unit_operator(rank);
            axial_multipole(operator, &final_wave.odd_density(&initial, operator))
        };
        // Only for rank 0: the axial charge has very little effect on the shape for rank 2.
        let axial_charge_of_neutron_excess = {
            let operator = unit_operator(0);
            let element = operator.reduced_element(final_wave.kappa, -initial.kappa);
            let overlap = weighted(&initial.large, |i, large| {
                element * large * final_wave.large[i]
            });
            axial_multipole(operator, &pions.neutron_excess_charge(&overlap))
        };

        let charge = multipole(unit_operator(1));
        let energy = transition.strong_interaction_energy(w0);
        let spin: Vec<Multipole> = SPIN_MULTIPOLES
            .iter()
            .map(|&(orbital_rank, rank)| multipole(spin_operator(orbital_rank, rank)))
            .collect();
        Self {
            convection: charge.map(|i, density| energy * radii[i] * density),
            charge,
            magnetization: spin
                .iter()
                .flat_map(|spin| magnetization_current(spin, &radii))
                .collect(),
            spin: spin
                .iter()
                .map(|spin| spin.map(|_, density| axial_coupling * density))
                .collect(),
            axial_charge: vec![
                axial_charge(0),
                axial_charge_of_neutron_excess,
                axial_charge(2),
            ],
            initial_multiplicity: f64::from(transition.initial.two_j + 1),
            radii,
        }
    }
}

/// Ranks $(L, K)$ of the spin density with a change of parity and $K \le 2$.
const SPIN_MULTIPOLES: [(i32, i32); 4] = [(1, 0), (1, 1), (1, 2), (3, 2)];

/// Operator $C_L$.
pub(super) const fn unit_operator(rank: i32) -> SpinAngularOperator {
    SpinAngularOperator {
        orbital_rank: rank,
        spin_rank: 0,
        total_rank: rank,
    }
}

/// Operator $[C_L \times \sigma]^K$.
pub(super) const fn spin_operator(orbital_rank: i32, total_rank: i32) -> SpinAngularOperator {
    SpinAngularOperator {
        orbital_rank,
        spin_rank: 1,
        total_rank,
    }
}

/// Dirac wave of a slow nucleon: the small component is $\sigma \cdot p / 2M$ times the large one,
/// plus the exchange of a pion with the core.
fn nucleon_wave(state: &NucleonWavefunction, radii: &[f64], pions: &PionExchange<'_>) -> DiracWave {
    let kappa = state.orbital().kappa();
    let per_natural_length = fm_to_natural(1.0);
    // u(r) = r g(r) is normalized in fm.
    let reduced = weighted(&state.u_grid, |_, u| u / per_natural_length.sqrt());
    let slope = derivative(radii, &reduced);
    let large = weighted(&reduced, |i, u| u / radii[i]);
    let from_pions = pions.small_component(kappa, &large);
    let small = weighted(&reduced, |i, u| {
        let slope = slope[i] + f64::from(kappa) * u / radii[i];
        slope / (2.0 * NUCLEON_MASS * radii[i]) + from_pions[i]
    });
    DiracWave {
        kappa,
        large,
        small,
    }
}

/// Current $\frac{\mu}{2M} \nabla \times \vec s$ of one multipole of the spin density $\vec s$.
///
/// The curl of a vector spherical harmonic (Varshalovich et al. 1988, section 7.3.6) changes $L$
/// by one. A spin density of rank 0 points along the radius and has no curl.
fn magnetization_current(spin: &Multipole, radii: &[f64]) -> Vec<Multipole> {
    let strength = ISOVECTOR_MAGNETIC_MOMENT / (2.0 * NUCLEON_MASS);
    let slope = derivative(radii, &spin.density);
    let rank = spin.operator.total_rank;
    // -factor * r^2 (s' + n s / r), where the density is r^2 s
    let curl = |orbital_rank, factor: f64, n: f64| Multipole {
        operator: spin_operator(orbital_rank, rank),
        density: weighted(&spin.density, |i, density| {
            -strength * factor * (slope[i] + (n - 2.0) * density / radii[i])
        }),
    };
    match (spin.operator.orbital_rank, rank) {
        (1, 1) => vec![curl(0, 2.0_f64.sqrt(), 2.0), curl(2, 0.2_f64.sqrt(), -1.0)],
        (1, 2) => vec![curl(2, 0.6, -1.0)],
        (3, 2) => vec![curl(2, 14.0_f64.sqrt() / 5.0, 4.0)],
        _ => Vec::new(),
    }
}

/// `function(i, values[i])` for each radius.
fn weighted(values: &[f64], function: impl Fn(usize, f64) -> f64) -> Vec<f64> {
    values
        .iter()
        .enumerate()
        .map(|(i, &value)| function(i, value))
        .collect()
}

/// Derivative on a grid with equal steps: central differences, one-sided at the two ends.
fn derivative(x: &[f64], y: &[f64]) -> Vec<f64> {
    let last = x.len() - 1;
    (0..=last)
        .map(|i| {
            let (low, high) = (i.saturating_sub(1), (i + 1).min(last));
            (y[high] - y[low]) / (x[high] - x[low])
        })
        .collect()
}
