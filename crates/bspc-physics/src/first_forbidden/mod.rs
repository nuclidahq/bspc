//! Shape factor of first-forbidden decays from the weak Hamiltonian.
//!
//! The transition amplitude is the overlap of the nuclear weak current with the current of the two
//! leptons:
//!
//! $$T = \int \left( J_0\,\ell_0 - \vec J \cdot \vec\ell \right) d^3r, \qquad
//!   \ell_\mu = \bar\psi_e \gamma_\mu (1 - \gamma_5) \psi_\nu$$
//!
//! The electron waves are numerical solutions of the Dirac equation in the field of the finite,
//! screened nucleus. They are used at each radius, without an expansion in the size of the nucleus.
//!
//! - `dirac_wave`: radial waves of the nucleons, the electron and the neutrino
//! - `nuclear_current`: vector and axial current of the nucleon that decays
//! - `pion_exchange`: axial charge from the exchange of a pion with the other nucleons

mod dirac_wave;
mod nuclear_current;
mod pion_exchange;
#[cfg(test)]
mod reference_values;

use std::slice;

use bspc_atomic::RadialPotential;
use bspc_math::{CubicSpline, SpinAngularOperator, integrate_trapezoid};
use bspc_nuclear::{NuclearCore, SingleParticleTransition};
use bspc_types::TransitionClass;

use self::dirac_wave::{DiracWave, electron_wave, neutrino_wave};
use self::nuclear_current::{Multipole, NuclearCurrent};
use crate::error::PhysicsError;
use crate::numerical_dirac::stretched_u_nodes;
use crate::traits::{ShapeFactorModel, TransitionContext};

/// Partial waves $\kappa$ of the electron. Higher ones are negligible in a first-forbidden decay.
const ELECTRON_KAPPAS: [i32; 4] = [-1, 1, -2, 2];

/// Highest $|\kappa|$ of the neutrino.
const MAX_NEUTRINO_KAPPA: i32 = 2;

/// Number of energies at which the shape factor is calculated. It is smooth between them.
const ENERGY_NODES: usize = 16;

/// Shape factor $C(W)$ of a first-forbidden decay in which one nucleon changes its orbital.
#[derive(Debug, Clone)]
pub struct SingleParticleShapeModel {
    /// $C$ as a function of $\sqrt{W - 1}$.
    shape: CubicSpline,
    lowest_node: f64,
    highest_node: f64,
    orbitals: String,
}

impl SingleParticleShapeModel {
    /// Calculate the shape factor for the total lepton energy `w0`, with the atomic potential of
    /// the daughter.
    ///
    /// # Errors
    ///
    /// Returns an error when $W_0 \le 1$ or the Dirac equation has no solution.
    pub fn build(
        transition: &SingleParticleTransition,
        potential: &dyn RadialPotential,
        w0: f64,
    ) -> Result<Self, PhysicsError> {
        crate::error::require_positive_energy(w0 - 1.0)?;
        let current = NuclearCurrent::new(transition, w0);
        let nodes = stretched_u_nodes(w0, ENERGY_NODES);
        let values = nodes
            .iter()
            .map(|&u| {
                let w = 1.0 + u * u;
                let by_rank = shape_factor_by_rank(transition, &current, potential, w, w0)?;
                Ok(transition
                    .ranks
                    .iter()
                    .map(|&rank| by_rank[usize::from(rank)])
                    .sum())
            })
            .collect::<Result<Vec<f64>, PhysicsError>>()?;
        Ok(Self {
            lowest_node: nodes[0],
            highest_node: nodes[nodes.len() - 1],
            shape: CubicSpline::new(nodes, values).expect("increasing nodes"),
            orbitals: transition.describe_orbitals(),
        })
    }
}

impl ShapeFactorModel for SingleParticleShapeModel {
    fn max_partial_wave(&self, _transition_class: TransitionClass) -> u32 {
        // The Coulomb ratios of the higher waves are already in the table.
        1
    }

    fn evaluate(
        &self,
        _ctx: &TransitionContext,
        w: f64,
        electron_term: &dyn Fn(u32) -> f64,
    ) -> f64 {
        let node = (w - 1.0).sqrt().clamp(self.lowest_node, self.highest_node);
        electron_term(1) * self.shape.eval(node)
    }

    fn warning(&self, _ctx: &TransitionContext) -> Option<(&'static str, String)> {
        Some((
            "SHAPE_SINGLE_PARTICLE",
            "The shape factor is for one nucleon in the spherical shell model, without \
             configuration mixing"
                .to_string(),
        ))
    }

    fn describe(&self, _transition_class: TransitionClass) -> String {
        format!(
            "First-forbidden decay of one nucleon ({}) with exact lepton waves",
            self.orbitals
        )
    }
}

/// Factor by which the exchange of pions with the core increases the axial charge of rank 0, or
/// `None` when the transition has no operator of rank 0.
pub fn axial_charge_enhancement(transition: &SingleParticleTransition) -> Option<f64> {
    let one_nucleon = SingleParticleTransition {
        core: NuclearCore::default(),
        ..transition.clone()
    };
    transition
        .ranks
        .contains(&0)
        .then(|| axial_charge_of_rank_0(transition) / axial_charge_of_rank_0(&one_nucleon))
}

/// Integral over the nucleus of the axial charge, divided by $i$.
fn axial_charge_of_rank_0(transition: &SingleParticleTransition) -> f64 {
    // The axial charge does not depend on the decay energy.
    let NuclearCurrent {
        radii,
        axial_charge,
        ..
    } = NuclearCurrent::new(transition, 1.0);
    axial_charge
        .iter()
        .filter(|multipole| multipole.operator.total_rank == 0)
        .map(|multipole| {
            integrate_trapezoid(&radii, &multipole.density).expect("grid has >= 2 points")
        })
        .sum()
}

/// Shape factor at the electron energy `w` for the operators of rank 0, 1 and 2.
///
/// The sum over the electron waves is divided by the density of the $|\kappa| = 1$ waves at the
/// center of the nucleus, which is in the Fermi function.
fn shape_factor_by_rank(
    transition: &SingleParticleTransition,
    current: &NuclearCurrent,
    potential: &dyn RadialPotential,
    w: f64,
    w0: f64,
) -> Result<[f64; 3], PhysicsError> {
    let mut rates = [0.0; 3];
    let mut density_at_center = 0.0;
    for electron_kappa in ELECTRON_KAPPAS {
        let (electron, amplitude) = electron_wave(
            potential,
            transition.mode,
            w,
            electron_kappa,
            &current.radii,
        )?;
        if electron_kappa.abs() == 1 {
            density_at_center += amplitude * amplitude;
        }
        for magnitude in 1..=MAX_NEUTRINO_KAPPA {
            let kappa = neutrino_kappa(electron_kappa, magnitude);
            let neutrino = neutrino_wave(w0 - w, kappa, &current.radii);
            let leptons = LeptonPair {
                electron: &electron,
                neutrino: &neutrino,
            };
            for (rank, rate) in rates.iter_mut().enumerate() {
                let multiplicity = 2.0 * rank as f64 + 1.0;
                *rate +=
                    transition_amplitude(current, &leptons, rank as i32).powi(2) / multiplicity;
            }
        }
    }
    // The neutrino waves with the other sign of kappa double the rate. With the factor 1/4 of the
    // normalization of Behrens & Bühring, this gives 1/2.
    let norm = 2.0 * current.initial_multiplicity * density_at_center;
    Ok(rates.map(|rate| rate / norm))
}

/// Sign of $\kappa$ of the neutrino for which the lepton pair has odd parity.
///
/// Massless neutrinos with $\kappa$ and $-\kappa$ are the same left-handed state, so one is enough.
const fn neutrino_kappa(electron_kappa: i32, magnitude: i32) -> i32 {
    let electron_orbital_is_even = (electron_kappa < 0) == (electron_kappa % 2 != 0);
    let magnitude_is_even = magnitude % 2 == 0;
    // The orbital momentum is |kappa| for kappa > 0, and |kappa| - 1 for kappa < 0.
    if electron_orbital_is_even == magnitude_is_even {
        -magnitude
    } else {
        magnitude
    }
}

struct LeptonPair<'a> {
    electron: &'a DiracWave,
    neutrino: &'a DiracWave,
}

/// Reduced amplitude of the operators of one rank for one pair of lepton waves.
fn transition_amplitude(current: &NuclearCurrent, leptons: &LeptonPair<'_>, rank: i32) -> f64 {
    let (electron, neutrino) = (leptons.electron, leptons.neutrino);
    let sum = |multipoles: &[Multipole], lepton_density: LeptonDensity| -> f64 {
        multipoles
            .iter()
            .filter(|multipole| multipole.operator.total_rank == rank)
            .map(|multipole| {
                let leptonic = lepton_density(electron, neutrino, multipole.operator);
                contact_interaction(&current.radii, multipole, &leptonic)
            })
            .sum()
    };
    let vector = sum(slice::from_ref(&current.charge), DiracWave::even_density)
        + sum(
            slice::from_ref(&current.convection),
            DiracWave::radial_current_density,
        )
        + sum(&current.magnetization, DiracWave::odd_density);
    let axial = sum(&current.spin, DiracWave::even_density)
        + sum(&current.axial_charge, DiracWave::odd_density);
    vector - axial
}

type LeptonDensity = fn(&DiracWave, &DiracWave, SpinAngularOperator) -> Vec<f64>;

/// Overlap of the nucleus and the leptons in one multipole $[C_L \times s_S]^K$.
///
/// The interaction acts at one point, so the multipole expansion of $\delta(\vec r - \vec r')$
/// gives the weight $2L + 1$. The coupling of $L$ and $S$ gives the sign $(-1)^{L + S - K}$.
fn contact_interaction(radii: &[f64], nuclear: &Multipole, leptonic: &[f64]) -> f64 {
    let SpinAngularOperator {
        orbital_rank,
        spin_rank,
        total_rank,
    } = nuclear.operator;
    let has_even_coupling = (orbital_rank + spin_rank - total_rank) % 2 == 0;
    let sign = if has_even_coupling { 1.0 } else { -1.0 };
    let integrand: Vec<f64> = nuclear
        .density
        .iter()
        .zip(leptonic)
        .map(|(n, l)| n * l)
        .collect();
    let overlap = integrate_trapezoid(radii, &integrand).expect("grid has >= 2 points");
    sign * f64::from(2 * orbital_rank + 1) * overlap
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use bspc_atomic::{BareNuclearPotential, UniformSphereNucleus};
    use bspc_nuclear::{NucleonWavefunction, OccupiedOrbital};
    use bspc_types::constants::AXIAL_VECTOR_RATIO;
    use bspc_types::{AtomicNumber, DecayMode};

    use super::reference_values::{REFERENCES, Reference};
    use super::*;

    /// Harmonic-oscillator state without a radial node, or with one node for `n_radial` = 1.
    fn oscillator_state(n_radial: u8, l: u8, two_j: u8, length_fm: f64) -> NucleonWavefunction {
        let r_fm: Vec<f64> = (1..=2000)
            .map(|i| f64::from(i) * 9.0 * length_fm / 2000.0)
            .collect();
        let mut u_grid: Vec<f64> = r_fm
            .iter()
            .map(|r| {
                let x = r / length_fm;
                let polynomial = if n_radial == 0 {
                    1.0
                } else {
                    f64::from(l) + 1.5 - x * x
                };
                x.powi(i32::from(l) + 1) * (-0.5 * x * x).exp() * polynomial
            })
            .collect();
        let density: Vec<f64> = u_grid.iter().map(|u| u * u).collect();
        let norm = integrate_trapezoid(&r_fm, &density).expect("norm").sqrt();
        for u in &mut u_grid {
            *u /= norm;
        }
        NucleonWavefunction {
            n_radial,
            l,
            two_j,
            energy_mev: -8.0,
            r_fm,
            u_grid,
        }
    }

    #[test]
    fn model_needs_a_positive_endpoint_energy_and_a_beta_decay() {
        let transition = |mode| SingleParticleTransition {
            mode,
            initial: oscillator_state(0, 1, 1, 2.6),
            final_state: oscillator_state(1, 0, 1, 2.6),
            ranks: vec![0, 1],
            charge_exchange_energy: 15.0,
            core: NuclearCore::default(),
        };
        let z = AtomicNumber::new(40).expect("z");
        let potential =
            BareNuclearPotential::new(UniformSphereNucleus::new(z, 5.8).expect("nucleus"));
        let build = |mode, w0| SingleParticleShapeModel::build(&transition(mode), &potential, w0);
        assert!(build(DecayMode::BetaMinus, 5.0).is_ok());
        assert!(build(DecayMode::BetaMinus, 1.0).is_err());
        assert!(build(DecayMode::ElectronCapture, 5.0).is_err());
    }

    fn full_orbital(state: NucleonWavefunction) -> OccupiedOrbital {
        OccupiedOrbital {
            state,
            occupation: 1.0,
        }
    }

    fn rank_0_transition(
        initial: NucleonWavefunction,
        final_state: NucleonWavefunction,
        core: NuclearCore,
    ) -> SingleParticleTransition {
        SingleParticleTransition {
            mode: DecayMode::BetaMinus,
            initial,
            final_state,
            ranks: vec![0],
            charge_exchange_energy: 0.0,
            core,
        }
    }

    #[test]
    fn pion_exchange_matches_published_calculations_for_oxygen() {
        // Table IV of Warburton, Towner & Brown, Phys. Rev. C 49, 824 (1994), oscillator waves
        let published = [
            ((1, 0, 1), (0, 1, 1), 1.549),
            ((0, 2, 3), (0, 1, 3), 1.418),
            ((0, 2, 5), (0, 3, 5), 1.226),
            ((0, 2, 3), (1, 1, 3), 1.488),
            ((1, 0, 1), (1, 1, 1), 1.305),
        ];
        // They use g = 13.684 and g_A = 1.261 for the pion coupling, and not the decay constant.
        let published_strength = (13.684_f64 * 138.036 / (1.261 * 938.92)).powi(2) / (8.0 * PI);
        // hbar omega = 13.60 MeV
        let state = |(n, l, two_j)| oscillator_state(n, l, two_j, 1.7463);
        let orbitals: Vec<OccupiedOrbital> = [(0, 0, 1), (0, 1, 3), (0, 1, 1)]
            .map(|orbital| full_orbital(state(orbital)))
            .to_vec();
        for (initial, final_state, expected) in published {
            let oxygen = NuclearCore {
                neutrons: orbitals.clone(),
                protons: orbitals.clone(),
            };
            let transition = rank_0_transition(state(initial), state(final_state), oxygen);
            let enhancement = axial_charge_enhancement(&transition).expect("rank 0") - 1.0;
            let rescaled = 1.0 + enhancement * published_strength / pion_exchange::STRENGTH;
            assert!(
                (rescaled - expected).abs() < 0.003,
                "{initial:?} -> {final_state:?}: {rescaled} instead of {expected}"
            );
        }
    }

    #[test]
    fn pion_exchange_matches_the_direct_sum_over_two_nucleons() {
        // Reference: the two-nucleon operator with explicit spin and isospin matrices between
        // antisymmetric states, integrated over both positions (quasi-Monte
        // Carlo, standard error 0.0004).
        const DIRECT: f64 = 0.0824;
        const EXCHANGE: f64 = 0.0716;
        let core_orbital = || vec![full_orbital(oscillator_state(0, 1, 3, 2.0))];
        let pion_part = |core, mode| {
            let initial = oscillator_state(1, 0, 1, 2.0);
            let mut transition = rank_0_transition(initial, oscillator_state(0, 1, 1, 2.0), core);
            transition.mode = mode;
            let enhancement = axial_charge_enhancement(&transition).expect("rank 0") - 1.0;
            transition.core = NuclearCore::default();
            // The reduced element of the unit operator between j = 1/2 states is sqrt(2).
            let one_nucleon =
                axial_charge_of_rank_0(&transition).abs() / (2.0_f64.sqrt() * AXIAL_VECTOR_RATIO);
            enhancement * one_nucleon / pion_exchange::STRENGTH
        };
        let neutrons = || NuclearCore {
            neutrons: core_orbital(),
            protons: Vec::new(),
        };
        let protons = || NuclearCore {
            neutrons: Vec::new(),
            protons: core_orbital(),
        };
        let close = |value: f64, expected: f64| {
            assert!(
                (value - expected).abs() < 0.001,
                "{value} instead of {expected}"
            );
        };
        close(
            pion_part(neutrons(), DecayMode::BetaMinus),
            EXCHANGE + DIRECT,
        );
        close(
            pion_part(protons(), DecayMode::BetaMinus),
            EXCHANGE - DIRECT,
        );
        // Isospin symmetry: a proton in a proton core is the same as a neutron in a neutron core
        close(pion_part(protons(), DecayMode::BetaPlus), EXCHANGE + DIRECT);
    }

    #[test]
    fn enhancement_needs_an_operator_of_rank_0() {
        let state = || oscillator_state(0, 1, 1, 2.0);
        let mut transition = rank_0_transition(state(), state(), NuclearCore::default());
        transition.ranks = vec![1];
        assert!(axial_charge_enhancement(&transition).is_none());
    }

    impl Reference {
        /// Largest relative error of each rank.
        fn largest_errors(&self) -> [f64; 3] {
            let length = self.radius_fm / 2.2;
            let [initial, final_state] = self
                .orbitals
                .map(|(n, l, two_j)| oscillator_state(n, l, two_j, length));
            let exchange_energy = self.strong_energy - self.w0;
            let sign = if self.mode == DecayMode::BetaMinus {
                1.0
            } else {
                -1.0
            };
            let transition = SingleParticleTransition {
                mode: self.mode,
                initial,
                final_state,
                ranks: vec![0, 1, 2],
                charge_exchange_energy: sign * exchange_energy,
                core: NuclearCore::default(),
            };
            let z = AtomicNumber::new(self.z).expect("z");
            let nucleus = UniformSphereNucleus::new(z, self.radius_fm).expect("nucleus");
            let potential = BareNuclearPotential::new(nucleus);
            let current = NuclearCurrent::new(&transition, self.w0);
            let mut errors = [0.0_f64; 3];
            for (w, expected) in self.values {
                let shape = shape_factor_by_rank(&transition, &current, &potential, w, self.w0)
                    .expect("shape");
                for rank in 0..3 {
                    let error = if expected[rank] == 0.0 {
                        shape[rank].abs()
                    } else {
                        (shape[rank] / expected[rank] - 1.0).abs()
                    };
                    errors[rank] = errors[rank].max(error);
                }
            }
            errors
        }
    }

    #[test]
    fn shape_factor_matches_the_direct_sum_over_all_spins() {
        for reference in &REFERENCES {
            let errors = reference.largest_errors();
            for (error, limit) in errors.into_iter().zip([0.004, 0.0005, 0.0005]) {
                assert!(error < limit, "{:?}: {errors:?}", reference.orbitals);
            }
        }
    }
}
