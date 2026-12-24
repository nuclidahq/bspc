//! Compares the one-nucleon model of first-forbidden decays with measured shape factors.
//!
//! The model uses the spins of the levels, the endpoint and the nuclear size. It uses no measured
//! shape factor and no half-life, so this is a prediction for every decay in the table.
//!
//! Usage:
//!   cargo run --release -p bspc-engine --example first_forbidden_shapes            (prints)
//!   cargo run --release -p bspc-engine --example first_forbidden_shapes -- --write

use std::cmp::Ordering;
use std::fmt::Write as _;
use std::path::Path;

use bspc_atomic::{MoliereScreenedPotential, UniformSphereNucleus};
use bspc_ensdf::elton_rms_radius_fm;
use bspc_nuclear::{
    ExperimentalShapeRegistry, NuclearLevel, NuclearMatrixElementProvider, SingleParticleTransition,
};
use bspc_physics::{
    ShapeFactorModel, SingleParticleShapeModel, TransitionContext, axial_charge_enhancement,
};
use bspc_types::Parity::{Negative, Positive};
use bspc_types::constants::{fm_to_natural, kev_to_total_w};
use bspc_types::{
    AtomicNumber, DecayMode, MassNumber, Nuclide, Parity, SpinParity, TransitionClass,
};

/// Energies in the measured range at which the shape factors are compared.
const POINTS: usize = 61;

/// A shape factor that is measured to less than this part of the endpoint energy would divide by
/// very small numbers near the endpoint.
const HIGHEST_FRACTION_OF_ENDPOINT: f64 = 0.98;

/// Range that is compared when the measurement gives none (¹⁵¹Sm).
const DEFAULT_RANGE_KEV: [f64; 2] = [5.0, 70.0];

/// A $\beta^-$ branch with a measured shape factor. Spins are from ENSDF (IAEA LiveChart).
struct Branch {
    name: &'static str,
    z: u8,
    a: u16,
    level_kev: f64,
    endpoint_kev: f64,
    /// Doubled spin and parity of the parent and the daughter level.
    spins: [(u16, Parity); 2],
}

const fn branch(
    name: &'static str,
    (z, a): (u8, u16),
    level_kev: f64,
    endpoint_kev: f64,
    parent: (u16, Parity),
    daughter: (u16, Parity),
) -> Branch {
    Branch {
        name,
        z,
        a,
        level_kev,
        endpoint_kev,
        spins: [parent, daughter],
    }
}

/// All measured first-forbidden non-unique branches in the registry that one nucleon can describe.
const BRANCHES: [Branch; 25] = [
    branch("⁹¹Y", (39, 91), 1204.8, 339.0, (1, Negative), (1, Positive)),
    branch(
        "⁹⁹Mo",
        (42, 99),
        142.7,
        1214.0,
        (1, Positive),
        (1, Negative),
    ),
    branch("⁹⁹Mo", (42, 99), 509.1, 848.0, (1, Positive), (3, Negative)),
    branch(
        "¹¹¹Ag",
        (47, 111),
        0.0,
        1036.8,
        (1, Negative),
        (1, Positive),
    ),
    branch(
        "¹¹¹Ag",
        (47, 111),
        342.1,
        694.7,
        (1, Negative),
        (3, Positive),
    ),
    branch(
        "¹³⁹Ba",
        (56, 139),
        165.9,
        2151.0,
        (7, Negative),
        (5, Positive),
    ),
    branch("¹⁴¹Ce", (58, 141), 0.0, 580.4, (7, Negative), (5, Positive)),
    branch(
        "¹⁴¹Ce",
        (58, 141),
        145.4,
        435.0,
        (7, Negative),
        (7, Positive),
    ),
    branch("¹⁴³Pr", (59, 143), 0.0, 934.1, (7, Positive), (7, Negative)),
    branch("¹⁴⁴Ce", (58, 144), 0.0, 318.7, (0, Positive), (0, Negative)),
    branch(
        "¹⁴⁴Pr",
        (59, 144),
        0.0,
        2997.4,
        (0, Negative),
        (0, Positive),
    ),
    branch(
        "¹⁴⁷Nd",
        (60, 147),
        91.1,
        805.0,
        (5, Negative),
        (5, Positive),
    ),
    branch(
        "¹⁴⁷Nd",
        (60, 147),
        531.0,
        364.0,
        (5, Negative),
        (5, Positive),
    ),
    branch("¹⁵¹Sm", (62, 151), 0.0, 76.4, (5, Negative), (5, Positive)),
    branch(
        "¹⁶⁶Ho",
        (67, 166),
        0.0,
        1854.5,
        (0, Negative),
        (0, Positive),
    ),
    branch("¹⁷⁰Tm", (69, 170), 0.0, 968.0, (2, Negative), (0, Positive)),
    branch("¹⁸⁵W", (74, 185), 0.0, 433.0, (3, Negative), (5, Positive)),
    branch("¹⁸⁷W", (74, 187), 0.0, 1312.0, (3, Negative), (5, Positive)),
    branch(
        "¹⁸⁶Re",
        (75, 186),
        0.0,
        1069.5,
        (2, Negative),
        (0, Positive),
    ),
    branch(
        "¹⁸⁸Re",
        (75, 188),
        0.0,
        2120.4,
        (2, Negative),
        (0, Positive),
    ),
    branch("¹⁹⁹Au", (79, 199), 0.0, 452.0, (3, Positive), (1, Negative)),
    branch(
        "²⁰⁶Tl",
        (81, 206),
        0.0,
        1532.4,
        (0, Negative),
        (0, Positive),
    ),
    branch(
        "²⁰⁷Tl",
        (81, 207),
        0.0,
        1418.0,
        (1, Positive),
        (1, Negative),
    ),
    branch("²⁰⁹Pb", (82, 209), 0.0, 644.0, (9, Positive), (9, Negative)),
    branch(
        "²¹⁰Bi",
        (83, 210),
        0.0,
        1162.0,
        (2, Negative),
        (0, Positive),
    ),
];

impl Branch {
    fn level(&self, z: u8, (two_j, parity): (u16, Parity)) -> NuclearLevel {
        let z = AtomicNumber::new(z).expect("valid Z");
        let a = MassNumber::new(self.a).expect("valid A");
        NuclearLevel {
            nuclide: Nuclide::new(z, a).expect("valid nuclide"),
            spin_parity: SpinParity::new(two_j, parity),
        }
    }

    fn compare(&self, measured_shapes: &ExperimentalShapeRegistry) -> Comparison {
        let [parent_spin, daughter_spin] = self.spins;
        let parent = self.level(self.z, parent_spin);
        let daughter = self.level(self.z + 1, daughter_spin);
        let transition =
            SingleParticleTransition::between(parent, daughter).expect("one-nucleon transition");

        let measured = measured_shapes
            .lookup(parent.nuclide, self.level_kev)
            .expect("measured shape factor");
        let [low, high] = measured
            .measured_range_kev
            .map_or(DEFAULT_RANGE_KEV, <[f64; 2]>::from);
        let high = high.min(self.endpoint_kev * HIGHEST_FRACTION_OF_ENDPOINT);
        let energies_kev: Vec<f64> = (0..POINTS)
            .map(|i| low + (high - low) * i as f64 / (POINTS - 1) as f64)
            .collect();

        let nuclide = daughter.nuclide;
        let radius_fm = elton_rms_radius_fm(nuclide.a()) * (5.0_f64 / 3.0).sqrt();
        let nucleus = UniformSphereNucleus::new(nuclide.z(), radius_fm).expect("nucleus");
        let potential = MoliereScreenedPotential::new(nucleus);
        let context = TransitionContext {
            z_daughter: nuclide.z(),
            mass_number: nuclide.a(),
            mode: DecayMode::BetaMinus,
            transition_class: TransitionClass::NonUniqueForbidden(1),
            w0: kev_to_total_w(self.endpoint_kev),
            nuclear_radius_nat: fm_to_natural(radius_fm),
        };
        let model = SingleParticleShapeModel::build(&transition, &potential, context.w0)
            .expect("shape factor");
        let shape = |c: &dyn Fn(f64) -> f64| Shape::new(&energies_kev, |e| c(kev_to_total_w(e)));
        let z_signed = f64::from(nuclide.z().value());
        let radius = context.nuclear_radius_nat;
        Comparison {
            orbitals: transition.describe_orbitals(),
            pion_enhancement: axial_charge_enhancement(&transition),
            calculated: shape(&|w| model.evaluate(&context, w, &|_| 1.0)),
            measured: shape(&|w| {
                let parameters = &measured.param;
                parameters.evaluate(z_signed, radius, w, context.w0, &|_| 1.0)
            }),
            flat: shape(&|_| 1.0),
        }
    }
}

/// Shape factor in the measured range, divided by its mean.
struct Shape {
    values: Vec<f64>,
    slope_per_mev: f64,
}

impl Shape {
    fn new(energies_kev: &[f64], shape_factor: impl Fn(f64) -> f64) -> Self {
        let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
        let mut values: Vec<f64> = energies_kev.iter().map(|&e| shape_factor(e)).collect();
        let mean_value = mean(&values);
        for value in &mut values {
            *value /= mean_value;
        }

        let mean_energy = mean(energies_kev);
        let offsets = energies_kev.iter().map(|e| e - mean_energy);
        let covariance: f64 = offsets
            .clone()
            .zip(&values)
            .map(|(x, y)| x * (y - 1.0))
            .sum();
        let variance: f64 = offsets.map(|x| x * x).sum();
        Self {
            values,
            slope_per_mev: 1000.0 * covariance / variance,
        }
    }

    /// Largest difference from the `measured` shape in percent.
    fn largest_difference(&self, measured: &Self) -> f64 {
        let ratios = self.values.iter().zip(&measured.values).map(|(c, m)| c / m);
        100.0 * ratios.map(|ratio| (ratio - 1.0).abs()).fold(0.0, f64::max)
    }
}

struct Comparison {
    orbitals: String,
    /// Factor for the axial charge from the exchange of pions, for decays with rank 0.
    pion_enhancement: Option<f64>,
    calculated: Shape,
    measured: Shape,
    /// $C(W) = 1$, which `bspc` uses by default when there is no measurement.
    flat: Shape,
}

impl Comparison {
    /// `Less` when the model is nearer to the measurement than the flat shape. Differences are
    /// compared as printed, so that the count agrees with the table.
    fn model_against_flat(&self) -> Ordering {
        let printed =
            |shape: &Shape| (10.0 * shape.largest_difference(&self.measured)).round() as i64;
        printed(&self.calculated).cmp(&printed(&self.flat))
    }
}

fn report(comparisons: &[(&Branch, Comparison)]) -> String {
    let count = |order: Ordering| {
        let has_order = |(_, c): &&(&Branch, Comparison)| c.model_against_flat() == order;
        comparisons.iter().filter(has_order).count()
    };
    let (better, equal) = (count(Ordering::Less), count(Ordering::Equal));

    let mut text = String::from(
        "# First-forbidden decays: one-nucleon model against measured shapes\n\n\
         Generated by `crates/bspc-engine/examples/first_forbidden_shapes.rs`. Do not edit by \
         hand.\n\n\
         The model calculates the shape factor from the weak interaction, the Dirac waves of the \
         electron, one nucleon that changes its orbital, and the exchange of pions with the other \
         nucleons. The measured spins of the two levels select the orbitals. **No measured shape \
         factor and no half-life is an input**, and no parameter was adjusted.\n\n",
    );
    let _ = writeln!(
        text,
        "**Result:** the model is nearer to the measurement than a flat shape in {better} of {} \
         decays, equal in {equal}, and worse in {}. It is therefore off in all presets \
         (`use_woods_saxon_fallback`).\n",
        comparisons.len(),
        comparisons.len() - better - equal,
    );
    text.push_str(
        "Slopes are in 1/MeV. The last two columns give the largest difference from the measured \
         shape in the measured energy range, after normalization. The first number of an orbital \
         counts the radial nodes from 0, so `2p1/2` is often written 3p1/2.\n\n\
         | Decay | Level (keV) | Orbitals (n → p) | Pion factor | Slope, model | Slope, measured | Model | \
         Flat shape |\n|---|---:|---|---:|---:|---:|---:|---:|\n",
    );
    for (branch, c) in comparisons {
        let _ = writeln!(
            text,
            "| {} | {} | {} | {} | {:.3} | {:.3} | {:.1}% | {:.1}% |",
            branch.name,
            branch.level_kev,
            c.orbitals,
            c.pion_enhancement
                .map_or_else(String::new, |factor| format!("{factor:.2}")),
            c.calculated.slope_per_mev,
            c.measured.slope_per_mev,
            c.calculated.largest_difference(&c.measured),
            c.flat.largest_difference(&c.measured),
        );
    }
    text.push_str(NOTES);
    text
}

const NOTES: &str = "
## What is verified

A separate program adds the weak Hamiltonian directly for all spin directions of the four \
particles, without a multipole expansion. The model agrees with it to better than 0.4% for \
operators of rank 0, 1 and 2, for electrons and positrons, at Z = 40 and Z = 83 (unit test \
`shape_factor_matches_the_direct_sum_over_all_spins`). The differences in the table thus come from \
the nuclear structure or from the measurements, and not from the lepton part.

## Exchange of pions

A nucleon that decays can exchange a pion with the other nucleons. This increases the axial charge \
by the pion factor in the table. Chiral symmetry gives the strength from the mass and the decay \
constant of the pion, so it was not adjusted. With the constants of Warburton, Towner and Brown \
(Phys. Rev. C 49, 824 (1994)), the calculation agrees with their results for five transitions near \
¹⁶O to 0.003. A direct sum over two nucleons confirms the term for unequal numbers of neutrons and \
protons.

In ²⁰⁶Tl the axial charge of one nucleon almost cancels the Coulomb term, so the shape is very \
sensitive to this factor.

## What is missing

- **Heavier mesons.** The model has only the exchange of pions. Heavier mesons add to it: a \
published theory gives an increase of 58% to 70% for the axial charge near A = 132 (Warburton and \
Towner, Phys. Lett. B 294, 1 (1992)).
- **Configuration mixing.** The nuclear states are mixtures of orbitals. In ²¹⁰Bi the terms of one \
configuration cancel, and the model fails completely.
- **Deformation** of nuclei between about A = 150 and A = 190, for example ¹⁵¹Sm, ¹⁶⁶Ho and ¹⁸⁵W.

Most of the measurements are from 1960 to 1980. Their references are in \
`crates/bspc-nuclear/data/shape_factors.json`.
";

fn main() {
    let measured_shapes = ExperimentalShapeRegistry::builtin();
    let comparisons: Vec<(&Branch, Comparison)> = BRANCHES
        .iter()
        .map(|branch| (branch, branch.compare(&measured_shapes)))
        .collect();
    let text = report(&comparisons);
    println!("{text}");
    if std::env::args().any(|argument| argument == "--write") {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/FIRST_FORBIDDEN.md");
        std::fs::write(&path, text).expect("write FIRST_FORBIDDEN.md");
    }
}
