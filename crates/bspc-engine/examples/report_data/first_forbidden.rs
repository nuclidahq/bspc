//! Shape factors of the one-nucleon model and of the measurements, for some first-forbidden decays.

use bspc_atomic::{MoliereScreenedPotential, UniformSphereNucleus};
use bspc_ensdf::elton_rms_radius_fm;
use bspc_nuclear::{
    ExperimentalShapeRegistry, NuclearLevel, NuclearMatrixElementProvider, SingleParticleTransition,
};
use bspc_physics::{ShapeFactorModel, SingleParticleShapeModel, TransitionContext};
use bspc_types::Parity::{Negative, Positive};
use bspc_types::constants::{fm_to_natural, kev_to_total_w};
use bspc_types::{DecayMode, Parity, SpinParity, TransitionClass};
use rayon::prelude::*;
use serde_json::{Value, json};

use crate::transition::nuclide;

/// Doubled spin and parity of a nuclear level.
type Level = (u16, Parity);

/// Decay, parent charge, mass, endpoint (keV), and the levels of the parent and the daughter.
const DECAYS: [(&str, u8, u16, f64, Level, Level); 6] = [
    ("141Ce", 58, 141, 580.4, (7, Negative), (5, Positive)),
    ("199Au", 79, 199, 452.0, (3, Positive), (1, Negative)),
    ("206Tl", 81, 206, 1532.4, (0, Negative), (0, Positive)),
    ("209Pb", 82, 209, 644.0, (9, Positive), (9, Negative)),
    ("144Pr", 59, 144, 2997.4, (0, Negative), (0, Positive)),
    ("210Bi", 83, 210, 1162.0, (2, Negative), (0, Positive)),
];
const POINTS: u32 = 80;

pub fn calculate() -> Vec<Value> {
    let measured_shapes = ExperimentalShapeRegistry::builtin();
    let compare = |&(name, z, a, endpoint_kev, parent, daughter): &_| {
        let level = |z, (two_j, parity): Level| NuclearLevel {
            nuclide: nuclide(z, a),
            spin_parity: SpinParity::new(two_j, parity),
        };
        let (parent, daughter) = (level(z, parent), level(z + 1, daughter));
        let transition = SingleParticleTransition::between(parent, daughter).expect("transition");
        let measured = measured_shapes.lookup(parent.nuclide, 0.0).expect("shape");

        let daughter = daughter.nuclide;
        let radius_fm = elton_rms_radius_fm(daughter.a()) * (5.0_f64 / 3.0).sqrt();
        let nucleus = UniformSphereNucleus::new(daughter.z(), radius_fm).expect("nucleus");
        let potential = MoliereScreenedPotential::new(nucleus);
        let context = TransitionContext {
            z_daughter: daughter.z(),
            mass_number: daughter.a(),
            mode: DecayMode::BetaMinus,
            transition_class: TransitionClass::NonUniqueForbidden(1),
            w0: kev_to_total_w(endpoint_kev),
            nuclear_radius_nat: fm_to_natural(radius_fm),
        };
        let model = SingleParticleShapeModel::build(&transition, &potential, context.w0);
        let model = model.expect("shape factor");
        let energies: Vec<f64> = (0..POINTS)
            .map(|i| endpoint_kev * (f64::from(i) + 0.5) / f64::from(POINTS))
            .collect();
        let values = |shape: &dyn Fn(f64) -> f64| -> Vec<f64> {
            energies.iter().map(|&e| shape(kev_to_total_w(e))).collect()
        };
        let z_signed = f64::from(daughter.z().value());
        let radius = context.nuclear_radius_nat;
        json!({
            "decay": name,
            "energy_kev": energies,
            "measured_range_kev": measured.measured_range_kev.map(<[f64; 2]>::from),
            "orbitals": transition.describe_orbitals(),
            "model": values(&|w| model.evaluate(&context, w, &|_| 1.0)),
            "measured": values(&|w| {
                measured.param.evaluate(z_signed, radius, w, context.w0, &|_| 1.0)
            }),
        })
    };
    DECAYS.par_iter().map(compare).collect()
}
