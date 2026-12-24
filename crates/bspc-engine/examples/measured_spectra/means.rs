//! Mean energies of transitions with a measured shape factor, compared with published values.

use std::fmt::Write as _;
use std::sync::Arc;

use bspc_engine::{PhysicsConfig, SpectrumEngine};
use bspc_ensdf::ReferenceTable;
use bspc_nuclear::ExperimentalShapeRegistry;
use bspc_types::{AtomicNumber, DecayMode, EnergyGrid};
use rayon::prelude::*;

use crate::model::{nuclide, single_branch};

/// Transitions with a mean energy that was measured or evaluated without the registry formula:
/// parent $Z$ and $A$, daughter level (keV), endpoint (keV), mean energy (keV), and source.
const INDEPENDENT_MEANS: [(u8, u16, f64, f64, f64, &str); 3] = [
    (
        43,
        99,
        0.0,
        295.82,
        98.45,
        "Paulsen et al., arXiv:2309.14014: 98.45(20) keV, measured directly",
    ),
    (53, 129, 39.6, 151.2, 37.0, "DDEP: 37(1) keV"),
    (55, 137, 0.0, 1175.63, 284.9, "DDEP"),
];

/// A transition with a measured shape factor and a published mean energy.
pub struct MeasuredMean {
    z: u8,
    a: u16,
    level_kev: f64,
    endpoint_kev: f64,
    mean_kev: f64,
    source: String,
    /// Mean energy (keV) with the `analytical` preset.
    analytical: f64,
    /// Mean energy (keV) with the `standard_dirac` preset.
    dirac: f64,
}

/// Compare the mean energies of the independent values and of the registry entries.
pub fn compare(table: &Arc<ReferenceTable>) -> (Vec<MeasuredMean>, Vec<MeasuredMean>) {
    let calculate = |z: u8, a: u16, level_kev: f64, endpoint_kev: f64, mean_kev: f64, source| {
        let mean = |config: PhysicsConfig| {
            let engine = SpectrumEngine::new(config).with_reference_table(Arc::clone(table));
            let mut ds = single_branch(z, a, level_kev, endpoint_kev);
            // 58Co is the only positron emitter in the registry.
            if z == 27 {
                ds.daughter = nuclide(z - 1, a);
                ds.branches[0].mode = DecayMode::BetaPlus;
            }
            let grid = EnergyGrid::linear_kev(0.0, endpoint_kev, 3).expect("grid");
            let result = engine.compute_dataset(&ds, &grid);
            result.expect("compute spectrum").mean_energy_kev
        };
        MeasuredMean {
            z,
            a,
            level_kev,
            endpoint_kev,
            mean_kev,
            source,
            analytical: mean(PhysicsConfig::analytical()),
            dirac: mean(PhysicsConfig::standard_dirac()),
        }
    };
    let independent = INDEPENDENT_MEANS
        .par_iter()
        .map(|&(z, a, level, endpoint, mean, source)| {
            calculate(z, a, level, endpoint, mean, source.to_string())
        })
        .collect();
    let registry = ExperimentalShapeRegistry::builtin()
        .entries()
        .par_iter()
        .filter_map(|e| {
            let published = e.published_mean?;
            Some(calculate(
                e.parent_z,
                e.parent_a,
                e.daughter_level_kev,
                published.endpoint_kev,
                published.mean_energy_kev,
                e.reference.clone(),
            ))
        })
        .collect();
    (independent, registry)
}

/// Table of calculated and published mean energies.
fn means_table(means: &[MeasuredMean]) -> String {
    let mut md = String::from(
        "| Nuclide | Level | Endpoint | Published ⟨E⟩ | `analytical` | `standard_dirac` | Source |\n\
         |---|---:|---:|---:|---:|---:|---|\n",
    );
    for m in means {
        let percent = |x: f64| 100.0 * (x / m.mean_kev - 1.0);
        let symbol = AtomicNumber::new(m.z).expect("z").symbol();
        let _ = writeln!(
            md,
            "| {symbol}-{} | {:.1} | {:.2} | {:.2} | {:.2} ({:+.2}%) | {:.2} ({:+.2}%) | {} |",
            m.a,
            m.level_kev,
            m.endpoint_kev,
            m.mean_kev,
            m.analytical,
            percent(m.analytical),
            m.dirac,
            percent(m.dirac),
            m.source
        );
    }
    md
}

/// Section of the report about mean energies.
pub fn render((independent, registry): &(Vec<MeasuredMean>, Vec<MeasuredMean>)) -> String {
    let mut md = String::from(
        "## Transitions with a measured shape factor\n\n\
         The built-in registry (`crates/bspc-nuclear/data/shape_factors.json`) holds measured shape \
         factors for non-unique forbidden transitions. All energies are in keV.\n\n\
         ### Mean energies from independent sources\n\n",
    );
    md.push_str(&means_table(independent));
    md.push_str(
        "\nThe ⁹⁹Tc value is a direct measurement, 98.45 ± 0.20 keV, so compare it with \
         `standard_dirac`. For ¹³⁷Cs, the registry entry approximates the measured shape. Above \
         520 keV, where the measurement was made, the shape agrees with BetaShape 2.2 to 0.6% \
         (total variation). The difference in mean energy comes from lower energies.\n\n\
         ### Mean energies calculated from the shape factors\n\n\
         Mougeot (2015) calculated the published values from the same formulas, without the \
         exchange correction. Compare them with `analytical`. This table checks that the formulas \
         were copied correctly, and that the spectrum calculation agrees. It is not a check \
         against a measurement.\n\n",
    );
    md.push_str(&means_table(registry));
    md.push_str(
        "\n### Special cases\n\n\
         - ⁷²Ga (834 keV level), ¹²⁴Sb, ¹⁴⁰La, ¹⁷²Tm, ¹⁸⁷W: not in the table. Mougeot (2015) prints \
         q² + λ₂p² + c, but the printed mean energies follow only without the λ₂p² term. For ¹²⁴Sb \
         the formula gives 909 keV, and 757 keV is printed. `bspc` uses the formulas as printed. \
         The BetaShape 2.2 spectra also agree with the formulas without that term.\n\
         - ¹²⁹I: Mougeot (2015) prints 3.16q² + p², which gives 46 keV. The registry uses \
         3.16²q² + p², which agrees with the DDEP mean energy and with BetaShape 2.2.\n\
         - ¹⁵¹Sm: the registry has a constant, because the measured shape is allowed.\n\
         - ¹⁶⁶Ho: the printed formula is negative at all energies. The registry changes the sign, \
         which does not change the shape.\n\
         - ²⁴¹Pu: not in the registry. The measured shape contains the atomic exchange effect, which \
         `bspc` calculates.\n\
         - ¹⁷⁵Yb and ¹¹⁵ᵐCd: not in the registry, because the formulas change too much outside the \
         measured range. The documentation of `ExperimentalShapeRegistry::builtin` gives the \
         rules.\n",
    );
    md
}
