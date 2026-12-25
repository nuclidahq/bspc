//! Mean energies of transitions with a measured shape factor, compared with published values.

use std::fmt::Write as _;
use std::sync::Arc;

use bspc_engine::{PhysicsConfig, SpectrumEngine};
use bspc_ensdf::ReferenceTable;
use bspc_nuclear::ExperimentalShapeRegistry;
use bspc_types::{AtomicNumber, DecayMode, EnergyGrid};
use rayon::prelude::*;

use crate::transition::{non_unique_branch, nuclide};

/// A transition with a mean energy that was measured or evaluated.
struct PublishedMean {
    parent_z: u8,
    parent_a: u16,
    level_kev: f64,
    endpoint_kev: f64,
    mean_kev: f64,
    source: String,
}

/// Mean energies that were found without the formulas in the registry.
fn independent_means() -> [PublishedMean; 3] {
    [
        PublishedMean {
            parent_z: 43,
            parent_a: 99,
            level_kev: 0.0,
            endpoint_kev: 295.82,
            mean_kev: 98.45,
            source: "Paulsen et al., arXiv:2309.14014: 98.45(20) keV, measured directly".into(),
        },
        PublishedMean {
            parent_z: 53,
            parent_a: 129,
            level_kev: 39.6,
            endpoint_kev: 151.2,
            mean_kev: 37.0,
            source: "DDEP: 37(1) keV".into(),
        },
        PublishedMean {
            parent_z: 55,
            parent_a: 137,
            level_kev: 0.0,
            endpoint_kev: 1175.63,
            mean_kev: 284.9,
            source: "DDEP".into(),
        },
    ]
}

/// Mean energies that Mougeot (2015) calculated from the formulas in the registry.
fn registry_means() -> Vec<PublishedMean> {
    ExperimentalShapeRegistry::builtin()
        .entries()
        .iter()
        .filter_map(|entry| {
            let published = entry.published_mean?;
            Some(PublishedMean {
                parent_z: entry.parent_z,
                parent_a: entry.parent_a,
                level_kev: entry.daughter_level_kev,
                endpoint_kev: published.endpoint_kev,
                mean_kev: published.mean_energy_kev,
                source: entry.reference.clone(),
            })
        })
        .collect()
}

/// A published mean energy with the calculated ones (keV).
struct MeanComparison {
    published: PublishedMean,
    /// With the `analytical` preset.
    analytical_kev: f64,
    /// With the `standard_dirac` preset.
    dirac_kev: f64,
}

impl MeanComparison {
    fn new(published: PublishedMean, radii: &Arc<ReferenceTable>) -> Self {
        let calculate = |config| calculated_mean_kev(&published, config, radii);
        Self {
            analytical_kev: calculate(PhysicsConfig::analytical()),
            dirac_kev: calculate(PhysicsConfig::standard_dirac()),
            published,
        }
    }
}

fn calculated_mean_kev(
    transition: &PublishedMean,
    config: PhysicsConfig,
    radii: &Arc<ReferenceTable>,
) -> f64 {
    let (z, a) = (transition.parent_z, transition.parent_a);
    let parent = nuclide(z, a);
    let mut decay = non_unique_branch(parent, 1, transition.level_kev, transition.endpoint_kev);
    // 58Co is the only positron emitter in the registry.
    if z == 27 {
        decay.daughter = nuclide(z - 1, a);
        decay.branches[0].mode = DecayMode::BetaPlus;
    }
    // The mean energy does not depend on the grid.
    let grid = EnergyGrid::linear_kev(0.0, transition.endpoint_kev, 3).expect("grid");
    let engine = SpectrumEngine::new(config).with_reference_table(Arc::clone(radii));
    let result = engine.compute_dataset(&decay, &grid);
    result.expect("compute spectrum").mean_energy_kev
}

/// Table of calculated and published mean energies.
fn means_table(means: &[MeanComparison]) -> String {
    let mut md = String::from(
        "| Nuclide | Level | Endpoint | Published ⟨E⟩ | `analytical` | `standard_dirac` | Source |\n\
         |---|---:|---:|---:|---:|---:|---|\n",
    );
    for mean in means {
        let published = &mean.published;
        let difference_percent = |kev: f64| 100.0 * (kev / published.mean_kev - 1.0);
        let symbol = AtomicNumber::new(published.parent_z).expect("z").symbol();
        let _ = writeln!(
            md,
            "| {symbol}-{} | {:.1} | {:.2} | {:.2} | {:.2} ({:+.2}%) | {:.2} ({:+.2}%) | {} |",
            published.parent_a,
            published.level_kev,
            published.endpoint_kev,
            published.mean_kev,
            mean.analytical_kev,
            difference_percent(mean.analytical_kev),
            mean.dirac_kev,
            difference_percent(mean.dirac_kev),
            published.source
        );
    }
    md
}

/// Calculated mean energies next to independent values and to those of the registry entries.
pub struct Comparison {
    independent: Vec<MeanComparison>,
    registry: Vec<MeanComparison>,
}

impl Comparison {
    pub fn new(radii: &Arc<ReferenceTable>) -> Self {
        let compare = |published| MeanComparison::new(published, radii);
        Self {
            independent: independent_means().into_par_iter().map(compare).collect(),
            registry: registry_means().into_par_iter().map(compare).collect(),
        }
    }

    /// Section of the report about mean energies.
    pub fn render(&self) -> String {
        let mut md = String::from(
            "## Transitions with a measured shape factor\n\n\
         The built-in registry (`crates/bspc-nuclear/data/shape_factors.json`) holds measured shape \
         factors for non-unique forbidden transitions. All energies are in keV.\n\n\
         ### Mean energies from independent sources\n\n",
        );
        md.push_str(&means_table(&self.independent));
        md.push_str(
            "\nThe ⁹⁹Tc value is a direct measurement, 98.45 ± 0.20 keV, so compare it with \
         `standard_dirac`. For ¹³⁷Cs, the registry entry approximates the measured shape. Above \
         520 keV, where the measurement was made, the shape agrees with BetaShape 2.2 to 0.6% \
         (total variation). The difference in mean energy comes from lower energies.\n\n\
         ### Mean energies calculated from the shape factors\n\n\
         Mougeot (2015) calculated the published values from the same formulas, without the \
         exchange and overlap corrections. Compare them with `analytical`, where only the overlap \
         correction is on. It lowers a mean energy by less than 0.1 keV. This table checks that the formulas \
         were copied correctly, and that the spectrum calculation agrees. It is not a check \
         against a measurement.\n\n",
        );
        md.push_str(&means_table(&self.registry));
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
}
