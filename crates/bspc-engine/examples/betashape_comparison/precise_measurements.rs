//! Decays with a recent precise measurement: distance of both codes from the measured spectrum.

use std::fmt::Write as _;
use std::fs;
use std::ops::RangeInclusive;
use std::path::Path;

use bspc_engine::SpectrumEngine;
use bspc_physics::point_fermi_f0;
use bspc_types::EnergyGrid;
use bspc_types::constants::kev_to_total_w;

use crate::livechart::{LiveChartFile, Reference};
use crate::{Deviation, compare};

/// A recent precise measurement of a beta spectrum.
struct Measurement {
    /// Name of the `LiveChart` file.
    file: &'static str,
    /// Energy range of the measurement in keV.
    range_kev: RangeInclusive<f64>,
    source: &'static str,
    /// Measured spectrum as the authors publish it, if it does not need a calculation by `bspc`.
    published_density: Option<fn(f64) -> f64>,
}

const MEASUREMENTS: [Measurement; 3] = [
    Measurement {
        file: "210bi",
        range_kev: 120.0..=1150.0,
        source: "[Alekseev et al. 2020](https://arxiv.org/abs/2005.08481)",
        published_density: Some(bi210_density),
    },
    Measurement {
        file: "99tc",
        range_kev: 0.5..=290.0,
        source: "[Paulsen et al. 2024](https://arxiv.org/abs/2309.14014)",
        published_density: None,
    },
    Measurement {
        file: "144pr",
        range_kev: 250.0..=2950.0,
        source: "[Derbin et al. 2025](https://arxiv.org/abs/2506.03716)",
        published_density: None,
    },
];

/// Measured ²¹⁰Bi spectrum, not normalized (Alekseev et al. 2020, equations 2, 3, and 6).
///
/// The authors fitted this shape factor with the Fermi function of a point nucleus and no other
/// correction, so that the formula alone gives the measured spectrum.
fn bi210_density(kinetic_kev: f64) -> f64 {
    const ENDPOINT_KEV: f64 = 1162.0;
    const DAUGHTER_Z: f64 = 84.0;
    // The radius only scales the Fermi function of a point nucleus. The shape does not depend on it.
    const ANY_RADIUS: f64 = 0.02;
    let w = kev_to_total_w(kinetic_kev);
    let p = (w * w - 1.0).sqrt();
    let q = kev_to_total_w(ENDPOINT_KEV) - w;
    let shape_factor = 1.0 - 0.4523 * w + 0.0560 * w * w;
    p * w * q * q * point_fermi_f0(DAUGHTER_Z, ANY_RADIUS, w) * shape_factor
}

/// Distances from one measured spectrum.
pub struct MeasuredComparison {
    nuclide: String,
    range_kev: RangeInclusive<f64>,
    source: &'static str,
    betashape: Deviation,
    /// `None` when `bspc` uses the measured shape factor as input and there is no other check.
    bspc: Option<Deviation>,
}

impl MeasuredComparison {
    fn new(measurement: &Measurement, golden: &Path, bspc: &SpectrumEngine) -> Self {
        let path = golden
            .join("livechart")
            .join(format!("{}.json", measurement.file));
        let text = fs::read_to_string(path).expect("read livechart");
        let file: LiveChartFile = serde_json::from_str(&text).expect("parse livechart");
        let (decay, complete_spectrum) = file.beta_minus();
        let betashape = within(&complete_spectrum, &measurement.range_kev);
        let energy_kev = &betashape.energy_kev;
        let grid = EnergyGrid::from_vec(energy_kev.clone()).expect("reference grid");
        let calculated = bspc
            .compute_dataset(&decay, &grid)
            .expect("compute spectrum")
            .total_beta_pdf;
        let published: Option<Vec<f64>> = measurement
            .published_density
            .map(|density| energy_kev.iter().map(|&e| density(e)).collect());
        let measured = published.as_ref().unwrap_or(&calculated);
        Self {
            nuclide: file.nuclide,
            range_kev: measurement.range_kev.clone(),
            source: measurement.source,
            betashape: compare(energy_kev, &betashape.density, measured),
            bspc: published
                .as_ref()
                .map(|published| compare(energy_kev, &calculated, published)),
        }
    }
}

/// Part of `spectrum` in an energy range.
fn within(spectrum: &Reference, range_kev: &RangeInclusive<f64>) -> Reference {
    let points = spectrum.energy_kev.iter().zip(&spectrum.density);
    let (energy_kev, density) = points.filter(|(e, _)| range_kev.contains(e)).unzip();
    Reference {
        energy_kev,
        density,
    }
}

/// Compare both codes with every measurement.
pub fn compare_all(golden: &Path, bspc: &SpectrumEngine) -> Vec<MeasuredComparison> {
    MEASUREMENTS
        .iter()
        .map(|measurement| MeasuredComparison::new(measurement, golden, bspc))
        .collect()
}

/// Section of the comparison document about precise measurements.
pub fn render(comparisons: &[MeasuredComparison]) -> String {
    let mut md = String::from(
        "\n## Distance from recent precise measurements\n\n\
         Agreement between two codes does not show which one is correct. For these decays, there is a \
         recent precise measurement of the shape. The table gives the distance from the measured \
         spectrum in the measured energy range.\n\n\
         | Decay | Range (keV) | BetaShape 2.2: TV % | Δ⟨E⟩ % | `bspc`: TV % | Δ⟨E⟩ % | Measurement |\n\
         |---|---:|---:|---:|---:|---:|---|\n",
    );
    let columns = |d: &Deviation| format!("{:.2} | {:+.2}", d.tv, d.mean);
    for c in comparisons {
        let bspc = c
            .bspc
            .as_ref()
            .map_or_else(|| "input | input".to_string(), columns);
        let _ = writeln!(
            md,
            "| {} | {}–{} | {} | {bspc} | {} |",
            c.nuclide,
            c.range_kev.start(),
            c.range_kev.end(),
            columns(&c.betashape),
            c.source,
        );
    }
    md.push_str(
        "\nFor ²¹⁰Pb and ²⁴¹Pu, [MEASURED.md](MEASURED.md) fits both codes directly to the measured \
         counts.\n\n- **input**: `bspc` uses the measured shape factor, and its own spectrum is the reference. \
         Thus this row says nothing about the accuracy of `bspc`. It shows how far the shape factor in \
         BetaShape 2.2 is from the measurement.\n\
         - **Bi-210**: the authors fitted their data two times. One formula gives the complete measured \
         spectrum, and it is the reference here. `bspc` uses the other one, a shape factor for a \
         calculation with all corrections. The row tests these corrections. It is not a prediction, \
         because both formulas come from the same data.\n\
         - The Pr-144 measurement is newer than BetaShape 2.2.\n\
         - For Tc-99, the authors also measured the mean energy directly. See \
         [MEASURED.md](MEASURED.md).\n",
    );
    md
}
