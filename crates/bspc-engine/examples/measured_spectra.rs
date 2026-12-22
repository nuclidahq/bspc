//! Comparison of `bspc` with **measured** beta spectra.
//!
//! 1. `210Pb`, measured from 0 keV with a cryogenic micro-calorimeter (Zhang et al., open data
//!    under CC BY 4.0). The calculated spectrum is folded with the detector resolution and fitted
//!    to the measured counts.
//! 2. Measured shape factors from the literature, compared with the built-in shape registry.
//!
//! ```bash
//! # Fail when the 210Pb result is worse than the limits below
//! cargo run --release -p bspc-engine --example measured_spectra -- --check
//! # Rewrite docs/MEASURED.md
//! cargo run --release -p bspc-engine --example measured_spectra -- --write
//! ```

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use bspc_engine::{ExchangeKind, LeptonSolverKind, PhysicsConfig, RadiativeKind, SpectrumEngine};
use bspc_ensdf::{
    BranchContinuation, DecayBranch, DecayDataset, NormalizationRecord, ParentRecord,
    ReferenceTable,
};
use bspc_nuclear::{NuclearMatrixElementProvider, ShapeFactorEntry, ShapeFactorParam};
use bspc_physics::analytical_lambda_k;
use bspc_types::constants::kev_to_total_w;
use bspc_types::{
    AtomicNumber, DecayMode, EnergyGrid, MassNumber, Nuclide, TransitionClass, Uncertain,
};
use rayon::prelude::*;
use serde::Deserialize;

/// Energy of the `210Bi` level (keV). The detector adds it to the energy of each beta particle.
const PB210_LEVEL: f64 = 46.539;
/// Endpoint of the branch to that level (keV), measured in the same experiment: 16.80(20) keV.
const PB210_ENDPOINT: f64 = 16.80;
/// Standard deviation of the detector resolution (keV): 142 eV full width at half maximum.
const PB210_SIGMA: f64 = 0.142 / 2.354_82;
/// Largest accepted chi-square of the DHFS model (193 points; the published model gives 215).
const CHI2_LIMIT: f64 = 250.0;
/// Largest accepted difference from the published exchange correction (percentage points).
const EXCHANGE_LIMIT: f64 = 0.3;
/// Energies (keV) at which the exchange correction is compared.
const EXCHANGE_AT: [f64; 7] = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0];
/// Reduced Compton wavelength of the electron (fm).
const COMPTON_FM: f64 = 386.159;
/// Step of the endpoint scan (keV).
const SCAN_STEP: f64 = 0.1;
/// Step of the calculated spectrum before it is folded with the resolution (keV).
const FINE_STEP: f64 = 0.01;

#[derive(Debug, Deserialize)]
struct Pb210Data {
    energy_kev: Vec<f64>,
    counts: Vec<f64>,
    error_counts: Vec<f64>,
    components: BTreeMap<String, Vec<f64>>,
    exchange_energy_kev: Vec<f64>,
    exchange_percent: Vec<f64>,
}

/// Measured counts after subtraction of the published background components.
struct Point {
    beta_kev: f64,
    signal: f64,
    error: f64,
    published_fit: f64,
}

/// Result of a fit of the scale to the measured counts.
#[derive(Debug, Clone, Copy)]
struct Fit {
    chi2: f64,
    /// Chi-square of the points below 1 keV, where atomic exchange is strongest.
    chi2_low: f64,
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn trapz(xs: &[f64], ys: &[f64]) -> f64 {
    xs.windows(2)
        .zip(ys.windows(2))
        .map(|(x, y)| (x[1] - x[0]) * f64::midpoint(y[0], y[1]))
        .sum()
}

fn nuclide(z: u8, a: u16) -> Nuclide {
    let mass = MassNumber::new(a).expect("mass number");
    Nuclide::new(AtomicNumber::new(z).expect("atomic number"), mass).expect("nuclide")
}

/// A dataset with one first-, second-, or third-forbidden non-unique electron branch.
fn single_branch(z: u8, a: u16, level_kev: f64, endpoint_kev: f64, order: u8) -> DecayDataset {
    DecayDataset {
        dsid: "measured".to_string(),
        daughter: nuclide(z + 1, a),
        parent: ParentRecord {
            nuclide: nuclide(z, a),
            level_energy_kev: Uncertain::exact(0.0),
            energy_offset: None,
            spin_parities: Vec::new(),
            half_life_sec: None,
            q_value_kev: None,
        },
        normalization: NormalizationRecord::default(),
        branches: vec![DecayBranch {
            mode: DecayMode::BetaMinus,
            daughter_level_kev: Uncertain::exact(level_kev),
            daughter_level_offset: None,
            daughter_spin_parities: Vec::new(),
            endpoint_kev: Some(Uncertain::exact(endpoint_kev)),
            intensity_percent: Some(Uncertain::exact(100.0)),
            log_ft: None,
            transition_class: TransitionClass::NonUniqueForbidden(order),
            ensdf_uniqueness: None,
            continuation: BranchContinuation::default(),
            diagnostics: Vec::new(),
        }],
    }
}

/// Density of a single-branch dataset and its phase-space integral.
fn density(engine: &SpectrumEngine, ds: &DecayDataset, grid: &[f64]) -> (Vec<f64>, f64) {
    let grid = EnergyGrid::from_vec(grid.to_vec()).expect("grid");
    let result = engine.compute_dataset(ds, &grid).expect("compute spectrum");
    let f = result.branches[0].spectrum.phase_space_f;
    (result.total_beta_pdf, f)
}

/// Fold a density, tabulated from 0 in steps of [`FINE_STEP`], with the detector resolution.
fn fold(fine: &[f64], at_kev: f64) -> f64 {
    let sum: f64 = fine
        .iter()
        .enumerate()
        .map(|(i, y)| {
            // The first point is the lower limit of the integral: trapezoid weight one half.
            let weight = if i == 0 { 0.5 } else { 1.0 };
            let pull = (at_kev - i as f64 * FINE_STEP) / PB210_SIGMA;
            weight * y * (-0.5 * pull * pull).exp()
        })
        .sum();
    sum * FINE_STEP / (PB210_SIGMA * (2.0 * std::f64::consts::PI).sqrt())
}

/// Weighted least-squares fit of `scale * model` to the measured signal.
fn fit_scale(points: &[Point], model: &[f64]) -> Fit {
    let sum = |f: &dyn Fn(&Point, f64) -> f64| -> f64 {
        points
            .iter()
            .zip(model)
            .map(|(p, &m)| f(p, m) / p.error.powi(2))
            .sum()
    };
    let scale = sum(&|p, m| p.signal * m) / sum(&|_, m| m * m);
    let chi2 = |low: bool| {
        points
            .iter()
            .zip(model)
            .filter(|(p, _)| !low || p.beta_kev < 1.0)
            .map(|(p, m)| ((p.signal - scale * m) / p.error).powi(2))
            .sum()
    };
    Fit {
        chi2: chi2(false),
        chi2_low: chi2(true),
    }
}

fn pb210_points(data: &Pb210Data) -> Vec<Point> {
    let published = &data.components["Pb210_ES"];
    (0..data.energy_kev.len())
        .map(|i| {
            let background: f64 = data
                .components
                .iter()
                .filter(|(name, _)| *name != "Pb210_ES")
                .map(|(_, v)| v[i])
                .sum();
            Point {
                beta_kev: data.energy_kev[i] - PB210_LEVEL,
                signal: data.counts[i] - background,
                error: data.error_counts[i],
                published_fit: published[i],
            }
        })
        // Below 0 keV there is only the tail of the detector response, which is not a Gaussian.
        // The authors leave out 58.5 to 60.5 keV, where the 241Am calibration peak is.
        .filter(|p| {
            let e = p.beta_kev + PB210_LEVEL;
            p.beta_kev > 0.0 && p.beta_kev < 17.5 && !(58.5..=60.5).contains(&e)
        })
        .collect()
}

/// One calculated `210Pb` spectrum.
struct Pb210Row {
    name: &'static str,
    fit: Fit,
    /// Endpoint with the smallest chi-square and its statistical error (keV).
    best_endpoint: (f64, f64),
    /// Exchange correction (percent) at [`EXCHANGE_AT`].
    exchange: Vec<f64>,
}

/// Endpoint number `i` of the scan (keV).
fn scan_kev(i: u32) -> f64 {
    15.3 + SCAN_STEP * f64::from(i)
}

fn compare_pb210(points: &[Point], table: &Arc<ReferenceTable>) -> Vec<Pb210Row> {
    let engine = |lepton_solver, atomic_exchange| {
        SpectrumEngine::new(PhysicsConfig {
            lepton_solver,
            atomic_exchange,
            // The detector also absorbs the photons, so this correction does not apply.
            radiative: RadiativeKind::None,
            ..PhysicsConfig::standard_dirac()
        })
        .with_reference_table(Arc::clone(table))
    };
    let dataset = |e0: f64| single_branch(82, 210, PB210_LEVEL, e0, 1);
    let fine: Vec<f64> = (0..=1750).map(|i| f64::from(i) * FINE_STEP).collect();
    [
        (
            "DHFS, no exchange",
            LeptonSolverKind::DiracDhfs,
            ExchangeKind::None,
        ),
        (
            "Molière, Mougeot exchange (`standard_dirac`)",
            LeptonSolverKind::DiracMoliere,
            ExchangeKind::Mougeot,
        ),
        (
            "Molière, Löwdin exchange (`high_precision`)",
            LeptonSolverKind::DiracFermi2p,
            ExchangeKind::Lowdin,
        ),
        (
            "DHFS, Mougeot exchange",
            LeptonSolverKind::DiracDhfs,
            ExchangeKind::Mougeot,
        ),
        (
            "DHFS, Löwdin exchange (`dhfs`)",
            LeptonSolverKind::DiracDhfs,
            ExchangeKind::Lowdin,
        ),
    ]
    .into_iter()
    .map(|(name, solver, exchange)| {
        let model = engine(solver, exchange);
        let fit = |e0: f64| {
            let (pdf, _) = density(&model, &dataset(e0), &fine);
            let folded: Vec<f64> = points.iter().map(|p| fold(&pdf, p.beta_kev)).collect();
            fit_scale(points, &folded)
        };
        // Smallest chi-square on a coarse scan, then the vertex of the parabola through it.
        let scan: Vec<f64> = (0..=20)
            .into_par_iter()
            .map(|i| fit(scan_kev(i)).chi2)
            .collect();
        let i = (1..20)
            .min_by(|&a, &b| scan[a].total_cmp(&scan[b]))
            .expect("scan");
        let (left, mid, right) = (scan[i - 1], scan[i], scan[i + 1]);
        let curvature = left - 2.0 * mid + right;
        let best_endpoint = (
            scan_kev(i as u32) + SCAN_STEP * 0.5 * (left - right) / curvature,
            SCAN_STEP * (2.0 / curvature).sqrt(),
        );
        // The ratio of the spectra without normalization is the exchange correction.
        let ds = dataset(PB210_ENDPOINT);
        let (with, f_with) = density(&model, &ds, &EXCHANGE_AT);
        let (without, f_without) = density(&engine(solver, ExchangeKind::None), &ds, &EXCHANGE_AT);
        Pb210Row {
            name,
            fit: fit(PB210_ENDPOINT),
            best_endpoint,
            exchange: with
                .iter()
                .zip(&without)
                .map(|(a, b)| 100.0 * (a * f_with / (b * f_without) - 1.0))
                .collect(),
        }
    })
    .collect()
}

/// A shape factor from the literature, as a function of `W`, `q`, `p`, and `lambda_2`.
struct MeasuredShape {
    label: &'static str,
    z: u8,
    a: u16,
    level_kev: f64,
    endpoint_kev: f64,
    order: u8,
    range_kev: (f64, f64),
    formula: &'static str,
    shape: fn(f64, f64, f64, f64) -> f64,
    reference: &'static str,
}

/// Measured non-unique shape factors for nuclides in the built-in registry, as tabulated by
/// X. Mougeot, Phys. Rev. C 91, 055504 (2015), tables IV and V.
const MEASURED_SHAPES: [MeasuredShape; 8] = [
    MeasuredShape {
        label: "³⁶Cl",
        z: 17,
        a: 36,
        level_kev: 0.0,
        endpoint_kev: 709.53,
        order: 2,
        range_kev: (6.0, 709.0),
        formula: "1 − 0.282715W − 0.045988/W − 0.491739W² + 0.438731W³",
        shape: |w, _, _, _| {
            1.0 - 0.282_715 * w - 0.045_988 / w - 0.491_739 * w.powi(2) + 0.438_731 * w.powi(3)
        },
        reference: "Rotzinger et al., J. Low Temp. Phys. 151, 1087 (2008)",
    },
    MeasuredShape {
        label: "⁸⁷Rb",
        z: 37,
        a: 87,
        level_kev: 0.0,
        endpoint_kev: 283.3,
        order: 3,
        range_kev: (65.0, 180.0),
        formula: "q⁴ + 0.305q²p² + 0.011p⁴",
        shape: |_, q, p, _| q.powi(4) + 0.305 * (q * p).powi(2) + 0.011 * p.powi(4),
        reference: "Grau Carles & Kossert, Nucl. Instrum. Methods A 572, 760 (2007)",
    },
    MeasuredShape {
        label: "⁹⁹Tc",
        z: 43,
        a: 99,
        level_kev: 0.0,
        endpoint_kev: 293.8,
        order: 2,
        range_kev: (55.0, 250.0),
        formula: "q² + 0.54p²",
        shape: |_, q, p, _| q * q + 0.54 * p * p,
        reference: "Reich & Schüpferling, Z. Phys. 271, 107 (1974)",
    },
    MeasuredShape {
        label: "¹²⁴Sb",
        z: 51,
        a: 124,
        level_kev: 602.7,
        endpoint_kev: 2301.6,
        order: 1,
        range_kev: (1680.0, 2250.0),
        formula: "q² + λ₂p² + 7.3",
        shape: |_, q, p, lambda_2| q * q + lambda_2 * p * p + 7.3,
        reference: "Nagarajan et al., Nucl. Phys. A 134, 433 (1969)",
    },
    MeasuredShape {
        label: "¹²⁹I",
        z: 53,
        a: 129,
        level_kev: 39.6,
        endpoint_kev: 151.2,
        order: 2,
        range_kev: (55.0, 145.0),
        formula: "3.16q² + p²",
        shape: |_, q, p, _| 3.16 * q * q + p * p,
        reference: "der Mateosian & Wu, Phys. Rev. 95, 458 (1954)",
    },
    MeasuredShape {
        label: "¹⁴⁴Pr",
        z: 59,
        a: 144,
        level_kev: 0.0,
        endpoint_kev: 2997.4,
        order: 1,
        range_kev: (350.0, 2860.0),
        formula: "1 + 0.0376W − 0.118/W − 0.0077W²",
        shape: |w, _, _, _| 1.0 + 0.0376 * w - 0.118 / w - 0.0077 * w * w,
        reference: "Daniel & Kaschl, Nucl. Phys. 76, 97 (1966)",
    },
    MeasuredShape {
        label: "¹⁹⁸Au",
        z: 79,
        a: 198,
        level_kev: 411.8,
        endpoint_kev: 961.0,
        order: 1,
        range_kev: (100.0, 956.0),
        formula: "1 − 0.057W",
        shape: |w, _, _, _| 1.0 - 0.057 * w,
        reference: "Paul, Nucl. Phys. 72, 326 (1965)",
    },
    MeasuredShape {
        label: "²¹⁰Bi",
        z: 83,
        a: 210,
        level_kev: 0.0,
        endpoint_kev: 1161.2,
        order: 1,
        range_kev: (60.0, 600.0),
        formula: "1 − 0.47W + 0.065W²",
        shape: |w, _, _, _| 1.0 - 0.47 * w + 0.065 * w * w,
        reference: "ref. 115 in Mougeot (2015)",
    },
];

/// Supplies a constant shape factor for every transition.
#[derive(Debug)]
struct FlatShape;

impl NuclearMatrixElementProvider for FlatShape {
    fn lookup(&self, parent: Nuclide, daughter_level_kev: f64) -> Option<ShapeFactorEntry> {
        Some(ShapeFactorEntry {
            parent_z: parent.z().value(),
            parent_a: parent.a().value(),
            daughter_level_kev,
            reference: "constant".to_string(),
            param: ShapeFactorParam::Polynomial {
                a: 0.0,
                b: 0.0,
                c: 0.0,
            },
        })
    }
}

/// Difference between a calculated spectrum and the measured one, in percent.
struct ShapeRow {
    measured: &'static MeasuredShape,
    /// Total-variation distance and mean-energy difference with the built-in registry.
    registry: (f64, f64),
    /// The same with a constant shape factor.
    flat: (f64, f64),
}

fn compare_shapes(table: &Arc<ReferenceTable>) -> Vec<ShapeRow> {
    let engine = SpectrumEngine::new(PhysicsConfig::standard_dirac())
        .with_reference_table(Arc::clone(table));
    let flat_engine = engine.clone().with_nme_provider(Arc::new(FlatShape));
    MEASURED_SHAPES
        .par_iter()
        .map(|m| {
            let (lo, hi) = m.range_kev;
            let grid: Vec<f64> = (0..=400)
                .map(|i| lo + (hi - lo) * f64::from(i) / 400.0)
                .collect();
            let ds = single_branch(m.z, m.a, m.level_kev, m.endpoint_kev, m.order);
            let (registry, _) = density(&engine, &ds, &grid);
            let (flat, _) = density(&flat_engine, &ds, &grid);
            let w0 = kev_to_total_w(m.endpoint_kev);
            let radius = 1.2 * f64::from(m.a).cbrt() / COMPTON_FM;
            let measured: Vec<f64> = grid
                .iter()
                .zip(&flat)
                .map(|(&e, y)| {
                    let w = kev_to_total_w(e);
                    let lambda_2 = analytical_lambda_k(f64::from(m.z + 1), radius, w, 2);
                    y * (m.shape)(w, w0 - w, (w * w - 1.0).sqrt(), lambda_2)
                })
                .collect();
            ShapeRow {
                measured: m,
                registry: difference(&grid, &registry, &measured),
                flat: difference(&grid, &flat, &measured),
            }
        })
        .collect()
}

/// Total-variation distance and mean-energy difference (percent) of two spectra on one range.
fn difference(grid: &[f64], ours: &[f64], measured: &[f64]) -> (f64, f64) {
    let unit = |ys: &[f64]| -> Vec<f64> {
        let area = trapz(grid, ys);
        ys.iter().map(|y| y / area).collect()
    };
    let mean = |ys: &[f64]| {
        let ey: Vec<f64> = grid.iter().zip(ys).map(|(e, y)| e * y).collect();
        trapz(grid, &ey)
    };
    let (ours, measured) = (unit(ours), unit(measured));
    let gap: Vec<f64> = ours
        .iter()
        .zip(&measured)
        .map(|(a, b)| (a - b).abs())
        .collect();
    (
        50.0 * trapz(grid, &gap),
        100.0 * (mean(&ours) / mean(&measured) - 1.0),
    )
}

/// Published exchange correction (percent) at [`EXCHANGE_AT`].
fn published_exchange(data: &Pb210Data) -> Vec<f64> {
    EXCHANGE_AT
        .iter()
        .map(|e| {
            let i = data
                .exchange_energy_kev
                .iter()
                .position(|x| (x - e).abs() < 1e-6)
                .expect("tabulated energy");
            data.exchange_percent[i]
        })
        .collect()
}

fn largest_gap(row: &Pb210Row, published: &[f64]) -> f64 {
    row.exchange
        .iter()
        .zip(published)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

fn render(
    points: usize,
    published_fit: Fit,
    pb210: &[Pb210Row],
    exchange: &[f64],
    shapes: &[ShapeRow],
) -> String {
    let mut md = format!(
        "# Comparison with measured beta spectra\n\n\
         Generated by `crates/bspc-engine/examples/measured_spectra.rs`. Do not edit by hand.\n\n\
         ## ²¹⁰Pb from 0 keV\n\n\
         A cryogenic micro-calorimeter measured the ²¹⁰Pb branch to the 46.5 keV level of ²¹⁰Bi. The \
         detector adds the level energy to the beta energy, so the spectrum has no threshold. The \
         counts, errors, and background components are the published ones. Each calculated spectrum is \
         folded with a Gaussian of 142 eV (full width at half maximum), and only its scale is fitted \
         ({points} points, endpoint {PB210_ENDPOINT:.2} keV from the same experiment).\n\n\
         | Model | χ² | χ² below 1 keV | Best endpoint (keV) |\n\
         |---|---:|---:|---:|\n\
         | Published model of the authors | {:.0} | {:.0} | 16.80 ± 0.20 |\n",
        published_fit.chi2, published_fit.chi2_low
    );
    for r in pb210 {
        let _ = writeln!(
            md,
            "| `bspc`: {} | {:.0} | {:.0} | {:.2} ± {:.2} |",
            r.name, r.fit.chi2, r.fit.chi2_low, r.best_endpoint.0, r.best_endpoint.1
        );
    }
    md.push_str(
        "\nThe authors simulate the complete detector response. This comparison uses a Gaussian, so a \
         small difference in χ² from the published model is expected. Points below 0 keV contain only the \
         detector tail and are left out. The best endpoint is a separate fit; its error is statistical \
         only.\n\n\
         ### Exchange correction (percent)\n\n\
         This part compares two calculations.\n\n| Energy (keV) |",
    );
    for e in EXCHANGE_AT {
        let _ = write!(md, " {e} |");
    }
    md.push_str("\n|---|");
    md.push_str(&"---:|".repeat(EXCHANGE_AT.len()));
    let mut line = |name: &str, values: &[f64]| {
        let _ = write!(md, "\n| {name} |");
        for v in values {
            let _ = write!(md, " {v:.1} |");
        }
    };
    line("Published", exchange);
    for r in pb210.iter().filter(|r| r.exchange[0] > 0.0) {
        line(&format!("`bspc`: {}", r.name), &r.exchange);
    }
    md.push_str(
        "\n\n## Measured shape factors and the built-in registry\n\n\
         The reference is the `standard_dirac` spectrum multiplied by the measured shape factor, over \
         the measured energy range only. **TV** is the total-variation distance and **Δ⟨E⟩** the \
         difference in mean energy, both in percent. *Constant* means no shape factor. A registry \
         value that is larger than the constant value means that the registry entry makes the \
         spectrum worse.\n\n\
         | Nuclide | Measured C(W) | Range (keV) | TV registry | Δ⟨E⟩ registry | TV constant | Δ⟨E⟩ constant | Source |\n\
         |---|---|---|---:|---:|---:|---:|---|\n",
    );
    for r in shapes {
        let m = r.measured;
        let _ = writeln!(
            md,
            "| {} | {} | {:.0}–{:.0} | {:.2} | {:+.2} | {:.2} | {:+.2} | {} |",
            m.label,
            m.formula,
            m.range_kev.0,
            m.range_kev.1,
            r.registry.0,
            r.registry.1,
            r.flat.0,
            r.flat.1,
            m.reference
        );
    }
    md.push_str(
        "\nThe measured shape factors depend on the Fermi function that their authors used, so small \
         differences are not significant.\n\n\
         ## Sources\n\n\
         - S. Zhang et al., *Pb210 beta spectrum publication data*, Zenodo (2026), \
         <https://doi.org/10.5281/zenodo.24352767>, licensed under \
         [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: converted to JSON, and \
         the background components subtracted. Article: arXiv:2509.26390.\n\
         - Shape factors: compiled by X. Mougeot, Phys. Rev. C 91, 055504 (2015), \
         <https://doi.org/10.1103/PhysRevC.91.055504>, from the measurements in the table.\n\
         - Terms: [DATA_NOTICE.md](../benchmarks/golden/DATA_NOTICE.md).\n\n\
         `bspc` is an independent project. The authors of these measurements do not endorse it.\n",
    );
    md
}

fn main() -> ExitCode {
    let has = |flag: &str| std::env::args().any(|a| a == flag);
    let root = repo_root();
    let read = |p: &str| {
        fs::read_to_string(root.join("benchmarks/golden").join(p))
            .expect("benchmark data is missing: run `python tools/harvest_benchmarks.py`")
    };
    let table = ReferenceTable::from_livechart_csv(&read("ground_states_ame_am2013.csv"));
    let table = Arc::new(table.expect("parse csv"));
    let data: Pb210Data =
        serde_json::from_str(&read("measured/pb210_zhang2026.json")).expect("parse 210Pb data");
    let points = pb210_points(&data);
    let published: Vec<f64> = points.iter().map(|p| p.published_fit).collect();
    let pb210 = compare_pb210(&points, &table);
    let exchange = published_exchange(&data);
    let md = render(
        points.len(),
        fit_scale(&points, &published),
        &pb210,
        &exchange,
        &compare_shapes(&table),
    );
    println!("{md}");

    if has("--write") {
        fs::write(root.join("docs/MEASURED.md"), &md).expect("write MEASURED.md");
    }
    if has("--check") {
        let dhfs = &pb210[3];
        let (chi2, gap) = (dhfs.fit.chi2, largest_gap(dhfs, &exchange));
        eprintln!(
            "Measured-spectrum gate: chi2 {chi2:.1} (limit {CHI2_LIMIT}), exchange difference \
             {gap:.2} points (limit {EXCHANGE_LIMIT})"
        );
        // Written so that a NaN result is a failure.
        let within = chi2 <= CHI2_LIMIT && gap <= EXCHANGE_LIMIT;
        if !within {
            return ExitCode::FAILURE;
        }
    }
    ExitCode::SUCCESS
}
