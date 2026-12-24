//! Like-for-like comparison of `bspc` with `BetaShape` 2.2 spectra.
//!
//! The IAEA `LiveChart` `bin_beta` spectra are calculated with `BetaShape` 2.2 (stated in the
//! `LiveChart` guide, <https://www-nds.iaea.org/relnsd/vcharthtml/guide.html>). `LiveChart` also
//! publishes the branch inputs: endpoint, intensity, and transition type (`decay_rads`). This tool
//! computes each spectrum from those same inputs, so a difference comes from the model and not
//! from the input data.
//!
//! `BetaShape` is itself a calculation. This is a code-to-code comparison, not a comparison with
//! measurements.
//!
//! ```bash
//! # Fail when a dataset exceeds its limit in benchmarks/betashape_limits.json
//! cargo run --release -p bspc-engine --example betashape_comparison -- --check
//! # Rewrite docs/BETASHAPE.md and the limits (review every limit that goes up)
//! cargo run --release -p bspc-engine --example betashape_comparison -- --write
//! ```

mod unique_slopes;

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use bspc_engine::{ExchangeKind, PhysicsConfig, SpectrumEngine};
use bspc_ensdf::{
    BranchContinuation, DecayBranch, DecayDataset, NormalizationRecord, ParentRecord,
    ReferenceTable,
};
use bspc_types::constants::ELECTRON_MASS_KEV;
use bspc_types::{
    AtomicNumber, DecayMode, EnergyGrid, MassNumber, Nuclide, TransitionClass, Uncertain,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use unique_slopes::UniqueSlope;

/// Fraction of the peak density above which the pointwise deviation is evaluated.
const BULK_FRACTION: f64 = 0.1;

/// Limits written by `--write` are the present deviation times this factor plus [`LIMIT_FLOOR`].
const LIMIT_FACTOR: f64 = 1.1;
/// Absolute margin (percent) added to every written limit.
const LIMIT_FLOOR: f64 = 0.05;

#[derive(Debug, Deserialize)]
struct LiveChartFile {
    nuclide: String,
    #[serde(default)]
    bin_beta: BTreeMap<String, Vec<BinRow>>,
    #[serde(default)]
    decay_rads: BTreeMap<String, Vec<BranchRow>>,
}

#[derive(Debug, Deserialize)]
struct BinRow {
    p_energy: String,
    bin_en: String,
    dn_de: String,
}

#[derive(Debug, Deserialize)]
struct BranchRow {
    #[serde(default)]
    p_energy: String,
    #[serde(default)]
    max_energy: String,
    #[serde(default)]
    energy_ec: String,
    #[serde(default)]
    intensity_beta: String,
    #[serde(default)]
    transition_type: String,
    #[serde(default)]
    daughter_level_energy: String,
    #[serde(default)]
    p_z: String,
    #[serde(default)]
    p_n: String,
}

/// Reference spectrum of the parent ground state on the `BetaShape` energy grid.
struct Reference {
    energy_kev: Vec<f64>,
    density: Vec<f64>,
}

/// Shape difference between two unit-area spectra, in percent.
#[derive(Debug, Clone, Copy)]
struct Deviation {
    /// Total-variation distance.
    tv: f64,
    /// Signed mean-energy difference.
    mean: f64,
    /// Largest pointwise difference where the density exceeds [`BULK_FRACTION`] of the peak.
    bulk: f64,
}

struct Row {
    key: String,
    class: String,
    analytical: Deviation,
    dirac_no_exchange: Deviation,
    dirac: Deviation,
}

/// Largest accepted `StandardDirac` deviation of one dataset.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct Limit {
    tv_pct: f64,
    mean_pct: f64,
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

fn is_ground_state(p_energy: &str) -> bool {
    p_energy.trim().parse::<f64>().is_ok_and(|e| e == 0.0)
}

/// Read the ground-state spectrum above `E = 0`.
///
/// Files can also hold an isomer's spectrum, which must not be mixed in. The `E = 0` point is left
/// out because atomic exchange makes a rise there that is much narrower than one bin, so the
/// trapezoid rule would give it too much weight.
fn read_reference(rows: &[BinRow]) -> Reference {
    let (energy_kev, density) = rows
        .iter()
        .filter(|r| is_ground_state(&r.p_energy))
        .map(|r| {
            (
                r.bin_en.trim().parse::<f64>().expect("bin_en"),
                r.dn_de.trim().parse::<f64>().expect("dn_de"),
            )
        })
        .filter(|&(e, _)| e > 0.0)
        .unzip();
    Reference {
        energy_kev,
        density,
    }
}

/// `LiveChart` transition type (`A`, `1U`, `2NU`, ...). A blank type is treated as allowed.
fn transition_class(code: &str) -> TransitionClass {
    let code = code.trim();
    let order = |n: &str| n.parse::<u8>().expect("forbiddenness order");
    match (code.strip_suffix("NU"), code.strip_suffix('U')) {
        (Some(n), _) => TransitionClass::NonUniqueForbidden(order(n)),
        (None, Some(n)) => TransitionClass::UniqueForbidden(order(n)),
        (None, None) => {
            assert!(matches!(code, "" | "A"), "unknown transition type {code}");
            TransitionClass::Allowed
        }
    }
}

/// Build a decay dataset from the branch inputs that `LiveChart` publishes with the spectrum.
fn build_dataset(rows: &[BranchRow], mode: DecayMode) -> Option<DecayDataset> {
    let number = |s: &str| s.trim().parse::<f64>().ok();
    let ground: Vec<&BranchRow> = rows
        .iter()
        .filter(|r| is_ground_state(&r.p_energy))
        .collect();
    let first = ground.first()?;
    let z: u8 = first.p_z.trim().parse().ok()?;
    let n: u16 = first.p_n.trim().parse().ok()?;
    let mass = MassNumber::new(n + u16::from(z)).ok()?;
    let nuclide = |z: u8| Nuclide::new(AtomicNumber::new(z).ok()?, mass).ok();
    // LiveChart gives the EC energy for beta-plus branches: the positron endpoint is 2 m_e lower.
    let endpoint = |r: &BranchRow| {
        number(&r.max_energy)
            .or_else(|| number(&r.energy_ec).map(|e| e - 2.0 * ELECTRON_MASS_KEV))
            .filter(|&e| e > 0.0)
    };
    let daughter_z = if mode == DecayMode::BetaMinus {
        z + 1
    } else {
        z - 1
    };
    let branches: Vec<DecayBranch> = ground
        .iter()
        .filter_map(|r| {
            Some(DecayBranch {
                mode,
                daughter_level_kev: Uncertain::exact(
                    number(&r.daughter_level_energy).unwrap_or(0.0),
                ),
                daughter_level_offset: None,
                daughter_spin_parities: Vec::new(),
                endpoint_kev: Some(Uncertain::exact(endpoint(r)?)),
                intensity_percent: Some(Uncertain::exact(number(&r.intensity_beta)?)),
                log_ft: None,
                transition_class: transition_class(&r.transition_type),
                ensdf_uniqueness: None,
                continuation: BranchContinuation::default(),
                diagnostics: Vec::new(),
            })
        })
        .collect();
    (!branches.is_empty()).then_some(DecayDataset {
        dsid: "LiveChart".to_string(),
        daughter: nuclide(daughter_z)?,
        parent: ParentRecord {
            nuclide: nuclide(z)?,
            level_energy_kev: Uncertain::exact(0.0),
            energy_offset: None,
            spin_parities: Vec::new(),
            half_life_sec: None,
            q_value_kev: None,
        },
        normalization: NormalizationRecord::default(),
        branches,
    })
}

fn deviation(engine: &SpectrumEngine, ds: &DecayDataset, reference: &Reference) -> Deviation {
    let xs = &reference.energy_kev;
    let grid = EnergyGrid::from_vec(xs.clone()).expect("reference grid");
    let ours = engine
        .compute_dataset(ds, &grid)
        .expect("compute spectrum")
        .total_beta_pdf;
    let unit = |ys: &[f64]| {
        let area = trapz(xs, ys);
        ys.iter().map(|y| y / area).collect::<Vec<f64>>()
    };
    let mean = |ys: &[f64]| {
        let ey: Vec<f64> = xs.iter().zip(ys).map(|(e, y)| e * y).collect();
        trapz(xs, &ey)
    };
    let (ours, theirs) = (unit(&ours), unit(&reference.density));
    let diff: Vec<f64> = ours
        .iter()
        .zip(&theirs)
        .map(|(a, b)| (a - b).abs())
        .collect();
    let peak = theirs.iter().copied().fold(0.0, f64::max);
    let bulk = ours
        .iter()
        .zip(&theirs)
        .filter(|(_, b)| **b > BULK_FRACTION * peak)
        .map(|(a, b)| (a / b - 1.0).abs())
        .fold(0.0, f64::max);
    Deviation {
        tv: 50.0 * trapz(xs, &diff),
        mean: 100.0 * (mean(&ours) / mean(&theirs) - 1.0),
        bulk: 100.0 * bulk,
    }
}

/// Label of the transition type that carries most of the intensity.
fn dominant_class(ds: &DecayDataset) -> String {
    let mut weight: BTreeMap<String, f64> = BTreeMap::new();
    for b in &ds.branches {
        let label = match b.transition_class {
            TransitionClass::Allowed => "A".to_string(),
            TransitionClass::UniqueForbidden(l) => format!("{l}U"),
            TransitionClass::NonUniqueForbidden(l) => format!("{l}NU"),
        };
        *weight.entry(label).or_default() += b.intensity_percent.map_or(0.0, |u| u.value);
    }
    weight
        .into_iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map_or_else(String::new, |(label, _)| label)
}

/// Measured nuclear charge radii.
fn read_radii(golden: &Path) -> Arc<ReferenceTable> {
    let csv = fs::read_to_string(golden.join("ground_states_ame_am2013.csv"))
        .expect("benchmark data is missing: run `python tools/harvest_benchmarks.py`");
    Arc::new(ReferenceTable::from_livechart_csv(&csv).expect("parse csv"))
}

/// Compare every `LiveChart` spectrum that has branch inputs. Returns rows and skipped spectra.
fn compare_all(golden: &Path, radii: &Arc<ReferenceTable>) -> (Vec<Row>, Vec<String>) {
    let engine = |config: PhysicsConfig| {
        // BetaShape 2.2 has no atomic overlap correction.
        let config = PhysicsConfig {
            atomic_overlap: false,
            ..config
        };
        SpectrumEngine::new(config).with_reference_table(Arc::clone(radii))
    };
    let analytical = engine(PhysicsConfig::analytical());
    let dirac = engine(PhysicsConfig::standard_dirac());
    let dirac_no_exchange = engine(PhysicsConfig {
        atomic_exchange: ExchangeKind::None,
        ..PhysicsConfig::standard_dirac()
    });

    let mut paths: Vec<PathBuf> = fs::read_dir(golden.join("livechart"))
        .expect("benchmark data is missing: run `python tools/harvest_benchmarks.py`")
        .map(|e| e.expect("entry").path())
        .collect();
    paths.sort();
    let results: Vec<Result<Row, String>> = paths
        .par_iter()
        .flat_map_iter(|p| {
            let text = fs::read_to_string(p).expect("read livechart");
            let file: LiveChartFile = serde_json::from_str(&text).expect("parse livechart");
            [("bm", DecayMode::BetaMinus), ("bp", DecayMode::BetaPlus)]
                .into_iter()
                .filter_map(|(rad, mode)| {
                    let reference = read_reference(file.bin_beta.get(rad)?);
                    let sign = if rad == "bm" { "β⁻" } else { "β⁺" };
                    let key = format!("{} {sign}", file.nuclide);
                    if reference.energy_kev.len() < 10 {
                        return Some(Err(format!("{key} (fewer than 10 energy points)")));
                    }
                    let inputs = file.decay_rads.get(rad).map_or(&[][..], Vec::as_slice);
                    let Some(ds) = build_dataset(inputs, mode) else {
                        return Some(Err(format!("{key} (no endpoint or intensity)")));
                    };
                    Some(Ok(Row {
                        key,
                        class: dominant_class(&ds),
                        analytical: deviation(&analytical, &ds, &reference),
                        dirac_no_exchange: deviation(&dirac_no_exchange, &ds, &reference),
                        dirac: deviation(&dirac, &ds, &reference),
                    }))
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let mut rows = Vec::new();
    let mut skipped = Vec::new();
    for r in results {
        match r {
            Ok(row) => rows.push(row),
            Err(why) => skipped.push(why),
        }
    }
    rows.sort_by(|a, b| b.dirac.tv.total_cmp(&a.dirac.tv));
    (rows, skipped)
}

fn median(rows: &[&Row], f: impl Fn(&Row) -> f64) -> f64 {
    let mut v: Vec<f64> = rows.iter().map(|r| f(r)).collect();
    v.sort_by(f64::total_cmp);
    let mid = v.len() / 2;
    if v.len() % 2 == 1 {
        v[mid]
    } else {
        f64::midpoint(v[mid - 1], v[mid])
    }
}

fn render(rows: &[Row], skipped: &[String], slopes: &[UniqueSlope]) -> String {
    let mut md = String::from(
        "# Comparison with BetaShape 2.2\n\n\
         Generated by `crates/bspc-engine/examples/betashape_comparison`. Do not edit by hand.\n\n\
         The reference is the IAEA LiveChart `bin_beta` data, which IAEA calculates with BetaShape 2.2 \
         ([LiveChart guide](https://www-nds.iaea.org/relnsd/vcharthtml/guide.html)). Both codes use the \
         same endpoints, intensities, and transition types (LiveChart `decay_rads`). BetaShape is a \
         calculation, so agreement here does not prove accuracy against measurements.\n\n\
         - **TV**: total-variation distance between the unit-area spectra, in percent. It is the share \
         of decays that one spectrum puts at a different energy.\n\
         - **Δ⟨E⟩**: signed difference in mean energy, in percent.\n\
         - **Bulk**: largest pointwise difference where the density is above 10% of the peak.\n\n\
         ## Summary (medians)\n\n\
         | Main transition type | Spectra | TV analytical | TV Dirac, no exchange | TV StandardDirac |\n\
         |---|---:|---:|---:|---:|\n",
    );
    let mut groups: BTreeMap<&str, Vec<&Row>> = BTreeMap::new();
    for r in rows {
        groups.entry("All").or_default().push(r);
        let group = if r.class == "A" {
            "Allowed"
        } else if r.class.ends_with("NU") {
            "Non-unique forbidden"
        } else {
            "Unique forbidden"
        };
        groups.entry(group).or_default().push(r);
    }
    for (name, g) in &groups {
        let _ = writeln!(
            md,
            "| {name} | {} | {:.2} | {:.2} | {:.2} |",
            g.len(),
            median(g, |r| r.analytical.tv),
            median(g, |r| r.dirac_no_exchange.tv),
            median(g, |r| r.dirac.tv),
        );
    }
    md.push_str(
        "\n## Each spectrum (StandardDirac, largest TV first)\n\n\
         | Spectrum | Main type | TV % | Δ⟨E⟩ % | Bulk % | TV % analytical |\n\
         |---|---|---:|---:|---:|---:|\n",
    );
    for r in rows {
        let _ = writeln!(
            md,
            "| {} | {} | {:.2} | {:+.2} | {:.2} | {:.2} |",
            r.key, r.class, r.dirac.tv, r.dirac.mean, r.dirac.bulk, r.analytical.tv
        );
    }
    if !skipped.is_empty() {
        let _ = writeln!(md, "\nNot compared: {}.", skipped.join(", "));
    }
    md.push_str(&unique_slopes::render(slopes));
    md.push_str(
        "\n## Read this before you use the numbers\n\n\
         - By default, BetaShape uses a measured shape factor when it has one (option `ff=1` in the \
         v3.0 manual). `bspc` has its own, smaller set. The options that IAEA used are not \
         published with the spectra, so a difference can come from the choice of shape factor.\n\
         - LiveChart uses BetaShape 2.2. Later versions exist, and version 2.3 changed how \
         transitions are classified. These results do not describe the later versions.\n\
         - BetaShape has the atomic overlap correction since version 2.3. It is off in `bspc` for this \
         comparison, but on in all presets except `bare_fermi`.\n\n\
         ## Sources\n\n\
         - Spectra and branch data: IAEA Nuclear Data Section, LiveChart of Nuclides, based on ENSDF.\n\
         - BetaShape: X. Mougeot, Appl. Radiat. Isot. 201, 111018 (2023), \
         <https://doi.org/10.1016/j.apradiso.2023.111018>; X. Mougeot, Appl. Radiat. Isot. 154, \
         108884 (2019), <https://doi.org/10.1016/j.apradiso.2019.108884>.\n\
         - Terms and full citations: [DATA_NOTICE.md](../benchmarks/golden/DATA_NOTICE.md).\n\n\
         `bspc` is an independent project. The IAEA, CEA/LNE-LNHB, and the BetaShape author do not \
         endorse it or this comparison.\n",
    );
    md
}

/// Every dataset must have a limit and stay within it, and every limit must have a dataset.
fn violations(rows: &[Row], limits: &BTreeMap<String, Limit>) -> Vec<String> {
    let mut out = Vec::new();
    for r in rows {
        let Some(limit) = limits.get(&r.key) else {
            out.push(format!("{}: no limit", r.key));
            continue;
        };
        // Written so that a NaN deviation is a failure.
        let within = r.dirac.tv <= limit.tv_pct && r.dirac.mean.abs() <= limit.mean_pct;
        if !within {
            out.push(format!(
                "{}: TV {:.3}% (limit {:.2}%), mean {:+.3}% (limit {:.2}%)",
                r.key, r.dirac.tv, limit.tv_pct, r.dirac.mean, limit.mean_pct
            ));
        }
    }
    for key in limits.keys() {
        if !rows.iter().any(|r| &r.key == key) {
            out.push(format!("{key}: has a limit but was not compared"));
        }
    }
    out
}

fn main() -> ExitCode {
    let has = |flag: &str| std::env::args().any(|a| a == flag);
    let root = repo_root();
    let limits_path = root.join("benchmarks/betashape_limits.json");
    let golden = root.join("benchmarks/golden");
    let radii = read_radii(&golden);
    let (rows, skipped) = compare_all(&golden, &radii);
    let md = render(&rows, &skipped, &unique_slopes::fit_all(&golden, &radii));
    println!("{md}");

    if has("--write") {
        let limit = |x: f64| ((x.abs() * LIMIT_FACTOR + LIMIT_FLOOR) * 100.0).ceil() / 100.0;
        let limits: BTreeMap<&str, Limit> = rows
            .iter()
            .map(|r| {
                let limit = Limit {
                    tv_pct: limit(r.dirac.tv),
                    mean_pct: limit(r.dirac.mean),
                };
                (r.key.as_str(), limit)
            })
            .collect();
        let json = serde_json::to_string_pretty(&limits).expect("serialize limits");
        fs::write(&limits_path, format!("{json}\n")).expect("write limits");
        fs::write(root.join("docs/BETASHAPE.md"), &md).expect("write BETASHAPE.md");
    }
    if has("--check") {
        let text = fs::read_to_string(&limits_path).expect("read limits");
        let failures = violations(&rows, &serde_json::from_str(&text).expect("parse limits"));
        for f in &failures {
            eprintln!("BetaShape gate: {f}");
        }
        if !failures.is_empty() {
            return ExitCode::FAILURE;
        }
        eprintln!("BetaShape gate: {} spectra within limits", rows.len());
    }
    ExitCode::SUCCESS
}
