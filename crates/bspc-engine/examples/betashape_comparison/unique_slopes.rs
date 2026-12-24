//! Measured shape factors that the `BetaShape` spectra of unique forbidden decays contain.
//!
//! For a unique first-forbidden decay, theory gives the shape factor $q^2 + \lambda_2 p^2$. Many
//! measurements give a small extra factor $1 + aW$. This module fits the slope $a$ to each
//! `BetaShape` spectrum, so that it can be compared with the published slope.

use std::fmt::Write as _;
use std::fs;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use bspc_engine::{ExchangeKind, PhysicsConfig, RadiativeKind, SpectrumEngine};
use bspc_ensdf::{DecayBranch, DecayDataset, ReferenceTable};
use bspc_types::constants::kev_to_total_w;
use bspc_types::{DecayMode, EnergyGrid};

use crate::{LiveChartFile, Reference, build_dataset, read_reference};

/// The fit starts at this fraction of the endpoint or higher. Below it, exchange is important.
const LOWEST_FIT_FRACTION: f64 = 0.1;
/// The fit stops at this fraction of the endpoint, because a small difference in the endpoint
/// gives a large relative difference above it.
const HIGHEST_FIT_FRACTION: f64 = 0.9;

/// `LiveChart` file and published slope (Mougeot 2015, table II) of each $\beta^-$ decay whose
/// highest-energy branch is unique first forbidden. `85Kr` has no published slope.
///
/// `74As` and `142Pr` are left out: their spectra continue above the endpoint that `LiveChart`
/// gives for the branch, so a fit of the shape is not possible.
const DECAYS: [(&str, Option<f64>); 8] = [
    ("42k", Some(-0.005)),
    ("76as", Some(-0.027)),
    ("85kr", None),
    ("86rb", Some(-0.019)),
    ("89sr", Some(-0.0112)),
    ("90sr", Some(-0.054)),
    ("90y", Some(-0.0114)),
    ("91y", Some(-0.012)),
];

/// Best $1 + aW$ between a reference spectrum and a calculated one.
struct SlopeFit {
    /// Slope $a$ per unit of total energy $W = E / m_e c^2$.
    slope: f64,
    /// Root-mean-square relative difference that stays after the fit, in percent.
    residual_percent: f64,
}

impl SlopeFit {
    /// Fit the straight line $N (1 + aW)$ to `reference / theory`, with the weight `theory`$^2$.
    fn new(total_energy: &[f64], theory: &[f64], reference: &[f64]) -> Self {
        let ratio: Vec<f64> = reference.iter().zip(theory).map(|(r, t)| r / t).collect();
        let weighted_mean = |f: &dyn Fn(usize) -> f64| {
            let weighted = theory.iter().enumerate().map(|(i, t)| t * t * f(i));
            weighted.sum::<f64>() / theory.iter().map(|t| t * t).sum::<f64>()
        };
        let mean_energy = weighted_mean(&|i| total_energy[i]);
        let mean_ratio = weighted_mean(&|i| ratio[i]);
        let variance = weighted_mean(&|i| (total_energy[i] - mean_energy).powi(2));
        let covariance =
            weighted_mean(&|i| (total_energy[i] - mean_energy) * (ratio[i] - mean_ratio));
        let gradient = covariance / variance;
        let intercept = mean_ratio - gradient * mean_energy;
        let squares = total_energy
            .iter()
            .zip(&ratio)
            .map(|(w, r)| ((intercept + gradient * w) / r - 1.0).powi(2));
        Self {
            slope: gradient / intercept,
            residual_percent: 100.0 * (squares.sum::<f64>() / ratio.len() as f64).sqrt(),
        }
    }
}

/// One decay with the slopes that its `BetaShape` spectrum contains.
pub struct UniqueSlope {
    nuclide: String,
    published: Option<f64>,
    without_radiative: SlopeFit,
    with_radiative: SlopeFit,
}

/// Keep only the branch with the highest endpoint. Returns it with the energy range of the fit in
/// keV, in which no other branch contributes.
fn isolate_highest_branch(mut decay: DecayDataset) -> (DecayDataset, Range<f64>) {
    let endpoint = |b: &DecayBranch| b.endpoint_kev.map_or(0.0, |e| e.value);
    let branches = &mut decay.branches;
    branches.sort_by(|a, b| endpoint(b).total_cmp(&endpoint(a)));
    let highest = endpoint(&branches[0]);
    let second = branches.get(1).map_or(0.0, endpoint);
    branches.truncate(1);
    let lowest = second.max(LOWEST_FIT_FRACTION * highest);
    (decay, lowest..HIGHEST_FIT_FRACTION * highest)
}

fn fit_slope(
    decay: &DecayDataset,
    range_kev: &Range<f64>,
    reference: &Reference,
    radiative: RadiativeKind,
    radii: &Arc<ReferenceTable>,
) -> SlopeFit {
    let engine = SpectrumEngine::new(PhysicsConfig {
        radiative,
        atomic_exchange: ExchangeKind::None,
        atomic_overlap: false,
        ..PhysicsConfig::standard_dirac()
    })
    .with_reference_table(Arc::clone(radii));
    let (energy_kev, density): (Vec<f64>, Vec<f64>) = reference
        .energy_kev
        .iter()
        .zip(&reference.density)
        .filter(|(e, _)| range_kev.contains(*e))
        .unzip();
    let total_energy: Vec<f64> = energy_kev.iter().map(|&e| kev_to_total_w(e)).collect();
    let grid = EnergyGrid::from_vec(energy_kev).expect("reference grid");
    let theory = engine.compute_dataset(decay, &grid).expect("spectrum");
    SlopeFit::new(&total_energy, &theory.total_beta_pdf, &density)
}

/// Fit the slope of each decay in [`DECAYS`].
pub fn fit_all(golden: &Path, radii: &Arc<ReferenceTable>) -> Vec<UniqueSlope> {
    let fit = |&(file, published): &(&str, Option<f64>)| {
        let path = golden.join("livechart").join(format!("{file}.json"));
        let text = fs::read_to_string(path).expect("read livechart");
        let file: LiveChartFile = serde_json::from_str(&text).expect("parse livechart");
        let reference = read_reference(&file.bin_beta["bm"]);
        let decay = build_dataset(&file.decay_rads["bm"], DecayMode::BetaMinus).expect("branches");
        let (decay, range_kev) = isolate_highest_branch(decay);
        let slope = |radiative| fit_slope(&decay, &range_kev, &reference, radiative, radii);
        UniqueSlope {
            nuclide: file.nuclide,
            published,
            without_radiative: slope(RadiativeKind::None),
            with_radiative: slope(RadiativeKind::Sirlin),
        }
    };
    DECAYS.iter().map(fit).collect()
}

/// Section of the comparison document about unique forbidden decays.
pub fn render(slopes: &[UniqueSlope]) -> String {
    let mut md = String::from(
        "\n## Why unique forbidden decays are different\n\n\
         Theory gives the shape factor q² + λ₂p² for a unique first-forbidden decay. Old measurements \
         give a small extra factor 1 + aW, where W is the total electron energy in units of mₑc². \
         This table compares the published slope a with the slope that BetaShape 2.2 spectra contain, \
         relative to the `bspc` Dirac calculation without exchange. The residual is the difference \
         that stays after the fit.\n\n\
         | Decay | Published a | Fitted a, no radiative correction | Residual % | Fitted a, Sirlin | Residual % |\n\
         |---|---:|---:|---:|---:|---:|\n",
    );
    for s in slopes {
        let published = s
            .published
            .map_or_else(|| "none".to_string(), |a| format!("{a:+.4}"));
        let _ = writeln!(
            md,
            "| {} | {published} | {:+.4} | {:.3} | {:+.4} | {:.3} |",
            s.nuclide,
            s.without_radiative.slope,
            s.without_radiative.residual_percent,
            s.with_radiative.slope,
            s.with_radiative.residual_percent,
        );
    }
    md.push_str(
        "\n- K-42, As-76, Rb-86, and Y-90 agree with the published slope to 0.003, with residuals of \
         0.01% or less, but only without the radiative correction. This shows that these BetaShape \
         spectra contain the measured factor, and no radiative correction. It is a conclusion from \
         the spectra: the options that IAEA used are not published.\n\
         - Sr-89, Sr-90, and Y-91 also contain a slope, but they do not show clearly if the radiative \
         correction is included. The Sr-90 slope is 0.011 from the published one.\n\
         - Kr-85 has no measured factor. There, the theoretical shape with the Sirlin correction \
         agrees with BetaShape: the slope is near zero.\n\
         - `bspc` uses the theoretical shape and the radiative correction for all unique decays, \
         because the measurements do not always agree. For Tl-204, the measured factor of q² is \
         [1.161(5)](https://doi.org/10.1139/p67-212) (1967), 1.097 (Flothmann et al. 1969), or \
         [1.075(13)](https://doi.org/10.1016/j.nima.2023.168354) (Singh et al. 2023).\n\
         - As-74 and Pr-142 are not in the table. Their BetaShape spectra continue above the endpoint \
         that LiveChart gives for the branch, so part of their difference comes from the input.\n",
    );
    md
}
