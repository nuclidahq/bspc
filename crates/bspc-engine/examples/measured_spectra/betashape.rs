//! `BetaShape` 2.2, in the same form as the `bspc` models, for a comparison with measurements.
//!
//! `LiveChart` gives the `BetaShape` spectra only for the evaluated endpoints. The Coulomb and atomic
//! effects in a spectrum depend on the energy of the electron and not on the endpoint. Thus the ratio
//! of a `BetaShape` spectrum to a `bspc` spectrum with the same endpoints changes `bspc` spectra with
//! other endpoints into `BetaShape` spectra. A shape factor with the neutrino momentum depends on the
//! endpoint, so the `bspc` spectra must have the same shape factor as `BetaShape`.

use std::sync::Arc;

use bspc_engine::{PhysicsConfig, RadiativeKind, SpectrumEngine};
use bspc_ensdf::{DecayDataset, ReferenceTable};
use bspc_math::CubicSpline;
use bspc_nuclear::ExperimentalShapeRegistry;

use crate::livechart::LiveChartFile;
use crate::transition::{CalculatedSpectrum, SpectrumModel};

/// The ratio is not used nearer to an endpoint than this fraction of it, because there the two
/// densities go to zero and rounding errors are large.
const USED_PART_OF_SPECTRUM: f64 = 0.95;

/// Branches with a smaller intensity (percent) do not change the spectrum. Their endpoints do not
/// limit the range of the ratio.
const NEGLIGIBLE_INTENSITY_PERCENT: f64 = 0.01;

/// Properties of a `LiveChart` spectrum that its file does not give.
pub struct SpectrumProperties {
    /// Difference (keV) between the endpoints of the spectrum and those in the `LiveChart` table.
    pub endpoint_correction_kev: f64,
    /// Shape factors in the spectrum that depend on the endpoint, if there are any.
    pub shape_factors: Option<ExperimentalShapeRegistry>,
    /// Radiative correction in the spectrum.
    pub radiative: RadiativeKind,
}

impl Default for SpectrumProperties {
    fn default() -> Self {
        Self {
            endpoint_correction_kev: 0.0,
            shape_factors: None,
            radiative: PhysicsConfig::standard_dirac().radiative,
        }
    }
}

pub struct BetaShape {
    bspc: SpectrumEngine,
    /// Ratio of the `BetaShape` density to the `bspc` density.
    ratio: CubicSpline,
    /// Energies (keV) between which the ratio is known. Outside them it is constant.
    known_range_kev: (f64, f64),
}

impl BetaShape {
    pub fn new(
        livechart_json: &str,
        properties: SpectrumProperties,
        radii: &Arc<ReferenceTable>,
    ) -> Self {
        let shape_factors = properties.shape_factors.map(Arc::new);
        let engine = |config| {
            let engine = SpectrumEngine::new(config).with_reference_table(Arc::clone(radii));
            match &shape_factors {
                Some(shape_factors) => engine.with_nme_provider(shape_factors.clone()),
                None => engine,
            }
        };
        // These are the corrections that BetaShape 2.2 also has in its spectra.
        let like_betashape = engine(PhysicsConfig {
            atomic_overlap: false,
            radiative: properties.radiative,
            use_experimental_shapes: false,
            ..PhysicsConfig::standard_dirac()
        });
        let file: LiveChartFile = serde_json::from_str(livechart_json).expect("parse livechart");
        let (mut decay, betashape) = file.beta_minus();
        let endpoints = decay.branches.iter_mut();
        for endpoint in endpoints.filter_map(|branch| branch.endpoint_kev.as_mut()) {
            endpoint.value += properties.endpoint_correction_kev;
        }
        let bspc = CalculatedSpectrum::new(&like_betashape, &decay, &betashape.energy_kev).density;
        let lowest_endpoint_kev = decay
            .branches
            .iter()
            .filter(|branch| {
                let intensity = branch.intensity_percent.as_ref();
                intensity.is_some_and(|i| i.value > NEGLIGIBLE_INTENSITY_PERCENT)
            })
            .filter_map(|branch| branch.endpoint_kev.as_ref())
            .map(|endpoint| endpoint.value)
            .fold(f64::INFINITY, f64::min);
        let used = betashape
            .energy_kev
            .partition_point(|&e| e < USED_PART_OF_SPECTRUM * lowest_endpoint_kev);
        let energies_kev = betashape.energy_kev[..used].to_vec();
        let densities = betashape.density.iter().zip(&bspc);
        let ratio = densities.take(used).map(|(b, o)| b / o).collect();
        Self {
            bspc: engine(PhysicsConfig {
                radiative: RadiativeKind::None,
                use_experimental_shapes: false,
                ..PhysicsConfig::standard_dirac()
            }),
            known_range_kev: (energies_kev[0], energies_kev[used - 1]),
            ratio: CubicSpline::new(energies_kev, ratio).expect("ratio spline"),
        }
    }
}

impl SpectrumModel for BetaShape {
    fn density(&self, decay: &DecayDataset, energies_kev: &[f64]) -> Vec<f64> {
        let bspc = self.bspc.density(decay, energies_kev);
        let (first, last) = self.known_range_kev;
        let ratio_at = |e: &f64| self.ratio.eval(e.clamp(first, last));
        let points = energies_kev.iter().map(ratio_at).zip(bspc);
        points.map(|(ratio, density)| ratio * density).collect()
    }
}
