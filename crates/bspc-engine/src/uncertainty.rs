//! Linear sensitivity and seeded Monte Carlo uncertainty propagation for ENSDF decay spectra.
//!
//! Propagates evaluated ENSDF endpoint ($E_0 \pm \sigma_{E_0}$) and branching-intensity
//! ($I_\beta \pm \sigma_{I_\beta}$) uncertainties into 1-sigma uncertainty bands on the
//! total $\beta^\pm$ PDF, mean kinetic energy $\langle E_\beta \rangle$, and mean neutrino energy.

use bspc_ensdf::{DecayBranch, DecayDataset};
use bspc_types::{EnergyGrid, Uncertain};

use crate::engine::SpectrumEngine;
use crate::error::EngineError;
use crate::random::SplitMix64;
pub use crate::random::random_seed;
use crate::results::DecayResult;

/// Propagated 1-sigma uncertainties for a `DecayDataset` spectrum evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct UncertaintyResult {
    /// Nominal decay spectrum result.
    pub nominal: DecayResult,
    /// Mean $\beta^\pm$ kinetic energy with propagated 1-sigma uncertainty in keV.
    pub mean_energy_kev: Uncertain,
    /// Mean neutrino energy with propagated 1-sigma uncertainty in keV.
    pub neutrino_mean_energy_kev: Uncertain,
    /// Per-grid-point 1-sigma uncertainty band on `total_beta_pdf` in $\text{keV}^{-1}$.
    pub total_beta_pdf_1sigma: Vec<f64>,
    /// Propagation method label (`"linear"` or `"monte_carlo"`).
    pub method: String,
    /// Number of Monte Carlo samples (`0` for linear sensitivity propagation).
    pub samples: usize,
    /// Seed used for Monte Carlo sampling (`None` for linear sensitivity propagation).
    /// Pass it back as `Some(seed)` to reproduce a run.
    pub seed: Option<u64>,
}

/// An evaluated quantity of a branch that has an uncertainty.
type BranchInput = fn(&mut DecayBranch) -> &mut Option<Uncertain>;

const ENDPOINT: BranchInput = |branch| &mut branch.endpoint_kev;
const INTENSITY: BranchInput = |branch| &mut branch.intensity_percent;

/// Squared 1-sigma uncertainties of the calculated observables.
struct Variances {
    mean_energy: f64,
    neutrino_mean_energy: f64,
    total_beta_pdf: Vec<f64>,
}

impl Variances {
    fn zero(grid_points: usize) -> Self {
        Self {
            mean_energy: 0.0,
            neutrino_mean_energy: 0.0,
            total_beta_pdf: vec![0.0; grid_points],
        }
    }

    /// Add one independent input. The change of each observable for one sigma of the input is
    /// `(higher - lower) * scale`.
    fn add_input(&mut self, lower: &DecayResult, higher: &DecayResult, scale: f64) {
        let square_of_change = |high: f64, low: f64| {
            let change = (high - low) * scale;
            change * change
        };
        self.mean_energy += square_of_change(higher.mean_energy_kev, lower.mean_energy_kev);
        self.neutrino_mean_energy += square_of_change(
            higher.neutrino_mean_energy_kev,
            lower.neutrino_mean_energy_kev,
        );
        let densities = higher.total_beta_pdf.iter().zip(&lower.total_beta_pdf);
        for (variance, (&high, &low)) in self.total_beta_pdf.iter_mut().zip(densities) {
            *variance += square_of_change(high, low);
        }
    }

    fn into_result(self, nominal: DecayResult, sampling: Option<Sampling>) -> UncertaintyResult {
        let with_sigma = |value: f64, variance: f64| Uncertain::symmetric(value, variance.sqrt());
        UncertaintyResult {
            mean_energy_kev: with_sigma(nominal.mean_energy_kev, self.mean_energy),
            neutrino_mean_energy_kev: with_sigma(
                nominal.neutrino_mean_energy_kev,
                self.neutrino_mean_energy,
            ),
            total_beta_pdf_1sigma: self.total_beta_pdf.into_iter().map(f64::sqrt).collect(),
            nominal,
            method: sampling
                .as_ref()
                .map_or("linear", |_| "monte_carlo")
                .to_string(),
            samples: sampling.as_ref().map_or(0, |s| s.samples),
            seed: sampling.map(|s| s.seed),
        }
    }
}

/// Settings of a Monte Carlo propagation.
struct Sampling {
    samples: usize,
    seed: u64,
}

/// Propagate ENSDF endpoint and branching-intensity uncertainties via central finite-difference
/// linear sensitivity analysis.
pub fn propagate_uncertainty_linear(
    engine: &SpectrumEngine,
    dataset: &DecayDataset,
    grid: &EnergyGrid,
) -> Result<UncertaintyResult, EngineError> {
    let nominal = engine.compute_dataset(dataset, grid)?;
    let mut variances = Variances::zero(grid.len());
    // The total spectrum is normalized, so the intensity of a single branch has no effect.
    let inputs: &[BranchInput] = if dataset.branches.len() > 1 {
        &[ENDPOINT, INTENSITY]
    } else {
        &[ENDPOINT]
    };

    let mut varied = dataset.clone();
    for branch in 0..dataset.branches.len() {
        for input_of in inputs {
            let input = *input_of(&mut varied.branches[branch]);
            let sigma = input.and_then(|input| input.sigma());
            let Some((input, sigma)) = input.zip(sigma.filter(|&sigma| sigma > 0.0)) else {
                continue;
            };
            let mut result_at = |value: f64| {
                *input_of(&mut varied.branches[branch]) = Some(Uncertain::exact(value));
                engine
                    .compute_dataset(&varied, grid)
                    .expect("perturbed input valid")
            };
            let step = sigma.min(0.1 * input.value);
            let higher = result_at(input.value + step);
            let lower = result_at(input.value - step);
            *input_of(&mut varied.branches[branch]) = Some(input);
            variances.add_input(&lower, &higher, sigma / (2.0 * step));
        }
    }
    Ok(variances.into_result(nominal, None))
}

/// Dataset with each uncertain input replaced by a value from its normal distribution.
fn sample_dataset(dataset: &DecayDataset, random: &mut SplitMix64) -> DecayDataset {
    let mut sampled = dataset.clone();
    let mut sample = |input: &mut Option<Uncertain>, smallest: f64| {
        if let Some(evaluated) = *input
            && let Some(sigma) = evaluated.sigma()
        {
            let value = evaluated.value + sigma * random.next_normal();
            *input = Some(Uncertain::exact(value.max(smallest)));
        }
    };
    for branch in &mut sampled.branches {
        sample(&mut branch.endpoint_kev, 1.0e-3);
        sample(&mut branch.intensity_percent, 1.0e-6);
    }
    sampled
}

/// Sample variance of `values`.
fn variance(values: &[f64]) -> f64 {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    let squares: f64 = values.iter().map(|x| (x - mean) * (x - mean)).sum();
    squares / (count - 1.0)
}

/// Propagate ENSDF endpoint and branching-intensity uncertainties via Gaussian Monte Carlo
/// sampling (`n_samples >= 2`). Uses a fresh OS-entropy random seed when `seed` is `None`.
pub fn propagate_uncertainty_mc(
    engine: &SpectrumEngine,
    dataset: &DecayDataset,
    grid: &EnergyGrid,
    n_samples: usize,
    seed: Option<u64>,
) -> Result<UncertaintyResult, EngineError> {
    let nominal = engine.compute_dataset(dataset, grid)?;
    let samples = n_samples.max(2);
    let seed = seed.unwrap_or_else(random_seed);
    let mut random = SplitMix64::new(seed);

    let mut mean_energies = Vec::with_capacity(samples);
    let mut neutrino_mean_energies = Vec::with_capacity(samples);
    // Sums, so that the spectra of all samples are not kept in memory
    let mut pdf_sum = vec![0.0; grid.len()];
    let mut pdf_square_sum = vec![0.0; grid.len()];
    for _ in 0..samples {
        let result = engine
            .compute_dataset(&sample_dataset(dataset, &mut random), grid)
            .expect("sampled positive endpoints/intensities valid");
        mean_energies.push(result.mean_energy_kev);
        neutrino_mean_energies.push(result.neutrino_mean_energy_kev);
        for (i, density) in result.total_beta_pdf.iter().enumerate() {
            pdf_sum[i] += density;
            pdf_square_sum[i] += density * density;
        }
    }

    let count = samples as f64;
    let pdf_variance = |(sum, square_sum): (&f64, &f64)| {
        let mean = sum / count;
        ((square_sum - count * mean * mean) / (count - 1.0)).max(0.0)
    };
    let variances = Variances {
        mean_energy: variance(&mean_energies),
        neutrino_mean_energy: variance(&neutrino_mean_energies),
        total_beta_pdf: pdf_sum
            .iter()
            .zip(&pdf_square_sum)
            .map(pdf_variance)
            .collect(),
    };
    Ok(variances.into_result(nominal, Some(Sampling { samples, seed })))
}

#[cfg(test)]
mod tests {
    use bspc_ensdf::parse_first_decay;

    use crate::config::PhysicsConfig;

    use super::*;

    const CO60_ENSDF: &str = concat!(
        " 60NI    60CO B- DECAY (5.2711 Y)                                               \n",
        " 60CO  P 0.0         5+                5.2711 Y  8              2823.07   21    \n",
        " 60NI  N 1.0         1.0       1         1.0                                    \n",
        " 60NI  L 1332.508  4 2+                                                         \n",
        " 60NI  B 1490.56   210.12     3          14.7                                2U \n",
        " 60NI  L 2505.748  5 4+                                                         \n",
        " 60NI  B 317.32    2199.88    3          7.51                                   \n",
    );

    #[test]
    fn linear_and_mc_uncertainty_propagation_agree_on_co60() {
        let co60 = parse_first_decay(CO60_ENSDF).expect("parse co60");
        let grid = EnergyGrid::linear_kev(0.0, 1500.0, 151).expect("grid");
        let engine = SpectrumEngine::new(PhysicsConfig::analytical());

        let lin = propagate_uncertainty_linear(&engine, &co60, &grid).expect("linear");
        let mc = propagate_uncertainty_mc(&engine, &co60, &grid, 40, Some(1729)).expect("mc");
        assert_eq!(lin.seed, None);
        assert_eq!(mc.seed, Some(1729));
        assert_ne!(random_seed(), random_seed());

        // Same seed reproduces the run exactly; the returned seed of a random run replays it.
        let mc_again = propagate_uncertainty_mc(&engine, &co60, &grid, 40, Some(1729)).expect("mc");
        assert_eq!(mc, mc_again);
        let mc_rand = propagate_uncertainty_mc(&engine, &co60, &grid, 8, None).expect("mc rand");
        let used = mc_rand.seed.expect("seed recorded");
        let mc_replay = propagate_uncertainty_mc(&engine, &co60, &grid, 8, Some(used)).expect("mc");
        assert_eq!(mc_rand, mc_replay);

        assert_eq!(lin.method, "linear");
        assert_eq!(lin.samples, 0);
        assert_eq!(mc.method, "monte_carlo");
        assert_eq!(mc.samples, 40);

        let sig_lin = lin.mean_energy_kev.sigma().expect("lin sigma");
        let sig_mc = mc.mean_energy_kev.sigma().expect("mc sigma");
        assert!(sig_lin > 0.0 && sig_lin < 2.0, "sig_lin={sig_lin}");
        assert!(sig_mc > 0.0 && sig_mc < 2.0, "sig_mc={sig_mc}");
        assert_eq!(lin.total_beta_pdf_1sigma.len(), 151);
        assert_eq!(mc.total_beta_pdf_1sigma.len(), 151);

        // Exact (zero-uncertainty) branches produce zero uncertainty cleanly
        let mut exact_ds = co60.clone();
        for br in &mut exact_ds.branches {
            br.endpoint_kev = br.endpoint_kev.map(|u| Uncertain::exact(u.value));
            br.intensity_percent = br.intensity_percent.map(|u| Uncertain::exact(u.value));
        }
        let lin_ex = propagate_uncertainty_linear(&engine, &exact_ds, &grid).expect("lin exact");
        let mc_ex = propagate_uncertainty_mc(&engine, &exact_ds, &grid, 4, Some(1)).expect("mc");
        assert!(lin_ex.mean_energy_kev.sigma().expect("0").abs() < 1e-15);
        assert!(mc_ex.mean_energy_kev.sigma().expect("0").abs() < 1e-15);

        // The intensity of a single branch has no effect, because the spectrum is normalized
        let mut single = co60;
        single.branches.truncate(1);
        let with_intensity = propagate_uncertainty_linear(&engine, &single, &grid).expect("one");
        single.branches[0].intensity_percent = Some(Uncertain::exact(1.0));
        let without = propagate_uncertainty_linear(&engine, &single, &grid).expect("one");
        assert!(with_intensity.mean_energy_kev.sigma().expect("sigma") > 0.0);
        assert_eq!(
            with_intensity.mean_energy_kev.sigma(),
            without.mean_energy_kev.sigma()
        );

        // Error propagation on invalid dataset
        exact_ds.branches.clear();
        assert!(propagate_uncertainty_linear(&engine, &exact_ds, &grid).is_err());
        assert!(propagate_uncertainty_mc(&engine, &exact_ds, &grid, 4, Some(1)).is_err());
    }
}
