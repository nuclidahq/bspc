//! Linear sensitivity and seeded Monte Carlo uncertainty propagation for ENSDF decay spectra.
//!
//! Propagates evaluated ENSDF endpoint ($E_0 \pm \sigma_{E_0}$) and branching-intensity
//! ($I_\beta \pm \sigma_{I_\beta}$) uncertainties into 1-sigma uncertainty bands on the
//! total $\beta^\pm$ PDF, mean kinetic energy $\langle E_\beta \rangle$, and mean neutrino energy.

use std::collections::hash_map::RandomState;
use std::f64::consts::TAU;
use std::hash::BuildHasher;
use std::sync::atomic::{AtomicU64, Ordering};

use bspc_ensdf::DecayDataset;
use bspc_types::{EnergyGrid, Uncertain};

use crate::engine::SpectrumEngine;
use crate::error::EngineError;
use crate::results::DecayResult;

/// Generate a non-deterministic 64-bit random seed from OS entropy (`RandomState`)
/// mixed with a monotonic counter so consecutive calls are distinct.
pub fn random_seed() -> u64 {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    RandomState::new().hash_one(seq)
}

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

/// Deterministic SplitMix64 PRNG for reproducible Monte Carlo uncertainty propagation.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform sample in `(0, 1)`.
    fn next_unit(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / (1u64 << 53) as f64)
    }

    /// Standard normal sample $\mathcal{N}(0, 1)$ via Box-Muller transform.
    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_unit();
        let u2 = self.next_unit();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }
}

/// Propagate ENSDF endpoint and branching-intensity uncertainties via central finite-difference
/// linear sensitivity analysis.
pub fn propagate_uncertainty_linear(
    engine: &SpectrumEngine,
    dataset: &DecayDataset,
    grid: &EnergyGrid,
) -> Result<UncertaintyResult, EngineError> {
    let nominal = engine.compute_dataset(dataset, grid)?;
    let n_pts = grid.len();
    let mut var_pdf = vec![0.0; n_pts];
    let mut var_mean = 0.0;
    let mut var_nu_mean = 0.0;

    for (idx, branch) in dataset.branches.iter().enumerate() {
        // Endpoint sensitivity
        if let Some(ep) = branch.endpoint_kev
            && let Some(sig) = ep.sigma()
            && sig > 0.0
        {
            let h = sig.min(0.1 * ep.value);
            let mut ds_plus = dataset.clone();
            let mut ds_minus = dataset.clone();
            ds_plus.branches[idx].endpoint_kev = Some(Uncertain::exact(ep.value + h));
            ds_minus.branches[idx].endpoint_kev = Some(Uncertain::exact(ep.value - h));
            let res_p = engine
                .compute_dataset(&ds_plus, grid)
                .expect("perturbed endpoint valid");
            let res_m = engine
                .compute_dataset(&ds_minus, grid)
                .expect("perturbed endpoint valid");
            let scale = sig / (2.0 * h);
            let dm = (res_p.mean_energy_kev - res_m.mean_energy_kev) * scale;
            let dnu = (res_p.neutrino_mean_energy_kev - res_m.neutrino_mean_energy_kev) * scale;
            var_mean += dm * dm;
            var_nu_mean += dnu * dnu;
            for i in 0..n_pts {
                let dp = (res_p.total_beta_pdf[i] - res_m.total_beta_pdf[i]) * scale;
                var_pdf[i] += dp * dp;
            }
        }

        // Branching intensity sensitivity (relevant for multi-branch decays)
        if let Some(ib) = branch.intensity_percent
            && let Some(sig) = ib.sigma()
            && sig > 0.0
            && dataset.branches.len() > 1
        {
            let h = sig.min(0.1 * ib.value);
            let mut ds_plus = dataset.clone();
            let mut ds_minus = dataset.clone();
            ds_plus.branches[idx].intensity_percent = Some(Uncertain::exact(ib.value + h));
            ds_minus.branches[idx].intensity_percent = Some(Uncertain::exact(ib.value - h));
            let res_p = engine
                .compute_dataset(&ds_plus, grid)
                .expect("perturbed intensity valid");
            let res_m = engine
                .compute_dataset(&ds_minus, grid)
                .expect("perturbed intensity valid");
            let scale = sig / (2.0 * h);
            let dm = (res_p.mean_energy_kev - res_m.mean_energy_kev) * scale;
            let dnu = (res_p.neutrino_mean_energy_kev - res_m.neutrino_mean_energy_kev) * scale;
            var_mean += dm * dm;
            var_nu_mean += dnu * dnu;
            for i in 0..n_pts {
                let dp = (res_p.total_beta_pdf[i] - res_m.total_beta_pdf[i]) * scale;
                var_pdf[i] += dp * dp;
            }
        }
    }

    let total_beta_pdf_1sigma = var_pdf.into_iter().map(f64::sqrt).collect();
    Ok(UncertaintyResult {
        mean_energy_kev: Uncertain::symmetric(nominal.mean_energy_kev, var_mean.sqrt()),
        neutrino_mean_energy_kev: Uncertain::symmetric(
            nominal.neutrino_mean_energy_kev,
            var_nu_mean.sqrt(),
        ),
        total_beta_pdf_1sigma,
        nominal,
        method: "linear".to_string(),
        samples: 0,
        seed: None,
    })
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
    let n_pts = grid.len();
    let seed = seed.unwrap_or_else(random_seed);
    let mut rng = SplitMix64::new(seed);

    let mut mean_vals = Vec::with_capacity(samples);
    let mut nu_vals = Vec::with_capacity(samples);
    let mut pdf_sum = vec![0.0; n_pts];
    let mut pdf_sq_sum = vec![0.0; n_pts];

    for _ in 0..samples {
        let mut sampled = dataset.clone();
        for br in &mut sampled.branches {
            if let Some(ep) = br.endpoint_kev
                && let Some(sig) = ep.sigma()
            {
                let v = (ep.value + sig * rng.next_normal()).max(1.0e-3);
                br.endpoint_kev = Some(Uncertain::exact(v));
            }
            if let Some(ib) = br.intensity_percent
                && let Some(sig) = ib.sigma()
            {
                let v = (ib.value + sig * rng.next_normal()).max(1.0e-6);
                br.intensity_percent = Some(Uncertain::exact(v));
            }
        }
        let res = engine
            .compute_dataset(&sampled, grid)
            .expect("sampled positive endpoints/intensities valid");
        mean_vals.push(res.mean_energy_kev);
        nu_vals.push(res.neutrino_mean_energy_kev);
        for i in 0..n_pts {
            let p = res.total_beta_pdf[i];
            pdf_sum[i] += p;
            pdf_sq_sum[i] += p * p;
        }
    }

    let n_f = samples as f64;
    let denom = (samples - 1) as f64;
    let std_dev = |vals: &[f64]| -> f64 {
        let m: f64 = vals.iter().sum::<f64>() / n_f;
        let v: f64 = vals.iter().map(|&x| (x - m) * (x - m)).sum::<f64>() / denom;
        v.sqrt()
    };
    let sig_mean = std_dev(&mean_vals);
    let sig_nu = std_dev(&nu_vals);
    let mut total_beta_pdf_1sigma = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        let m = pdf_sum[i] / n_f;
        let var = ((pdf_sq_sum[i] - n_f * m * m) / denom).max(0.0);
        total_beta_pdf_1sigma.push(var.sqrt());
    }

    Ok(UncertaintyResult {
        mean_energy_kev: Uncertain::symmetric(nominal.mean_energy_kev, sig_mean),
        neutrino_mean_energy_kev: Uncertain::symmetric(nominal.neutrino_mean_energy_kev, sig_nu),
        total_beta_pdf_1sigma,
        nominal,
        method: "monte_carlo".to_string(),
        samples,
        seed: Some(seed),
    })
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
        let mut exact_ds = co60;
        for br in &mut exact_ds.branches {
            br.endpoint_kev = br.endpoint_kev.map(|u| Uncertain::exact(u.value));
            br.intensity_percent = br.intensity_percent.map(|u| Uncertain::exact(u.value));
        }
        let lin_ex = propagate_uncertainty_linear(&engine, &exact_ds, &grid).expect("lin exact");
        let mc_ex = propagate_uncertainty_mc(&engine, &exact_ds, &grid, 4, Some(1)).expect("mc");
        assert!(lin_ex.mean_energy_kev.sigma().expect("0").abs() < 1e-15);
        assert!(mc_ex.mean_energy_kev.sigma().expect("0").abs() < 1e-15);

        // Error propagation on invalid dataset
        exact_ds.branches.clear();
        assert!(propagate_uncertainty_linear(&engine, &exact_ds, &grid).is_err());
        assert!(propagate_uncertainty_mc(&engine, &exact_ds, &grid, 4, Some(1)).is_err());
    }
}
