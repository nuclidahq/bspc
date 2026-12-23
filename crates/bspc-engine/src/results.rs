//! Results of a decay dataset: beta branches, electron-capture branches, and the summed spectrum.

use bspc_ensdf::DecayDataset;
use bspc_physics::{
    AtomicRelaxationResult, BranchSpectrum, EcBranchResult, InternalBremsstrahlungResult,
    compute_ec_relaxation, compute_internal_bremsstrahlung,
};
use bspc_types::{DecayMode, EnergyGrid, Nuclide, TransitionClass};

use crate::error::EngineError;

/// Computed result for an individual beta branch within a decay dataset.
#[derive(Debug, Clone, PartialEq)]
pub struct BranchResult {
    /// Decay mode (`BetaMinus` or `BetaPlus`).
    pub mode: DecayMode,
    /// Transition forbiddenness classification.
    pub transition_class: TransitionClass,
    /// Daughter level excitation energy in keV.
    pub daughter_level_kev: f64,
    /// Maximum kinetic energy (endpoint) in keV.
    pub endpoint_kev: f64,
    /// Absolute branching intensity in percent.
    pub intensity_percent: f64,
    /// Computed branch spectrum and observables.
    pub spectrum: BranchSpectrum,
}

/// Computed result for an individual Electron Capture branch within a decay dataset.
#[derive(Debug, Clone, PartialEq)]
pub struct EcBranchOutput {
    /// Transition forbiddenness classification.
    pub transition_class: TransitionClass,
    /// Daughter level excitation energy in keV.
    pub daughter_level_kev: f64,
    /// Available EC transition energy $Q_{EC}^* = Q_{EC} - E_{\text{level}}$ in keV.
    pub q_ec_star_kev: f64,
    /// Absolute EC branching intensity in percent.
    pub intensity_percent: f64,
    /// Computed relativistic shell capture probabilities and optional $EC/\beta^+$ ratio.
    pub capture: EcBranchResult,
}

impl EcBranchOutput {
    /// Compute post-EC atomic relaxation (fluorescence X-rays & Auger electrons) for this branch.
    pub fn relaxation(&self, z_daughter: u8) -> AtomicRelaxationResult {
        compute_ec_relaxation(z_daughter, &self.capture)
    }
}

/// Intensity-weighted total decay spectrum and per-branch breakdown (beta and EC).
#[derive(Debug, Clone, PartialEq)]
pub struct DecayResult {
    /// Dataset identification string.
    pub dsid: String,
    /// Parent nuclide.
    pub parent: Nuclide,
    /// Daughter nuclide.
    pub daughter: Nuclide,
    /// Evaluation energy grid in keV.
    pub energy_kev: Vec<f64>,
    /// Intensity-weighted total normalized $\beta^\pm$ PDF ($\int N_\beta(E)\,dE = 1$ across beta branches).
    pub total_beta_pdf: Vec<f64>,
    /// Intensity-weighted total normalized neutrino/antineutrino PDF.
    pub total_neutrino_pdf: Vec<f64>,
    /// Intensity-weighted mean $\beta^\pm$ kinetic energy $\langle E_\beta \rangle$ in keV.
    pub mean_energy_kev: f64,
    /// Intensity-weighted mean neutrino energy $\langle E_\nu \rangle$ in keV.
    pub neutrino_mean_energy_kev: f64,
    /// Sum of absolute beta branching intensities in percent.
    pub total_beta_intensity_percent: f64,
    /// Per-branch $\beta^\pm$ spectrum results.
    pub branches: Vec<BranchResult>,
    /// Per-branch Electron Capture results.
    pub ec_branches: Vec<EcBranchOutput>,
}

impl DecayResult {
    /// Sum the `branches` of `dataset`, weighted by their intensities.
    pub(crate) fn from_branches(
        dataset: &DecayDataset,
        grid: &EnergyGrid,
        branches: Vec<BranchResult>,
        ec_branches: Vec<EcBranchOutput>,
    ) -> Self {
        let mut result = Self {
            dsid: dataset.dsid.clone(),
            parent: dataset.parent.nuclide,
            daughter: dataset.daughter,
            energy_kev: grid.as_kev().to_vec(),
            total_beta_pdf: vec![0.0; grid.len()],
            total_neutrino_pdf: vec![0.0; grid.len()],
            mean_energy_kev: 0.0,
            neutrino_mean_energy_kev: 0.0,
            total_beta_intensity_percent: branches.iter().map(|b| b.intensity_percent).sum(),
            branches: Vec::new(),
            ec_branches,
        };
        // Every branch has a positive intensity, so the total is zero only without beta branches.
        for branch in &branches {
            let weight = branch.intensity_percent / result.total_beta_intensity_percent;
            let spectrum = &branch.spectrum;
            result.mean_energy_kev += weight * spectrum.mean_energy_kev;
            result.neutrino_mean_energy_kev += weight * spectrum.neutrino_mean_energy_kev;
            add_scaled(&mut result.total_beta_pdf, weight, &spectrum.beta_pdf);
            add_scaled(
                &mut result.total_neutrino_pdf,
                weight,
                &spectrum.neutrino_pdf,
            );
        }
        result.branches = branches;
        result
    }

    /// Compute the intensity-weighted internal bremsstrahlung (IB) photon spectrum
    /// (Knipp--Uhlenbeck--Bloch + Lewis--Ford) accompanying all $\beta^\pm$ branches.
    pub fn internal_bremsstrahlung(
        &self,
        photon_grid: &EnergyGrid,
    ) -> Result<InternalBremsstrahlungResult, EngineError> {
        if self.branches.is_empty() {
            return Err(EngineError::NoBetaBranches(self.dsid.clone()));
        }
        let n = photon_grid.len();
        let mut total_dn_dk = vec![0.0; n];
        let mut total_photons = 0.0;
        let mut total_e_ib = 0.0;
        let z_d = self.daughter.z().value();
        for br in &self.branches {
            let w = br.intensity_percent / self.total_beta_intensity_percent;
            let ib = compute_internal_bremsstrahlung(
                z_d,
                br.mode,
                br.endpoint_kev,
                &self.energy_kev,
                &br.spectrum.beta_pdf,
                photon_grid,
            )
            .expect("validated beta branch");
            add_scaled(&mut total_dn_dk, w, &ib.dn_dk_per_kev);
            total_photons += w * ib.total_photons;
            total_e_ib += w * ib.total_energy_kev;
        }
        Ok(InternalBremsstrahlungResult {
            photon_energy_kev: photon_grid.as_kev().to_vec(),
            dn_dk_per_kev: total_dn_dk,
            total_photons,
            total_energy_kev: total_e_ib,
        })
    }
}

/// Add `weight` $\times$ `values` to `total`, element by element.
fn add_scaled(total: &mut [f64], weight: f64, values: &[f64]) {
    for (acc, &val) in total.iter_mut().zip(values) {
        *acc += weight * val;
    }
}
