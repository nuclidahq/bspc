//! Python bindings for `bspc` powered by PyO3 and `rust-numpy`.

use std::fs;
use std::sync::Arc;

use bspc_engine::{
    BranchResult as RustBranchResult, DecayResult as RustDecayResult,
    EcBranchOutput as RustEcBranchOutput, PhysicsConfig as RustPhysicsConfig,
    SpectrumEngine as RustSpectrumEngine, UncertaintyResult as RustUncertaintyResult,
    propagate_uncertainty_linear, propagate_uncertainty_mc,
};
use bspc_ensdf::{
    DecayDataset as RustDecayDataset, ReferenceTable as RustReferenceTable, parse_ensdf,
};
use bspc_nuclear::ExperimentalShapeRegistry as RustShapeRegistry;
use bspc_physics::{
    AtomicRelaxationResult as RustRelaxationResult, InternalBremsstrahlungResult as RustIbResult,
};
use bspc_types::{EnergyGrid as RustEnergyGrid, TransitionClass};
use numpy::{PyArray1, ToPyArray};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Return the compiled Rust engine version string.
#[pyfunction]
fn version() -> &'static str {
    bspc_engine::VERSION
}

/// Strictly increasing kinetic energy grid in keV.
#[pyclass(name = "EnergyGrid")]
#[derive(Clone)]
pub struct PyEnergyGrid {
    inner: RustEnergyGrid,
}

#[pymethods]
impl PyEnergyGrid {
    /// Construct a uniform linear energy grid in keV.
    #[staticmethod]
    fn linear_kev(min_kev: f64, max_kev: f64, count: usize) -> PyResult<Self> {
        RustEnergyGrid::linear_kev(min_kev, max_kev, count)
            .map(|inner| Self { inner })
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Construct a validated energy grid from a list of kinetic energies in keV.
    #[staticmethod]
    fn from_list(energies_kev: Vec<f64>) -> PyResult<Self> {
        RustEnergyGrid::from_vec(energies_kev)
            .map(|inner| Self { inner })
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Return the grid points as a 1D NumPy `float64` array in keV.
    fn as_kev<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.as_kev().to_pyarray(py)
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }
}

/// Physics configuration presets for `SpectrumEngine`.
#[pyclass(name = "PhysicsConfig", from_py_object)]
#[derive(Clone)]
pub struct PyPhysicsConfig {
    inner: RustPhysicsConfig,
}

#[pymethods]
impl PyPhysicsConfig {
    /// Fast analytical preset (finite size + Rose screening + Sirlin radiative + recoil).
    #[staticmethod]
    const fn analytical() -> Self {
        Self {
            inner: RustPhysicsConfig::analytical(),
        }
    }

    /// Standard numerical Dirac preset (uniform-sphere + Molière screening + Mougeot exchange + higher-order radiative).
    #[staticmethod]
    const fn standard_dirac() -> Self {
        Self {
            inner: RustPhysicsConfig::standard_dirac(),
        }
    }

    /// High-precision numerical Dirac preset (Fermi-2p + Molière screening + Löwdin exchange + higher-order radiative).
    #[staticmethod]
    const fn high_precision() -> Self {
        Self {
            inner: RustPhysicsConfig::high_precision(),
        }
    }

    /// Self-consistent relativistic DHFS preset (DHFS SCF + Löwdin exchange + higher-order radiative).
    #[staticmethod]
    const fn dhfs() -> Self {
        Self {
            inner: RustPhysicsConfig::dhfs(),
        }
    }

    /// Bare point-nucleus Fermi preset.
    #[staticmethod]
    const fn bare_fermi() -> Self {
        Self {
            inner: RustPhysicsConfig::bare_fermi(),
        }
    }
}

/// Parsed ENSDF decay dataset.
#[pyclass(name = "DecayDataset")]
#[derive(Clone)]
pub struct PyDecayDataset {
    inner: RustDecayDataset,
}

#[pymethods]
impl PyDecayDataset {
    /// Parse all beta/EC decay datasets from an ENSDF text string.
    #[staticmethod]
    fn parse_all(ensdf_text: &str) -> PyResult<Vec<Self>> {
        parse_ensdf(ensdf_text)
            .map(|v| v.into_iter().map(|inner| Self { inner }).collect())
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Parse all beta/EC decay datasets from an ENSDF file on disk.
    #[staticmethod]
    fn from_ensdf_file(path: &str) -> PyResult<Vec<Self>> {
        let text = fs::read_to_string(path).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Self::parse_all(&text)
    }

    /// Dataset identification string (DSID).
    #[getter]
    fn dsid(&self) -> &str {
        &self.inner.dsid
    }

    /// Parent nuclide symbol (e.g. `"90Sr"`).
    #[getter]
    fn parent(&self) -> String {
        self.inner.parent.nuclide.to_string()
    }

    /// Daughter nuclide symbol (e.g. `"90Y"`).
    #[getter]
    fn daughter(&self) -> String {
        self.inner.daughter.to_string()
    }
}

/// Computed observables and normalized spectra for a single beta branch.
#[pyclass(name = "BranchResult")]
pub struct PyBranchResult {
    inner: RustBranchResult,
}

#[pymethods]
impl PyBranchResult {
    /// Decay mode (`"BetaMinus"` or `"BetaPlus"`).
    #[getter]
    fn mode(&self) -> String {
        format!("{:?}", self.inner.mode)
    }

    /// Transition forbiddenness classification string.
    #[getter]
    fn transition_class(&self) -> String {
        match self.inner.transition_class {
            TransitionClass::Allowed => "Allowed".to_string(),
            TransitionClass::UniqueForbidden(n) => format!("{n}U"),
            TransitionClass::NonUniqueForbidden(n) => format!("{n}NU"),
        }
    }

    /// Endpoint kinetic energy in keV.
    #[getter]
    const fn endpoint_kev(&self) -> f64 {
        self.inner.endpoint_kev
    }

    /// Absolute branching intensity in percent.
    #[getter]
    const fn intensity_percent(&self) -> f64 {
        self.inner.intensity_percent
    }

    /// Mean beta kinetic energy in keV.
    #[getter]
    const fn mean_energy_kev(&self) -> f64 {
        self.inner.spectrum.mean_energy_kev
    }

    /// Mean energy in keV that stays in the electrons of the daughter atom.
    #[getter]
    const fn atomic_excitation_kev(&self) -> f64 {
        self.inner.spectrum.atomic_excitation_kev
    }

    /// Computed $\log_{10}(f t_{1/2})$ if half-life is available.
    #[getter]
    const fn log_ft(&self) -> Option<f64> {
        self.inner.spectrum.log_ft
    }

    /// Normalized beta PDF as a 1D NumPy `float64` array in $\text{keV}^{-1}$.
    #[getter]
    fn beta_pdf<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.spectrum.beta_pdf.to_pyarray(py)
    }

    /// Normalized neutrino PDF as a 1D NumPy `float64` array in $\text{keV}^{-1}$.
    #[getter]
    fn neutrino_pdf<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.spectrum.neutrino_pdf.to_pyarray(py)
    }
}

/// Computed observables for a single Electron Capture branch.
#[pyclass(name = "EcBranchResult")]
pub struct PyEcBranchResult {
    inner: RustEcBranchOutput,
}

#[pymethods]
impl PyEcBranchResult {
    /// Available EC transition energy $Q_{EC}^* = Q_{EC} - E_{\text{level}}$ in keV.
    #[getter]
    const fn q_ec_star_kev(&self) -> f64 {
        self.inner.q_ec_star_kev
    }

    /// Absolute EC branching intensity in percent.
    #[getter]
    const fn intensity_percent(&self) -> f64 {
        self.inner.intensity_percent
    }

    /// Total $K$-shell capture probability $P_K$.
    #[getter]
    const fn p_k(&self) -> f64 {
        self.inner.capture.p_k
    }

    /// Total $L$-shell capture probability $P_L$.
    #[getter]
    const fn p_l(&self) -> f64 {
        self.inner.capture.p_l
    }

    /// Total $M$-shell capture probability $P_M$.
    #[getter]
    const fn p_m(&self) -> f64 {
        self.inner.capture.p_m
    }

    /// Total $N$-shell and higher capture probability $P_{N+}$.
    #[getter]
    const fn p_n_plus(&self) -> f64 {
        self.inner.capture.p_n_plus
    }

    /// Theoretical $EC / \beta^+$ ratio when $Q_{EC}^* > 2 m_e c^2$.
    #[getter]
    const fn ec_to_beta_plus_ratio(&self) -> Option<f64> {
        self.inner.capture.ec_to_beta_plus_ratio
    }

    /// Computed $\log_{10}(f_{EC} t_{1/2})$ if half-life is available.
    #[getter]
    const fn log_ft(&self) -> Option<f64> {
        self.inner.capture.log_ft
    }

    /// Compute post-EC atomic relaxation (fluorescence X-rays and Auger electrons) for daughter $Z_d$.
    fn relaxation(&self, z_daughter: u8) -> PyAtomicRelaxationResult {
        PyAtomicRelaxationResult {
            inner: self.inner.relaxation(z_daughter),
        }
    }
}

/// Post-EC atomic vacancy relaxation yields (fluorescence X-rays and Auger electrons).
#[pyclass(name = "AtomicRelaxationResult")]
pub struct PyAtomicRelaxationResult {
    inner: RustRelaxationResult,
}

#[pymethods]
impl PyAtomicRelaxationResult {
    /// Daughter atomic number $Z_d$.
    #[getter]
    const fn z_daughter(&self) -> u8 {
        self.inner.z_daughter
    }

    /// $K$-shell fluorescence yield $\omega_K(Z_d)$.
    #[getter]
    const fn omega_k(&self) -> f64 {
        self.inner.omega_k
    }

    /// Mean $L$-shell fluorescence yield $\bar{\omega}_L(Z_d)$.
    #[getter]
    const fn omega_l(&self) -> f64 {
        self.inner.omega_l
    }

    /// Total $K$ X-rays per EC decay ($P_K \omega_K$).
    #[getter]
    const fn k_xray_per_ec(&self) -> f64 {
        self.inner.k_xray_per_ec
    }

    /// $K_\alpha$ X-rays per EC decay.
    #[getter]
    const fn k_alpha_per_ec(&self) -> f64 {
        self.inner.k_alpha_per_ec
    }

    /// $K_\beta$ X-rays per EC decay.
    #[getter]
    const fn k_beta_per_ec(&self) -> f64 {
        self.inner.k_beta_per_ec
    }

    /// Characteristic $K_\alpha$ energy in keV.
    #[getter]
    const fn k_alpha_energy_kev(&self) -> f64 {
        self.inner.k_alpha_energy_kev
    }

    /// Characteristic $K_\beta$ energy in keV.
    #[getter]
    const fn k_beta_energy_kev(&self) -> f64 {
        self.inner.k_beta_energy_kev
    }

    /// $K$-Auger electrons per EC decay ($P_K (1 - \omega_K)$).
    #[getter]
    const fn k_auger_per_ec(&self) -> f64 {
        self.inner.k_auger_per_ec
    }

    /// Characteristic $K$-Auger kinetic energy in keV.
    #[getter]
    const fn k_auger_energy_kev(&self) -> f64 {
        self.inner.k_auger_energy_kev
    }

    /// Total $L$-shell vacancies per EC decay.
    #[getter]
    const fn total_l_vacancies_per_ec(&self) -> f64 {
        self.inner.total_l_vacancies_per_ec
    }

    /// Total $L$ X-rays per EC decay.
    #[getter]
    const fn l_xray_per_ec(&self) -> f64 {
        self.inner.l_xray_per_ec
    }

    /// Total $L$-Auger electrons per EC decay.
    #[getter]
    const fn l_auger_per_ec(&self) -> f64 {
        self.inner.l_auger_per_ec
    }
}

/// Internal bremsstrahlung (KUB + Lewis--Ford) photon spectrum accompanying beta decay.
#[pyclass(name = "InternalBremsstrahlungResult")]
pub struct PyInternalBremsstrahlungResult {
    inner: RustIbResult,
}

#[pymethods]
impl PyInternalBremsstrahlungResult {
    /// Photon energy grid $k$ in keV as a 1D NumPy `float64` array.
    #[getter]
    fn photon_energy_kev<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.photon_energy_kev.to_pyarray(py)
    }

    /// Differential photon yield $dN_{\text{IB}}/dk$ per beta decay per keV as a 1D NumPy array.
    #[getter]
    fn dn_dk_per_kev<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.dn_dk_per_kev.to_pyarray(py)
    }

    /// Total integrated internal bremsstrahlung photons per beta decay over the grid.
    #[getter]
    const fn total_photons(&self) -> f64 {
        self.inner.total_photons
    }

    /// Total mean internal bremsstrahlung energy emitted per beta decay in keV.
    #[getter]
    const fn total_energy_kev(&self) -> f64 {
        self.inner.total_energy_kev
    }
}

/// Intensity-weighted total decay spectrum and per-branch breakdown.
#[pyclass(name = "DecayResult")]
pub struct PyDecayResult {
    inner: RustDecayResult,
}

#[pymethods]
impl PyDecayResult {
    /// Dataset identification string.
    #[getter]
    fn dsid(&self) -> &str {
        &self.inner.dsid
    }

    /// Evaluation grid in keV as a 1D NumPy `float64` array.
    #[getter]
    fn energy_kev<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.energy_kev.to_pyarray(py)
    }

    /// Intensity-weighted total beta PDF as a 1D NumPy `float64` array in $\text{keV}^{-1}$.
    #[getter]
    fn total_beta_pdf<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.total_beta_pdf.to_pyarray(py)
    }

    /// Intensity-weighted total neutrino PDF as a 1D NumPy `float64` array in $\text{keV}^{-1}$.
    #[getter]
    fn total_neutrino_pdf<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.total_neutrino_pdf.to_pyarray(py)
    }

    /// Intensity-weighted mean beta kinetic energy in keV.
    #[getter]
    const fn mean_energy_kev(&self) -> f64 {
        self.inner.mean_energy_kev
    }

    /// Intensity-weighted mean neutrino energy in keV.
    #[getter]
    const fn neutrino_mean_energy_kev(&self) -> f64 {
        self.inner.neutrino_mean_energy_kev
    }

    /// Per-branch beta spectrum results.
    #[getter]
    fn branches(&self) -> Vec<PyBranchResult> {
        self.inner
            .branches
            .iter()
            .cloned()
            .map(|inner| PyBranchResult { inner })
            .collect()
    }

    /// Per-branch Electron Capture results.
    #[getter]
    fn ec_branches(&self) -> Vec<PyEcBranchResult> {
        self.inner
            .ec_branches
            .iter()
            .cloned()
            .map(|inner| PyEcBranchResult { inner })
            .collect()
    }

    /// Compute the accompanying internal bremsstrahlung (KUB + Lewis--Ford) photon spectrum on `photon_grid`.
    fn internal_bremsstrahlung(
        &self,
        photon_grid: &PyEnergyGrid,
    ) -> PyResult<PyInternalBremsstrahlungResult> {
        self.inner
            .internal_bremsstrahlung(&photon_grid.inner)
            .map(|inner| PyInternalBremsstrahlungResult { inner })
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

/// Propagated 1-sigma uncertainties for a decay spectrum calculation.
#[pyclass(name = "UncertaintyResult")]
pub struct PyUncertaintyResult {
    inner: RustUncertaintyResult,
}

#[pymethods]
impl PyUncertaintyResult {
    /// Nominal decay spectrum result.
    #[getter]
    fn nominal(&self) -> PyDecayResult {
        PyDecayResult {
            inner: self.inner.nominal.clone(),
        }
    }

    /// Mean beta kinetic energy in keV.
    #[getter]
    const fn mean_energy_kev(&self) -> f64 {
        self.inner.mean_energy_kev.value
    }

    /// Propagated 1-sigma uncertainty on mean beta kinetic energy in keV.
    #[getter]
    fn mean_energy_sigma_kev(&self) -> f64 {
        self.inner.mean_energy_kev.sigma().unwrap_or(0.0)
    }

    /// Propagated 1-sigma uncertainty on mean neutrino energy in keV.
    #[getter]
    fn neutrino_mean_energy_sigma_kev(&self) -> f64 {
        self.inner.neutrino_mean_energy_kev.sigma().unwrap_or(0.0)
    }

    /// Per-bin 1-sigma uncertainty band on `total_beta_pdf` as a 1D NumPy `float64` array.
    #[getter]
    fn total_beta_pdf_1sigma<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.total_beta_pdf_1sigma.to_pyarray(py)
    }

    /// Propagation method (`"linear"` or `"monte_carlo"`).
    #[getter]
    fn method(&self) -> &str {
        &self.inner.method
    }

    /// Number of Monte Carlo samples (`0` for linear sensitivity propagation).
    #[getter]
    const fn samples(&self) -> usize {
        self.inner.samples
    }

    /// Seed used for Monte Carlo sampling (`None` for linear propagation); pass it back to reproduce a run.
    #[getter]
    const fn seed(&self) -> Option<u64> {
        self.inner.seed
    }
}

/// High-level beta-spectrum calculation engine.
#[pyclass(name = "SpectrumEngine")]
pub struct PySpectrumEngine {
    inner: RustSpectrumEngine,
}

#[pymethods]
impl PySpectrumEngine {
    /// Construct a `SpectrumEngine` from a `PhysicsConfig`, optional LiveChart reference CSV path,
    /// and optional custom JSON nuclear shape-factor / NME table string.
    #[new]
    #[pyo3(signature = (config=None, reference_csv_path=None, nme_json=None))]
    fn new(
        config: Option<PyPhysicsConfig>,
        reference_csv_path: Option<&str>,
        nme_json: Option<&str>,
    ) -> PyResult<Self> {
        let cfg = config.map_or_else(RustPhysicsConfig::analytical, |c| c.inner);
        let mut engine = RustSpectrumEngine::new(cfg);
        if let Some(path) = reference_csv_path {
            let csv = fs::read_to_string(path).map_err(|e| PyValueError::new_err(e.to_string()))?;
            let tbl = RustReferenceTable::from_livechart_csv(&csv)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            engine = engine.with_reference_table(Arc::new(tbl));
        }
        if let Some(json_str) = nme_json {
            let reg = RustShapeRegistry::from_json(json_str)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            engine = engine.with_nme_provider(Arc::new(reg));
        }
        Ok(Self { inner: engine })
    }

    /// Compute the total and per-branch beta spectrum for `dataset` on `grid`.
    fn compute(&self, dataset: &PyDecayDataset, grid: &PyEnergyGrid) -> PyResult<PyDecayResult> {
        self.inner
            .compute_dataset(&dataset.inner, &grid.inner)
            .map(|inner| PyDecayResult { inner })
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Compute spectrum with linear (`n_samples == 0`) or Monte Carlo (`n_samples > 0`) uncertainty propagation.
    /// With `seed=None` a random seed is used; the seed used is returned on the result.
    #[pyo3(signature = (dataset, grid, n_samples=0, seed=None))]
    fn compute_with_uncertainty(
        &self,
        dataset: &PyDecayDataset,
        grid: &PyEnergyGrid,
        n_samples: usize,
        seed: Option<u64>,
    ) -> PyResult<PyUncertaintyResult> {
        let res = if n_samples == 0 {
            propagate_uncertainty_linear(&self.inner, &dataset.inner, &grid.inner)
        } else {
            propagate_uncertainty_mc(&self.inner, &dataset.inner, &grid.inner, n_samples, seed)
        };
        res.map(|inner| PyUncertaintyResult { inner })
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

/// Python extension module `bspc._bspc`.
#[pymodule]
fn _bspc(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_class::<PyEnergyGrid>()?;
    m.add_class::<PyPhysicsConfig>()?;
    m.add_class::<PyDecayDataset>()?;
    m.add_class::<PyBranchResult>()?;
    m.add_class::<PyEcBranchResult>()?;
    m.add_class::<PyAtomicRelaxationResult>()?;
    m.add_class::<PyInternalBremsstrahlungResult>()?;
    m.add_class::<PyDecayResult>()?;
    m.add_class::<PyUncertaintyResult>()?;
    m.add_class::<PySpectrumEngine>()?;
    Ok(())
}
