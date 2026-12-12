//! Structured ENSDF decay-scheme models and resolved decay branches.

use bspc_types::{DecayMode, Diagnostic, Nuclide, SpinParity, TransitionClass, Uncertain};
use serde::{Deserialize, Serialize};

/// Parent nucleus record (`P`) from an ENSDF decay dataset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParentRecord {
    /// Parent nuclide $(Z, A)$.
    pub nuclide: Nuclide,
    /// Parent excitation energy in keV (`0.0` for ground state).
    pub level_energy_kev: Uncertain,
    /// Optional ENSDF floating-band energy offset suffix (e.g. `"+X"`, `"+Y"`).
    #[serde(default)]
    pub energy_offset: Option<String>,
    /// Candidate spin-parity assignments of the parent state.
    pub spin_parities: Vec<SpinParity>,
    /// Parent half-life in seconds.
    pub half_life_sec: Option<Uncertain>,
    /// Decay $Q$-value in keV ($Q_{\beta^-}$ or $Q_{\text{EC}}$).
    pub q_value_kev: Option<Uncertain>,
}

/// Normalization record (`N`) scaling relative intensities to per-100 parent decays.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NormalizationRecord {
    /// Multiplier for relative $\beta^-$ / $\beta^+$ / EC intensities (`NB`).
    pub nb: f64,
    /// Branching ratio of this decay mode (`BR`).
    pub br: f64,
}

impl Default for NormalizationRecord {
    fn default() -> Self {
        Self { nb: 1.0, br: 1.0 }
    }
}

/// Daughter nuclear level (`L`) populated by beta or EC decay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DaughterLevel {
    /// Daughter level excitation energy in keV.
    pub energy_kev: Uncertain,
    /// Optional ENSDF floating-band energy offset suffix (e.g. `"+X"`).
    #[serde(default)]
    pub energy_offset: Option<String>,
    /// Candidate spin-parity assignments of the daughter level.
    pub spin_parities: Vec<SpinParity>,
}

/// Evaluated metadata parsed from ENSDF continuation records (`2B`, `S B`, `2E`, `S E`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct BranchContinuation {
    /// Evaluated average $\beta^\pm$ kinetic energy (`EAV`) in keV.
    pub eav_kev: Option<Uncertain>,
    /// Evaluated K-shell electron capture fraction (`CK`).
    pub ck: Option<Uncertain>,
    /// Evaluated L-shell electron capture fraction (`CL`).
    pub cl: Option<Uncertain>,
    /// Evaluated M-shell electron capture fraction (`CM`).
    pub cm: Option<Uncertain>,
    /// Evaluated M+ or N+ higher-shell capture fraction (`CM+` / `CN+`).
    pub cnp: Option<Uncertain>,
}

impl BranchContinuation {
    /// Returns `true` if no continuation fields are populated.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.eav_kev.is_none()
            && self.ck.is_none()
            && self.cl.is_none()
            && self.cm.is_none()
            && self.cnp.is_none()
    }
}

/// A resolved individual beta-minus, beta-plus, or electron-capture branch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecayBranch {
    /// Decay mode (`BetaMinus`, `BetaPlus`, or `ElectronCapture`).
    pub mode: DecayMode,
    /// Populated daughter level energy in keV.
    pub daughter_level_kev: Uncertain,
    /// Optional ENSDF floating-band energy offset suffix on the daughter level (e.g. `"+X"`).
    #[serde(default)]
    pub daughter_level_offset: Option<String>,
    /// Candidate spin-parities of the daughter level.
    pub daughter_spin_parities: Vec<SpinParity>,
    /// Maximum kinetic energy (endpoint) in keV for $\beta^\pm$, or available transition energy for EC.
    pub endpoint_kev: Option<Uncertain>,
    /// Absolute branching intensity in percent (0..=100 per parent decay).
    pub intensity_percent: Option<Uncertain>,
    /// Evaluated $\log ft$ from ENSDF (if present).
    pub log_ft: Option<Uncertain>,
    /// Resolved transition forbiddenness classification.
    pub transition_class: TransitionClass,
    /// Raw ENSDF uniqueness flag (e.g. `"1U"`, `"2U"`), if present.
    pub ensdf_uniqueness: Option<String>,
    /// Evaluated continuation metadata (`EAV`, `CK`, `CL`, `CM`, `CN+`), if present.
    #[serde(default)]
    pub continuation: BranchContinuation,
    /// Diagnostics emitted while resolving this branch (no silent fallbacks).
    pub diagnostics: Vec<Diagnostic>,
}

/// A complete parsed ENSDF decay dataset (e.g. `90SR B- DECAY (28.80 Y)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecayDataset {
    /// Dataset identification string (DSID).
    pub dsid: String,
    /// Daughter nuclide $(Z, A)$.
    pub daughter: Nuclide,
    /// Parent record (`P`).
    pub parent: ParentRecord,
    /// Normalization record (`N`).
    pub normalization: NormalizationRecord,
    /// All resolved $\beta^-$, $\beta^+$, and EC branches.
    pub branches: Vec<DecayBranch>,
}
