//! Reader for the beta spectra that `BetaShape` 2.2 calculates for the IAEA `LiveChart`.

use std::collections::BTreeMap;

use bspc_ensdf::{
    BranchContinuation, DecayBranch, DecayDataset, NormalizationRecord, ParentRecord,
};
use bspc_types::constants::ELECTRON_MASS_KEV;
use bspc_types::{AtomicNumber, DecayMode, MassNumber, Nuclide, TransitionClass, Uncertain};
use serde::Deserialize;

/// Spectra and branches of one parent nuclide, by decay mode (`bm` or `bp`).
#[derive(Debug, Deserialize)]
pub struct LiveChartFile {
    pub nuclide: String,
    #[serde(default)]
    pub bin_beta: BTreeMap<String, Vec<BinRow>>,
    #[serde(default)]
    pub decay_rads: BTreeMap<String, Vec<BranchRow>>,
}

impl LiveChartFile {
    /// Beta-minus branches and spectrum of the parent ground state.
    pub fn beta_minus(&self) -> (DecayDataset, Reference) {
        let decay = build_dataset(&self.decay_rads["bm"], DecayMode::BetaMinus);
        let decay = decay.unwrap_or_else(|| panic!("{}: no beta-minus branch", self.nuclide));
        (decay, read_reference(&self.bin_beta["bm"]))
    }
}

#[derive(Debug, Deserialize)]
pub struct BinRow {
    p_energy: String,
    bin_en: String,
    dn_de: String,
}

#[derive(Debug, Deserialize)]
pub struct BranchRow {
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
pub struct Reference {
    pub energy_kev: Vec<f64>,
    pub density: Vec<f64>,
}

fn is_ground_state(p_energy: &str) -> bool {
    p_energy.trim().parse::<f64>().is_ok_and(|e| e == 0.0)
}

/// Read the ground-state spectrum above `E = 0`.
///
/// Files can also hold an isomer's spectrum, which must not be mixed in. The `E = 0` point is left
/// out because atomic exchange makes a rise there that is much narrower than one bin, so the
/// trapezoid rule would give it too much weight.
pub fn read_reference(rows: &[BinRow]) -> Reference {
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
pub fn build_dataset(rows: &[BranchRow], mode: DecayMode) -> Option<DecayDataset> {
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
