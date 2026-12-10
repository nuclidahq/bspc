//! Reference nuclear & atomic data loaders:
//! - AME2020 + NUBASE2020 + Angeli-Marinova (2013) RMS nuclear charge radii (from IAEA LiveChart CSV).
//! - Atomic subshell binding energies ($K, L_1, L_2, L_3, M_1$) for Electron Capture thresholds.

use std::collections::HashMap;

use bspc_types::{AtomicNumber, MassNumber, Nuclide};
use serde::{Deserialize, Serialize};

use crate::error::EnsdfError;

/// Atomic subshell identifier for Electron Capture and atomic exchange.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Subshell {
    /// $1s_{1/2}$ ($K$ shell, $\kappa = -1$).
    K,
    /// $2s_{1/2}$ ($L_1$ subshell, $\kappa = -1$).
    L1,
    /// $2p_{1/2}$ ($L_2$ subshell, $\kappa = +1$).
    L2,
    /// $2p_{3/2}$ ($L_3$ subshell, $\kappa = -2$).
    L3,
    /// $3s_{1/2}$ ($M_1$ subshell, $\kappa = -1$).
    M1,
}

/// Ground-state nuclear reference entry loaded from AME2020 + Angeli-Marinova (2013) CSV.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroundStateRef {
    /// Nuclide $(Z, A)$.
    pub nuclide: Nuclide,
    /// Experimental RMS nuclear charge radius in fm (Angeli & Marinova 2013), if measured.
    pub charge_radius_fm: Option<f64>,
    /// Uncertainty on `charge_radius_fm` in fm.
    pub charge_radius_unc_fm: Option<f64>,
    /// AME2020 $Q_{\beta^-}$ in keV, if available.
    pub q_beta_minus_kev: Option<f64>,
    /// AME2020 $Q_{\text{EC}}$ in keV, if available.
    pub q_ec_kev: Option<f64>,
    /// Atomic mass in micro-u (AME2020), if available.
    pub atomic_mass_micro_u: Option<f64>,
}

/// Lookup table of ground-state nuclear reference properties keyed by `Nuclide`.
#[derive(Debug, Clone, Default)]
pub struct ReferenceTable {
    entries: HashMap<Nuclide, GroundStateRef>,
}

fn parse_opt_f64(field: Option<&str>) -> Option<f64> {
    let s = field?.trim();
    if s.is_empty() {
        return None;
    }
    s.parse().ok()
}

fn find_columns<const N: usize>(
    headers: &[&str],
    names: [&str; N],
) -> Result<[usize; N], EnsdfError> {
    let mut out = [0usize; N];
    for (slot, name) in out.iter_mut().zip(names) {
        *slot = headers
            .iter()
            .position(|&h| h == name)
            .ok_or_else(|| EnsdfError::InvalidCsv(format!("missing column '{name}'")))?;
    }
    Ok(out)
}

impl ReferenceTable {
    /// Parse an IAEA LiveChart `ground_states` CSV containing AME2020 and Angeli-Marinova (2013) data.
    pub fn from_livechart_csv(csv_text: &str) -> Result<Self, EnsdfError> {
        let mut lines = csv_text.lines();
        let header_line = lines
            .next()
            .ok_or_else(|| EnsdfError::InvalidCsv("empty CSV".to_string()))?;
        let headers: Vec<&str> = header_line.split(',').map(str::trim).collect();

        let [i_z, i_n, i_r, i_ur, i_qbm, i_qec, i_am] = find_columns(
            &headers,
            ["z", "n", "radius", "unc_r", "qbm", "qec", "atomic_mass"],
        )?;

        let mut entries = HashMap::new();
        for line in lines {
            if line.trim().is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split(',').collect();
            let Some(z_val) = cols.get(i_z).and_then(|s| s.trim().parse::<u8>().ok()) else {
                continue;
            };
            let Some(n_val) = cols.get(i_n).and_then(|s| s.trim().parse::<u16>().ok()) else {
                continue;
            };
            let a_val = u16::from(z_val) + n_val;
            let (Ok(z), Ok(a)) = (AtomicNumber::new(z_val), MassNumber::new(a_val)) else {
                continue;
            };
            let nuclide = Nuclide::new(z, a).expect("a = z + n >= z");
            entries.insert(
                nuclide,
                GroundStateRef {
                    nuclide,
                    charge_radius_fm: parse_opt_f64(cols.get(i_r).copied()),
                    charge_radius_unc_fm: parse_opt_f64(cols.get(i_ur).copied()),
                    q_beta_minus_kev: parse_opt_f64(cols.get(i_qbm).copied()),
                    q_ec_kev: parse_opt_f64(cols.get(i_qec).copied()),
                    atomic_mass_micro_u: parse_opt_f64(cols.get(i_am).copied()),
                },
            );
        }

        Ok(Self { entries })
    }

    /// Look up a nuclide's ground-state reference entry.
    pub fn get(&self, nuclide: Nuclide) -> Option<&GroundStateRef> {
        self.entries.get(&nuclide)
    }

    /// Return the number of loaded nuclides.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Return whether the table is empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Elton (1961) empirical RMS nuclear charge radius parameterization in fm (fallback when unmeasured).
///
/// Uses $R_{\text{rms}}(A) \approx \sqrt{3/5} \left(1.123 A^{1/3} + 2.352 A^{-1/3} - 2.070 A^{-1}\right)$ fm.
pub fn elton_rms_radius_fm(a: MassNumber) -> f64 {
    let af = a.as_f64();
    let a13 = af.cbrt();
    let r_eq = 1.123 * a13 + 2.352 / a13 - 2.070 / af;
    (0.6_f64).sqrt() * r_eq
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_table_parses_csv_and_handles_errors() {
        assert!(ReferenceTable::from_livechart_csv("").is_err());
        assert!(ReferenceTable::from_livechart_csv("z,n\n1,2\n").is_err());

        let csv = "\
z,n,radius,unc_r,qbm,qec,atomic_mass
27,33,3.7875,0.0021,2822.8058,-237.263,59933815.536
1,2
1,1,,,,,
27,bad
0,1,,,,,,
bad,row,,,,,,
200,1,,,,,,

";
        let tbl = ReferenceTable::from_livechart_csv(csv).expect("valid");
        assert_eq!(tbl.len(), 3);
        assert!(!tbl.is_empty());

        let co60 = Nuclide::from_symbol_mass("Co", 60).expect("valid");
        let entry = tbl.get(co60).expect("present");
        assert!((entry.charge_radius_fm.expect("r") - 3.7875).abs() < 1e-6);
        assert!((entry.q_beta_minus_kev.expect("q") - 2822.8058).abs() < 1e-6);

        let h3 = Nuclide::from_symbol_mass("H", 3).expect("valid");
        assert_eq!(tbl.get(h3).expect("present").charge_radius_fm, None);
    }

    #[test]
    fn elton_radius_is_physically_reasonable() {
        // 60Co experimental R_rms ~ 3.79 fm
        let r60 = elton_rms_radius_fm(MassNumber::new(60).expect("valid"));
        assert!((r60 - 3.8).abs() < 0.25);
        // 208Pb experimental R_rms ~ 5.50 fm
        let r208 = elton_rms_radius_fm(MassNumber::new(208).expect("valid"));
        assert!((r208 - 5.5).abs() < 0.25);
    }
}
