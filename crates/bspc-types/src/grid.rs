//! Validated strictly increasing kinetic energy grid for spectrum evaluation.

use serde::{Deserialize, Serialize};

use crate::constants::kev_to_total_w;
use crate::error::TypeError;

/// Validated strictly increasing kinetic energy grid in keV ($\ge 2$ finite non-negative points).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnergyGrid {
    energies_kev: Vec<f64>,
}

impl EnergyGrid {
    /// Validate and construct an `EnergyGrid` from a vector of kinetic energies in keV.
    pub fn from_vec(energies_kev: Vec<f64>) -> Result<Self, TypeError> {
        if energies_kev.len() < 2 {
            return Err(TypeError::InvalidEnergyGrid(
                "grid must contain at least 2 points".to_string(),
            ));
        }
        for &e in &energies_kev {
            if !e.is_finite() || e < 0.0 {
                return Err(TypeError::InvalidEnergyGrid(format!(
                    "energy {e} must be finite and non-negative"
                )));
            }
        }
        for win in energies_kev.windows(2) {
            if win[1] <= win[0] {
                return Err(TypeError::InvalidEnergyGrid(format!(
                    "energies must be strictly increasing: {} >= {}",
                    win[0], win[1]
                )));
            }
        }
        Ok(Self { energies_kev })
    }

    /// Construct a uniform linear grid in keV from `min_kev` to `max_kev` inclusive.
    pub fn linear_kev(min_kev: f64, max_kev: f64, count: usize) -> Result<Self, TypeError> {
        if count < 2 {
            return Err(TypeError::InvalidEnergyGrid(
                "count must be at least 2".to_string(),
            ));
        }
        if !min_kev.is_finite() || !max_kev.is_finite() || min_kev < 0.0 || max_kev <= min_kev {
            return Err(TypeError::InvalidEnergyGrid(format!(
                "invalid linear range [{min_kev}, {max_kev}]"
            )));
        }
        let step = (max_kev - min_kev) / (count - 1) as f64;
        let mut pts = Vec::with_capacity(count);
        for i in 0..count {
            if i + 1 == count {
                pts.push(max_kev);
            } else {
                pts.push(min_kev + step * i as f64);
            }
        }
        Self::from_vec(pts)
    }

    /// Return the slice of kinetic energies in keV.
    #[inline]
    pub fn as_kev(&self) -> &[f64] {
        &self.energies_kev
    }

    /// Return the number of grid points.
    #[inline]
    pub fn len(&self) -> usize {
        self.energies_kev.len()
    }

    /// Always returns `false` because a valid grid has at least 2 points.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.energies_kev.is_empty()
    }

    /// Convert all grid points to relativistic total energy $W = E / (m_e c^2) + 1$.
    pub fn to_total_w(&self) -> Vec<f64> {
        self.energies_kev
            .iter()
            .copied()
            .map(kev_to_total_w)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_validation_rejects_bad_inputs() {
        assert!(EnergyGrid::from_vec(vec![1.0]).is_err());
        assert!(EnergyGrid::from_vec(vec![-1.0, 2.0]).is_err());
        assert!(EnergyGrid::from_vec(vec![f64::NAN, 2.0]).is_err());
        assert!(EnergyGrid::from_vec(vec![2.0, 2.0]).is_err());
        assert!(EnergyGrid::from_vec(vec![3.0, 1.0]).is_err());
        assert!(EnergyGrid::linear_kev(0.0, 10.0, 1).is_err());
        assert!(EnergyGrid::linear_kev(10.0, 5.0, 5).is_err());
        assert!(EnergyGrid::linear_kev(-1.0, 5.0, 5).is_err());
    }

    #[test]
    fn linear_grid_and_total_w_conversion() {
        let grid = EnergyGrid::linear_kev(0.0, 100.0, 5).expect("valid grid");
        assert_eq!(grid.len(), 5);
        assert!(!grid.is_empty());
        assert_eq!(grid.as_kev(), &[0.0, 25.0, 50.0, 75.0, 100.0]);

        let w = grid.to_total_w();
        assert_eq!(w.len(), 5);
        assert!((w[0] - 1.0).abs() < 1e-15);
        assert!(w[4] > 1.19);
    }
}
