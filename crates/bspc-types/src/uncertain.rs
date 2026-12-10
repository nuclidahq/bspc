//! Measured or evaluated physical values with uncertainties and ENSDF qualifiers.

use serde::{Deserialize, Serialize};

/// ENSDF qualitative value modifier (`AP`, `LT`, `LE`, `GT`, `GE`, `CA`, `SY`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum Qualifier {
    /// Standard measured/evaluated value.
    #[default]
    Exact,
    /// Approximate (`AP`).
    Approximate,
    /// Strictly less than (`LT`).
    LessThan,
    /// Less than or equal (`LE`).
    LessOrEqual,
    /// Strictly greater than (`GT`).
    GreaterThan,
    /// Greater than or equal (`GE`).
    GreaterOrEqual,
    /// Calculated (`CA`).
    Calculated,
    /// From systematics (`SY`).
    Systematic,
}

/// A physical quantity with optional symmetric/asymmetric 1-sigma uncertainty and qualifier.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Uncertain {
    /// Central value.
    pub value: f64,
    /// Optional positive (upper) 1-sigma uncertainty.
    pub unc_plus: Option<f64>,
    /// Optional negative (lower) 1-sigma uncertainty.
    pub unc_minus: Option<f64>,
    /// Qualitative ENSDF flag.
    pub qualifier: Qualifier,
}

impl Uncertain {
    /// Construct an exact value without uncertainty.
    #[inline]
    pub const fn exact(value: f64) -> Self {
        Self {
            value,
            unc_plus: None,
            unc_minus: None,
            qualifier: Qualifier::Exact,
        }
    }

    /// Construct a value with symmetric 1-sigma uncertainty.
    #[inline]
    pub const fn symmetric(value: f64, unc: f64) -> Self {
        Self {
            value,
            unc_plus: Some(unc),
            unc_minus: Some(unc),
            qualifier: Qualifier::Exact,
        }
    }

    /// Construct a value with asymmetric 1-sigma uncertainties.
    #[inline]
    pub const fn asymmetric(value: f64, unc_plus: f64, unc_minus: f64) -> Self {
        Self {
            value,
            unc_plus: Some(unc_plus),
            unc_minus: Some(unc_minus),
            qualifier: Qualifier::Exact,
        }
    }

    /// Construct a qualified value (e.g. `Qualifier::Systematic`) without numerical uncertainty.
    #[inline]
    pub const fn qualified(value: f64, qualifier: Qualifier) -> Self {
        Self {
            value,
            unc_plus: None,
            unc_minus: None,
            qualifier,
        }
    }

    /// Return the symmetric equivalent 1-sigma uncertainty (`0.5 * (unc_plus + unc_minus)`).
    #[inline]
    pub const fn sigma(&self) -> Option<f64> {
        match (self.unc_plus, self.unc_minus) {
            (Some(p), Some(m)) => Some(f64::midpoint(p, m)),
            (Some(p), None) => Some(p),
            (None, Some(m)) => Some(m),
            (None, None) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uncertain_constructors_and_sigma() {
        let e = Uncertain::exact(10.0);
        assert_eq!(e.sigma(), None);
        assert_eq!(e.qualifier, Qualifier::Exact);

        let s = Uncertain::symmetric(546.0, 1.4);
        assert_eq!(s.sigma(), Some(1.4));

        let a = Uncertain::asymmetric(100.0, 4.0, 2.0);
        assert_eq!(a.sigma(), Some(3.0));

        let q = Uncertain::qualified(50.0, Qualifier::Systematic);
        assert_eq!(q.qualifier, Qualifier::Systematic);
        assert_eq!(q.sigma(), None);

        let plus_only = Uncertain {
            value: 1.0,
            unc_plus: Some(0.2),
            unc_minus: None,
            qualifier: Qualifier::Exact,
        };
        assert_eq!(plus_only.sigma(), Some(0.2));

        let minus_only = Uncertain {
            value: 1.0,
            unc_plus: None,
            unc_minus: Some(0.3),
            qualifier: Qualifier::Exact,
        };
        assert_eq!(minus_only.sigma(), Some(0.3));
    }
}
