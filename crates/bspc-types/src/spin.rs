//! Nuclear spin-parity representations and beta-decay forbiddenness classification.

use std::fmt;

use serde::{Deserialize, Serialize};

/// Nuclear parity $\pi \in \{+1, -1\}$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Parity {
    /// Positive parity (+).
    Positive,
    /// Negative parity (-).
    Negative,
}

impl Parity {
    /// Return whether two parities are equal ($\Delta\pi = +1$).
    #[inline]
    pub const fn same_as(self, other: Self) -> bool {
        matches!(
            (self, other),
            (Self::Positive, Self::Positive) | (Self::Negative, Self::Negative)
        )
    }
}

/// Nuclear spin-parity $J^\pi$ storing $2J$ as an exact integer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SpinParity {
    /// Twice the nuclear spin ($2J$), exact for both integer and half-integer spins.
    pub two_j: u16,
    /// Nuclear parity.
    pub parity: Parity,
    /// Whether the assignment is tentative (enclosed in parentheses in ENSDF).
    pub tentative: bool,
}

impl SpinParity {
    /// Construct a firm spin-parity from $2J$ and parity.
    #[inline]
    pub const fn new(two_j: u16, parity: Parity) -> Self {
        Self {
            two_j,
            parity,
            tentative: false,
        }
    }

    /// Construct a tentative spin-parity from $2J$ and parity.
    #[inline]
    pub const fn tentative(two_j: u16, parity: Parity) -> Self {
        Self {
            two_j,
            parity,
            tentative: true,
        }
    }
}

impl fmt::Display for SpinParity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let sign = match self.parity {
            Parity::Positive => '+',
            Parity::Negative => '-',
        };
        let (open, close) = if self.tentative { ("(", ")") } else { ("", "") };
        if self.two_j % 2 == 0 {
            write!(f, "{open}{}{sign}{close}", self.two_j / 2)
        } else {
            write!(f, "{open}{}/2{sign}{close}", self.two_j)
        }
    }
}

/// Beta-decay / EC transition forbiddenness classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TransitionClass {
    /// Allowed transition ($\Delta J \in \{0, 1\}$, $\Delta\pi = +1$).
    Allowed,
    /// Unique $L$-th forbidden transition ($L \ge 1$, $\Delta J = L + 1$, $\Delta\pi = (-1)^L$).
    UniqueForbidden(u8),
    /// Non-unique $L$-th forbidden transition ($L \ge 1$).
    NonUniqueForbidden(u8),
}

impl TransitionClass {
    /// Forbidden order $L$ of a unique transition, or 0 for all other classes.
    ///
    /// Partial waves $k = 1 \dots L + 1$ contribute to the unique shape factor.
    pub const fn unique_order(self) -> u8 {
        match self {
            Self::UniqueForbidden(order) => order,
            Self::Allowed | Self::NonUniqueForbidden(_) => 0,
        }
    }

    /// Classify a beta/EC transition from parent and daughter spin-parity states.
    ///
    /// Follows standard nuclear selection rules:
    /// - $\Delta J \in \{0, 1\}, \Delta\pi = +1 \implies$ `Allowed`
    /// - $\Delta J = L + 1 \ge 2, \Delta\pi = (-1)^L \implies$ `UniqueForbidden(L)`
    /// - $\Delta J \in \{0, 1\}, \Delta\pi = -1 \implies$ `NonUniqueForbidden(1)`
    /// - $\Delta J \ge 2, \Delta\pi = (-1)^{\Delta J} \implies$ `NonUniqueForbidden(Delta J)`
    /// - $\Delta J \ge 2, \Delta\pi = -(-1)^{\Delta J} \implies$ `UniqueForbidden(Delta J - 1)`
    pub const fn classify(parent: SpinParity, daughter: SpinParity) -> Self {
        let delta_two_j = parent.two_j.abs_diff(daughter.two_j);
        let delta_j = (delta_two_j / 2) as u8;
        let parity_change = !parent.parity.same_as(daughter.parity);

        match (delta_j, parity_change) {
            (0 | 1, false) => Self::Allowed,
            (0 | 1, true) => Self::NonUniqueForbidden(1),
            (dj, p_change) => {
                let dj_is_odd = dj % 2 == 1;
                if p_change == dj_is_odd {
                    Self::NonUniqueForbidden(dj)
                } else {
                    Self::UniqueForbidden(dj - 1)
                }
            }
        }
    }
}

/// Emitted charged lepton species (or electron capture).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DecayMode {
    /// Negatron ($\beta^-$) emission ($Z \to Z + 1$).
    BetaMinus,
    /// Positron ($\beta^+$) emission ($Z \to Z - 1$).
    BetaPlus,
    /// Orbital Electron Capture ($Z \to Z - 1$).
    ElectronCapture,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spin_parity_formatting() {
        assert_eq!(SpinParity::new(0, Parity::Positive).to_string(), "0+");
        assert_eq!(SpinParity::new(1, Parity::Negative).to_string(), "1/2-");
        assert_eq!(
            SpinParity::tentative(4, Parity::Positive).to_string(),
            "(2+)"
        );
        assert_eq!(
            SpinParity::tentative(5, Parity::Negative).to_string(),
            "(5/2-)"
        );
    }

    #[test]
    fn transition_classification_rules() {
        let p0 = SpinParity::new(0, Parity::Positive);
        let p1 = SpinParity::new(2, Parity::Positive);
        let m0 = SpinParity::new(0, Parity::Negative);
        let m1 = SpinParity::new(2, Parity::Negative);
        let m2 = SpinParity::new(4, Parity::Negative);
        let p2 = SpinParity::new(4, Parity::Positive);
        let p3 = SpinParity::new(6, Parity::Positive);
        let m4 = SpinParity::new(8, Parity::Negative);

        // Allowed: 0+ -> 0+, 0+ -> 1+, 1- -> 1-
        assert_eq!(TransitionClass::classify(p0, p0), TransitionClass::Allowed);
        assert_eq!(TransitionClass::Allowed.unique_order(), 0);
        assert_eq!(TransitionClass::NonUniqueForbidden(2).unique_order(), 0);
        assert_eq!(TransitionClass::UniqueForbidden(3).unique_order(), 3);
        assert_eq!(TransitionClass::classify(p0, p1), TransitionClass::Allowed);
        assert_eq!(TransitionClass::classify(m1, m1), TransitionClass::Allowed);
        // 1st non-unique: 0+ -> 0-, 0+ -> 1-
        assert_eq!(
            TransitionClass::classify(p0, m0),
            TransitionClass::NonUniqueForbidden(1)
        );
        assert_eq!(
            TransitionClass::classify(p0, m1),
            TransitionClass::NonUniqueForbidden(1)
        );
        // 1st unique: 0+ -> 2- (90Sr -> 90Y)
        assert_eq!(
            TransitionClass::classify(p0, m2),
            TransitionClass::UniqueForbidden(1)
        );
        // 2nd non-unique: 0+ -> 2+
        assert_eq!(
            TransitionClass::classify(p0, p2),
            TransitionClass::NonUniqueForbidden(2)
        );
        // 2nd unique: 0+ -> 3+ (10Be -> 10B)
        assert_eq!(
            TransitionClass::classify(p0, p3),
            TransitionClass::UniqueForbidden(2)
        );
        // 3rd unique: 4- -> 0+ (40K -> 40Ca)
        assert_eq!(
            TransitionClass::classify(m4, p0),
            TransitionClass::UniqueForbidden(3)
        );
    }
}
