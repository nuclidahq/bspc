//! Validated nuclear identifiers (`AtomicNumber`, `MassNumber`, `Nuclide`).

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::error::TypeError;

/// Chemical element symbols indexed by `Z - 1` (`Z = 1..=118`).
const ELEMENT_SYMBOLS: [&str; 118] = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl",
    "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As",
    "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In",
    "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
    "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl",
    "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk",
    "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh",
    "Fl", "Mc", "Lv", "Ts", "Og",
];

/// Validated atomic number $Z \in [1, 118]$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct AtomicNumber(u8);

impl AtomicNumber {
    /// Construct a validated `AtomicNumber` in `1..=118`.
    pub const fn new(z: u8) -> Result<Self, TypeError> {
        if z >= 1 && z <= 118 {
            Ok(Self(z))
        } else {
            Err(TypeError::InvalidAtomicNumber(z))
        }
    }

    /// Construct from a case-insensitive chemical element symbol (e.g. `"Co"` or `"CO"`).
    pub fn from_symbol(symbol: &str) -> Result<Self, TypeError> {
        let trimmed = symbol.trim();
        for (idx, &sym) in ELEMENT_SYMBOLS.iter().enumerate() {
            if sym.eq_ignore_ascii_case(trimmed) {
                return Ok(Self((idx + 1) as u8));
            }
        }
        Err(TypeError::UnknownElementSymbol(trimmed.to_string()))
    }

    /// Return the raw integer $Z$.
    #[inline]
    pub const fn value(self) -> u8 {
        self.0
    }

    /// Return $Z$ as `f64`.
    #[inline]
    pub const fn as_f64(self) -> f64 {
        self.0 as f64
    }

    /// Return the IUPAC element symbol (e.g. `"Sr"`).
    #[inline]
    pub const fn symbol(self) -> &'static str {
        ELEMENT_SYMBOLS[(self.0 - 1) as usize]
    }
}

/// Validated mass number $A \in [1, 350]$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MassNumber(u16);

impl MassNumber {
    /// Construct a validated `MassNumber` in `1..=350`.
    pub const fn new(a: u16) -> Result<Self, TypeError> {
        if a >= 1 && a <= 350 {
            Ok(Self(a))
        } else {
            Err(TypeError::InvalidMassNumber(a))
        }
    }

    /// Return the raw integer $A$.
    #[inline]
    pub const fn value(self) -> u16 {
        self.0
    }

    /// Return $A$ as `f64`.
    #[inline]
    pub const fn as_f64(self) -> f64 {
        self.0 as f64
    }
}

/// A validated nuclide $(Z, A)$ with $A \ge Z$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Nuclide {
    z: AtomicNumber,
    a: MassNumber,
}

impl Nuclide {
    /// Construct a validated `Nuclide` from `(z, a)`.
    pub const fn new(z: AtomicNumber, a: MassNumber) -> Result<Self, TypeError> {
        if a.value() < z.value() as u16 {
            return Err(TypeError::MassSmallerThanAtomicNumber {
                z: z.value(),
                a: a.value(),
            });
        }
        Ok(Self { z, a })
    }

    /// Construct from a symbol and mass number (e.g. `("Sr", 90)`).
    pub fn from_symbol_mass(symbol: &str, a: u16) -> Result<Self, TypeError> {
        let z = AtomicNumber::from_symbol(symbol)?;
        let mass = MassNumber::new(a)?;
        Self::new(z, mass)
    }

    /// Return the atomic number $Z$.
    #[inline]
    pub const fn z(self) -> AtomicNumber {
        self.z
    }

    /// Return the mass number $A$.
    #[inline]
    pub const fn a(self) -> MassNumber {
        self.a
    }

    /// Return the neutron number $N = A - Z$.
    #[inline]
    pub const fn n(self) -> u16 {
        self.a.value() - self.z.value() as u16
    }

    /// Return the LNHB-style hyphenated name (e.g. `"Sr-90"`).
    pub fn lnhb_name(self) -> String {
        format!("{}-{}", self.z.symbol(), self.a.value())
    }
}

impl fmt::Display for Nuclide {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.a.value(), self.z.symbol())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_number_validation_and_symbols() {
        assert_eq!(AtomicNumber::new(0), Err(TypeError::InvalidAtomicNumber(0)));
        assert_eq!(
            AtomicNumber::new(119),
            Err(TypeError::InvalidAtomicNumber(119))
        );
        let sr = AtomicNumber::new(38).expect("Sr is valid");
        assert_eq!(sr.value(), 38);
        assert!((sr.as_f64() - 38.0).abs() < f64::EPSILON);
        assert_eq!(sr.symbol(), "Sr");

        assert_eq!(AtomicNumber::from_symbol("sr"), Ok(sr));
        assert_eq!(AtomicNumber::from_symbol(" SR "), Ok(sr));
        assert_eq!(
            AtomicNumber::from_symbol("Xx"),
            Err(TypeError::UnknownElementSymbol("Xx".to_string()))
        );
    }

    #[test]
    fn mass_number_and_nuclide_validation() {
        assert_eq!(MassNumber::new(0), Err(TypeError::InvalidMassNumber(0)));
        assert_eq!(MassNumber::new(351), Err(TypeError::InvalidMassNumber(351)));

        let z = AtomicNumber::new(38).expect("valid Z");
        let bad_a = MassNumber::new(20).expect("valid A");
        assert_eq!(
            Nuclide::new(z, bad_a),
            Err(TypeError::MassSmallerThanAtomicNumber { z: 38, a: 20 })
        );

        let sr90 = Nuclide::from_symbol_mass("Sr", 90).expect("90Sr valid");
        assert_eq!(sr90.z().value(), 38);
        assert_eq!(sr90.a().value(), 90);
        assert!((sr90.a().as_f64() - 90.0).abs() < f64::EPSILON);
        assert_eq!(sr90.n(), 52);
        assert_eq!(sr90.lnhb_name(), "Sr-90");
        assert_eq!(sr90.to_string(), "90Sr");

        assert!(Nuclide::from_symbol_mass("Xx", 90).is_err());
        assert!(Nuclide::from_symbol_mass("Sr", 0).is_err());
    }
}
