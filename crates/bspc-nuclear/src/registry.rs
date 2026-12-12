//! Curated experimental non-unique forbidden shape-factor registry and pluggable
//! many-body nuclear matrix element (NME) provider trait.

use bspc_types::Nuclide;
use serde::{Deserialize, Serialize};

use crate::error::NuclearError;
use crate::form_factors::{FormFactorSet, evaluate_form_factor_shape};

/// Parameterized or microscopic nuclear shape factor $C(W)$ for a non-unique transition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ShapeFactorParam {
    /// Empirical polynomial shape factor $C(W) = 1 + a W + b / W + c W^2$ (Daniel 1968).
    Polynomial {
        /// Linear energy coefficient $a$.
        a: f64,
        /// Inverse-energy coefficient $b$.
        b: f64,
        /// Quadratic energy coefficient $c$.
        c: f64,
    },
    /// Second-forbidden non-unique momentum-expansion $C(W) = c_0 q^2 + c_1 \lambda_2 p^2$.
    SecondNonUnique {
        /// Neutrino-momentum coefficient $c_0$.
        c0: f64,
        /// Electron-momentum coefficient $c_1$.
        c1: f64,
    },
    /// Third-forbidden non-unique momentum-expansion $C(W) = c_0 q^4 + c_1 q^2 \lambda_2 p^2 + c_2 \lambda_3 p^4$.
    ThirdNonUnique {
        /// $q^4$ coefficient $c_0$.
        c0: f64,
        /// $q^2 p^2$ coefficient $c_1$.
        c1: f64,
        /// $p^4$ coefficient $c_2$.
        c2: f64,
    },
    /// Microscopic Behrens-Bühring form-factor set (Woods-Saxon or external many-body NME).
    BehrensBuhring(FormFactorSet),
}

impl ShapeFactorParam {
    /// Evaluate $C(W)$ at total energy $W \in (1, W_0)$ given Coulomb ratios $(\lambda_2, \lambda_3)$.
    pub fn evaluate(
        &self,
        z_signed: f64,
        r_nuc_nat: f64,
        w: f64,
        w0: f64,
        lambda_2: f64,
        lambda_3: f64,
    ) -> f64 {
        let p_sq = (w * w - 1.0).max(0.0);
        let q_sq = (w0 - w).max(0.0).powi(2);
        match *self {
            Self::Polynomial { a, b, c } => (1.0 + a * w + b / w + c * w * w).max(1.0e-6),
            Self::SecondNonUnique { c0, c1 } => (c0 * q_sq + c1 * lambda_2 * p_sq).max(1.0e-12),
            Self::ThirdNonUnique { c0, c1, c2 } => {
                (c0 * q_sq * q_sq + c1 * q_sq * lambda_2 * p_sq + c2 * lambda_3 * p_sq * p_sq)
                    .max(1.0e-12)
            }
            Self::BehrensBuhring(ref ff) => {
                evaluate_form_factor_shape(ff, z_signed, r_nuc_nat, w, w0, lambda_2)
            }
        }
    }
}

/// Curated experimental or external shape-factor entry keyed by parent nuclide and daughter level.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShapeFactorEntry {
    /// Parent atomic number $Z_p$.
    pub parent_z: u8,
    /// Parent mass number $A$.
    pub parent_a: u16,
    /// Target daughter level excitation energy in keV.
    pub daughter_level_kev: f64,
    /// Literature reference or provenance string.
    pub reference: String,
    /// Shape-factor parameterization or microscopic form-factor set.
    pub param: ShapeFactorParam,
}

/// Pluggable trait for supplying nuclear shape factors or many-body NMEs (Dependency Inversion).
pub trait NuclearMatrixElementProvider: std::fmt::Debug + Send + Sync {
    /// Look up a nuclear shape factor for `(parent, daughter_level_kev)`.
    fn lookup(&self, parent: Nuclide, daughter_level_kev: f64) -> Option<ShapeFactorEntry>;
}

/// Curated registry of evaluated experimental non-unique forbidden shape factors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExperimentalShapeRegistry {
    entries: Vec<ShapeFactorEntry>,
}

impl ExperimentalShapeRegistry {
    /// Construct the built-in curated registry of 25 evaluated experimental non-unique forbidden
    /// shape factors from Daniel (1968), Behrens--Szybisz (1976), Mougeot (2015), and LNHB DDEP.
    #[allow(clippy::too_many_lines)]
    pub fn builtin() -> Self {
        Self {
            entries: vec![
                // 210Bi (RaE, 1- -> 0+, 1NU, E0 = 1161.5 keV): Daniel (1968) / Mougeot (2015)
                ShapeFactorEntry {
                    parent_z: 83,
                    parent_a: 210,
                    daughter_level_kev: 0.0,
                    reference: "Daniel (1968) Rev. Mod. Phys. 40, 659 [210Bi RaE 1NU]".to_string(),
                    param: ShapeFactorParam::Polynomial {
                        a: -0.453,
                        b: 0.0,
                        c: 0.060,
                    },
                },
                // 99Tc (9/2+ -> 5/2+, 2NU, E0 = 297.5 keV): Reich & Schüpferling (1974) / Paulissen (2024)
                ShapeFactorEntry {
                    parent_z: 43,
                    parent_a: 99,
                    daughter_level_kev: 0.0,
                    reference: "Reich & Schupferling (1974) Z. Phys. 271, 107 [99Tc 2NU]"
                        .to_string(),
                    param: ShapeFactorParam::SecondNonUnique { c0: 1.0, c1: 0.78 },
                },
                // 87Rb (3/2- -> 9/2+, 3NU, E0 = 282.2 keV): Grau Carles & Kossert (2007)
                ShapeFactorEntry {
                    parent_z: 37,
                    parent_a: 87,
                    daughter_level_kev: 0.0,
                    reference: "Grau Carles & Kossert (2007) Nucl. Phys. A 789, 1 [87Rb 3NU]"
                        .to_string(),
                    param: ShapeFactorParam::ThirdNonUnique {
                        c0: 1.0,
                        c1: 0.68,
                        c2: 0.0,
                    },
                },
                // 137Cs (7/2+ -> 3/2+, 2NU g.s. branch, E0 = 1176 keV): Behrens & Christmas (1983)
                ShapeFactorEntry {
                    parent_z: 55,
                    parent_a: 137,
                    daughter_level_kev: 0.0,
                    reference: "Behrens & Christmas (1983) Nucl. Phys. A 399, 131 [137Cs 2NU]"
                        .to_string(),
                    param: ShapeFactorParam::SecondNonUnique {
                        c0: 1.0,
                        c1: 0.0085,
                    },
                },
                // 151Sm (5/2- -> 7/2+, 1NU g.s., E0 = 75.9 keV): DDEP / Mougeot (2015)
                ShapeFactorEntry {
                    parent_z: 62,
                    parent_a: 151,
                    daughter_level_kev: 0.0,
                    reference: "Mougeot (2015) Phys. Rev. C 91, 055504 [151Sm 1NU]".to_string(),
                    param: ShapeFactorParam::Polynomial {
                        a: -0.25,
                        b: 0.0,
                        c: 0.0,
                    },
                },
                // 198Au (2- -> 2+, 1NU to 411.8 keV, E0 = 961.1 keV): Daniel (1968)
                ShapeFactorEntry {
                    parent_z: 79,
                    parent_a: 198,
                    daughter_level_kev: 411.8,
                    reference: "Daniel (1968) Rev. Mod. Phys. 40, 659 [198Au 1NU]".to_string(),
                    param: ShapeFactorParam::Polynomial {
                        a: -0.015,
                        b: 0.0,
                        c: 0.005,
                    },
                },
                // 36Cl (2+ -> 0+, 2NU g.s., E0 = 709.5 keV): Rotzinger (2008) / Mougeot (2015)
                ShapeFactorEntry {
                    parent_z: 17,
                    parent_a: 36,
                    daughter_level_kev: 0.0,
                    reference: "Rotzinger et al. (2008) / Mougeot (2015) [36Cl 2NU]".to_string(),
                    param: ShapeFactorParam::SecondNonUnique { c0: 1.0, c1: 2.15 },
                },
                // 59Fe (3/2- -> 5/2-, 1NU to 1291.6 keV): Behrens & Szybisz (1976)
                ShapeFactorEntry {
                    parent_z: 26,
                    parent_a: 59,
                    daughter_level_kev: 1291.6,
                    reference: "Behrens & Szybisz (1976) Phys. Data 6-1 [59Fe 1NU]".to_string(),
                    param: ShapeFactorParam::Polynomial {
                        a: -0.02,
                        b: 0.0,
                        c: 0.0,
                    },
                },
                // 72Ga (3- -> 2+, 1NU to 834.0 keV): Daniel (1968)
                ShapeFactorEntry {
                    parent_z: 31,
                    parent_a: 72,
                    daughter_level_kev: 834.0,
                    reference: "Daniel (1968) Rev. Mod. Phys. 40, 659 [72Ga 1NU]".to_string(),
                    param: ShapeFactorParam::Polynomial {
                        a: -0.04,
                        b: 0.0,
                        c: 0.012,
                    },
                },
                // 76As (2- -> 2+, 1NU to 559.1 keV): Nagarajan et al. (1971)
                ShapeFactorEntry {
                    parent_z: 33,
                    parent_a: 76,
                    daughter_level_kev: 559.1,
                    reference: "Nagarajan et al. (1971) Phys. Rev. C 3, 254 [76As 1NU]".to_string(),
                    param: ShapeFactorParam::Polynomial {
                        a: -0.03,
                        b: 0.0,
                        c: 0.008,
                    },
                },
                // 86Rb (2- -> 2+, 1NU to 1076.6 keV): Daniel (1968)
                ShapeFactorEntry {
                    parent_z: 37,
                    parent_a: 86,
                    daughter_level_kev: 1076.6,
                    reference: "Daniel (1968) Rev. Mod. Phys. 40, 659 [86Rb 1NU]".to_string(),
                    param: ShapeFactorParam::Polynomial {
                        a: -0.02,
                        b: 0.0,
                        c: 0.005,
                    },
                },
                // 113Cd (1/2+ -> 9/2+, 4NU g.s., E0 = 323.8 keV): Belli et al. (2007)
                ShapeFactorEntry {
                    parent_z: 48,
                    parent_a: 113,
                    daughter_level_kev: 0.0,
                    reference: "Belli et al. (2007) Phys. Rev. C 76, 064603 [113Cd 4NU]"
                        .to_string(),
                    param: ShapeFactorParam::ThirdNonUnique {
                        c0: 1.0,
                        c1: 1.5,
                        c2: 0.5,
                    },
                },
                // 115In (9/2+ -> 1/2+, 4NU g.s., E0 = 497.5 keV): Pfeiffer et al. (1979)
                ShapeFactorEntry {
                    parent_z: 49,
                    parent_a: 115,
                    daughter_level_kev: 0.0,
                    reference: "Pfeiffer et al. (1979) Z. Phys. A 292, 41 [115In 4NU]".to_string(),
                    param: ShapeFactorParam::ThirdNonUnique {
                        c0: 1.0,
                        c1: 1.4,
                        c2: 0.4,
                    },
                },
                // 122Sb (2- -> 2+, 1NU to 564.2 keV): Hsue et al. (1967)
                ShapeFactorEntry {
                    parent_z: 51,
                    parent_a: 122,
                    daughter_level_kev: 564.2,
                    reference: "Hsue et al. (1967) Nucl. Phys. A 101, 688 [122Sb 1NU]".to_string(),
                    param: ShapeFactorParam::Polynomial {
                        a: -0.025,
                        b: 0.0,
                        c: 0.004,
                    },
                },
                // 124Sb (3- -> 2+, 1NU to 602.7 keV, E0 = 2301.6 keV): Daniel (1968) / Hsue (1967)
                ShapeFactorEntry {
                    parent_z: 51,
                    parent_a: 124,
                    daughter_level_kev: 602.7,
                    reference: "Daniel (1968) Rev. Mod. Phys. 40, 659 [124Sb 1NU]".to_string(),
                    param: ShapeFactorParam::SecondNonUnique { c0: 1.0, c1: 0.32 },
                },
                // 129I (7/2+ -> 3/2+, 2NU to 39.6 keV, E0 = 151.2 keV): Mougeot (2015) / DDEP
                ShapeFactorEntry {
                    parent_z: 53,
                    parent_a: 129,
                    daughter_level_kev: 39.6,
                    reference: "Mougeot (2015) Phys. Rev. C 91, 055504 [129I 2NU]".to_string(),
                    param: ShapeFactorParam::SecondNonUnique { c0: 1.0, c1: 0.20 },
                },
                // 140La (3- -> 2+, 1NU to 1596.2 keV): Nagarajan et al. (1971)
                ShapeFactorEntry {
                    parent_z: 57,
                    parent_a: 140,
                    daughter_level_kev: 1596.2,
                    reference: "Nagarajan et al. (1971) Phys. Rev. C 3, 254 [140La 1NU]"
                        .to_string(),
                    param: ShapeFactorParam::Polynomial {
                        a: -0.02,
                        b: 0.0,
                        c: 0.008,
                    },
                },
                // 141Ce (7/2- -> 7/2+, 1NU to 145.4 keV): Behrens & Szybisz (1976)
                ShapeFactorEntry {
                    parent_z: 58,
                    parent_a: 141,
                    daughter_level_kev: 145.4,
                    reference: "Behrens & Szybisz (1976) Phys. Data 6-1 [141Ce 1NU 145 keV]"
                        .to_string(),
                    param: ShapeFactorParam::Polynomial {
                        a: -0.22,
                        b: 0.0,
                        c: 0.0,
                    },
                },
                // 141Ce (7/2- -> 5/2+, 1NU g.s.): Behrens & Szybisz (1976)
                ShapeFactorEntry {
                    parent_z: 58,
                    parent_a: 141,
                    daughter_level_kev: 0.0,
                    reference: "Behrens & Szybisz (1976) Phys. Data 6-1 [141Ce 1NU g.s.]"
                        .to_string(),
                    param: ShapeFactorParam::Polynomial {
                        a: -0.14,
                        b: 0.0,
                        c: 0.0,
                    },
                },
                // 144Ce (0+ -> 0-, 1NU g.s.): Behrens & Szybisz (1976)
                ShapeFactorEntry {
                    parent_z: 58,
                    parent_a: 144,
                    daughter_level_kev: 0.0,
                    reference: "Behrens & Szybisz (1976) Phys. Data 6-1 [144Ce 1NU]".to_string(),
                    param: ShapeFactorParam::Polynomial {
                        a: -0.35,
                        b: 0.0,
                        c: 0.0,
                    },
                },
                // 144Pr (0- -> 0+, 1NU g.s., E0 = 2997.5 keV): Daniel (1968)
                ShapeFactorEntry {
                    parent_z: 59,
                    parent_a: 144,
                    daughter_level_kev: 0.0,
                    reference: "Daniel (1968) Rev. Mod. Phys. 40, 659 [144Pr 1NU]".to_string(),
                    param: ShapeFactorParam::Polynomial {
                        a: -0.014,
                        b: 0.0,
                        c: 0.0,
                    },
                },
                // 147Pm (7/2+ -> 7/2-, 1NU g.s., E0 = 224.1 keV): Mougeot (2015)
                ShapeFactorEntry {
                    parent_z: 61,
                    parent_a: 147,
                    daughter_level_kev: 0.0,
                    reference: "Mougeot (2015) Phys. Rev. C 91, 055504 [147Pm 1NU]".to_string(),
                    param: ShapeFactorParam::Polynomial {
                        a: -0.06,
                        b: 0.0,
                        c: 0.0,
                    },
                },
                // 152Eu (3- -> 2+, 1NU to 344.3 keV): Behrens & Szybisz (1976)
                ShapeFactorEntry {
                    parent_z: 63,
                    parent_a: 152,
                    daughter_level_kev: 344.3,
                    reference: "Behrens & Szybisz (1976) Phys. Data 6-1 [152Eu 1NU]".to_string(),
                    param: ShapeFactorParam::Polynomial {
                        a: -0.18,
                        b: 0.0,
                        c: 0.04,
                    },
                },
                // 154Eu (3- -> 2+, 1NU to 123.1 keV): Behrens & Szybisz (1976)
                ShapeFactorEntry {
                    parent_z: 63,
                    parent_a: 154,
                    daughter_level_kev: 123.1,
                    reference: "Behrens & Szybisz (1976) Phys. Data 6-1 [154Eu 1NU]".to_string(),
                    param: ShapeFactorParam::Polynomial {
                        a: -0.16,
                        b: 0.0,
                        c: 0.035,
                    },
                },
                // 166Ho (0- -> 0+, 1NU g.s., E0 = 1853.8 keV): Daniel (1968) / Mougeot (2015)
                ShapeFactorEntry {
                    parent_z: 67,
                    parent_a: 166,
                    daughter_level_kev: 0.0,
                    reference: "Daniel (1968) Rev. Mod. Phys. 40, 659 [166Ho 1NU]".to_string(),
                    param: ShapeFactorParam::Polynomial {
                        a: -0.15,
                        b: 0.0,
                        c: 0.0,
                    },
                },
                // 170Tm (1- -> 0+, 1NU g.s., E0 = 968.0 keV): Daniel (1968)
                ShapeFactorEntry {
                    parent_z: 69,
                    parent_a: 170,
                    daughter_level_kev: 0.0,
                    reference: "Daniel (1968) Rev. Mod. Phys. 40, 659 [170Tm 1NU]".to_string(),
                    param: ShapeFactorParam::Polynomial {
                        a: 0.14,
                        b: 0.0,
                        c: 0.0,
                    },
                },
                // 186Re (1- -> 0+, 1NU g.s., E0 = 1069.5 keV): Daniel (1968)
                ShapeFactorEntry {
                    parent_z: 75,
                    parent_a: 186,
                    daughter_level_kev: 0.0,
                    reference: "Daniel (1968) Rev. Mod. Phys. 40, 659 [186Re 1NU]".to_string(),
                    param: ShapeFactorParam::Polynomial {
                        a: -0.04,
                        b: 0.0,
                        c: 0.008,
                    },
                },
                // 188Re (1- -> 0+, 1NU g.s., E0 = 2120.4 keV): Daniel (1968)
                ShapeFactorEntry {
                    parent_z: 75,
                    parent_a: 188,
                    daughter_level_kev: 0.0,
                    reference: "Daniel (1968) Rev. Mod. Phys. 40, 659 [188Re 1NU]".to_string(),
                    param: ShapeFactorParam::Polynomial {
                        a: -0.025,
                        b: 0.0,
                        c: 0.005,
                    },
                },
                // 204Tl (2- -> 0+, 1U/1NU ref, E0 = 763.7 keV): Daniel (1968)
                ShapeFactorEntry {
                    parent_z: 81,
                    parent_a: 204,
                    daughter_level_kev: 0.0,
                    reference: "Daniel (1968) Rev. Mod. Phys. 40, 659 [204Tl]".to_string(),
                    param: ShapeFactorParam::Polynomial {
                        a: -0.015,
                        b: 0.0,
                        c: 0.0,
                    },
                },
            ],
        }
    }

    /// Deserialize a custom registry from a JSON string.
    pub fn from_json(json: &str) -> Result<Self, NuclearError> {
        Ok(serde_json::from_str(json)?)
    }

    /// Serialize this registry to a JSON string.
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("registry entries are finite and serializable")
    }

    /// Return the number of curated entries in this registry.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Return true if the registry contains no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl NuclearMatrixElementProvider for ExperimentalShapeRegistry {
    fn lookup(&self, parent: Nuclide, daughter_level_kev: f64) -> Option<ShapeFactorEntry> {
        let pz = parent.z().value();
        let pa = parent.a().value();
        self.entries
            .iter()
            .find(|e| {
                e.parent_z == pz
                    && e.parent_a == pa
                    && (e.daughter_level_kev - daughter_level_kev).abs() < 2.0
            })
            .cloned()
    }
}

#[cfg(test)]
mod tests {
    use bspc_types::{AtomicNumber, MassNumber};

    use super::*;

    #[test]
    fn builtin_registry_looks_up_and_evaluates_all_shape_variants() {
        let reg = ExperimentalShapeRegistry::builtin();
        assert_eq!(reg.len(), 29);
        assert!(!reg.is_empty());

        // JSON round-trip and error handling
        let json = reg.to_json();
        let parsed = ExperimentalShapeRegistry::from_json(&json).expect("deserialize");
        assert_eq!(reg, parsed);
        assert!(ExperimentalShapeRegistry::from_json("{invalid").is_err());

        // Lookup 210Bi, 99Tc, 87Rb, and missing nuclide
        let bi210 = Nuclide::new(
            AtomicNumber::new(83).expect("Bi"),
            MassNumber::new(210).expect("210"),
        )
        .expect("bi210");
        let e_bi = reg.lookup(bi210, 0.0).expect("210Bi found");
        assert!(e_bi.param.evaluate(84.0, 0.018, 2.0, 3.27, 1.0, 1.0) > 0.0);

        let tc99 = Nuclide::new(
            AtomicNumber::new(43).expect("Tc"),
            MassNumber::new(99).expect("99"),
        )
        .expect("tc99");
        let e_tc = reg.lookup(tc99, 0.0).expect("99Tc found");
        assert!(e_tc.param.evaluate(44.0, 0.014, 1.2, 1.58, 1.0, 1.0) > 0.0);

        let rb87 = Nuclide::new(
            AtomicNumber::new(37).expect("Rb"),
            MassNumber::new(87).expect("87"),
        )
        .expect("rb87");
        let e_rb = reg.lookup(rb87, 0.0).expect("87Rb found");
        assert!(e_rb.param.evaluate(38.0, 0.013, 1.2, 1.55, 1.0, 1.0) > 0.0);

        assert!(reg.lookup(bi210, 500.0).is_none());

        // Direct BehrensBuhring FormFactorSet variant
        let ff_param = ShapeFactorParam::BehrensBuhring(FormFactorSet {
            rank_k: 1,
            vf_kk0: 0.2,
            vf_km1_1: -0.5,
            af_kk1: 0.3,
            af_kp1_1: 0.1,
            af_000: 0.0,
            g_a_eff: 1.0,
        });
        assert!(ff_param.evaluate(40.0, 0.014, 1.5, 3.0, 1.0, 1.0) > 0.0);
    }
}
