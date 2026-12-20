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
    /// Construct the built-in curated registry of 11 literature-traceable experimental
    /// non-unique forbidden shape factors from Daniel (1968), Reich & Schüpferling (1974),
    /// Behrens & Christmas (1983), Grau Carles & Kossert (2007), Rotzinger et al. (2008),
    /// and Mougeot (2015).
    #[allow(clippy::too_many_lines)]
    pub fn builtin() -> Self {
        Self {
            entries: vec![
                // 210Bi (RaE, 1- -> 0+, 1NU, E0 = 1161.5 keV): Daniel (1968)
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
                // 99Tc (9/2+ -> 5/2+, 2NU, E0 = 297.5 keV): Reich & Schüpferling (1974)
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
                // 151Sm (5/2- -> 7/2+, 1NU g.s., E0 = 75.9 keV): Mougeot (2015)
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
                // 124Sb (3- -> 2+, 1NU to 602.7 keV, E0 = 2301.6 keV): Daniel (1968)
                ShapeFactorEntry {
                    parent_z: 51,
                    parent_a: 124,
                    daughter_level_kev: 602.7,
                    reference: "Daniel (1968) Rev. Mod. Phys. 40, 659 [124Sb 1NU]".to_string(),
                    param: ShapeFactorParam::SecondNonUnique { c0: 1.0, c1: 0.32 },
                },
                // 129I (7/2+ -> 3/2+, 2NU to 39.6 keV, E0 = 151.2 keV): Mougeot (2015)
                ShapeFactorEntry {
                    parent_z: 53,
                    parent_a: 129,
                    daughter_level_kev: 39.6,
                    reference: "Mougeot (2015) Phys. Rev. C 91, 055504 [129I 2NU]".to_string(),
                    param: ShapeFactorParam::SecondNonUnique { c0: 1.0, c1: 0.20 },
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

/// Spherical shell-model orbitals $(n_r, \ell, 2j)$ in filling order up to $N, Z = 82$
/// (Mayer & Jensen), each holding $2j + 1$ nucleons.
const SHELL_ORDER_TO_82: [(u8, u8, u8); 16] = [
    (0, 0, 1),
    (0, 1, 3),
    (0, 1, 1),
    (0, 2, 5),
    (1, 0, 1),
    (0, 2, 3),
    (0, 3, 7),
    (1, 1, 3),
    (0, 3, 5),
    (1, 1, 1),
    (0, 4, 9),
    (0, 4, 7),
    (1, 2, 5),
    (1, 2, 3),
    (2, 0, 1),
    (0, 5, 11),
];

/// Proton orbitals above $Z = 82$.
const PROTON_ORDER_ABOVE_82: [(u8, u8, u8); 6] = [
    (0, 5, 9),
    (1, 3, 7),
    (0, 6, 13),
    (1, 3, 5),
    (2, 1, 3),
    (2, 1, 1),
];

/// Neutron orbitals above $N = 82$ (through and beyond $N = 126$).
const NEUTRON_ORDER_ABOVE_82: [(u8, u8, u8); 13] = [
    (1, 3, 7),
    (0, 5, 9),
    (1, 3, 5),
    (2, 1, 3),
    (2, 1, 1),
    (0, 6, 13),
    (1, 4, 9),
    (0, 6, 11),
    (0, 7, 15),
    (2, 2, 5),
    (3, 0, 1),
    (1, 4, 7),
    (2, 2, 3),
];

/// Orbital that holds the `count`-th proton or neutron (1-based) in the naive spherical shell
/// model.
fn valence_orbital(count: u32, neutron: bool) -> Option<(u8, u8, u8)> {
    let upper: &[(u8, u8, u8)] = if neutron {
        &NEUTRON_ORDER_ABOVE_82
    } else {
        &PROTON_ORDER_ABOVE_82
    };
    let mut filled = 0_u32;
    SHELL_ORDER_TO_82
        .iter()
        .chain(upper)
        .copied()
        .find(|&(_, _, two_j)| {
            filled += u32::from(two_j) + 1;
            count <= filled
        })
}

/// Construct a Woods-Saxon + $\Lambda_{\text{CVC}}$ single-particle Behrens-Bühring shape-factor
/// estimate for an unmeasured first-forbidden non-unique ($K = 1$) transition.
///
/// The decaying nucleon is taken from the last filled parent orbital and placed in the first open
/// daughter orbital of the naive spherical shell model ($\beta^-$: neutron to proton; $\beta^+$/EC:
/// proton to neutron). Returns `None` when these orbitals cannot form a first-forbidden
/// non-unique pair (no parity change or $|\Delta j| > 1$), or when a Woods-Saxon state is not
/// bound. This is a rough single-particle estimate: it ignores deformation, pairing and
/// configuration mixing.
pub fn woods_saxon_first_non_unique_entry(
    parent: Nuclide,
    daughter: Nuclide,
    daughter_level_kev: f64,
    w0: f64,
    r_nuc_fm: f64,
) -> Option<ShapeFactorEntry> {
    let (zp, ap) = (u32::from(parent.z().value()), u32::from(parent.a().value()));
    let (zd, ad) = (
        u32::from(daughter.z().value()),
        u32::from(daughter.a().value()),
    );
    let beta_minus = zd > zp;
    // beta-: neutron (count N_p) -> proton (count Z_d); beta+/EC: proton (Z_p) -> neutron (N_d)
    let (init_count, fin_count) = if beta_minus {
        (ap - zp, zd)
    } else {
        (zp, ad - zd)
    };
    let (ni, li, ji) = valence_orbital(init_count, beta_minus)?;
    let (nf, lf, jf) = valence_orbital(fin_count, !beta_minus)?;
    if (li + lf) % 2 == 0 || ji.abs_diff(jf) > 2 {
        return None;
    }
    let init_ws =
        crate::woods_saxon::WoodsSaxonParams::for_nuclide(parent.z(), parent.a(), !beta_minus);
    let fin_ws =
        crate::woods_saxon::WoodsSaxonParams::for_nuclide(daughter.z(), daughter.a(), beta_minus);
    let init_wf = crate::woods_saxon::solve_nucleon_state(&init_ws, ni, li, ji).ok()?;
    let fin_wf = crate::woods_saxon::solve_nucleon_state(&fin_ws, nf, lf, jf).ok()?;
    let r_nuc_nat = bspc_types::constants::fm_to_natural(r_nuc_fm);
    let ff = crate::form_factors::single_particle_form_factors_k1(
        &init_wf,
        &fin_wf,
        f64::from(daughter.z().value()),
        w0,
        r_nuc_fm,
        r_nuc_nat,
        crate::form_factors::FREE_GA_OVER_GV,
    );
    Some(ShapeFactorEntry {
        parent_z: parent.z().value(),
        parent_a: parent.a().value(),
        daughter_level_kev,
        reference: format!(
            "Woods-Saxon + CVC single-particle estimate (K=1, {}{}{}/2 -> {}{}{}/2)",
            ni,
            orbital_letter(li),
            ji,
            nf,
            orbital_letter(lf),
            jf
        ),
        param: ShapeFactorParam::BehrensBuhring(ff),
    })
}

/// Spectroscopic letter for orbital angular momentum $\ell \le 7$.
fn orbital_letter(l: u8) -> char {
    ['s', 'p', 'd', 'f', 'g', 'h', 'i', 'j'][usize::from(l)]
}

#[cfg(test)]
mod tests {
    use bspc_types::{AtomicNumber, MassNumber};

    use super::*;

    #[test]
    fn builtin_registry_looks_up_and_evaluates_all_shape_variants() {
        let reg = ExperimentalShapeRegistry::builtin();
        assert_eq!(reg.len(), 11);
        assert!(!reg.is_empty());

        // Mislabeled 59Fe (allowed) and 4NU 113Cd must not appear in the audited registry
        let fe59 = Nuclide::new(
            AtomicNumber::new(26).expect("Fe"),
            MassNumber::new(59).expect("59"),
        )
        .expect("fe59");
        assert!(reg.lookup(fe59, 1291.6).is_none());

        // Woods-Saxon + CVC single-particle K=1 fallback produces a valid positive shape factor
        let co59 = Nuclide::new(
            AtomicNumber::new(27).expect("Co"),
            MassNumber::new(59).expect("59"),
        )
        .expect("co59");
        // 59Fe (N = 33, 0f5/2) -> 59Co (Z = 27, 0f7/2): no parity change
        assert!(woods_saxon_first_non_unique_entry(fe59, co59, 0.0, 2.5, 4.9).is_none());

        // 89Sr (N = 51, 1d5/2) -> 89Y (Z = 39, 1p1/2): parity change but |dj| = 2 -> unique
        let nuc = |z: u8, a: u16| {
            Nuclide::new(
                AtomicNumber::new(z).expect("z"),
                MassNumber::new(a).expect("a"),
            )
            .expect("nuclide")
        };
        assert!(
            woods_saxon_first_non_unique_entry(nuc(38, 89), nuc(39, 89), 0.0, 4.0, 5.4).is_none()
        );

        // 141Ce (N = 83, 1f7/2) -> 141Pr (Z = 59, 1d5/2): 1NU single-particle estimate exists
        let ws_entry =
            woods_saxon_first_non_unique_entry(nuc(58, 141), nuc(59, 141), 145.4, 1.9, 6.2)
                .expect("141Ce 1NU estimate");
        assert!(
            ws_entry.reference.contains("1f7/2 -> 1d5/2"),
            "{}",
            ws_entry.reference
        );
        assert!(ws_entry.param.evaluate(59.0, 0.016, 1.5, 1.9, 1.0, 1.0) > 0.0);

        // beta+ direction: proton -> neutron
        let bp = woods_saxon_first_non_unique_entry(nuc(59, 141), nuc(58, 141), 0.0, 1.9, 6.2);
        assert!(bp.is_some());
        // No shell-model orbital for the initial (N = 210) or final (N = 201) nucleon
        assert!(
            woods_saxon_first_non_unique_entry(nuc(90, 300), nuc(91, 300), 0.0, 2.0, 7.5).is_none()
        );
        assert!(
            woods_saxon_first_non_unique_entry(nuc(100, 300), nuc(99, 300), 0.0, 2.0, 7.5)
                .is_none()
        );
        // Unbound Woods-Saxon state: initial 0p3/2 proton in 4Li, final 0p3/2 proton in 3Li
        assert!(woods_saxon_first_non_unique_entry(nuc(3, 4), nuc(2, 4), 0.0, 2.0, 2.0).is_none());
        assert!(woods_saxon_first_non_unique_entry(nuc(2, 3), nuc(3, 3), 0.0, 2.0, 2.0).is_none());
        assert_eq!(orbital_letter(7), 'j');
        assert!(valence_orbital(10_000, true).is_none());
        // 83rd proton (0h9/2) and 83rd neutron (1f7/2) differ above the 82 shell closure
        assert_eq!(valence_orbital(83, false), Some((0, 5, 9)));
        assert_eq!(valence_orbital(83, true), Some((1, 3, 7)));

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
