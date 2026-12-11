//! Strict fixed-column 80-character ENSDF decay dataset parser.

use bspc_types::constants::ELECTRON_MASS_KEV;
use bspc_types::{
    DecayMode, Diagnostic, DiagnosticLevel, Nuclide, SpinParity, TransitionClass, Uncertain,
};

use crate::error::EnsdfError;
use crate::fields::{
    parse_continuation_fields, parse_half_life_seconds, parse_nucid, parse_spin_parity,
    parse_uncertain, parse_uncertain_with_offset,
};
use crate::model::{
    BranchContinuation, DaughterLevel, DecayBranch, DecayDataset, NormalizationRecord, ParentRecord,
};

/// Safely extract 0-indexed byte slice `[start..end]` from an ASCII ENSDF record line.
#[inline]
fn col(line: &str, start: usize, end: usize) -> &str {
    let bytes = line.as_bytes();
    if start >= bytes.len() {
        return "";
    }
    let clamped_end = end.min(bytes.len());
    std::str::from_utf8(&bytes[start..clamped_end]).unwrap_or("")
}

/// Scale an `Uncertain` value by a positive normalization factor.
fn scale_uncertain(u: Uncertain, factor: f64) -> Uncertain {
    Uncertain {
        value: u.value * factor,
        unc_plus: u.unc_plus.map(|x| x * factor),
        unc_minus: u.unc_minus.map(|x| x * factor),
        qualifier: u.qualifier,
    }
}

/// Parse an ENSDF uniqueness flag (`"1U"`, `"2U"`, `"3U"`, etc.) into a `TransitionClass`.
fn parse_uniqueness_flag(flag: &str) -> Option<TransitionClass> {
    let f = flag.trim().trim_end_matches('?').to_ascii_uppercase();
    let order_str = f.strip_suffix('U')?;
    let order: u8 = order_str.parse().ok()?;
    if order >= 1 {
        Some(TransitionClass::UniqueForbidden(order))
    } else {
        None
    }
}

/// Resolve transition classification from parent/daughter candidate spins and optional ENSDF `UN` flag.
fn resolve_transition_class(
    parent_jps: &[SpinParity],
    daughter_jps: &[SpinParity],
    un_flag: Option<&str>,
    diagnostics: &mut Vec<Diagnostic>,
) -> TransitionClass {
    if let (Some(&pj), Some(&dj)) = (parent_jps.first(), daughter_jps.first()) {
        if parent_jps.len() > 1 || daughter_jps.len() > 1 {
            diagnostics.push(Diagnostic {
                level: DiagnosticLevel::Warning,
                code: "AMBIGUOUS_JP".to_string(),
                message: format!(
                    "multiple ENSDF spin-parity candidates; selected first ({pj} -> {dj})"
                ),
            });
        }
        if pj.tentative || dj.tentative {
            diagnostics.push(Diagnostic {
                level: DiagnosticLevel::Info,
                code: "TENTATIVE_JP".to_string(),
                message: format!("tentative ENSDF spin-parity used ({pj} -> {dj})"),
            });
        }
        return TransitionClass::classify(pj, dj);
    }

    if let Some(flag) = un_flag
        && let Some(tc) = parse_uniqueness_flag(flag)
    {
        diagnostics.push(Diagnostic {
            level: DiagnosticLevel::Warning,
            code: "CLASS_FROM_UN_FLAG".to_string(),
            message: format!("missing spin-parity; classified from ENSDF UN='{flag}'"),
        });
        return tc;
    }

    diagnostics.push(Diagnostic {
        level: DiagnosticLevel::Warning,
        code: "MISSING_JP_DEFAULT_ALLOWED".to_string(),
        message: "missing parent or daughter spin-parity; defaulted to Allowed".to_string(),
    });
    TransitionClass::Allowed
}

/// Compute `q + parent_level_e - daughter_level_e - offset` with quadrature uncertainty propagation.
fn compute_endpoint(
    q_kev: Option<Uncertain>,
    parent_level_kev: Uncertain,
    daughter_level_kev: Uncertain,
    offset_kev: f64,
) -> Option<Uncertain> {
    let q = q_kev?;
    let val = q.value + parent_level_kev.value - daughter_level_kev.value - offset_kev;
    if val <= 0.0 {
        return None;
    }
    let mut sum_sq = 0.0;
    let mut has_unc = false;
    for s in [
        q.sigma(),
        parent_level_kev.sigma(),
        daughter_level_kev.sigma(),
    ]
    .into_iter()
    .flatten()
    {
        sum_sq += s * s;
        has_unc = true;
    }
    Some(if has_unc {
        Uncertain::symmetric(val, sum_sq.sqrt())
    } else {
        Uncertain::exact(val)
    })
}

/// Parse one or more ENSDF decay datasets from an ASCII ENSDF text buffer.
///
/// Datasets are separated by blank lines (standard ENSDF convention). Only datasets
/// containing a Parent (`P`) record (decay datasets) are returned.
pub fn parse_ensdf(input: &str) -> Result<Vec<DecayDataset>, EnsdfError> {
    let mut datasets = Vec::new();
    let mut block: Vec<&str> = Vec::new();

    for raw_line in input.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.trim().is_empty() {
            if !block.is_empty() {
                if let Some(ds) = parse_dataset_block(&block)? {
                    datasets.push(ds);
                }
                block.clear();
            }
        } else {
            block.push(line);
        }
    }
    if !block.is_empty()
        && let Some(ds) = parse_dataset_block(&block)?
    {
        datasets.push(ds);
    }

    Ok(datasets)
}

fn parse_parent_record(line: &str) -> Result<ParentRecord, EnsdfError> {
    let p_nuc = parse_nucid(col(line, 0, 5))?;
    let (level_opt, energy_offset) =
        parse_uncertain_with_offset(col(line, 9, 19), col(line, 19, 21))?;
    let level_e = level_opt.unwrap_or_else(|| Uncertain::exact(0.0));
    let spin_parities = parse_spin_parity(col(line, 21, 39));
    let half_life_sec = parse_half_life_seconds(col(line, 39, 49), col(line, 49, 55))?;
    let q_value_kev = parse_uncertain(col(line, 64, 74), col(line, 74, 76))?;
    Ok(ParentRecord {
        nuclide: p_nuc,
        level_energy_kev: level_e,
        energy_offset,
        spin_parities,
        half_life_sec,
        q_value_kev,
    })
}

fn parse_un_flag(line: &str) -> Option<String> {
    let un_raw = col(line, 77, 79).trim();
    if un_raw.is_empty() {
        None
    } else {
        Some(un_raw.to_string())
    }
}

fn parse_beta_record(line: &str, lvl: DaughterLevel) -> Result<RawBranch, EnsdfError> {
    Ok(RawBranch {
        mode: DecayMode::BetaMinus,
        level: lvl,
        explicit_endpoint: parse_uncertain(col(line, 9, 19), col(line, 19, 21))?,
        intensity: parse_uncertain(col(line, 21, 29), col(line, 29, 31))?,
        log_ft: parse_uncertain(col(line, 41, 49), col(line, 49, 55))?,
        un_flag: parse_un_flag(line),
        continuation: BranchContinuation::default(),
    })
}

fn parse_ec_records(
    line: &str,
    lvl: DaughterLevel,
    out: &mut Vec<RawBranch>,
) -> Result<(), EnsdfError> {
    let e_ec = parse_uncertain(col(line, 9, 19), col(line, 19, 21))?;
    let ib_plus = parse_uncertain(col(line, 21, 29), col(line, 29, 31))?;
    let ie_ec = parse_uncertain(col(line, 31, 39), col(line, 39, 41))?;
    let log_ft = parse_uncertain(col(line, 41, 49), col(line, 49, 55))?;
    let un_flag = parse_un_flag(line);

    if ib_plus.is_some() {
        let bp_ep = e_ec.and_then(|e| {
            let val = e.value - 2.0 * ELECTRON_MASS_KEV;
            if val <= 0.0 {
                return None;
            }
            Some(
                e.sigma()
                    .map_or_else(|| Uncertain::exact(val), |s| Uncertain::symmetric(val, s)),
            )
        });
        out.push(RawBranch {
            mode: DecayMode::BetaPlus,
            level: lvl.clone(),
            explicit_endpoint: bp_ep,
            intensity: ib_plus,
            log_ft,
            un_flag: un_flag.clone(),
            continuation: BranchContinuation::default(),
        });
    }
    if ie_ec.is_some() {
        out.push(RawBranch {
            mode: DecayMode::ElectronCapture,
            level: lvl,
            explicit_endpoint: e_ec,
            intensity: ie_ec,
            log_ft,
            un_flag,
            continuation: BranchContinuation::default(),
        });
    }
    Ok(())
}

fn resolve_branches(
    parent_rec: &ParentRecord,
    scale: f64,
    raw_branches: Vec<RawBranch>,
) -> Vec<DecayBranch> {
    let mut branches = Vec::with_capacity(raw_branches.len());
    for rb in raw_branches {
        let mut diagnostics = Vec::new();
        let transition_class = resolve_transition_class(
            &parent_rec.spin_parities,
            &rb.level.spin_parities,
            rb.un_flag.as_deref(),
            &mut diagnostics,
        );

        let endpoint_kev = if let Some(ep) = rb.explicit_endpoint {
            Some(ep)
        } else {
            let offset = match rb.mode {
                DecayMode::BetaPlus => 2.0 * ELECTRON_MASS_KEV,
                DecayMode::BetaMinus | DecayMode::ElectronCapture => 0.0,
            };
            let computed = compute_endpoint(
                parent_rec.q_value_kev,
                parent_rec.level_energy_kev,
                rb.level.energy_kev,
                offset,
            );
            if computed.is_some() {
                diagnostics.push(Diagnostic {
                    level: DiagnosticLevel::Info,
                    code: "ENDPOINT_FROM_Q".to_string(),
                    message: "endpoint computed from Q_value + E_parent - E_level".to_string(),
                });
            }
            computed
        };

        branches.push(DecayBranch {
            mode: rb.mode,
            daughter_level_kev: rb.level.energy_kev,
            daughter_level_offset: rb.level.energy_offset,
            daughter_spin_parities: rb.level.spin_parities,
            endpoint_kev,
            intensity_percent: rb.intensity.map(|i| scale_uncertain(i, scale)),
            log_ft: rb.log_ft,
            transition_class,
            ensdf_uniqueness: rb.un_flag,
            continuation: rb.continuation,
            diagnostics,
        });
    }
    branches
}

pub(crate) fn parse_dataset_block(lines: &[&str]) -> Result<Option<DecayDataset>, EnsdfError> {
    let first = lines[0];
    let daughter = parse_nucid(col(first, 0, 5))?;
    let dsid = col(first, 9, 39).trim().to_string();

    let mut parent: Option<ParentRecord> = None;
    let mut norm = NormalizationRecord::default();
    let mut current_level: Option<DaughterLevel> = None;
    let mut raw_branches: Vec<RawBranch> = Vec::new();
    let mut last_branch_range: (usize, usize) = (0, 0);

    for &line in lines.iter().skip(1) {
        let col6 = col(line, 5, 6);
        let col7 = col(line, 6, 7);
        let rec_type = col(line, 7, 8);

        if !col7.trim().is_empty() {
            continue;
        }
        if !col6.trim().is_empty() {
            if matches!(rec_type, "B" | "E") {
                for rb in &mut raw_branches[last_branch_range.0..last_branch_range.1] {
                    parse_continuation_fields(col(line, 9, 80), &mut rb.continuation);
                }
            }
            continue;
        }

        match rec_type {
            "P" => parent = Some(parse_parent_record(line)?),
            "N" => {
                if let Some(br) = parse_uncertain(col(line, 31, 39), col(line, 39, 41))? {
                    norm.br = br.value;
                }
                if let Some(nb) = parse_uncertain(col(line, 41, 49), col(line, 49, 55))? {
                    norm.nb = nb.value;
                }
            }
            "L" => {
                let (level_opt, energy_offset) =
                    parse_uncertain_with_offset(col(line, 9, 19), col(line, 19, 21))?;
                let level_e = level_opt.unwrap_or_else(|| Uncertain::exact(0.0));
                current_level = Some(DaughterLevel {
                    energy_kev: level_e,
                    energy_offset,
                    spin_parities: parse_spin_parity(col(line, 21, 39)),
                });
                last_branch_range = (raw_branches.len(), raw_branches.len());
            }
            "B" => {
                if let Some(lvl) = current_level.clone() {
                    let start = raw_branches.len();
                    raw_branches.push(parse_beta_record(line, lvl)?);
                    last_branch_range = (start, raw_branches.len());
                }
            }
            "E" => {
                if let Some(lvl) = current_level.clone() {
                    let start = raw_branches.len();
                    parse_ec_records(line, lvl, &mut raw_branches)?;
                    last_branch_range = (start, raw_branches.len());
                }
            }
            _ => {}
        }
    }

    let Some(parent_rec) = parent else {
        return Ok(None);
    };
    if raw_branches.is_empty() {
        return Ok(None);
    }

    let branches = resolve_branches(&parent_rec, norm.nb * norm.br, raw_branches);
    Ok(Some(DecayDataset {
        dsid,
        daughter,
        parent: parent_rec,
        normalization: norm,
        branches,
    }))
}

/// Convenience helper: parse an ENSDF text and require at least one decay dataset.
pub fn parse_first_decay(input: &str) -> Result<DecayDataset, EnsdfError> {
    parse_ensdf(input)?
        .into_iter()
        .next()
        .ok_or_else(|| EnsdfError::MissingParent("no decay dataset found".to_string()))
}

struct RawBranch {
    mode: DecayMode,
    level: DaughterLevel,
    explicit_endpoint: Option<Uncertain>,
    intensity: Option<Uncertain>,
    log_ft: Option<Uncertain>,
    un_flag: Option<String>,
    continuation: BranchContinuation,
}

/// Verify daughter/parent nuclide relation for a decay dataset (helper used in validation).
pub const fn expected_daughter_z(parent: Nuclide, mode: DecayMode) -> u8 {
    match mode {
        DecayMode::BetaMinus => parent.z().value() + 1,
        DecayMode::BetaPlus | DecayMode::ElectronCapture => parent.z().value() - 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_SR90: &str = concat!(
        " 90Y     90SR B- DECAY (28.80 Y)                                                \n",
        " 90SR  P 0.0         0+                28.80 Y   7              545.9     14    \n",
        " 90Y   N 1.0         1.0       1         1.0                                    \n",
        " 90Y   L 0           2-                2.6684 D  13                             \n",
        " 90Y 2 L FLAG=T                                                                 \n",
        " 90Y   B 545.9     14100                 9.4                                 1U \n",
    );

    #[test]
    fn parses_sr90_beta_minus_dataset() {
        let ds = parse_first_decay(SAMPLE_SR90).expect("valid Sr-90");
        assert_eq!(ds.parent.nuclide.to_string(), "90Sr");
        assert_eq!(ds.daughter.to_string(), "90Y");
        assert_eq!(
            expected_daughter_z(ds.parent.nuclide, DecayMode::BetaMinus),
            ds.daughter.z().value()
        );
        assert_eq!(ds.branches.len(), 1);
        let b = &ds.branches[0];
        assert_eq!(b.mode, DecayMode::BetaMinus);
        assert_eq!(b.transition_class, TransitionClass::UniqueForbidden(1));
        assert!((b.endpoint_kev.expect("ep").value - 545.9).abs() < 1e-12);
        assert!((b.intensity_percent.expect("ib").value - 100.0).abs() < 1e-12);
        assert!((b.log_ft.expect("ft").value - 9.4).abs() < 1e-12);
    }

    #[test]
    fn handles_ec_beta_plus_computed_endpoints_and_diagnostics() {
        let ensdf = concat!(
            " 22NE    NON-DECAY ADOPTED LEVELS                                               \n",
            " 22NE  L 0           0+                                                         \n",
            "\n",
            " 22NE    22NA EC DECAY (2.6029 Y)                                               \n",
            " 22NE c  A comment line to skip                                                 \n",
            " 22NA  P 0.0         (3+,4+)           2.6029 Y  8              2843.02   21    \n",
            " 22NE  N 1.0         1.0       1         1.0                                    \n",
            " 22NE  L 1274.577  7 2+                                                         \n",
            " 22NE  E             90.30    99.64     97.41                                   \n",
            " 22NE  L 2900.0                                                                 \n",
            " 22NE  E             0.01                                                       \n",
            "\n",
            " 90Y     TEST UN FLAG                                                           \n",
            " 90SR  P 0.0                           28.80 Y                  545.9           \n",
            " 90Y   L 0                                                                      \n",
            " 90Y   B             50.0                                                    2U \n",
            " 90Y   L 100.0     5                                                            \n",
            " 90Y   B             50.0                                                    0U \n",
        );

        let datasets = parse_ensdf(ensdf).expect("valid");
        assert_eq!(datasets.len(), 2);

        // First decay dataset: 22Na
        let na22 = &datasets[0];
        assert_eq!(
            expected_daughter_z(na22.parent.nuclide, DecayMode::BetaPlus),
            na22.daughter.z().value()
        );
        // Level 1274.577 yields B+ and EC; level 2900 yields B+ with None endpoint (Q-E-2me < 0)
        assert_eq!(na22.branches.len(), 3);
        let bp = &na22.branches[0];
        assert_eq!(bp.mode, DecayMode::BetaPlus);
        let expected_bp_ep = 2843.02 - 1274.577 - 2.0 * ELECTRON_MASS_KEV;
        assert!((bp.endpoint_kev.expect("ep").value - expected_bp_ep).abs() < 1e-6);
        assert!(bp.diagnostics.iter().any(|d| d.code == "AMBIGUOUS_JP"));
        assert!(bp.diagnostics.iter().any(|d| d.code == "TENTATIVE_JP"));
        assert!(bp.diagnostics.iter().any(|d| d.code == "ENDPOINT_FROM_Q"));

        let ec = &na22.branches[1];
        assert_eq!(ec.mode, DecayMode::ElectronCapture);
        assert!((ec.endpoint_kev.expect("ep").value - (2843.02 - 1274.577)).abs() < 1e-6);
        assert!(na22.branches[2].endpoint_kev.is_none());

        // Second decay dataset: UN flag fallback & invalid UN flag -> Allowed
        let un_ds = &datasets[1];
        assert_eq!(
            un_ds.branches[0].transition_class,
            TransitionClass::UniqueForbidden(2)
        );
        assert_eq!(un_ds.branches[1].transition_class, TransitionClass::Allowed);

        // Missing parent error on non-decay input
        assert!(parse_first_decay(" 22NE    ADOPTED LEVELS\n").is_err());
        // Short line col() clamping
        assert_eq!(col("ABC", 10, 20), "");
        // Missing Q-value endpoint returns None
        assert!(
            compute_endpoint(None, Uncertain::exact(0.0), Uncertain::exact(0.0), 0.0).is_none()
        );
        // Q with unc, level without unc
        let ep_q = compute_endpoint(
            Some(Uncertain::symmetric(500.0, 2.0)),
            Uncertain::exact(0.0),
            Uncertain::exact(100.0),
            0.0,
        )
        .expect("ep");
        assert!((ep_q.sigma().expect("u") - 2.0).abs() < 1e-12);
    }

    #[test]
    fn rejects_malformed_records_and_handles_blank_defaults() {
        // Blank P/L energies, blank N, orphan B/E before L, EC-only E, G record, alpha-only block, bad UN flags
        let edge_ok = concat!(
            "\n\n",
            " 90Y     EDGE OK                                                                \n",
            " 90SR  P             0+                                         545.9           \n",
            " 90Y   N                                                                        \n",
            " 90Y   B 545.9       100                                                        \n",
            " 90Y   E             10.0                                                       \n",
            " 90Y   L                                                                        \n",
            " 90Y   G 100.0       10.0                                                       \n",
            " 90Y   E                       50.0                                             \n",
            " 90Y   B             100                                                     1F \n",
            " 90Y   B             100                                                     XU \n",
            "\n",
            "206TL   210BI A DECAY                                                           \n",
            "210BI  P 0.0         1-                5.011 D                                  \n",
            "206TL  L 0.0         0-                                                         \n",
            "\n\n",
        );
        let ds = parse_ensdf(edge_ok).expect("valid edge cases");
        assert_eq!(ds.len(), 1);
        assert_eq!(ds[0].branches.len(), 3);

        // Error propagation across every record parser
        let bad_cases = [
            "BADID   BAD DAUGHTER\n\n".to_string(),
            "BADID   BAD DAUGHTER AT EOF".to_string(),
            format!(" 90Y     H\n{}\n", rec("BADID", 'P', &[(9, "0.0")])),
            format!(" 90Y     H\n{}\n", rec(" 90SR", 'P', &[(9, "bad")])),
            format!(
                " 90Y     H\n{}\n",
                rec(" 90SR", 'P', &[(9, "0.0"), (39, "badunit")])
            ),
            format!(
                " 90Y     H\n{}\n",
                rec(" 90SR", 'P', &[(9, "0.0"), (64, "badq")])
            ),
            format!(" 90Y     H\n{}\n", rec(" 90Y ", 'N', &[(31, "badbr")])),
            format!(" 90Y     H\n{}\n", rec(" 90Y ", 'N', &[(41, "badnb")])),
            format!(" 90Y     H\n{}\n", rec(" 90Y ", 'L', &[(9, "bad")])),
            format!(
                " 90Y     H\n{}\n{}\n",
                rec(" 90Y ", 'L', &[(9, "0")]),
                rec(" 90Y ", 'B', &[(9, "bad")])
            ),
            format!(
                " 90Y     H\n{}\n{}\n",
                rec(" 90Y ", 'L', &[(9, "0")]),
                rec(" 90Y ", 'B', &[(21, "bad")])
            ),
            format!(
                " 90Y     H\n{}\n{}\n",
                rec(" 90Y ", 'L', &[(9, "0")]),
                rec(" 90Y ", 'B', &[(41, "bad")])
            ),
            format!(
                " 90Y     H\n{}\n{}\n",
                rec(" 90Y ", 'L', &[(9, "0")]),
                rec(" 90Y ", 'E', &[(9, "bad")])
            ),
            format!(
                " 90Y     H\n{}\n{}\n",
                rec(" 90Y ", 'L', &[(9, "0")]),
                rec(" 90Y ", 'E', &[(21, "bad")])
            ),
            format!(
                " 90Y     H\n{}\n{}\n",
                rec(" 90Y ", 'L', &[(9, "0")]),
                rec(" 90Y ", 'E', &[(31, "bad")])
            ),
            format!(
                " 90Y     H\n{}\n{}\n",
                rec(" 90Y ", 'L', &[(9, "0")]),
                rec(" 90Y ", 'E', &[(41, "bad")])
            ),
        ];
        for bad in &bad_cases {
            assert!(parse_ensdf(bad).is_err(), "expected error for: {bad:?}");
        }
        assert!(parse_first_decay("BADID   EOF").is_err());
    }

    fn rec(nucid: &str, rtype: char, fields: &[(usize, &str)]) -> String {
        let mut buf = vec![b' '; 80];
        buf[..nucid.len()].copy_from_slice(nucid.as_bytes());
        buf[7] = rtype as u8;
        for &(start, val) in fields {
            buf[start..start + val.len()].copy_from_slice(val.as_bytes());
        }
        String::from_utf8(buf).expect("ascii")
    }

    #[test]
    fn handles_isomeric_parent_and_explicit_ec_energy() {
        // Isomeric parent with E_p = 100 keV, Q = 1500 keV, daughter level = 200 keV => E0 = 1400 keV
        let iso_ensdf = format!(
            " 60NI    60CO IT/B- DECAY\n{}\n{}\n{}\n{}\n",
            rec(
                " 60CO",
                'P',
                &[
                    (9, "100.0"),
                    (19, "5"),
                    (21, "2+"),
                    (64, "1500.0"),
                    (74, "10"),
                ]
            ),
            rec(" 60NI", 'N', &[(31, "1.0"), (41, "1.0")]),
            rec(" 60NI", 'L', &[(9, "200.0"), (21, "2+")]),
            rec(" 60NI", 'B', &[(21, "100.0")]),
        );
        let ds = parse_first_decay(&iso_ensdf).expect("isomer");
        let ep = ds.branches[0].endpoint_kev.expect("ep");
        assert!((ep.value - 1400.0).abs() < 1e-6);
        assert!(ep.sigma().is_some());

        // Explicit E-record energy E_ec = 1522.0 keV => BetaPlus E0 = 1522 - 1021.998 = 500.002 keV, EC Q* = 1522.0
        let ec_ensdf = format!(
            " 22NE    22NA EC DECAY\n{}\n{}\n{}\n{}\n{}\n{}\n",
            rec(" 22NA", 'P', &[(9, "0.0"), (21, "3+"), (64, "2843.0")]),
            rec(" 22NE", 'N', &[(31, "1.0"), (41, "1.0")]),
            rec(" 22NE", 'L', &[(9, "1274.5"), (21, "2+")]),
            rec(
                " 22NE",
                'E',
                &[(9, "1522.0"), (19, "2"), (21, "90.0"), (31, "10.0")]
            ),
            rec(" 22NE", 'E', &[(9, "1522.0"), (21, "1.0")]),
            rec(" 22NE", 'E', &[(9, "500.0"), (21, "1.0"), (31, "1.0")]),
        );
        let ds_ec = parse_first_decay(&ec_ensdf).expect("ec");
        let bp = ds_ec
            .branches
            .iter()
            .find(|b| b.mode == DecayMode::BetaPlus)
            .expect("bp");
        assert!(
            (bp.endpoint_kev.expect("bp ep").value - (1522.0 - 2.0 * ELECTRON_MASS_KEV)).abs()
                < 1e-4
        );
        let ec = ds_ec
            .branches
            .iter()
            .find(|b| b.mode == DecayMode::ElectronCapture)
            .expect("ec");
        assert!((ec.endpoint_kev.expect("ec q").value - 1522.0).abs() < 1e-4);
    }
}
