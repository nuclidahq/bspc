//! Strict 80-column ENSDF decay dataset writer for canonical formatting and round-trip verification.

use std::fmt::Write as _;
use std::io::Write;

use bspc_types::constants::ELECTRON_MASS_KEV;
use bspc_types::{DecayMode, Nuclide, Parity, Qualifier, SpinParity, Uncertain};

use crate::error::EnsdfError;
use crate::model::{BranchContinuation, DecayBranch, DecayDataset};

const SECONDS_PER_YEAR: f64 = 31_556_926.0;

/// Format a [`Nuclide`] as a canonical 5-character ENSDF NUCID (e.g. `" 90SR"`, `"  3H "`, `"137BA"`).
#[must_use]
pub fn format_nucid(nuclide: Nuclide) -> String {
    let sym = nuclide.z().symbol().to_ascii_uppercase();
    format!("{:>3}{:<2}", nuclide.a().value(), sym)
}

/// Write ASCII bytes of `text` into fixed-column slice `card[start..end]`.
fn place(card: &mut [u8; 80], start: usize, end: usize, text: &str) {
    let bytes = text.as_bytes();
    let len = bytes.len().min(end - start);
    card[start..start + len].copy_from_slice(&bytes[..len]);
}

/// Convert an 80-byte ASCII card buffer into a `String`.
fn finish_card(card: [u8; 80]) -> String {
    card.into_iter().map(char::from).collect()
}

const fn qualifier_code(q: Qualifier) -> Option<&'static str> {
    match q {
        Qualifier::Exact => None,
        Qualifier::Approximate => Some("AP"),
        Qualifier::LessThan => Some("LT"),
        Qualifier::LessOrEqual => Some("LE"),
        Qualifier::GreaterThan => Some("GT"),
        Qualifier::GreaterOrEqual => Some("GE"),
        Qualifier::Calculated => Some("CA"),
        Qualifier::Systematic => Some("SY"),
    }
}

/// Format a finite scalar to fit within `max_width` characters, trimming unnecessary trailing zeros.
fn format_scalar(value: f64, max_width: usize) -> String {
    let abs = value.abs();
    if abs == 0.0 {
        return "0.0".to_string();
    }
    if abs >= 1.0e6 || abs < 1.0e-3 {
        for prec in (1..=4).rev() {
            let s = format!("{value:.prec$E}");
            if s.len() <= max_width {
                return s;
            }
        }
        return format!("{value:.0E}");
    }
    for prec in [4, 3, 2, 1, 0] {
        let s = format!("{value:.prec$}");
        let trimmed = if prec > 0 {
            let t = s.trim_end_matches('0');
            if t.ends_with('.') {
                format!("{t}0")
            } else {
                t.to_string()
            }
        } else {
            s
        };
        if trimmed.len() <= max_width {
            return trimmed;
        }
    }
    format!("{value:.0}")
}

/// Format an [`Uncertain`] value and its ENSDF uncertainty column, preserving last-digit conventions.
fn format_uncertain_pair(
    u: Uncertain,
    val_width: usize,
    unc_width: usize,
    offset: Option<&str>,
) -> (String, String) {
    let suffix = offset.unwrap_or("");
    let avail_val = val_width.saturating_sub(suffix.len()).max(1);

    if let Some(code) = qualifier_code(u.qualifier) {
        let mut v = format_scalar(u.value, avail_val);
        v.push_str(suffix);
        return (v, code.to_string());
    }

    if let Some(sigma) = u.sigma()
        && sigma > 0.0
    {
        let max_digits: f64 = if unc_width >= 2 { 99.0 } else { 9.0 };
        let exp = sigma.log10().floor() as i32;
        // Try 2 significant digits of uncertainty first (e.g. 14), then 1 digit (e.g. 7).
        for sig_figs in [2_i32, 1_i32] {
            let place_exp = exp - (sig_figs - 1);
            let step = 10.0_f64.powi(place_exp);
            let digits = (sigma / step).round();
            if digits >= 1.0 && digits <= max_digits {
                let unc_str = format!("{}", digits as u64);
                if place_exp <= 0 {
                    let prec = (-place_exp) as usize;
                    let val_str = format!("{:.prec$}{suffix}", u.value);
                    if val_str.len() <= val_width {
                        return (val_str, unc_str);
                    }
                } else {
                    let val_exp = u.value.abs().log10().floor() as i32;
                    let mant = u.value / 10.0_f64.powi(val_exp);
                    let prec = (val_exp - place_exp).clamp(0, 6) as usize;
                    let val_str = format!("{mant:.prec$}E{val_exp}{suffix}");
                    if val_str.len() <= val_width {
                        return (val_str, unc_str);
                    }
                }
            }
        }
    }

    let mut v = format_scalar(u.value, avail_val);
    v.push_str(suffix);
    (v, String::new())
}

/// Format a slice of [`SpinParity`] candidates into an ENSDF `J` column string.
#[must_use]
pub fn format_spin_parities(jps: &[SpinParity]) -> String {
    if jps.is_empty() {
        return String::new();
    }
    let all_tentative = jps.iter().all(|jp| jp.tentative);
    let mut parts = Vec::with_capacity(jps.len());
    for jp in jps {
        let p = match jp.parity {
            Parity::Positive => '+',
            Parity::Negative => '-',
        };
        let core = if jp.two_j % 2 == 0 {
            format!("{}{p}", jp.two_j / 2)
        } else {
            format!("{}/2{p}", jp.two_j)
        };
        if jp.tentative && !all_tentative {
            parts.push(format!("({core})"));
        } else {
            parts.push(core);
        }
    }
    let joined = parts.join(",");
    if all_tentative {
        format!("({joined})")
    } else {
        joined
    }
}

/// Format a half-life in seconds into an ENSDF `(T, DT)` pair with appropriate time unit.
fn format_half_life(hl: Uncertain) -> (String, String) {
    let units: [(&str, f64); 11] = [
        ("Y", SECONDS_PER_YEAR),
        ("D", 86_400.0),
        ("H", 3_600.0),
        ("M", 60.0),
        ("S", 1.0),
        ("MS", 1.0e-3),
        ("US", 1.0e-6),
        ("NS", 1.0e-9),
        ("PS", 1.0e-12),
        ("FS", 1.0e-15),
        ("AS", 1.0e-18),
    ];

    let (unit, scale) = units
        .iter()
        .copied()
        .find(|&(_, s)| hl.value >= s)
        .unwrap_or(("AS", 1.0e-18));

    let scaled = Uncertain {
        value: hl.value / scale,
        unc_plus: hl.unc_plus.map(|u| u / scale),
        unc_minus: hl.unc_minus.map(|u| u / scale),
        qualifier: hl.qualifier,
    };
    let val_width = 10usize.saturating_sub(unit.len() + 1);
    let (v, du) = format_uncertain_pair(scaled, val_width, 6, None);
    (format!("{v} {unit}"), du)
}

fn unscale_uncertain(u: Uncertain, scale: f64) -> Uncertain {
    Uncertain {
        value: u.value / scale,
        unc_plus: u.unc_plus.map(|x| x / scale),
        unc_minus: u.unc_minus.map(|x| x / scale),
        qualifier: u.qualifier,
    }
}

fn format_continuation_line(
    daughter_nucid: &str,
    rec_char: char,
    cont: &BranchContinuation,
) -> Option<String> {
    if cont.is_empty() {
        return None;
    }
    let mut entries = Vec::new();
    for (key, opt) in [
        ("EAV", cont.eav_kev),
        ("CK", cont.ck),
        ("CL", cont.cl),
        ("CM", cont.cm),
        ("CN+", cont.cnp),
    ] {
        if let Some(u) = opt {
            let (v, du) = format_uncertain_pair(u, 10, 4, None);
            if du.is_empty() {
                entries.push(format!("{key}={v}"));
            } else {
                entries.push(format!("{key}={v} {du}"));
            }
        }
    }
    let mut card = [b' '; 80];
    place(&mut card, 0, 5, daughter_nucid);
    card[5] = b'2';
    card[7] = rec_char as u8;
    place(&mut card, 9, 80, &entries.join("$"));
    Some(finish_card(card))
}

fn is_endpoint_from_q(branch: &DecayBranch) -> bool {
    branch
        .diagnostics
        .iter()
        .any(|d| d.code == "ENDPOINT_FROM_Q")
}

fn same_level(a: &DecayBranch, b: &DecayBranch) -> bool {
    a.daughter_level_kev == b.daughter_level_kev
        && a.daughter_level_offset == b.daughter_level_offset
        && a.daughter_spin_parities == b.daughter_spin_parities
}

fn append_beta_card(out: &mut String, d_nucid: &str, br: &DecayBranch, inv_scale: f64) {
    let mut b_card = [b' '; 80];
    place(&mut b_card, 0, 5, d_nucid);
    b_card[7] = b'B';
    if let Some(ep) = br.endpoint_kev
        && !is_endpoint_from_q(br)
    {
        let (ev, dev) = format_uncertain_pair(ep, 10, 2, None);
        place(&mut b_card, 9, 19, &ev);
        place(&mut b_card, 19, 21, &dev);
    }
    if let Some(ib) = br.intensity_percent {
        let (iv, div) = format_uncertain_pair(unscale_uncertain(ib, inv_scale), 8, 2, None);
        place(&mut b_card, 21, 29, &iv);
        place(&mut b_card, 29, 31, &div);
    }
    if let Some(lft) = br.log_ft {
        let (lv, dlv) = format_uncertain_pair(lft, 8, 6, None);
        place(&mut b_card, 41, 49, &lv);
        place(&mut b_card, 49, 55, &dlv);
    }
    if let Some(ref un) = br.ensdf_uniqueness {
        place(&mut b_card, 77, 79, un);
    }
    let _ = writeln!(out, "{}", finish_card(b_card));
    if let Some(cont_line) = format_continuation_line(d_nucid, 'B', &br.continuation) {
        let _ = writeln!(out, "{cont_line}");
    }
}

fn append_ec_card(
    out: &mut String,
    d_nucid: &str,
    br: &DecayBranch,
    pair_ec: Option<&DecayBranch>,
    inv_scale: f64,
) {
    let mut e_card = [b' '; 80];
    place(&mut e_card, 0, 5, d_nucid);
    e_card[7] = b'E';

    let (bp_branch, ec_branch) = if br.mode == DecayMode::BetaPlus {
        (Some(br), pair_ec)
    } else {
        (None, Some(br))
    };

    if let Some(ec) = ec_branch
        && let Some(ep) = ec.endpoint_kev
        && !is_endpoint_from_q(ec)
    {
        let (ev, dev) = format_uncertain_pair(ep, 10, 2, None);
        place(&mut e_card, 9, 19, &ev);
        place(&mut e_card, 19, 21, &dev);
    } else if let Some(bp) = bp_branch
        && let Some(ep) = bp.endpoint_kev
        && !is_endpoint_from_q(bp)
    {
        let total_e = Uncertain {
            value: ep.value + 2.0 * ELECTRON_MASS_KEV,
            unc_plus: ep.unc_plus,
            unc_minus: ep.unc_minus,
            qualifier: ep.qualifier,
        };
        let (ev, dev) = format_uncertain_pair(total_e, 10, 2, None);
        place(&mut e_card, 9, 19, &ev);
        place(&mut e_card, 19, 21, &dev);
    }

    if let Some(bp) = bp_branch
        && let Some(ib) = bp.intensity_percent
    {
        let (iv, div) = format_uncertain_pair(unscale_uncertain(ib, inv_scale), 8, 2, None);
        place(&mut e_card, 21, 29, &iv);
        place(&mut e_card, 29, 31, &div);
    }
    if let Some(ec) = ec_branch
        && let Some(ie) = ec.intensity_percent
    {
        let (iv, div) = format_uncertain_pair(unscale_uncertain(ie, inv_scale), 8, 2, None);
        place(&mut e_card, 31, 39, &iv);
        place(&mut e_card, 39, 41, &div);
    }

    let meta_src = ec_branch.unwrap_or(br);
    if let Some(lft) = meta_src.log_ft {
        let (lv, dlv) = format_uncertain_pair(lft, 8, 6, None);
        place(&mut e_card, 41, 49, &lv);
        place(&mut e_card, 49, 55, &dlv);
    }
    if let Some(ref un) = meta_src.ensdf_uniqueness {
        place(&mut e_card, 77, 79, un);
    }
    let _ = writeln!(out, "{}", finish_card(e_card));

    let cont_src = if meta_src.continuation.is_empty() {
        &br.continuation
    } else {
        &meta_src.continuation
    };
    if let Some(cont_line) = format_continuation_line(d_nucid, 'E', cont_src) {
        let _ = writeln!(out, "{cont_line}");
    }
}

fn append_parent_card(out: &mut String, dataset: &DecayDataset) {
    let p_nucid = format_nucid(dataset.parent.nuclide);
    let mut p_card = [b' '; 80];
    place(&mut p_card, 0, 5, &p_nucid);
    p_card[7] = b'P';
    let (pe, dpe) = format_uncertain_pair(
        dataset.parent.level_energy_kev,
        10,
        2,
        dataset.parent.energy_offset.as_deref(),
    );
    place(&mut p_card, 9, 19, &pe);
    place(&mut p_card, 19, 21, &dpe);
    place(
        &mut p_card,
        21,
        39,
        &format_spin_parities(&dataset.parent.spin_parities),
    );
    if let Some(hl) = dataset.parent.half_life_sec {
        let (t_str, dt_str) = format_half_life(hl);
        place(&mut p_card, 39, 49, &t_str);
        place(&mut p_card, 49, 55, &dt_str);
    }
    if let Some(q) = dataset.parent.q_value_kev {
        let (qv, dqv) = format_uncertain_pair(q, 10, 2, None);
        place(&mut p_card, 64, 74, &qv);
        place(&mut p_card, 74, 76, &dqv);
    }
    let _ = writeln!(out, "{}", finish_card(p_card));
}

/// Format a single [`DecayDataset`] into canonical 80-character ENSDF cards with a trailing blank line.
#[must_use]
pub fn format_ensdf_dataset(dataset: &DecayDataset) -> String {
    let mut out = String::new();
    let d_nucid = format_nucid(dataset.daughter);

    // 1. Identification (IDENT) record
    let mut ident = [b' '; 80];
    place(&mut ident, 0, 5, &d_nucid);
    place(&mut ident, 9, 39, &dataset.dsid);
    let _ = writeln!(out, "{}", finish_card(ident));

    // 2. Parent (P) record
    append_parent_card(&mut out, dataset);

    // 3. Normalization (N) record when non-unity
    let scale = dataset.normalization.nb * dataset.normalization.br;
    if (dataset.normalization.nb - 1.0).abs() > 1e-12
        || (dataset.normalization.br - 1.0).abs() > 1e-12
    {
        let mut n_card = [b' '; 80];
        place(&mut n_card, 0, 5, &d_nucid);
        n_card[7] = b'N';
        place(
            &mut n_card,
            31,
            39,
            &format_scalar(dataset.normalization.br, 8),
        );
        place(
            &mut n_card,
            41,
            49,
            &format_scalar(dataset.normalization.nb, 8),
        );
        let _ = writeln!(out, "{}", finish_card(n_card));
    }

    // 4. Daughter Level (L) + Beta (B) / EC (E) records
    let inv_scale = if scale > 0.0 { scale } else { 1.0 };
    let mut i = 0;
    while i < dataset.branches.len() {
        let br = &dataset.branches[i];

        if i == 0 || !same_level(&dataset.branches[i - 1], br) {
            let mut l_card = [b' '; 80];
            place(&mut l_card, 0, 5, &d_nucid);
            l_card[7] = b'L';
            let (le, dle) = format_uncertain_pair(
                br.daughter_level_kev,
                10,
                2,
                br.daughter_level_offset.as_deref(),
            );
            place(&mut l_card, 9, 19, &le);
            place(&mut l_card, 19, 21, &dle);
            place(
                &mut l_card,
                21,
                39,
                &format_spin_parities(&br.daughter_spin_parities),
            );
            let _ = writeln!(out, "{}", finish_card(l_card));
        }

        match br.mode {
            DecayMode::BetaMinus => {
                append_beta_card(&mut out, &d_nucid, br, inv_scale);
                i += 1;
            }
            DecayMode::BetaPlus | DecayMode::ElectronCapture => {
                let pair_ec = if br.mode == DecayMode::BetaPlus
                    && i + 1 < dataset.branches.len()
                    && dataset.branches[i + 1].mode == DecayMode::ElectronCapture
                    && same_level(br, &dataset.branches[i + 1])
                {
                    Some(&dataset.branches[i + 1])
                } else {
                    None
                };
                append_ec_card(&mut out, &d_nucid, br, pair_ec, inv_scale);
                i += if pair_ec.is_some() { 2 } else { 1 };
            }
        }
    }

    out.push('\n');
    out
}

/// Format a slice of [`DecayDataset`] values into a single ENSDF string.
#[must_use]
pub fn format_ensdf(datasets: &[DecayDataset]) -> String {
    let mut out = String::new();
    for ds in datasets {
        out.push_str(&format_ensdf_dataset(ds));
    }
    out
}

fn write_ensdf_dataset_dyn(
    dataset: &DecayDataset,
    writer: &mut dyn Write,
) -> Result<(), EnsdfError> {
    let formatted = format_ensdf_dataset(dataset);
    writer
        .write_all(formatted.as_bytes())
        .map_err(|e| EnsdfError::Io(e.to_string()))
}

/// Write a single [`DecayDataset`] as canonical 80-character ENSDF records into `writer`.
pub fn write_ensdf_dataset<W: Write>(
    dataset: &DecayDataset,
    writer: &mut W,
) -> Result<(), EnsdfError> {
    write_ensdf_dataset_dyn(dataset, writer)
}

fn write_ensdf_dyn(datasets: &[DecayDataset], writer: &mut dyn Write) -> Result<(), EnsdfError> {
    for ds in datasets {
        write_ensdf_dataset_dyn(ds, writer)?;
    }
    Ok(())
}

/// Write multiple [`DecayDataset`] values as canonical 80-character ENSDF records into `writer`.
pub fn write_ensdf<W: Write>(datasets: &[DecayDataset], writer: &mut W) -> Result<(), EnsdfError> {
    write_ensdf_dyn(datasets, writer)
}

#[cfg(test)]
mod tests {
    use std::io;

    use bspc_types::TransitionClass;

    use super::*;
    use crate::parser::parse_ensdf;

    struct FailingWriter;

    impl Write for FailingWriter {
        fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
            Err(io::Error::other("simulated write failure"))
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn formats_nucid_and_spin_parities() {
        assert_eq!(
            format_nucid(Nuclide::from_symbol_mass("Sr", 90).expect("ok")),
            " 90SR"
        );
        assert_eq!(
            format_nucid(Nuclide::from_symbol_mass("H", 3).expect("ok")),
            "  3H "
        );
        assert_eq!(
            format_nucid(Nuclide::from_symbol_mass("Ba", 137).expect("ok")),
            "137BA"
        );

        assert_eq!(format_spin_parities(&[]), "");
        assert_eq!(
            format_spin_parities(&[SpinParity::new(3, Parity::Negative)]),
            "3/2-"
        );
        assert_eq!(
            format_spin_parities(&[SpinParity::tentative(4, Parity::Positive)]),
            "(2+)"
        );
        assert_eq!(
            format_spin_parities(&[
                SpinParity::new(2, Parity::Positive),
                SpinParity::tentative(4, Parity::Negative),
            ]),
            "1+,(2-)"
        );
    }

    #[test]
    fn formats_scalars_qualifiers_and_half_lives() {
        assert_eq!(format_scalar(0.0, 10), "0.0");
        assert_eq!(format_scalar(1.5e7, 10), "1.5000E7");
        assert_eq!(format_scalar(1.5e7, 5), "1.5E7");
        assert_eq!(format_scalar(1.5e7, 3), "2E7");
        assert_eq!(format_scalar(12345.67, 5), "12346");
        assert_eq!(format_scalar(123_456.7, 4), "123457");

        for q in [
            Qualifier::Approximate,
            Qualifier::LessThan,
            Qualifier::LessOrEqual,
            Qualifier::GreaterThan,
            Qualifier::GreaterOrEqual,
            Qualifier::Calculated,
            Qualifier::Systematic,
        ] {
            let (v, u) = format_uncertain_pair(Uncertain::qualified(12.3, q), 10, 2, None);
            assert_eq!(v, "12.3");
            assert_ne!(u, "");
        }

        // Large-exponent scientific uncertainty, narrow scientific fallback, and 1-digit uncertainty
        let (sv, su) = format_uncertain_pair(Uncertain::symmetric(1.2522e9, 2.7e6), 10, 2, None);
        assert!(sv.contains('E'));
        assert_ne!(su, "");
        let (sv_narrow, su_narrow) =
            format_uncertain_pair(Uncertain::symmetric(1.2522e9, 2.7e6), 2, 2, None);
        assert_ne!(sv_narrow, "");
        assert_eq!(su_narrow, "");
        let (iv, iu) = format_uncertain_pair(Uncertain::symmetric(500.0, 10.0), 10, 2, None);
        assert_eq!(iv, "500");
        assert_eq!(iu, "10");
        let (narrow_v, narrow_u) =
            format_uncertain_pair(Uncertain::symmetric(12.3, 0.2), 10, 1, None);
        assert_eq!(narrow_v, "12.3");
        assert_eq!(narrow_u, "2");
        let (fallback_v, fallback_u) =
            format_uncertain_pair(Uncertain::symmetric(12.3456, 0.0001), 3, 1, None);
        assert_ne!(fallback_v, "");
        assert_eq!(fallback_u, "");

        let (hl_str, _) = format_half_life(Uncertain::exact(1e-20));
        assert!(hl_str.ends_with("AS"));
    }

    #[test]
    fn round_trips_beta_ec_continuations_offsets_and_normalization() {
        let sample = concat!(
            " 64NI    64CU EC DECAY (12.7004 H)                                              \n",
            " 64CU  P 10.0+X      1+                12.7004 H 13             1674.6    2     \n",
            " 64NI  N                        0.615     1.0                                   \n",
            " 64NI  L 0.0+Y       0+                                                         \n",
            " 64NI  E 1674.6    2 28.6    2 71.4    2 4.97                                   \n",
            " 64NI2 E EAV=278.21 9$CK=0.6332 21$CL=0.0677 14$CM=0.01105 36$CN+=0.002         \n",
            " 64NI  L 1345.8      2+                                                         \n",
            " 64NI  E                       0.77    2 5.51                                1U \n",
            "\n",
            " 90Y     90SR B- DECAY (28.80 Y)                                                \n",
            " 90SR  P 0.0         0+                28.80 Y   7              545.9     14    \n",
            " 90Y   L 0.0         2-                                                         \n",
            " 90Y   B 545.9     14100.0               9.40                                1U \n",
            " 90Y 2 B EAV=195.8 6                                                            \n",
        );
        let parsed1 = parse_ensdf(sample).expect("parse 1");
        assert_eq!(parsed1.len(), 2);
        assert_eq!(parsed1[0].parent.energy_offset.as_deref(), Some("+X"));
        assert_eq!(
            parsed1[0].branches[0].daughter_level_offset.as_deref(),
            Some("+Y")
        );
        assert!(parsed1[0].branches[0].continuation.ck.is_some());
        assert!(parsed1[0].branches[0].continuation.cnp.is_some());
        assert!(parsed1[1].branches[0].continuation.eav_kev.is_some());

        let mut buf = Vec::new();
        write_ensdf(&parsed1, &mut buf).expect("write");
        let text = String::from_utf8(buf).expect("utf8");
        for line in text.lines() {
            if !line.is_empty() {
                assert_eq!(
                    line.len(),
                    80,
                    "every ENSDF card must be 80 chars: '{line}'"
                );
            }
        }

        let parsed2 = parse_ensdf(&text).expect("parse 2");
        assert_eq!(parsed2.len(), 2);
        assert_eq!(parsed2[0].parent.energy_offset.as_deref(), Some("+X"));
        assert_eq!(parsed2[0].branches.len(), parsed1[0].branches.len());
        assert_eq!(
            parsed2[1].branches[0].transition_class,
            TransitionClass::UniqueForbidden(1)
        );
        assert!((parsed2[0].branches[0].continuation.ck.expect("ck").value - 0.6332).abs() < 1e-4);
    }

    #[test]
    fn round_trips_beta_plus_only_with_explicit_endpoint_and_zero_scale() {
        let mut ds = parse_ensdf(concat!(
            " 22NE    22NA B+ DECAY                                                          \n",
            " 22NA  P 0.0         3+                2.6018 Y  22             2842.3    2     \n",
            " 22NE  L 1274.5      2+                                                         \n",
            " 22NE  E 1567.8    2 90.4    1                                                  \n",
        ))
        .expect("parse");
        ds[0].normalization.nb = 0.0;
        let text = format_ensdf(&ds);
        assert!(text.contains(" 22NE  E "));

        // Write single dataset + error propagation + flush
        let mut single_buf = Vec::new();
        write_ensdf_dataset(&ds[0], &mut single_buf).expect("write single");
        assert_ne!(single_buf.len(), 0);
        FailingWriter.flush().expect("flush ok");
        let err = write_ensdf(&ds, &mut FailingWriter).expect_err("io err");
        assert_eq!(err, EnsdfError::Io("simulated write failure".to_string()));

        // Dataset with missing half-life, missing Q, missing branch fields, and 2 branches on same level
        let mut sparse = ds[0].clone();
        sparse.parent.half_life_sec = None;
        sparse.parent.q_value_kev = None;
        let b_sparse = DecayBranch {
            mode: DecayMode::BetaMinus,
            daughter_level_kev: Uncertain::exact(0.0),
            daughter_level_offset: None,
            daughter_spin_parities: Vec::new(),
            endpoint_kev: None,
            intensity_percent: None,
            log_ft: None,
            transition_class: TransitionClass::Allowed,
            ensdf_uniqueness: None,
            continuation: BranchContinuation::default(),
            diagnostics: Vec::new(),
        };
        sparse.branches = vec![b_sparse.clone(), b_sparse];
        let sparse_text = format_ensdf_dataset(&sparse);
        assert_eq!(sparse_text.matches("  L ").count(), 1);
        assert_eq!(sparse_text.matches("  B ").count(), 2);
    }
}
