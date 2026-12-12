//! Low-level ENSDF fixed-column field parsers (NUCID, uncertainties, half-lives, spin-parity).

use bspc_types::{Nuclide, Parity, Qualifier, SpinParity, Uncertain};

use crate::error::EnsdfError;
use crate::model::BranchContinuation;

/// Seconds per Julian year (365.2422 days, standard nuclear data convention).
const SECONDS_PER_YEAR: f64 = 31_556_926.0;

/// Parse an ENSDF 5-character NUCID field (e.g. `" 90SR"`, `"137BA"`, `"  3H "` -> `Nuclide`).
pub fn parse_nucid(raw: &str) -> Result<Nuclide, EnsdfError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(EnsdfError::InvalidNucid(raw.to_string()));
    }
    let split_idx = trimmed
        .find(|c: char| c.is_ascii_alphabetic())
        .ok_or_else(|| EnsdfError::InvalidNucid(raw.to_string()))?;
    let (mass_str, sym_str) = trimmed.split_at(split_idx);
    let mass: u16 = mass_str
        .parse()
        .map_err(|_| EnsdfError::InvalidNucid(raw.to_string()))?;
    Nuclide::from_symbol_mass(sym_str, mass).map_err(|_| EnsdfError::InvalidNucid(raw.to_string()))
}

/// Compute the place value of the least-significant digit of a numeric string (e.g. `"545.9"` -> `0.1`,
/// `"1.2522E9"` -> `1e5`).
fn last_digit_unit(val_str: &str) -> f64 {
    let trimmed = val_str.trim();
    let (mantissa, exp) = trimmed.find(['E', 'e']).map_or((trimmed, 0), |idx| {
        let (m, e_part) = trimmed.split_at(idx);
        let exp_val: i32 = e_part[1..].trim().parse().unwrap_or(0);
        (m, exp_val)
    });
    let frac_digits = mantissa
        .find('.')
        .map_or(0, |dot| (mantissa.len() - dot - 1) as i32);
    10.0_f64.powi(exp - frac_digits)
}

/// Split an optional ENSDF floating-band suffix (e.g. `"+X"`, `"+Y"`) without breaking `1.2E+3`.
fn split_energy_offset(v_trim: &str) -> (&str, Option<String>) {
    for (idx, ch) in v_trim.char_indices() {
        if ch == '+' && idx > 0 {
            let after = v_trim[idx + 1..].trim();
            if after
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic())
            {
                return (v_trim[..idx].trim(), Some(format!("+{after}")));
            }
        }
    }
    (v_trim, None)
}

/// Parse an ENSDF value + uncertainty column pair along with any floating-band suffix (`+X`, `+Y`).
pub fn parse_uncertain_with_offset(
    val_str: &str,
    unc_str: &str,
) -> Result<(Option<Uncertain>, Option<String>), EnsdfError> {
    let v_trim = val_str.trim();
    if v_trim.is_empty() {
        return Ok((None, None));
    }
    let (numeric_part, offset) = split_energy_offset(v_trim);
    let value: f64 = numeric_part
        .parse()
        .map_err(|_| EnsdfError::InvalidNumber(v_trim.to_string()))?;

    let u_trim = unc_str.trim();
    if u_trim.is_empty() {
        return Ok((Some(Uncertain::exact(value)), offset));
    }

    let qualifier = match u_trim.to_ascii_uppercase().as_str() {
        "AP" => Some(Qualifier::Approximate),
        "LT" => Some(Qualifier::LessThan),
        "LE" => Some(Qualifier::LessOrEqual),
        "GT" => Some(Qualifier::GreaterThan),
        "GE" => Some(Qualifier::GreaterOrEqual),
        "CA" => Some(Qualifier::Calculated),
        "SY" => Some(Qualifier::Systematic),
        _ => None,
    };
    if let Some(q) = qualifier {
        return Ok((Some(Uncertain::qualified(value, q)), offset));
    }

    let unit = last_digit_unit(numeric_part);
    if let Ok(digits) = u_trim.parse::<u32>() {
        return Ok((
            Some(Uncertain::symmetric(value, f64::from(digits) * unit)),
            offset,
        ));
    }

    Err(EnsdfError::InvalidNumber(format!("{v_trim} ({u_trim})")))
}

/// Parse an ENSDF value + uncertainty column pair into `Option<Uncertain>`.
///
/// Handles standard ENSDF last-digit uncertainties (e.g. `"545.9"` + `"14"` $\implies 545.9 \pm 1.4$)
/// as well as qualitative flags (`LT`, `LE`, `GT`, `GE`, `AP`, `CA`, `SY`).
pub fn parse_uncertain(val_str: &str, unc_str: &str) -> Result<Option<Uncertain>, EnsdfError> {
    Ok(parse_uncertain_with_offset(val_str, unc_str)?.0)
}

/// Parse `$`-delimited key-value entries from an ENSDF continuation record (`2B`, `S B`, `2E`, `S E`)
/// into a [`BranchContinuation`] struct.
pub fn parse_continuation_fields(text: &str, target: &mut BranchContinuation) {
    for raw_entry in text.split('$') {
        let entry = raw_entry.trim();
        let Some((key_raw, rhs_raw)) = entry.split_once('=') else {
            continue;
        };
        let key = key_raw.trim().to_ascii_uppercase();
        let mut parts = rhs_raw.split_whitespace();
        let Some(val_tok) = parts.next() else {
            continue;
        };
        let unc_tok = parts.next().unwrap_or("");
        let Ok(Some(parsed)) = parse_uncertain(val_tok, unc_tok) else {
            continue;
        };
        match key.as_str() {
            "EAV" => target.eav_kev = Some(parsed),
            "CK" => target.ck = Some(parsed),
            "CL" => target.cl = Some(parsed),
            "CM" => target.cm = Some(parsed),
            "CM+" | "CN+" => target.cnp = Some(parsed),
            _ => {}
        }
    }
}

/// Parse an ENSDF half-life field (`"28.80 Y"`, `"5.2711 Y"`, `"12.7004 H"`, `"STABLE"`)
/// with its uncertainty column into seconds (`Option<Uncertain>`, `None` for blank or `STABLE`).
pub fn parse_half_life_seconds(
    val_str: &str,
    unc_str: &str,
) -> Result<Option<Uncertain>, EnsdfError> {
    let trimmed = val_str.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("STABLE") {
        return Ok(None);
    }

    let (num_str, rest) = trimmed
        .split_once(char::is_whitespace)
        .ok_or_else(|| EnsdfError::InvalidHalfLife(trimmed.to_string()))?;
    let unit_str = rest.split_whitespace().next().unwrap_or("");

    let scale = match unit_str.to_ascii_uppercase().as_str() {
        "Y" => SECONDS_PER_YEAR,
        "D" => 86_400.0,
        "H" => 3_600.0,
        "M" => 60.0,
        "S" => 1.0,
        "MS" => 1.0e-3,
        "US" => 1.0e-6,
        "NS" => 1.0e-9,
        "PS" => 1.0e-12,
        "FS" => 1.0e-15,
        "AS" => 1.0e-18,
        _ => return Err(EnsdfError::InvalidHalfLife(trimmed.to_string())),
    };

    Ok(parse_uncertain(num_str, unc_str)?.map(|base| Uncertain {
        value: base.value * scale,
        unc_plus: base.unc_plus.map(|u| u * scale),
        unc_minus: base.unc_minus.map(|u| u * scale),
        qualifier: base.qualifier,
    }))
}

/// Parse a single spin token (e.g. `"0+"`, `"3/2-"`, `"(2+)"`, `"5/2"`) with an optional default parity.
fn parse_single_jp(token: &str, default_tentative: bool) -> Option<SpinParity> {
    let t = token.trim();
    if t.is_empty() {
        return None;
    }
    let has_parens = t.contains('(') || t.contains(')');
    let cleaned = t.replace(['(', ')', '[', ']'], "");
    let cleaned = cleaned.trim();
    let (spin_part, parity) = if let Some(s) = cleaned.strip_suffix('+') {
        (s, Parity::Positive)
    } else {
        let s = cleaned.strip_suffix('-')?;
        (s, Parity::Negative)
    };

    let two_j: u16 = if let Some((num_s, den_s)) = spin_part.split_once('/') {
        if den_s != "2" {
            return None;
        }
        num_s.parse().ok()?
    } else {
        let j: u16 = spin_part.parse().ok()?;
        j.checked_mul(2)?
    };

    Some(SpinParity {
        two_j,
        parity,
        tentative: default_tentative || has_parens,
    })
}

/// Parse an ENSDF spin-parity (`J`) field into all candidate `SpinParity` assignments.
///
/// Handles firm (`"0+"`, `"3/2-"`), tentative (`"(2+)"`), and multi-candidate
/// (`"1/2-,3/2-"`, `"(5/2+,7/2+)"`) ENSDF strings.
pub fn parse_spin_parity(field: &str) -> Vec<SpinParity> {
    let trimmed = field.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let outer_tentative = trimmed.starts_with('(') && trimmed.ends_with(')');
    let inner = if outer_tentative {
        &trimmed[1..trimmed.len() - 1]
    } else {
        trimmed
    };

    let mut out = Vec::new();
    for part in inner.split(',') {
        if let Some(jp) = parse_single_jp(part, outer_tentative) {
            out.push(jp);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nucid_parsing_valid_and_invalid() {
        let sr90 = parse_nucid(" 90SR").expect("valid");
        assert_eq!(sr90.to_string(), "90Sr");
        let h3 = parse_nucid("  3H ").expect("valid");
        assert_eq!(h3.to_string(), "3H");
        let ba137 = parse_nucid("137BA").expect("valid");
        assert_eq!(ba137.to_string(), "137Ba");

        assert!(parse_nucid("     ").is_err());
        assert!(parse_nucid("12345").is_err());
        assert!(parse_nucid("ABCDE").is_err());
        assert!(parse_nucid(" 90XX").is_err());
    }

    #[test]
    fn uncertain_parsing_digits_scientific_and_qualifiers() {
        assert_eq!(parse_uncertain("   ", "").expect("ok"), None);

        let u1 = parse_uncertain("545.9", "14").expect("ok").expect("some");
        assert!((u1.value - 545.9).abs() < 1e-12);
        assert!((u1.sigma().expect("unc") - 1.4).abs() < 1e-12);

        let u2 = parse_uncertain("1.2522E9", "27")
            .expect("ok")
            .expect("some");
        assert!((u2.value - 1.2522e9).abs() < 1.0);
        assert!((u2.sigma().expect("unc") - 2.7e6).abs() < 1.0);

        let u3 = parse_uncertain("100", "").expect("ok").expect("some");
        assert_eq!(u3.sigma(), None);

        for (flag, expected) in [
            ("AP", Qualifier::Approximate),
            ("LT", Qualifier::LessThan),
            ("LE", Qualifier::LessOrEqual),
            ("GT", Qualifier::GreaterThan),
            ("GE", Qualifier::GreaterOrEqual),
            ("CA", Qualifier::Calculated),
            ("SY", Qualifier::Systematic),
        ] {
            let u = parse_uncertain("12.3", flag).expect("ok").expect("some");
            assert_eq!(u.qualifier, expected);
        }

        assert!(parse_uncertain("notnum", "").is_err());
        assert!(parse_uncertain("12.3", "??").is_err());
    }

    #[test]
    fn half_life_parsing_all_units() {
        assert_eq!(parse_half_life_seconds("   ", "").expect("ok"), None);
        assert_eq!(parse_half_life_seconds("STABLE", "").expect("ok"), None);

        let hl_y = parse_half_life_seconds("28.80 Y", "7")
            .expect("ok")
            .expect("some");
        assert!((hl_y.value - 28.80 * SECONDS_PER_YEAR).abs() < 1.0);
        assert!((hl_y.sigma().expect("unc") - 0.07 * SECONDS_PER_YEAR).abs() < 1.0);

        for (txt, expected) in [
            ("1 D", 86_400.0),
            ("1 H", 3_600.0),
            ("1 M", 60.0),
            ("1 S", 1.0),
            ("1 MS", 1e-3),
            ("1 US", 1e-6),
            ("1 NS", 1e-9),
            ("1 PS", 1e-12),
            ("1 FS", 1e-15),
            ("1 AS", 1e-18),
        ] {
            let got = parse_half_life_seconds(txt, "").expect("ok").expect("some");
            assert!((got.value - expected).abs() / expected < 1e-12);
        }

        assert!(parse_half_life_seconds("12.3", "").is_err());
        assert!(parse_half_life_seconds("12.3 ZZZ", "").is_err());
        assert!(parse_half_life_seconds("bad S", "").is_err());
    }

    #[test]
    fn spin_parity_parsing_firm_tentative_and_multi() {
        assert_eq!(parse_spin_parity("   "), Vec::new());

        let j1 = parse_spin_parity("3/2-");
        assert_eq!(j1, vec![SpinParity::new(3, Parity::Negative)]);

        let j2 = parse_spin_parity("(2+)");
        assert_eq!(j2, vec![SpinParity::tentative(4, Parity::Positive)]);

        let j3 = parse_spin_parity("(5/2+,7/2+)");
        assert_eq!(
            j3,
            vec![
                SpinParity::tentative(5, Parity::Positive),
                SpinParity::tentative(7, Parity::Positive),
            ]
        );

        // Malformed / missing parity / bad denominator / overflow are skipped cleanly
        assert_eq!(parse_spin_parity("2,3/4+,x/2+,x+,40000+, "), Vec::new());
    }

    #[test]
    fn offset_and_continuation_field_parsing() {
        let (u, off) = parse_uncertain_with_offset("123.4+X", "5").expect("ok");
        assert!((u.expect("val").value - 123.4).abs() < 1e-12);
        assert_eq!(off.as_deref(), Some("+X"));

        // Scientific E+3 must NOT be split as an offset
        let (sci, sci_off) = parse_uncertain_with_offset("1.2E+3", "").expect("ok");
        assert!((sci.expect("val").value - 1200.0).abs() < 1e-12);
        assert_eq!(sci_off, None);

        let mut cont = BranchContinuation::default();
        assert!(cont.is_empty());
        parse_continuation_fields(
            "NOEQUALS$EAV=$CK=bad$EAV=195.8 6$CK=0.812 5$CL=0.142 3$CM=0.036 2$CM+=0.010 1$OTHER=5",
            &mut cont,
        );
        assert!(!cont.is_empty());
        assert!((cont.eav_kev.expect("eav").value - 195.8).abs() < 1e-12);
        assert!((cont.ck.expect("ck").value - 0.812).abs() < 1e-12);
        assert!((cont.cl.expect("cl").value - 0.142).abs() < 1e-12);
        assert!((cont.cm.expect("cm").value - 0.036).abs() < 1e-12);
        assert!((cont.cnp.expect("cnp").value - 0.010).abs() < 1e-12);
    }
}
