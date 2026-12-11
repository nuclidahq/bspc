//! Read -> Write -> Read round-trip tests, streaming archive tests, and property-based fuzz tests.

use std::fs;
use std::io::Cursor;
use std::path::PathBuf;

use bspc_ensdf::{
    BranchContinuation, DecayBranch, DecayDataset, NormalizationRecord, ParentRecord, format_ensdf,
    format_ensdf_dataset, parse_ensdf, parse_ensdf_reader,
};
use bspc_types::{DecayMode, Nuclide, Parity, SpinParity, TransitionClass, Uncertain};
use proptest::prelude::*;

fn ensdf_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("benchmarks")
        .join("golden")
        .join("ensdf")
}

fn approx_opt_uncertain(a: Option<Uncertain>, b: Option<Uncertain>, rel_tol: f64, abs_tol: f64) {
    assert_eq!(
        a.is_some(),
        b.is_some(),
        "presence mismatch: {a:?} vs {b:?}"
    );
    if let (Some(ua), Some(ub)) = (a, b) {
        let diff = (ua.value - ub.value).abs();
        let bound = abs_tol.max(rel_tol * ua.value.abs().max(ub.value.abs()));
        assert!(
            diff <= bound,
            "value mismatch: {} vs {} (diff {diff} > bound {bound})",
            ua.value,
            ub.value
        );
    }
}

#[test]
fn round_trip_read_write_read_all_27_ddep_files() {
    let dir = ensdf_dir();
    let mut files: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("read dir")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "ens"))
        .collect();
    files.sort();
    assert_eq!(files.len(), 27);

    let mut total_eav = 0usize;
    let mut total_ck = 0usize;

    for path in &files {
        let original = fs::read_to_string(path).expect("read file");
        let ds1 = parse_ensdf(&original).expect("parse original");
        let written = format_ensdf(&ds1);

        // Verify strict 80-column card width on every non-blank line
        for line in written.lines() {
            if !line.is_empty() {
                assert_eq!(
                    line.len(),
                    80,
                    "non-80-col line in {}: '{line}'",
                    path.display()
                );
            }
        }

        let ds2 = parse_ensdf(&written).unwrap_or_else(|e| {
            panic!(
                "round-trip re-parse failed for {}: {e}\n{written}",
                path.display()
            )
        });
        assert_eq!(
            ds1.len(),
            ds2.len(),
            "dataset count mismatch in {}",
            path.display()
        );

        for (a, b) in ds1.iter().zip(ds2.iter()) {
            assert_eq!(a.daughter, b.daughter);
            assert_eq!(a.parent.nuclide, b.parent.nuclide);
            assert_eq!(a.parent.spin_parities, b.parent.spin_parities);
            assert_eq!(a.parent.energy_offset, b.parent.energy_offset);
            approx_opt_uncertain(
                Some(a.parent.level_energy_kev),
                Some(b.parent.level_energy_kev),
                1e-2,
                0.5,
            );
            approx_opt_uncertain(a.parent.q_value_kev, b.parent.q_value_kev, 1e-2, 0.5);
            assert_eq!(
                a.branches.len(),
                b.branches.len(),
                "branch count in {}",
                path.display()
            );

            for (ba, bb) in a.branches.iter().zip(b.branches.iter()) {
                assert_eq!(ba.mode, bb.mode);
                assert_eq!(ba.transition_class, bb.transition_class);
                assert_eq!(ba.daughter_spin_parities, bb.daughter_spin_parities);
                assert_eq!(ba.daughter_level_offset, bb.daughter_level_offset);
                approx_opt_uncertain(
                    Some(ba.daughter_level_kev),
                    Some(bb.daughter_level_kev),
                    1e-2,
                    0.5,
                );
                approx_opt_uncertain(ba.endpoint_kev, bb.endpoint_kev, 1e-2, 0.5);
                approx_opt_uncertain(ba.intensity_percent, bb.intensity_percent, 2e-2, 0.05);
                approx_opt_uncertain(ba.log_ft, bb.log_ft, 1e-2, 0.05);
                approx_opt_uncertain(ba.continuation.eav_kev, bb.continuation.eav_kev, 1e-2, 0.1);
                approx_opt_uncertain(ba.continuation.ck, bb.continuation.ck, 1e-2, 1e-3);
                approx_opt_uncertain(ba.continuation.cl, bb.continuation.cl, 1e-2, 1e-3);
                approx_opt_uncertain(ba.continuation.cm, bb.continuation.cm, 1e-2, 1e-3);
                approx_opt_uncertain(ba.continuation.cnp, bb.continuation.cnp, 1e-2, 1e-3);

                if ba.continuation.eav_kev.is_some() {
                    total_eav += 1;
                }
                if ba.continuation.ck.is_some() {
                    total_ck += 1;
                }
            }
        }
    }

    // Real LNHB DDEP corpus has many evaluated EAV and CK continuation records
    assert!(
        total_eav >= 10,
        "expected >=10 EAV continuations, got {total_eav}"
    );
    assert!(
        total_ck >= 5,
        "expected >=5 CK continuations, got {total_ck}"
    );
}

#[test]
fn streaming_reader_matches_slice_parser_and_scales_to_archive_volume() {
    let dir = ensdf_dir();
    let mut files: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("read dir")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "ens"))
        .collect();
    files.sort();

    let mut combined = String::new();
    for path in &files {
        combined.push_str(&fs::read_to_string(path).expect("read"));
        combined.push('\n');
    }

    let from_slice = parse_ensdf(&combined).expect("slice parse");
    let from_stream: Vec<DecayDataset> = parse_ensdf_reader(Cursor::new(combined.as_bytes()))
        .collect::<Result<Vec<_>, _>>()
        .expect("stream parse");
    assert_eq!(from_slice, from_stream);

    // Repeat 40x (>1,100 decay datasets) and stream them one by one without materializing Vec
    let archive = combined.repeat(40);
    let mut streamed_count = 0usize;
    for item in parse_ensdf_reader(Cursor::new(archive.as_bytes())) {
        let ds = item.expect("valid archive dataset");
        assert_ne!(ds.branches.len(), 0);
        streamed_count += 1;
    }
    assert_eq!(streamed_count, from_slice.len() * 40);
}

proptest! {
    #[test]
    fn parser_and_stream_never_panic_on_arbitrary_input(s in "\\PC{0,512}") {
        let _ = parse_ensdf(&s);
        for _ in parse_ensdf_reader(Cursor::new(s.as_bytes())) {}
    }

    #[test]
    fn generated_beta_minus_dataset_round_trips(
        q_kev in 100.0_f64..4000.0,
        lvl_frac in 0.0_f64..0.7,
        intensity in 1.0_f64..100.0,
        two_j_p in 0_u16..10,
        two_j_d in 0_u16..10,
        p_pos in any::<bool>(),
        d_pos in any::<bool>(),
    ) {
        let lvl_e = (q_kev * lvl_frac * 10.0).round() / 10.0;
        let q_rounded = (q_kev * 10.0).round() / 10.0;
        let int_rounded = (intensity * 10.0).round() / 10.0;

        let p_jp = SpinParity::new(
            two_j_p,
            if p_pos { Parity::Positive } else { Parity::Negative },
        );
        let d_jp = SpinParity::new(
            two_j_d,
            if d_pos { Parity::Positive } else { Parity::Negative },
        );
        let parent_nuc = Nuclide::from_symbol_mass("Sr", 90).expect("valid");
        let daughter_nuc = Nuclide::from_symbol_mass("Y", 90).expect("valid");

        let ds = DecayDataset {
            dsid: "90SR B- DECAY".to_string(),
            daughter: daughter_nuc,
            parent: ParentRecord {
                nuclide: parent_nuc,
                level_energy_kev: Uncertain::exact(0.0),
                energy_offset: None,
                spin_parities: vec![p_jp],
                half_life_sec: Some(Uncertain::exact(3600.0)),
                q_value_kev: Some(Uncertain::exact(q_rounded)),
            },
            normalization: NormalizationRecord::default(),
            branches: vec![DecayBranch {
                mode: DecayMode::BetaMinus,
                daughter_level_kev: Uncertain::exact(lvl_e),
                daughter_level_offset: None,
                daughter_spin_parities: vec![d_jp],
                endpoint_kev: Some(Uncertain::exact(q_rounded - lvl_e)),
                intensity_percent: Some(Uncertain::exact(int_rounded)),
                log_ft: Some(Uncertain::exact(6.5)),
                transition_class: TransitionClass::classify(p_jp, d_jp),
                ensdf_uniqueness: None,
                continuation: BranchContinuation::default(),
                diagnostics: Vec::new(),
            }],
        };

        let formatted = format_ensdf_dataset(&ds);
        let reparsed = parse_ensdf(&formatted).expect("round-trip parse");
        prop_assert_eq!(reparsed.len(), 1);
        let got = &reparsed[0];
        prop_assert_eq!(got.daughter, daughter_nuc);
        prop_assert_eq!(got.parent.nuclide, parent_nuc);
        prop_assert_eq!(got.branches.len(), 1);
        prop_assert_eq!(got.branches[0].transition_class, TransitionClass::classify(p_jp, d_jp));
        let ep_got = got.branches[0].endpoint_kev.expect("ep").value;
        prop_assert!((ep_got - (q_rounded - lvl_e)).abs() < 1.0);
    }
}
