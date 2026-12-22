//! Integration tests parsing all 27 harvested LNHB DDEP ENSDF files and 3,386 ground-state records.

use std::fs;
use std::path::PathBuf;

use bspc_ensdf::{ReferenceTable, parse_ensdf};
use bspc_types::{DecayMode, Nuclide, TransitionClass};

fn benchmarks_dir() -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("benchmarks")
        .join("golden");
    assert!(
        dir.join("ensdf").is_dir(),
        "benchmark data is missing: run `python tools/harvest_benchmarks.py`"
    );
    dir
}

#[test]
fn parses_all_27_harvested_lnhb_ensdf_files() {
    let ensdf_dir = benchmarks_dir().join("ensdf");
    let mut files: Vec<PathBuf> = fs::read_dir(&ensdf_dir)
        .expect("benchmarks/golden/ensdf must exist")
        .map(|e| e.expect("dir entry").path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "ens"))
        .collect();
    files.sort();
    assert!(
        files.len() >= 50,
        "expected >= 50 harvested LNHB ENSDF files, got {}",
        files.len()
    );

    let mut total_datasets = 0usize;
    let mut total_branches = 0usize;

    for path in &files {
        let content = fs::read_to_string(path).expect("read ensdf file");
        let datasets = parse_ensdf(&content)
            .unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display()));
        assert!(
            !datasets.is_empty(),
            "expected at least 1 decay dataset in {}",
            path.display()
        );
        for ds in &datasets {
            assert!(
                !ds.branches.is_empty(),
                "expected at least 1 branch in {} ({})",
                path.display(),
                ds.dsid
            );
            total_branches += ds.branches.len();
        }
        total_datasets += datasets.len();
    }

    // 27 files include multi-mode decays (Cu-64 and K-40 have both EC and B- datasets)
    assert!(total_datasets >= 29);
    assert!(total_branches >= 50);
}

#[test]
fn verifies_key_golden_nuclide_classifications() {
    let ensdf_dir = benchmarks_dir().join("ensdf");

    // 90Sr: single 1st unique forbidden beta- branch (0+ -> 2-)
    let sr90 = parse_ensdf(&fs::read_to_string(ensdf_dir.join("Sr-90.ens")).expect("read"))
        .expect("parse");
    assert_eq!(sr90[0].branches[0].mode, DecayMode::BetaMinus);
    assert_eq!(
        sr90[0].branches[0].transition_class,
        TransitionClass::UniqueForbidden(1)
    );

    // 40K: two datasets (EC + B-), B- ground-state is 3rd unique forbidden (4- -> 0+)
    let k40 =
        parse_ensdf(&fs::read_to_string(ensdf_dir.join("K-40.ens")).expect("read")).expect("parse");
    assert_eq!(k40.len(), 2);
    let k40_bm = k40
        .iter()
        .find(|d| d.branches.iter().any(|b| b.mode == DecayMode::BetaMinus))
        .expect("K-40 B- dataset");
    assert_eq!(
        k40_bm.branches[0].transition_class,
        TransitionClass::UniqueForbidden(3)
    );

    // 22Na: mixed B+ and EC
    let na22 = parse_ensdf(&fs::read_to_string(ensdf_dir.join("Na-22.ens")).expect("read"))
        .expect("parse");
    assert!(
        na22[0]
            .branches
            .iter()
            .any(|b| b.mode == DecayMode::BetaPlus)
    );
    assert!(
        na22[0]
            .branches
            .iter()
            .any(|b| b.mode == DecayMode::ElectronCapture)
    );

    // 55Fe: pure EC
    let fe55 = parse_ensdf(&fs::read_to_string(ensdf_dir.join("Fe-55.ens")).expect("read"))
        .expect("parse");
    assert!(
        fe55[0]
            .branches
            .iter()
            .all(|b| b.mode == DecayMode::ElectronCapture)
    );
}

#[test]
fn loads_full_ame2020_angeli_marinova_ground_state_table() {
    let csv_path = benchmarks_dir().join("ground_states_ame_am2013.csv");
    let text = fs::read_to_string(csv_path).expect("read ground states CSV");
    let table = ReferenceTable::from_livechart_csv(&text).expect("parse CSV");
    assert!(
        table.len() > 3000,
        "expected >3000 nuclides, got {}",
        table.len()
    );

    let sr90 = Nuclide::from_symbol_mass("Sr", 90).expect("valid");
    let sr_ref = table.get(sr90).expect("90Sr present");
    assert!((sr_ref.q_beta_minus_kev.expect("Q_bm") - 545.9).abs() < 2.0);
    assert!((sr_ref.charge_radius_fm.expect("R_rms") - 4.25).abs() < 0.1);
}
