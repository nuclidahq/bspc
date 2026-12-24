//! Tier-3 Golden Nuclide validation comparing the analytical engine against harvested
//! IAEA LiveChart evaluated reference observables (<E_beta>, log ft) and LNHB DDEP ENSDF inputs.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use bspc_engine::{ExchangeKind, PhysicsConfig, SpectrumEngine};
use bspc_ensdf::{ReferenceTable, parse_ensdf};
use bspc_types::{DecayMode, EnergyGrid};

fn golden_dir() -> PathBuf {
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
fn validates_analytical_mean_energies_against_golden_nuclides() {
    let dir = golden_dir();
    let ref_csv = fs::read_to_string(dir.join("ground_states_ame_am2013.csv")).expect("csv");
    let ref_table = Arc::new(ReferenceTable::from_livechart_csv(&ref_csv).expect("parse csv"));
    let engine = SpectrumEngine::new(PhysicsConfig::analytical()).with_reference_table(ref_table);

    // (LNHB filename, mode, expected <E_beta> keV from IAEA LiveChart/DDEP, max relative diff %)
    let cases: [(&str, DecayMode, f64, f64); 8] = [
        ("P-32.ens", DecayMode::BetaMinus, 694.9, 1.0),
        ("S-35.ens", DecayMode::BetaMinus, 48.75, 2.5),
        ("Co-60.ens", DecayMode::BetaMinus, 96.5, 2.0),
        ("Sr-90.ens", DecayMode::BetaMinus, 195.7, 1.5),
        ("Y-90.ens", DecayMode::BetaMinus, 932.4, 1.0),
        ("K-40.ens", DecayMode::BetaMinus, 583.9, 1.0),
        ("F-18.ens", DecayMode::BetaPlus, 249.5, 1.0),
        ("Na-22.ens", DecayMode::BetaPlus, 216.0, 1.5),
    ];

    for (file, mode, expected_mean_kev, max_rel_pct) in cases {
        let text = fs::read_to_string(dir.join("ensdf").join(file)).expect("read ensdf");
        let datasets = parse_ensdf(&text).expect("parse ensdf");
        let ds = datasets
            .iter()
            .find(|d| d.branches.iter().any(|b| b.mode == mode))
            .unwrap_or_else(|| panic!("no dataset with mode {mode:?} in {file}"));

        let max_ep = ds
            .branches
            .iter()
            .filter(|b| b.mode == mode)
            .filter_map(|b| b.endpoint_kev.map(|u| u.value))
            .fold(100.0_f64, f64::max);
        let grid = EnergyGrid::linear_kev(0.0, max_ep + 10.0, 200).expect("grid");

        let result = engine
            .compute_dataset(ds, &grid)
            .unwrap_or_else(|e| panic!("compute failed for {file}: {e}"));
        let rel_pct =
            100.0 * (result.mean_energy_kev - expected_mean_kev).abs() / expected_mean_kev;
        assert!(
            rel_pct <= max_rel_pct,
            "{file}: got <E>={:.3} keV vs expected {:.3} keV (diff={:.2}% > {:.2}%)",
            result.mean_energy_kev,
            expected_mean_kev,
            rel_pct,
            max_rel_pct
        );
    }
}

#[test]
fn validates_dirac_exchange_on_low_energy_golden_nuclides() {
    let dir = golden_dir();
    let ref_csv = fs::read_to_string(dir.join("ground_states_ame_am2013.csv")).expect("csv");
    let ref_table = Arc::new(ReferenceTable::from_livechart_csv(&ref_csv).expect("parse csv"));
    // The evaluated means also exclude the atomic overlap correction.
    let config = PhysicsConfig {
        atomic_overlap: false,
        ..PhysicsConfig::standard_dirac()
    };
    let engine = SpectrumEngine::new(config).with_reference_table(ref_table);

    // (LNHB filename, expected <E_beta> keV from IAEA LiveChart/DDEP, max relative diff %)
    // The evaluated means exclude atomic exchange; exchange lowers the 63Ni mean by about 1.8%
    // (Mougeot, Radioprotection 49 (2014) 269, validated against the measured spectrum).
    let cases: [(&str, f64, f64); 4] = [
        ("H-3.ens", 5.682, 2.0),
        ("Ni-63.ens", 17.44, 3.0),
        ("Ru-106.ens", 10.03, 3.0),
        ("Pu-241.ens", 5.227, 4.0),
    ];

    for (file, expected_mean_kev, max_rel_pct) in cases {
        let text = fs::read_to_string(dir.join("ensdf").join(file)).expect("read ensdf");
        let datasets = parse_ensdf(&text).expect("parse ensdf");
        let ds = datasets
            .iter()
            .find(|d| d.branches.iter().any(|b| b.mode == DecayMode::BetaMinus))
            .unwrap_or_else(|| panic!("no B- dataset in {file}"));
        let max_ep = ds
            .branches
            .iter()
            .filter(|b| b.mode == DecayMode::BetaMinus)
            .filter_map(|b| b.endpoint_kev.map(|u| u.value))
            .fold(20.0_f64, f64::max);
        let grid = EnergyGrid::linear_kev(0.0, max_ep + 1.0, 200).expect("grid");

        let result = engine
            .compute_dataset(ds, &grid)
            .unwrap_or_else(|e| panic!("dirac compute failed for {file}: {e}"));
        let rel_pct =
            100.0 * (result.mean_energy_kev - expected_mean_kev).abs() / expected_mean_kev;
        assert!(
            rel_pct <= max_rel_pct,
            "{file} (Dirac+exchange): got <E>={:.4} keV vs expected {:.4} keV (diff={:.2}% > {:.2}%)",
            result.mean_energy_kev,
            expected_mean_kev,
            rel_pct,
            max_rel_pct
        );
    }

    // Exchange shift of the 63Ni mean energy: Mougeot (2014) reports about -1.8%
    let no_ex = SpectrumEngine::new(PhysicsConfig {
        atomic_exchange: ExchangeKind::None,
        ..PhysicsConfig::standard_dirac()
    })
    .with_reference_table(Arc::new(
        ReferenceTable::from_livechart_csv(&ref_csv).expect("parse csv"),
    ));
    let text = fs::read_to_string(dir.join("ensdf").join("Ni-63.ens")).expect("read ni63");
    let ds = &parse_ensdf(&text).expect("parse ni63")[0];
    let grid = EnergyGrid::linear_kev(0.0, 68.0, 200).expect("grid");
    let with_ex = engine
        .compute_dataset(ds, &grid)
        .expect("ex")
        .mean_energy_kev;
    let without = no_ex
        .compute_dataset(ds, &grid)
        .expect("no ex")
        .mean_energy_kev;
    let shift_pct = 100.0 * (with_ex - without) / without;
    assert!(
        (-3.5..=-1.0).contains(&shift_pct),
        "63Ni exchange shift {shift_pct:.2}% outside [-3.5%, -1.0%]"
    );
}

#[test]
fn validates_ec_and_ec_beta_plus_against_ddep_golden_nuclides() {
    let dir = golden_dir();
    let ref_csv = fs::read_to_string(dir.join("ground_states_ame_am2013.csv")).expect("csv");
    let ref_table = Arc::new(ReferenceTable::from_livechart_csv(&ref_csv).expect("parse csv"));
    let engine =
        SpectrumEngine::new(PhysicsConfig::standard_dirac()).with_reference_table(ref_table);
    let grid = EnergyGrid::linear_kev(0.0, 600.0, 61).expect("grid");

    // 55Fe -> 55Mn (DDEP: P_K = 0.8804, P_L = 0.1024, P_M = 0.0161)
    let fe_text = fs::read_to_string(dir.join("ensdf").join("Fe-55.ens")).expect("fe55");
    let fe_ds = &parse_ensdf(&fe_text).expect("parse fe55")[0];
    let fe_res = engine.compute_dataset(fe_ds, &grid).expect("compute fe55");
    let fe_gs = fe_res
        .ec_branches
        .iter()
        .max_by(|a, b| a.intensity_percent.total_cmp(&b.intensity_percent))
        .expect("main branch");
    assert!(
        (fe_gs.capture.p_k - 0.8804).abs() < 0.02,
        "55Fe P_K={:.4}",
        fe_gs.capture.p_k
    );
    assert!(
        (fe_gs.capture.p_l - 0.1024).abs() < 0.02,
        "55Fe P_L={:.4}",
        fe_gs.capture.p_l
    );

    // 109Cd -> 109Ag (DDEP: P_K = 0.812, P_L = 0.150, P_M = 0.032)
    let cd_text = fs::read_to_string(dir.join("ensdf").join("Cd-109.ens")).expect("cd109");
    let cd_ds = &parse_ensdf(&cd_text).expect("parse cd109")[0];
    let cd_res = engine.compute_dataset(cd_ds, &grid).expect("compute cd109");
    let cd_main = &cd_res.ec_branches[0];
    assert!(
        (cd_main.capture.p_k - 0.812).abs() < 0.03,
        "109Cd P_K={:.4}",
        cd_main.capture.p_k
    );
    assert!(
        (cd_main.capture.p_l - 0.150).abs() < 0.03,
        "109Cd P_L={:.4}",
        cd_main.capture.p_l
    );

    // 133Ba -> 133Cs (DDEP main 437 keV branch: P_K = 0.671, P_L = 0.251)
    let ba_text = fs::read_to_string(dir.join("ensdf").join("Ba-133.ens")).expect("ba133");
    let ba_ds = &parse_ensdf(&ba_text).expect("parse ba133")[0];
    let ba_res = engine.compute_dataset(ba_ds, &grid).expect("compute ba133");
    let ba_main = ba_res
        .ec_branches
        .iter()
        .max_by(|a, b| a.intensity_percent.total_cmp(&b.intensity_percent))
        .expect("ba133 main");
    assert!(
        (ba_main.capture.p_k - 0.671).abs() < 0.05,
        "133Ba P_K={:.4}",
        ba_main.capture.p_k
    );

    // 22Na -> 22Ne (DDEP 1274.5 keV branch: EC/beta+ ~ 0.105 - 0.112)
    let na_text = fs::read_to_string(dir.join("ensdf").join("Na-22.ens")).expect("na22");
    let na_ds = &parse_ensdf(&na_text).expect("parse na22")[0];
    let na_res = engine.compute_dataset(na_ds, &grid).expect("compute na22");
    let na_ec = na_res
        .ec_branches
        .iter()
        .max_by(|a, b| a.intensity_percent.total_cmp(&b.intensity_percent))
        .expect("na22 main ec");
    let ratio = na_ec.capture.ec_to_beta_plus_ratio.expect("ec/beta+");
    assert!((ratio - 0.108).abs() < 0.02, "22Na EC/beta+ = {ratio:.4}");
}

#[test]
fn validates_non_unique_forbidden_golden_nuclides() {
    let dir = golden_dir();
    let ref_csv = fs::read_to_string(dir.join("ground_states_ame_am2013.csv")).expect("csv");
    let ref_table = Arc::new(ReferenceTable::from_livechart_csv(&ref_csv).expect("parse csv"));
    let engine =
        SpectrumEngine::new(PhysicsConfig::standard_dirac()).with_reference_table(ref_table);

    // (LNHB filename, expected total <E_beta> keV from LNHB DDEP EAV= records, max relative diff %)
    let cases: [(&str, f64, f64); 6] = [
        ("Bi-210.ens", 317.0, 2.5),
        ("Tc-99.ens", 98.51, 3.0),
        ("Rb-87.ens", 56.47, 3.5),
        ("Cs-137.ens", 179.57, 2.5),
        ("Sm-151.ens", 19.40, 3.5),
        ("Au-198.ens", 312.4, 2.5),
    ];

    for (file, expected_mean_kev, max_rel_pct) in cases {
        let text = fs::read_to_string(dir.join("ensdf").join(file)).expect("read ensdf");
        let datasets = parse_ensdf(&text).expect("parse ensdf");
        let ds = datasets
            .iter()
            .find(|d| d.branches.iter().any(|b| b.mode == DecayMode::BetaMinus))
            .unwrap_or_else(|| panic!("no B- dataset in {file}"));
        let max_ep = ds
            .branches
            .iter()
            .filter(|b| b.mode == DecayMode::BetaMinus)
            .filter_map(|b| b.endpoint_kev.map(|u| u.value))
            .fold(100.0_f64, f64::max);
        let grid = EnergyGrid::linear_kev(0.0, max_ep + 10.0, 200).expect("grid");

        let result = engine
            .compute_dataset(ds, &grid)
            .unwrap_or_else(|e| panic!("compute failed for {file}: {e}"));
        let rel_pct =
            100.0 * (result.mean_energy_kev - expected_mean_kev).abs() / expected_mean_kev;
        assert!(
            rel_pct <= max_rel_pct,
            "{file} (non-unique): got <E>={:.3} keV vs expected {:.3} keV (diff={:.2}% > {:.2}%)",
            result.mean_energy_kev,
            expected_mean_kev,
            rel_pct,
            max_rel_pct
        );
    }
}
