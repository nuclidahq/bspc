//! Tier-3 Golden Nuclide validation comparing the analytical engine against harvested
//! IAEA LiveChart evaluated reference observables (<E_beta>, log ft) and LNHB DDEP ENSDF inputs.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use bspc_engine::{PhysicsConfig, SpectrumEngine};
use bspc_ensdf::{ReferenceTable, parse_ensdf};
use bspc_types::{DecayMode, EnergyGrid};

fn golden_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("benchmarks")
        .join("golden")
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
