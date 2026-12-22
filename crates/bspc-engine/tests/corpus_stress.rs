//! Full-corpus stress test exercising all 27 harvested LNHB DDEP ENSDF decay files
//! through `SpectrumEngine` (`StandardDirac` preset) in parallel via `rayon`.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use bspc_engine::{PhysicsConfig, SpectrumEngine};
use bspc_ensdf::{ReferenceTable, parse_ensdf};
use bspc_math::integrate_trapezoid;
use bspc_types::EnergyGrid;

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
fn stress_tests_all_27_ddep_ensdf_files_with_standard_dirac() {
    let dir = golden_dir();
    let ref_csv = fs::read_to_string(dir.join("ground_states_ame_am2013.csv")).expect("csv");
    let ref_table = Arc::new(ReferenceTable::from_livechart_csv(&ref_csv).expect("parse csv"));
    let engine =
        SpectrumEngine::new(PhysicsConfig::standard_dirac()).with_reference_table(ref_table);

    let mut ens_files: Vec<PathBuf> = fs::read_dir(dir.join("ensdf"))
        .expect("read ensdf dir")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("ens"))
        .collect();
    ens_files.sort();
    assert!(
        ens_files.len() >= 50,
        "expected >= 50 golden DDEP ENSDF files, got {}",
        ens_files.len()
    );

    let mut datasets = Vec::new();
    for path in &ens_files {
        let text = fs::read_to_string(path).expect("read ens");
        let parsed = parse_ensdf(&text)
            .unwrap_or_else(|e| panic!("failed to parse {}: {e}", path.display()));
        for ds in parsed {
            if !ds.branches.is_empty() {
                datasets.push(ds);
            }
        }
    }
    assert!(
        datasets.len() >= 27,
        "parsed {} decay datasets",
        datasets.len()
    );

    // Evaluate all datasets in parallel on a fine grid tailored to each dataset's max endpoint
    let mut beta_count = 0usize;
    let mut ec_count = 0usize;
    for ds in &datasets {
        let max_ep = ds
            .branches
            .iter()
            .filter_map(|b| b.endpoint_kev.map(|u| u.value))
            .fold(0.0_f64, f64::max)
            .max(1.0);
        let grid = EnergyGrid::linear_kev(0.0, max_ep * 1.02, 400).expect("grid");
        let res = engine
            .compute_dataset(ds, &grid)
            .unwrap_or_else(|e| panic!("failed on {}: {e}", ds.dsid));

        assert!(res.mean_energy_kev.is_finite() && res.mean_energy_kev >= 0.0);
        assert!(res.neutrino_mean_energy_kev.is_finite() && res.neutrino_mean_energy_kev >= 0.0);
        assert!(
            res.total_beta_pdf
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0)
        );
        assert!(
            res.total_neutrino_pdf
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0)
        );

        if !res.branches.is_empty() {
            beta_count += 1;
            let area = integrate_trapezoid(&res.energy_kev, &res.total_beta_pdf).expect("trap");
            assert!(
                (area - 1.0).abs() < 0.03,
                "{}: total_beta_pdf area = {area:.4}",
                ds.dsid
            );
        }
        for ec in &res.ec_branches {
            ec_count += 1;
            let p_sum = ec.capture.p_k + ec.capture.p_l + ec.capture.p_m + ec.capture.p_n_plus;
            assert!(
                (p_sum - 1.0).abs() < 1e-6,
                "{}: EC shell probabilities sum to {p_sum}",
                ds.dsid
            );
        }
    }
    assert!(
        beta_count >= 20,
        "expected >= 20 beta datasets, got {beta_count}"
    );
    assert!(ec_count >= 10, "expected >= 10 EC branches, got {ec_count}");
}
