//! Release-mode throughput benchmarks for `SpectrumEngine` across analytical,
//! numerical Dirac + atomic exchange, Electron Capture, and parallel `rayon` batches.

use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use bspc_engine::{PhysicsConfig, SpectrumEngine};
use bspc_ensdf::{ReferenceTable, parse_ensdf};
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

fn bench(name: &str, iters: usize, mut f: impl FnMut()) {
    // Warmup
    f();
    let t0 = Instant::now();
    for _ in 0..iters {
        f();
    }
    let elapsed = t0.elapsed();
    let per_iter_ms = elapsed.as_secs_f64() * 1.0e3 / iters as f64;
    println!("{name:<45} {per_iter_ms:>8.3} ms/iter ({iters} iters)");
}

fn main() {
    let dir = golden_dir();
    let ref_csv = fs::read_to_string(dir.join("ground_states_ame_am2013.csv")).expect("csv");
    let ref_table = Arc::new(ReferenceTable::from_livechart_csv(&ref_csv).expect("parse csv"));

    let load = |file: &str| {
        let text = fs::read_to_string(dir.join("ensdf").join(file)).expect("read");
        parse_ensdf(&text).expect("parse").remove(0)
    };

    let p32 = load("P-32.ens");
    let co60 = load("Co-60.ens");
    let ni63 = load("Ni-63.ens");
    let fe55 = load("Fe-55.ens");

    let an_engine = SpectrumEngine::new(PhysicsConfig::analytical())
        .with_reference_table(Arc::clone(&ref_table));
    let dirac_engine =
        SpectrumEngine::new(PhysicsConfig::standard_dirac()).with_reference_table(ref_table);

    let g_p32 = EnergyGrid::linear_kev(0.0, 1720.0, 500).expect("grid");
    let g_co60 = EnergyGrid::linear_kev(0.0, 1500.0, 500).expect("grid");
    let g_ni63 = EnergyGrid::linear_kev(0.0, 70.0, 500).expect("grid");
    let g_fe55 = EnergyGrid::linear_kev(0.0, 250.0, 100).expect("grid");

    println!("=== bspc SpectrumEngine Benchmarks (release) ===");
    bench("Analytical 32P (500 pts)", 200, || {
        black_box(an_engine.compute_dataset(&p32, &g_p32).expect("p32"));
    });
    bench("Analytical 60Co multi-branch (500 pts)", 100, || {
        black_box(an_engine.compute_dataset(&co60, &g_co60).expect("co60"));
    });
    bench("StandardDirac 63Ni + Mougeot exchange", 20, || {
        black_box(dirac_engine.compute_dataset(&ni63, &g_ni63).expect("ni63"));
    });
    bench("StandardDirac 55Fe Electron Capture", 20, || {
        black_box(dirac_engine.compute_dataset(&fe55, &g_fe55).expect("fe55"));
    });

    let batch = vec![p32, co60, ni63, fe55];
    bench("Rayon batch (4 nuclides, StandardDirac)", 10, || {
        black_box(dirac_engine.compute_batch(&batch, &g_co60));
    });
}
