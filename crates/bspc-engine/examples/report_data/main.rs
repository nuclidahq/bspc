//! Data for the figures of the scientific report (`report/scientific_report.tex`).
//!
//! Each module calculates one topic and returns it as JSON. `report/tools/scientific_figures.py`
//! draws the figures.
//!
//! ```bash
//! cargo run --release -p bspc-engine --example report_data -- report/build/report_data.json
//! ```

#[path = "../measured_spectra/atomic_models.rs"]
#[expect(
    dead_code,
    reason = "the measured_spectra example uses the other items"
)]
mod atomic_models;
mod atoms;
#[path = "../measured_spectra/betashape.rs"]
mod betashape;
mod capture;
mod corrections;
#[path = "../measured_spectra/detector.rs"]
mod detector;
mod electron_waves;
mod first_forbidden;
#[path = "../common/livechart.rs"]
mod livechart;
mod measurements;
mod reference_spectra;
#[path = "../measured_spectra/transition.rs"]
#[expect(
    dead_code,
    reason = "the measured_spectra example uses the other items"
)]
mod transition;
mod verification;

use std::fs;
use std::path::Path;
use std::sync::Arc;

use bspc_ensdf::ReferenceTable;
use serde_json::json;

fn main() {
    let output = std::env::args().nth(1).expect("path of the output file");
    let golden = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/golden");
    let csv = fs::read_to_string(golden.join("ground_states_ame_am2013.csv"))
        .expect("benchmark data is missing: run `python tools/harvest_benchmarks.py`");
    let radii = Arc::new(ReferenceTable::from_livechart_csv(&csv).expect("parse csv"));

    let data = json!({
        "verification": verification::calculate(),
        "electron_waves": electron_waves::calculate(),
        "atoms": atoms::calculate(),
        "corrections": corrections::calculate(),
        "capture": capture::calculate(),
        "first_forbidden": first_forbidden::calculate(),
        "reference_spectra": reference_spectra::calculate(&golden, &radii),
        "measurements": measurements::calculate(&golden, &radii),
    });
    fs::write(output, data.to_string()).expect("write the output file");
}

/// `count` energies with equal ratios between `low` and `high`.
fn logarithmic(low: f64, high: f64, count: usize) -> Vec<f64> {
    let step = (high / low).ln() / (count - 1) as f64;
    (0..count).map(|i| low * (step * i as f64).exp()).collect()
}
