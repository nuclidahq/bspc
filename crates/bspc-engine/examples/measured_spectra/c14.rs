//! `14C`: the slope of the shape factor, predicted without a beta spectrum.

use bspc_physics::{weak_magnetism_correction, weak_magnetism_ratio};
use bspc_types::constants::kev_to_total_w;
use bspc_types::{DecayMode, MassNumber};

use crate::transition::nuclide;

const ENDPOINT_KEV: f64 = 156.476;
/// Lowest and highest measured energy (keV).
const MEASURED_RANGE_KEV: (f64, f64) = (25.0, 145.0);

/// Slope $a$ (1/MeV) of the straight line $1 + a E$ that has the predicted values at both ends of the
/// measured range.
fn predicted_slope_per_mev() -> f64 {
    let daughter = nuclide(7, 14);
    let mass = MassNumber::new(14).expect("mass number");
    let ratio = weak_magnetism_ratio(daughter.z(), mass, DecayMode::BetaMinus);
    let shape_factor = |energy_kev| {
        let (w, w0) = (kev_to_total_w(energy_kev), kev_to_total_w(ENDPOINT_KEV));
        weak_magnetism_correction(w, w0, DecayMode::BetaMinus, ratio)
    };
    let (low_kev, high_kev) = MEASURED_RANGE_KEV;
    let (at_low, at_high) = (shape_factor(low_kev), shape_factor(high_kev));
    let gradient_per_kev = (at_high - at_low) / (high_kev - low_kev);
    let at_zero = at_low - gradient_per_kev * low_kev;
    1000.0 * gradient_per_kev / at_zero
}

/// Section of the report.
pub fn render() -> String {
    format!(
        "## ¹⁴C: a prediction without beta data\n\n\
         The shape factor of ¹⁴C is 1 + aE. The slope comes from weak magnetism, which is strong here \
         because the Gamow–Teller matrix element almost cancels. `bspc` calculates it from the \
         conserved vector current: the width of the 2313 keV gamma transition of ¹⁴N gives the \
         magnetic matrix element, and the half-life of ¹⁴C gives the Gamow–Teller matrix element. \
         The sign comes from published shell-model calculations. No measured beta spectrum is used.\n\n\
         | Source | Slope a (1/MeV) |\n\
         |---|---:|\n\
         | `bspc`, {} to {} keV | {:.2} |\n\
         | Measured, Singh et al. (2023), 25 to 145 keV | −0.430 ± 0.037 |\n\
         | The same data, analysed with atomic screening (arXiv:2612.10633) | −0.526 ± 0.030 |\n\
         | Measured with a germanium detector, 100 to 160 keV (cited in arXiv:2612.10633) | −0.45 ± 0.04 |\n\n\
         The measured value depends on the analysis by more than its error, so these data do not test \
         the prediction to better than about 20%. The prediction contains only the leading terms, \
         and the gamma width has an error of 4%.\n",
        MEASURED_RANGE_KEV.0,
        MEASURED_RANGE_KEV.1,
        predicted_slope_per_mev()
    )
    .replace("| -", "| −")
}
