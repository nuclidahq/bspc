//! Axial charge from the exchange of a pion between two nucleons.
//!
//! The weak axial charge can create a pion at one nucleon, which a second nucleon absorbs. Chiral
//! symmetry fixes the strength of this process (Kubodera, Delorme & Rho, Phys. Rev. Lett. 40, 755
//! (1978)):
//!
//! $$A_0 = \frac{g_A m_\pi^2}{16 \pi f_\pi^2} (\tau_1 \times \tau_2)\,
//!   (\sigma_1 + \sigma_2) \cdot \hat r\,Y(m_\pi r), \qquad
//!   Y(x) = \left(1 + \frac{1}{x}\right) \frac{e^{-x}}{x}$$
//!
//! The second nucleon is in the core of the nucleus. The sum over the core gives two terms:
//!
//! - exchange: the two nucleons change places. This adds to the small component
//!   $\sigma \cdot p / 2M$ of the wave of the decaying nucleon.
//! - direct: they stay in their places. This needs a different number of neutrons and protons.

use std::f64::consts::PI;

use bspc_math::{CubicSpline, integrate_gl, legendre_with_derivatives};
use bspc_nuclear::{NuclearCore, OccupiedOrbital};
use bspc_types::DecayMode;
use bspc_types::constants::HBAR_C_MEV_FM;

/// Mean mass of the charged and neutral pions in MeV (PDG).
const PION_MASS_MEV: f64 = 138.04;

/// Pion decay constant in MeV (PDG, $130.2 / \sqrt 2$).
const PION_DECAY_CONSTANT_MEV: f64 = 92.1;

/// $m_\pi^2 / 8 \pi f_\pi^2$: strength relative to the axial charge of one nucleon.
pub(super) const STRENGTH: f64 =
    PION_MASS_MEV * PION_MASS_MEV / (8.0 * PI * PION_DECAY_CONSTANT_MEV * PION_DECAY_CONSTANT_MEV);

/// Momentum in 1/fm of the correlation $1 - j_0(q r)$, which keeps two nucleons apart (Towner,
/// Nucl. Phys. A 542, 631 (1992)).
const CORRELATION_MOMENTUM: f64 = 3.93;

/// Distance in fm beyond which the pion field is negligible.
const MAX_DISTANCE_FM: f64 = 12.0;

/// Gauss-Legendre panels for the distance between the two nucleons.
const DISTANCE_PANELS: usize = 3;

/// Radii of the coarse grid for the smooth integrals over the core.
const COARSE_POINTS: usize = 100;

/// One more than the highest orbital angular momentum in the shell model, $j_{15/2}$.
const ORBITAL_MOMENTA: usize = 8;

/// The pion field of the core nucleons on a coarse radial grid.
pub(super) struct PionExchange<'a> {
    core: &'a NuclearCore,
    mode: DecayMode,
    /// Radii of the nuclear grid in fm.
    fine_radii: &'a [f64],
    radii: Vec<f64>,
}

impl<'a> PionExchange<'a> {
    /// `radii_fm` has equal steps and starts one step from the center.
    pub fn new(core: &'a NuclearCore, mode: DecayMode, radii_fm: &'a [f64]) -> Self {
        Self {
            core,
            mode,
            fine_radii: radii_fm,
            radii: coarse(radii_fm),
        }
    }

    /// Exchange term: addition to the small component of the nucleon wave with the large component
    /// `large` and the quantum number `kappa`.
    pub fn small_component(&self, kappa: i32, large: &[f64]) -> Vec<f64> {
        let wave = coarse(large);
        let core: Vec<CoreOrbital> = self
            .core
            .neutrons
            .iter()
            .chain(&self.core.protons)
            .map(CoreOrbital::new)
            .collect();
        let multiplicity = f64::from(2 * kappa.abs());
        let values = self.radii.iter().enumerate().map(|(i, &x)| {
            let integral = self.integrate(|j, y| {
                let densities: Vec<(i32, f64)> = core
                    .iter()
                    .map(|orbital| (orbital.kappa, orbital.density_between(i, j)))
                    .collect();
                wave[j] * mean_over_angles(x, y, |angle| angle.exchange(kappa, &densities))
            });
            -STRENGTH * integral / multiplicity
        });
        self.interpolate(values.collect())
    }

    /// Direct term: density of the axial charge of rank 0 for the product `overlap` of the large
    /// components of the decaying and the created nucleon.
    pub fn neutron_excess_charge(&self, overlap: &[f64]) -> Vec<f64> {
        let overlap = coarse(overlap);
        let excess = self.excess_density();
        let values = self.radii.iter().zip(excess).map(|(&x, excess)| {
            let integral = self.integrate(|j, y| {
                overlap[j] * mean_over_angles(x, y, |angle| x * angle.cosine - y)
            });
            -STRENGTH * 2.0 * PI * excess * integral
        });
        self.interpolate(values.collect())
    }

    /// Density per fm³ of the core nucleons of the decaying kind less that of the other kind.
    fn excess_density(&self) -> Vec<f64> {
        let density = |orbitals: &[OccupiedOrbital], i: usize| -> f64 {
            let nucleons = |orbital: &OccupiedOrbital| {
                let kappa = orbital.state.orbital().kappa();
                let wave = CoreOrbital::new(orbital);
                f64::from(2 * kappa.abs()) * wave.density_between(i, i) / (4.0 * PI)
            };
            orbitals.iter().map(nucleons).sum()
        };
        let sign = if self.mode == DecayMode::BetaMinus {
            1.0
        } else {
            -1.0
        };
        (0..self.radii.len())
            .map(|i| sign * (density(&self.core.neutrons, i) - density(&self.core.protons, i)))
            .collect()
    }

    /// $\int f\,y^2\,dy$ of `function(j, y)`. The integrand is zero at both ends of the grid.
    fn integrate(&self, function: impl Fn(usize, f64) -> f64) -> f64 {
        let step = self.radii[0];
        let terms = self.radii.iter().enumerate();
        step * terms.map(|(j, &y)| y * y * function(j, y)).sum::<f64>()
    }

    fn interpolate(&self, values: Vec<f64>) -> Vec<f64> {
        let spline = CubicSpline::new(self.radii.clone(), values).expect("increasing radii");
        self.fine_radii.iter().map(|&r| spline.eval(r)).collect()
    }
}

/// Radial wave $R(r)$ of a core orbital on the coarse grid.
struct CoreOrbital {
    kappa: i32,
    occupation: f64,
    wave: Vec<f64>,
}

impl CoreOrbital {
    fn new(orbital: &OccupiedOrbital) -> Self {
        let state = &orbital.state;
        let wave: Vec<f64> = state
            .u_grid
            .iter()
            .zip(&state.r_fm)
            .map(|(u, r)| u / r)
            .collect();
        Self {
            kappa: state.orbital().kappa(),
            occupation: orbital.occupation,
            wave: coarse(&wave),
        }
    }

    fn density_between(&self, i: usize, j: usize) -> f64 {
        self.occupation * self.wave[i] * self.wave[j]
    }
}

/// Positions of the two nucleons at the radii `x` and `y`, with an angle between them.
struct Positions {
    x: f64,
    y: f64,
    cosine: f64,
    /// $P_\ell$ and $P_\ell'$ of the cosine.
    legendre: [(f64, f64); ORBITAL_MOMENTA],
}

impl Positions {
    /// Trace over the spins of the exchange term for the core densities `(kappa, density)`.
    fn exchange(&self, kappa: i32, densities: &[(i32, f64)]) -> f64 {
        let sine_squared = 1.0 - self.cosine * self.cosine;
        let (valence_even, valence_odd) = self.spin_density(kappa);
        let mut even = 0.0;
        let mut odd = 0.0;
        for &(core_kappa, density) in densities {
            let (core_even, core_odd) = self.spin_density(core_kappa);
            even += density * (core_even * valence_even - sine_squared * core_odd * valence_odd);
            odd += density * (core_even * valence_odd + core_odd * valence_even);
        }
        (self.x - self.y * self.cosine) * even - self.y * sine_squared * odd
    }

    /// The parts $a$ and $b$ of the sum over all magnetic substates of an orbital,
    /// $4 \pi \sum_m \Omega(\hat x) \Omega^\dagger(\hat y) = a + i b\,\sigma \cdot
    /// (\hat x \times \hat y)$.
    fn spin_density(&self, kappa: i32) -> (f64, f64) {
        let l = if kappa > 0 { kappa } else { -kappa - 1 };
        let (polynomial, derivative) = self.legendre[l as usize];
        (
            f64::from(kappa.abs()) * polynomial,
            f64::from(kappa.signum()) * derivative,
        )
    }
}

/// $\int_{-1}^{1} f\,Y(m_\pi r)\,g(r) / r\;d\cos\theta$ for two nucleons at the radii `x` and `y`,
/// with the distance $r$ and the correlation $g$.
///
/// The integral is over the distance, because the pion field changes fast at small distances.
fn mean_over_angles(x: f64, y: f64, function: impl Fn(&Positions) -> f64) -> f64 {
    let integrand = |distance: f64| {
        let cosine = (x * x + y * y - distance * distance) / (2.0 * x * y);
        let positions = Positions {
            x,
            y,
            cosine,
            legendre: legendre_with_derivatives(cosine),
        };
        pion_field(distance) * function(&positions)
    };
    let (nearest, farthest) = ((x - y).abs(), (x + y).min(MAX_DISTANCE_FM));
    if nearest >= farthest {
        return 0.0;
    }
    integrate_gl(&integrand, nearest, farthest, DISTANCE_PANELS).expect("finite limits") / (x * y)
}

/// $Y(m_\pi r)$ with the correlation between the two nucleons.
fn pion_field(distance_fm: f64) -> f64 {
    let x = PION_MASS_MEV / HBAR_C_MEV_FM * distance_fm;
    let phase = CORRELATION_MOMENTUM * distance_fm;
    (1.0 + 1.0 / x) * (-x).exp() / x * (1.0 - phase.sin() / phase)
}

/// Values on the coarse grid. The first radius of the coarse grid is also equal to its step.
fn coarse(values: &[f64]) -> Vec<f64> {
    let stride = values.len() / COARSE_POINTS;
    let kept = values.iter().skip(stride - 1).step_by(stride);
    kept.copied().collect()
}
