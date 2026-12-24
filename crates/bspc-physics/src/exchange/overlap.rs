//! Overlap integrals $\int (P_a P_b + Q_a Q_b)\,dr$ with bound atomic orbitals.

use bspc_atomic::BoundWavefunction;
use bspc_math::{CubicSpline, integrate_simpson};

/// Relative amplitude below which the tail of a bound orbital is taken as zero.
const TAIL_AMPLITUDE_CUTOFF: f64 = 1.0e-8;

/// Upper and lower radial components $P$ and $Q$ on the grid `r`.
#[derive(Clone, Copy)]
pub(super) struct RadialComponents<'a> {
    pub r: &'a [f64],
    pub upper: &'a [f64],
    pub lower: &'a [f64],
}

impl<'a> From<&'a BoundWavefunction> for RadialComponents<'a> {
    fn from(orbital: &'a BoundWavefunction) -> Self {
        Self {
            r: &orbital.r_grid,
            upper: &orbital.p_grid,
            lower: &orbital.q_grid,
        }
    }
}

/// Smooth end of an integral: the weight is 1 up to `r_start` and falls as $\cos^2$ to 0 at `r_end`.
#[derive(Debug, Clone, Copy)]
pub(super) struct Taper {
    pub r_start: f64,
    pub r_end: f64,
}

impl Taper {
    fn weight(self, r: f64) -> f64 {
        if r <= self.r_start {
            1.0
        } else if r >= self.r_end {
            0.0
        } else {
            let fraction = (r - self.r_start) / (self.r_end - self.r_start);
            (0.5 * std::f64::consts::PI * fraction).cos().powi(2)
        }
    }
}

/// Bound orbital with natural cubic-spline interpolants of $P$ and $Q$ in $\ln r$.
///
/// Bound orbitals are smooth on their logarithmic grid, so a spline in $\ln r$ can be evaluated
/// on the much finer, oscillation-resolving continuum grid without aliasing.
pub(super) struct SplinedOrbital {
    pub wavefunction: BoundWavefunction,
    upper_spline: CubicSpline,
    lower_spline: CubicSpline,
    /// Radius beyond which $|P| + |Q|$ is below `TAIL_AMPLITUDE_CUTOFF` of its peak.
    pub r_extent: f64,
}

impl SplinedOrbital {
    pub fn new(wavefunction: BoundWavefunction) -> Self {
        let ln_r: Vec<f64> = wavefunction.r_grid.iter().map(|r| r.ln()).collect();
        let spline = |component: &[f64]| {
            CubicSpline::new(ln_r.clone(), component.to_vec()).expect("bound grid valid")
        };
        Self {
            upper_spline: spline(&wavefunction.p_grid),
            lower_spline: spline(&wavefunction.q_grid),
            r_extent: radial_extent(&wavefunction),
            wavefunction,
        }
    }

    /// Interpolated $(P(r), Q(r))$, taken as zero outside the solved grid.
    fn components_at(&self, r: f64) -> (f64, f64) {
        let grid = &self.wavefunction.r_grid;
        if r < grid[0] || r > grid[grid.len() - 1] {
            return (0.0, 0.0);
        }
        let ln_r = r.ln();
        (self.upper_spline.eval(ln_r), self.lower_spline.eval(ln_r))
    }

    /// Overlap of this orbital with `other`, integrated on the grid of `other`.
    pub fn overlap_with(&self, other: RadialComponents<'_>, taper: Option<Taper>) -> f64 {
        let integrand: Vec<f64> = other
            .r
            .iter()
            .zip(other.upper.iter().zip(other.lower))
            .map(|(&r, (&other_upper, &other_lower))| {
                let (upper, lower) = self.components_at(r);
                let weight = taper.map_or(1.0, |taper| taper.weight(r));
                (other_upper * upper + other_lower * lower) * weight
            })
            .collect();
        integrate_simpson(other.r, &integrand).expect("radial grid valid")
    }
}

/// First grid radius beyond which the amplitude of `orbital` is negligible.
fn radial_extent(orbital: &BoundWavefunction) -> f64 {
    let amplitudes: Vec<f64> = orbital
        .p_grid
        .iter()
        .zip(&orbital.q_grid)
        .map(|(p, q)| p.abs() + q.abs())
        .collect();
    let peak = amplitudes.iter().copied().fold(0.0, f64::max);
    let last_significant = amplitudes
        .iter()
        .rposition(|&amplitude| amplitude > TAIL_AMPLITUDE_CUTOFF * peak)
        .expect("normalized orbital has a peak");
    orbital.r_grid[(last_significant + 1).min(orbital.r_grid.len() - 1)]
}

/// Bound-bound radial Dirac overlap $\int (P_a P_b + Q_a Q_b)\,dr$, integrated on the grid of `a`.
pub fn bound_overlap(a: &BoundWavefunction, b: &BoundWavefunction) -> f64 {
    SplinedOrbital::new(b.clone()).overlap_with(a.into(), None)
}

#[cfg(test)]
mod tests {
    use bspc_atomic::{MoliereScreenedPotential, UniformSphereNucleus, solve_bound_dirac};
    use bspc_types::AtomicNumber;

    use super::*;

    #[test]
    fn taper_falls_smoothly_from_one_to_zero() {
        let taper = Taper {
            r_start: 2.0,
            r_end: 4.0,
        };
        assert!((taper.weight(1.0) - 1.0).abs() < 1e-15);
        assert!((taper.weight(3.0) - 0.5).abs() < 1e-12);
        assert!(taper.weight(4.0).abs() < 1e-15);
    }

    #[test]
    fn splined_orbital_reproduces_the_solved_orbital() {
        let carbon = AtomicNumber::new(6).expect("C");
        let nucleus = UniformSphereNucleus::new(carbon, 3.0).expect("nucleus");
        let solved = solve_bound_dirac(&MoliereScreenedPotential::new(nucleus), 1, -1);
        let orbital = SplinedOrbital::new(solved.expect("1s"));
        let solved = &orbital.wavefunction;
        let (r_min, r_max) = (solved.r_grid[0], solved.r_grid[solved.r_grid.len() - 1]);

        assert_eq!(orbital.components_at(r_min * 0.5), (0.0, 0.0));
        assert_eq!(orbital.components_at(r_max * 2.0), (0.0, 0.0));
        let middle = solved.r_grid.len() / 2;
        let (upper, lower) = orbital.components_at(solved.r_grid[middle]);
        assert!((upper - solved.p_grid[middle]).abs() < 1e-10);
        assert!((lower - solved.q_grid[middle]).abs() < 1e-10);
        assert!(orbital.r_extent > r_min && orbital.r_extent <= r_max);

        let norm = bound_overlap(solved, solved);
        assert!((norm - 1.0).abs() < 1e-4, "norm={norm}");
    }
}
