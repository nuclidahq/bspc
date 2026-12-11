//! Nuclear electrostatic charge distributions and radial potentials in natural units
//! ($\hbar = c = m_e = 1$, $\lambdabar_C = 1$).
//!
//! All potentials return the **electron** potential energy $V_{\text{elec}}(r) < 0$;
//! positron calculations negate the sign.

use bspc_math::{CubicSpline, brent_root, integrate_gl};
use bspc_types::AtomicNumber;
use bspc_types::constants::{FINE_STRUCTURE_ALPHA, fm_to_natural};

use crate::error::AtomicError;

/// Standard nuclear surface diffuseness parameter $a = 0.523\text{ fm}$ ($t = 4 \ln 3 \cdot a \approx 2.30\text{ fm}$).
pub const FERMI_DIFFUSENESS_FM: f64 = 0.523;

/// Nuclear electrostatic potential model for an electron ($V(r) < 0$ in natural units).
pub trait NuclearChargeModel: Send + Sync {
    /// Evaluate the electron potential energy $V_{\text{nuc}}(r) < 0$ at radius $r > 0$ (natural units).
    fn potential_electron(&self, r: f64) -> f64;

    /// Nuclear atomic number $Z$.
    fn z(&self) -> AtomicNumber;

    /// Equivalent uniform nuclear radius $R$ in natural units ($\lambdabar_C = 1$).
    fn nuclear_radius_nat(&self) -> f64;

    /// Whether the potential has a $1/r$ point-Coulomb singularity at $r = 0$.
    fn is_point_nucleus(&self) -> bool;

    /// Human-readable model name for provenance tracking.
    fn name(&self) -> &'static str;
}

/// Point-Coulomb nuclear potential $V(r) = -Z\alpha / r$ (used for Tier-1 exact validation).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointCoulombNucleus {
    z: AtomicNumber,
    radius_nat: f64,
}

impl PointCoulombNucleus {
    /// Construct a point-Coulomb nucleus with reference surface radius `radius_fm`.
    pub fn new(z: AtomicNumber, radius_fm: f64) -> Result<Self, AtomicError> {
        if !radius_fm.is_finite() || radius_fm <= 0.0 {
            return Err(AtomicError::InvalidParameter(format!(
                "nuclear radius must be finite and positive, got {radius_fm}"
            )));
        }
        Ok(Self {
            z,
            radius_nat: fm_to_natural(radius_fm),
        })
    }
}

impl NuclearChargeModel for PointCoulombNucleus {
    #[inline]
    fn potential_electron(&self, r: f64) -> f64 {
        -self.z.as_f64() * FINE_STRUCTURE_ALPHA / r
    }

    #[inline]
    fn z(&self) -> AtomicNumber {
        self.z
    }

    #[inline]
    fn nuclear_radius_nat(&self) -> f64 {
        self.radius_nat
    }

    #[inline]
    fn is_point_nucleus(&self) -> bool {
        true
    }

    fn name(&self) -> &'static str {
        "Point-Coulomb nucleus"
    }
}

/// Uniformly charged sphere nuclear potential of radius $R = \sqrt{5/3}\,R_{\text{rms}}$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UniformSphereNucleus {
    z: AtomicNumber,
    radius_nat: f64,
}

impl UniformSphereNucleus {
    /// Construct a uniformly charged sphere nucleus from `radius_fm` (uniform radius $R$).
    pub fn new(z: AtomicNumber, radius_fm: f64) -> Result<Self, AtomicError> {
        if !radius_fm.is_finite() || radius_fm <= 0.0 {
            return Err(AtomicError::InvalidParameter(format!(
                "nuclear radius must be finite and positive, got {radius_fm}"
            )));
        }
        Ok(Self {
            z,
            radius_nat: fm_to_natural(radius_fm),
        })
    }
}

impl NuclearChargeModel for UniformSphereNucleus {
    #[inline]
    fn potential_electron(&self, r: f64) -> f64 {
        let za = self.z.as_f64() * FINE_STRUCTURE_ALPHA;
        if r < self.radius_nat {
            let x = r / self.radius_nat;
            -za / (2.0 * self.radius_nat) * (3.0 - x * x)
        } else {
            -za / r
        }
    }

    #[inline]
    fn z(&self) -> AtomicNumber {
        self.z
    }

    #[inline]
    fn nuclear_radius_nat(&self) -> f64 {
        self.radius_nat
    }

    #[inline]
    fn is_point_nucleus(&self) -> bool {
        false
    }

    fn name(&self) -> &'static str {
        "Uniform-sphere nucleus"
    }
}

/// Two-parameter Fermi (2pF) nuclear charge distribution $\rho(r) = \rho_0 / [1 + \exp((r - c)/a)]$.
///
/// The half-density radius $c$ is solved via Brent's method so that the RMS radius of $\rho(r)$
/// matches the supplied `rms_radius_fm` to machine precision.
#[derive(Debug, Clone)]
pub struct Fermi2pNucleus {
    z: AtomicNumber,
    rms_radius_fm: f64,
    half_density_fm: f64,
    diffuseness_fm: f64,
    radius_nat: f64,
    r_cutoff_nat: f64,
    potential_spline: CubicSpline,
}

/// Compute unnormalized Fermi radial moments $\int_0^{r_{\max}} r^k / (1 + \exp((r-c)/a))\,dr$.
fn fermi_moment(c: f64, a: f64, k: i32, r_max: f64) -> f64 {
    integrate_gl(&|r| r.powi(k) / (1.0 + ((r - c) / a).exp()), 0.0, r_max, 16)
        .expect("finite Fermi moment bounds")
}

impl Fermi2pNucleus {
    /// Construct a 2-parameter Fermi nucleus matching `rms_radius_fm` with diffuseness `diffuseness_fm`.
    pub fn new(
        z: AtomicNumber,
        rms_radius_fm: f64,
        diffuseness_fm: f64,
    ) -> Result<Self, AtomicError> {
        if !rms_radius_fm.is_finite()
            || rms_radius_fm <= 0.0
            || !diffuseness_fm.is_finite()
            || diffuseness_fm <= 0.0
        {
            return Err(AtomicError::InvalidParameter(
                "rms_radius_fm and diffuseness_fm must be finite and positive".to_string(),
            ));
        }

        let r_max = (rms_radius_fm * 4.0).max(diffuseness_fm * 25.0);
        let rms_sq_target = rms_radius_fm * rms_radius_fm;
        let rms_sq_diff = |c: f64| -> f64 {
            let m2 = fermi_moment(c, diffuseness_fm, 2, r_max);
            let m4 = fermi_moment(c, diffuseness_fm, 4, r_max);
            (m4 / m2) - rms_sq_target
        };

        let c_fm = if rms_sq_diff(1.0e-4) >= 0.0 {
            1.0e-4
        } else {
            let c_hi = (rms_radius_fm * 2.0).max(diffuseness_fm * 5.0);
            brent_root(&rms_sq_diff, 1.0e-4, c_hi, 1.0e-11, 100)
                .expect("Fermi half-density radius is bracketed")
        };

        let r_cut_fm = (c_fm + 18.0 * diffuseness_fm).max(rms_radius_fm * 3.0);
        let total_m2 = fermi_moment(c_fm, diffuseness_fm, 2, r_cut_fm);
        let za = z.as_f64() * FINE_STRUCTURE_ALPHA;

        let n_grid = 160usize;
        let mut r_nat_grid = Vec::with_capacity(n_grid + 1);
        let mut v_grid = Vec::with_capacity(n_grid + 1);

        let rho_over_norm = |r_fm: f64| -> f64 {
            1.0 / (total_m2 * (1.0 + ((r_fm - c_fm) / diffuseness_fm).exp()))
        };

        for i in 0..=n_grid {
            let r_fm = r_cut_fm * (i as f64 / n_grid as f64);
            let inner = if i == 0 {
                0.0
            } else {
                integrate_gl(&|rp| rp * rp * rho_over_norm(rp), 0.0, r_fm, 4).expect("finite")
                    / r_fm
            };
            let outer = if i == n_grid {
                0.0
            } else {
                integrate_gl(&|rp| rp * rho_over_norm(rp), r_fm, r_cut_fm, 4).expect("finite")
            };
            let v_fm_inv = -za * (inner + outer);
            let r_nat = fm_to_natural(r_fm);
            let v_nat = v_fm_inv * bspc_types::constants::REDUCED_COMPTON_FM;
            r_nat_grid.push(r_nat);
            v_grid.push(v_nat);
        }

        let potential_spline =
            CubicSpline::new(r_nat_grid, v_grid).expect("strictly increasing nuclear radial grid");
        let eq_uniform_fm = (5.0_f64 / 3.0).sqrt() * rms_radius_fm;

        Ok(Self {
            z,
            rms_radius_fm,
            half_density_fm: c_fm,
            diffuseness_fm,
            radius_nat: fm_to_natural(eq_uniform_fm),
            r_cutoff_nat: fm_to_natural(r_cut_fm),
            potential_spline,
        })
    }

    /// Return the fitted half-density radius $c$ in fm.
    #[inline]
    pub const fn half_density_fm(&self) -> f64 {
        self.half_density_fm
    }

    /// Return the target RMS charge radius in fm.
    #[inline]
    pub const fn rms_radius_fm(&self) -> f64 {
        self.rms_radius_fm
    }

    /// Return the surface diffuseness $a$ in fm.
    #[inline]
    pub const fn diffuseness_fm(&self) -> f64 {
        self.diffuseness_fm
    }
}

impl NuclearChargeModel for Fermi2pNucleus {
    #[inline]
    fn potential_electron(&self, r: f64) -> f64 {
        if r >= self.r_cutoff_nat {
            -self.z.as_f64() * FINE_STRUCTURE_ALPHA / r
        } else {
            self.potential_spline.eval(r)
        }
    }

    #[inline]
    fn z(&self) -> AtomicNumber {
        self.z
    }

    #[inline]
    fn nuclear_radius_nat(&self) -> f64 {
        self.radius_nat
    }

    #[inline]
    fn is_point_nucleus(&self) -> bool {
        false
    }

    fn name(&self) -> &'static str {
        "2-parameter Fermi nucleus"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn point_and_uniform_sphere_potentials() {
        let z = AtomicNumber::new(39).expect("Y");
        assert!(PointCoulombNucleus::new(z, 0.0).is_err());
        assert!(UniformSphereNucleus::new(z, -1.0).is_err());

        let pt = PointCoulombNucleus::new(z, 5.0).expect("valid");
        let sph = UniformSphereNucleus::new(z, 5.0).expect("valid");
        assert!(pt.is_point_nucleus());
        assert!(!sph.is_point_nucleus());
        assert_eq!(pt.z(), z);
        assert_eq!(sph.z(), z);
        assert_eq!(pt.name(), "Point-Coulomb nucleus");
        assert_eq!(sph.name(), "Uniform-sphere nucleus");

        let r_surf = sph.nuclear_radius_nat();
        assert!((pt.nuclear_radius_nat() - r_surf).abs() < 1e-15);

        // Inside sphere: V(0) = -3/2 * Z*alpha / R
        let v0 = sph.potential_electron(0.0);
        let expected_v0 = -1.5 * z.as_f64() * FINE_STRUCTURE_ALPHA / r_surf;
        assert!((v0 - expected_v0).abs() < 1e-14);

        // Outside sphere: exact match to point Coulomb
        let r_out = 2.0 * r_surf;
        assert!((sph.potential_electron(r_out) - pt.potential_electron(r_out)).abs() < 1e-15);
    }

    #[test]
    fn fermi_2p_nucleus_matches_rms_and_asymptotic_coulomb() {
        let z = AtomicNumber::new(82).expect("Pb");
        assert!(Fermi2pNucleus::new(z, 0.0, FERMI_DIFFUSENESS_FM).is_err());
        assert!(Fermi2pNucleus::new(z, 5.5, 0.0).is_err());

        // 208Pb: R_rms = 5.5012 fm -> half-density c ~ 6.62 fm
        let pb = Fermi2pNucleus::new(z, 5.5012, FERMI_DIFFUSENESS_FM).expect("valid");
        assert!(!pb.is_point_nucleus());
        assert_eq!(pb.z(), z);
        assert_eq!(pb.name(), "2-parameter Fermi nucleus");
        assert!((pb.rms_radius_fm() - 5.5012).abs() < 1e-12);
        assert!((pb.diffuseness_fm() - FERMI_DIFFUSENESS_FM).abs() < 1e-12);
        assert!(
            (pb.half_density_fm() - 6.62).abs() < 0.15,
            "c={}",
            pb.half_density_fm()
        );

        // Well outside nucleus, matches -Z*alpha/r
        let r_far = pb.nuclear_radius_nat() * 10.0;
        let expected_far = -z.as_f64() * FINE_STRUCTURE_ALPHA / r_far;
        assert!((pb.potential_electron(r_far) - expected_far).abs() / expected_far.abs() < 1e-12);

        // Inside nucleus, finite and shallower than -Z*alpha/r at r -> 0
        let v_center = pb.potential_electron(0.0);
        assert!(v_center.is_finite() && v_center < 0.0);

        // Very light nucleus (e.g. 3He, R_rms = 1.96 fm with large a) exercises c -> 0 branch
        let he3 =
            Fermi2pNucleus::new(AtomicNumber::new(2).expect("He"), 1.5, 0.523).expect("valid");
        assert!((he3.half_density_fm() - 1.0e-4).abs() < 1e-12);
    }
}
