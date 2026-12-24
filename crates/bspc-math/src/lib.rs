//! Mathematical primitives: complex Gamma, Dirac-Coulomb wavefunctions, Wigner 3j/6j/9j,
//! Gauss-Legendre/adaptive quadrature, natural cubic splines, and Brent root finding.

pub mod coulomb;
pub mod error;
pub mod gamma;
pub mod legendre;
pub mod matrix;
pub mod quadrature;
pub mod root;
pub mod spin_angular;
pub mod spline;
pub mod wigner;

pub use coulomb::{DiracCoulombPair, dirac_coulomb_asymptotic, dirac_coulomb_phase};
pub use error::MathError;
pub use gamma::{gamma_mod_sq, ln_factorial, ln_gamma_complex, ln_gamma_mod_sq, ln_gamma_real};
pub use legendre::legendre_with_derivatives;
pub use matrix::invert_diagonally_dominant;
pub use quadrature::{
    gauss_legendre_16, integrate_adaptive, integrate_gl, integrate_simpson, integrate_trapezoid,
};
pub use root::brent_root;
pub use spin_angular::SpinAngularOperator;
pub use spline::CubicSpline;
pub use wigner::{wigner_3j, wigner_6j, wigner_9j};

/// Package version string for `bspc-math`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::VERSION;

    #[test]
    fn version_is_non_empty() {
        assert_ne!(VERSION, "");
    }
}
