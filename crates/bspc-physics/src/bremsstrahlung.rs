//! Internal Bremsstrahlung (IB) photon spectrum accompanying nuclear beta decay.
//!
//! Implements the Knipp--Uhlenbeck--Bloch (KUB, 1936) radiative beta-decay kernel with
//! the Lewis--Ford (1957) Coulomb correction factor $F_{\text{LF}}(Z, W, k)$.

use std::f64::consts::PI;

use bspc_math::gauss_legendre_16;
use bspc_types::constants::{ELECTRON_MASS_KEV, FINE_STRUCTURE_ALPHA, kev_to_total_w};
use bspc_types::{DecayMode, EnergyGrid};

use crate::error::PhysicsError;

/// Computed internal bremsstrahlung photon spectrum for a beta-decay branch.
#[derive(Debug, Clone, PartialEq)]
pub struct InternalBremsstrahlungResult {
    /// Photon energy grid $k$ in keV.
    pub photon_energy_kev: Vec<f64>,
    /// Differential photon probability $dN_{\text{IB}}/dk$ in $\text{keV}^{-1}$ per beta decay.
    pub dn_dk_per_kev: Vec<f64>,
    /// Total radiated IB photon energy $\int_{k_{\min}}^{E_0} k\,(dN_{\text{IB}}/dk)\,dk$ in keV per decay.
    pub total_energy_kev: f64,
    /// Total IB photon yield $\int_{k_{\min}}^{E_0} (dN_{\text{IB}}/dk)\,dk$ above the lowest grid point.
    pub total_photons: f64,
}

/// Evaluate the dimensionless Knipp--Uhlenbeck--Bloch (1936) + Lewis--Ford (1957) kernel
/// $\Phi_{\text{KUB}}(W_i, k) \cdot F_{\text{LF}}(Z, W_i, k)$ for $W_f = W_i - k > 1$.
#[must_use]
pub fn kub_lewis_ford_kernel(z_signed: f64, w_i: f64, k_nat: f64) -> f64 {
    let w_f = w_i - k_nat;
    if k_nat <= 0.0 || w_f <= 1.0 + 1.0e-12 || w_i <= 1.0 + 1.0e-12 {
        return 0.0;
    }
    let p_i = (w_i * w_i - 1.0).sqrt();
    let p_f = (w_f * w_f - 1.0).sqrt();
    let log_term = (w_f + p_f).ln();
    let phi_kub =
        ((p_f / p_i) * (((w_i.powi(2) + w_f.powi(2)) / (w_i * p_f)) * log_term - 2.0)).max(0.0);
    // Lewis-Ford (1957) Coulomb correction (clamped to prevent unphysical negative values at ultra-low p_f)
    let lewis_ford = (1.0 + PI * FINE_STRUCTURE_ALPHA * z_signed * (w_f / p_f) * (1.0 - p_f / p_i))
        .clamp(0.2, 5.0);
    phi_kub * lewis_ford
}

/// Linearly interpolate a normalized beta PDF $P_\beta(E)$ (in $\text{keV}^{-1}$) at kinetic energy `e_kev`.
fn interp_pdf(energies_kev: &[f64], pdf_per_kev: &[f64], e_kev: f64) -> f64 {
    let n = energies_kev.len();
    if n < 2 || e_kev <= energies_kev[0] || e_kev >= energies_kev[n - 1] {
        return 0.0;
    }
    let idx = energies_kev.partition_point(|&x| x < e_kev);
    let i0 = idx.saturating_sub(1);
    let i1 = (i0 + 1).min(n - 1);
    let dx = energies_kev[i1] - energies_kev[i0];
    let t = (e_kev - energies_kev[i0]) / dx;
    pdf_per_kev[i0]
        .mul_add(1.0 - t, pdf_per_kev[i1] * t)
        .max(0.0)
}

/// Compute the internal bremsstrahlung photon spectrum $dN_{\text{IB}}/dk$ accompanying a beta spectrum.
///
/// `beta_energies_kev` and `beta_pdf_per_kev` define the normalized beta-particle PDF ($\int P_\beta\,dE = 1$)
/// up to `endpoint_kev`, and `photon_grid` specifies the output photon energy grid $k$ in keV.
pub fn compute_internal_bremsstrahlung(
    z_daughter: u8,
    mode: DecayMode,
    endpoint_kev: f64,
    beta_energies_kev: &[f64],
    beta_pdf_per_kev: &[f64],
    photon_grid: &EnergyGrid,
) -> Result<InternalBremsstrahlungResult, PhysicsError> {
    if !endpoint_kev.is_finite() || endpoint_kev <= 0.0 {
        return Err(PhysicsError::InvalidEndpoint(format!("{endpoint_kev}")));
    }
    if beta_energies_kev.len() != beta_pdf_per_kev.len() || beta_energies_kev.len() < 2 {
        return Err(PhysicsError::InvalidEndpoint(
            "beta PDF grid must have matching length >= 2".to_string(),
        ));
    }

    let z_signed = match mode {
        DecayMode::BetaMinus => f64::from(z_daughter),
        DecayMode::BetaPlus | DecayMode::ElectronCapture => -f64::from(z_daughter),
    };

    let ks = photon_grid.as_kev();
    let mut dn_dk = Vec::with_capacity(ks.len());
    for &k_kev in ks {
        if k_kev <= 0.0 || k_kev >= endpoint_kev {
            dn_dk.push(0.0);
            continue;
        }
        let k_nat = k_kev / ELECTRON_MASS_KEV;
        let mid = f64::midpoint(k_kev, endpoint_kev);
        let integrand = |e_kev: f64| {
            let p_e = interp_pdf(beta_energies_kev, beta_pdf_per_kev, e_kev);
            if p_e <= 0.0 {
                return 0.0;
            }
            let w_i = kev_to_total_w(e_kev);
            p_e * kub_lewis_ford_kernel(z_signed, w_i, k_nat)
        };
        let integral = gauss_legendre_16(&integrand, k_kev, mid)
            + gauss_legendre_16(&integrand, mid, endpoint_kev);
        dn_dk.push((FINE_STRUCTURE_ALPHA / (PI * k_kev)) * integral);
    }

    let mut total_energy_kev = 0.0;
    let mut total_photons = 0.0;
    for i in 1..ks.len() {
        let dk = ks[i] - ks[i - 1];
        total_photons += 0.5 * dk * (dn_dk[i - 1] + dn_dk[i]);
        total_energy_kev += 0.5 * dk * (ks[i - 1] * dn_dk[i - 1] + ks[i] * dn_dk[i]);
    }

    Ok(InternalBremsstrahlungResult {
        photon_energy_kev: ks.to_vec(),
        dn_dk_per_kev: dn_dk,
        total_energy_kev,
        total_photons,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kub_kernel_handles_thresholds_and_positive_regime() {
        assert_eq!(kub_lewis_ford_kernel(16.0, 1.0, 0.1), 0.0);
        assert_eq!(kub_lewis_ford_kernel(16.0, 2.0, 1.0), 0.0);
        assert_eq!(kub_lewis_ford_kernel(16.0, 2.0, 0.0), 0.0);

        let val_bm = kub_lewis_ford_kernel(16.0, 3.0, 0.5);
        let val_bp = kub_lewis_ford_kernel(-16.0, 3.0, 0.5);
        assert!(val_bm > 0.0);
        assert!(val_bp > 0.0);
        // Attractive Z>0 enhances IB via Lewis-Ford relative to repulsive Z<0
        assert!(val_bm > val_bp);
    }

    #[test]
    fn p32_internal_bremsstrahlung_yield_matches_kub_order_of_magnitude() {
        // Synthetic allowed beta spectrum for 32P (E0 = 1710 keV, Z_d = 16)
        let e0 = 1710.0;
        let n = 200;
        let mut es = Vec::with_capacity(n);
        let mut raw = Vec::with_capacity(n);
        for i in 0..n {
            let e = e0 * (i as f64) / ((n - 1) as f64);
            let w = kev_to_total_w(e);
            let p = (w * w - 1.0).max(0.0).sqrt();
            es.push(e);
            raw.push(p * w * (e0 - e).powi(2));
        }
        let area: f64 = es
            .windows(2)
            .zip(raw.windows(2))
            .map(|(x, y)| 0.5 * (x[1] - x[0]) * (y[0] + y[1]))
            .sum();
        let pdf: Vec<f64> = raw.into_iter().map(|v| v / area).collect();

        let k_grid = EnergyGrid::linear_kev(0.0, 1750.0, 176).expect("grid");
        let ib = compute_internal_bremsstrahlung(16, DecayMode::BetaMinus, e0, &es, &pdf, &k_grid)
            .expect("ib");

        assert_eq!(ib.dn_dk_per_kev[0], 0.0);
        assert_eq!(*ib.dn_dk_per_kev.last().expect("last"), 0.0);
        // Classic 32P IB radiated energy is ~1.5-2.5 keV/decay (~0.2-0.35% of <E_beta>)
        assert!(
            ib.total_energy_kev > 1.0 && ib.total_energy_kev < 3.5,
            "32P IB total_energy_kev = {:.4}",
            ib.total_energy_kev
        );
        assert!(ib.total_photons > 0.005);

        // Positron mode and zero-PDF branch
        let zero_pdf = vec![0.0; n];
        let ib_zero =
            compute_internal_bremsstrahlung(10, DecayMode::BetaPlus, e0, &es, &zero_pdf, &k_grid)
                .expect("zero ib");
        assert_eq!(ib_zero.total_energy_kev, 0.0);

        // Validation errors + interp out-of-range
        assert_eq!(interp_pdf(&es, &pdf, -1.0), 0.0);
        assert!(
            compute_internal_bremsstrahlung(16, DecayMode::BetaMinus, 0.0, &es, &pdf, &k_grid)
                .is_err()
        );
        assert!(
            compute_internal_bremsstrahlung(16, DecayMode::BetaMinus, e0, &[0.0], &[0.0], &k_grid)
                .is_err()
        );
    }
}
