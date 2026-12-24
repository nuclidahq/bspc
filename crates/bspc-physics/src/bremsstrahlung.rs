//! Internal Bremsstrahlung (IB) photon spectrum accompanying nuclear beta decay.
//!
//! Implements the Knipp--Uhlenbeck--Bloch (KUB, 1936) radiative beta-decay kernel with
//! the Lewis--Ford (1957) Coulomb correction factor $F_{\text{LF}}(Z, W, k)$.

use std::f64::consts::PI;

use bspc_math::gauss_legendre_16;
use bspc_types::constants::{ELECTRON_MASS_KEV, FINE_STRUCTURE_ALPHA, kev_to_total_w};
use bspc_types::{DecayMode, EnergyGrid};

use crate::error::{PhysicsError, require_positive_energy};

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
    let rapidity_f = (w_f + p_f).ln();
    let kub =
        ((p_f / p_i) * (((w_i.powi(2) + w_f.powi(2)) / (w_i * p_f)) * rapidity_f - 2.0)).max(0.0);
    // Limited, because the correction has unphysical negative values at very low p_f.
    let lewis_ford = (1.0 + PI * FINE_STRUCTURE_ALPHA * z_signed * (w_f / p_f) * (1.0 - p_f / p_i))
        .clamp(0.2, 5.0);
    kub * lewis_ford
}

/// A tabulated, normalized beta spectrum of one branch.
#[derive(Clone, Copy)]
struct BetaSpectrum<'a> {
    endpoint_kev: f64,
    energies_kev: &'a [f64],
    /// Density in $\text{keV}^{-1}$ at `energies_kev`.
    density: &'a [f64],
}

impl BetaSpectrum<'_> {
    fn validate(&self) -> Result<(), PhysicsError> {
        require_positive_energy(self.endpoint_kev)?;
        if self.energies_kev.len() != self.density.len() || self.energies_kev.len() < 2 {
            return Err(PhysicsError::InvalidEndpoint(
                "beta PDF grid must have matching length >= 2".to_string(),
            ));
        }
        Ok(())
    }

    /// Linear interpolation of the density, or 0 outside the table.
    fn density_at(&self, kinetic_kev: f64) -> f64 {
        let last = self.energies_kev.len() - 1;
        if kinetic_kev <= self.energies_kev[0] || kinetic_kev >= self.energies_kev[last] {
            return 0.0;
        }
        let right = self.energies_kev.partition_point(|&e| e < kinetic_kev);
        let left = right - 1;
        let step = self.energies_kev[right] - self.energies_kev[left];
        let fraction = (kinetic_kev - self.energies_kev[left]) / step;
        self.density[left]
            .mul_add(1.0 - fraction, self.density[right] * fraction)
            .max(0.0)
    }

    /// Photon density $dN_{\text{IB}}/dk$ at the energy `photon_kev`: every beta particle with a
    /// kinetic energy above it can radiate the photon.
    fn photon_density(&self, z_signed: f64, photon_kev: f64) -> f64 {
        if photon_kev <= 0.0 || photon_kev >= self.endpoint_kev {
            return 0.0;
        }
        let photon_energy = photon_kev / ELECTRON_MASS_KEV;
        let emission = |kinetic_kev: f64| {
            let kernel =
                kub_lewis_ford_kernel(z_signed, kev_to_total_w(kinetic_kev), photon_energy);
            self.density_at(kinetic_kev) * kernel
        };
        let middle_kev = f64::midpoint(photon_kev, self.endpoint_kev);
        let integral = gauss_legendre_16(&emission, photon_kev, middle_kev)
            + gauss_legendre_16(&emission, middle_kev, self.endpoint_kev);
        (FINE_STRUCTURE_ALPHA / (PI * photon_kev)) * integral
    }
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
    let beta_spectrum = BetaSpectrum {
        endpoint_kev,
        energies_kev: beta_energies_kev,
        density: beta_pdf_per_kev,
    };
    beta_spectrum.validate()?;
    let z_signed = match mode {
        DecayMode::BetaMinus => f64::from(z_daughter),
        DecayMode::BetaPlus | DecayMode::ElectronCapture => -f64::from(z_daughter),
    };

    let photon_energy_kev = photon_grid.as_kev().to_vec();
    let photons_per_kev: Vec<f64> = photon_energy_kev
        .iter()
        .map(|&photon_kev| beta_spectrum.photon_density(z_signed, photon_kev))
        .collect();

    let mut total_energy_kev = 0.0;
    let mut total_photons = 0.0;
    for (energy, photons) in photon_energy_kev.windows(2).zip(photons_per_kev.windows(2)) {
        let half_step = 0.5 * (energy[1] - energy[0]);
        total_photons += half_step * (photons[0] + photons[1]);
        total_energy_kev += half_step * (energy[0] * photons[0] + energy[1] * photons[1]);
    }

    Ok(InternalBremsstrahlungResult {
        photon_energy_kev,
        dn_dk_per_kev: photons_per_kev,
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

        // Zero outside the table
        let spectrum = BetaSpectrum {
            endpoint_kev: e0,
            energies_kev: &es,
            density: &pdf,
        };
        assert_eq!(spectrum.density_at(-1.0), 0.0);

        // Validation errors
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
