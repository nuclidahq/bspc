//! Exchange amplitude $T_\kappa(W)$: the $\beta$ electron goes into a bound orbital of the daughter
//! atom, and an atomic electron with the same $\kappa$ goes to the continuum in its place.

use bspc_atomic::{
    ContinuumWavefunction, RadialPotential, electronic_configuration, solve_bound_dirac,
    solve_continuum_dirac_to_radius,
};
use bspc_math::invert_diagonally_dominant;
use bspc_types::{AtomicNumber, DecayMode};

use super::ExchangeScheme;
use super::overlap::{RadialComponents, SplinedOrbital, Taper};

/// Maximum continuum phase $p\,r$ (radians) integrated for one overlap. Beyond it the integrand
/// is a fast oscillation times a smooth bound tail, so a smooth taper ends the integral with an
/// error that falls off faster than any power of $p$ times the taper width.
const MAX_OVERLAP_PHASE: f64 = 800.0;

/// Fraction of the integration range used by the taper when the range is cut.
const TAPER_FRACTION: f64 = 0.25;

/// The atom before and after the nuclear charge changes.
#[derive(Clone, Copy)]
pub(super) struct DecayingAtom<'a> {
    pub z_parent: AtomicNumber,
    pub parent: &'a dyn RadialPotential,
    pub daughter: &'a dyn RadialPotential,
}

impl DecayingAtom<'_> {
    /// $V(r) - V'(r)$: potential of the parent atom minus that of the daughter atom.
    fn potential_change(&self, r: f64) -> f64 {
        self.parent.potential_electron(r) - self.daughter.potential_electron(r)
    }
}

/// An occupied subshell $n\kappa$ in the parent atom, and the same subshell in the daughter atom.
struct OccupiedSubshell {
    parent: SplinedOrbital,
    daughter: SplinedOrbital,
    /// Number of electrons divided by the capacity $2|\kappa|$.
    occupation: f64,
}

impl OccupiedSubshell {
    const fn r_extent(&self) -> f64 {
        self.parent.r_extent.max(self.daughter.r_extent)
    }
}

/// All atomic electrons with one $\kappa$, which can exchange with a $\beta$ electron of that $\kappa$.
pub(super) struct ExchangeChannel {
    kappa: i32,
    subshells: Vec<OccupiedSubshell>,
    /// $S_{mn} = \langle m' | n \rangle$ (daughter $m$, parent $n$).
    bound_overlaps: Vec<Vec<f64>>,
    /// $S^{-1}$ in the non-orthogonal scheme. The orthogonal scheme uses only the diagonal of $S$.
    inverse_bound_overlaps: Option<Vec<Vec<f64>>>,
}

impl ExchangeChannel {
    pub fn solve(atom: DecayingAtom<'_>, kappa: i32, scheme: ExchangeScheme) -> Self {
        let solve_in = |potential: &dyn RadialPotential, n: u8| {
            let orbital =
                solve_bound_dirac(potential, n, kappa).expect("occupied orbital is bound");
            SplinedOrbital::new(orbital)
        };
        let subshells: Vec<OccupiedSubshell> = electronic_configuration(atom.z_parent)
            .iter()
            .filter(|subshell| subshell.kappa == kappa)
            .map(|subshell| OccupiedSubshell {
                parent: solve_in(atom.parent, subshell.n),
                daughter: solve_in(atom.daughter, subshell.n),
                occupation: f64::from(subshell.electrons) / f64::from(2 * kappa.abs()),
            })
            .collect();
        let bound_overlaps: Vec<Vec<f64>> = subshells
            .iter()
            .map(|m| {
                let daughter = RadialComponents::from(&m.daughter.wavefunction);
                let overlap = |n: &OccupiedSubshell| n.parent.overlap_with(daughter, None);
                subshells.iter().map(overlap).collect()
            })
            .collect();
        let inverse_bound_overlaps = (scheme == ExchangeScheme::LowdinNonOrthogonal)
            .then(|| invert_diagonally_dominant(&bound_overlaps));
        Self {
            kappa,
            subshells,
            bound_overlaps,
            inverse_bound_overlaps,
        }
    }

    /// Whether the atom has no electron with this $\kappa$.
    pub fn is_empty(&self) -> bool {
        self.subshells.is_empty()
    }

    /// Continuum state of the $\beta$ electron at total energy `w` in the daughter atom, solved over
    /// the range of the overlap integrals, and the taper if the maximum phase cuts that range.
    fn solve_beta_electron(
        &self,
        atom: DecayingAtom<'_>,
        w: f64,
    ) -> (ContinuumWavefunction, Option<Taper>) {
        let momentum = (w * w - 1.0).sqrt();
        let r_orbitals = self
            .subshells
            .iter()
            .map(OccupiedSubshell::r_extent)
            .fold(0.0, f64::max);
        let r_max_phase = MAX_OVERLAP_PHASE / momentum;
        let taper = (r_orbitals > r_max_phase).then_some(Taper {
            r_start: (1.0 - TAPER_FRACTION) * r_max_phase,
            r_end: r_max_phase,
        });
        let r_extent = r_orbitals.min(r_max_phase);
        let beta_electron = solve_continuum_dirac_to_radius(
            atom.daughter,
            w,
            self.kappa,
            DecayMode::BetaMinus,
            r_extent,
        )
        .expect("valid continuum w > 1");
        (beta_electron, taper)
    }

    /// Exchange amplitude $T_\kappa$ at total energy `w`, and the squared Coulomb amplitude
    /// $\alpha_\kappa^2$ of the $\beta$ electron, which is the weight of this channel.
    pub fn amplitude_and_weight(&self, atom: DecayingAtom<'_>, w: f64) -> (f64, f64) {
        let (beta_electron, taper) = self.solve_beta_electron(atom, w);
        let overlaps = self.continuum_overlaps(atom, &beta_electron, taper);
        let amplitude = self.amplitude_from_overlaps(&beta_electron, &overlaps);
        (amplitude, beta_electron.amplitude * beta_electron.amplitude)
    }

    /// Overlaps $\langle E'|n\rangle$ of the $\beta$ electron with each parent orbital, from the
    /// Dirac Green's identity (Harston & Pyper 1992; Mougeot & Bisch 2014).
    ///
    /// Because $H' \psi'_E = W \psi'_E$ and $H \psi_n = W_n \psi_n$, with $H - H' = V - V'$:
    /// $$\langle E'|n\rangle = -\frac{1}{W - W_n}\int (V(r) - V'(r))(P'_E P_n + Q'_E Q_n)\,dr.$$
    /// The small overlap is computed directly, not as a difference of two large integrals.
    fn continuum_overlaps(
        &self,
        atom: DecayingAtom<'_>,
        beta_electron: &ContinuumWavefunction,
        taper: Option<Taper>,
    ) -> Vec<f64> {
        let r = &beta_electron.r_grid;
        let potential_change: Vec<f64> = r.iter().map(|&r| atom.potential_change(r)).collect();
        let perturbed = |component: &[f64]| -> Vec<f64> {
            let factors = potential_change.iter().zip(component);
            factors.map(|(change, value)| change * value).collect()
        };
        let (upper, lower) = (
            perturbed(&beta_electron.p_grid),
            perturbed(&beta_electron.q_grid),
        );
        let perturbed_electron = RadialComponents {
            r,
            upper: &upper,
            lower: &lower,
        };
        self.subshells
            .iter()
            .map(|subshell| {
                let energy_difference =
                    beta_electron.energy_w - subshell.parent.wavefunction.energy_w;
                -subshell.parent.overlap_with(perturbed_electron, taper) / energy_difference
            })
            .collect()
    }

    /// Exchange amplitude (Harston & Pyper 1992; Nitescu & Šimkovic 2024, Eqs. 27-28):
    /// $$T = -\sum_n \frac{\langle E'|n\rangle\, \alpha'_n}{\langle n'|n\rangle\, \alpha'_E}$$
    /// with the Coulomb amplitudes $\alpha$ of the bound and continuum states. The bound amplitude
    /// is the daughter orbital's, because the $\beta$ electron is created in the daughter atom.
    fn amplitude_from_overlaps(
        &self,
        beta_electron: &ContinuumWavefunction,
        continuum_overlaps: &[f64],
    ) -> f64 {
        let relative_overlap = |n: usize| {
            self.inverse_bound_overlaps.as_ref().map_or_else(
                || continuum_overlaps[n] / self.bound_overlaps[n][n],
                |inverse| {
                    let terms = continuum_overlaps.iter().zip(inverse);
                    terms.map(|(overlap, row)| overlap * row[n]).sum()
                },
            )
        };
        self.subshells
            .iter()
            .enumerate()
            .map(|(n, subshell)| {
                -subshell.occupation
                    * relative_overlap(n)
                    * subshell.daughter.wavefunction.amplitude
                    / beta_electron.amplitude
            })
            .fold(0.0, |total, term| total + term)
    }
}

#[cfg(test)]
mod tests {
    use bspc_atomic::{MoliereScreenedPotential, UniformSphereNucleus};
    use bspc_types::constants::kev_to_total_w;

    use super::*;

    /// Continuum overlaps by direct integration, with the daughter-bound components projected out.
    fn projected_overlaps(
        channel: &ExchangeChannel,
        beta_electron: &ContinuumWavefunction,
        taper: Option<Taper>,
    ) -> Vec<f64> {
        let electron = RadialComponents {
            r: &beta_electron.r_grid,
            upper: &beta_electron.p_grid,
            lower: &beta_electron.q_grid,
        };
        let daughter_overlaps: Vec<f64> = channel
            .subshells
            .iter()
            .map(|m| m.daughter.overlap_with(electron, taper))
            .collect();
        channel
            .subshells
            .iter()
            .enumerate()
            .map(|(n, subshell)| {
                let projections = daughter_overlaps.iter().zip(&channel.bound_overlaps);
                let projection: f64 = projections.map(|(overlap, row)| overlap * row[n]).sum();
                subshell.parent.overlap_with(electron, taper) - projection
            })
            .collect()
    }

    #[test]
    fn greens_identity_matches_projected_direct_overlap() {
        // Two independent overlap evaluations must give the same exchange amplitude
        for (z, radius_fm, endpoint_kev) in [(28u8, 5.0, 66.945), (82, 7.1, 63.5)] {
            let potential = |z: u8| {
                let z = AtomicNumber::new(z).expect("z");
                let nucleus = UniformSphereNucleus::new(z, radius_fm).expect("nucleus");
                MoliereScreenedPotential::new(nucleus)
            };
            let atom = DecayingAtom {
                z_parent: AtomicNumber::new(z).expect("z"),
                parent: &potential(z),
                daughter: &potential(z + 1),
            };
            for (kappa, scheme) in [
                (-1, ExchangeScheme::MougeotOrthogonal),
                (1, ExchangeScheme::LowdinNonOrthogonal),
                (-2, ExchangeScheme::MougeotOrthogonal),
                (2, ExchangeScheme::LowdinNonOrthogonal),
            ] {
                let channel = ExchangeChannel::solve(atom, kappa, scheme);
                for kinetic_kev in [0.3, 2.0, 10.0, endpoint_kev, 1500.0] {
                    let w = kev_to_total_w(kinetic_kev);
                    let (green, _) = channel.amplitude_and_weight(atom, w);
                    let (beta_electron, taper) = channel.solve_beta_electron(atom, w);
                    let overlaps = projected_overlaps(&channel, &beta_electron, taper);
                    let direct = channel.amplitude_from_overlaps(&beta_electron, &overlaps);
                    assert!(
                        (green - direct).abs() < 2.0e-4 * green.abs() + 1.0e-7,
                        "Z={z} kappa={kappa} E={kinetic_kev} keV: {green} vs {direct}"
                    );
                }
            }
        }
    }
}
