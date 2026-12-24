//! Atomic exchange correction $1 + \eta_k(W)$ for $\beta^-$ decay.
//!
//! Implements both Harston-Pyper (1992) / Mougeot (2014) orthogonalized overlap and
//! Nitescu et al. (2023) Löwdin non-orthogonal overlap schemes.

mod amplitude;
mod overlap;

use bspc_atomic::RadialPotential;
use bspc_math::CubicSpline;
use bspc_types::constants::ELECTRON_MASS_KEV;
use bspc_types::{AtomicNumber, DecayMode};

use self::amplitude::{DecayingAtom, ExchangeChannel};
pub(crate) use self::overlap::bound_overlap;
use crate::error::{PhysicsError, require_positive_energy};
use crate::traits::ExchangeModel;

/// Disabled atomic exchange model ($1 + \eta_T(W) = 1$).
#[derive(Debug, Clone, Copy, Default)]
pub struct NoExchange;

impl ExchangeModel for NoExchange {
    fn evaluate(&self, _w: f64, _k: u32) -> f64 {
        1.0
    }

    fn name(&self) -> &'static str {
        "None"
    }
}

/// Atomic exchange overlap formalism for $\beta^-$ decay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExchangeScheme {
    /// Harston-Pyper (1992) / Mougeot (2014) orthogonalized continuum-bound overlap.
    MougeotOrthogonal,
    /// Nitescu et al. (2023) Löwdin non-orthogonal parent-daughter overlap ($S^{-1}$ cofactor).
    LowdinNonOrthogonal,
}

/// Lowest tabulated kinetic energy $W - 1$ for $\eta_T$ (about 5 eV).
const ETA_MIN_KINETIC: f64 = 1.0e-5;

/// Logarithmic kinetic-energy nodes $s_i = \ln(W_i - 1)$ over $[\max(10^{-4}(W_0 - 1), 5\,\text{eV}), W_0 - 1]$.
///
/// $\eta_T$ rises steeply as $E \to 0$ but is smooth in $\ln E$.
fn ln_kinetic_nodes(w0: f64, n_nodes: usize) -> Vec<f64> {
    let endpoint_kinetic = w0 - 1.0;
    let highest = endpoint_kinetic.ln();
    let lowest = (endpoint_kinetic * 1.0e-4)
        .max(ETA_MIN_KINETIC)
        .ln()
        .min(highest - 1.0);
    let n = n_nodes.max(8);
    (0..n)
        .map(|i| lowest + (highest - lowest) * i as f64 / (n - 1) as f64)
        .collect()
}

/// Exchange scheme and tabulation settings of a [`DiracExchangeModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExchangeSettings {
    /// Overlap formalism.
    pub scheme: ExchangeScheme,
    /// Number of kinetic-energy points in each table (at least 8 are used).
    pub n_nodes: usize,
    /// Highest electron partial wave $k$ that gets a table.
    pub max_partial_wave: u32,
}

/// Tabulated relativistic Dirac atomic exchange model $1 + \eta_k(W)$ for $\beta^-$ decay.
#[derive(Debug, Clone)]
pub struct DiracExchangeModel {
    scheme: ExchangeScheme,
    /// Limits of the tables in $\ln(W - 1)$.
    lowest_ln_kinetic: f64,
    highest_ln_kinetic: f64,
    /// `eta_splines[k - 1]` stores $\eta_k$. It is `None` when no $|\kappa| = k$ orbital is occupied.
    eta_splines: Vec<Option<CubicSpline>>,
}

impl DiracExchangeModel {
    /// Precompute $1 + \eta_k(W)$ on logarithmic kinetic-energy points over $(1, W_0]$.
    ///
    /// An electron with $|\kappa| = k$ exchanges only with atomic electrons of the same $\kappa$
    /// (Mougeot 2023, *Appl. Radiat. Isot.* 201, 111018; Haselschwardt et al. 2020,
    /// arXiv:2007.13686, Eqs. 13-16). For $\beta^+$ decay, atomic exchange is zero and no
    /// bound-state solves are performed.
    ///
    /// # Errors
    ///
    /// Returns an error when $W_0 \le 1$.
    pub fn build(
        parent_pot: &dyn RadialPotential,
        daughter_pot: &dyn RadialPotential,
        z_parent: AtomicNumber,
        mode: DecayMode,
        w0: f64,
        settings: ExchangeSettings,
    ) -> Result<Self, PhysicsError> {
        require_positive_energy((w0 - 1.0) * ELECTRON_MASS_KEV)?;
        let atom = DecayingAtom {
            z_parent,
            parent: parent_pot,
            daughter: daughter_pot,
        };
        let ln_kinetic = ln_kinetic_nodes(w0, settings.n_nodes);
        let exchanging_waves = match mode {
            DecayMode::BetaMinus => settings.max_partial_wave,
            DecayMode::BetaPlus | DecayMode::ElectronCapture => 0,
        };
        Ok(Self {
            scheme: settings.scheme,
            eta_splines: (1..=exchanging_waves)
                .map(|k| tabulate_eta(atom, k, settings.scheme, &ln_kinetic))
                .collect(),
            lowest_ln_kinetic: ln_kinetic[0],
            highest_ln_kinetic: ln_kinetic[ln_kinetic.len() - 1],
        })
    }
}

/// Tabulate $\eta_k$, or return `None` when no $|\kappa| = k$ orbital is occupied.
fn tabulate_eta(
    atom: DecayingAtom<'_>,
    k: u32,
    scheme: ExchangeScheme,
    ln_kinetic: &[f64],
) -> Option<CubicSpline> {
    let kappa = k as i32;
    let channels = [-kappa, kappa].map(|kappa| ExchangeChannel::solve(atom, kappa, scheme));
    if channels.iter().all(ExchangeChannel::is_empty) {
        return None;
    }
    let eta = ln_kinetic
        .iter()
        .map(|&s| exchange_correction(atom, &channels, 1.0 + s.exp()))
        .collect();
    Some(CubicSpline::new(ln_kinetic.to_vec(), eta).expect("increasing energies"))
}

/// $\eta_k = \sum_{\kappa = \pm k} \alpha_\kappa^2 (2 T_\kappa + T_\kappa^2) /
/// (\alpha_{-k}^2 + \alpha_{+k}^2)$: the direct amplitude 1 and the exchange amplitude
/// $T_\kappa$ interfere, and $(1 + T_\kappa)^2 - 1$ is the change of the rate.
fn exchange_correction(atom: DecayingAtom<'_>, channels: &[ExchangeChannel; 2], w: f64) -> f64 {
    let (mut weighted_change, mut total_weight) = (0.0, 0.0);
    for channel in channels {
        let (amplitude, weight) = channel.amplitude_and_weight(atom, w);
        weighted_change += weight * (2.0 * amplitude + amplitude * amplitude);
        total_weight += weight;
    }
    weighted_change / total_weight
}

impl ExchangeModel for DiracExchangeModel {
    fn evaluate(&self, w: f64, k: u32) -> f64 {
        let table = (k as usize)
            .checked_sub(1)
            .and_then(|i| self.eta_splines.get(i));
        let Some(Some(spline)) = table else {
            return 1.0;
        };
        let ln_kinetic = (w - 1.0)
            .max(ETA_MIN_KINETIC)
            .ln()
            .clamp(self.lowest_ln_kinetic, self.highest_ln_kinetic);
        (1.0 + spline.eval(ln_kinetic)).max(1.0e-6)
    }

    fn name(&self) -> &'static str {
        match self.scheme {
            ExchangeScheme::MougeotOrthogonal => "Mougeot (2014) Dirac atomic exchange",
            ExchangeScheme::LowdinNonOrthogonal => {
                "Nitescu (2023) Lowdin non-orthogonal Dirac exchange"
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use bspc_atomic::{MoliereScreenedPotential, UniformSphereNucleus};
    use bspc_types::constants::kev_to_total_w;

    use super::*;

    const fn settings(
        n_nodes: usize,
        scheme: ExchangeScheme,
        max_partial_wave: u32,
    ) -> ExchangeSettings {
        ExchangeSettings {
            scheme,
            n_nodes,
            max_partial_wave,
        }
    }

    #[test]
    fn mougeot_and_lowdin_exchange_enhance_low_energy_beta_minus() {
        assert!((NoExchange.evaluate(1.5, 1) - 1.0).abs() < 1e-15);
        assert_eq!(NoExchange.name(), "None");

        // 63Ni (Z=28) -> 63Cu (Z=29), E0 = 66.945 keV (classic strong atomic exchange case!)
        let zp = AtomicNumber::new(28).expect("Ni");
        let zd = AtomicNumber::new(29).expect("Cu");
        let r_fm = 5.0;
        let p_pot = MoliereScreenedPotential::new(UniformSphereNucleus::new(zp, r_fm).expect("p"));
        let d_pot = MoliereScreenedPotential::new(UniformSphereNucleus::new(zd, r_fm).expect("d"));
        let w0 = kev_to_total_w(66.945);

        let ex_m = DiracExchangeModel::build(
            &p_pot,
            &d_pot,
            zp,
            DecayMode::BetaMinus,
            w0,
            settings(12, ExchangeScheme::MougeotOrthogonal, 1),
        )
        .expect("exchange");
        assert!(ex_m.name().contains("Mougeot"));

        let ex_l = DiracExchangeModel::build(
            &p_pot,
            &d_pot,
            zp,
            DecayMode::BetaMinus,
            w0,
            settings(12, ExchangeScheme::LowdinNonOrthogonal, 1),
        )
        .expect("exchange");
        assert!(ex_l.name().contains("Lowdin"));

        // At E = 2 keV, 63Ni exchange enhances the beta spectrum (1 + eta_T > 1.05)
        let w_low = kev_to_total_w(2.0);
        let w_high = kev_to_total_w(50.0);
        let f_low_m = ex_m.evaluate(w_low, 1);
        let f_high_m = ex_m.evaluate(w_high, 1);
        assert!(f_low_m > 1.05 && f_low_m < 1.5, "f_low_m={f_low_m}");
        assert!(f_high_m < f_low_m && f_high_m > 0.99, "f_high_m={f_high_m}");

        let f_low_l = ex_l.evaluate(w_low, 1);
        assert!(f_low_l > 1.05 && f_low_l < 1.5, "f_low_l={f_low_l}");

        // Tritium (Z=1) has no occupied p1/2 orbitals (exercises empty p-channel)
        let z1 = AtomicNumber::new(1).expect("H");
        let z2 = AtomicNumber::new(2).expect("He");
        let h_pot = MoliereScreenedPotential::new(UniformSphereNucleus::new(z1, 2.2).expect("h"));
        let he_pot = MoliereScreenedPotential::new(UniformSphereNucleus::new(z2, 2.5).expect("he"));
        let ex_h3 = DiracExchangeModel::build(
            &h_pot,
            &he_pot,
            z1,
            DecayMode::BetaMinus,
            kev_to_total_w(18.59),
            settings(10, ExchangeScheme::MougeotOrthogonal, 1),
        )
        .expect("exchange");
        assert!(ex_h3.evaluate(kev_to_total_w(0.05), 1) > 1.0);

        // BetaPlus returns 1.0 with no bound solves
        let ex_bp = DiracExchangeModel::build(
            &p_pot,
            &d_pot,
            zp,
            DecayMode::BetaPlus,
            2.0,
            settings(8, ExchangeScheme::MougeotOrthogonal, 1),
        )
        .expect("exchange");
        assert!((ex_bp.evaluate(1.5, 1) - 1.0).abs() < 1e-15);

        let no_endpoint = settings(8, ExchangeScheme::MougeotOrthogonal, 1);
        let bad =
            DiracExchangeModel::build(&p_pot, &d_pot, zp, DecayMode::BetaMinus, 1.0, no_endpoint);
        assert!(matches!(bad, Err(PhysicsError::InvalidEndpoint(_))));
    }

    #[test]
    fn ni63_exchange_is_smooth_decreasing_and_node_converged() {
        let zp = AtomicNumber::new(28).expect("Ni");
        let zd = AtomicNumber::new(29).expect("Cu");
        let p_pot = MoliereScreenedPotential::new(UniformSphereNucleus::new(zp, 5.0).expect("p"));
        let d_pot = MoliereScreenedPotential::new(UniformSphereNucleus::new(zd, 5.0).expect("d"));
        let w0 = kev_to_total_w(66.945);

        // Exchange is a smooth, decreasing enhancement for 63Ni and is converged in node count
        let ex_fine = DiracExchangeModel::build(
            &p_pot,
            &d_pot,
            zp,
            DecayMode::BetaMinus,
            w0,
            settings(48, ExchangeScheme::MougeotOrthogonal, 1),
        )
        .expect("exchange");
        let ex_24 = DiracExchangeModel::build(
            &p_pot,
            &d_pot,
            zp,
            DecayMode::BetaMinus,
            w0,
            settings(24, ExchangeScheme::MougeotOrthogonal, 1),
        )
        .expect("exchange");
        let mut prev = f64::INFINITY;
        for i in 0..60 {
            let e_kev = 0.2 * (60.0_f64 / 0.2).powf(f64::from(i) / 59.0);
            let w = kev_to_total_w(e_kev);
            let f = ex_fine.evaluate(w, 1);
            assert!(
                f < prev && f > 1.0,
                "eta not decreasing at {e_kev} keV: {f}"
            );
            prev = f;
            let diff = (ex_24.evaluate(w, 1) - f).abs();
            assert!(diff < 2.0e-4, "24-node table off by {diff} at {e_kev} keV");
        }
    }

    #[test]
    fn unique_exchange_uses_the_orbitals_of_each_partial_wave() {
        let build = |z: u8, r_fm: f64, n_nodes: usize| {
            let zp = AtomicNumber::new(z).expect("zp");
            let zd = AtomicNumber::new(z + 1).expect("zd");
            let p = MoliereScreenedPotential::new(UniformSphereNucleus::new(zp, r_fm).expect("p"));
            let d = MoliereScreenedPotential::new(UniformSphereNucleus::new(zd, r_fm).expect("d"));
            let set = settings(n_nodes, ExchangeScheme::MougeotOrthogonal, 2);
            DiracExchangeModel::build(&p, &d, zp, DecayMode::BetaMinus, kev_to_total_w(687.0), set)
                .expect("exchange")
        };
        // 85Kr: 2p3/2, 3p3/2, 3d3/2 and 4p3/2 are occupied, so the k = 2 wave has its own correction
        let kr = build(36, 5.4, 24);
        let w = kev_to_total_w(2.0);
        let (eta1, eta2) = (kr.evaluate(w, 1), kr.evaluate(w, 2));
        assert!(
            eta2 > 1.0 && eta2 < 1.5 && (eta2 - eta1).abs() > 1e-3,
            "{eta1} {eta2}"
        );
        // Partial waves start at k = 1, and no table was built for k = 3
        for k in [0, 3] {
            assert!((kr.evaluate(w, k) - 1.0).abs() < 1e-15);
        }
        // Converged in the number of points
        let fine = build(36, 5.4, 48);
        for e_kev in [0.5, 2.0, 10.0, 100.0, 600.0] {
            let w = kev_to_total_w(e_kev);
            let diff = (kr.evaluate(w, 2) - fine.evaluate(w, 2)).abs();
            assert!(
                diff < 1.0e-3,
                "24-node k = 2 table off by {diff} at {e_kev} keV"
            );
        }
        // Carbon has no p3/2 or d3/2 electrons
        assert!((build(6, 3.0, 8).evaluate(w, 2) - 1.0).abs() < 1e-15);
        assert!((NoExchange.evaluate(w, 2) - 1.0).abs() < 1e-15);
    }

    #[test]
    fn energy_nodes_start_at_5_ev_or_at_a_fraction_of_the_endpoint() {
        // 5 eV floor for low endpoints, 1e-4 * E0 otherwise
        let nodes = ln_kinetic_nodes(1.01, 8);
        assert_eq!(nodes.len(), 8);
        assert!((nodes[0] - ETA_MIN_KINETIC.ln()).abs() < 1e-12);
        assert!((nodes[7] - 0.01_f64.ln()).abs() < 1e-12);
        let nodes = ln_kinetic_nodes(3.0, 4);
        assert_eq!(nodes.len(), 8);
        assert!((nodes[0] - 2.0e-4_f64.ln()).abs() < 1e-12);
    }
}
