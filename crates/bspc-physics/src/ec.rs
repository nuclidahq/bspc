//! Relativistic Electron Capture (EC) shell probabilities and $EC/\beta^+$ ratios.
//!
//! Computes $P_K, P_{L_1}, P_{L_2}, P_{L_3}, P_M, P_{N+}$ with Bahcall (1963) / Vatai (1970)
//! atomic exchange and overlap factors $B_x$ from numerical bound radial Dirac wavefunctions.

use std::collections::HashMap;
use std::f64::consts::PI;

use bspc_atomic::{
    BoundWavefunction, RadialPotential, SubshellOccupation, electronic_configuration,
    solve_bound_dirac,
};
use bspc_types::constants::{ELECTRON_MASS_KEV, kev_to_total_w};
use bspc_types::{AtomicNumber, DecayMode, EnergyGrid, MassNumber, TransitionClass};

use crate::binding_energies::experimental_binding_energy_kev;
use crate::corrections::{NoRadiative, NoScreening, RecoilChannel};
use crate::error::{PhysicsError, require_positive_energy};
use crate::exchange::{NoExchange, bound_overlap};
use crate::numerical_dirac::{TabulatedDiracModel, odd_double_factorial};
use crate::shape::{StandardShapeModel, unique_coefficient};
use crate::spectrum::{BetaTransitionInput, SpectrumModels, compute_beta_branch};
use crate::traits::ShapeFactorModel;

/// Capture observables for a single atomic subshell $x = (n, \kappa)$.
#[derive(Debug, Clone, PartialEq)]
pub struct EcShellCapture {
    /// Spectroscopic shell label (e.g. `"K"`, `"L1"`, `"L2"`, `"L3"`, `"M1"`).
    pub shell_label: String,
    /// Principal quantum number $n \ge 1$.
    pub n: u8,
    /// Relativistic quantum number $\kappa \ne 0$.
    pub kappa: i32,
    /// Ground-state electron occupation in the parent atom.
    pub occupation: u8,
    /// Daughter atomic subshell binding energy $B_x(Z_d)$ in keV (experimental table when available).
    pub binding_energy_kev: f64,
    /// Emitted monoenergetic neutrino energy $E_{\nu,x} = Q_{EC}^* - B_x(Z_d)$ in keV.
    pub neutrino_energy_kev: f64,
    /// Squared bound-state Coulomb amplitude $\beta_x^2$ (leading coefficient at the origin).
    pub beta_x_sq: f64,
    /// Bahcall (1963) / Vatai (1970) atomic exchange and overlap factor $B_x$.
    pub exchange_overlap_bx: f64,
    /// Partial dimensionless EC phase-space factor $f_x$.
    pub phase_space_fx: f64,
    /// Normalized capture probability $P_x = f_x / f_{EC}$ ($\sum_x P_x = 1$).
    pub probability: f64,
}

/// Input parameters for a single Electron Capture (or competing $EC/\beta^+$) transition.
#[derive(Debug, Clone)]
pub struct EcTransitionInput {
    /// Parent atomic number $Z_p$.
    pub z_parent: AtomicNumber,
    /// Daughter atomic number $Z_d = Z_p - 1$.
    pub z_daughter: AtomicNumber,
    /// Mass number $A$.
    pub mass_number: MassNumber,
    /// Transition forbiddenness classification.
    pub transition_class: TransitionClass,
    /// Available transition energy $Q_{EC}^* = Q_{EC} - E_{\text{level}}$ in keV.
    pub q_ec_star_kev: f64,
    /// Equivalent uniform nuclear charge radius $R$ in fm.
    pub nuclear_radius_fm: f64,
    /// Optional parent half-life in seconds (for $\log ft$).
    pub half_life_sec: Option<f64>,
    /// Optional EC branching intensity in percent (for $\log ft$).
    pub intensity_percent: Option<f64>,
}

/// Computed Electron Capture shell probabilities and competing $EC/\beta^+$ ratio.
#[derive(Debug, Clone, PartialEq)]
pub struct EcBranchResult {
    /// Per-subshell capture breakdown.
    pub shells: Vec<EcShellCapture>,
    /// Total $K$-shell capture probability $P_K$.
    pub p_k: f64,
    /// $L_1$ ($2s_{1/2}$) capture probability.
    pub p_l1: f64,
    /// $L_2$ ($2p_{1/2}$) capture probability.
    pub p_l2: f64,
    /// $L_3$ ($2p_{3/2}$) capture probability.
    pub p_l3: f64,
    /// Total $L$-shell capture probability $P_L = P_{L_1} + P_{L_2} + P_{L_3}$.
    pub p_l: f64,
    /// Total $M$-shell capture probability $P_M$.
    pub p_m: f64,
    /// Total $N$-shell and higher capture probability $P_{N+}$.
    pub p_n_plus: f64,
    /// Total dimensionless EC phase-space factor $f_{EC} = \sum_x f_x$.
    pub phase_space_f_ec: f64,
    /// Theoretical $EC / \beta^+$ ratio $f_{EC} / f_{\beta^+}$ when $Q_{EC}^* > 2 m_e c^2$.
    pub ec_to_beta_plus_ratio: Option<f64>,
    /// $\log_{10}(f_{EC} t_{1/2}^{\text{partial}})$ when half-life and intensity are provided.
    pub log_ft: Option<f64>,
}

/// Map `(n, kappa)` to standard X-ray / EC shell label (`K`, `L1`, `L2`, `L3`, `M1`, ...).
fn shell_label(n: u8, kappa: i32) -> String {
    let shell_letter = match n {
        1 => "K",
        2 => "L",
        3 => "M",
        4 => "N",
        5 => "O",
        6 => "P",
        _ => "Q",
    };
    if n == 1 {
        return "K".to_string();
    }
    let sub = match kappa {
        k if k < 0 => 2 * k.abs() - 1,
        k => 2 * k,
    };
    format!("{shell_letter}{sub}")
}

/// Occupied parent orbitals of one relativistic quantum number $\kappa$ and their overlaps with
/// the daughter orbitals of the same $\kappa$.
struct CaptureChannel {
    parents: Vec<BoundWavefunction>,
    /// $O_{mn} = \langle \psi'_{m\kappa} | \psi_{n\kappa} \rangle$ (daughter $m$, parent $n$).
    overlap: Vec<Vec<f64>>,
}

impl CaptureChannel {
    fn build(
        cfg: &[SubshellOccupation],
        parent_pot: &dyn RadialPotential,
        daughter_pot: &dyn RadialPotential,
        kappa: i32,
    ) -> Self {
        let solve = |pot: &dyn RadialPotential| -> Vec<BoundWavefunction> {
            cfg.iter()
                .filter(|sub| sub.kappa == kappa)
                .map(|sub| solve_bound_dirac(pot, sub.n, kappa).expect("occupied orbital is bound"))
                .collect()
        };
        let parents = solve(parent_pot);
        let overlap = solve(daughter_pot)
            .iter()
            .map(|d| parents.iter().map(|p| bound_overlap(d, p)).collect())
            .collect();
        Self { parents, overlap }
    }

    /// Parent orbital with principal quantum number `n` and its exchange-and-overlap factor $B_x$
    /// (Vatai 1970; Bambynek et al. 1977), from final-state closure completeness.
    fn orbital(&self, n: u8) -> (&BoundWavefunction, f64) {
        let idx = self
            .parents
            .iter()
            .position(|wf| wf.n == n)
            .expect("channel holds every occupied orbital");
        let captured = &self.parents[idx];
        let exchange: f64 = self
            .parents
            .iter()
            .enumerate()
            .filter(|&(m, _)| m != idx)
            .map(|(m, other)| {
                (self.overlap[m][idx] / self.overlap[m][m]) * (other.amplitude / captured.amplitude)
            })
            .sum();
        (captured, (1.0 - exchange).powi(2))
    }
}

/// Weight of a bound $|\kappa| = k$ electron in the unique $L$-th forbidden capture rate:
/// $$\frac{(2L + 1)!\,[(2k - 1)!!]^2}{(2k - 1)!\,(2(L + 1 - k) + 1)!}\, q_x^{2(L + 1 - k)}.$$
///
/// It is the bound-state form of the term $k$ in the unique $\beta^\pm$ shape factor, with
/// $\beta_x^2$ in place of $\alpha_{\pm k}^2$. For $L = 1$ it gives $q_x^2$ for $k = 1$ and 9 for
/// $k = 2$. For $L = 0$ (allowed, and $\xi$-approximation) it is 1.
fn unique_capture_weight(order: u8, k: u32, q_x: f64) -> f64 {
    let neutrino_power = 2 * (i32::from(order) + 1 - k as i32);
    unique_coefficient(order, k) * odd_double_factorial(k).powi(2) * q_x.powi(neutrino_power)
}

/// Normalize per-subshell EC probabilities and aggregate into $K, L_1, L_2, L_3, M, N+$.
fn normalize_ec_shells(
    shells: &mut [EcShellCapture],
    phase_space_f_ec: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let (mut p_k, mut p_l1, mut p_l2, mut p_l3, mut p_m, mut p_n_plus) =
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for s in shells {
        s.probability = s.phase_space_fx / phase_space_f_ec;
        match (s.n, s.kappa) {
            (1, _) => p_k += s.probability,
            (2, -1) => p_l1 += s.probability,
            (2, 1) => p_l2 += s.probability,
            (2, _) => p_l3 += s.probability,
            (3, _) => p_m += s.probability,
            _ => p_n_plus += s.probability,
        }
    }
    (p_k, p_l1, p_l2, p_l3, p_m, p_n_plus)
}

/// Compute Electron Capture shell probabilities $P_K, P_{L_{1..3}}, P_M, P_{N+}$ and optional
/// $EC/\beta^+$ ratio using numerical bound Dirac wavefunctions in `parent_pot` and `daughter_pot`.
pub fn compute_ec_branch(
    input: &EcTransitionInput,
    parent_pot: &dyn RadialPotential,
    daughter_pot: &dyn RadialPotential,
) -> Result<EcBranchResult, PhysicsError> {
    require_positive_energy(input.q_ec_star_kev)?;

    // A unique L-th forbidden transition captures electrons with |kappa| <= L + 1.
    let order = input.transition_class.unique_order();
    let cfg = electronic_configuration(input.z_parent);
    let channels: HashMap<i32, CaptureChannel> = (1..=i32::from(order) + 1)
        .flat_map(|k| [-k, k])
        .map(|kappa| {
            (
                kappa,
                CaptureChannel::build(&cfg, parent_pot, daughter_pot, kappa),
            )
        })
        .collect();

    let mut shells = Vec::new();
    for sub in &cfg {
        let Some(channel) = channels.get(&sub.kappa) else {
            continue;
        };
        let (wf, bx) = channel.orbital(sub.n);

        let binding_kev = experimental_binding_energy_kev(input.z_daughter, sub.n, sub.kappa)
            .unwrap_or((1.0 - wf.energy_w) * ELECTRON_MASS_KEV);
        let e_nu_kev = input.q_ec_star_kev - binding_kev;
        if e_nu_kev <= 0.0 {
            continue;
        }
        let q_x = e_nu_kev / ELECTRON_MASS_KEV;
        let beta_x_sq = wf.amplitude.powi(2);
        let k = sub.kappa.unsigned_abs();
        let shape_weight = unique_capture_weight(order, k, q_x);
        // Relative occupation: a full subshell has 2|kappa| electrons
        let n_x = f64::from(sub.electrons) / f64::from(2 * k);
        let fx = (PI / 2.0) * n_x * q_x * q_x * beta_x_sq * bx * shape_weight;

        shells.push(EcShellCapture {
            shell_label: shell_label(sub.n, sub.kappa),
            n: sub.n,
            kappa: sub.kappa,
            occupation: sub.electrons,
            binding_energy_kev: binding_kev,
            neutrino_energy_kev: e_nu_kev,
            beta_x_sq,
            exchange_overlap_bx: bx,
            phase_space_fx: fx,
            probability: 0.0,
        });
    }

    let phase_space_f_ec: f64 = shells.iter().map(|s| s.phase_space_fx).sum();
    if phase_space_f_ec <= 0.0 {
        return Err(PhysicsError::InvalidEndpoint(format!(
            "Q_EC*={} keV is below all atomic shell binding energies",
            input.q_ec_star_kev
        )));
    }

    let (p_k, p_l1, p_l2, p_l3, p_m, p_n_plus) = normalize_ec_shells(&mut shells, phase_space_f_ec);
    let p_l = p_l1 + p_l2 + p_l3;

    let ec_to_beta_plus_ratio = competing_ec_to_beta_plus(input, phase_space_f_ec, daughter_pot);

    let log_ft = match (input.half_life_sec, input.intensity_percent) {
        (Some(hl), Some(iec)) if hl > 0.0 && iec > 0.0 => {
            let partial_t = hl * (100.0 / iec);
            Some((phase_space_f_ec * partial_t).log10())
        }
        _ => None,
    };

    Ok(EcBranchResult {
        shells,
        p_k,
        p_l1,
        p_l2,
        p_l3,
        p_l,
        p_m,
        p_n_plus,
        phase_space_f_ec,
        ec_to_beta_plus_ratio,
        log_ft,
    })
}

/// Compute $f_{EC} / f_{\beta^+}$ when $Q_{EC}^* > 2 m_e c^2$ using the active `daughter_pot`.
fn competing_ec_to_beta_plus(
    input: &EcTransitionInput,
    phase_space_f_ec: f64,
    daughter_pot: &dyn RadialPotential,
) -> Option<f64> {
    let e0_bp_kev = input.q_ec_star_kev - 2.0 * ELECTRON_MASS_KEV;
    if e0_bp_kev <= 0.0 {
        return None;
    }
    let bp_grid = EnergyGrid::linear_kev(0.0, e0_bp_kev, 16).expect("e0_bp_kev > 0");
    let shape = StandardShapeModel;
    let dirac = TabulatedDiracModel::build(
        daughter_pot,
        DecayMode::BetaPlus,
        kev_to_total_w(e0_bp_kev),
        shape.max_partial_wave(input.transition_class),
        16,
        "Dirac (EC/beta+ comparison)",
    )
    .expect("e0_bp_kev > 0 and mode == BetaPlus");
    let models = SpectrumModels {
        fermi: &dirac,
        coulomb_ratios: &dirac,
        screening: &NoScreening,
        exchange: &NoExchange,
        radiative: &NoRadiative,
        shape: &shape,
    };
    let bp_in = BetaTransitionInput {
        z_daughter: input.z_daughter,
        mass_number: input.mass_number,
        mode: DecayMode::BetaPlus,
        transition_class: input.transition_class,
        endpoint_kev: e0_bp_kev,
        nuclear_radius_fm: input.nuclear_radius_fm,
        nuclear_radius_source: "EC/beta+ comparison".to_string(),
        half_life_sec: None,
        intensity_percent: None,
        include_recoil: true,
        allowed_channel: RecoilChannel::GamowTeller,
        include_weak_magnetism: false,
    };
    let bp_res =
        compute_beta_branch(&bp_in, &bp_grid, &models).expect("e0_bp_kev > 0 and mode == BetaPlus");
    Some(phase_space_f_ec / bp_res.phase_space_f)
}

#[cfg(test)]
mod tests {
    use bspc_atomic::{MoliereScreenedPotential, UniformSphereNucleus};

    use super::*;

    fn make_moliere(z: u8, r_fm: f64) -> MoliereScreenedPotential<UniformSphereNucleus> {
        let zn = AtomicNumber::new(z).expect("z");
        let nuc = UniformSphereNucleus::new(zn, r_fm).expect("nuc");
        MoliereScreenedPotential::new(nuc)
    }

    #[test]
    fn fe55_and_na22_match_ddep_benchmarks() {
        // 55Fe (Z=26) -> 55Mn (Z=25), Q_EC = 231.12 keV, T1/2 = 2.75614 y
        // DDEP: P_K = 0.8804, P_L = 0.1024, P_M = 0.0161
        let p_fe = make_moliere(26, 4.8);
        let d_mn = make_moliere(25, 4.8);
        let fe55_in = EcTransitionInput {
            z_parent: AtomicNumber::new(26).expect("Fe"),
            z_daughter: AtomicNumber::new(25).expect("Mn"),
            mass_number: MassNumber::new(55).expect("55"),
            transition_class: TransitionClass::Allowed,
            q_ec_star_kev: 231.12,
            nuclear_radius_fm: 4.8,
            half_life_sec: Some(2.75614 * 365.2422 * 86_400.0),
            intensity_percent: Some(100.0),
        };
        let fe55 = compute_ec_branch(&fe55_in, &p_fe, &d_mn).expect("fe55");
        let k_shell = fe55
            .shells
            .iter()
            .find(|s| s.shell_label == "K")
            .expect("K shell");
        assert!((k_shell.binding_energy_kev - 6.539).abs() < 1e-6);
        // Exchange-overlap factors: K slightly below 1 (imperfect overlap), L1 enhanced above 1
        // by exchange (Bahcall 1963; Bambynek et al. 1977), and p1/2 (L2) non-trivial but
        // below 1. Ranges bracket the present values (K 0.986, L1 1.114, L2 0.979).
        let bx = |label: &str| {
            fe55.shells
                .iter()
                .find(|s| s.shell_label == label)
                .expect("shell")
                .exchange_overlap_bx
        };
        assert!(bx("K") > 0.97 && bx("K") < 1.0, "B_K={}", bx("K"));
        assert!(bx("L1") > 1.05 && bx("L1") < 1.2, "B_L1={}", bx("L1"));
        assert!(bx("L2") > 0.95 && bx("L2") < 0.995, "B_L2={}", bx("L2"));
        assert!((fe55.p_k - 0.8804).abs() < 0.02, "55Fe P_K={}", fe55.p_k);
        assert!((fe55.p_l - 0.1024).abs() < 0.02, "55Fe P_L={}", fe55.p_l);
        assert!((fe55.p_m - 0.0161).abs() < 0.01, "55Fe P_M={}", fe55.p_m);
        assert!(fe55.ec_to_beta_plus_ratio.is_none());
        let lft = fe55.log_ft.expect("log_ft");
        assert!((lft - 5.99).abs() < 0.15, "55Fe log_ft={lft}");

        // 22Na (Z=11) -> 22Ne (Z=10), Q_EC* = 2843.2 - 1274.54 = 1568.66 keV
        // DDEP / LiveChart: EC/beta+ ~ 0.105 - 0.112, P_K ~ 0.92
        let p_na = make_moliere(11, 3.8);
        let d_ne = make_moliere(10, 3.8);
        let na22_in = EcTransitionInput {
            z_parent: AtomicNumber::new(11).expect("Na"),
            z_daughter: AtomicNumber::new(10).expect("Ne"),
            mass_number: MassNumber::new(22).expect("22"),
            transition_class: TransitionClass::Allowed,
            q_ec_star_kev: 1568.66,
            nuclear_radius_fm: 3.8,
            half_life_sec: None,
            intensity_percent: None,
        };
        let na22 = compute_ec_branch(&na22_in, &p_na, &d_ne).expect("na22");
        let ratio = na22.ec_to_beta_plus_ratio.expect("ec/beta+");
        assert!((ratio - 0.108).abs() < 0.02, "22Na EC/beta+={ratio}");
        assert!(na22.p_k > 0.88 && na22.p_k < 0.95, "22Na P_K={}", na22.p_k);
        assert!(na22.log_ft.is_none());

        // Cover shell_label across all principal shells
        assert_eq!(shell_label(4, -1), "N1");
        assert_eq!(shell_label(5, 1), "O2");
        assert_eq!(shell_label(6, -2), "P3");
        assert_eq!(shell_label(3, 2), "M4");
        assert_eq!(shell_label(3, -3), "M5");
        assert_eq!(shell_label(7, -1), "Q1");

        // Error handling: non-positive Q_EC* and Q_EC* below all binding energies
        let bad_q = EcTransitionInput {
            q_ec_star_kev: -1.0,
            ..fe55_in
        };
        assert!(compute_ec_branch(&bad_q, &p_fe, &d_mn).is_err());

        let tiny_q = EcTransitionInput {
            q_ec_star_kev: 1.0e-5,
            ..bad_q
        };
        assert!(compute_ec_branch(&tiny_q, &p_fe, &d_mn).is_err());
    }

    #[test]
    fn unique_capture_weight_matches_known_first_forbidden_form() {
        assert!((unique_capture_weight(0, 1, 0.3) - 1.0).abs() < 1e-14);
        assert!((unique_capture_weight(1, 1, 0.3) - 0.09).abs() < 1e-14);
        assert!((unique_capture_weight(1, 2, 0.3) - 9.0).abs() < 1e-12);
        assert!((unique_capture_weight(2, 2, 0.3) - 9.0 * 10.0 / 3.0 * 0.09).abs() < 1e-12);
    }

    #[test]
    fn unique_forbidden_capture_matches_evaluations() {
        let unique_ec = |z: u8, a: u16, order: u8, q_ec_star_kev: f64, r_fm: f64| {
            let input = EcTransitionInput {
                z_parent: AtomicNumber::new(z).expect("zp"),
                z_daughter: AtomicNumber::new(z - 1).expect("zd"),
                mass_number: MassNumber::new(a).expect("a"),
                transition_class: TransitionClass::UniqueForbidden(order),
                q_ec_star_kev,
                nuclear_radius_fm: r_fm,
                half_life_sec: None,
                intensity_percent: None,
            };
            let (parent, daughter) = (make_moliere(z, r_fm), make_moliere(z - 1, r_fm));
            compute_ec_branch(&input, &parent, &daughter).expect("unique ec")
        };

        // 40K (1U) to the 1460.85 keV level. ENSDF: P_K = 0.7609, P_L = 0.2114, P_M+ = 0.0277
        let k40 = unique_ec(19, 40, 1, 1504.4 - 1460.851, 4.45);
        assert!((k40.p_k - 0.7609).abs() < 0.01, "40K P_K={}", k40.p_k);
        assert!((k40.p_l - 0.2114).abs() < 0.01, "40K P_L={}", k40.p_l);
        assert!(k40.p_l3 > k40.p_l2);

        // 26Al (2U) to the 1808.7 keV level. ENSDF: EC/beta+ = 15.51 / 81.73 = 0.190
        let al26 = unique_ec(13, 26, 2, 4004.4 - 1808.7, 3.9);
        let ratio = al26.ec_to_beta_plus_ratio.expect("ec/beta+");
        assert!((ratio - 0.190).abs() < 0.01, "26Al EC/beta+={ratio}");
    }
}
