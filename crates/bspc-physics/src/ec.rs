//! Relativistic Electron Capture (EC) shell probabilities and $EC/\beta^+$ ratios.
//!
//! Computes $P_K, P_{L_1}, P_{L_2}, P_{L_3}, P_M, P_{N+}$ with Bahcall (1963) / Vatai (1970)
//! atomic exchange and overlap factors $B_x$ from numerical bound radial Dirac wavefunctions.

use std::f64::consts::PI;

use bspc_atomic::{
    BoundWavefunction, RadialPotential, electronic_configuration, solve_bound_dirac,
};
use bspc_types::constants::{ELECTRON_MASS_KEV, fm_to_natural, kev_to_total_w};
use bspc_types::{AtomicNumber, DecayMode, EnergyGrid, MassNumber, TransitionClass};

use crate::binding_energies::experimental_binding_energy_kev;
use crate::corrections::{NoRadiative, NoScreening};
use crate::error::PhysicsError;
use crate::exchange::{NoExchange, bound_overlap};
use crate::numerical_dirac::{TabulatedDiracFermiModel, TabulatedDiracShapeModel};
use crate::spectrum::{AnalyticalModels, BetaTransitionInput, compute_beta_branch};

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
    /// Squared bound radial wavefunction amplitude $\beta_x^2$ at $R_{\text{nuc}}$.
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
        -1 => "1",
        1 => "2",
        _ => "3",
    };
    format!("{shell_letter}{sub}")
}

/// Solve parent and daughter orbitals for a given relativistic quantum number $\kappa$
/// and compute the overlap matrix $O_{m,n} = \langle \psi'_{m\kappa} | \psi_{n\kappa} \rangle$.
fn solve_channel_overlaps(
    cfg: &[bspc_atomic::SubshellOccupation],
    parent_pot: &dyn RadialPotential,
    daughter_pot: &dyn RadialPotential,
    kappa: i32,
) -> (Vec<(BoundWavefunction, u8)>, Vec<Vec<f64>>) {
    let mut parent_orbs: Vec<(BoundWavefunction, u8)> = Vec::new();
    let mut daughter_orbs: Vec<BoundWavefunction> = Vec::new();
    for sub in cfg {
        if sub.kappa == kappa {
            parent_orbs.push((
                solve_bound_dirac(parent_pot, sub.n, kappa).expect("valid parent orbital"),
                sub.electrons,
            ));
            daughter_orbs.push(
                solve_bound_dirac(daughter_pot, sub.n, kappa).expect("valid daughter orbital"),
            );
        }
    }
    let n_ch = parent_orbs.len();
    let mut overlap = vec![vec![0.0; n_ch]; n_ch];
    for i in 0..n_ch {
        for j in 0..n_ch {
            overlap[i][j] = bound_overlap(&daughter_orbs[i], &parent_orbs[j].0);
        }
    }
    (parent_orbs, overlap)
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

/// Compute the Vatai (1970) / Bambynek (1977) exchange-and-overlap factor $B_{n\kappa}$
/// for an $s_{1/2}$ (`use_p = true`) or $p_{1/2}$ (`use_p = false`) subshell using
/// final-state closure completeness without artificial clamping.
fn vatai_channel_exchange(
    parent_orbs: &[(BoundWavefunction, u8)],
    overlap: &[Vec<f64>],
    idx: usize,
    use_p: bool,
) -> f64 {
    let wf_i = if use_p {
        parent_orbs[idx].0.p_at_r_nuc
    } else {
        parent_orbs[idx].0.q_at_r_nuc
    };
    let mut ex_amp = 1.0;
    for (m, (m_wf, _)) in parent_orbs.iter().enumerate() {
        if m != idx {
            let wf_m = if use_p {
                m_wf.p_at_r_nuc
            } else {
                m_wf.q_at_r_nuc
            };
            ex_amp -= (overlap[m][idx] / overlap[m][m]) * (wf_m / wf_i);
        }
    }
    ex_amp * ex_amp
}

/// Resolve the parent bound wavefunction and Vatai exchange-and-overlap factor $B_x$
/// for a subshell `(n, kappa)`.
fn resolve_shell_wf_and_bx(
    n: u8,
    kappa: i32,
    s_parent: &[(BoundWavefunction, u8)],
    s_overlap: &[Vec<f64>],
    p_parent: &[(BoundWavefunction, u8)],
    p_overlap: &[Vec<f64>],
    parent_pot: &dyn RadialPotential,
) -> (BoundWavefunction, f64) {
    match kappa {
        -1 => {
            let idx = s_parent
                .iter()
                .position(|(w, _)| w.n == n)
                .expect("s1/2 orbital solved");
            (
                s_parent[idx].0.clone(),
                vatai_channel_exchange(s_parent, s_overlap, idx, true),
            )
        }
        1 => {
            let idx = p_parent
                .iter()
                .position(|(w, _)| w.n == n)
                .expect("p1/2 orbital solved");
            (
                p_parent[idx].0.clone(),
                vatai_channel_exchange(p_parent, p_overlap, idx, false),
            )
        }
        _ => (
            solve_bound_dirac(parent_pot, n, kappa).expect("valid p3/2 orbital"),
            1.0,
        ),
    }
}

/// Compute Electron Capture shell probabilities $P_K, P_{L_{1..3}}, P_M, P_{N+}$ and optional
/// $EC/\beta^+$ ratio using numerical bound Dirac wavefunctions in `parent_pot` and `daughter_pot`.
pub fn compute_ec_branch(
    input: &EcTransitionInput,
    parent_pot: &dyn RadialPotential,
    daughter_pot: &dyn RadialPotential,
) -> Result<EcBranchResult, PhysicsError> {
    if !input.q_ec_star_kev.is_finite() || input.q_ec_star_kev <= 0.0 {
        return Err(PhysicsError::InvalidEndpoint(format!(
            "{}",
            input.q_ec_star_kev
        )));
    }

    let r_nat = fm_to_natural(input.nuclear_radius_fm);
    let include_p32 = matches!(input.transition_class, TransitionClass::UniqueForbidden(1));
    let cfg = electronic_configuration(input.z_parent);
    let (s_parent, s_overlap) = solve_channel_overlaps(&cfg, parent_pot, daughter_pot, -1);
    let (p_parent, p_overlap) = solve_channel_overlaps(&cfg, parent_pot, daughter_pot, 1);

    let mut shells = Vec::new();
    for sub in &cfg {
        let allowed_kappa = sub.kappa == -1 || sub.kappa == 1 || (include_p32 && sub.kappa == -2);
        if !allowed_kappa {
            continue;
        }
        let (wf, bx) = resolve_shell_wf_and_bx(
            sub.n, sub.kappa, &s_parent, &s_overlap, &p_parent, &p_overlap, parent_pot,
        );

        let binding_kev = experimental_binding_energy_kev(input.z_daughter, sub.n, sub.kappa)
            .unwrap_or((1.0 - wf.energy_w) * ELECTRON_MASS_KEV);
        let e_nu_kev = input.q_ec_star_kev - binding_kev;
        if e_nu_kev <= 0.0 {
            continue;
        }
        let q_x = e_nu_kev / ELECTRON_MASS_KEV;
        let beta_x_sq = match sub.kappa {
            -1 | -2 => (wf.p_at_r_nuc / r_nat).powi(2),
            _ => (wf.q_at_r_nuc / r_nat).powi(2),
        };
        let shape_weight = if include_p32 {
            if sub.kappa == -2 {
                9.0 / (r_nat * r_nat)
            } else {
                q_x * q_x
            }
        } else {
            1.0
        };
        let n_x = f64::from(sub.electrons) / 2.0;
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
    let w0 = kev_to_total_w(e0_bp_kev);
    let fermi = TabulatedDiracFermiModel::build(
        daughter_pot,
        DecayMode::BetaPlus,
        w0,
        16,
        "Dirac (EC/beta+ comparison)",
    )
    .expect("e0_bp_kev > 0 and mode == BetaPlus");
    let screening = NoScreening;
    let exchange = NoExchange;
    let radiative = NoRadiative;
    let shape = TabulatedDiracShapeModel::build(
        daughter_pot,
        DecayMode::BetaPlus,
        input.transition_class,
        w0,
        12,
    )
    .expect("e0_bp_kev > 0 and mode == BetaPlus");
    let models = AnalyticalModels {
        fermi: &fermi,
        screening: &screening,
        exchange: &exchange,
        radiative: &radiative,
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
        allowed_channel: crate::corrections::RecoilChannel::GamowTeller,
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
    fn fe55_and_na22_and_unique_ec_match_ddep_benchmarks() {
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

        // Unique 1st-forbidden EC activates L3 (kappa = -2)
        let u1_in = EcTransitionInput {
            transition_class: TransitionClass::UniqueForbidden(1),
            ..fe55_in
        };
        let u1 = compute_ec_branch(&u1_in, &p_fe, &d_mn).expect("u1");
        assert!(u1.p_l3 > 0.0);

        // Cover shell_label across all principal shells
        assert_eq!(shell_label(4, -1), "N1");
        assert_eq!(shell_label(5, 1), "O2");
        assert_eq!(shell_label(6, -2), "P3");
        assert_eq!(shell_label(7, -1), "Q1");

        // Error handling: non-positive Q_EC* and Q_EC* below all binding energies
        let bad_q = EcTransitionInput {
            q_ec_star_kev: -1.0,
            ..u1_in
        };
        assert!(compute_ec_branch(&bad_q, &p_fe, &d_mn).is_err());

        let tiny_q = EcTransitionInput {
            q_ec_star_kev: 1.0e-5,
            ..bad_q
        };
        assert!(compute_ec_branch(&tiny_q, &p_fe, &d_mn).is_err());
    }
}
