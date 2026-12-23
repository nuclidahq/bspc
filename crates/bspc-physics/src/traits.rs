//! Fine-grained SOLID physics model traits (Open/Closed & Dependency Inversion).

use bspc_types::{AtomicNumber, DecayMode, MassNumber, TransitionClass};

/// Physical context passed to shape-factor evaluators for a single beta transition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransitionContext {
    /// Daughter atomic number $Z_d$.
    pub z_daughter: AtomicNumber,
    /// Mass number $A$.
    pub mass_number: MassNumber,
    /// Decay mode (`BetaMinus` or `BetaPlus`).
    pub mode: DecayMode,
    /// Transition forbiddenness classification.
    pub transition_class: TransitionClass,
    /// Endpoint total relativistic energy $W_0 = E_0 / (m_e c^2) + 1$.
    pub w0: f64,
    /// Nuclear charge radius $R$ in natural relativistic units ($\lambdabar_C = 1$).
    pub nuclear_radius_nat: f64,
}

/// Evaluates the combined Fermi function and finite nuclear size factor $F_0(Z, W) L_0(Z, W)$.
pub trait FermiFunctionModel: Send + Sync {
    /// Evaluate $F_0 L_0$ at relativistic total energy $W > 1$.
    fn evaluate(
        &self,
        z_daughter: AtomicNumber,
        mode: DecayMode,
        nuclear_radius_nat: f64,
        w: f64,
    ) -> f64;

    /// Human-readable model name for provenance tracking.
    fn name(&self) -> &'static str;
}

/// Evaluates the atomic screening correction factor $S_{\text{scr}}(Z, W)$.
pub trait ScreeningModel: Send + Sync {
    /// Evaluate the multiplicative screening correction at total energy $W > 1$.
    fn evaluate(
        &self,
        z_daughter: AtomicNumber,
        mode: DecayMode,
        nuclear_radius_nat: f64,
        w: f64,
    ) -> f64;

    /// Human-readable model name for provenance tracking.
    fn name(&self) -> &'static str;
}

/// Evaluates the radiative correction factor $1 + \delta_R(Z, W, W_0)$.
pub trait RadiativeModel: Send + Sync {
    /// Evaluate the multiplicative radiative correction at total energy $W \in (1, W_0)$.
    fn evaluate(&self, z_daughter: AtomicNumber, mode: DecayMode, w: f64, w0: f64) -> f64;

    /// Human-readable model name for provenance tracking.
    fn name(&self) -> &'static str;
}

/// Evaluates the nuclear shape factor $C(W)$ for allowed, unique, or non-unique transitions.
pub trait ShapeFactorModel: Send + Sync {
    /// Evaluate $C(W)$ at total energy $W \in (1, W_0)$.
    fn evaluate(&self, ctx: &TransitionContext, w: f64) -> f64;

    /// Evaluate $C(W)$ with the atomic exchange correction included.
    ///
    /// The default multiplies $C(W)$ by the $k = 1$ correction. A model that knows its partial
    /// waves applies $1 + \eta_k$ to each term.
    fn evaluate_with_exchange(
        &self,
        ctx: &TransitionContext,
        w: f64,
        exchange: &dyn ExchangeModel,
    ) -> f64 {
        self.evaluate(ctx, w) * exchange.evaluate(w)
    }

    /// Human-readable description of the shape factor used.
    fn describe(&self, transition_class: TransitionClass) -> String;
}

/// Evaluates the atomic exchange correction factor $1 + \eta_T(W)$ for $\beta^-$ decay.
pub trait ExchangeModel: Send + Sync {
    /// Evaluate $1 + \eta_T(W)$ for electrons with $|\kappa| = 1$ at total energy $W > 1$.
    fn evaluate(&self, w: f64) -> f64;

    /// Evaluate $1 + \eta_k(W)$ for electrons with $|\kappa| = k$ (`k = 1` is [`Self::evaluate`]).
    fn evaluate_partial(&self, w: f64, k: u32) -> f64;

    /// Human-readable model name for provenance tracking.
    fn name(&self) -> &'static str;
}
