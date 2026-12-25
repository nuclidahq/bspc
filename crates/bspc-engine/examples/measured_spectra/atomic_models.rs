//! The atomic models that are compared with the measured spectra.

use std::sync::Arc;

use bspc_engine::{ExchangeKind, LeptonSolverKind, PhysicsConfig, RadiativeKind, SpectrumEngine};
use bspc_ensdf::ReferenceTable;

/// One choice of the atomic model.
pub struct AtomicModel {
    pub name: &'static str,
    solver: LeptonSolverKind,
    exchange: ExchangeKind,
}

/// The atomic models that are compared with each measured spectrum.
pub const MODELS: [AtomicModel; 5] = [
    AtomicModel {
        name: "DHFS, no exchange",
        solver: LeptonSolverKind::DiracDhfs,
        exchange: ExchangeKind::None,
    },
    AtomicModel {
        name: "Molière, Mougeot exchange (`standard_dirac`)",
        solver: LeptonSolverKind::DiracMoliere,
        exchange: ExchangeKind::Mougeot,
    },
    AtomicModel {
        name: "Molière, Löwdin exchange (`high_precision`)",
        solver: LeptonSolverKind::DiracFermi2p,
        exchange: ExchangeKind::Lowdin,
    },
    AtomicModel {
        name: "DHFS, Mougeot exchange",
        solver: LeptonSolverKind::DiracDhfs,
        exchange: ExchangeKind::Mougeot,
    },
    AtomicModel {
        name: "DHFS, Löwdin exchange (`dhfs`)",
        solver: LeptonSolverKind::DiracDhfs,
        exchange: ExchangeKind::Lowdin,
    },
];

/// Position in [`MODELS`] of the model without the exchange correction.
pub const MODEL_WITHOUT_EXCHANGE: usize = 0;
/// Position in [`MODELS`] of the model that must stay within the limits.
pub const CHECKED_MODEL: usize = 3;

impl AtomicModel {
    pub fn engine(&self, radii: &Arc<ReferenceTable>) -> SpectrumEngine {
        self.engine_with_exchange(self.exchange, radii)
    }

    pub fn engine_without_exchange(&self, radii: &Arc<ReferenceTable>) -> SpectrumEngine {
        self.engine_with_exchange(ExchangeKind::None, radii)
    }

    fn engine_with_exchange(
        &self,
        atomic_exchange: ExchangeKind,
        radii: &Arc<ReferenceTable>,
    ) -> SpectrumEngine {
        SpectrumEngine::new(PhysicsConfig {
            lepton_solver: self.solver,
            atomic_exchange,
            // A calorimeter also absorbs the photons, so this correction does not apply.
            radiative: RadiativeKind::None,
            ..PhysicsConfig::standard_dirac()
        })
        .with_reference_table(Arc::clone(radii))
    }
}
