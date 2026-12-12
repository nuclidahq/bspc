"""bspc: Production-grade ENSDF beta-decay and electron-capture spectrum library."""

from bspc._bspc import (
    AtomicRelaxationResult,
    BranchResult,
    DecayDataset,
    DecayResult,
    EcBranchResult,
    EnergyGrid,
    InternalBremsstrahlungResult,
    PhysicsConfig,
    SpectrumEngine,
    UncertaintyResult,
    version,
)

__all__ = [
    "AtomicRelaxationResult",
    "BranchResult",
    "DecayDataset",
    "DecayResult",
    "EcBranchResult",
    "EnergyGrid",
    "InternalBremsstrahlungResult",
    "PhysicsConfig",
    "SpectrumEngine",
    "UncertaintyResult",
    "__version__",
    "version",
]
__version__: str = version()
