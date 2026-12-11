"""bspc: Production-grade ENSDF beta-decay and electron-capture spectrum library."""

from bspc._bspc import (
    BranchResult,
    DecayDataset,
    DecayResult,
    EcBranchResult,
    EnergyGrid,
    PhysicsConfig,
    SpectrumEngine,
    UncertaintyResult,
    version,
)

__all__ = [
    "BranchResult",
    "DecayDataset",
    "DecayResult",
    "EcBranchResult",
    "EnergyGrid",
    "PhysicsConfig",
    "SpectrumEngine",
    "UncertaintyResult",
    "__version__",
    "version",
]
__version__: str = version()
