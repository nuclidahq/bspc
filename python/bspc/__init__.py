"""bspc: Production-grade ENSDF beta-decay and electron-capture spectrum library."""

from bspc._bspc import version

__all__ = ["__version__", "version"]
__version__: str = version()
