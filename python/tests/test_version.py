"""Smoke tests for the compiled bspc Python package."""

import bspc


def test_version_matches_rust_engine() -> None:
    """Verify Python __version__ matches the compiled Rust extension version."""
    assert isinstance(bspc.__version__, str)
    assert bspc.__version__ == bspc.version()
    assert len(bspc.__version__) > 0
