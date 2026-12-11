"""End-to-end Python tests for bspc ENSDF parsing, analytical spectra, and NumPy interop."""

from pathlib import Path

import bspc
import numpy as np
import pytest

GOLDEN_DIR = Path(__file__).resolve().parent.parent.parent / "benchmarks" / "golden"


def test_sr90_spectrum_and_numpy_arrays() -> None:
    """Verify Sr-90 1st unique forbidden beta spectrum via Python API and NumPy."""
    datasets = bspc.DecayDataset.from_ensdf_file(str(GOLDEN_DIR / "ensdf" / "Sr-90.ens"))
    assert len(datasets) == 1
    ds = datasets[0]
    assert ds.parent == "90Sr"
    assert ds.daughter == "90Y"
    assert "90SR" in ds.dsid

    grid = bspc.EnergyGrid.linear_kev(0.0, 560.0, 561)
    assert len(grid) == 561
    assert isinstance(grid.as_kev(), np.ndarray)

    engine = bspc.SpectrumEngine(
        bspc.PhysicsConfig.analytical(),
        reference_csv_path=str(GOLDEN_DIR / "ground_states_ame_am2013.csv"),
    )
    res = engine.compute(ds, grid)

    assert abs(res.mean_energy_kev - 195.7) < 3.0
    assert abs(res.neutrino_mean_energy_kev - (545.9 - res.mean_energy_kev)) < 1.0
    assert res.total_beta_pdf.shape == (561,)
    assert res.total_neutrino_pdf.shape == (561,)

    area = float(np.trapezoid(res.total_beta_pdf, res.energy_kev))
    assert abs(area - 1.0) < 1e-2

    branches = res.branches
    assert len(branches) == 1
    b = branches[0]
    assert b.mode == "BetaMinus"
    assert b.transition_class == "1U"
    assert abs(b.endpoint_kev - 545.9) < 0.1
    assert abs(b.intensity_percent - 100.0) < 0.1
    assert b.log_ft is not None
    assert b.beta_pdf.shape == (561,)
    assert b.neutrino_pdf.shape == (561,)


def test_bare_fermi_and_error_handling() -> None:
    """Verify bare_fermi preset, EnergyGrid.from_list, and ValueError propagation."""
    grid = bspc.EnergyGrid.from_list([0.0, 100.0, 200.0])
    assert len(grid) == 3

    with pytest.raises(ValueError):
        bspc.EnergyGrid.linear_kev(10.0, 5.0, 10)

    with pytest.raises(ValueError):
        bspc.DecayDataset.from_ensdf_file("/nonexistent/file.ens")

    engine = bspc.SpectrumEngine(bspc.PhysicsConfig.bare_fermi())
    fe55 = bspc.DecayDataset.from_ensdf_file(str(GOLDEN_DIR / "ensdf" / "Fe-55.ens"))[0]
    with pytest.raises(ValueError):
        engine.compute(fe55, grid)
