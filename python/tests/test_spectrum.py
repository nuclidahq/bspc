"""End-to-end Python tests for bspc ENSDF parsing, Dirac/exchange spectra, EC, and NumPy interop."""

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
    assert 0.09 < b.atomic_excitation_kev < 0.12
    assert abs(b.intensity_percent - 100.0) < 0.1
    assert b.log_ft is not None
    assert b.beta_pdf.shape == (561,)
    assert b.neutrino_pdf.shape == (561,)
    assert res.ec_branches == []


def test_dirac_presets_and_electron_capture() -> None:
    """Verify standard_dirac, high_precision, and Electron Capture via Python bindings."""
    ni63 = bspc.DecayDataset.from_ensdf_file(str(GOLDEN_DIR / "ensdf" / "Ni-63.ens"))[0]
    grid_ni = bspc.EnergyGrid.linear_kev(0.0, 70.0, 141)
    dirac_engine = bspc.SpectrumEngine(bspc.PhysicsConfig.standard_dirac())
    ni_res = dirac_engine.compute(ni63, grid_ni)
    # The evaluated mean has no exchange and no atomic overlap: both make the mean lower.
    assert 0.0 < 17.44 - ni_res.mean_energy_kev < 0.6

    h3 = bspc.DecayDataset.from_ensdf_file(str(GOLDEN_DIR / "ensdf" / "H-3.ens"))[0]
    grid_h3 = bspc.EnergyGrid.linear_kev(0.0, 19.0, 96)
    hp_engine = bspc.SpectrumEngine(bspc.PhysicsConfig.high_precision())
    h3_res = hp_engine.compute(h3, grid_h3)
    assert abs(h3_res.mean_energy_kev - 5.682) < 0.15

    dhfs_engine = bspc.SpectrumEngine(bspc.PhysicsConfig.dhfs())
    h3_dhfs = dhfs_engine.compute(h3, grid_h3)
    assert abs(h3_dhfs.mean_energy_kev - 5.682) < 0.15

    fe55 = bspc.DecayDataset.from_ensdf_file(str(GOLDEN_DIR / "ensdf" / "Fe-55.ens"))[0]
    fe_res = dirac_engine.compute(fe55, grid_ni)
    assert len(fe_res.ec_branches) >= 1
    gs = max(fe_res.ec_branches, key=lambda br: br.intensity_percent)
    assert abs(gs.p_k - 0.8804) < 0.02
    assert abs(gs.p_l - 0.1024) < 0.02
    assert gs.p_m > 0.0
    assert gs.p_n_plus >= 0.0
    assert gs.q_ec_star_kev > 200.0
    assert gs.ec_to_beta_plus_ratio is None
    assert gs.log_ft is not None


def test_bare_fermi_and_error_handling() -> None:
    """Verify bare_fermi preset, EnergyGrid.from_list, and ValueError propagation."""
    grid = bspc.EnergyGrid.from_list([0.0, 100.0, 200.0])
    assert len(grid) == 3

    with pytest.raises(ValueError):
        bspc.EnergyGrid.linear_kev(10.0, 5.0, 10)

    with pytest.raises(ValueError):
        bspc.DecayDataset.from_ensdf_file("/nonexistent/file.ens")

    engine = bspc.SpectrumEngine(bspc.PhysicsConfig.bare_fermi())
    empty_ec = (
        " 55MN    55FE EC DECAY (2.75614 Y)                                              \n"
        " 55FE  P 0.0         3/2-              2.75614 Y 41                             \n"
        " 55MN  N 1.0         1.0       1         1.0                                    \n"
        " 55MN  L 0           5/2-               STABLE                                  \n"
        " 55MN  E                       100       5.988                                  \n"
    )
    ds = bspc.DecayDataset.parse_all(empty_ec)[0]
    with pytest.raises(ValueError):
        engine.compute(ds, grid)


def test_non_unique_and_uncertainty_propagation() -> None:
    """Verify non-unique 210Bi shape factor and linear/MC uncertainty propagation."""
    bi210 = bspc.DecayDataset.from_ensdf_file(str(GOLDEN_DIR / "ensdf" / "Bi-210.ens"))[0]
    grid = bspc.EnergyGrid.linear_kev(0.0, 1200.0, 121)
    engine = bspc.SpectrumEngine(bspc.PhysicsConfig.analytical())

    lin = engine.compute_with_uncertainty(bi210, grid)
    assert lin.method == "linear"
    assert lin.samples == 0
    assert abs(lin.mean_energy_kev - 317.0) < 10.0
    assert lin.mean_energy_sigma_kev > 0.0
    assert lin.neutrino_mean_energy_sigma_kev > 0.0
    assert lin.total_beta_pdf_1sigma.shape == (121,)
    assert abs(lin.nominal.mean_energy_kev - lin.mean_energy_kev) < 1e-12

    mc = engine.compute_with_uncertainty(bi210, grid, n_samples=20, seed=7)
    assert mc.seed == 7
    assert lin.seed is None
    mc_again = engine.compute_with_uncertainty(bi210, grid, n_samples=20, seed=7)
    assert mc_again.mean_energy_sigma_kev == mc.mean_energy_sigma_kev
    mc_rand = engine.compute_with_uncertainty(bi210, grid, n_samples=5)
    assert isinstance(mc_rand.seed, int)
    mc_replay = engine.compute_with_uncertainty(bi210, grid, n_samples=5, seed=mc_rand.seed)
    assert mc_replay.mean_energy_sigma_kev == mc_rand.mean_energy_sigma_kev
    assert mc.method == "monte_carlo"
    assert mc.samples == 20
    assert mc.mean_energy_sigma_kev > 0.0
    assert mc.total_beta_pdf_1sigma.shape == (121,)


def test_internal_bremsstrahlung_relaxation_and_custom_nme() -> None:
    """Verify IB photon spectrum, EC X-ray/Auger relaxation, and custom JSON NME loading."""
    p32 = bspc.DecayDataset.from_ensdf_file(str(GOLDEN_DIR / "ensdf" / "P-32.ens"))[0]
    grid = bspc.EnergyGrid.linear_kev(0.0, 1720.0, 173)
    engine = bspc.SpectrumEngine(bspc.PhysicsConfig.analytical())
    res = engine.compute(p32, grid)
    ib = res.internal_bremsstrahlung(grid)
    assert ib.photon_energy_kev.shape == (173,)
    assert ib.dn_dk_per_kev.shape == (173,)
    assert ib.total_energy_kev > 0.5

    fe55 = bspc.DecayDataset.from_ensdf_file(str(GOLDEN_DIR / "ensdf" / "Fe-55.ens"))[0]
    fe_res = bspc.SpectrumEngine(bspc.PhysicsConfig.standard_dirac()).compute(fe55, grid)
    rel = fe_res.ec_branches[0].relaxation(25)
    assert rel.z_daughter == 25
    assert abs(rel.omega_k - 0.319) < 0.015
    assert abs(rel.k_xray_per_ec - 0.281) < 0.02
    assert abs(rel.k_alpha_per_ec + rel.k_beta_per_ec - rel.k_xray_per_ec) < 1e-12
    assert rel.k_auger_per_ec > 0.5
    assert rel.l_auger_per_ec > 0.5

    # Custom JSON NME table loading
    custom_json = '{"entries": []}'
    custom_engine = bspc.SpectrumEngine(bspc.PhysicsConfig.analytical(), nme_json=custom_json)
    assert custom_engine.compute(p32, grid).mean_energy_kev > 680.0
