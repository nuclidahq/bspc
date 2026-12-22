#!/usr/bin/env python3
"""Minimal `bspc` example: compute beta and neutrino spectra with uncertainty propagation.

Download the example data first: `python tools/harvest_benchmarks.py`.

Usage:
    python examples/basic_spectrum.py
    python examples/basic_spectrum.py benchmarks/golden/ensdf/Sr-90.ens
"""

from __future__ import annotations

import sys
from pathlib import Path

import bspc
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENSDF = REPO_ROOT / "benchmarks" / "golden" / "ensdf" / "Ni-63.ens"
REFERENCE_CSV = REPO_ROOT / "benchmarks" / "golden" / "ground_states_ame_am2013.csv"


def main() -> None:
    ensdf_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ENSDF
    datasets = bspc.DecayDataset.from_ensdf_file(str(ensdf_path))
    dataset = datasets[0]

    engine = bspc.SpectrumEngine(
        bspc.PhysicsConfig.standard_dirac(),
        reference_csv_path=str(REFERENCE_CSV),
    )

    # Probe branch endpoints so the energy grid adapts to any nuclide
    probe = engine.compute(dataset, bspc.EnergyGrid.linear_kev(0.0, 1.0, 2))
    max_endpoint_kev = max(b.endpoint_kev for b in probe.branches)
    grid = bspc.EnergyGrid.linear_kev(0.0, max_endpoint_kev * 1.02, 501)

    res = engine.compute(dataset, grid)
    unc = engine.compute_with_uncertainty(dataset, grid, n_samples=0)

    beta_norm = float(np.trapezoid(res.total_beta_pdf, res.energy_kev))
    nu_norm = float(np.trapezoid(res.total_neutrino_pdf, res.energy_kev))

    print(f"Dataset:  {dataset.dsid} ({dataset.parent} -> {dataset.daughter})")
    print(f"<E_beta>: {res.mean_energy_kev:.4f} +/- {unc.mean_energy_sigma_kev:.4f} keV")
    print(
        f"<E_nu>:   {res.neutrino_mean_energy_kev:.4f} "
        f"+/- {unc.neutrino_mean_energy_sigma_kev:.4f} keV"
    )
    print(f"PDF integrals: beta={beta_norm:.6f}, neutrino={nu_norm:.6f}")


if __name__ == "__main__":
    main()
