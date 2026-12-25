"""Figures that use the Python module of the program."""

from pathlib import Path

import bspc
import numpy as np
from style import AQUA, BLUE, ORANGE, figure, legend_above, nuclide, panel_title

DASHED = (0, (5, 2))
# Any fixed number gives reproducible samples.
MONTE_CARLO_SEED = 20_251
MONTE_CARLO_SAMPLES = 1000


class Program:
    """The program with evaluated decay data and measured charge radii."""

    def __init__(self, golden: Path):
        self.ensdf = golden / "ensdf"
        radii = str(golden / "ground_states_ame_am2013.csv")
        self.engine = bspc.SpectrumEngine(bspc.PhysicsConfig.standard_dirac(), radii)
        # Closed formulas, for calculations with many samples
        self.fast_engine = bspc.SpectrumEngine(bspc.PhysicsConfig.analytical(), radii)

    def dataset(self, name):
        return bspc.DecayDataset.from_ensdf_file(str(self.ensdf / f"{name}.ens"))[0]

    def spectrum(self, name, highest_kev, points=600):
        grid = bspc.EnergyGrid.linear_kev(0.0, highest_kev, points)
        return self.engine.compute(self.dataset(name), grid)


def neutrino_spectra(program):
    fig, axes = figure(1, 3, height=2.4)
    for ax, (name, highest) in zip(
        axes, (("Sr-90", 560), ("Cs-137", 1200), ("I-131", 820)), strict=False
    ):
        result = program.spectrum(name, highest)
        ax.plot(result.energy_kev, 1e3 * result.total_beta_pdf, color=BLUE, label="Electron")
        ax.plot(
            result.energy_kev,
            1e3 * result.total_neutrino_pdf,
            color=ORANGE,
            linestyle=DASHED,
            label="Antineutrino",
        )
        ax.set_ylim(0)
        panel_title(ax, nuclide(name))
        ax.set_xlabel("Energy (keV)")
    axes[0].set_ylabel(r"Density (MeV$^{-1}$)")
    legend_above(fig, axes[0], 2)
    return fig


def uncertainty(program):
    fig, axes = figure(1, 2, height=2.6)
    for ax, (name, highest) in zip(axes, (("Ni-63", 66), ("I-131", 800)), strict=False):
        dataset = program.dataset(name)
        grid = bspc.EnergyGrid.linear_kev(0.5, highest, 200)
        linear = program.fast_engine.compute_with_uncertainty(dataset, grid)
        sampled = program.fast_engine.compute_with_uncertainty(
            dataset, grid, MONTE_CARLO_SAMPLES, MONTE_CARLO_SEED
        )
        for result, label, colour, dash in (
            (linear, "Linear propagation", BLUE, "-"),
            (sampled, "Monte Carlo", ORANGE, DASHED),
        ):
            density = np.array(result.nominal.total_beta_pdf)
            inside = density > 0
            percent = 100 * np.array(result.total_beta_pdf_1sigma)[inside] / density[inside]
            ax.semilogy(
                np.array(result.nominal.energy_kev)[inside],
                percent,
                color=colour,
                linestyle=dash,
                label=label,
            )
        panel_title(ax, nuclide(name))
        ax.set_xlabel("Kinetic energy (keV)")
    axes[0].set_ylabel(r"Standard uncertainty (\%)")
    legend_above(fig, axes[0], 2)
    return fig


def internal_bremsstrahlung(program):
    fig, ax = figure(height=2.5, width=0.72)
    totals = {}
    for (name, highest), colour in zip(
        (("P-32", 1710), ("Y-90", 2279), ("Ni-63", 66)), (BLUE, ORANGE, AQUA), strict=False
    ):
        photons = bspc.EnergyGrid.linear_kev(1.0, highest, 400)
        result = program.spectrum(name, highest).internal_bremsstrahlung(photons)
        ax.loglog(result.photon_energy_kev, result.dn_dk_per_kev, color=colour, label=nuclide(name))
        totals[name] = (result.total_photons, result.total_energy_kev)
    ax.set_ylim(1e-12, 1e-2)
    ax.set_xlabel("Photon energy (keV)")
    ax.set_ylabel(r"Photons per decay and keV")
    ax.legend()
    return fig, totals
