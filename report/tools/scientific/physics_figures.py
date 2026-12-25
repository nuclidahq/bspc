"""Figures of the physics models and of the numerical methods."""

import numpy as np
from style import (
    AQUA,
    BLUE,
    BLUE_RAMP,
    ORANGE,
    SOFT_INK,
    YELLOW,
    figure,
    legend_above,
    nuclide,
    panel_title,
    reference_line,
)

DASHED, DOTTED, DASH_DOT = (0, (5, 2)), (0, (1.2, 1.5)), (0, (6, 2, 1.2, 2))
ENERGY_LABEL = "Kinetic energy (keV)"


def allowed_weight(energy_kev, endpoint_kev):
    """Allowed spectrum without corrections, used only as a weight for averages."""
    w = 1 + energy_kev / 511.0
    return np.sqrt(w * w - 1) * w * (endpoint_kev - energy_kev) ** 2


def shape_change(entry, factor):
    """Change (percent) of the normalized spectrum that a factor (in percent) causes."""
    energy, change = np.array(entry["energy_kev"]), 1 + np.array(entry[factor]) / 100
    weight = allowed_weight(energy, entry["endpoint_kev"])
    mean = np.trapezoid(change * weight, energy) / np.trapezoid(weight, energy)
    return energy, 100 * (change / mean - 1)


def corrections(data):
    large = [
        ("exchange", "Atomic exchange", BLUE, "-"),
        ("screening", "Atomic screening", ORANGE, DASHED),
        ("finite_size", "Finite nucleus", AQUA, DASH_DOT),
        ("radiative", "Radiative", YELLOW, DOTTED),
    ]
    small = [
        ("atomic_overlap", "Atomic overlap", BLUE, "-"),
        ("nuclear_volume", "Average over nucleus", ORANGE, DASHED),
        ("weak_magnetism", "Weak magnetism", AQUA, DASH_DOT),
        ("recoil", "Nuclear recoil", YELLOW, DOTTED),
    ]
    signs = {"18F": r"$\beta^+$"}
    fig, axes = figure(2, 4, height=4.4, sharex="col")
    for column, entry in enumerate(data["corrections"]):
        for row, group in enumerate((large, small)):
            ax = axes[row, column]
            for factor, label, colour, dash in group:
                energy, change = shape_change(entry, factor)
                ax.semilogx(energy, change, color=colour, linestyle=dash, label=label)
            ax.set_ylim(*((-6, 14), (-1.1, 0.8))[row])
            ax.set_xlim(0.5, entry["endpoint_kev"])
            if column:
                ax.tick_params(labelleft=False)
        decay_mode = signs.get(entry["decay"], r"$\beta^-$")
        name = f"{nuclide(entry['decay'])} {decay_mode}"
        panel_title(axes[0, column], name)
        axes[1, column].set_xlabel("Energy (keV)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Change of the shape (\%)")
    for row, place in ((0, "outside upper center"), (1, "outside lower center")):
        handles, labels = axes[row, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc=place, ncols=4)
    return fig


def fermi_functions(data):
    fig, axes = figure(1, 2, height=2.7, sharex=True)
    for ax, key, title in zip(
        axes, ("electron", "positron"), (r"$\beta^-$", r"$\beta^+$"), strict=False
    ):
        for entry, colour in zip(data["electron_waves"]["fermi"], BLUE_RAMP, strict=False):
            ax.loglog(entry["energy_kev"], entry[key], color=colour, label=rf"$Z={entry['z']}$")
        reference_line(ax, 1)
        panel_title(ax, title)
        ax.set_xlabel(ENERGY_LABEL)
    axes[0].set_ylabel(r"$F_0L_0$")
    axes[1].set_ylim(1e-3, 3)
    axes[0].legend(ncols=2)
    return fig


def coulomb_ratios(data):
    curves = [
        ("point", "Point nucleus, closed formula", ORANGE, DASHED),
        ("sphere", "Uniform sphere", AQUA, "-"),
        ("screened", "Uniform sphere and electrons of the atom", BLUE, "-"),
    ]
    fig, axes = figure(2, 3, height=4.2, sharex=True)
    for entry in data["electron_waves"]["coulomb_ratios"]:
        row, column = entry["k"] - 2, [20, 40, 83].index(entry["z"])
        ax = axes[row, column]
        for key, label, colour, dash in curves:
            ax.semilogx(entry["energy_kev"], entry[key], color=colour, linestyle=dash, label=label)
        reference_line(ax, 1)
        panel_title(ax, rf"$Z={entry['z']}$, $\lambda_{entry['k']}$")
        ax.set_ylim(0, 3.2)
    for ax in axes[1]:
        ax.set_xlabel(ENERGY_LABEL)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\lambda_k$")
    legend_above(fig, axes[0, 0], 3)
    return fig


def unique_shapes(data):
    names = {1: "first-forbidden", 2: "second-forbidden", 3: "third-forbidden"}
    fig, axes = figure(1, 3, height=2.4)
    for ax, entry in zip(axes, data["electron_waves"]["unique_shapes"], strict=False):
        energy = np.array(entry["energy_kev"])
        for key, label, colour, dash in (
            ("without_coulomb", r"$\lambda_k=1$", ORANGE, DASHED),
            ("with_coulomb", r"$\lambda_k$ from Dirac waves", BLUE, "-"),
        ):
            values = np.array(entry[key])
            ax.plot(energy, values / values.mean(), color=colour, linestyle=dash, label=label)
        panel_title(ax, f"{nuclide(entry['decay'])}, {names[entry['order']]}")
        ax.set_xlabel(ENERGY_LABEL)
        ax.set_ylim(0)
    axes[0].set_ylabel(r"$C(W)$ / mean")
    legend_above(fig, axes[0], 2)
    return fig


def atomic_structure(data):
    fig, axes = figure(1, 2, height=2.9)
    for entry, colour in zip(data["atoms"]["structure"], (AQUA, ORANGE, BLUE), strict=False):
        radius = entry["radius_bohr"]
        for ax, quantity in zip(axes, ("effective_charge", "density_per_bohr"), strict=False):
            ax.semilogx(
                radius, entry[f"{quantity}_dhfs"], color=colour, label=rf"$Z={entry['z']}$, DHFS"
            )
            ax.semilogx(
                radius,
                entry[f"{quantity}_moliere"],
                color=colour,
                linestyle=DASHED,
                linewidth=1.0,
                label=rf"$Z={entry['z']}$, Moli\`ere",
            )
    axes[0].set_ylabel(r"$-rV(r)/\alpha$")
    axes[1].set_ylabel(r"Electrons per $a_0$")
    axes[1].set_xlim(3e-3, 12)
    panel_title(axes[0], "Effective charge")
    panel_title(axes[1], "Radial density of the electrons")
    for ax in axes:
        ax.set_xlabel(r"Radius ($a_0$)")
    legend_above(fig, axes[0], 3)
    return fig


def binding_energies(data):
    shells = [("K", BLUE, "o"), ("L1", ORANGE, "s"), ("M1", AQUA, "^")]
    fig, axes = figure(1, 2, height=2.6, sharey=True)
    for ax, model, title in zip(axes, ("dhfs", "moliere"), ("DHFS", r"Moli\`ere"), strict=False):
        for shell, colour, marker in shells:
            rows = [
                (atom["z"], 100 * (s[model] / s["experiment"] - 1))
                for atom in data["atoms"]["binding"]
                for s in atom["shells"]
                if s["shell"] == shell and atom["z"] >= 18
            ]
            ax.plot(*zip(*rows, strict=False), marker, color=colour, markersize=4, label=shell)
        reference_line(ax, 0)
        panel_title(ax, title)
        ax.set_xlabel("Atomic number")
        ax.set_ylim(-20, 25)
    axes[0].set_ylabel(r"Eigenvalue $-$ experiment (\%)")
    axes[0].legend(ncols=3)
    return fig


def waves(data):
    entry = data["atoms"]["waves"]
    fig, axes = figure(2, 1, height=3.7, sharex=True)
    for orbital, name, colour in zip(
        entry["orbitals"], ("1s", "2s", "3s"), (BLUE, ORANGE, AQUA), strict=False
    ):
        axes[0].plot(orbital["radius_bohr"], orbital["large_component"], color=colour, label=name)
    for wave, colour in zip(entry["electrons"], (BLUE, ORANGE), strict=False):
        axes[1].plot(
            wave["radius_bohr"],
            wave["large_component"],
            color=colour,
            label=rf"{wave['energy_kev']:g} keV",
        )
    panel_title(axes[0], r"Orbitals of the daughter atom, $Z=83$")
    panel_title(axes[1], r"$\beta$ electron, $\kappa=-1$")
    axes[0].set_ylabel(r"$P(r)$ ($a_0^{-1/2}$)")
    axes[1].set_ylabel(r"$P(r)$ / maximum")
    axes[1].set_xlabel(r"Radius ($a_0$)")
    for ax in axes:
        ax.set_xlim(0, 1.0)
        ax.legend(ncols=3, loc="upper right")
    axes[1].set_ylim(-1.1, 1.6)
    return fig


def exchange(data):
    fig, axes = figure(1, 2, height=2.8, sharey=True)
    for wave, ax in enumerate(axes):
        for entry, colour in zip(data["atoms"]["exchange"], BLUE_RAMP, strict=False):
            ax.loglog(
                entry["energy_kev"],
                entry["dhfs_mougeot"][wave],
                color=colour,
                label=rf"$Z={entry['z']}$",
            )
        ax.set_xlim(0.05, 300)
        ax.set_xlabel(ENERGY_LABEL)
        panel_title(ax, rf"$k={wave + 1}$")
    axes[0].set_ylim(0.03, 100)
    axes[0].set_ylabel(r"Exchange correction $\eta_k$ (\%)")
    axes[0].legend(ncols=2, loc="lower left")
    return fig


def exchange_models(data, published):
    entry = next(e for e in data["atoms"]["exchange"] if e["z"] == 83)
    energy = np.array(entry["energy_kev"])
    curves = [
        ("dhfs_mougeot", "DHFS atom, Mougeot scheme", BLUE, "-"),
        ("dhfs_lowdin", r"DHFS atom, L\"owdin scheme", ORANGE, DASHED),
        ("moliere_mougeot", r"Moli\`ere atom, Mougeot scheme", AQUA, DASH_DOT),
    ]
    fig, axes = figure(1, 2, height=2.8)
    published_energy = np.array(published["exchange_energy_kev"])
    published_percent = np.array(published["exchange_percent"])
    axes[0].semilogx(
        published_energy,
        published_percent,
        color=SOFT_INK,
        linewidth=4,
        alpha=0.35,
        label=r"Published for $^{210}$Pb",
    )
    for key, label, colour, dash in curves:
        percent = np.array(entry[key][0])
        axes[0].semilogx(energy, percent, color=colour, linestyle=dash, label=label)
        on_grid = np.interp(np.log(published_energy), np.log(energy), percent)
        axes[1].semilogx(
            published_energy, on_grid - published_percent, color=colour, linestyle=dash
        )
    reference_line(axes[1], 0)
    for ax in axes:
        ax.set_xlim(0.1, 16)
        ax.set_xlabel(ENERGY_LABEL)
    axes[0].set_ylabel(r"Exchange correction (\%)")
    axes[1].set_ylabel(r"Difference (percentage points)")
    panel_title(axes[0], r"$\eta_1$ for $Z=83$")
    panel_title(axes[1], "Difference from the published correction")
    legend_above(fig, axes[0], 2)
    return fig


def radiative(data):
    fig, axes = figure(1, 3, height=2.4, sharey=True)
    chosen = [c for c in data["corrections"] if c["decay"] in ("32P", "131I", "18F")]
    for ax, entry in zip(axes, chosen, strict=False):
        for key, label, colour, dash in (
            ("radiative_first_order", r"First order in $\alpha$", ORANGE, DASHED),
            ("radiative", r"With $Z\alpha^2$ and $Z^2\alpha^3$", BLUE, "-"),
        ):
            ax.plot(entry["energy_kev"], entry[key], color=colour, linestyle=dash, label=label)
        reference_line(ax, 0)
        sign = r"$\beta^+$" if entry["decay"] == "18F" else r"$\beta^-$"
        panel_title(ax, f"{nuclide(entry['decay'])} {sign}")
        ax.set_xlabel(ENERGY_LABEL)
    axes[0].set_ylabel(r"$\delta_R$ (\%)")
    axes[0].set_ylim(-4, 3)
    legend_above(fig, axes[0], 2)
    return fig


def atomic_overlap(data):
    excitation = np.array(data["atoms"]["excitation_ev"])
    fig, axes = figure(1, 2, height=2.5)
    axes[0].plot(np.arange(1, 101), excitation, color=BLUE)
    axes[0].set_xlabel("Atomic number of the daughter")
    axes[0].set_ylabel(r"$\Delta E_\mathrm{ex}$ (eV)")
    axes[0].set_ylim(0)
    panel_title(axes[0], "Mean excitation of the atom")
    cases = [(29, 66.98, "63Ni", BLUE), (83, 16.96, "210Pb", ORANGE), (95, 21.8, "241Pu", AQUA)]
    for z, endpoint, name, colour in cases:
        neutrino = np.linspace(1, 0.05, 200) * endpoint
        shift = excitation[z - 1] / 1000
        change = ((neutrino - shift) / neutrino) ** 2 - 1
        axes[1].plot(1 - neutrino / endpoint, 100 * change, color=colour, label=nuclide(name))
    axes[1].set_xlabel(r"$E/E_0$")
    axes[1].set_ylabel(r"Change of the density (\%)")
    axes[1].set_ylim(-25, 0.5)
    axes[1].legend(loc="lower left")
    panel_title(axes[1], "Effect on spectra with a low endpoint")
    return fig


def verification(data):
    checks = data["verification"]
    fig, axes = figure(2, 2, height=5.0)
    ax = axes[0, 0]
    for entry, colour in zip(checks["continuum"], BLUE_RAMP, strict=False):
        ax.loglog(
            entry["energy_kev"],
            entry["fermi_error_electron"],
            color=colour,
            label=rf"$Z={entry['z']}$",
        )
    ax.set_xlabel(ENERGY_LABEL)
    ax.set_ylabel("Relative error")
    ax.set_ylim(1e-9, 1e-2)
    ax.legend(ncols=3, loc="upper center", columnspacing=1, handlelength=1.2)
    panel_title(ax, "(a) Point charge: Fermi function")

    ax = axes[0, 1]
    letters = {0: "s", 1: "p", 2: "d"}
    names = []
    for i, orbital in enumerate(checks["bound"][0]["orbitals"]):
        orbital_momentum = orbital["kappa"] if orbital["kappa"] > 0 else -orbital["kappa"] - 1
        names.append(
            rf"{orbital['n']}{letters[orbital_momentum]}$_{{{2 * abs(orbital['kappa']) - 1}/2}}$"
        )
        for atom, colour in zip(checks["bound"], BLUE_RAMP, strict=False):
            # Errors below the rounding error of the computer are drawn at the lower limit.
            ax.semilogy(
                i, max(atom["orbitals"][i]["error"], 1e-15), "o", color=colour, markersize=4
            )
    ax.set_xticks(range(len(names)), names, rotation=60)
    ax.set_ylabel("Relative error")
    ax.set_ylim(3e-16, 1e-2)
    panel_title(ax, "(b) Point charge: binding energy")

    ax = axes[1, 0]
    for entry, colour in zip(checks["matching_radius"], (AQUA, ORANGE, BLUE), strict=False):
        ax.semilogx(
            entry["energy_kev"],
            1e5 * np.array(entry["error"]),
            color=colour,
            linewidth=1.0,
            label=rf"$Z={entry['z']}$",
        )
    reference_line(ax, 0)
    ax.set_ylim(-5, 8)
    ax.set_xlabel(ENERGY_LABEL)
    ax.set_ylabel(r"Relative difference ($10^{-5}$)")
    ax.legend(ncols=3, loc="upper left", columnspacing=1)
    panel_title(ax, "(c) Screened atom: normalization radius")

    ax = axes[1, 1]
    names = {29: "63Ni", 39: "90Sr", 83: "210Pb"}
    for entry, colour in zip(checks["exchange_table"], (AQUA, ORANGE, BLUE), strict=False):
        ax.semilogy(
            entry["nodes"],
            entry["error"],
            "o-",
            color=colour,
            markersize=3.5,
            label=rf"$Z={entry['z']}$, {entry['endpoint_kev']:g} keV",
        )
    ax.axvline(24, color=SOFT_INK, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.text(25, 4e-9, "used in the program", fontsize=8, color=SOFT_INK)
    ax.set_ylim(1e-9, 5e-1)
    ax.set_xlabel("Energies in the table")
    ax.set_ylabel("Largest relative error")
    ax.legend(loc="upper right")
    panel_title(ax, r"(d) Table of the exchange correction")
    return fig


def first_forbidden_shapes(data):
    fig, axes = figure(2, 3, height=4.3)
    for ax, entry in zip(axes.flat, data["first_forbidden"], strict=False):
        energy = np.array(entry["energy_kev"])
        low, high = entry["measured_range_kev"]
        measured_part = (energy >= low) & (energy <= high)
        for key, label, colour in (
            ("measured", "Measured", SOFT_INK),
            ("model", "One-nucleon model", BLUE),
        ):
            values = np.array(entry[key])
            values = values / values[measured_part].mean()
            ax.plot(energy[measured_part], values[measured_part], color=colour, label=label)
        ax.axhline(1, color=ORANGE, linestyle=DASHED, linewidth=1.0, label="Flat")
        ax.set_ylim(0.4, 1.75) if entry["decay"] in ("210Bi",) else ax.set_ylim(0.75, 1.25)
        panel_title(ax, nuclide(entry["decay"]))
    axes[1, 2].set_ylim(0, 2.6)
    for ax in axes[1]:
        ax.set_xlabel(ENERGY_LABEL)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$C(W)$ / mean")
    legend_above(fig, axes[0, 0], 3)
    return fig


def capture(data):
    shells = [
        ("k", "K", BLUE),
        ("l", "L", ORANGE),
        ("m", "M", AQUA),
        ("n_plus", "N and outer", YELLOW),
    ]
    symbols = {26: "Fe", 53: "I", 81: "Tl"}
    fig, axes = figure(1, 3, height=2.5, sharey=True)
    for ax, entry in zip(axes, data["capture"]["probabilities"], strict=False):
        energy = [row["energy_kev"] for row in entry["rows"]]
        for key, label, colour in shells:
            ax.semilogx(energy, [row[key] for row in entry["rows"]], color=colour, label=label)
        panel_title(ax, rf"$Z={entry['z']}$ ({symbols[entry['z']]})")
        ax.set_xlabel("Transition energy (keV)")
    axes[0].set_ylabel("Capture probability")
    legend_above(fig, axes[0], 4)
    return fig


def capture_exchange(data):
    fig, axes = figure(1, 2, height=2.6)
    for shell, colour, marker in (("K", BLUE, "o"), ("L1", ORANGE, "s"), ("M1", AQUA, "^")):
        rows = [
            (atom["z"], factor["factor"])
            for atom in data["capture"]["exchange"]
            for factor in atom["factors"]
            if factor["shell"] == shell and atom["z"] >= 14
        ]
        axes[0].plot(
            *zip(*rows, strict=False), marker=marker, color=colour, markersize=3.5, label=shell
        )
    reference_line(axes[0], 1)
    axes[0].set_xlabel("Atomic number of the parent")
    axes[0].set_ylabel(r"$B_x$")
    axes[0].legend()
    panel_title(axes[0], "Exchange and overlap factor")
    z = np.arange(1, 101)
    axes[1].plot(z, data["capture"]["k_yield"], color=BLUE, label=r"$\omega_K$")
    axes[1].plot(z, data["capture"]["l_yield"], color=ORANGE, label=r"$\bar\omega_L$")
    axes[1].set_xlabel("Atomic number")
    axes[1].set_ylabel("Fluorescence yield")
    axes[1].set_xlim(5, 100)
    axes[1].legend()
    panel_title(axes[1], "X-ray emission after a vacancy")
    return fig
