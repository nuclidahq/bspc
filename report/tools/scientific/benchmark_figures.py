"""Figures that compare the calculation with evaluated data, BetaShape and measurements."""

import re

import numpy as np
from scipy.special import loggamma
from style import (
    AQUA,
    BETASHAPE,
    BLUE,
    BSPC,
    GRID,
    INK,
    NO_EXCHANGE,
    ORANGE,
    SOFT_INK,
    figure,
    legend_above,
    nuclide,
    panel_title,
    reference_line,
)

DASHED = (0, (5, 2))
ENERGY_LABEL = "Kinetic energy (keV)"
TRANSITION_TYPES = [
    ("Allowed", BLUE, "o"),
    ("Non-unique forbidden", ORANGE, "s"),
    ("Unique forbidden", AQUA, "^"),
]


def transition_type(spectrum):
    label = spectrum["class"]
    if label == "A":
        return "Allowed"
    return "Non-unique forbidden" if label.endswith("NU") else "Unique forbidden"


def unit_area(energy, density):
    return density / np.trapezoid(density, energy)


class SpectrumComparison:
    """One spectrum of BetaShape 2.2 and the calculation from the same input data."""

    def __init__(self, entry):
        self.energy = np.array(entry["energy_kev"])
        self.nuclide, self.mode = entry["nuclide"], entry["mode"]
        self.z, self.endpoint = entry["z"], entry["endpoint_kev"]
        self.type = transition_type(entry)
        self.bspc, self.no_exchange, self.betashape = (
            unit_area(self.energy, np.array(entry[key]))
            for key in ("bspc", "bspc_without_exchange", "betashape")
        )

    @property
    def sign(self):
        return r"$\beta^-$" if self.mode == "bm" else r"$\beta^+$"

    @property
    def label(self):
        return f"{nuclide(self.nuclide)} {self.sign}"

    @property
    def distance(self):
        """Total-variation distance in percent."""
        return 50 * np.trapezoid(np.abs(self.bspc - self.betashape), self.energy)

    @property
    def mean_difference(self):
        """Difference of the mean energies in percent."""
        ours, theirs = (
            np.trapezoid(self.energy * density, self.energy)
            for density in (self.bspc, self.betashape)
        )
        return 100 * (ours / theirs - 1)


def read_comparisons(data):
    return [SpectrumComparison(entry) for entry in data["reference_spectra"]]


GALLERY = [
    "H-3",
    "C-14",
    "Ni-63",
    "Tc-99",
    "Pu-241",
    "Sr-90",
    "P-32",
    "Co-60",
    "I-131",
    "Cs-137",
    "Bi-210",
    "F-18",
]


def gallery(comparisons):
    by_name = {(c.nuclide, c.mode): c for c in comparisons}
    fig, axes = figure(4, 3, height=7.4)
    for ax, name in zip(axes.flat, GALLERY, strict=False):
        chosen = by_name.get((name, "bm")) or by_name[(name, "bp")]
        peak = np.percentile(chosen.bspc, 99.5)
        ax.plot(chosen.energy, chosen.bspc / peak, color=BSPC, label="bspc")
        ax.plot(
            chosen.energy,
            chosen.betashape / peak,
            color=BETASHAPE,
            linestyle=DASHED,
            label="BetaShape 2.2",
        )
        ax.set_ylim(0, 1.25)
        ax.set_xlim(0, chosen.energy[-1])
        ax.text(0.97, 0.93, chosen.label, transform=ax.transAxes, ha="right", va="top")
        ax.text(
            0.97,
            0.79,
            rf"TV {chosen.distance:.2f}\%",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            color=SOFT_INK,
        )
    for ax in axes[-1]:
        ax.set_xlabel(ENERGY_LABEL)
    for ax in axes[:, 0]:
        ax.set_ylabel("Density (arb.)")
    legend_above(fig, axes[0, 0], 2)
    return fig


def distances(comparisons):
    fig, axes = figure(1, 2, height=3.0, width_ratios=(1.25, 1))
    for row, (name, colour, marker) in enumerate(TRANSITION_TYPES):
        values = np.sort([c.distance for c in comparisons if c.type == name])
        spread = 0.13 * ((np.arange(len(values)) % 5) - 2)
        axes[0].semilogx(
            values, row + spread, marker, color=colour, markersize=3.5, alpha=0.8, markeredgewidth=0
        )
        axes[0].plot([np.median(values)] * 2, [row - 0.38, row + 0.38], color=INK, linewidth=1.4)
        axes[0].text(
            np.median(values),
            row + 0.43,
            rf"median {np.median(values):.2f}\%",
            ha="center",
            fontsize=8,
        )
    axes[0].set_yticks(range(3), [name.replace(" ", "\n", 1) for name, *_ in TRANSITION_TYPES])
    axes[0].set_ylim(-0.6, 2.75)
    largest = sorted(comparisons, key=lambda c: -c.distance)[:4]
    rows = [name for name, *_ in TRANSITION_TYPES]
    for c in largest:
        axes[0].annotate(
            nuclide(c.nuclide),
            (c.distance, rows.index(c.type)),
            xytext=(0, -19),
            textcoords="offset points",
            ha="center" if c.distance > 5 else "right",
            fontsize=8,
        )
    axes[0].set_xlim(0.018, 16)
    axes[0].set_xlabel(r"Distance from BetaShape 2.2 (\%)")
    axes[0].grid(axis="y", visible=False)
    everything = np.sort([c.distance for c in comparisons])
    axes[1].semilogx(
        everything,
        100 * np.arange(1, len(everything) + 1) / len(everything),
        color=BSPC,
        drawstyle="steps-post",
    )
    axes[1].set_xlabel(r"Distance from BetaShape 2.2 (\%)")
    axes[1].set_ylabel(r"Spectra within this distance (\%)")
    axes[1].set_ylim(0, 103)
    panel_title(axes[0], "Each spectrum")
    panel_title(axes[1], "All spectra")
    return fig


def mean_energies(comparisons):
    fig, ax = figure(height=2.8)
    for name, colour, marker in TRANSITION_TYPES:
        chosen = [c for c in comparisons if c.type == name]
        ax.plot(
            [c.z for c in chosen],
            [c.mean_difference for c in chosen],
            marker,
            color=colour,
            markersize=4,
            alpha=0.85,
            markeredgewidth=0,
            label=name,
        )
    reference_line(ax, 0)
    for c in comparisons:
        if abs(c.mean_difference) > 3 and abs(c.mean_difference) < 7:
            ax.annotate(
                nuclide(c.nuclide),
                (c.z, c.mean_difference),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
            )
    outside = [c for c in comparisons if abs(c.mean_difference) >= 7]
    for c in outside:
        ax.annotate(
            rf"{nuclide(c.nuclide)} {c.mean_difference:+.1f}\%",
            (c.z, 7),
            xytext=(0, -14),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            arrowprops={"arrowstyle": "<-", "color": SOFT_INK, "linewidth": 0.7},
        )
    ax.set_ylim(-4, 7)
    ax.set_xlabel("Atomic number of the parent")
    ax.set_ylabel(r"$\Delta\langle E\rangle$ from BetaShape 2.2 (\%)")
    legend_above(fig, ax, 3)
    return fig


def exchange_in_betashape(comparisons):
    """Ratio to BetaShape of allowed beta-minus spectra with one important branch."""
    fractions = np.linspace(0.01, 0.95, 95)
    chosen = [
        c for c in comparisons if c.type == "Allowed" and c.mode == "bm" and len(c.energy) > 40
    ]
    fig, axes = figure(1, 2, height=2.7, sharey=True)
    for ax, key, title, colour in (
        (axes[0], "bspc", "With exchange", BSPC),
        (axes[1], "no_exchange", "Without exchange", NO_EXCHANGE),
    ):
        ratios = []
        for c in chosen:
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = 100 * (getattr(c, key) / c.betashape - 1)
            ratio = np.interp(fractions * c.endpoint, c.energy, ratio)
            ratios.append(ratio)
            ax.plot(fractions, ratio, color="#c9c9c9", linewidth=0.7, zorder=1.5)
        ax.plot(fractions, np.median(ratios, axis=0), color=colour, linewidth=2, label="Median")
        reference_line(ax, 0)
        ax.set_ylim(-10, 10)
        ax.set_xlabel(r"$E/E_0$")
        panel_title(ax, title)
    axes[0].set_ylabel(r"Ratio to BetaShape 2.2 $-$ 1 (\%)")
    return fig, len(chosen)


# The benchmark names the regime of 241Pu, a non-unique decay, after its atomic effects.
PLUTONIUM_REGIME = "exchange_low_e_high_z"


def evaluated_means(report):
    fig, ax = figure(height=2.9)
    groups = [
        ("Allowed", BLUE, "o", lambda r: "unique" not in r and r != PLUTONIUM_REGIME),
        ("Non-unique forbidden", ORANGE, "s", lambda r: "non_unique" in r or r == PLUTONIUM_REGIME),
        ("Unique forbidden", AQUA, "^", lambda r: r.startswith("unique")),
    ]
    limit = 15
    for name, colour, marker, belongs in groups:
        rows = [b for b in report["beta_results"] if belongs(b["regime"])]
        ax.semilogx(
            [b["ref_mean_kev"] for b in rows if abs(b["dirac_signed_err_pct"]) < limit],
            [b["dirac_signed_err_pct"] for b in rows if abs(b["dirac_signed_err_pct"]) < limit],
            marker,
            color=colour,
            markersize=4,
            alpha=0.85,
            markeredgewidth=0,
            label=name,
        )
        for b in rows:
            error = b["dirac_signed_err_pct"]
            if abs(error) > 5 and abs(error) < limit:
                ax.annotate(
                    nuclide(b["nuclide"]),
                    (b["ref_mean_kev"], error),
                    xytext=(5, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8,
                )
            elif abs(error) >= limit:
                ax.annotate(
                    rf"{nuclide(b['nuclide'])} ${error:.1f}$\%",
                    (b["ref_mean_kev"], -limit),
                    xytext=(0, 14),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    arrowprops={"arrowstyle": "<-", "color": SOFT_INK, "linewidth": 0.7},
                )
    reference_line(ax, 0)
    ax.set_ylim(-limit, 6)
    ax.set_xlabel("Evaluated mean energy (keV)")
    ax.set_ylabel(r"bspc $-$ evaluation (\%)")
    legend_above(fig, ax, 3)
    return fig


class Fit:
    """Least-squares fit of a spectrum and optional backgrounds to measured counts."""

    def __init__(self, counts, errors, signal, backgrounds=()):
        columns = np.array([signal, *backgrounds]).T
        weighted = columns / errors[:, None]
        scale = np.linalg.norm(weighted, axis=0)
        solution, *_ = np.linalg.lstsq(weighted / scale, counts / errors, rcond=None)
        self.curve = columns @ (solution / scale)
        self.signal = signal * solution[0] / scale[0]
        self.residuals = (counts - self.curve) / errors
        self.chi_square = float(np.sum(self.residuals**2))


def best_endpoint_fit(endpoints, spectra, fit):
    """Fit with the endpoint at the smallest chi-square.

    The endpoint is the vertex of the parabola through the smallest value and its neighbours. The
    spectrum there is the quadratic interpolation of the spectra at these three endpoints.
    """
    spectra = np.array(spectra)
    values = np.array([fit(spectrum).chi_square for spectrum in spectra])
    lowest = 1 + int(np.argmin(values[1:-1]))
    before, at_lowest, after = values[lowest - 1 : lowest + 2]
    shift = 0.5 * (before - after) / (before - 2 * at_lowest + after)
    weights = np.array([shift * (shift - 1) / 2, 1 - shift**2, shift * (shift + 1) / 2])
    endpoint = endpoints[lowest] + shift * (endpoints[1] - endpoints[0])
    return fit(weights @ spectra[lowest - 1 : lowest + 2]), endpoint


MODELS = [
    ("with_exchange", "bspc", BSPC),
    ("without_exchange", "bspc without exchange", NO_EXCHANGE),
    ("betashape", "BetaShape 2.2", BETASHAPE),
]


def measurement_axes(height=5.0):
    return figure(4, 1, height=height, sharex=True, height_ratios=(3.2, 1, 1, 1))


def draw_residuals(axes, energy, fits, limit):
    for ax, (_, label, colour), fit in zip(axes, MODELS, fits, strict=False):
        ax.plot(energy, fit.residuals, ".", color=colour, markersize=3)
        reference_line(ax, 0)
        ax.set_ylim(-limit, limit)
        ax.text(
            0.99,
            0.93,
            rf"{label}: $\chi^2={fit.chi_square:.0f}$ / {len(energy)} points",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8},
        )
    axes[1].set_ylabel(r"Residual ($\sigma$)")


def lead_210(data, measured):
    calculated = next(m for m in data["measurements"] if m["nuclide"] == "210Pb")
    electron_energy = np.array(measured["energy_kev"]) - 46.539
    calibration_peak = np.abs(np.array(measured["energy_kev"]) - 59.5) <= 1
    used = (electron_energy > 0) & (electron_energy < 17.5) & ~calibration_peak
    energy = electron_energy[used]
    counts, errors = (np.array(measured[k])[used] for k in ("counts", "error_counts"))
    components = {name: np.array(values)[used] for name, values in measured["components"].items()}
    authors_model = components.pop("Pb210_ES")
    background = sum(components.values())
    published = Fit(counts - background, errors, authors_model).chi_square
    index = calculated["endpoints_kev"].index(16.8)
    fits = [
        Fit(
            counts - background,
            errors,
            np.interp(energy, calculated["energy_kev"], calculated[key][index]),
        )
        for key, *_ in MODELS
    ]
    fig, axes = measurement_axes()
    axes[0].errorbar(
        energy,
        counts,
        errors,
        fmt=".",
        color=SOFT_INK,
        markersize=3,
        elinewidth=0.6,
        label="Measured",
    )
    for (key, label, colour), fit in zip(MODELS, fits, strict=False):
        style = "-" if key == "with_exchange" else DASHED
        axes[0].plot(energy, fit.curve + background, color=colour, linestyle=style, label=label)
    axes[0].plot(
        energy, background, color=INK, linewidth=0.8, linestyle=(0, (1, 1.5)), label="Background"
    )
    axes[0].set_ylabel("Counts per 0.08 keV")
    axes[0].legend(ncols=2)
    axes[0].set_ylim(0)
    draw_residuals(axes[1:], energy, fits, 4.8)
    axes[-1].set_xlabel(ENERGY_LABEL)
    return fig, {"published": published, "points": len(energy), **chi_squares(fits)}


def chi_squares(fits):
    return {key: fit.chi_square for (key, *_), fit in zip(MODELS, fits, strict=False)}


def plutonium_241(data, measured):
    calculated = next(m for m in data["measurements"] if m["nuclide"] == "241Pu")
    all_energy = np.array(measured["energy_kev"])
    used = (all_energy >= 6.5) & (all_energy < 35)
    energy, counts = all_energy[used], np.array(measured["counts"], float)[used]
    errors = np.sqrt(counts)
    backgrounds = [np.array(v)[used] for k, v in measured["components"].items() if k != "pu241"]
    results = [
        best_endpoint_fit(
            calculated["endpoints_kev"],
            calculated[key],
            lambda s: Fit(counts, errors, s[used], backgrounds),
        )
        for key, *_ in MODELS
    ]
    fits = [fit for fit, _ in results]
    fig, axes = measurement_axes()
    axes[0].semilogy(energy, counts, ".", color=SOFT_INK, markersize=3, label="Measured")
    axes[0].semilogy(energy, fits[0].curve, color=BSPC, label="bspc, complete fit")
    axes[0].semilogy(
        energy,
        np.maximum(fits[0].signal, 1e-9),
        color=BSPC,
        linestyle=DASHED,
        linewidth=1,
        label=r"bspc, $^{241}$Pu only",
    )
    axes[0].set_ylim(5, 2e6)
    axes[0].set_ylabel("Counts per 0.1 keV")
    axes[0].legend()
    draw_residuals(axes[1:], energy, fits, 9)
    axes[-1].set_xlabel(ENERGY_LABEL)
    total = np.sum([np.array(v)[used] for v in measured["components"].values()], axis=0)
    published = float(np.sum(((counts - total) / errors) ** 2))
    return fig, {"published": published, "points": len(energy), **chi_squares(fits)}


GOLD, LEAD = [66.99, 68.80, 77.98], [72.80, 74.97, 84.94, 87.3]
LINES = {
    "PTB": ([14.42, 122.06, 136.47], [6.47, 6.96, 16.13]),
    "LNHB": (
        [53.16, 79.61, 81.00, 160.61, 223.24, 276.40, 302.85, 356.01],
        [30.63, 30.97, 35.05, 36.0],
    ),
}


def without_lines(energy, laboratory):
    gammas, other = LINES[laboratory]
    lines = [*gammas, *other, *GOLD, *LEAD, *(g - x for g in gammas for x in GOLD)]
    return np.all([np.abs(energy - line) >= 1 for line in lines], axis=0)


def technetium_99(data, measured):
    calculated = next(m for m in data["measurements"] if m["nuclide"] == "99Tc")
    fig, axes = figure(4, 2, height=7.0, sharex=True, height_ratios=(2.2, 1.3, 2.2, 1.3))
    results = {}
    for number, data_set in enumerate(measured["data_sets"]):
        row, column = 2 * (number // 2), number % 2
        name = f"{data_set['measured_by']} data, {data_set['analysed_by']} analysis"
        energy = np.array(data_set["energy_kev"])
        used = (energy >= 10) & (energy < 280) & without_lines(energy, data_set["measured_by"])
        energy = energy[used]
        counts, errors = (np.array(data_set[k])[used] for k in ("counts", "error_counts"))
        bins = np.round(energy - 0.5).astype(int)
        fits = [
            best_endpoint_fit(
                calculated["endpoints_kev"][:-1],
                calculated[key],
                lambda s, counts=counts, errors=errors, bins=bins: Fit(counts, errors, s[bins]),
            )[0]
            for key, *_ in MODELS
        ]
        results[name] = {"points": len(energy), **chi_squares(fits)}
        top, bottom = axes[row, column], axes[row + 1, column]
        top.plot(energy, counts / 1000, ".", color=SOFT_INK, markersize=2.5, label="Measured")
        for (key, label, colour), fit in zip(MODELS, fits, strict=False):
            dash = "-" if key == "with_exchange" else DASHED
            top.plot(
                energy, fit.curve / 1000, color=colour, linestyle=dash, linewidth=1.1, label=label
            )
            ratio = np.convolve(counts / fit.curve - 1, np.ones(5) / 5, "valid")
            bottom.plot(energy[2:-2], 100 * ratio, color=colour, linestyle=dash, linewidth=1.0)
        reference_line(bottom, 0)
        bottom.set_ylim(-7, 9)
        top.set_ylim(0)
        panel_title(top, name)
    for row in (0, 2):
        axes[row, 0].set_ylabel(r"$10^3$ counts per keV")
        axes[row + 1, 0].set_ylabel(r"Data / fit $-$ 1 (\%)")
    for ax in axes[-1]:
        ax.set_xlabel(ENERGY_LABEL)
    legend_above(fig, axes[0, 0], 4)
    return fig, results


def low_energy_excess(rows):
    """`rows`: model, data set and the four values of the table in `docs/MEASURED.md`."""
    ranges = ["1--2", "2--4", "4--6", "6--10"]
    models = [
        ("BetaShape", "BetaShape 2.2", BETASHAPE, "s"),
        ("no exchange", "bspc without exchange", NO_EXCHANGE, "^"),
        ("Mougeot", "bspc", BSPC, "o"),
    ]
    data_sets = list(dict.fromkeys(row[1] for row in rows))
    fig, axes = figure(1, 4, height=2.5, sharey=True)
    for ax, data_set in zip(axes, data_sets, strict=False):
        for key, label, colour, marker in models:
            values = next(r[2:] for r in rows if key in r[0] and r[1] == data_set)
            points = [(i, float(v)) for i, v in enumerate(values) if v != "\N{EN DASH}"]
            ax.plot(
                *zip(*points, strict=False),
                marker=marker,
                color=colour,
                markersize=4,
                linewidth=1,
                label=label,
            )
        reference_line(ax, 0)
        ax.set_xticks(range(4), ranges)
        ax.set_xlim(-0.4, 3.4)
        ax.set_xlabel("Energy (keV)")
        panel_title(ax, data_set.replace(" data, ", " data,\n"))
    axes[0].set_ylabel(r"Measured excess (\%)")
    legend_above(fig, axes[0], 3)
    return fig


def chi_square_summary(results):
    fig, ax = figure(height=2.5)
    names = list(results)
    for order, (key, label, colour) in enumerate(MODELS):
        marker = {"with_exchange": "o", "without_exchange": "^", "betashape": "s"}[key]
        values = [results[name][key] / results[name]["points"] for name in names]
        ax.semilogx(
            values,
            range(len(names)),
            marker,
            color=colour,
            markersize=5.5,
            label=label,
            zorder=5 - order,
        )
    ax.axvline(1, color=SOFT_INK, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
    ax.set_xlim(0.5, 30)
    ax.minorticks_off()
    ax.set_xlabel(r"$\chi^2$ per point")
    legend_above(fig, ax, 3)
    return fig


def carbon_14(prediction):
    rows = [
        ("bspc (no beta data)", prediction, 0, BSPC),
        ("Singh et al. 2023", -0.430, 0.037, SOFT_INK),
        ("Same data, new analysis", -0.526, 0.030, SOFT_INK),
        ("Germanium detector", -0.45, 0.04, SOFT_INK),
    ]
    fig, ax = figure(height=1.7, width=0.72)
    for i, (_, value, error, colour) in enumerate(rows):
        ax.errorbar(value, i, xerr=error or None, fmt="o", color=colour, markersize=5, capsize=2.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(3.6, -0.6)
    ax.set_xlabel(r"Slope of the shape factor (MeV$^{-1}$)")
    ax.grid(axis="y", visible=False)
    return fig


def point_fermi_function(z, w):
    gamma = np.sqrt(1 - (z / 137.035999177) ** 2)
    p = np.sqrt(w * w - 1)
    y = z / 137.035999177 * w / p
    return p ** (2 * gamma - 2) * np.exp(np.pi * y + 2 * loggamma(gamma + 1j * y).real)


def bismuth_210(comparisons):
    """Shape factor and Fermi function that Alekseev et al. (2020) fitted to their spectrum."""
    c = next(c for c in comparisons if c.nuclide == "Bi-210")
    used = (c.energy >= 120) & (c.energy <= 1150)
    energy = c.energy[used]
    w = 1 + energy / 510.99895069
    q = (1162 - energy) / 510.99895069
    shape = 1 - 0.4523 * w + 0.0560 * w * w
    measured = unit_area(
        energy, np.sqrt(w * w - 1) * w * q * q * point_fermi_function(84, w) * shape
    )
    fig, axes = figure(1, 2, height=2.6)
    axes[0].plot(energy, 1e3 * measured, color=SOFT_INK, linewidth=3.5, alpha=0.4, label="Measured")
    for density, label, colour, dash in (
        (c.bspc, "bspc", BSPC, "-"),
        (c.betashape, "BetaShape 2.2", BETASHAPE, DASHED),
    ):
        density = unit_area(energy, density[used])
        axes[0].plot(energy, 1e3 * density, color=colour, linestyle=dash, label=label)
        axes[1].plot(energy, 100 * (density / measured - 1), color=colour, linestyle=dash)
    reference_line(axes[1], 0)
    axes[1].set_ylim(-6, 6)
    axes[0].set_ylabel(r"Density (MeV$^{-1}$)")
    axes[1].set_ylabel(r"Calculated / measured $-$ 1 (\%)")
    for ax in axes:
        ax.set_xlabel(ENERGY_LABEL)
    legend_above(fig, axes[0], 3)
    return fig


def first_forbidden_summary(rows):
    """`rows`: decay label, difference of the model and of a flat shape (percent)."""
    rows = sorted(rows, key=lambda row: row[1] - row[2])
    fig, ax = figure(height=4.8)
    for i, (_, model, flat) in enumerate(rows):
        ax.plot([model, flat], [i, i], color=GRID, linewidth=2, zorder=1)
    ax.semilogx(
        [max(r[1], 0.03) for r in rows],
        range(len(rows)),
        "o",
        color=BSPC,
        markersize=5,
        label="One-nucleon model",
    )
    ax.semilogx(
        [max(r[2], 0.03) for r in rows],
        range(len(rows)),
        "s",
        color=ORANGE,
        markersize=4,
        label="Flat shape",
    )
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0.025, 300)
    ax.set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.set_xlabel(r"Largest difference from the measured shape factor (\%)")
    ax.grid(axis="y", visible=False)
    legend_above(fig, ax, 2)
    return fig


def capture_benchmark(report):
    rows = sorted(report["ec_results"], key=lambda r: int(re.search(r"\d+", r["nuclide"]).group()))
    fig, ax = figure(height=2.6)
    for shell, colour, marker in (("k", BLUE, "o"), ("l", ORANGE, "s")):
        ax.plot(
            range(len(rows)),
            [100 * (r[f"dirac_p{shell}"] - r[f"ref_p{shell}"]) for r in rows],
            marker,
            color=colour,
            markersize=4.5,
            label=rf"$P_{shell.upper()}$",
        )
    reference_line(ax, 0)
    ax.set_xticks(range(len(rows)), [nuclide(r["nuclide"]) for r in rows], rotation=45)
    ax.set_ylabel("bspc $-$ evaluation\n(percentage points)")
    ax.set_ylim(-1.8, 1.2)
    ax.legend(ncols=2, loc="lower right")
    return fig


def performance(rows):
    fig, ax = figure(height=2.3)
    names = [r[0] for r in rows]
    ax.barh(range(len(rows)), [r[1] - 0.1 for r in rows], color=BSPC, height=0.55, left=0.1)
    ax.set_xscale("log")
    for i, (_, time) in enumerate(rows):
        text = f"{time / 1000:.1f} s" if time >= 1000 else f"{time:.3g} ms"
        ax.text(time * 1.15, i, text, va="center", fontsize=8)
    ax.set_yticks(range(len(rows)), names)
    ax.invert_yaxis()
    ax.set_xlim(0.1, 1.2e5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Time (ms)")
    return fig


def nuclide_chart(comparisons, evaluated, captures):
    fig, ax = figure(height=3.6)
    ax.plot(
        *zip(*evaluated, strict=False),
        "s",
        color=BLUE,
        markersize=4.2,
        markeredgewidth=0,
        label=r"$\beta^-$",
    )
    positron = [(c[1], c[0]) for c in comparisons if c[2] == "bp"]
    ax.plot(
        *zip(*positron, strict=False),
        "D",
        color=ORANGE,
        markersize=3.6,
        markeredgewidth=0,
        label=r"$\beta^+$",
    )
    ax.plot(*zip(*captures, strict=False), "x", color=AQUA, markersize=5, label="Electron capture")
    ax.plot(range(0, 85), range(0, 85), color=SOFT_INK, linewidth=0.7, linestyle=(0, (4, 3)))
    ax.text(77, 80, "$N=Z$", color=SOFT_INK, fontsize=8, ha="right")
    ax.set_xlabel("Neutron number of the parent")
    ax.set_ylabel("Atomic number of the parent")
    ax.set_xlim(0, 150)
    ax.set_ylim(0, 98)
    ax.legend(loc="lower right")
    return fig
