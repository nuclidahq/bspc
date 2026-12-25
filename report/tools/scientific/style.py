"""Common look of all figures: fonts, colours, sizes and labels."""

import re
from pathlib import Path

import matplotlib as mpl

mpl.use("pgf")
import matplotlib.pyplot as plt

TEXT_WIDTH_IN = 6.3

# Colours for categories, in this order (checked for colour-blind readers).
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
VIOLET, RED = "#6a4ce2", "#ec4647"
# One hue from light to dark for ordered quantities.
BLUE_RAMP = ["#84b9f3", "#4f9bee", "#257de0", "#175caa", "#0e3d7e", "#072550"]
INK, SOFT_INK, GRID = "#191919", "#666666", "#e4e4e4"

# The same calculation has the same colour in all figures.
BSPC, BETASHAPE, NO_EXCHANGE = BLUE, ORANGE, AQUA


def apply() -> None:
    mpl.rcParams.update(
        {
            "pgf.texsystem": "pdflatex",
            "pgf.rcfonts": False,
            "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{amsmath}",
            "font.family": "serif",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "legend.handlelength": 1.8,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": SOFT_INK,
            "axes.linewidth": 0.6,
            "xtick.color": SOFT_INK,
            "ytick.color": SOFT_INK,
            "xtick.labelcolor": INK,
            "ytick.labelcolor": INK,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 1.4,
            "figure.constrained_layout.use": True,
            "figure.dpi": 150,
        }
    )


def figure(rows: int = 1, columns: int = 1, height: float = 2.8, width: float = 1.0, **options):
    """Figure with a grid of axes. `width`: fraction of the text width; `height`: inches."""
    return plt.subplots(rows, columns, figsize=(TEXT_WIDTH_IN * width, height), **options)


def save(figure_, directory: Path, name: str) -> None:
    figure_.savefig(directory / f"{name}.pdf")
    plt.close(figure_)


def panel_title(axes, text: str) -> None:
    axes.set_title(text, loc="left")


def reference_line(axes, value: float) -> None:
    axes.axhline(value, color=SOFT_INK, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)


def nuclide(name: str) -> str:
    """LaTeX symbol from a name such as `210Pb`, `210PB` or `Pb-210`."""
    mass = re.search(r"\d+", name).group()
    symbol = re.search(r"[A-Za-z]+", name).group().capitalize()
    return rf"$^{{{mass}}}$\mbox{{{symbol}}}"


def legend_above(figure_, axes, columns: int) -> None:
    handles, labels = axes.get_legend_handles_labels()
    figure_.legend(handles, labels, loc="outside upper center", ncols=columns)
