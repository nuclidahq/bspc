"""Read the 99Tc beta spectra, measured with magnetic calorimeters, from a vector figure.

The authors give no data file, but their figure keeps the measured histograms with bins of 0.16 keV.
Two laboratories, PTB (Berlin) and LNHB (Saclay), measured the spectrum with different detectors.
Each laboratory analysed its own data and the data of the other one, so there are four data sets.

The positions in the figure are rounded to 0.25 points, which is 0.22 keV. The heights are therefore
averaged over bins of 1 keV. The X-ray and gamma lines of the calibration sources are in the figure
at the correct energies to 0.15 keV.

Source: M. Paulsen et al., Phys. Rev. C 110, 055503 (2024), doi:10.1103/PhysRevC.110.055503, CC BY
4.0. The figure file comes from arXiv:2309.14014v3.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise

from arxiv_figure import FigureError, figure_file

ARCHIVE_URL = "https://arxiv.org/e-print/2309.14014v3"
FIGURE = "Figure3_MMCComparison_Ed.eps"
FIGURE_BIN_KEV = 0.16

# Position of the axes in the figure (points).
X_AT_0_KEV = 56.75
X_AT_400_KEV = 510.25
Y_AT_0_COUNTS = 501.25
Y_AT_8000_COUNTS = 82.25
# The histograms are cut off at this height.
Y_AT_TOP = 56.0
# Positions are rounded to a multiple of this value.
POSITION_STEP = 0.25

POINTS_PER_KEV = (X_AT_400_KEV - X_AT_0_KEV) / 400.0
POINTS_PER_COUNT = (Y_AT_0_COUNTS - Y_AT_8000_COUNTS) / 8000.0
# The figure has fewer different positions than bins, so it shows only this part of the bins.
VISIBLE_PART_OF_BINS = FIGURE_BIN_KEV / (POSITION_STEP / POINTS_PER_KEV)


@dataclass(frozen=True)
class DataSet:
    """One of the data sets of the article and the fill color of its histogram."""

    measured_by: str
    analysed_by: str
    fill_color: str


# Sets 1 to 4 of the article.
DATA_SETS = (
    DataSet("PTB", "LNHB", "0.8 0.6 0.8 rg"),
    DataSet("PTB", "PTB", "0.6 0.4 0.4 rg"),
    DataSet("LNHB", "LNHB", "0.6 0.8 0.6 rg"),
    DataSet("LNHB", "PTB", "0.6 0.8 0.8 rg"),
)


@dataclass(frozen=True)
class Step:
    """A horizontal part of a histogram outline."""

    start_kev: float
    end_kev: float
    counts_per_kev: float


def histogram_steps(commands: str, fill_color: str) -> list[Step]:
    """Read the steps of the histogram with the given fill color, without the parts cut off."""
    _, found, after_color = commands.partition(fill_color)
    if not found:
        raise FigureError(f"{FIGURE}: no histogram with the color {fill_color}")
    outline = after_color.split("f*", 1)[0]
    points = [(float(x), float(y)) for x, y in re.findall(r"([\d.]+)\s+([\d.]+)\s+[ml]\b", outline)]
    return [
        Step(
            start_kev=(x - X_AT_0_KEV) / POINTS_PER_KEV,
            end_kev=(next_x - X_AT_0_KEV) / POINTS_PER_KEV,
            counts_per_kev=(Y_AT_0_COUNTS - y) / POINTS_PER_COUNT / FIGURE_BIN_KEV,
        )
        for (x, y), (next_x, next_y) in pairwise(points)
        if y == next_y and next_x > x and y > Y_AT_TOP
    ]


def counts_in_kev_bins(steps: list[Step]) -> dict[int, float]:
    """Counts between k and k + 1 keV for each k where the steps cover the complete bin."""
    counts: dict[int, float] = defaultdict(float)
    covered: dict[int, float] = defaultdict(float)
    for step in steps:
        for k in range(math.floor(step.start_kev), math.ceil(step.end_kev)):
            width = min(step.end_kev, k + 1) - max(step.start_kev, k)
            counts[k] += width * step.counts_per_kev
            covered[k] += width
    return {k: counts[k] for k in sorted(counts) if covered[k] > 1.0 - 1e-9}


def statistical_error(counts: float) -> float:
    """Error of the counts in a 1 keV bin, from the part of the counts that the figure shows."""
    return math.sqrt(max(counts, 1.0) / VISIBLE_PART_OF_BINS)


def data_set_json(data_set: DataSet, commands: str) -> dict[str, object]:
    """Convert the histogram of one data set to a JSON object."""
    counts = counts_in_kev_bins(histogram_steps(commands, data_set.fill_color))
    return {
        "measured_by": data_set.measured_by,
        "analysed_by": data_set.analysed_by,
        "energy_kev": [k + 0.5 for k in counts],
        "counts": [round(n, 1) for n in counts.values()],
        "error_counts": [round(statistical_error(n), 1) for n in counts.values()],
    }


def tc99_json(archive: bytes) -> bytes:
    """Convert the figure in the arXiv source archive to one JSON document."""
    commands = figure_file(archive, FIGURE).decode("latin-1").partition("%%EndPageSetup")[2]
    payload = {
        "source": "https://doi.org/10.1103/PhysRevC.110.055503",
        "license": "CC-BY-4.0",
        "data_sets": [data_set_json(data_set, commands) for data_set in DATA_SETS],
    }
    return (json.dumps(payload, indent=1) + "\n").encode("utf-8")
