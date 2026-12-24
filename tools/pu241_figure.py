"""Read the 241Pu beta spectrum of the MAGNETO-nu experiment from the vector figure of its paper.

The authors give no data file, but the figure of their fit (Channel 0) keeps the plotted values:

- the fitted 241Pu spectrum and the three fitted backgrounds, as histograms with 0.1 keV bins;
- the residual of each bin, (counts - fit) / sqrt(counts);
- the measured counts. The plotting program thinned this line, so only some bins are left.

The drawn histograms have the totals of Table IV, but their sum is a few percent larger than the
fit that the residuals refer to. One scale factor for each histogram removes this difference. The
bins that are left in the line of the counts determine these factors and check the result.

Source: C. Lee et al. (MAGNETO-nu), Phys. Rev. C 113, 024620 (2026), doi:10.1103/4xt7-mdyv,
arXiv:2503.18350v5, CC BY 4.0.
"""

from __future__ import annotations

import io
import json
import math
import re
import tarfile
import zlib
from bisect import bisect_left
from dataclasses import dataclass

ARCHIVE_URL = "https://arxiv.org/e-print/2503.18350v5"
FIGURE = "figures/ch0_nll_global_fit.pdf"
BIN_KEV = 0.1

# Position of the axes in the figure (points).
BIN_WIDTH = 0.7763478261
X_AT_0_KEV = 59.04375 - 40.0 * BIN_WIDTH
Y_AT_1_COUNT = 131.669625
Y_PER_DECADE = 27.389946
Y_AT_0_SIGMA = 87.317625
Y_PER_SIGMA = 8.8704

# Dash pattern of each histogram, as the figure legend shows them.
DASHES = {
    "pu241": r"\[ 3\.7 1\.6 \] 0 d",
    "two_beta": r"\[ 6\.4 1\.6 1 1\.6 \]\s0 d",
    "three_beta": r"\[ 10 3 \] 5 d",
    "u237": r"\[ 1 1\.65 \] 0 d",
}
# Right edge of the plot area. Points beyond it are cut off.
X_AT_RIGHT_EDGE = 431.0
# First point of the line of the counts: the center of the first bin.
COUNTS_START = "28.378011 "
# Largest accepted difference between a rebuilt and a drawn count (standard deviations).
MAX_COUNT_DIFFERENCE = 0.3


class FigureError(ValueError):
    """The figure does not have the expected content."""


@dataclass(frozen=True)
class Figure:
    """The values that the figure shows, for each energy bin of 0.1 keV."""

    residuals: dict[int, float]
    """(counts - fit) / sqrt(counts) of every bin."""
    drawn_counts: dict[int, int]
    """Measured counts of the bins that are left in the thinned line."""
    components: dict[str, list[float]]
    """Drawn 241Pu spectrum and backgrounds, in the order of the bins of `residuals`."""

    @property
    def bins(self) -> list[int]:
        """Energy bins in increasing order."""
        return sorted(self.residuals)


def drawing_commands(pdf: bytes) -> str:
    """Return the longest content stream of a PDF file as text."""
    streams = []
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", pdf, re.DOTALL):
        try:
            streams.append(zlib.decompress(match[1]))
        except zlib.error:
            continue
    return max(streams, key=len, default=b"").decode("latin-1")


def path_points(commands: str) -> list[tuple[float, float]]:
    """List the points of the path that starts at the beginning of the text."""
    path = commands.split("\nS", 1)[0]
    points = re.findall(r"^(-?[\d.]+) (-?[\d.]+) [ml]$", path, re.MULTILINE)
    return [(float(x), float(y)) for x, y in points]


def bin_position(x: float) -> float:
    """Convert a horizontal position to bins: k at the left edge of bin k, k + 0.5 at its center."""
    return (x - X_AT_0_KEV) / BIN_WIDTH


def counts_at(y: float) -> float:
    """Convert a height on the logarithmic axis to counts."""
    return float(10.0 ** ((y - Y_AT_1_COUNT) / Y_PER_DECADE))


def step_heights(points: list[tuple[float, float]]) -> dict[int, float]:
    """Find the height of each bin that has a point in the path of a step histogram."""
    points = [(x, y) for x, y in points if y > 0.0 and x < X_AT_RIGHT_EDGE]
    heights: dict[int, float] = {}
    for i, (x, y) in enumerate(points):
        edge = round(bin_position(x))
        # The first of two points on a bin edge is the end of the bin on the left.
        ends_bin = i + 1 < len(points) and abs(points[i + 1][0] - x) < 1e-4
        heights.setdefault(edge - 1 if ends_bin else edge, y)
    return heights


def interpolate(heights: dict[int, float], k: int) -> float:
    """Height of bin k, on a straight line between the nearest known bins on each side."""
    if k in heights:
        return heights[k]
    known = sorted(heights)
    position = bisect_left(known, k)
    left, right = known[position - 1], known[position]
    fraction = (k - left) / (right - left)
    return heights[left] + fraction * (heights[right] - heights[left])


def read_histogram(points: list[tuple[float, float]], bins: list[int]) -> list[float]:
    """Read the counts of a step histogram at the given bins, 0 outside its range.

    The plotting program left out some points where the curve is almost flat. These bins are
    interpolated on the logarithmic axis.
    """
    heights = step_heights(points)
    first, last = min(heights), max(heights)
    return [counts_at(interpolate(heights, k)) if first <= k <= last else 0.0 for k in bins]


def read_residuals(commands: str) -> dict[int, float]:
    """Read the residual (standard deviations) of each bin. Each marker is relative to the last."""
    x = y = 0.0
    residuals = {}
    for dx, dy in re.findall(r"^1 0 0 1 (-?[\d.]+) (-?[\d.]+) cm /M0 Do$", commands, re.MULTILINE):
        x += float(dx)
        y += float(dy)
        residuals[round(bin_position(x) - 0.5)] = (y - Y_AT_0_SIGMA) / Y_PER_SIGMA
    return residuals


def read_drawn_counts(commands: str) -> dict[int, int]:
    """Read the bins that are left in the line of the measured counts."""
    counts = {}
    for x, y in path_points(commands[commands.index(COUNTS_START) :]):
        bin_center = bin_position(x) - 0.5
        is_at_bin_center = abs(bin_center - round(bin_center)) < 2e-3
        if is_at_bin_center and y > Y_AT_1_COUNT:
            counts[round(bin_center)] = round(counts_at(y))
    return counts


def read_components(commands: str, bins: list[int]) -> dict[str, list[float]]:
    """Read the fitted 241Pu spectrum and the fitted backgrounds."""
    components = {}
    for name, dash in DASHES.items():
        style = re.search(dash, commands)
        if style is None:
            raise FigureError(f"{FIGURE}: no histogram {name}")
        components[name] = read_histogram(path_points(commands[style.end() :]), bins)
    return components


def read_figure(archive: bytes) -> Figure:
    """Read all values from the figure in the arXiv source archive."""
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        member = tar.extractfile(FIGURE)
        commands = drawing_commands(member.read() if member else b"")
    residuals = read_residuals(commands)
    return Figure(
        residuals=residuals,
        drawn_counts=read_drawn_counts(commands),
        components=read_components(commands, sorted(residuals)),
    )


def least_squares(columns: list[list[float]], target: list[float]) -> list[float]:
    """Solve a small linear least-squares problem with the normal equations."""
    n = len(columns)
    rows = [
        [sum(a * b for a, b in zip(left, right, strict=True)) for right in [*columns, target]]
        for left in columns
    ]
    for i in range(n):
        pivot = max(range(i, n), key=lambda r: abs(rows[r][i]))
        rows[i], rows[pivot] = rows[pivot], rows[i]
        for r in range(n):
            if r != i:
                factor = rows[r][i] / rows[i][i]
                rows[r] = [a - factor * b for a, b in zip(rows[r], rows[i], strict=True)]
    return [rows[i][n] / rows[i][i] for i in range(n)]


def scaled_components(figure: Figure) -> dict[str, list[float]]:
    """Scale the drawn histograms so that their sum is the published fit.

    The fit is counts - residual * sqrt(counts). It is known in the bins with drawn counts.
    """
    known = [(i, k) for i, k in enumerate(figure.bins) if k in figure.drawn_counts]
    fit = [
        figure.drawn_counts[k] - figure.residuals[k] * math.sqrt(figure.drawn_counts[k])
        for _, k in known
    ]
    weights = [1.0 / math.sqrt(max(value, 1.0)) for value in fit]
    weighted_components = [
        [values[i] * weight for (i, _), weight in zip(known, weights, strict=True)]
        for values in figure.components.values()
    ]
    weighted_fit = [value * weight for value, weight in zip(fit, weights, strict=True)]
    scales = least_squares(weighted_components, weighted_fit)
    return {
        name: [scale * value for value in values]
        for scale, (name, values) in zip(scales, figure.components.items(), strict=True)
    }


def counts_from_residual(fit: float, residual: float) -> float:
    """Solve residual = (counts - fit) / sqrt(counts) for the counts."""
    root = (residual + math.sqrt(residual**2 + 4.0 * fit)) / 2.0
    return float(root**2)


def rebuild_counts(figure: Figure, components: dict[str, list[float]]) -> list[int]:
    """Find the measured counts of every bin, and compare them with the drawn counts."""
    counts = []
    for i, k in enumerate(figure.bins):
        fit = sum(values[i] for values in components.values())
        rebuilt = counts_from_residual(fit, figure.residuals[k])
        drawn = figure.drawn_counts.get(k)
        if drawn is not None and abs(rebuilt - drawn) > MAX_COUNT_DIFFERENCE * math.sqrt(drawn):
            raise FigureError(f"{FIGURE}: bin {k} has {drawn} counts, not {rebuilt:.1f}")
        counts.append(round(rebuilt) if drawn is None else drawn)
    return counts


def pu241_json(archive: bytes) -> bytes:
    """Convert the figure in the arXiv source archive to one JSON document."""
    figure = read_figure(archive)
    components = scaled_components(figure)
    payload = {
        "source": "https://doi.org/10.1103/4xt7-mdyv",
        "license": "CC-BY-4.0",
        "energy_kev": [round((k + 0.5) * BIN_KEV, 2) for k in figure.bins],
        "counts": rebuild_counts(figure, components),
        "components": {
            name: [float(f"{value:.6g}") for value in values] for name, values in components.items()
        },
    }
    return (json.dumps(payload, indent=1) + "\n").encode("utf-8")
