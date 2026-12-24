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
# First point of the line of the counts: the center of the first bin.
COUNTS_START = "28.378011 "
# Largest accepted difference between a rebuilt and a drawn count (standard deviations).
MAX_DIFFERENCE = 0.3


class FigureError(ValueError):
    """The figure does not have the expected content."""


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


def counts_at(y: float) -> float:
    """Convert a height on the logarithmic axis to counts."""
    return float(10.0 ** ((y - Y_AT_1_COUNT) / Y_PER_DECADE))


def histogram(points: list[tuple[float, float]], bins: list[int]) -> list[float]:
    """Read a step histogram at the given bins.

    The plotting program left out some points where the curve is almost flat. These bins are
    interpolated on the logarithmic axis.
    """
    # Points at the left and right edge of the page or below the axis are cut off.
    points = [(x, y) for x, y in points if y > 0.0 and x < 431.0]
    heights: dict[int, float] = {}
    for i, (x, y) in enumerate(points):
        edge = round((x - X_AT_0_KEV) / BIN_WIDTH)
        # The first of two points on a bin edge is the end of the bin on the left.
        ends_bin = i + 1 < len(points) and abs(points[i + 1][0] - x) < 1e-4
        heights.setdefault(edge - 1 if ends_bin else edge, y)
    known = sorted(heights)
    values = []
    for k in bins:
        if not known[0] <= k <= known[-1]:
            values.append(0.0)
            continue
        right = known[bisect_left(known, k)]
        left = right if right == k else known[bisect_left(known, k) - 1]
        part = 0.0 if right == left else (k - left) / (right - left)
        values.append(counts_at(heights[left] + part * (heights[right] - heights[left])))
    return values


def residuals(commands: str) -> dict[int, float]:
    """Read the residual (standard deviations) of each bin. Each marker is relative to the last."""
    x = y = 0.0
    result = {}
    for dx, dy in re.findall(r"^1 0 0 1 (-?[\d.]+) (-?[\d.]+) cm /M0 Do$", commands, re.MULTILINE):
        x += float(dx)
        y += float(dy)
        result[round((x - X_AT_0_KEV) / BIN_WIDTH - 0.5)] = (y - Y_AT_0_SIGMA) / Y_PER_SIGMA
    return result


def drawn_counts(commands: str) -> dict[int, int]:
    """Read the bins that are left in the line of the measured counts."""
    result = {}
    for x, y in path_points(commands[commands.index(COUNTS_START) :]):
        position = (x - X_AT_0_KEV) / BIN_WIDTH - 0.5
        if abs(position - round(position)) < 2e-3 and y > Y_AT_1_COUNT:
            result[round(position)] = round(counts_at(y))
    return result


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


def pu241_json(archive: bytes) -> bytes:
    """Convert the figure in the arXiv source archive to one JSON document."""
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        member = tar.extractfile(FIGURE)
        commands = drawing_commands(member.read() if member else b"")

    residual = residuals(commands)
    drawn = drawn_counts(commands)
    bins = sorted(residual)
    components = {}
    for name, dash in DASHES.items():
        style = re.search(dash, commands)
        if style is None:
            raise FigureError(f"{FIGURE}: no histogram {name}")
        components[name] = histogram(path_points(commands[style.end() :]), bins)

    # Scale factors: the scaled sum must give the fit, which is counts - residual * sqrt(counts).
    known = [i for i, k in enumerate(bins) if k in drawn]
    fit = [drawn[bins[i]] - residual[bins[i]] * math.sqrt(drawn[bins[i]]) for i in known]
    weights = [1.0 / math.sqrt(max(f, 1.0)) for f in fit]
    columns = [
        [values[i] * w for i, w in zip(known, weights, strict=True)]
        for values in components.values()
    ]
    scales = least_squares(columns, [f * w for f, w in zip(fit, weights, strict=True)])
    for scale, (name, values) in zip(scales, components.items(), strict=True):
        components[name] = [scale * v for v in values]

    # Solve residual = (counts - fit) / sqrt(counts) for the counts of each bin.
    counts = []
    for i, k in enumerate(bins):
        total = sum(values[i] for values in components.values())
        root = (residual[k] + math.sqrt(residual[k] ** 2 + 4.0 * total)) / 2.0
        if k in drawn and abs(root**2 - drawn[k]) > MAX_DIFFERENCE * math.sqrt(drawn[k]):
            raise FigureError(f"{FIGURE}: bin {k} has {drawn[k]} counts, not {root**2:.1f}")
        counts.append(drawn.get(k, round(root**2)))

    payload = {
        "source": "https://doi.org/10.1103/4xt7-mdyv",
        "license": "CC-BY-4.0",
        "energy_kev": [round((k + 0.5) * BIN_KEV, 2) for k in bins],
        "counts": counts,
        "components": {n: [float(f"{v:.6g}") for v in values] for n, values in components.items()},
    }
    return (json.dumps(payload, indent=1) + "\n").encode("utf-8")
