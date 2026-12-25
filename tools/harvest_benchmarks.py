"""Download the benchmark data for bspc validation and verify its checksums.

The data belongs to third parties and is not stored in this repository. Git holds only
`benchmarks/golden/manifest.json`, with the source and SHA-256 checksum of each file. See
`benchmarks/golden/DATA_NOTICE.md` for the terms and citations.

Files:
1. IAEA LiveChart ground states (AME2020 + NUBASE2020 + Angeli-Marinova 2013 RMS radii).
2. DDEP ENSDF files from LNHB (https://www.lnhb.fr/nuclides/{Sym}-{A}.txt).
3. IAEA LiveChart binned beta/neutrino spectra (`bin_beta`, calculated with BetaShape) and
   branch observables (`decay_rads`) for the Golden Nuclide Matrix.
4. Measured beta spectra with an open license (`measured/`).

Usage (Python standard library only):
    python tools/harvest_benchmarks.py            # download missing files, verify all files
    python tools/harvest_benchmarks.py --update   # download all again, rewrite the manifest
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import pu241_figure
import tc99_figure
from arxiv_figure import FigureError

USER_AGENT = "bspc-benchmark-harvester/0.1 (+https://github.com/nuclidahq/bspc)"
IAEA_BASE = "https://www-nds.iaea.org/relnsd/v1/data"
LNHB_BASE = "https://www.lnhb.fr/nuclides"
GROUND_STATES = "ground_states_ame_am2013.csv"
# Zhang et al., "Pb210 beta spectrum publication data", doi:10.5281/zenodo.24352767, CC BY 4.0.
PB210_BASE = "https://zenodo.org/api/records/24352767/files"
PB210_MEASURED = "measured/pb210_zhang2026.json"
PU241_MEASURED = "measured/pu241_lee2026.json"
TC99_MEASURED = "measured/tc99_paulsen2024.json"
XLSX_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
RETRIES = 4
# A small number of parallel requests, to be gentle with the public servers.
WORKERS = 4


@dataclass(frozen=True)
class GoldenNuclide:
    """Descriptor for a nuclide in the Tier-3 validation matrix."""

    mass: int
    symbol: str
    regime: str
    rad_types: tuple[str, ...]

    @property
    def iaea_id(self) -> str:
        """Return IAEA LiveChart nuclide identifier (e.g., '90sr')."""
        return f"{self.mass}{self.symbol.lower()}"

    @property
    def lnhb_name(self) -> str:
        """Return LNHB DDEP filename stem (e.g., 'Sr-90')."""
        return f"{self.symbol}-{self.mass}"


GOLDEN_MATRIX: tuple[GoldenNuclide, ...] = (
    # Allowed beta- (low / mid / high Z)
    GoldenNuclide(3, "H", "allowed_low_e", ("bm",)),
    GoldenNuclide(14, "C", "allowed_low_e", ("bm",)),
    GoldenNuclide(32, "P", "allowed", ("bm",)),
    GoldenNuclide(35, "S", "allowed", ("bm",)),
    GoldenNuclide(60, "Co", "allowed", ("bm",)),
    GoldenNuclide(198, "Au", "allowed_high_z", ("bm",)),
    # Low-E atomic-exchange-dominated beta-
    GoldenNuclide(63, "Ni", "exchange_low_e", ("bm",)),
    GoldenNuclide(106, "Ru", "exchange_low_e", ("bm",)),
    GoldenNuclide(241, "Pu", "exchange_low_e_high_z", ("bm",)),
    # Unique forbidden (1U, 2U, 3U)
    GoldenNuclide(90, "Sr", "unique_1st", ("bm",)),
    GoldenNuclide(90, "Y", "unique_1st", ("bm",)),
    GoldenNuclide(85, "Kr", "unique_1st", ("bm",)),
    GoldenNuclide(10, "Be", "unique_2nd", ("bm",)),
    GoldenNuclide(40, "K", "unique_3rd", ("bm", "bp")),
    # Non-unique forbidden
    GoldenNuclide(210, "Bi", "non_unique_1st", ("bm",)),
    GoldenNuclide(137, "Cs", "non_unique_1st", ("bm",)),
    GoldenNuclide(99, "Tc", "non_unique_2nd", ("bm",)),
    GoldenNuclide(151, "Sm", "non_unique_1st_low_e", ("bm",)),
    GoldenNuclide(87, "Rb", "non_unique_3rd", ("bm",)),
    # Positron & mixed EC/beta+
    GoldenNuclide(18, "F", "beta_plus_allowed", ("bp",)),
    GoldenNuclide(22, "Na", "beta_plus_ec", ("bp",)),
    GoldenNuclide(64, "Cu", "mixed_bm_bp_ec", ("bm", "bp")),
    GoldenNuclide(68, "Ga", "beta_plus_ec", ("bp",)),
    # Pure Electron Capture (EC)
    GoldenNuclide(55, "Fe", "pure_ec", ("bp",)),
    GoldenNuclide(51, "Cr", "pure_ec", ("bp",)),
    GoldenNuclide(109, "Cd", "pure_ec", ("bp",)),
    GoldenNuclide(125, "I", "pure_ec", ("bp",)),
    GoldenNuclide(133, "Ba", "pure_ec", ("bp",)),
    # Extended DDEP / Fission-Product / Medical / Non-Unique Validation Corpus
    GoldenNuclide(36, "Cl", "non_unique_2nd", ("bm",)),
    GoldenNuclide(45, "Ca", "allowed", ("bm",)),
    GoldenNuclide(54, "Mn", "pure_ec", ("bp",)),
    GoldenNuclide(58, "Co", "beta_plus_ec", ("bp",)),
    GoldenNuclide(59, "Fe", "allowed_multi", ("bm",)),
    GoldenNuclide(65, "Zn", "beta_plus_ec", ("bp",)),
    GoldenNuclide(86, "Rb", "unique_1st", ("bm",)),
    GoldenNuclide(88, "Y", "beta_plus_ec", ("bp",)),
    GoldenNuclide(89, "Sr", "unique_1st", ("bm",)),
    GoldenNuclide(91, "Y", "unique_1st", ("bm",)),
    GoldenNuclide(95, "Zr", "allowed_multi", ("bm",)),
    GoldenNuclide(95, "Nb", "allowed", ("bm",)),
    GoldenNuclide(131, "I", "allowed_multi", ("bm",)),
    GoldenNuclide(134, "Cs", "allowed_multi", ("bm",)),
    GoldenNuclide(139, "Ce", "pure_ec", ("bp",)),
    GoldenNuclide(140, "Ba", "non_unique_1st", ("bm",)),
    GoldenNuclide(140, "La", "non_unique_1st", ("bm",)),
    GoldenNuclide(141, "Ce", "non_unique_1st", ("bm",)),
    GoldenNuclide(144, "Ce", "non_unique_1st", ("bm",)),
    GoldenNuclide(144, "Pr", "non_unique_1st", ("bm",)),
    GoldenNuclide(147, "Pm", "non_unique_1st", ("bm",)),
    GoldenNuclide(152, "Eu", "non_unique_1st", ("bm", "bp")),
    GoldenNuclide(154, "Eu", "non_unique_1st", ("bm",)),
    GoldenNuclide(170, "Tm", "non_unique_1st", ("bm",)),
    GoldenNuclide(204, "Tl", "unique_1st", ("bm",)),
    GoldenNuclide(207, "Bi", "pure_ec", ("bp",)),
    # Frontier Expansion: Medical, Reactor, Environmental, EC, Positron & Decay-Chain Nuclides
    GoldenNuclide(11, "C", "beta_plus_allowed", ("bp",)),
    GoldenNuclide(13, "N", "beta_plus_allowed", ("bp",)),
    GoldenNuclide(15, "O", "beta_plus_allowed", ("bp",)),
    GoldenNuclide(24, "Na", "allowed", ("bm",)),
    GoldenNuclide(33, "P", "allowed", ("bm",)),
    GoldenNuclide(42, "K", "unique_1st", ("bm",)),
    GoldenNuclide(46, "Sc", "allowed", ("bm",)),
    GoldenNuclide(47, "Ca", "allowed", ("bm",)),
    GoldenNuclide(56, "Mn", "allowed_multi", ("bm",)),
    GoldenNuclide(57, "Co", "pure_ec", ("bp",)),
    GoldenNuclide(67, "Cu", "allowed_multi", ("bm",)),
    GoldenNuclide(67, "Ga", "pure_ec", ("bp",)),
    GoldenNuclide(75, "Se", "pure_ec", ("bp",)),
    GoldenNuclide(82, "Br", "allowed_multi", ("bm",)),
    GoldenNuclide(99, "Mo", "allowed_multi", ("bm",)),
    GoldenNuclide(111, "In", "pure_ec", ("bp",)),
    GoldenNuclide(123, "I", "pure_ec", ("bp",)),
    GoldenNuclide(124, "Sb", "non_unique_1st", ("bm",)),
    GoldenNuclide(125, "Sb", "allowed_multi", ("bm",)),
    GoldenNuclide(129, "I", "non_unique_2nd", ("bm",)),
    GoldenNuclide(133, "Xe", "allowed_multi", ("bm",)),
    GoldenNuclide(153, "Sm", "non_unique_1st", ("bm",)),
    GoldenNuclide(166, "Ho", "non_unique_1st", ("bm",)),
    GoldenNuclide(177, "Lu", "non_unique_1st", ("bm",)),
    GoldenNuclide(186, "Re", "non_unique_1st", ("bm",)),
    GoldenNuclide(188, "Re", "non_unique_1st", ("bm",)),
    GoldenNuclide(192, "Ir", "non_unique_1st", ("bm",)),
    GoldenNuclide(201, "Tl", "pure_ec", ("bp",)),
    GoldenNuclide(210, "Pb", "non_unique_1st_low_e", ("bm",)),
    GoldenNuclide(212, "Pb", "non_unique_1st", ("bm",)),
    GoldenNuclide(212, "Bi", "non_unique_1st", ("bm",)),
    GoldenNuclide(228, "Ac", "non_unique_1st", ("bm",)),
    # Transitions with a measured shape factor in the built-in registry
    GoldenNuclide(72, "Ga", "non_unique_1st", ("bm",)),
    GoldenNuclide(74, "As", "non_unique_1st", ("bm",)),
    GoldenNuclide(76, "As", "non_unique_1st", ("bm",)),
    GoldenNuclide(94, "Nb", "non_unique_2nd", ("bm",)),
    GoldenNuclide(111, "Ag", "non_unique_1st", ("bm",)),
    GoldenNuclide(122, "Sb", "non_unique_1st", ("bm",)),
    GoldenNuclide(135, "Cs", "non_unique_2nd", ("bm",)),
    GoldenNuclide(139, "Ba", "non_unique_1st", ("bm",)),
    GoldenNuclide(142, "Pr", "non_unique_1st", ("bm",)),
    GoldenNuclide(143, "Pr", "non_unique_1st", ("bm",)),
    GoldenNuclide(146, "Pm", "non_unique_1st", ("bm",)),
    GoldenNuclide(147, "Nd", "non_unique_1st", ("bm",)),
    GoldenNuclide(172, "Tm", "non_unique_1st", ("bm",)),
    GoldenNuclide(185, "W", "non_unique_1st", ("bm",)),
    GoldenNuclide(187, "W", "non_unique_1st", ("bm",)),
    GoldenNuclide(194, "Ir", "non_unique_1st", ("bm",)),
    GoldenNuclide(199, "Au", "non_unique_1st", ("bm",)),
    GoldenNuclide(206, "Tl", "non_unique_1st", ("bm",)),
    GoldenNuclide(207, "Tl", "non_unique_1st", ("bm",)),
    GoldenNuclide(209, "Pb", "non_unique_1st", ("bm",)),
)


class HarvestError(Exception):
    """A file could not be downloaded or does not match the manifest."""


@dataclass(frozen=True)
class DataFile:
    """One benchmark file: its path below `benchmarks/golden/` and its origin."""

    path: str
    nuclide: GoldenNuclide | None = None

    def download(self) -> bytes:
        """Download the file content from its source."""
        if self.path == PB210_MEASURED:
            return pb210_json()
        if self.path == PU241_MEASURED:
            archive = fetch(pu241_figure.ARCHIVE_URL)
            return pu241_figure.pu241_json(archive) if archive else b""
        if self.path == TC99_MEASURED:
            archive = fetch(tc99_figure.ARCHIVE_URL)
            return tc99_figure.tc99_json(archive) if archive else b""
        if self.nuclide is None:
            return fetch(f"{IAEA_BASE}?fields=ground_states&nuclides=all")
        if self.path.startswith("ensdf/"):
            # Some files contain bytes that are not valid UTF-8, which the parsers require.
            raw = fetch(f"{LNHB_BASE}/{self.nuclide.lnhb_name}.txt")
            return raw.decode("utf-8", errors="replace").encode("utf-8")
        return livechart_json(self.nuclide)


def data_files() -> list[DataFile]:
    """List every benchmark file."""
    without_nuclide = (GROUND_STATES, PB210_MEASURED, PU241_MEASURED, TC99_MEASURED)
    files = [DataFile(path) for path in without_nuclide]
    for nuc in GOLDEN_MATRIX:
        files.append(DataFile(f"ensdf/{nuc.lnhb_name}.ens", nuc))
        files.append(DataFile(f"livechart/{nuc.iaea_id}.json", nuc))
    return files


def fetch(url: str) -> bytes:
    """Download a URL, with retries. A missing page (HTTP 404) returns empty bytes."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    error: Exception | None = None
    for attempt in range(RETRIES):
        if attempt:
            time.sleep(2.0**attempt)
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                body: bytes = response.read()
                return b"" if b"Page non trouv" in body else body
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return b""
            error = exc
        except OSError as exc:
            error = exc
    raise HarvestError(f"{url}: {error}")


def parse_csv_rows(text: str) -> list[dict[str, str]]:
    """Parse CSV text into row dictionaries. LiveChart answers "no data" without a header row."""
    cleaned = text.strip()
    if not cleaned or cleaned.startswith("<"):
        return []
    return [dict(row) for row in csv.DictReader(io.StringIO(cleaned))]


def undated(row: dict[str, str]) -> dict[str, str]:
    """Copy a LiveChart row without its download date."""
    return {key: value for key, value in row.items() if key.lower() != "extraction_date"}


def livechart_json(nuc: GoldenNuclide) -> bytes:
    """Download the LiveChart tables of one nuclide and join them into one JSON document."""
    payload: dict[str, Any] = {
        "nuclide": nuc.lnhb_name,
        "iaea_id": nuc.iaea_id,
        "regime": nuc.regime,
        "decay_rads": {},
        "bin_beta": {},
    }
    for rad_type in nuc.rad_types:
        for field in ("decay_rads", "bin_beta"):
            url = f"{IAEA_BASE}?fields={field}&nuclides={nuc.iaea_id}&rad_types={rad_type}"
            rows = parse_csv_rows(fetch(url).decode("utf-8"))
            if field == "decay_rads":
                # LiveChart returns these rows in a varying order.
                rows.sort(key=lambda row: json.dumps(undated(row), sort_keys=True))
            if rows:
                payload[field][rad_type] = rows
    return (json.dumps(payload, indent=2) + "\n").encode("utf-8")


def xlsx_rows(content: bytes, sheet: int) -> list[dict[str, str]]:
    """Read one worksheet (counted from 1). Each row maps a column letter to the cell text."""
    with zipfile.ZipFile(io.BytesIO(content)) as book:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in book.namelist():
            root = ElementTree.fromstring(book.read("xl/sharedStrings.xml"))
            shared = ["".join(t.text or "" for t in si.iter(f"{XLSX_NS}t")) for si in root]
        root = ElementTree.fromstring(book.read(f"xl/worksheets/sheet{sheet}.xml"))
    rows = []
    for row in root.iter(f"{XLSX_NS}row"):
        cells = {}
        for cell in row:
            text = "".join(t.text or "" for t in cell.iter() if t.tag != f"{XLSX_NS}f")
            if cell.get("t") == "s":
                text = shared[int(text)]
            cells[cell.get("r", "").rstrip("0123456789")] = text
        rows.append(cells)
    return rows


def pb210_json() -> bytes:
    """Convert the published 210Pb measurement to one JSON document.

    Kept: the measured counts with their errors, the fitted components at the same energies, and
    the calculated exchange correction. The published values are not changed.
    """
    spectrum = fetch(f"{PB210_BASE}/figure4.xlsx/content")
    exchange = fetch(f"{PB210_BASE}/EDFig4.xlsx/content")
    if not spectrum or not exchange:
        return b""
    data = xlsx_rows(spectrum, 1)[1:]
    components: dict[str, dict[str, float]] = {}
    for row in xlsx_rows(spectrum, 3)[1:]:
        if row.get("C"):
            components.setdefault(row["A"], {})[f"{float(row['B']):.2f}"] = float(row["C"])
    keys = [f"{float(row['A']):.2f}" for row in data]
    # The numeric rows follow a title and a header row.
    table = [r for r in xlsx_rows(exchange, 1) if r.get("A", "").replace(".", "", 1).isdigit()]
    payload = {
        "source": "https://doi.org/10.5281/zenodo.24352767",
        "license": "CC-BY-4.0",
        "energy_kev": [float(row["A"]) for row in data],
        "counts": [float(row["B"]) for row in data],
        "error_counts": [float(row["E"]) for row in data],
        "components": {
            name: [values.get(key, 0.0) for key in keys] for name, values in components.items()
        },
        "exchange_energy_kev": [float(row["A"]) for row in table],
        "exchange_percent": [float(row["O"]) for row in table],
    }
    return (json.dumps(payload, indent=1) + "\n").encode("utf-8")


def checksum(path: str, content: bytes) -> str:
    """Compute the SHA-256 checksum of a file.

    LiveChart stamps each row with the download date. The checksum of these files leaves the
    date out, so that it changes only when the data changes.
    """
    if path.startswith("livechart/"):
        payload = json.loads(content)
        for field in ("decay_rads", "bin_beta"):
            payload[field] = {k: [undated(r) for r in rows] for k, rows in payload[field].items()}
        content = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def sync_file(file: DataFile, out: Path, expected: str) -> str:
    """Make sure that a local file matches its checksum. Return an error message or ""."""
    target = out / file.path
    if target.exists() and checksum(file.path, target.read_bytes()) == expected:
        return ""
    try:
        content = file.download()
    except (HarvestError, FigureError) as exc:
        return str(exc)
    if not content:
        return f"{file.path}: no longer available at the source"
    if checksum(file.path, content) != expected:
        return f"{file.path}: the data at the source has changed"
    write_atomic(target, content)
    return ""


def write_atomic(target: Path, content: bytes) -> None:
    """Write a file so that an interrupted run leaves no partial file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(content)
    partial.replace(target)


def sync(out: Path) -> int:
    """Download missing files and verify all files against the manifest."""
    known = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["files"]
    files = [f for f in data_files() if f.path in known]
    with ThreadPoolExecutor(WORKERS) as pool:
        errors = [e for e in pool.map(lambda f: sync_file(f, out, known[f.path]), files) if e]
    if len(files) != len(known):
        errors.append("the manifest and GOLDEN_MATRIX list different files")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        print(
            f"{len(errors)} problem(s). If a source has changed, run with --update, then review "
            "the manifest and the benchmark limits.",
            file=sys.stderr,
        )
        return 1
    print(f"{len(files)} benchmark files present and verified")
    return 0


def update(out: Path) -> int:
    """Download all files again and rewrite the manifest."""
    files = data_files()
    with ThreadPoolExecutor(WORKERS) as pool:
        contents = list(pool.map(DataFile.download, files))
    known: dict[str, str] = {}
    for file, content in zip(files, contents, strict=True):
        if content:
            write_atomic(out / file.path, content)
            known[file.path] = checksum(file.path, content)
    manifest = {
        "schema_version": 2,
        "sources": {
            "iaea_livechart": IAEA_BASE,
            "lnhb_ddep": LNHB_BASE,
            "zenodo_pb210": PB210_BASE,
            "arxiv_pu241": pu241_figure.ARCHIVE_URL,
            "arxiv_tc99": tc99_figure.ARCHIVE_URL,
        },
        "files": known,
        "nuclides": [
            {
                "nuclide": nuc.lnhb_name,
                "iaea_id": nuc.iaea_id,
                "ensdf_file": ensdf if (ensdf := f"ensdf/{nuc.lnhb_name}.ens") in known else None,
            }
            for nuc in GOLDEN_MATRIX
        ],
    }
    text = json.dumps(manifest, indent=2) + "\n"
    write_atomic(out / "manifest.json", text.encode("utf-8"))
    print(f"{len(known)} benchmark files downloaded, manifest rewritten")
    return 0


def main() -> int:
    """Run the command line interface."""
    parser = argparse.ArgumentParser(description="Download and verify the benchmark data.")
    parser.add_argument(
        "--update", action="store_true", help="download all files again and rewrite the manifest"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "benchmarks" / "golden",
        help="directory that holds the manifest and the data",
    )
    args = parser.parse_args()
    return update(args.out) if args.update else sync(args.out)


if __name__ == "__main__":
    sys.exit(main())
