"""Harvest open nuclear decay benchmark datasets for bspc validation.

Downloads and checksums:
1. IAEA LiveChart ground states (AME2020 + NUBASE2020 + Angeli-Marinova 2013 RMS radii).
2. DDEP ENSDF files from LNHB (https://www.lnhb.fr/nuclides/{Sym}-{A}.txt).
3. IAEA LiveChart evaluated binned beta/neutrino spectra (`bin_beta`) and
   branch observables (`decay_rads`) for the Golden Nuclide Matrix.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

USER_AGENT = "bspc-benchmark-harvester/0.1 (+https://github.com/nuclidahq/bspc)"
IAEA_BASE = "https://www-nds.iaea.org/relnsd/v1/data"
LNHB_BASE = "https://www.lnhb.fr/nuclides"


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
)


def sha256_bytes(data: bytes) -> str:
    """Compute hexadecimal SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def parse_csv_rows(text: str) -> list[dict[str, str]]:
    """Parse CSV text into a list of stripped-key row dictionaries."""
    cleaned = text.strip()
    if not cleaned or cleaned.startswith("<!DOCTYPE") or cleaned.startswith("<html"):
        return []
    reader = csv.DictReader(io.StringIO(cleaned))
    return [dict(row) for row in reader]


def fetch_text(client: httpx.Client, url: str, retries: int = 3) -> str | None:
    """Fetch UTF-8 text from URL with retries, returning None on HTTP 404 or timeout."""
    for _ in range(retries):
        try:
            resp = client.get(url, follow_redirects=True)
            if resp.status_code != 200:
                return None
            return resp.text
        except httpx.HTTPError:
            continue
    return None


def harvest(output_dir: Path) -> dict[str, Any]:
    """Harvest all Golden Nuclide benchmark datasets into output_dir (resumable)."""
    ensdf_dir = output_dir / "ensdf"
    livechart_dir = output_dir / "livechart"
    ensdf_dir.mkdir(parents=True, exist_ok=True)
    livechart_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "sources": {
            "iaea_livechart": IAEA_BASE,
            "lnhb_ddep": LNHB_BASE,
        },
        "files": {},
        "nuclides": [],
    }

    headers = {"User-Agent": USER_AGENT}
    with httpx.Client(headers=headers, timeout=20.0) as client:
        # 1. Ground states (AME2020 + NUBASE2020 + Angeli-Marinova 2013 charge radii)
        gs_url = f"{IAEA_BASE}?fields=ground_states&nuclides=all"
        gs_path = output_dir / "ground_states_ame_am2013.csv"
        if gs_path.exists():
            gs_bytes = gs_path.read_bytes()
            gs_text: str | None = gs_bytes.decode("utf-8")
        else:
            gs_text = fetch_text(client, gs_url)
            if gs_text is not None:
                gs_bytes = gs_text.encode("utf-8")
                gs_path.write_bytes(gs_bytes)
        if gs_text is not None:
            manifest["files"]["ground_states_ame_am2013.csv"] = {
                "url": gs_url,
                "sha256": sha256_bytes(gs_bytes),
                "bytes": len(gs_bytes),
                "rows": len(parse_csv_rows(gs_text)),
            }

        # 2. Golden Nuclide Matrix
        for nuc in GOLDEN_MATRIX:
            entry: dict[str, Any] = {
                "nuclide": nuc.lnhb_name,
                "iaea_id": nuc.iaea_id,
                "regime": nuc.regime,
                "ensdf_file": None,
                "livechart_file": None,
                "spectra_bins": {},
                "decay_branches": {},
            }

            # 2a. LNHB DDEP ENSDF file
            ensdf_url = f"{LNHB_BASE}/{nuc.lnhb_name}.txt"
            rel = f"ensdf/{nuc.lnhb_name}.ens"
            ensdf_path = output_dir / rel
            if ensdf_path.exists():
                raw = ensdf_path.read_bytes()
                entry["ensdf_file"] = rel
                manifest["files"][rel] = {
                    "url": ensdf_url,
                    "sha256": sha256_bytes(raw),
                    "bytes": len(raw),
                }
            else:
                ensdf_text = fetch_text(client, ensdf_url)
                if ensdf_text is not None and "Page non trouv" not in ensdf_text:
                    raw = ensdf_text.encode("utf-8")
                    ensdf_path.write_bytes(raw)
                    entry["ensdf_file"] = rel
                    manifest["files"][rel] = {
                        "url": ensdf_url,
                        "sha256": sha256_bytes(raw),
                        "bytes": len(raw),
                    }

            # 2b. IAEA LiveChart decay_rads + bin_beta
            lc_rel = f"livechart/{nuc.iaea_id}.json"
            lc_path = output_dir / lc_rel
            if lc_path.exists():
                lc_bytes = lc_path.read_bytes()
                lc_payload = json.loads(lc_bytes.decode("utf-8"))
                for rt, rows in lc_payload.get("decay_rads", {}).items():
                    entry["decay_branches"][rt] = len(rows)
                for rt, rows in lc_payload.get("bin_beta", {}).items():
                    entry["spectra_bins"][rt] = len(rows)
            else:
                lc_payload = {
                    "nuclide": nuc.lnhb_name,
                    "iaea_id": nuc.iaea_id,
                    "regime": nuc.regime,
                    "decay_rads": {},
                    "bin_beta": {},
                }
                for rt in nuc.rad_types:
                    dr_url = f"{IAEA_BASE}?fields=decay_rads&nuclides={nuc.iaea_id}&rad_types={rt}"
                    dr_text = fetch_text(client, dr_url)
                    dr_rows = parse_csv_rows(dr_text) if dr_text else []
                    if dr_rows:
                        lc_payload["decay_rads"][rt] = dr_rows
                        entry["decay_branches"][rt] = len(dr_rows)

                    bb_url = f"{IAEA_BASE}?fields=bin_beta&nuclides={nuc.iaea_id}&rad_types={rt}"
                    bb_text = fetch_text(client, bb_url)
                    bb_rows = parse_csv_rows(bb_text) if bb_text else []
                    if bb_rows:
                        lc_payload["bin_beta"][rt] = bb_rows
                        entry["spectra_bins"][rt] = len(bb_rows)

                lc_bytes = (json.dumps(lc_payload, indent=2) + "\n").encode("utf-8")
                lc_path.write_bytes(lc_bytes)
            entry["livechart_file"] = lc_rel
            manifest["files"][lc_rel] = {
                "sha256": sha256_bytes(lc_bytes),
                "bytes": len(lc_bytes),
            }
            manifest["nuclides"].append(entry)

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    """CLI entry point for benchmark harvesting."""
    repo_root = Path(__file__).resolve().parent.parent
    out = repo_root / "benchmarks" / "golden"
    manifest = harvest(out)
    ensdf_count = sum(1 for n in manifest["nuclides"] if n["ensdf_file"])
    spec_count = sum(1 for n in manifest["nuclides"] if n["spectra_bins"])
    gs_rows = manifest["files"].get("ground_states_ame_am2013.csv", {}).get("rows", 0)
    print(
        f"Harvested {len(manifest['nuclides'])} nuclides: "
        f"{ensdf_count} LNHB ENSDF files, {spec_count} LiveChart binned spectra, "
        f"ground states rows={gs_rows}"
    )


if __name__ == "__main__":
    main()
