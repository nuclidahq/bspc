"""Run the official LNHB BetaShape binary locally as a regression oracle.

Given a local BetaShape installation (via `BSINSTALL` or `--betashape-bin`),
runs BetaShape on every ENSDF file in `benchmarks/golden/ensdf/` and stores
the resulting CSV spectra and summary outputs in `benchmarks/oracle/`.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path


def resolve_betashape_binary(explicit: Path | None) -> Path:
    """Locate the `betashape` executable from CLI flag, BSINSTALL, or PATH."""
    if explicit is not None:
        return explicit
    bsinstall = os.environ.get("BSINSTALL")
    if bsinstall:
        candidate = Path(bsinstall) / "betashape"
        if candidate.is_file():
            return candidate
    found = shutil.which("betashape")
    if found:
        return Path(found)
    msg = (
        "BetaShape binary not found. Download from "
        "https://github.com/IAEA-NSDDNetwork/BetaShape/releases/latest "
        "and pass --betashape-bin or set BSINSTALL."
    )
    raise FileNotFoundError(msg)


def run_oracle(
    betashape_bin: Path,
    ensdf_dir: Path,
    output_dir: Path,
    energy_step_kev: float = 1.0,
) -> int:
    """Run BetaShape on every `.ens` file in ensdf_dir, returning count succeeded."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ensdf_files = sorted(ensdf_dir.glob("*.ens"))
    succeeded = 0
    for ens_path in ensdf_files:
        work_dir = output_dir / ens_path.stem
        work_dir.mkdir(parents=True, exist_ok=True)
        local_input = work_dir / ens_path.name
        shutil.copy2(ens_path, local_input)
        cmd = [
            str(betashape_bin),
            local_input.name,
            f"myEstep={energy_step_kev}",
            "-csv",
        ]
        result = subprocess.run(cmd, cwd=work_dir, capture_output=True, text=True, check=False)
        (work_dir / "stdout.log").write_text(result.stdout, encoding="utf-8")
        (work_dir / "stderr.log").write_text(result.stderr, encoding="utf-8")
        if result.returncode == 0:
            succeeded += 1
        else:
            print(f"[WARN] BetaShape exited {result.returncode} for {ens_path.name}")
    return succeeded


def main() -> None:
    """CLI entry point for the local BetaShape oracle runner."""
    parser = argparse.ArgumentParser(description="Run official BetaShape oracle on golden ENSDFs.")
    parser.add_argument("--betashape-bin", type=Path, default=None, help="Path to betashape binary")
    parser.add_argument("--energy-step-kev", type=float, default=1.0, help="Constant energy step")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    ensdf_dir = repo_root / "benchmarks" / "golden" / "ensdf"
    output_dir = repo_root / "benchmarks" / "oracle"

    binary = resolve_betashape_binary(args.betashape_bin)
    count = run_oracle(binary, ensdf_dir, output_dir, energy_step_kev=args.energy_step_kev)
    print(f"BetaShape oracle completed: {count} nuclides succeeded in {output_dir}")


if __name__ == "__main__":
    main()
