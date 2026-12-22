#!/usr/bin/env python3
"""Compute and plot the electron-(anti)neutrino energy spectrum of a beta decayer with `bspc`.

Usage examples:
    # Compute and save a plot to examples/Bi-210_neutrino_spectrum.png
    .venv/bin/python examples/neutrino_spectrum.py Bi-210

    # Open an interactive matplotlib window as well
    .venv/bin/python examples/neutrino_spectrum.py Sr-90 --show

    # Multi-branch / custom output path + uncertainty + CSV export
    .venv/bin/python examples/neutrino_spectrum.py Co-60 \
        --preset high_precision --uncertainty linear \
        --plot examples/Co-60_neutrino_spectrum.png --csv examples/Co-60_neutrino.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Literal

import bspc
import numpy as np
import numpy.typing as npt

EXAMPLES_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXAMPLES_DIR.parent
GOLDEN_ENSDF_DIR = REPO_ROOT / "benchmarks" / "golden" / "ensdf"
DEFAULT_REFERENCE_CSV = REPO_ROOT / "benchmarks" / "golden" / "ground_states_ame_am2013.csv"

PresetName = Literal["bare_fermi", "analytical", "standard_dirac", "high_precision", "dhfs"]


def make_physics_config(preset: PresetName) -> bspc.PhysicsConfig:
    """Return the `bspc.PhysicsConfig` corresponding to `preset`."""
    configs = {
        "bare_fermi": bspc.PhysicsConfig.bare_fermi,
        "analytical": bspc.PhysicsConfig.analytical,
        "standard_dirac": bspc.PhysicsConfig.standard_dirac,
        "high_precision": bspc.PhysicsConfig.high_precision,
        "dhfs": bspc.PhysicsConfig.dhfs,
    }
    return configs[preset]()


def resolve_ensdf_path(target: str) -> Path:
    """Accept either a path to an ENSDF file or a downloaded nuclide name like 'Bi-210'."""
    direct = Path(target)
    if direct.is_file():
        return direct

    candidate = GOLDEN_ENSDF_DIR / f"{target.removesuffix('.ens')}.ens"
    if candidate.is_file():
        return candidate

    available = ", ".join(sorted(p.stem for p in GOLDEN_ENSDF_DIR.glob("*.ens")))
    msg = (
        f"Could not find ENSDF file '{target}'. Downloaded nuclides: "
        f"{available or 'none (run tools/harvest_benchmarks.py)'}"
    )
    raise FileNotFoundError(msg)


def list_downloaded_decayers() -> None:
    """Print a table of all ENSDF decay datasets in benchmarks/golden/ensdf/."""
    ref_arg = str(DEFAULT_REFERENCE_CSV) if DEFAULT_REFERENCE_CSV.is_file() else None
    engine = bspc.SpectrumEngine(bspc.PhysicsConfig.bare_fermi(), ref_arg)
    probe_grid = bspc.EnergyGrid.linear_kev(0.0, 1.0, 2)

    print(
        f"{'Name':<8} {'Idx':>3}  {'Transition':<14} {'Nu':<10} "
        f"{'Class':<12} {'Branches':>8} {'Max E0 [keV]':>13}  {'DSID'}"
    )
    print("-" * 98)
    for path in sorted(GOLDEN_ENSDF_DIR.glob("*.ens")):
        for idx, ds in enumerate(bspc.DecayDataset.from_ensdf_file(str(path))):
            res = engine.compute(ds, probe_grid)
            if res.branches:
                modes = {b.mode for b in res.branches}
                nu = "anti-nu_e" if modes == {"BetaMinus"} else "nu_e"
                classes = ",".join(sorted({b.transition_class for b in res.branches}))
                max_e0 = max(b.endpoint_kev for b in res.branches)
                br_str = f"{len(res.branches)} beta"
            else:
                nu = "nu_e (EC)"
                classes = "Pure EC"
                max_e0 = 0.0
                br_str = f"{len(res.ec_branches)} EC"
            transition = f"{ds.parent} -> {ds.daughter}"
            print(
                f"{path.stem:<8} {idx:>3}  {transition:<14} {nu:<10} "
                f"{classes:<12} {br_str:>8} {max_e0:13.1f}  {ds.dsid}"
            )


def get_neutrino_spectrum(
    ensdf_path: str | Path,
    *,
    dataset_index: int = 0,
    preset: PresetName = "standard_dirac",
    points: int = 501,
    max_kev: float | None = None,
    reference_csv: str | Path | None = DEFAULT_REFERENCE_CSV,
) -> tuple[bspc.DecayDataset, bspc.DecayResult, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Compute the normalized continuous neutrino energy spectrum dN/dE_nu (in keV^-1).

    Returns `(dataset, result, energy_kev, neutrino_pdf_per_kev)`.
    """
    datasets = bspc.DecayDataset.from_ensdf_file(str(ensdf_path))
    if not datasets:
        msg = f"No beta/EC decay datasets found in {ensdf_path}"
        raise ValueError(msg)
    if not (0 <= dataset_index < len(datasets)):
        msg = f"Dataset index {dataset_index} out of range (file has {len(datasets)} datasets)"
        raise IndexError(msg)
    dataset = datasets[dataset_index]

    ref_arg = str(reference_csv) if reference_csv and Path(reference_csv).is_file() else None

    # Auto-detect the highest beta endpoint if max_kev was not provided
    if max_kev is None:
        probe_engine = bspc.SpectrumEngine(bspc.PhysicsConfig.bare_fermi(), ref_arg)
        probe_res = probe_engine.compute(dataset, bspc.EnergyGrid.linear_kev(0.0, 1.0, 2))
        if not probe_res.branches:
            msg = f"{dataset.dsid} has no beta-emission branches (pure Electron Capture)."
            raise ValueError(msg)
        max_endpoint = max(b.endpoint_kev for b in probe_res.branches)
        max_kev = max_endpoint * 1.02

    grid = bspc.EnergyGrid.linear_kev(0.0, max_kev, points)
    engine = bspc.SpectrumEngine(make_physics_config(preset), ref_arg)
    result = engine.compute(dataset, grid)

    return dataset, result, result.energy_kev, result.total_neutrino_pdf


def plot_neutrino_spectrum(
    dataset: bspc.DecayDataset,
    result: bspc.DecayResult,
    *,
    preset: str,
    sigma_nu_kev: float | None = None,
    include_beta: bool = True,
    out_path: Path | None = None,
    show: bool = False,
) -> None:
    """Plot the neutrino energy spectrum (and optional companion beta spectrum) with Matplotlib."""
    try:
        import matplotlib
    except ModuleNotFoundError as exc:
        msg = "Matplotlib is required for plotting. Install it with: pip install 'bspc[examples]'"
        raise SystemExit(msg) from exc

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    energy_kev = result.energy_kev
    nu_pdf = result.total_neutrino_pdf
    beta_pdf = result.total_beta_pdf

    is_beta_minus = all(b.mode == "BetaMinus" for b in result.branches)
    is_beta_plus = all(b.mode == "BetaPlus" for b in result.branches)
    if is_beta_minus:
        nu_symbol = r"\bar{\nu}_e"
        beta_symbol = r"\beta^-"
    elif is_beta_plus:
        nu_symbol = r"\nu_e"
        beta_symbol = r"\beta^+"
    else:
        nu_symbol = r"\nu_e / \bar{\nu}_e"
        beta_symbol = r"\beta^\pm"

    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=160)

    # Total neutrino PDF
    ax.plot(
        energy_kev,
        nu_pdf,
        color="#1d4ed8",
        linewidth=2.2,
        label=rf"Total ${nu_symbol}$ spectrum $dN/dE_\nu$",
    )
    ax.fill_between(energy_kev, 0.0, nu_pdf, color="#3b82f6", alpha=0.16)

    # Per-branch breakdown when there are multiple beta branches
    branches = result.branches
    total_intensity = sum(b.intensity_percent for b in branches)
    if len(branches) > 1 and total_intensity > 0.0:
        for idx, branch in enumerate(branches, start=1):
            weight = branch.intensity_percent / total_intensity
            ax.plot(
                energy_kev,
                weight * branch.neutrino_pdf,
                linestyle=":",
                linewidth=1.4,
                alpha=0.85,
                label=(
                    f"Branch {idx} ({branch.transition_class}, "
                    f"$E_0={branch.endpoint_kev:.1f}$ keV, $I={branch.intensity_percent:.2f}\\%$)"
                ),
            )

    # Optional companion beta kinetic-energy spectrum for comparison
    if include_beta:
        ax.plot(
            energy_kev,
            beta_pdf,
            color="#dc2626",
            linestyle="--",
            linewidth=1.6,
            alpha=0.85,
            label=rf"Companion ${beta_symbol}$ spectrum $dN/dE_\beta$",
        )

    # Mean neutrino energy marker
    mean_nu = result.neutrino_mean_energy_kev
    if sigma_nu_kev is not None:
        mean_label = rf"$\langle E_\nu \rangle = {mean_nu:.2f} \pm {sigma_nu_kev:.2f}$ keV"
    else:
        mean_label = rf"$\langle E_\nu \rangle = {mean_nu:.2f}$ keV"
    ax.axvline(mean_nu, color="#1e3a8a", linestyle="-.", linewidth=1.4, label=mean_label)

    ax.set_title(
        f"{dataset.parent} $\\rightarrow$ {dataset.daughter} Neutrino Spectrum "
        f"({dataset.dsid}, preset: {preset})",
        fontsize=11.5,
        pad=10,
    )
    ax.set_xlabel("Energy $E$ [keV]", fontsize=10.5)
    ax.set_ylabel(r"Normalized probability density $dN/dE$ [$\mathrm{keV}^{-1}$]", fontsize=10.5)
    ax.set_xlim(float(energy_kev[0]), float(energy_kev[-1]))
    ax.set_ylim(bottom=0.0)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200)
        print(f"\nSaved plot to {out_path}")

    if show:
        plt.show()

    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "target",
        nargs="?",
        default="Bi-210",
        help="Path to an ENSDF file or downloaded nuclide name (default: Bi-210)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all downloaded ENSDF decay datasets and exit",
    )
    parser.add_argument(
        "--dataset",
        type=int,
        default=0,
        help="Dataset index within the ENSDF file (e.g. 0 or 1 for Cu-64 / K-40; default: 0)",
    )
    parser.add_argument(
        "--preset",
        choices=["bare_fermi", "analytical", "standard_dirac", "high_precision", "dhfs"],
        default="standard_dirac",
        help="Physics preset (default: standard_dirac)",
    )
    parser.add_argument(
        "--points",
        type=int,
        default=501,
        help="Number of uniform energy grid points (default: 501)",
    )
    parser.add_argument(
        "--max-kev",
        type=float,
        default=None,
        help="Grid upper bound in keV (default: 1.02 * highest branch endpoint)",
    )
    parser.add_argument(
        "--uncertainty",
        choices=["none", "linear", "mc"],
        default="none",
        help="Optional 1-sigma uncertainty propagation on <E_nu> (default: none)",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=None,
        help="Output image path (default: examples/<nuclide>_neutrino_spectrum.png)",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip saving a plot image",
    )
    parser.add_argument(
        "--no-beta",
        action="store_true",
        help="Omit the companion beta kinetic-energy curve from the plot",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open an interactive Matplotlib window",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional path to export (energy_kev, neutrino_pdf_per_kev, beta_pdf_per_kev) as CSV",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list:
        list_downloaded_decayers()
        return

    ensdf_path = resolve_ensdf_path(args.target)

    dataset, result, energy_kev, neutrino_pdf = get_neutrino_spectrum(
        ensdf_path,
        dataset_index=args.dataset,
        preset=args.preset,
        points=args.points,
        max_kev=args.max_kev,
    )

    sigma_nu_kev: float | None = None
    if args.uncertainty != "none":
        ref_arg = str(DEFAULT_REFERENCE_CSV) if DEFAULT_REFERENCE_CSV.is_file() else None
        engine = bspc.SpectrumEngine(make_physics_config(args.preset), ref_arg)
        grid = bspc.EnergyGrid.from_list(energy_kev.tolist())
        n_samples = 0 if args.uncertainty == "linear" else 50
        unc = engine.compute_with_uncertainty(dataset, grid, n_samples=n_samples)
        sigma_nu_kev = unc.neutrino_mean_energy_sigma_kev

    norm = float(np.trapezoid(neutrino_pdf, energy_kev))
    peak_idx = int(np.argmax(neutrino_pdf))
    flavors = {"anti-nu_e" if b.mode == "BetaMinus" else "nu_e" for b in result.branches}

    print(f"Dataset:        {dataset.dsid}")
    print(f"Transition:     {dataset.parent} -> {dataset.daughter} ({', '.join(sorted(flavors))})")
    print(f"Physics preset: {args.preset}")
    if sigma_nu_kev is not None:
        print(f"<E_nu>:         {result.neutrino_mean_energy_kev:.4f} +/- {sigma_nu_kev:.4f} keV")
    else:
        print(f"<E_nu>:         {result.neutrino_mean_energy_kev:.4f} keV")
    print(f"<E_beta>:       {result.mean_energy_kev:.4f} keV")
    print(
        f"Peak dN/dE_nu:  {neutrino_pdf[peak_idx]:.6e} keV^-1 "
        f"at E_nu = {energy_kev[peak_idx]:.2f} keV"
    )
    print(f"Integral check: {norm:.6f}")

    print("\nContinuous beta-neutrino branches:")
    for idx, b in enumerate(result.branches, start=1):
        nu_type = "anti-nu_e" if b.mode == "BetaMinus" else "nu_e"
        mean_nu = max(b.endpoint_kev - b.mean_energy_kev, 0.0)
        print(
            f"  [{idx}] {nu_type:<9} | class={b.transition_class:<7} "
            f"| I={b.intensity_percent:7.3f}% | E0={b.endpoint_kev:9.3f} keV "
            f"| <E_nu>={mean_nu:9.3f} keV"
        )

    if result.ec_branches:
        print("\nDiscrete Electron-Capture monoenergetic nu_e branches (E_nu ~ Q_EC* - B_shell):")
        for idx, ec in enumerate(result.ec_branches, start=1):
            print(
                f"  [EC {idx}] I={ec.intensity_percent:7.3f}% | Q_EC*={ec.q_ec_star_kev:9.3f} keV "
                f"| P_K={ec.p_k:.4f}, P_L={ec.p_l:.4f}, P_M={ec.p_m:.4f}"
            )

    if args.csv is not None:
        beta_pdf = result.total_beta_pdf
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["energy_kev", "neutrino_pdf_per_kev", "beta_pdf_per_kev"])
            for e_val, nu_val, b_val in zip(energy_kev, neutrino_pdf, beta_pdf, strict=True):
                writer.writerow([f"{e_val:.6f}", f"{nu_val:.8e}", f"{b_val:.8e}"])
        print(f"\nSaved {len(energy_kev)}-point spectrum to {args.csv}")

    if not args.no_plot or args.show:
        default_plot = EXAMPLES_DIR / f"{ensdf_path.stem}_neutrino_spectrum.png"
        plot_path = None if args.no_plot else (args.plot or default_plot)
        plot_neutrino_spectrum(
            dataset,
            result,
            preset=args.preset,
            sigma_nu_kev=sigma_nu_kev,
            include_beta=not args.no_beta,
            out_path=plot_path,
            show=args.show,
        )


if __name__ == "__main__":
    main()
