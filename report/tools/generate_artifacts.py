"""Generate publication-quality vector figures and LaTeX tables for the bspc benchmark report."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import bspc
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.use("Agg")
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.bbox": "tight",
    }
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
REPORT_JSON = REPO_ROOT / "benchmarks" / "report.json"
GOLDEN_DIR = REPO_ROOT / "benchmarks" / "golden"
BUILD_DIR = REPO_ROOT / "report" / "build"
FIG_DIR = BUILD_DIR / "figures"
TAB_DIR = BUILD_DIR / "tables"

COLOR_OK = "#1F7A4D"
COLOR_WARN = "#B86E00"
COLOR_BAD = "#C0392B"
COLOR_RUST = "#2A78D6"
COLOR_DIRAC = "#EB6834"
COLOR_HP = "#1F9E74"
COLOR_GRAY = "#5F5E5A"


def latex_nuclide(name: str) -> str:
    """Convert 'Sr-90' or '55Fe' into LaTeX '$^{90}\\text{Sr}$'."""
    m1 = re.fullmatch(r"([A-Za-z]+)-(\d+)", name.strip())
    if m1:
        sym, mass = m1.groups()
        return f"\\nuc{{{sym}}}{{{mass}}}"
    m2 = re.fullmatch(r"(\d+)([A-Za-z]+)", name.strip())
    if m2:
        mass, sym = m2.groups()
        return f"\\nuc{{{sym}}}{{{mass}}}"
    return name


def color_err_pct(val: float) -> str:
    """Color-code a relative percentage error for LaTeX tables."""
    if val <= 1.0:
        return f"\\textcolor{{ok}}{{{val:.2f}\\%}}"
    if val <= 3.0:
        return f"\\textcolor{{warn}}{{{val:.2f}\\%}}"
    return f"\\textcolor{{bad}}{{{val:.2f}\\%}}"


def color_pk_err(val: float) -> str:
    """Color-code an absolute P_K error for LaTeX tables."""
    if val <= 0.01:
        return f"\\textcolor{{ok}}{{{val:.4f}}}"
    if val <= 0.025:
        return f"\\textcolor{{warn}}{{{val:.4f}}}"
    return f"\\textcolor{{bad}}{{{val:.4f}}}"


def write_tables(report: dict[str, Any]) -> None:
    """Write auto-generated LaTeX booktabs tables from benchmarks/report.json."""
    s = report["beta_summary"]
    ec_rows = report["ec_results"]
    max_pk_err = max(r["pk_abs_err"] for r in ec_rows)
    med_pk_err = float(np.median([r["pk_abs_err"] for r in ec_rows]))

    # 1. Executive summary KPIs
    kpi_lines = [
        r"\begin{tabular}{lr}",
        r"\toprule",
        r"\textbf{Validation / Performance Metric} & \textbf{Measured Result} \\",
        r"\midrule",
        f"Golden $\\beta^-/\\beta^+$ spectra validated (IAEA LiveChart + LNHB DDEP) & \\textbf{{{s['nuclide_spectra']}}} \\\\",
        f"Electron-capture \\& mixed $\\beta^+/\\text{{EC}}$ nuclides validated & \\textbf{{{len(ec_rows)}}} \\\\",
        f"Median $|\\Delta \\Eavg|$ — \\texttt{{FastAnalytical}} & \\textbf{{{s['analytical_median_err_pct']:.2f}\\%}} \\\\",
        f"Median $|\\Delta \\Eavg|$ — \\texttt{{StandardDirac}} & \\textbf{{{s['dirac_median_err_pct']:.2f}\\%}} \\\\",
        f'Median $|\\Delta \\Eavg|$ — \\texttt{{HighPrecision}} (L\\"owdin) & \\textbf{{{s["high_prec_median_err_pct"]:.2f}\\%}} \\\\',
        f"Maximum $|\\Delta \\Eavg|$ across all {s['nuclide_spectra']} spectra (\\texttt{{StandardDirac}}) & \\textbf{{{s['dirac_max_err_pct']:.2f}\\%}} \\\\",
        f"Median differential spectrum correlation ($r$ vs.\\ IAEA \\texttt{{bin\\_beta}}) & \\textbf{{{s['dirac_median_pearson_r']:.5f}}} \\\\",
        f"Median Total Variation distance ($\\tfrac{{1}}{{2}}\\int |p_{{\\text{{bspc}}}} - p_{{\\text{{IAEA}}}}|\\,dE$) & \\textbf{{{s['dirac_median_tv_distance']:.4f}}} \\\\",
        f"Median / Max EC $K$-capture error $|\\Delta P_K|$ ({len(ec_rows)} nuclides) & \\textbf{{{med_pk_err:.4f} / {max_pk_err:.4f}}} \\\\",
        f"Max energy-conservation residual $|\\Eavg + \\Enu - E_0|$ & \\textbf{{{s['max_energy_conservation_err_kev']:.2e}\\,keV}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (TAB_DIR / "summary_kpis.tex").write_text("\n".join(kpi_lines) + "\n", encoding="utf-8")

    # 2. Full beta table (multi-page longtable for 40+ spectra)
    regime_labels = {
        "allowed": "Allowed",
        "allowed_low_e": "Allowed (low-$E$)",
        "allowed_high_z": "Allowed (high-$Z$)",
        "exchange_low_e": "Exchange (low-$E$)",
        "exchange_low_e_high_z": "Exchange (low-$E$, high-$Z$)",
        "unique_1st": "1st unique forb.",
        "unique_2nd": "2nd unique forb.",
        "unique_3rd": "3rd unique forb.",
        "non_unique_1st": "1st non-unique",
        "non_unique_1st_low_e": "1st non-unique (low-$E$)",
        "non_unique_2nd": "2nd non-unique",
        "non_unique_3rd": "3rd non-unique",
        "non_unique_4th": "4th non-unique",
        "beta_plus_allowed": "Allowed $\\beta^+$",
        "beta_plus_ec": "Mixed $\\beta^+/\\text{EC}$",
        "mixed_bm_bp_ec": "Mixed $\\beta^-/\\beta^+/\\text{EC}$",
    }
    header_row = (
        r"\textbf{Nuclide} & \textbf{Mode} & \textbf{Regime} & \textbf{Ref $\Eavg$} & "
        r"\textbf{Analytical} & \textbf{Dirac} & \textbf{HighPrec} & "
        r"\textbf{IAEA $r$} & \textbf{TV} \\"
    )
    subheader_row = r" & & & (keV) & (rel.\ err) & (rel.\ err) & (rel.\ err) & & dist \\"
    beta_lines = [
        r"{\footnotesize",
        r"\setlength{\tabcolsep}{3.8pt}",
        r"\begin{longtable}{lllrrrrrr}",
        (
            f"\\caption{{Complete {s['nuclide_spectra']}-spectrum beta-minus and beta-plus "
            r"validation table. Mean-energy errors are relative to evaluated mean energies; $r$ and "
            r"TV are relative to IAEA LiveChart \texttt{bin\_beta}. Errors are color-coded: "
            r"\textcolor{ok}{$\le 1\%$}, \textcolor{warn}{$1$--$3\%$}, \textcolor{bad}{$>3\%$}.}"
        ),
        r"\label{tab:beta_full} \\",
        r"\toprule",
        header_row,
        subheader_row,
        r"\midrule",
        r"\endfirsthead",
        r"\multicolumn{9}{c}{\tablename\ \thetable{} -- \textit{Continued from previous page}} \\",
        r"\toprule",
        header_row,
        subheader_row,
        r"\midrule",
        r"\endhead",
        r"\midrule",
        r"\multicolumn{9}{r}{\textit{Continued on next page}} \\",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]
    for r in report["beta_results"]:
        mode_tex = r"$\beta^-$" if r["mode"] == "beta-" else r"$\beta^+$"
        reg_tex = regime_labels.get(r["regime"], r["regime"].replace("_", " "))
        beta_lines.append(
            f"{latex_nuclide(r['nuclide'])} & {mode_tex} & {reg_tex} & "
            f"{r['ref_mean_kev']:.2f} & "
            f"{color_err_pct(r['analytical_err_pct'])} & "
            f"{color_err_pct(r['dirac_err_pct'])} & "
            f"{color_err_pct(r['high_prec_err_pct'])} & "
            f"{r['dirac_pearson_r']:.5f} & {r['dirac_tv_distance']:.4f} \\\\"
        )
    beta_lines += [r"\end{longtable}", r"}"]
    (TAB_DIR / "beta_table.tex").write_text("\n".join(beta_lines) + "\n", encoding="utf-8")

    # 3. EC table
    ec_lines = [
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        (
            r"\textbf{Nuclide} & \textbf{$E_{\text{lvl}}$} & \textbf{Ref $P_K$} & "
            r"\textbf{\texttt{bspc} $P_K$} & \textbf{$|\Delta P_K|$} & \textbf{Ref $P_L$} & "
            r"\textbf{\texttt{bspc} $P_L$} & \textbf{\texttt{bspc} $P_M$} & "
            r"\textbf{$\text{EC}/\beta^+$ (Ref/\texttt{bspc})} \\"
        ),
        r" & (keV) & & & & & & & \\",
        r"\midrule",
    ]
    for r in ec_rows:
        ref_pl = f"{r['ref_pl']:.4f}" if r["ref_pl"] is not None else "---"
        if r["ref_ec_bp"] is not None and r["dirac_ec_bp"] is not None:
            ec_bp = f"{r['ref_ec_bp']:.3f} / {r['dirac_ec_bp']:.3f}"
        else:
            ec_bp = "---"
        ec_lines.append(
            f"{latex_nuclide(r['nuclide'])} & {r['daughter_level_kev']:.1f} & "
            f"{r['ref_pk']:.4f} & {r['dirac_pk']:.4f} & {color_pk_err(r['pk_abs_err'])} & "
            f"{ref_pl} & {r['dirac_pl']:.4f} & {r['dirac_pm']:.4f} & {ec_bp} \\\\"
        )
    ec_lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB_DIR / "ec_table.tex").write_text("\n".join(ec_lines) + "\n", encoding="utf-8")

    # 4. Performance table
    perf_lines = [
        r"\footnotesize",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"\textbf{Benchmark (Release Mode)} & \textbf{Latency (ms/iter)} & \textbf{Throughput} \\",
        r"\midrule",
    ]
    for p in report["performance"]:
        name = p["benchmark"].replace("_", r"\_").replace("Lowdin", r"L\"owdin")
        tp = p["throughput"].replace("_", r"\_")
        perf_lines.append(f"{name} & {p['ms_per_iter']:.3f} & {tp} \\\\")
    perf_lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB_DIR / "perf_table.tex").write_text("\n".join(perf_lines) + "\n", encoding="utf-8")


def plot_spectra_overlays() -> None:
    """Plot 2x3 differential spectrum overlays (bspc StandardDirac vs. IAEA bin_beta)."""
    engine = bspc.SpectrumEngine(
        bspc.PhysicsConfig.standard_dirac(),
        reference_csv_path=str(GOLDEN_DIR / "ground_states_ame_am2013.csv"),
    )

    panels = [
        ("P-32.ens", "32p", "bm", r"$^{32}\mathrm{P}$ (Allowed $\beta^-$)"),
        ("Pu-241.ens", "241pu", "bm", r"$^{241}\mathrm{Pu}$ (Low-$E$ High-$Z$ Exchange)"),
        ("Sr-90.ens", "90sr", "bm", r"$^{90}\mathrm{Sr}$ (1st Unique Forbidden)"),
        ("K-40.ens", "40k", "bm", r"$^{40}\mathrm{K}$ (3rd Unique Forbidden)"),
        ("Bi-210.ens", "210bi", "bm", r"$^{210}\mathrm{Bi}$ (1st Non-Unique Forbidden)"),
        ("Cu-64.ens", "64cu", "bp", r"$^{64}\mathrm{Cu}$ (Positron $\beta^+$)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.2))
    for ax, (ens_file, iaea_id, rt_key, title) in zip(axes.flat, panels, strict=True):
        datasets = bspc.DecayDataset.from_ensdf_file(str(GOLDEN_DIR / "ensdf" / ens_file))
        if rt_key == "bm":
            ds = next((d for d in datasets if "B-" in d.dsid.upper()), datasets[0])
        else:
            ds = next(
                (d for d in datasets if "EC" in d.dsid.upper() or "B+" in d.dsid.upper()),
                datasets[0],
            )

        lc = json.loads((GOLDEN_DIR / "livechart" / f"{iaea_id}.json").read_text(encoding="utf-8"))
        rows = lc["bin_beta"][rt_key]
        xs_list: list[float] = []
        ys_list: list[float] = []
        for row in rows:
            e = float(row["bin_en"])
            y = float(row["dn_de"])
            if e > 0.0 and y >= 0.0 and (not xs_list or e > xs_list[-1]):
                xs_list.append(e)
                ys_list.append(y)
        xs = np.array(xs_list, dtype=np.float64)
        ys_ref = np.array(ys_list, dtype=np.float64)
        ys_ref /= np.trapezoid(ys_ref, xs)

        grid = bspc.EnergyGrid.from_list(xs_list)
        res = engine.compute(ds, grid)
        ys_bspc = np.asarray(res.total_beta_pdf, dtype=np.float64)
        ys_bspc /= np.trapezoid(ys_bspc, xs)

        r_val = float(np.corrcoef(ys_bspc, ys_ref)[0, 1])
        tv_val = float(0.5 * np.trapezoid(np.abs(ys_bspc - ys_ref), xs))

        ax.plot(xs, ys_ref, color=COLOR_GRAY, lw=2.2, alpha=0.75, label="IAEA LiveChart")
        ax.plot(xs, ys_bspc, color=COLOR_DIRAC, lw=1.4, ls="--", label="bspc (StandardDirac)")
        ax.set_title(title, pad=6)
        ax.set_xlabel("Kinetic energy $E$ (keV)")
        ax.set_ylabel("Normalized $dN/dE$ (keV$^{-1}$)")
        ax.text(
            0.97,
            0.93,
            f"$r = {r_val:.5f}$\n$\\mathrm{{TV}} = {tv_val:.4f}$",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.5,
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "alpha": 0.85,
                "edgecolor": "#CCCCCC",
            },
        )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02)
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG_DIR / "fig_spectra_overlays.pdf")
    plt.close(fig)


def plot_mean_energy_comparison(report: dict[str, Any]) -> None:
    """Plot relative mean-energy errors across all golden spectra for all 3 presets."""
    rows = report["beta_results"]
    labels = [f"{r['nuclide']} ({r['mode']})" for r in rows]
    an_err = [r["analytical_err_pct"] for r in rows]
    dr_err = [r["dirac_err_pct"] for r in rows]
    hp_err = [r["high_prec_err_pct"] for r in rows]

    y = np.arange(len(rows))
    h = 0.27
    fig_h = min(13.2, max(7.2, 0.20 * len(rows)))
    fig, ax = plt.subplots(figsize=(9.5, fig_h))
    ax.barh(y + h, an_err, height=h, color=COLOR_RUST, alpha=0.85, label="FastAnalytical")
    ax.barh(y, dr_err, height=h, color=COLOR_DIRAC, alpha=0.9, label="StandardDirac")
    ax.barh(
        y - h, hp_err, height=h, color=COLOR_HP, alpha=0.85, label="HighPrecision (Löwdin)"
    )

    ax.axvline(1.0, color=COLOR_OK, ls="--", lw=1.0, alpha=0.7, label="1% reference")
    ax.axvline(2.5, color=COLOR_WARN, ls=":", lw=1.0, alpha=0.7, label="2.5% reference")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=5.8)
    ax.invert_yaxis()
    ax.set_xlabel(r"Relative mean-energy deviation $|\Delta\langle E_\beta\rangle|$ (%)")
    ax.set_title(r"Mean Beta/Positron Energy Deviation vs. Evaluated Mean Energies")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_mean_energy_comparison.pdf")
    plt.close(fig)


def plot_shape_metrics(report: dict[str, Any]) -> None:
    """Plot Pearson r and Total Variation distance across all golden spectra."""
    rows = report["beta_results"]
    labels = [f"{r['nuclide']} ({r['mode']})" for r in rows]
    one_minus_r = [max(1.0 - r["dirac_pearson_r"], 1e-6) for r in rows]
    tv = [r["dirac_tv_distance"] for r in rows]
    x = np.arange(len(rows))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.0, 5.8), sharex=True)
    ax1.bar(x, one_minus_r, color=COLOR_RUST, alpha=0.85)
    ax1.set_yscale("log")
    ax1.axhline(
        1.0 - report["beta_summary"]["dirac_median_pearson_r"],
        color=COLOR_OK,
        ls="--",
        lw=1.1,
        label=f"Median $1-r$ ($r={report['beta_summary']['dirac_median_pearson_r']:.5f}$)",
    )
    ax1.set_ylabel(r"$1 - r$ (log scale)")
    ax1.set_title("Full Differential Spectrum Agreement vs. IAEA LiveChart (StandardDirac)")
    ax1.legend(loc="upper right")

    ax2.bar(x, tv, color=COLOR_DIRAC, alpha=0.85)
    ax2.axhline(
        report["beta_summary"]["dirac_median_tv_distance"],
        color=COLOR_OK,
        ls="--",
        lw=1.1,
        label=f"Median TV = {report['beta_summary']['dirac_median_tv_distance']:.4f}",
    )
    ax2.set_ylabel(r"Total Variation distance")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=60, ha="right", fontsize=5.2)
    ax2.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_shape_metrics.pdf")
    plt.close(fig)


def plot_ec_validation(report: dict[str, Any]) -> None:
    """Plot Electron Capture P_K/P_L comparison and parity scatter."""
    rows = report["ec_results"]
    labels = [r["nuclide"] for r in rows]
    ref_pk = np.array([r["ref_pk"] for r in rows], dtype=np.float64)
    bspc_pk = np.array([r["dirac_pk"] for r in rows], dtype=np.float64)
    ref_pl = np.array(
        [r["ref_pl"] if r["ref_pl"] is not None else np.nan for r in rows], dtype=np.float64
    )
    bspc_pl = np.array([r["dirac_pl"] for r in rows], dtype=np.float64)

    x = np.arange(len(rows))
    w = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.2))
    ax1.bar(x - w / 2, ref_pk, width=w, color=COLOR_GRAY, alpha=0.8, label=r"DDEP Ref $P_K$")
    ax1.bar(x + w / 2, bspc_pk, width=w, color=COLOR_RUST, alpha=0.9, label=r"bspc $P_K$")
    ax1.bar(
        x - w / 2,
        ref_pl,
        width=w,
        bottom=ref_pk,
        color="#A8A6A1",
        alpha=0.75,
        label=r"DDEP Ref $P_L$",
    )
    ax1.bar(
        x + w / 2, bspc_pl, width=w, bottom=bspc_pk, color=COLOR_HP, alpha=0.85, label=r"bspc $P_L$"
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=35, ha="right", fontsize=7.5)
    ax1.set_ylim(0.0, 1.08)
    ax1.set_ylabel("Capture probability")
    ax1.set_title(r"Subshell Capture Fractions ($P_K$, $P_L$)")
    ax1.legend(loc="lower right", fontsize=7.5, ncol=2)

    lo = min(float(np.min(ref_pk)), float(np.min(bspc_pk))) - 0.04
    hi = max(float(np.max(ref_pk)), float(np.max(bspc_pk))) + 0.04
    lims = [max(0.50, lo), min(1.0, hi)]
    ax2.plot(lims, lims, color=COLOR_GRAY, ls="--", lw=1.2, label="Identity ($y = x$)")
    ax2.fill_between(
        lims,
        [v - 0.02 for v in lims],
        [v + 0.02 for v in lims],
        color=COLOR_OK,
        alpha=0.12,
        label=r"$\pm 0.02$ band",
    )
    ax2.scatter(ref_pk, bspc_pk, color=COLOR_DIRAC, s=50, zorder=5)
    for lbl, rx, by in zip(labels, ref_pk, bspc_pk, strict=True):
        ax2.annotate(lbl, (rx, by), textcoords="offset points", xytext=(4, -3), fontsize=7.0)
    ax2.set_xlim(lims)
    ax2.set_ylim(lims)
    ax2.set_xlabel(r"Evaluated DDEP $P_K$")
    ax2.set_ylabel(r"bspc Computed $P_K$")
    ax2.set_title(r"$K$-Shell Capture Parity Plot")
    ax2.legend(loc="upper left", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_ec_validation.pdf")
    plt.close(fig)


def plot_performance(report: dict[str, Any]) -> None:
    """Plot release-mode latency (log scale) across spectrum and ENSDF I/O benchmarks."""
    rows = report["performance"]
    short_names = [
        r["benchmark"]
        .replace("FastAnalytical ", "Analytical ")
        .replace("StandardDirac ", "Dirac ")
        .replace("HighPrecision ", "HighPrec ")
        .replace(" + Lowdin exchange (500 pts)", " + Löwdin")
        .replace(" + Mougeot exchange (500 pts)", " + exchange")
        .replace(" multi-branch (500 pts)", " (500 pts)")
        .replace("Electron Capture", "EC")
        .replace("EnsdfReader ", "")
        for r in rows
    ]
    ms = [r["ms_per_iter"] for r in rows]
    palette = [
        COLOR_RUST,
        COLOR_RUST,
        COLOR_DIRAC,
        COLOR_HP,
        COLOR_DIRAC,
        COLOR_RUST,
        COLOR_DIRAC,
        COLOR_OK,
        COLOR_OK,
    ]
    colors = [palette[i % len(palette)] for i in range(len(rows))]

    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    bars = ax.barh(y, ms, color=colors, alpha=0.88)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(short_names, fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlabel("Latency per iteration (ms, log scale)")
    ax.set_title("Release-Mode Computational & Streaming I/O Performance")
    for bar, val, row in zip(bars, ms, rows, strict=True):
        ax.text(
            val * 1.15,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.2f} ms  ({row['throughput']})",
            va="center",
            fontsize=7.5,
        )
    ax.set_xlim(0.1, max(ms) * 18.0)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_performance.pdf")
    plt.close(fig)


def main() -> None:
    """Generate all figures and LaTeX tables for benchmark_report.tex."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    report = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    write_tables(report)
    plot_spectra_overlays()
    plot_mean_energy_comparison(report)
    plot_shape_metrics(report)
    plot_ec_validation(report)
    plot_performance(report)
    print(f"Generated tables in {TAB_DIR} and figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
