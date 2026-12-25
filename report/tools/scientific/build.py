"""Draw all figures and write all tables of the scientific report.

First run the Rust example `report_data`, which calculates `report/build/report_data.json`
(see `report/make_scientific_report.sh`).
"""

import json
from pathlib import Path

import benchmark_figures as benchmarks
import physics_figures as physics
import program_figures as program
import style
import tables

ROOT = Path(__file__).resolve().parents[3]
GOLDEN = ROOT / "benchmarks" / "golden"
DOCS = ROOT / "docs"
OUTPUT = ROOT / "report" / "build" / "scientific"

PHYSICS_FIGURES = [
    physics.corrections,
    physics.fermi_functions,
    physics.coulomb_ratios,
    physics.unique_shapes,
    physics.atomic_structure,
    physics.binding_energies,
    physics.waves,
    physics.exchange,
    physics.radiative,
    physics.atomic_overlap,
    physics.verification,
    physics.first_forbidden_shapes,
    physics.capture,
    physics.capture_exchange,
]
PERFORMANCE_LABELS = [
    (0, r"$^{32}$P, closed formulas"),
    (1, r"$^{60}$Co, closed formulas"),
    (4, r"$^{55}$Fe, electron capture"),
    (2, r"$^{63}$Ni, Dirac waves and exchange"),
    (5, "104 decays, closed formulas, 4 cores"),
    (6, "104 decays, Dirac waves, 4 cores"),
]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def carbon_14_slope() -> float:
    row = tables.markdown_rows(DOCS / "MEASURED.md", "## ¹⁴C")[0]
    return float(row[1].replace("\N{MINUS SIGN}", "-"))


def measured_spectra(data, save):
    """Draw the fits and return chi-square for each data set."""
    measured = {
        name: read_json(GOLDEN / "measured" / f"{name}.json")
        for name in ("pb210_zhang2026", "pu241_lee2026", "tc99_paulsen2024")
    }
    save(physics.exchange_models(data, measured["pb210_zhang2026"]), "exchange_models")
    lead, lead_results = benchmarks.lead_210(data, measured["pb210_zhang2026"])
    plutonium, plutonium_results = benchmarks.plutonium_241(data, measured["pu241_lee2026"])
    technetium, technetium_results = benchmarks.technetium_99(data, measured["tc99_paulsen2024"])
    save(lead, "pb210")
    save(plutonium, "pu241")
    save(technetium, "tc99")
    return {
        r"$^{210}$Pb": lead_results,
        r"$^{241}$Pu": plutonium_results,
        **{f"$^{{99}}$Tc, {name}": result for name, result in technetium_results.items()},
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    style.apply()
    data = read_json(ROOT / "report" / "build" / "report_data.json")
    report = read_json(ROOT / "benchmarks" / "report.json")
    shape_factors = read_json(ROOT / "crates" / "bspc-nuclear" / "data" / "shape_factors.json")

    def save(figure, name):
        style.save(figure, OUTPUT, name)

    for draw in PHYSICS_FIGURES:
        save(draw(data), draw.__name__)

    comparisons = benchmarks.read_comparisons(data)
    save(benchmarks.gallery(comparisons), "gallery")
    save(benchmarks.distances(comparisons), "distances")
    save(benchmarks.mean_energies(comparisons), "mean_energies")
    ratios, allowed_count = benchmarks.exchange_in_betashape(comparisons)
    save(ratios, "exchange_in_betashape")
    save(benchmarks.bismuth_210(comparisons), "bi210")
    save(benchmarks.evaluated_means(report), "evaluated_means")
    save(benchmarks.capture_benchmark(report), "capture_benchmark")
    save(benchmarks.carbon_14(carbon_14_slope()), "c14")

    chi_squares = measured_spectra(data, save)
    save(benchmarks.chi_square_summary(chi_squares), "chi_squares")
    excess = tables.markdown_rows(DOCS / "MEASURED.md", "### Measured excess below 10 keV")
    save(benchmarks.low_energy_excess(excess), "low_energy_excess")

    model_rows = [
        (
            f"{tables.isotope(r[0])}, {float(r[1]):.0f} keV",
            float(r[6].rstrip("%")),
            float(r[7].rstrip("%")),
        )
        for r in tables.first_forbidden_rows(DOCS)
    ]
    save(benchmarks.first_forbidden_summary(model_rows), "first_forbidden_summary")

    times = [(label, report["performance"][i]["ms_per_iter"]) for i, label in PERFORMANCE_LABELS]
    save(benchmarks.performance(times), "performance")

    positions = [(r["a"] - r["z"], r["z"], r["mode"]) for r in data["reference_spectra"]]
    electron = [(n, z) for n, z, mode in positions if mode == "bm"]
    charges = {symbol: z for z, symbol in tables.ELEMENTS.items()}
    captures = []
    for r in report["ec_results"]:
        mass = int("".join(c for c in r["nuclide"] if c.isdigit()))
        z = charges["".join(c for c in r["nuclide"] if c.isalpha())]
        captures.append((mass - z, z))
    save(
        benchmarks.nuclide_chart([(z, n, m) for n, z, m in positions], electron, captures),
        "nuclide_chart",
    )

    engine = program.Program(GOLDEN)
    save(program.neutrino_spectra(engine), "neutrino_spectra")
    save(program.uncertainty(engine), "uncertainty")
    photons, totals = program.internal_bremsstrahlung(engine)
    save(photons, "internal_bremsstrahlung")

    tables.betashape(DOCS, OUTPUT)
    tables.evaluated_means(report, OUTPUT)
    tables.capture(report, OUTPUT)
    tables.first_forbidden(DOCS, OUTPUT)
    tables.shape_factors(shape_factors["entries"], OUTPUT)
    tables.chi_squares(chi_squares, OUTPUT)

    print("chi-square:", json.dumps(chi_squares, indent=1))
    print("allowed spectra in the ratio figure:", allowed_count)
    print("internal bremsstrahlung:", totals)
    print(
        "largest distances:",
        sorted(((round(c.distance, 2), c.nuclide) for c in comparisons), reverse=True)[:5],
    )


if __name__ == "__main__":
    main()
