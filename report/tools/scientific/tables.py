"""LaTeX tables and numbers from the generated documents and data files."""

import re
from pathlib import Path

from style import nuclide

SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
SYMBOLS = {
    "β⁻": r"$\beta^-$",
    "β⁺": r"$\beta^+$",
    "\N{MINUS SIGN}": "$-$",
    "\N{EN DASH}": "--",
    "±": r"$\pm$",
    "%": r"\%",
    "->": r"$\rightarrow$",
    "è": r"\`e",
    "ö": r"\"o",
}


def markdown_rows(path: Path, heading: str):
    """Rows of the first table below a heading of a markdown file, without its header."""
    after_heading = path.read_text(encoding="utf-8").split(heading, 1)[1]
    rows = []
    for line in after_heading.splitlines():
        if line.startswith("|"):
            rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
        elif rows:
            break
    return rows[2:]


def number(text: str) -> str:
    """Number with a mathematical minus sign."""
    return re.sub(r"^([+-])(?=\d)", r"$\1$", text).replace("%", r"\%")


def escape(text: str) -> str:
    for symbol, latex in SYMBOLS.items():
        text = text.replace(symbol, latex)
    return text


def isotope(text: str) -> str:
    """`⁹⁹Tc` or `Tc-99 β⁻` as LaTeX."""
    name, *rest = text.translate(SUPERSCRIPTS).split(" ")
    return " ".join([nuclide(name), *map(escape, rest)])


def write(path: Path, rows) -> None:
    path.write_text("".join(" & ".join(row) + " \\\\\n" for row in rows), encoding="utf-8")


def two_columns(rows, empty):
    """Put the second half of a long list beside the first half."""
    half = (len(rows) + 1) // 2
    right = rows[half:] + [empty] * (2 * half - len(rows))
    return [left + extra for left, extra in zip(rows[:half], right, strict=False)]


def betashape(docs: Path, output: Path) -> None:
    rows = markdown_rows(docs / "BETASHAPE.md", "## Each spectrum")
    rows = [[isotope(r[0]), r[1], r[2], number(r[3]), r[4]] for r in rows]
    write(output / "betashape.tex", two_columns(rows, [""] * 5))


def evaluated_means(report, output: Path) -> None:
    rows = []
    for b in sorted(
        report["beta_results"], key=lambda b: int(re.search(r"\d+", b["nuclide"]).group())
    ):
        sign = r"$\beta^-$" if b["mode"] == "beta-" else r"$\beta^+$"
        rows.append(
            [
                f"{nuclide(b['nuclide'])} {sign}",
                f"{b['ref_mean_kev']:.4g}",
                f"{b['dirac_mean_kev']:.4g}",
                number(f"{b['dirac_signed_err_pct']:+.2f}"),
            ]
        )
    write(output / "evaluated_means.tex", two_columns(rows, [""] * 4))


def capture(report, output: Path) -> None:
    rows = [
        [
            nuclide(r["nuclide"]),
            f"{r['daughter_level_kev']:.1f}",
            f"{r['ref_pk']:.4f}",
            f"{r['dirac_pk']:.4f}",
            f"{r['ref_pl']:.4f}",
            f"{r['dirac_pl']:.4f}",
            f"{r['dirac_pm']:.4f}",
        ]
        for r in sorted(
            report["ec_results"], key=lambda r: int(re.search(r"\d+", r["nuclide"]).group())
        )
    ]
    write(output / "capture.tex", rows)


def first_forbidden_rows(docs: Path):
    """Decay, level, orbitals, pion factor, slopes, and largest differences (model, flat)."""
    return markdown_rows(docs / "FIRST_FORBIDDEN.md", "**Result:**")


def first_forbidden(docs: Path, output: Path) -> None:
    rows = [
        [
            isotope(r[0]),
            r[1],
            escape(r[2]),
            r[3] or "--",
            number(r[4]),
            number(r[5]),
            number(r[6]),
            number(r[7]),
        ]
        for r in first_forbidden_rows(docs)
    ]
    write(output / "first_forbidden.tex", rows)


SYMBOLS_BY_CHARGE = """
H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr
Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb
Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am
"""
ELEMENTS = dict(enumerate(SYMBOLS_BY_CHARGE.split(), start=1))


def coefficient(value: float) -> str:
    return f"{value:.4g}".replace("-", "$-$")


def shape_factor_formula(parameters) -> str:
    ((kind, values),) = parameters.items()
    names = {
        "Polynomial": {"a": "a", "b": "b", "c": "c", "d": "d"},
        "Momentum": {"q2": "q^2", "p2": "p^2", "q4": "q^4", "q2p2": "q^2p^2", "p4": "p^4"},
        "SecondNonUnique": {"c0": "c_0", "c1": "c_1"},
    }[kind]
    names = {**names, "constant": "k"}
    terms = [f"${names[key]}$: {coefficient(value)}" for key, value in values.items() if value]
    return {"Polynomial": "P", "Momentum": "M", "SecondNonUnique": "S"}[kind], ", ".join(terms)


def shape_factors(entries, output: Path) -> None:
    rows = []
    for e in sorted(entries, key=lambda e: (e["parent_a"], e["parent_z"], e["daughter_level_kev"])):
        kind, terms = shape_factor_formula(e["param"])
        measured = e.get("measured_range_kev")
        energies = "--" if not measured else f"{measured[0]:g}--{measured[1]:g}"
        name = nuclide(f"{ELEMENTS[e['parent_z']]}-{e['parent_a']}")
        reference = e["reference"].replace("&", r"\&")
        rows.append([name, f"{e['daughter_level_kev']:g}", kind, terms, energies, reference])
    write(output / "shape_factors.tex", rows)


def chi_squares(results, output: Path) -> None:
    rows = [
        [
            name,
            str(r["points"]),
            f"{r['published']:.0f}" if "published" in r else "--",
            *(f"{r[key]:.0f}" for key in ("betashape", "without_exchange", "with_exchange")),
        ]
        for name, r in results.items()
    ]
    write(output / "chi_squares.tex", rows)
