# `bspc`

Production-grade **ENSDF beta-decay and electron-capture spectrum library** in **Rust** with native **Python bindings** (`PyO3` + `maturin` + `rust-numpy`).

## Highlights
- **High-Fidelity Nuclear Beta-Decay Physics**:
  - Behrens–Bühring (1982) formalism for allowed, exact unique $L$-th forbidden ($C_U^{(L)}$), and non-unique forbidden transitions.
  - Numerical radial Dirac solver (continuum & bound states) with point-Coulomb, uniform-sphere, and 2-parameter Fermi nuclear charge distributions.
  - Relativistic Molière screening and self-consistent relativistic Dirac–Hartree–Fock–Slater (`DHFS`) atomic potentials.
  - Atomic exchange ($1 + \eta_T(W)$) via Harston–Pyper / Mougeot (2014) orthogonal and Nitescu (2023) Löwdin non-orthogonal overlap formalisms. Unique forbidden decays use a separate correction for each partial wave.
  - Atomic overlap: the daughter atom keeps a mean excitation energy of 30 to 230 eV, because its orbitals differ from those of the parent atom (Bahcall 1963; Hayen et al. 2018).
  - Relativistic Electron Capture ($P_K, P_{L_1}, P_{L_2}, P_{L_3}, P_M, P_{N+}$, Bahcall/Vatai $B_x$, unique 1st-forbidden $L_3$, competing $EC/\beta^+$ ratios, and atomic $K$/$L$ X-ray & Auger relaxation).
  - Sirlin (1967) $O(\alpha)$ + Sirlin–Zucchini / Wilkinson $O(Z\alpha^2, Z^2\alpha^3)$ radiative corrections, Knipp–Uhlenbeck–Bloch internal bremsstrahlung, and kinematic nuclear recoil.
  - Non-unique forbidden nuclear structure: radial Woods–Saxon + spin-orbit + Coulomb nucleon solver, optional one-nucleon model of first-forbidden decays with exact lepton waves ([comparison with measurements](docs/FIRST_FORBIDDEN.md)), curated experimental shape-factor registry, and pluggable `NuclearMatrixElementProvider` trait.
  - Linear sensitivity and Gaussian Monte Carlo uncertainty propagation (random seed unless given; the seed used is returned).
- **Strict Empirical Validation**: Validated across all 81 harvested LNHB DDEP ENSDF files and IAEA LiveChart / AME2020 / Angeli–Marinova (2013) reference datasets.
- **Measured Spectra**: Compared with the ²¹⁰Pb spectrum measured from 0 keV, with the ²⁴¹Pu spectrum, and with published shape factors ([docs/MEASURED.md](docs/MEASURED.md)). [docs/BETASHAPE.md](docs/BETASHAPE.md) gives the distance of BetaShape 2.2 from recent precise measurements of ²¹⁰Bi, ⁹⁹Tc, and ¹⁴⁴Pr.
- **Engineering Quality**: SOLID trait-driven architecture, `#![deny(unsafe_code)]` across all 8 core Rust crates, **100.00% Rust line & region coverage**, and **100.00% Python branch coverage**.

## Benchmark Data

The tests, benchmarks, and examples use evaluated nuclear data from IAEA LiveChart and LNHB/DDEP, and two open measured spectra. The data belongs to third parties, so this repository does not store it. Download it once (about 15 MB, Python 3.11+, no packages needed):

```bash
python tools/harvest_benchmarks.py
```

The script verifies each file against the checksums in [`manifest.json`](benchmarks/golden/manifest.json). See [DATA_NOTICE.md](benchmarks/golden/DATA_NOTICE.md) for the sources, terms, and citations.

## Installation & Local Build

### 1. Rust CLI & Libraries (no Python required)

Requires **Rust 1.85+**. Default workspace commands (`cargo build`, `cargo test`, `cargo run`) exclude the `PyO3` extension crate so you can compile and run the Rust engine and `bspc` CLI directly:

```bash
cargo build --release
./target/release/bspc compute benchmarks/golden/ensdf/Bi-210.ens \
  --preset standard-dirac --uncertainty linear --format text
```

### 2. Python Bindings from Source

Building the Python extension requires **Rust 1.85+** and **Python 3.11–3.13** (the versions the release wheels are built and tested for; `PyO3 0.30`).

Using [`uv`](https://docs.astral.sh/uv/) (automatically selects Python 3.13 even if your system default `python3` is 3.14+):

```bash
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install "maturin>=1.7,<2.0" "numpy>=1.26" "matplotlib>=3.8"
maturin develop --release
```

Or using standard `venv` with a Python 3.11–3.13 interpreter:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip "maturin>=1.7,<2.0" "numpy>=1.26" ".[dev,examples]"
maturin develop --release
```

> **Tip (Python 3.14+ on PATH):** If you run `cargo check --workspace` or `cargo clippy --workspace` outside `.venv` and your default `python3` is 3.14+, point `PyO3` at an absolute 3.11–3.13 interpreter path via `PYO3_PYTHON="$PWD/.venv/bin/python" cargo check --workspace`.

## Quickstart

### Python

```python
import bspc
import numpy as np

datasets = bspc.DecayDataset.from_ensdf_file("benchmarks/golden/ensdf/Ni-63.ens")
grid = bspc.EnergyGrid.linear_kev(0.0, 70.0, 701)

engine = bspc.SpectrumEngine(
    bspc.PhysicsConfig.standard_dirac(),
    reference_csv_path="benchmarks/golden/ground_states_ame_am2013.csv",
)
res = engine.compute(datasets[0], grid)

# Normalized beta and (anti)neutrino energy spectra (in keV^-1)
energy_kev = res.energy_kev
beta_pdf = res.total_beta_pdf
neutrino_pdf = res.total_neutrino_pdf

print(f"<E_beta> = {res.mean_energy_kev:.3f} keV")
print(f"<E_nu>   = {res.neutrino_mean_energy_kev:.3f} keV")
print(f"Integral = {np.trapezoid(neutrino_pdf, energy_kev):.6f}")

# Linear (n_samples=0) or Monte Carlo (n_samples>0) uncertainty propagation
unc = engine.compute_with_uncertainty(datasets[0], grid, n_samples=50, seed=1729)
print(f"<E_beta> = {unc.mean_energy_kev:.3f} +/- {unc.mean_energy_sigma_kev:.3f} keV")
```

### Example Scripts (`examples/`)

Ready-to-run scripts are provided in [`examples/`](examples/):

```bash
# Minimal beta + neutrino spectrum & uncertainty example
python examples/basic_spectrum.py
python examples/basic_spectrum.py benchmarks/golden/ensdf/Sr-90.ens

# List all 81 downloaded ENSDF beta/EC decayers
python examples/neutrino_spectrum.py --list

# Compute and plot the neutrino energy spectrum (saves PNG + optional CSV)
python examples/neutrino_spectrum.py Bi-210 --uncertainty linear
python examples/neutrino_spectrum.py Co-60 --preset high_precision --csv examples/Co-60_nu.csv
```

### CLI

```bash
cargo run --release -p bspc-cli -- compute benchmarks/golden/ensdf/Bi-210.ens \
  --preset standard-dirac --uncertainty linear --format text
```

### Physics Presets
| Preset | Nuclear Charge | Atomic Potential | Atomic Exchange | Radiative |
| :--- | :--- | :--- | :--- | :--- |
| `bare_fermi` | Point Coulomb | Bare | None | None |
| `analytical` | Wilkinson $L_0$ | Rose (1936) | None | Sirlin $O(\alpha)$ |
| `standard_dirac` | Uniform sphere | Molière (Dirac) | Mougeot (2014) | Sirlin + $O(Z\alpha^2, Z^2\alpha^3)$ |
| `high_precision` | 2-param Fermi | Molière (Dirac) | Löwdin (2023) | Sirlin + $O(Z\alpha^2, Z^2\alpha^3)$ |
| `dhfs` | Uniform sphere | Self-consistent DHFS SCF | Löwdin (2023) | Sirlin + $O(Z\alpha^2, Z^2\alpha^3)$ |

All presets except `bare_fermi` include the atomic overlap correction (`PhysicsConfig::atomic_overlap`), and take the Coulomb ratios $\lambda_k$ of forbidden decays from the Dirac equation for a finite nucleus.

## Development & Verification

```bash
# Rust format, lint, tests & 100% line/region coverage
cargo fmt --all -- --check
PYO3_PYTHON="$PWD/.venv/bin/python" cargo clippy --workspace --all-targets -- -D warnings
cargo llvm-cov --workspace --exclude bspc-py --all-targets \
  --fail-under-lines 100 --fail-under-regions 100

# Full reproducible benchmark suite + scientific PDF report (report/benchmark_report.pdf)
./report/make_report.sh

# Python bindings, lint, type-check & 100% branch coverage
maturin develop --release
pytest --cov=bspc --cov-branch --cov-fail-under=100
ruff check python tools examples
mypy --strict python examples
```

See [report/benchmark_report.pdf](report/benchmark_report.pdf) (and [docs/BENCHMARKS.md](docs/BENCHMARKS.md)) for the full physics validation and performance benchmark report, and [docs/SPEC.md](docs/SPEC.md) for the architecture and physics specification.

## License
MIT (applies to source code and documentation). The third-party benchmark data is not part of this repository or its packages. It remains subject to the [terms and attribution requirements](benchmarks/golden/DATA_NOTICE.md) of its original providers.

The reference beta spectra come from IAEA LiveChart, which calculates them with BetaShape 2.2 (X. Mougeot, [Appl. Radiat. Isot. 201, 111018 (2023)](https://doi.org/10.1016/j.apradiso.2023.111018) and [154, 108884 (2019)](https://doi.org/10.1016/j.apradiso.2019.108884)). `bspc` is an independent project and is not endorsed by the IAEA, CEA/LNE-LNHB, or the BetaShape author.
