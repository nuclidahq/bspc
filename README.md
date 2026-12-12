# `bspc`

Production-grade **ENSDF beta-decay and electron-capture spectrum library** in **Rust** with native **Python bindings** (`PyO3` + `maturin` + `rust-numpy`).

## Highlights
- **High-Fidelity Nuclear Beta-Decay Physics**:
  - Behrens–Bühring (1982) formalism for allowed, exact unique $L$-th forbidden ($C_U^{(L)}$), and non-unique forbidden transitions.
  - Numerical radial Dirac solver (continuum & bound states) with point-Coulomb, uniform-sphere, and 2-parameter Fermi nuclear charge distributions.
  - Relativistic Molière screening and self-consistent relativistic Dirac–Hartree–Fock–Slater (`DHFS`) atomic potentials.
  - Atomic exchange ($1 + \eta_T(W)$) via Harston–Pyper / Mougeot (2014) orthogonal and Nitescu (2023) Löwdin non-orthogonal overlap formalisms.
  - Relativistic Electron Capture ($P_K, P_{L_1}, P_{L_2}, P_{L_3}, P_M, P_{N+}$, Bahcall/Vatai $B_x$, unique 1st-forbidden $L_3$, and competing $EC/\beta^+$ ratios).
  - Sirlin (1967) $O(\alpha)$ + Sirlin–Zucchini / Wilkinson $O(Z\alpha^2, Z^2\alpha^3)$ radiative corrections and kinematic nuclear recoil.
  - Non-unique forbidden nuclear structure: radial Woods–Saxon + spin-orbit + Coulomb nucleon solver, Wigner 3j/9j single-particle form factors, $\Lambda_{\text{CVC}}$, curated experimental shape-factor registry, and pluggable `NuclearMatrixElementProvider` trait.
  - Linear sensitivity and seeded Gaussian Monte Carlo uncertainty propagation.
- **Strict Empirical Validation**: Validated across all 27 harvested LNHB DDEP ENSDF files and IAEA LiveChart / AME2020 / Angeli–Marinova (2013) reference datasets.
- **Engineering Quality**: SOLID trait-driven architecture, `#![deny(unsafe_code)]` across all 8 core Rust crates, **100.00% Rust line & region coverage**, and **100.00% Python branch coverage**.

## Quickstart

### Python
```python
import bspc

datasets = bspc.DecayDataset.from_ensdf_file("benchmarks/golden/ensdf/Ni-63.ens")
grid = bspc.EnergyGrid.linear_kev(0.0, 70.0, 701)

engine = bspc.SpectrumEngine(
    bspc.PhysicsConfig.standard_dirac(),
    reference_csv_path="benchmarks/golden/ground_states_ame_am2013.csv",
)
res = engine.compute(datasets[0], grid)
print(f"<E_beta> = {res.mean_energy_kev:.3f} keV")

# Linear or Monte Carlo uncertainty propagation
unc = engine.compute_with_uncertainty(datasets[0], grid, n_samples=50, seed=42)
print(f"<E_beta> = {unc.mean_energy_kev:.3f} +/- {unc.mean_energy_sigma_kev:.3f} keV")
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

## Development & Verification

```bash
# Rust format, lint, tests & 100% line/region coverage
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo llvm-cov --workspace --exclude bspc-py --all-targets \
  --fail-under-lines 100 --fail-under-regions 100

# Full reproducible benchmark suite + scientific PDF report (report/benchmark_report.pdf)
./report/make_report.sh

# Python bindings, lint, type-check & 100% branch coverage
maturin develop --release
pytest --cov=bspc --cov-branch --cov-fail-under=100
ruff check python tools
mypy --strict python
```

See [report/benchmark_report.pdf](report/benchmark_report.pdf) (and [docs/BENCHMARKS.md](docs/BENCHMARKS.md)) for the full physics validation and performance benchmark report, and [docs/SPEC.md](docs/SPEC.md) for the architecture and physics specification.

## License
MIT
