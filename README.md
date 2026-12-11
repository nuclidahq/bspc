# `bspc`

Production-grade **ENSDF beta-decay and electron-capture spectrum library** in **Rust** with native **Python bindings** (`PyO3` + `maturin` + `rust-numpy`).

## Highlights
- **High-Fidelity Nuclear Beta-Decay Physics**: Behrens–Bühring (1982) formalism, numerical radial Dirac wavefunctions (continuum & bound), self-consistent DHFS & full relativistic DHF atomic potentials, atomic exchange & overlap, Electron Capture ($P_K, P_{L1..3}, P_M$, $EC/\beta^+$), Sirlin + higher-order radiative corrections, recoil/weak magnetism, and non-unique forbidden transitions (experimental shape factors + Woods–Saxon/CVC + pluggable many-body NMEs).
- **Strict Empirical Validation**: Benchmarked against open evaluated datasets (IAEA LiveChart, DDEP/LNHB, NNDC ENSDF, AME2020, Angeli–Marinova 2013, NIST/Larkins) and published nuclear physics literature tables.
- **Engineering Quality**: SOLID trait-driven architecture, `#![deny(unsafe_code)]` across all core crates, **100% line/region coverage** in Rust and **100% branch coverage** in Python.

## Development

```bash
# Rust tests & 100% coverage
cargo test --workspace
cargo llvm-cov --workspace --all-targets --fail-under-lines 100 --fail-under-regions 100

# Python bindings & 100% coverage
maturin develop
pytest
ruff check python tools
mypy
```

See [docs/SPEC.md](docs/SPEC.md) for the full architecture, physics specification, and phased build plan.

## License
MIT
