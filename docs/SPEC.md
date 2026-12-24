# Technical Specification: `bspc` — Production-Grade ENSDF Beta-Spectrum Library (Rust + Python)

> [!IMPORTANT]
> **Project**: `bspc` | **License**: MIT | **Stack**: Rust workspace + Python bindings (`PyO3` + `maturin` + `rust-numpy`)
> This specification defines the architecture, state-of-the-art physics models, open-data validation strategy, engineering standards (SOLID, 100% coverage), and phased build guide.

---

## 1. Mission & Engineering Pillars

Build `bspc`, an open-source (MIT), high-performance nuclear beta-decay and electron-capture calculation library in **Rust** with native **Python bindings** that achieves **state-of-the-art precision physics** directly from **ENSDF** datasets.

### Non-Negotiable Pillars
1. **Maximum Physical Fidelity & Transparency**:
   - Full Behrens–Bühring (1982) formalism + Hayen et al. (2018) precision corrections.
   - Numerical radial Dirac wavefunctions (continuum & bound) in a 2-parameter Fermi nucleus (using Angeli–Marinova 2013 experimental RMS radii) + both **DHFS** (standard DHFS) and **full relativistic DHF** (state-of-the-art low-energy exchange via Löwdin non-orthogonal overlaps, Nitescu et al. 2023).
   - Full Electron Capture (EC) subshell capture probabilities and $EC/\beta^+$ ratios.
   - Non-unique forbidden transitions via curated experimental shape factors, an optional one-nucleon model with exact lepton waves, or pluggable external many-body NMEs (shell model / QRPA).
   - **Zero silent fallbacks**: Every computed branch carries a structured `PhysicsProvenance` record detailing exact models, nuclear radii, shape-factor sources, and any ENSDF ambiguities.
2. **Strict Empirical Validation**:
   - Harvested open datasets (IAEA LiveChart, DDEP/LNHB, NNDC ENSDF, AME2020, Angeli–Marinova 2013, NIST/Larkins, published literature tables).
3. **SOLID & Idiomatic Rust Architecture**: Strict crate separation, fine-grained traits, `#![deny(unsafe_code)]` in all core crates, validated domain newtypes.
4. **100% Test Coverage**: 100% line and region coverage in Rust (`cargo-llvm-cov`) and 100% line and branch coverage in Python (`pytest-cov`), enforced in CI without coverage-exclusion shortcuts.
5. **Production Performance**: Sub-millisecond analytical spectra, $< 15\text{ ms}$ full numerical Dirac + exchange spectra, parallelized full-ENSDF evaluation (~3,000+ nuclides) via `rayon`, and zero-copy NumPy arrays.

---

## 2. System Architecture & SOLID Design

### 2.1 Cargo Workspace Layout

```mermaid
flowchart TD
    ENSDF["bspc-ensdf<br/>(ENSDF, AME2020, Angeli-Marinova, Binding Energies)"] --> ENGINE
    TYPES["bspc-types<br/>(Domain Types, Constants, Provenance)"] --> ENSDF
    TYPES --> MATH["bspc-math<br/>(Special Fns, 3j/6j/9j, Quadrature)"]
    TYPES --> ATOMIC
    TYPES --> NUCLEAR
    TYPES --> PHYSICS
    MATH --> ATOMIC["bspc-atomic<br/>(2pF Nucleus, DHFS & DHF Potentials, Dirac Solver, Exchange)"]
    MATH --> NUCLEAR["bspc-nuclear<br/>(Woods-Saxon NMEs, CVC, Exp. Table, Custom NMEs)"]
    ATOMIC --> PHYSICS["bspc-physics<br/>(Behrens-Bühring, C(W), Radiative, Recoil, EC, Neutrinos)"]
    NUCLEAR --> PHYSICS
    PHYSICS --> ENGINE["bspc-engine<br/>(Pipeline, Uncertainty Propagation, Rayon Batch)"]
    ENGINE --> PY["bspc-py<br/>(PyO3 + rust-numpy + .pyi stubs)"]
    ENGINE --> CLI["bspc-cli<br/>(CLI & Benchmark Oracle Runner)"]
```

| Crate | Responsibility | Core Dependencies |
| :--- | :--- | :--- |
| `bspc-types` | Validated newtypes (`AtomicNumber`, `MassNumber`, `SpinParity`, `Uncertain<T>`, `EnergyGrid`), CODATA 2022 constants, `PhysicsProvenance`, error enums | `thiserror`, `serde` |
| `bspc-math` | Complex $\Gamma(z)$, Dirac–Coulomb wavefunctions $(F_\kappa, G_\kappa)$, Wigner 3j/6j/9j, Gauss–Legendre/Clenshaw–Curtis quadrature, cubic splines, Brent root-finding | `num-complex` |
| `bspc-ensdf` | Strict 80-col ENSDF parser, AME2020/NUBASE2020, Angeli–Marinova (2013) RMS radii, NIST/Larkins atomic binding energies, decay-scheme resolver & transition classifier | `bspc-types` |
| `bspc-atomic` | 2pF/uniform nuclear charge distributions, self-consistent DHFS (Latter tail) & full DHF atomic potentials, Salvat `RADIAL` Dirac ODE solver (continuum & bound), Harston–Pyper/Mougeot & Löwdin non-orthogonal atomic exchange | `bspc-types`, `bspc-math` |
| `bspc-nuclear` | Radial Woods–Saxon + spin-orbit + Coulomb nucleon solver, one-nucleon transitions of the spherical shell model, first-forbidden shape factor from external matrix elements, experimental shape-factor registry | `bspc-types`, `bspc-math` |
| `bspc-physics` | $F_0 L_0$, $\lambda_k, M_k, m_k$, allowed / unique / non-unique $C(W)$, Sirlin + $O(Z\alpha^2, Z^2\alpha^3)$ radiative corrections, recoil, weak magnetism, atomic mismatch $\Delta B$, EC ($P_K, P_{L1..3}, P_M$, $EC/\beta^+$), neutrino spectra | `bspc-types`, `bspc-math`, `bspc-atomic`, `bspc-nuclear` |
| `bspc-engine` | Composable `SpectrumEngine`, presets (`Analytical`, `StandardDirac`, `HighPrecision`), linear & Monte Carlo uncertainty propagation, `rayon` batch runner | `rayon`, all core crates |
| `bspc-py` | Zero-copy Python bindings, NumPy array views, rich dataclasses, `.pyi` type stubs | `pyo3`, `numpy`, `bspc-engine` |
| `bspc-cli` | CLI for single-nuclide evaluation, full-ENSDF batch runs, and automated benchmark verification against IAEA LiveChart/DDEP | `clap`, `bspc-engine` |

### 2.2 SOLID Principles in Practice

- **Single Responsibility (SRP)**: `bspc-ensdf` handles parsing & nuclear-data normalization only; `bspc-atomic` solves potentials & Dirac wavefunctions only; `bspc-physics` assembles decay observables only.
- **Open/Closed (OCP)**: Every physical sub-model (nuclear charge, atomic potential, Dirac solver, exchange model, NME provider, radiative correction) is injected via traits. Adding a new model (e.g., QRPA NMEs or a new screening potential) requires zero changes to the engine.
- **Liskov Substitution (LSP)**: Every trait implementation passes a shared **mathematical contract test suite** verifying positivity, asymptotic limits, $Z \to 0$ convergence, and `Send + Sync`.
- **Interface Segregation (ISP)**: Fine-grained traits (`NuclearChargeModel`, `AtomicPotential`, `ContinuumDiracSolver`, `BoundDiracSolver`, `ExchangeModel`, `NuclearMatrixElementProvider`, `RadiativeCorrection`, `ShapeFactorModel`).
- **Dependency Inversion (DIP)**: `SpectrumEngine` depends exclusively on traits, enabling deterministic mock injection to hit **100% coverage** cleanly across all error and convergence paths.

---

## 3. Physics Specification

All internal calculations use **natural relativistic units** ($\hbar = c = m_e = 1$, $W = E/m_e c^2 + 1$, $p = \sqrt{W^2 - 1}$, $q = W_0 - W$) with **CODATA 2022** constants.

### 3.1 Master Spectrum Expression & Presets

$$N(W)\,dW = K \, p \, W \, q^2 \, F_0(Z, W) \, L_0(Z, W) \, C(W) \, S_{\text{scr}}(Z, W) \, \eta_{\text{ex}}(Z, W) \, \bigl(1 + \delta_R(Z, W)\bigr) \, R_{\text{rec}}(W) \, dW$$

Three built-in `PhysicsConfig` presets (all fully customizable):
1. **`PhysicsConfig::analytical()`**: Fast baseline (point-nucleus $F_0$ + analytical $L_0$, numerical Dirac $\lambda_k$ for forbidden shapes that need them, Salvat/Rose screening, Sirlin radiative, recoil, allowed/unique/$C_{\text{exp}}$/$\xi$-approx).
2. **`PhysicsConfig::standard_dirac()`**: Standard numerical Dirac formalism (2pF nucleus, self-consistent DHFS + Latter tail, Salvat `RADIAL` numerical Dirac solver, Mougeot atomic exchange, experimental shape table, Sirlin radiative, EC with Mougeot/Bahcall overlap).
3. **`PhysicsConfig::high_precision()`** *(recommended default for research)*: Everything in `standard_dirac()` plus:
   - **Full relativistic Dirac–Hartree–Fock (DHF)** atomic orbitals + **Löwdin non-orthogonal determinant exchange** (Nitescu et al. 2023) for highest accuracy below $10\text{ keV}$.
   - **Angeli–Marinova (2013)** experimental nuclear RMS charge radii (falling back to Elton parameterization when unmeasured).
   - **Atomic binding-energy mismatch** ($\Delta B_{\text{atom}}$) & **kinematic nuclear recoil** endpoint shift ($E_{\text{rec}}^{\max} = E_0^2 / 2 M_d c^2$).
   - Higher-order **$O(Z\alpha^2, Z^2\alpha^3)$ radiative corrections** + Hayen et al. (2018) weak-magnetism & recoil terms.

### 3.2 ENSDF Parsing & Transition Classification
- **Records**: Identification, Parent (`P`), Normalization (`N`), Level (`L`), Beta (`B`), EC/$\beta^+$ (`E`), Gamma (`G`), and Comment (`c`) records.
- **Edge cases**: Asymmetric/symmetric uncertainties (`123.4 5`, `+4-2`), qualitative flags (`LT`, `LE`, `GT`, `GE`, `AP`, `CA`, `SY`), tentative/multi-spin $J^\pi$ (`(2+)`, `1/2-,3/2-`) with explicit configurable resolution policy logged to `PhysicsProvenance`, endpoint calculation from $Q - E_{\text{level}}$ (with AME2020 fallback), and `NB`/`NR`/`BR` intensity normalization.
- **Classification**: Allowed ($\Delta J \in \{0,1\}, \Delta\pi = +1$), Unique $L$-th forbidden ($\Delta J = L+1, \Delta\pi = (-1)^L$), Non-unique $L$-th forbidden ($\Delta J \le L, \Delta\pi = (-1)^L$).

### 3.3 Nuclear & Atomic Potentials
- **Nuclear charge**: 2-parameter Fermi distribution $\rho(r) = \rho_0 / [1 + \exp((r-c)/a)]$ ($a = 0.523\text{ fm}$, $c$ solved to match experimental Angeli–Marinova $R_{\text{rms}}$ or Elton $R(A)$), plus uniform-sphere option.
- **Atomic SCF**:
  - `DhfsPotential`: Relativistic Dirac–Hartree–Fock–Slater with Latter tail correction.
  - `DhfPotential`: Relativistic Dirac–Hartree–Fock with exact non-local exchange potentials.
  - Cached thread-safely per $(Z, \text{electronic configuration})$.

### 3.4 Numerical Radial Dirac Equation Solver (Salvat `RADIAL` Method)
$$\frac{dP_\kappa}{dr} = -\frac{\kappa}{r} P_\kappa + \bigl(W + 1 - V(r)\bigr) Q_\kappa, \qquad \frac{dQ_\kappa}{dr} = -\bigl(W - 1 - V(r)\bigr) P_\kappa + \frac{\kappa}{r} Q_\kappa$$

- **Grid**: Hybrid logarithmic inside/near the nucleus ($r \le 5R$) transitioning to linear in the asymptotic oscillatory zone.
- **Integrator**: Piecewise power-series expansion (Salvat et al. 1995/2019), stable down to $E \sim 10\text{ eV}$ and up to $Z = 118$.
- **Boundary & normalization**: Frobenius series at $r \to 0$ inside the finite nucleus; asymptotic matching at $r_{\text{match}}$ to exact Dirac–Coulomb $(F_\kappa, G_\kappa)$ for phase shift $\delta_\kappa$ and energy-scale normalization. Bound states via outward/inward shooting, node-counting bisection, and relativistic perturbative energy refinement ($|\Delta E / E| < 10^{-12}$).

### 3.5 Behrens–Bühring Formalism, Shape Factors & Non-Unique NMEs
- Exact inner Coulomb functions $F_0 L_0$, $\lambda_k$, $M_k(k_e, k_\nu)$, $m_k(k_e, k_\nu)$ extracted from the Coulomb amplitudes $\alpha_\kappa$ (leading coefficients at the origin) of normalized Dirac wavefunctions, as Behrens and Bühring define them.
- **Allowed**: no measured beta spectrum is an input. The shape factor is the product of three effects:
  - The average of the lepton waves over the nuclear volume, for a uniform sphere (Wilkinson 1990). An independent numerical Dirac solution confirms it.
  - Weak magnetism, $1 \pm \frac{2}{3 M} \frac{b}{A c} (2 W - W_0 - 1/W)$, for Gamow–Teller transitions. For ¹⁴C, CVC gives $b$ from the width of the analog gamma transition, and the half-life gives $c$. For other decays, $b / A c$ is the value of a single spin flip, which is an estimate.
  - Kinematic recoil.
- **Unique $L$-th forbidden**:
  $$C_U^{(L)}(W) = (2L - 1)!! \sum_{k=1}^{L+1} \lambda_k(Z, W) \, \frac{p^{2(k-1)} q^{2(L + 1 - k)}}{(2k - 1)!\,(2L + 1 - 2k)!}$$
- **Non-unique forbidden hierarchy** (configurable & recorded in `PhysicsProvenance`):
  1. **Custom external many-body NMEs** (if supplied by user via `NuclearMatrixElementProvider`).
  2. **Curated experimental shape-factor registry** (compiled-in JSON, `crates/bspc-nuclear/data/shape_factors.json`, with 54 transitions, citations, and measured ranges). Most entries come from the compilation of Mougeot 2015 *PRC 91, 055504*. Newer precise measurements replace them for ²¹⁰Bi, ¹⁴⁴Pr, and ⁹⁹Tc.
  3. **One-nucleon model of first-forbidden decays** (`use_woods_saxon_fallback`): the measured spins of the two levels select the Woods–Saxon orbitals, and the amplitude is the overlap of the vector and axial currents of the nucleon with the exact Dirac waves of the leptons, for the ranks $K = 0, 1, 2$. CVC gives the velocity term of the vector current. The exchange of pions with the other nucleons increases the axial charge; chiral symmetry gives its strength. **Off in every preset**: configuration mixing is missing, so it is often further from the measured shapes than $C(W) = 1$ (see `FIRST_FORBIDDEN.md`).
  4. **$\xi$-Approximation fallback** (explicitly flagged in `PhysicsProvenance`).

### 3.6 Atomic Exchange, Electron Capture & Uncertainty Propagation
- **Atomic Exchange ($\beta^-$)**: Both Harston–Pyper / Mougeot orthogonalized exchange (`standard_dirac`) and full Löwdin non-orthogonal determinant exchange (`high_precision`, Nitescu et al. 2023). For unique forbidden decays, each partial wave $k$ has its own correction $1 + \eta_k$ from the $\kappa = \pm k$ orbitals (Mougeot 2023; arXiv:2007.13686).
- **Atomic Overlap ($\beta^\pm$)**: The daughter atom keeps the mean excitation energy $\Delta E_{\text{ex}} = \frac{1}{2}\,\partial^2 B_{\text{tot}} / \partial Z^2$ (Bahcall 1963), and the leptons share $E_0 - \Delta E_{\text{ex}}$. To first order this is the factor $r(Z, W) = 1 - 2 \Delta E_{\text{ex}} / (W_0 - W)$ of Hayen et al. (2018), but it stays positive near the endpoint.
- **Electron Capture (EC)**: Subshell probabilities $P_K, P_{L1}, P_{L2}, P_{L3}, P_M, P_{N+}$ from bound Dirac Coulomb amplitudes $\beta_x$ (unique $L$-th forbidden capture uses all orbitals with $|\kappa| \le L + 1$), neutrino phase space $q_x = Q_{\text{EC}} - E_{\text{level}} - B_x^{\text{bind}}$, Bahcall/Vatai/Mougeot overlap & exchange $B_x$, and $EC/\beta^+$ ratio.
- **Uncertainty Propagation**: Analytic linear Jacobian propagation (default) and seeded Monte Carlo propagation of ENSDF uncertainties $(Q, E_{\text{level}}, I_\beta, T_{1/2})$ to $\langle E_\beta \rangle$, $\log ft$, and per-bin spectrum uncertainties.

---

## 4. Open-Data Harvesting & Open-Data Benchmarking Strategy

### 4.1 Automated Harvesting Pipeline (`tools/harvest_benchmarks.py`)
Downloads the datasets into `benchmarks/golden/` and verifies their SHA-256 checksums. Git holds only the manifest with the checksums, not the third-party data:
1. **Open Web/API Data**:
   - **NNDC / IAEA ENSDF**: Full `.ens` files for the Golden Nuclide Matrix + full catalog snapshot.
   - **IAEA LiveChart REST API**: Evaluated binned spectra, $\langle E_\beta \rangle$, $\log ft$, and EC ratios across hundreds of nuclides.
   - **DDEP / LNHB**: Evaluated decay schemes, $P_K, P_{L1..3}, P_M$, and evaluated reference outputs.
   - **AME2020 & NUBASE2020**, **Angeli–Marinova (2013)** nuclear RMS radii, and **NIST / Larkins / Bearden–Burr** atomic binding energies.
   - **Published Literature Tables**: Behrens & Jänecke (1969), Mougeot (2014, 2015, 2018), Nitescu (2023), Bambynek (1977).

### 4.2 Three-Tier Validation Pyramid & Acceptance Tolerances

- **Tier 1 (Mathematical Invariants — every `cargo test`)**:
  - Point-Coulomb numerical Dirac solver vs. exact analytical $(F_\kappa, G_\kappa)$ and $F_0(Z, W)$: $< 10^{-10}$.
  - Bound Dirac solver on pure Coulomb vs. exact Sommerfeld–Dirac $E_{n\kappa}$: $< 10^{-11}$.
  - Wigner 3j/6j/9j orthogonality & symmetries: $< 10^{-14}$.
  - Positivity, normalization $\int N(W)\,dW = 1$, and $\lim_{Z \to 0} F_0 L_0 = 1$.
- **Tier 2 (Literature Tables — every `cargo test`)**:
  - Behrens & Jänecke (1969) $F_0 L_0, \lambda_k$; Mougeot (2014) / Nitescu (2023) exchange factors; Bambynek (1977) / Mougeot (2018) EC ratios.
- **Tier 3 (Golden Nuclide Matrix vs. IAEA LiveChart & DDEP)**:

| Regime | Representative Nuclides | Target Tolerance (`standard_dirac` vs. IAEA LiveChart / DDEP) |
| :--- | :--- | :--- |
| **Allowed $\beta^-$ (low/mid/high $Z$)** | $^3\text{H}$, $^{14}\text{C}$, $^{32}\text{P}$, $^{35}\text{S}$, $^{60}\text{Co}$, $^{198}\text{Au}$ | $\langle E_\beta \rangle < 0.1\%$, $\log ft < 0.005$, bin $L_2 < 0.2\%$ |
| **Low-$E$ Exchange-Dominated $\beta^-$** | $^3\text{H}$ (18.6 keV), $^{63}\text{Ni}$ (67 keV), $^{241}\text{Pu}$ (20.8 keV), $^{106}\text{Ru}$ (39.4 keV) | $\langle E_\beta \rangle < 0.5\%$, bins ($>1\text{ keV}$) $< 1\%$ |
| **Unique Forbidden ($1\text{st}, 2\text{nd}, 3\text{rd}$)** | $^{90}\text{Sr}$, $^{90}\text{Y}$ (1U), $^{85}\text{Kr}$ (1U), $^{10}\text{Be}$ (2U), $^{40}\text{K}$ (3U) | $\langle E_\beta \rangle < 0.15\%$, $\log f_u t < 0.005$, bin $L_2 < 0.3\%$ |
| **Non-Unique Forbidden** | $^{210}\text{Bi}$, $^{137}\text{Cs}$, $^{99}\text{Tc}$, $^{151}\text{Sm}$, $^{87}\text{Rb}$ | $\langle E_\beta \rangle < 1.0\%$ (matched model/table), bin $L_2 < 1.5\%$ |
| **$\beta^+$ & Mixed $EC/\beta^+$** | $^{18}\text{F}$, $^{22}\text{Na}$, $^{64}\text{Cu}$, $^{68}\text{Ga}$ | $\langle E_{\beta^+} \rangle < 0.2\%$, $EC/\beta^+$ ratio $< 1.0\%$ |
| **Pure Electron Capture (EC)** | $^{55}\text{Fe}$, $^{51}\text{Cr}$, $^{109}\text{Cd}$, $^{125}\text{I}$, $^{133}\text{Ba}$ | $P_K, P_{L1}, P_{L2}, P_{L3}, P_M < 0.5\%$ |

---

## 5. Code Quality, 100% Coverage & Performance Standards

- **100% Coverage Gates**:
  - Rust: `cargo llvm-cov --workspace --all-targets --fail-under-lines 100 --fail-under-regions 100`
  - Python: `pytest --cov=bspc --cov-branch --cov-fail-under=100`
  - Achieved cleanly via validated newtypes (eliminating dead defensive branches), trait-based mock injection for error paths, and `proptest` / `hypothesis` property tests—zero coverage-exclusion hacks.
- **Static Analysis**: `#![deny(unsafe_code)]` (all non-FFI crates), `#![deny(missing_docs)]`, `clippy::pedantic` + `clippy::nursery`, `cargo-deny`, `ruff`, `mypy --strict`.
- **Performance Targets (`criterion` in CI)**:
  - Analytical spectrum (200 bins): **$< 0.5\text{ ms}$**
  - Full numerical Dirac + DHFS/DHF + exchange (200 bins): **$< 15\text{ ms}$**
  - Full ENSDF catalog (~3,000 nuclides via `rayon`): **$< 30\text{ s}$**
  - Zero-copy NumPy buffers via `rust-numpy`.

---

## 6. Step-by-Step Implementation Guide

### Phase 0: Repository Scaffold, CI & Open-Data Benchmark Harvesting (~1–2 hours)
1. Create MIT-licensed `bspc` repository with the 9-crate Cargo workspace and `pyproject.toml` (`maturin`).
2. Set up GitHub Actions CI with 100% Rust (`cargo-llvm-cov`) and Python (`pytest-cov`) coverage gates, `clippy::pedantic`, `ruff`, and `mypy --strict`.
3. Build `tools/harvest_benchmarks.py` (NNDC ENSDF, IAEA LiveChart, DDEP/LNHB, AME2020, Angeli–Marinova 2013, NIST/Larkins) to download checksummed golden fixtures into `benchmarks/golden/`.
4. **Exit Gate**: CI green + verified golden benchmark manifest committed.

### Phase 1: Domain Types, Math Primitives & ENSDF Parser (~2–4 hours)
1. Implement `bspc-types` (CODATA 2022, validated newtypes, `PhysicsProvenance`).
2. Implement `bspc-math` (complex $\ln\Gamma$, Dirac–Coulomb $(F_\kappa, G_\kappa)$, Wigner 3j/6j/9j, quadrature, splines, Brent root-finder).
3. Implement `bspc-ensdf` (80-col parser, uncertainty & spin/parity resolvers, AME2020 + Angeli–Marinova + binding-energy loaders, transition classifier).
4. **Exit Gate**: 100% coverage on `types`, `math`, `ensdf`; all Golden Nuclides parsed cleanly + `proptest` fuzzing passes.

### Phase 2: Analytical Physics Baseline & Initial Python Bindings (~2–4 hours)
1. Implement `PhysicsConfig::analytical()` in `bspc-physics` and `bspc-engine`.
2. Build `bspc-py` (`PyO3` + `rust-numpy` + `.pyi` stubs) and `pytest` suite.
3. **Exit Gate**: 100% Rust & Python coverage; analytical preset verified against allowed & unique forbidden Golden Nuclides.

### Phase 3: Numerical Dirac Solver, DHFS & DHF Potentials, Exchange & EC (~5–9 hours)
1. Implement `bspc-atomic`: 2pF nucleus, `DhfsPotential` (Latter tail), `DhfPotential` (full relativistic DHF), Salvat `RADIAL` continuum & bound Dirac solvers, and both Mougeot & Löwdin non-orthogonal atomic exchange.
2. Implement numerical Behrens–Bühring extraction ($F_0 L_0, \lambda_k, M_k, m_k$), atomic mismatch $\Delta B_{\text{atom}}$, higher-order radiative & recoil corrections, and full Electron Capture ($P_K, P_{L1..3}, P_M$, $EC/\beta^+$).
3. **Exit Gate**: 100% coverage; Tier 1 (<$10^{-10}$), Tier 2, and Tier 3 benchmarks pass for allowed, unique forbidden, low-$E$ exchange, $\beta^+$, and EC.

### Phase 4: Non-Unique Forbidden Transitions & Uncertainty Propagation (~6–12 hours)
1. Implement `bspc-nuclear`: radial Woods–Saxon + spin-orbit + Coulomb solver, one-nucleon first-forbidden transitions, curated experimental shape-factor registry, and pluggable external many-body NME trait.
2. Implement linear Jacobian and seeded Monte Carlo uncertainty propagation in `bspc-engine`.
3. **Exit Gate**: 100% coverage; non-unique Golden Nuclides and DDEP/IAEA LiveChart uncertainties pass tolerances.

### Phase 5: Full-ENSDF Stress Test, Optimization & Release (~2–4 hours)
1. Run `bspc-cli` across the entire ENSDF catalog (~3,000+ nuclides), fixing and adding regression tests for every edge case.
2. Benchmark & optimize hot paths (`criterion` + SCF caching) to meet latency targets.
3. Configure multi-platform `maturin` wheel builds, complete `rustdoc` + Python docs, and tag `v0.1.0`.

---

## 7. Target Python API Preview

```python
import bspc

scheme = bspc.DecayScheme.from_ensdf("63Ni.ens")

# Choose StandardDirac or state-of-the-art HighPrecision (DHF + Löwdin exchange)
engine = bspc.SpectrumEngine(bspc.PhysicsConfig.high_precision())
result = engine.compute(scheme, grid=bspc.EnergyGrid.linear_kev(0.05, 67.0, 670))

energies = result.energy_kev            # zero-copy np.ndarray[float64]
pdf = result.total_beta_pdf             # zero-copy np.ndarray[float64]
unc = result.total_beta_pdf_unc         # zero-copy np.ndarray[float64]
print(f"<E_beta> = {result.mean_energy_kev.value:.4f} +/- {result.mean_energy_kev.unc:.4f} keV")

for branch in result.branches:
    print(branch.classification, branch.endpoint_kev, branch.log_ft, branch.provenance)
```
