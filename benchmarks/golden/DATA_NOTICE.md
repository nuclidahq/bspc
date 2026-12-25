# Third-Party Benchmark Data Notice

The MIT license in [`LICENSE`](../../LICENSE) applies to the `bspc` source code, scripts, and documentation authored by `nuclidahq`.

The benchmark data belongs to third parties and is **not** covered by the MIT license. This repository does not store it. [`tools/harvest_benchmarks.py`](../../tools/harvest_benchmarks.py) downloads it from the original sources into `benchmarks/golden/`, for validation and regression tests on your computer. Git ignores the downloaded files, and the Python packages (`sdist` and wheels) do not contain them. Commits before December 2026 do contain copies; the terms below also apply to those copies.

## Data Sources & Attribution

[`manifest.json`](manifest.json) records the sources and the SHA-256 checksum of each file. The harvester compares each file with its checksum.

### 1. IAEA Nuclear Data Services — LiveChart API
- **Files:** `ground_states_ame_am2013.csv`, `livechart/*.json`
- **Source:** https://www-nds.iaea.org/relnsd/v1/data
- **Underlying evaluations:**
  - **ENSDF** (Evaluated Nuclear Structure Data File), maintained by the National Nuclear Data Center (NNDC) and the International Network of Nuclear Structure and Decay Data Evaluators (NSDD).
  - **AME2020 / NUBASE2020:** M. Wang et al., *Chinese Physics C* **45**, 030003 (2021); F. G. Kondev et al., *Chinese Physics C* **45**, 030001 (2021).
  - **Nuclear RMS charge radii:** I. Angeli and K. P. Marinova, *Atomic Data and Nuclear Data Tables* **99**, 69–95 (2013).
- **Terms:** [IAEA terms of use](https://nucleus.iaea.org/Pages/Others/Terms-Of-Use.aspx) (read 2026-12-22). IAEA content may be copied and adapted, also in commercial products, if the IAEA is acknowledged as the source and no IAEA endorsement is stated or implied. Database data is "provided free of charge for educational and informational use". Rights in third-party data stay with its owners.
- **Changes made by the harvester:** it converts the `livechart/` CSV responses to JSON, sorts the `decay_rads` rows, and adds the fields `nuclide`, `iaea_id`, and `regime`. The data values are not changed.
- **ENSDF citation:** National Nuclear Data Center, *Evaluated Nuclear Structure Data File (ENSDF)*, https://doi.org/10.18139/nndc.ensdf/1845010, retrieved through IAEA LiveChart. Each record gives its retrieval date.

#### Beta spectra (`bin_beta`): calculated with BetaShape 2.2
The IAEA calculated the `bin_beta` spectra in `livechart/*.json` with **BetaShape 2.2** (X. Mougeot, CEA, LNE-LNHB), as its [LiveChart guide](https://www-nds.iaea.org/relnsd/vcharthtml/guide.html) states. This repository contains no BetaShape code, binaries, or databases. The [BetaShape repository](https://github.com/IAEA-NSDDNetwork/BetaShape) is marked CC0-1.0. The BetaShape manual asks for these citations in any work that uses its results:
- X. Mougeot, *Applied Radiation and Isotopes* **201**, 111018 (2023), https://doi.org/10.1016/j.apradiso.2023.111018 (beta decays)
- X. Mougeot, *Applied Radiation and Isotopes* **154**, 108884 (2019), https://doi.org/10.1016/j.apradiso.2019.108884 (electron captures)

The LiveChart guide also cites X. Mougeot, *Physical Review C* **91**, 055504 (2015), and Erratum **92**, 059902 (2015).

These files are derived from this data: [`docs/BETASHAPE.md`](../../docs/BETASHAPE.md), [`docs/BENCHMARKS.md`](../../docs/BENCHMARKS.md), [`benchmarks/report.json`](../report.json), [`benchmarks/betashape_limits.json`](../betashape_limits.json), and the figures in [`report/`](../../report).

### 2. LNE-LNHB / DDEP (Decay Data Evaluation Project)
- **Files:** `ensdf/*.ens`
- **Source:** https://www.lnhb.fr/nuclides/
- **Attribution:** Decay Data Evaluation Project (DDEP), coordinated by the Laboratoire National Henri Becquerel (CEA, LIST, LNE-LNHB, France) and published in the BIPM Monographie BIPM-5 series (*Table of Radionuclides*).
- **Copyright:** CEA, LIST, LNE-LNHB, France, and the evaluators named in each file.
- **Terms:** No explicit reuse or redistribution terms were found on the LNHB website (checked 2026-12-22). This repository therefore does not distribute them. Before you redistribute them, ask LNE-LNHB.
- **Changes made by the harvester:** it replaces bytes that are not valid UTF-8.

### 3. Measured ²¹⁰Pb beta spectrum
- **File:** `measured/pb210_zhang2026.json`
- **Source:** S. Zhang et al., *Pb210 beta spectrum publication data*, Zenodo (2026), https://doi.org/10.5281/zenodo.24352767
- **Terms:** [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/) (read 2026-12-22).
- **Changes made by the harvester:** it converts the tables `figure4.xlsx` and `EDFig4.xlsx` to JSON, and keeps the fitted components only at the measured energies. The published values are not changed.

### 4. Measured ²⁴¹Pu beta spectrum
- **File:** `measured/pu241_lee2026.json`
- **Source:** C. Lee et al. (MAGNETO-ν), *Phys. Rev. C* **113**, 024620 (2026), https://doi.org/10.1103/4xt7-mdyv; source files of arXiv:2503.18350v5
- **Terms:** [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/), for the article and for the arXiv version (read 2026-12-24).
- **Changes made by the harvester:** the authors give no data file. [`tools/pu241_figure.py`](../../tools/pu241_figure.py) reads the counts and the fitted components of Channel 0 from the vector figure of the fit, fills bins that the plotting program left out, and scales the components to the published fit.

### 5. Measured ⁹⁹Tc beta spectra
- **File:** `measured/tc99_paulsen2024.json`
- **Source:** M. Paulsen et al., *Phys. Rev. C* **110**, 055503 (2024), https://doi.org/10.1103/PhysRevC.110.055503; source files of arXiv:2309.14014v3
- **Terms:** [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/) for the article in the journal (read 2026-12-25). The arXiv version has the arXiv non-exclusive license, which does not permit redistribution of its files. This repository does not contain them.
- **Changes made by the harvester:** the authors give no data file. [`tools/tc99_figure.py`](../../tools/tc99_figure.py) reads the counts of the PTB and LNHB measurements from the vector figure of the spectra, averages them over bins of 1 keV, and calculates statistical errors.

[`docs/MEASURED.md`](../../docs/MEASURED.md) is derived from the data in sections 3, 4, and 5. It also uses measured shape-factor coefficients from the literature, with a citation for each one.

## No Endorsement
`bspc` is an independent project. The IAEA, CEA, LNE-LNHB, DDEP, NNDC, the author of BetaShape, and the authors of the measurements do not endorse it, and they are not responsible for the comparisons made here.
