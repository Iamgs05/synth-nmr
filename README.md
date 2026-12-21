# synth-nmr

[![Tests](https://github.com/elkins-lab/synth-nmr/actions/workflows/test.yml/badge.svg)](https://github.com/elkins-lab/synth-nmr/actions/workflows/test.yml)
[![codecov](https://codecov.io/gh/elkins-lab/synth-nmr/branch/master/graph/badge.svg)](https://codecov.io/gh/elkins-lab/synth-nmr)
[![PyPI version](https://img.shields.io/pypi/v/synth-nmr)](https://pypi.org/project/synth-nmr/)
[![Python versions](https://img.shields.io/pypi/pyversions/synth-nmr)](https://pypi.org/project/synth-nmr/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Mypy](https://img.shields.io/badge/type--checked-mypy-blue)](http://mypy-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Documentation](https://img.shields.io/badge/docs-MkDocs-blue)](https://elkins-lab.github.io/synth-nmr/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.18855128-blue)](https://doi.org/10.5281/zenodo.18855128)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/13129/badge)](https://www.bestpractices.dev/projects/13129)

**Predict NMR observables from any protein structure: chemical shifts, NOEs, relaxation rates, J-couplings and RDCs, from one `pip install`.**

`synth-nmr` turns 3D coordinates into the quantities NMR spectroscopists measure. Point it at a crystal structure, an AlphaFold model, a designed protein or an MD trajectory, and compare the result with experiment, or use it to generate synthetic NMR data at scale.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/elkins-lab/synth-nmr/master/images/hero_shifts_dark.png">
  <img src="https://raw.githubusercontent.com/elkins-lab/synth-nmr/master/images/hero_shifts_light.png" alt="Six scatter panels, one per backbone nucleus, of predicted against experimental chemical shifts for 2,275 shifts from five held-out proteins. Points cluster along the y = x line. RMSE and Pearson r per nucleus: CA 1.57 ppm, r 0.952; CB 2.76 ppm, r 0.983; C 1.67 ppm, r 0.728; N 4.32 ppm, r 0.720; H 0.75 ppm, r 0.217; HA 0.38 ppm, r 0.753.">
</picture>

<sub>Backbone shifts predicted from crystal structures, against experimental BMRB values. These five proteins are disjoint from the model's training set. Reproduce with `python scripts/make_hero_figure.py`; see [Validation](#validation).</sub>

## Why synth-nmr?

- **All the common observables in one place.** Shifts, NOEs, R1/R2/hetNOE, ³J couplings and RDCs share one structure input and one output format, instead of a separate tool for each.
- **Works with ensembles and MD.** Ensemble-averaged shifts, r⁻⁶-averaged NOEs, RDCs and S² order parameters from NMR bundles or trajectories.
- **Easy to install.** A pure-Python package: `pip install synth-nmr` on Linux, macOS or Windows (all tested in CI). It uses SHIFTX2 automatically when that is installed.
- **Speaks NMR formats.** Reads and writes the NMR Exchange Format (NEF), the exchange format supported by CcpNmr Analysis, CYANA, XPLOR-NIH and wwPDB deposition.
- **Built to be read.** Each module explains the physics it implements, and the [Scientific Background](https://elkins-lab.github.io/synth-nmr/science/) docs cover the theory.

**Typical uses:** validating predicted or designed structures against experimental data; back-calculating observables from MD; generating training data for machine-learning models; teaching NMR.

## Quick Start

```bash
pip install synth-nmr
```

```python
import biotite.structure.io as strucio
from synth_nmr import (
    calculate_synthetic_noes,
    calculate_relaxation_rates,
    predict_chemical_shifts,
    calculate_hn_ha_coupling,
    calculate_rdcs
)

# Load a protein structure
structure = strucio.load_structure("protein.pdb")

# Calculate NOEs
noes = calculate_synthetic_noes(structure, cutoff=5.0)

# Predict relaxation rates
relaxation = calculate_relaxation_rates(
    structure,
    field_mhz=600.0,  # Proton Larmor frequency in MHz
    tau_m_ns=5.0      # Global rotational correlation time in ns
)

# Predict chemical shifts
shifts = predict_chemical_shifts(structure)

# Calculate J-couplings
j_couplings = calculate_hn_ha_coupling(structure)

# Predict RDCs
rdcs = calculate_rdcs(
    structure,
    Da=10.0, # Axial component of alignment tensor (Hz)
    R=0.5    # Rhombic component of alignment tensor
)
```

NOE, relaxation, and RDC calculations require the relevant hydrogen atoms to be
present in the input structure. Add hydrogens before running these calculations
if your structure does not contain them.

Optional extras:

```bash
pip install "synth-nmr[performance]"  # Numba JIT compilation
pip install "synth-nmr[trajectory]"   # MD trajectory / ensemble analysis (MDTraj)
```

## Requirements

- Python 3.11–3.14 (tested)
- NumPy ≥ 1.20
- Biotite ≥ 0.35.0
- Numba ≥ 0.55.0 (optional, for performance)
- MDTraj ≥ 1.9.0 (optional, for trajectories)

## Try It in Your Browser

Interactive tutorials run on Google Colab with no installation:

- [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elkins-lab/synth-nmr/blob/master/examples/interactive_tutorials/basic_nmr_prediction.ipynb) **Basic NMR Prediction**
- [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elkins-lab/synth-nmr/blob/master/examples/interactive_tutorials/advanced_observables.ipynb) **Advanced Observables: J-Couplings, NOEs, and RDCs**
- [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elkins-lab/synth-nmr/blob/master/examples/interactive_tutorials/relaxation_analysis.ipynb) **Relaxation & Dynamics Analysis**
- [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elkins-lab/synth-nmr/blob/master/examples/interactive_tutorials/ensemble_nmr_analysis.ipynb) **Ensemble NMR Analysis: Proteins in Motion**

## What It Calculates

| Observable | Function | Method |
|---|---|---|
| Backbone chemical shifts (N, H, CA, CB, C, HA) | `predict_chemical_shifts` | SHIFTX2 when installed; otherwise an empirical SPARTA+-style model (random coil + secondary-structure offsets + ring currents) |
| NOE distance restraints | `calculate_synthetic_noes` | ¹H–¹H distances within a cutoff, with r⁻⁶ ensemble averaging |
| Relaxation: R1, R2, ¹H–¹⁵N NOE | `calculate_relaxation_rates` | Lipari–Szabo model-free spectral densities |
| ³J(HN–Hα) and other scalar couplings | `calculate_hn_ha_coupling` | Karplus equation, Vuister & Bax (1993) parameters |
| Residual dipolar couplings | `calculate_rdcs` | Backbone N–H vectors in a given alignment tensor (Da, R) |
| Ensemble / MD averages, S² | `synth_nmr.trajectory` | Averaging over NMR bundles or MDTraj trajectories |
| NEF read/write | `synth_nmr.nef_io` | NMR Exchange Format |

Full parameter documentation is in the [API reference](https://elkins-lab.github.io/synth-nmr/api/).

## Validation

Predictions are only useful if you know how accurate they are. `scripts/benchmark_bmrb.py` compares predicted backbone chemical shifts with experimental shifts from the [BMRB](https://bmrb.io) for high-resolution X-ray structures. It reports RMSE, MAE, bias and Pearson r per nucleus, overall and per protein:

```bash
python scripts/benchmark_bmrb.py                          # empirical model
python scripts/benchmark_bmrb.py --methods empirical default --markdown results.md
```

Each PDB/BMRB pair is sequence-aligned before scoring, and the script refuses pairs that do not describe the same protein. Extend the benchmark set with `--pairs your_pairs.csv`.

The benchmark proteins are disjoint from the set the neural model is trained on, so the numbers it reports are a genuine held-out measure. Run it yourself rather than taking a figure on trust — five proteins is a small set, and the ¹⁵N and ¹H predictions in particular have plenty of room left.

## Command-Line Interface

```bash
synth-nmr-cli read pdb protein.pdb predict shifts
synth-nmr-cli read pdb protein.pdb calculate j-coupling
synth-nmr-cli read pdb protein.pdb calculate rdc 10.0 0.5   # Da (Hz), R
```

Run `synth-nmr-cli` with no arguments for an interactive `SynthNMR>` prompt (type `help` for commands). The CLI is also available as `python -m synth_nmr.synth_nmr_cli`. See [Getting Started](https://elkins-lab.github.io/synth-nmr/getting_started/) for details.

## Citation

If you use synth-nmr in your research, please cite it. GitHub's **"Cite this repository"** button (from [`CITATION.cff`](CITATION.cff)) gives APA and BibTeX, or use:

```bibtex
@software{synth_nmr,
  author = {Elkins, George},
  title = {synth-nmr: NMR spectroscopy calculations for protein structures},
  year = {2026},
  doi = {10.5281/zenodo.18855128},
  url = {https://github.com/elkins-lab/synth-nmr}
}
```

Please also cite the methods you rely on (see [References](#references)).

## Contributing

Contributions are welcome: bug reports, new observables, benchmark proteins and documentation fixes alike. See [CONTRIBUTING.md](CONTRIBUTING.md) and the [Roadmap](ROADMAP.md) for ideas. Ask questions in [GitHub Discussions](https://github.com/elkins-lab/synth-nmr/discussions) and report bugs in the [issue tracker](https://github.com/elkins-lab/synth-nmr/issues).

## Related Projects

`synth-nmr` was extracted from [synth-pdb](https://github.com/elkins-lab/synth-pdb) and is part of a family of tools:

- [synth-pdb](https://github.com/elkins-lab/synth-pdb): synthetic protein structure generator
- [synth-saxs](https://github.com/elkins-lab/synth-saxs): SAXS profile simulator (use with synth-dynamics ensembles)
- [synth-cryo-em](https://github.com/elkins-lab/synth-cryo-em): Cryo-EM map simulator
- [synth-dynamics](https://github.com/elkins-lab/synth-dynamics): ANM/Langevin dynamics for NMR ensemble averaging
- [diff-biophys](https://github.com/elkins-lab/diff-biophys): differentiable JAX versions of all NMR kernels
- [diff-ensemble](https://github.com/elkins-lab/diff-ensemble): IDP structural ensemble prediction with NMR restraints
- [Biotite](https://www.biotite-python.org/): computational biology toolkit

## References

<img src="https://raw.githubusercontent.com/elkins-lab/synth-nmr/master/images/NOE_Avenue.jpg" alt="NOE Avenue" width="40%">

This package relies on the following peer-reviewed research:

- **SPARTA+**: For chemical shift predictions.
  > Yang, Y., & Bax, A. (2011). *Journal of Biomolecular NMR*, 51(3), 259–274.

- **Karplus Equation**: For J-coupling calculations.
  > Karplus, M. (1959). *The Journal of Chemical Physics*, 30(1), 11–15.

- **NMR Relaxation**: The underlying theory for relaxation rate predictions.
  > Lipari, G., & Szabo, A. (1982). *Journal of the American Chemical Society*, 104(17), 4546–4559.

- **Residual Dipolar Couplings**: Seminal work on applying RDCs to proteins.
  > Bax, A., & Tjandra, N. (1997). *Journal of the American Chemical Society*, 119(49), 12041-12042.

- **Nuclear Overhauser Effect**: Foundational experimental observation.
  > Solomon, I. (1955). *Physical Review*, 99(2), 559.

- **2D NOESY**: Development of two-dimensional NOE spectroscopy for biomolecules.
  > Kumar, A., Ernst, R. R., & Wüthrich, K. (1980). *Biochemical and Biophysical Research Communications*, 95(1), 1-6.

## License

MIT License: see [LICENSE](LICENSE) for details.
