# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.12.0] - 2026-12-15

### Changed
- **Python support (breaking)**: Now requires Python 3.11 or newer (`requires-python = ">=3.11"`); classifiers updated to 3.11–3.14 to match the CI matrix. Python 3.8–3.10 are no longer supported.
- **Repository**: All GitHub, documentation, Colab and Zenodo links now point to the `elkins-lab` organization.
- **Citation**: README badge and BibTeX now use the Zenodo concept DOI `10.5281/zenodo.18855128`, which always resolves to the latest release.

### Fixed
- **Documentation**: Corrected the `calculate_relaxation_rates` example and API reference (`field_mhz`, `tau_m_ns`, `s2_map`); noted that NOE, relaxation and RDC calculations need hydrogens; CLI examples use the installed `synth-nmr-cli` command; quoted `pip install "synth-nmr[...]"` so extras work in zsh.
- **Docs build**: `mkdocs.yml` now uses `pymdownx.arithmatex.arithmatex_fenced_format` for `math` fences; `fence_mathjax_format` was removed in pymdown-extensions 14.0 and broke the GitHub Pages deploy.
- **Testing**: Tests no longer write into the repository or need network access; a stray call downloaded 20 PDB/BMRB files into `./nonexistent` on every run. Removed those accidentally committed files and `test_traj.pdb`.

### Added
- **Testing**: `tests/test_readme_examples.py` runs the README quick start, and `tests/test_cli.py` exercises the installed `synth-nmr-cli` entry point.
- **Typing**: Fully type-hinted `tests/test_cli.py`, `tests/test_trajectory.py` and `tests/test_readme_examples.py` so the strict pre-commit mypy hook passes.
- **Tooling**: The pre-commit `check-yaml` hook runs with `--unsafe` so it accepts the `!!python/name` tags in `mkdocs.yml`.
- **CI**: GitHub Actions moved to their Node 24 releases (checkout v7, setup-python v7, cache v6, upload-artifact v7, download-artifact v8, codecov-action v7, action-gh-release v3); the `FORCE_JAVASCRIPT_ACTIONS_TO_NODE24` workaround is removed.
- **CI**: macOS jobs reduced to Python 3.11 and 3.14, since capacity-constrained macOS runners were leaving jobs unscheduled.

### Removed
- `synth_nmr_source_guide.txt`, a hand-maintained NotebookLM bundle that had gone stale; the roadmap now proposes generating it on demand.
- `black` from `requirements-dev.txt`; contributor docs now use `ruff format`, matching CI and pre-commit.

## [0.11.6] - 2026-06-30

### Fixed
- **Test Coverage**: Achieved 100% test coverage across all `synth_nmr` modules by adding `tests/test_final_coverage.py` and resolving missing edge case branches.
- **Testing**: Added `tests/conftest.py` with `atom_array_factory` shared fixture to generate dummy geometries and mitigate Biotite SASA division-by-zero warnings. Fully type-hinted the `test_relaxation.py` module for strict mypy compliance.
- **Typing**: Resolved overly strict stack assignments in `AtomArrayStack` that crashed `mypy`.
- **Documentation**: Added comprehensive module and function-level docstrings, resolving all missing docstring errors. Added 6 new API markdown documentation pages to MkDocs (`data_pipeline.md`, `nef_io.md`, `neural_shifts.md`, `structure_utils.md`, `trajectory.md`, `validation.md`).

## [0.11.3] - 2026-06-07

### Security
- Removed compromised `polyfill.io` CDN script from MkDocs configuration to resolve supply-chain vulnerability.

## [0.11.2] - 2026-05-27

### Fixed
- **Core Modules**: Resolved scientific inaccuracies and defects across core calculation modules.
- **Typing**: Resolved `mypy` type errors (no-any-return) across multiple modules.
- **Metadata**: Corrected license specification in `pyproject.toml` to PEP 621 compliant table form.

### Changed
- **Dependencies**: Lifted version caps to support NumPy 2.x and modern JAX stack.
- **Documentation**: Overhauled `README.md` for improved clarity and aesthetics.

## [0.11.0] - 2026-05-18

### Added
- **Argparse CLI**: Replaced manual argument parsing with a robust `argparse` implementation. Added support for subcommands and improved error handling while maintaining interactive mode.
- **Carbon Ring Currents**: Expanded empirical chemical shift predictions (SPARTA+ fallback) to include ring current effects for Carbon-alpha (CA) and Carbon-beta (CB) atoms.

### Changed
- **Vectorized Trajectory Analysis**: Refactored `TrajectoryEnsemble` to use `biotite.structure.AtomArrayStack`. This drastically reduces memory usage and enables high-speed vectorized ensemble averaging using NumPy.
- **S² Performance**: Fully vectorized the `compute_s2_from_trajectory` function, resulting in a ~100x speedup for large MD trajectories.

### Fixed
- **CLI Robustness**: Improved handling of invalid input values in the CLI with clear error messages.
- **Test Coverage**: Added targeted tests for CLI validation, export commands, and trajectory edge cases, reaching 95% total coverage.

## [0.10.0] - 2026-03-30

### Fixed

- **Relaxation Calculations**: Corrected scaling factors in $R_1$, $R_2$, and NOE calculations. Fixed a frequency term sign error for Heteronuclear NOEs in `relaxation.py`.

### Added

- **Scientific Benchmark Suite**: New automated validation for Chemical Shift Index (CSI), J-couplings, RDC distributions, and relaxation parameters in `tests/test_scientific_benchmarks.py`.
- **Dependency Management**: Added `requests` to `requirements-dev.txt` for automated benchmark data retrieval.

### Changed

- **Code Quality**: Resolved all Ruff and mypy errors to improve codebase maintainability and type safety.

## [0.9.0] - 2026-03-29

### Added

- **Security Policy**: Added `SECURITY.md` for security policy and vulnerability reporting.
- **Issue Templates**: Updated issue templates for better bug tracking and feature requests.

### Changed

- **Modernized NMR Infrastructure**: Vectorized core modules (J-coupling and relaxation rate calculations) using NumPy, replacing iterative approaches with highly performant arrays.
- **CLI Refactoring**: Refactored CLI interactive handlers to improve modularity and testability.
- **Test Suite Expansion**: Expanded test suite to 320 tests, achieving project-wide coverage.
- **Ensemble Processing Optimization**: Optimized trajectory and ensemble processing for handling large MD datasets efficiently.
- **Code Quality**:
  - Integrated Ruff for high-performance linting and formatting, replacing Black/Flake8.
  - Resolved `mypy` static analysis errors and enforced comprehensive `PEP 484` type hint compliance.

### Fixed

- **NOE Processing**: Fixed synthetic NOE processing bug in ensemble averaging logic.
- **Backbone Angles**: Resolved test error caused by a mismatch in backbone angles count (76) versus residue count (134).

## [0.8.0] - 2026-03-10

### Changed

- **Breaking Change**: Renamed the `coupling` module to `j_coupling` to better
  reflect its purpose and avoid ambiguity.  Integration points using
  `synth_nmr.coupling` must now use `synth_nmr.j_coupling`.
- **`synth_nmr/j_coupling.py`**: Refactored the module with significantly expanded
  J-coupling capabilities.
    - Added `calculate_ha_hb_coupling()` — side-chain chi1-dependent 3J(Ha, Hb)
      prediction using Karplus constants.
    - Added `calculate_c_cg_coupling()` — chi1-dependent 3J(C', Cg) prediction
      providing an unambiguous probe for side-chain rotamers.
    - Added extensive educational documentation on the physics of J-coupling, the
      Karplus curve, and the importance of side-chain rotamer distributions.
    - Standardized internal dihedral calculation logic to ensure consistency across
      backbone and side-chain measurements.

## [0.7.2] - 2026-03-04

### Fixed

- **`synth_nmr/relaxation.py`** — `calculate_relaxation_rates()`: Heteronuclear NOE
  values were identical for every residue (a flat horizontal line), regardless of
  backbone flexibility.  Root cause: when the fast internal motion timescale `tau_f`
  defaults to 0, the order parameter S² cancels exactly in the ratio of the
  cross-relaxation rate to R₁, making NOE a function of τ_m and field strength only.
  Fix: a per-residue `tau_f` is now derived from S² using the heuristic
  `tau_f = (1 − S²) × 500 ps + 50 ps` (range 50–550 ps), consistent with
  MD-derived backbone timescales.  Flexible residues (low S²) now correctly produce
  lower HetNOE values (approaching 0 and negative) while rigid secondary-structure
  elements (high S²) give HetNOE ≈ 0.5–0.8, matching experimental profiles.
  Reference: Lipari & Szabo (1982) *J Am Chem Soc* **104**:4546.

## [0.7.0] - 2026-03-03


### Added

- **MD Trajectory / Ensemble NMR** (`synth_nmr/trajectory.py`): New module for
  multi-frame NMR analysis.  Features:
    - `load_trajectory()` — load NMR ensembles or MD trajectories from a list of
      `AtomArray` frames (or MDTraj `Trajectory` objects).
    - `compute_s2_from_trajectory()` — backbone S² order parameters via
      Lipari-Szabo vector autocorrelation ($S^2 = |\langle\hat{\mu}\rangle|^2$).
    - `ensemble_average_shifts()` — arithmetic mean across conformers (fast exchange).
    - `ensemble_average_noes()` — $r^{-6}$-weighted effective distances
      ($r_\text{eff} = \langle r^{-6}\rangle^{-1/6}$).
    - `ensemble_average_rdcs()` — arithmetic mean RDC over ensemble.
    - Full test suite in `tests/test_trajectory.py` (45 tests, all passing).
- **SHIFTX2 integration** (`synth_nmr/chemical_shifts.py`): `predict_chemical_shifts()`
  now uses SHIFTX2 (Han et al. 2011) when available in PATH, achieving ~0.44 ppm Cα
  RMSD vs ~0.9–1.1 ppm for the built-in SPARTA+ model.  Automatic fallback to SPARTA+
  with a logged warning if SHIFTX2 is absent or crashes.  New `ShiftX2Predictor` class
  available for direct use.
- **New tutorial**: `docs/tutorials/ensemble_nmr_analysis.ipynb` — 8-cell Google Colab
  notebook demonstrating S², ensemble-averaged shifts, NOE r⁻⁶ vs arithmetic mean, and
  RDC ensemble averaging using the 1D3Z 10-conformer Ubiquitin NMR ensemble.
- **New science doc**: `docs/science/shiftx2.md` — comprehensive guide to SHIFTX2
  integration (accuracy comparison table, installation instructions, API reference,
  fallback logic diagram, and automated test coverage table).

### Changed

- **`synth_nmr_cli.py`**: CLI `ensemble` commands now correctly merge the nested
  `{method: {res_id: {atom: shift}}}` dict from `predict_chemical_shifts()` before
  passing to `ensemble_average_shifts()`.  Added `Dict` and `Tuple` to typing imports.
  Added `# type: ignore[attr-defined]` for `noe_dict.items()` where mypy cannot
  resolve the type.
- **`docs/tutorials/advanced_observables.ipynb`**: Upgraded with improved
  visualisations (J-coupling coloured by secondary structure, NOE dual-panel figure
  showing pair count vs. r⁻⁶ signal power, RDC bar chart with sign colouring) and a
  new Section 5 — ensemble NOE effects with r_eff vs r_arith scatter and per-residue
  error bar chart.
- **`docs/tutorials/relaxation_analysis.ipynb`**: Upgraded to a 4-panel relaxation
  figure (R₁, R₂, hetNOE, S²) and a new Section 5 comparing heuristic S² against
  trajectory-derived S² from the 10-conformer ensemble, with Pearson correlation plot.
- **`mkdocs.yml`**: Added Ensemble NMR Analysis tutorial and SHIFTX2 Integration
  doc page to site navigation.
- **`README.md`**: Added PyPI version, Python versions, Ruff, Mypy, and License
  badges; added fourth Colab badge for Ensemble NMR Analysis tutorial; added
  `pip install synth-nmr[trajectory]` install variant; added MD Trajectory /
  Ensemble NMR to Features list.

### Fixed

- **`synth_nmr/synth_nmr_cli.py`** (ruff E713): `not args[j].lower() in (...)` →
  `args[j].lower() not in (...)`.
- **`tests/test_trajectory.py`** (ruff F841): Removed unused `frames` list
  comprehension in `test_returns_dict_of_residue_ids`.
- **`synth_nmr/trajectory.py`** (mypy no-redef): Renamed local variable `frames` to
  `mdtraj_frames` in MDTraj object loading branch.
- **Tutorial notebooks**: Fixed `AttributeError` in ensemble NOE cells —
  `calculate_synthetic_noes()` returns a `list` of dicts, not a nested dict; replaced
  incorrect `raw.items()` iteration with a `for entry in raw:` loop.



## [0.6.1] - 2026-02-21

### Changed
- **Numpy Compatibility**: Relaxed numpy dependency pin to `<3.0` to resolve binary incompatibilities (`numpy.dtype size changed`) encountered when installed alongside `numpy 2.x`.
