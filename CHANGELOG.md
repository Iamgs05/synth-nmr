# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- **CI exercises the `[ml]` extra it is meant to test.** The ML job installed a hand-written `torch<2.16` pin rather than the extra, so the job passed no matter what `pyproject.toml` declared and the two could drift apart unnoticed. Dependabot's proposal to relax the cap to `<2.17` ([#26](https://github.com/elkins-lab/synth-nmr/pull/26)) passed every check while installing a combination that cannot run; the breakage had to be found by hand. The job now installs `.[ml]` with the torch CPU index primary and PyPI as fallback, reapplies the matrix NumPy version afterwards, and imports `GATConv` explicitly so an incompatible torch/torch-geometric pair fails CI instead of only failing for users.

## [0.12.0] - 2026-12-21

### Changed
- **The bundled neural checkpoint is retrained** on the corrected `TRAINING_PAIRS`. The checkpoint that shipped before had learned from the mismatched labels, and on the independent five-protein benchmark it was far worse than the empirical model on every nucleus (CB 11.86 vs 2.76 ppm RMSE, CA 4.23 vs 1.57, N 6.12 vs 4.32, and H anti-correlated at *r* = −0.105). Retrained, it is at least as good as the empirical model on most nuclei: N 4.19 vs 4.32 ppm, CB 2.42 vs 2.76, C 1.41 vs 1.67, CA 1.55 vs 1.57, with H (0.77 vs 0.75) and HA (0.41 vs 0.38) marginally worse. A sweep over four seeds confirms the gains are not a lucky initialisation.
- **Training is reproducible**: `train()` now seeds torch, so weight initialisation and per-epoch shuffling follow `--random-state`. Two runs at the same seed produce bit-identical weights. Saving a checkpoint also works again — the retraining path had been broken since `model_type` was added to `NeuralShiftPredictor`, and raised `AttributeError` before it could write a file.
- **Tool versions are pinned**, so that a release of a tool can no longer turn CI red without a change to the code. `ruff` and `mypy` are pinned exactly in the `[dev]` extra (`ruff==0.17.8`, `mypy==2.5.0`) because both gate CI on rules that change between releases; `pytest`, `pytest-mock` and `pytest-cov` keep their floors and gain upper bounds. The documentation toolchain moves to a pinned `requirements-docs.txt`, which `.github/workflows/docs.yml` installs. `requirements-dev.txt` now matches the `[dev]` extra and includes the `mypy` it was missing.
- **Pre-commit hooks agree with CI**: the `ruff` revision tracks the pinned `ruff`, with `ruff-format` restricted to Python files (v0.17 added Markdown to that hook, which would reformat code blocks in `README.md` and `docs/` that CI does not touch). The `mypy` hook moves to v2.5.0, matching the pinned `mypy`, and is scoped to `synth_nmr/`, matching CI's `mypy synth_nmr`. At v1.15.0 that hook could no longer run at all against current numpy, whose stubs use `type` statements it cannot parse; it had been passing only from stale pre-commit caches. It no longer checks `tests/`, where mypy 2.5.0 reports 281 pre-existing errors across 27 files.
- **README**: Restructured to lead with what the package does and why, with a comparison table of the observables, a Validation section, and the CLI and API details moved to links into the documentation.
- **`TRAINING_PAIRS` format (breaking)**: entries are now `(PDB_ID, chain, BMRB_ID, name)` rather than `(PDB_ID, BMRB_ID)`. `load_matched_dataset` accepts a `pairs` argument for custom sets.
- **Python support (breaking)**: Now requires Python 3.11 or newer (`requires-python = ">=3.11"`); classifiers updated to 3.11–3.14 to match the CI matrix. Python 3.8–3.10 are no longer supported.
- **Repository**: All GitHub, documentation, Colab and Zenodo links now point to the `elkins-lab` organization.
- **Citation**: README badge and BibTeX now use the Zenodo concept DOI `10.5281/zenodo.18855128`, which always resolves to the latest release.

### Fixed
- **`synth-nmr[ml]` installed a combination that cannot run**: `torch` is now capped below 2.16 in that extra. torch 2.16 removed `torch.jit.script`, which torch-geometric 2.8.1 calls while importing `torch_geometric.llm`, so importing the GNN path raised `AttributeError`. torch-geometric declares no torch constraint of its own, so pip paired the two and any fresh `pip install "synth-nmr[ml]"` was broken. Found by installing the extra in CI for the first time.
- **The trained checkpoint was missing from the published package (important)**: `synth_nmr/models/neural_shifts_v1.pt` is data rather than code, and nothing declared it as package data, so it was absent from every wheel and sdist on PyPI — verified against the published 0.11.6 artifacts. Anyone who installed from PyPI or conda and constructed a `NeuralShiftPredictor()` silently got **random weights**, announced only at `logging.INFO`, which is hidden by default. The checkpoint now ships via `[tool.setuptools.package-data]` and `MANIFEST.in`, the fallback logs at `WARNING` and says the predictions are meaningless, and the publish workflow fails the release if either distribution lacks it. The default `predict_chemical_shifts` path was unaffected, as it uses SHIFTX2 or the empirical model.
- **`requirements.txt` contradicted the package**: it capped NumPy at `<2.0` while `pyproject.toml` allowed NumPy 2 and CI tested 2.2.6 and 2.3.5, so anyone installing from that file got a constraint the package does not have. It was also missing `synth-core`, a runtime dependency. Nothing in the repository referenced the file, which is why the drift went unnoticed.
- **Training data (important)**: 9 of the 11 entries in `TRAINING_PAIRS` paired a structure with the BMRB entry of a *different protein* — `1GB1` (protein G) was matched to DsbA shifts, `1C08` (an antibody) to ubiquitin unfolded in urea, and the comments naming each protein were mostly wrong too. Any model trained on that list, and `scripts/benchmark_experimental.py`, learned from or reported on mismatched labels. The list is now eight verified pairs (barnase, RNase A, RNase H, HPr, CspA, staphylococcal nuclease, CheY, alpha-1-antitrypsin), each checked for sequence identity *and* read to exclude solid-state, denatured, peptide-fragment and ligand-complex entries, which sequence identity alone does not catch.
- **Residue numbering (important)**: `load_matched_dataset` assumed a BMRB sequence ID equals the PDB residue ID. The two disagree often — for CheY they disagree for every residue — so shifts were attached to the wrong residues with no error. Shifts are now aligned onto the structure with `map_residues` and returned keyed by the structure's own residue IDs; pairs below 95% identity or 80% coverage are refused rather than returned with mismatched labels.
- **Chain selection**: `load_matched_dataset` returned every protein chain of a structure while scoring shifts against one entity, so labels could land on the wrong copy. The chain is now named in `TRAINING_PAIRS` and selected on load.
- **Tests downloaded into the repository and needed the network**: three separate leaks, all of which wrote into `data/` on every run. `test_train_gnn_script_execution` re-executed `train_gnn` with `runpy` after deleting it from `sys.modules`, so the fresh import rebound the real loader and the mock stopped applying; the deletion also left later tests holding a different module object than the one `mock.patch` patched, so they too fetched every training structure (they now use `mocker.patch.object` on the module they call into, and the `sys.modules` entry is restored). `test_cli_validate_shifts` patched this process while the CLI ran in a subprocess, so the patches never applied: it downloaded BMRB 17769 and then asserted nothing at all (its body was `pass`). It now runs the subprocess in a temporary directory with the entry already cached, and asserts the validation output.
- **Documentation**: Corrected the `calculate_relaxation_rates` example and API reference (`field_mhz`, `tau_m_ns`, `s2_map`); noted that NOE, relaxation and RDC calculations need hydrogens; CLI examples use the installed `synth-nmr-cli` command; quoted `pip install "synth-nmr[...]"` so extras work in zsh.
- **Docs build**: `mkdocs.yml` now uses `pymdownx.arithmatex.arithmatex_fenced_format` for `math` fences; `fence_mathjax_format` was removed in pymdown-extensions 14.0 and broke the GitHub Pages deploy.
- **Testing**: Tests no longer write into the repository or need network access; a stray call downloaded 20 PDB/BMRB files into `./nonexistent` on every run. Removed those accidentally committed files and `test_traj.pdb`.

### Added
- **Source guide generator**: `scripts/build_source_guide.py` bundles the README, the roadmap, the `docs/science/` pages and the public docstrings of the core modules into one Markdown file for upload to a tool such as NotebookLM. It parses the modules with `ast` rather than importing them, so it runs without the package's dependencies installed, and writes to the gitignored `build/` directory because a committed copy would go stale on the next change. Contributed by [@Iamgs05](https://github.com/Iamgs05) in [#25](https://github.com/elkins-lab/synth-nmr/pull/25).
- **README figure**: predicted against experimental backbone shifts for the five held-out benchmark proteins, one panel per nucleus, in light and dark variants selected by `<picture>`. Generated by `scripts/make_hero_figure.py`, which imports `scripts/benchmark_bmrb.py` rather than reimplementing it, so the figure and the Validation section cannot disagree about what was measured. A test checks that every image the README references is actually committed.
- **CI covers the neural code**: one Linux job now installs the optional `[ml]` stack with CPU-only torch. Until now CI installed `[dev]` only, so torch was never present, every neural test skipped, and `synth_nmr/neural_shifts.py` ran at 41% line coverage — a change to that module could not be checked by CI at all. With the extra job it reaches 100%.
- **Dependency updates**: `.github/dependabot.yml` gives the pins an update path, weekly, for both `pip` and `github-actions`. Action bumps and each toolchain (lint and types, testing, docs) are grouped into one pull request apiece; runtime dependencies stay ungrouped, because a NumPy or biotite bump can change numerical results and deserves its own test run. The `pip` updates use `versioning-strategy: increase-if-necessary`, so an open-ended floor that already allows the new release is left alone and only constraints that genuinely exclude it are changed. Dependabot does not support pre-commit, so the revs in `.pre-commit-config.yaml` still have to be moved by hand alongside a `ruff` or `mypy` bump.
- **Requirements consistency**: tests keep `requirements.txt` and `requirements-dev.txt` in step with `pyproject.toml`, which is what pip actually installs from.
- **Validation**: `scripts/benchmark_bmrb.py` compares predicted backbone chemical shifts against experimental BMRB data for five high-resolution X-ray structures (ubiquitin, GB1, GB3, BPTI, cutinase), reporting RMSE, MAE, bias and Pearson *r* per nucleus, pooled and per protein, as Markdown or JSON. Its proteins are deliberately disjoint from `TRAINING_PAIRS`, and a test enforces that.
- **Citation**: `CITATION.cff` enables GitHub's "Cite this repository" button; a test keeps its version in step with `pyproject.toml`.
- **Parsing**: `parse_bmrb_residue_names` and `map_residues` in `synth_nmr.data_pipeline` align a BMRB entry to a structure by sequence.
- **Testing**: `tests/test_readme_examples.py` runs the README quick start, and `tests/test_cli.py` exercises the installed `synth-nmr-cli` entry point.
- **Typing**: Fully type-hinted `tests/test_cli.py`, `tests/test_trajectory.py` and `tests/test_readme_examples.py` so the strict pre-commit mypy hook passes.
- **Tooling**: The pre-commit `check-yaml` hook runs with `--unsafe` so it accepts the `!!python/name` tags in `mkdocs.yml`.
- **CI**: GitHub Actions moved to their Node 24 releases (checkout v7, setup-python v7, cache v6, upload-artifact v7, download-artifact v8, codecov-action v7, action-gh-release v3); the `FORCE_JAVASCRIPT_ACTIONS_TO_NODE24` workaround is removed.
- **CI**: macOS jobs reduced to Python 3.11 and 3.14, since capacity-constrained macOS runners were leaving jobs unscheduled.

### Removed
- `generate_synthetic_structures()` from `scripts/train_neural_shifts.py`, which nothing called and which depended on `synth-pdb` being installed. Contributed by [@Iamgs05](https://github.com/Iamgs05) in [#24](https://github.com/elkins-lab/synth-nmr/pull/24).
- 18 cached PDB and BMRB files in `data/` (5.1 MB) left over from the old `TRAINING_PAIRS` list and referenced by nothing: `1A1X`, `1BRV`, `1C08`, `1P7E`, `1R0B`, `2A3D`, `2HBB`, `2LZM`, and `bmr15844`, `bmr17769`, `bmr4057`, `bmr4375`, `bmr5387`, `bmr6457`, `bmr6497`, `bmr68`, `bmr7111`, `bmr7359`. `data/bmr17769.str` duplicated the copy in `tests/data/`, which is the one the tests read. The files still used by `scripts/benchmark_j_couplings.py` and `tests/test_bmrb_validation.py` (`1D3Z.pdb`, `1GB1.pdb`, `1UBQ.pdb`, `bmr6488.str`) are kept; everything else `data/` holds is a download cache that rebuilds on demand.
- `synth_nmr_source_guide.txt`, a hand-maintained NotebookLM bundle that had gone stale. It is now generated on demand by `scripts/build_source_guide.py` instead.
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
