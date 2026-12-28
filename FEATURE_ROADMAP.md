# AeroTwin Feature Roadmap

**Target Branch:** `internship/aerotwin-development` (branched from `main`)  
**Scope:** Modular 1D transient heat PINN framework built cleanly alongside existing `pinn/day1_*.py` scripts (no working Day 1 code overwritten or removed).  
**Dependency Policy:** Core functionality uses only `torch`, `numpy`, `matplotlib` (optional at runtime for plotting), and Python standard library (`dataclasses`, `json`, `pathlib`, `argparse`, `csv`, `time`). `pytest` is used for tests.

---

## Prioritization Overview

| Priority | # | Feature | Primary Modules | Effort | Compatibility |
| --- | --- | --- | --- | --- | --- |
| P0 (Foundation) | 1 | Configurable Physics, Model & Experiment Schemas + Reproducibility | `configs/`, `pinn/config.py`, `pinn/repro.py`, `tests/` | Low–Med | Pure additive |
| P0 (Foundation) | 2 | Parameterized Reference Numerical Solvers (FTCS & Crank-Nicolson) | `reference/`, `tests/` | Medium | Pure additive |
| P0 (Core) | 3 | Configurable PINN Architecture & Shared Physics Loss Engine | `pinn/model.py`, `pinn/physics.py`, `tests/` | Medium | Mirrors `day1_heat1d.py` |
| P1 (Core ML) | 4 | Adaptive Collocation Sampling & Modular Training Pipeline | `pinn/sampling.py`, `pinn/trainer.py`, `tests/` | High | Reuses Features 1–3 |
| P1 (Evaluation) | 5 | Evaluation Metrics, Automated FD Validation & Diagnostics | `eval/`, `tests/` | Medium | Reuses Features 2–3 |
| P1 (MLOps) | 6 | Model Checkpoint Management & Experiment Comparison Reports | `pinn/experiments.py`, `.gitignore`, `tests/` | Medium | Reuses Features 1, 4, 5 |
| P2 (Architecture) | 7 | Reusable Geometry Interface & Nondimensionalization Utilities | `geometry/`, `tests/` | Low–Med | Prepares 2D/3D path |
| P2 (Usability) | 8 | High-Level Python API, CLI Runner & Complete Documentation | `api/`, `README.md`, `CHANGELOG.md`, `PROGRESS.md` | Medium | Orchestrates Features 1–7 |

---

## Detailed Feature Specifications

### Feature 1: Configurable Physics, Model & Experiment Schemas + Reproducibility

- **Priority:** P0 (Foundation)
- **Problem it solves:** Physical constants (`FO = 0.1`, `BI = 2.5`, ramp time `0.1`), architecture dimensions (`width = 32`, `depth = 3`), training hyperparameters (`STEPS = 8000`, `LR = 1e-3`, `n_f`, `n_b`), and random seeds are hardcoded inside individual scripts in `pinn/`. Invalid values (e.g., negative `Fo` or zero hidden width) are never caught upfront.
- **Why it is useful for AeroTwin:** Separates experiment specification from implementation code, enables reproducible multi-seed/multi-regime runs (different Biot/Fourier numbers for turbine/thermal components), and gives every downstream module a validated configuration contract.
- **Files to create / modify:**
  - Create `pinn/config.py` (typed dataclasses: `PhysicsConfig`, `ModelConfig`, `SamplingConfig`, `TrainingConfig`, `ExperimentConfig`, JSON load/save, strict validation)
  - Create `pinn/repro.py` (`set_seed()` covering `random`, `numpy`, `torch`, and CUDA; `resolve_device()`; environment snapshot helper)
  - Create `configs/baseline_1d.json`, `configs/lbfgs_1d.json`, `configs/adaptive_1d.json` (JSON presets matching baseline and enhanced runs)
  - Create `tests/test_config.py`
- **Implementation approach:** Use standard-library `dataclasses` and `json` so no new required dependencies are introduced. Add explicit `__post_init__` validation raising informative `ValueError` messages for out-of-range parameters, unknown activations, unsupported gas profiles, or invalid bounds.
- **Dependencies required:** Python standard library + `torch`, `numpy`.
- **Testing strategy:** Unit tests verifying default presets match Day 1 baseline (`Fo=0.1`, `Bi=2.5`, `width=32`, `depth=3`, `lr=1e-3`), JSON round-trip equality, rejection of invalid inputs (negative `Fo`, `x_max <= x_min`, unknown optimizer/activation, negative loss weights), and deterministic tensor/array generation after `set_seed()`.
- **Expected outcome:** Every experiment can be defined in a small, readable config file and reproduced deterministically without editing Python source code.

---

### Feature 2: Parameterized Reference Numerical Solvers (FTCS & Crank-Nicolson)

- **Priority:** P0 (Foundation)
- **Problem it solves:** `solve_fd()` lives inside `pinn/day1_heat1d.py`, reads module-level globals (`FO`, `BI`), hardcodes the linear ramp gas profile, and only supports explicit FTCS (which requires `r = Fo * dt / dx^2 < 0.5`, forcing very large `nt` for finer grids or higher `Fo`). The `reference/` package is empty.
- **Why it is useful for AeroTwin:** Decouples ground-truth physics validation from the neural network and provides an unconditionally stable, second-order implicit solver (Crank-Nicolson) so AeroTwin can validate PINNs across wider `(Fo, Bi)` parameter regimes quickly and accurately.
- **Files to create / modify:**
  - Create `reference/profiles.py` (shared gas temperature profiles for both NumPy and PyTorch: `ramp`, `step`, `sinusoidal`)
  - Create `reference/fd1d.py` (`FDSolution` dataclass, parameterized `solve_ftcs()`, `solve_crank_nicolson()` with pure-NumPy Thomas tridiagonal solver, unified `solve_reference()`, and `check_grid_convergence()`)
  - Modify `reference/__init__.py` (clean public exports)
  - Create `tests/test_reference.py`
- **Implementation approach:** Generalize the ghost-point Robin BC ($x = x_{\min}$) and Neumann BC ($x = x_{\max}$) from `day1_heat1d.py`. For Crank-Nicolson, build the tridiagonal system using second-order centered differences in space and trapezoidal rule in time, solved with a lightweight $O(N)$ Thomas algorithm in NumPy (zero SciPy dependency). Match `profiles.py` formulas identically between NumPy and PyTorch.
- **Dependencies required:** `numpy` (and `torch` only for the PyTorch profile helper).
- **Testing strategy:** Verify `solve_ftcs()` reproduces `pinn/day1_heat1d.py:solve_fd()` numerically to machine precision at default settings; verify `solve_crank_nicolson()` agrees tightly with FTCS on fine grids; test stability error raised when FTCS violates `r >= 0.5` while Crank-Nicolson succeeds; test physical sanity (monotonic approach toward `g(t)`, bounded values, zero solution when `g(t)=0`, grid convergence error decreasing on refinement).
- **Expected outcome:** A fast, trustworthy, reusable `reference/` solver suite supporting arbitrary `(Fo, Bi)`, domain sizes, and gas temperature profiles.

---

### Feature 3: Configurable PINN Architecture & Shared Physics Loss Engine

- **Priority:** P0 (Core)
- **Problem it solves:** `HeatPINN` hardcodes `Tanh` activations and `t * net(x, t)` IC enforcement without domain normalization. Worse, PDE and BC loss computation is copy-pasted verbatim across `day1_heat1d.py`, `day1_seeds.py`, `day1_seeds_lbfgs.py`, and `day1_diagnose.py` (and `day1_seeds.py` / `day1_seeds_lbfgs.py` are byte-for-byte duplicates).
- **Why it is useful for AeroTwin:** Eliminates duplicated physics math (single source of truth), lets interns experiment cleanly with network depth/width, activations (`tanh`, `gelu`, `silu`, `sin`), soft vs hard ICs, Fourier feature embeddings, and loss weighting without breaking the baseline.
- **Files to create / modify:**
  - Create `pinn/model.py` (`ConfigurableHeatPINN`, `Sine` activation, optional `FourierFeatureEmbedding`, activation factory, parameter count helper, config attachment)
  - Create `pinn/physics.py` (`grad()`, `pde_residual()`, `left_robin_residual()`, `right_bc_residual()` supporting Neumann/Dirichlet/Robin, `compute_loss_components()`, `weighted_total_loss()`)
  - Create `tests/test_model.py` and `tests/test_physics.py`
- **Implementation approach:** Keep default settings (`width=32`, `depth=3`, `activation="tanh"`, `hard_ic=True`, `fourier_features=0`) functionally equivalent to `day1_heat1d.py:HeatPINN`. Normalize coordinates internally into `[0, 1]` when `x_max != 1` or `t_max != 1` so training stays well-conditioned. In `pinn/physics.py`, compute autograd derivatives cleanly with respect to physical coordinates `(x, t)`.
- **Dependencies required:** `torch`, `numpy`.
- **Testing strategy:** Shape and finiteness tests across activations and optional Fourier features; exact hard-IC check `model(x, 0) == 0`; exact analytical residual tests on known polynomials/exponentials (e.g., $\theta(x, t) = x^2 + 2 \text{Fo}\, t$ yields zero PDE residual identically); boundary condition residual checks; gradient flow verification.
- **Expected outcome:** Clean, reusable model and physics modules ready to power sampling, training, evaluation, and checkpointing.

---

### Feature 4: Adaptive Collocation Sampling & Modular Training Pipeline

- **Priority:** P1 (Core ML)
- **Problem it solves:** All Day 1 scripts draw uniform random collocation points, even though early-time ramp dynamics ($t \in [0, 0.1]$) and the convective wall ($x = 0$) have much steeper gradients than late-time insulated regions. Each script also reimplements its own ad-hoc training loop with minimal convergence monitoring.
- **Why it is useful for AeroTwin:** Lets us experimentally compare uniform vs stratified vs Residual-based Adaptive Refinement (RAR) sampling, and Adam vs Adam+L-BFGS vs CosineAnnealingLR, with quantitative convergence tracking rather than guesswork.
- **Files to create / modify:**
  - Create `pinn/sampling.py` (`CollocationBatch`, `sample_uniform()`, `sample_stratified()`, `sample_residual_adaptive()` / RAR refinement pool, deterministic validation grid builder)
  - Create `pinn/trainer.py` (`TrainingResult` dataclass, `PINNTrainer` supporting `Adam`/`AdamW`, optional LR scheduler, optional Stage-2 `L-BFGS`, periodic adaptive resampling, fixed-val physics loss logging, optional reference L2 tracking, early stopping, wall-clock timing)
  - Create `tests/test_sampling.py` and `tests/test_trainer.py`
- **Implementation approach:** Implement RAR cleanly: evaluate $|r_{\text{PDE}}(x, t)|$ on a candidate pool, select high-residual points (top-k or probability-weighted mixture with uniform points so no region is starved), and merge or resample at configurable intervals. Wrap Adam + optional L-BFGS cleanly inside `PINNTrainer.fit()`, reusing `pinn/physics.py`.
- **Dependencies required:** `torch`, `numpy`.
- **Testing strategy:** Verify sampling bounds, shapes, determinism under fixed seed, and that RAR concentrates extra points where synthetic residuals are largest. Verify `PINNTrainer.fit()` reduces loss on a tiny fast run (few steps on CPU), supports Adam-only and Adam+L-BFGS modes, triggers early stopping properly, and logs finite histories of expected lengths.
- **Expected outcome:** One modular trainer capable of running controlled ablations (optimizer, architecture, sampling strategy, loss weights) reliably on CPU or GPU.

---

### Feature 5: Evaluation Metrics, Automated FD Validation & Diagnostics

- **Priority:** P1 (Evaluation)
- **Problem it solves:** `eval/` is empty. Day 1 evaluation only reports relative L2 error at `t = 1.0` (or four hardcoded times `[0.1, 0.3, 0.6, 1.0]`), with no MAE/RMSE/max-error, no residual distribution stats, and no error or residual heatmaps.
- **Why it is useful for AeroTwin:** Gives thorough, rigorous validation beyond a single endpoint number and reveals *where* and *when* the PINN makes its largest errors (e.g., convective wall at early ramp time).
- **Files to create / modify:**
  - Create `eval/metrics.py` (`compute_error_metrics()` -> rel L2 %, MAE, RMSE, max abs error; `evaluate_against_reference()` with NumPy interpolation support if evaluation grid differs from FD grid; `compute_residual_stats()` -> mean, RMS, max, p95 of $|r_{\text{PDE}}|$ and BCs)
  - Create `eval/plotting.py` (temperature slice comparison, absolute error heatmap, PDE residual heatmap, component loss curves, multi-run comparison bar chart — with lazy `matplotlib` import and clear error message if missing)
  - Modify `eval/__init__.py`
  - Create `tests/test_eval_metrics.py` (and plotting smoke test skipped cleanly if `matplotlib` is unavailable)
- **Implementation approach:** Compute all numerical metrics in pure NumPy/PyTorch so evaluation works even in headless/CI environments without `matplotlib`. Use the non-interactive `Agg` backend in `eval/plotting.py` when saving figures.
- **Dependencies required:** `numpy`, `torch`; `matplotlib` optional (only required when calling plotting functions).
- **Testing strategy:** Unit tests for exact-match zero errors, known constant-offset errors (verifying MAE/RMSE/max/rel L2%), zero-reference handling (avoiding division by zero), grid interpolation accuracy, and residual statistics on synthetic arrays.
- **Expected outcome:** Complete, automated validation and diagnostic plotting suite reusable across all experiments and future AeroTwin models.

---

### Feature 6: Model Checkpoint Management & Experiment Comparison Reports

- **Priority:** P1 (MLOps)
- **Problem it solves:** Trained models are thrown away after each script exits. No configs, metrics, loss histories, or run metadata are saved, and comparing runs requires manually reading console output or images. `.gitignore` does not ignore generated checkpoints or run folders.
- **Why it is useful for AeroTwin:** Enables model reuse (inference/evaluation without retraining), full auditability of internship experiments, and automated Markdown/CSV comparison tables backing every performance claim.
- **Files to create / modify:**
  - Create `pinn/experiments.py` (`save_checkpoint()`, `load_checkpoint()`, `ExperimentTracker` writing `config.json`, `metrics.json`, `loss_history.csv`, `checkpoint.pt`, and optional plots under `runs/<name>_<timestamp>/`; `load_experiment_runs()` and `generate_comparison_report()` producing Markdown + CSV)
  - Modify `.gitignore` (ignore `runs/`, `*.pt`, `*.pth`)
  - Create `tests/test_experiments.py`
- **Implementation approach:** Store pure tensor `state_dict` weights in `checkpoint.pt` (loaded safely with `torch.load(..., weights_only=True, map_location=...)`) alongside structured JSON sidecar files (`config.json`, `metadata.json`, `metrics.json`) for safety and PyTorch 2.x forward compatibility.
- **Dependencies required:** `torch`, `numpy`, standard library (`json`, `csv`, `pathlib`, `datetime`).
- **Testing strategy:** Round-trip checkpoint save/load test verifying exact prediction equality on random inputs; corrupted/missing checkpoint error handling; tracker directory creation and file contents verification using `tmp_path`; Markdown/CSV comparison report generation and ranking order verification across mock runs.
- **Expected outcome:** Every training run is cleanly archived, reloadable, and directly comparable without manual bookkeeping.

---

### Feature 7: Reusable Geometry Interface & Nondimensionalization Utilities

- **Priority:** P2 (Architecture)
- **Problem it solves:** `geometry/` is empty. Spatial domain bounds `[0, 1]` and boundary identities (`x = 0`, `x = 1`) are assumed implicitly throughout the code, and physical engineering parameters ($k, \rho, c_p, h, L$) are not separated from nondimensional parameters (`Fo`, `Bi`).
- **Why it is useful for AeroTwin:** AeroTwin's long-term goal is geometry-dependent thermal digital twins (e.g., turbine blades / airfoils). Defining a lightweight, clean geometry contract now prepares the codebase for 2D/3D domains without over-engineering today.
- **Files to create / modify:**
  - Create `geometry/base.py` (`DomainGeometry` ABC with `spatial_dim`, `bounds`, `boundary_names`, `sample_interior()`, `sample_boundary()`, `contains()`, `outward_normal()`, `normalize()`)
  - Create `geometry/slab1d.py` (`Slab1D` implementation for `[x_min, x_max]` with `"left"` and `"right"` boundaries)
  - Create `geometry/units.py` (`ThermalMaterial` dataclass and helpers computing thermal diffusivity $\alpha = k / (\rho c_p)$, Fourier number $\text{Fo} = \alpha t_{\text{ref}} / L^2$, Biot number $\text{Bi} = h L / k$, and temperature/coordinate nondimensionalization)
  - Modify `geometry/__init__.py`
  - Create `tests/test_geometry.py`
- **Implementation approach:** Keep the interface minimal and directly usable by `pinn/sampling.py` and `api/` today. Validate positive material properties and valid slab bounds.
- **Dependencies required:** `numpy`, `torch`, standard library.
- **Testing strategy:** Verify `Slab1D` interior/boundary sampling ranges, outward normals (`-1.0` at left, `+1.0` at right), `contains()` inside/outside/boundary checks, normalization round-trips, and exact hand-calculated `Fo`/`Bi`/$\alpha$ values with rejection of invalid material properties.
- **Expected outcome:** Clean physical-to-nondimensional bridge and extensible geometry abstraction ready for future 2D/3D AeroTwin modules.

---

### Feature 8: High-Level Python API, CLI Runner & Complete Documentation

- **Priority:** P2 (Usability)
- **Problem it solves:** `api/` is empty and there is no `README.md` or `CHANGELOG.md`. Users have to run individual scripts directly (some using `sys.path.insert` hacks) and cannot programmatically train, evaluate, save, load, and predict through a clean interface.
- **Why it is useful for AeroTwin:** Makes AeroTwin genuinely usable by teammates, mentors, and future `web/` or REST integrations without coupling the core engine to any web framework.
- **Files to create / modify:**
  - Create `api/simulator.py` (`AeroTwinSimulator` with `train()`, `predict()`, `evaluate()`, `save()`, `load()`, strict input/shape/finiteness/bounds validation)
  - Create `api/cli.py` and `api/__main__.py` (`python -m api train`, `evaluate`, `compare` commands using `argparse`)
  - Modify `api/__init__.py`
  - Create `tests/test_api.py`
  - Create `README.md` (installation, environment setup, architecture diagram, quickstart, API/CLI usage, Day 1 scripts reference, measured benchmark results)
  - Create `CHANGELOG.md`
  - Update `PROGRESS.md` and `FEATURE_ROADMAP.md`
- **Implementation approach:** Keep `api/` framework-agnostic (pure Python API + `argparse` CLI; no unnecessary FastAPI/Flask coupling since `web/` is currently empty). Validate inputs strictly and raise clear `ValueError`/`FileNotFoundError`/`RuntimeError` exceptions (e.g., predicting before training or loading).
- **Dependencies required:** Standard library + existing project modules (no new packages).
- **Testing strategy:** End-to-end API smoke test (short train -> evaluate against FD -> save -> load into fresh simulator -> identical predictions -> error handling for invalid shapes/untrained predict/out-of-domain inputs) and CLI `argparse`/subprocess smoke tests.
- **Expected outcome:** A cohesive, well-documented, test-covered Python package with reproducible CLI experiments and verified benchmark comparisons.

---

## Planned Logical Commit Breakdown (~20 Commits)

Each commit represents a real, reviewable, self-contained milestone with passing tests (reviewed with the user before committing):

1. `Add feature roadmap and internship plan` (`FEATURE_ROADMAP.md`)
2. `Add experiment and physics configuration schemas` (`pinn/config.py`, `configs/*.json`)
3. `Add reproducibility utilities and config unit tests` (`pinn/repro.py`, `tests/test_config.py`)
4. `Add reusable gas temperature profiles for FD and PINN` (`reference/profiles.py`)
5. `Implement parameterized FTCS and Crank-Nicolson 1D solvers` (`reference/fd1d.py`, `reference/__init__.py`)
6. `Add reference solver verification and convergence tests` (`tests/test_reference.py`)
7. `Add configurable PINN architecture with flexible activations` (`pinn/model.py`, `tests/test_model.py`)
8. `Extract reusable PDE and boundary residual loss engine` (`pinn/physics.py`, `tests/test_physics.py`)
9. `Implement uniform, stratified, and adaptive residual sampling` (`pinn/sampling.py`, `tests/test_sampling.py`)
10. `Add modular PINN trainer with Adam, L-BFGS, and monitoring` (`pinn/trainer.py`)
11. `Add training pipeline and convergence monitoring tests` (`tests/test_trainer.py`)
12. `Introduce evaluation metrics and automated FD validation` (`eval/metrics.py`, `eval/__init__.py`, `tests/test_eval_metrics.py`)
13. `Add error heatmap, residual, and loss visualization tools` (`eval/plotting.py` + plotting tests)
14. `Add model checkpoint save and load management` (`pinn/experiments.py` checkpoint API, `.gitignore`, tests)
15. `Add experiment tracking and Markdown comparison reporting` (`pinn/experiments.py` tracker/report, `tests/test_experiments.py`)
16. `Add geometry interface and 1D slab domain abstraction` (`geometry/base.py`, `geometry/slab1d.py`, `geometry/__init__.py`)
17. `Add thermal nondimensionalization utilities and geometry tests` (`geometry/units.py`, `tests/test_geometry.py`)
18. `Add high-level AeroTwinSimulator Python API with validation` (`api/simulator.py`, `api/__init__.py`, `tests/test_api.py`)
19. `Add CLI entrypoint for reproducible PINN experiments` (`api/cli.py`, `api/__main__.py`, CLI tests)
20. `Add README, CHANGELOG, and verified benchmark documentation` (`README.md`, `CHANGELOG.md`, `PROGRESS.md`, measured comparison summary)

---

## Risks & Notes

- **Missing `matplotlib` in current environment:** Neither Python 3.13 nor 3.11 currently has `matplotlib` installed. Core simulation, training, metrics, checkpointing, geometry, API, and unit tests will not fail if `matplotlib` is absent (lazy import), and installing `matplotlib` in a local `.venv` (or active env) will enable plotting verification.
- **CPU-only PyTorch (`2.14.1+cpu`):** Full 8000-step Adam training takes ~79s per run on this CPU (measured from 200-step timing of `1.978s`). Unit tests will use tiny fast configurations so `pytest` stays quick (a few seconds).
- **Git remote note:** Local `origin` points to `https://github.com/Manoj-m2006/AeroTwin-Infotact.git` (not `pannuuu/AeroTwin-Infotact`). Confirm push target before any push.
- **Duplicate Day 1 scripts:** `pinn/day1_seeds.py` and `pinn/day1_seeds_lbfgs.py` are identical. They will be left untouched to preserve Day 1 history and noted in documentation.
