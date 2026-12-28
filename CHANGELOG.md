# Changelog

All notable internship contributions on branch `internship/aerotwin-development` are documented here.

## [0.2.0] - 2026-12-28

### Added
- **Feature Roadmap (`FEATURE_ROADMAP.md`):** Prioritized 8-feature plan with file scopes, testing strategy, and commit breakdown.
- **Configuration & Reproducibility (`pinn/config.py`, `pinn/repro.py`, `configs/`):**
  - Typed, validated dataclasses (`PhysicsConfig`, `ModelConfig`, `SamplingConfig`, `LossWeights`, `TrainingConfig`, `ExperimentConfig`) with JSON round-trip I/O.
  - Preset configs: `configs/baseline_1d.json`, `configs/lbfgs_1d.json`, `configs/adaptive_1d.json`.
  - Deterministic seeding (`set_seed()`), device resolution (`resolve_device()`), and runtime environment snapshots (`get_environment_info()`).
- **Reference Numerical Solvers (`reference/`):**
  - Shared scalar, NumPy, and PyTorch gas temperature profiles (`ramp`, `step`, `sinusoidal`) in `reference/profiles.py`.
  - Parameterized explicit FTCS and unconditionally stable implicit Crank-Nicolson (pure-NumPy Thomas tridiagonal solver) supporting Neumann, Dirichlet, and Robin right BCs in `reference/fd1d.py`.
  - Grid convergence helper (`check_grid_convergence()`).
- **Configurable PINN & Shared Physics Engine (`pinn/model.py`, `pinn/physics.py`):**
  - `ConfigurableHeatPINN` supporting configurable depth/width, activations (`tanh`, `gelu`, `silu`, `sin`), domain normalization, hard/soft IC modes, and optional random Fourier feature embeddings.
  - Single-source-of-truth residual and loss computation (`pde_residual`, `left_robin_residual`, `right_bc_residual`, `initial_condition_residual`, `compute_loss_components`, `weighted_total_loss`).
- **Adaptive Sampling & Modular Trainer (`pinn/sampling.py`, `pinn/trainer.py`):**
  - Uniform, jittered stratified, and residual-based adaptive refinement (RAR) collocation samplers plus deterministic validation grid generation.
  - `PINNTrainer` supporting `Adam`/`AdamW`, `StepLR`/`CosineAnnealingLR`, optional Stage-2 `L-BFGS`, periodic adaptive resampling, validation monitoring, early stopping, and wall-clock telemetry.
- **Evaluation Metrics & Diagnostic Visualization (`eval/`):**
  - Relative L2 (%), MAE, RMSE, max absolute error, PDE residual statistics (`mean_abs`, `rms`, `max_abs`, `p95_abs`), and time-interpolated FD validation (`eval/metrics.py`).
  - Lazy-`matplotlib` plotting utilities for profile comparisons, absolute error heatmaps, PDE residual heatmaps, component loss curves, and multi-run comparison bars (`eval/plotting.py`).
- **Checkpointing & Experiment Management (`pinn/checkpoints.py`, `pinn/experiments.py`):**
  - Safe `weights_only=True` state-dict checkpointing with JSON sidecar config, metrics, and metadata (`save_checkpoint`, `load_checkpoint`).
  - `ExperimentTracker` writing timestamped run directories with `loss_history.csv` and `val_history.csv`.
  - Automated Markdown/CSV comparison report generator (`load_experiment_runs`, `generate_comparison_report`).
- **Geometry Interface & Physical Units (`geometry/`):**
  - Abstract `DomainGeometry` contract (`geometry/base.py`) and concrete `Slab1D` domain (`geometry/slab1d.py`).
  - `ThermalMaterial` and nondimensionalization helpers for diffusivity, Fourier number, Biot number, and temperature scaling (`geometry/units.py`).
- **Python API & CLI Runner (`api/`):**
  - High-level `AeroTwinSimulator` facade (`train`, `predict`, `evaluate`, `save`, `load`) with strict input/shape/finiteness/bounds validation.
  - `python -m api` CLI with `train`, `evaluate`, and `compare` subcommands.
- **Test Suite (`tests/`):** Unit, verification, smoke, and end-to-end tests across all new modules.
- **Documentation:** Added `README.md`, `CHANGELOG.md`, and updated `PROGRESS.md`.

### Changed
- Updated `.gitignore` to ignore generated `runs/`, `*.pt`, and `*.pth` artifacts.

### Preserved
- Original Day 1 scripts (`pinn/day1_heat1d.py`, `pinn/day1_seeds.py`, `pinn/day1_seeds_lbfgs.py`, `pinn/day1_seeds_lbfgs_v2.py`, `pinn/day1_diagnose.py`) and baseline plots were left intact.

## [0.1.0] - Initial commit (`cd1f742`)
- Initial AeroTwin folder structure, `requirements.txt`, `.gitignore`, `PROGRESS.md`, and Day 1 1D heat PINN scripts.
