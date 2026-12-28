# AeroTwin Progress

## Day 1 — Project Setup & 1D Heat PINN
- [x] Create project folder structure, `requirements.txt`, `.gitignore`, and `pinn/day1_heat1d.py`
- [x] Audit existing codebase, Git state, and committed baseline results (`day1.png`: 0.99% Rel L2 at `t = 1.0`)
- [ ] Install `matplotlib` in local Python environment to re-run legacy `pinn/day1_heat1d.py` plotting directly

## Internship Development (`internship/aerotwin-development`)
- [x] Feature Roadmap (`FEATURE_ROADMAP.md`)
- [x] Feature 1: Configurable physics/model/training schemas (`pinn/config.py`, `configs/*.json`) and reproducibility helpers (`pinn/repro.py`)
- [x] Feature 2: Parameterized FTCS and Crank-Nicolson 1D reference solvers (`reference/fd1d.py`) and shared gas profiles (`reference/profiles.py`)
- [x] Feature 3: Configurable PINN architecture (`pinn/model.py`) and shared PDE/BC/IC residual engine (`pinn/physics.py`)
- [x] Feature 4: Uniform, stratified, and adaptive RAR collocation sampling (`pinn/sampling.py`) and modular trainer (`pinn/trainer.py`)
- [x] Feature 5: Evaluation metrics (`eval/metrics.py`) and lazy-`matplotlib` diagnostic visualization (`eval/plotting.py`)
- [x] Feature 6: Safe `weights_only=True` checkpointing (`pinn/checkpoints.py`) and experiment tracking / comparison reports (`pinn/experiments.py`)
- [x] Feature 7: Extensible `DomainGeometry` interface, `Slab1D`, and thermal nondimensionalization utilities (`geometry/`)
- [x] Feature 8: Validated `AeroTwinSimulator` Python API (`api/simulator.py`), `python -m api` CLI (`api/cli.py`), tests, and documentation (`README.md`, `CHANGELOG.md`)
- [x] Controlled 3-way CPU benchmark (`baseline_adam_2000`: 3.9908%, `uniform_adam_lbfgs`: 0.4808%, `adaptive_rar_lbfgs`: 0.7691%)

## Remaining / Future Work
- [ ] Run multi-seed benchmarks across sharper gas profiles (`step`, `sinusoidal`) and higher `Bi`/`Fo` regimes
- [ ] Install `matplotlib` in a project `.venv` to visually inspect generated heatmaps and residual plots
- [ ] Extend `geometry/` with 2D airfoil/slab domains when advancing beyond 1D
- [ ] Wrap `AeroTwinSimulator` behind a REST/web service inside `web/` when frontend requirements are defined
- [ ] Review and open PR from `internship/aerotwin-development` into `main`
