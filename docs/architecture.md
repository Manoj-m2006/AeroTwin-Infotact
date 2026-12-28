# AeroTwin System Architecture

## Directory Structure

```text
AeroTwin-Infotact/
├── api/            # FastAPI backend service, schemas, and model inference endpoints
├── configs/        # Reproducible YAML/JSON experiment configurations
├── data/
│   ├── geometry/   # Generated airfoil coordinates and 3D blade meshes (blade.msh)
│   ├── reference/  # Numerical reference solutions (case_001.npz, 1D/2D grids)
│   └── sensors/    # Simulated sensor observations (sensors.csv)
├── docs/           # Technical, mathematical, validation, and sprint documentation
├── eval/           # Evaluation metrics (MAE, RMSE, MaxAE, Rel L2) and plotting scripts
├── geometry/       # 2D NACA airfoil and 3D twisted blade mesh generators
├── pinn/           # PyTorch PINN models (1D, 2D, 3D, inverse) and training runners
├── reference/      # Independent numerical solvers (1D/2D FDM, 3D FEM via scikit-fem)
├── reports/        # Internship progress report (Markdown + PDF)
├── tests/          # Automated pytest suite (solvers, PINNs, geometry, API)
└── web/            # Interactive React + Three.js + Plotly 3D dashboard
```

## Initial Audit Findings (Baseline)

### Completed at Baseline (`main` @ `cd1f742`)
- Repository skeleton created (`api/`, `configs/`, `data/`, `eval/`, `geometry/`, `pinn/`, `reference/`, `tests/`, `web/`).
- `pinn/day1_heat1d.py`: 1D dimensionless transient heat PINN (`HeatPINN`) with hard initial condition $\theta(x, t) = t \cdot \text{net}(x, t)$, Robin BC at $x=0$, insulated BC at $x=1$, and embedded `solve_fd()` explicit FTCS reference solver.
- `pinn/day1_seeds.py`, `pinn/day1_seeds_lbfgs.py`, `pinn/day1_seeds_lbfgs_v2.py`, `pinn/day1_diagnose.py`: multi-seed Adam and Adam+L-BFGS experiments.

### Identified Gaps at Baseline
1. **Environment & Dependencies:** `requirements.txt` only listed `torch`, `numpy`, `matplotlib` without version or API/FEM/test dependencies.
2. **Modularity:** `solve_fd()` was coupled inside `pinn/day1_heat1d.py` rather than living in `reference/`; no checkpoint saving/loading or reproducible config files in `configs/`.
3. **Testing:** `tests/` had no test files; no automated stability, residual, or accuracy checks.
4. **Missing Stages:** `geometry/`, `reference/`, `eval/`, `api/`, `web/`, `data/` were empty placeholders.
5. **Documentation:** No `README.md`, no mathematical specification, and no validation/limitations docs.
