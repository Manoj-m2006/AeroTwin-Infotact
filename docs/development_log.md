# AeroTwin Development Log

## WP1: Repository & Architecture Audit
- Created initial development branch `feature/aerotwin-2-5-week-development` from `main` (`cd1f742`), later branched to `chethan` with `origin` pointing to `chethanone/AeroTwin-Infotact.git` and `upstream` pointing to `Manoj-m2006/AeroTwin-Infotact.git`.
- Set up `.venv` (Python 3.14.8 + CUDA 12.6 PyTorch 2.14.1+cu126 on NVIDIA RTX 4050) and updated `requirements.txt`.
- Documented `docs/architecture.md`, `docs/mathematical_model.md`, and `docs/limitations.md`.

## WP2–3: 1D Transient Heat PINN & Numerical Reference
- Extracted `reference/heat1d_fd.py` (FTCS with `r < 0.5` guard + implicit Crank-Nicolson cross-check) and `eval/metrics.py`.
- Implemented `pinn/heat1d.py` + `configs/heat1d.yaml` with checkpointing and multi-seed validation (0.12–0.20% Rel L2 at $t^*=1.0$).

## WP4–5: 2D NACA 0012 Geometry & 2D Thermal PINN
- Built `geometry/airfoil2d.py` (cosine-spaced NACA 0012 boundary, outward normals, interior sampler).
- Built `reference/heat2d_fem.py` (Gmsh + `scikit-fem` Backward Euler FEM) and `pinn/heat2d.py` (0.94% Rel L2 at $t=20\ \text{s}$).

## WP6–7: 3D Twisted Blade Geometry & Reference Data
- Generated `data/geometry/blade.msh` (MSH v4.1) via `geometry/blade3d.py` with positive tetrahedral Jacobian check.
- Solved 3D FEM (`case_001.npz`) and generated simulated `data/sensors/sensors.csv` (132 rows, `train`/`val`/`test` splits).

## WP8–9: 3D Thermal PINN & Inverse Diffusivity Estimation
- Implemented `pinn/heat3d.py` (2.74% Rel L2 at $t=20\ \text{s}$ vs 3D FEM) and `pinn/inverse_heat.py` (0.59% relative error on $\alpha$).

## WP10–12: FastAPI Backend, Interactive 3D Dashboard & Final Verification
- Implemented `api/` (FastAPI + Pydantic + allowlisted checkpoint inference) and `web/` (React + Three.js + Plotly 3D dashboard).
- Verified `vite build`, live FastAPI/Vite endpoints, and passed 25/25 `pytest` tests (including autograd finite-difference chain-rule checks).
- Conducted 3D error-distribution diagnostic (identifying the cooled-root/trailing-edge corner as the MaxAE source) and inverse-problem generalization audit on `chethan`.

## Day 5: 3D Corner Oversampling, Inverse L-BFGS & Full-Stack Integration
- Added root/trailing-edge corner oversampling (`n_b_root=256`, `lbfgs_max_iter=200`) in `pinn/heat3d.py`: 3D Rel L2 improved from 2.74% to 2.49% and MaxAE dropped from 87.04 °C to 69.70 °C at $t=20\ \text{s}$.
- Added L-BFGS refinement and per-sensor/convergence diagnostics in `pinn/inverse_heat.py`: diffusivity $\alpha$ error improved from 0.59% to 0.45%.
- Connected `Inverse 3D` convergence & sensor-comparison Plotly charts and interactive `POST /predict` point query in `web/src/App.jsx`.

## Day 6: Multi-Case 3D Simulation, Nonlinear k(T)/cp(T) Physics & Joint Inverse Study
- Implemented `reference/materials.py` (`Inconel718Material`) with constant and temperature-dependent $k(T), c_p(T)$ modes.
- Extended `reference/heat3d_fem.py` and `pinn/heat3d.py` to solve nonlinear $\rho c_p(T)\partial T/\partial t = \nabla\cdot(k(T)\nabla T)$ for `configs/heat3d_case002.yaml` (`data/reference/case_002.npz`), achieving **1.1437%** Rel L2 (MAE `6.98 °C`) at $t=20\ \text{s}$.
- Extended `pinn/inverse_heat.py` with `--joint` $(\alpha, h_{\text{gas}})$ mode, documenting surface-only sensor compensation non-identifiability alongside the validated **0.45%** single-parameter $\alpha$ recovery.
- Integrated `heat3d_case002` into FastAPI (`api/`) and the React dashboard (`web/src/App.jsx`).
