# AeroTwin — Internship Mid-Review & 2.5-Week Progress Report

- **Repository Fork:** `origin` -> `chethanone/AeroTwin-Infotact` (forked from `upstream` -> `Manoj-m2006/AeroTwin-Infotact`)
- **Development Branch:** `chethan`
- **Software & Hardware:** Python 3.14.8, PyTorch 2.14.1+cu126 (CUDA 12.6), NVIDIA GeForce RTX 4050 Laptop GPU
- **Disclaimer:** All 1D, 2D, and 3D reference datasets and `sensors.csv` are **simulated** (FDM/FEM), not physical engine measurements.

## 1. Executive Summary & Completed Milestones
- **WP1 (Audit & Setup):** Audited baseline `pinn/day1_*.py`, created `.venv`, updated `requirements.txt`, and authored `README.md` + `docs/`.
- **WP2–WP3 (1D PINN & Reference):** Modularized `pinn/heat1d.py` and `reference/heat1d_fd.py` (FTCS + Crank-Nicolson cross-check). Multi-seed Rel L2 at `t*=1.0`: **0.1303%**, **0.1206%**, **0.1980%**.
- **WP4–WP5 (2D NACA 0012):** Built `geometry/airfoil2d.py`, `reference/heat2d_fem.py` (`scikit-fem`), and `pinn/heat2d.py`. Rel L2 at `t=20s`: **0.9375%** (MAE `4.86 °C`).
- **WP6–WP7 (3D Blade & Reference Data):** Generated `data/geometry/blade.msh` (1889 nodes, 3831 tets), `data/reference/case_001.npz`, and `data/sensors/sensors.csv` (132 rows).
- **WP8–WP9 (3D PINN & Inverse):** Built `pinn/heat3d.py` (Rel L2 **2.7402%** at `t=20s`) and `pinn/inverse_heat.py` (recovered thermal diffusivity $\alpha$ within **0.59%** relative error).
- **WP10–WP12 (API, Dashboard & QA):** Built FastAPI (`api/`) + React/Three.js/Plotly (`web/`), verified `vite build`, verified live FastAPI (`/health`, `/metrics`, `/predict`) and Vite (`HTTP 200`) endpoints, and passed **25/25** `pytest` tests (including autograd finite-difference chain-rule checks). Note: Interactive Chrome DevTools screenshot was skipped because Chrome remote debugging (`DevToolsActivePort`) was not enabled in the host browser.

## 2. Key Validation Metrics
| Stage | Reference | Metric @ Final Time | Observed Value |
|---|---|---|---|
| 1D PINN (3 seeds) | FTCS FD | Mean Rel L2 (`t*=1.0`) | **0.15%** (`0.12%–0.20%`) |
| 2D NACA 0012 PINN | 2D `scikit-fem` | Rel L2 / MAE (`t=20s`) | **0.94%** / `4.86 °C` |
| 3D Blade PINN | 3D `scikit-fem` (`case_001.npz`) | Rel L2 / MAE (`t=20s`) | **2.74%** / `14.38 °C` |
| 3D Inverse PINN | Simulated `sensors.csv` | $\alpha$ Rel Error | **0.59%** (`3.1808e-6` vs `3.1999e-6 m²/s`) |

## 3. Error-Distribution & Inverse Generalization Analysis
- **3D Error Distribution ($t=20\ \text{s}$):** Mid-span ($0.01 \le z \le 0.11\ \text{m}$, 1008/1273 nodes) achieves **12.68 °C MAE**. The peak MaxAE (**87.04 °C**) occurs at node `0` (`xyz = (79.9, 0.0, 0.0) mm`), where the cooled root ($h_{\text{root}}=1200$, $T_{\text{cool}}=300\ ^\circ\text{C}$) meets the thin hot-gas trailing edge ($h_{\text{gas}}=450$, $T_{\text{gas}}=900\ ^\circ\text{C}$).
- **Inverse Generalization:** Sensor splits (`train` 8, `val` 2, `test` 2) are strictly disjoint by `sensor_id` with zero leakage. Diffusivity $\alpha$ is recovered within **0.59%**, whereas held-out temperature RMSE (`30.43 °C` test, `60.36 °C` val driven by tip sensor `S12`) reflects the 3D PINN field error under sparse 8-sensor Adam-only supervision.

## 4. Limitations & Future Scope
- Constant Inconel 718-like properties ($k=11.4, \rho=8190, c_p=435$); no temperature-dependent $k(T)$ or internal cooling passages yet.
- Future work: adaptive boundary-layer collocation weighting at the root/trailing-edge corner, L-BFGS refinement for inverse fields, internal cooling channels, and real rig calibration.
