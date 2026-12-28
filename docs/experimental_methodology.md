# Experimental Methodology & Reproducibility

## 1. Software & Hardware Environment
- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (PyTorch 2.14.1+cu126)
- **Python:** 3.14.8 (`.venv` inheriting system CUDA site-packages)
- **Solvers & Libraries:** `gmsh`, `scikit-fem` (P1 Triangle & P1 Tetrahedron elements), `scipy`, `numpy`, `pandas`, `fastapi`, `pytest`, `reportlab`
- **Frontend:** React 18, Vite 5, Three.js, Plotly.js

## 2. Dataset & Reference Generation
- **1D Reference (`reference/heat1d_fd.py`):** Explicit FTCS ($n_x=201$, $n_t=10000$, $r = \text{Fo}\,\Delta t / \Delta x^2 = 0.40 < 0.5$) cross-checked against implicit Crank-Nicolson ($n_t=2000$).
- **2D Reference (`reference/heat2d_fem.py`):** Gmsh triangular mesh of NACA 0012 ($c=0.08\ \text{m}$, 1932 nodes, 3544 triangles) solved with Backward Euler FEM ($n_t=200$, $t \in [0, 20]\ \text{s}$) and stored in `data/reference/heat2d_fem_ref.npz`.
- **3D Blade Mesh (`geometry/blade3d.py`):** Twisted/tapered NACA 0012 lofted solid ($c_{\text{root}}=0.08\ \text{m}$, taper $0.70$, span $0.12\ \text{m}$, twist $20^\circ$) meshed into `data/geometry/blade.msh` (1889 nodes, 3831 tetrahedra; `scikit-fem` loads the physical volume submesh of 1273 nodes).
- **3D Reference & Synthetic Sensors (`reference/heat3d_fem.py`):** Backward Euler 3D FEM ($n_t=100$, $t \in [0, 20]\ \text{s}$) exported to `data/reference/case_001.npz`. Twelve virtual thermocouples are sampled on the blade surface across 11 time steps (132 rows) with $\mathcal{N}(0, 1.5^2)\ ^\circ\text{C}$ synthetic noise (`seed=42`) and split into `train` (8), `val` (2), and `test` (2) in `data/sensors/sensors.csv`.

## 3. Reproducing All Experiments
```powershell
.\.venv\Scripts\python.exe pinn/heat1d.py --config configs/heat1d.yaml
.\.venv\Scripts\python.exe geometry/airfoil2d.py
.\.venv\Scripts\python.exe pinn/heat2d.py --config configs/heat2d.yaml
.\.venv\Scripts\python.exe geometry/blade3d.py
.\.venv\Scripts\python.exe reference/heat3d_fem.py --config configs/heat3d.yaml
.\.venv\Scripts\python.exe pinn/heat3d.py --config configs/heat3d.yaml
.\.venv\Scripts\python.exe pinn/inverse_heat.py --config configs/heat3d.yaml
```
