# AeroTwin: Physics-Informed Neural Network for Turbine Blade Heat Prediction

**AeroTwin** is a scientific machine learning and digital-twin research project for predicting transient temperature distributions in gas-turbine blade geometries using Physics-Informed Neural Networks (PINNs), validated against independent numerical reference solvers (Finite Difference Method and Finite Element Method), and served via a FastAPI backend and interactive 3D React/Three.js/Plotly dashboard.

> **Disclaimer:** All 2D/3D reference datasets and sensor readings in this repository are **simulated** using numerical solvers (FDM/FEM) on documented synthetic geometries with controlled synthetic noise where applicable. They are not physical engine measurements.

## Pipeline Progression

1. **1D Transient Heat Conduction** (`pinn/`, `reference/`) — Dimensionless 1D slab with convective Robin BC ($x=0$) and adiabatic Neumann BC ($x=1$), validated against an explicit FTCS finite-difference solver.
2. **2D Airfoil Geometry & Thermal PINN** (`geometry/`, `pinn/`, `reference/`) — NACA 0012 airfoil domain, interior/boundary sampling, 2D transient heat PINN, and 2D FDM/FEM comparison.
3. **3D Turbine Blade Geometry & FEM Reference** (`geometry/`, `reference/`, `data/`) — Twisted/tapered NACA 0012 3D blade mesh (`blade.msh` via Gmsh), FEM reference simulation (`case_001.npz` via `scikit-fem`), and simulated sensor dataset (`sensors.csv`).
4. **3D Thermal PINN & Inverse Problem** (`pinn/`, `eval/`) — 3D transient heat PINN on actual blade coordinates + inverse parameter estimation ($\alpha$ or $h$) from noisy synthetic sensor observations.
5. **Backend API & Interactive 3D Dashboard** (`api/`, `web/`) — FastAPI service with Pydantic validation and React + Three.js + Plotly interactive digital-twin UI.

## Environment Setup

### Prerequisites
- Python 3.14+ (tested on Python 3.14.x with PyTorch CUDA 12.6 on NVIDIA RTX 4050 Laptop GPU)
- Node.js 20+ / npm 11+ (for the `web/` frontend)

### Python Setup (Windows PowerShell)
```powershell
py -3.14 -m venv .venv --system-site-packages
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Running Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
