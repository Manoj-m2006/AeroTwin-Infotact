# AeroTwin: Physics-Informed Neural Network for Turbine Blade Heat Prediction

**AeroTwin** is a scientific machine learning and digital-twin research project for predicting transient temperature distributions in gas-turbine blade geometries using Physics-Informed Neural Networks (PINNs), validated against independent numerical reference solvers (Finite Difference Method and Finite Element Method), and served via a FastAPI backend and interactive 3D React/Three.js/Plotly dashboard.

> **Disclaimer:** All 1D, 2D, and 3D reference datasets and sensor readings (`sensors.csv`) in this repository are **simulated** using numerical solvers (FDM/FEM) on documented synthetic geometries with controlled synthetic noise. They are not physical engine measurements.

## Key Validated Results
- **1D Transient Heat PINN:** Mean Relative L2 error **0.15%** across 3 seeds (`0.1303%`, `0.1206%`, `0.1980%`) at $t^*=1.0$ vs FTCS reference.
- **2D NACA 0012 PINN:** Relative L2 error **0.94%** (MAE `4.86 °C`) at $t=20\ \text{s}$ vs 2D `scikit-fem` FEM.
- **3D Twisted Blade PINN:** Relative L2 error **2.74%** (MAE `14.38 °C`) at $t=20\ \text{s}$ vs 3D `scikit-fem` FEM (`case_001.npz`).
- **3D Inverse Diffusivity PINN:** Recovered $\alpha = 3.1808 \times 10^{-6}\ \text{m}^2/\text{s}$ (**0.59%** relative error vs truth $3.1999 \times 10^{-6}\ \text{m}^2/\text{s}$) from noisy synthetic `sensors.csv`.

## Environment Setup & Startup

### 1. Python Environment (Python 3.14.8, PyTorch 2.14.1+cu126)
```powershell
git checkout chethan
py -3.14 -m venv .venv --system-site-packages
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### 3. Start FastAPI Backend (Port 8000)
```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```
API docs available at `http://127.0.0.1:8000/docs`.

### 4. Start Interactive 3D Dashboard (Port 5173)
```powershell
cd web
npm install
npm run dev
```
Open `http://localhost:5173` in your browser.
