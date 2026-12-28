# AeroTwin — PINN-Based Thermal Digital Twin for Gas-Turbine Blades

AeroTwin is a research prototype for predicting transient temperature fields in simplified gas-turbine blade geometries. It combines **physics-informed neural networks (PINNs)**, independent numerical reference solvers, an inverse thermal-diffusivity experiment, a FastAPI inference service, and an interactive React dashboard.

> [!IMPORTANT]
> **Research scope:** reference fields and sensor readings in this repository are simulated using numerical FDM/FEM workflows and synthetic sensor noise. They are **not** measurements from a physical turbine or engine test rig. Results are benchmark results for the documented numerical cases, not certification or proof of real-engine performance.

## Project highlights

- **1D transient heat conduction:** dimensionless PINN benchmark compared with an explicit FTCS finite-difference reference.
- **2D airfoil thermal model:** NACA 0012 cross-section PINN compared with an independent finite-element reference.
- **3D blade thermal model:** PINN for a simplified twisted blade compared with an independent FEM reference.
- **Inverse experiment:** estimation of scalar thermal diffusivity from synthetic, noisy sensor observations.
- **API and dashboard:** FastAPI exposes experiment metadata, field comparisons, and point predictions; a React/Vite dashboard visualizes results and 3D geometry.
- **Tests and reports:** automated tests, experiment configurations, validation metrics, technical notes, and an internship progress report.

## Repository structure

```text
AeroTwin-Infotact/
├── api/            # FastAPI app, schemas, and inference service
├── configs/        # YAML configurations for 1D, 2D, and 3D experiments
├── data/
│   ├── checkpoints/  # Trained model checkpoints
│   ├── geometry/     # Airfoil data, blade mesh, and geometry images
│   ├── reference/    # Simulated FDM/FEM fields and metrics
│   └── sensors/      # Synthetic sensor observations
├── docs/           # Architecture, equations, methodology, results, limitations
├── eval/           # Evaluation metrics
├── geometry/       # 2D airfoil and 3D blade geometry utilities
├── pinn/           # Forward and inverse PINN implementations
├── reference/      # Independent finite-difference and finite-element solvers
├── reports/        # Internship report (Markdown, PDF, and generator)
├── tests/          # Automated tests
└── web/            # React + Vite dashboard, Three.js viewer, Plotly charts
```

## Governing physics

For constant, isotropic material properties and no internal heat generation, the model uses the transient heat equation:

[
\rho c_p \frac{\partial T}{\partial t} = \nabla \cdot (k \nabla T),
\qquad
\frac{\partial T}{\partial t} = \alpha \nabla^2 T,
\qquad
\alpha = \frac{k}{\rho c_p}.
]

Here, (T) is temperature, (k) is thermal conductivity, (ho) is density, (c_p) is specific heat capacity, and (alpha) is thermal diffusivity. The dimensional 2D/3D benchmark configurations use representative Inconel-718-like constant properties. PINNs minimize the governing-equation residual together with applicable initial- and boundary-condition residuals. Coordinate normalization is accounted for when differentiating with respect to physical coordinates.

See [docs/mathematical_model.md](docs/mathematical_model.md) for equations and assumptions and [docs/experimental_methodology.md](docs/experimental_methodology.md) for the experiment workflow.

## Validation snapshot

These are the documented benchmark results at the stated evaluation times. Relative L2 error is a percentage.

| Experiment | Numerical reference | Evaluation | Reported result |
|---|---|---:|---:|
| 1D transient heat PINN | FTCS finite difference | (t^*=1.0), 3 seeds | 0.1303%, 0.1206%, 0.1980% relative L2 |
| 2D NACA 0012 PINN | scikit-fem FEM | (t=20) s | 0.9375% relative L2; MAE 4.86 °C |
| 3D twisted-blade PINN | scikit-fem FEM | (t=20) s | 2.7402% relative L2; MAE 14.38 °C |
| Inverse thermal diffusivity | Synthetic sensor data | Disjoint sensor-ID split | Estimated (3.1808\times10^{-6}) m²/s; 0.59% relative error |

The metrics apply only to the saved synthetic benchmark cases and configurations. They do not guarantee accuracy for other geometries, materials, boundary conditions, or physical operating conditions. The 3D field has localized high errors near sharp boundary-condition transitions, and the inverse experiment has larger held-out temperature errors at sparsely observed locations.

See [docs/validation_results.md](docs/validation_results.md) for complete tables and error analysis.

## Requirements

- Python version supported by the installed PyTorch and scientific Python packages.
- Git.
- Node.js and npm for the web dashboard.
- An NVIDIA GPU with a compatible CUDA-enabled PyTorch build is optional. CPU execution is possible but training may be substantially slower.

Python dependencies are listed in [requirements.txt](requirements.txt). PyTorch installation can vary by operating system, Python version, and CUDA runtime. If pip cannot resolve a compatible build, install PyTorch for your machine using the official [PyTorch installation selector](https://pytorch.org/get-started/locally/) first, then install the remaining project dependencies.

## Setup — Windows PowerShell

Run from the repository root:

```powershell
# Create and activate a virtual environment
py -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1

# Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Run the automated test suite
python -m pytest -v
```

For other shells, activate the virtual environment using the command appropriate for that shell. If you already have a working project environment, keep it rather than recreating it unnecessarily.

## Run the application

Start the API from the repository root:

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

API documentation:

- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc
- Health check: http://127.0.0.1:8000/health

In a **second terminal**, start the dashboard:

```powershell
cd web
npm install
npm run dev
```

Open the local URL printed by Vite (normally http://localhost:5173).

To create and preview a production frontend build:

```powershell
cd web
npm run build
npm run preview
```

## API overview

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | API/device status and available experiment IDs |
| GET | `/experiments` | List experiment summaries |
| GET | `/models/{experiment_id}` | Metadata and metrics for one experiment |
| GET | `/metrics` | Metrics for available benchmark experiments |
| GET | `/field/{experiment_id}?time_s=20` | PINN and reference field values at a selected time |
| POST | `/predict` | Predict temperatures at supplied coordinates |

Point prediction supports experiment IDs `heat1d`, `heat2d`, and `heat3d`. The request schema accepts a time in seconds and optional coordinate points; coordinate dimensionality depends on the selected experiment. Use the interactive Swagger documentation for exact request and response schemas.

Example health check in PowerShell:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

## Reproducibility and development

- Experiment hyperparameters and physical settings are stored in `configs/`.
- Model checkpoints and reference data used by the dashboard are stored under `data/`.
- Independent reference solvers are separated from PINN implementations under `reference/`.
- Automated regression and API tests are under `tests/`.
- Validation outputs and known limitations are documented under `docs/`.

Run tests:

```powershell
python -m pytest -v
```

Build the frontend:

```powershell
cd web
npm run build
```

## Limitations

1. **Synthetic data:** reference solutions and sensor readings are simulated, not collected from a physical engine.
2. **Simplified geometry:** the current 3D blade is a simplified twisted NACA 0012-style geometry; internal cooling passages, film-cooling holes, and thermal barrier coatings are not represented.
3. **Constant material properties:** (k), (ho), and (c_p) are treated as constant and isotropic rather than temperature-dependent.
4. **Idealized boundary conditions:** convection and root conditions are simplified representations of the thermal environment.
5. **Inverse-problem coverage:** the inverse study estimates a scalar diffusivity from a limited synthetic sensor arrangement; it does not establish robust recovery under real sensor, geometry, or boundary-condition uncertainty.

See [docs/limitations.md](docs/limitations.md) for more detail.

## Project report

- [AeroTwin Internship Progress Report (PDF)](reports/AeroTwin_Internship_Progress_Report.pdf)
- [AeroTwin Internship Progress Report (Markdown)](reports/AeroTwin_Internship_Progress_Report.md)

## Contributing

Use a dedicated feature branch for changes. Keep experiment configurations, code, tests, and reported metrics consistent. Run relevant tests and the frontend build before opening a pull request. Never describe simulated benchmark results as physical turbine measurements.

## License

No license file is currently included. Unless the repository owner adds a license, the project should be treated as **all rights reserved**; reuse and redistribution are not automatically permitted.
