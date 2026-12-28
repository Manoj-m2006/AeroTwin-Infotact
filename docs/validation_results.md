# Validation Results

All metrics below are directly observed from executing the scripts and tests on NVIDIA GeForce RTX 4050 Laptop GPU (`cuda`).

## 1. 1D Transient Heat PINN (`configs/heat1d.yaml`, $\text{Fo}=0.1, \text{Bi}=2.5$)
Evaluated at $t^* = 1.0$ against explicit FTCS reference ($n_x=201, n_t=10000$):

| Seed | Adam Rel L2 (%) | Adam+L-BFGS Rel L2 (%) | MAE ($\theta$) | RMSE ($\theta$) | MaxAE ($\theta$) |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.2524% | **0.1303%** | 2.1422e-04 | 2.6715e-04 | 6.0955e-04 |
| 1 | 3.0907% | **0.1206%** | 2.0819e-04 | 2.4733e-04 | 5.2147e-04 |
| 2 | 1.2487% | **0.1980%** | 3.2140e-04 | 4.0604e-04 | 8.9789e-04 |

## 2. 2D NACA 0012 Airfoil PINN (`configs/heat2d.yaml`)
Evaluated against independent 2D `scikit-fem` Backward Euler FEM (1932 nodes):

| Time (s) | Rel L2 (%) | MAE ($^\circ\text{C}$) | RMSE ($^\circ\text{C}$) | MaxAE ($^\circ\text{C}$) |
|---:|---:|---:|---:|---:|
| 2.0 | 2.1703% | 4.09 | 7.40 | 45.86 |
| 5.0 | 2.5670% | 8.19 | 10.76 | 35.00 |
| 10.0 | 2.3567% | 8.72 | 11.97 | 37.40 |
| 20.0 | **0.9375%** | **4.86** | **5.86** | **13.55** |

## 3. 3D Twisted Blade PINN (`configs/heat3d.yaml`)
Evaluated against 3D `scikit-fem` Backward Euler FEM (`case_001.npz`, 1273 nodes):

| Time (s) | Rel L2 (%) | MAE ($^\circ\text{C}$) | RMSE ($^\circ\text{C}$) | MaxAE ($^\circ\text{C}$) |
|---:|---:|---:|---:|---:|
| 2.0 | 6.6130% | 16.95 | 23.36 | 92.24 |
| 5.0 | 6.9651% | 23.14 | 31.10 | 104.50 |
| 10.0 | 4.4587% | 19.08 | 24.29 | 81.37 |
| 20.0 | **2.7402%** | **14.38** | **18.20** | **87.04** |

Physics residuals on held-out 3D collocation/boundary points:
- Total Physics MSE: `8.070e-02` (PDE MSE: `2.292e-02`, Gas BC MSE: `5.201e-02`, Root BC MSE: `5.772e-03`, IC MSE: `0.0` via hard IC).

## 4. 3D Inverse Thermal Diffusivity Estimation (`pinn/inverse_heat.py`)
- Ground truth $\alpha_{\text{true}} = 3.1999 \times 10^{-6}\ \text{m}^2/\text{s}$
- Initial guess $\alpha_{\text{init}} = 1.6000 \times 10^{-6}\ \text{m}^2/\text{s}$ (50% error)
- Estimated $\alpha_{\text{est}} = 3.1808 \times 10^{-6}\ \text{m}^2/\text{s}$ (**0.59% relative error**)
- Held-out `test` sensor RMSE: `30.43 °C` (MAE: `23.29 °C`)
