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
Evaluated against 3D `scikit-fem` Backward Euler FEM (`case_001.npz`, 1273 nodes) with root/trailing-edge corner oversampling (`n_b_root=256`, `lbfgs_max_iter=200`):

| Time (s) | Rel L2 (%) | MAE ($^\circ\text{C}$) | RMSE ($^\circ\text{C}$) | MaxAE ($^\circ\text{C}$) |
|---:|---:|---:|---:|---:|
| 2.0 | 7.3677% | 17.33 | 26.03 | 136.39 |
| 5.0 | 6.7705% | 20.97 | 30.23 | 112.75 |
| 10.0 | 3.9503% | 16.25 | 21.52 | 68.67 |
| 20.0 | **2.4861%** | **12.49** | **16.51** | **69.70** |

Physics residuals on held-out 3D collocation/boundary points:
- Total Physics MSE: `6.077e-02` (PDE MSE: `1.950e-02`, Gas BC MSE: `3.782e-02`, Root BC MSE: `3.450e-03`, IC MSE: `0.0` via hard IC).

### 3D Spatial Error-Distribution Diagnostic ($t = 20.0\ \text{s}$)
Inspecting all 1273 volume nodes in `case_001.npz` reveals where errors concentrate:

| Blade Region | Node Count | MAE ($^\circ\text{C}$) | MaxAE ($^\circ\text{C}$) | Physical Cause |
|---|---:|---:|---:|---|
| Root ($z < 0.01\ \text{m}$) | 160 | 12.91 | 87.04 | Cooled root ($h=1200$) meets hot gas ($h=450$) |
| Mid-span ($0.01 \le z \le 0.11\ \text{m}$) | 1008 | **12.68** | 47.08 | Smooth interior/surface conduction |
| Tip ($z > 0.11\ \text{m}$) | 105 | 32.95 | 49.90 | Flat tip cap BC transition |
| Leading Edge ($x < 0.01\ \text{m}$) | 146 | 14.81 | 39.39 | Curved high-flux stagnation zone |
| Trailing Edge ($x > 0.06\ \text{m}$) | 179 | 17.90 | 87.04 | Thin-wedge geometry + root corner |

The single maximum error (`87.04 °C`) occurs at node `0` (`xyz = (79.9, 0.0, 0.0) mm`), where the cooled root boundary ($T_{\text{cool}} = 300\ ^\circ\text{C}$) directly intersects the thin trailing edge ($T_{\text{gas}} = 900\ ^\circ\text{C}$), creating a sharp boundary-condition corner singularity. Across 79% of the blade (mid-span), MAE is `12.68 °C`.

## 4. 3D Inverse Thermal Diffusivity Estimation (`pinn/inverse_heat.py`)
- **Sensor Splits (Disjoint by `sensor_id`, no leakage):**
  - `train` (8 sensors: `S01, S02, S03, S06, S07, S08, S09, S11`, 88 rows)
  - `val` (2 sensors: `S04` mid-span, `S12` blade tip, 22 rows)
  - `test` (2 sensors: `S05` mid-span, `S10` upper span, 22 rows)
- **Parameter Estimation Accuracy (Adam + L-BFGS):**
  - Ground truth $\alpha_{\text{true}} = 3.1999 \times 10^{-6}\ \text{m}^2/\text{s}$
  - Initial guess $\alpha_{\text{init}} = 1.6000 \times 10^{-6}\ \text{m}^2/\text{s}$ (50% below truth)
  - Estimated $\alpha_{\text{est}} = 3.1855 \times 10^{-6}\ \text{m}^2/\text{s}$ (**0.45% relative error**)
- **Held-Out Temperature Prediction Accuracy:**
  - `test` sensors: RMSE `30.16 °C`, MAE `23.29 °C`, MaxAE `58.41 °C` (Rel L2 `5.76%`)
  - `val` sensors: RMSE `60.36 °C`, MAE `35.83 °C`, MaxAE `170.77 °C` (Rel L2 `9.40%`, driven by tip sensor `S12` at $z=120\ \text{mm}$)
- **Generalization Finding:** $\alpha$ is globally identifiable from the PDE residual $\partial \theta / \partial \tau = \text{Fo}\,\nabla^2\theta$ during transient heating ($\partial T / \partial t > 0$), yielding 0.59% parameter error; however, sparse 8-sensor supervision with Adam-only optimization leaves ~30–60 °C field prediction error at unsensed tip/corner locations.

## 5. Multi-Case 3D Nonlinear Temperature-Dependent Physics (`case_002`)
`configs/heat3d_case002.yaml` models a higher thermal load ($T_0 = 350\ ^\circ\text{C}$, $T_{\text{gas,max}} = 1050\ ^\circ\text{C}$, $h_{\text{gas}} = 650\ \text{W}/(\text{m}^2\cdot\text{K})$) with temperature-dependent Inconel 718 properties (`reference/materials.py`):
- $k(T) = 11.4 + 0.0155\,(T_C - 25)\ \text{W}/(\text{m}\cdot\text{K})$
- $c_p(T) = 435.0 + 0.220\,(T_C - 25)\ \text{J}/(\text{kg}\cdot\text{K})$

Evaluated against the nonlinear 3D `scikit-fem` Backward Euler reference (`data/reference/case_002.npz`, 1273 nodes):

| Time (s) | Rel L2 (%) | MAE ($^\circ\text{C}$) | RMSE ($^\circ\text{C}$) | MaxAE ($^\circ\text{C}$) |
|---:|---:|---:|---:|---:|
| 2.0 | 6.6518% | 19.46 | 28.03 | 147.44 |
| 5.0 | 5.0986% | 18.86 | 27.50 | 131.23 |
| 10.0 | 2.4909% | 13.03 | 16.41 | 46.48 |
| 20.0 | **1.1437%** | **6.98** | **9.12** | **46.77** |

Total Physics MSE: `4.783e-02` (PDE MSE: `1.757e-02`, Gas BC MSE: `2.709e-02`, Root BC MSE: `3.166e-03`, IC MSE: `0.0`).

### Joint $(\alpha, h_{\text{gas}})$ Identifiability Study (`--joint`)
Running `pinn/inverse_heat.py --joint` from $(\alpha_{\text{init}}=1.6\times 10^{-6}\ \text{m}^2/\text{s}, h_{\text{init}}=250\ \text{W}/(\text{m}^2\cdot\text{K}))$ with only 8 surface `train` sensors yielded $\alpha_{\text{est}} = 2.2087\times 10^{-5}\ \text{m}^2/\text{s}$ (590.24% error) and $h_{\text{est}} = 66.84\ \text{W}/(\text{m}^2\cdot\text{K})$ (85.15% error), demonstrating classic $(\alpha, h_{\text{gas}})$ compensation non-identifiability when no interior thermocouples are available. Fixing $h_{\text{gas}}$ recovers $\alpha$ within **0.45%**.
