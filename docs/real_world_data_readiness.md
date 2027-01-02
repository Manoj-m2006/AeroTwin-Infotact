# AeroTwin Real-World Data Readiness Audit

**Scope:** Code-level audit of AeroTwin's current 3D PINN & FEM implementation against the requirements for ingesting, calibrating on, and validating against real-world turbine sensor data.

> **Important:** Agreement with FEM simulations verifies numerical PDE solving under assumed dimensionless parameters (`Fo = 0.0163`, `Bi = 2.5`, uniform convection on all faces, `g(t) = min(t/0.1, 1)`). It does **not** establish real-world physical accuracy.

---

## 1. Ten-Point Capability Classification

| # | Capability | Classification | Source File Evidence |
|---|---|---|---|
| 1 | Sensor data ingestion | **Not implemented** | `data/sensors/` contains only `.gitkeep`; no CSV or JSON sensor reader exists. |
| 2 | Sensor-to-geometry coordinate mapping | **Partially implemented** | `geometry_3d/sampling_3d.py` (`points_inside_blade_3d`, `untwist_xy`) checks scaled coordinates (`chord = 1.0`, `span = 2.0`), but no physical-to-scaled registration (`m`/`mm` to scaled chord, CAD frame alignment) exists. |
| 3 | Timestamped observations | **Partially implemented** | `pinn/day3_blade3d.py` (`Blade3DHeatPINN.forward(x, y, z, t)`) accepts continuous time coordinates, but no physical timestamp-to-dimensionless-time (`t_s / t_ref`) ingestion exists. |
| 4 | Missing measurement handling | **Partially implemented** | Pointwise `(x, y, z, t)` evaluation naturally handles irregular/sparse observations without a regular grid, but no NaN-filtering, sensor-dropout masking, or split handling exists. |
| 5 | Sensor noise modelling | **Not implemented** | No noise estimation, robust loss (e.g., Huber), or inverse-variance uncertainty weighting exists. |
| 6 | Material property calibration | **Not implemented** | `FO = 0.0163` and `BI = 2.5` are hardcoded constants in `pinn/day3_blade3d.py` and `reference/fem3d.py`; $k, \rho, c_p$ are not parameterized or learnable. |
| 7 | Real boundary conditions | **Not implemented** | `g_gas(t) = torch.clamp(t / 0.1, max=1.0)` and uniform `BI = 2.5` across skin, root cap, and tip cap are hardcoded. |
| 8 | Measurement-based PINN loss | **Not implemented** | Only `loss = loss_pde + loss_bc` is implemented in `pinn/day3_blade3d*.py`; no `lambda_data * L_data` term exists. |
| 9 | Independent experimental validation | **Not implemented** | `eval/day3_metrics*.py` compares only against frozen P2 FEM (`fem3d_p2_graded_le005_nt3200.npz`); no held-out experimental sensor validation exists. |
| 10 | Uncertainty quantification | **Not implemented** | No multi-seed ensemble disagreement, residual-based trust map, or OOD operating-condition warning exists. |

---

## 2. Current Limitations
- No real sensor-data loader or dataset manifest separating FEM, synthetic, and experimental data.
- No physical-to-scaled coordinate registration (`m`/`mm` $\to$ `chord = 1.0`) or physical-unit temperature conversion (`°C`/`K` $\to$ $\theta$).
- No experimental data loss (`L_data`) or noise-weighted training.
- `Fo = 0.0163` and `Bi = 2.5` are hardcoded; material properties ($k, \rho, c_p$) and convection ($h$) are not calibrated.
- Heating ramp $g(t) = \min(t/0.1, 1)$ and uniform convection on all faces (including root and tip caps) are simplifying assumptions.
- No independent experimental validation and no uncertainty quantification.

---

## 3. Proposed Future Sensor-Data Schema
*(Proposed schema only; no real sensor data is currently present or fabricated.)*

```text
sensor_id, x, y, z, timestamp, temperature, unit, uncertainty, operating_condition
```

- `sensor_id`: unique sensor identifier (e.g., `TC_LE_01`).
- `x, y, z`: physical coordinates in meters (or mm, explicitly documented) in the blade CAD frame.
- `timestamp`: physical time (seconds or ISO-8601 relative to test start).
- `temperature`: measured temperature value.
- `unit`: `C` or `K`.
- `uncertainty`: measurement standard deviation ($\sigma_i$) in the same temperature unit.
- `operating_condition`: test/run identifier (e.g., gas temperature / flow regime).

---

## 4. Future Integration Requirements
- **A. CSV/JSON ingestion**: Strict schema parser validating column names, types, and non-empty splits, keeping FEM (`data/reference_3d/`), synthetic, and experimental (`data/sensors/`) datasets strictly separate.
- **B. Sensor coordinate mapping**: Transform physical `(x, y, z)` to scaled coordinates (`chord = 1.0`), verify all sensors lie inside or on the 3D blade via `points_inside_blade_3d`, and reject or flag out-of-domain coordinates.
- **C. Physical-unit conversion**: Convert `timestamp` to scaled $t = (t - t_0)/t_{\text{ref}}$ and `temperature` to $\theta = (T - T_0)/(T_{\text{gas,max}} - T_0)$ (or train directly in physical units once $k, \rho, c_p, h$ are parameterized).
- **D. Data cleaning**: Handle missing (`NaN`) rows, flag stuck/out-of-range sensors, and preserve held-out sensors for independent validation.
- **E. Measurement-based PINN calibration**: Add $L_{\text{total}} = L_{\text{PDE}} + \lambda_{\text{BC}} L_{\text{BC}} + \lambda_{\text{data}} L_{\text{data}}$ with inverse-variance weighting $1/\sigma_i^2$ and scientifically validated loss weights; enable inverse estimation of $k$ or $h$ where identifiable.
- **F. Experimental validation**: Evaluate against held-out physical sensors (sensor-wise, temporal, spatial, and operating-condition generalization) without conflating FEM agreement with real-world accuracy.
- **G. Uncertainty quantification**: Combine multi-seed ensemble disagreement, PDE/BC residual maps, and out-of-distribution checks against trained operating ranges.
