# Day 3 V4 Three-Seed Diagnostic Investigation Report

**Scope:** Read-only investigation of V4 (`5 × 128` `Tanh`, `66,817` params) across Seeds `0, 1, 2`. No existing files, checkpoints, or FEM references were modified.

---

## 1. Confirmed Findings (Code & Observed Results)
1. **Evaluation consistency**: [`eval/day3_metrics_v3_vs_v4.py`](file:///c:/Users/HP/Desktop/AeroTwin/eval/day3_metrics_v3_vs_v4.py) and [`eval/day3_v4_three_seed_collect.py`](file:///c:/Users/HP/Desktop/AeroTwin/eval/day3_v4_three_seed_collect.py) evaluate all 3 seeds on the exact same `2,000` P2 FEM points (`eval2000_graded_le005.npz`) at `t = 0.1, 0.3, 0.6, 1.0`.
2. **Symmetry of hard IC & Robin BC**:
   - Hard IC $\theta = t \cdot \text{net}(x, y, z, t)$ scales uniformly across $(x, y, z)$, introducing zero spatial asymmetry.
   - `physics_losses_3d` applies identical `BI = 2.5` and `g_gas(t)` on Root (`nz = -1`), Tip (`nz = +1`), and Skin.
3. **Symmetry of Root vs. Tip sampling**:
   - [`sample_3d_stratified_spatial_v2`](file:///c:/Users/HP/Desktop/AeroTwin/pinn/day3_blade3d_v2.py#L29-L115) samples Root (`z = 0`) and Tip (`z = 2`) with equal `7.5%` boundary shares (`188` vs `187` in L-BFGS; `600` vs `600` in Adam pool).
4. **Global & Regional V4 Performance**:
   - Seeds 0 and 2 pass `< 5%` at all four times (`4.33%` and `4.44%` at `t = 0.1`); **Seed 1 fails only at `t = 0.1` (`6.01%`)**.
   - At `t = 0.1`, 3-seed means are: Near surface `4.25%`, Intermediate `6.00%`, Deep interior `10.80%`; Root cap `7.26%` vs. Tip cap `3.86%`.

---

## 2. Root Causes Supported by Evidence vs. Hypotheses

### Supported by Evidence
- **Deep interior (`10.80%` at `t = 0.1`)**: Because `theta_FEM` deep inside the blade (`d > 0.045`) is very small at `t = 0.1` (`~0.015–0.04`), a small absolute error (`~0.003–0.004`) produces a large relative percentage (`10.80%`) compared to the heated surface (`4.25%`).
- **Remaining optimization residual**: On Seed 1 (`6.01%`), after `4,000` constant-LR (`1e-3`) Adam steps + `400` L-BFGS iterations, `Val BC` (`4.552e-03`) and `Val PDE` (`2.892e-03`) remain ~`4–6×` higher than Day 2's converged `~7e-4` losses.

### Hypotheses (Not Yet Measured Directly)
- **Root cap (`7.26%`) vs. Tip cap (`3.86%`)**: Since Root and Tip have identical BCs and `7.5%` boundary sampling, the `1.88×` difference is likely an **optimization / random-seed convergence variance** across the 3 seeds rather than a geometric or BC asymmetry.
- **Regional PDE residual distribution**: Measuring `res_pde` separately on `Root cap`, `Tip cap`, `Skin`, `Near-surface`, `Intermediate`, and `Deep interior` across all 3 saved V4 checkpoints has not yet been run (can be checked read-only without retraining if desired).

---

## 3. Recommended Next Controlled Experiment (Not Implemented)
- **Single controlled change (V5)**: Keep `5 × 128` `Tanh` (`66,817` params), V3 `40/20/40` temporal + V2 spatial sampling, `Fo = 0.0163`, `Bi = 2.5`, `seed = 9000` validation set, and `< 5%` target unchanged; improve **only the optimization schedule**:
  - `6,000` Adam steps with `CosineAnnealingLR(eta_min=1e-4)` + `600` L-BFGS iterations (`strong_wolfe`).
- **Expected computational cost**: `~1.5×` V4 runtime (`~24–28 min` per seed on CPU, `~75–85 min` for 3 seeds; or `~45 s` per seed on Colab T4 GPU).
