# Day 3 V4 Three-Seed Assessment

**Architecture:** `Blade3DHeatPINN` (`5` hidden layers × `128` `Tanh` neurons, `66,817` trainable parameters, hard IC $\theta = t \cdot \text{net}(x,y,z,t)$)  
**Training:** `Adam(lr=1e-3, 4000 steps)` $\to$ `L-BFGS(lr=1.0, max_iter=400, strong_wolfe)` on `40/20/40` temporal + V2 spatial sampling  
**Reference:** Frozen P2 FEM (`fem3d_p2_graded_le005_nt3200.npz`, `485,056` DOFs, `3,200` steps) evaluated on `2,000` common interior points (`eval2000_graded_le005.npz`)  
**Acceptance Criterion:** Relative $L_2 < 5\%$ for **every** seed at **every** evaluation time (`0.1, 0.3, 0.6, 1.0`).

---

## 1. Global Three-Seed Results (Observed)

| Time | Seed 0 | Seed 1 | Seed 2 | Mean | Std | Min | Max | Gate (`< 5%`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **0.1** | 4.33% | **6.01%** | 4.44% | 4.93% | 0.77% | 4.33% | 6.01% | **FAIL** (Seed 1) |
| **0.3** | 2.36% | 2.66% | 1.94% | 2.32% | 0.30% | 1.94% | 2.66% | **PASS** |
| **0.6** | 2.08% | 1.99% | 1.40% | 1.82% | 0.30% | 1.40% | 2.08% | **PASS** |
| **1.0** | 1.03% | 1.33% | 0.74% | 1.03% | 0.24% | 0.74% | 1.33% | **PASS** |

- **Overall V4 Verdict:** **FAIL** — 11 of 12 seed/time combinations pass `< 5%`, and Seeds 0 & 2 pass at all four times, but **Seed 1 at `t = 0.1` (`6.01%`)** exceeds the `5.00%` limit.

---

## 2. Training & Validation Losses + Regional Breakdown
- **Seed 1 observed losses** (`1023.6 s` on CPU):
  - Before L-BFGS: `Train(PDE=1.204e-02, BC=1.949e-02)` | `Val(PDE=1.011e-02, BC=1.912e-02)`
  - After L-BFGS: `Train(PDE=3.079e-03, BC=3.690e-03)` | `Val(PDE=2.892e-03, BC=4.552e-03)`
- **Seeds 0 & 2 losses and 3-seed regional breakdown:** Pending execution of [`eval/day3_v4_three_seed_collect.py`](file:///c:/Users/HP/Desktop/AeroTwin/eval/day3_v4_three_seed_collect.py) (will be populated only from pasted output).

---

## 3. Evidence vs. Hypotheses on Seed 1 (`6.01%` at `t = 0.1`)
- **Observed evidence**:
  - Increasing capacity from `4 × 64` (V3) to `5 × 128` (V4) reduced `t = 0.1` error dramatically (`16.55%` $\to$ `4.33%` / `4.44%` / `6.01%`) and cut losses by ~`7×` (`~2.0e-2` $\to$ `~3e-3`).
  - On Seed 1, `Val BC` after L-BFGS (`4.552e-03`) is `1.57×` higher than `Val PDE` (`2.892e-03`), and Seed 1's `Val BC` is higher than its `Train BC` (`3.690e-03`).
- **Hypotheses (to check with `day3_v4_three_seed_collect.py`)**:
  - Seed 1's random initialization and random collocation draw (`4,000` Adam steps + `400` L-BFGS iters) may have converged to a slightly higher boundary/early-time residual than Seeds 0 and 2, or BC loss weighting (`1:1` with `Bi = 2.5`) is still slightly under-converged on Seed 1's early ramp.

---

## 4. Recommended Next Controlled Experiment (Pending Approval)
- **Single controlled change (V5)**: Keep `5 × 128` `Tanh`, V3 `40/20/40` temporal + V2 spatial sampling, `Fo`, `Bi`, and `seed = 9000` validation unchanged, and **increase the optimization budget** (e.g., `6,000` Adam steps with `CosineAnnealingLR` + `600` L-BFGS iterations) so all three seeds consistently reach `< 2e-3` validation loss and `< 5%` at `t = 0.1`.
- *(Do not implement or run until approved.)*
