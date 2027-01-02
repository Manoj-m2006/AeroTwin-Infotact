# AeroTwin Progress

## Day 1 — Project Setup & 1D Heat PINN
- [x] Create project folder structure, `requirements.txt`, `.gitignore`, `pinn/day1_heat1d.py`
- [x] 1D heat PINN with L-BFGS (`pinn/day1_seeds_lbfgs_v2.py`) verified below 2% at `t = 0.1, 0.3, 0.6, 1.0`

## Day 2 — 2D Airfoil Heat PINN (NACA 2412)
- [x] NACA 2412 closed-TE geometry, Gmsh mesh, and sampling (`geometry/airfoil.py`, `geometry/sampling.py`)
- [x] 2D FEM reference (`reference/fem2d.py`, `reference/fem2d_convergence_refined.py` up to `lc=0.0025, nt=3200`)
- [x] Stratified V2 2D PINN (`pinn/day2_airfoil_v2.py`) verified below 5% across seeds `0, 1, 2`

## Day 3 Phase A — 3D P2 FEM Reference (Simplified Twisted NACA 2412 Blade)
- [x] **3D Geometry & Sampling (`geometry_3d/blade_simple.py`, `geometry_3d/sampling_3d.py`, `tests/test_geometry_3d.py`)**:
  - Constant chord `1.0` (`50 mm`), span `2.0` (`100 mm`), linear twist `0° -> 20°` about quarter-chord `(0.25, 0.0)`, closed TE (`-0.1036`), no platform/dovetail.
  - All 3 geometry tests passed (`blade_simple.msh`: `2,385` nodes, `7,816` tets, `4,208` outward boundary faces).
- [x] **3D P1 FEM & Temporal Convergence (`reference/fem3d.py`, `tests/test_fem3d.py`)**:
  - Backward Euler with row-sum mass lumping (`lump_mass=True`); all 4 FEM tests passed.
  - Temporal convergence on `lc=0.025` (`nt = 1600 -> 3200 -> 6400`) passed `< 0.5%` at all 4 times (`0.0864%, 0.0137%, 0.0043%, 0.0013%` for `3200 -> 6400`).
- [x] **P1 Spatial Convergence Investigation (Failed `< 0.5%` gate)**:
  - Uniform `lc=0.035 -> 0.025`: `t=0.1: 7.0332%`, `t=0.3: 1.6507%`, `t=0.6: 0.7510%`, `t=1.0: 0.4306%`.
  - Surface-graded `lc=0.025 -> graded_s014`: `t=0.1: 4.1160%`, `t=0.3: 0.9907%`, `t=0.6: 0.4368%`, `t=1.0: 0.2365%`.
  - Volume-graded `graded_s014 -> graded_vol014`: `t=0.1: 2.44%`, `t=0.3: 0.56%`, `t=0.6: 0.24%`, `t=1.0: 0.12%` (still failed `0.5%` at `t=0.1` and `t=0.3`).
- [x] **P2 FEM Development & Leading-Edge Refinement (`reference/fem3d_p2.py`, `reference/fem3d_p2_le_refinement.py`)**:
  - Quadratic `ElementTetP2` with consistent mass (row-sum lumping invalid for P2), backward Euler (`nt=3200`), preconditioned CG (`tol=1e-10`).
  - `P2 lc=0.035 -> lc=0.025`: `0.965%` at `t=0.1` (failed `< 0.5%`), other times passed.
  - `P2 lc=0.025 -> graded_vol014`: `0.6162%` at `t=0.1` (leading edge `1.4206%`), other times passed.
  - **Final P2 Mesh (`graded_le005`)**: `67,259` vertices, `318,703` tets, `485,056` P2 DOFs, runtime `3388.70 s`, peak memory `1257.8 MB`, energy diff `3.98e-09`.
  - **Final Frozen Reference**: `data/reference_3d/spatial_study/p2_cache/fem3d_p2_graded_le005_nt3200.npz`
  - **Global Comparison (`graded_vol014 -> graded_le005`)**:
    - `t=0.1`: `0.1855%` (LE alone: `0.4492%`)
    - `t=0.3`: `0.0505%`
    - `t=0.6`: `0.0212%`
    - `t=1.0`: `0.0102%`
    - **Result**: **PASS** (`< 0.5%` at all four evaluation times).
- [x] **Audit & Unresolved Limitations**:
  - Straight-sided affine tetrahedra approximate curved surfaces piece-wise linearly (mitigated at LE via `SizeMin=0.005`).
  - Dimensionless parameters (`Fo=0.0163`, `Bi=2.5`) and uniform convection on all faces (including root/tip caps) are modeling assumptions; mesh convergence verifies numerical PDE accuracy, not real-world physical accuracy.

## Day 3 Phase B — 3D Forward PINN
- [ ] Implement `pinn/day3_blade3d.py` and `eval/day3_metrics.py`
- [ ] Verify `< 5%` relative L2 against frozen P2 FEM reference for seeds `0, 1, 2`
