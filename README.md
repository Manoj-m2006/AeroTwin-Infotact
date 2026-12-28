# AeroTwin — Physics-Informed Neural Network for Turbine Blade Heat Prediction

**AeroTwin** is a scientific machine learning project for predicting transient temperature distributions in turbine blade geometries using Physics-Informed Neural Networks (PINNs).

On this branch (`chethan` in `Manoj-m2006/AeroTwin-Infotact`), the implemented codebase covers **Day 1: 1D Transient Heat Conduction PINN** and its multi-seed Adam / L-BFGS optimization experiments, validated against an explicit finite-difference (FD) reference solver. The remaining directories (`api/`, `configs/`, `data/`, `eval/`, `geometry/`, `reference/`, `tests/`, `web/`) are currently structured placeholders for subsequent stages.

> **Note:** All reference temperature profiles in these experiments are generated numerically by the 1D finite-difference solver (`solve_fd`), not from physical turbine test-rig measurements.

---

## Governing Physics (1D Dimensionless Formulation)

For constant, isotropic thermal properties with no internal heat generation, the 1D transient heat conduction equation in dimensionless form on $(x, t) \in [0, 1] \times [0, 1]$ is:

$$\frac{\partial \theta}{\partial t} = \text{Fo} \frac{\partial^2 \theta}{\partial x^2}$$

with parameters configured in [`pinn/day1_heat1d.py`](pinn/day1_heat1d.py):
- **Fourier number:** $\text{Fo} = 0.1$
- **Biot number:** $\text{Bi} = 2.5$

### Initial & Boundary Conditions
- **Initial Condition ($t = 0$):** $\theta(x, 0) = 0$, enforced identically (hard constraint) via the network ansatz:
  $$\theta(x, t) = t \cdot \mathcal{N}_\theta(x, t)$$
- **Left Boundary ($x = 0$, Convective Robin BC):**
  $$-\frac{\partial \theta}{\partial x} + \text{Bi}\,\bigl(\theta - g(t)\bigr) = 0, \qquad g(t) = \min\!\left(\frac{t}{0.1},\, 1.0\right)$$
  representing a ramped hot-gas temperature up to $t = 0.1$.
- **Right Boundary ($x = 1$, Insulated Neumann BC):**
  $$\frac{\partial \theta}{\partial x} = 0$$

---

## Numerical Reference Solver

An independent explicit **Forward-Time Central-Space (FTCS)** finite-difference solver (`solve_fd` in [`pinn/day1_heat1d.py`](pinn/day1_heat1d.py)) provides the reference solution:
- Grid resolution: $n_x = 201$ spatial nodes, $n_t = 10000$ time steps.
- Explicit stability guard enforced before time-stepping:
  $$r = \frac{\text{Fo}\,\Delta t}{\Delta x^2} < 0.5$$
- Ghost-point discretizations at $x = 0$ (Robin BC) and $x = 1$ (insulated Neumann BC).

---

## Repository Structure (Current `chethan` Branch)

```text
AeroTwin-Infotact/
├── api/.gitkeep
├── configs/.gitkeep
├── data/
│   ├── geometry/.gitkeep
│   ├── reference/.gitkeep
│   └── sensors/.gitkeep
├── eval/__init__.py
├── geometry/__init__.py
├── pinn/
│   ├── __init__.py
│   ├── day1_heat1d.py            # Baseline 1D HeatPINN (Adam) + FTCS reference solver
│   ├── day1_seeds.py             # Multi-seed Adam experiment
│   ├── day1_seeds_lbfgs.py       # Multi-seed Adam + L-BFGS (2,000 PDE points)
│   ├── day1_seeds_lbfgs_v2.py    # Multi-seed Adam + L-BFGS V2 (10,000 PDE points)
│   └── day1_diagnose.py          # Train vs fixed-validation physics loss diagnostics
├── reference/__init__.py
├── tests/__init__.py
├── web/.gitkeep
├── day1.png                      # Baseline 1D PINN vs FD profiles & training loss
├── day1_lbfgs_cpu.png            # Multi-seed Adam vs Adam+L-BFGS (V1) at t = 1.0
├── day1_lbfgs_v2_cpu.png         # Multi-seed Adam vs Adam+L-BFGS (V2, 5x collocation)
├── identity_test.txt
├── PROGRESS.md
└── requirements.txt
```

---

## Experiment Descriptions

1. **Baseline 1D Heat PINN ([`pinn/day1_heat1d.py`](pinn/day1_heat1d.py)):**
   - Architecture: 3-layer MLP (`width = 32`, `depth = 3`, `tanh` activations) with hard IC $\theta(x,t) = t \cdot \text{net}(x,t)$.
   - Training: 8,000 Adam steps (`lr = 1e-3`), `n_f = 2000` interior collocation points, `n_b = 256` boundary points per side, `seed = 42`.
   - Evaluates relative $L_2$ error at $t = 1.0$ and plots profiles at $t \in \{0.1, 0.3, 0.6, 1.0\}$.

2. **Multi-Seed Adam & L-BFGS Studies ([`pinn/day1_seeds.py`](pinn/day1_seeds.py), [`pinn/day1_seeds_lbfgs.py`](pinn/day1_seeds_lbfgs.py), [`pinn/day1_seeds_lbfgs_v2.py`](pinn/day1_seeds_lbfgs_v2.py)):**
   - Evaluates seeds `{0, 1, 2}` at $t \in \{0.1, 0.3, 0.6, 1.0\}$ against the FD reference.
   - Compares Adam-only vs Adam + `LBFGS` (`max_iter = 500`, `history_size = 50`, `strong_wolfe` line search).
   - V2 increases the fixed L-BFGS PDE collocation batch by $5\times$ (`n_f_lbfgs = 10000`) while monitoring fixed-validation physics losses (`50 × 50` interior grid, `200` points per boundary).

3. **Physics Loss Diagnostics ([`pinn/day1_diagnose.py`](pinn/day1_diagnose.py)):**
   - Prints PDE, left Robin BC, and right Neumann BC losses on both the L-BFGS training batch and the fixed validation grid before and after L-BFGS refinement to detect overfitting.

---

## Generated Result Plots

### Baseline 1D PINN vs Finite Difference (`day1.png`)
![Baseline 1D Heat PINN vs FD](day1.png)

### Multi-Seed Adam vs Adam + L-BFGS (`day1_lbfgs_cpu.png`)
![Multi-seed Adam vs Adam+L-BFGS](day1_lbfgs_cpu.png)

### Multi-Seed Adam vs Adam + L-BFGS V2 — 5x Collocation (`day1_lbfgs_v2_cpu.png`)
![Multi-seed Adam vs Adam+L-BFGS V2](day1_lbfgs_v2_cpu.png)

---

## Setup & Execution Commands

### 1. Install Dependencies
From [`requirements.txt`](requirements.txt) (`torch`, `numpy`, `matplotlib`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run 1D PINN Experiments
```powershell
python pinn/day1_heat1d.py
python pinn/day1_seeds.py
python pinn/day1_seeds_lbfgs.py
python pinn/day1_seeds_lbfgs_v2.py
python pinn/day1_diagnose.py
```

See [`PROGRESS.md`](PROGRESS.md) for the Day 1 checklist.

---

## Known Limitations

- **1D Dimensionless Scope Only:** Only the 1D dimensionless slab problem is implemented on this branch; 2D airfoil, 3D blade geometry/FEM, inverse parameter estimation, FastAPI backend, and 3D dashboard are not yet present in this branch.
- **Constant Dimensionless Parameters:** Fixed $\text{Fo} = 0.1$ and $\text{Bi} = 2.5$ with no temperature-dependent material properties.
- **Simulated Reference:** Validation compares against the 1D explicit FTCS finite-difference solver rather than experimental thermocouple data.
