# AeroTwin — 1D Transient Heat PINN Framework

AeroTwin is a modular Physics-Informed Neural Network (PINN) toolkit for solving and validating the nondimensional 1D transient heat equation with convective (Robin) heating and flexible right-boundary conditions (Neumann, Dirichlet, or Robin).

The repository preserves the original Day 1 scripts under `pinn/day1_*.py` while providing a tested, configurable, reproducible architecture across `configs/`, `reference/`, `pinn/`, `eval/`, `geometry/`, `api/`, and `tests/`.

---

## Problem Formulation

Dimensionless transient heat conduction on $x \in [x_{\min}, x_{\max}]$, $t \in [0, t_{\max}]$:

$$\frac{\partial \theta}{\partial t} = \mathrm{Fo}\,\frac{\partial^2 \theta}{\partial x^2}$$

- **Initial condition:** $\theta(x, 0) = 0$ (hard-enforced via $\theta(x, t) = (t / t_{\max}) \cdot \mathcal{N}(x, t)$ by default, or soft IC loss).
- **Left boundary ($x = x_{\min}$, Robin convection):** $-\frac{\partial \theta}{\partial x} + \mathrm{Bi}\,(\theta - g(t)) = 0$
- **Right boundary ($x = x_{\max}$):** Configurable homogeneous/inhomogeneous Neumann (default insulated $\partial \theta / \partial x = 0$), Dirichlet, or Robin.
- **Gas temperature profiles $g(t)$:** `ramp` (default Day 1 profile $\min(t / t_{\text{ramp}}, 1)$), `step`, and `sinusoidal`.

---

## Project Architecture

```text
AeroTwin-Infotact/
├── configs/                 # Ready-to-run JSON experiment presets
│   ├── baseline_1d.json     # Day 1 baseline (uniform Adam)
│   ├── lbfgs_1d.json        # Two-stage Adam + L-BFGS refinement
│   └── adaptive_1d.json     # Residual-based adaptive sampling (RAR) + L-BFGS
├── reference/               # Ground-truth numerical solvers & profiles
│   ├── profiles.py          # Shared NumPy/PyTorch gas temperature profiles
│   └── fd1d.py              # Parameterized FTCS & Crank-Nicolson solvers
├── pinn/                    # Core PINN modeling, physics, training & tracking
│   ├── config.py            # Validated dataclass configs & JSON I/O
│   ├── repro.py             # Deterministic seeding & environment snapshot
│   ├── model.py             # Configurable MLP, activations & Fourier features
│   ├── physics.py           # Shared autograd PDE/BC/IC residual loss engine
│   ├── sampling.py          # Uniform, stratified & adaptive RAR sampling
│   ├── trainer.py           # Adam/AdamW, schedulers, L-BFGS & monitoring
│   ├── checkpoints.py       # Safe state_dict (weights_only=True) save/load
│   ├── experiments.py       # Run tracker & Markdown/CSV comparison reports
│   └── day1_*.py            # Original Day 1 scripts (preserved untouched)
├── eval/                    # Validation metrics & diagnostic plots
│   ├── metrics.py           # Rel L2 %, MAE, RMSE, max error, residual stats
│   └── plotting.py          # Profile, error/residual heatmaps & loss curves
├── geometry/                # Extensible domain & physical-units layer
│   ├── base.py              # Abstract DomainGeometry interface
│   ├── slab1d.py            # 1D solid slab implementation
│   └── units.py             # ThermalMaterial, Fo/Bi & temp scaling helpers
├── api/                     # User-facing Python API & CLI entrypoint
│   ├── simulator.py         # AeroTwinSimulator facade with input validation
│   ├── cli.py               # train / evaluate / compare CLI commands
│   └── __main__.py          # Enables `python -m api`
└── tests/                   # Automated pytest suite
```

---

## Installation

Core runtime requires only `torch`, `numpy`, and optionally `matplotlib` (imported lazily for plotting):

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
pip install pytest
```

> **Note:** All numerical simulation, training, evaluation metrics, checkpointing, geometry, API, and core tests work without `matplotlib`. Installing `matplotlib` enables figure generation in `eval/plotting.py` and the legacy `pinn/day1_*.py` scripts.

---

## Quickstart

### 1. Command-Line Interface (`python -m api`)

Train and validate a preset experiment (saves config, `checkpoint.pt`, metrics, metadata, and loss CSVs under `runs/`):

```bash
python -m api train --config configs/lbfgs_1d.json --seed 0
```

Quick CPU smoke run:

```bash
python -m api train --config configs/baseline_1d.json --steps 500 --name smoke_test
```

Evaluate a saved checkpoint against the Crank-Nicolson reference solver:

```bash
python -m api evaluate runs/<run_dir> --ref-method crank_nicolson --ref-nx 201
```

Generate a Markdown and CSV comparison table across all saved runs:

```bash
python -m api compare --runs-dir runs --out-md runs/comparison.md --out-csv runs/comparison.csv
```

### 2. Python API (`AeroTwinSimulator`)

```python
import numpy as np
from api import AeroTwinSimulator
from pinn.config import ExperimentConfig

cfg = ExperimentConfig.from_json("configs/lbfgs_1d.json")
cfg.training.steps = 2000

sim = AeroTwinSimulator(cfg)
result = sim.train(verbose=True)
metrics = sim.evaluate(method="crank_nicolson")
print(f"Final Rel L2 (t=1.0): {metrics['final_rel_l2_pct']:.4f}%")

x = np.linspace(0.0, 1.0, 50)
theta_pred = sim.predict(x, 1.0)

sim.save("runs/my_model")
restored = AeroTwinSimulator.load("runs/my_model")
```

### 3. Physical Units to Nondimensional Parameters

```python
from geometry import ThermalMaterial, compute_biot_number, compute_fourier_number

mat = ThermalMaterial(k=20.0, rho=8000.0, cp=500.0)
fo = compute_fourier_number(mat, length=0.01, t_ref=2.0)   # 0.1
bi = compute_biot_number(mat, h_conv=5000.0, length=0.01)   # 2.5
```

---

## Running Tests

```bash
python -m pytest -v
```

Plotting tests and the legacy `day1_heat1d.py` parity test skip cleanly if `matplotlib` is not installed.

---

## Verified Benchmark Results (CPU)

Controlled comparison run on this workspace (`Python 3.13.3`, `torch 2.14.1+cpu`, 12 CPUs, `seed=0`, `steps=2000`, `Fo=0.1`, `Bi=2.5`, `width=32`, `depth=3`, `tanh`), validated against Crank-Nicolson (`nx=201`, `nt=1000`; `lbfgs_max_iter=200`, `lbfgs_n_f=5000` where enabled):

| Run | Seed | Sampler | Optimizer | L-BFGS | Final Rel L2 (%) | Agg Rel L2 (%) | Residual RMS | Val Loss | Time (s) |
| --- | ---: | --- | --- | :---: | ---: | ---: | ---: | ---: | ---: |
| `uniform_adam_lbfgs` | 0 | `uniform` | `adam` | yes | 0.4808 | 0.5675 | 2.119e-02 | 7.209e-04 | 32.14 |
| `adaptive_rar_lbfgs` | 0 | `adaptive_rar` | `adam` | yes | 0.7691 | 1.2803 | 2.165e-02 | 1.006e-03 | 29.94 |
| `baseline_adam_2000` | 0 | `uniform` | `adam` | no | 3.9908 | 5.0759 | 1.331e-01 | 2.137e-02 | 32.47 |

**Key takeaways:**
- Adding Stage-2 L-BFGS cut the `t = 1.0` relative L2 error from **3.9908%** down to **0.4808%** (~8.3× reduction) in comparable wall-clock time on CPU.
- On this single-seed smooth ramp case at 2000 steps, **uniform sampling + L-BFGS outperformed adaptive RAR + cosine LR** (`0.4808%` vs `0.7691%`), while RAR ran slightly faster (`29.94s` vs `32.14s`) due to cached batches between resampling intervals. Multi-seed tests on sharper regimes (e.g., `step` profile or higher `Bi`) are left as future work.
- Crank-Nicolson (`nt=1000`, `r=4.000`) agreed with explicit FTCS (`nt=10000`, `r=0.400`) to **0.002499%** relative L2 at `t = 1.0`.

---

## Original Day 1 Scripts

The original standalone scripts remain untouched for reference:
- `pinn/day1_heat1d.py` — Baseline 1D heat PINN + FTCS solver (committed `day1.png` reports `0.99%` L2 error at `t = 1.0`).
- `pinn/day1_seeds.py` and `pinn/day1_seeds_lbfgs.py` — Multi-seed Adam + L-BFGS scripts (note: currently exact duplicates of each other).
- `pinn/day1_seeds_lbfgs_v2.py` — 5× L-BFGS collocation point experiment.
- `pinn/day1_diagnose.py` — Train vs validation loss diagnostic script.

*(See [FEATURE_ROADMAP.md](FEATURE_ROADMAP.md), [PROGRESS.md](PROGRESS.md), and [CHANGELOG.md](CHANGELOG.md) for planning and history.)*
