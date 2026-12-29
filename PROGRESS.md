# AeroTwin Progress

## Day 1 — Project Setup & 1D Heat PINN
- [x] Create project folder structure, `requirements.txt`, `.gitignore`, and `pinn/day1_heat1d.py`
- [x] Set up Python environment and run `pinn/day1_heat1d.py`
- [x] Verify relative L2 error at `t = 1` is below 2%

## Individual Progress - Athil (27 Dec 2026)

- Successfully configured the Python virtual environment.
- Installed PyTorch, NumPy and Matplotlib.
- Executed the 1D Heat PINN model for 8000 steps.
- Achieved a relative L2 error of 0.9882%.
- Successfully generated day1.png.
- Verified that the error is below the 2% target.

## Individual Progress - Athil (28 Dec 2026)

- Developed a separate 1D PINN evaluation script.
- Retrained the existing model for 8000 steps.
- Calculated MAE, RMSE and relative L2 error.
- Evaluated the model at t = 0.1, 0.3, 0.6 and 1.0.
- Achieved relative L2 errors of 1.9344%, 0.2505%,
  0.8238% and 0.9882%, respectively.
- Verified that all four errors are below 2%.
- Generated evaluation graphs and a CSV results file.
- Preserved the original PINN implementation.

## Individual Progress - Athil (29 Dec 2026)

- Added a separate optimizer comparison script.
- Reused the team's Adam + L-BFGS implementation.
- Conducted a controlled experiment using random seed 42.
- Compared relative L2 errors at four time points.
- Achieved improved prediction accuracy at all four points.
- Reduced final-time L2 error from 0.9882% to 0.0596%.
- Achieved a 93.97% reduction in final-time error.
- Reduced physics validation loss by 70.52%.
- Generated optimizer comparison graphs and CSV results.
- Preserved the original PINN implementation.