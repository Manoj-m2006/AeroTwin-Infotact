import csv
import time
import torch
import matplotlib.pyplot as plt
import numpy as np

from pinn.day1_heat1d import solve_fd
from pinn.day1_seeds_lbfgs_v2 import train_seed_v2
from pinn.day1_seeds_lbfgs import make_fixed_validation_points

# Environment setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Reference solution
x_fd, t_fd, theta_fd = solve_fd()
val_points = make_fixed_validation_points(device)

# Training and optimization
print("Training Adam + L-BFGS model...")
start = time.time()

result = train_seed_v2(
    42, x_fd, t_fd, theta_fd, val_points, device
)

print(f"Total runtime: {time.time() - start:.2f} seconds")

# Compare optimizer performance
times = [0.1, 0.3, 0.6, 1.0]
rows = []

print("\nOPTIMIZER COMPARISON")
print("Time\tAdam (%)\tAdam+LBFGS (%)\tImprovement (%)")

for t in times:
    adam = result["adam_errors"][t]
    lbfgs = result["lbfgs_errors"][t]

    improvement = 100 * (adam - lbfgs) / adam if adam != 0 else 0

    rows.append([t, adam, lbfgs, improvement])

    print(f"{t:.1f}\t{adam:.4f}\t\t{lbfgs:.4f}\t\t{improvement:.2f}")

# Physics validation loss comparison
before = sum(result["adam_val_losses"])
after = sum(result["lbfgs_val_losses"])

print("\nPhysics validation loss")
print(f"Before L-BFGS: {before:.6e}")
print(f"After L-BFGS:  {after:.6e}")

# Export results
with open("athil_optimizer_results.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "Time", "Adam_L2_Percent",
        "Adam_LBFGS_L2_Percent", "Improvement_Percent"
    ])
    writer.writerows(rows)

# Visualization
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

x = np.arange(len(times))

ax1.bar(x - 0.18, [r[1] for r in rows], 0.36, label="Adam")
ax1.bar(x + 0.18, [r[2] for r in rows], 0.36, label="Adam + L-BFGS")

ax1.set_xticks(x)
ax1.set_xticklabels(times)
ax1.set_xlabel("Time")
ax1.set_ylabel("Relative L2 Error (%)")
ax1.set_title("Optimizer Performance Comparison")
ax1.axhline(2, color="red", linestyle="--", label="2% benchmark")
ax1.legend()

ax2.bar(["Adam", "Adam + L-BFGS"], [before, after],
        color=["steelblue", "seagreen"])

ax2.set_ylabel("Physics Validation Loss")
ax2.set_title("Physics Loss Comparison")
ax2.set_yscale("log")

plt.tight_layout()
plt.savefig("athil_optimizer_comparison.png", dpi=150)
plt.close()

print("\nOptimizer comparison completed successfully!")
print("Saved: athil_optimizer_results.csv")
print("Saved: athil_optimizer_comparison.png")