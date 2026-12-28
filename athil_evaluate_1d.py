import csv
import numpy as np
import torch
import matplotlib.pyplot as plt

from pinn.day1_heat1d import (
    HeatPINN, solve_fd, grad, g_gas, FO, BI, STEPS, LR
)

# Model setup
torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

model = HeatPINN(width=32, depth=3).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# Model training
for step in range(1, STEPS + 1):
    optimizer.zero_grad()

    x = torch.rand(2000, 1, device=device, requires_grad=True)
    t = torch.rand(2000, 1, device=device, requires_grad=True)

    theta = model(x, t)
    theta_t = grad(theta, t)
    theta_xx = grad(grad(theta, x), x)

    loss_pde = ((theta_t - FO * theta_xx) ** 2).mean()

    # Left boundary
    x0 = torch.zeros(256, 1, device=device, requires_grad=True)
    t0 = torch.rand(256, 1, device=device)

    theta0 = model(x0, t0)
    loss_bc0 = ((-grad(theta0, x0) +
                 BI * (theta0 - g_gas(t0))) ** 2).mean()

    # Right boundary
    x1 = torch.ones(256, 1, device=device, requires_grad=True)
    t1 = torch.rand(256, 1, device=device)

    loss_bc1 = (grad(model(x1, t1), x1) ** 2).mean()

    loss = loss_pde + loss_bc0 + loss_bc1

    loss.backward()
    optimizer.step()

    if step % 1000 == 0:
        print(f"Step {step}/{STEPS}, Loss: {loss.item():.6f}")

# Finite difference reference
x_fd, t_fd, theta_fd = solve_fd()

x_eval = torch.tensor(
    x_fd, dtype=torch.float32, device=device
).unsqueeze(1)

times = [0.1, 0.3, 0.6, 1.0]
results = []

model.eval()

print("\nMODEL EVALUATION RESULTS")
print("Time\tMAE\t\tRMSE\t\tRelative L2 (%)")

# Calculate evaluation metrics
for time in times:
    idx = np.argmin(np.abs(t_fd - time))
    actual = theta_fd[idx]

    with torch.no_grad():
        predicted = model(
            x_eval, torch.full_like(x_eval, time)
        ).cpu().numpy().squeeze()

    error = predicted - actual

    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error ** 2))
    l2 = 100 * np.linalg.norm(error) / np.linalg.norm(actual)

    results.append([time, mae, rmse, l2])

    print(f"{time:.1f}\t{mae:.6f}\t{rmse:.6f}\t{l2:.4f}")

# Save evaluation results
with open("athil_evaluation_results.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["Time", "MAE", "RMSE", "Relative_L2_Percent"])
    writer.writerows(results)

# Generate error comparison graphs
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))

ax1.plot(times, [r[1] for r in results], "o-", label="MAE")
ax1.plot(times, [r[2] for r in results], "s-", label="RMSE")
ax1.set_xlabel("Time")
ax1.set_ylabel("Error")
ax1.set_title("MAE and RMSE Comparison")
ax1.legend()
ax1.grid(True)

ax2.bar([str(t) for t in times], [r[3] for r in results])
ax2.axhline(2, color="red", linestyle="--", label="2% benchmark")
ax2.set_xlabel("Time")
ax2.set_ylabel("Relative L2 Error (%)")
ax2.set_title("Relative L2 Error Comparison")
ax2.legend()

plt.tight_layout()
plt.savefig("athil_evaluation.png", dpi=150)
plt.close()

print("\nEvaluation completed successfully!")
print("Saved: athil_evaluation_results.csv")
print("Saved: athil_evaluation.png")