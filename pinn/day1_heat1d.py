"""Day 1: 1D transient heat equation PINN with Robin + Neumann BCs."""

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

FO = 0.1
BI = 2.5
STEPS = 8000
LR = 1e-3


def g_gas(t: torch.Tensor) -> torch.Tensor:
    """Ramped gas temperature g(t) = min(t / 0.1, 1)."""
    return torch.clamp(t / 0.1, max=1.0)


def solve_fd(nx: int = 201, nt: int = 10000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve the 1D heat equation using explicit finite differences as a reference."""
    x = np.linspace(0.0, 1.0, nx)
    dx = x[1] - x[0]
    t = np.linspace(0.0, 1.0, nt + 1)
    dt = t[1] - t[0]
    r = FO * dt / (dx**2)
    if r >= 0.5:
        raise ValueError(f"FTCS unstable: r={r:.4f} >= 0.5")

    theta = np.zeros((nt + 1, nx), dtype=np.float64)
    u = np.zeros(nx, dtype=np.float64)

    for n in range(nt):
        g_n = min(t[n] / 0.1, 1.0)
        u_next = u.copy()

        # Interior points
        u_next[1:-1] = u[1:-1] + r * (u[2:] - 2.0 * u[1:-1] + u[:-2])

        # x = 0: -dtheta/dx + Bi*(theta - g(t)) = 0 using ghost point
        u_ghost_left = u[1] - 2.0 * dx * BI * (u[0] - g_n)
        u_next[0] = u[0] + r * (u[1] - 2.0 * u[0] + u_ghost_left)

        # x = 1: dtheta/dx = 0 (insulated) using ghost point
        u_next[-1] = u[-1] + r * (2.0 * u[-2] - 2.0 * u[-1])

        u = u_next
        theta[n + 1] = u

    return x, t, theta


class HeatPINN(nn.Module):
    """MLP with hard initial condition theta(x, t) = t * net(x, t)."""

    def __init__(self, width: int = 32, depth: int = 3) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(2, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(width, width), nn.Tanh()])
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        xt = torch.cat([x, t], dim=1)
        return t * self.net(xt)


def grad(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    """Compute first derivative d(outputs)/d(inputs)."""
    return torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
    )[0]


def train() -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = HeatPINN(width=32, depth=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    n_f = 2000
    n_b = 256
    losses: list[float] = []

    for step in range(1, STEPS + 1):
        optimizer.zero_grad()

        # Interior collocation points
        x_f = torch.rand(n_f, 1, device=device, requires_grad=True)
        t_f = torch.rand(n_f, 1, device=device, requires_grad=True)
        theta_f = model(x_f, t_f)
        theta_t = grad(theta_f, t_f)
        theta_x = grad(theta_f, x_f)
        theta_xx = grad(theta_x, x_f)
        res_pde = theta_t - FO * theta_xx
        loss_pde = torch.mean(res_pde**2)

        # Left boundary (x = 0): -dtheta/dx + Bi*(theta - g(t)) = 0
        x_0 = torch.zeros(n_b, 1, device=device, requires_grad=True)
        t_0 = torch.rand(n_b, 1, device=device)
        theta_0 = model(x_0, t_0)
        theta_0_x = grad(theta_0, x_0)
        res_bc0 = -theta_0_x + BI * (theta_0 - g_gas(t_0))
        loss_bc0 = torch.mean(res_bc0**2)

        # Right boundary (x = 1): dtheta/dx = 0
        x_1 = torch.ones(n_b, 1, device=device, requires_grad=True)
        t_1 = torch.rand(n_b, 1, device=device)
        theta_1 = model(x_1, t_1)
        theta_1_x = grad(theta_1, x_1)
        loss_bc1 = torch.mean(theta_1_x**2)

        loss = loss_pde + loss_bc0 + loss_bc1
        loss.backward()
        optimizer.step()

        losses.append(loss.item())
        if step % 1000 == 0 or step == 1:
            print(
                f"Step {step:4d}/{STEPS} | "
                f"Loss: {loss.item():.6e} "
                f"(PDE: {loss_pde.item():.3e}, BC0: {loss_bc0.item():.3e}, BC1: {loss_bc1.item():.3e})"
            )

    # Evaluate against finite difference reference
    x_fd, t_fd, theta_fd = solve_fd()

    model.eval()
    with torch.no_grad():
        x_eval = torch.tensor(x_fd, dtype=torch.float32, device=device).unsqueeze(1)
        t_one = torch.ones_like(x_eval)
        theta_pinn_t1 = model(x_eval, t_one).cpu().numpy().squeeze()

    theta_fd_t1 = theta_fd[-1]
    rel_l2 = np.linalg.norm(theta_pinn_t1 - theta_fd_t1) / np.linalg.norm(theta_fd_t1)
    print(f"\nRelative L2 error at t=1.0: {rel_l2 * 100:.4f}%")

    # Plot comparison and loss curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    for t_val in [0.1, 0.3, 0.6, 1.0]:
        idx = int(round(t_val * (len(t_fd) - 1)))
        with torch.no_grad():
            t_tensor = torch.full_like(x_eval, t_val)
            pinn_curve = model(x_eval, t_tensor).cpu().numpy().squeeze()
        (line,) = ax1.plot(x_fd, theta_fd[idx], label=f"t={t_val:.1f} (FD)")
        ax1.plot(x_fd, pinn_curve, "--", color=line.get_color(), label=f"t={t_val:.1f} (PINN)")

    ax1.set_xlabel("x")
    ax1.set_ylabel("theta(x, t)")
    ax1.set_title(f"1D Heat PINN vs FD (t=1 Rel L2: {rel_l2 * 100:.2f}%)")
    ax1.legend(fontsize=8, ncol=2)
    ax1.grid(True, alpha=0.3)

    ax2.semilogy(losses)
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Total Loss")
    ax2.set_title("Training Loss")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("day1.png", dpi=150)
    plt.close()
    print("Saved plot to day1.png")


if __name__ == "__main__":
    train()
