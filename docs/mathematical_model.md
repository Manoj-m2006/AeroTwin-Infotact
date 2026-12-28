# Mathematical Model & Physical Assumptions

## 1. Governing Heat Conduction Equation

For a solid turbine blade with constant isotropic thermal conductivity $k$ ($\text{W}/(\text{m}\cdot\text{K})$), density $\rho$ ($\text{kg}/\text{m}^3$), and specific heat capacity $c_p$ ($\text{J}/(\text{kg}\cdot\text{K})$) with no internal heat generation ($Q = 0$):

$$\rho c_p \frac{\partial T}{\partial t} = \nabla \cdot (k \nabla T)$$

$$\frac{\partial T}{\partial t} = \alpha \nabla^2 T, \qquad \alpha = \frac{k}{\rho c_p} \quad [\text{m}^2/\text{s}]$$

where $T(\mathbf{x}, t)$ is temperature in Kelvin ($\text{K}$) or Celsius ($^\circ\text{C}$, equivalent for temperature differences $\Delta T$).

## 2. Dimensionless 1D Formulation (Work Packages 2–3)

For the 1D slab $x^* \in [0, 1]$, $t^* \in [0, 1]$ with characteristic length $L$ and characteristic time $t_{\text{ref}}$:

- **Dimensionless temperature:** $\theta(x^*, t^*) = \frac{T - T_0}{T_{\text{gas,max}} - T_0} \in [0, 1]$
- **Fourier number:** $\text{Fo} = \frac{\alpha t_{\text{ref}}}{L^2} = 0.1$
- **Biot number:** $\text{Bi} = \frac{h L}{k} = 2.5$

Governing PDE:
$$\frac{\partial \theta}{\partial t^*} = \text{Fo} \frac{\partial^2 \theta}{\partial (x^*)^2}, \qquad x^* \in (0, 1), \; t^* \in (0, 1]$$

Initial & Boundary Conditions:
- **IC:** $\theta(x^*, 0) = 0$ (enforced hard via $\theta(x^*, t^*) = t^* \cdot \mathcal{N}_\theta(x^*, t^*)$)
- **Left BC ($x^* = 0$, convective Robin):** $-\frac{\partial \theta}{\partial x^*} + \text{Bi}\,(\theta - g(t^*)) = 0$, where $g(t^*) = \min(t^* / 0.1, 1.0)$ represents the hot-gas temperature ramp until $t^* = 0.1$.
- **Right BC ($x^* = 1$, insulated Neumann):** $\frac{\partial \theta}{\partial x^*} = 0$.

## 3. Dimensional 2D & 3D Formulations (Work Packages 4–9)

For 2D airfoil and 3D blade domains in physical coordinates $(x, y, z)$ in meters ($\text{m}$) and time $t \in [0, t_{\max}]$ in seconds ($\text{s}$), we use representative nickel-based superalloy (Inconel 718-like) constant properties:
- Thermal conductivity: $k = 11.4\ \text{W}/(\text{m}\cdot\text{K})$
- Density: $\rho = 8190\ \text{kg}/\text{m}^3$
- Specific heat: $c_p = 435\ \text{J}/(\text{kg}\cdot\text{K})$
- Thermal diffusivity: $\alpha = \frac{k}{\rho c_p} \approx 3.20 \times 10^{-6}\ \text{m}^2/\text{s}$

Boundary conditions:
- **Outer airfoil/blade surface ($\Gamma_{\text{ext}}$):** Convective Robin BC $-k \frac{\partial T}{\partial n} = h\,(T - T_{\text{gas}}(t))$, with $T_0 = 300\ ^\circ\text{C}$ ($573.15\ \text{K}$) and ramped gas temperature $T_{\text{gas}}(t) = T_0 + (T_{\text{gas,max}} - T_0)\min(t / t_{\text{ramp}}, 1.0)$.
- **Blade root / internal cooling ($z = 0$ or internal channel, where applicable):** Specified convective or Dirichlet/Neumann condition as documented per case.

> **Note:** In neural network training on dimensional coordinates, inputs $(x, y, z, t)$ are normalized to $[0, 1]$ or $[-1, 1]$ internally while PDE derivatives are scaled by the exact chain rule $\frac{\partial}{\partial x} = \frac{1}{L_x}\frac{\partial}{\partial \tilde{x}}$ to preserve dimensional consistency.
