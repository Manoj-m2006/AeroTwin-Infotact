"""2D NACA 4-digit airfoil geometry generator with outward normals and domain sampling."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def naca0012_half_thickness(x_norm: np.ndarray, thickness: float = 0.12, closed_te: bool = True) -> np.ndarray:
    """Compute NACA 00xx half-thickness y_t/c for normalized chord coordinate x/c in [0, 1]."""
    x_c = np.clip(np.asarray(x_norm, dtype=np.float64), 0.0, 1.0)
    a4 = -0.1036 if closed_te else -0.1015
    return 5.0 * thickness * (
        0.2969 * np.sqrt(x_c)
        - 0.1260 * x_c
        - 0.3516 * (x_c**2)
        + 0.2843 * (x_c**3)
        + a4 * (x_c**4)
    )


def generate_naca0012_boundary(
    chord: float = 0.08,
    n_per_surface: int = 200,
    thickness: float = 0.12,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate closed NACA 0012 boundary points (M, 2) in meters and outward unit normals (M, 2).

    Points are ordered counter-clockwise starting from trailing edge -> upper surface ->
    leading edge -> lower surface -> trailing edge (excluding duplicate TE).
    """
    beta = np.linspace(0.0, np.pi, n_per_surface, dtype=np.float64)
    # Cosine spacing clusters points near leading edge (x=0) and trailing edge (x=c)
    x_norm = 0.5 * (1.0 - np.cos(beta))
    yt_norm = naca0012_half_thickness(x_norm, thickness=thickness, closed_te=True)

    # Upper surface from TE (x=c) to LE (x=0)
    x_up = x_norm[::-1] * chord
    y_up = yt_norm[::-1] * chord

    # Lower surface from LE (skipping LE duplicate) to TE (skipping TE duplicate)
    x_lo = x_norm[1:-1] * chord
    y_lo = -yt_norm[1:-1] * chord

    x_b = np.concatenate([x_up, x_lo])
    y_b = np.concatenate([y_up, y_lo])
    boundary = np.column_stack([x_b, y_b])

    # Compute outward normals from counter-clockwise tangent: for CCW loop, outward normal is (ty, -tx)
    prev_pts = np.roll(boundary, 1, axis=0)
    next_pts = np.roll(boundary, -1, axis=0)
    tangent = next_pts - prev_pts
    normals = np.column_stack([tangent[:, 1], -tangent[:, 0]])
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(norms, 1e-15)

    return boundary, normals


def sample_airfoil_interior(
    boundary: np.ndarray,
    n_points: int,
    seed: int = 42,
) -> np.ndarray:
    """Rejection-sample interior points inside the closed airfoil polygon."""
    rng = np.random.default_rng(seed)
    poly_path = MplPath(boundary)

    xmin, ymin = boundary.min(axis=0)
    xmax, ymax = boundary.max(axis=0)

    collected: list[np.ndarray] = []
    total = 0
    batch_size = max(n_points * 2, 1000)

    while total < n_points:
        cand_x = rng.uniform(xmin, xmax, size=batch_size)
        cand_y = rng.uniform(ymin, ymax, size=batch_size)
        candidates = np.column_stack([cand_x, cand_y])
        mask = poly_path.contains_points(candidates)
        inside = candidates[mask]
        if len(inside) > 0:
            collected.append(inside)
            total += len(inside)

    return np.vstack(collected)[:n_points]


def build_and_save_2d_airfoil(
    chord: float = 0.08,
    n_per_surface: int = 200,
    n_interior: int = 4000,
    seed: int = 42,
) -> Path:
    """Generate, save, and plot the 2D NACA 0012 airfoil domain."""
    boundary, normals = generate_naca0012_boundary(chord=chord, n_per_surface=n_per_surface)
    interior = sample_airfoil_interior(boundary, n_points=n_interior, seed=seed)

    geom_dir = ROOT_DIR / "data" / "geometry"
    geom_dir.mkdir(parents=True, exist_ok=True)
    npz_path = geom_dir / "naca0012_2d.npz"
    np.savez(
        npz_path,
        chord=np.array([chord], dtype=np.float64),
        boundary=boundary,
        normals=normals,
        interior=interior,
    )

    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.scatter(interior[::4, 0] * 1000.0, interior[::4, 1] * 1000.0, s=4, alpha=0.45, label="Interior points")
    closed_b = np.vstack([boundary, boundary[0]])
    ax.plot(closed_b[:, 0] * 1000.0, closed_b[:, 1] * 1000.0, "k-", lw=1.8, label="NACA 0012 boundary")
    step = max(len(boundary) // 24, 1)
    ax.quiver(
        boundary[::step, 0] * 1000.0,
        boundary[::step, 1] * 1000.0,
        normals[::step, 0],
        normals[::step, 1],
        color="crimson",
        scale=18,
        width=0.003,
        label="Outward normals",
    )
    ax.set_aspect("equal")
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_title(f"2D NACA 0012 Airfoil Domain (c = {chord * 1000:.0f} mm)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(geom_dir / "naca0012_2d.png", dpi=150)
    plt.close()

    return npz_path


if __name__ == "__main__":
    out_path = build_and_save_2d_airfoil()
    print(f"Saved 2D airfoil geometry to {out_path}")
