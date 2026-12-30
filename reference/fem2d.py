"""Phase 2: 2D transient heat FEM reference solver (scikit-fem, backward Euler)."""

from pathlib import Path
import sys
from typing import Callable

import matplotlib.tri as mtri
import numpy as np
from scipy.sparse.linalg import splu
from skfem import Basis, BilinearForm, ElementTriP1, FacetBasis, LinearForm, MeshTri
from skfem.helpers import dot, grad

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geometry.airfoil import build_airfoil_mesh
from geometry.sampling import points_inside_airfoil

FO = 0.0163
BI = 2.5
EVAL_TIMES = [0.1, 0.3, 0.6, 1.0]


def g_gas_default(t: float) -> float:
    """Scaled gas temperature ramp g(t) = min(t / 0.1, 1.0)."""
    return min(t / 0.1, 1.0)


def solve_fem2d(
    points: np.ndarray,
    triangles: np.ndarray,
    nt: int = 400,
    fo: float = FO,
    bi: float = BI,
    g_func: Callable[[float], float] = g_gas_default,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve 2D transient heat equation on a triangular mesh using backward Euler.

    Weak form:
        int(theta_t * v) + Fo * int(grad(theta) . grad(v))
        + Fo * Bi * int_bnd((theta - g(t)) * v) = 0
    """
    mesh = MeshTri(points.T, triangles.T)
    basis = Basis(mesh, ElementTriP1())
    fbasis = FacetBasis(mesh, ElementTriP1())

    mass = BilinearForm(lambda u, v, w: u * v).assemble(basis)
    stiff = BilinearForm(lambda u, v, w: dot(grad(u), grad(v))).assemble(basis)
    bnd_mass = BilinearForm(lambda u, v, w: u * v).assemble(fbasis)
    bnd_vec = LinearForm(lambda v, w: v).assemble(fbasis)

    times = np.linspace(0.0, 1.0, nt + 1)
    dt = times[1] - times[0]

    lhs = (mass + dt * fo * stiff + dt * fo * bi * bnd_mass).tocsc()
    lu = splu(lhs)
    rhs_scale = dt * fo * bi

    theta_hist = np.zeros((nt + 1, len(points)), dtype=np.float64)
    theta = np.zeros(len(points), dtype=np.float64)

    for n in range(nt):
        g_next = float(g_func(float(times[n + 1])))
        rhs = mass @ theta + rhs_scale * g_next * bnd_vec
        theta = lu.solve(rhs)
        theta_hist[n + 1] = theta

    return times, theta_hist


def make_common_eval_points(n_pts: int = 1000, seed: int = 999) -> np.ndarray:
    """Create fixed interior points well inside the airfoil for convergence checks."""
    rng = np.random.default_rng(seed)
    collected = []
    remaining = n_pts
    # Bounding box of NACA 2412: x in [0, 1], y in [-0.06, 0.08]
    while remaining > 0:
        cand = np.column_stack(
            [rng.uniform(0.01, 0.96, remaining * 4), rng.uniform(-0.06, 0.08, remaining * 4)]
        )
        # Check point and 4 small offsets so points stay away from secant edges
        eps = 0.003
        ok = (
            points_inside_airfoil(cand)
            & points_inside_airfoil(cand + np.array([eps, 0.0]))
            & points_inside_airfoil(cand - np.array([eps, 0.0]))
            & points_inside_airfoil(cand + np.array([0.0, eps]))
            & points_inside_airfoil(cand - np.array([0.0, eps]))
        )
        valid = cand[ok]
        if len(valid) > 0:
            take = valid[:remaining]
            collected.append(take)
            remaining -= len(take)
    return np.vstack(collected)


def interpolate_at_times(
    points: np.ndarray,
    triangles: np.ndarray,
    times: np.ndarray,
    theta_hist: np.ndarray,
    eval_points: np.ndarray,
    eval_times: list[float],
) -> np.ndarray:
    """Interpolate FEM solution onto common points at eval_times."""
    triang = mtri.Triangulation(points[:, 0], points[:, 1], triangles)
    out = np.zeros((len(eval_times), len(eval_points)), dtype=np.float64)
    for i, t_val in enumerate(eval_times):
        idx = int(round(t_val * (len(times) - 1)))
        interp = mtri.LinearTriInterpolator(triang, theta_hist[idx])
        vals = interp(eval_points[:, 0], eval_points[:, 1])
        if np.any(np.ma.getmaskarray(vals)):
            raise RuntimeError(f"NaN/masked values during interpolation at t={t_val}")
        out[i] = np.asarray(vals, dtype=np.float64)
    return out


def rel_l2_percent(a: np.ndarray, b: np.ndarray) -> float:
    """Compute relative L2 difference (%) between two arrays."""
    return float(np.linalg.norm(a - b) / np.linalg.norm(b) * 100.0)


def run_convergence_and_save() -> None:
    """Run 3-mesh x 3-timestep convergence study and save finest FEM reference."""
    lc_list = [0.04, 0.02, 0.01]
    nt_list = [100, 200, 400]
    eval_pts = make_common_eval_points(n_pts=1000, seed=999)

    # 1. Mesh convergence at finest time step (nt = 400)
    print("=== Mesh Convergence (at nt = 400) ===")
    mesh_solutions = []
    finest_points = finest_tris = finest_times = finest_theta = None

    for lc in lc_list:
        pts, tris = build_airfoil_mesh(lc=lc, msh_path=None)
        times, theta_hist = solve_fem2d(pts, tris, nt=nt_list[-1])
        vals = interpolate_at_times(pts, tris, times, theta_hist, eval_pts, EVAL_TIMES)
        mesh_solutions.append((lc, len(pts), len(tris), vals))
        print(f"  lc={lc:.3f} | nodes={len(pts):4d} | tris={len(tris):4d}")
        if lc == lc_list[-1]:
            finest_points, finest_tris = pts, tris

    for i in range(1, len(mesh_solutions)):
        lc_prev, _, _, v_prev = mesh_solutions[i - 1]
        lc_curr, _, _, v_curr = mesh_solutions[i]
        diff_all = rel_l2_percent(v_prev, v_curr)
        diff_t1 = rel_l2_percent(v_prev[-1], v_curr[-1])
        print(
            f"  lc {lc_prev:.3f} -> {lc_curr:.3f}: "
            f"Rel L2 (all eval times) = {diff_all:.4f}% | (t=1.0) = {diff_t1:.4f}%"
        )

    # 2. Time-step convergence on finest mesh (lc = 0.01)
    print(f"\n=== Time-Step Convergence (at lc = {lc_list[-1]:.3f}) ===")
    dt_solutions = []
    for nt in nt_list:
        times, theta_hist = solve_fem2d(finest_points, finest_tris, nt=nt)
        vals = interpolate_at_times(
            finest_points, finest_tris, times, theta_hist, eval_pts, EVAL_TIMES
        )
        dt_solutions.append((nt, 1.0 / nt, vals))
        print(f"  nt={nt:3d} (dt={1.0/nt:.4f})")
        if nt == nt_list[-1]:
            finest_times, finest_theta = times, theta_hist

    for i in range(1, len(dt_solutions)):
        nt_prev, _, v_prev = dt_solutions[i - 1]
        nt_curr, _, v_curr = dt_solutions[i]
        diff_all = rel_l2_percent(v_prev, v_curr)
        diff_t1 = rel_l2_percent(v_prev[-1], v_curr[-1])
        print(
            f"  nt {nt_prev:3d} -> {nt_curr:3d}: "
            f"Rel L2 (all eval times) = {diff_all:.4f}% | (t=1.0) = {diff_t1:.4f}%"
        )

    out_path = Path("data/reference/fem_naca2412.npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        points=finest_points,
        triangles=finest_tris,
        times=finest_times,
        theta=finest_theta,
        fo=np.float64(FO),
        bi=np.float64(BI),
    )
    print(
        f"\nSaved finest FEM reference to {out_path} "
        f"(nodes={len(finest_points)}, tris={len(finest_tris)}, times={len(finest_times)})"
    )


if __name__ == "__main__":
    run_convergence_and_save()
