"""2D NACA 0012 transient heat conduction FEM reference solver using Gmsh + scikit-fem."""

from __future__ import annotations

from pathlib import Path
import sys

import gmsh
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from skfem import Basis, ElementTriP1, FacetBasis, MeshTri
from skfem.helpers import dot, grad as fem_grad
from skfem import BilinearForm, LinearForm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from geometry.airfoil2d import generate_naca0012_boundary


def build_naca0012_mesh_2d(
    chord: float = 0.08,
    mesh_size: float = 0.0018,
    msh_path: Path | None = None,
) -> MeshTri:
    """Generate a 2D triangular finite-element mesh of a NACA 0012 airfoil via Gmsh."""
    boundary, _ = generate_naca0012_boundary(chord=chord, n_per_surface=160)

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.model.add("naca0012_2d")
        pt_tags = [
            gmsh.model.geo.addPoint(float(x), float(y), 0.0, mesh_size)
            for x, y in boundary
        ]
        line_tags = [
            gmsh.model.geo.addLine(pt_tags[i], pt_tags[(i + 1) % len(pt_tags)])
            for i in range(len(pt_tags))
        ]
        loop_tag = gmsh.model.geo.addCurveLoop(line_tags)
        surf_tag = gmsh.model.geo.addPlaneSurface([loop_tag])
        gmsh.model.geo.synchronize()

        gmsh.model.addPhysicalGroup(1, line_tags, name="airfoil_wall")
        gmsh.model.addPhysicalGroup(2, [surf_tag], name="airfoil_domain")
        gmsh.model.mesh.generate(2)

        if msh_path is not None:
            msh_path.parent.mkdir(parents=True, exist_ok=True)
            gmsh.write(str(msh_path))

        node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
        coords = np.asarray(node_coords, dtype=np.float64).reshape(-1, 3)[:, :2]
        tag_to_idx = {int(t): idx for idx, t in enumerate(node_tags)}

        elem_types, _, elem_node_tags = gmsh.model.mesh.getElements(dim=2)
        tri_idx = list(elem_types).index(2)  # 2 = 3-node triangle
        tri_nodes = np.asarray(elem_node_tags[tri_idx], dtype=np.int64).reshape(-1, 3)
        tris = np.vectorize(tag_to_idx.__getitem__)(tri_nodes)

        # Build scikit-fem MeshTri (expects shape (2, n_nodes) and (3, n_tris))
        mesh = MeshTri(coords.T, tris.T)
        return mesh
    finally:
        gmsh.finalize()


def solve_heat2d_fem(
    chord: float = 0.08,
    mesh_size: float = 0.0018,
    k: float = 11.4,
    rho: float = 8190.0,
    cp: float = 435.0,
    h: float = 450.0,
    t0_c: float = 300.0,
    t_gas_max_c: float = 900.0,
    t_ramp_s: float = 2.0,
    t_max_s: float = 20.0,
    nt: int = 200,
) -> dict[str, np.ndarray]:
    """Solve 2D transient heat conduction on NACA 0012 using Backward Euler FEM.

    Governing PDE: rho * cp * dT/dt = k * laplacian(T)
    BC on airfoil surface: -k * dT/dn = h * (T - T_gas(t))
    IC: T(x, y, 0) = t0_c
    """
    mesh = build_naca0012_mesh_2d(chord=chord, mesh_size=mesh_size)
    basis = Basis(mesh, ElementTriP1())
    fbasis = FacetBasis(mesh, ElementTriP1())

    @BilinearForm
    def mass_form(u, v, _):
        return (rho * cp) * u * v

    @BilinearForm
    def stiffness_form(u, v, _):
        return k * dot(fem_grad(u), fem_grad(v))

    @BilinearForm
    def robin_lhs_form(u, v, _):
        return h * u * v

    @LinearForm
    def boundary_unit_form(v, _):
        return h * v

    M = mass_form.assemble(basis)
    K = stiffness_form.assemble(basis)
    R = robin_lhs_form.assemble(fbasis)
    b_unit = boundary_unit_form.assemble(fbasis)

    dt = t_max_s / nt
    times = np.linspace(0.0, t_max_s, nt + 1, dtype=np.float64)

    # Backward Euler: (M + dt * (K + R)) * T^{n+1} = M * T^n + dt * T_gas(t^{n+1}) * b_unit
    A_mat = (M + dt * (K + R)).tocsc()
    solve_A = spla.factorized(A_mat)

    n_nodes = mesh.p.shape[1]
    T_hist = np.zeros((nt + 1, n_nodes), dtype=np.float64)
    T_curr = np.full(n_nodes, t0_c, dtype=np.float64)
    T_hist[0] = T_curr

    for n in range(nt):
        t_next = float(times[n + 1])
        ramp = min(t_next / t_ramp_s, 1.0)
        t_gas = t0_c + (t_gas_max_c - t0_c) * ramp
        rhs = M @ T_curr + dt * t_gas * b_unit
        T_curr = solve_A(rhs)
        T_hist[n + 1] = T_curr

    return {
        "nodes_xy": mesh.p.T.copy(),          # (N, 2) in meters
        "triangles": mesh.t.T.copy(),         # (M, 3) node indices
        "times_s": times,                     # (nt+1,) in seconds
        "temp_c": T_hist,                     # (nt+1, N) in Celsius
    }


if __name__ == "__main__":
    ref = solve_heat2d_fem()
    out_dir = ROOT_DIR / "data" / "reference"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "heat2d_fem_ref.npz"
    np.savez(out_path, **ref)
    print(
        f"2D FEM solved: {ref['nodes_xy'].shape[0]} nodes, "
        f"{ref['triangles'].shape[0]} tris, "
        f"T(t=20s) min={ref['temp_c'][-1].min():.2f}C max={ref['temp_c'][-1].max():.2f}C"
    )
