"""3D transient heat-transfer FEM reference solver and synthetic sensor generator."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse.linalg as spla
from skfem import Basis, BilinearForm, ElementTetP1, FacetBasis, LinearForm, MeshTet
from skfem.helpers import dot, grad as fem_grad
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from reference.materials import Inconel718Material


def extract_boundary_facets(mesh: MeshTet) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract boundary triangle vertex indices, outward unit normals, and root/gas mask."""
    bfacets = mesh.boundary_facets()
    tri_nodes = mesh.facets[:, bfacets].T  # (F, 3)
    # Use facet-to-tetrahedron mapping to orient normals outward
    t_idx = mesh.f2t[0, bfacets]
    tet_nodes = mesh.t[:, t_idx]  # (4, F)
    tet_centers = mesh.p[:, tet_nodes].mean(axis=1).T  # (F, 3)

    p0 = mesh.p[:, tri_nodes[:, 0]].T
    p1 = mesh.p[:, tri_nodes[:, 1]].T
    p2 = mesh.p[:, tri_nodes[:, 2]].T
    tri_centers = (p0 + p1 + p2) / 3.0

    normals = np.cross(p1 - p0, p2 - p0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(norms, 1e-15)

    # Flip if pointing inward toward tet center
    inward = np.sum(normals * (tri_centers - tet_centers), axis=1) < 0.0
    normals[inward] *= -1.0

    is_root = np.abs(tri_centers[:, 2]) < 1e-5
    return tri_nodes, normals, is_root


def solve_heat3d_fem(cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """Solve 3D transient heat conduction on blade.msh via Backward Euler FEM."""
    msh_path = ROOT_DIR / cfg["geometry"]["mesh_path"]
    if not msh_path.exists():
        raise FileNotFoundError(f"3D mesh not found: {msh_path}")

    mesh = MeshTet.load_gmsh(str(msh_path))
    basis = Basis(mesh, ElementTetP1())

    # Separate boundary facets into root (z=0) and gas-exposed surfaces
    bfacets = mesh.boundary_facets()
    facet_centers = mesh.p[:, mesh.facets[:, bfacets]].mean(axis=1).T
    root_facets = bfacets[np.abs(facet_centers[:, 2]) < 1e-5]
    gas_facets = bfacets[np.abs(facet_centers[:, 2]) >= 1e-5]

    fbasis_root = FacetBasis(mesh, ElementTetP1(), facets=root_facets)
    fbasis_gas = FacetBasis(mesh, ElementTetP1(), facets=gas_facets)

    mat_cfg = cfg["material"]
    mat = Inconel718Material(
        k_ref=float(mat_cfg["k_w_mk"]),
        rho=float(mat_cfg["rho_kg_m3"]),
        cp_ref=float(mat_cfg["cp_j_kgk"]),
        dk_dt=float(mat_cfg.get("dk_dt", 0.0)),
        dcp_dt=float(mat_cfg.get("dcp_dt", 0.0)),
        t_ref_c=float(mat_cfg.get("t_ref_c", 25.0)),
        mode=str(mat_cfg.get("mode", "constant")),
    )
    k = mat.k_ref
    rho = mat.rho
    cp = mat.cp_ref
    h_gas = float(cfg["physics"]["h_gas_w_m2k"])
    h_root = float(cfg["physics"]["h_root_w_m2k"])
    t0_c = float(cfg["physics"]["t0_c"])
    t_cool_c = float(cfg["physics"]["t_coolant_c"])
    t_gas_max_c = float(cfg["physics"]["t_gas_max_c"])
    t_ramp_s = float(cfg["physics"]["t_ramp_s"])
    t_max_s = float(cfg["physics"]["t_max_s"])
    nt = int(cfg["fem_reference"]["nt"])

    @BilinearForm
    def mass_form(u, v, w):
        return w["rho_cp"] * u * v

    @BilinearForm
    def stiffness_form(u, v, w):
        return w["k_val"] * dot(fem_grad(u), fem_grad(v))

    @BilinearForm
    def robin_gas_lhs(u, v, _):
        return h_gas * u * v

    @BilinearForm
    def robin_root_lhs(u, v, _):
        return h_root * u * v

    @LinearForm
    def unit_gas_rhs(v, _):
        return h_gas * v

    @LinearForm
    def unit_root_rhs(v, _):
        return h_root * v

    R_gas = robin_gas_lhs.assemble(fbasis_gas)
    R_root = robin_root_lhs.assemble(fbasis_root)
    b_gas = unit_gas_rhs.assemble(fbasis_gas)
    b_root = unit_root_rhs.assemble(fbasis_root)

    dt = t_max_s / nt
    times_s = np.linspace(0.0, t_max_s, nt + 1, dtype=np.float64)

    n_nodes = mesh.p.shape[1]
    temp_c = np.zeros((nt + 1, n_nodes), dtype=np.float64)
    T_curr = np.full(n_nodes, t0_c, dtype=np.float64)
    temp_c[0] = T_curr

    if mat.mode == "constant":
        M = mass_form.assemble(basis, rho_cp=rho * cp)
        K = stiffness_form.assemble(basis, k_val=k)
        A_mat = (M + dt * (K + R_gas + R_root)).tocsc()
        solve_A = spla.factorized(A_mat)
        for n in range(nt):
            t_next = float(times_s[n + 1])
            ramp = min(t_next / t_ramp_s, 1.0)
            t_gas = t0_c + (t_gas_max_c - t0_c) * ramp
            rhs = M @ T_curr + dt * (t_gas * b_gas + t_cool_c * b_root)
            T_curr = solve_A(rhs)
            temp_c[n + 1] = T_curr
    else:
        for n in range(nt):
            t_next = float(times_s[n + 1])
            ramp = min(t_next / t_ramp_s, 1.0)
            t_gas = t0_c + (t_gas_max_c - t0_c) * ramp
            T_qp = basis.interpolate(T_curr)
            M = mass_form.assemble(basis, rho_cp=rho * mat.cp_numpy(T_qp))
            K = stiffness_form.assemble(basis, k_val=mat.k_numpy(T_qp))
            A_mat = (M + dt * (K + R_gas + R_root)).tocsc()
            rhs = M @ T_curr + dt * (t_gas * b_gas + t_cool_c * b_root)
            T_curr = spla.spsolve(A_mat, rhs)
            temp_c[n + 1] = T_curr

    surface_tris, surface_normals, is_root_tri = extract_boundary_facets(mesh)

    return {
        "nodes_xyz": mesh.p.T.copy(),
        "tetrahedra": mesh.t.T.copy(),
        "surface_tris": surface_tris,
        "surface_normals": surface_normals,
        "is_root_tri": is_root_tri,
        "times_s": times_s,
        "temp_c": temp_c,
        "is_simulated": np.array([True]),
    }


def generate_synthetic_sensors(
    fem_data: dict[str, np.ndarray],
    n_sensors: int = 12,
    noise_std_c: float = 1.5,
    seed: int = 42,
) -> pd.DataFrame:
    """Sample simulated thermocouple readings from 3D FEM reference with controlled noise."""
    rng = np.random.default_rng(seed)
    nodes = fem_data["nodes_xyz"]
    times_s = fem_data["times_s"]
    temp_c = fem_data["temp_c"]

    # Select deterministic surface nodes distributed across span z
    surface_node_ids = np.unique(fem_data["surface_tris"].ravel())
    surf_coords = nodes[surface_node_ids]
    order = np.argsort(surf_coords[:, 2] + 0.3 * surf_coords[:, 0])
    chosen_pos = np.linspace(0, len(order) - 1, n_sensors, dtype=int)
    sensor_node_ids = surface_node_ids[order[chosen_pos]]

    # Assign splits: 8 train, 2 val, 2 test
    splits = ["train"] * 8 + ["val"] * 2 + ["test"] * 2
    rng.shuffle(splits)

    # Sample every 10th time step (0s, 2s, ..., 20s)
    time_indices = np.linspace(0, len(times_s) - 1, 11, dtype=int)

    rows = []
    for s_idx, node_id in enumerate(sensor_node_ids):
        sid = f"S{s_idx + 1:02d}"
        x_m, y_m, z_m = nodes[node_id]
        split = splits[s_idx]
        for t_idx in time_indices:
            clean_t = float(temp_c[t_idx, node_id])
            noisy_t = clean_t + (float(rng.normal(0.0, noise_std_c)) if t_idx > 0 else 0.0)
            rows.append(
                {
                    "sensor_id": sid,
                    "x_m": round(float(x_m), 6),
                    "y_m": round(float(y_m), 6),
                    "z_m": round(float(z_m), 6),
                    "time_s": round(float(times_s[t_idx]), 3),
                    "temp_C": round(noisy_t, 3),
                    "split": split,
                }
            )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Solve 3D blade FEM reference and export case_001.npz + sensors.csv.")
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "configs" / "heat3d.yaml")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    fem_data = solve_heat3d_fem(cfg)
    out_rel = cfg.get("fem_reference", {}).get("output_npz", "data/reference/case_001.npz")
    npz_path = ROOT_DIR / out_rel
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npz_path, **fem_data)

    if "sensors" in cfg:
        sensors_df = generate_synthetic_sensors(
            fem_data,
            n_sensors=int(cfg["sensors"]["n_sensors"]),
            noise_std_c=float(cfg["sensors"]["noise_std_c"]),
            seed=int(cfg["sensors"]["seed"]),
        )
        sensors_dir = ROOT_DIR / "data" / "sensors"
        sensors_dir.mkdir(parents=True, exist_ok=True)
        csv_path = sensors_dir / "sensors.csv"
        sensors_df.to_csv(csv_path, index=False)
        print(f"Simulated sensors saved -> {csv_path} ({len(sensors_df)} rows)")

    print(
        f"3D FEM solved -> {npz_path} ({fem_data['nodes_xyz'].shape[0]} nodes, "
        f"T(t=20s) min={fem_data['temp_c'][-1].min():.2f}C max={fem_data['temp_c'][-1].max():.2f}C)"
    )


if __name__ == "__main__":
    main()
