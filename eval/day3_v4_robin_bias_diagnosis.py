"""Read-only Robin boundary bias diagnosis across V4 Seeds 0, 1, 2."""

from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.day2_metrics import compute_errors
from eval.day3_audit_v2_bc_residuals import eval_bc_group
from eval.day3_metrics import load_or_build_eval_ref
from geometry_3d.blade_simple import SPAN_SCALED, compute_boundary_faces_and_normals
from geometry_3d.sampling_3d import sample_boundary_points_3d
from pinn.day3_blade3d import FROZEN_P2_REF, Blade3DHeatPINN
from pinn.day3_blade3d_v2 import sample_3d_stratified_spatial_v2
from pinn.day3_blade3d_v3 import make_spacetime_set_3d_v3, sample_batch_time_torch_v3
from reference.fem3d import EVAL_TIMES
from reference.fem3d_p2 import interp_p2_fast

SEEDS = [0, 1, 2]
T_ROBIN = [0.05, 0.08, 0.09, 0.095, 0.1, 0.105, 0.11, 0.12, 0.15]


def count_boundary_window(zb: np.ndarray, tb: np.ndarray) -> tuple[int, int, int, int]:
    """Count boundary points in 0.08 <= t <= 0.12 split by Root, Tip, Skin."""
    m = (tb >= 0.08) & (tb <= 0.12)
    root_m = zb < 1e-4
    tip_m = zb > (SPAN_SCALED - 1e-4)
    skin_m = ~(root_m | tip_m)
    return int(np.sum(m)), int(np.sum(m & root_m)), int(np.sum(m & tip_m)), int(np.sum(m & skin_m))


def main() -> None:
    device = torch.device("cpu")
    ref = np.load(FROZEN_P2_REF)
    mesh_pts, mesh_tets, bnd_faces = ref["points"], ref["tets"], ref["bnd_faces"]
    _, _, bnd_normals = compute_boundary_faces_and_normals(mesh_pts, mesh_tets)

    face_c = mesh_pts[bnd_faces].mean(axis=1)
    root_mask = (np.abs(face_c[:, 2]) < 1e-6) & (bnd_normals[:, 2] < -0.999)
    tip_mask = (np.abs(face_c[:, 2] - SPAN_SCALED) < 1e-6) & (bnd_normals[:, 2] > 0.999)
    skin_mask = ~(root_mask | tip_mask)

    rng = np.random.default_rng(54321)
    p_root, n_root = sample_boundary_points_3d(mesh_pts, bnd_faces[root_mask], bnd_normals[root_mask], 400, rng)
    p_tip, n_tip = sample_boundary_points_3d(mesh_pts, bnd_faces[tip_mask], bnd_normals[tip_mask], 400, rng)
    p_skin, n_skin = sample_boundary_points_3d(mesh_pts, bnd_faces[skin_mask], bnd_normals[skin_mask], 800, rng)

    # Exact P2 FEM surface temperatures at t=0.1 (only t=0.1,0.3,0.6,1.0 are stored in NPZ)
    fem_surf_t01 = {}
    for fname, bp in [("Root", p_root), ("Tip", p_tip), ("Skin", p_skin)]:
        vals, _, _ = interp_p2_fast(mesh_pts, mesh_tets, bnd_faces, ref["theta_eval"][0:1], bp)
        fem_surf_t01[fname] = float(np.mean(vals[0]))

    models = {}
    for seed in SEEDS:
        m = Blade3DHeatPINN(width=128, depth=5).to(device)
        m.load_state_dict(
            torch.load(f"pinn/checkpoints_day3_v4/day3_v4_seed{seed}_lbfgs.pt", map_location=device, weights_only=True)
        )
        m.eval()
        models[seed] = m

    print("=== 1 & 2. Temporal Robin Residual & Component Analysis (V4 Seeds 0, 1, 2) ===")
    for seed in SEEDS:
        print(f"\n--- Seed {seed} ---")
        for fname, bp, bn in [("Root", p_root, n_root), ("Tip", p_tip, n_tip), ("Skin", p_skin, n_skin)]:
            print(f"  Face: {fname}")
            print("    t     | SignedMean | RMS      | Mean|res| | Max|res| | mean(dn) | Bi(th-g) | PINN_th  | FEM_th   | Diff(P-F)")
            for t_val in T_ROBIN:
                ts = np.full(len(bp), t_val)
                out = eval_bc_group(models[seed], bp, bn, ts, device)
                r = out["res"]
                conv = -out["exp_dn"]  # Bi * (theta - g)
                pinn_m = float(np.mean(out["theta"]))
                if abs(t_val - 0.1) < 1e-9:
                    fem_str = f"{fem_surf_t01[fname]:.5f}"
                    diff_str = f"{pinn_m - fem_surf_t01[fname]:+.5f}"
                else:
                    fem_str = "   N/A "
                    diff_str = "    N/A "
                print(
                    f"    {t_val:5.3f} | {np.mean(r):+10.4f} | {np.sqrt(np.mean(r**2)):8.4f} | "
                    f"{np.mean(np.abs(r)):9.4f} | {np.max(np.abs(r)):8.4f} | "
                    f"{np.mean(out['dn']):+8.4f} | {np.mean(conv):+8.4f} | {pinn_m:8.5f} | "
                    f"{fem_str} | {diff_str}"
                )

    print("\n=== 3. Exact V4 Boundary Training Point Counts in 0.08 <= t <= 0.12 ===")
    for seed in SEEDS:
        torch.manual_seed(seed)
        np.random.seed(seed)
        adam_pool = sample_3d_stratified_spatial_v2(
            mesh_pts, mesh_tets, bnd_faces, bnd_normals, 40000, 8000, seed=1000 + seed
        )
        lb = make_spacetime_set_3d_v3(
            mesh_pts, mesh_tets, bnd_faces, bnd_normals, 15000, 2500, seed=2000 + seed, device=device
        )
        # Replay exact RNG consumption of V4 model init + Adam loop
        _ = Blade3DHeatPINN(width=128, depth=5)
        zb_pool = adam_pool["boundary"][:, 2]
        tot_a = root_a = tip_a = skin_a = 0
        for _ in range(4000):
            _ = torch.randint(0, 40000, (2000,))
            idx_b = torch.randint(0, 8000, (500,)).numpy()
            _ = sample_batch_time_torch_v3(2000, device)
            tb = sample_batch_time_torch_v3(500, device).numpy().squeeze()
            t_c, r_c, ti_c, s_c = count_boundary_window(zb_pool[idx_b], tb)
            tot_a += t_c
            root_a += r_c
            tip_a += ti_c
            skin_a += s_c

        t_l, r_l, ti_l, s_l = count_boundary_window(
            lb["z_b"].numpy().squeeze(), lb["t_b"].numpy().squeeze()
        )
        print(
            f"  Seed {seed} | Adam (2,000,000 draws): total={tot_a} (Root={root_a}, Tip={tip_a}, Skin={skin_a}) | "
            f"L-BFGS (2,500 fixed): total={t_l} (Root={r_l}, Tip={ti_l}, Skin={s_l})"
        )

    print("\n=== 4. Global FEM Relative L2 Error (%) ===")
    eval_pts, theta_ref = load_or_build_eval_ref()
    x_t = torch.tensor(eval_pts[:, 0:1], dtype=torch.float32)
    y_t = torch.tensor(eval_pts[:, 1:2], dtype=torch.float32)
    z_t = torch.tensor(eval_pts[:, 2:3], dtype=torch.float32)
    for seed in SEEDS:
        errs = []
        with torch.no_grad():
            for k, t_val in enumerate(EVAL_TIMES):
                p = models[seed](x_t, y_t, z_t, torch.full_like(x_t, t_val)).numpy().squeeze()
                errs.append(f"t={t_val:.1f}: {compute_errors(p, theta_ref[k])[0]:.2f}%")
        print(f"  Seed {seed}: " + " | ".join(errs))


if __name__ == "__main__":
    main()
