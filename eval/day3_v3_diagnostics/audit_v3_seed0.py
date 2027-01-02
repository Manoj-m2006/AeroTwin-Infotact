"""Read-only V3 Seed 0 comprehensive diagnostic audit (Sections 7.A-7.G)."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from eval.day2_metrics import compute_errors
from eval.day3_audit_v2_bc_residuals import eval_bc_group
from eval.day3_metrics import load_or_build_eval_ref
from geometry_3d.blade_simple import SPAN_SCALED, compute_boundary_faces_and_normals
from geometry_3d.sampling_3d import points_inside_blade_3d, sample_boundary_points_3d
from pinn.day3_blade3d import FROZEN_P2_REF, Blade3DHeatPINN, grad
from reference.fem3d import EVAL_TIMES
from reference.fem3d_diagnose_quality import tet_grad_norm

OUT_DIR = Path("eval/day3_v3_diagnostics")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    v3_ckpt = Path("pinn/checkpoints_day3_v3/day3_v3_seed0_lbfgs.pt")
    model = Blade3DHeatPINN(width=64, depth=4).to(device)
    model.load_state_dict(torch.load(v3_ckpt, map_location=device, weights_only=True))
    model.eval()

    eval_pts, theta_ref = load_or_build_eval_ref()
    ref_full = np.load(FROZEN_P2_REF)
    mesh_pts, mesh_tets, bnd_faces = ref_full["points"], ref_full["tets"], ref_full["bnd_faces"]
    _, _, bnd_normals = compute_boundary_faces_and_normals(mesh_pts, mesh_tets)

    bnd_centroids = mesh_pts[bnd_faces].mean(axis=1)
    depths, _ = cKDTree(bnd_centroids).query(eval_pts)
    x, z = eval_pts[:, 0], eval_pts[:, 2]

    regions = [
        ("LE       (x<=0.15)  ", x <= 0.15),
        ("Mid      (0.15..0.85)", (x > 0.15) & (x < 0.85)),
        ("TE       (x>=0.85)  ", x >= 0.85),
        ("Root Cap (z<=0.05)  ", z <= 0.05),
        ("Tip Cap  (z>=1.95)  ", z >= 1.95),
        ("Mid-span            ", (z > 0.05) & (z < 1.95)),
    ]
    depth_bands = [
        ("d <= 0.020          ", depths <= 0.020),
        ("0.020 < d <= 0.045  ", (depths > 0.020) & (depths <= 0.045)),
        ("d > 0.045           ", depths > 0.045),
    ]

    # Predict & compute gradients at all 4 times
    x_t = torch.tensor(eval_pts[:, 0:1], dtype=torch.float32, device=device, requires_grad=True)
    y_t = torch.tensor(eval_pts[:, 1:2], dtype=torch.float32, device=device, requires_grad=True)
    z_t = torch.tensor(eval_pts[:, 2:3], dtype=torch.float32, device=device, requires_grad=True)

    preds = np.zeros((4, len(eval_pts)), dtype=np.float64)
    pinn_grads = np.zeros((4, len(eval_pts)), dtype=np.float64)
    for k, t_val in enumerate(EVAL_TIMES):
        pred_t = model(x_t, y_t, z_t, torch.full_like(x_t, t_val))
        gx = grad(pred_t, x_t).detach().numpy().squeeze()
        gy = grad(pred_t, y_t).detach().numpy().squeeze()
        gz = grad(pred_t, z_t).detach().numpy().squeeze()
        preds[k] = pred_t.detach().numpy().squeeze()
        pinn_grads[k] = np.sqrt(gx**2 + gy**2 + gz**2)

    # A, B, C: Regional & depth-wise Rel L2 and signed bias
    print("=== A, B, C: V3 Seed 0 Regional & Depth-Wise Errors + Signed Bias ===")
    reg_t01_l2 = []
    for k, t_val in enumerate(EVAL_TIMES):
        rl2, rms, m_err = compute_errors(preds[k], theta_ref[k])
        bias_g = float(np.mean(preds[k] - theta_ref[k]))
        print(f"\n  t = {t_val:.1f} | Global: Rel L2={rl2:.2f}%, RMS={rms:.5f}, Max={m_err:.5f}, Bias={bias_g:+.6f}")
        print("    Group               | n    | Rel L2 (%) | RMS      | Max Abs  | Signed Bias")
        for name, mask in regions + depth_bands:
            g_l2, g_rms, g_max = compute_errors(preds[k, mask], theta_ref[k, mask])
            g_bias = float(np.mean(preds[k, mask] - theta_ref[k, mask]))
            if k == 0 and name in dict(regions):
                reg_t01_l2.append((name.strip(), g_l2))
            print(f"    {name} | {int(np.sum(mask)):4d} | {g_l2:9.2f}% | {g_rms:.6f} | {g_max:.6f} | {g_bias:+.6f}")

    # D: Robin BC residuals
    face_c = mesh_pts[bnd_faces].mean(axis=1)
    root_mask = (np.abs(face_c[:, 2]) < 1e-6) & (bnd_normals[:, 2] < -0.999)
    tip_mask = (np.abs(face_c[:, 2] - SPAN_SCALED) < 1e-6) & (bnd_normals[:, 2] > 0.999)
    skin_mask = ~(root_mask | tip_mask)

    rng = np.random.default_rng(12345)
    p_root, n_root = sample_boundary_points_3d(mesh_pts, bnd_faces[root_mask], bnd_normals[root_mask], 900, rng)
    p_tip, n_tip = sample_boundary_points_3d(mesh_pts, bnd_faces[tip_mask], bnd_normals[tip_mask], 900, rng)
    p_skin, n_skin = sample_boundary_points_3d(mesh_pts, bnd_faces[skin_mask], bnd_normals[skin_mask], 1800, rng)

    print("\n=== D: Outward Normals & Robin BC Residuals (V3 Seed 0) ===")
    for name, p, n in [("Root", p_root, n_root), ("Tip", p_tip, n_tip), ("Skin", p_skin, n_skin)]:
        u_ok = bool(np.allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-12))
        o_ok = bool(np.all(~points_inside_blade_3d(p + 1e-2 * n)))
        print(f"  Normal check [{name:<4}]: unit_len={u_ok}, outward_step_outside={o_ok}")

    t_windows = [("[0.0, 0.1]", 0.0, 0.1), ("(0.1, 0.2]", 0.1, 0.2), ("(0.2, 1.0]", 0.2, 1.0)]
    bc_rms_plot: dict[str, list[float]] = {"Skin": [], "Root": [], "Tip ": []}
    print("  Face | Window     | Mean|res| | RMS res  | Max|res| | SignedMean")
    for fname, p, n in [("Skin", p_skin, n_skin), ("Root", p_root, n_root), ("Tip ", p_tip, n_tip)]:
        chunk = len(p) // 3
        for wi, (wname, t0, t1) in enumerate(t_windows):
            ps = p[wi * chunk : (wi + 1) * chunk]
            ns = n[wi * chunk : (wi + 1) * chunk]
            ts = rng.uniform(t0, t1, size=len(ps))
            r = eval_bc_group(model, ps, ns, ts, device)["res"]
            rms_r = float(np.sqrt(np.mean(r**2)))
            bc_rms_plot[fname].append(rms_r)
            print(
                f"  {fname} | {wname} | {np.mean(np.abs(r)):9.4f} | {rms_r:8.4f} | "
                f"{np.max(np.abs(r)):8.4f} | {np.mean(r):+10.4f}"
            )

    # E: Temperature gradient analysis
    _, nearest_tets = cKDTree(mesh_pts[mesh_tets].mean(axis=1)).query(eval_pts)
    print("\n=== E: Spatial Gradient Magnitude |grad(theta)| (FEM vs V3 PINN) ===")
    for k, t_val in enumerate(EVAL_TIMES):
        fem_g = tet_grad_norm(mesh_pts, mesh_tets, ref_full["theta_eval"][k])[nearest_tets]
        pg = pinn_grads[k]
        gdiff = np.abs(pg - fem_g)
        print(
            f"  t={t_val:.1f} | FEM (med/p95/max)=({np.median(fem_g):.3f}/{np.percentile(fem_g,95):.3f}/{fem_g.max():.3f}) | "
            f"PINN=({np.median(pg):.3f}/{np.percentile(pg,95):.3f}/{pg.max():.3f}) | "
            f"max|d_grad|={gdiff.max():.3f}"
        )
        if k == 0:
            for rname, rmask in regions[:5]:
                print(
                    f"    {rname} | FEM med={np.median(fem_g[rmask]):.3f}, max={fem_g[rmask].max():.3f} | "
                    f"PINN med={np.median(pg[rmask]):.3f}, max={pg[rmask].max():.3f}"
                )

    # F: Top 10 worst prediction locations at each time
    print("\n=== F: Top 10 Worst Prediction Locations at Each Evaluation Time ===")
    for k, t_val in enumerate(EVAL_TIMES):
        serr = preds[k] - theta_ref[k]
        aerr = np.abs(serr)
        top10 = np.argsort(aerr)[-10:][::-1]
        print(f"\n  t = {t_val:.1f}:")
        print("    #  | (x, y, z)                 | depth  | FEM     | PINN    | AbsErr  | SignedErr")
        for rank, idx in enumerate(top10, start=1):
            pt = eval_pts[idx]
            print(
                f"    {rank:2d} | ({pt[0]:.4f}, {pt[1]:+.4f}, {pt[2]:.4f}) | {depths[idx]:.4f} | "
                f"{theta_ref[k, idx]:.5f} | {preds[k, idx]:.5f} | {aerr[idx]:.5f} | {serr[idx]:+.5f}"
            )

    # G: V2 vs V3 training & validation losses
    v2_l = np.load("pinn/checkpoints_day3_v2/day3_v2_seed0_losses.npz")
    v3_l = np.load("pinn/checkpoints_day3_v3/day3_v3_seed0_losses.npz")
    print("\n=== G: V2 vs V3 Training & Validation Losses (Seed 0) ===")
    for lbl, d in [("V2", v2_l), ("V3", v3_l)]:
        print(
            f"  {lbl} (time={float(d['elapsed_s']):.1f}s) | "
            f"Before L-BFGS Train(PDE={d['train_before'][0]:.3e}, BC={d['train_before'][1]:.3e}) "
            f"Val(PDE={d['val_before'][0]:.3e}, BC={d['val_before'][1]:.3e})"
        )
        print(
            f"  {'  '}               | "
            f"After  L-BFGS Train(PDE={d['train_after'][0]:.3e}, BC={d['train_after'][1]:.3e}) "
            f"Val(PDE={d['val_after'][0]:.3e}, BC={d['val_after'][1]:.3e})"
        )

    # Diagnostic summary plot
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.3))
    v3_global = [compute_errors(preds[k], theta_ref[k])[0] for k in range(4)]
    ax1.plot(EVAL_TIMES, v3_global, "o-", label="V3 Seed 0")
    ax1.axhline(5.0, color="crimson", ls="--", label="5% target")
    ax1.set_title("V3 Global Rel L2 (%)")
    ax1.set_xlabel("t")
    ax1.set_ylabel("Rel L2 (%)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    r_labels = [x[0].split("(")[0].strip() for x in reg_t01_l2]
    r_vals = [x[1] for x in reg_t01_l2]
    ax2.bar(r_labels, r_vals, color="steelblue")
    ax2.axhline(5.0, color="crimson", ls="--")
    ax2.set_title("V3 Regional Rel L2 at t=0.1 (%)")
    ax2.tick_params(axis="x", rotation=25)
    ax2.grid(True, axis="y", alpha=0.3)

    xw = np.arange(3)
    w = 0.25
    for idx_f, (fn, col) in enumerate([("Skin", "C0"), ("Root", "C1"), ("Tip ", "C2")]):
        ax3.bar(xw + (idx_f - 1) * w, bc_rms_plot[fn], w, label=fn.strip(), color=col)
    ax3.set_xticks(xw)
    ax3.set_xticklabels(["[0,0.1]", "(0.1,0.2]", "(0.2,1]"])
    ax3.set_title("V3 Robin BC RMS Residual")
    ax3.legend()
    ax3.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plot_path = OUT_DIR / "v3_seed0_diagnostics.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"\nSaved diagnostic plot to {plot_path}")


if __name__ == "__main__":
    main()
