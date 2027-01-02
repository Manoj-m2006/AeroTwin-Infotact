"""Read-only regional PDE & Robin BC residual audit for V4 Seeds 0, 1, 2."""

from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.day2_metrics import compute_errors
from eval.day3_audit_v2_bc_residuals import eval_bc_group
from eval.day3_metrics import load_or_build_eval_ref
from geometry_3d.blade_simple import SPAN_SCALED, compute_boundary_faces_and_normals
from geometry_3d.sampling_3d import sample_boundary_points_3d
from pinn.day3_blade3d import FO, FROZEN_P2_REF, Blade3DHeatPINN, grad
from reference.fem3d import EVAL_TIMES

SEEDS = [0, 1, 2]
REPORT_PATH = Path("docs/day3_v4_regional_residual_audit.md")


def eval_pde_residual(
    model: Blade3DHeatPINN, pts: np.ndarray, t_val: float, device: torch.device
) -> np.ndarray:
    xf = torch.tensor(pts[:, 0:1], dtype=torch.float32, device=device, requires_grad=True)
    yf = torch.tensor(pts[:, 1:2], dtype=torch.float32, device=device, requires_grad=True)
    zf = torch.tensor(pts[:, 2:3], dtype=torch.float32, device=device, requires_grad=True)
    tf = torch.full_like(xf, t_val).requires_grad_(True)

    th = model(xf, yf, zf, tf)
    th_t = grad(th, tf)
    th_x = grad(th, xf)
    th_y = grad(th, yf)
    th_z = grad(th, zf)
    th_xx = grad(th_x, xf)
    th_yy = grad(th_y, yf)
    th_zz = grad(th_z, zf)
    res = th_t - FO * (th_xx + th_yy + th_zz)
    return res.detach().numpy().squeeze()


def stats_tuple(r: np.ndarray) -> tuple[float, float, float, float]:
    return (
        float(np.mean(np.abs(r))),
        float(np.sqrt(np.mean(r**2))),
        float(np.max(np.abs(r))),
        float(np.mean(r)),
    )


def main() -> None:
    device = torch.device("cpu")
    eval_pts, theta_ref = load_or_build_eval_ref()
    ref_full = np.load(FROZEN_P2_REF)
    mesh_pts, mesh_tets, bnd_faces = ref_full["points"], ref_full["tets"], ref_full["bnd_faces"]
    _, _, bnd_normals = compute_boundary_faces_and_normals(mesh_pts, mesh_tets)

    depths, _ = cKDTree(mesh_pts[bnd_faces].mean(axis=1)).query(eval_pts)
    z = eval_pts[:, 2]

    pde_groups = [
        ("Root cap (z<=0.05)", z <= 0.05),
        ("Tip cap  (z>=1.95)", z >= 1.95),
        ("Skin-adj (d<=0.02, mid)", (depths <= 0.020) & (z > 0.05) & (z < 1.95)),
        ("Near-surf (d<=0.02)", depths <= 0.020),
        ("Interm (0.02..0.045)", (depths > 0.020) & (depths <= 0.045)),
        ("Deep (d>0.045)", depths > 0.045),
    ]

    face_c = mesh_pts[bnd_faces].mean(axis=1)
    root_mask = (np.abs(face_c[:, 2]) < 1e-6) & (bnd_normals[:, 2] < -0.999)
    tip_mask = (np.abs(face_c[:, 2] - SPAN_SCALED) < 1e-6) & (bnd_normals[:, 2] > 0.999)
    skin_mask = ~(root_mask | tip_mask)

    rng = np.random.default_rng(54321)
    p_root, n_root = sample_boundary_points_3d(mesh_pts, bnd_faces[root_mask], bnd_normals[root_mask], 400, rng)
    p_tip, n_tip = sample_boundary_points_3d(mesh_pts, bnd_faces[tip_mask], bnd_normals[tip_mask], 400, rng)
    p_skin, n_skin = sample_boundary_points_3d(mesh_pts, bnd_faces[skin_mask], bnd_normals[skin_mask], 800, rng)

    lines: list[str] = [
        "# Day 3 V4 Regional PDE & Boundary Residual Audit (Seeds 0, 1, 2)",
        "",
        "**Read-only audit** of `pinn/checkpoints_day3_v4/day3_v4_seed{0,1,2}_lbfgs.pt`.",
        "",
    ]

    models = {}
    for seed in SEEDS:
        m = Blade3DHeatPINN(width=128, depth=5).to(device)
        m.load_state_dict(
            torch.load(f"pinn/checkpoints_day3_v4/day3_v4_seed{seed}_lbfgs.pt", map_location=device, weights_only=True)
        )
        m.eval()
        models[seed] = m

    # 1. Deep-interior absolute vs relative error
    lines.append("## 1. Deep Interior (d > 0.045) Absolute vs. Relative Error")
    lines.append("| Seed | t | mean(theta_FEM) | Rel L2 (%) | RMS Abs | Max Abs |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    deep_mask = depths > 0.045
    x_d = torch.tensor(eval_pts[deep_mask, 0:1], dtype=torch.float32)
    y_d = torch.tensor(eval_pts[deep_mask, 1:2], dtype=torch.float32)
    z_d = torch.tensor(eval_pts[deep_mask, 2:3], dtype=torch.float32)
    for seed in SEEDS:
        for k, t_val in enumerate(EVAL_TIMES):
            with torch.no_grad():
                pred_d = models[seed](x_d, y_d, z_d, torch.full_like(x_d, t_val)).numpy().squeeze()
            ref_d = theta_ref[k, deep_mask]
            rl2, rms, m_err = compute_errors(pred_d, ref_d)
            lines.append(f"| {seed} | {t_val:.1f} | {ref_d.mean():.5f} | {rl2:.2f}% | {rms:.5f} | {m_err:.5f} |")

    # 2. PDE residuals by region & time
    lines.append("\n## 2. Regional PDE Residuals (Mean across Seeds 0, 1, 2 & Per-Seed RMS)")
    lines.append("| t | Region | n | S0 RMS | S1 RMS | S2 RMS | Mean|res| | Max|res| | SignedMean |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for t_val in EVAL_TIMES:
        seed_res = {s: eval_pde_residual(models[s], eval_pts, t_val, device) for s in SEEDS}
        for gname, gmask in pde_groups:
            rms_list = [stats_tuple(seed_res[s][gmask])[1] for s in SEEDS]
            m_abs = float(np.mean([stats_tuple(seed_res[s][gmask])[0] for s in SEEDS]))
            m_max = float(np.max([stats_tuple(seed_res[s][gmask])[2] for s in SEEDS]))
            s_mean = float(np.mean([stats_tuple(seed_res[s][gmask])[3] for s in SEEDS]))
            lines.append(
                f"| {t_val:.1f} | {gname} | {int(np.sum(gmask))} | "
                f"{rms_list[0]:.4f} | {rms_list[1]:.4f} | {rms_list[2]:.4f} | "
                f"{m_abs:.4f} | {m_max:.4f} | {s_mean:+.4f} |"
            )

    # 3. Robin boundary residuals by face & time
    lines.append("\n## 3. Robin Boundary Residuals by Face & Time (Seeds 0, 1, 2)")
    lines.append("| t | Face | n | S0 RMS | S1 RMS | S2 RMS | Mean|res| | Max|res| | SignedMean |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for t_val in EVAL_TIMES:
        for fname, bp, bn in [("Root", p_root, n_root), ("Tip", p_tip, n_tip), ("Skin", p_skin, n_skin)]:
            ts = np.full(len(bp), t_val)
            seed_bc = {s: eval_bc_group(models[s], bp, bn, ts, device)["res"] for s in SEEDS}
            rms_list = [stats_tuple(seed_bc[s])[1] for s in SEEDS]
            m_abs = float(np.mean([stats_tuple(seed_bc[s])[0] for s in SEEDS]))
            m_max = float(np.max([stats_tuple(seed_bc[s])[2] for s in SEEDS]))
            s_mean = float(np.mean([stats_tuple(seed_bc[s])[3] for s in SEEDS]))
            lines.append(
                f"| {t_val:.1f} | {fname} | {len(bp)} | "
                f"{rms_list[0]:.4f} | {rms_list[1]:.4f} | {rms_list[2]:.4f} | "
                f"{m_abs:.4f} | {m_max:.4f} | {s_mean:+.4f} |"
            )

    report_text = "\n".join(lines) + "\n"
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    print(report_text)
    print(f"Saved audit report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
