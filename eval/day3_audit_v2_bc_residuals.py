"""Read-only face-specific Robin BC residual & mid-span audit for Day 3 V2 Seed 0."""

from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geometry_3d.blade_simple import SPAN_SCALED, compute_boundary_faces_and_normals
from geometry_3d.sampling_3d import points_inside_blade_3d, sample_boundary_points_3d
from pinn.day3_blade3d import BI, FROZEN_P2_REF, Blade3DHeatPINN, g_gas, grad


def eval_bc_group(
    model: Blade3DHeatPINN,
    pts: np.ndarray,
    nrms: np.ndarray,
    t_vals: np.ndarray,
    device: torch.device,
) -> dict[str, np.ndarray]:
    xb = torch.tensor(pts[:, 0:1], dtype=torch.float32, device=device, requires_grad=True)
    yb = torch.tensor(pts[:, 1:2], dtype=torch.float32, device=device, requires_grad=True)
    zb = torch.tensor(pts[:, 2:3], dtype=torch.float32, device=device, requires_grad=True)
    tb = torch.tensor(t_vals[:, None], dtype=torch.float32, device=device)
    nxb = torch.tensor(nrms[:, 0:1], dtype=torch.float32, device=device)
    nyb = torch.tensor(nrms[:, 1:2], dtype=torch.float32, device=device)
    nzb = torch.tensor(nrms[:, 2:3], dtype=torch.float32, device=device)

    theta_b = model(xb, yb, zb, tb)
    bx = grad(theta_b, xb)
    by = grad(theta_b, yb)
    bz = grad(theta_b, zb)
    dtheta_dn = bx * nxb + by * nyb + bz * nzb
    expected_dn = -BI * (theta_b - g_gas(tb))
    res = dtheta_dn - expected_dn

    return {
        "res": res.detach().numpy().squeeze(),
        "theta": theta_b.detach().numpy().squeeze(),
        "g": g_gas(tb).detach().numpy().squeeze(),
        "dn": dtheta_dn.detach().numpy().squeeze(),
        "exp_dn": expected_dn.detach().numpy().squeeze(),
    }


def main() -> None:
    device = torch.device("cpu")
    ref = np.load(FROZEN_P2_REF)
    mesh_pts, mesh_tets, bnd_faces = ref["points"], ref["tets"], ref["bnd_faces"]
    _, _, bnd_normals = compute_boundary_faces_and_normals(mesh_pts, mesh_tets)

    face_c = mesh_pts[bnd_faces].mean(axis=1)
    root_mask = (np.abs(face_c[:, 2]) < 1e-6) & (bnd_normals[:, 2] < -0.999)
    tip_mask = (np.abs(face_c[:, 2] - SPAN_SCALED) < 1e-6) & (bnd_normals[:, 2] > 0.999)
    skin_mask = ~(root_mask | tip_mask)

    rng = np.random.default_rng(12345)
    p_root, n_root = sample_boundary_points_3d(mesh_pts, bnd_faces[root_mask], bnd_normals[root_mask], 900, rng)
    p_tip, n_tip = sample_boundary_points_3d(mesh_pts, bnd_faces[tip_mask], bnd_normals[tip_mask], 900, rng)
    p_skin, n_skin = sample_boundary_points_3d(mesh_pts, bnd_faces[skin_mask], bnd_normals[skin_mask], 1800, rng)

    print("=== 1. Outward Normal Verification on Audit Points ===")
    for name, p, n in [("Root", p_root, n_root), ("Tip", p_tip, n_tip), ("Skin", p_skin, n_skin)]:
        norms_ok = bool(np.allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-12))
        out_ok = bool(np.all(~points_inside_blade_3d(p + 1e-2 * n)))
        print(f"  {name:<4}: n={len(p):4d} | unit_len={norms_ok} | outward_step_outside={out_ok}")

    model = Blade3DHeatPINN(width=64, depth=4).to(device)
    model.load_state_dict(
        torch.load(Path("pinn/checkpoints_day3_v2/day3_v2_seed0_lbfgs.pt"), map_location=device, weights_only=True)
    )
    model.eval()

    t_windows = [
        ("[0.0, 0.1]", 0.0, 0.1),
        ("(0.1, 0.2]", 0.1, 0.2),
        ("(0.2, 1.0]", 0.2, 1.0),
    ]

    print("\n=== 2. Robin BC Residual Audit by Face & Time Window (V2 Seed 0) ===")
    print("  Face | Window     | Mean|res| | RMS res  | Max|res| | SignedMean | mean(th) | mean(dn) | exp(dn)")
    for fname, p, n in [("Skin", p_skin, n_skin), ("Root", p_root, n_root), ("Tip ", p_tip, n_tip)]:
        chunk = len(p) // 3
        for wi, (wname, t0, t1) in enumerate(t_windows):
            ps = p[wi * chunk : (wi + 1) * chunk]
            ns = n[wi * chunk : (wi + 1) * chunk]
            ts = rng.uniform(t0, t1, size=len(ps))
            out = eval_bc_group(model, ps, ns, ts, device)
            r = out["res"]
            print(
                f"  {fname} | {wname} | {np.mean(np.abs(r)):9.4f} | {np.sqrt(np.mean(r**2)):8.4f} | "
                f"{np.max(np.abs(r)):8.4f} | {np.mean(r):+10.4f} | {np.mean(out['theta']):8.4f} | "
                f"{np.mean(out['dn']):+8.4f} | {np.mean(out['exp_dn']):+8.4f}"
            )

    # Tip/skin junction (skin points with z >= 1.95) vs rest of skin at t in [0, 0.2]
    junc_mask = p_skin[:, 2] >= 1.95
    ts_j = rng.uniform(0.0, 0.2, size=int(np.sum(junc_mask)))
    ts_m = rng.uniform(0.0, 0.2, size=int(np.sum(~junc_mask)))
    out_j = eval_bc_group(model, p_skin[junc_mask], n_skin[junc_mask], ts_j, device)
    out_m = eval_bc_group(model, p_skin[~junc_mask], n_skin[~junc_mask], ts_m, device)
    print("\n=== 3. Tip/Skin Junction (z>=1.95 on Skin) vs Mid-Span Skin (t in [0, 0.2]) ===")
    print(f"  Junction (n={len(ts_j):3d}): RMS res={np.sqrt(np.mean(out_j['res']**2)):.4f}, Max|res|={np.max(np.abs(out_j['res'])):.4f}")
    print(f"  RestSkin (n={len(ts_m):4d}): RMS res={np.sqrt(np.mean(out_m['res']**2)):.4f}, Max|res|={np.max(np.abs(out_m['res'])):.4f}")


if __name__ == "__main__":
    main()
