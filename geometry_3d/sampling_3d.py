"""Day 3 Phase 1: 3D interior (volume-uniform + near-surface) and boundary sampling."""

import numpy as np

from geometry.sampling import naca2412_half_thickness, points_inside_airfoil
from geometry_3d.blade_simple import (
    SPAN_SCALED,
    compute_boundary_faces_and_normals,
    compute_tet_volumes,
    untwist_xy,
)


def points_inside_blade_3d(query_points: np.ndarray, n_poly: int = 201) -> np.ndarray:
    """Return boolean mask indicating whether each (N, 3) point is inside the 3D blade."""
    x, y, z = query_points[:, 0], query_points[:, 1], query_points[:, 2]
    z_ok = (z >= 0.0) & (z <= SPAN_SCALED)
    xu, yu = untwist_xy(x, y, z)
    xy_ok = points_inside_airfoil(np.column_stack([xu, yu]), n_poly=n_poly)
    return z_ok & xy_ok


def sample_volume_uniform_interior(
    points: np.ndarray,
    tets: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample points uniformly by volume across the 3D tetrahedral mesh."""
    vols = compute_tet_volumes(points, tets)
    probs = vols / vols.sum()
    tet_idx = rng.choice(len(tets), size=n_samples, replace=True, p=probs)

    # Dirichlet(1, 1, 1, 1) produces uniform barycentric weights inside a tetrahedron
    exp_draws = rng.exponential(scale=1.0, size=(n_samples, 4))
    w = exp_draws / exp_draws.sum(axis=1, keepdims=True)

    chosen = tets[tet_idx]
    return (
        w[:, 0:1] * points[chosen[:, 0]]
        + w[:, 1:2] * points[chosen[:, 1]]
        + w[:, 2:3] * points[chosen[:, 2]]
        + w[:, 3:4] * points[chosen[:, 3]]
    )


def sample_boundary_points_3d(
    points: np.ndarray,
    bnd_faces: np.ndarray,
    bnd_normals: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample area-uniform (x, y, z) points and outward unit normals on boundary faces."""
    p0 = points[bnd_faces[:, 0]]
    p1 = points[bnd_faces[:, 1]]
    p2 = points[bnd_faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    probs = areas / areas.sum()

    face_idx = rng.choice(len(bnd_faces), size=n_samples, replace=True, p=probs)
    r1 = np.sqrt(rng.random((n_samples, 1)))
    r2 = rng.random((n_samples, 1))

    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2

    pts = w0 * p0[face_idx] + w1 * p1[face_idx] + w2 * p2[face_idx]
    normals = bnd_normals[face_idx]
    return pts, normals


def sample_near_surface_interior_3d(
    points: np.ndarray,
    bnd_faces: np.ndarray,
    bnd_normals: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
    max_depth: float = 0.02,
    min_depth: float = 1e-4,
) -> np.ndarray:
    """Sample 3D interior points near the outer surface, capped by local thickness."""
    collected = []
    remaining = n_samples

    while remaining > 0:
        batch = max(remaining * 2, 128)
        b_pts, b_nrms = sample_boundary_points_3d(points, bnd_faces, bnd_normals, batch, rng)

        # For lateral airfoil skin (|n_z| < 0.9), cap depth by local NACA 2412 half-thickness
        xu, _ = untwist_xy(b_pts[:, 0], b_pts[:, 1], b_pts[:, 2])
        yt = naca2412_half_thickness(xu)
        is_cap = np.abs(b_nrms[:, 2]) >= 0.9
        local_max = np.where(is_cap, max_depth, np.minimum(max_depth, 0.7 * yt))

        valid_depth = local_max > 1e-5
        if not np.any(valid_depth):
            continue

        b_pts = b_pts[valid_depth]
        b_nrms = b_nrms[valid_depth]
        local_max = local_max[valid_depth]
        local_min = np.minimum(min_depth, 0.1 * local_max)

        depths = rng.uniform(local_min, local_max)[:, None]
        candidates = b_pts - depths * b_nrms
        inside = points_inside_blade_3d(candidates)
        valid = candidates[inside]
        if len(valid) > 0:
            take = valid[:remaining]
            collected.append(take)
            remaining -= len(take)

    return np.vstack(collected)


def sample_blade_3d_points(
    points: np.ndarray,
    tets: np.ndarray,
    n_interior_uniform: int,
    n_interior_surface: int,
    n_boundary: int,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Sample 3D volume-uniform, near-surface, and boundary points with normals."""
    rng = np.random.default_rng(seed)
    bnd_faces, _, bnd_normals = compute_boundary_faces_and_normals(points, tets)

    pts_uni = sample_volume_uniform_interior(points, tets, n_interior_uniform, rng)
    pts_surf = sample_near_surface_interior_3d(
        points, bnd_faces, bnd_normals, n_interior_surface, rng
    )
    pts_bnd, nrms_bnd = sample_boundary_points_3d(
        points, bnd_faces, bnd_normals, n_boundary, rng
    )

    return {
        "interior": np.vstack([pts_uni, pts_surf]),
        "interior_uniform": pts_uni,
        "interior_surface": pts_surf,
        "boundary": pts_bnd,
        "normals": nrms_bnd,
    }
