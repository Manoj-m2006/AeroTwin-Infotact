"""Phase 1: Interior (uniform + near-surface) and boundary point sampling."""

import numpy as np
from matplotlib.path import Path as MplPath

from geometry.airfoil import compute_boundary_edges_and_normals, naca2412_polygon


def points_inside_airfoil(query_points: np.ndarray, n_poly: int = 201) -> np.ndarray:
    """Return boolean mask indicating whether each (N, 2) point is inside NACA 2412."""
    poly = naca2412_polygon(n_pts=n_poly)
    path = MplPath(poly)
    return path.contains_points(query_points)


def sample_area_uniform_interior(
    points: np.ndarray,
    triangles: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample points uniformly by area across the triangular mesh."""
    p0 = points[triangles[:, 0]]
    p1 = points[triangles[:, 1]]
    p2 = points[triangles[:, 2]]

    # Triangle areas via 2D cross product
    areas = 0.5 * np.abs(
        (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
        - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    )
    probs = areas / areas.sum()

    tri_idx = rng.choice(len(triangles), size=n_samples, replace=True, p=probs)
    r1 = np.sqrt(rng.random(n_samples))
    r2 = rng.random(n_samples)

    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2

    return (
        w0[:, None] * p0[tri_idx]
        + w1[:, None] * p1[tri_idx]
        + w2[:, None] * p2[tri_idx]
    )


def sample_boundary_points(
    points: np.ndarray,
    triangles: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample (x, y) points and outward unit normals along the airfoil boundary."""
    edges, _, normals = compute_boundary_edges_and_normals(points, triangles)
    p_u = points[edges[:, 0]]
    p_v = points[edges[:, 1]]
    lengths = np.linalg.norm(p_v - p_u, axis=1)
    probs = lengths / lengths.sum()

    edge_idx = rng.choice(len(edges), size=n_samples, replace=True, p=probs)
    s = rng.random((n_samples, 1))
    pts = (1.0 - s) * p_u[edge_idx] + s * p_v[edge_idx]
    out_normals = normals[edge_idx]
    return pts, out_normals


def sample_near_surface_interior(
    points: np.ndarray,
    triangles: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
    max_depth: float = 0.02,
    min_depth: float = 1e-4,
) -> np.ndarray:
    """Sample interior points concentrated near the outer surface."""
    collected = []
    remaining = n_samples
    while remaining > 0:
        batch_size = max(remaining * 2, 64)
        b_pts, b_normals = sample_boundary_points(points, triangles, batch_size, rng)
        depths = rng.uniform(min_depth, max_depth, size=(batch_size, 1))
        candidates = b_pts - depths * b_normals
        mask = points_inside_airfoil(candidates)
        valid = candidates[mask]
        if len(valid) > 0:
            take = valid[:remaining]
            collected.append(take)
            remaining -= len(take)

    return np.vstack(collected)


def sample_airfoil_points(
    points: np.ndarray,
    triangles: np.ndarray,
    n_interior_uniform: int,
    n_interior_surface: int,
    n_boundary: int,
    seed: int = 0,
    surface_depth: float = 0.02,
) -> dict[str, np.ndarray]:
    """Sample interior (uniform + near-surface) and boundary points with normals."""
    rng = np.random.default_rng(seed)

    pts_uniform = sample_area_uniform_interior(points, triangles, n_interior_uniform, rng)
    pts_surface = sample_near_surface_interior(
        points, triangles, n_interior_surface, rng, max_depth=surface_depth
    )
    pts_interior = np.vstack([pts_uniform, pts_surface])
    pts_boundary, normals_boundary = sample_boundary_points(points, triangles, n_boundary, rng)

    return {
        "interior": pts_interior,
        "interior_uniform": pts_uniform,
        "interior_surface": pts_surface,
        "boundary": pts_boundary,
        "normals": normals_boundary,
    }


def naca2412_half_thickness(x: np.ndarray) -> np.ndarray:
    """Closed-TE NACA 2412 half-thickness y_t(x) for chord = 1.0."""
    x_c = np.clip(x, 0.0, 1.0)
    t = 0.12
    return 5.0 * t * (
        0.2969 * np.sqrt(x_c)
        - 0.1260 * x_c
        - 0.3516 * x_c**2
        + 0.2843 * x_c**3
        - 0.1036 * x_c**4
    )


def sample_stratified_time(
    n_samples: int,
    rng: np.random.Generator,
    early_frac: float = 0.5,
    t_split: float = 0.2,
) -> np.ndarray:
    """Sample t with early_frac in [0, t_split] and (1 - early_frac) in [t_split, 1]."""
    n_early = int(round(n_samples * early_frac))
    n_late = n_samples - n_early
    t_early = rng.uniform(0.0, t_split, size=(n_early, 1))
    t_late = rng.uniform(t_split, 1.0, size=(n_late, 1))
    t_all = np.vstack([t_early, t_late])
    rng.shuffle(t_all)
    return t_all


def sample_near_surface_interior_v2(
    points: np.ndarray,
    triangles: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
    max_depth: float = 0.02,
    min_depth: float = 1e-4,
) -> tuple[np.ndarray, dict[str, tuple[int, int]]]:
    """Sample near-surface interior points capped by local airfoil thickness.

    Returns (points, rejection_stats) where rejection_stats maps region -> (attempted, rejected).
    """
    collected = []
    remaining = n_samples
    stats = {"LE": [0, 0], "Mid": [0, 0], "TE": [0, 0]}

    while remaining > 0:
        batch_size = max(remaining * 2, 128)
        b_pts, b_normals = sample_boundary_points(points, triangles, batch_size, rng)
        yt = naca2412_half_thickness(b_pts[:, 0])
        local_max = np.minimum(max_depth, 0.7 * yt)
        valid_depth = local_max > 1e-5
        if not np.any(valid_depth):
            continue

        b_pts = b_pts[valid_depth]
        b_normals = b_normals[valid_depth]
        local_max = local_max[valid_depth]
        local_min = np.minimum(min_depth, 0.1 * local_max)

        depths = rng.uniform(local_min, local_max)[:, None]
        candidates = b_pts - depths * b_normals
        inside = points_inside_airfoil(candidates)

        x_cand = candidates[:, 0]
        for name, rmask in (
            ("LE", x_cand <= 0.15),
            ("Mid", (x_cand > 0.15) & (x_cand < 0.85)),
            ("TE", x_cand >= 0.85),
        ):
            stats[name][0] += int(np.sum(rmask))
            stats[name][1] += int(np.sum(rmask & (~inside)))

        valid = candidates[inside]
        if len(valid) > 0:
            take = valid[:remaining]
            collected.append(take)
            remaining -= len(take)

    out_stats = {k: (v[0], v[1]) for k, v in stats.items()}
    return np.vstack(collected), out_stats


def sample_trailing_edge_interior(
    points: np.ndarray,
    triangles: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
    x_min: float = 0.85,
) -> np.ndarray:
    """Sample area-uniform interior points restricted to x >= x_min."""
    p0 = points[triangles[:, 0]]
    p1 = points[triangles[:, 1]]
    p2 = points[triangles[:, 2]]
    centroids_x = (p0[:, 0] + p1[:, 0] + p2[:, 0]) / 3.0
    te_tris = triangles[centroids_x >= x_min]
    if len(te_tris) == 0:
        raise ValueError(f"No triangles found with centroid x >= {x_min}.")

    collected = []
    remaining = n_samples
    while remaining > 0:
        batch = sample_area_uniform_interior(points, te_tris, max(remaining * 2, 64), rng)
        valid = batch[(batch[:, 0] >= x_min) & points_inside_airfoil(batch)]
        if len(valid) > 0:
            take = valid[:remaining]
            collected.append(take)
            remaining -= len(take)
    return np.vstack(collected)


def sample_trailing_edge_boundary(
    points: np.ndarray,
    triangles: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
    x_min: float = 0.85,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample arc-length-uniform boundary points and normals with x >= x_min."""
    edges, midpoints, normals = compute_boundary_edges_and_normals(points, triangles)
    te_mask = midpoints[:, 0] >= x_min
    te_edges = edges[te_mask]
    te_normals = normals[te_mask]
    p_u = points[te_edges[:, 0]]
    p_v = points[te_edges[:, 1]]
    lengths = np.linalg.norm(p_v - p_u, axis=1)
    probs = lengths / lengths.sum()

    pts_list = []
    nrm_list = []
    remaining = n_samples
    while remaining > 0:
        batch = max(remaining * 2, 64)
        idx = rng.choice(len(te_edges), size=batch, replace=True, p=probs)
        s = rng.random((batch, 1))
        pts = (1.0 - s) * p_u[idx] + s * p_v[idx]
        nrms = te_normals[idx]
        keep = pts[:, 0] >= x_min
        if np.any(keep):
            pts_k = pts[keep][:remaining]
            nrms_k = nrms[keep][:remaining]
            pts_list.append(pts_k)
            nrm_list.append(nrms_k)
            remaining -= len(pts_k)
    return np.vstack(pts_list), np.vstack(nrm_list)


def sample_airfoil_points_v2(
    points: np.ndarray,
    triangles: np.ndarray,
    n_interior_total: int,
    n_boundary_total: int,
    seed: int = 0,
    x_te: float = 0.85,
) -> dict:
    """Stratified V2 spatial sampling: 55% global, 30% near-surface, 15% TE interior; 75%/25% BC."""
    rng = np.random.default_rng(seed)

    n_uni = int(round(0.55 * n_interior_total))
    n_surf = int(round(0.30 * n_interior_total))
    n_te_int = n_interior_total - n_uni - n_surf

    n_bnd_global = int(round(0.75 * n_boundary_total))
    n_bnd_te = n_boundary_total - n_bnd_global

    pts_uni = sample_area_uniform_interior(points, triangles, n_uni, rng)
    pts_surf, rej_stats = sample_near_surface_interior_v2(points, triangles, n_surf, rng)
    pts_te = sample_trailing_edge_interior(points, triangles, n_te_int, rng, x_min=x_te)
    pts_interior = np.vstack([pts_uni, pts_surf, pts_te])

    pts_bnd_g, nrm_bnd_g = sample_boundary_points(points, triangles, n_bnd_global, rng)
    pts_bnd_te, nrm_bnd_te = sample_trailing_edge_boundary(
        points, triangles, n_bnd_te, rng, x_min=x_te
    )
    pts_boundary = np.vstack([pts_bnd_g, pts_bnd_te])
    normals_boundary = np.vstack([nrm_bnd_g, nrm_bnd_te])

    return {
        "interior": pts_interior,
        "interior_uniform": pts_uni,
        "interior_surface": pts_surf,
        "interior_te": pts_te,
        "boundary": pts_boundary,
        "boundary_global": pts_bnd_g,
        "boundary_te": pts_bnd_te,
        "normals": normals_boundary,
        "rejection_stats": rej_stats,
    }
