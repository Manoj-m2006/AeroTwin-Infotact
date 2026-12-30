"""Parametric 3D Turbine Blade CAD model for AeroTwin using CadQuery (OpenCascade)."""

from pathlib import Path

import cadquery as cq
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

# Spanwise sections: (Z_mm, chord_mm, twist_deg, leading_edge_x_mm)
SECTIONS = [
    (12.0, 42.0, 0.0, 0.0),
    (32.0, 40.0, 3.0, 0.8),
    (58.0, 37.0, 7.0, 2.0),
    (86.0, 33.5, 12.0, 3.5),
    (112.0, 30.0, 17.0, 5.0),
    (132.0, 27.5, 20.0, 6.0),
]

N_PROFILE_PTS = 70

PLATFORM_WIDTH = 56.0
PLATFORM_LENGTH = 48.0
PLATFORM_HEIGHT = 8.0
PLATFORM_X_OFFSET = 1.0

ROOT_HEIGHT = 4.0
ROOT_XY = [
    (-17.0, -24.0),
    (19.0, -24.0),
    (16.0, -18.0),
    (13.0, -14.0),
    (11.0, -8.0),
    (10.0, 0.0),
    (11.0, 8.0),
    (13.0, 14.0),
    (16.0, 18.0),
    (19.0, 24.0),
    (-17.0, 24.0),
    (-14.0, 18.0),
    (-11.0, 14.0),
    (-9.0, 8.0),
    (-8.0, 0.0),
    (-9.0, -8.0),
    (-11.0, -14.0),
    (-14.0, -18.0),
]


def naca2412_section_points(
    chord: float, twist_deg: float, le_x: float, n_pts: int = N_PROFILE_PTS
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Return closed-TE NACA 2412 upper and lower 2D points (mm) for one section."""
    m, p, t = 0.02, 0.4, 0.12
    beta = np.linspace(0.0, np.pi, n_pts)
    xc = 0.5 * (1.0 - np.cos(beta))

    yt = 5.0 * t * (
        0.2969 * np.sqrt(xc)
        - 0.1260 * xc
        - 0.3516 * xc**2
        + 0.2843 * xc**3
        - 0.1036 * xc**4  # closed trailing edge
    )

    yc = np.where(
        xc < p,
        (m / (p**2)) * (2.0 * p * xc - xc**2),
        (m / ((1.0 - p) ** 2)) * ((1.0 - 2.0 * p) + 2.0 * p * xc - xc**2),
    )
    dyc_dx = np.where(
        xc < p,
        (2.0 * m / (p**2)) * (p - xc),
        (2.0 * m / ((1.0 - p) ** 2)) * (p - xc),
    )
    camber_ang = np.arctan(dyc_dx)

    xu = (xc - yt * np.sin(camber_ang)) * chord
    yu = (yc + yt * np.cos(camber_ang)) * chord
    xl = (xc + yt * np.sin(camber_ang)) * chord
    yl = (yc - yt * np.cos(camber_ang)) * chord

    # Enforce exact LE (0, 0) and closed TE (chord, 0) before twist
    xu[0], yu[0] = 0.0, 0.0
    xl[0], yl[0] = 0.0, 0.0
    xu[-1], yu[-1] = chord, 0.0
    xl[-1], yl[-1] = chord, 0.0

    alpha = np.deg2rad(twist_deg)
    ca, sa = np.cos(alpha), np.sin(alpha)

    def transform(x_arr: np.ndarray, y_arr: np.ndarray) -> list[tuple[float, float]]:
        xr = x_arr * ca - y_arr * sa + le_x
        yr = x_arr * sa + y_arr * ca
        return [(float(x), float(y)) for x, y in zip(xr, yr)]

    upper_pts = transform(xu, yu)
    lower_pts = transform(xl, yl)
    return upper_pts, lower_pts


def make_airfoil_wire(z_mm: float, chord: float, twist_deg: float, le_x: float) -> cq.Wire:
    """Create a smooth closed airfoil wire at span Z using separate upper/lower splines."""
    upper_pts, lower_pts = naca2412_section_points(chord, twist_deg, le_x)
    upper_3d = [cq.Vector(x, y, z_mm) for x, y in upper_pts]
    lower_3d = [cq.Vector(x, y, z_mm) for x, y in reversed(lower_pts)]

    e_upper = cq.Edge.makeSpline(upper_3d)
    e_lower = cq.Edge.makeSpline(lower_3d)
    return cq.Wire.assembleEdges([e_upper, e_lower])


def build_turbine_blade() -> cq.Workplane:
    """Build connected 3D solid: dovetail root + platform + smooth lofted blade."""
    # 1. Dovetail root: Z in [0, 4] mm
    root_wp = cq.Workplane("XY").polyline(ROOT_XY).close().extrude(ROOT_HEIGHT)

    # 2. Root platform: Z in [4, 12] mm
    platform_wp = (
        cq.Workplane("XY")
        .workplane(offset=ROOT_HEIGHT)
        .center(PLATFORM_X_OFFSET, 0.0)
        .rect(PLATFORM_WIDTH, PLATFORM_LENGTH)
        .extrude(PLATFORM_HEIGHT)
    )

    # 3. Smooth airfoil loft: Z in [12, 132] mm
    wires = [make_airfoil_wire(z, c, tw, lex) for z, c, tw, lex in SECTIONS]
    blade_solid = cq.Solid.makeLoft(wires, ruled=False)
    blade_wp = cq.Workplane("XY").newObject([blade_solid])

    # 4. Union into one connected solid
    combined = root_wp.union(platform_wp).union(blade_wp)
    return combined


def validate_solid(model: cq.Workplane) -> dict:
    """Validate geometry, solid count, watertightness, bounding box, and volume."""
    solids = model.solids().vals()
    if len(solids) != 1:
        raise RuntimeError(f"Expected exactly 1 connected solid, found {len(solids)}.")

    solid = solids[0]
    is_valid = bool(solid.isValid())
    if not is_valid:
        raise RuntimeError("Generated solid failed OpenCascade isValid() check.")

    shells = solid.Shells()
    if len(shells) != 1:
        raise RuntimeError(f"Expected 1 closed shell, found {len(shells)}.")
    is_closed = bool(shells[0].Closed())
    if not is_closed:
        raise RuntimeError("Solid shell is not watertight/closed.")

    volume = float(solid.Volume())
    if volume <= 0.0:
        raise RuntimeError(f"Solid volume must be positive, got {volume}.")

    bb = solid.BoundingBox()
    return {
        "solid_count": len(solids),
        "shell_count": len(shells),
        "is_valid": is_valid,
        "is_watertight": is_closed,
        "volume_mm3": volume,
        "xmin": float(bb.xmin),
        "xmax": float(bb.xmax),
        "ymin": float(bb.ymin),
        "ymax": float(bb.ymax),
        "zmin": float(bb.zmin),
        "zmax": float(bb.zmax),
        "dx": float(bb.xlen),
        "dy": float(bb.ylen),
        "dz": float(bb.zlen),
    }


def render_previews(solid: cq.Solid, out_dir: Path) -> Path:
    """Render Isometric, Front, Side, and Top engineering views from tessellated solid."""
    out_dir.mkdir(parents=True, exist_ok=True)
    verts, tris = solid.tessellate(0.15)
    v_arr = np.array([(v.x, v.y, v.z) for v in verts], dtype=np.float64)
    t_arr = np.array(tris, dtype=np.int64)
    tri_verts = v_arr[t_arr]

    views = [
        ("Isometric", 25, -55),
        ("Front (YZ)", 0, 0),
        ("Side (XZ)", 0, -90),
        ("Top (XY)", 90, -90),
    ]

    fig = plt.figure(figsize=(13, 10), facecolor="#F5F6F8")
    max_range = max(
        v_arr[:, 0].max() - v_arr[:, 0].min(),
        v_arr[:, 1].max() - v_arr[:, 1].min(),
        v_arr[:, 2].max() - v_arr[:, 2].min(),
    ) / 2.0
    mid = 0.5 * (v_arr.max(axis=0) + v_arr.min(axis=0))

    for idx, (title, elev, azim) in enumerate(views, start=1):
        ax = fig.add_subplot(2, 2, idx, projection="3d", facecolor="#F5F6F8")
        poly = Poly3DCollection(
            tri_verts,
            facecolor="#8FAADC",
            edgecolor="#4A5568",
            linewidths=0.05,
            alpha=1.0,
        )
        ax.add_collection3d(poly)
        ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
        ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
        ax.set_zlim(mid[2] - max_range, mid[2] + max_range)
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        ax.set_zlabel("Z (mm)")

    plt.suptitle("AeroTwin 3D Turbine Blade CAD (NACA 2412, Units: mm)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    preview_path = out_dir / "AeroTwin_3D_Turbine_Blade_views.png"
    plt.savefig(preview_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close()
    return preview_path


def main() -> None:
    out_dir = Path("geometry_3d")
    previews_dir = out_dir / "previews"
    out_dir.mkdir(parents=True, exist_ok=True)
    previews_dir.mkdir(parents=True, exist_ok=True)

    print("Building parametric 3D turbine blade with CadQuery...")
    model = build_turbine_blade()
    metrics = validate_solid(model)

    step_path = out_dir / "AeroTwin_3D_Turbine_Blade.step"
    stl_path = out_dir / "AeroTwin_3D_Turbine_Blade.stl"
    cq.exporters.export(model, str(step_path))
    cq.exporters.export(model, str(stl_path))

    solid = model.solids().vals()[0]
    preview_path = render_previews(solid, previews_dir)

    report_lines = [
        "AeroTwin 3D Turbine Blade Validation Report",
        "===========================================",
        f"CadQuery version : {cq.__version__}",
        f"Solid count      : {metrics['solid_count']}",
        f"Shell count      : {metrics['shell_count']}",
        f"Valid (OCCT)     : {metrics['is_valid']}",
        f"Watertight       : {metrics['is_watertight']}",
        f"Volume (mm^3)    : {metrics['volume_mm3']:.3f}",
        (
            f"Bounding box X   : [{metrics['xmin']:.3f}, {metrics['xmax']:.3f}] mm "
            f"(span {metrics['dx']:.3f} mm)"
        ),
        (
            f"Bounding box Y   : [{metrics['ymin']:.3f}, {metrics['ymax']:.3f}] mm "
            f"(span {metrics['dy']:.3f} mm)"
        ),
        (
            f"Bounding box Z   : [{metrics['zmin']:.3f}, {metrics['zmax']:.3f}] mm "
            f"(span {metrics['dz']:.3f} mm)"
        ),
        f"STEP export      : {step_path}",
        f"STL export       : {stl_path}",
        f"Preview image    : {preview_path}",
        "",
        "Geometry note:",
        "- At Z=12 mm, airfoil chord=42.0 mm with LE X=0.0 spans X=[0.0, 42.0] mm,",
        "  while the 56 mm platform centered at X=1.0 mm spans X=[-27.0, 29.0] mm.",
        "  Thus X=[0.0, 29.0] mm joins the platform and X=[29.0, 42.0] mm overhangs.",
    ]
    report_path = out_dir / "validation_report.txt"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print("\n".join(report_lines))
    print(f"\nValidation report saved to {report_path}")


if __name__ == "__main__":
    main()
