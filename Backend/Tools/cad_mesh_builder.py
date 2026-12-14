from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import trimesh

from Backend.Tools.cad_schema_math import (
    AssemblyBlueprint,
    AssemblyManifest,
    CONNECTIVITY_TOLERANCE,
    FailedPartRecord,
    PartSpec,
    Vec3,
    compute_bbox_waste_ratio,
    compute_connectivity_ratio,
    compute_recipe_quality_score,
    evaluate_collisions,
)
try:
    from Backend.Tools import cad_kernel as _cad_kernel
except Exception:
    _cad_kernel = None


def _rotation_matrix_x(angle_rad: float) -> np.ndarray:
    """Return a 4x4 homogeneous rotation matrix around the X axis."""
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, c, -s, 0.0],
            [0.0, s, c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _rotation_matrix_z(angle_rad: float) -> np.ndarray:
    """Return a 4x4 homogeneous rotation matrix around the Z axis."""
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return np.array(
        [
            [c, -s, 0.0, 0.0],
            [s, c, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _rotation_matrix_y(angle_rad: float) -> np.ndarray:
    """Return a 4x4 homogeneous rotation matrix around the Y axis."""
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return np.array(
        [
            [c, 0.0, s, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-s, 0.0, c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _axis_rotation(axis: str) -> Tuple[Optional[np.ndarray], Tuple[int, int, int]]:
    """
    Map a part axis (x/y/z, default z) to a rotation matrix that moves the build
    Z axis onto it, plus the build-frame size permutation (bx, by, bz) from real size.
    """
    axis_key = (axis or "z").strip().lower()
    if axis_key == "x":
        rot = np.array(
            [
                [0.0, 0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        return rot, (1, 2, 0)
    if axis_key == "y":
        rot = np.array(
            [
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        return rot, (2, 0, 1)
    return None, (0, 1, 2)


def _translation_matrix(vec: Vec3) -> np.ndarray:
    """Return a 4x4 homogeneous translation matrix."""
    mat = np.eye(4, dtype=np.float64)
    mat[0, 3] = float(vec[0])
    mat[1, 3] = float(vec[1])
    mat[2, 3] = float(vec[2])
    return mat


def _build_box_mesh(size: Vec3, position: Vec3) -> trimesh.Trimesh:
    """Create a box mesh centered at position with extents size."""
    mesh = trimesh.creation.box(extents=size)
    mesh.apply_translation(position)
    return mesh


def _build_sphere_mesh(part: PartSpec) -> trimesh.Trimesh:
    """Create a sphere mesh; radius derived from the smallest extent."""
    radius = max(0.025, min(part.size) * 0.5)
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=radius)
    mesh.apply_translation(part.position)
    return mesh


def _build_wheel_hub_mesh(part: PartSpec) -> trimesh.Trimesh:
    """
    Compound wheel + tire + hub builder in Z-Up space.
    Axle along Y (width), radius derived from X and Z extents.
    """
    sx, sy, sz = part.size
    tire_width = max(0.05, sy)
    radius = max(0.05, min(sx, sz) * 0.5)
    hub_radius = max(0.025, radius * 0.45)

    tire = trimesh.creation.cylinder(radius=radius, height=tire_width, sections=24)
    tire.apply_transform(_rotation_matrix_x(math.pi * 0.5))

    hub = trimesh.creation.cylinder(
        radius=hub_radius,
        height=max(0.05, tire_width * 1.15),
        sections=16,
    )
    hub.apply_transform(_rotation_matrix_x(math.pi * 0.5))

    try:
        combined = trimesh.boolean.union([tire, hub], engine="manifold")
    except Exception:
        combined = trimesh.util.concatenate([tire, hub])
    combined.apply_translation(part.position)
    return combined


def _build_rotor_assembly_mesh(part: PartSpec) -> trimesh.Trimesh:
    """
    Compound rotor mast + hub + blades builder in Z-Up space (horizontal rotor plane X-Y, mast along Z).
    """
    sx, sy, sz = part.size
    axis = str(part.params.get("axis", "z")).strip().lower()
    rot, perm = _axis_rotation(axis)
    real_size = (sx, sy, sz)
    bx, by, bz = (real_size[perm[0]], real_size[perm[1]], real_size[perm[2]])
    blade_count = int(part.params.get("blade_count", part.params.get("blades", 2)))
    blade_count = max(1, min(8, blade_count))
    rotor_span = max(0.20, float(part.params.get("length", max(bx, by))))
    blade_len = max(0.08, rotor_span * 0.5)
    blade_chord = max(0.05, min(bx, by) * 0.12)
    blade_thick = max(0.05, bz * 0.25)
    mast_h = max(0.05, bz)

    meshes: List[trimesh.Trimesh] = []

    mast = trimesh.creation.cylinder(radius=max(0.03, blade_chord * 0.35), height=mast_h, sections=16)
    mast.apply_translation((0.0, 0.0, mast_h * 0.5))
    meshes.append(mast)

    hub = trimesh.creation.cylinder(radius=max(0.05, blade_chord * 0.7), height=blade_thick * 1.2, sections=18)
    hub.apply_translation((0.0, 0.0, mast_h))
    meshes.append(hub)

    for i in range(blade_count):
        angle = (2.0 * math.pi * i) / float(blade_count)
        blade = trimesh.creation.box(extents=(blade_len, blade_chord, blade_thick))
        blade.apply_translation((blade_len * 0.5, 0.0, mast_h))
        blade.apply_transform(_rotation_matrix_z(angle))
        meshes.append(blade)

    combined = trimesh.util.concatenate(meshes)
    if rot is not None:
        combined.apply_transform(rot)
    combined.apply_translation(part.position)
    return combined


def _build_tapered_fuselage_mesh(part: PartSpec) -> trimesh.Trimesh:
    """
    Compound tapered body/fuselage builder in Z-Up space (length along X, width along Y, height along Z).
    """
    sx, sy, sz = part.size
    nose_taper = float(part.params.get("nose_taper", 0.65))
    nose_taper = max(0.25, min(1.0, nose_taper))

    rear_len = sx * 0.65
    front_len = sx - rear_len

    rear_box = trimesh.creation.box(extents=(max(0.05, rear_len), sy, sz))
    rear_box.apply_translation((-front_len * 0.5, 0.0, 0.0))

    front_box = trimesh.creation.box(
        extents=(max(0.05, front_len), max(0.05, sy * nose_taper), max(0.05, sz * nose_taper))
    )
    front_box.apply_translation((sx * 0.5 - front_len * 0.5, 0.0, -sz * (1.0 - nose_taper) * 0.25))

    combined = trimesh.util.concatenate([rear_box, front_box])
    combined.apply_translation(part.position)
    return combined


def _build_flanged_bracket_mesh(part: PartSpec) -> trimesh.Trimesh:
    """
    Compound flanged bracket / mount builder in Z-Up space (height along Z).
    """
    sx, sy, sz = part.size
    plate_h = max(0.05, min(sz * 0.35, sz))
    flange_h = max(0.05, sz - plate_h)
    flange_w = max(0.05, sx * 0.35)

    base = trimesh.creation.box(extents=(sx, sy, plate_h))
    base.apply_translation((0.0, 0.0, -sz * 0.5 + plate_h * 0.5))

    left_rib = trimesh.creation.box(extents=(flange_w, sy, flange_h))
    left_rib.apply_translation((-sx * 0.5 + flange_w * 0.5, 0.0, -sz * 0.5 + plate_h + flange_h * 0.5))

    right_rib = trimesh.creation.box(extents=(flange_w, sy, flange_h))
    right_rib.apply_translation((sx * 0.5 - flange_w * 0.5, 0.0, -sz * 0.5 + plate_h + flange_h * 0.5))

    combined = trimesh.util.concatenate([base, left_rib, right_rib])
    combined.apply_translation(part.position)
    return combined


def _build_cylinder_mesh(part: PartSpec) -> trimesh.Trimesh:
    """Create a cylinder mesh along params.axis (x/y/z, default z); footprint and height from extents."""
    sx, sy, sz = part.size
    rot, _perm = _axis_rotation(str(part.params.get("axis", "z")))
    if rot is not None and str(part.params.get("axis", "z")).strip().lower() == "x":
        radius = max(0.025, min(sy, sz) * 0.5)
        height = max(0.05, sx)
    elif rot is not None:
        radius = max(0.025, min(sx, sz) * 0.5)
        height = max(0.05, sy)
    else:
        radius = max(0.025, min(sx, sy) * 0.5)
        height = max(0.05, sz)
    mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=24)
    if rot is not None:
        mesh.apply_transform(rot)
    mesh.apply_translation(part.position)
    return mesh


def _build_cone_mesh(part: PartSpec) -> trimesh.Trimesh:
    """Create a cone mesh along params.axis (x/y/z, default z); base radius from planar extents."""
    sx, sy, sz = part.size
    axis = str(part.params.get("axis", "z")).strip().lower()
    rot, _perm = _axis_rotation(axis)
    if axis == "x":
        radius = max(0.025, min(sy, sz) * 0.5)
        height = max(0.05, sx)
    elif axis == "y":
        radius = max(0.025, min(sx, sz) * 0.5)
        height = max(0.05, sy)
    else:
        radius = max(0.025, min(sx, sy) * 0.5)
        height = max(0.05, sz)
    mesh = trimesh.creation.cone(radius=radius, height=height, sections=24)
    mesh.apply_translation((0.0, 0.0, -height * 0.5))
    if rot is not None:
        mesh.apply_transform(rot)
    mesh.apply_translation(part.position)
    return mesh


def _build_revolve_mesh(part: PartSpec) -> trimesh.Trimesh:
    """
    Lathe a 2D profile into a smooth body of revolution (Z-Up).
    params.profile: [[radius_frac, length_frac], ...] fractions in [0, 1] (default teardrop).
    params.axis: 'x' (fuselage-style), 'y', or 'z' (default).
    """
    sx, sy, sz = part.size
    axis = str(part.params.get("axis", "z")).strip().lower()
    rot, _perm = _axis_rotation(axis)
    if axis == "x":
        length, r_max = max(0.05, sx), min(sy, sz) * 0.5
    elif axis == "y":
        length, r_max = max(0.05, sy), min(sx, sz) * 0.5
    else:
        length, r_max = max(0.05, sz), min(sx, sy) * 0.5
    default_profile = [(0.0, 0.0), (0.35, 0.08), (0.8, 0.3), (1.0, 0.5), (0.9, 0.75), (0.55, 0.92), (0.0, 1.0)]
    raw_profile = part.params.get("profile")
    pts: List[Tuple[float, float]] = []
    if isinstance(raw_profile, (list, tuple)) and len(raw_profile) >= 2:
        for entry in raw_profile[:32]:
            if isinstance(entry, (list, tuple)) and len(entry) == 2:
                r_frac = max(0.0, min(1.0, float(entry[0])))
                t_frac = max(0.0, min(1.0, float(entry[1])))
                pts.append((r_frac * r_max, t_frac * length))
        pts.sort(key=lambda p: p[1])
    else:
        pts = [(r * r_max, t * length) for r, t in default_profile]
    if pts[0][0] > 1e-6:
        pts.insert(0, (0.0, pts[0][1]))
    if pts[-1][0] > 1e-6:
        pts.append((0.0, pts[-1][1]))
    mesh = trimesh.creation.revolve(pts, sections=32)
    mesh.apply_translation((0.0, 0.0, -length * 0.5))
    if rot is not None:
        mesh.apply_transform(rot)
    mesh.apply_translation(part.position)
    return mesh


def _superellipse_ring(width: float, height: float, corner: float, segments: int) -> List[Tuple[float, float]]:
    """Return a closed superellipse cross-section in the ring plane (u, v)."""
    segments = max(8, min(96, int(segments)))
    corner = max(0.0, min(1.0, float(corner)))
    exponent = 2.0 if corner <= 0.0 else 2.0 + 10.0 * corner
    pts: List[Tuple[float, float]] = []
    for i in range(segments):
        ang = 2.0 * math.pi * i / segments
        c = math.cos(ang)
        s = math.sin(ang)
        u = math.copysign(abs(c) ** (2.0 / exponent), c) * width
        v = math.copysign(abs(s) ** (2.0 / exponent), s) * height
        pts.append((u, v))
    return pts

def _loft_sections(part: PartSpec) -> List[Tuple[float, float, float, float]]:
    """Parse params.sections into sorted (t, width_frac, height_frac, corner_frac) stations."""
    raw = part.params.get("sections")
    stations: List[Tuple[float, float, float, float]] = []
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        for entry in raw[:32]:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                t = max(0.0, min(1.0, float(entry[0])))
                wf = max(0.01, min(1.0, float(entry[1])))
                hf = max(0.01, min(1.0, float(entry[2]))) if len(entry) > 2 else wf
                cf = max(0.0, min(1.0, float(entry[3]))) if len(entry) > 3 else 0.35
                stations.append((t, wf, hf, cf))
        stations.sort(key=lambda e: e[0])
        if stations[0][0] > 0.0:
            stations.insert(0, (0.0, stations[0][1], stations[0][2], stations[0][3]))
        if stations[-1][0] < 1.0:
            stations.append((1.0, stations[-1][1], stations[-1][2], stations[-1][3]))
    else:
        stations = [
            (0.0, 0.12, 0.2, 0.6),
            (0.1, 0.6, 0.7, 0.4),
            (0.45, 1.0, 1.0, 0.35),
            (0.8, 0.85, 0.9, 0.35),
            (1.0, 0.3, 0.45, 0.5),
        ]
    return stations

def _build_loft_mesh(part: PartSpec) -> trimesh.Trimesh:
    """
    Skin a smooth lofted body between superellipse cross-sections (Z-Up).
    params.axis: 'x' (default), 'y', or 'z'; the ring plane is perpendicular to the axis.
    params.sections: [[t_frac, width_frac, height_frac, corner_frac], ...] fractions in [0, 1].
    params.segments: ring resolution (default 24).
    """
    sx, sy, sz = part.size
    axis = str(part.params.get("axis", "x")).strip().lower()
    segments = int(part.params.get("segments", 24))
    rot, _perm = _axis_rotation(axis)
    if axis == "x":
        length, w_full, h_full = max(0.05, sx), max(0.05, sy), max(0.05, sz)
    elif axis == "y":
        length, w_full, h_full = max(0.05, sy), max(0.05, sz), max(0.05, sx)
    else:
        axis = "z"
        length, w_full, h_full = max(0.05, sz), max(0.05, sx), max(0.05, sy)
    stations = _loft_sections(part)
    rings = [
        _superellipse_ring(w_full * 0.5 * wf, h_full * 0.5 * hf, cf, segments)
        for _t, wf, hf, cf in stations
    ]
    verts: List[Tuple[float, float, float]] = []
    faces: List[Tuple[int, int, int]] = []
    ring_len = len(rings[0])
    base = length * -0.5
    for idx, (t, _wf, _hf, _cf) in enumerate(stations):
        zt = base + t * length
        for (u, v) in rings[idx]:
            verts.append((u, v, zt))
    for i in range(len(stations) - 1):
        row_a = i * ring_len
        row_b = (i + 1) * ring_len
        for k in range(ring_len):
            k2 = (k + 1) % ring_len
            a, b = row_a + k, row_a + k2
            c, d = row_b + k2, row_b + k
            faces.append((a, b, c))
            faces.append((a, c, d))
    start_center = len(verts)
    verts.append((0.0, 0.0, base + stations[0][0] * length))
    end_center = len(verts)
    verts.append((0.0, 0.0, base + stations[-1][0] * length))
    for k in range(ring_len):
        k2 = (k + 1) % ring_len
        faces.append((start_center, 0 + k2, 0 + k))
        faces.append((end_center, (len(stations) - 1) * ring_len + k, (len(stations) - 1) * ring_len + k2))
    mesh = trimesh.Trimesh(vertices=np.array(verts), faces=np.array(faces), process=True)
    if mesh.volume < 0:
        mesh.invert()
    if rot is not None:
        mesh.apply_transform(rot)
    mesh.apply_translation(part.position)
    return mesh

def _build_wing_mesh(part: PartSpec) -> trimesh.Trimesh:
    """
    Tapered, swept, dihedral wing built as an 8-vertex prism in Z-Up space.
    Horizontal: chord along X, span along Y, thickness along Z.
    params.orientation='vertical': span along Z (tail fin), thickness along Y.
    params: tip ('left'/'right'), tip_chord_frac, sweep_frac (rearward), dihedral_frac, tip_thick_frac.
    """
    sx, sy, sz = part.size
    orientation = str(part.params.get("orientation", "horizontal")).strip().lower()
    tip_chord_frac = max(0.1, min(1.0, float(part.params.get("tip_chord_frac", part.params.get("taper", 0.4)))))
    sweep_frac = max(0.0, min(0.9, float(part.params.get("sweep_frac", part.params.get("sweep", 0.3)))))
    dihedral_frac = max(0.0, min(0.45, float(part.params.get("dihedral_frac", part.params.get("dihedral", 0.0)))))
    tip_thick_frac = max(0.3, min(1.0, float(part.params.get("tip_thick_frac", 0.6))))
    tip_direction = str(part.params.get("tip", "right")).strip().lower()

    tip_chord = sx * tip_chord_frac
    sweep = sx * min(sweep_frac, 1.0 - tip_chord_frac)
    tip_center_x = sx * 0.5 - sweep - tip_chord * 0.5
    root_center_x = 0.0

    if orientation == "vertical":
        span, thick = sz, sy
        dihedral = 0.0
    else:
        span, thick = sy, sz
        dihedral = sz * dihedral_frac

    root_thick = thick - (dihedral if orientation != "vertical" else 0.0)
    tip_thick = root_thick * tip_thick_frac
    if orientation == "vertical":
        root_span, tip_span = -span * 0.5, span * 0.5
        root_thick_center, tip_thick_center = 0.0, 0.0
    else:
        sign = -1.0 if tip_direction == "left" else 1.0
        root_span, tip_span = -sign * span * 0.5, sign * span * 0.5
        root_thick_center, tip_thick_center = -dihedral * 0.5, dihedral * 0.5

    root_half_chord = sx * 0.5
    tip_half_chord = tip_chord * 0.5
    root_half_thick = root_thick * 0.5
    tip_half_thick = tip_thick * 0.5

    def _corner(cx: float, s: float, t: float) -> Tuple[float, float, float]:
        if orientation == "vertical":
            return (cx, t, s)
        return (cx, s, t)

    root_c = (
        _corner(root_center_x - root_half_chord, root_span, root_thick_center - root_half_thick),
        _corner(root_center_x + root_half_chord, root_span, root_thick_center - root_half_thick),
        _corner(root_center_x + root_half_chord, root_span, root_thick_center + root_half_thick),
        _corner(root_center_x - root_half_chord, root_span, root_thick_center + root_half_thick),
    )
    tip_c = (
        _corner(tip_center_x - tip_half_chord, tip_span, tip_thick_center - tip_half_thick),
        _corner(tip_center_x + tip_half_chord, tip_span, tip_thick_center - tip_half_thick),
        _corner(tip_center_x + tip_half_chord, tip_span, tip_thick_center + tip_half_thick),
        _corner(tip_center_x - tip_half_chord, tip_span, tip_thick_center + tip_half_thick),
    )
    vertices = list(root_c) + list(tip_c)
    faces = [
        [0, 1, 2, 3],
        [7, 6, 5, 4],
        [0, 4, 5, 1],
        [1, 5, 6, 2],
        [2, 6, 7, 3],
        [3, 7, 4, 0],
    ]
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    if mesh.volume < 0:
        mesh.invert()
    mesh.apply_translation(part.position)
    return mesh


COMPOUND_BUILDERS: Dict[str, Callable[[PartSpec], trimesh.Trimesh]] = {
    "wheel_hub": _build_wheel_hub_mesh,
    "wheel": _build_wheel_hub_mesh,
    "rotor_assembly": _build_rotor_assembly_mesh,
    "rotor": _build_rotor_assembly_mesh,
    "fuselage": _build_tapered_fuselage_mesh,
    "cabin": _build_tapered_fuselage_mesh,
    "flanged_bracket": _build_flanged_bracket_mesh,
    "bracket": _build_flanged_bracket_mesh,
    "cylinder": _build_cylinder_mesh,
    "sphere": _build_sphere_mesh,
    "cone": _build_cone_mesh,
    "revolve": _build_revolve_mesh,
    "lathe": _build_revolve_mesh,
    "loft": _build_loft_mesh,
    "wing": _build_wing_mesh,
}


def build_part_mesh(part: PartSpec) -> trimesh.Trimesh:
    """Build a trimesh geometry for a valid PartSpec, falling back to a box for unknown kinds."""
    kind_key = (part.kind or "").strip().lower()
    if _cad_kernel is not None and kind_key in _cad_kernel.KERNEL_KINDS:
        kernel_mesh = _cad_kernel.build_kernel_mesh(part)
        if kernel_mesh is not None:
            return kernel_mesh
    builder = COMPOUND_BUILDERS.get(kind_key)
    if builder is not None:
        return builder(part)
    return _build_box_mesh(part.size, part.position)


def build_ghost_mesh(failed: FailedPartRecord) -> trimesh.Trimesh:
    """Build a placeholder box mesh at the failed part's snapped position and dimensions."""
    return _build_box_mesh(failed.size, failed.position)


def assemble_and_export(
    blueprint: AssemblyBlueprint,
    built_parts: Dict[str, trimesh.Trimesh],
    failed_records: List[FailedPartRecord],
    output_dir: Path,
    version_tag: str = "v1",
) -> Tuple[Path, Path, AssemblyManifest]:
    """
    Assemble valid part meshes and ghost_<part_id> meshes into a Z-Up .glb scene,
    validate connectivity/collisions/quality score, and write a sidecar .json manifest.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{blueprint.model_name}_{version_tag}"
    glb_path = output_dir / f"{stem}.glb"
    manifest_path = output_dir / f"{stem}.json"

    failed_ids = {rec.id for rec in failed_records}
    succeeded_parts: List[PartSpec] = [p for p in blueprint.parts if p.id not in failed_ids]

    # Ensure every part not explicitly in built_parts either has a failed record or fallback mesh
    normalized_failed: List[FailedPartRecord] = list(failed_records)
    existing_failed_ids = {r.id for r in normalized_failed}
    for p in blueprint.parts:
        if p.id not in built_parts and p.id not in existing_failed_ids:
            rec = FailedPartRecord(
                id=p.id,
                label=p.label,
                reason="missing_output",
                size=p.size,
                position=p.position,
                explode=p.explode,
                is_container=p.is_container,
            )
            normalized_failed.append(rec)
            existing_failed_ids.add(p.id)
            succeeded_parts = [sp for sp in succeeded_parts if sp.id != p.id]

    scene = trimesh.Scene()

    for part in succeeded_parts:
        mesh = built_parts.get(part.id)
        if mesh is None:
            mesh = build_part_mesh(part)
        scene.add_geometry(mesh, node_name=part.id, geom_name=part.id)

    for rec in normalized_failed:
        ghost_mesh = build_ghost_mesh(rec)
        scene.add_geometry(
            ghost_mesh,
            node_name=rec.ghost_node_name,
            geom_name=rec.ghost_node_name,
        )

    scene.export(file_obj=str(glb_path), file_type="glb")

    conn_ratio, disconnected_ids = compute_connectivity_ratio(
        succeeded_parts,
        tolerance=CONNECTIVITY_TOLERANCE,
    )
    warnings, _rejects = evaluate_collisions(succeeded_parts)
    _ = compute_bbox_waste_ratio(succeeded_parts)
    quality_score = compute_recipe_quality_score(
        succeeded_parts,
        connected_ratio=conn_ratio,
        max_part_budget=blueprint.max_parts,
    )

    status = "partial_fidelity" if normalized_failed else "full_fidelity"
    note_parts: List[str] = []
    if normalized_failed:
        note_parts.append(f"Partial build: {len(normalized_failed)} part(s) failed; ghosts injected.")
    if disconnected_ids:
        note_parts.append(f"Disconnected parts (>0.06m): {', '.join(disconnected_ids)}.")
    if warnings:
        note_parts.append(f"Collision warnings (IoU 0.15-0.30): {len(warnings)} pair(s).")

    manifest = AssemblyManifest(
        model_name=blueprint.model_name,
        shape_type=blueprint.shape_type,
        up_axis="Z",
        status=status,
        parts=succeeded_parts,
        failed_parts=normalized_failed,
        collision_warnings=warnings,
        disconnected_parts=disconnected_ids,
        quality_score=round(quality_score, 4),
        note=" ".join(note_parts) if note_parts else "Assembled cleanly in Z-Up space.",
    )

    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return glb_path, manifest_path, manifest


def load_manifest(manifest_path: Path) -> Dict[str, Any]:
    """Read a saved JSON manifest back from disk."""
    return json.loads(manifest_path.read_text(encoding="utf-8"))
