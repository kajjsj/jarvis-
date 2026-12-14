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


def _build_cylinder_mesh(part: PartSpec) -> trimesh.Trimesh:
    """Create a vertical (Z-axis) cylinder mesh; footprint from X/Y extents, height from Z."""
    sx, sy, sz = part.size
    radius = max(0.025, min(sx, sy) * 0.5)
    mesh = trimesh.creation.cylinder(radius=radius, height=max(0.05, sz), sections=24)
    mesh.apply_translation(part.position)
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

    combined = trimesh.util.concatenate([tire, hub])
    combined.apply_translation(part.position)
    return combined


def _build_rotor_assembly_mesh(part: PartSpec) -> trimesh.Trimesh:
    """
    Compound rotor mast + hub + blades builder in Z-Up space (horizontal rotor plane X-Y, mast along Z).
    """
    sx, sy, sz = part.size
    blade_count = int(part.params.get("blade_count", part.params.get("blades", 2)))
    blade_count = max(1, min(8, blade_count))
    rotor_span = max(0.20, float(part.params.get("length", max(sx, sy))))
    blade_len = max(0.08, rotor_span * 0.5)
    blade_chord = max(0.05, min(sx, sy) * 0.12)
    blade_thick = max(0.05, sz * 0.25)
    mast_h = max(0.05, sz)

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
}


def build_part_mesh(part: PartSpec) -> trimesh.Trimesh:
    """Build a trimesh geometry for a valid PartSpec, falling back to a box for unknown kinds."""
    kind_key = (part.kind or "").strip().lower()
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
