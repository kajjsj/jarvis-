import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import bpy  # type: ignore
from mathutils import Vector  # type: ignore


def _parse_cli_args(argv: List[str]) -> Tuple[Path, Path, Path]:
    if "--" not in argv:
        raise ValueError("Expected '-- <spec_json> <out_glb> <out_json>' arguments.")
    tail = argv[argv.index("--") + 1 :]
    if len(tail) < 3:
        raise ValueError("Expected 3 positional arguments after '--': spec_json, out_glb, out_json.")
    return Path(tail[0]), Path(tail[1]), Path(tail[2])


def _reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _create_box_object(
    name: str,
    size_xyz: Tuple[float, float, float],
    location_xyz: Tuple[float, float, float],
) -> bpy.types.Object:
    sx, sy, sz = (max(float(v), 1e-4) for v in size_xyz)
    lx, ly, lz = (float(v) for v in location_xyz)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(lx, ly, lz))
    obj = bpy.context.active_object
    obj.name = name
    if obj.data is not None:
        obj.data.name = f"{name}_mesh"
    obj.scale = (sx, sy, sz)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return obj


def _build_scene_from_spec(
    shape_type: str,
    model_name: str,
    spec: Dict[str, Any],
) -> List[Dict[str, Any]]:
    raw_parts = spec.get("parts")
    manifest_parts: List[Dict[str, Any]] = []

    if isinstance(raw_parts, list) and raw_parts:
        for idx, part in enumerate(raw_parts):
            if not isinstance(part, dict):
                continue
            part_id = str(part.get("id") or part.get("name") or f"part_{idx + 1}")
            label = str(part.get("label") or part_id)
            size_raw = part.get("size") or part.get("extents") or [1.0, 1.0, 1.0]
            loc_raw = part.get("location") or part.get("offset") or [0.0, 0.0, 0.0]
            exp_raw = part.get("explode") or [0.0, 0.0, 0.2]

            size_xyz = (
                float(size_raw[0] if len(size_raw) > 0 else 1.0),
                float(size_raw[1] if len(size_raw) > 1 else 1.0),
                float(size_raw[2] if len(size_raw) > 2 else 1.0),
            )
            loc_xyz = (
                float(loc_raw[0] if len(loc_raw) > 0 else 0.0),
                float(loc_raw[1] if len(loc_raw) > 1 else 0.0),
                float(loc_raw[2] if len(loc_raw) > 2 else 0.0),
            )
            explode_vec = [
                float(exp_raw[0] if len(exp_raw) > 0 else 0.0),
                float(exp_raw[1] if len(exp_raw) > 1 else 0.0),
                float(exp_raw[2] if len(exp_raw) > 2 else 0.2),
            ]
            _create_box_object(part_id, size_xyz, loc_xyz)
            manifest_parts.append(
                {
                    "id": part_id,
                    "label": label,
                    "explode": explode_vec,
                }
            )
        return manifest_parts

    # Default multi-part fallback when no explicit parts list is provided
    _create_box_object("base_body", (2.0, 1.0, 0.4), (0.0, 0.0, 0.2))
    manifest_parts.append({"id": "base_body", "label": "Base Body", "explode": [0.0, 0.0, 0.0]})

    _create_box_object("upper_module", (1.1, 0.85, 0.45), (-0.1, 0.0, 0.625))
    manifest_parts.append({"id": "upper_module", "label": "Upper Module", "explode": [0.0, 0.0, 0.45]})
    return manifest_parts


def main() -> None:
    spec_path, out_glb, out_manifest = _parse_cli_args(sys.argv)
    payload = json.loads(spec_path.read_text(encoding="utf-8"))
    shape_type = str(payload.get("shape_type") or "mesh")
    model_name = str(payload.get("name") or out_glb.stem)
    spec = payload.get("spec") if isinstance(payload.get("spec"), dict) else {}

    _reset_scene()
    manifest_parts = _build_scene_from_spec(shape_type, model_name, spec)

    out_glb.parent.mkdir(parents=True, exist_ok=True)
    if not hasattr(bpy.ops.export_scene, "gltf"):
        raise RuntimeError("bpy.ops.export_scene.gltf is not available in this Blender build.")

    bpy.ops.export_scene.gltf(
        filepath=str(out_glb),
        export_format="GLB",
        use_selection=False,
    )

    manifest = {
        "name": model_name,
        "kind": shape_type,
        "parts": manifest_parts,
    }
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()