import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from Backend.Core.state_store import JarvisStateStore, utc_now_iso

DEFAULT_WORKSPACE_DIR = os.path.join(os.getcwd(), "Data", "workspace")
ALLOWED_IMPORT_EXTS = {
    ".stl",
    ".obj",
    ".ply",
    ".glb",
    ".gltf",
    ".step",
    ".stp",
    ".blend",
    ".py",
}
BLOCKED_SCRIPT_TOKENS = (
    "import",
    "from",
    "eval(",
    "exec(",
    "os.system",
    "subprocess",
    "open(",
)

@dataclass
class ParametricModelSpec:
    name: str
    category: str = "parametric_part"
    parameters: Dict[str, Any] = field(default_factory=dict)
    export_format: str = "glb"

class LocalCadPipeline:
    """Free, local-first parametric 3D/CAD & Blender workflow helper."""
    
    def __init__(
         self,
         store: JarvisStateStore,
         workspace_dir: str = DEFAULT_WORKSPACE_DIR,
         blender_exe: Optional[str] = None,
     ):
         self.store = store
         self.workspace_dir = Path(workspace_dir).resolve()
         self.models_dir = (self.workspace_dir / "models").resolve()
         self.models_dir.mkdir(parents=True, exist_ok=True)
         self.blender_exe = blender_exe or os.getenv("BLENDER_EXE") or shutil.which("blender")
         self._init_versions_table()

    def _init_versions_table(self) -> None:
         with self.store._connect() as conn:
             conn.execute(
                 """
                 CREATE TABLE IF NOT EXISTS model_versions (
                     id INTEGER PRIMARY KEY AUTOINCREMENT,
                     model_name TEXT NOT NULL,
                     version_num INTEGER NOT NULL,
                     category TEXT NOT NULL,
                     parameters_json TEXT NOT NULL,
                     export_format TEXT NOT NULL,
                     artifact_path TEXT NOT NULL,
                     script_path TEXT NOT NULL,
                     notes TEXT,
                     created_at TEXT NOT NULL,
                     UNIQUE(model_name, version_num)
                 );
                 """
             )

    def _safe_resolve_under_models(self, filename: str) -> Path:
         clean_name = Path(filename).name
         target = (self.models_dir / clean_name).resolve()
         if target.parent != self.models_dir:
             raise ValueError("Invalid model artifact filename.")
         return target

    def inspect_imported_artifact(self, file_path: str) -> Dict[str, Any]:
         """Treats imported 3D/CAD files or scripts as untrusted artifacts before use."""
         src = Path(file_path).resolve()
         if not src.exists() or not src.is_file():
             return {"safe": False, "reason": "file_not_found"}
         ext = src.suffix.lower()
         if ext not in ALLOWED_IMPORT_EXTS:
             return {"safe": False, "reason": f"unsupported_extension:{ext}"}
         if ext == ".py":
             try:
                 content = src.read_text(encoding="utf-8", errors="replace")
             except Exception as exc:
                 return {"safe": False, "reason": f"read_error:{exc}"}
             for token in BLOCKED_SCRIPT_TOKENS:
                is_import_statement = token in {"import", "from"} and re.search(
                    rf"\b{re.escape(token)}\s+", content
                )
                if is_import_statement or (token not in {"import", "from"} and token in content):
                     return {"safe": False, "reason": f"blocked_script_token:{token}"}
         return {
             "safe": True,
             "path": str(src),
             "extension": ext,
             "size_bytes": src.stat().st_size,
         }

    def get_next_version(self, model_name: str) -> int:
         with self.store._connect() as conn:
             row = conn.execute(
                 "SELECT COALESCE(MAX(version_num), 0) AS max_v FROM model_versions WHERE model_name = ?",
                 (model_name,),
             ).fetchone()
         return int(row["max_v"] if row else 0) + 1

    @staticmethod
    def _resolve_dimensions(params: Dict[str, Any]) -> Tuple[float, float, float]:
         """Normalize either unit dimensions (width/depth/height) or *_mm dimensions to model units."""
         if any(k in params for k in ("width", "depth", "height")):
             w = float(params.get("width", 1.0))
             d = float(params.get("depth", 1.0))
             h = float(params.get("height", 1.0))
         else:
             w = float(params.get("length_mm", 100.0)) / 100.0
             d = float(params.get("width_mm", 60.0)) / 100.0
             h = float(params.get("thickness_mm", 30.0)) / 100.0
         return max(w, 0.01), max(d, 0.01), max(h, 0.01)

    def _export_trimesh_artifact(
        self,
        safe_model: str,
        version_num: int,
        category: str,
        params: Dict[str, Any],
        artifact_path: Path,
        manifest_path: Path,
    ) -> bool:
        """Build real 3D geometry via trimesh and write a sidecar viewer3d manifest."""
        ext = artifact_path.suffix.lstrip(".").lower()
        if ext not in ("glb", "gltf", "stl", "obj", "ply"):
            return False

        try:
            import numpy as np  # type: ignore
            import trimesh  # type: ignore
            from trimesh.transformations import euler_matrix  # type: ignore
        except ImportError:
            return False

        w, d, h = self._resolve_dimensions(params)
        kind_hint = f"{category} {params.get('type', '')} {safe_model}".lower()

        def _vec3(val: Any, default: tuple[float, float, float]) -> np.ndarray:
            if isinstance(val, (list, tuple)) and len(val) >= 3:
                try:
                    return np.array([float(val[0]), float(val[1]), float(val[2])], dtype=np.float64)
                except (TypeError, ValueError):
                    pass
            return np.array(default, dtype=np.float64)

        def _make_primitive(shape: str, extents: np.ndarray, segments: int = 24):
            s = (shape or "box").strip().lower()
            ex = max(float(extents[0]), 1e-4)
            ey = max(float(extents[1]), 1e-4)
            ez = max(float(extents[2]), 1e-4)
            if s in ("plane", "sheet", "plate", "surface"):
                t = float(params.get("thickness", min(ez, 0.005) if "thickness" not in params else ez))
                t = max(t, 0.001)
                return trimesh.creation.box(extents=[ex, t, ey])
            if s in ("cylinder", "tube", "wheel", "axle", "limb", "arm", "leg", "torso"):
                radius = max(min(ex, ez) * 0.5, 1e-3)
                height = max(ey, 1e-3)
                return trimesh.creation.cylinder(radius=radius, height=height, sections=segments)
            if s in ("sphere", "ball", "head", "orb"):
                radius = max(min(ex, ey, ez) * 0.5, 1e-3)
                return trimesh.creation.icosphere(subdivisions=2, radius=radius)
            if s in ("cone", "pyramid", "roof", "nose"):
                radius = max(min(ex, ez) * 0.5, 1e-3)
                height = max(ey, 1e-3)
                return trimesh.creation.cone(radius=radius, height=height, sections=4 if s == "pyramid" else segments)
            return trimesh.creation.box(extents=[ex, ey, ez])

        def _add_part(
            scene_obj,
            meta_list: List[Dict[str, Any]],
            part_id: str,
            label: str,
            shape: str,
            extents: Any,
            offset: Any = (0.0, 0.0, 0.0),
            rotation_deg: Any = (0.0, 0.0, 0.0),
            explode: Any = (0.0, 0.0, 0.0),
            color: Any = None,
        ) -> None:
            mesh = _make_primitive(shape, _vec3(extents, (1.0, 1.0, 1.0)))
            rot = _vec3(rotation_deg, (0.0, 0.0, 0.0))
            if np.any(np.abs(rot) > 1e-9):
                rx, ry, rz = np.radians(rot)
                mesh.apply_transform(euler_matrix(rx, ry, rz, axes="sxyz"))
            off = _vec3(offset, (0.0, 0.0, 0.0))
            if np.any(np.abs(off) > 1e-9):
                mesh.apply_translation(off.tolist())
            if isinstance(color, (list, tuple)) and len(color) in (3, 4):
                try:
                    rgba = [int(max(0, min(255, float(c) * 255 if float(c) <= 1.0 else float(c)))) for c in color]
                    if len(rgba) == 3:
                        rgba.append(255)
                    mesh.visual.face_colors = rgba
                except (TypeError, ValueError):
                    pass
            if len(mesh.faces) > 0:
                mesh.fix_normals()
            scene_obj.add_geometry(mesh, node_name=part_id, geom_name=part_id)
            exp_v = _vec3(explode, (0.0, 0.0, 0.0))
            meta_list.append(
                {
                    "id": part_id,
                    "label": label,
                    "explode": [round(float(exp_v[0]), 4), round(float(exp_v[1]), 4), round(float(exp_v[2]), 4)],
                }
            )

        scene = trimesh.Scene()
        parts_meta: List[Dict[str, Any]] = []
        raw_parts = params.get("parts") or params.get("subparts")

        if isinstance(raw_parts, list) and len(raw_parts) > 0:
            for idx, p_item in enumerate(raw_parts):
                if not isinstance(p_item, dict):
                    continue
                pid = str(p_item.get("id") or p_item.get("name") or f"part_{idx + 1}")
                plabel = str(p_item.get("label") or pid.replace("_", " ").title())
                _add_part(
                    scene,
                    parts_meta,
                    part_id=pid,
                    label=plabel,
                    shape=str(p_item.get("shape") or p_item.get("geometry") or "box"),
                    extents=p_item.get("extents") or p_item.get("dimensions") or [w, h, d],
                    offset=p_item.get("offset") or p_item.get("position") or [0.0, 0.0, 0.0],
                    rotation_deg=p_item.get("rotation_deg") or p_item.get("rotation") or [0.0, 0.0, 0.0],
                    explode=p_item.get("explode") or p_item.get("explode_vector") or [0.0, 0.0, 0.0],
                    color=p_item.get("color") or p_item.get("material_color"),
                )
        elif any(k in kind_hint for k in ("pyramid",)):
            cx = float(params.get("center_x", 0.0))
            cy = float(params.get("center_y", 0.0))
            cz = float(params.get("center_z", 0.0))
            base_z = float(params.get("base_z", cz - h * 0.5))
            apex_z = float(params.get("apex_z", base_z + h))
            x0, x1 = cx - (w * 0.5), cx + (w * 0.5)
            z0, z1 = cy - (d * 0.5), cy + (d * 0.5)
            vertices = np.array(
                [
                    [x0, base_z, z0],
                    [x1, base_z, z0],
                    [x1, base_z, z1],
                    [x0, base_z, z1],
                    [cx, apex_z, cy],
                ],
                dtype=np.float64,
            )
            faces = np.array(
                [
                    [0, 3, 2],
                    [0, 2, 1],
                    [0, 1, 4],
                    [1, 2, 4],
                    [2, 3, 4],
                    [3, 0, 4],
                ],
                dtype=np.int64,
            )
            pyr_mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
            pyr_mesh.fix_normals()
            scene.add_geometry(pyr_mesh, node_name="pyramid_body", geom_name="pyramid_body")
            parts_meta.append({"id": "pyramid_body", "label": "Pyramid Body", "explode": [0.0, 0.0, 0.0]})
        elif any(k in kind_hint for k in ("plane", "sheet", "plate", "ground", "floor")):
            sheet_t = float(params.get("thickness", 0.005))
            _add_part(
                scene,
                parts_meta,
                part_id="plane_surface",
                label="Plane Surface",
                shape="plane",
                extents=[w, d, sheet_t],
                offset=[0.0, 0.0, 0.0],
                explode=[0.0, 0.0, 0.0],
                color=[0.35, 0.65, 0.90, 1.0],
            )
        elif any(k in kind_hint for k in ("car", "vehicle", "truck", "rover")):
            length = max(d, w * 1.6)
            body_w = w
            body_h = max(h * 0.45, 0.25)
            cabin_h = max(h * 0.35, 0.2)
            wheel_r = max(min(body_w * 0.22, body_h * 0.65), 0.12)
            wheel_w = max(body_w * 0.14, 0.08)

            _add_part(scene, parts_meta, "chassis", "Chassis", "box", [body_w, body_h, length], [0.0, wheel_r + body_h * 0.4, 0.0], explode=[0.0, -0.2, 0.0])
            _add_part(scene, parts_meta, "cabin", "Cabin", "box", [body_w * 0.78, cabin_h, length * 0.48], [0.0, wheel_r + body_h * 0.85 + cabin_h * 0.5, -length * 0.06], explode=[0.0, 0.45, 0.0])
            for side_name, sx in (("left", -1.0), ("right", 1.0)):
                for axle_name, az in (("front", length * 0.3), ("rear", -length * 0.3)):
                    _add_part(
                        scene,
                        parts_meta,
                        f"wheel_{axle_name}_{side_name}",
                        f"{axle_name.title()} {side_name.title()} Wheel",
                        "cylinder",
                        [wheel_r * 2.0, wheel_w, wheel_r * 2.0],
                        [sx * (body_w * 0.5 + wheel_w * 0.35), wheel_r, az],
                        rotation_deg=[0.0, 0.0, 90.0],
                        explode=[sx * 0.35, 0.0, az * 0.25],
                    )
        elif any(k in kind_hint for k in ("human", "character", "person", "mannequin", "figure")):
            total_h = max(h, 1.2)
            head_r = total_h * 0.075
            torso_h = total_h * 0.36
            torso_w = total_h * 0.22
            leg_h = total_h * 0.42
            arm_h = total_h * 0.34
            limb_r = total_h * 0.042

            leg_center_y = leg_h * 0.5
            torso_center_y = leg_h + torso_h * 0.5
            head_center_y = leg_h + torso_h + head_r * 1.15

            _add_part(scene, parts_meta, "head", "Head", "sphere", [head_r * 2.0] * 3, [0.0, head_center_y, 0.0], explode=[0.0, 0.45, 0.0])
            _add_part(scene, parts_meta, "torso", "Torso", "box", [torso_w, torso_h, torso_w * 0.55], [0.0, torso_center_y, 0.0], explode=[0.0, 0.0, 0.0])
            for side_name, sx in (("left", -1.0), ("right", 1.0)):
                _add_part(
                    scene,
                    parts_meta,
                    f"arm_{side_name}",
                    f"{side_name.title()} Arm",
                    "cylinder",
                    [limb_r * 2.0, arm_h, limb_r * 2.0],
                    [sx * (torso_w * 0.5 + limb_r * 1.2), torso_center_y + (torso_h * 0.45 - arm_h * 0.5), 0.0],
                    explode=[sx * 0.35, 0.1, 0.0],
                )
                _add_part(
                    scene,
                    parts_meta,
                    f"leg_{side_name}",
                    f"{side_name.title()} Leg",
                    "cylinder",
                    [limb_r * 2.2, leg_h, limb_r * 2.2],
                    [sx * (torso_w * 0.26), leg_center_y, 0.0],
                    explode=[sx * 0.25, -0.25, 0.0],
                )
        elif any(k in kind_hint for k in ("assembly", "bracket")):
            _add_part(scene, parts_meta, "base_plate", "Base Plate", "box", [w, h * 0.35, d], [0.0, 0.0, 0.0], explode=[0.0, -0.35, 0.0])
            r = max(min(w, d) * 0.14, 0.05)
            boss_h = max(h * 0.65, 0.1)
            _add_part(scene, parts_meta, "left_boss", "Left Boss", "cylinder", [r * 2.0, boss_h, r * 2.0], [-w * 0.32, (h * 0.175) + (boss_h * 0.5), 0.0], explode=[-0.45, 0.55, 0.0])
            _add_part(scene, parts_meta, "right_boss", "Right Boss", "cylinder", [r * 2.0, boss_h, r * 2.0], [w * 0.32, (h * 0.175) + (boss_h * 0.5), 0.0], explode=[0.45, 0.55, 0.0])
        else:
            _add_part(scene, parts_meta, "primary_body", "Primary Body", "box", [w, h, d], [0.0, 0.0, 0.0], explode=[0.0, 0.0, 0.0])

        if len(scene.geometry) == 0:
            _add_part(scene, parts_meta, "primary_body", "Primary Body", "box", [w, h, d], [0.0, 0.0, 0.0], explode=[0.0, 0.0, 0.0])

        if ext in ("glb", "gltf"):
            scene.export(file_obj=str(artifact_path), file_type=ext)
        else:
            merged = trimesh.util.concatenate(tuple(scene.geometry.values()))
            merged.export(file_obj=str(artifact_path), file_type=ext)

        manifest = {
            "name": f"{safe_model}_v{version_num}",
            "kind": category,
            "parameters": params,
            "parts": parts_meta,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return True

    def build_version(
         self,
         spec: ParametricModelSpec,
         notes: str = "",
         run_blender: bool = False,
         blender_timeout: int = 30,
     ) -> Dict[str, Any]:
         safe_model = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in spec.name).strip("_") or "model"
         version_num = self.get_next_version(safe_model)
         ext = spec.export_format.lstrip(".").lower() or "glb"
         script_path = self._safe_resolve_under_models(f"{safe_model}_v{version_num}_gen.py")
         artifact_path = self._safe_resolve_under_models(f"{safe_model}_v{version_num}.{ext}")
         manifest_path = self._safe_resolve_under_models(f"{safe_model}_v{version_num}.json")
         params_json = json.dumps(spec.parameters, indent=2, ensure_ascii=False)
         generator_code = (
             "import json\n"
             f"CATEGORY = {json.dumps(spec.category, ensure_ascii=False)}\n"
             f"MODEL_NAME = {json.dumps(safe_model, ensure_ascii=False)}\n"
             f"PARAMS = {json.dumps(spec.parameters, ensure_ascii=False)}\n"
             f"OUTPUT_PATH = {json.dumps(str(artifact_path), ensure_ascii=False)}\n"
             "\n"
             "def _dims():\n"
             "    if any(k in PARAMS for k in ('width', 'depth', 'height')):\n"
             "        return float(PARAMS.get('width', 1.0)), float(PARAMS.get('depth', 1.0)), float(PARAMS.get('height', 1.0))\n"
             "    return (\n"
             "        float(PARAMS.get('length_mm', 100.0)) / 100.0,\n"
             "        float(PARAMS.get('width_mm', 60.0)) / 100.0,\n"
             "        float(PARAMS.get('thickness_mm', 30.0)) / 100.0,\n"
             "    )\n"
             "\n"
             "def main():\n"
             "    try:\n"
             "        import bpy  # type: ignore\n"
             "        bpy.ops.wm.read_factory_settings(use_empty=True)\n"
             "        w, d, h = _dims()\n"
             "        if 'pyramid' in CATEGORY.lower() or 'pyramid' in MODEL_NAME.lower():\n"
             "            cx = float(PARAMS.get('center_x', w * 0.5))\n"
             "            cy = float(PARAMS.get('center_y', d * 0.5))\n"
             "            bz = float(PARAMS.get('base_z', 0.0))\n"
             "            az = float(PARAMS.get('apex_z', bz + h))\n"
             "            verts = [\n"
             "                (cx - w * 0.5, cy - d * 0.5, bz),\n"
             "                (cx + w * 0.5, cy - d * 0.5, bz),\n"
             "                (cx + w * 0.5, cy + d * 0.5, bz),\n"
             "                (cx - w * 0.5, cy + d * 0.5, bz),\n"
             "                (cx, cy, az),\n"
             "            ]\n"
             "            faces = [(0, 3, 2, 1), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]\n"
             "            mesh = bpy.data.meshes.new('pyramid_mesh')\n"
             "            mesh.from_pydata(verts, [], faces)\n"
             "            mesh.update()\n"
             "            obj = bpy.data.objects.new('pyramid_body', mesh)\n"
             "            bpy.context.collection.objects.link(obj)\n"
             "            bpy.context.view_layer.objects.active = obj\n"
             "            obj.select_set(True)\n"
             "        else:\n"
             "            bpy.ops.mesh.primitive_cube_add(size=1.0)\n"
             "            obj = bpy.context.active_object\n"
             "            obj.scale = (w, d, h)\n"
             "            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)\n"
             "        low = OUTPUT_PATH.lower()\n"
             "        if low.endswith('.blend'):\n"
             "            bpy.ops.wm.save_as_mainfile(filepath=OUTPUT_PATH)\n"
             "        elif low.endswith('.glb'):\n"
             "            bpy.ops.export_scene.gltf(filepath=OUTPUT_PATH, export_format='GLB')\n"
             "        elif low.endswith('.gltf'):\n"
             "            bpy.ops.export_scene.gltf(filepath=OUTPUT_PATH, export_format='GLTF_SEPARATE')\n"
             "        elif low.endswith('.obj'):\n"
             "            if hasattr(bpy.ops.wm, 'obj_export'):\n"
             "                bpy.ops.wm.obj_export(filepath=OUTPUT_PATH)\n"
             "            elif hasattr(bpy.ops.export_scene, 'obj'):\n"
             "                bpy.ops.export_scene.obj(filepath=OUTPUT_PATH)\n"
             "        elif low.endswith('.stl'):\n"
             "            if hasattr(bpy.ops.wm, 'stl_export'):\n"
             "                bpy.ops.wm.stl_export(filepath=OUTPUT_PATH)\n"
             "            elif hasattr(bpy.ops.export_mesh, 'stl'):\n"
             "                bpy.ops.export_mesh.stl(filepath=OUTPUT_PATH)\n"
             "    except ImportError:\n"
             "        with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:\n"
             "            json.dump({'spec': PARAMS, 'status': 'parametric_manifest'}, f, indent=2)\n"
             "\n"
             "if __name__ == '__main__':\n"
             "    main()\n"
         )
         script_path.write_text(generator_code, encoding="utf-8")
         blender_executed = False
         if run_blender and self.blender_exe:
             proc = subprocess.run(
                 [self.blender_exe, "--background", "--python", str(script_path)],
                 capture_output=True,
                 text=True,
                 timeout=blender_timeout,
                 check=False,
             )
             blender_executed = proc.returncode == 0
         trimesh_exported = False
         if not artifact_path.exists():
             trimesh_exported = self._export_trimesh_artifact(
                 safe_model=safe_model,
                 version_num=version_num,
                 category=spec.category,
                 params=spec.parameters,
                 artifact_path=artifact_path,
                 manifest_path=manifest_path,
             )
         if not artifact_path.exists():
             artifact_path.write_text(
                 json.dumps(
                     {
                         "model_name": safe_model,
                         "version": version_num,
                         "parameters": spec.parameters,
                         "blender_executed": blender_executed,
                     },
                     indent=2,
                 ),
                 encoding="utf-8",
             )
         now = utc_now_iso()
         with self.store._connect() as conn:
             conn.execute(
                 """
                 INSERT INTO model_versions (
                     model_name, version_num, category, parameters_json,
                     export_format, artifact_path, script_path, notes, created_at
                 )
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                 """,
                 (
                     safe_model,
                     version_num,
                     spec.category,
                     params_json,
                     ext,
                     str(artifact_path),
                     str(script_path),
                     notes,
                     now,
                 ),
             )
         return {
             "ok": True,
             "model_name": safe_model,
             "version": version_num,
             "parameters": spec.parameters,
             "artifact_path": str(artifact_path),
             "manifest_path": str(manifest_path) if manifest_path.exists() else None,
             "script_path": str(script_path),
             "trimesh_exported": trimesh_exported,
             "blender_available": bool(self.blender_exe),
             "blender_executed": blender_executed,
         }

    def list_versions(self, model_name: str) -> List[Dict[str, Any]]:
         safe_model = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in model_name).strip("_")
         with self.store._connect() as conn:
             rows = conn.execute(
                 """
                 SELECT * FROM model_versions
                 WHERE model_name = ?
                 ORDER BY version_num ASC
                 """,
                 (safe_model,),
             ).fetchall()
         return [
             {
                 "model_name": r["model_name"],
                 "version": r["version_num"],
                 "category": r["category"],
                 "parameters": json.loads(r["parameters_json"]),
                 "export_format": r["export_format"],
                 "artifact_path": r["artifact_path"],
                 "script_path": r["script_path"],
                 "notes": r["notes"],
                 "created_at": r["created_at"],
             }
             for r in rows
         ]
