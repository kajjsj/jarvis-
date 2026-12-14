from __future__ import annotations
import json
import math
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from Backend.Tools.blender_bridge import make_blender_external_builder
from Backend.Core.path_utils import normalize_win_path

try:
    from Backend.Tools import cad_schema_math as _cad_schema
    from Backend.Tools import cad_mesh_builder as _cad_mesh
except Exception:
    _cad_schema = None
    _cad_mesh = None

ROOT_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT_DIR / "Data" / "workspace" / "models"
_BLENDER_WORKER = Path(__file__).resolve().parent / "blender_3d_builder.py"
_DEFAULT_EXTERNAL_BUILDER = object()


def build_default_external_builder(
    blender_exe: Optional[str] = None,
    timeout_sec: int = 60,
) -> Callable[[str, str, Path, Optional[Dict[str, Any]]], Tuple[Optional[str], Optional[str]]]:
    """Create the default Blender-backed builder; it can gracefully fall back to trimesh."""
    return make_blender_external_builder(
        worker_script=_BLENDER_WORKER,
        blender_exe=blender_exe,
        timeout_sec=timeout_sec,
    )


def _extract_view_delta(prompt: str) -> Dict[str, Any]:
    """Parse viewport/sticky-note instructions without touching 3D mesh files."""
    low = (prompt or "").strip().lower()
    actions: Dict[str, Any] = {}
    
    if any(k in low for k in ("explode", "open it up", "expand")):
        m = re.search(r"(\d{1,3})\s*%", low)
        if m:
            actions["explode"] = max(0.0, min(1.0, int(m.group(1)) / 100.0))
        else:
            actions["explode"] = 0.65
    elif any(k in low for k in ("assemble", "close up", "unexplode", "collapse")):
        actions["explode"] = 0.0
        
    if "wireframe" in low:
        actions["wireframe"] = not any(
            k in low for k in ("off", "disable", "hide", "solid")
        )
        
    if "label" in low:
        if any(k in low for k in ("hide", "off", "disable")):
            actions["labels"] = False
        elif any(k in low for k in ("show", "on", "enable")):
            actions["labels"] = True
            
    if any(k in low for k in ("pause rotation", "stop rotation", "freeze")):
        actions["paused"] = True
    elif any(k in low for k in ("resume rotation", "unpause", "spin")):
        actions["paused"] = False
        
    for preset in ("side", "front", "top", "iso", "reset"):
        if re.search(rf"\b{preset}(\s+view)?\b", low):
            actions["camera"] = "iso" if preset == "reset" else preset
            break
            
    focus_match = re.search(r"\bfocus(?:\s+on)?\s+(.+)", low)
    if focus_match:
        target = focus_match.group(1).strip(" .!?\"'")
        if target and target not in ("it", "this", "the model"):
            actions["focus_part"] = target
            
    if any(k in low for k in ("snapshot", "screenshot", "save png", "capture view")):
        actions["snapshot"] = True
        
    return actions


def _is_pure_view_command(prompt: str, actions: Dict[str, Any]) -> bool:
    low = (prompt or " ").strip().lower()
    build_verbs = (
        "make ", "create ", "build ", "generate ", "design ", 
        "model ", "upgrade ", "modify ", "load ",
    )
    if any(re.search(rf"\b{v}\b", low) for v in build_verbs):
        return False
    return bool(actions)


def _infer_shape_type_from_text(prompt: str) -> str:
    low = (prompt or " ").strip().lower()
    if re.search(r"\b(car|vehicle|sedan|suv|truck)\b", low):
        return "car"
    if any(k in low for k in ("gear", "spur", "sprocket", "pulley", "wheel", "rotor", "fan")):
        return "gear"
    if any(k in low for k in ("housing", "enclosure", "casing", "box", "flange", "chamber")):
        return "housing"
    if any(k in low for k in ("stand", "rack", "shelf", "table", "pedestal", "tower")):
        return "stand"
    return "bracket"


def slugify_name(name: str, fallback: str = "assembly_v1") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "", (name or "").strip()).strip("_")
    return cleaned or fallback


def _part(pid: str, label: str, size, location, explode=(0.0, 0.0, 0.4), kind: str = "box", is_container: bool = False, **params) -> Dict[str, Any]:
    entry: Dict[str, Any] = {"id": pid, "label": label, "kind": kind, "is_container": is_container, "size": list(size), "location": list(location), "explode": list(explode)}
    if params:
        entry["params"] = params
    return entry


def _sanitize_params(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    clean: Dict[str, Any] = {}
    for key, value in raw.items():
        if isinstance(value, bool) or isinstance(value, (int, float, str)) or (isinstance(value, (list, tuple)) and len(value) <= 32):
            clean[str(key)[:32]] = value
    return clean


_BUILTIN_BLUEPRINTS: Dict[str, List[Dict[str, Any]]] = {
    "helicopter": [
        _part("fuselage", "Fuselage", [2.0, 0.8, 0.7], [0.2, 0.0, 0.9], kind="fuselage"),
        _part("cockpit", "Cockpit", [0.5, 0.62, 0.5], [1.2, 0.0, 0.95], is_container=True),
        _part("exhaust", "Engine Exhaust", [0.3, 0.14, 0.14], [-0.7, 0.28, 1.1], kind="cylinder", axis="x"),
        _part("tail_boom", "Tail Boom", [1.5, 0.16, 0.16], [-1.45, 0.0, 1.05], kind="cylinder", axis="x"),
        _part("tail_fin", "Tail Fin", [0.45, 0.1, 0.7], [-2.1, 0.0, 1.5], kind="wing", orientation="vertical", tip_chord_frac=0.45, sweep_frac=0.3),
        _part("tail_rotor", "Tail Rotor", [0.35, 0.95, 0.95], [-2.2, 0.12, 1.5], kind="rotor", axis="x", blade_count=3),
        _part("rotor_mast", "Rotor Mast", [0.14, 0.14, 0.4], [0.1, 0.0, 1.45], kind="cylinder"),
        _part("main_rotor", "Main Rotor", [3.4, 3.4, 0.4], [0.1, 0.0, 1.6], kind="rotor", blade_count=4),
        _part("skid_left", "Left Skid", [1.6, 0.12, 0.08], [0.2, 0.40, 0.47]),
        _part("skid_right", "Right Skid", [1.6, 0.12, 0.08], [0.2, -0.40, 0.47]),
    ],
    "jet": [
        _part("fuselage", "Fuselage", [4.2, 1.0, 1.0], [0.0, 0.0, 1.3], kind="loft", axis="x", segments=32,
              sections=[[0.0, 0.10, 0.18, 0.75], [0.07, 0.5, 0.62, 0.5], [0.25, 0.88, 1.0, 0.4],
                        [0.55, 1.0, 0.98, 0.35], [0.82, 0.78, 0.85, 0.4], [1.0, 0.28, 0.42, 0.6]]),
        _part("windshield", "Cockpit Windshield", [0.06, 0.64, 0.34], [1.35, 0.0, 1.55], is_container=True),
        _part("wing_left", "Left Wing", [1.7, 2.3, 0.16], [-0.35, 1.65, 1.05], kind="wing", tip="right", tip_chord_frac=0.4, sweep_frac=0.45, dihedral_frac=0.15),
        _part("wing_right", "Right Wing", [1.7, 2.3, 0.16], [-0.35, -1.65, 1.05], kind="wing", tip="left", tip_chord_frac=0.4, sweep_frac=0.45, dihedral_frac=0.15),
        _part("engine_left", "Left Engine", [1.2, 0.6, 0.6], [-1.5, 0.62, 1.05], kind="revolve", axis="x",
              profile=[[0.0, 0.0], [0.7, 0.05], [1.0, 0.2], [1.0, 0.75], [0.85, 0.9], [0.0, 1.0]]),
        _part("engine_right", "Right Engine", [1.2, 0.6, 0.6], [-1.5, -0.62, 1.05], kind="revolve", axis="x",
              profile=[[0.0, 0.0], [0.7, 0.05], [1.0, 0.2], [1.0, 0.75], [0.85, 0.9], [0.0, 1.0]]),
        _part("vfin", "Tail Fin", [1.1, 0.14, 1.5], [-1.8, 0.0, 2.2], kind="wing", orientation="vertical", tip_chord_frac=0.4, sweep_frac=0.45),
        _part("htail", "Tail Plane", [0.9, 1.9, 0.12], [-1.95, 0.0, 2.95], kind="wing", tip_chord_frac=0.75, sweep_frac=0.25),
        _part("gear_nose", "Nose Gear", [0.12, 0.12, 0.8], [1.5, 0.0, 0.4], kind="cylinder"),
        _part("gear_main", "Main Gear", [0.35, 1.5, 0.7], [-1.0, 0.0, 0.45]),
    ],
    "car": [
        _part("chassis", "Chassis", [3.6, 1.6, 0.5], [0.0, 0.0, 0.55]),
        _part("cabin", "Cabin", [1.8, 1.4, 0.55], [-0.2, 0.0, 1.05]),
        _part("windshield", "Windshield", [0.12, 1.3, 0.45], [0.75, 0.0, 1.0]),
        _part("wheel_fl", "Front Left Wheel", [0.55, 0.3, 0.55], [1.2, 0.85, 0.3]),
        _part("wheel_fr", "Front Right Wheel", [0.55, 0.3, 0.55], [1.2, -0.85, 0.3]),
        _part("wheel_rl", "Rear Left Wheel", [0.55, 0.3, 0.55], [-1.2, 0.85, 0.3]),
        _part("wheel_rr", "Rear Right Wheel", [0.55, 0.3, 0.55], [-1.2, -0.85, 0.3]),
    ],
    "bus": [
        _part("body", "Bus Body", [5.0, 2.0, 1.9], [0.0, 0.0, 1.35]),
        _part("roof", "Roof", [5.0, 2.0, 0.12], [0.0, 0.0, 2.36]),
        _part("window_strip", "Window Strip", [4.6, 2.05, 0.6], [0.0, 0.0, 1.9], is_container=True),
        _part("door", "Door", [0.9, 0.08, 1.5], [1.8, 1.02, 1.1], is_container=True),
        _part("wheel_fl", "Front Left Wheel", [0.7, 0.3, 0.7], [1.8, 1.0, 0.35]),
        _part("wheel_fr", "Front Right Wheel", [0.7, 0.3, 0.7], [1.8, -1.0, 0.35]),
        _part("wheel_rl", "Rear Left Wheel", [0.7, 0.3, 0.7], [-1.8, 1.0, 0.35]),
        _part("wheel_rr", "Rear Right Wheel", [0.7, 0.3, 0.7], [-1.8, -1.0, 0.35]),
    ],
    "truck": [
        _part("cab", "Driver Cab", [1.2, 1.8, 1.4], [1.5, 0.0, 1.1]),
        _part("cargo_box", "Cargo Box", [2.6, 1.9, 1.6], [-0.8, 0.0, 1.2]),
        _part("chassis", "Chassis", [4.2, 1.4, 0.3], [0.0, 0.0, 0.45]),
        _part("wheel_fl", "Front Left Wheel", [0.6, 0.3, 0.6], [1.5, 0.85, 0.3]),
        _part("wheel_fr", "Front Right Wheel", [0.6, 0.3, 0.6], [1.5, -0.85, 0.3]),
        _part("wheel_ml", "Mid Left Wheel", [0.6, 0.3, 0.6], [-0.2, 0.85, 0.3]),
        _part("wheel_mr", "Mid Right Wheel", [0.6, 0.3, 0.6], [-0.2, -0.85, 0.3]),
        _part("wheel_rl", "Rear Left Wheel", [0.6, 0.3, 0.6], [-1.4, 0.85, 0.3]),
        _part("wheel_rr", "Rear Right Wheel", [0.6, 0.3, 0.6], [-1.4, -0.85, 0.3]),
    ],
    "house": [
        _part("walls", "Walls", [4.0, 3.0, 2.2], [0.0, 0.0, 1.1]),
        _part("roof", "Roof", [4.4, 3.4, 0.9], [0.0, 0.0, 2.6]),
        _part("door", "Door", [0.9, 0.1, 1.8], [0.0, 1.52, 0.9], is_container=True),
        _part("window_left", "Left Window", [0.8, 0.1, 0.8], [1.2, 1.52, 1.4], is_container=True),
        _part("window_right", "Right Window", [0.8, 0.1, 0.8], [-1.2, 1.52, 1.4], is_container=True),
        _part("chimney", "Chimney", [0.4, 0.4, 0.8], [1.2, 0.8, 3.3]),
    ],
    "robot": [
        _part("torso", "Torso", [0.9, 0.5, 1.1], [0.0, 0.0, 1.5]),
        _part("head", "Head", [0.45, 0.45, 0.4], [0.0, 0.0, 2.25]),
        _part("visor", "Visor", [0.3, 0.06, 0.08], [0.0, 0.24, 2.3], is_container=True),
        _part("arm_left", "Left Arm", [0.22, 0.22, 0.9], [0.62, 0.0, 1.55]),
        _part("arm_right", "Right Arm", [0.22, 0.22, 0.9], [-0.62, 0.0, 1.55]),
        _part("leg_left", "Left Leg", [0.28, 0.28, 0.95], [0.22, 0.0, 0.5]),
        _part("leg_right", "Right Leg", [0.28, 0.28, 0.95], [-0.22, 0.0, 0.5]),
    ],
    "table": [
        _part("top", "Table Top", [1.6, 0.9, 0.08], [0.0, 0.0, 0.75]),
        _part("leg_fl", "Front Left Leg", [0.08, 0.08, 0.72], [0.7, 0.38, 0.36]),
        _part("leg_fr", "Front Right Leg", [0.08, 0.08, 0.72], [0.7, -0.38, 0.36]),
        _part("leg_bl", "Back Left Leg", [0.08, 0.08, 0.72], [-0.7, 0.38, 0.36]),
        _part("leg_br", "Back Right Leg", [0.08, 0.08, 0.72], [-0.7, -0.38, 0.36]),
    ],
    "chair": [
        _part("seat", "Seat", [0.5, 0.5, 0.08], [0.0, 0.0, 0.45]),
        _part("backrest", "Backrest", [0.5, 0.08, 0.6], [0.0, -0.21, 0.8]),
        _part("leg_fl", "Front Left Leg", [0.06, 0.06, 0.42], [0.2, 0.2, 0.21]),
        _part("leg_fr", "Front Right Leg", [0.06, 0.06, 0.42], [0.2, -0.2, 0.21]),
        _part("leg_bl", "Back Left Leg", [0.06, 0.06, 0.42], [-0.2, 0.2, 0.21]),
        _part("leg_br", "Back Right Leg", [0.06, 0.06, 0.42], [-0.2, -0.2, 0.21]),
    ],
    "airplane": [
        _part("fuselage", "Fuselage", [3.2, 0.5, 0.5], [0.0, 0.0, 1.0]),
        _part("nose", "Nose Cone", [0.4, 0.4, 0.4], [1.7, 0.0, 1.0]),
        _part("wings", "Wings", [0.6, 4.2, 0.08], [0.2, 0.0, 1.05]),
        _part("tail_wings", "Tail Wings", [0.4, 1.6, 0.06], [-1.4, 0.0, 1.05]),
        _part("vertical_stabilizer", "Vertical Stabilizer", [0.5, 0.08, 0.7], [-1.4, 0.0, 1.5]),
        _part("engine_left", "Left Engine", [0.7, 0.35, 0.35], [0.3, 1.2, 0.85]),
        _part("engine_right", "Right Engine", [0.7, 0.35, 0.35], [0.3, -1.2, 0.85]),
        _part("gear_left", "Left Landing Gear", [0.15, 0.15, 0.5], [0.4, 0.3, 0.65]),
        _part("gear_right", "Right Landing Gear", [0.15, 0.15, 0.5], [0.4, -0.3, 0.65]),
    ],
    "animal": [
        _part("body", "Body", [1.0, 0.45, 0.5], [0.0, 0.0, 0.65]),
        _part("head", "Head", [0.4, 0.35, 0.35], [0.65, 0.0, 0.95]),
        _part("ear_left", "Left Ear", [0.08, 0.12, 0.2], [0.6, 0.12, 1.2]),
        _part("ear_right", "Right Ear", [0.08, 0.12, 0.2], [0.6, -0.12, 1.2]),
        _part("leg_fl", "Front Left Leg", [0.12, 0.12, 0.5], [0.35, 0.15, 0.25]),
        _part("leg_fr", "Front Right Leg", [0.12, 0.12, 0.5], [0.35, -0.15, 0.25]),
        _part("leg_bl", "Back Left Leg", [0.12, 0.12, 0.5], [-0.35, 0.15, 0.25]),
        _part("leg_br", "Back Right Leg", [0.12, 0.12, 0.5], [-0.35, -0.15, 0.25]),
        _part("tail", "Tail", [0.35, 0.08, 0.08], [-0.6, 0.0, 0.85]),
    ],
    "tree": [
        _part("trunk", "Trunk", [0.25, 0.25, 1.4], [0.0, 0.0, 0.7]),
        _part("foliage_lower", "Lower Foliage", [1.6, 1.6, 0.5], [0.0, 0.0, 1.55]),
        _part("foliage_middle", "Middle Foliage", [1.2, 1.2, 0.45], [0.0, 0.0, 2.0]),
        _part("foliage_top", "Top Foliage", [0.8, 0.8, 0.4], [0.0, 0.0, 2.4]),
    ],
}


_BLUEPRINT_KEYWORDS: Dict[str, str] = {
    r"\b(helicopter|chopper)\b": "helicopter",
    r"\b(bus)\b": "bus",
    r"\b(truck|lorry)\b": "truck",
    r"\b(house|home|building|cottage|hut)\b": "house",
    r"\b(robot|android|droid)\b": "robot",
    r"\b(table|desk)\b": "table",
    r"\b(chair|stool|seat)\b": "chair",
    r"\b(private\s+jet|business\s+jet|learjet|gulfstream|jet(?![\s-]*ski))\b": "jet",
    r"\b(airplane|aeroplane|plane)\b": "airplane",
    r"\b(dog|cat|animal|cow|horse|lion|tiger|elephant)\b": "animal",
    r"\b(tree|palm|pine)\b": "tree",
    r"\b(car|sedan|suv|vehicle)\b": "car",
}


def _match_blueprint(prompt: str) -> Optional[str]:
    low = (prompt or "").lower()
    for pattern, name in _BLUEPRINT_KEYWORDS.items():
        if re.search(pattern, low):
            return name
    return None



def _load_experience_context(
    prompt: str,
    store: Optional[Any] = None,
    session_id: str = "default",
) -> Dict[str, Any]:
    """Read preferences, learned 3D patterns, and recent history from store/brain if available."""
    ctx: Dict[str, Any] = {
        "preferred_camera": None,
        "preferred_explode": None,
        "preferred_shape": None,
        "recent_3d_patterns": [],
        "recent_prompts": [],
    }
    if store is None:
        return ctx
        
    try:
        if hasattr(store, "get_preference"):
            cam = store.get_preference("cad_default_camera")
            if isinstance(cam, str) and cam:
                ctx["preferred_camera"] = cam
            exp = store.get_preference("cad_default_explode")
            if isinstance(exp, (int, float)):
                ctx["preferred_explode"] = max(0.0, min(1.0, float(exp)))
            shp = store.get_preference("cad_preferred_shape")
            if isinstance(shp, str) and shp:
                ctx["preferred_shape"] = shp
    except Exception:
        pass
        
    try:
        if hasattr(store, "get_patterns"):
            patterns = store.get_patterns(pattern_type="cad_3d", min_confidence=0.5)
            if isinstance(patterns, list):
                ctx["recent_3d_patterns"] = patterns[:5]
                prompt_tokens = set(re.findall(r"[a-z0-9]{3,}", (prompt or "").lower()))
                best_score = 0
                for pat in patterns:
                    data = pat.get("data") if isinstance(pat, dict) else {}
                    if not isinstance(data, dict):
                        continue
                    p_shape = data.get("shape_type")
                    p_tokens = set(re.findall(r"[a-z0-9]{3,}", str(data.get("sample_prompt", "")).lower()))
                    overlap = len(prompt_tokens & p_tokens)
                    if overlap > best_score and isinstance(p_shape, str) and p_shape:
                        best_score = overlap
                        ctx["preferred_shape"] = p_shape
    except Exception:
        pass
        
    try:
        if hasattr(store, "get_recent_interactions"):
            recent = store.get_recent_interactions(session_id=session_id, limit=6)
            if isinstance(recent, list):
                ctx["recent_prompts"] = [
                    r.get("content", "")
                    for r in recent
                    if isinstance(r, dict) and r.get("role") == "user" and r.get("content")
                ]
    except Exception:
        pass
        
    return ctx


def _record_3d_experience(
    store: Optional[Any],
    session_id: str,
    prompt: str,
    payload: Dict[str, Any],
    shape_type: str,
    success: bool,
) -> None:
    """Persist learning signals into store/brain (patterns, preferences, and interaction metadata)."""
    if store is None:
        return
        
    actions = payload.get("actions") if isinstance(payload.get("actions"), dict) else {}
    source = payload.get("source") or "Local Rules"
    model_path = payload.get("model_path")
    pattern_key = f"cad_3d:{shape_type}:{re.sub(r'[^a-z0-9]+', '_', (prompt or '').lower()).strip('_')[:40] or 'general'}"
    pattern_data = {
        "shape_type": shape_type,
        "source": source,
        "has_model": bool(model_path),
        "actions": actions,
        "success": bool(success),
        "sample_prompt": (prompt or "")[:200],
    }
    
    try:
        if hasattr(store, "record_pattern"):
            store.record_pattern(
                pattern_type="cad_3d",
                pattern_key=pattern_key,
                data=pattern_data,
                confidence_delta=0.1 if success else -0.1,
            )
    except Exception:
        pass
        
    try:
        if success and hasattr(store, "set_preference"):
            if isinstance(actions.get("camera"), str) and actions["camera"]:
                store.set_preference("cad_default_camera", actions["camera"])
            if isinstance(actions.get("explode"), (int, float)) and float(actions["explode"]) > 0:
                store.set_preference("cad_default_explode", float(actions["explode"]))
            if model_path and shape_type:
                store.set_preference("cad_preferred_shape", shape_type)
    except Exception:
        pass
        
    try:
        if hasattr(store, "log_interaction"):
            store.log_interaction(
                session_id=session_id,
                channel="cad_engine",
                role="system",
                content=f"3D turn ({shape_type}, {source}): {payload.get('note', '')}",
                metadata={
                    "prompt": prompt,
                    "shape_type": shape_type,
                    "source": source,
                    "model_path": model_path,
                    "actions": actions,
                    "success": bool(success),
                },
            )
    except Exception:
        pass


def _build_bracket_parts(trimesh_mod: Any) -> Tuple[List[Tuple[str, Any]], List[Dict[str, Any]]]:
    base = trimesh_mod.creation.box(extents=[2.6, 0.36, 1.4])
    base.apply_translation([0.0, 0.0, 0.0])
    upright = trimesh_mod.creation.box(extents=[0.36, 1.5, 1.2])
    upright.apply_translation([-1.05, 0.75, 0.0])
    gusset = trimesh_mod.creation.box(extents=[0.75, 0.75, 0.24])
    gusset.apply_translation([-0.68, 0.55, 0.0])
    left_pin = trimesh_mod.creation.cylinder(radius=0.22, height=0.9, sections=24)
    left_pin.apply_translation([0.35, 0.45, -0.35])
    right_pin = trimesh_mod.creation.cylinder(radius=0.22, height=0.9, sections=24)
    right_pin.apply_translation([0.35, 0.45, 0.35])
    
    parts = [
        ("base_plate", base),
        ("vertical_wall", upright),
        ("support_rib", gusset),
        ("left_boss", left_pin),
        ("right_boss", right_pin),
    ]
    manifest_parts = [
        {"id": "base_plate", "label": "Base Plate", "explode": [0.0, -0.45, 0.0]},
        {"id": "vertical_wall", "label": "Vertical Wall", "explode": [-0.75, 0.35, 0.0]},
        {"id": "support_rib", "label": "Support Rib", "explode": [-0.35, 0.35, 0.55]},
        {"id": "left_boss", "label": "Left Boss", "explode": [0.35, 0.65, -0.75]},
        {"id": "right_boss", "label": "Right Boss", "explode": [0.35, 0.65, 0.75]},
    ]
    return parts, manifest_parts


def _build_housing_parts(trimesh_mod: Any) -> Tuple[List[Tuple[str, Any]], List[Dict[str, Any]]]:
    flange = trimesh_mod.creation.box(extents=[2.4, 0.22, 2.0])
    flange.apply_translation([0.0, -0.55, 0.0])
    body = trimesh_mod.creation.box(extents=[1.8, 1.1, 1.4])
    body.apply_translation([0.0, 0.1, 0.0])
    lid = trimesh_mod.creation.box(extents=[1.92, 0.24, 1.52])
    lid.apply_translation([0.0, 0.82, 0.0])
    port = trimesh_mod.creation.cylinder(radius=0.32, height=0.7, sections=24)
    port.apply_translation([0.0, 0.15, 0.95])
    port.apply_transform(
        trimesh_mod.transformations.rotation_matrix(math.radians(90.0), [1.0, 0.0, 0.0])
    )
    
    parts = [
        ("mounting_flange", flange),
        ("main_housing", body),
        ("top_cover", lid),
        ("front_port", port),
    ]
    manifest_parts = [
        {"id": "mounting_flange", "label": "Mounting Flange", "explode": [0.0, -0.75, 0.0]},
        {"id": "main_housing", "label": "Main Housing", "explode": [0.0, 0.0, 0.0]},
        {"id": "top_cover", "label": "Top Cover", "explode": [0.0, 0.95, 0.0]},
        {"id": "front_port", "label": "Front Port", "explode": [0.0, 0.1, 0.95]},
    ]
    return parts, manifest_parts


def _build_gear_parts(trimesh_mod: Any) -> Tuple[List[Tuple[str, Any]], List[Dict[str, Any]]]:
    hub = trimesh_mod.creation.cylinder(radius=0.55, height=0.75, sections=28)
    hub.apply_translation([0.0, 0.0, 0.0])
    rim = trimesh_mod.creation.cylinder(radius=1.45, height=0.45, sections=32)
    rim.apply_translation([0.0, 0.0, 0.0])
    
    parts: List[Tuple[str, Any]] = [
        ("center_hub", hub),
        ("outer_rim", rim),
    ]
    manifest_parts: List[Dict[str, Any]] = [
        {"id": "center_hub", "label": "Center Hub", "explode": [0.0, 0.0, 0.85]},
        {"id": "outer_rim", "label": "Outer Rim", "explode": [0.0, 0.0, -0.45]},
    ]
    
    tooth_count = 8
    for idx in range(tooth_count):
        angle = (2.0 * math.pi * idx) / tooth_count
        radius_pos = 1.55
        tx = math.cos(angle) * radius_pos
        tz = math.sin(angle) * radius_pos
        tooth = trimesh_mod.creation.box(extents=[0.28, 0.42, 0.28])
        rot = trimesh_mod.transformations.rotation_matrix(-angle, [0.0, 1.0, 0.0])
        tooth.apply_transform(rot)
        tooth.apply_translation([tx, 0.0, tz])
        part_id = f"gear_tooth_{idx + 1}"
        parts.append((part_id, tooth))
        manifest_parts.append(
            {
                "id": part_id,
                "label": f"Tooth {idx + 1}",
                "explode": [math.cos(angle) * 0.7, 0.0, math.sin(angle) * 0.7],
            }
        )
    return parts, manifest_parts


def _build_stand_parts(trimesh_mod: Any) -> Tuple[List[Tuple[str, Any]], List[Dict[str, Any]]]:
    foot = trimesh_mod.creation.box(extents=[2.2, 0.25, 1.8])
    foot.apply_translation([0.0, -0.85, 0.0])
    column = trimesh_mod.creation.cylinder(radius=0.26, height=1.5, sections=24)
    column.apply_translation([0.0, 0.0, -0.25])
    lower_tray = trimesh_mod.creation.box(extents=[1.7, 0.16, 1.2])
    lower_tray.apply_translation([0.0, 0.1, 0.15])
    upper_tray = trimesh_mod.creation.box(extents=[1.5, 0.16, 1.1])
    upper_tray.apply_translation([0.0, 0.72, 0.15])
    
    parts = [
        ("base_foot", foot),
        ("support_column", column),
        ("lower_shelf", lower_tray),
        ("upper_shelf", upper_tray),
    ]
    manifest_parts = [
        {"id": "base_foot", "label": "Base Foot", "explode": [0.0, -0.8, 0.0]},
        {"id": "support_column", "label": "Support Column", "explode": [0.0, 0.0, -0.85]},
        {"id": "lower_shelf", "label": "Lower Shelf", "explode": [0.0, 0.25, 0.75]},
        {"id": "upper_shelf", "label": "Upper Shelf", "explode": [0.0, 0.85, 0.75]},
    ]
    return parts, manifest_parts


def _build_car_parts(
    trimesh_mod: Any,
    spec: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Tuple[str, Any]], List[Dict[str, Any]]]:
    """Build a simple car assembly for local fallback prompts."""
    cfg = spec or {}
    length = float(cfg.get("length", 3.6))
    width = float(cfg.get("width", 1.7))
    cabin_height = float(cfg.get("cabin_height", 0.65))
    wheel_radius = float(cfg.get("wheel_radius", 0.36))
    wheel_width = float(cfg.get("wheel_width", 0.24))
    
    chassis = trimesh_mod.creation.box(extents=[length, width, 0.38])
    chassis.apply_translation([0.0, 0.0, wheel_radius + 0.15])
    cabin = trimesh_mod.creation.box(extents=[length * 0.52, width * 0.84, cabin_height])
    cabin.apply_translation([-length * 0.06, 0.0, wheel_radius + 0.34 + cabin_height * 0.5])
    
    parts: List[Tuple[str, Any]] = [("chassis_base", chassis), ("cabin_shell", cabin)]
    manifest_parts: List[Dict[str, Any]] = [
        {"id": "chassis_base", "label": "Chassis", "explode": [0.0, 0.0, 0.0]},
        {"id": "cabin_shell", "label": "Cabin", "explode": [0.0, 0.0, 0.85]},
    ]
    
    x_axle, y_wheel = length * 0.30, width * 0.5 + wheel_width * 0.45
    for part_id, label, x, y, side in (
        ("wheel_fl", "Front Left Wheel", x_axle, y_wheel, 1),
        ("wheel_fr", "Front Right Wheel", x_axle, -y_wheel, -1),
        ("wheel_rl", "Rear Left Wheel", -x_axle, y_wheel, 1),
        ("wheel_rr", "Rear Right Wheel", -x_axle, -y_wheel, -1),
    ):
        wheel = trimesh_mod.creation.cylinder(radius=wheel_radius, height=wheel_width, sections=24)
        wheel.apply_transform(
            trimesh_mod.transformations.rotation_matrix(math.radians(90.0), [1.0, 0.0, 0.0])
        )
        wheel.apply_translation([x, y, wheel_radius])
        parts.append((part_id, wheel))
        manifest_parts.append(
            {"id": part_id, "label": label, "explode": [0.0, side * 0.65, 0.0]}
        )
    return parts, manifest_parts



def _clamp_triple(value: Any, default: Tuple[float, float, float], lo: float, hi: float) -> List[float]:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return [float(default[0]), float(default[1]), float(default[2])]
    try:
        return [max(lo, min(hi, float(v))) for v in list(value)[:3]]
    except (TypeError, ValueError):
        return [float(default[0]), float(default[1]), float(default[2])]


MAX_PART_BUDGET = 10
GRID_STEP = 0.05
KNOWN_PART_KINDS = {"box", "cylinder", "sphere", "wedge", "panel", "hub", "mount"}
if _cad_mesh is not None:
    KNOWN_PART_KINDS |= set(_cad_mesh.COMPOUND_BUILDERS.keys())


def _snap(value: float, step: float = GRID_STEP) -> float:
    return round(round(value / step) * step, 10)


def _snap_triple(values: List[float]) -> List[float]:
    return [_snap(v) for v in values]


def _validate_parts_spec(raw: Any, max_parts: int = MAX_PART_BUDGET) -> Optional[List[Dict[str, Any]]]:
    """Sanitizes an LLM-designed or learned parts list into safe geometry specs."""
    if not isinstance(raw, list) or not raw:
        return None
    parts: List[Dict[str, Any]] = []
    seen_ids: set = set()
    for idx, item in enumerate(raw[: max_parts * 2]):
        if not isinstance(item, dict):
            continue
        if len(parts) >= max_parts:
            break
        part_id = (
            re.sub(r"[^a-zA-Z0-9_]+", "_", str(item.get("id") or item.get("name") or f"part_{idx + 1}")).strip("_")
            or f"part_{idx + 1}"
        )
        while part_id in seen_ids:
            part_id = f"{part_id}_alt{len(parts)}"
        seen_ids.add(part_id)
        kind = str(item.get("kind") or "box").strip().lower()
        if kind not in KNOWN_PART_KINDS:
            kind = "box"
        parts.append(
            {
                "id": part_id,
                "label": str(item.get("label") or part_id)[:60],
                "kind": kind,
                "is_container": bool(item.get("is_container", False)),
                "params": _sanitize_params(item.get("params")),
                "size": [_snap(max(0.05, min(20.0, s))) for s in _clamp_triple(item.get("size"), (1.0, 1.0, 1.0), -50.0, 50.0)],
                "location": _snap_triple(_clamp_triple(item.get("location"), (0.0, 0.0, 0.0), -50.0, 50.0)),
                "explode": _snap_triple(_clamp_triple(item.get("explode"), (0.0, 0.0, 0.4), -50.0, 50.0)),
            }
        )
    return parts or None


def _evaluate_parts_quality(parts: Optional[List[Dict[str, Any]]]) -> Optional[Dict[str, Any]]:
    """Runs schema-math validation (collisions, connectivity, quality score) on a validated parts list."""
    if _cad_schema is None or not parts:
        return None
    try:
        specs = []
        for idx, part in enumerate(parts):
            if not isinstance(part, dict):
                continue
            specs.append(
                _cad_schema.PartSpec(
                    id=str(part.get("id") or f"part_{idx + 1}"),
                    label=str(part.get("label") or part.get("id") or f"part_{idx + 1}"),
                    kind=str(part.get("kind") or "box"),
                    size=part.get("size") or (0.2, 0.2, 0.2),
                    position=part.get("location") or part.get("position") or (0.0, 0.0, 0.0),
                    explode=part.get("explode") or (0.0, 0.0, 0.0),
                    is_container=bool(part.get("is_container", False)),
                )
            )
        if not specs:
            return None
        collision_warnings, collision_rejects = _cad_schema.evaluate_collisions(specs)
        connected_ratio, disconnected = _cad_schema.compute_connectivity_ratio(specs)
        quality_score = _cad_schema.compute_recipe_quality_score(specs, connected_ratio)
        status = "full_fidelity" if not collision_rejects else "partial_fidelity"
        return {
            "up_axis": "Z",
            "status": status,
            "collision_warnings": [list(w) for w in collision_warnings],
            "collision_rejects": [list(r) for r in collision_rejects],
            "disconnected_parts": list(disconnected),
            "connected_ratio": round(connected_ratio, 4),
            "quality_score": quality_score,
            "recipe_eligible": status == "full_fidelity",
            "_specs": specs,
        }
    except Exception:
        return None


def _existing_recipe_score(store: Any, model_name: str) -> Optional[float]:
    """Reads the stored quality score of a previously learned recipe with the same model name."""
    if store is None or not hasattr(store, "get_patterns"):
        return None
    try:
        patterns = store.get_patterns(pattern_type="cad_recipe", min_confidence=0.0)
    except Exception:
        return None
    if not isinstance(patterns, list):
        return None
    for pat in patterns:
        data = pat.get("data") if isinstance(pat, dict) else {}
        if isinstance(data, dict) and str(data.get("model_name") or "") == str(model_name):
            score = data.get("quality_score")
            if isinstance(score, (int, float)):
                return float(score)
    return None


def _recipe_gate(store: Any, model_name: str, quality: Optional[Dict[str, Any]]) -> bool:
    """Single Recipe Book gate: partial builds never save; upgrades need a strictly higher score."""
    if _cad_schema is None or quality is None:
        return True
    if quality.get("status") != "full_fidelity":
        return False
    try:
        manifest_model = _cad_schema.AssemblyManifest(
            model_name=str(model_name),
            shape_type=str(quality.get("shape_type") or "custom"),
            parts=quality.get("_specs") or [],
            failed_parts=[],
            collision_warnings=[(w[0], w[1], float(w[2])) for w in quality.get("collision_warnings", [])],
            disconnected_parts=list(quality.get("disconnected_parts", [])),
            quality_score=float(quality.get("quality_score") or 0.0),
        )
        allowed, _score = _cad_schema.should_upgrade_recipe(manifest_model, _existing_recipe_score(store, model_name))
        return bool(allowed)
    except Exception:
        return True


def generate_parts_spec_with_llm(
    prompt: str,
    llm_complete: Optional[Callable[[str, str], str]],
    learned_vocabulary: Optional[List[Tuple[str, List[str]]]] = None,
) -> Optional[Dict[str, Any]]:
    """Asks the LLM to design an arbitrary object as an assembly of primitive parts."""
    if not callable(llm_complete) or not (prompt or "").strip():
        return None
    vocab_block = ""
    if learned_vocabulary:
        lines = "\n".join(f"- {name}: {', '.join(labels[:8])}" for name, labels in learned_vocabulary[:15])
        vocab_block = (
            "\nThe user has previously taught you these objects (known vocabulary). "
            f"Reuse or recombine their part ideas where it makes sense:\n{lines}\n"
        )
    system_prompt = (
        "You are a 3D CAD designer. Design the requested object as an assembly of simple box-like parts.\n"
        "Respond with ONLY JSON (no markdown) matching exactly:\n"
        '{"model_name": "snake_case_name_v1", "parts": [{"id": "unique_id", "label": "Human Label", '
        '"size": [x, y, z], "location": [x, y, z], "explode": [x, y, z]}]}\n'
        "Rules: all three arrays are [x, y, z] numbers in meters; sizes between 0.05 and 20; "
        "location is the part center; parts must touch or overlap so the assembly is connected; "
        "use 5 to 10 parts; explode is the direction a part moves when the model explodes.\n"
        "Before writing JSON, mentally list the object's real anatomy - main body, cabin or cockpit, "
        "wheels or wings or rotors or legs, tail or arms or handles, small details - and give each "
        "component its own part. Never design fewer than 5 parts for vehicles, animals, machines or "
        "buildings. Start from simple recognizable proportions.\n"
        "Advanced part kinds: fuselage (tapered body), revolve (smooth body; params: axis 'x'/'y'/'z', "
        "optional profile [[radius_frac, length_frac], ...]), loft (rounded superellipse body; params: "
        "axis 'x'/'y'/'z', sections [[t_frac, width_frac, height_frac, corner_frac], ...], segments), "
        "cone, wing (wings AND tail fins; params: orientation 'vertical', tip_chord_frac, sweep_frac, "
        "dihedral_frac), wheel, rotor (params: blade_count, axis), cylinder (params: axis). Use "
        "fuselage/revolve/loft for smooth bodies and wing for wings and tail fins." + vocab_block
    )
    data = None
    parts = None
    user_prompt = f"Design this object: {prompt}"
    for attempt in range(2):
        try:
            raw = llm_complete(system_prompt, user_prompt)
            cleaned = str(raw or "")
            start, end = cleaned.find("{"), cleaned.rfind("}")
            if start < 0 or end <= start:
                raise ValueError("no JSON in model output")
            data = json.loads(cleaned[start : end + 1])
        except Exception:
            return None
        parts = _validate_parts_spec(data.get("parts") if isinstance(data, dict) else None)
        if parts and len(parts) >= 3:
            break
        if attempt == 0:
            user_prompt = (
                f"Your previous design for '{prompt}' had only {len(parts) if parts else 0} part(s). "
                f"That is too simple. Redesign '{prompt}' as its full anatomy with at least 5 distinct, "
                "individually named parts. "
                f"Design this object: {prompt}"
            )
    if not parts:
        return None
    return {
        "model_name": slugify_name(str(data.get("model_name") or ""), fallback="custom_v1"),
        "parts": parts,
    }


def _load_learned_recipes(store: Any) -> List[Tuple[str, List[Dict[str, Any]], str]]:
    """Loads previously built part recipes from the pattern store (learned vocabulary)."""
    if store is None or not hasattr(store, "get_patterns"):
        return []
    try:
        patterns = store.get_patterns(pattern_type="cad_recipe", min_confidence=0.5)
    except Exception:
        return []
    recipes: List[Tuple[str, List[Dict[str, Any]], str]] = []
    if isinstance(patterns, list):
        for pat in patterns:
            data = pat.get("data") if isinstance(pat, dict) else {}
            if not isinstance(data, dict):
                continue
            recipe_parts = data.get("parts")
            if isinstance(recipe_parts, list) and recipe_parts:
                recipes.append(
                    (
                        str(data.get("model_name") or pat.get("pattern_key") or "recipe"),
                        recipe_parts,
                        str(data.get("sample_prompt") or ""),
                    )
                )
    return recipes


def _recipe_vocabulary(recipes: List[Tuple[str, List[Dict[str, Any]], str]]) -> List[Tuple[str, List[str]]]:
    vocabulary: List[Tuple[str, List[str]]] = []
    for name, recipe_parts, _prompt in recipes:
        labels = [str(p.get("label") or p.get("id") or "") for p in recipe_parts if isinstance(p, dict)]
        vocabulary.append((name, [label for label in labels if label]))
    return vocabulary


def _find_matching_recipe(
    prompt: str,
    recipes: List[Tuple[str, List[Dict[str, Any]], str]],
) -> Optional[Tuple[str, List[Dict[str, Any]]]]:
    """Returns (model_name, parts) of the learned recipe most similar to the prompt, if any."""
    prompt_tokens = set(re.findall(r"[a-z0-9]{3,}", (prompt or "").lower()))
    if not prompt_tokens:
        return None
    best: Optional[Tuple[str, List[Dict[str, Any]]]] = None
    best_score = 0.0
    for name, recipe_parts, sample_prompt in recipes:
        sample_tokens = set(re.findall(r"[a-z0-9]{3,}", (sample_prompt or "").lower()))
        if not sample_tokens:
            continue
        score = len(prompt_tokens & sample_tokens) / max(1, min(len(prompt_tokens), len(sample_tokens)))
        if score > best_score:
            best, best_score = (name, recipe_parts), score
    return best if best_score >= 0.5 else None


def _build_spec_parts(
    trimesh_mod: Any,
    spec: Optional[Dict[str, Any]],
) -> Tuple[List[Tuple[str, Any]], List[Dict[str, Any]]]:
    """Builds an assembly from an explicit parts spec (LLM-designed or learned)."""
    validated = _validate_parts_spec(spec.get("parts") if isinstance(spec, dict) else None)
    if not validated:
        validated = [
            {
                "id": "base_body",
                "label": "Base Body",
                "size": [2.0, 1.0, 0.4],
                "location": [0.0, 0.0, 0.2],
                "explode": [0.0, 0.0, 0.0],
            }
        ]
    parts: List[Tuple[str, Any]] = []
    manifest_parts: List[Dict[str, Any]] = []
    for part in validated:
        built = None
        failed = False
        if _cad_mesh is not None and _cad_schema is not None:
            try:
                part_spec = _cad_schema.PartSpec(
                    id=part["id"],
                    label=part.get("label") or part["id"],
                    kind=str(part.get("kind") or "box"),
                    size=part["size"],
                    position=part["location"],
                    explode=part.get("explode") or (0.0, 0.0, 0.0),
                    is_container=bool(part.get("is_container", False)),
                    params=part.get("params") or {},
                )
                built = _cad_mesh.build_part_mesh(part_spec)
            except Exception:
                built = None
                failed = True
        else:
            try:
                built = trimesh_mod.creation.box(extents=part["size"])
                built.apply_translation(part["location"])
            except Exception:
                built = None
                failed = True
        if failed or built is None:
            ghost_id = f"ghost_{part['id']}"
            ghost_mesh = trimesh_mod.creation.box(extents=part["size"])
            ghost_mesh.apply_translation(part["location"])
            parts.append((ghost_id, ghost_mesh))
            manifest_parts.append(
                {
                    "id": ghost_id,
                    "source_id": part["id"],
                    "label": part["label"],
                    "kind": part.get("kind", "box"),
                    "is_container": bool(part.get("is_container", False)),
                    "explode": part["explode"],
                    "ghost": True,
                    "reason": "error",
                    "size": part["size"],
                    "location": part["location"],
                }
            )
            continue
        parts.append((part["id"], built))
        manifest_parts.append(
            {
                "id": part["id"],
                "label": part["label"],
                "kind": part.get("kind", "box"),
                "is_container": bool(part.get("is_container", False)),
                "explode": part["explode"],
            }
        )
    return parts, manifest_parts


SHAPE_BUILDERS = {
    "bracket": _build_bracket_parts,
    "housing": _build_housing_parts,
    "gear": _build_gear_parts,
    "stand": _build_stand_parts,
    "car": _build_car_parts,
    "custom": _build_spec_parts,
}


def _generate_procedural_mesh(
    shape_type: str,
    name_prefix: str,
    models_dir: Path,
    external_builder: Optional[Callable[..., Tuple[Optional[str], Optional[str]]]] = None,
    spec: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Generate a multi-part mesh + sidecar manifest into `models_dir`.
    Supports an optional `external_builder` hook before local `trimesh` multi-part builders.
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    safe_name = slugify_name(name_prefix, fallback=f"{shape_type or 'assembly'}_v1")
    
    if callable(external_builder):
        try:
            try:
                ext_model, ext_manifest = external_builder(shape_type, safe_name, models_dir, spec)
            except TypeError:
                ext_model, ext_manifest = external_builder(shape_type, safe_name, models_dir)
            if ext_model:
                return str(ext_model), str(ext_manifest) if ext_manifest else None
        except Exception:
            pass
            
    try:
        import trimesh  # type: ignore
    except ImportError:
        return None, None
        
    builder_fn = SHAPE_BUILDERS.get(shape_type, _build_bracket_parts)
    if shape_type in ("car", "custom"):
        parts, manifest_parts = builder_fn(trimesh, spec)
    else:
        parts, manifest_parts = builder_fn(trimesh)
        
    scene = trimesh.Scene()
    for part_id, mesh in parts:
        scene.add_geometry(mesh, node_name=part_id, geom_name=part_id)
        
    out_glb = models_dir / f"{safe_name}.glb"
    out_manifest = models_dir / f"{safe_name}.json"
    scene.export(file_obj=str(out_glb), file_type="glb")
    
    manifest = {
        "name": safe_name,
        "kind": shape_type,
        "parts": manifest_parts,
    }
    if shape_type == "custom":
        validated = _validate_parts_spec(spec.get("parts") if isinstance(spec, dict) else None)
        failed_parts = [p for p in manifest_parts if isinstance(p, dict) and p.get("ghost")]
        failed_ids = {str(p.get("source_id") or "") for p in failed_parts}
        parts_for_quality = [p for p in (validated or []) if p.get("id") not in failed_ids]
        quality = _evaluate_parts_quality(parts_for_quality) if parts_for_quality else None
        if quality:
            quality.pop("_specs", None)
            if failed_parts:
                quality["status"] = "partial_fidelity"
                quality["recipe_eligible"] = False
            manifest.update(quality)
        if failed_parts:
            manifest["failed_parts"] = failed_parts
    out_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return str(out_glb), str(out_manifest)


def _accept_groq_plan(raw: Any, fallback_text: str) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    if "ok" in raw and raw.get("ok") is not True:
        return None
    shape_type = raw.get("shape_type")
    actions = raw.get("actions") if isinstance(raw.get("actions"), dict) else {}
    if not shape_type and not actions:
        return None
    resolved_shape = str(shape_type or _infer_shape_type_from_text(fallback_text))
    model_name = str(raw.get("model_name") or f"{resolved_shape}_v1")
    spec = raw.get("spec") if isinstance(raw.get("spec"), dict) else None
    return {
        "shape_type": resolved_shape,
        "model_name": model_name,
        "spec": spec,
        "actions": dict(actions),
        "note": raw.get("note"),
    }


def _build_artifact_for_turn(
    shape_type: str,
    model_name: str,
    spec: Optional[Dict[str, Any]],
    external_builder: Any = _DEFAULT_EXTERNAL_BUILDER,
    session_id: Optional[str] = None,
    store: Any = None,
    prompt: str = "",
) -> Dict[str, Any]:
    if external_builder is _DEFAULT_EXTERNAL_BUILDER:
        external_builder = build_default_external_builder()
    model_path, manifest_path = _generate_procedural_mesh(
        shape_type=shape_type,
        name_prefix=model_name,
        models_dir=MODELS_DIR,
        external_builder=external_builder,
        spec=spec,
    )
    model_path = normalize_win_path(model_path) if model_path else None
    manifest_path = normalize_win_path(manifest_path) if manifest_path else None
    success = bool(model_path)
    payload = {
        "model_path": model_path,
        "manifest_path": manifest_path,
        "actions": {},
        "source": "Local Rules",
        "note": f"Prepared {model_name}" if success else f"Could not build {model_name}",
    }
    if success and isinstance(spec, dict) and isinstance(spec.get("parts"), list) and spec.get("parts"):
        try:
            saved_manifest = None
            if manifest_path:
                try:
                    loaded = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        saved_manifest = loaded
                except Exception:
                    saved_manifest = None
            failed_ids = set()
            if saved_manifest:
                for failed_entry in saved_manifest.get("failed_parts") or []:
                    if isinstance(failed_entry, dict) and failed_entry.get("source_id"):
                        failed_ids.add(str(failed_entry["source_id"]))
            validated_parts = _validate_parts_spec(spec.get("parts"))
            quality = _evaluate_parts_quality([p for p in (validated_parts or []) if p.get("id") not in failed_ids])
            if quality is not None:
                quality["shape_type"] = shape_type
                if saved_manifest and saved_manifest.get("status") == "partial_fidelity":
                    quality["status"] = "partial_fidelity"
                    quality["recipe_eligible"] = False
                payload["build_status"] = quality.get("status")
                payload["quality_score"] = quality.get("quality_score")
            if _recipe_gate(store, model_name, quality) and store is not None and hasattr(store, "record_pattern"):
                recipe_data = {
                    "model_name": model_name,
                    "shape_type": shape_type,
                    "parts": validated_parts or spec.get("parts"),
                    "sample_prompt": (prompt or "")[:200],
                }
                if quality is not None:
                    recipe_data["quality_score"] = quality.get("quality_score")
                    recipe_data["status"] = quality.get("status")
                store.record_pattern(
                    pattern_type="cad_recipe",
                    pattern_key=f"cad_recipe:{model_name}",
                    data=recipe_data,
                    confidence_delta=0.2,
                )
        except Exception:
            pass
    _record_3d_experience(
        store=store,
        session_id=session_id or "default",
        prompt=prompt,
        payload=payload,
        shape_type=shape_type,
        success=success,
    )
    return payload


def plan_3d_turn(
    text: str,
    *,
    groq_planner: Optional[Callable[[str], Any]] = None,
    external_builder: Any = _DEFAULT_EXTERNAL_BUILDER,
    session_id: Optional[str] = None,
    store: Any = None,
    llm_complete: Optional[Callable[[str, str], str]] = None,
) -> Dict[str, Any]:
    """
    Returns a Toy + Sticky Note payload connected to optional experience/brain memory:
    {
        "model_path": str | None,
        "manifest_path": str | None,
        "actions": dict,
        "source": "Direct" | "Groq" | "Local Rules",
        "note": str
    }
    """
    clean_text = (text or "").strip()
    
    # 1. Pure viewport/sticky-note command -> Direct (no mesh rebuild)
    actions = _extract_view_delta(clean_text)
    if _is_pure_view_command(clean_text, actions):
        payload = {
            "model_path": None,
            "manifest_path": None,
            "actions": actions,
            "source": "Direct",
            "note": "Applied viewport sticky note",
        }
        _record_3d_experience(
            store=store,
            session_id=session_id or "default",
            prompt=clean_text,
            payload=payload,
            shape_type="view_delta",
            success=True,
        )
        return payload


    planned: Optional[Dict[str, Any]] = None

    # 2. Groq plan first
    if callable(groq_planner) and clean_text:
        try:
            planned = _accept_groq_plan(groq_planner(clean_text), clean_text)
        except Exception:
            planned = None

    if planned is not None:
        result = _build_artifact_for_turn(
            shape_type=planned["shape_type"],
            model_name=planned["model_name"],
            spec=planned["spec"],
            external_builder=external_builder,
            session_id=session_id,
            store=store,
            prompt=clean_text,
        )
        merged_actions = dict(result.get("actions") or {})
        merged_actions.update(planned["actions"])
        result["actions"] = merged_actions
        result["source"] = "Groq"
        if planned.get("note"):
            result["note"] = planned["note"]
        return result

    # 3. Learned recipes first (recall), then LLM part-design, then fixed builders
    recipes = _load_learned_recipes(store)
    shape_type = _infer_shape_type_from_text(clean_text)
    spec: Optional[Dict[str, Any]] = None
    model_name = f"{shape_type}_v1"
    note = f"Fallback local build ({shape_type})"

    if shape_type == "bracket":
        learned = _find_matching_recipe(clean_text, recipes)
        if learned is not None:
            learned_name, learned_parts = learned
            spec = {"parts": learned_parts}
            shape_type = "custom"
            model_name = learned_name
            note = "Rebuilt from learned recipe"
        else:
            designed = None
            if callable(llm_complete):
                designed = generate_parts_spec_with_llm(
                    clean_text,
                    llm_complete,
                    _recipe_vocabulary(recipes),
                )
            blueprint_name = None
            if designed is None or len(designed["parts"]) < 5:
                blueprint_name = _match_blueprint(clean_text)
            if blueprint_name is not None:
                spec = {"parts": [dict(p) for p in _BUILTIN_BLUEPRINTS[blueprint_name]]}
                shape_type = "custom"
                model_name = f"{blueprint_name}_v1"
                note = f"Built-in {blueprint_name} blueprint (LLM design was thin)"
            elif designed is not None:
                spec = {"parts": designed["parts"]}
                shape_type = "custom"
                model_name = designed["model_name"]
                note = "LLM-designed multi-part model"

    result = _build_artifact_for_turn(
        shape_type=shape_type,
        model_name=model_name,
        spec=spec,
        external_builder=external_builder,
        session_id=session_id,
        store=store,
        prompt=clean_text,
    )
    result.setdefault("actions", {})
    result["source"] = "Local Rules"
    if shape_type == "custom":
        result["note"] = note
    else:
        result.setdefault("note", note)
    return result
