"""The Jarvis-side plug for the mini cad-forge workshop.

One turn handler with the same payload contract the gateway and the GUI
already understand (model_path / manifest_path / actions / status / note),
backed by the designs/ recipe cards instead of the old orchestrator:

    prompt ("build a cabin") -> pick a design -> build exact-CSG parts
    -> export .glb + scene manifest -> payload dict for the viewer.

The workshop itself is design-agnostic: it never knows geometry, it only
routes to Backend/Tools/designs/* and Backend/Tools/cad/shapes.py.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_MODELS_DIR = Path("Data/workspace/models")

DESIGN_KEYWORDS: dict[str, tuple] = {
    "cabin": ("cabin", "cottage", "hut", "wooden house", "log house"),
    "barn": ("barn", "farm", "shed", "stable"),
    "chapel": ("chapel", "church"),
    "modern": ("modern", "villa", "mansion", "two-story", "two story", "contemporary"),
    "jet": ("jet", "plane", "aircraft", "airplane"),
    "bus": ("bus", "school bus", "city bus", "coach", "minibus", "transit"),
    "default": ("house", "home", "building", "loft"),
}


def available_designs() -> list[str]:
    from designs import names

    return names()


def pick_design(prompt: str) -> tuple[str, str]:
    text = (prompt or "").lower()
    from designs import names

    for name in names():
        if re.search(rf"\b{re.escape(name)}\b", text):
            return name, f"explicit design '{name}'"
    for name in names():
        for keyword in DESIGN_KEYWORDS.get(name, ()):
            if keyword in text:
                return name, f"keyword '{keyword}'"
    return "default", "no match; fallback to 'default'"


def coerce_overrides(params: Optional[dict], preset: str) -> dict:
    if not params:
        return {}
    from designs import get

    known = dict(get(preset).PARAMS)
    unknown = set(params) - set(known)
    if unknown:
        raise ValueError(
            f"Unknown param(s) for design {preset!r}: {', '.join(sorted(unknown))}. "
            f"Known: {', '.join(sorted(known))}"
        )
    out = {}
    for key, value in dict(params).items():
        default = known[key]
        if isinstance(default, bool):
            out[key] = bool(value)
        elif isinstance(default, (int, float)):
            out[key] = type(default)(float(value))
        else:
            out[key] = str(value)
    return out


def _record_in_registry(preset: str, version_tag: str, params: Dict[str, Any],
                        glb_path: Path, manifest_path: Path,
                        models_dir: Path, parent_id: Optional[str] = None,
                        note: str = "") -> Optional[Dict[str, Any]]:
    """Write one history card for this build. Never breaks a build."""
    try:
        try:
            from Backend.Core.model_registry import ModelRegistry
        except Exception:
            from Core.model_registry import ModelRegistry
        registry = ModelRegistry(models_dir)
        entry = registry.record_build(
            name=f"{preset} {version_tag}".strip(),
            preset=preset,
            params=params,
            glb_path=glb_path,
            manifest_path=manifest_path,
            version_tag=version_tag,
            parent_id=parent_id,
            note=note,
        )
        return entry
    except Exception:
        return None


def build_design(preset: str, params: Optional[dict] = None,
                 models_dir: Path | str = DEFAULT_MODELS_DIR,
                 version_tag: str = "v1",
                 parent_id: Optional[str] = None) -> Dict[str, Any]:
    from designs import build_model
    from scene.scene_builder import default_scene

    overrides = coerce_overrides(params, preset)
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    glb_path = out_dir / f"{preset}_{version_tag}_{stamp}.glb"

    result = build_model(preset, overrides or None, out=glb_path)
    scene = default_scene(result.glb_path, preset, result.interior_lights)

    manifest = {
        "name": f"{preset}_{version_tag}",
        "preset": preset,
        "params": result.params,
        "parts": result.parts,
        "interior_lights": result.interior_lights,
        "scene": scene,
        "created": stamp,
        "format": "cad-forge-workshop/1",
    }
    manifest_path = glb_path.with_suffix(".json")
    manifest_path.write_text(json.dumps(manifest, indent=2))

    entry = _record_in_registry(
        preset, version_tag, result.params, glb_path, manifest_path,
        out_dir, parent_id=parent_id,
        note=f"Built from designs/ ({len(result.parts)} parts)",
    )

    return {
        "source": "cad-forge",
        "model_path": str(glb_path),
        "manifest_path": str(manifest_path),
        "status": "full_fidelity",
        "preset": preset,
        "params": result.params,
        "parts": result.parts,
        "registry_id": entry["id"] if entry else None,
        "parent_id": parent_id,
        "actions": {"camera": "iso", "explode": 0.0, "wireframe": False,
                    "labels": True, "paused": False},
        "note": f"Built '{preset}' from designs/ ({len(result.parts)} parts).",
    }


def plan_and_build_3d_turn(prompt: str, *, models_dir: Path | str = DEFAULT_MODELS_DIR,
                           version_tag: str = "v1", preset: Optional[str] = None,
                           params: Optional[dict] = None,
                           parent_id: Optional[str] = None, **_legacy_kwargs) -> Dict[str, Any]:
    """Same entry-point name as the old CAD orchestrator, so existing
    callers (bootstrap tool registration) keep working unchanged."""
    if preset:
        chosen, reason = preset, "requested preset"
    else:
        chosen, reason = pick_design(prompt)
    payload = build_design(chosen, params=params, models_dir=models_dir,
                           version_tag=version_tag, parent_id=parent_id)
    payload["note"] = f"{payload['note']} Design chosen: {reason}."
    return payload
