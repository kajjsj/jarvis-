"""Stage description: camera pose, sun/hemisphere lights, ground and
materials — all read from the design file, nothing design-specific here.

Adapted from the cad-forge project: instead of cad-forge's config module,
paths resolve against the Jarvis project root and Data/workspace/models.
"""
from __future__ import annotations

import json
from pathlib import Path

DEFAULT_CAMERA: dict = {"azimuth_deg": 35.0, "elevation_deg": 22.0, "distance_factor": 1.0}


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def models_dir() -> Path:
    return project_root() / "Data" / "workspace" / "models"


def default_scene(model_path: str, preset: str = "default",
                  interior_lights: list | None = None) -> dict:
    from designs import get

    design = get(preset)
    env = dict(getattr(design, "ENV", {}))
    root = project_root()
    try:
        model_url = "/" + Path(model_path).resolve().relative_to(root).as_posix()
    except ValueError:
        model_url = Path(model_path).as_posix()
    return {
        "model_path": str(model_path),
        "model_url": model_url,
        "preset": preset,
        "camera": dict(getattr(design, "CAMERA", DEFAULT_CAMERA)),
        "lights": {
            "hemisphere_intensity": 0.5,
            "sun_intensity": 2.2,
            "sun_azimuth_deg": 45.0,
            "sun_elevation_deg": 55.0,
            "background_color": "#dfe7ef",
        },
        "ground": {
            "size": env.pop("ground_size", 60),
            "color": env.pop("ground_color", "#b9bdc2"),
        },
        "environment": {"env_intensity": 1.0, "exposure": 1.1, "ssao": True, **env},
        "materials": dict(design.PALETTE),
        "interior_lights": interior_lights or [],
    }


def write_scene_file(model_path: str, preset: str = "default",
                     interior_lights: list | None = None,
                     out_dir: str | Path | None = None) -> tuple:
    scene = default_scene(model_path, preset, interior_lights)
    out = Path(out_dir) if out_dir else models_dir()
    out.mkdir(parents=True, exist_ok=True)
    target = out / "scene.json"
    target.write_text(json.dumps(scene))
    return str(target), scene["model_url"]
