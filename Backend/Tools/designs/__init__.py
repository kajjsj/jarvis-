"""Design auto-discovery: one file per design in designs/ is found here.

A design file must define PARAMS (dict), PALETTE (dict), CAMERA (dict) and
build(p) -> (parts, interior_lights). Adding a design = adding one file.
"""

from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path

_MODULES: dict = {}


def _discover() -> dict:
    global _MODULES
    if _MODULES:
        return _MODULES
    pkg_dir = Path(__file__).resolve().parent
    for mod in pkgutil.iter_modules([str(pkg_dir)]):
        if mod.name.startswith("_"):
            continue
        _MODULES[mod.name] = importlib.import_module(f"designs.{mod.name}")
    return _MODULES


def names() -> list:
    return sorted(_discover())


def get(name: str):
    mods = _discover()
    if name not in mods:
        raise SystemExit(
            f"Unknown design {name!r}. Available: {', '.join(sorted(mods))}"
        )
    return mods[name]


def build_model(preset: str, overrides: dict | None = None, out: str | None = None):
    from cad.shapes import BuilderResult, export_gltf

    design = get(preset)
    p = dict(design.PARAMS)
    if overrides:
        unknown = set(overrides) - set(p)
        if unknown:
            raise SystemExit(
                f"Unknown param(s) for design {preset!r}: {', '.join(sorted(unknown))}"
            )
        p.update(overrides)
    parts, interior_lights = design.build(p)
    glb = export_gltf(parts, out)
    return BuilderResult(
        glb_path=str(glb),
        preset=preset,
        params=p,
        parts=list(parts),
        interior_lights=interior_lights,
    )


def reload() -> None:
    """Forget discovered cards so newly written ones are picked up."""
    global _MODULES
    _MODULES = {}
