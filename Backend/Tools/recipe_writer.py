"""Recipe writer: when no designs/ card matches a request, the LLM writes
a brand-new card (PARAMS + PALETTE + CAMERA + build(p) in CadQuery), which
is validated, saved into designs/, and then built like any other design.

One general mechanism, no hardcoded model lists: the cards that already
exist are style examples, and every generated card becomes a permanent
design the workshop can rebuild and version later.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

DESIGNS_DIR = Path(__file__).resolve().parent / "designs"

_ALLOWED_ROOT_IMPORTS = {"cadquery", "math", "cad", "designs"}

_CARD_EXAMPLE = '''"""Compact example card: school bus (trimmed)."""

import math
import cadquery as cq

PARAMS = {
    "length": 11.0, "width": 2.45, "body_h": 2.05, "floor_z": 0.78,
    "wheel_r": 0.55, "wheel_w": 0.38,
}

PALETTE = {
    "body": {"color": "#f2a900", "roughness": 0.38, "metalness": 0.05},
    "glass": {"color": "#0f151b", "opacity": 0.82, "roughness": 0.05},
    "wheels": {"color": "#17191c", "roughness": 0.75},
    "headlight": {"color": "#fff3c4", "emissive": "#ffefb0", "emissive_intensity": 2.0},
}

CAMERA = {"azimuth_deg": -38.0, "elevation_deg": 14.0, "distance_factor": 0.85}

ENV = {"sky_top": "#5aa7e0", "sky_bottom": "#dfe7ef", "ground_color": "#7d8288"}


def build(p):
    L, W, bh, fz = p["length"], p["width"], p["body_h"], p["floor_z"]
    wr, ww = p["wheel_r"], p["wheel_w"]

    def box(dx, dy, dz, cx=0.0, cy=0.0, cz=0.0):
        return (cq.Workplane("XY")
                .box(dx, dy, dz, centered=(True, True, False))
                .translate((cx, cy, cz)))

    body = box(L, W, bh, L / 2, 0, fz)
    glass = box(0.3, W + 0.1, 0.6, L * 0.45, 0, fz + bh * 0.55)
    body = body.cut(glass)

    wheels = None
    for ax in (L * 0.15, L * 0.82):
        for sy in (-1, 1):
            tire = (cq.Workplane("XZ", origin=(ax, sy * (W / 2 - ww / 2) + sy * ww / 2, wr))
                    .circle(wr).extrude(ww))
            wheels = tire if wheels is None else wheels.union(tire)

    parts = {"body": body, "glass": glass, "wheels": wheels}
    lights = [[L * 0.35, 0.0, fz + bh * 0.6]]
    return parts, lights
'''

CARD_SYSTEM_PROMPT = (
    "You write parametric 3D 'recipe cards' for a CAD workshop. Each card is a "
    "complete Python module that builds ONE object with CadQuery.\n"
    "\n"
    "STRICT CONTRACT - the module must define:\n"
    "PARAMS: dict of numeric/string parameters (all dimensions parametric).\n"
    "PALETTE: dict mapping every part name to {\"color\": \"#rrggbb\", \"roughness\": 0..1,\n"
    "  \"metalness\": 0..1, optional \"opacity\" 0..1, optional \"emissive\": \"#rrggbb\",\n"
    "  optional \"emissive_intensity\": float}. Every key of the parts dict MUST have\n"
    "  a PALETTE entry.\n"
    "CAMERA: {\"azimuth_deg\": float, \"elevation_deg\": float, \"distance_factor\": float}.\n"
    "ENV: {\"sky_top\": \"#hex\", \"sky_bottom\": \"#hex\", \"ground_color\": \"#hex\"}.\n"
    "def build(p): takes the PARAMS dict and returns (parts, lights) where parts is a\n"
    "  dict[str, cadquery.Workplane] of named parts and lights is a list of [x, y, z]\n"
    "  interior light positions (may be []).\n"
    "\n"
    "RULES:\n"
    "- Only import cadquery and math (optionally from cad.shapes import BusBuilder,\n"
    "  JetBuilder, GableBuilder, ModernBuilder, round_vertical_edges).\n"
    "- Coordinates: forward is +X, up is +Z, z=0 is the ground, width along Y.\n"
    "- Overall size roughly 3-15 units. Realistic proportions for the request.\n"
    "- Build with boxes/cylinders/extrudes + boolean union/cut; fillet edges for\n"
    "  polish. Keep geometry robust: prefer simple solids over exotic lofts.\n"
    "- Give distinct part names for differently colored things (body, roof, glass,\n"
    "  wheels, lights...). Dark glass with opacity ~0.8 looks best for windows.\n"
    "- Use emissive entries for lights/lamps. Add small realistic details (mirrors,\n"
    "  bumpers, grilles, exhausts, antennas) where they fit.\n"
    "- Output ONLY the Python module source. No markdown, no explanation.\n"
    "\n"
    "EXAMPLE CARD (style reference):\n"
    + _CARD_EXAMPLE
)


class RecipeError(Exception):
    pass


def slug_for(prompt: str) -> str:
    words = re.findall(r"[a-z0-9]+", (prompt or "").lower())
    stop = {"a", "an", "the", "create", "make", "build", "design", "generate",
            "model", "3d", "please", "new", "some", "me", "for", "with", "of",
            "in", "approved", "want", "need", "can", "you"}
    keep = [w for w in words if w not in stop][:3]
    slug = "_".join(keep) if keep else "custom"
    slug = re.sub(r"_+", "_", slug).strip("_")[:28] or "custom"
    if slug[0].isdigit():
        slug = "x" + slug
    return slug


def _strip_fences(text: str) -> str:
    t = (text or "").strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\n", "", t)
        t = re.sub(r"\n```\s*$", "", t)
    return t.strip() + "\n"


def validate_card(code: str) -> None:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise RecipeError(f"recipe syntax error: {exc}") from exc
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in _ALLOWED_ROOT_IMPORTS:
                    raise RecipeError(f"import not allowed: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod.split(".")[0] not in _ALLOWED_ROOT_IMPORTS:
                raise RecipeError(f"import not allowed: {mod}")
    assigns = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    assigns.add(t.id)
    if "build" not in {n.name for n in ast.walk(tree)
                       if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}:
        raise RecipeError("card does not define build(p)")
    if "PARAMS" not in assigns and "PARAMS" not in names:
        raise RecipeError("card does not define PARAMS")
    compile(code, "<recipe>", "exec")


def _designs_reload() -> None:
    from designs import reload as designs_reload

    designs_reload()


def generate_recipe(prompt: str, llm_complete) -> tuple[str, str]:
    """Write a new design card for the request. Returns (slug, status)."""
    from designs import names

    slug = slug_for(prompt)
    if slug in set(names()) or (DESIGNS_DIR / f"{slug}.py").exists():
        return slug, "existing"
    if not callable(llm_complete):
        raise RecipeError("no LLM available to design a new card")

    code = llm_complete(
        CARD_SYSTEM_PROMPT,
        f"Request: {prompt}\n\n"
        f"Write the recipe card module now. File name: {slug}.py",
    )
    code = _strip_fences(code)
    validate_card(code)

    path = DESIGNS_DIR / f"{slug}.py"
    path.write_text(code, encoding="utf-8")
    _designs_reload()
    try:
        from designs import get

        design = get(slug)
        parts, lights = design.build(dict(design.PARAMS))
        if not isinstance(parts, dict) or not parts:
            raise RecipeError("card build(p) returned no parts")
    except Exception as exc:
        try:
            path.unlink()
        except OSError:
            pass
        _designs_reload()
        raise RecipeError(f"generated card failed its test build: {exc}") from exc
    return slug, "generated"
