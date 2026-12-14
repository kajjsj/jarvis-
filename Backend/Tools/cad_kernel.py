from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import trimesh

from Backend.Tools.cad_schema_math import PartSpec, Vec3

try:
    import build123d as _bd
    from build123d import export_stl as _export_stl
    KERNEL_AVAILABLE = True
    KERNEL_NAME = f"build123d {getattr(_bd, '__version__', '')}".strip()
except Exception:
    _bd = None
    _export_stl = None
    KERNEL_AVAILABLE = False
    KERNEL_NAME = ""

KERNEL_KINDS = {"loft"}

_AX_X = np.array(
    [
        [0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
_AX_Y = np.array(
    [
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def kernel_info() -> dict:
    """Return kernel availability diagnostics."""
    return {"available": KERNEL_AVAILABLE, "name": KERNEL_NAME, "kinds": sorted(KERNEL_KINDS)}


def _loft_frame(part: PartSpec) -> Tuple[str, float, float, float]:
    """Return (axis, length, ring_width_full, ring_height_full) in world space (Z-Up)."""
    sx, sy, sz = part.size
    axis = str(part.params.get("axis", "x")).strip().lower()
    if axis == "x":
        return axis, max(0.05, sx), max(0.05, sy), max(0.05, sz)
    if axis == "y":
        return axis, max(0.05, sy), max(0.05, sz), max(0.05, sx)
    return "z", max(0.05, sz), max(0.05, sx), max(0.05, sy)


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


def _superellipse_ring(width: float, height: float, corner: float, segments: int) -> List[Tuple[float, float]]:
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


def build_kernel_mesh(part: PartSpec) -> Optional[trimesh.Trimesh]:
    """Build a part with the OpenCascade kernel; return None when unavailable or on any failure."""
    if not KERNEL_AVAILABLE or _bd is None:
        return None
    kind_key = (part.kind or "").strip().lower()
    if kind_key not in KERNEL_KINDS:
        return None
    try:
        if kind_key == "loft":
            return _kernel_loft(part)
    except Exception:
        return None
    return None


def _kernel_loft(part: PartSpec) -> trimesh.Trimesh:
    """Kernel loft: superellipse sections skinned by OpenCascade, optional fillet, exported via STL."""
    axis, length, w_full, h_full = _loft_frame(part)
    segments = int(part.params.get("segments", 24))
    stations = _loft_sections(part)

    wires = []
    for t, wf, hf, cf in stations:
        ring = _superellipse_ring(w_full * 0.5 * wf, h_full * 0.5 * hf, cf, segments)
        zt = t * length - length * 0.5
        wires.append(_bd.Wire.make_polygon([(u, v, zt) for u, v in ring], close=True))

    solid = _bd.Solid.make_loft(wires)

    fillet_frac = float(part.params.get("fillet_frac", 0.0) or 0.0)
    if fillet_frac > 0.0:
        try:
            radius = max(0.01, min(0.08, fillet_frac * min(w_full, h_full) * 0.25))
            long_edges = solid.edges().filter_by(_bd.Axis.Z)
            if long_edges:
                solid = solid.fillet(radius, long_edges)
        except Exception:
            pass

    with tempfile.TemporaryDirectory(prefix="jarvis_kernel_") as tmp_dir:
        stl_path = Path(tmp_dir) / "kernel_loft.stl"
        _export_stl(solid, str(stl_path))
        mesh = trimesh.load(str(stl_path), force="mesh")

    rot = None
    if axis == "x":
        rot = _AX_X
    elif axis == "y":
        rot = _AX_Y
    if rot is not None:
        mesh.apply_transform(rot)
    mesh.apply_translation(part.position)
    if mesh.volume < 0:
        mesh.invert()
    return mesh
