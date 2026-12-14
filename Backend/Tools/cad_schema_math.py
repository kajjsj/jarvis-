from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

try:
    from pydantic import BaseModel, Field, field_validator, model_validator
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "pydantic is required for Module #1. Install it in your active environment (e.g., pip install pydantic)."
    ) from exc


GRID_STEP: float = 0.05
MIN_PART_DIM: float = 0.05
CONNECTIVITY_TOLERANCE: float = GRID_STEP + 0.01  # 0.06m
MAX_PART_BUDGET: int = 10
MIN_PART_BUDGET: int = 1
MAX_SUB_AGENTS: int = 2
SUB_AGENT_TIMEOUT_SEC: float = 10.0

IOU_PASS_MAX: float = 0.15
IOU_WARN_MAX: float = 0.30

Vec3 = Tuple[float, float, float]
BuildStatus = Literal["full_fidelity", "partial_fidelity"]
FailureReason = Literal["timeout", "error", "invalid_schema", "missing_output"]


def snap_to_grid(value: float, step: float = GRID_STEP) -> float:
    """Snap a scalar coordinate or offset to a grid multiple deterministically."""
    if step <= 0:
        raise ValueError("Grid step must be positive.")
    if math.isnan(value) or math.isinf(value):
        raise ValueError("Coordinate/offset values must be finite numbers.")
    snapped = round(float(value) / step) * step
    # Normalize -0.0 to 0.0 and avoid floating-point noise like 0.15000000000000002
    decimals = max(2, len(f"{step:.6f}".rstrip("0").split(".")[-1]))
    val = round(snapped, decimals)
    return 0.0 if val == 0.0 else val


def snap_vec3(vec: Sequence[float], step: float = GRID_STEP) -> Vec3:
    """Snap a 3-element vector [x, y, z] to the grid."""
    if len(vec) != 3:
        raise ValueError(f"Expected 3 elements, got {len(vec)}.")
    return (
        snap_to_grid(vec[0], step),
        snap_to_grid(vec[1], step),
        snap_to_grid(vec[2], step),
    )


def clamp_size_vec3(
    size: Sequence[float],
    min_dim: float = MIN_PART_DIM,
    step: float = GRID_STEP,
) -> Vec3:
    """Snap part extents to the grid while clamping every axis to at least min_dim."""
    if len(size) != 3:
        raise ValueError(f"Expected 3 dimensions, got {len(size)}.")
    out: List[float] = []
    for raw in size:
        if math.isnan(raw) or math.isinf(raw):
            raise ValueError("Part dimensions must be finite numbers.")
        snapped = snap_to_grid(max(float(raw), min_dim), step)
        out.append(max(snapped, min_dim))
    return (out[0], out[1], out[2])


class PartSpec(BaseModel):
    """Typed, parameterized part definition emitted by Architect A."""

    id: str = Field(..., min_length=1, max_length=64)
    label: str = Field(..., min_length=1, max_length=120)
    kind: str = Field(..., min_length=1, max_length=64)
    size: Vec3 = Field(default=(0.20, 0.20, 0.20))
    position: Vec3 = Field(default=(0.0, 0.0, 0.0))
    explode: Vec3 = Field(default=(0.0, 0.0, 0.0))
    is_container: bool = False
    params: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("id")
    @classmethod
    def _clean_id(cls, v: str) -> str:
        cleaned = v.strip().replace(" ", "_")
        if not cleaned:
            raise ValueError("Part id cannot be empty.")
        return cleaned

    @field_validator("size", mode="before")
    @classmethod
    def _validate_size(cls, v: Any) -> Vec3:
        if not isinstance(v, (list, tuple)) or len(v) != 3:
            raise ValueError("size must be a 3-element sequence [w, h, d].")
        return clamp_size_vec3(v)

    @field_validator("position", "explode", mode="before")
    @classmethod
    def _validate_vec3_grid(cls, v: Any) -> Vec3:
        if not isinstance(v, (list, tuple)) or len(v) != 3:
            raise ValueError("Expected a 3-element vector [x, y, z].")
        return snap_vec3(v)


class FailedPartRecord(BaseModel):
    """Metadata for a part that failed or timed out during sub-agent build."""

    id: str = Field(..., min_length=1)
    ghost_node_name: str = ""
    label: str = ""
    reason: FailureReason = "error"
    size: Vec3 = (0.05, 0.05, 0.05)
    position: Vec3 = (0.0, 0.0, 0.0)
    explode: Vec3 = (0.0, 0.0, 0.0)
    is_container: bool = False

    @model_validator(mode="after")
    def _populate_ghost_and_snap(self) -> "FailedPartRecord":
        self.size = clamp_size_vec3(self.size)
        self.position = snap_vec3(self.position)
        self.explode = snap_vec3(self.explode)
        if not self.label:
            self.label = self.id
        if not self.ghost_node_name:
            self.ghost_node_name = f"ghost_{self.id}"
        return self


class AssemblyBlueprint(BaseModel):
    """Bounded Z-Up blueprint produced by Architect A."""

    model_name: str = Field(..., min_length=1, max_length=100)
    shape_type: str = Field(default="custom", min_length=1, max_length=64)
    up_axis: Literal["Z"] = "Z"
    max_parts: int = Field(default=MAX_PART_BUDGET, ge=MIN_PART_BUDGET, le=MAX_PART_BUDGET)
    parts: List[PartSpec] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _enforce_part_budget(self) -> "AssemblyBlueprint":
        if len(self.parts) > self.max_parts:
            raise ValueError(
                f"Part count ({len(self.parts)}) exceeds max_parts budget ({self.max_parts})."
            )
        seen_ids = set()
        for part in self.parts:
            if part.id in seen_ids:
                raise ValueError(f"Duplicate part id '{part.id}' in blueprint.")
            seen_ids.add(part.id)
        return self


class AssemblyManifest(BaseModel):
    """Sidecar manifest written alongside the exported .glb file."""

    model_name: str
    shape_type: str
    up_axis: Literal["Z"] = "Z"
    status: BuildStatus = "full_fidelity"
    parts: List[PartSpec] = Field(default_factory=list)
    failed_parts: List[FailedPartRecord] = Field(default_factory=list)
    collision_warnings: List[Tuple[str, str, float]] = Field(default_factory=list)
    disconnected_parts: List[str] = Field(default_factory=list)
    quality_score: float = 0.0
    recipe_eligible: bool = False
    note: str = ""

    @model_validator(mode="after")
    def _sync_fidelity_and_eligibility(self) -> "AssemblyManifest":
        if self.failed_parts:
            self.status = "partial_fidelity"
        self.recipe_eligible = (
            self.status == "full_fidelity"
            and len(self.failed_parts) == 0
            and len(self.parts) > 0
        )
        return self


def is_ghost_node_name(name: str) -> bool:
    """Return True if a mesh/scene node represents a ghost placeholder."""
    return (name or "").strip().lower().startswith("ghost_")


def part_aabb(part: PartSpec) -> Tuple[Vec3, Vec3]:
    """Compute axis-aligned bounding box (min_corner, max_corner) from center and size."""
    cx, cy, cz = part.position
    sx, sy, sz = part.size
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    return ((cx - hx, cy - hy, cz - hz), (cx + hx, cy + hy, cz + hz))


def part_volume(part: PartSpec) -> float:
    """Compute bounding volume of a single part."""
    sx, sy, sz = part.size
    return max(0.0, sx * sy * sz)


def axis_gap_1d(min_a: float, max_a: float, min_b: float, max_b: float) -> float:
    """Return 0.0 if intervals overlap/touch, or positive gap distance along one axis."""
    if max_a < min_b:
        return min_b - max_a
    if max_b < min_a:
        return min_a - max_b
    return 0.0


def aabb_gap_distance(a: PartSpec, b: PartSpec) -> float:
    """Compute Euclidean gap distance between two AABBs (0.0 when touching or overlapping)."""
    (ax0, ay0, az0), (ax1, ay1, az1) = part_aabb(a)
    (bx0, by0, bz0), (bx1, by1, bz1) = part_aabb(b)
    dx = axis_gap_1d(ax0, ax1, bx0, bx1)
    dy = axis_gap_1d(ay0, ay1, by0, by1)
    dz = axis_gap_1d(az0, az1, bz0, bz1)
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def aabb_iou(a: PartSpec, b: PartSpec) -> float:
    """Compute 3D axis-aligned bounding-box Intersection over Union between two parts."""
    (ax0, ay0, az0), (ax1, ay1, az1) = part_aabb(a)
    (bx0, by0, bz0), (bx1, by1, bz1) = part_aabb(b)

    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    iz0 = max(az0, bz0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)
    iz1 = min(az1, bz1)

    if ix1 <= ix0 or iy1 <= iy0 or iz1 <= iz0:
        return 0.0

    inter_vol = (ix1 - ix0) * (iy1 - iy0) * (iz1 - iz0)
    vol_a = max(0.0, (ax1 - ax0) * (ay1 - ay0) * (az1 - az0))
    vol_b = max(0.0, (bx1 - bx0) * (by1 - by0) * (bz1 - bz0))
    union_vol = vol_a + vol_b - inter_vol
    if union_vol <= 0.0:
        return 0.0
    return max(0.0, min(1.0, inter_vol / union_vol))


def point_inside_aabb(pt: Vec3, container: PartSpec) -> bool:
    """Check whether point [x, y, z] lies inside or on container's AABB."""
    (x0, y0, z0), (x1, y1, z1) = part_aabb(container)
    return (x0 <= pt[0] <= x1) and (y0 <= pt[1] <= y1) and (z0 <= pt[2] <= z1)


def evaluate_collisions(parts: Sequence[PartSpec]) -> Tuple[List[Tuple[str, str, float]], List[Tuple[str, str, float]]]:
    """
    Evaluate pairwise AABB IoU across valid parts.
    Returns (warnings_0_15_to_0_30, hard_rejects_over_0_30).
    Respects is_container: skips checks if a container's AABB holds the other part's center.
    """
    warnings: List[Tuple[str, str, float]] = []
    rejects: List[Tuple[str, str, float]] = []

    n = len(parts)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = parts[i], parts[j]
            if is_ghost_node_name(a.id) or is_ghost_node_name(b.id):
                continue
            if (a.is_container and point_inside_aabb(b.position, a)) or (
                b.is_container and point_inside_aabb(a.position, b)
            ):
                continue

            iou = aabb_iou(a, b)
            if iou > IOU_WARN_MAX:
                rejects.append((a.id, b.id, round(iou, 4)))
            elif iou >= IOU_PASS_MAX:
                warnings.append((a.id, b.id, round(iou, 4)))

    return warnings, rejects


def compute_connectivity_ratio(
    parts: Sequence[PartSpec],
    tolerance: float = CONNECTIVITY_TOLERANCE,
) -> Tuple[float, List[str]]:
    """
    Compute fraction of valid parts belonging to the largest connected component
    under gap distance <= tolerance. Returns (connected_ratio, disconnected_part_ids).
    """
    valid_parts = [p for p in parts if not is_ghost_node_name(p.id)]
    count = len(valid_parts)
    if count == 0:
        return 0.0, []
    if count == 1:
        return 1.0, []

    adj: List[List[int]] = [[] for _ in range(count)]
    for i in range(count):
        for j in range(i + 1, count):
            if aabb_gap_distance(valid_parts[i], valid_parts[j]) <= tolerance:
                adj[i].append(j)
                adj[j].append(i)

    visited = [False] * count
    components: List[List[int]] = []
    for start in range(count):
        if visited[start]:
            continue
        comp: List[int] = []
        stack = [start]
        visited[start] = True
        while stack:
            curr = stack.pop()
            comp.append(curr)
            for nxt in adj[curr]:
                if not visited[nxt]:
                    visited[nxt] = True
                    stack.append(nxt)
        components.append(comp)

    largest = max(components, key=len)
    largest_set = set(largest)
    connected_ratio = len(largest) / float(count)
    disconnected_ids = [
        valid_parts[idx].id for idx in range(count) if idx not in largest_set
    ]
    return max(0.0, min(1.0, connected_ratio)), disconnected_ids


def total_assembly_bbox_volume(parts: Sequence[PartSpec]) -> float:
    """Compute volume of the outer axis-aligned bounding box enclosing all valid parts."""
    valid_parts = [p for p in parts if not is_ghost_node_name(p.id)]
    if not valid_parts:
        return 0.0

    mins: List[Vec3] = []
    maxs: List[Vec3] = []
    for p in valid_parts:
        mn, mx = part_aabb(p)
        mins.append(mn)
        maxs.append(mx)

    gx0 = min(m[0] for m in mins)
    gy0 = min(m[1] for m in mins)
    gz0 = min(m[2] for m in mins)
    gx1 = max(m[0] for m in maxs)
    gy1 = max(m[1] for m in maxs)
    gz1 = max(m[2] for m in maxs)

    return max(0.0, (gx1 - gx0) * (gy1 - gy0) * (gz1 - gz0))


def compute_bbox_waste_ratio(parts: Sequence[PartSpec]) -> float:
    """
    Compute bounding-box waste ratio in [0.0, 1.0].
    Returns 1.0 (maximum penalty) if total assembly bbox volume is 0.
    """
    valid_parts = [p for p in parts if not is_ghost_node_name(p.id)]
    if not valid_parts:
        return 1.0

    outer_vol = total_assembly_bbox_volume(valid_parts)
    if outer_vol <= 0.0:
        return 1.0

    sum_part_vol = sum(part_volume(p) for p in valid_parts)
    waste = 1.0 - (sum_part_vol / outer_vol)
    return max(0.0, min(1.0, waste))


def compute_recipe_quality_score(
    parts: Sequence[PartSpec],
    connected_ratio: float,
    max_part_budget: int = MAX_PART_BUDGET,
) -> float:
    """
    Normalized Recipe Quality Score:
    (valid_part_count / max_part_budget) * 5 + (connected_ratio * 5) - (bbox_waste_ratio * 3)
    """
    valid_parts = [p for p in parts if not is_ghost_node_name(p.id)]
    valid_count = len(valid_parts)
    budget = max(1, int(max_part_budget))

    norm_count = max(0.0, min(1.0, valid_count / float(budget)))
    clamped_conn = max(0.0, min(1.0, float(connected_ratio)))
    waste_ratio = compute_bbox_waste_ratio(valid_parts)

    score = (norm_count * 5.0) + (clamped_conn * 5.0) - (waste_ratio * 3.0)
    return round(score, 6)


def should_upgrade_recipe(
    new_manifest: AssemblyManifest,
    existing_score: Optional[float],
) -> Tuple[bool, float]:
    """
    Decide whether a build is eligible to save/upgrade a recipe.
    Blocks partial_fidelity or builds with any failed_parts.
    """
    score = new_manifest.quality_score
    if not new_manifest.recipe_eligible:
        return False, score
    if existing_score is None:
        return True, score
    return (score > existing_score), score
