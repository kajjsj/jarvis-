"""Red barn: wide gable volume, tall plank door, few small windows,
white trim on barn-red cladding."""

from cad.shapes import GableBuilder

PARAMS = {
    "width": 10.0,
    "depth": 8.0,
    "wall_height": 3.6,
    "door_width": 2.6,
    "door_height": 2.9,
    "windows_front": 2,
    "windows_sides": 2,
    "window_width": 0.8,
    "window_height": 0.8,
    "window_sill": 1.5,
    "roof_overhang": 0.6,
    "roof_height": 2.4,
    "chimney": False,
    "partitions": 0,
    "corner_fillet": 0.0,
    "ridge_cap": 0.18,
}

DESIGN_CLASS = "gable"
FEATURES = ("ground_transition", "entry_path", "door_casing",
            "exterior_lighting", "eave_trim", "rafter_tails",
            "window_sills", "window_lintels", "drainage", "landscaping")

PALETTE = {
    "gutter": {"color": "#d8d8d4", "roughness": 0.4, "metalness": 0.6},
    "downspouts": {"color": "#d8d8d4", "roughness": 0.4, "metalness": 0.6},
    "shrubs": {"color": "#5d7a3a", "roughness": 0.9},
    "threshold": {"color": "#8a8a84", "roughness": 0.85, "texture": "concrete", "bump": 0.01},
    "backing": {"color": "#33291f", "roughness": 0.95},
    "walls": {"color": "#96352a", "roughness": 0.85, "texture": "wood", "bump": 0.045},
    "roof": {"color": "#4a4d50", "roughness": 0.8, "texture": "shingles", "bump": 0.04, "uv_swap": True},
    "ridge_cap": {"color": "#3e4144", "roughness": 0.8, "texture": "shingles", "bump": 0.03},
    "door": {"color": "#7a2f24", "roughness": 0.68, "texture": "wood", "bump": 0.035},
    "trim": {"color": "#e8e4da", "roughness": 0.75, "texture": "wood", "bump": 0.02},
    "foundation": {"color": "#9a958c", "roughness": 0.95, "texture": "concrete", "bump": 0.02},
    "walkway": {"color": "#a8a39a", "roughness": 0.95, "texture": "concrete", "bump": 0.015},
    "porch_light": {"color": "#2a2d31", "roughness": 0.4, "metalness": 0.6,
                    "emissive": "#ffd9a0", "emissive_intensity": 2.0},
    "glass": {"color": "#aac6d8", "opacity": 0.45, "roughness": 0.06, "metalness": 0.0},
    "floor": {"color": "#8a7563", "roughness": 0.65, "texture": "wood", "bump": 0.02},
    "fascia": {"color": "#e8e4da", "roughness": 0.75, "texture": "wood", "bump": 0.02},
    "rafters": {"color": "#e8e4da", "roughness": 0.8, "texture": "wood", "bump": 0.02},
    "steps": {"color": "#9a958c", "roughness": 0.95, "texture": "concrete", "bump": 0.02},
    "hardware": {"color": "#2a2d31", "roughness": 0.35, "metalness": 0.7},
    "shutters": {"color": "#e8e4da", "roughness": 0.7, "texture": "wood", "bump": 0.02},
}

CAMERA = {"azimuth_deg": 28.0, "elevation_deg": 18.0, "distance_factor": 0.85}

ENV = {
    "trees": 14,
    "sky_top": "#5aa7e0",
    "sky_bottom": "#dfe7ef",
    "grass": "#86a35a",
    "ground_color": "#86a35a",
}


def build(p):
    return GableBuilder().parts(p)
