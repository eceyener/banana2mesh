"""Budget-based quality presets for Banana2Mesh."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List


@dataclass(frozen=True)
class Preset:
    """Configuration preset balancing API cost, multi-view fidelity, thinking level, and voxel resolution."""

    name: str
    description: str
    api_calls: int
    image_size: str
    thinking_level: str
    layout: str
    aspect_ratio: str
    generate_normal: bool
    generate_depth: bool
    grid_res: int
    depth_carve: float
    est_cost_usd: float
    est_cost_label: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


DEFAULT_PRESET = "standard"

PRESET_ALIASES: Dict[str, str] = {
    "high": "standard",
    "ultra": "ultra-4k",
    "4k": "ultra-4k",
    "8k": "ultra-8k",
}

PRESETS: Dict[str, Preset] = {
    "draft": Preset(
        name="draft",
        description="Fast visual-hull draft: 1 call (1K 4-view Albedo RGBA, medium thinking, no normal/depth).",
        api_calls=1,
        image_size="1K",
        thinking_level="medium",
        layout="4view",
        aspect_ratio="1:1",
        generate_normal=False,
        generate_depth=False,
        grid_res=160,
        depth_carve=0.0,
        est_cost_usd=0.034,
        est_cost_label="$0.034 / asset",
    ),
    "standard": Preset(
        name="standard",
        description="Default production quality: 3 calls (2K 6-view Albedo + Normal + Depth, medium thinking).",
        api_calls=3,
        image_size="2K",
        thinking_level="medium",
        layout="6view",
        aspect_ratio="3:2",
        generate_normal=True,
        generate_depth=True,
        grid_res=224,
        depth_carve=0.35,
        est_cost_usd=0.151,
        est_cost_label="$0.151 / asset",
    ),
    "ultra-4k": Preset(
        name="ultra-4k",
        description="High-detail 4K hero asset: 3 calls (4K 6-view Albedo + Normal + Depth, high thinking).",
        api_calls=3,
        image_size="4K",
        thinking_level="high",
        layout="6view",
        aspect_ratio="3:2",
        generate_normal=True,
        generate_depth=True,
        grid_res=288,
        depth_carve=0.40,
        est_cost_usd=0.339,
        est_cost_label="$0.339 / asset",
    ),
    "ultra-8k": Preset(
        name="ultra-8k",
        description="Maximum 8K studio hero asset: 3 calls (8K 6-view Albedo + Normal + Depth, high thinking).",
        api_calls=3,
        image_size="8K",
        thinking_level="high",
        layout="6view",
        aspect_ratio="3:2",
        generate_normal=True,
        generate_depth=True,
        grid_res=320,
        depth_carve=0.40,
        est_cost_usd=1.021,
        est_cost_label="$1.021 / asset",
    ),
}


def get_preset(name: str) -> Preset:
    """Return a preset by name or alias (case-insensitive) or raise ValueError."""
    key = name.strip().lower()
    key = PRESET_ALIASES.get(key, key)
    if key not in PRESETS:
        valid = ", ".join(PRESETS.keys())
        raise ValueError(f"Unknown preset '{name}'. Valid presets: {valid}")
    return PRESETS[key]


def list_presets() -> List[dict[str, object]]:
    """Return all presets as JSON-serializable dictionaries."""
    return [p.to_dict() for p in PRESETS.values()]
