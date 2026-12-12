#!/usr/bin/env python3
"""Example 02: Parametric Character Studio + AutoFit + 6-View Guides ($0 API cost).

Demonstrates the Banana2Mesh v1.0 C++20 parametric character engine (`b2m.character`):
  - 9-slider `BodyParams` customization
  - Layered sculpted hair (`high_ponytail`), auto-fitted armor (`valkyrie_armor`), and wings (`feathered_angel`)
  - `SpatialBodyGrid` zero-penetration garment `auto_fit_garment` verification (`min_clearance_mm`)
  - Exact anatomical `rig_profile.json` export for downstream skeletal rigging
  - Turntable PBR preview + pixel-locked 6-view orthographic guide sheets ready for Nano Banana 3

Usage:
    python examples/02_parametric_character_studio.py
    python examples/02_parametric_character_studio.py --out-dir ./output/my_character
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import banana2mesh as b2m


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a parametric character with AutoFit & 6-view guides.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("output/examples/02_parametric_character"),
        help="Output directory for .glb, rig_profile.json, turntable PNG, and 6-view guides.",
    )
    parser.add_argument("--tile-res", type=int, default=384, help="Per-tile orthographic guide resolution.")
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Inspect available presets from the native C++20 core
    presets = b2m.character.list_presets()
    print(
        f"Native presets: {len(presets['hair_styles'])} hair styles, "
        f"{len(presets['outfit_sets'])} outfit sets, {len(presets['wing_styles'])} wing styles"
    )

    # 2. Customize the 9-slider anatomy blueprint
    params = b2m.BodyParams.female_anime()
    params.height = 1.78
    params.waist_ratio = 0.92
    params.hip_ratio = 1.06

    # 3. Assemble body + hair + auto-fitted armor + wings
    scene_model, rig_profile = b2m.character.build_character(
        params,
        hair="high_ponytail",
        outfit="valkyrie_armor",
        wings="feathered_angel",
        hand_pose="relaxed",
        auto_fit=True,
        clearance_mm=12.0,
        include_cape=True,
        include_metal=True,
        include_crown=True,
    )

    autofit = rig_profile["autofit"]
    print(
        f"AutoFit verified: min_clearance={autofit['min_clearance_mm']} mm "
        f"(target {autofit['target_clearance_mm']} mm), "
        f"adjusted {autofit['vertices_adjusted']}/{autofit['vertices_processed']} verts"
    )
    if autofit["min_clearance_mm"] < 11.5:
        raise RuntimeError(f"AutoFit clearance below threshold: {autofit}")

    scene = b2m.Scene(scene_model)
    report = scene.inspect()
    print(
        f"Assembled parts {scene.part_names}: "
        f"{report['total_vertices']:,} verts, {report['total_triangles']:,} tris"
    )

    # 4. Save GLB + rig_profile.json
    glb_path = out_dir / "valkyrie_parametric.glb"
    rig_path = out_dir / "rig_profile.json"
    scene.save(glb_path)
    rig_path.write_text(json.dumps(rig_profile, indent=2), encoding="utf-8")

    # 5. Render PBR turntable & pixel-locked 6-view orthographic guides ($0)
    turntable_path = out_dir / "valkyrie_turntable.png"
    scene.render(turntable_path, mode="turntable", res=512, shade="pbr")

    guides_dir = out_dir / "guides_6view"
    guides = scene.render_guides(guides_dir, layout="6view", tile_res=args.tile_res)
    print(f"Rendered 6-view guides ({guides['sheet_size'][0]}x{guides['sheet_size'][1]}) in {guides['elapsed_sec']}s")

    print(f"Saved GLB:         {glb_path}")
    print(f"Saved Rig Profile: {rig_path}")
    print(f"Saved Turntable:   {turntable_path}")
    print(f"Saved Clay Guide:  {guides['paths']['clay']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
