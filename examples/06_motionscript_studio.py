"""Example 06: Declarative MotionScript (.b2m.anim), SO(3) Collision & Skinned Grip Studio ($0 CPU).

Demonstrates:
  1. Validating & baking `examples/animations/valkyrie_roundhouse_kick.b2m.anim` (zero foot-skate,
     compile-time SO(3) clearance, unlagged unilateral femur skirt flare).
  2. Validating & baking `examples/animations/katana_three_hit_kata.b2m.anim` onto a procedural
     CAD katana (19-station HandleProfile skinned finger-wrap <= 0.25 mm, 2-hand Arm IK,
     SO(3) weapon-vs-body clearance, viscoelastic recoil & glowing slash trail).

Run at $0 API cost:
    uv run python examples/06_motionscript_studio.py
"""
from __future__ import annotations

import json
from pathlib import Path

import banana2mesh as b2m
from banana2mesh.mesh_toolkit.glb_io import SceneModel, save_mesh


def build_cad_katana() -> SceneModel:
    hilt = b2m.cad.cylinder(0.016, 0.014, 0.28, segs=18).translate(0.0, 0.14, 0.0)
    tsuba = b2m.cad.cylinder(0.044, 0.044, 0.010, segs=22).translate(0.0, 0.285, 0.0)
    blade = b2m.cad.box(0.009, 0.96, 0.032, bevel=0.002).translate(0.0, 0.77, 0.0)
    return SceneModel(
        parts=[
            hilt.to_mesh_part(name="tsuka"),
            tsuba.to_mesh_part(name="tsuba"),
            blade.to_mesh_part(name="blade"),
        ]
    )


def main() -> None:
    out_dir = Path("output/examples/06_motionscript_studio")
    out_dir.mkdir(parents=True, exist_ok=True)

    char_sm, rp = b2m.character.build_character(
        b2m.BodyParams.female_anime(),
        hair="braided_long",
        outfit="valkyrie_armor",
        separate_head=True,
        auto_fit=True,
        clearance_mm=12.0,
        include_cape=True,
        include_metal=True,
    )
    katana = build_cad_katana()

    # 1. Bake high side kick MotionScript (.b2m.anim)
    kick_scene = b2m.Scene(char_sm.clone()).bake_motion_script(
        "examples/animations/valkyrie_roundhouse_kick.b2m.anim",
        rig_profile=rp,
        fps=24,
    )
    kick_glb = out_dir / "valkyrie_kick_motionscript.glb"
    save_mesh(kick_scene.model, kick_glb)

    # 2. Bake 2-hand katana kata MotionScript (.b2m.anim) with 19-station skinned grip + SO(3) weapon clearance
    kata_scene = b2m.Scene(char_sm.clone()).bake_motion_script(
        "examples/animations/katana_three_hit_kata.b2m.anim",
        rig_profile=rp,
        weapon=katana,
        weapon_type="katana",
        fps=24,
    )
    kata_glb = out_dir / "valkyrie_kata_motionscript.glb"
    save_mesh(kata_scene.model, kata_glb)

    print(
        json.dumps(
            {
                "ok": True,
                "kick_glb": str(kick_glb),
                "kick_report": kick_scene.last_report,
                "kata_glb": str(kata_glb),
                "kata_report": kata_scene.last_report,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
