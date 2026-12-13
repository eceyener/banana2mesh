"""Example 06: C++20-Accelerated Python Animation Library (`b2m.animation`, $0 CPU).

Demonstrates:
  1. Fluent `b2m.Pose` & `b2m.Clip` keyframe authoring with C++20 C^1 SQUAD + PCHIP interpolation,
     hit-stop holds, pole-safe 2-hand Arm IK, Look-At IK, floor foot-grounding, secondary damped
     spring follow-through, and zero-phase periodic loop smoothing.
  2. C++20 Clip Algebra on existing Banana2Mesh animations:
     - Masked upper/lower body blending (`walk_cycle` legs + `katana_slash_combo` upper body)
     - Crossfade combo stitching (`combat_idle_stance` -> `katana_slash_combo` -> `overhead_cleave`)
     - Exact sagittal L<->R mirroring (`katana_slash_combo` -> left-handed mirror)
  3. Instant C++20 clip quality diagnostics (`clip_metrics`: angular velocity, loop seam, floor clearance).

Run at $0 API cost:
    uv run python examples/06_animation_library.py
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
    out_dir = Path("output/examples/06_animation_library")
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
    equipped, _ = b2m.combat.equip_weapon(
        char_sm.clone(),
        katana,
        rig_profile=rp,
        weapon_type="katana",
        pose=None,
        two_hand_ik=False,
    )
    assert equipped.skeleton is not None
    skel = equipped.skeleton

    # 1. Custom fluent C++20 SQUAD + 2H-IK + Look-At + Spring + Foot-Grounding clip
    ready = b2m.Pose.from_preset("combat_idle_stance").set_hand("r", "sword_grip").with_ik(left=1.0)
    coil = (
        ready.set_bone("pelvis", 4.0, -16.0, 2.0)
        .set_bone("chest", -10.0, -24.0, 3.0)
        .set_bone("upper_arm_r", -142.0, -14.0, -26.0)
        .set_bone("forearm_r", -46.0, 8.0, 10.0)
        .set_root(0.0, 0.01, -0.04)
    )
    cleave = (
        ready.set_bone("pelvis", 10.0, 22.0, -3.0)
        .set_bone("chest", 14.0, 28.0, -5.0)
        .set_bone("upper_arm_r", -26.0, 26.0, 20.0)
        .set_bone("forearm_r", -18.0, 16.0, 8.0)
        .set_root(0.0, -0.08, 0.14)
    )

    custom_clip = (
        b2m.Clip("valkyrie_squad_cleave", fps=24, loop=True)
        .at(0.00, ready, easing="squad")
        .at(0.60, coil, easing="squad")
        .at(1.10, cleave, easing="ease_strike", hold=0.14)
        .at(1.95, ready, easing="squad")
        .with_two_hand_ik(weapon_type="katana")
        .with_look_at(target=(0.1, 1.55, 2.2), weight=0.6)
        .with_foot_grounding()
        .with_secondary_spring(mask="torso", freq_hz=4.5, damping_ratio=0.72)
        .with_smoothing(passes=1, strength=0.65)
        .bake(skel)
    )

    # 2. C++20 Clip Algebra: masked walk+slash, crossfade combo & mirrored left-hand slash
    walk = b2m.animation.from_rig_clip(skel, "walk_cycle", duration=2.4, fps=24)
    slash = b2m.animation.from_combat_move(skel, "katana_slash_combo", duration=2.4, fps=24)
    cleave_std = b2m.animation.from_combat_move(skel, "overhead_cleave", duration=2.4, fps=24)

    walk_slash = b2m.animation.blend_clips(skel, walk, slash, weight=1.0, mask="upper_body", fps=24, name="walk_and_slash")
    stitched = b2m.animation.concat_clips(skel, [slash, cleave_std], crossfade_s=0.28, fps=24, loop=True, name="two_move_combo")
    mirrored = b2m.animation.mirror_clip(skel, slash, fps=24, name="slash_left_mirror")

    equipped.animations.extend([custom_clip, walk_slash, stitched, mirrored])
    out_glb = out_dir / "valkyrie_anim_library.glb"
    save_info = save_mesh(equipped, out_glb)

    report = {
        "ok": True,
        "glb": str(out_glb),
        "save": save_info,
        "metrics": {
            c.name: b2m.animation.clip_metrics(skel, c, fps=24)
            for c in equipped.animations
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
