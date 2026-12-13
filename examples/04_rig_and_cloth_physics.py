#!/usr/bin/env python3
"""Example 04: glTF 2.0 Auto-Rigging, DQS Posing, Prop Sockets & C++20 XPBD Cloth/Hair Physics ($0 API cost).

Demonstrates the Banana2Mesh v1.1 rigging and XPBD simulation pipeline end-to-end:
  - Build a parametric anime Valkyrie character with separate head, braided hair, cape & AutoFit (`b2m.character`)
  - Forge a watertight procedural CAD sword (`b2m.cad`) using a Bishop swept diamond blade, filleted guard & pommel
  - Auto-rig the character with the 20-bone glTF 2.0 humanoid skeleton + embed `idle_breathe` & `walk_cycle` clips
  - Export the animated rigged `.glb` (ready for Blender, Unity, Godot, Three.js)
  - Pose into `sword_ready` via Dual-Quaternion Skinning (DQS), run C++20 XPBD cloth & hair wind simulation
    with posed tapered body-capsule collision, and attach the CAD sword to the `hand_r` socket
  - Save the final posed, wind-draped hero `.glb` and render a turntable preview PNG

Usage:
    python examples/04_rig_and_cloth_physics.py
    python examples/04_rig_and_cloth_physics.py --out-dir ./output/my_rig_physics
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import banana2mesh as b2m
from banana2mesh.mesh_toolkit.glb_io import MaterialData


def build_cad_sword() -> b2m.Scene:
    """Build a compact watertight procedural CAD sword whose grip pivot sits at (0, -0.11, 0)."""
    t = np.linspace(0.0, 1.0, 24, dtype=np.float32)
    blade_path = np.column_stack([
        0.025 * (t ** 2),
        0.02 + 0.78 * t,
        np.zeros_like(t),
    ]).astype(np.float32)
    blade_scales = np.where(
        t < 0.84,
        1.0 - 0.14 * t,
        np.maximum(0.05, (1.0 - t) / 0.16 * 0.86),
    ).astype(np.float32)
    prof = b2m.cad.blade_profile(width=0.044, thickness=0.0085, kind="diamond", fuller_width=0.014, fuller_depth=0.0015)
    blade = b2m.cad.sweep(blade_path, prof, scales=blade_scales, cap_ends=True)

    guard = b2m.cad.box(0.20, 0.022, 0.052, bevel=0.004).smooth_union(
        b2m.cad.cylinder(0.026, 0.022, 0.055, segs=24).translate(0.0, 0.018, 0.0),
        radius=0.008,
        fillet="rolling_ball",
        resolution=48,
    )
    grip = b2m.cad.cylinder(0.017, 0.019, 0.22, segs=20).translate(0.0, -0.11, 0.0)
    pommel = b2m.cad.crystal(radius=0.026, seed=7, n_planes=12).translate(0.0, -0.235, 0.0)

    steel_mat = MaterialData(name="sword_steel", base_color_factor=(0.84, 0.87, 0.92, 1.0), metallic_factor=0.94, roughness_factor=0.20)
    gold_mat = MaterialData(name="sword_gold", base_color_factor=(0.86, 0.68, 0.34, 1.0), metallic_factor=0.90, roughness_factor=0.26)
    grip_mat = MaterialData(name="sword_grip", base_color_factor=(0.15, 0.13, 0.18, 1.0), metallic_factor=0.06, roughness_factor=0.68)
    gem_mat = MaterialData(name="sword_gem", base_color_factor=(0.24, 0.56, 0.96, 1.0), metallic_factor=0.22, roughness_factor=0.12)

    return b2m.Scene.from_parts(
        b2m.Mesh(blade.to_mesh_part(name="sword_blade", material=steel_mat)),
        b2m.Mesh(guard.to_mesh_part(name="sword_guard", material=gold_mat)),
        b2m.Mesh(grip.to_mesh_part(name="sword_grip", material=grip_mat)),
        b2m.Mesh(pommel.to_mesh_part(name="sword_pommel", material=gem_mat)),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Auto-rig, pose, attach CAD sword, and run C++20 XPBD cloth/hair physics.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("output/examples/04_rig_and_cloth_physics"),
        help="Output directory for rigged & physics-simulated .glb files and preview PNG.",
    )
    parser.add_argument("--steps", type=int, default=45, help="XPBD simulation frames (default: 45).")
    parser.add_argument("--no-render", action="store_true", help="Skip turntable preview PNG rendering.")
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build a parametric anime Valkyrie character with separate head, braided hair & cape ($0)
    print("1. Building parametric Valkyrie character + procedural CAD sword...")
    char_model, rig_profile = b2m.character.build_character(
        b2m.BodyParams.female_anime(),
        hair="braided_long",
        outfit="valkyrie_armor",
        separate_head=True,
        hand_pose="grip",
        auto_fit=True,
        clearance_mm=12.0,
        include_cape=True,
        include_metal=True,
        include_crown=True,
    )
    sword_scene = build_cad_sword()

    # 2. Auto-rig with 20-bone glTF 2.0 skeleton + embed looping animations
    print("2. Auto-rigging 20-bone skeleton & embedding idle_breathe + walk_cycle animations...")
    rigged = (
        b2m.Scene(char_model)
        .auto_rig(rig_profile=rig_profile, smooth_iters=6)
        .add_animation("idle_breathe", duration=3.0, fps=24)
        .add_animation("walk_cycle", duration=1.4, fps=24)
    )
    rigged_glb = out_dir / "valkyrie_rigged_animated.glb"
    rig_info = rigged.save(rigged_glb)
    print(
        f"   Saved animated glTF 2.0 GLB: {rigged_glb} "
        f"({rig_info['joints']} joints, {rig_info['animations']} clips, {rig_info['size_kb']} KB)"
    )

    # 3. Pose into `sword_ready` (DQS) & run C++20 XPBD cloth/hair wind physics
    print(f"3. Posing into 'sword_ready' (DQS) & running C++20 XPBD wind simulation ({args.steps} frames)...")
    draped = rigged.simulate_physics(
        rig_profile=rig_profile,
        pose="sword_ready",
        wind=(3.4, 0.35, -1.1),
        steps=args.steps,
        hair_preset="anime_hair",
        cloth_preset="silk_cape",
        skirt_preset="pleated_skirt",
        use_dqs=True,
    )
    for part_name, pm in draped.last_report["simulated_parts"].items():
        print(
            f"   [xpbd:{part_name:<6}] preset={pm['preset']} "
            f"pinned={pm['n_pinned']} free={pm['n_free']} "
            f"max_disp={pm['max_displacement_m']:.4f} m min_y={pm['min_y']:.4f} m"
        )

    # 4. Attach the procedural CAD sword to the posed `hand_r` bone socket
    print("4. Attaching CAD sword to posed 'hand_r' bone socket...")
    draped.attach_prop(
        sword_scene,
        bone_name="hand_r",
        pose="sword_ready",
        local_offset=(0.0, 0.0, 0.0),
        local_euler_deg=(78.0, 0.0, 12.0),
        prop_pivot=(0.0, -0.11, 0.0),
        scale=1.0,
    )

    hero_glb = out_dir / "valkyrie_sword_wind.glb"
    hero_info = draped.save(hero_glb)
    print(f"   Saved hero GLB: {hero_glb} ({hero_info['parts']} parts, {hero_info['triangles']:,} tris)")

    if not args.no_render:
        preview_png = out_dir / "valkyrie_sword_wind_turntable.png"
        draped.render(preview_png, mode="turntable", res=384, shade="pbr")
        print(f"   Saved turntable preview: {preview_png}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
