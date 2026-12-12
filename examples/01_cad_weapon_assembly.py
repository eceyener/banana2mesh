#!/usr/bin/env python3
"""Example 01: Procedural CAD Sword Assembly ($0 API cost, zero GPU).

Demonstrates the Banana2Mesh v1.0 C++20 CAD/CSG kernel (`b2m.cad`) + fluent SDK:
  - Bishop RMF swept curved diamond blade with fuller groove (`blade_profile` + `sweep`)
  - Beveled crossguard + rolling-ball dihedral SDF fillet (`smooth_union`)
  - Extruded 3D Roman-stroke engraving (`cad.text`) on the guard plate
  - Revolved handle/pommel cap + faceted Wulff crystal pommel gem
  - Watertight manifold verification (`SolidStats`), `Mesh.inspect()`, PBR turntable render, `.glb` & `.obj` export

Usage:
    python examples/01_cad_weapon_assembly.py
    python examples/01_cad_weapon_assembly.py --out-dir ./output/my_sword
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import banana2mesh as b2m
from banana2mesh.mesh_toolkit.glb_io import MaterialData


def build_sword_assembly() -> tuple[b2m.Scene, dict[str, b2m.cad.SolidStats]]:
    """Construct a multi-part watertight fantasy/samurai sword using `b2m.cad`."""
    stats_map: dict[str, b2m.cad.SolidStats] = {}

    # 1. Curved fullered blade via Bishop rotation-minimizing frame sweep
    t = np.linspace(0.0, 1.0, 28, dtype=np.float32)
    blade_path = np.column_stack([
        0.042 * (t ** 2),      # subtle katana sori curvature in +X
        0.02 + 0.86 * t,       # blade length along +Y
        np.zeros_like(t),
    ]).astype(np.float32)
    blade_scales = np.where(
        t < 0.84,
        1.0 - 0.14 * t,
        np.maximum(0.04, (1.0 - t) / 0.16 * 0.88),
    ).astype(np.float32)
    prof = b2m.cad.blade_profile(
        width=0.048,
        thickness=0.009,
        kind="diamond",
        fuller_width=0.015,
        fuller_depth=0.0018,
        n=16,
    )
    blade_solid = b2m.cad.sweep(blade_path, prof, scales=blade_scales, cap_ends=True)
    stats_map["blade"] = blade_solid.stats()

    # 2. Beveled crossguard + central habaki collar fused with a rolling-ball SDF fillet
    guard_bar = b2m.cad.box(0.22, 0.024, 0.062, bevel=0.005)
    collar = b2m.cad.cylinder(0.030, 0.024, 0.065, segs=32).translate(0.0, 0.022, 0.0)
    guard_filleted = guard_bar.smooth_union(
        collar,
        radius=0.010,
        fillet="rolling_ball",
        resolution=64,
    )

    # Subtle engraved 3D crest lettering on front & back faces of the crossguard
    crest_front = (
        b2m.cad.text("SOL", height=0.016, depth=0.008, stroke_width=0.0028)
        .translate(0.0, 0.0, 0.031)
    )
    crest_back = (
        b2m.cad.text("SOL", height=0.016, depth=0.008, stroke_width=0.0028)
        .rotate(0.0, 180.0, 0.0)
        .translate(0.0, 0.0, -0.031)
    )
    guard_solid = b2m.cad.merge([guard_filleted, crest_front, crest_back])
    stats_map["guard"] = guard_filleted.stats()

    # 3. Revolved grip (tsuka) + pommel collar + faceted Wulff crystal gem
    grip_profile = np.array([
        [0.000, -0.255],
        [0.024, -0.255],
        [0.027, -0.235],
        [0.018, -0.215],
        [0.017, -0.115],
        [0.019, -0.025],
        [0.023, -0.005],
        [0.000, -0.005],
    ], dtype=np.float32)
    grip_solid = b2m.cad.revolve(grip_profile, segs=32, arc_deg=360.0)
    stats_map["grip"] = grip_solid.stats()

    pommel_gem = (
        b2m.cad.crystal(radius=0.028, seed=7, n_planes=14)
        .scale(1.0, 1.35, 1.0)
        .translate(0.0, -0.278, 0.0)
    )
    stats_map["pommel_gem"] = pommel_gem.stats()

    # Wrap solids into a multi-part fluent Scene with physically plausible PBR materials
    blade_mat = MaterialData(
        name="damascus_steel",
        base_color_factor=(0.82, 0.85, 0.90, 1.0),
        metallic_factor=0.94,
        roughness_factor=0.20,
    )
    guard_mat = MaterialData(
        name="burnished_bronze",
        base_color_factor=(0.82, 0.64, 0.32, 1.0),
        metallic_factor=0.88,
        roughness_factor=0.28,
    )
    grip_mat = MaterialData(
        name="wrapped_leather",
        base_color_factor=(0.14, 0.13, 0.17, 1.0),
        metallic_factor=0.05,
        roughness_factor=0.68,
    )
    gem_mat = MaterialData(
        name="sapphire_crystal",
        base_color_factor=(0.24, 0.56, 0.96, 1.0),
        metallic_factor=0.25,
        roughness_factor=0.12,
    )

    blade_mesh = b2m.Mesh(blade_solid.to_mesh_part(name="blade", material=blade_mat))
    guard_mesh = b2m.Mesh(guard_solid.to_mesh_part(name="guard", material=guard_mat))
    grip_mesh = b2m.Mesh(grip_solid.to_mesh_part(name="grip", material=grip_mat))
    gem_mesh = b2m.Mesh(pommel_gem.to_mesh_part(name="pommel_gem", material=gem_mat))

    # Run Mesh.inspect() on the swept blade to verify mesh_toolkit compatibility
    blade_report = blade_mesh.inspect()
    assert blade_report["triangles"] > 0

    scene = b2m.Scene.from_parts(blade_mesh, guard_mesh, grip_mesh, gem_mesh)
    scene.transform(ground=True, center_xz=True)
    return scene, stats_map


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a watertight procedural CAD sword assembly.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("output/examples/01_cad_weapon"),
        help="Directory for exported .glb, .obj, and turntable preview PNG.",
    )
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Building procedural CAD sword via banana2mesh.cad (C++20 native kernel)...")
    scene, stats_map = build_sword_assembly()

    for name, st in stats_map.items():
        print(
            f"  [solid:{name:<10}] closed={st.is_closed} defects={st.defect_edges} "
            f"vol={st.signed_volume:.6f} verts={st.vertices} tris={st.triangles}"
        )
        if not st.is_closed or st.defect_edges != 0 or st.signed_volume <= 0.0:
            raise RuntimeError(f"Solid '{name}' failed watertightness invariant: {st}")

    scene_report = scene.inspect()
    print(
        f"Scene inspect: {scene_report['parts_count']} parts, "
        f"{scene_report['total_vertices']:,} verts, {scene_report['total_triangles']:,} tris"
    )

    glb_path = out_dir / "cad_sword.glb"
    obj_path = out_dir / "cad_sword.obj"
    png_path = out_dir / "cad_sword_turntable.png"

    scene.save(glb_path)
    scene.save(obj_path)
    scene.part("blade").render(out_dir / "blade_closeup.png", mode="closeup", res=384, shade="pbr")
    scene.render(png_path, mode="turntable", res=512, shade="pbr")

    print(f"Saved GLB:       {glb_path}")
    print(f"Saved OBJ:       {obj_path}")
    print(f"Saved Turntable: {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
