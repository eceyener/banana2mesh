#!/usr/bin/env python3
"""Example 03: End-to-End Hybrid Guide -> Paint -> Retopo -> UV -> Game-Ready GLB.

Demonstrates the complete Banana2Mesh v1.0 hybrid workflow:
  1. Build a sharp procedural CAD hero relic via `b2m.cad`
  2. Render pixel-locked 4-view orthographic Clay, Normal, Depth & Mask guides ($0)
  3. Plan (default `--dry-run`, $0) or run (`--live`) Nano Banana 3 pixel-locked PBR painting
  4. Project multi-view Albedo + Normal sheets directly onto the mesh's UV atlas
     (zero Surface Nets voxelization loss — sharp CAD edges preserved!)
  5. Run 100% `--all-quad` curvature-aligned Quad Retopology (+ native quad `.obj`)
  6. Unwrap clean angle-based UV charts with world-space PBR Albedo + Normal rebaking
  7. Ground, center, render final diagnostic turntable, and export `game_ready.glb`

Usage:
    python examples/03_hybrid_guide_and_polish.py               # $0 offline dry-run
    python examples/03_hybrid_guide_and_polish.py --live        # calls configured Gemini/OpenRouter API
"""
from __future__ import annotations

import argparse
from pathlib import Path

import banana2mesh as b2m


def build_cad_lantern_guide() -> b2m.Scene:
    """Create a watertight CAD fantasy relic pedestal as the pixel-locked guide mesh."""
    base = b2m.cad.cylinder(0.30, 0.24, 0.14, segs=8).translate(0.0, 0.07, 0.0)
    pillar = b2m.cad.box(0.26, 0.42, 0.26, bevel=0.025).translate(0.0, 0.34, 0.0)
    cutout_x = b2m.cad.box(0.36, 0.22, 0.14, bevel=0.015).translate(0.0, 0.34, 0.0)
    cutout_z = b2m.cad.box(0.14, 0.22, 0.36, bevel=0.015).translate(0.0, 0.34, 0.0)

    housing = base.smooth_union(pillar, radius=0.02, fillet="rolling_ball", resolution=56)
    housing = housing.difference(cutout_x, method="dual_contour", resolution=56)
    housing = housing.difference(cutout_z, method="dual_contour", resolution=56)

    cap = b2m.cad.cylinder(0.28, 0.08, 0.16, segs=8).translate(0.0, 0.62, 0.0)
    finial = b2m.cad.crystal(radius=0.09, seed=19, n_planes=12).translate(0.0, 0.76, 0.0)
    body = housing.union(cap, method="dual_contour", resolution=56)
    body = body.union(finial, method="dual_contour", resolution=56)

    mesh = b2m.Mesh(body.to_mesh_part(name="relic_lantern"))
    scene = b2m.Scene.from_parts(mesh).transform(ground=True, center_xz=True)
    return scene


def main() -> int:
    parser = argparse.ArgumentParser(description="Hybrid Guide -> Paint -> Retopo -> UV -> Game-Ready GLB.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("output/examples/03_hybrid_polish"),
        help="Output directory for intermediate guides, dry-run plan, and game_ready.glb.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Call the configured Nano Banana 3 API provider instead of running offline ($0).",
    )
    parser.add_argument("--provider", default="gemini", help="Provider name when --live is passed.")
    parser.add_argument("--preset", default="draft", help="Preset for hybrid painting (default: draft).")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Build watertight CAD guide mesh
    print("[1/6] Building watertight CAD relic guide mesh...")
    guide_scene = build_cad_lantern_guide()
    guide_glb = out_dir / "01_guide_cad.glb"
    guide_scene.save(guide_glb)

    # Step 2: Render pixel-locked orthographic guides ($0)
    print("[2/6] Rendering pixel-locked 4-view orthographic guides...")
    guides_dir = out_dir / "02_guides"
    guide_res = guide_scene.render_guides(guides_dir, layout="4view", tile_res=256)
    calib = guide_res["calibration"]

    # Step 3: Plan (dry-run, $0) or execute (--live) Nano Banana 3 pixel-locked painting
    prompt = "weathered bronze arcane lantern with oxidized verdigris patina and glowing sapphire crystal finial"
    hybrid_dir = out_dir / "03_hybrid_paint"
    print(f"[3/6] Running hybrid guided generation (live={args.live}, mode='project')...")
    hybrid_res = guide_scene.paint_with_ai(
        prompt,
        out_dir=hybrid_dir,
        mode="project",
        preset_name=args.preset,
        provider_name=args.provider,
        layout="4view",
        tex_size=512,
        guide_tile_res=256,
        dry_run=not args.live,
        quiet=True,
    )

    if args.live:
        print(f"      Live hybrid GLB generated: {hybrid_res['glb']}")
        work_mesh = b2m.Mesh.load(hybrid_res["glb"])
    else:
        print(
            f"      Dry-run plan ready: {hybrid_res['api_calls']} API call(s), "
            f"est. ${hybrid_res['est_cost_usd']:.3f} (pass --live to call API)"
        )
        # Step 4 (Offline $0 demonstration): Direct UV projection using the rendered clay & normal sheets
        print("[4/6] Projecting calibrated 4-view sheets directly onto CAD mesh UVs ($0)...")
        proj_scene = guide_scene.clone()
        proj_scene.project_sheets(
            calib,
            albedo_sheet=guide_res["paths"]["clay"],
            normal_sheet=guide_res["paths"]["normal"],
            tex_size=512,
            unwrap_if_missing=True,
        )
        proj_glb = out_dir / "04_projected.glb"
        proj_scene.save(proj_glb)
        work_mesh = proj_scene.part(0)

    # Step 5: Curvature-aligned 100% all-quad retopology + clean angle-based UV unwrap & PBR rebake
    print("[5/6] Running 100% all-quad retopology + clean UV unwrap & PBR rebake...")
    quad_obj_path = out_dir / "05_allquad.obj"
    (
        work_mesh
        .retopo(target_quads=1800, all_quad=True, crease_angle_deg=42.0, quad_obj_path=quad_obj_path)
        .uv_unwrap(angle_threshold_deg=48.0, tex_size=512, margin_px=4, rebake=True)
        .material(metallic=0.72, roughness=0.34, normal_scale=1.0)
        .transform(ground=True, center_xz=True, normalize_height=1.0)
    )

    # Step 6: Inspect, render final turntable, and save game_ready.glb
    print("[6/6] Verifying final asset and exporting game_ready.glb...")
    final_report = work_mesh.inspect()
    uv_report = work_mesh.uv_inspect()
    final_glb = out_dir / "game_ready.glb"
    final_png = out_dir / "game_ready_turntable.png"
    work_mesh.save(final_glb)
    work_mesh.render(final_png, mode="turntable", res=384, shade="pbr")

    print(
        f"Done! Final mesh: {final_report['vertices']:,} verts, {final_report['triangles']:,} tris | "
        f"UV islands={uv_report['uv_islands']}, coverage={uv_report['uv_coverage_pct']}%"
    )
    print(f"Saved Quad OBJ:  {quad_obj_path}")
    print(f"Saved Final GLB: {final_glb}")
    print(f"Saved Preview:   {final_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
