"""CLI subcommands for the v1.0 Hybrid 3D Studio: `banana2mesh cad`, `banana2mesh char`, `banana2mesh hybrid`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from banana2mesh import cad, character_param as char_mod, hybrid
from banana2mesh.mesh_toolkit.glb_io import SceneModel, load_mesh, save_mesh
from banana2mesh.presets import DEFAULT_PRESET
from banana2mesh.providers import DEFAULT_PROVIDER, PROVIDER_REGISTRY


def _emit(payload: Dict[str, Any], as_json: bool) -> int:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    op = payload.get("op", "studio")
    print(f"[{op}] OK")
    for k, v in payload.items():
        if k in ("ok", "op"):
            continue
        if isinstance(v, (dict, list)):
            print(f"  {k}: {json.dumps(v, ensure_ascii=False)}")
        else:
            print(f"  {k}: {v}")
    return 0


# ---------------------------------------------------------------------------
# banana2mesh cad ...
# ---------------------------------------------------------------------------

def _save_solid(solid: cad.Solid, out_path: str, name: str, as_json: bool, op: str) -> int:
    stats = solid.stats()
    out_info = solid.save(out_path, name=name)
    return _emit(
        {
            "ok": True,
            "op": op,
            "stats": {
                "is_closed": stats.is_closed,
                "defect_edges": stats.defect_edges,
                "signed_volume": round(stats.signed_volume, 6),
                "vertices": stats.vertices,
                "triangles": stats.triangles,
            },
            "output": out_info,
        },
        as_json,
    )


def _cmd_cad_prim(args: argparse.Namespace) -> int:
    act = args.cad_action
    if act == "box":
        s = cad.box(args.sx, args.sy, args.sz, bevel=args.bevel)
    elif act == "sphere":
        s = cad.sphere(args.radius, segs=args.segs, rings=args.rings)
    elif act == "cylinder":
        r_top = args.r_bot if args.r_top is None else args.r_top
        s = cad.cylinder(args.r_bot, r_top, args.height, segs=args.segs)
    elif act == "capsule":
        s = cad.capsule(args.radius, args.height, segs=args.segs, rings=args.rings)
    elif act == "torus":
        s = cad.torus(args.major_r, args.minor_r, major_segs=args.major_segs, minor_segs=args.minor_segs)
    elif act == "crystal":
        s = cad.crystal(args.radius, seed=args.seed, n_planes=args.planes)
    elif act == "text":
        s = cad.text(args.text, height=args.height, depth=args.depth, stroke_width=args.stroke)
    else:
        raise ValueError(f"Unknown cad primitive '{act}'")
    return _save_solid(s, args.out, name=args.name or act, as_json=args.json, op=f"cad:{act}")


def _cmd_cad_boolean(args: argparse.Namespace) -> int:
    sa = load_mesh(args.mesh_a)
    sb = load_mesh(args.mesh_b)
    if not sa.parts or not sb.parts:
        raise ValueError("Both input meshes must contain at least one mesh part.")
    solid_a = cad.from_mesh_part(sa.parts[0])
    solid_b = cad.from_mesh_part(sb.parts[0])
    res = solid_a.boolean(
        solid_b,
        op=args.op,
        method=args.method,
        resolution=int(args.resolution),
        blend_radius=float(args.blend_radius),
        fillet=args.fillet,
    )
    return _save_solid(res, args.out, name=args.name or f"bool_{args.op}", as_json=args.json, op=f"cad:boolean:{args.op}")


def _cmd_cad_remesh_dc(args: argparse.Namespace) -> int:
    sc = load_mesh(args.input)
    if not sc.parts:
        raise ValueError("Input mesh is empty.")
    s = cad.from_mesh_part(sc.parts[0]).remesh_dc(resolution=int(args.resolution), offset=float(args.offset))
    return _save_solid(s, args.out, name=sc.parts[0].name, as_json=args.json, op="cad:remesh-dc")


def _cmd_cad_deform(args: argparse.Namespace) -> int:
    sc = load_mesh(args.input)
    if not sc.parts:
        raise ValueError("Input mesh is empty.")
    s = cad.from_mesh_part(sc.parts[0])
    if args.kind == "twist":
        out_s = s.twist(float(args.amount), axis=args.axis)
    elif args.kind == "taper":
        out_s = s.taper(float(args.amount), axis=args.axis)
    elif args.kind == "bend":
        out_s = s.bend(float(args.amount), axis=args.axis)
    else:
        raise ValueError(f"Unknown deform kind '{args.kind}'")
    return _save_solid(out_s, args.out, name=sc.parts[0].name, as_json=args.json, op=f"cad:deform:{args.kind}")


# ---------------------------------------------------------------------------
# banana2mesh char ...
# ---------------------------------------------------------------------------

def _body_params_from_args(args: argparse.Namespace) -> char_mod.BodyParams:
    preset = (getattr(args, "preset", None) or "female_anime").strip().lower()
    if preset in ("male", "male_heroic"):
        p = char_mod.BodyParams.male_heroic()
    elif preset in ("chibi", "stylized_chibi"):
        p = char_mod.BodyParams.stylized_chibi()
    else:
        p = char_mod.BodyParams.female_anime()

    for field_name in (
        "gender",
        "height",
        "shoulder_width",
        "bust_size",
        "bust_lift",
        "waist_ratio",
        "hip_ratio",
        "chin_sharpness",
        "leg_length_ratio",
    ):
        val = getattr(args, field_name, None)
        if val is not None:
            setattr(p, field_name, float(val))
    return p


def _cmd_char_presets(args: argparse.Namespace) -> int:
    data = char_mod.list_presets()
    return _emit({"ok": True, "op": "char:presets", **data}, args.json)


def _cmd_char_mannequin(args: argparse.Namespace) -> int:
    params = _body_params_from_args(args)
    hair_arg = None if (args.hair is None or str(args.hair).lower() == "none") else args.hair
    outfit_arg = None if (args.outfit is None or str(args.outfit).lower() == "none") else args.outfit
    wings_arg = None if (args.wings is None or str(args.wings).lower() == "none") else args.wings

    scene, rig = char_mod.build_character(
        params,
        hair=hair_arg,
        outfit=outfit_arg,
        wings=wings_arg,
        bare_feet=bool(args.bare_feet),
        hand_pose=args.hand_pose,
        auto_fit=not args.no_autofit,
        clearance_mm=float(args.clearance_mm),
        include_crown=bool(args.crown),
        include_cape=bool(args.cape),
    )
    out_info = save_mesh(scene, args.out)
    rig_path: Optional[str] = None
    if args.rig_out:
        rp = Path(args.rig_out)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(rig, indent=2), encoding="utf-8")
        rig_path = str(rp)
    return _emit(
        {
            "ok": True,
            "op": "char:mannequin",
            "output": out_info,
            "rig_profile_path": rig_path,
            "parts": [p.name for p in scene.parts],
            "rig_profile": rig,
        },
        args.json,
    )


def _cmd_char_autofit(args: argparse.Namespace) -> int:
    g_scene = load_mesh(args.garment)
    b_scene = load_mesh(args.body)
    if not g_scene.parts or not b_scene.parts:
        raise ValueError("Both garment and body meshes must contain at least one part.")
    g_part = g_scene.parts[g_scene.part_indices(args.garment_part)[0]]
    b_part = b_scene.parts[b_scene.part_indices(args.body_part)[0]]
    fitted, metrics = char_mod.auto_fit_garment(
        g_part,
        b_part,
        min_clearance_mm=float(args.clearance_mm),
        relax_iters=int(args.relax_iters),
        stiffness=float(args.stiffness),
        bust_bridge=bool(args.bust_bridge),
    )
    out_scene = SceneModel(parts=[fitted])
    out_info = save_mesh(out_scene, args.out)
    return _emit({"ok": True, "op": "char:autofit", "metrics": metrics, "output": out_info}, args.json)


def _cmd_char_rig_profile(args: argparse.Namespace) -> int:
    params = _body_params_from_args(args)
    rig = char_mod.build_rig_profile(params)
    return _emit({"ok": True, "op": "char:rig-profile", "rig_profile": rig}, args.json)


def _cmd_char_face_normals(args: argparse.Namespace) -> int:
    sc = load_mesh(args.input)
    idxs = sc.part_indices(args.part)
    for i in idxs:
        sc.parts[i] = char_mod.apply_transferred_face_normals(sc.parts[i], blend=float(args.blend))
    out_info = save_mesh(sc, args.out)
    return _emit({"ok": True, "op": "char:face-normals", "output": out_info}, args.json)


# ---------------------------------------------------------------------------
# banana2mesh hybrid ...
# ---------------------------------------------------------------------------

def _cmd_hybrid_guides(args: argparse.Namespace) -> int:
    sc = load_mesh(args.input)
    res = hybrid.render_ortho_guides(
        sc,
        out_dir=Path(args.out),
        layout=args.layout,
        tile_res=int(args.tile_res),
        part_filter=args.part,
    )
    payload = {
        "ok": True,
        "op": "hybrid:guides",
        "layout": res.get("layout"),
        "tile_res": res.get("tile_res"),
        "paths": res.get("paths"),
        "calibration": res["calibration"].to_dict() if hasattr(res.get("calibration"), "to_dict") else res.get("calibration_dict"),
        "elapsed_sec": res.get("elapsed_sec"),
    }
    return _emit(payload, args.json)


def _cmd_hybrid_project(args: argparse.Namespace) -> int:
    sc = load_mesh(args.input)
    cal_data = json.loads(Path(args.calibration).read_text(encoding="utf-8-sig"))
    cal = hybrid.GuideCalibration.from_dict(cal_data)
    res = hybrid.project_multiview_to_mesh(
        sc,
        cal,
        albedo_sheet=Path(args.albedo),
        normal_sheet=Path(args.normal) if args.normal else None,
        tex_size=int(args.tex_size),
        unwrap_if_missing=not args.no_unwrap,
        force_unwrap=bool(args.force_unwrap),
        part_filter=args.part,
    )
    out_info = save_mesh(sc, args.out)
    return _emit({"ok": True, "op": "hybrid:project", "projection": res, "output": out_info}, args.json)


def _cmd_hybrid_paint(args: argparse.Namespace) -> int:
    res = hybrid.run_hybrid_guided_generation(
        guide_mesh_path=Path(args.input),
        prompt=args.prompt,
        out_dir=Path(args.out),
        mode=args.mode,
        preset_name=args.preset,
        provider_name=args.provider,
        model=args.model,
        layout=args.layout,
        image_size=args.size,
        tex_size=int(args.tex_size),
        guide_tile_res=int(args.guide_tile_res),
        grid_res=args.grid,
        depth_carve=args.depth_carve,
        dry_run=bool(args.dry_run),
        quiet=bool(args.json),
    )
    return _emit(res, args.json)


def _cmd_hybrid_character(args: argparse.Namespace) -> int:
    from banana2mesh.hybrid_character import run_hybrid_character_generation

    params = _body_params_from_args(args)
    hair_arg = None if (args.hair is None or str(args.hair).lower() == "none") else args.hair
    outfit_arg = None if (args.outfit is None or str(args.outfit).lower() == "none") else args.outfit
    wings_arg = None if (args.wings is None or str(args.wings).lower() == "none") else args.wings

    res = run_hybrid_character_generation(
        subject=args.prompt,
        out_dir=Path(args.out),
        body_params=params,
        hair=hair_arg,
        outfit=outfit_arg,
        wings=wings_arg,
        bare_feet=bool(args.bare_feet),
        hand_pose=args.hand_pose,
        include_cape=not args.no_cape,
        include_metal=not args.no_metal,
        include_crown=bool(args.crown),
        a_pose_deg=float(args.a_pose_deg),
        clearance_mm=float(args.clearance_mm),
        preset_name=args.preset_quality,
        provider_name=args.provider,
        model=args.model,
        image_size=args.size,
        tex_size=int(args.tex_size),
        head_closeup=not args.no_head_closeup,
        dry_run=bool(args.dry_run),
        quiet=bool(args.json),
    )
    return _emit(res, args.json)


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

def _add_body_param_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--preset", choices=["female_anime", "male_heroic", "stylized_chibi"], default="female_anime", help="Base proportion preset.")
    p.add_argument("--gender", type=float, default=None, help="Gender blend [0=female .. 1=male].")
    p.add_argument("--height", type=float, default=None, help="Character height in meters (e.g. 1.68).")
    p.add_argument("--shoulder-width", type=float, default=None, help="Shoulder width multiplier.")
    p.add_argument("--bust-size", type=float, default=None, help="Bust size slider.")
    p.add_argument("--bust-lift", type=float, default=None, help="Bust lift slider.")
    p.add_argument("--waist-ratio", type=float, default=None, help="Waist ratio multiplier.")
    p.add_argument("--hip-ratio", type=float, default=None, help="Hip ratio multiplier.")
    p.add_argument("--chin-sharpness", type=float, default=None, help="Jaw/chin sharpness slider.")
    p.add_argument("--leg-length-ratio", type=float, default=None, help="Leg length proportion multiplier.")


def register_studio_subparsers(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Attach `cad`, `char`, and `hybrid` subcommand groups to the main banana2mesh CLI."""
    # 1) cad
    p_cad = subparsers.add_parser("cad", help="Zero-dep C++20 Procedural CAD & 5-mode CSG kernel CLI.")
    csub = p_cad.add_subparsers(dest="cad_action", required=True)

    for prim, desc in (
        ("box", "Create a sharp or beveled box solid."),
        ("sphere", "Create a watertight UV sphere solid."),
        ("cylinder", "Create a cylinder or frustum cone solid."),
        ("capsule", "Create a watertight capsule solid."),
        ("torus", "Create a watertight torus solid."),
        ("crystal", "Create a faceted Wulff crystal solid."),
        ("text", "Extrude 3D stroke-font text geometry."),
    ):
        pp = csub.add_parser(prim, help=desc)
        if prim == "box":
            pp.add_argument("--sx", type=float, default=1.0)
            pp.add_argument("--sy", type=float, default=1.0)
            pp.add_argument("--sz", type=float, default=1.0)
            pp.add_argument("--bevel", type=float, default=0.0)
        elif prim == "sphere":
            pp.add_argument("--radius", type=float, default=0.5)
            pp.add_argument("--segs", type=int, default=32)
            pp.add_argument("--rings", type=int, default=16)
        elif prim == "cylinder":
            pp.add_argument("--r-bot", type=float, default=0.4)
            pp.add_argument("--r-top", type=float, default=None)
            pp.add_argument("--height", type=float, default=1.0)
            pp.add_argument("--segs", type=int, default=32)
        elif prim == "capsule":
            pp.add_argument("--radius", type=float, default=0.25)
            pp.add_argument("--height", type=float, default=1.0)
            pp.add_argument("--segs", type=int, default=24)
            pp.add_argument("--rings", type=int, default=12)
        elif prim == "torus":
            pp.add_argument("--major-r", type=float, default=0.5)
            pp.add_argument("--minor-r", type=float, default=0.15)
            pp.add_argument("--major-segs", type=int, default=32)
            pp.add_argument("--minor-segs", type=int, default=16)
        elif prim == "crystal":
            pp.add_argument("--radius", type=float, default=0.5)
            pp.add_argument("--seed", type=int, default=42)
            pp.add_argument("--planes", type=int, default=14)
        elif prim == "text":
            pp.add_argument("text", help="Text string to extrude.")
            pp.add_argument("--height", type=float, default=0.3)
            pp.add_argument("--depth", type=float, default=0.06)
            pp.add_argument("--stroke", type=float, default=0.03)
        pp.add_argument("-o", "--out", required=True, help="Output .glb or .obj path.")
        pp.add_argument("--name", default=None, help="Mesh part name.")
        pp.add_argument("--json", action="store_true")
        pp.set_defaults(func=_cmd_cad_prim)

    p_bool = csub.add_parser("boolean", help="Run 5-mode CSG boolean (ExactBsp, Arrangements, DualContour, SdfBlend) between two meshes.")
    p_bool.add_argument("mesh_a", help="First mesh (.glb/.obj).")
    p_bool.add_argument("mesh_b", help="Second mesh (.glb/.obj).")
    p_bool.add_argument("--op", choices=["union", "difference", "intersection"], default="union")
    p_bool.add_argument("--method", choices=["auto", "exact_bsp", "arrangements", "dual_contour", "sdf_blend"], default="auto")
    p_bool.add_argument("--resolution", type=int, default=64, help="Grid resolution for dual_contour / sdf_blend (default: 64).")
    p_bool.add_argument("--blend-radius", type=float, default=0.0, help="Smooth fillet blend radius (default: 0.0).")
    p_bool.add_argument("--fillet", choices=["poly_smin", "rolling_ball", "chamfer", "c2_quintic"], default="rolling_ball")
    p_bool.add_argument("-o", "--out", required=True)
    p_bool.add_argument("--name", default=None)
    p_bool.add_argument("--json", action="store_true")
    p_bool.set_defaults(func=_cmd_cad_boolean)

    p_dc = csub.add_parser("remesh-dc", help="Watertight Hermite QEF Dual Contouring remesh / shell offset.")
    p_dc.add_argument("input", help="Input .glb or .obj.")
    p_dc.add_argument("--resolution", type=int, default=64)
    p_dc.add_argument("--offset", type=float, default=0.0)
    p_dc.add_argument("-o", "--out", required=True)
    p_dc.add_argument("--json", action="store_true")
    p_dc.set_defaults(func=_cmd_cad_remesh_dc)

    p_def = csub.add_parser("deform", help="Apply analytic twist, taper, or bend deformer.")
    p_def.add_argument("input", help="Input .glb or .obj.")
    p_def.add_argument("--kind", choices=["twist", "taper", "bend"], required=True)
    p_def.add_argument("--amount", type=float, required=True)
    p_def.add_argument("--axis", choices=["x", "y", "z"], default="y")
    p_def.add_argument("-o", "--out", required=True)
    p_def.add_argument("--json", action="store_true")
    p_def.set_defaults(func=_cmd_cad_deform)

    # 2) char
    p_char = subparsers.add_parser("char", help="Zero-dep C++20 Parametric Character, Wardrobe, Hair, Wings & AutoFit CLI.")
    hsub = p_char.add_subparsers(dest="char_action", required=True)

    p_cp = hsub.add_parser("presets", help="List all hair, outfit, wing, and body part presets.")
    p_cp.add_argument("--json", action="store_true")
    p_cp.set_defaults(func=_cmd_char_presets)

    p_cm = hsub.add_parser("mannequin", help="Generate a parametric character (body + optional hair, auto-fitted outfit, wings & rig_profile).")
    _add_body_param_flags(p_cm)
    p_cm.add_argument("--hair", default="none", help="Hair preset name or index (0..7, or 'none').")
    p_cm.add_argument("--outfit", default="none", help="Outfit preset name or index (0..6, or 'none').")
    p_cm.add_argument("--wings", default="none", help="Wing preset name or index (0..4, or 'none').")
    p_cm.add_argument("--bare-feet", action="store_true", help="Use bare 5-toe feet instead of boots.")
    p_cm.add_argument("--hand-pose", choices=["relaxed", "grip"], default="relaxed")
    p_cm.add_argument("--crown", action="store_true", help="Include crown accessory.")
    p_cm.add_argument("--cape", action="store_true", help="Include cape & clasp.")
    p_cm.add_argument("--no-autofit", action="store_true", help="Disable SpatialBodyGrid garment auto-fit.")
    p_cm.add_argument("--clearance-mm", type=float, default=12.0, help="Target minimum garment clearance in mm (default: 12.0).")
    p_cm.add_argument("-o", "--out", required=True, help="Output .glb or .obj path.")
    p_cm.add_argument("--rig-out", default=None, help="Optional JSON path to save rig_profile.")
    p_cm.add_argument("--json", action="store_true")
    p_cm.set_defaults(func=_cmd_char_mannequin)

    p_af = hsub.add_parser("autofit", help="Fit any garment mesh over a body mesh with guaranteed zero penetration (min_clearance_mm).")
    p_af.add_argument("--garment", required=True, help="Garment .glb/.obj path.")
    p_af.add_argument("--body", required=True, help="Body .glb/.obj path.")
    p_af.add_argument("--garment-part", default=None, help="Part selector in garment mesh.")
    p_af.add_argument("--body-part", default=None, help="Part selector in body mesh.")
    p_af.add_argument("--clearance-mm", type=float, default=12.0)
    p_af.add_argument("--relax-iters", type=int, default=12)
    p_af.add_argument("--stiffness", type=float, default=0.35)
    p_af.add_argument("--bust-bridge", action="store_true")
    p_af.add_argument("-o", "--out", required=True)
    p_af.add_argument("--json", action="store_true")
    p_af.set_defaults(func=_cmd_char_autofit)

    p_rp = hsub.add_parser("rig-profile", help="Compute exact joint hierarchy rig_profile JSON from BodyParams.")
    _add_body_param_flags(p_rp)
    p_rp.add_argument("--json", action="store_true")
    p_rp.set_defaults(func=_cmd_char_rig_profile)

    p_fn = hsub.add_parser("face-normals", help="Apply stylized transferred ellipsoid face normals to a head mesh.")
    p_fn.add_argument("input", help="Input .glb/.obj path.")
    p_fn.add_argument("--part", default=None)
    p_fn.add_argument("--blend", type=float, default=0.85)
    p_fn.add_argument("-o", "--out", required=True)
    p_fn.add_argument("--json", action="store_true")
    p_fn.set_defaults(func=_cmd_char_face_normals)

    # 3) hybrid
    p_hyb = subparsers.add_parser("hybrid", help="Hybrid CAD/Mannequin <-> Nano Banana 3 pixel-locked guide & projection workflows.")
    ysub = p_hyb.add_subparsers(dest="hybrid_action", required=True)

    p_hg = ysub.add_parser("guides", help="Render pixel-locked 4/6-view orthographic Clay, Normal, Depth & Mask guides from any mesh ($0).")
    p_hg.add_argument("input", help="Input CAD/mannequin .glb or .obj.")
    p_hg.add_argument("--out", required=True, help="Output directory for guide PNGs and calibration JSON.")
    p_hg.add_argument("--layout", choices=["4view", "6view"], default="6view")
    p_hg.add_argument("--tile-res", type=int, default=512, help="Per-tile guide resolution (default: 512).")
    p_hg.add_argument("--part", default=None)
    p_hg.add_argument("--json", action="store_true")
    p_hg.set_defaults(func=_cmd_hybrid_guides)

    p_hp = ysub.add_parser("project", help="Project multi-view Albedo & Normal PNG sheets directly onto a mesh's UV atlas ($0).")
    p_hp.add_argument("input", help="Target .glb/.obj mesh.")
    p_hp.add_argument("--calibration", required=True, help="Path to guide_calibration.json.")
    p_hp.add_argument("--albedo", required=True, help="Multi-view Albedo PNG sheet.")
    p_hp.add_argument("--normal", default=None, help="Optional multi-view Normal PNG sheet.")
    p_hp.add_argument("--tex-size", type=int, default=2048)
    p_hp.add_argument("--no-unwrap", action="store_true")
    p_hp.add_argument("--force-unwrap", action="store_true")
    p_hp.add_argument("--part", default=None)
    p_hp.add_argument("-o", "--out", required=True)
    p_hp.add_argument("--json", action="store_true")
    p_hp.set_defaults(func=_cmd_hybrid_project)

    p_hpt = ysub.add_parser("paint", help="End-to-end Guide -> Nano Banana 3 -> Direct UV Projection / SDF Fusion pipeline.")
    p_hpt.add_argument("input", help="Guide CAD/mannequin .glb or .obj.")
    p_hpt.add_argument("prompt", help="Material/detail description to paint onto the guide mesh.")
    p_hpt.add_argument("--out", required=True, help="Output directory.")
    p_hpt.add_argument("--mode", choices=["project", "fuse"], default="project", help="'project' paints directly onto CAD/quad UVs; 'fuse' carves 3D detail via Surface Nets.")
    p_hpt.add_argument("--preset", default=DEFAULT_PRESET)
    p_hpt.add_argument("--provider", choices=list(PROVIDER_REGISTRY.keys()), default=DEFAULT_PROVIDER)
    p_hpt.add_argument("--model", default=None)
    p_hpt.add_argument("--layout", choices=["4view", "6view"], default=None)
    p_hpt.add_argument("--size", choices=["1K", "2K", "4K", "8K"], default=None)
    p_hpt.add_argument("--tex-size", type=int, default=2048)
    p_hpt.add_argument("--guide-tile-res", type=int, default=512)
    p_hpt.add_argument("--grid", type=int, default=None)
    p_hpt.add_argument("--depth-carve", type=float, default=None)
    p_hpt.add_argument("--dry-run", action="store_true")
    p_hpt.add_argument("--json", action="store_true")
    p_hpt.set_defaults(func=_cmd_hybrid_paint)

    p_hc = ysub.add_parser(
        "character",
        help="2-Pass Hybrid Parametric + 4K Nano Banana 3 Character Studio (Full-Body 4view_horiz + 4view_head Portrait Overlay + AutoFit + RigProfile).",
    )
    p_hc.add_argument("prompt", help="Character visual style, face, hair, and outfit material description.")
    p_hc.add_argument("--out", required=True, help="Output directory.")
    _add_body_param_flags(p_hc)
    p_hc.add_argument("--hair", default="braided_long", help="Hair preset (0..7 or name, or 'none').")
    p_hc.add_argument("--outfit", default="valkyrie_armor", help="Outfit preset (0..6 or name, or 'none').")
    p_hc.add_argument("--wings", default="none", help="Optional wing preset (0..4 or name, or 'none').")
    p_hc.add_argument("--bare-feet", action="store_true")
    p_hc.add_argument("--hand-pose", choices=["relaxed", "grip"], default="relaxed")
    p_hc.add_argument("--crown", action="store_true")
    p_hc.add_argument("--no-cape", action="store_true")
    p_hc.add_argument("--no-metal", action="store_true")
    p_hc.add_argument("--a-pose-deg", type=float, default=26.0, help="Outward A-pose arm spread in degrees (default: 26.0).")
    p_hc.add_argument("--clearance-mm", type=float, default=12.0, help="SpatialBodyGrid AutoFit minimum clearance in mm (default: 12.0).")
    p_hc.add_argument("--quality", dest="preset_quality", default="ultra-4k", help="API quality preset (standard, ultra-4k, ultra-8k; default: ultra-4k).")
    p_hc.add_argument("--provider", choices=list(PROVIDER_REGISTRY.keys()), default=DEFAULT_PROVIDER)
    p_hc.add_argument("--model", default=None)
    p_hc.add_argument("--size", choices=["1K", "2K", "4K", "8K"], default=None)
    p_hc.add_argument("--tex-size", type=int, default=2048, help="Per-part UV texture atlas resolution (default: 2048).")
    p_hc.add_argument("--no-head-closeup", action="store_true", help="Skip the dedicated 4view_head super-resolution face portrait pass.")
    p_hc.add_argument("--dry-run", action="store_true")
    p_hc.add_argument("--json", action="store_true")
    p_hc.set_defaults(func=_cmd_hybrid_character)
