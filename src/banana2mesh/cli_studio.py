"""CLI subcommands for the v1.0 Hybrid 3D Studio: `banana2mesh cad`, `banana2mesh char`, `banana2mesh hybrid`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from banana2mesh import anim as anim_mod, cad, character_param as char_mod, combat as combat_mod, hybrid, motion as motion_mod, physics as phys_mod, rig as rig_mod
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


def _parse_vec3(raw: str) -> tuple[float, float, float]:
    vals = [float(s.strip()) for s in raw.split(",") if s.strip()]
    if len(vals) != 3:
        raise ValueError(f"Expected 3 comma-separated floats, got '{raw}'")
    return (vals[0], vals[1], vals[2])


def _load_optional_rig_profile(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# banana2mesh rig ...
# ---------------------------------------------------------------------------

def _cmd_rig_poses(args: argparse.Namespace) -> int:
    return _emit(
        {
            "ok": True,
            "op": "rig:poses",
            "poses": sorted(rig_mod.POSE_PRESETS.keys()),
            "hand_poses": sorted(rig_mod.HAND_POSE_PRESETS.keys()),
            "animations": ["idle_breathe", "hero_turn", "walk_cycle", "sword_flourish", "hand_gesture"],
            "sockets": ["palm_blade", "palm_ring"],
            "bones": list(rig_mod.BONE_NAMES),
        },
        args.json,
    )


def _merge_hand_overrides(
    pose_name: Optional[str],
    hand_l: Optional[str],
    hand_r: Optional[str],
) -> Optional[Dict[str, tuple[float, float, float]]]:
    if not pose_name and not hand_l and not hand_r:
        return None
    p = rig_mod.resolve_pose(pose_name) if pose_name else {}
    if hand_l:
        p.update(rig_mod.build_hand_pose(hand_l, "l"))
    if hand_r:
        p.update(rig_mod.build_hand_pose(hand_r, "r"))
    return p


def _cmd_rig_auto(args: argparse.Namespace) -> int:
    scene = load_mesh(args.input)
    rp = _load_optional_rig_profile(args.rig_profile)
    scene = rig_mod.auto_rig_scene(scene, rig_profile=rp, smooth_iters=int(args.smooth_iters))
    clips_added: List[str] = []
    if args.anim:
        assert scene.skeleton is not None
        for cname in [t.strip() for t in args.anim.split(",") if t.strip()]:
            clip = rig_mod.build_animation_clip(scene.skeleton, cname)
            scene.animations.append(clip)
            clips_added.append(clip.name)
    out_scene = scene
    resolved_pose = _merge_hand_overrides(args.pose, args.hand_l, args.hand_r)
    if resolved_pose is not None:
        out_scene = rig_mod.pose_scene(scene, pose=resolved_pose, use_dqs=not bool(args.lbs))
    out_info = save_mesh(out_scene, args.out)
    skinned_parts = [p.name for p in out_scene.parts if p.JOINTS is not None and p.WEIGHTS is not None]
    return _emit(
        {
            "ok": True,
            "op": "rig:auto",
            "joints": len(out_scene.skeleton.joints) if out_scene.skeleton else 0,
            "skinned_parts": skinned_parts,
            "pose": args.pose,
            "hand_l": args.hand_l,
            "hand_r": args.hand_r,
            "animations": clips_added,
            "output": out_info,
        },
        args.json,
    )


def _cmd_rig_attach(args: argparse.Namespace) -> int:
    scene = load_mesh(args.character)
    prop = load_mesh(args.prop)
    if args.refine_sword:
        prop = rig_mod.refine_sword_proportions(prop, blade_length=float(args.blade_length))
    rp = _load_optional_rig_profile(args.rig_profile)
    if scene.skeleton is None:
        scene = rig_mod.auto_rig_scene(scene, rig_profile=rp)
    resolved_pose = _merge_hand_overrides(args.pose, args.hand_l, args.hand_r)
    if resolved_pose is not None:
        scene = rig_mod.pose_scene(scene, pose=resolved_pose, use_dqs=True)
    merged = rig_mod.attach_prop_to_bone(
        scene,
        prop,
        bone_name=args.bone,
        pose=resolved_pose,
        local_offset=_parse_vec3(args.offset),
        local_euler_deg=_parse_vec3(args.euler),
        scale=float(args.scale),
        prop_pivot=_parse_vec3(args.pivot),
        world_up_align=bool(args.hang),
        socket=args.socket,
    )
    out_info = save_mesh(merged, args.out)
    return _emit(
        {
            "ok": True,
            "op": "rig:attach",
            "bone": args.bone,
            "pose": args.pose,
            "parts": [p.name for p in merged.parts],
            "output": out_info,
        },
        args.json,
    )


# ---------------------------------------------------------------------------
# banana2mesh physics ...
# ---------------------------------------------------------------------------

def _cmd_physics_presets(args: argparse.Namespace) -> int:
    presets_dict = {
        name: {
            "drag": p.drag,
            "damping": p.damping,
            "stretch_compliance": p.stretch_compliance,
            "bend_compliance": p.bend_compliance,
            "tether_stiffness": p.tether_stiffness,
            "wind_turbulence": p.wind_turbulence,
        }
        for name, p in phys_mod.MATERIAL_PRESETS.items()
    }
    return _emit({"ok": True, "op": "physics:presets", "presets": presets_dict}, args.json)


def _cmd_physics_simulate(args: argparse.Namespace) -> int:
    scene = load_mesh(args.input)
    rp = _load_optional_rig_profile(args.rig_profile)
    wind = _parse_vec3(args.wind)
    sim_parts = tuple(t.strip() for t in args.parts.split(",") if t.strip())
    resolved_pose = _merge_hand_overrides(args.pose, args.hand_l, args.hand_r) or args.pose
    draped, metrics = phys_mod.simulate_scene_physics(
        scene,
        rig_profile=rp,
        pose=resolved_pose,
        wind=wind,
        steps=int(args.steps),
        hair_preset=args.hair_preset,
        cloth_preset=args.cloth_preset,
        skirt_preset=args.skirt_preset,
        sim_parts=sim_parts,
    )
    if args.prop:
        prop = load_mesh(args.prop)
        if args.refine_sword:
            prop = rig_mod.refine_sword_proportions(prop, blade_length=float(args.blade_length))
        draped = rig_mod.attach_prop_to_bone(
            draped,
            prop,
            bone_name=args.prop_bone,
            pose=resolved_pose,
            local_offset=_parse_vec3(args.prop_offset),
            local_euler_deg=_parse_vec3(args.prop_euler),
            scale=float(args.prop_scale),
            prop_pivot=_parse_vec3(args.prop_pivot),
            world_up_align=bool(args.prop_hang),
            socket=args.prop_socket,
        )
    out_info = save_mesh(draped, args.out)
    return _emit(
        {
            "ok": True,
            "op": "physics:simulate",
            "pose": args.pose,
            "wind": list(wind),
            "steps": int(args.steps),
            "metrics": metrics,
            "output": out_info,
        },
        args.json,
    )


# ---------------------------------------------------------------------------
# banana2mesh combat ...
# ---------------------------------------------------------------------------

def _cmd_combat_moves(args: argparse.Namespace) -> int:
    moves_info = {
        name: {
            "duration": spec.default_duration,
            "two_hand": spec.default_two_hand,
            "keyframes": len(spec.keyframes),
            "description": spec.description,
        }
        for name, spec in combat_mod.COMBAT_MOVES.items()
    }
    return _emit({"ok": True, "op": "combat:moves", "moves": moves_info}, args.json)


def _cmd_combat_weapons(args: argparse.Namespace) -> int:
    weapons_info = {
        name: {
            "ulnar_deg": wp.ulnar_deg,
            "blade_length": wp.blade_length,
            "hilt_length": wp.hilt_length,
            "hilt_width": wp.hilt_width,
            "two_hand_gap": wp.two_hand_gap,
            "reverse_grip": wp.reverse_grip,
            "grip_style": wp.grip_style,
        }
        for name, wp in combat_mod.WEAPON_PROFILES.items()
    }
    return _emit({"ok": True, "op": "combat:weapons", "weapons": weapons_info}, args.json)


def _cmd_combat_equip(args: argparse.Namespace) -> int:
    scene = load_mesh(args.character)
    weapon = load_mesh(args.weapon)
    offhand = load_mesh(args.offhand) if args.offhand else None
    rp = _load_optional_rig_profile(args.rig_profile)
    equipped, info = combat_mod.equip_weapon(
        scene,
        weapon,
        rig_profile=rp,
        weapon_type=args.weapon_type,
        bone_name=args.bone,
        refine_proportions=not bool(args.no_refine),
        blade_length=args.blade_length,
        ulnar_deg=args.ulnar_deg,
        pose=args.pose,
        two_hand_ik=bool(args.two_hand_ik),
        offhand_weapon=offhand,
        offhand_type=args.offhand_type,
    )
    if args.anim:
        assert equipped.skeleton is not None
        for mname in [t.strip() for t in args.anim.split(",") if t.strip()]:
            clip = combat_mod.build_combat_animation(
                equipped.skeleton,
                move=mname,
                weapon_type=args.weapon_type,
                grip_radius_m=float(info.get("grip_radius_m", 0.016)),
                two_hand_ik=True if args.two_hand_ik else None,
                ulnar_deg=args.ulnar_deg,
            )
            equipped.animations.append(clip)
    out_info = save_mesh(equipped, args.out)
    return _emit(
        {
            "ok": True,
            "op": "combat:equip",
            "equip": info,
            "animations": [a.name for a in equipped.animations],
            "output": out_info,
        },
        args.json,
    )


# ---------------------------------------------------------------------------
# banana2mesh motion ... (Nano Banana 3 Master Keyframes -> 3D Animation)
# ---------------------------------------------------------------------------

def _cmd_motion_keyframe_anim(args: argparse.Namespace) -> int:
    scene = load_mesh(args.character)
    rp = _load_optional_rig_profile(args.rig_profile)
    anim_scene, info = motion_mod.generate_ai_animation(
        scene,
        args.prompt,
        args.out_dir,
        rig_profile=rp,
        num_keyframes=args.frames,
        dual_view=bool(args.dual_view),
        duration=args.duration,
        fps=args.fps,
        loop=not bool(args.no_loop),
        preset=args.preset,
        provider_name=args.provider,
        weapon_type=args.weapon_type,
        two_hand_ik=True if args.two_hand_ik else None,
        landmarks_json=args.landmarks,
        sheet_png=args.sheet,
        clip_name=args.clip_name,
        dry_run=bool(args.dry_run),
    )
    payload: Dict[str, Any] = {"ok": True, "op": "motion:keyframe-anim", **info}
    if not args.dry_run and args.out:
        payload["output"] = save_mesh(anim_scene, args.out)
    return _emit(payload, args.json)


def _cmd_motion_fit(args: argparse.Namespace) -> int:
    scene = load_mesh(args.character)
    rp = _load_optional_rig_profile(args.rig_profile)
    out_dir = Path(args.out).parent
    anim_scene, info = motion_mod.generate_ai_animation(
        scene,
        motion_prompt="offline_fit",
        out_dir=out_dir,
        rig_profile=rp,
        duration=args.duration,
        fps=args.fps,
        loop=not bool(args.no_loop),
        weapon_type=args.weapon_type,
        two_hand_ik=True if args.two_hand_ik else None,
        landmarks_json=args.landmarks,
        clip_name=args.clip_name,
        dry_run=False,
    )
    out_info = save_mesh(anim_scene, args.out)
    return _emit(
        {
            "ok": True,
            "op": "motion:fit",
            **info,
            "output": out_info,
        },
        args.json,
    )


# ---------------------------------------------------------------------------
# banana2mesh anim ... (MotionScript .b2m.anim DSL, Validator, Baker & AI Author)
# ---------------------------------------------------------------------------

def _cmd_anim_macros(args: argparse.Namespace) -> int:
    return _emit(
        {
            "ok": True,
            "op": "anim:macros",
            "macros": sorted(anim_mod.MOTION_MACROS.keys()),
        },
        args.json,
    )


def _cmd_anim_validate(args: argparse.Namespace) -> int:
    scene = load_mesh(args.rig) if args.rig else None
    weapon = load_mesh(args.weapon) if args.weapon else None
    rp = _load_optional_rig_profile(args.rig_profile)
    rep = anim_mod.validate_motion_script(
        Path(args.script),
        scene=scene,
        rig_profile=rp,
        weapon_scene=weapon,
        weapon_type=args.weapon_type,
        fps=args.fps,
        mode=args.mode,
    )
    payload = {"op": "anim:validate", **rep.to_dict()}
    _emit(payload, args.json)
    return 0 if rep.ok else 1


def _cmd_anim_bake(args: argparse.Namespace) -> int:
    scene = load_mesh(args.character)
    weapon = load_mesh(args.weapon) if args.weapon else None
    rp = _load_optional_rig_profile(args.rig_profile)
    baked, rep = anim_mod.bake_clip_to_scene(
        scene,
        Path(args.script),
        rig_profile=rp,
        weapon_scene=weapon,
        weapon_type=args.weapon_type,
        fps=args.fps,
        collision_mode=args.mode,
        refine_weapon=not bool(args.no_refine),
        blade_length=args.blade_length,
    )
    out_info = save_mesh(baked, args.out)
    return _emit(
        {
            "ok": rep.ok,
            "op": "anim:bake",
            "report": rep.to_dict(),
            "output": out_info,
        },
        args.json,
    )


def _cmd_anim_ai_author(args: argparse.Namespace) -> int:
    scene = load_mesh(args.character) if args.character else None
    res = anim_mod.author_motion_script(
        args.prompt,
        scene=scene,
        reference_sheet=args.ref_sheet,
        weapon_type=args.weapon_type,
        provider_name=args.provider,
        max_repairs=args.max_repairs,
        dry_run=bool(args.dry_run),
    )
    if not args.dry_run and args.out and res.get("script"):
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(str(res["script"]), encoding="utf-8")
        res["script_path"] = str(out_p)
    return _emit({"op": "anim:ai-author", **res}, args.json)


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

    # 4) rig (glTF 2.0 auto-rigging, posing, procedural animation & bone socket attachment)
    p_rig = subparsers.add_parser("rig", help="Humanoid glTF 2.0 auto-rigging, DQS posing, procedural animations, and prop sockets ($0).")
    rsub = p_rig.add_subparsers(dest="rig_action", required=True)

    p_rp = rsub.add_parser("poses", help="List built-in hero pose presets, animation clips, and humanoid bone names.")
    p_rp.add_argument("--json", action="store_true")
    p_rp.set_defaults(func=_cmd_rig_poses)

    p_ra = rsub.add_parser("auto", help="Auto-rig a character .glb with 40-bone articulated 5-finger glTF 2.0 skinning + animations ($0).")
    p_ra.add_argument("input", help="Input character .glb or .obj.")
    p_ra.add_argument("--rig-profile", default=None, help="Optional rig_profile.json from char mannequin or hybrid character.")
    p_ra.add_argument("--smooth-iters", type=int, default=6, help="Canonical Laplacian weight smoothing passes (default: 6).")
    p_ra.add_argument("--anim", default=None, help="Comma-separated glTF clips (idle_breathe,hero_turn,walk_cycle,sword_flourish,hand_gesture).")
    p_ra.add_argument("--pose", default=None, help="Optional static hero pose to bake via Dual-Quaternion Skinning.")
    p_ra.add_argument("--hand-l", default=None, choices=sorted(rig_mod.HAND_POSE_PRESETS.keys()), help="Override left hand 5-finger pose.")
    p_ra.add_argument("--hand-r", default=None, choices=sorted(rig_mod.HAND_POSE_PRESETS.keys()), help="Override right hand 5-finger pose.")
    p_ra.add_argument("--lbs", action="store_true", help="Use Linear Blend Skinning instead of Dual-Quaternion Skinning.")
    p_ra.add_argument("-o", "--out", required=True, help="Output rigged .glb path.")
    p_ra.add_argument("--json", action="store_true")
    p_ra.set_defaults(func=_cmd_rig_auto)

    p_ratt = rsub.add_parser("attach", help="Attach a weapon/lantern/CAD prop to a character bone or anatomical palm socket ($0).")
    p_ratt.add_argument("character", help="Input character .glb.")
    p_ratt.add_argument("prop", help="Prop/weapon .glb or .obj to attach.")
    p_ratt.add_argument("--bone", default="hand_r", help="Target humanoid bone socket (default: hand_r).")
    p_ratt.add_argument("--socket", default=None, choices=["palm_blade", "palm_ring"], help="Anatomical palm grip socket (palm_blade or palm_ring).")
    p_ratt.add_argument("--refine-sword", action="store_true", help="Refine sword/katana grip & blade length for natural hand fit.")
    p_ratt.add_argument("--blade-length", type=float, default=1.06, help="Target blade length in meters when --refine-sword is set (default: 1.06).")
    p_ratt.add_argument("--rig-profile", default=None)
    p_ratt.add_argument("--pose", default=None, help="Optional pose preset to apply before attaching.")
    p_ratt.add_argument("--hand-l", default=None, choices=sorted(rig_mod.HAND_POSE_PRESETS.keys()))
    p_ratt.add_argument("--hand-r", default=None, choices=sorted(rig_mod.HAND_POSE_PRESETS.keys()))
    p_ratt.add_argument("--offset", default="0,0,0", help="Local socket offset x,y,z in meters.")
    p_ratt.add_argument("--euler", default="0,0,0", help="Local socket rotation rx,ry,rz in degrees.")
    p_ratt.add_argument("--pivot", default="0,0,0", help="Prop-space grip pivot x,y,z snapped to the socket.")
    p_ratt.add_argument("--hang", action="store_true", help="Align prop vertical +Y to world gravity (for lanterns/chains).")
    p_ratt.add_argument("--scale", type=float, default=1.0, help="Uniform prop scale multiplier.")
    p_ratt.add_argument("-o", "--out", required=True)
    p_ratt.add_argument("--json", action="store_true")
    p_ratt.set_defaults(func=_cmd_rig_attach)

    # 5) physics (zero-dep C++20 XPBD cloth & hair simulation)
    p_phys = subparsers.add_parser("physics", help="C++20 XPBD cloth, cape, skirt, and hair physics simulation with body capsule SDF collision ($0).")
    fsub = p_phys.add_subparsers(dest="physics_action", required=True)

    p_fp = fsub.add_parser("presets", help="List built-in XPBD cloth & hair material presets.")
    p_fp.add_argument("--json", action="store_true")
    p_fp.set_defaults(func=_cmd_physics_presets)

    p_fs = fsub.add_parser("simulate", help="Simulate XPBD cloth & hair draping/wind on a character (with optional pose & prop) ($0).")
    p_fs.add_argument("input", help="Input character .glb.")
    p_fs.add_argument("--rig-profile", default=None, help="Optional rig_profile.json.")
    p_fs.add_argument("--pose", default="hero_idle", help="Hero pose preset (bind, hero_idle, sword_ready, lantern_hold, valkyrie_hover, dramatic_turn).")
    p_fs.add_argument("--hand-l", default=None, choices=sorted(rig_mod.HAND_POSE_PRESETS.keys()))
    p_fs.add_argument("--hand-r", default=None, choices=sorted(rig_mod.HAND_POSE_PRESETS.keys()))
    p_fs.add_argument("--wind", default="2.8,0.3,0.8", help="World wind vector wx,wy,wz in m/s (default: 2.8,0.3,0.8).")
    p_fs.add_argument("--steps", type=int, default=75, help="XPBD simulation frames (default: 75).")
    p_fs.add_argument("--hair-preset", default="anime_hair", choices=list(phys_mod.MATERIAL_PRESETS.keys()))
    p_fs.add_argument("--cloth-preset", default="silk_cape", choices=list(phys_mod.MATERIAL_PRESETS.keys()))
    p_fs.add_argument("--skirt-preset", default="pleated_skirt", choices=list(phys_mod.MATERIAL_PRESETS.keys()))
    p_fs.add_argument("--parts", default="hair,outfit", help="Comma-separated part names to simulate (default: hair,outfit).")
    p_fs.add_argument("--prop", default=None, help="Optional prop/weapon .glb to attach to --prop-bone.")
    p_fs.add_argument("--prop-bone", default="hand_r")
    p_fs.add_argument("--prop-socket", default=None, choices=["palm_blade", "palm_ring"], help="Anatomical palm socket (palm_blade or palm_ring).")
    p_fs.add_argument("--refine-sword", action="store_true", help="Refine sword/katana hilt & blade proportions to fit the character's hand.")
    p_fs.add_argument("--blade-length", type=float, default=1.06, help="Refined blade length in meters (default: 1.06).")
    p_fs.add_argument("--prop-offset", default="0,0,0")
    p_fs.add_argument("--prop-euler", default="0,0,0")
    p_fs.add_argument("--prop-pivot", default="0,0,0", help="Prop-space grip pivot x,y,z snapped to the bone socket.")
    p_fs.add_argument("--prop-hang", action="store_true", help="Keep prop vertical +Y gravity-aligned (for lanterns).")
    p_fs.add_argument("--prop-scale", type=float, default=1.0)
    p_fs.add_argument("-o", "--out", required=True, help="Output draped scene .glb or .obj.")
    p_fs.add_argument("--json", action="store_true")
    p_fs.set_defaults(func=_cmd_physics_simulate)

    # 6) combat (universal weapon auto-grip, wrist alignment, 2-bone Arm IK & 7 martial-arts combat moves)
    p_cmb = subparsers.add_parser(
        "combat",
        help="Universal weapon palm-grip/wrist aligner, 2-bone Arm IK, and martial-arts glTF 2.0 combat animations ($0).",
    )
    bsub = p_cmb.add_subparsers(dest="combat_action", required=True)

    p_cm = bsub.add_parser("moves", help="List all 7 built-in martial-arts combat animations & stances.")
    p_cm.add_argument("--json", action="store_true")
    p_cm.set_defaults(func=_cmd_combat_moves)

    p_cw = bsub.add_parser("weapons", help="List all 8 built-in weapon grip & wrist-alignment profiles.")
    p_cw.add_argument("--json", action="store_true")
    p_cw.set_defaults(func=_cmd_combat_weapons)

    p_ce = bsub.add_parser(
        "equip",
        help="Auto-orient, radius-fit fingers, wrist-align, and equip a weapon (with optional 2-hand IK & glTF combat clips) ($0).",
    )
    p_ce.add_argument("character", help="Input character .glb.")
    p_ce.add_argument("weapon", help="Primary weapon .glb or .obj.")
    p_ce.add_argument("--weapon-type", default="katana", choices=sorted(combat_mod.WEAPON_PROFILES.keys()))
    p_ce.add_argument("--bone", default="hand_r", help="Primary weapon bone (default: hand_r).")
    p_ce.add_argument("--offhand", default=None, help="Optional offhand weapon .glb/.obj for dual-wielding.")
    p_ce.add_argument("--offhand-type", default=None, choices=sorted(combat_mod.WEAPON_PROFILES.keys()))
    p_ce.add_argument("--rig-profile", default=None, help="Optional rig_profile.json.")
    p_ce.add_argument("--pose", default=None, help="Optional pose or combat move name to bake statically.")
    p_ce.add_argument("--two-hand-ik", action="store_true", help="Lock left hand onto lower hilt via analytic 2-bone Arm IK.")
    p_ce.add_argument("--anim", default=None, help="Comma-separated combat animation clips to embed in glTF 2.0.")
    p_ce.add_argument("--blade-length", type=float, default=None, help="Optional refined blade length override (meters).")
    p_ce.add_argument("--ulnar-deg", type=float, default=None, help="Override wrist ulnar deviation angle in degrees.")
    p_ce.add_argument("--no-refine", action="store_true", help="Skip automatic sword proportion refinement.")
    p_ce.add_argument("-o", "--out", required=True, help="Output rigged/posed combat .glb.")
    p_ce.add_argument("--json", action="store_true")
    p_ce.set_defaults(func=_cmd_combat_equip)

    # 7) motion (Nano Banana 3 Master Keyframe Sheet -> 50-Bone 3D glTF 2.0 Animation)
    p_mot = subparsers.add_parser(
        "motion",
        help="Generate 50-bone 3D glTF 2.0 animations from Nano Banana 3 Master Keyframe sheets or offline landmark JSON.",
    )
    msub = p_mot.add_subparsers(dest="motion_action", required=True)

    p_mka = msub.add_parser(
        "keyframe-anim",
        help="Generate a Nano Banana 3 Master Keyframe Action Sheet, extract 3D IK poses, and export a smooth glTF 2.0 animation.",
    )
    p_mka.add_argument("character", help="Input character .glb.")
    p_mka.add_argument("prompt", help="Motion / action choreography prompt (e.g. 'spinning valkyrie heel kick').")
    p_mka.add_argument("--out-dir", required=True, help="Output directory for reference, keyframe sheet & extracted landmarks.")
    p_mka.add_argument("-o", "--out", default=None, help="Output animated .glb path (optional during --dry-run).")
    p_mka.add_argument("--rig-profile", default=None, help="Optional rig_profile.json.")
    p_mka.add_argument("--frames", type=int, choices=[4, 6], default=6, help="Number of master keyframes (4 or 6; default: 6).")
    p_mka.add_argument("--dual-view", action="store_true", help="Generate paired Front+Side ortho keyframes for triangulated 3D depth.")
    p_mka.add_argument("--duration", type=float, default=2.4, help="Output clip duration in seconds (default: 2.4).")
    p_mka.add_argument("--fps", type=int, default=24, help="Output spline sample rate in FPS (default: 24).")
    p_mka.add_argument("--no-loop", action="store_true", help="Do not wrap back to keyframe 0 at clip end.")
    p_mka.add_argument("--preset", choices=["draft", "standard", "ultra-4k"], default="standard")
    p_mka.add_argument("--provider", choices=list(PROVIDER_REGISTRY.keys()), default=DEFAULT_PROVIDER)
    p_mka.add_argument("--weapon-type", default=None, choices=sorted(combat_mod.WEAPON_PROFILES.keys()))
    p_mka.add_argument("--two-hand-ik", action="store_true")
    p_mka.add_argument("--sheet", default=None, help="Reuse an existing master keyframe sheet PNG (skips Nano Banana 3 call).")
    p_mka.add_argument("--landmarks", default=None, help="Fit directly from an existing landmarks JSON ($0 offline).")
    p_mka.add_argument("--clip-name", default="ai_keyframe_motion")
    p_mka.add_argument("--dry-run", action="store_true", help="Preview reference render, prompt & cost without API calls ($0).")
    p_mka.add_argument("--json", action="store_true")
    p_mka.set_defaults(func=_cmd_motion_keyframe_anim)

    p_mf = msub.add_parser(
        "fit",
        help="Fit a 50-bone glTF 2.0 animation directly from an offline landmarks JSON ($0).",
    )
    p_mf.add_argument("character", help="Input character .glb.")
    p_mf.add_argument("--landmarks", required=True, help="Path to extracted/authored keyframe landmarks JSON.")
    p_mf.add_argument("--rig-profile", default=None)
    p_mf.add_argument("--duration", type=float, default=2.4)
    p_mf.add_argument("--fps", type=int, default=24)
    p_mf.add_argument("--no-loop", action="store_true")
    p_mf.add_argument("--weapon-type", default=None, choices=sorted(combat_mod.WEAPON_PROFILES.keys()))
    p_mf.add_argument("--two-hand-ik", action="store_true")
    p_mf.add_argument("--clip-name", default="ai_keyframe_motion")
    p_mf.add_argument("-o", "--out", required=True, help="Output animated .glb.")
    p_mf.add_argument("--json", action="store_true")
    p_mf.set_defaults(func=_cmd_motion_fit)

    # 8) anim (Declarative MotionScript .b2m.anim DSL, SO(3) Collision Validator, Baker & AI Author)
    p_anim = subparsers.add_parser(
        "anim",
        help="Declarative MotionScript (.b2m.anim) biomechanical animation DSL, SO(3) collision validator, glTF baker & AI script author.",
    )
    asub = p_anim.add_subparsers(dest="anim_action", required=True)

    p_am = asub.add_parser("macros", help="List built-in compile-time biomechanical MotionScript macros.")
    p_am.add_argument("--json", action="store_true")
    p_am.set_defaults(func=_cmd_anim_macros)

    p_av = asub.add_parser("validate", help="Validate a .b2m.anim script against a 50-bone rig (foot-lock, SO(3) collision, deviation & grip).")
    p_av.add_argument("script", help="Input .b2m.anim MotionScript file.")
    p_av.add_argument("--rig", default=None, help="Optional character .glb (defaults to parametric mannequin).")
    p_av.add_argument("--rig-profile", default=None)
    p_av.add_argument("--weapon", default=None, help="Optional weapon .glb/.obj for weapon-vs-body & skinned grip checks.")
    p_av.add_argument("--weapon-type", default="katana", choices=sorted(combat_mod.WEAPON_PROFILES.keys()))
    p_av.add_argument("--fps", type=int, default=24)
    p_av.add_argument("--mode", default=None, choices=["strict", "auto", "flex"], help="Override collision policy mode.")
    p_av.add_argument("--json", action="store_true")
    p_av.set_defaults(func=_cmd_anim_validate)

    p_ab = asub.add_parser("bake", help="Compile & bake a .b2m.anim MotionScript onto a character .glb with 50-bone glTF 2.0 animation ($0).")
    p_ab.add_argument("character", help="Input character .glb.")
    p_ab.add_argument("script", help="Input .b2m.anim MotionScript file.")
    p_ab.add_argument("--rig-profile", default=None)
    p_ab.add_argument("--weapon", default=None, help="Optional weapon .glb/.obj to equip with 19-station skinned finger wrap.")
    p_ab.add_argument("--weapon-type", default="katana", choices=sorted(combat_mod.WEAPON_PROFILES.keys()))
    p_ab.add_argument("--fps", type=int, default=None)
    p_ab.add_argument("--mode", default=None, choices=["strict", "auto", "flex"])
    p_ab.add_argument("--blade-length", type=float, default=None)
    p_ab.add_argument("--no-refine", action="store_true")
    p_ab.add_argument("-o", "--out", required=True, help="Output animated .glb.")
    p_ab.add_argument("--json", action="store_true")
    p_ab.set_defaults(func=_cmd_anim_bake)

    p_aa = asub.add_parser("ai-author", help="Ask Gemini to author a .b2m.anim MotionScript (with closed-loop biomechanical validation & self-repair).")
    p_aa.add_argument("prompt", help="Natural-language motion choreography prompt.")
    p_aa.add_argument("--character", default=None, help="Optional character .glb for validation.")
    p_aa.add_argument("--ref-sheet", default=None, help="Optional Nano Banana 3 visual keyframe reference PNG.")
    p_aa.add_argument("--weapon-type", default=None, choices=sorted(combat_mod.WEAPON_PROFILES.keys()))
    p_aa.add_argument("--provider", choices=list(PROVIDER_REGISTRY.keys()), default=DEFAULT_PROVIDER)
    p_aa.add_argument("--max-repairs", type=int, default=2)
    p_aa.add_argument("-o", "--out", default=None, help="Output .b2m.anim file path.")
    p_aa.add_argument("--dry-run", action="store_true")
    p_aa.add_argument("--json", action="store_true")
    p_aa.set_defaults(func=_cmd_anim_ai_author)
