"""Agent-first CLI subcommands for `banana2mesh mesh ...`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from banana2mesh.glb_merge import merge_glbs
from banana2mesh.mesh_toolkit.geometry_ops import (
    clean_scene,
    clip_scene,
    decimate_scene,
    smooth_scene,
    transform_scene,
)
from banana2mesh.mesh_toolkit.glb_io import SceneModel, load_mesh, save_glb, save_mesh
from banana2mesh.mesh_toolkit.inspect_ops import inspect_scene
from banana2mesh.mesh_toolkit.regions import RegionSpec, parse_floats
from banana2mesh.mesh_toolkit.render_ops import render_scene
from banana2mesh.mesh_toolkit.retopo_ops import retopo_scene, save_quad_obj
from banana2mesh.mesh_toolkit.sculpt_ops import (
    fill_holes_scene,
    probe_scene,
    sculpt_scene,
    symmetry_scene,
)
from banana2mesh.mesh_toolkit.texture_ops import (
    edit_material_scene,
    edit_texture_scene,
    export_textures_scene,
)
from banana2mesh.mesh_toolkit.uv_ops import inspect_uv_scene, repack_uv_scene, unwrap_uv_scene


def _emit(payload: Dict[str, Any], as_json: bool) -> int:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    op = payload.get("op") or "mesh"
    if "parts" in payload and isinstance(payload["parts"], list) and "total_triangles" in payload:
        print(f"Mesh: {payload.get('source')} ({payload.get('file_size_kb')} KB)")
        print(
            f"  Total: {payload['parts_count']} part(s), "
            f"{payload['total_vertices']:,} verts, {payload['total_triangles']:,} tris"
        )
        print(f"  BBox:  min={payload['bbox_min']}  max={payload['bbox_max']}  size={payload['size']}")
        for pr in payload["parts"]:
            if pr.get("empty"):
                print(f"  - [{pr['name']}] (empty)")
                continue
            mat = pr["material"]
            wt = "watertight" if pr["watertight"] else f"open(bnd={pr['boundary_edges']},nm={pr['non_manifold_edges']})"
            print(
                f"  - [{pr['name']}] {pr['triangles']:,} tris ({pr['vertices']:,} verts, "
                f"{pr['connected_components']} comp, folds={pr['micro_fold_edges']}, {wt}) "
                f"mat(M={mat['metallic']},R={mat['roughness']},alb={mat['albedo_tex']},nrm={mat['normal_tex']})"
            )
        if payload.get("hints"):
            print("  Hints:")
            for h in payload["hints"]:
                print(f"    * {h}")
        return 0

    print(f"[{op}] OK")
    if "output" in payload and isinstance(payload["output"], dict):
        o = payload["output"]
        print(f"  Wrote: {o.get('path')} ({o.get('triangles', '?')} tris, {o.get('size_kb', '?')} KB)")
    elif "path" in payload:
        print(f"  Wrote: {payload['path']}")
    if "parts" in payload and isinstance(payload["parts"], list):
        for p in payload["parts"]:
            print(f"  - {p}")
    return 0


def _resolve_output(in_path: str, out_arg: Optional[str], in_place: bool, suffix: str) -> Path:
    src = Path(in_path)
    if in_place:
        return src
    if out_arg:
        return Path(out_arg)
    return src.with_name(f"{src.stem}_{suffix}{src.suffix}")


def _add_io_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("input", help="Input .glb or .obj mesh file.")
    p.add_argument("-o", "--out", default=None, help="Output mesh path (.glb or .obj).")
    p.add_argument("--in-place", action="store_true", help="Overwrite the input mesh atomically.")
    p.add_argument("--json", action="store_true", help="Emit strictly valid JSON to stdout.")


def _add_region_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--part", default=None, help="Target part name(s) or indices (comma-separated, e.g. 'base,outfit').")
    p.add_argument("--box", default=None, help="3D AABB selector: xmin,ymin,zmin,xmax,ymax,zmax.")
    p.add_argument("--sphere", default=None, help="3D sphere selector: cx,cy,cz,radius.")
    p.add_argument("--y-range", default=None, help="Vertical Y slab selector: ymin,ymax.")
    p.add_argument("--plane", default=None, help="Half-space plane selector (dot(n,p)+d<=0): nx,ny,nz,d.")
    p.add_argument("--falloff", type=float, default=0.0, help="Soft feather distance in world units (default: 0.0).")
    p.add_argument("--invert", action="store_true", help="Invert the 3D spatial selection mask.")


def _region_from_args(args: argparse.Namespace) -> RegionSpec:
    box = parse_floats(getattr(args, "box", None), 6, "--box")
    sphere = parse_floats(getattr(args, "sphere", None), 4, "--sphere")
    y_range = parse_floats(getattr(args, "y_range", None), 2, "--y-range")
    plane = parse_floats(getattr(args, "plane", None), 4, "--plane")
    return RegionSpec(
        part=getattr(args, "part", None),
        box=box,          # type: ignore[arg-type]
        sphere=sphere,    # type: ignore[arg-type]
        y_range=y_range,  # type: ignore[arg-type]
        plane=plane,      # type: ignore[arg-type]
        falloff=float(getattr(args, "falloff", 0.0) or 0.0),
        invert=bool(getattr(args, "invert", False)),
    )


def _cmd_inspect(args: argparse.Namespace) -> int:
    scene = load_mesh(args.input)
    res = inspect_scene(scene, fold_angle_deg=float(args.fold_angle))
    return _emit(res, args.json)


def _cmd_render(args: argparse.Namespace) -> int:
    scene = load_mesh(args.input)
    out_png = Path(args.out) if args.out else Path(args.input).with_name(f"{Path(args.input).stem}_{args.mode}.png")
    angles: Optional[List[Tuple[float, float]]] = None
    if args.angles:
        angles = []
        for pair in args.angles.split(";"):
            pair = pair.strip()
            if not pair:
                continue
            az_s, el_s = pair.split(",")
            angles.append((float(az_s.strip()), float(el_s.strip())))
    focus_pt = parse_floats(args.focus_point, 3, "--focus-point")
    res = render_scene(
        scene,
        out_png,
        mode=args.mode,
        part_filter=args.part,
        res=int(args.res),
        shade=args.shade,
        angles=angles,
        focus_point=focus_pt,  # type: ignore[arg-type]
        focus_region=args.focus_region,
        zoom=float(args.zoom),
        annotate=bool(args.annotate),
    )
    return _emit(res, args.json)


def _cmd_clean(args: argparse.Namespace) -> int:
    scene = load_mesh(args.input)
    res = clean_scene(
        scene,
        part_filter=args.part,
        remove_floaters=not args.keep_floaters,
        min_component_ratio=float(args.min_component_ratio),
        keep_largest=args.keep_largest,
        remove_degenerate=not args.keep_degenerate,
        fix_folds=bool(args.fix_folds),
        fold_angle_deg=float(args.fold_angle),
        fold_iters=int(args.fold_iters),
        weld_eps=float(args.weld),
        recompute_normals=not args.no_recompute_normals,
    )
    out_path = _resolve_output(args.input, args.out, args.in_place, "clean")
    res["output"] = save_mesh(scene, out_path)
    return _emit(res, args.json)


def _cmd_smooth(args: argparse.Namespace) -> int:
    scene = load_mesh(args.input)
    region = _region_from_args(args)
    res = smooth_scene(
        scene,
        region,
        iterations=int(args.iters),
        lam=float(args.lam),
        mu=float(args.mu),
        mode=args.mode,
        preserve_creases_deg=args.preserve_creases,
    )
    out_path = _resolve_output(args.input, args.out, args.in_place, "smooth")
    res["output"] = save_mesh(scene, out_path)
    return _emit(res, args.json)


def _cmd_clip(args: argparse.Namespace) -> int:
    scene = load_mesh(args.input)
    region = _region_from_args(args)
    res = clip_scene(scene, region)
    out_path = _resolve_output(args.input, args.out, args.in_place, "clipped")
    res["output"] = save_mesh(scene, out_path)
    return _emit(res, args.json)


def _cmd_decimate(args: argparse.Namespace) -> int:
    scene = load_mesh(args.input)
    res = decimate_scene(
        scene,
        target_tris=args.target_tris,
        ratio=args.ratio,
        part_filter=args.part,
        preserve_seams=not args.allow_seam_collapse,
    )
    out_path = _resolve_output(args.input, args.out, args.in_place, "decimated")
    res["output"] = save_mesh(scene, out_path)
    return _emit(res, args.json)


def _cmd_transform(args: argparse.Namespace) -> int:
    scene = load_mesh(args.input)
    tr = parse_floats(args.translate, 3, "--translate")
    rot = parse_floats(args.rotate, 3, "--rotate")
    sc: Optional[Tuple[float, float, float]] = None
    if args.scale:
        toks = [s.strip() for s in args.scale.split(",")]
        if len(toks) == 1:
            v = float(toks[0])
            sc = (v, v, v)
        elif len(toks) == 3:
            sc = (float(toks[0]), float(toks[1]), float(toks[2]))
        else:
            raise ValueError("--scale expects 1 number (uniform) or 3 numbers (sx,sy,sz).")
    res = transform_scene(
        scene,
        part_filter=args.part,
        center=bool(args.center),
        center_xz=bool(args.center_xz),
        ground=bool(args.ground),
        normalize_height=args.normalize_height,
        translate=tr,  # type: ignore[arg-type]
        rotate_deg=rot,  # type: ignore[arg-type]
        scale=sc,
    )
    out_path = _resolve_output(args.input, args.out, args.in_place, "xform")
    res["output"] = save_mesh(scene, out_path)
    return _emit(res, args.json)


def _cmd_material(args: argparse.Namespace) -> int:
    scene = load_mesh(args.input)
    ds: Optional[bool] = None
    if args.double_sided is not None:
        ds = args.double_sided.strip().lower() in ("1", "true", "yes", "on")
    bcf = parse_floats(args.base_color, 4, "--base-color")
    res = edit_material_scene(
        scene,
        part_filter=args.part,
        metallic=args.metallic,
        roughness=args.roughness,
        normal_scale=args.normal_scale,
        double_sided=ds,
        base_color_factor=bcf,  # type: ignore[arg-type]
        name=args.name,
    )
    out_path = _resolve_output(args.input, args.out, args.in_place, "mat")
    res["output"] = save_mesh(scene, out_path)
    return _emit(res, args.json)


def _cmd_texture(args: argparse.Namespace) -> int:
    scene = load_mesh(args.input)
    if args.export_dir:
        res = export_textures_scene(
            scene,
            args.export_dir,
            part_filter=args.part,
            include_uv_layout=bool(args.uv_layout),
        )
        return _emit(res, args.json)

    inpaint_reg = _region_from_args(args) if args.inpaint_region else None
    res = edit_texture_scene(
        scene,
        part_filter=args.part,
        replace_albedo=args.replace_albedo,
        replace_normal=args.replace_normal,
        brightness=float(args.brightness),
        contrast=float(args.contrast),
        saturation=float(args.saturation),
        gamma=float(args.gamma),
        sharpen=float(args.sharpen),
        normal_strength=float(args.normal_strength),
        inpaint_region=inpaint_reg,
        inpaint_dilate=int(args.inpaint_dilate),
        inpaint_iters=int(args.inpaint_iters),
        inpaint_normal=not args.skip_normal_inpaint,
    )
    out_path = _resolve_output(args.input, args.out, args.in_place, "tex")
    res["output"] = save_mesh(scene, out_path)
    return _emit(res, args.json)


def _cmd_split(args: argparse.Namespace) -> int:
    scene = load_mesh(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[Dict[str, Any]] = []
    for idx, part in enumerate(scene.parts):
        safe = (part.name or f"part_{idx}").replace(" ", "_")
        sub = SceneModel(parts=[part.clone()])
        written.append(save_glb(sub, out_dir / f"{safe}.glb"))
    return _emit({"ok": True, "op": "split", "out_dir": str(out_dir), "parts": written}, args.json)


def _cmd_merge(args: argparse.Namespace) -> int:
    pairs: List[Tuple[str, Path]] = []
    for item in args.inputs:
        if "=" in item:
            name, path_s = item.split("=", 1)
            pairs.append((name.strip(), Path(path_s.strip())))
        else:
            p = Path(item)
            pairs.append((p.stem, p))
    res = merge_glbs(pairs, Path(args.out))
    return _emit({"ok": True, "op": "merge", **res}, args.json)


def _cmd_convert(args: argparse.Namespace) -> int:
    scene = load_mesh(args.input)
    out_info = save_mesh(scene, args.out)
    return _emit({"ok": True, "op": "convert", "output": out_info}, args.json)


def _cmd_sculpt(args: argparse.Namespace) -> int:
    scene = load_mesh(args.input)
    region = _region_from_args(args)
    delta = parse_floats(args.delta, 3, "--delta")
    line = parse_floats(args.line, 6, "--line")
    res = sculpt_scene(
        scene,
        region,
        op=args.op,
        amount=float(args.amount),
        strength=float(args.strength),
        iters=int(args.iters),
        delta=delta,  # type: ignore[arg-type]
        line=line,    # type: ignore[arg-type]
        radius=float(args.radius),
    )
    out_path = _resolve_output(args.input, args.out, args.in_place, f"sculpt_{args.op}")
    res["output"] = save_mesh(scene, out_path)
    return _emit(res, args.json)


def _cmd_symmetry(args: argparse.Namespace) -> int:
    scene = load_mesh(args.input)
    region = _region_from_args(args)
    res = symmetry_scene(
        scene,
        region,
        axis=args.axis,
        source=args.source,
        plane_offset=float(args.plane_offset),
        blend=float(args.blend),
        max_search_dist=float(args.max_dist),
    )
    out_path = _resolve_output(args.input, args.out, args.in_place, "sym")
    res["output"] = save_mesh(scene, out_path)
    return _emit(res, args.json)


def _cmd_fill_holes(args: argparse.Namespace) -> int:
    scene = load_mesh(args.input)
    res = fill_holes_scene(scene, part_filter=args.part, max_edges=int(args.max_edges))
    out_path = _resolve_output(args.input, args.out, args.in_place, "filled")
    res["output"] = save_mesh(scene, out_path)
    return _emit(res, args.json)


def _cmd_probe(args: argparse.Namespace) -> int:
    scene = load_mesh(args.input)
    pt = parse_floats(args.point, 3, "--point")
    ray = parse_floats(args.ray, 6, "--ray")
    sl_ax: Optional[str] = None
    sl_val: Optional[float] = None
    if args.slice_x is not None:
        sl_ax, sl_val = "x", float(args.slice_x)
    elif args.slice_y is not None:
        sl_ax, sl_val = "y", float(args.slice_y)
    elif args.slice_z is not None:
        sl_ax, sl_val = "z", float(args.slice_z)
    res = probe_scene(
        scene,
        part_filter=args.part,
        point=pt,   # type: ignore[arg-type]
        ray=ray,    # type: ignore[arg-type]
        slice_axis=sl_ax,
        slice_value=sl_val,
        slice_band=float(args.slice_band),
    )
    return _emit(res, args.json)


def _cmd_retopo(args: argparse.Namespace) -> int:
    scene = load_mesh(args.input)
    res, part_quads = retopo_scene(
        scene,
        part_filter=args.part,
        target_quads=args.target_quads,
        all_quad=bool(args.all_quad),
        crease_angle_deg=float(args.crease_angle),
        shrinkwrap=not args.no_shrinkwrap,
    )
    out_path = _resolve_output(args.input, args.out, args.in_place, "quads")
    if out_path.suffix.lower() == ".obj":
        res["output"] = save_quad_obj(scene, part_quads, out_path)
    else:
        res["output"] = save_mesh(scene, out_path)
    if args.quad_obj:
        res["quad_obj"] = save_quad_obj(scene, part_quads, Path(args.quad_obj))
    return _emit(res, args.json)


def _cmd_uv(args: argparse.Namespace) -> int:
    scene = load_mesh(args.input)
    act = args.uv_action
    if act == "inspect":
        res = inspect_uv_scene(scene, part_filter=args.part)
        return _emit(res, args.json)
    if act == "unwrap":
        res = unwrap_uv_scene(
            scene,
            part_filter=args.part,
            angle_threshold_deg=float(args.angle_threshold),
            min_chart_faces=int(args.min_chart_faces),
            tex_size=int(args.tex_size),
            margin_px=int(args.margin_px),
            rebake=not args.no_rebake,
        )
        out_path = _resolve_output(args.input, args.out, args.in_place, "uv")
        res["output"] = save_mesh(scene, out_path)
        return _emit(res, args.json)
    if act == "repack":
        res = repack_uv_scene(
            scene,
            part_filter=args.part,
            tex_size=int(args.tex_size),
            margin_px=int(args.margin_px),
            rebake=not args.no_rebake,
        )
        out_path = _resolve_output(args.input, args.out, args.in_place, "repacked")
        res["output"] = save_mesh(scene, out_path)
        return _emit(res, args.json)
    raise ValueError(f"Unknown uv action '{act}'")


def _cmd_pipeline(args: argparse.Namespace) -> int:
    """Execute an ordered JSON list of mesh operations in a single load/save cycle."""
    raw = str(args.ops).strip()
    p_json = Path(raw)
    if p_json.is_file():
        ops = json.loads(p_json.read_text(encoding="utf-8-sig"))
    else:
        ops = json.loads(raw.lstrip("\ufeff"))
    if not isinstance(ops, list):
        raise ValueError("--ops must be a JSON array (or path to a JSON file containing an array).")

    scene = load_mesh(args.input)
    step_logs: List[Dict[str, Any]] = []

    def make_region(d: Dict[str, Any]) -> RegionSpec:
        return RegionSpec(
            part=d.get("part"),
            box=tuple(d["box"]) if d.get("box") else None,            # type: ignore[arg-type]
            sphere=tuple(d["sphere"]) if d.get("sphere") else None,    # type: ignore[arg-type]
            y_range=tuple(d["y_range"]) if d.get("y_range") else None,  # type: ignore[arg-type]
            plane=tuple(d["plane"]) if d.get("plane") else None,      # type: ignore[arg-type]
            falloff=float(d.get("falloff", 0.0)),
            invert=bool(d.get("invert", False)),
        )

    for step in ops:
        op = str(step.get("op", "")).strip().lower()
        if op == "clean":
            step_logs.append(
                clean_scene(
                    scene,
                    part_filter=step.get("part"),
                    remove_floaters=bool(step.get("remove_floaters", True)),
                    min_component_ratio=float(step.get("min_component_ratio", 0.005)),
                    keep_largest=step.get("keep_largest"),
                    remove_degenerate=bool(step.get("remove_degenerate", True)),
                    fix_folds=bool(step.get("fix_folds", False)),
                    fold_angle_deg=float(step.get("fold_angle_deg", 165.0)),
                    fold_iters=int(step.get("fold_iters", 3)),
                    weld_eps=float(step.get("weld_eps", 0.0)),
                )
            )
        elif op == "smooth":
            step_logs.append(
                smooth_scene(
                    scene,
                    make_region(step),
                    iterations=int(step.get("iters", 5)),
                    lam=float(step.get("lam", 0.50)),
                    mu=float(step.get("mu", -0.53)),
                    mode=str(step.get("mode", "taubin")),
                    preserve_creases_deg=step.get("preserve_creases"),
                )
            )
        elif op == "clip":
            step_logs.append(clip_scene(scene, make_region(step)))
        elif op == "decimate":
            step_logs.append(
                decimate_scene(
                    scene,
                    target_tris=step.get("target_tris"),
                    ratio=step.get("ratio"),
                    part_filter=step.get("part"),
                    preserve_seams=bool(step.get("preserve_seams", True)),
                )
            )
        elif op == "transform":
            sc = step.get("scale")
            if isinstance(sc, (int, float)):
                sc = (float(sc), float(sc), float(sc))
            elif isinstance(sc, list):
                sc = tuple(float(x) for x in sc)
            step_logs.append(
                transform_scene(
                    scene,
                    part_filter=step.get("part"),
                    center=bool(step.get("center", False)),
                    center_xz=bool(step.get("center_xz", False)),
                    ground=bool(step.get("ground", False)),
                    normalize_height=step.get("normalize_height"),
                    translate=tuple(step["translate"]) if step.get("translate") else None,  # type: ignore[arg-type]
                    rotate_deg=tuple(step["rotate"]) if step.get("rotate") else None,       # type: ignore[arg-type]
                    scale=sc,  # type: ignore[arg-type]
                )
            )
        elif op == "material":
            step_logs.append(
                edit_material_scene(
                    scene,
                    part_filter=step.get("part"),
                    metallic=step.get("metallic"),
                    roughness=step.get("roughness"),
                    normal_scale=step.get("normal_scale"),
                    double_sided=step.get("double_sided"),
                    base_color_factor=tuple(step["base_color"]) if step.get("base_color") else None,  # type: ignore[arg-type]
                    name=step.get("name"),
                )
            )
        elif op == "texture":
            reg = make_region(step) if step.get("inpaint_region") else None
            step_logs.append(
                edit_texture_scene(
                    scene,
                    part_filter=step.get("part"),
                    replace_albedo=step.get("replace_albedo"),
                    replace_normal=step.get("replace_normal"),
                    brightness=float(step.get("brightness", 1.0)),
                    contrast=float(step.get("contrast", 1.0)),
                    saturation=float(step.get("saturation", 1.0)),
                    gamma=float(step.get("gamma", 1.0)),
                    sharpen=float(step.get("sharpen", 0.0)),
                    normal_strength=float(step.get("normal_strength", 1.0)),
                    inpaint_region=reg,
                    inpaint_dilate=int(step.get("inpaint_dilate", 2)),
                    inpaint_iters=int(step.get("inpaint_iters", 180)),
                    inpaint_normal=bool(step.get("inpaint_normal", True)),
                )
            )
        elif op == "sculpt":
            step_logs.append(
                sculpt_scene(
                    scene,
                    make_region(step),
                    op=str(step.get("brush") or step.get("mode") or "push"),
                    amount=float(step.get("amount", 0.005)),
                    strength=float(step.get("strength", 0.5)),
                    iters=int(step.get("iters", 2)),
                    delta=tuple(step["delta"]) if step.get("delta") else None,  # type: ignore[arg-type]
                    line=tuple(step["line"]) if step.get("line") else None,      # type: ignore[arg-type]
                    radius=float(step.get("radius", 0.05)),
                )
            )
        elif op == "symmetry":
            step_logs.append(
                symmetry_scene(
                    scene,
                    make_region(step),
                    axis=str(step.get("axis", "x")),
                    source=str(step.get("source", "+")),
                    plane_offset=float(step.get("plane_offset", 0.0)),
                    blend=float(step.get("blend", 1.0)),
                    max_search_dist=float(step.get("max_dist", 0.08)),
                )
            )
        elif op == "fill-holes":
            step_logs.append(
                fill_holes_scene(scene, part_filter=step.get("part"), max_edges=int(step.get("max_edges", 128)))
            )
        elif op == "retopo":
            r_log, _ = retopo_scene(
                scene,
                part_filter=step.get("part"),
                target_quads=step.get("target_quads"),
                all_quad=bool(step.get("all_quad", False)),
                crease_angle_deg=float(step.get("crease_angle", 42.0)),
                shrinkwrap=bool(step.get("shrinkwrap", True)),
            )
            step_logs.append(r_log)
        elif op == "uv-unwrap":
            step_logs.append(
                unwrap_uv_scene(
                    scene,
                    part_filter=step.get("part"),
                    angle_threshold_deg=float(step.get("angle_threshold", 48.0)),
                    min_chart_faces=int(step.get("min_chart_faces", 8)),
                    tex_size=int(step.get("tex_size", 2048)),
                    margin_px=int(step.get("margin_px", 6)),
                    rebake=bool(step.get("rebake", True)),
                )
            )
        elif op == "uv-repack":
            step_logs.append(
                repack_uv_scene(
                    scene,
                    part_filter=step.get("part"),
                    tex_size=int(step.get("tex_size", 2048)),
                    margin_px=int(step.get("margin_px", 6)),
                    rebake=bool(step.get("rebake", True)),
                )
            )
        else:
            raise ValueError(
                f"Unknown pipeline op '{op}'. Supported: clean, smooth, clip, decimate, transform, "
                "material, texture, sculpt, symmetry, fill-holes, retopo, uv-unwrap, uv-repack."
            )

    out_path = _resolve_output(args.input, args.out, args.in_place, "edited")
    out_info = save_mesh(scene, out_path)
    return _emit({"ok": True, "op": "pipeline", "steps": step_logs, "output": out_info}, args.json)


def register_mesh_subparser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Attach the `banana2mesh mesh ...` agent post-processing toolkit to the main CLI parser."""
    p_mesh = subparsers.add_parser(
        "mesh",
        help="Agent-first 3D mesh inspection, PBR rendering, cleanup, sculpting, decimation, and texture toolkit.",
    )
    msub = p_mesh.add_subparsers(dest="mesh_action", required=True)

    # inspect
    p_ins = msub.add_parser("inspect", help="Inspect mesh topology, components, bbox, UVs, textures, and repair hints.")
    p_ins.add_argument("input", help="Input .glb or .obj mesh file.")
    p_ins.add_argument("--fold-angle", type=float, default=165.0, help="Dihedral threshold for micro-fold detection (default: 165).")
    p_ins.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_ins.set_defaults(func=_cmd_inspect)

    # render
    p_ren = msub.add_parser("render", help="Render CPU PBR/Clay/Normals/Wireframe views & annotated coordinate grids.")
    p_ren.add_argument("input", help="Input .glb or .obj mesh file.")
    p_ren.add_argument("-o", "--out", default=None, help="Output PNG path.")
    p_ren.add_argument("--mode", choices=["turntable", "ortho6", "diagnostic", "closeup"], default="turntable", help="Camera sheet preset.")
    p_ren.add_argument("--shade", choices=["pbr", "clay", "normals", "wireframe"], default="pbr", help="Primary shading mode.")
    p_ren.add_argument("--part", default=None, help="Isolate part name(s) or indices.")
    p_ren.add_argument("--res", type=int, default=512, help="Per-panel resolution in pixels (default: 512).")
    p_ren.add_argument("--angles", default=None, help="Custom az,el pairs separated by ';' (e.g. '0,0;35,40;0,80').")
    p_ren.add_argument("--focus-point", default=None, help="3D focus center x,y,z for closeups.")
    p_ren.add_argument("--focus-region", default=None, help="Auto-focus preset: top, bottom, widest, or box:x0,y0,z0,x1,y1,z1.")
    p_ren.add_argument("--zoom", type=float, default=1.0, help="Zoom multiplier (default: 1.0).")
    p_ren.add_argument("--annotate", action="store_true", help="Draw world (X,Y,Z) coordinate ruler ticks on orthographic views.")
    p_ren.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_ren.set_defaults(func=_cmd_render)

    # clean
    p_cln = msub.add_parser("clean", help="Remove floating islands, degenerate/duplicate tris, micro-folds, and recompute normals.")
    _add_io_args(p_cln)
    p_cln.add_argument("--part", default=None, help="Target part name(s) or indices.")
    p_cln.add_argument("--keep-floaters", action="store_true", help="Do not remove disconnected small islands.")
    p_cln.add_argument("--min-component-ratio", type=float, default=0.005, help="Drop islands smaller than this fraction of tris (default: 0.005).")
    p_cln.add_argument("--keep-largest", type=int, default=None, help="Keep only the top N largest connected components.")
    p_cln.add_argument("--keep-degenerate", action="store_true", help="Do not drop zero-area/duplicate triangles.")
    p_cln.add_argument("--fix-folds", action="store_true", help="Relax isolated micro-fold spike vertices.")
    p_cln.add_argument("--fold-angle", type=float, default=165.0, help="Micro-fold dihedral threshold in degrees (default: 165).")
    p_cln.add_argument("--fold-iters", type=int, default=3, help="Micro-fold relaxation passes (default: 3).")
    p_cln.add_argument("--weld", type=float, default=0.0, help="UV-safe spatial vertex weld tolerance (0 disables).")
    p_cln.add_argument("--no-recompute-normals", action="store_true", help="Skip normal/tangent recomputation.")
    p_cln.set_defaults(func=_cmd_clean)

    # smooth
    p_smo = msub.add_parser("smooth", help="UV-seam-safe volume-preserving Taubin/Laplacian smoothing (global or 3D-region masked).")
    _add_io_args(p_smo)
    _add_region_args(p_smo)
    p_smo.add_argument("--iters", type=int, default=5, help="Smoothing iterations (default: 5).")
    p_smo.add_argument("--mode", choices=["taubin", "laplacian"], default="taubin", help="Smoothing kernel (default: taubin).")
    p_smo.add_argument("--lam", type=float, default=0.50, help="Forward smoothing weight lambda (default: 0.50).")
    p_smo.add_argument("--mu", type=float, default=-0.53, help="Taubin inflation weight mu (default: -0.53).")
    p_smo.add_argument("--preserve-creases", type=float, default=None, help="Protect sharp dihedral edges above this angle in degrees (e.g. 40).")
    p_smo.set_defaults(func=_cmd_smooth)

    # clip
    p_clp = msub.add_parser("clip", help="Delete (or isolate with --invert) triangles inside a 3D box, sphere, y-range, or half-space plane.")
    _add_io_args(p_clp)
    _add_region_args(p_clp)
    p_clp.set_defaults(func=_cmd_clip)

    # decimate
    p_dec = msub.add_parser("decimate", help="UV-seam-safe Garland-Heckbert QEM polygon reduction for game engines.")
    _add_io_args(p_dec)
    p_dec.add_argument("--part", default=None, help="Target part name(s) or indices.")
    p_dec.add_argument("--target-tris", type=int, default=None, help="Target triangle count.")
    p_dec.add_argument("--ratio", type=float, default=None, help="Target triangle fraction in (0, 1) (e.g. 0.4).")
    p_dec.add_argument("--allow-seam-collapse", action="store_true", help="Allow collapsing UV seam/boundary vertices.")
    p_dec.set_defaults(func=_cmd_decimate)

    # transform
    p_xf = msub.add_parser("transform", help="Center, ground to Y=0, normalize height, rotate, scale, or translate parts.")
    _add_io_args(p_xf)
    p_xf.add_argument("--part", default=None, help="Target part name(s) or indices.")
    p_xf.add_argument("--center", action="store_true", help="Center XYZ bounding box at origin.")
    p_xf.add_argument("--center-xz", action="store_true", help="Center X and Z at 0 without changing Y.")
    p_xf.add_argument("--ground", action="store_true", help="Shift Y so min_y = 0.0.")
    p_xf.add_argument("--normalize-height", type=float, default=None, help="Uniformly scale mesh so Y-height equals this value (e.g. 1.0).")
    p_xf.add_argument("--translate", default=None, help="Translation offset tx,ty,tz.")
    p_xf.add_argument("--rotate", default=None, help="Euler XYZ rotation in degrees rx,ry,rz.")
    p_xf.add_argument("--scale", default=None, help="Uniform scale 's' or non-uniform 'sx,sy,sz'.")
    p_xf.set_defaults(func=_cmd_transform)

    # material
    p_mat = msub.add_parser("material", help="Tune glTF 2.0 PBR material metallic, roughness, normal-scale, and double-sided flags.")
    _add_io_args(p_mat)
    p_mat.add_argument("--part", default=None, help="Target part name(s) or indices.")
    p_mat.add_argument("--metallic", type=float, default=None, help="Metallic factor [0..1].")
    p_mat.add_argument("--roughness", type=float, default=None, help="Roughness factor [0..1].")
    p_mat.add_argument("--normal-scale", type=float, default=None, help="glTF normalTexture scale multiplier.")
    p_mat.add_argument("--double-sided", default=None, help="Set doubleSided (true|false).")
    p_mat.add_argument("--base-color", default=None, help="baseColorFactor r,g,b,a in [0..1].")
    p_mat.add_argument("--name", default=None, help="Rename material.")
    p_mat.set_defaults(func=_cmd_material)

    # texture
    p_tex = msub.add_parser("texture", help="Export/replace embedded PNGs, grade albedo, scale normal strength, or harmonically inpaint a 3D region.")
    _add_io_args(p_tex)
    _add_region_args(p_tex)
    p_tex.add_argument("--export-dir", default=None, help="Extract embedded albedo/normal PNGs to this directory instead of editing.")
    p_tex.add_argument("--uv-layout", action="store_true", help="Also write UV wireframe overlay PNG when using --export-dir.")
    p_tex.add_argument("--replace-albedo", default=None, help="Replace embedded baseColorTexture with this PNG.")
    p_tex.add_argument("--replace-normal", default=None, help="Replace embedded normalTexture with this PNG.")
    p_tex.add_argument("--brightness", type=float, default=1.0, help="Albedo brightness multiplier (default: 1.0).")
    p_tex.add_argument("--contrast", type=float, default=1.0, help="Albedo contrast multiplier (default: 1.0).")
    p_tex.add_argument("--saturation", type=float, default=1.0, help="Albedo saturation multiplier (default: 1.0).")
    p_tex.add_argument("--gamma", type=float, default=1.0, help="Albedo gamma correction (default: 1.0).")
    p_tex.add_argument("--sharpen", type=float, default=0.0, help="Unsharp mask strength (default: 0.0).")
    p_tex.add_argument("--normal-strength", type=float, default=1.0, help="Tangent-space normal XY strength multiplier (default: 1.0).")
    p_tex.add_argument("--inpaint-region", action="store_true", help="Harmonically inpaint UV texels covered by the 3D --box/--sphere/--plane selection.")
    p_tex.add_argument("--inpaint-dilate", type=int, default=2, help="UV mask dilation in pixels for --inpaint-region (default: 2).")
    p_tex.add_argument("--inpaint-iters", type=int, default=180, help="Harmonic diffusion iterations (default: 180).")
    p_tex.add_argument("--skip-normal-inpaint", action="store_true", help="Only inpaint albedo, leave normal map untouched.")
    p_tex.set_defaults(func=_cmd_texture)

    # sculpt
    p_sc = msub.add_parser("sculpt", help="Surgical 3D local sculpting brushes (push, pull, move, flatten, pinch, sharpen, crease).")
    _add_io_args(p_sc)
    _add_region_args(p_sc)
    p_sc.add_argument("--op", required=True, choices=["push", "pull", "move", "flatten", "pinch", "sharpen", "crease"], help="Sculpt brush operation.")
    p_sc.add_argument("--amount", type=float, default=0.005, help="Displacement magnitude for push/pull/crease (world units, default: 0.005).")
    p_sc.add_argument("--strength", type=float, default=0.5, help="Brush strength [0..1] for flatten/pinch/sharpen/crease (default: 0.5).")
    p_sc.add_argument("--iters", type=int, default=2, help="Brush iterations for flatten/sharpen (default: 2).")
    p_sc.add_argument("--delta", default=None, help="Translation vector dx,dy,dz for --op move.")
    p_sc.add_argument("--line", default=None, help="3D line segment x0,y0,z0,x1,y1,z1 for --op pinch or --op crease.")
    p_sc.add_argument("--radius", type=float, default=0.04, help="Line capsule radius for --line brushes (default: 0.04).")
    p_sc.set_defaults(func=_cmd_sculpt)

    # symmetry
    p_sym = msub.add_parser("symmetry", help="Enforce bilateral symmetry across X, Y, or Z plane (global or regional).")
    _add_io_args(p_sym)
    _add_region_args(p_sym)
    p_sym.add_argument("--axis", choices=["x", "y", "z"], default="x", help="Symmetry axis (default: x).")
    p_sym.add_argument("--source", choices=["+", "-"], default="+", help="Clean source half to mirror onto the opposite half (default: +).")
    p_sym.add_argument("--plane-offset", type=float, default=0.0, help="Axis coordinate of the symmetry plane (default: 0.0).")
    p_sym.add_argument("--blend", type=float, default=1.0, help="Symmetry blend weight [0..1] (default: 1.0).")
    p_sym.add_argument("--max-dist", type=float, default=0.08, help="Max nearest-surface snap distance (default: 0.08).")
    p_sym.set_defaults(func=_cmd_symmetry)

    # fill-holes
    p_fh = msub.add_parser("fill-holes", help="Cap open boundary loops cleanly and recompute normals/tangents.")
    _add_io_args(p_fh)
    p_fh.add_argument("--part", default=None, help="Target part name(s) or indices.")
    p_fh.add_argument("--max-edges", type=int, default=128, help="Max boundary loop edge count to cap (default: 128).")
    p_fh.set_defaults(func=_cmd_fill_holes)

    # probe
    p_prb = msub.add_parser("probe", help="Exact millimeter-level 3D surface probe (nearest point, raycast hit, or cross-section slice).")
    p_prb.add_argument("input", help="Input .glb or .obj file.")
    p_prb.add_argument("--part", default=None, help="Target part name(s) or indices.")
    p_prb.add_argument("--point", default=None, help="Nearest surface query x,y,z.")
    p_prb.add_argument("--ray", default=None, help="Raycast query ox,oy,oz,dx,dy,dz.")
    p_prb.add_argument("--slice-x", type=float, default=None, help="Measure cross-section bbox at X=val.")
    p_prb.add_argument("--slice-y", type=float, default=None, help="Measure cross-section bbox at Y=val.")
    p_prb.add_argument("--slice-z", type=float, default=None, help="Measure cross-section bbox at Z=val.")
    p_prb.add_argument("--slice-band", type=float, default=0.015, help="Half-thickness of cross-section slice (default: 0.015).")
    p_prb.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_prb.set_defaults(func=_cmd_probe)

    # retopo
    p_ret = msub.add_parser("retopo", help="Curvature-aligned Quad Retopology (quad-dominant or 100% all-quad) with native quad .obj export.")
    _add_io_args(p_ret)
    p_ret.add_argument("--part", default=None, help="Target part name(s) or indices.")
    p_ret.add_argument("--target-quads", type=int, default=None, help="Target quad count (runs QEM pre-reduction if lower than current mesh).")
    p_ret.add_argument("--all-quad", action="store_true", help="Run 1-step midpoint quad split + shrinkwrap for 100% pure all-quad SubD topology.")
    p_ret.add_argument("--crease-angle", type=float, default=42.0, help="Preserve sharp creases above this angle in degrees (default: 42).")
    p_ret.add_argument("--no-shrinkwrap", action="store_true", help="Disable high-res shrinkwrap snapping in --all-quad mode.")
    p_ret.add_argument("--quad-obj", default=None, help="Also write a companion native-quad Wavefront .obj (+ .mtl) alongside a .glb output.")
    p_ret.set_defaults(func=_cmd_retopo)

    # uv
    p_uv = msub.add_parser("uv", help="UV map diagnostics, angle-based chart unwrapping, skyline repacking, and PBR texture rebaking.")
    uv_sub = p_uv.add_subparsers(dest="uv_action", required=True)

    p_uvi = uv_sub.add_parser("inspect", help="Inspect UV islands, coverage %, stretch distortion, and flipped/OOB UVs.")
    p_uvi.add_argument("input", help="Input .glb or .obj file.")
    p_uvi.add_argument("--part", default=None, help="Target part name(s) or indices.")
    p_uvi.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_uvi.set_defaults(func=_cmd_uv)

    p_uvu = uv_sub.add_parser("unwrap", help="Clean angle-based UV chart unwrap + shelf packing + world-space PBR albedo/normal rebake.")
    _add_io_args(p_uvu)
    p_uvu.add_argument("--part", default=None, help="Target part name(s) or indices.")
    p_uvu.add_argument("--angle-threshold", type=float, default=48.0, help="Normal-angle chart split threshold in degrees (default: 48).")
    p_uvu.add_argument("--min-chart-faces", type=int, default=8, help="Absorb tiny charts smaller than N faces into coplanar neighbors (default: 8).")
    p_uvu.add_argument("--tex-size", type=int, default=2048, help="Rebaked albedo/normal atlas resolution (default: 2048).")
    p_uvu.add_argument("--margin-px", type=int, default=6, help="Gutter padding between UV charts in pixels (default: 6).")
    p_uvu.add_argument("--no-rebake", action="store_true", help="Do not rebake existing albedo/normal PNGs onto the new UVs.")
    p_uvu.set_defaults(func=_cmd_uv)

    p_uvr = uv_sub.add_parser("repack", help="Repack existing UV islands with uniform texel density and rebake embedded PBR textures.")
    _add_io_args(p_uvr)
    p_uvr.add_argument("--part", default=None, help="Target part name(s) or indices.")
    p_uvr.add_argument("--tex-size", type=int, default=2048, help="Rebaked atlas resolution (default: 2048).")
    p_uvr.add_argument("--margin-px", type=int, default=6, help="Gutter padding in pixels (default: 6).")
    p_uvr.add_argument("--no-rebake", action="store_true", help="Do not rebake existing albedo/normal PNGs.")
    p_uvr.set_defaults(func=_cmd_uv)

    # split
    p_spl = msub.add_parser("split", help="Split a multi-part GLB into individual standalone .glb files.")
    p_spl.add_argument("input", help="Input multi-part .glb file.")
    p_spl.add_argument("--out-dir", required=True, help="Output directory for per-part .glb files.")
    p_spl.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_spl.set_defaults(func=_cmd_split)

    # merge
    p_mrg = msub.add_parser("merge", help="Merge multiple .glb parts into a single multi-node .glb.")
    p_mrg.add_argument("inputs", nargs="+", help="Part specs as 'name=path.glb' or 'path.glb'.")
    p_mrg.add_argument("-o", "--out", required=True, help="Output merged .glb path.")
    p_mrg.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_mrg.set_defaults(func=_cmd_merge)

    # convert
    p_cnv = msub.add_parser("convert", help="Convert cleanly between .glb and .obj (+ .mtl & PNG textures).")
    p_cnv.add_argument("input", help="Input .glb or .obj file.")
    p_cnv.add_argument("-o", "--out", required=True, help="Output .obj or .glb file.")
    p_cnv.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_cnv.set_defaults(func=_cmd_convert)

    # pipeline
    p_pip = msub.add_parser("pipeline", help="Run a multi-step JSON recipe of mesh operations in a single load/save pass.")
    _add_io_args(p_pip)
    p_pip.add_argument("--ops", required=True, help="JSON array string or path to .json file listing ops (clean, smooth, clip, decimate, transform, material, texture).")
    p_pip.set_defaults(func=_cmd_pipeline)
