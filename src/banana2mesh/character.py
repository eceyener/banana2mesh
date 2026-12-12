"""Modular 3D character generation pipeline (base + hair + outfit) for Banana2Mesh.

Generates a hairless, outfit-free A-pose base mannequin first, then generates
pixel-registered chroma-keyed hair and outfit sheets conditioned on
``base/albedo.png``, strips chroma-key magenta (#FF00FF) with 1-pixel edge
despill, reconstructs each part in the exact same calibrated 3D coordinate frame
via C++20 Surface Nets (``--calib-ref``), and assembles all parts into a single
multi-node ``.glb`` and grouped ``.obj``.
"""
from __future__ import annotations

import io
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageChops, ImageFilter

from banana2mesh.glb_merge import merge_glbs, merge_objs
from banana2mesh.presets import DEFAULT_PRESET, get_preset
from banana2mesh.prompts import (
    aspect_for_layout,
    build_character_base_prompt,
    build_character_hair_prompt,
    build_character_outfit_prompt,
    build_depth_prompt,
    build_normal_prompt,
)
from banana2mesh.providers import DEFAULT_PROVIDER, PROVIDER_REGISTRY, get_provider
from banana2mesh.reconstruct import reconstruct_mesh

VALID_CHARACTER_PARTS: Tuple[str, ...] = ("base", "hair", "outfit")


def strip_chroma_magenta(img_bytes: bytes, preserve_existing_alpha: bool = True) -> bytes:
    """Remove flat chroma-key magenta (#FF00FF) and apply 1-pixel edge despill.

    Pure Pillow implementation (zero numpy dependency) using C-accelerated
    channel/band operations:
      1. Marks pixels with ``R > 165``, ``B > 165``, ``G < 115``, and
         ``min(R, B) - G > 55`` as transparent (``alpha = 0``).
      2. Applies a 1-pixel edge despill to pixels where ``alpha > 0``, adjacent
         to any transparent pixel, and ``min(R, B) - G > 40``, clamping ``R``
         and ``B`` to ``min(channel, G + 15)`` so zero pink halo remains.
      3. Zeroes RGB on fully transparent pixels so downstream bilinear sampling
         never bleeds hidden magenta.
    """
    with Image.open(io.BytesIO(img_bytes)) as src:
        rgba = src.convert("RGBA")

    r, g, b, a = rgba.split()

    min_rb = ImageChops.darker(r, b)
    diff_rb_g = ImageChops.subtract(min_rb, g)  # uint8 clamped max(0, min(R, B) - G)
    diff_rb = ImageChops.difference(r, b)       # |R - B|

    # Primary bright chroma-key magenta (#FF00FF)
    m_r = r.point(lambda v: 255 if v > 165 else 0)
    m_b = b.point(lambda v: 255 if v > 165 else 0)
    m_g = g.point(lambda v: 255 if v < 115 else 0)
    m_d = diff_rb_g.point(lambda v: 255 if v > 55 else 0)

    is_bright_magenta = ImageChops.darker(
        ImageChops.darker(m_r, m_b),
        ImageChops.darker(m_g, m_d),
    )

    # Secondary shadowed magenta (e.g. chroma-masked fingers under fingerless gloves where lighting darkens #FF00FF -> #681068)
    s_rb = min_rb.point(lambda v: 255 if v > 70 else 0)
    s_g = g.point(lambda v: 255 if v < 55 else 0)
    s_d = diff_rb_g.point(lambda v: 255 if v > 40 else 0)
    s_bal = diff_rb.point(lambda v: 255 if v < 35 else 0)
    is_shadow_magenta = ImageChops.darker(
        ImageChops.darker(s_rb, s_g),
        ImageChops.darker(s_d, s_bal),
    )

    is_magenta = ImageChops.lighter(is_bright_magenta, is_shadow_magenta)
    keep_mask = ImageChops.invert(is_magenta)

    new_a = ImageChops.darker(a, keep_mask) if preserve_existing_alpha else keep_mask

    # Morphological 1px alpha opening (MinFilter(3) -> MaxFilter(3)) removes 1px faint mannequin contour lines
    # left behind after chroma stripping so downstream Depth/Normal passes never hallucinate the stripped body back in.
    bin_a = new_a.point(lambda v: 255 if v > 128 else 0)
    opened_a = bin_a.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    new_a = ImageChops.darker(new_a, opened_a)

    # Gentle 1-pixel magenta edge despill where alpha > 0 next to stripped magenta
    opaque_mask = new_a.point(lambda v: 255 if v > 0 else 0)
    near_magenta = is_magenta.filter(ImageFilter.MaxFilter(3))
    edge_mask = ImageChops.darker(opaque_mask, near_magenta)
    excess_mask = diff_rb_g.point(lambda v: 255 if v > 40 else 0)
    despill_mask = ImageChops.darker(edge_mask, excess_mask)

    cap = g.point(lambda v: 255 if v + 15 > 255 else v + 15)
    despilled_r = ImageChops.darker(r, cap)
    despilled_b = ImageChops.darker(b, cap)

    out_r = Image.composite(despilled_r, r, despill_mask)
    out_b = Image.composite(despilled_b, b, despill_mask)

    # Zero RGB on fully transparent pixels to avoid bilinear magenta bleed
    zero_band = Image.new("L", rgba.size, 0)
    out_r = Image.composite(out_r, zero_band, opaque_mask)
    out_g = Image.composite(g, zero_band, opaque_mask)
    out_b = Image.composite(out_b, zero_band, opaque_mask)

    cleaned = Image.merge("RGBA", (out_r, out_g, out_b, new_a))
    buf = io.BytesIO()
    cleaned.save(buf, format="PNG")
    return buf.getvalue()


def _normalize_parts(parts: Sequence[str] | str) -> Tuple[str, ...]:
    """Validate and order character parts (always placing 'base' first)."""
    if isinstance(parts, str):
        raw_items = [p.strip().lower() for p in parts.split(",") if p.strip()]
    else:
        raw_items = [str(p).strip().lower() for p in parts if str(p).strip()]

    if not raw_items:
        raise ValueError("At least one character part must be specified (e.g. base,hair,outfit).")

    seen: List[str] = []
    for item in raw_items:
        if item not in VALID_CHARACTER_PARTS:
            valid = ", ".join(VALID_CHARACTER_PARTS)
            raise ValueError(f"Unknown character part '{item}'. Valid parts: {valid}")
        if item not in seen:
            seen.append(item)

    if "base" not in seen:
        raise ValueError(
            "Character generation requires 'base' in parts because hair/outfit passes "
            "are image-conditioned and calibrated against base/albedo.png."
        )

    # Always run base first; preserve caller order for remaining parts
    ordered = ["base"] + [p for p in seen if p != "base"]
    return tuple(ordered)


def _compose_preview_albedo(
    part_albedos: Dict[str, Path],
    out_albedo: Path,
) -> Path:
    """Layer base -> outfit -> hair albedos into a single top-level preview sheet."""
    layer_order = [p for p in ("base", "outfit", "hair") if p in part_albedos]
    if not layer_order:
        raise ValueError("No part albedo images available to compose preview.")

    if len(layer_order) == 1:
        shutil.copy2(part_albedos[layer_order[0]], out_albedo)
        return out_albedo

    with Image.open(part_albedos[layer_order[0]]) as base_img:
        canvas = base_img.convert("RGBA")

    for name in layer_order[1:]:
        with Image.open(part_albedos[name]) as overlay_img:
            layer = overlay_img.convert("RGBA")
            if layer.size != canvas.size:
                layer = layer.resize(canvas.size, Image.Resampling.LANCZOS)
            canvas = Image.alpha_composite(canvas, layer)

    canvas.save(out_albedo, format="PNG")
    return out_albedo


def _generate_normal_depth(
    provider: Any,
    ref_bytes: bytes,
    part_dir: Path,
    aspect: str,
    image_size: str,
    thinking_level: str,
    normal_prompt: Optional[str],
    depth_prompt: Optional[str],
) -> Tuple[Optional[Path], Optional[Path]]:
    """Generate pixel-aligned Normal & Depth sheets in parallel for a single part."""
    normal_path: Optional[Path] = None
    depth_path: Optional[Path] = None
    if not normal_prompt and not depth_prompt:
        return normal_path, depth_path

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_nrm = (
            pool.submit(
                provider.generate_conditioned,
                ref_bytes,
                normal_prompt,
                aspect,
                image_size,
                thinking_level,
            )
            if normal_prompt
            else None
        )
        f_dep = (
            pool.submit(
                provider.generate_conditioned,
                ref_bytes,
                depth_prompt,
                aspect,
                image_size,
                thinking_level,
            )
            if depth_prompt
            else None
        )
        if f_nrm is not None:
            normal_path = part_dir / "normal.png"
            normal_path.write_bytes(f_nrm.result())
        if f_dep is not None:
            depth_path = part_dir / "depth.png"
            depth_path.write_bytes(f_dep.result())

    return normal_path, depth_path


def run_character_generation(
    subject: str,
    out_dir: Path | str,
    preset_name: str = DEFAULT_PRESET,
    provider_name: str = DEFAULT_PROVIDER,
    parts: Sequence[str] | str = ("base", "hair", "outfit"),
    model: Optional[str] = None,
    grid_res: Optional[int] = None,
    depth_carve: Optional[float] = None,
    skip_views: Optional[str] = "top,bottom",
    dry_run: bool = False,
    progress_cb: Optional[Callable[[str, int], None]] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Run (or dry-run) modular 3D character generation (base + hair + outfit)."""
    normalized_parts = _normalize_parts(parts)
    preset = get_preset(preset_name)
    resolved_layout = preset.layout
    resolved_size = preset.image_size
    resolved_grid = int(grid_res) if grid_res is not None else preset.grid_res
    resolved_carve = float(depth_carve) if depth_carve is not None else preset.depth_carve
    resolved_aspect = aspect_for_layout(resolved_layout)
    gen_normal = preset.generate_normal
    gen_depth = preset.generate_depth

    prov_key = provider_name.strip().lower()
    provider_cls = PROVIDER_REGISTRY.get(prov_key)
    if provider_cls is None:
        valid = ", ".join(PROVIDER_REGISTRY.keys())
        raise ValueError(f"Unknown provider '{provider_name}'. Available: {valid}")
    resolved_model = model or provider_cls.default_model

    # Normalize skip_views (skip 'top'/'bottom' only applies when those tiles exist in 6view)
    clean_skip = str(skip_views).strip() if skip_views is not None else ""
    if clean_skip.lower() in ("", "none"):
        effective_skip_views: Optional[str] = None
    elif resolved_layout == "4view":
        kept = [v.strip() for v in clean_skip.split(",") if v.strip() and v.strip().lower() not in ("top", "bottom")]
        effective_skip_views = ",".join(kept) if kept else None
    else:
        effective_skip_views = clean_skip

    prompt_builders = {
        "base": build_character_base_prompt,
        "hair": build_character_hair_prompt,
        "outfit": build_character_outfit_prompt,
    }
    part_prompts: Dict[str, str] = {
        part: prompt_builders[part](subject, layout=resolved_layout)
        for part in normalized_parts
    }
    normal_prompt = build_normal_prompt(resolved_layout) if gen_normal else None
    depth_prompt = build_depth_prompt(resolved_layout) if gen_depth else None

    num_parts = len(normalized_parts)
    api_calls = 0 if prov_key == "local" else num_parts * preset.api_calls
    est_cost_usd = 0.0 if prov_key == "local" else round(num_parts * preset.est_cost_usd, 3)
    part_word = "part" if num_parts == 1 else "parts"
    est_cost_label = f"${est_cost_usd:.3f} / character ({num_parts} {part_word})"

    out_path = Path(out_dir)

    prompts_payload: Dict[str, Optional[str]] = {
        **{f"{part}_albedo_prompt": part_prompts[part] for part in normalized_parts},
        "normal_prompt": normal_prompt,
        "depth_prompt": depth_prompt,
    }

    plan: Dict[str, Any] = {
        "ok": True,
        "dry_run": dry_run,
        "mode": "character",
        "subject": subject,
        "preset": preset.name,
        "provider": prov_key,
        "model": resolved_model,
        "parts": list(normalized_parts),
        "layout": resolved_layout,
        "aspect_ratio": resolved_aspect,
        "image_size": resolved_size,
        "api_calls": api_calls,
        "est_cost_usd": est_cost_usd,
        "est_cost_label": est_cost_label,
        "generate_normal": gen_normal,
        "generate_depth": gen_depth,
        "grid_res": resolved_grid,
        "depth_carve": resolved_carve,
        "skip_views": effective_skip_views,
        "out_dir": str(out_path),
        "prompts": prompts_payload,
    }

    if dry_run:
        return plan

    t0 = time.perf_counter()
    out_path.mkdir(parents=True, exist_ok=True)
    parts_root = out_path / "parts"
    parts_root.mkdir(parents=True, exist_ok=True)

    def notify(msg: str, pct: int) -> None:
        if progress_cb:
            progress_cb(msg, pct)
        if not quiet:
            print(f"[{pct:3d}%] {msg}", file=sys.stderr, flush=True)

    provider_kwargs: Dict[str, Any] = {}
    if model:
        provider_kwargs["model"] = model
    provider = get_provider(prov_key, **provider_kwargs)

    part_results: Dict[str, Dict[str, Any]] = {}
    part_albedos: Dict[str, Path] = {}
    part_glbs: List[Tuple[str, Path]] = []
    part_objs: List[Tuple[str, Path]] = []

    base_albedo_bytes: bytes = b""
    base_albedo_path: Optional[Path] = None
    base_normal_path: Optional[Path] = None
    base_depth_path: Optional[Path] = None

    # Allocate 90% of progress across parts, final 10% for multi-part assembly
    pct_per_part = max(1, 90 // num_parts)

    for idx, part_name in enumerate(normalized_parts):
        base_pct = idx * pct_per_part
        part_dir = parts_root / part_name
        part_dir.mkdir(parents=True, exist_ok=True)

        if part_name == "base":
            notify(
                f"[base] Generating {resolved_layout} A-pose base mannequin ({resolved_size}) "
                f"via {provider.name} ({resolved_model})...",
                base_pct + 2,
            )
            albedo_bytes = provider.generate_albedo(
                prompt=part_prompts["base"],
                aspect=resolved_aspect,
                image_size=resolved_size,
                transparent=True,
                thinking_level=preset.thinking_level,
            )
            albedo_path = part_dir / "albedo.png"
            albedo_path.write_bytes(albedo_bytes)
            base_albedo_bytes = albedo_bytes
            base_albedo_path = albedo_path

            if gen_normal or gen_depth:
                notify(f"[base] Generating pixel-aligned Normal & Depth passes...", base_pct + pct_per_part // 3)
            normal_path, depth_path = _generate_normal_depth(
                provider=provider,
                ref_bytes=albedo_bytes,
                part_dir=part_dir,
                aspect=resolved_aspect,
                image_size=resolved_size,
                thinking_level=preset.thinking_level,
                normal_prompt=normal_prompt,
                depth_prompt=depth_prompt,
            )
            base_normal_path = normal_path
            base_depth_path = depth_path

            notify(
                f"[base] Reconstructing base mannequin in C++20 ({resolved_grid}^3 Surface Nets)...",
                base_pct + (2 * pct_per_part) // 3,
            )
            base_carve = min(resolved_carve, 0.15) if depth_carve is None else resolved_carve
            recon = reconstruct_mesh(
                albedo=albedo_path,
                normal=normal_path,
                depth=depth_path,
                out_prefix=part_dir / "asset",
                grid=resolved_grid,
                depth_carve=base_carve,
                layout=resolved_layout,
                skip_views=effective_skip_views,
                json_output=True,
            )
            raw_albedo_path: Optional[Path] = None
        else:
            assert base_albedo_path is not None
            notify(
                f"[{part_name}] Generating chroma-keyed {resolved_layout} {part_name} sheet "
                f"conditioned on base/albedo.png...",
                base_pct + 2,
            )
            raw_bytes = provider.generate_conditioned(
                ref_png=base_albedo_bytes,
                prompt=part_prompts[part_name],
                aspect=resolved_aspect,
                image_size=resolved_size,
                thinking_level=preset.thinking_level,
            )
            raw_albedo_path = part_dir / "albedo_raw.png"
            raw_albedo_path.write_bytes(raw_bytes)

            clean_bytes = strip_chroma_magenta(raw_bytes, preserve_existing_alpha=True)
            albedo_path = part_dir / "albedo.png"
            albedo_path.write_bytes(clean_bytes)

            if gen_normal or gen_depth:
                notify(
                    f"[{part_name}] Generating pixel-aligned Normal & Depth passes...",
                    base_pct + pct_per_part // 3,
                )
            normal_path, depth_path = _generate_normal_depth(
                provider=provider,
                ref_bytes=clean_bytes,
                part_dir=part_dir,
                aspect=resolved_aspect,
                image_size=resolved_size,
                thinking_level=preset.thinking_level,
                normal_prompt=normal_prompt,
                depth_prompt=depth_prompt,
            )

            notify(
                f"[{part_name}] Reconstructing calibrated {part_name} mesh in C++20 ({resolved_grid}^3)...",
                base_pct + (2 * pct_per_part) // 3,
            )
            part_sdf_offset = -0.005 if part_name == "outfit" else (-0.003 if part_name == "hair" else 0.0)
            # In Top-Down view, the stripped #FF00FF head sits directly above the torso/cape/skirt,
            # creating a vertical hole in the outfit silhouette. Skipping top+bottom on outfit keeps 4-view horizontal closure intact.
            part_skip_views = "top,bottom" if (part_name == "outfit" and resolved_layout == "6view") else effective_skip_views
            part_carve = (
                (0.15 if part_name == "outfit" else 0.20)
                if depth_carve is None
                else resolved_carve
            )
            recon = reconstruct_mesh(
                albedo=albedo_path,
                normal=normal_path,
                depth=depth_path,
                out_prefix=part_dir / "asset",
                grid=resolved_grid,
                depth_carve=part_carve,
                layout=resolved_layout,
                calib_ref=base_albedo_path,
                skip_views=part_skip_views,
                sdf_offset=part_sdf_offset,
                json_output=True,
            )

        glb_file = Path(recon["glb"])
        obj_file = Path(recon["obj"])
        part_albedos[part_name] = albedo_path
        part_glbs.append((part_name, glb_file))
        if obj_file.is_file():
            part_objs.append((part_name, obj_file))

        part_results[part_name] = {
            "albedo": str(albedo_path),
            "albedo_raw": str(raw_albedo_path) if raw_albedo_path else None,
            "normal": str(normal_path) if normal_path else None,
            "depth": str(depth_path) if depth_path else None,
            "glb": str(glb_file),
            "obj": str(obj_file) if obj_file.is_file() else None,
            "elapsed_sec": recon["elapsed_sec"],
            "metrics": recon["metrics"],
        }

    # Assemble all generated parts into a single multi-node GLB and grouped OBJ
    notify(f"Assembling {num_parts} modular character part(s) into multi-node GLB & OBJ...", 92)
    merged_glb_path = out_path / "asset.glb"
    merge_glb_info = merge_glbs(part_glbs, merged_glb_path)

    merged_obj_path = out_path / "asset.obj"
    merge_obj_info: Optional[Dict[str, Any]] = None
    if part_objs:
        merge_obj_info = merge_objs(part_objs, merged_obj_path)

    # Create top-level composite albedo preview & copy base normal/depth previews
    top_albedo_path = _compose_preview_albedo(part_albedos, out_path / "albedo.png")
    top_normal_path: Optional[Path] = None
    top_depth_path: Optional[Path] = None
    if base_normal_path and base_normal_path.is_file():
        top_normal_path = out_path / "normal.png"
        shutil.copy2(base_normal_path, top_normal_path)
    if base_depth_path and base_depth_path.is_file():
        top_depth_path = out_path / "depth.png"
        shutil.copy2(base_depth_path, top_depth_path)

    elapsed = round(time.perf_counter() - t0, 2)
    notify(f"Modular character ready in {elapsed}s!", 100)

    meta = {
        "mode": "character",
        "subject": subject,
        "preset": preset.name,
        "provider": provider.name,
        "model": resolved_model,
        "layout": resolved_layout,
        "image_size": resolved_size,
        "grid_res": resolved_grid,
        "depth_carve": resolved_carve,
        "skip_views": effective_skip_views,
        "parts": list(normalized_parts),
        "part_details": part_results,
        "merge": merge_glb_info,
        "est_cost_usd": est_cost_usd,
        "elapsed_sec": elapsed,
    }
    (out_path / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "ok": True,
        "dry_run": False,
        "mode": "character",
        "subject": subject,
        "preset": preset.name,
        "provider": provider.name,
        "model": resolved_model,
        "parts": list(normalized_parts),
        "layout": resolved_layout,
        "image_size": resolved_size,
        "grid_res": resolved_grid,
        "depth_carve": resolved_carve,
        "skip_views": effective_skip_views,
        "api_calls": api_calls,
        "est_cost_usd": est_cost_usd,
        "est_cost_label": est_cost_label,
        "out_dir": str(out_path),
        "albedo": str(top_albedo_path),
        "normal": str(top_normal_path) if top_normal_path else None,
        "depth": str(top_depth_path) if top_depth_path else None,
        "glb": str(merged_glb_path),
        "obj": str(merged_obj_path) if merge_obj_info else None,
        "merge": merge_glb_info,
        "merge_obj": merge_obj_info,
        "part_details": part_results,
        "elapsed_sec": elapsed,
    }


# Re-export parametric C++20 character & garment auto-fit APIs so `banana2mesh.character`
# unifies both modular AI character generation and zero-dep parametric character sculpting
# without submodule-shadowing conflicts.
from banana2mesh.character_param import (  # noqa: E402,F401
    BodyParams,
    HAIR_STYLE_MAP,
    HAND_POSE_MAP,
    OUTFIT_SET_MAP,
    WING_STYLE_MAP,
    apply_transferred_face_normals,
    auto_fit_garment,
    build_character,
    build_part,
    build_rig_profile,
    list_presets,
)
