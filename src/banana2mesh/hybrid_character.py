"""2-Pass Hybrid Parametric Character + Nano Banana 3 Studio Pipeline.

Combines:
  1. Zero-cost C++20 parametric character anatomy (`BodyParams`, 5-finger hands, 8 hair styles,
     7 auto-fitted outfits with guaranteed >=12mm clearance, 5 wing presets, `rig_profile.json`).
  2. Pixel-locked `4view_horiz` (2x2 Front/Right/Back/Left) semantic-clay guide conditioning
     for full-body 4K Albedo + Normal projection (zero Surface Nets voxelization loss!).
  3. Dedicated `4view_head` (2x2 Front / +32deg / -32deg / Back) super-resolution portrait pass
     overlaid directly onto a dedicated 2K `head` UV atlas with transferred ellipsoid face normals.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

from banana2mesh.character_param import (
    BodyParams,
    apply_transferred_face_normals,
    build_character,
)
from banana2mesh.hybrid import (
    GuideCalibration,
    OrthoViewSpec,
    _compute_calibration,
    _rasterize_view_gbuffer,
    build_guided_normal_prompt,
    project_multiview_to_mesh,
    render_ortho_guides,
)
from banana2mesh.mesh_toolkit.glb_io import SceneModel, save_mesh
from banana2mesh.mesh_toolkit.render_ops import _sample_tex_bilinear
from banana2mesh.presets import DEFAULT_PRESET, get_preset
from banana2mesh.providers import DEFAULT_PROVIDER, PROVIDER_REGISTRY, get_provider

# Subtle semantic matte clay tints so Nano Banana 3 sees exact hairline, collar, armor & skin boundaries
_SEMANTIC_CLAY_RGB: Dict[str, Tuple[float, float, float]] = {
    "head": (0.90, 0.84, 0.80),
    "body": (0.89, 0.83, 0.79),
    "hair": (0.72, 0.74, 0.82),
    "outfit": (0.82, 0.81, 0.83),
    "outfit_metal": (0.86, 0.80, 0.70),
    "wings": (0.91, 0.92, 0.94),
}


def _render_calibrated_sheet(
    scene: SceneModel,
    calibration: GuideCalibration,
    part_indices: Sequence[int],
    *,
    use_textures: bool = False,
    semantic_clay: bool = True,
) -> np.ndarray:
    """Render an RGBA orthographic sheet strictly matching `calibration` (0.00px registration error)."""
    tw, th = calibration.tile_w, calibration.tile_h
    sheet = np.zeros((calibration.rows * th, calibration.cols * tw, 4), dtype=np.uint8)

    for spec in calibration.view_specs:
        right = np.asarray(spec.right, dtype=np.float32)
        up = np.asarray(spec.up, dtype=np.float32)
        toward = np.asarray(spec.toward, dtype=np.float32)

        l_key = right * 0.35 + up * 0.55 + toward * 0.76
        l_key /= np.linalg.norm(l_key)
        l_fill = -right * 0.45 + up * 0.25 + toward * 0.85
        l_fill /= np.linalg.norm(l_fill)

        zbuf = np.full((th, tw), -1e30, dtype=np.float32)
        tile = np.zeros((th, tw, 4), dtype=np.uint8)

        for pi in part_indices:
            part = scene.parts[pi]
            if len(part.V) == 0 or len(part.F) == 0:
                continue
            part.ensure_normals()
            V = part.V.astype(np.float32, copy=False)
            N = part.N
            assert N is not None
            F = part.F
            UV = part.UV
            mat = part.material

            alb_tex = None
            if use_textures and mat.albedo_png is not None and UV is not None:
                rgb = mat.get_albedo_rgb()
                if rgb is not None:
                    alb_tex = rgb.astype(np.float32) / 255.0

            if semantic_clay and not use_textures:
                base_col = np.asarray(_SEMANTIC_CLAY_RGB.get(part.name.lower(), (0.84, 0.82, 0.80)), dtype=np.float32)
            else:
                base_col = np.asarray(mat.base_color_factor[:3], dtype=np.float32)

            p0, p1, p2 = F[:, 0], F[:, 1], F[:, 2]
            face_n = np.cross(V[p1] - V[p0], V[p2] - V[p0])
            dots = face_n @ toward
            vis = (np.abs(dots) > 1e-10) if mat.double_sided else (dots > -1e-7)
            if not np.any(vis):
                continue
            p0, p1, p2 = p0[vis], p1[vis], p2[vis]
            flip = (dots[vis] < 0.0) if mat.double_sided else None

            u_all, v_all, z_all = calibration.project_points(V, spec)
            u0, v0, z0 = u_all[p0], v_all[p0], z_all[p0]
            u1, v1, z1 = u_all[p1], v_all[p1], z_all[p1]
            u2, v2, z2 = u_all[p2], v_all[p2], z_all[p2]

            in_view = (
                (np.maximum(np.maximum(u0, u1), u2) >= -0.5)
                & (np.minimum(np.minimum(u0, u1), u2) <= tw - 0.5)
                & (np.maximum(np.maximum(v0, v1), v2) >= -0.5)
                & (np.minimum(np.minimum(v0, v1), v2) <= th - 0.5)
            )
            if not np.any(in_view):
                continue
            p0, p1, p2 = p0[in_view], p1[in_view], p2[in_view]
            u0, v0, z0 = u0[in_view], v0[in_view], z0[in_view]
            u1, v1, z1 = u1[in_view], v1[in_view], z1[in_view]
            u2, v2, z2 = u2[in_view], v2[in_view], z2[in_view]
            if flip is not None:
                flip = flip[in_view]

            max_span = np.maximum(
                np.maximum(np.abs(u1 - u0), np.abs(u2 - u0)),
                np.maximum(np.abs(v1 - v0), np.abs(v2 - v0)),
            )

            def _splat(
                uu: np.ndarray,
                vv: np.ndarray,
                zz: np.ndarray,
                a: Any,
                b: Any,
                c: Any,
                pa: np.ndarray,
                pb: np.ndarray,
                pc: np.ndarray,
                fl: Optional[np.ndarray],
            ) -> None:
                order = np.argsort(zz)
                uu, vv, zz = uu[order], vv[order], zz[order]
                pa, pb, pc = pa[order], pb[order], pc[order]
                if isinstance(a, np.ndarray):
                    a, b, c = a[order], b[order], c[order]
                if fl is not None:
                    fl = fl[order]

                front = zz > zbuf[vv, uu]
                if not np.any(front):
                    return
                uu, vv, zz = uu[front], vv[front], zz[front]
                pa, pb, pc = pa[front], pb[front], pc[front]
                if isinstance(a, np.ndarray):
                    aw, bw, cw = a[front][:, None], b[front][:, None], c[front][:, None]
                else:
                    aw, bw, cw = a, b, c
                if fl is not None:
                    fl = fl[front]

                nv = aw * N[pa] + bw * N[pb] + cw * N[pc]
                nv /= np.maximum(np.linalg.norm(nv, axis=1, keepdims=True), 1e-6)
                if fl is not None and np.any(fl):
                    nv[fl] = -nv[fl]

                if alb_tex is not None and UV is not None:
                    tuv = aw * UV[pa] + bw * UV[pb] + cw * UV[pc]
                    col = _sample_tex_bilinear(alb_tex, tuv[:, 0], tuv[:, 1])
                    # Keep textured guide near-unlit (very gentle 12% form cue) so colors stay faithful!
                    ndv = np.maximum(0.0, nv @ toward)[:, None]
                    rgb_out = np.clip(col * (0.92 + 0.08 * ndv), 0.0, 1.0)
                else:
                    nd1 = np.maximum(0.0, nv @ l_key)[:, None]
                    nd2 = np.maximum(0.0, nv @ l_fill)[:, None]
                    ndv = np.maximum(0.0, nv @ toward)[:, None]
                    shade = np.clip(0.38 + 0.40 * nd1 + 0.14 * nd2 + 0.08 * ndv, 0.25, 0.98)
                    rgb_out = np.clip(base_col[None, :] * shade, 0.0, 1.0)

                zbuf[vv, uu] = zz
                tile[vv, uu, :3] = np.clip(np.rint(rgb_out * 255.0), 0, 255).astype(np.uint8)
                tile[vv, uu, 3] = 255

            # Fast barycentric pass for small/medium tris (span <= 22px)
            small = max_span <= 22.0
            if np.any(small):
                sp0, sp1, sp2 = p0[small], p1[small], p2[small]
                su0, sv0, sz0 = u0[small], v0[small], z0[small]
                su1, sv1, sz1 = u1[small], v1[small], z1[small]
                su2, sv2, sz2 = u2[small], v2[small], z2[small]
                sfl = flip[small] if flip is not None else None
                k = int(np.clip(np.ceil(float(max_span[small].max()) * 1.5), 3, 34))
                for i in range(k + 1):
                    ai = i / k
                    for j in range(k + 1 - i):
                        bj = j / k
                        ck = 1.0 - ai - bj
                        uu = (ai * su0 + bj * su1 + ck * su2).astype(np.int32)
                        vv = (ai * sv0 + bj * sv1 + ck * sv2).astype(np.int32)
                        ok = (uu >= 0) & (uu < tw) & (vv >= 0) & (vv < th)
                        if not np.any(ok):
                            continue
                        zz = ai * sz0[ok] + bj * sz1[ok] + ck * sz2[ok]
                        _splat(uu[ok], vv[ok], zz, ai, bj, ck, sp0[ok], sp1[ok], sp2[ok], sfl[ok] if sfl is not None else None)

            # Exact pixel-bbox rasterizer for large tris (span > 22px)
            large_ids = np.nonzero(~small)[0]
            for ti in large_ids.tolist():
                x0_f, y0_f, z0_f = float(u0[ti]), float(v0[ti]), float(z0[ti])
                x1_f, y1_f, z1_f = float(u1[ti]), float(v1[ti]), float(z1[ti])
                x2_f, y2_f, z2_f = float(u2[ti]), float(v2[ti]), float(z2[ti])
                bx0 = max(0, int(np.floor(min(x0_f, x1_f, x2_f))))
                bx1 = min(tw - 1, int(np.ceil(max(x0_f, x1_f, x2_f))))
                by0 = max(0, int(np.floor(min(y0_f, y1_f, y2_f))))
                by1 = min(th - 1, int(np.ceil(max(y0_f, y1_f, y2_f))))
                if bx1 < bx0 or by1 < by0:
                    continue
                denom = (y1_f - y2_f) * (x0_f - x2_f) + (x2_f - x1_f) * (y0_f - y2_f)
                if abs(denom) < 1e-8:
                    continue
                gx, gy = np.meshgrid(
                    np.arange(bx0, bx1 + 1, dtype=np.float32),
                    np.arange(by0, by1 + 1, dtype=np.float32),
                )
                gx = gx.reshape(-1)
                gy = gy.reshape(-1)
                ab = ((y1_f - y2_f) * (gx - x2_f) + (x2_f - x1_f) * (gy - y2_f)) / denom
                bb = ((y2_f - y0_f) * (gx - x2_f) + (x0_f - x2_f) * (gy - y2_f)) / denom
                cb = 1.0 - ab - bb
                inside = (ab >= -1e-4) & (bb >= -1e-4) & (cb >= -1e-4)
                if not np.any(inside):
                    continue
                ai = np.clip(ab[inside], 0.0, 1.0)
                bi = np.clip(bb[inside], 0.0, 1.0)
                ci = np.clip(cb[inside], 0.0, 1.0)
                uu = gx[inside].astype(np.int32)
                vv = gy[inside].astype(np.int32)
                zz = (ai * z0_f + bi * z1_f + ci * z2_f).astype(np.float32)
                n_in = len(uu)
                fl_arr = np.full(n_in, bool(flip[ti]), dtype=bool) if flip is not None else None
                _splat(
                    uu, vv, zz, ai, bi, ci,
                    np.full(n_in, int(p0[ti]), dtype=np.int32),
                    np.full(n_in, int(p1[ti]), dtype=np.int32),
                    np.full(n_in, int(p2[ti]), dtype=np.int32),
                    fl_arr,
                )

        x0, y0 = spec.qx * tw, spec.qy * th
        sheet[y0 : y0 + th, x0 : x0 + tw] = tile

    return sheet


def build_hybrid_character_body_prompt(subject: str) -> str:
    """Pixel-locked 2x2 Front/Right/Back/Left character PBR albedo conditioning prompt."""
    return (
        f"Paint this EXACT 2x2 orthographic 3D character clay turnaround sheet into a rich, studio-grade unlit PBR Albedo texture sheet of: {subject.strip()}.\n\n"
        "STRICT PIXEL-LOCKED SILHOUETTE & GRID RULES:\n"
        "- The 2x2 grid tiles are: Top-Left = FRONT (+Z), Top-Right = RIGHT (+X), Bottom-Left = BACK (-Z), Bottom-Right = LEFT (-X).\n"
        "- Preserve the EXACT pixel silhouette, body proportions, hairstyle silhouette, armor/clothing edges, hands, boots, and tile positions of the input 3D clay model.\n"
        "- Do NOT move, resize, widen, add wings/weapons, or alter ANY silhouette edge by even 1 pixel.\n"
        "- Keep the background 100% transparent outside the exact input silhouette.\n\n"
        "UNLIT GAME-READY PBR ALBEDO STYLE (Honkai / Genshin / Wuthering Waves AAA 3D figure quality):\n"
        "- Respect the distinct material zones shown by the subtle clay tints: smooth porcelain/anime skin on face/neck/hands/legs, expressive crisp anime eyes & delicate lips on the front face, silky layered strands on the hair, richly patterned fabric embroidery/trim on the garment, and finely engraved metallic gold/silver/steel trim on armor plates/gauntlets/tiara.\n"
        "- STRICTLY FLAT, EVEN, DIFFUSE UNLIT ALBEDO LIGHTING across all 4 views: NO cast shadows, NO directional side-to-side skin darkening, NO harsh white specular blobs, NO 2D black anime ink outlines or contour lines.\n"
        "- Maintain 100% identical skin tone, hair color, eye color, and outfit colors across Front, Right, Back, and Left views."
    )


def build_hybrid_character_head_prompt(subject: str) -> str:
    """Pixel-locked 2x2 Head/Bust Portrait super-resolution refinement prompt."""
    return (
        f"Super-resolve and refine this EXACT 2x2 orthographic 3D character head & shoulders portrait sheet of: {subject.strip()}.\n\n"
        "STRICT PIXEL-LOCKED REGISTRATION RULES:\n"
        "- The 2x2 grid tiles are: Top-Left = FRONT (+Z), Top-Right = FRONT-RIGHT 3/4 (+32 deg), Bottom-Left = FRONT-LEFT 3/4 (-32 deg), Bottom-Right = BACK (-Z).\n"
        "- Preserve the EXACT pixel silhouette, head/jaw/chin/ear shape, hair bangs/locks, collar/shoulder geometry, and EXACT color palette (skin tone, hair color, eye color, tiara/armor colors) from the input image without shifting ANY edge by even 1 pixel.\n"
        "- Keep the background 100% transparent outside the exact input silhouette.\n\n"
        "ULTRA-CRISP 4K ANIME 3D FACE & HAIR REFINEMENT:\n"
        "- Repaint the face with razor-sharp AAA stylized 3D game texture detail (Honkai / Wuthering Waves quality): crystal-clear anime irises with layered gradients, crisp pupils, clean catchlights, fine upper/lower eyelashes, refined eyebrows, delicate nose bridge shading, soft rose lips, subtle cheek blush, and silky smooth uniform skin tone.\n"
        "- Refine individual hair strands, soft sheen gradients, and intricate filigree engravings on the tiara/collar.\n"
        "- STRICTLY FLAT, EVEN, DIFFUSE UNLIT PBR ALBEDO LIGHTING: NO 2D black ink outlines around chin/cheeks/nose, NO heavy cast shadows, NO perspective change."
    )


def run_hybrid_character_generation(
    subject: str,
    out_dir: Path | str,
    *,
    body_params: Optional[BodyParams] = None,
    hair: Optional[Union[str, int]] = "braided_long",
    outfit: Optional[Union[str, int]] = "valkyrie_armor",
    wings: Optional[Union[str, int]] = None,
    bare_feet: bool = False,
    hand_pose: str = "relaxed",
    include_cape: bool = True,
    include_metal: bool = True,
    include_crown: bool = False,
    a_pose_deg: float = 26.0,
    clearance_mm: float = 12.0,
    preset_name: str = "ultra-4k",
    provider_name: str = DEFAULT_PROVIDER,
    model: Optional[str] = None,
    image_size: Optional[str] = None,
    tex_size: int = 2048,
    head_closeup: bool = True,
    face_normal_blend: float = 0.82,
    dry_run: bool = False,
    quiet: bool = False,
    progress_cb: Optional[Callable[[str, int], None]] = None,
) -> Dict[str, Any]:
    """Generate a studio-grade Hybrid Parametric + 4K Nano Banana 3 Character.

    Pipeline:
      1. Parametric C++20 character assembly (`separate_head=True`, wide A-pose `a_pose_deg=26`,
         guaranteed `>= 12mm` SpatialBodyGrid garment AutoFit, exact `rig_profile.json`).
      2. Render pixel-locked `4view_horiz` (2x2 Front/Right/Back/Left) semantic-clay guide.
      3. Nano Banana 3 full-body Albedo + Normal passes (parallel, pixel-locked).
      4. Project full-body 4K Albedo + Tangent-Space Normal onto clean non-overlapping UVs
         for `head`, `body`, `hair`, `outfit`, `outfit_metal`.
      5. (Optional, default ON) Render tight `4view_head` portrait guide from the Pass-1 textured
         head+shoulders -> Nano Banana 3 super-resolution portrait pass -> overlay onto `head`
         2K UV atlas + re-apply transferred smooth-ellipsoid face normals.
    """
    preset = get_preset(preset_name)
    resolved_size = image_size or preset.image_size
    gen_normal = preset.generate_normal
    prov_key = provider_name.strip().lower()
    provider_cls = PROVIDER_REGISTRY.get(prov_key)
    if provider_cls is None:
        raise ValueError(f"Unknown provider '{provider_name}'. Available: {', '.join(PROVIDER_REGISTRY.keys())}")
    resolved_model = model or provider_cls.default_model

    # Cost estimate: 1 full-body albedo + (1 normal if enabled) + (1 head portrait if enabled)
    api_calls = 0 if prov_key == "local" else (1 + int(gen_normal) + int(head_closeup))
    per_call = preset.est_cost_usd / max(preset.api_calls, 1)
    est_cost = round(per_call * api_calls, 3)

    out_path = Path(out_dir)
    plan: Dict[str, Any] = {
        "ok": True,
        "dry_run": dry_run,
        "mode": "hybrid_character",
        "subject": subject,
        "preset": preset.name,
        "provider": prov_key,
        "model": resolved_model,
        "image_size": resolved_size,
        "tex_size": int(tex_size),
        "hair": hair,
        "outfit": outfit,
        "wings": wings,
        "a_pose_deg": float(a_pose_deg),
        "head_closeup": bool(head_closeup),
        "generate_normal": bool(gen_normal),
        "api_calls": api_calls,
        "est_cost_usd": est_cost,
        "est_cost_label": f"${est_cost:.3f} / character",
        "out_dir": str(out_path),
    }
    if dry_run:
        return plan

    def notify(msg: str, pct: int) -> None:
        if progress_cb:
            progress_cb(msg, pct)
        if not quiet:
            print(f"[{pct:3d}%] {msg}", file=sys.stderr, flush=True)

    t0 = time.perf_counter()
    out_path.mkdir(parents=True, exist_ok=True)
    guides_body_dir = out_path / "guides_body"
    guides_body_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build clean parametric character (keep wings detached during body framing so face/body get max 4K resolution!)
    notify("Building parametric C++20 character + SpatialBodyGrid AutoFit...", 5)
    bp = body_params or BodyParams.female_anime()
    scene, rig = build_character(
        bp,
        hair=hair,
        outfit=outfit,
        wings=wings,
        bare_feet=bare_feet,
        hand_pose=hand_pose,
        auto_fit=True,
        clearance_mm=clearance_mm,
        include_cape=include_cape,
        include_metal=include_metal,
        include_crown=include_crown,
        a_pose_deg=a_pose_deg,
        separate_head=True,
    )

    main_indices = [i for i, p in enumerate(scene.parts) if p.name.lower() != "wings"]
    wing_indices = [i for i, p in enumerate(scene.parts) if p.name.lower() == "wings"]
    main_scene = SceneModel(parts=[scene.parts[i] for i in main_indices])

    # 2. Render 4view_horiz semantic-clay full-body guide (2x2 Front/Right/Back/Left, 0 wasted Top/Bottom!)
    notify("Rendering 4view_horiz semantic-clay orthographic guide...", 15)
    body_calib = _compute_calibration(
        main_scene,
        list(range(len(main_scene.parts))),
        layout="4view_horiz",
        tile_res=768,
        fill_ratio=0.92,
    )
    body_clay = _render_calibrated_sheet(
        main_scene,
        body_calib,
        list(range(len(main_scene.parts))),
        use_textures=False,
        semantic_clay=True,
    )
    body_clay_path = guides_body_dir / "guide_clay.png"
    Image.fromarray(body_clay, mode="RGBA").save(body_clay_path)
    (guides_body_dir / "guide_calibration.json").write_text(
        json.dumps(body_calib.to_dict(), indent=2), encoding="utf-8"
    )
    body_clay_bytes = body_clay_path.read_bytes()

    # 3. Call Nano Banana 3 for Pass 1 (Full-Body Albedo + optional Normal)
    provider_kwargs: Dict[str, Any] = {}
    if model:
        provider_kwargs["model"] = model
    provider = get_provider(prov_key, **provider_kwargs)

    body_prompt = build_hybrid_character_body_prompt(subject)
    notify(f"Generating pixel-locked 4view_horiz Albedo ({resolved_size}) via {provider.name}...", 28)
    body_albedo_bytes = provider.generate_conditioned(
        ref_png=body_clay_bytes,
        prompt=body_prompt,
        aspect="1:1",
        image_size=resolved_size,
        thinking_level=preset.thinking_level,
    )
    body_albedo_path = out_path / "albedo.png"
    body_albedo_path.write_bytes(body_albedo_bytes)

    body_normal_path: Optional[Path] = None
    if gen_normal:
        notify(f"Generating pixel-locked 4view_horiz Normal map ({resolved_size})...", 48)
        nrm_prompt = build_guided_normal_prompt(layout="4view")
        body_normal_bytes = provider.generate_conditioned(
            ref_png=body_albedo_bytes,
            prompt=nrm_prompt,
            aspect="1:1",
            image_size=resolved_size,
            thinking_level=preset.thinking_level,
        )
        body_normal_path = out_path / "normal.png"
        body_normal_path.write_bytes(body_normal_bytes)

    # 4. Project Pass 1 onto all main parts (clean auto-unwrapped 2K UVs per part!)
    notify(f"Projecting full-body Albedo + Normal onto parametric UVs ({tex_size}px)...", 62)
    proj_body = project_multiview_to_mesh(
        main_scene,
        body_calib,
        albedo_sheet=body_albedo_path,
        normal_sheet=body_normal_path,
        tex_size=int(tex_size),
        unwrap_if_missing=True,
        force_unwrap=True,
        angle_power=4.0,
        rim_erode_px=2,
        occluder_margin_px=3,
    )

    # 5. Pass 2: Dedicated 4K Head & Face Portrait Super-Resolution Overlay!
    head_albedo_path: Optional[Path] = None
    proj_head: Optional[Dict[str, Any]] = None
    head_idx = next((i for i, p in enumerate(main_scene.parts) if p.name.lower() == "head"), None)

    if head_closeup and head_idx is not None:
        notify("Rendering tight 4view_head textured portrait guide...", 74)
        guides_head_dir = out_path / "guides_head"
        guides_head_dir.mkdir(parents=True, exist_ok=True)

        head_v = main_scene.parts[head_idx].V
        h_min = head_v.min(axis=0).astype(np.float64)
        h_max = head_v.max(axis=0).astype(np.float64)
        h_ctr = 0.5 * (h_min + h_max)
        h_half = 0.5 * (h_max - h_min)
        # Generous portrait framing: capture full head, crown/tiara, hair bangs, ears, neck & upper collar
        pad_r = float(np.max(h_half)) * 1.65
        focus_min = (float(h_ctr[0] - pad_r), float(h_ctr[1] - pad_r * 1.15), float(h_ctr[2] - pad_r))
        focus_max = (float(h_ctr[0] + pad_r), float(h_ctr[1] + pad_r * 1.05), float(h_ctr[2] + pad_r))

        head_calib = _compute_calibration(
            main_scene,
            list(range(len(main_scene.parts))),
            layout="4view_head",
            tile_res=768,
            fill_ratio=0.90,
            focus_bbox=(focus_min, focus_max),
        )
        head_guide = _render_calibrated_sheet(
            main_scene,
            head_calib,
            list(range(len(main_scene.parts))),
            use_textures=True,
            semantic_clay=False,
        )
        head_guide_path = guides_head_dir / "guide_head_textured.png"
        Image.fromarray(head_guide, mode="RGBA").save(head_guide_path)
        (guides_head_dir / "guide_calibration.json").write_text(
            json.dumps(head_calib.to_dict(), indent=2), encoding="utf-8"
        )

        notify(f"Super-resolving 4view_head anime portrait ({resolved_size}) via {provider.name}...", 82)
        head_prompt = build_hybrid_character_head_prompt(subject)
        head_albedo_bytes = provider.generate_conditioned(
            ref_png=head_guide_path.read_bytes(),
            prompt=head_prompt,
            aspect="1:1",
            image_size=resolved_size,
            thinking_level=preset.thinking_level,
        )
        head_albedo_path = out_path / "head_albedo.png"
        head_albedo_path.write_bytes(head_albedo_bytes)

        notify("Overlaying 4K portrait onto head/hair/tiara UV atlases + transferred face normals...", 92)
        # Full clean Pass-2 projection onto `head` (100% inside portrait frustum; harmonic inpaint
        # cleanly fills under-bangs skin with zero Pass-1 hair bleed), then overlay onto `hair` & `outfit_metal`.
        proj_head = project_multiview_to_mesh(
            main_scene,
            head_calib,
            albedo_sheet=head_albedo_path,
            normal_sheet=None,
            tex_size=int(tex_size),
            part_filter="head",
            angle_power=6.0,
            rim_erode_px=2,
            occluder_margin_px=5,
            overlay_existing=False,
        )
        portrait_overlay_targets = ",".join(
            p.name for p in main_scene.parts if p.name.lower() in ("hair", "outfit_metal")
        )
        if portrait_overlay_targets:
            proj_overlay = project_multiview_to_mesh(
                main_scene,
                head_calib,
                albedo_sheet=head_albedo_path,
                normal_sheet=None,
                tex_size=int(tex_size),
                part_filter=portrait_overlay_targets,
                angle_power=6.0,
                rim_erode_px=2,
                occluder_margin_px=3,
                overlay_existing=True,
            )
            proj_head["parts"].extend(proj_overlay.get("parts", []))

    # 6. Restore silky Honkai/WW transferred ellipsoid face normals on `head` & tune PBR material factors
    if head_idx is not None:
        head_part = main_scene.parts[head_idx]
        # Use pure transferred smooth-ellipsoid vertex normals on stylized anime skin (zero cheek/chin normal-map smudges)
        head_part.material.normal_png = None
        head_part.material._normal_rgb = None
        head_part = apply_transferred_face_normals(head_part, blend=float(max(face_normal_blend, 0.88)))
        head_part.material.metallic_factor = 0.0
        head_part.material.roughness_factor = 0.56
        main_scene.parts[head_idx] = head_part

    for p in main_scene.parts:
        low = p.name.lower()
        if low == "body":
            p.material.metallic_factor = 0.0
            p.material.roughness_factor = 0.56
            p.material.normal_scale = 0.45
        elif low == "hair":
            p.material.metallic_factor = 0.08
            p.material.roughness_factor = 0.36
            p.material.normal_scale = 0.85
        elif low == "outfit":
            p.material.metallic_factor = 0.04
            p.material.roughness_factor = 0.60
            p.material.normal_scale = 0.90
        elif low == "outfit_metal":
            p.material.metallic_factor = 0.78
            p.material.roughness_factor = 0.26
            p.material.normal_scale = 1.0

    # Re-attach optional wings cleanly
    final_parts = list(main_scene.parts) + [scene.parts[i] for i in wing_indices]
    final_scene = SceneModel(parts=final_parts)

    glb_path = out_path / "asset.glb"
    obj_path = out_path / "asset.obj"
    rig_path = out_path / "rig_profile.json"
    glb_info = save_mesh(final_scene, glb_path)
    obj_info = save_mesh(final_scene, obj_path)
    rig_path.write_text(json.dumps(rig, indent=2), encoding="utf-8")

    elapsed = round(time.perf_counter() - t0, 2)
    notify(f"Hybrid character complete in {elapsed}s!", 100)

    meta = {
        "mode": "hybrid_character",
        "subject": subject,
        "preset": preset.name,
        "provider": provider.name,
        "model": resolved_model,
        "image_size": resolved_size,
        "tex_size": int(tex_size),
        "hair": hair,
        "outfit": outfit,
        "wings": wings,
        "a_pose_deg": float(a_pose_deg),
        "head_closeup": bool(head_closeup),
        "api_calls": api_calls,
        "est_cost_usd": est_cost,
        "elapsed_sec": elapsed,
    }
    (out_path / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "ok": True,
        "dry_run": False,
        "mode": "hybrid_character",
        "subject": subject,
        "preset": preset.name,
        "provider": provider.name,
        "model": resolved_model,
        "image_size": resolved_size,
        "tex_size": int(tex_size),
        "api_calls": api_calls,
        "est_cost_usd": est_cost,
        "out_dir": str(out_path),
        "glb": str(glb_path),
        "obj": str(obj_path),
        "rig_profile": str(rig_path),
        "albedo": str(body_albedo_path),
        "normal": str(body_normal_path) if body_normal_path else None,
        "head_albedo": str(head_albedo_path) if head_albedo_path else None,
        "autofit": rig.get("autofit"),
        "projection_body": proj_body,
        "projection_head": proj_head,
        "glb_export": glb_info,
        "obj_export": obj_info,
        "elapsed_sec": elapsed,
    }
