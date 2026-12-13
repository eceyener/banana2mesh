"""Pure-CPU PBR/Clay/Normals/Wireframe glTF renderer with auto-focus closeups & 3D coordinate rulers."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from banana2mesh.mesh_toolkit.glb_io import SceneModel


def _sample_tex_bilinear(tex: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w, _ = tex.shape
    fx = np.clip(u * (w - 1), 0.0, w - 1.001)
    fy = np.clip(v * (h - 1), 0.0, h - 1.001)
    x0 = fx.astype(np.int32)
    y0 = fy.astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    dx = (fx - x0)[:, None]
    dy = (fy - y0)[:, None]
    c00 = tex[y0, x0]
    c10 = tex[y0, x1]
    c01 = tex[y1, x0]
    c11 = tex[y1, x1]
    return (c00 * (1.0 - dx) + c10 * dx) * (1.0 - dy) + (c01 * (1.0 - dx) + c11 * dx) * dy


def _camera_basis(az_deg: float, el_deg: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    az = np.radians(az_deg)
    el = np.radians(el_deg)
    fwd = np.array([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)], dtype=np.float32)
    right = np.array([np.cos(az), 0.0, -np.sin(az)], dtype=np.float32)
    up = np.cross(fwd, right).astype(np.float32)
    up /= max(float(np.linalg.norm(up)), 1e-8)
    return right, up, fwd


from collections import OrderedDict
import hashlib

_TEX_CACHE: "OrderedDict[bytes, np.ndarray]" = OrderedDict()
_TEX_CACHE_MAX = 16


def _decode_cached_tex(png_bytes: bytes, loader: Any) -> Optional[np.ndarray]:
    key = hashlib.blake2b(png_bytes, digest_size=12).digest()
    hit = _TEX_CACHE.get(key)
    if hit is not None:
        _TEX_CACHE.move_to_end(key)
        return hit
    rgb = loader()
    if rgb is None:
        return None
    arr = rgb.astype(np.float32) / 255.0
    _TEX_CACHE[key] = arr
    while len(_TEX_CACHE) > _TEX_CACHE_MAX:
        _TEX_CACHE.popitem(last=False)
    return arr


def _render_single_view(
    scene: SceneModel,
    part_indices: Sequence[int],
    *,
    az_deg: float,
    el_deg: float,
    center: np.ndarray,
    scale: float,
    res: int = 512,
    shade: str = "pbr",
    bg_rgb: Tuple[int, int, int] = (24, 24, 28),
    label: Optional[str] = None,
    annotate: bool = False,
) -> np.ndarray:
    """Render one orthographic panel of selected parts into an (res, res, 3) uint8 array."""
    right, up, fwd = _camera_basis(az_deg, el_deg)

    L1 = right * 0.45 + up * 0.65 + fwd * 0.60
    L1 /= np.linalg.norm(L1)
    L2 = -right * 0.55 + up * 0.25 - fwd * 0.35
    L2 /= np.linalg.norm(L2)
    H1 = L1 + fwd
    H1 /= np.linalg.norm(H1)

    img = np.full((res, res, 3), bg_rgb, dtype=np.uint8)
    zbuf = np.full((res, res), -1e9, dtype=np.float32)
    shade_low = shade.lower()

    # Render opaque parts first, translucent BLEND parts (e.g. slash trails) last!
    opaque_idx = [
        pi for pi in part_indices
        if scene.parts[pi].material.alpha_mode.upper() != "BLEND"
        and float(scene.parts[pi].material.base_color_factor[3]) >= 0.99
    ]
    blend_idx = [pi for pi in part_indices if pi not in opaque_idx]

    for pi in opaque_idx + blend_idx:
        part = scene.parts[pi]
        if len(part.V) == 0 or len(part.F) == 0:
            continue
        is_blend = (
            part.material.alpha_mode.upper() == "BLEND"
            or float(part.material.base_color_factor[3]) < 0.99
        )
        blend_alpha = float(np.clip(part.material.base_color_factor[3], 0.05, 0.95)) if is_blend else 1.0
        # Prevent double-blending overlapping pixels inside a single translucent ribbon part
        blend_written = np.zeros((res, res), dtype=bool) if is_blend else None
        part.ensure_normals()
        V = part.V - center[None, :]
        N = part.N
        assert N is not None
        F = part.F
        UV = part.UV
        TAN = part.TAN
        COL = part.COL
        mat = part.material

        alb_tex = None
        if mat.albedo_png is not None and shade_low == "pbr":
            alb_tex = _decode_cached_tex(mat.albedo_png, mat.get_albedo_rgb)
        nrm_tex = None
        if mat.normal_png is not None and shade_low in ("pbr", "clay", "normals", "wireframe"):
            nrm_tex = _decode_cached_tex(mat.normal_png, mat.get_normal_rgb)

        p0, p1, p2 = F[:, 0], F[:, 1], F[:, 2]
        face_n = np.cross(V[p1] - V[p0], V[p2] - V[p0])
        dots = face_n @ fwd
        vis = (np.abs(dots) > 1e-10) if mat.double_sided else (dots > -1e-6)
        if not np.any(vis):
            continue
        p0, p1, p2 = p0[vis], p1[vis], p2[vis]
        face_flip = (dots[vis] < 0.0) if mat.double_sided else None

        x = V @ right
        y = V @ up
        z = V @ fwd

        u0, v0, z0 = (x[p0] * scale + 0.5) * res, (-y[p0] * scale + 0.5) * res, z[p0]
        u1, v1, z1 = (x[p1] * scale + 0.5) * res, (-y[p1] * scale + 0.5) * res, z[p1]
        u2, v2, z2 = (x[p2] * scale + 0.5) * res, (-y[p2] * scale + 0.5) * res, z[p2]

        in_view = (
            (np.maximum(np.maximum(u0, u1), u2) >= 0)
            & (np.minimum(np.minimum(u0, u1), u2) < res)
            & (np.maximum(np.maximum(v0, v1), v2) >= 0)
            & (np.minimum(np.minimum(v0, v1), v2) < res)
        )
        if not np.any(in_view):
            continue
        p0, p1, p2 = p0[in_view], p1[in_view], p2[in_view]
        u0, v0, z0 = u0[in_view], v0[in_view], z0[in_view]
        u1, v1, z1 = u1[in_view], v1[in_view], z1[in_view]
        u2, v2, z2 = u2[in_view], v2[in_view], z2[in_view]
        if face_flip is not None:
            face_flip = face_flip[in_view]

        max_span = np.maximum(
            np.maximum(np.abs(u1 - u0), np.abs(u2 - u0)),
            np.maximum(np.abs(v1 - v0), np.abs(v2 - v0)),
        )

        metal = float(mat.metallic_factor)
        rough = float(np.clip(mat.roughness_factor, 0.08, 1.0))
        spec_pow = float(np.clip(2.0 / (rough * rough) - 1.0, 6.0, 96.0))
        spec_amp = float(0.14 + 0.42 * (1.0 - rough) + 0.30 * metal)
        nrm_scale = float(mat.normal_scale)
        bcf = np.array(mat.base_color_factor[:3], dtype=np.float32)

        def shade_and_splat(
            uu: np.ndarray,
            vv: np.ndarray,
            zz: np.ndarray,
            a: np.ndarray | float,
            b: np.ndarray | float,
            c: np.ndarray | float,
            pa: np.ndarray,
            pb: np.ndarray,
            pc: np.ndarray,
            fl: Optional[np.ndarray] = None,
        ) -> None:
            order = np.argsort(zz)
            zz_s = zz[order]
            uu_s, vv_s = uu[order], vv[order]
            pa_s, pb_s, pc_s = pa[order], pb[order], pc[order]
            if isinstance(a, np.ndarray):
                a_s, b_s, c_s = a[order], b[order], c[order]
            else:
                a_s, b_s, c_s = a, b, c
            fl_s = fl[order] if fl is not None else None

            front = zz_s > zbuf[vv_s, uu_s]
            if not np.any(front):
                return
            uu_s, vv_s, zz_s = uu_s[front], vv_s[front], zz_s[front]
            pa_s, pb_s, pc_s = pa_s[front], pb_s[front], pc_s[front]
            if isinstance(a_s, np.ndarray):
                a_w = a_s[front][:, None]
                b_w = b_s[front][:, None]
                c_w = c_s[front][:, None]
            else:
                a_w, b_w, c_w = a_s, b_s, c_s
            fl_f = fl_s[front] if fl_s is not None else None

            nv_vec = a_w * N[pa_s] + b_w * N[pb_s] + c_w * N[pc_s]
            nv_vec /= np.maximum(np.linalg.norm(nv_vec, axis=1, keepdims=True), 1e-6)
            if fl_f is not None and np.any(fl_f):
                nv_vec[fl_f] = -nv_vec[fl_f]

            if UV is not None and (alb_tex is not None or nrm_tex is not None):
                tuv = a_w * UV[pa_s] + b_w * UV[pb_s] + c_w * UV[pc_s]
                if nrm_tex is not None and TAN is not None:
                    ts = _sample_tex_bilinear(nrm_tex, tuv[:, 0], tuv[:, 1]) * 2.0 - 1.0
                    ts[:, 0] *= nrm_scale
                    ts[:, 1] *= nrm_scale
                    t_interp = a_w * TAN[pa_s, :3] + b_w * TAN[pb_s, :3] + c_w * TAN[pc_s, :3]
                    t_interp -= nv_vec * np.sum(t_interp * nv_vec, axis=1, keepdims=True)
                    t_interp /= np.maximum(np.linalg.norm(t_interp, axis=1, keepdims=True), 1e-6)
                    if isinstance(a_w, np.ndarray):
                        tw_raw = a_w[:, 0] * TAN[pa_s, 3] + b_w[:, 0] * TAN[pb_s, 3] + c_w[:, 0] * TAN[pc_s, 3]
                    else:
                        tw_raw = a_w * TAN[pa_s, 3] + b_w * TAN[pb_s, 3] + c_w * TAN[pc_s, 3]
                    tw = np.where(tw_raw >= 0.0, 1.0, -1.0)[:, None]
                    bitan = np.cross(nv_vec, t_interp) * tw
                    nw = t_interp * ts[:, 0:1] + bitan * ts[:, 1:2] + nv_vec * np.maximum(ts[:, 2:3], 0.05)
                    nv_vec = nw / np.maximum(np.linalg.norm(nw, axis=1, keepdims=True), 1e-6)

                if shade_low == "pbr" and alb_tex is not None:
                    albedo = _sample_tex_bilinear(alb_tex, tuv[:, 0], tuv[:, 1]) * bcf[None, :]
                elif shade_low == "pbr" and COL is not None:
                    albedo = (a_w * COL[pa_s] + b_w * COL[pb_s] + c_w * COL[pc_s]) * bcf[None, :]
                elif shade_low == "pbr":
                    albedo = np.broadcast_to(bcf[None, :], (len(uu_s), 3)).copy()
                else:
                    albedo = np.full((len(uu_s), 3), 0.78, dtype=np.float32)
            elif shade_low == "pbr" and COL is not None:
                albedo = (a_w * COL[pa_s] + b_w * COL[pb_s] + c_w * COL[pc_s]) * bcf[None, :]
            elif shade_low == "pbr":
                albedo = np.broadcast_to(bcf[None, :], (len(uu_s), 3)).copy()
            else:
                albedo = np.full((len(uu_s), 3), 0.78, dtype=np.float32)

            if shade_low == "normals":
                rgb_out = np.clip(nv_vec * 0.5 + 0.5, 0.0, 1.0)
            else:
                nd1 = np.maximum(0.0, nv_vec @ L1)[:, None]
                nd2 = np.maximum(0.0, nv_vec @ L2)[:, None]
                ndh = np.maximum(0.0, nv_vec @ H1)[:, None]
                rim = np.power(np.clip(1.0 - np.abs(nv_vec @ fwd), 0.0, 1.0), 3.0)[:, None] * 0.14
                if shade_low in ("clay", "wireframe"):
                    lit = albedo * (0.28 + 0.65 * nd1 + 0.24 * nd2) + 0.10 * np.power(ndh, 24.0) + rim * 0.5
                    rgb_out = np.clip(lit, 0.0, 1.0)
                else:
                    diff_scale = 1.0 - 0.55 * metal
                    spec_tint = (1.0 - metal) + metal * albedo
                    spec = (spec_amp * np.power(ndh, spec_pow)) * spec_tint
                    lit = albedo * (0.30 + diff_scale * (0.68 * nd1 + 0.25 * nd2)) + spec + rim * spec_tint
                    rgb_out = np.clip(lit, 0.0, 1.0)

            if is_blend and blend_written is not None:
                fresh = ~blend_written[vv_s, uu_s]
                if not np.any(fresh):
                    return
                vv_s, uu_s = vv_s[fresh], uu_s[fresh]
                # Emissive luminous alpha blend for sleek anime slash arcs (does not clobber zbuf)
                fg = np.clip(albedo[fresh] * 1.15, 0.0, 1.0) if shade_low == "pbr" else rgb_out[fresh]
                bg = img[vv_s, uu_s].astype(np.float32) / 255.0
                # Blend + subtle additive highlight
                blended = np.clip(bg * (1.0 - blend_alpha * 0.65) + fg * blend_alpha, 0.0, 1.0)
                img[vv_s, uu_s] = (blended * 255.0).astype(np.uint8)
                blend_written[vv_s, uu_s] = True
            else:
                zbuf[vv_s, uu_s] = zz_s
                img[vv_s, uu_s] = (rgb_out * 255.0).astype(np.uint8)

        # Bucket 1: Fast vectorized barycentric pass for small/medium triangles (span <= 22 px)
        small = max_span <= 22.0
        if np.any(small):
            sp0, sp1, sp2 = p0[small], p1[small], p2[small]
            su0, sv0, sz0 = u0[small], v0[small], z0[small]
            su1, sv1, sz1 = u1[small], v1[small], z1[small]
            su2, sv2, sz2 = u2[small], v2[small], z2[small]
            sfl = face_flip[small] if face_flip is not None else None
            k = int(np.clip(np.ceil(float(max_span[small].max()) * 1.5), 3, 34))
            for i in range(k + 1):
                ai = i / k
                for j in range(k + 1 - i):
                    bj = j / k
                    ck = 1.0 - ai - bj
                    uu = (ai * su0 + bj * su1 + ck * su2).astype(np.int32)
                    vv = (ai * sv0 + bj * sv1 + ck * sv2).astype(np.int32)
                    ok = (uu >= 0) & (uu < res) & (vv >= 0) & (vv < res)
                    if not np.any(ok):
                        continue
                    zz = ai * sz0[ok] + bj * sz1[ok] + ck * sz2[ok]
                    shade_and_splat(uu[ok], vv[ok], zz, ai, bj, ck, sp0[ok], sp1[ok], sp2[ok], sfl[ok] if sfl is not None else None)

        # Bucket 2: Exact pixel-bbox rasterizer for large low-poly CAD triangles (zero pinholes!)
        large_ids = np.nonzero(~small)[0]
        for ti in large_ids.tolist():
            x0_f, y0_f, z0_f = float(u0[ti]), float(v0[ti]), float(z0[ti])
            x1_f, y1_f, z1_f = float(u1[ti]), float(v1[ti]), float(z1[ti])
            x2_f, y2_f, z2_f = float(u2[ti]), float(v2[ti]), float(z2[ti])
            bx0 = max(0, int(np.floor(min(x0_f, x1_f, x2_f))))
            bx1 = min(res - 1, int(np.ceil(max(x0_f, x1_f, x2_f))))
            by0 = max(0, int(np.floor(min(y0_f, y1_f, y2_f))))
            by1 = min(res - 1, int(np.ceil(max(y0_f, y1_f, y2_f))))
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
            a_b = ((y1_f - y2_f) * (gx - x2_f) + (x2_f - x1_f) * (gy - y2_f)) / denom
            b_b = ((y2_f - y0_f) * (gx - x2_f) + (x0_f - x2_f) * (gy - y2_f)) / denom
            c_b = 1.0 - a_b - b_b
            inside = (a_b >= -1e-4) & (b_b >= -1e-4) & (c_b >= -1e-4)
            if not np.any(inside):
                continue
            ai = np.clip(a_b[inside], 0.0, 1.0)
            bi = np.clip(b_b[inside], 0.0, 1.0)
            ci = np.clip(c_b[inside], 0.0, 1.0)
            uu = gx[inside].astype(np.int32)
            vv = gy[inside].astype(np.int32)
            zz = ai * z0_f + bi * z1_f + ci * z2_f
            n_in = len(uu)
            fl_arr = np.full(n_in, bool(face_flip[ti]), dtype=bool) if face_flip is not None else None
            shade_and_splat(
                uu, vv, zz, ai, bi, ci,
                np.full(n_in, int(p0[ti]), dtype=np.int32),
                np.full(n_in, int(p1[ti]), dtype=np.int32),
                np.full(n_in, int(p2[ti]), dtype=np.int32),
                fl_arr,
            )

    pil_img = Image.fromarray(img, mode="RGB")
    draw = ImageDraw.Draw(pil_img)

    # Wireframe overlay
    if shade_low == "wireframe":
        for pi in part_indices:
            part = scene.parts[pi]
            if len(part.V) == 0 or len(part.F) == 0:
                continue
            V = part.V - center[None, :]
            F = part.F
            p0, p1, p2 = F[:, 0], F[:, 1], F[:, 2]
            vis = (np.cross(V[p1] - V[p0], V[p2] - V[p0]) @ fwd) > 0
            Fv = F[vis]
            step = max(1, len(Fv) // 20_000)
            x = V @ right
            y = V @ up
            us = (x * scale + 0.5) * res
            vs = (-y * scale + 0.5) * res
            for a_i, b_i, c_i in Fv[::step]:
                pa = (float(us[a_i]), float(vs[a_i]))
                pb = (float(us[b_i]), float(vs[b_i]))
                pc = (float(us[c_i]), float(vs[c_i]))
                draw.line([pa, pb, pc, pa], fill=(40, 210, 170), width=1)

    # World-coordinate ruler grid overlay (--annotate) for surgical 3D coordinate readout by AI agents!
    if annotate:
        span_world = 1.0 / max(scale, 1e-6)
        tick = 0.05 if span_world <= 0.5 else (0.1 if span_world <= 1.2 else 0.2)

        def axis_label(vec: np.ndarray) -> Tuple[Optional[str], float]:
            abs_v = np.abs(vec)
            k_ax = int(np.argmax(abs_v))
            if abs_v[k_ax] > 0.92:
                return ("X", "Y", "Z")[k_ax], float(np.sign(vec[k_ax]))
            return None, 1.0

        h_ax, h_sgn = axis_label(right)
        v_ax, v_sgn = axis_label(up)
        h_c = float(center[{"X": 0, "Y": 1, "Z": 2}[h_ax]]) if h_ax else 0.0
        v_c = float(center[{"X": 0, "Y": 1, "Z": 2}[v_ax]]) if v_ax else 0.0

        # Horizontal ruler ticks (along camera right)
        w_half = 0.5 * span_world
        lo_h = np.floor((h_c - w_half) / tick) * tick
        hi_h = np.ceil((h_c + w_half) / tick) * tick
        for val in np.arange(lo_h, hi_h + 0.5 * tick, tick):
            px = int(round(((val - h_c) * h_sgn * scale + 0.5) * res))
            if 18 <= px <= res - 18:
                draw.line([(px, 0), (px, res)], fill=(45, 52, 62), width=1)
                if h_ax:
                    draw.text((px + 2, res - 14), f"{val:+.2f}", fill=(165, 210, 255))

        # Vertical ruler ticks (along camera up)
        lo_v = np.floor((v_c - w_half) / tick) * tick
        hi_v = np.ceil((v_c + w_half) / tick) * tick
        for val in np.arange(lo_v, hi_v + 0.5 * tick, tick):
            py = int(round((-(val - v_c) * v_sgn * scale + 0.5) * res))
            if 18 <= py <= res - 18:
                draw.line([(0, py), (res, py)], fill=(45, 52, 62), width=1)
                if v_ax:
                    draw.text((4, py + 1), f"{val:+.2f}", fill=(165, 255, 195))

        if h_ax and v_ax:
            draw.text((res - 62, 6), f"H:{h_ax} V:{v_ax}", fill=(255, 220, 120))

    if label:
        draw.rectangle([(4, 4), (min(res - 4, 8 + 7 * len(label)), 20)], fill=(14, 16, 20))
        draw.text((8, 6), label, fill=(235, 240, 248))

    return np.asarray(pil_img, dtype=np.uint8)


def _resolve_focus(
    scene: SceneModel,
    part_indices: Sequence[int],
    focus_point: Optional[Tuple[float, float, float]],
    focus_region: Optional[str],
    zoom: float,
) -> Tuple[np.ndarray, float]:
    """Compute world 3D center and projection scale for framing the whole mesh or a closeup target."""
    verts = [scene.parts[i].V for i in part_indices if len(scene.parts[i].V) > 0]
    if not verts:
        return np.zeros(3, dtype=np.float32), 0.45 * float(zoom)
    all_v = np.vstack(verts)
    bmin = all_v.min(axis=0)
    bmax = all_v.max(axis=0)
    center = (0.5 * (bmin + bmax)).astype(np.float32)
    extent = float(np.max(bmax - bmin))
    base_scale = (0.86 / max(extent, 1e-4))

    if focus_point is not None:
        center = np.array(focus_point, dtype=np.float32)
        return center, base_scale * float(zoom)

    if focus_region:
        fr = focus_region.strip().lower()
        if fr == "top":
            center[1] = float(bmax[1] - 0.14 * (bmax[1] - bmin[1]))
            return center, base_scale * max(float(zoom), 2.5)
        if fr == "bottom":
            center[1] = float(bmin[1] + 0.14 * (bmax[1] - bmin[1]))
            return center, base_scale * max(float(zoom), 2.5)
        if fr == "widest":
            widest = int(np.argmax(np.abs(all_v[:, 0]) + np.abs(all_v[:, 2])))
            center = np.array([center[0], float(all_v[widest, 1]), center[2]], dtype=np.float32)
            return center, base_scale * max(float(zoom), 2.8)
        if fr.startswith("box:"):
            nums = [float(s.strip()) for s in fr[4:].split(",")]
            if len(nums) != 6:
                raise ValueError("--focus-region box: requires 6 numbers x0,y0,z0,x1,y1,z1")
            lo = np.array([min(nums[0], nums[3]), min(nums[1], nums[4]), min(nums[2], nums[5])], dtype=np.float32)
            hi = np.array([max(nums[0], nums[3]), max(nums[1], nums[4]), max(nums[2], nums[5])], dtype=np.float32)
            center = 0.5 * (lo + hi)
            box_ext = float(np.max(hi - lo))
            return center, (0.82 / max(box_ext, 1e-4)) * float(zoom)

    return center, base_scale * float(zoom)


def render_scene(
    scene: SceneModel,
    out_png: Path | str,
    *,
    mode: str = "turntable",
    part_filter: Optional[str] = None,
    res: int = 512,
    shade: str = "pbr",
    angles: Optional[List[Tuple[float, float]]] = None,
    focus_point: Optional[Tuple[float, float, float]] = None,
    focus_region: Optional[str] = None,
    zoom: float = 1.0,
    annotate: bool = False,
) -> Dict[str, Any]:
    """Render a multi-panel diagnostic or turntable contact sheet PNG for agent visual inspection."""
    part_indices = scene.part_indices(part_filter)
    center, scale = _resolve_focus(scene, part_indices, focus_point, focus_region, zoom)
    mode_low = mode.strip().lower()

    # Build list of (az, el, shade_mode, label, use_annotate)
    specs: List[Tuple[float, float, str, str, bool]] = []
    if angles:
        for az, el in angles:
            specs.append((az, el, shade, f"az={az:.0f} el={el:.0f}", annotate))
    elif mode_low == "ortho6":
        specs = [
            (0.0, 0.0, shade, "Front (+Z)", annotate),
            (90.0, 0.0, shade, "Right (+X)", annotate),
            (180.0, 0.0, shade, "Back (-Z)", annotate),
            (-90.0, 0.0, shade, "Left (-X)", annotate),
            (0.0, 89.9, shade, "Top (+Y)", annotate),
            (0.0, -89.9, shade, "Bottom (-Y)", annotate),
        ]
    elif mode_low == "diagnostic":
        specs = [
            (32.0, 16.0, "pbr", "PBR 3/4", False),
            (32.0, 16.0, "clay", "Clay + NormalMap", False),
            (32.0, 16.0, "normals", "World Normals", False),
            (32.0, 16.0, "wireframe", "Wireframe", False),
        ]
    elif mode_low == "closeup":
        specs = [
            (0.0, 0.0, shade, "Front", annotate),
            (35.0, 28.0, shade, "3/4 Top", False),
            (35.0, 28.0, "clay", "3/4 Clay", False),
            (90.0, 0.0, shade, "Right", annotate),
        ]
    else:  # turntable (default 6-panel)
        specs = [
            (0.0, 0.0, shade, "Front (+Z)", annotate),
            (38.0, 14.0, shade, "Front 3/4", False),
            (90.0, 0.0, shade, "Right (+X)", annotate),
            (180.0, 0.0, shade, "Back (-Z)", annotate),
            (38.0, 14.0, "clay", "Clay 3/4", False),
            (-40.0, 14.0, shade, "Left 3/4", False),
        ]

    panels = [
        _render_single_view(
            scene,
            part_indices,
            az_deg=az,
            el_deg=el,
            center=center,
            scale=scale,
            res=int(res),
            shade=sh,
            label=lbl,
            annotate=ann,
        )
        for az, el, sh, lbl, ann in specs
    ]

    n = len(panels)
    if n == 1:
        cols, rows = 1, 1
    elif n == 2:
        cols, rows = 2, 1
    elif n <= 4:
        cols, rows = 2, 2
    else:
        cols = 3
        rows = (n + cols - 1) // cols

    grid = np.full((rows * res, cols * res, 3), 24, dtype=np.uint8)
    for idx, panel in enumerate(panels):
        r, c = divmod(idx, cols)
        grid[r * res : (r + 1) * res, c * res : (c + 1) * res] = panel

    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid, mode="RGB").save(out)
    return {
        "ok": True,
        "op": "render",
        "path": str(out),
        "mode": mode_low,
        "panels": n,
        "image_size": [int(grid.shape[1]), int(grid.shape[0])],
        "focus_center": [round(float(x), 4) for x in center],
        "scale": round(float(scale), 4),
        "annotated": bool(annotate),
    }
