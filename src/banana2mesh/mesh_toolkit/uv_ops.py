"""UV map inspection, angle-based chart unwrapping, skyline repacking, and world-space PBR texture rebaking."""
from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from banana2mesh.mesh_toolkit.glb_io import (
    MeshPart,
    SceneModel,
    recompute_normals_and_tangents,
)
from banana2mesh.mesh_toolkit.inspect_ops import connected_components_faces
from banana2mesh.mesh_toolkit.regions import canonical_position_groups
from banana2mesh.mesh_toolkit.render_ops import _sample_tex_bilinear


def inspect_uv_part(part: MeshPart) -> Dict[str, Any]:
    """Compute UV quality metrics: island count, coverage %, flipped tris, stretch ratio, out-of-bounds."""
    nf = len(part.F)
    if part.UV is None or len(part.UV) != len(part.V) or nf == 0:
        return {"part": part.name, "has_uv": False}

    uv = part.UV.astype(np.float64)
    F = part.F
    u0, u1, u2 = uv[F[:, 0]], uv[F[:, 1]], uv[F[:, 2]]
    du1 = u1 - u0
    du2 = u2 - u0
    signed_uv_area = 0.5 * (du1[:, 0] * du2[:, 1] - du1[:, 1] * du2[:, 0])
    abs_uv_area = np.abs(signed_uv_area)
    flipped = int(np.sum(signed_uv_area < -1e-10))
    degen_uv = int(np.sum(abs_uv_area < 1e-12))

    # 3D areas & relative texel-density stretch ratio
    V64 = part.V.astype(np.float64)
    a3d = 0.5 * np.linalg.norm(np.cross(V64[F[:, 1]] - V64[F[:, 0]], V64[F[:, 2]] - V64[F[:, 0]]), axis=1)
    ok = (a3d > 1e-12) & (abs_uv_area > 1e-12)
    if np.any(ok):
        ratios = np.sqrt(abs_uv_area[ok] / a3d[ok])
        med_r = float(np.median(ratios))
        stretch_p95 = float(np.percentile(np.maximum(ratios / max(med_r, 1e-12), med_r / np.maximum(ratios, 1e-12)), 95))
    else:
        stretch_p95 = 0.0

    # UV connected islands (using raw vertex indices where seams are already split)
    _, island_sizes = connected_components_faces(F, len(part.V))
    oob = int(np.sum((uv[:, 0] < -1e-4) | (uv[:, 0] > 1.0 + 1e-4) | (uv[:, 1] < -1e-4) | (uv[:, 1] > 1.0 + 1e-4)))

    return {
        "part": part.name,
        "has_uv": True,
        "uv_islands": len(island_sizes),
        "uv_coverage_pct": round(float(np.sum(abs_uv_area)) * 100.0, 2),
        "flipped_uv_tris": flipped,
        "degenerate_uv_tris": degen_uv,
        "out_of_bounds_verts": oob,
        "texel_stretch_p95": round(stretch_p95, 3),
        "uv_bbox_min": [round(float(uv[:, 0].min()), 4), round(float(uv[:, 1].min()), 4)],
        "uv_bbox_max": [round(float(uv[:, 0].max()), 4), round(float(uv[:, 1].max()), 4)],
    }


def inspect_uv_scene(scene: SceneModel, part_filter: Optional[str] = None) -> Dict[str, Any]:
    indices = scene.part_indices(part_filter)
    return {"ok": True, "op": "uv:inspect", "parts": [inspect_uv_part(scene.parts[i]) for i in indices]}


def _segment_angle_charts(
    V: np.ndarray,
    F: np.ndarray,
    angle_threshold_deg: float = 48.0,
    min_chart_faces: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Segment mesh into smooth developable charts by normal-angle region growing (canonical topology)."""
    nf = len(F)
    V64 = V.astype(np.float64)
    p0 = V64[F[:, 0]]
    fn = np.cross(V64[F[:, 1]] - p0, V64[F[:, 2]] - p0)
    areas = 0.5 * np.linalg.norm(fn, axis=1)
    fn_u = np.divide(fn, np.maximum(2.0 * areas[:, None], 1e-12))

    # Build canonical face adjacency across shared canonical edges
    canon, _, n_canon = canonical_position_groups(V, eps=1e-6)
    Fc = canon[F]
    e0 = np.sort(Fc[:, [0, 1]], axis=1)
    e1 = np.sort(Fc[:, [1, 2]], axis=1)
    e2 = np.sort(Fc[:, [2, 0]], axis=1)
    ae = np.vstack([e0, e1, e2]).astype(np.int64)
    fids = np.tile(np.arange(nf, dtype=np.int32), 3)
    keys = ae[:, 0] * np.int64(n_canon) + ae[:, 1]
    order = np.argsort(keys, kind="mergesort")
    sk = keys[order]
    sf = fids[order]
    chg = np.empty(len(sk) + 1, dtype=bool)
    chg[0] = True
    chg[-1] = True
    chg[1:-1] = sk[1:] != sk[:-1]
    starts = np.nonzero(chg)[0]
    rl = np.diff(starts)

    adj: List[List[int]] = [[] for _ in range(nf)]
    for ps in starts[:-1][rl == 2].tolist():
        fa = int(sf[ps])
        fb = int(sf[ps + 1])
        if fa != fb:
            adj[fa].append(fb)
            adj[fb].append(fa)

    cos_step = float(np.cos(np.radians(angle_threshold_deg)))
    # Anchor strictly to the seed normal as well as the running mean so curved charts
    # (e.g. face cheek curving into temple) never drift past 90 deg and fold back in planar UV!
    cos_cone = float(np.cos(np.radians(min(58.0, angle_threshold_deg * 1.2))))

    # Seed from largest-area triangles first for broad, clean primary charts
    seed_order = np.argsort(-areas).tolist()
    chart_id = np.full(nf, -1, dtype=np.int32)
    chart_normals: List[np.ndarray] = []
    chart_counts: List[int] = []

    for seed in seed_order:
        if chart_id[seed] >= 0:
            continue
        cid = len(chart_normals)
        chart_id[seed] = cid
        seed_n = fn_u[seed]
        sum_n = seed_n * max(areas[seed], 1e-10)
        cnt = 1
        q: deque[int] = deque([seed])
        while q:
            cur = q.popleft()
            mean_n = sum_n / max(float(np.linalg.norm(sum_n)), 1e-12)
            for nb in adj[cur]:
                if chart_id[nb] >= 0:
                    continue
                if (
                    float(np.dot(fn_u[cur], fn_u[nb])) >= cos_step
                    and float(np.dot(mean_n, fn_u[nb])) >= cos_cone
                    and float(np.dot(seed_n, fn_u[nb])) >= cos_cone
                ):
                    chart_id[nb] = cid
                    sum_n = sum_n + fn_u[nb] * max(areas[nb], 1e-10)
                    cnt += 1
                    q.append(nb)
        mean_n = sum_n / max(float(np.linalg.norm(sum_n)), 1e-12)
        chart_normals.append(mean_n)
        chart_counts.append(cnt)

    # Absorb tiny orphan charts (< min_chart_faces) ONLY if every orphan face stays strictly
    # front-facing (> 0.45 dot) to the target chart normal (prevents fold-over UV overlaps!)
    if min_chart_faces > 1 and len(chart_normals) > 1:
        small_cids = [c for c, cnt in enumerate(chart_counts) if cnt < min_chart_faces]
        if small_cids:
            c_faces: Dict[int, List[int]] = {}
            for fi, c in enumerate(chart_id.tolist()):
                if chart_counts[c] < min_chart_faces:
                    c_faces.setdefault(c, []).append(fi)
            for cid in small_cids:
                flist = c_faces.get(cid)
                if not flist:
                    continue
                best_nb_c = -1
                best_dot = -2.0
                for fi in flist:
                    for nb in adj[fi]:
                        nc = int(chart_id[nb])
                        if nc != cid:
                            d = float(np.dot(chart_normals[cid], chart_normals[nc]))
                            if d > best_dot:
                                best_dot = d
                                best_nb_c = nc
                if best_nb_c >= 0 and best_dot > 0.50:
                    nb_n = chart_normals[best_nb_c]
                    if all(float(np.dot(fn_u[fi], nb_n)) >= 0.35 for fi in flist):
                        for fi in flist:
                            chart_id[fi] = best_nb_c

    # Strict positive-projection invariant: peel off any face whose normal deviates too far
    # from its chart normal (dot < 0.25) into clean connected sub-charts so planar UVs NEVER fold.
    for _ in range(3):
        uniq_tmp, inv_tmp = np.unique(chart_id, return_inverse=True)
        chart_id = inv_tmp.astype(np.int32)
        n_tmp = len(uniq_tmp)
        tmp_n = np.zeros((n_tmp, 3), dtype=np.float64)
        np.add.at(tmp_n, chart_id, fn_u * np.maximum(areas[:, None], 1e-10))
        nl_t = np.linalg.norm(tmp_n, axis=1, keepdims=True)
        ok_t = nl_t[:, 0] > 1e-12
        tmp_n[ok_t] /= nl_t[ok_t]
        tmp_n[~ok_t] = np.array([0.0, 1.0, 0.0])

        dots_c = np.sum(fn_u * tmp_n[chart_id], axis=1)
        bad_faces = np.nonzero(dots_c < 0.25)[0]
        if len(bad_faces) == 0:
            break
        bad_set = set(bad_faces.tolist())
        next_cid = n_tmp
        while bad_set:
            s_fi = next(iter(bad_set))
            bad_set.remove(s_fi)
            s_n = fn_u[s_fi]
            chart_id[s_fi] = next_cid
            q_b: deque[int] = deque([s_fi])
            while q_b:
                cur = q_b.popleft()
                for nb in adj[cur]:
                    if nb in bad_set and float(np.dot(s_n, fn_u[nb])) >= 0.50:
                        bad_set.remove(nb)
                        chart_id[nb] = next_cid
                        q_b.append(nb)
            next_cid += 1

    # Compact chart IDs to 0..K-1 and compute final area-weighted chart normals
    uniq, inv = np.unique(chart_id, return_inverse=True)
    chart_id = inv.astype(np.int32)
    n_charts = len(uniq)
    final_n = np.zeros((n_charts, 3), dtype=np.float64)
    np.add.at(final_n, chart_id, fn_u * np.maximum(areas[:, None], 1e-10))
    nl = np.linalg.norm(final_n, axis=1, keepdims=True)
    ok = nl[:, 0] > 1e-12
    final_n[ok] /= nl[ok]
    final_n[~ok] = np.array([0.0, 1.0, 0.0])
    return chart_id, final_n


def _pack_rectangles_shelf(
    sizes: List[Tuple[float, float]],
    margin: float,
) -> Tuple[List[Tuple[float, float, bool]], float]:
    """Binary-search uniform scale + shelf-packing of 2D boxes into [0, 1]^2 with `margin` gutter.

    Returns:
        placements: list of (x0, y0, rotated90) in [0, 1]^2 for each input box
        scale: uniform world-to-UV scale factor applied to all boxes
    """
    n = len(sizes)
    if n == 0:
        return [], 1.0

    # Orient each box horizontally (w >= h) for tighter shelf packing
    oriented: List[Tuple[float, float, bool, int]] = []
    for i, (w, h) in enumerate(sizes):
        if h > w:
            oriented.append((h, w, True, i))
        else:
            oriented.append((w, h, False, i))
    # Sort descending by height (classic First-Fit Decreasing Height shelf packer)
    oriented.sort(key=lambda x: (-x[1], -x[0]))

    total_area = sum(max(w, 1e-6) * max(h, 1e-6) for w, h in sizes)
    max_dim = max(max(w, h) for w, h in sizes)
    hi = min(0.98 / max(max_dim, 1e-6), 1.0 / max(np.sqrt(total_area), 1e-6) * 1.15)
    lo = hi * 0.05

    def try_pack(sc: float) -> Optional[List[Tuple[float, float, bool]]]:
        res: List[Tuple[float, float, bool]] = [(0.0, 0.0, False)] * n
        cur_x = margin
        cur_y = margin
        row_h = 0.0
        for w, h, rot, orig_i in oriented:
            sw = w * sc
            sh = h * sc
            if sw + 2.0 * margin > 1.0 or sh + 2.0 * margin > 1.0:
                return None
            if cur_x + sw + margin > 1.0:
                cur_y += row_h + margin
                cur_x = margin
                row_h = 0.0
            if cur_y + sh + margin > 1.0:
                return None
            res[orig_i] = (cur_x, cur_y, rot)
            cur_x += sw + margin
            if sh > row_h:
                row_h = sh
        return res

    best_pack = try_pack(lo)
    best_sc = lo
    while best_pack is None and lo > 1e-6:
        lo *= 0.5
        best_pack = try_pack(lo)
        best_sc = lo
    if best_pack is None:
        raise RuntimeError("Failed to pack UV charts into unit square.")

    for _ in range(18):
        mid = 0.5 * (lo + hi)
        pk = try_pack(mid)
        if pk is not None:
            best_pack = pk
            best_sc = mid
            lo = mid
        else:
            hi = mid

    return best_pack, best_sc


def _dilate_atlas(img: np.ndarray, written: np.ndarray, passes: int = 4) -> np.ndarray:
    """4-neighbor morphological bleed of chart borders into unwritten background texels (prevents mipmap seams)."""
    out = img.copy()
    mask = written.copy()
    for _ in range(passes):
        acc = np.zeros(out.shape, dtype=np.float32)
        cnt = np.zeros(mask.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sy0 = max(0, -dy)
            sy1 = out.shape[0] - max(0, dy)
            sx0 = max(0, -dx)
            sx1 = out.shape[1] - max(0, dx)
            ty0 = max(0, dy)
            ty1 = out.shape[0] - max(0, -dy)
            tx0 = max(0, dx)
            tx1 = out.shape[1] - max(0, -dx)
            src_m = mask[sy0:sy1, sx0:sx1]
            acc[ty0:ty1, tx0:tx1] += out[sy0:sy1, sx0:sx1] * src_m[..., None]
            cnt[ty0:ty1, tx0:tx1] += src_m
        fill = (~mask) & (cnt > 0)
        if not np.any(fill):
            break
        out[fill] = np.clip(np.rint(acc[fill] / cnt[fill, None]), 0, 255).astype(np.uint8)
        mask[fill] = True
    return out


def _rebake_textures_from_old(
    old_part: MeshPart,
    new_part: MeshPart,
    tex_size: int = 2048,
) -> Dict[str, Any]:
    """Rebake embedded Albedo + World-Space-Consistent Tangent-Space Normal Map onto new_part.UV."""
    if new_part.UV is None or len(new_part.F) != len(old_part.F) or len(new_part.F) == 0:
        return {"rebaked": False}

    has_old_alb = old_part.material.albedo_png is not None and old_part.UV is not None
    has_old_nrm = (
        old_part.material.normal_png is not None
        and old_part.UV is not None
        and old_part.TAN is not None
        and new_part.TAN is not None
    )
    has_vcol = (not has_old_alb) and (old_part.COL is not None)
    if not (has_old_alb or has_old_nrm or has_vcol):
        return {"rebaked": False}

    old_part.ensure_normals()
    new_part.ensure_normals()

    W = H = int(tex_size)
    alb_src = (
        old_part.material.get_albedo_rgb().astype(np.float32) / 255.0  # type: ignore[union-attr]
        if has_old_alb
        else None
    )
    nrm_src = (
        old_part.material.get_normal_rgb().astype(np.float32) / 255.0  # type: ignore[union-attr]
        if has_old_nrm
        else None
    )

    alb_out = np.full((H, W, 3), 24, dtype=np.uint8)
    nrm_out = np.full((H, W, 3), (128, 128, 255), dtype=np.uint8)
    written = np.zeros((H, W), dtype=bool)

    Fn = new_part.F
    Fo = old_part.F
    UVn = new_part.UV
    UVo = old_part.UV
    No = old_part.N
    Nn = new_part.N
    To = old_part.TAN
    Tn = new_part.TAN

    # Compute pixel-space bbox span for every new UV triangle
    u0 = UVn[Fn[:, 0], 0] * (W - 1)
    v0 = UVn[Fn[:, 0], 1] * (H - 1)
    u1 = UVn[Fn[:, 1], 0] * (W - 1)
    v1 = UVn[Fn[:, 1], 1] * (H - 1)
    u2 = UVn[Fn[:, 2], 0] * (W - 1)
    v2 = UVn[Fn[:, 2], 1] * (H - 1)

    max_span = np.maximum(
        np.maximum(np.abs(u1 - u0), np.abs(u2 - u0)),
        np.maximum(np.abs(v1 - v0), np.abs(v2 - v0)),
    )

    def write_samples(fi: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray, px: np.ndarray, py: np.ndarray) -> None:
        ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
        if not np.any(ok):
            return
        fi, a, b, c, px, py = fi[ok], a[ok], b[ok], c[ok], px[ok], py[ok]
        oa, ob, oc = Fo[fi, 0], Fo[fi, 1], Fo[fi, 2]
        if has_old_alb and alb_src is not None and UVo is not None:
            tuv = a[:, None] * UVo[oa] + b[:, None] * UVo[ob] + c[:, None] * UVo[oc]
            col = _sample_tex_bilinear(alb_src, tuv[:, 0], tuv[:, 1])
            alb_out[py, px] = np.clip(np.rint(col * 255.0), 0, 255).astype(np.uint8)
        elif has_vcol and old_part.COL is not None:
            col = a[:, None] * old_part.COL[oa] + b[:, None] * old_part.COL[ob] + c[:, None] * old_part.COL[oc]
            alb_out[py, px] = np.clip(np.rint(col * 255.0), 0, 255).astype(np.uint8)

        if has_old_nrm and nrm_src is not None and UVo is not None and No is not None and Nn is not None and To is not None and Tn is not None:
            tuv = a[:, None] * UVo[oa] + b[:, None] * UVo[ob] + c[:, None] * UVo[oc]
            ts_o = _sample_tex_bilinear(nrm_src, tuv[:, 0], tuv[:, 1]) * 2.0 - 1.0
            # Reconstruct world-space normal via OLD TBN
            no_v = a[:, None] * No[oa] + b[:, None] * No[ob] + c[:, None] * No[oc]
            no_v /= np.maximum(np.linalg.norm(no_v, axis=1, keepdims=True), 1e-6)
            to_v = a[:, None] * To[oa, :3] + b[:, None] * To[ob, :3] + c[:, None] * To[oc, :3]
            to_v -= no_v * np.sum(to_v * no_v, axis=1, keepdims=True)
            to_v /= np.maximum(np.linalg.norm(to_v, axis=1, keepdims=True), 1e-6)
            wo = np.where((a * To[oa, 3] + b * To[ob, 3] + c * To[oc, 3]) >= 0.0, 1.0, -1.0)[:, None]
            bo_v = np.cross(no_v, to_v) * wo
            nw = to_v * ts_o[:, 0:1] + bo_v * ts_o[:, 1:2] + no_v * np.maximum(ts_o[:, 2:3], 0.05)
            nw /= np.maximum(np.linalg.norm(nw, axis=1, keepdims=True), 1e-6)

            # Project world-space normal into NEW TBN
            na, nb, nc = Fn[fi, 0], Fn[fi, 1], Fn[fi, 2]
            nn_v = a[:, None] * Nn[na] + b[:, None] * Nn[nb] + c[:, None] * Nn[nc]
            nn_v /= np.maximum(np.linalg.norm(nn_v, axis=1, keepdims=True), 1e-6)
            tn_v = a[:, None] * Tn[na, :3] + b[:, None] * Tn[nb, :3] + c[:, None] * Tn[nc, :3]
            tn_v -= nn_v * np.sum(tn_v * nn_v, axis=1, keepdims=True)
            tn_v /= np.maximum(np.linalg.norm(tn_v, axis=1, keepdims=True), 1e-6)
            wn = np.where((a * Tn[na, 3] + b * Tn[nb, 3] + c * Tn[nc, 3]) >= 0.0, 1.0, -1.0)[:, None]
            bn_v = np.cross(nn_v, tn_v) * wn

            ts_nx = np.sum(nw * tn_v, axis=1)
            ts_ny = np.sum(nw * bn_v, axis=1)
            ts_nz = np.maximum(np.sum(nw * nn_v, axis=1), 0.05)
            ts_n = np.column_stack([ts_nx, ts_ny, ts_nz])
            ts_n /= np.maximum(np.linalg.norm(ts_n, axis=1, keepdims=True), 1e-6)
            nrm_out[py, px] = np.clip(np.rint((ts_n * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)

        written[py, px] = True

    # 1. Fast vectorized barycentric pass for small/medium triangles (span <= 14 px)
    small_ids = np.nonzero(max_span <= 14.0)[0]
    if len(small_ids) > 0:
        k = int(np.clip(np.ceil(float(max_span[small_ids].max()) * 1.5), 3, 22))
        su0, sv0 = u0[small_ids], v0[small_ids]
        su1, sv1 = u1[small_ids], v1[small_ids]
        su2, sv2 = u2[small_ids], v2[small_ids]
        for i in range(k + 1):
            ai = i / k
            for j in range(k + 1 - i):
                bj = j / k
                ck = 1.0 - ai - bj
                px = np.rint(ai * su0 + bj * su1 + ck * su2).astype(np.int32)
                py = np.rint(ai * sv0 + bj * sv1 + ck * sv2).astype(np.int32)
                n_s = len(small_ids)
                write_samples(
                    small_ids,
                    np.full(n_s, ai, dtype=np.float32),
                    np.full(n_s, bj, dtype=np.float32),
                    np.full(n_s, ck, dtype=np.float32),
                    px,
                    py,
                )

    # 2. Exact bounding-box pixel rasterizer for large triangles (span > 14 px)
    large_ids = np.nonzero(max_span > 14.0)[0]
    for fi_int in large_ids.tolist():
        x0_f, y0_f = float(u0[fi_int]), float(v0[fi_int])
        x1_f, y1_f = float(u1[fi_int]), float(v1[fi_int])
        x2_f, y2_f = float(u2[fi_int]), float(v2[fi_int])
        bx0 = max(0, int(np.floor(min(x0_f, x1_f, x2_f))))
        bx1 = min(W - 1, int(np.ceil(max(x0_f, x1_f, x2_f))))
        by0 = max(0, int(np.floor(min(y0_f, y1_f, y2_f))))
        by1 = min(H - 1, int(np.ceil(max(y0_f, y1_f, y2_f))))
        denom = (y1_f - y2_f) * (x0_f - x2_f) + (x2_f - x1_f) * (y0_f - y2_f)
        if abs(denom) < 1e-8:
            continue
        gx, gy = np.meshgrid(np.arange(bx0, bx1 + 1, dtype=np.float32), np.arange(by0, by1 + 1, dtype=np.float32))
        gx = gx.reshape(-1)
        gy = gy.reshape(-1)
        a = ((y1_f - y2_f) * (gx - x2_f) + (x2_f - x1_f) * (gy - y2_f)) / denom
        b = ((y2_f - y0_f) * (gx - x2_f) + (x0_f - x2_f) * (gy - y2_f)) / denom
        c = 1.0 - a - b
        inside = (a >= -1e-4) & (b >= -1e-4) & (c >= -1e-4)
        if np.any(inside):
            n_in = int(np.sum(inside))
            write_samples(
                np.full(n_in, fi_int, dtype=np.int32),
                np.clip(a[inside], 0.0, 1.0),
                np.clip(b[inside], 0.0, 1.0),
                np.clip(c[inside], 0.0, 1.0),
                gx[inside].astype(np.int32),
                gy[inside].astype(np.int32),
            )

    if has_old_alb or has_vcol:
        new_part.material.set_albedo_rgb(_dilate_atlas(alb_out, written, passes=4))
    if has_old_nrm:
        new_part.material.set_normal_rgb(_dilate_atlas(nrm_out, written, passes=4))

    return {
        "rebaked": True,
        "tex_size": W,
        "coverage_pct": round(100.0 * float(np.sum(written)) / float(W * H), 2),
    }


def _apply_chart_uvs(
    part: MeshPart,
    chart_id: np.ndarray,
    chart_uv_raw: List[Dict[int, Tuple[float, float]]],
    tex_size: int,
    margin_px: int,
    rebake: bool,
    vertex_key_ids: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Pack chart UV dicts into [0,1]^2, split vertices at chart seams, and optionally rebake PBR textures."""
    n_charts = len(chart_uv_raw)
    sizes: List[Tuple[float, float]] = []
    mins: List[Tuple[float, float]] = []
    for c in range(n_charts):
        pts = chart_uv_raw[c]
        if not pts:
            sizes.append((1e-4, 1e-4))
            mins.append((0.0, 0.0))
            continue
        us = [p[0] for p in pts.values()]
        vs = [p[1] for p in pts.values()]
        u0, u1 = min(us), max(us)
        v0, v1 = min(vs), max(vs)
        mins.append((u0, v0))
        sizes.append((max(u1 - u0, 1e-5), max(v1 - v0, 1e-5)))

    margin = float(max(1, margin_px)) / float(max(tex_size, 256))
    placements, scale = _pack_rectangles_shelf(sizes, margin=margin)

    old_part = part.clone()
    # Split vertices cleanly along new chart boundaries: key = (canonical_or_orig_id, chart_id)
    v_map: Dict[Tuple[int, int], int] = {}
    new_V: List[np.ndarray] = []
    new_UV: List[Tuple[float, float]] = []
    new_COL: List[np.ndarray] = []
    new_F = np.empty_like(part.F)

    F_old = part.F
    for fi in range(len(F_old)):
        c = int(chart_id[fi])
        ox, oy, rot = placements[c]
        u0_c, v0_c = mins[c]
        uv_dict = chart_uv_raw[c]
        for k in range(3):
            ov = int(F_old[fi, k])
            v_id = int(vertex_key_ids[ov]) if vertex_key_ids is not None else ov
            key = (v_id, c)
            nv_idx = v_map.get(key)
            if nv_idx is None:
                nv_idx = len(new_V)
                v_map[key] = nv_idx
                new_V.append(part.V[ov])
                ru, rv = uv_dict[v_id]
                lu = (ru - u0_c) * scale
                lv = (rv - v0_c) * scale
                if rot:
                    # Orientation-preserving +90 deg rotation into [ox, ox + h*s] x [oy, oy + w*s]
                    fu = ox + (sizes[c][1] * scale - lv)
                    fv = oy + lu
                else:
                    fu = ox + lu
                    fv = oy + lv
                new_UV.append((float(np.clip(fu, 0.0, 1.0)), float(np.clip(fv, 0.0, 1.0))))
                if part.COL is not None:
                    new_COL.append(part.COL[ov])
            new_F[fi, k] = nv_idx

    part.V = np.array(new_V, dtype=np.float32)
    part.F = new_F
    part.UV = np.array(new_UV, dtype=np.float32)
    part.COL = np.array(new_COL, dtype=np.float32) if (part.COL is not None and new_COL) else None
    recompute_normals_and_tangents(part)

    rebake_info = _rebake_textures_from_old(old_part, part, tex_size=tex_size) if rebake else {"rebaked": False}
    return {
        "part": part.name,
        "charts": n_charts,
        "verts_after": len(part.V),
        "tris": len(part.F),
        "uv_scale": round(float(scale), 5),
        **rebake_info,
    }


def unwrap_uv_scene(
    scene: SceneModel,
    *,
    part_filter: Optional[str] = None,
    angle_threshold_deg: float = 48.0,
    min_chart_faces: int = 8,
    tex_size: int = 2048,
    margin_px: int = 6,
    rebake: bool = True,
) -> Dict[str, Any]:
    """Generate clean angle-based UV charts with uniform texel density, skyline packing, and PBR texture rebaking."""
    indices = scene.part_indices(part_filter)
    report: List[Dict[str, Any]] = []

    for idx in indices:
        part = scene.parts[idx]
        if len(part.F) == 0:
            continue
        chart_id, chart_normals = _segment_angle_charts(
            part.V,
            part.F,
            angle_threshold_deg=angle_threshold_deg,
            min_chart_faces=min_chart_faces,
        )
        n_charts = len(chart_normals)
        chart_uv_raw: List[Dict[int, Tuple[float, float]]] = [{} for _ in range(n_charts)]

        # Orthonormal tangent basis per chart (aligned to world +Y or +X)
        bases: List[Tuple[np.ndarray, np.ndarray]] = []
        for c in range(n_charts):
            n = chart_normals[c]
            ref = np.array([0.0, 1.0, 0.0]) if abs(n[1]) < 0.90 else np.array([1.0, 0.0, 0.0])
            t1 = np.cross(ref, n)
            t1 /= max(float(np.linalg.norm(t1)), 1e-12)
            t2 = np.cross(n, t1)
            t2 /= max(float(np.linalg.norm(t2)), 1e-12)
            bases.append((t1, t2))

        canon, _, _ = canonical_position_groups(part.V, eps=1e-6)
        V64 = part.V.astype(np.float64)
        for fi, (a, b, c_i) in enumerate(part.F.tolist()):
            cid = int(chart_id[fi])
            t1, t2 = bases[cid]
            d = chart_uv_raw[cid]
            for ov in (a, b, c_i):
                cv = int(canon[ov])
                if cv not in d:
                    p = V64[ov]
                    d[cv] = (float(np.dot(p, t1)), float(np.dot(p, t2)))

        report.append(
            _apply_chart_uvs(
                part,
                chart_id,
                chart_uv_raw,
                tex_size=tex_size,
                margin_px=margin_px,
                rebake=rebake,
                vertex_key_ids=canon,
            )
        )

    return {"ok": True, "op": "uv:unwrap", "parts": report}


def repack_uv_scene(
    scene: SceneModel,
    *,
    part_filter: Optional[str] = None,
    tex_size: int = 2048,
    margin_px: int = 6,
    rebake: bool = True,
) -> Dict[str, Any]:
    """Repack existing UV islands with uniform world texel density and rebake embedded PBR textures."""
    indices = scene.part_indices(part_filter)
    report: List[Dict[str, Any]] = []

    for idx in indices:
        part = scene.parts[idx]
        if part.UV is None or len(part.F) == 0:
            continue
        comp_id, comp_sizes = connected_components_faces(part.F, len(part.V))
        n_charts = len(comp_sizes)
        chart_uv_raw: List[Dict[int, Tuple[float, float]]] = [{} for _ in range(n_charts)]

        # Normalize each island's UV scale to match its true 3D surface area (uniform texel density!)
        V64 = part.V.astype(np.float64)
        UV64 = part.UV.astype(np.float64)
        F = part.F
        a3d = 0.5 * np.linalg.norm(np.cross(V64[F[:, 1]] - V64[F[:, 0]], V64[F[:, 2]] - V64[F[:, 0]]), axis=1)
        du1 = UV64[F[:, 1]] - UV64[F[:, 0]]
        du2 = UV64[F[:, 2]] - UV64[F[:, 0]]
        a2d = 0.5 * np.abs(du1[:, 0] * du2[:, 1] - du1[:, 1] * du2[:, 0])

        c_a3d = np.zeros(n_charts, dtype=np.float64)
        c_a2d = np.zeros(n_charts, dtype=np.float64)
        np.add.at(c_a3d, comp_id, a3d)
        np.add.at(c_a2d, comp_id, a2d)
        c_scale = np.sqrt(np.maximum(c_a3d, 1e-10) / np.maximum(c_a2d, 1e-10))

        for fi, (a, b, c_i) in enumerate(F.tolist()):
            cid = int(comp_id[fi])
            sc = float(c_scale[cid])
            d = chart_uv_raw[cid]
            for ov in (a, b, c_i):
                if ov not in d:
                    d[ov] = (float(UV64[ov, 0] * sc), float(UV64[ov, 1] * sc))

        report.append(_apply_chart_uvs(part, comp_id, chart_uv_raw, tex_size=tex_size, margin_px=margin_px, rebake=rebake))

    return {"ok": True, "op": "uv:repack", "parts": report}
