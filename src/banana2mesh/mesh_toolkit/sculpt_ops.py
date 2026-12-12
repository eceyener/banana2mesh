"""Precision 3D sculpting, bilateral symmetry, boundary hole filling, and surface probing."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from banana2mesh.mesh_toolkit.geometry_ops import _canonical_adjacency_laplacian, _step_laplacian
from banana2mesh.mesh_toolkit.glb_io import (
    MeshPart,
    SceneModel,
    recompute_normals_and_tangents,
)
from banana2mesh.mesh_toolkit.regions import (
    RegionSpec,
    canonical_position_groups,
    select_vertex_weights,
)


def _point_to_segment_closest(pts: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return closest point on segment [p0, p1] and Euclidean distance for each point in pts (N, 3)."""
    ab = p1 - p0
    ab2 = float(np.dot(ab, ab))
    if ab2 < 1e-12:
        closest = np.broadcast_to(p0, pts.shape).copy()
        return closest, np.linalg.norm(pts - p0[None, :], axis=1)
    t = np.clip(((pts - p0[None, :]) @ ab) / ab2, 0.0, 1.0)
    closest = p0[None, :] + t[:, None] * ab[None, :]
    dist = np.linalg.norm(pts - closest, axis=1)
    return closest, dist


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _canonical_normals(c_pos: np.ndarray, Fc: np.ndarray) -> np.ndarray:
    n_c = len(c_pos)
    cn = np.zeros((n_c, 3), dtype=np.float64)
    if len(Fc) == 0:
        cn[:, 1] = 1.0
        return cn
    p0 = c_pos[Fc[:, 0]]
    fn = np.cross(c_pos[Fc[:, 1]] - p0, c_pos[Fc[:, 2]] - p0)
    np.add.at(cn, Fc[:, 0], fn)
    np.add.at(cn, Fc[:, 1], fn)
    np.add.at(cn, Fc[:, 2], fn)
    lens = np.linalg.norm(cn, axis=1, keepdims=True)
    ok = lens[:, 0] > 1e-12
    cn[ok] /= lens[ok]
    cn[~ok] = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return cn


def sculpt_scene(
    scene: SceneModel,
    region: RegionSpec,
    *,
    op: str,
    amount: float = 0.005,
    strength: float = 0.5,
    iters: int = 2,
    delta: Optional[Tuple[float, float, float]] = None,
    line: Optional[Tuple[float, float, float, float, float, float]] = None,
    radius: float = 0.05,
) -> Dict[str, Any]:
    """UV-seam-safe surgical 3D sculpting brushes: push, pull, move, flatten, pinch, sharpen, crease."""
    op_low = op.strip().lower()
    valid_ops = {"push", "pull", "move", "flatten", "pinch", "sharpen", "crease"}
    if op_low not in valid_ops:
        raise ValueError(f"Unknown sculpt op '{op}'. Valid: {', '.join(sorted(valid_ops))}")

    indices = scene.part_indices(region.part)
    report: List[Dict[str, Any]] = []

    for idx in indices:
        part = scene.parts[idx]
        if len(part.V) == 0 or len(part.F) == 0:
            continue

        canon, _, n_canon = canonical_position_groups(part.V, eps=1e-6)
        c_pos, u_edges = _canonical_adjacency_laplacian(part.V, part.F, canon, n_canon)
        orig_c = c_pos.copy()
        Fc = canon[part.F]

        # Build canonical weight mask from RegionSpec and/or --line brush capsule
        if line is not None and not region.has_spatial_filter():
            lp0 = np.array(line[:3], dtype=np.float64)
            lp1 = np.array(line[3:], dtype=np.float64)
            _, ldist = _point_to_segment_closest(c_pos, lp0, lp1)
            eff_r = max(float(radius), 1e-5)
            c_w = 1.0 - _smoothstep(0.0, eff_r, ldist)
        else:
            w_vert = select_vertex_weights(part.V, region).astype(np.float64)
            c_w = np.zeros(n_canon, dtype=np.float64)
            np.maximum.at(c_w, canon, w_vert)
            # If sphere is specified without explicit falloff, apply radial smooth falloff for sculpted brushes
            if region.sphere is not None and region.falloff <= 1e-6:
                sc = np.array(region.sphere[:3], dtype=np.float64)
                sr = max(float(abs(region.sphere[3])), 1e-5)
                d = np.linalg.norm(c_pos - sc[None, :], axis=1)
                c_w = 1.0 - _smoothstep(0.0, sr, d)

        affected = int(np.sum(c_w > 1e-4))
        if affected == 0:
            report.append({"part": part.name, "op": op_low, "affected_verts": 0, "mean_disp": 0.0})
            continue

        if op_low in ("push", "pull"):
            sgn = 1.0 if op_low == "push" else -1.0
            cn = _canonical_normals(c_pos, Fc)
            c_pos = c_pos + cn * (sgn * float(amount) * c_w[:, None])

        elif op_low == "move":
            if delta is None:
                raise ValueError("sculpt --op move requires --delta dx,dy,dz.")
            dv = np.array(delta, dtype=np.float64)
            c_pos = c_pos + dv[None, :] * c_w[:, None]

        elif op_low == "flatten":
            # Weighted PCA best-fit plane of selected vertices (or explicit region.plane)
            s_clamped = float(np.clip(strength, 0.0, 1.0))
            for _ in range(max(1, int(iters))):
                if region.plane is not None:
                    nvec = np.array(region.plane[:3], dtype=np.float64)
                    nlen = max(float(np.linalg.norm(nvec)), 1e-8)
                    nvec /= nlen
                    d_plane = float(region.plane[3]) / nlen
                    signed_d = (c_pos @ nvec) + d_plane
                else:
                    w_sum = float(np.sum(c_w))
                    centroid = np.sum(c_pos * c_w[:, None], axis=0) / max(w_sum, 1e-8)
                    # Weighted average surface normal gives stable plane orientation even on flat sheets
                    cn = _canonical_normals(c_pos, Fc)
                    nvec = np.sum(cn * c_w[:, None], axis=0)
                    nlen = float(np.linalg.norm(nvec))
                    if nlen < 1e-8:
                        break
                    nvec /= nlen
                    signed_d = (c_pos - centroid[None, :]) @ nvec
                c_pos = c_pos - (signed_d * s_clamped * c_w)[:, None] * nvec[None, :]

        elif op_low == "pinch":
            # Pull vertices tangentially toward a 3D line segment (ideal for sword edges/ridges!) or brush center
            s_clamped = float(np.clip(strength, 0.0, 0.85))
            if line is not None:
                lp0 = np.array(line[:3], dtype=np.float64)
                lp1 = np.array(line[3:], dtype=np.float64)
                target, _ = _point_to_segment_closest(c_pos, lp0, lp1)
            elif region.sphere is not None:
                target = np.broadcast_to(np.array(region.sphere[:3], dtype=np.float64), c_pos.shape)
            else:
                w_sum = float(np.sum(c_w))
                ctr = np.sum(c_pos * c_w[:, None], axis=0) / max(w_sum, 1e-8)
                target = np.broadcast_to(ctr, c_pos.shape)
            cn = _canonical_normals(c_pos, Fc)
            vec = target - c_pos
            # Remove normal component so pinch sharpens tangentially without collapsing volume!
            vec_tan = vec - cn * np.sum(vec * cn, axis=1, keepdims=True)
            c_pos = c_pos + vec_tan * (s_clamped * c_w[:, None])

        elif op_low == "sharpen":
            # High-pass unsharp displacement (V + s * (V - L(V))), clamped for numerical stability
            s_clamped = float(np.clip(strength, 0.0, 1.5))
            # Estimate local mean edge length to clamp max displacement safely
            if len(u_edges) > 0:
                mean_e = float(np.mean(np.linalg.norm(c_pos[u_edges[:, 1]] - c_pos[u_edges[:, 0]], axis=1)))
            else:
                mean_e = 0.01
            max_step = 0.45 * mean_e
            for _ in range(max(1, int(iters))):
                blurred = _step_laplacian(c_pos, u_edges, np.ones(n_canon, dtype=np.float64), 0.5)
                detail = c_pos - blurred
                d_len = np.linalg.norm(detail, axis=1, keepdims=True)
                scale_d = np.minimum(1.0, max_step / np.maximum(d_len, 1e-12))
                c_pos = c_pos + detail * scale_d * (s_clamped * c_w[:, None])

        elif op_low == "crease":
            # Carve a sharp V-groove (amount < 0) or raised ridge (amount > 0) along a 3D segment (or sphere center)
            if line is None:
                raise ValueError("sculpt --op crease requires --line x0,y0,z0,x1,y1,z1.")
            lp0 = np.array(line[:3], dtype=np.float64)
            lp1 = np.array(line[3:], dtype=np.float64)
            target, ldist = _point_to_segment_closest(c_pos, lp0, lp1)
            eff_r = max(float(radius), 1e-5)
            # Crisp V-profile: 1 at dist=0, linearly tapering to 0 at dist=eff_r, modulated by region mask
            v_prof = np.clip(1.0 - ldist / eff_r, 0.0, 1.0)
            sharp_w = (v_prof ** 1.4) * c_w
            cn = _canonical_normals(c_pos, Fc)
            # Combine slight tangential pinch toward crease line + normal groove/ridge displacement
            vec = target - c_pos
            vec_tan = vec - cn * np.sum(vec * cn, axis=1, keepdims=True)
            c_pos = c_pos + vec_tan * (0.28 * float(np.clip(strength, 0.0, 1.0)) * sharp_w[:, None])
            c_pos = c_pos + cn * (float(amount) * sharp_w[:, None])

        disp = np.linalg.norm(c_pos - orig_c, axis=1)
        part.V = c_pos[canon].astype(np.float32)
        recompute_normals_and_tangents(part)

        sel_d = disp[c_w > 1e-4]
        report.append(
            {
                "part": part.name,
                "op": op_low,
                "affected_verts": affected,
                "mean_disp": round(float(sel_d.mean()) if len(sel_d) else 0.0, 6),
                "max_disp": round(float(sel_d.max()) if len(sel_d) else 0.0, 6),
            }
        )

    return {"ok": True, "op": f"sculpt:{op_low}", "parts": report}


def _nearest_points_spatial_hash(
    query: np.ndarray,
    ref: np.ndarray,
    cell_size: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy spatial-hash nearest-neighbor search (no scipy required)."""
    if len(query) == 0 or len(ref) == 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64)
    inv = 1.0 / max(cell_size, 1e-5)
    rq = np.floor(ref * inv).astype(np.int64)
    buckets: Dict[Tuple[int, int, int], List[int]] = {}
    for i, (ix, iy, iz) in enumerate(rq.tolist()):
        key = (ix, iy, iz)
        if key not in buckets:
            buckets[key] = [i]
        else:
            buckets[key].append(i)

    qq = np.floor(query * inv).astype(np.int64)
    out_idx = np.zeros(len(query), dtype=np.int32)
    out_dist = np.full(len(query), np.inf, dtype=np.float64)

    offsets_1 = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
    offsets_2 = [
        (dx, dy, dz)
        for dx in range(-2, 3)
        for dy in range(-2, 3)
        for dz in range(-2, 3)
        if max(abs(dx), abs(dy), abs(dz)) == 2
    ]

    for qi, (qx, qy, qz) in enumerate(qq.tolist()):
        pt = query[qi]
        cands: List[int] = []
        for dx, dy, dz in offsets_1:
            b = buckets.get((qx + dx, qy + dy, qz + dz))
            if b:
                cands.extend(b)
        if not cands:
            for dx, dy, dz in offsets_2:
                b = buckets.get((qx + dx, qy + dy, qz + dz))
                if b:
                    cands.extend(b)
        if cands:
            c_arr = np.array(cands, dtype=np.int32)
            d2 = np.sum((ref[c_arr] - pt[None, :]) ** 2, axis=1)
            k = int(np.argmin(d2))
            out_idx[qi] = int(c_arr[k])
            out_dist[qi] = float(np.sqrt(d2[k]))
        else:
            d2 = np.sum((ref - pt[None, :]) ** 2, axis=1)
            k = int(np.argmin(d2))
            out_idx[qi] = k
            out_dist[qi] = float(np.sqrt(d2[k]))

    return out_idx, out_dist


def symmetry_scene(
    scene: SceneModel,
    region: RegionSpec,
    *,
    axis: str = "x",
    source: str = "+",
    plane_offset: float = 0.0,
    blend: float = 1.0,
    max_search_dist: float = 0.08,
) -> Dict[str, Any]:
    """Enforce bilateral symmetry by projecting target-side vertices onto mirrored source-side geometry."""
    ax_map = {"x": 0, "y": 1, "z": 2}
    ax_low = axis.strip().lower()
    if ax_low not in ax_map:
        raise ValueError(f"symmetry --axis must be x, y, or z (got '{axis}')")
    ax = ax_map[ax_low]
    src_pos = source.strip() in ("+", "+1", "pos", "positive", "right")
    b_w = float(np.clip(blend, 0.0, 1.0))

    indices = scene.part_indices(region.part)
    report: List[Dict[str, Any]] = []

    for idx in indices:
        part = scene.parts[idx]
        if len(part.V) == 0:
            continue
        canon, _, n_canon = canonical_position_groups(part.V, eps=1e-6)
        c_pos = np.zeros((n_canon, 3), dtype=np.float64)
        c_cnt = np.zeros(n_canon, dtype=np.float64)
        np.add.at(c_pos, canon, part.V.astype(np.float64))
        np.add.at(c_cnt, canon, 1.0)
        c_pos /= np.maximum(c_cnt[:, None], 1.0)

        w_vert = select_vertex_weights(part.V, region).astype(np.float64)
        c_w = np.zeros(n_canon, dtype=np.float64)
        np.maximum.at(c_w, canon, w_vert)

        coord = c_pos[:, ax] - float(plane_offset)
        src_mask = (coord >= -1e-5) if src_pos else (coord <= 1e-5)
        tgt_mask = ((coord < -1e-5) if src_pos else (coord > 1e-5)) & (c_w > 1e-4)

        src_pts = c_pos[src_mask]
        tgt_ids = np.nonzero(tgt_mask)[0]
        if len(src_pts) == 0 or len(tgt_ids) == 0:
            report.append({"part": part.name, "symmetrized_verts": 0, "mean_disp": 0.0})
            continue

        # Mirror source points across plane_offset
        mirrored_src = src_pts.copy()
        mirrored_src[:, ax] = 2.0 * float(plane_offset) - mirrored_src[:, ax]

        tgt_pts = c_pos[tgt_ids]
        bsize = float(np.max(c_pos.max(axis=0) - c_pos.min(axis=0)))
        cell = max(bsize / 36.0, float(max_search_dist) * 0.5, 1e-3)
        nn_idx, nn_dist = _nearest_points_spatial_hash(tgt_pts, mirrored_src, cell_size=cell)

        valid = nn_dist <= float(max_search_dist)
        valid_tgt = tgt_ids[valid]
        matched = mirrored_src[nn_idx[valid]]
        disp = np.zeros(len(valid_tgt), dtype=np.float64)
        if len(valid_tgt) > 0:
            old_p = c_pos[valid_tgt]
            # Taper blend smoothly near symmetry plane so midline stays C0-continuous
            mid_fade = np.clip(np.abs(old_p[:, ax] - float(plane_offset)) / max(cell * 0.3, 1e-4), 0.0, 1.0)
            eff_w = (b_w * c_w[valid_tgt] * mid_fade)[:, None]
            new_p = old_p * (1.0 - eff_w) + matched * eff_w
            disp = np.linalg.norm(new_p - old_p, axis=1)
            c_pos[valid_tgt] = new_p

        part.V = c_pos[canon].astype(np.float32)
        recompute_normals_and_tangents(part)
        report.append(
            {
                "part": part.name,
                "axis": ax_low,
                "source": "+" if src_pos else "-",
                "symmetrized_verts": int(len(valid_tgt)),
                "mean_disp": round(float(disp.mean()) if len(disp) else 0.0, 6),
                "max_disp": round(float(disp.max()) if len(disp) else 0.0, 6),
            }
        )

    return {"ok": True, "op": "symmetry", "parts": report}


def fill_holes_scene(
    scene: SceneModel,
    *,
    part_filter: Optional[str] = None,
    max_edges: int = 128,
) -> Dict[str, Any]:
    """Detect closed boundary loops (up to max_edges) and cap them with centroid fan triangles."""
    indices = scene.part_indices(part_filter)
    report: List[Dict[str, Any]] = []

    for idx in indices:
        part = scene.parts[idx]
        if len(part.F) == 0:
            continue
        nv = len(part.V)
        canon, _, n_canon = canonical_position_groups(part.V, eps=1e-6)
        # Map each canonical id to a representative original vertex index (for UV/COL inheritance)
        canon_to_orig = np.zeros(n_canon, dtype=np.int32)
        canon_to_orig[canon] = np.arange(nv, dtype=np.int32)

        Fc = canon[part.F]
        # Directed half-edges on canonical vertices
        he_a = np.concatenate([Fc[:, 0], Fc[:, 1], Fc[:, 2]])
        he_b = np.concatenate([Fc[:, 1], Fc[:, 2], Fc[:, 0]])
        u_lo = np.minimum(he_a, he_b).astype(np.int64)
        u_hi = np.maximum(he_a, he_b).astype(np.int64)
        keys = u_lo * np.int64(n_canon) + u_hi
        order = np.argsort(keys, kind="mergesort")
        sk = keys[order]
        chg = np.empty(len(sk) + 1, dtype=bool)
        chg[0] = True
        chg[-1] = True
        chg[1:-1] = sk[1:] != sk[:-1]
        starts = np.nonzero(chg)[0]
        rl = np.diff(starts)
        bnd_pos = order[starts[:-1][rl == 1]]

        if len(bnd_pos) == 0:
            report.append({"part": part.name, "holes_found": 0, "holes_filled": 0, "added_tris": 0})
            continue

        # Boundary half-edge (a -> b) belongs to existing face; hole cap reverses orientation (b -> a)!
        nxt_map: Dict[int, List[int]] = {}
        for pos in bnd_pos.tolist():
            a_c = int(he_a[pos])
            b_c = int(he_b[pos])
            # Hole boundary traverses b_c -> a_c
            nxt_map.setdefault(b_c, []).append(a_c)

        visited_edges: set[Tuple[int, int]] = set()
        loops: List[List[int]] = []
        for start_v, targets in nxt_map.items():
            for tgt_v in targets:
                if (start_v, tgt_v) in visited_edges:
                    continue
                loop = [start_v]
                cur, nxt = start_v, tgt_v
                visited_edges.add((cur, nxt))
                steps = 0
                while nxt != start_v and steps <= max_edges + 2:
                    loop.append(nxt)
                    cands = nxt_map.get(nxt, [])
                    found_next = None
                    for c in cands:
                        if (nxt, c) not in visited_edges:
                            found_next = c
                            break
                    if found_next is None:
                        break
                    visited_edges.add((nxt, found_next))
                    cur, nxt = nxt, found_next
                    steps += 1
                if nxt == start_v and len(loop) >= 3:
                    loops.append(loop)

        new_verts: List[np.ndarray] = []
        new_uvs: List[np.ndarray] = []
        new_cols: List[np.ndarray] = []
        new_faces: List[Tuple[int, int, int]] = []
        filled = 0

        for loop in loops:
            if len(loop) > max_edges:
                continue
            orig_loop = [int(canon_to_orig[c]) for c in loop]
            pts = part.V[orig_loop]
            ctr = pts.mean(axis=0).astype(np.float32)
            ctr_idx = nv + len(new_verts)
            new_verts.append(ctr)
            if part.UV is not None:
                new_uvs.append(part.UV[orig_loop].mean(axis=0).astype(np.float32))
            if part.COL is not None:
                new_cols.append(part.COL[orig_loop].mean(axis=0).astype(np.float32))
            L = len(orig_loop)
            for k in range(L):
                new_faces.append((orig_loop[k], orig_loop[(k + 1) % L], ctr_idx))
            filled += 1

        if new_faces:
            part.V = np.vstack([part.V, np.array(new_verts, dtype=np.float32)])
            part.F = np.vstack([part.F, np.array(new_faces, dtype=np.int32)])
            if part.UV is not None and new_uvs:
                part.UV = np.vstack([part.UV, np.array(new_uvs, dtype=np.float32)])
            if part.COL is not None and new_cols:
                part.COL = np.vstack([part.COL, np.array(new_cols, dtype=np.float32)])
            recompute_normals_and_tangents(part)

        report.append(
            {
                "part": part.name,
                "holes_found": len(loops),
                "holes_filled": filled,
                "added_tris": len(new_faces),
            }
        )

    return {"ok": True, "op": "fill-holes", "parts": report}


def _sample_part_color_at_uv(part: MeshPart, uv: np.ndarray) -> Optional[List[int]]:
    if part.material.albedo_png is None:
        return None
    rgb = part.material.get_albedo_rgb()
    if rgb is None:
        return None
    h, w, _ = rgb.shape
    ix = int(np.clip(round(float(uv[0]) * (w - 1)), 0, w - 1))
    iy = int(np.clip(round(float(uv[1]) * (h - 1)), 0, h - 1))
    return [int(rgb[iy, ix, 0]), int(rgb[iy, ix, 1]), int(rgb[iy, ix, 2])]


def probe_scene(
    scene: SceneModel,
    *,
    part_filter: Optional[str] = None,
    point: Optional[Tuple[float, float, float]] = None,
    ray: Optional[Tuple[float, float, float, float, float, float]] = None,
    slice_axis: Optional[str] = None,
    slice_value: Optional[float] = None,
    slice_band: float = 0.015,
) -> Dict[str, Any]:
    """Exact millimeter-level 3D surface probe (nearest point, raycast hit, or axis cross-section slice)."""
    indices = scene.part_indices(part_filter)
    result: Dict[str, Any] = {"ok": True, "op": "probe"}

    if point is not None:
        q = np.array(point, dtype=np.float64)
        best: Optional[Dict[str, Any]] = None
        for idx in indices:
            part = scene.parts[idx]
            if len(part.V) == 0:
                continue
            part.ensure_normals()
            d2 = np.sum((part.V.astype(np.float64) - q[None, :]) ** 2, axis=1)
            vi = int(np.argmin(d2))
            dist = float(np.sqrt(d2[vi]))
            if best is None or dist < best["distance"]:
                uv_val = [round(float(x), 5) for x in part.UV[vi]] if part.UV is not None else None
                col_rgb = _sample_part_color_at_uv(part, part.UV[vi]) if part.UV is not None else None
                best = {
                    "part": part.name,
                    "vertex_index": vi,
                    "distance": round(dist, 6),
                    "surface_point": [round(float(x), 5) for x in part.V[vi]],
                    "normal": [round(float(x), 4) for x in part.N[vi]] if part.N is not None else None,
                    "uv": uv_val,
                    "albedo_rgb": col_rgb,
                }
        result["nearest"] = best

    if ray is not None:
        ro = np.array(ray[:3], dtype=np.float64)
        rd = np.array(ray[3:], dtype=np.float64)
        rd_len = float(np.linalg.norm(rd))
        if rd_len < 1e-8:
            raise ValueError("--ray direction vector cannot be zero.")
        rd /= rd_len

        best_hit: Optional[Dict[str, Any]] = None
        for idx in indices:
            part = scene.parts[idx]
            if len(part.F) == 0:
                continue
            part.ensure_normals()
            V64 = part.V.astype(np.float64)
            v0 = V64[part.F[:, 0]]
            v1 = V64[part.F[:, 1]]
            v2 = V64[part.F[:, 2]]
            e1 = v1 - v0
            e2 = v2 - v0
            h = np.cross(rd[None, :], e2)
            a = np.sum(e1 * h, axis=1)
            ok = np.abs(a) > 1e-10
            if not np.any(ok):
                continue
            f = np.zeros_like(a)
            f[ok] = 1.0 / a[ok]
            s = ro[None, :] - v0
            u = f * np.sum(s * h, axis=1)
            q_v = np.cross(s, e1)
            v = f * np.sum(rd[None, :] * q_v, axis=1)
            t = f * np.sum(e2 * q_v, axis=1)
            hit = ok & (u >= -1e-6) & (v >= -1e-6) & ((u + v) <= 1.0 + 1e-6) & (t > 1e-6)
            if not np.any(hit):
                continue
            hit_ids = np.nonzero(hit)[0]
            k = int(np.argmin(t[hit_ids]))
            fi = int(hit_ids[k])
            t_val = float(t[fi])
            if best_hit is None or t_val < best_hit["t"]:
                bu, bv = float(u[fi]), float(v[fi])
                bw = 1.0 - bu - bv
                ia, ib, ic = int(part.F[fi, 0]), int(part.F[fi, 1]), int(part.F[fi, 2])
                hp = ro + rd * t_val
                assert part.N is not None
                hn = bw * part.N[ia] + bu * part.N[ib] + bv * part.N[ic]
                hn /= max(float(np.linalg.norm(hn)), 1e-8)
                huv = (bw * part.UV[ia] + bu * part.UV[ib] + bv * part.UV[ic]) if part.UV is not None else None
                hcol = _sample_part_color_at_uv(part, huv) if huv is not None else None
                best_hit = {
                    "part": part.name,
                    "face_index": fi,
                    "t": round(t_val, 6),
                    "hit_point": [round(float(x), 5) for x in hp],
                    "normal": [round(float(x), 4) for x in hn],
                    "uv": [round(float(x), 5) for x in huv] if huv is not None else None,
                    "albedo_rgb": hcol,
                }
        result["ray_hit"] = best_hit

    if slice_axis is not None and slice_value is not None:
        ax_map = {"x": 0, "y": 1, "z": 2}
        ax = ax_map[slice_axis.strip().lower()]
        slices: List[Dict[str, Any]] = []
        for idx in indices:
            part = scene.parts[idx]
            if len(part.V) == 0:
                continue
            mask = np.abs(part.V[:, ax] - float(slice_value)) <= float(slice_band)
            pts = part.V[mask]
            if len(pts) == 0:
                slices.append({"part": part.name, "vertices_in_slice": 0})
                continue
            smin = pts.min(axis=0)
            smax = pts.max(axis=0)
            slices.append(
                {
                    "part": part.name,
                    "vertices_in_slice": int(len(pts)),
                    "bbox_min": [round(float(x), 4) for x in smin],
                    "bbox_max": [round(float(x), 4) for x in smax],
                    "size": [round(float(x), 4) for x in (smax - smin)],
                    "center": [round(float(x), 4) for x in (0.5 * (smin + smax))],
                }
            )
        result["slice"] = {"axis": slice_axis.lower(), "value": float(slice_value), "band": float(slice_band), "parts": slices}

    return result
