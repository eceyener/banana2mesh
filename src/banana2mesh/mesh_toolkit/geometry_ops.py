"""UV-seam-safe 3D geometry post-processing operations (clean, smooth, clip, transform, QEM decimate)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from banana2mesh.mesh_toolkit.glb_io import (
    MeshPart,
    SceneModel,
    recompute_normals_and_tangents,
)
from banana2mesh.mesh_toolkit.inspect_ops import connected_components_faces
from banana2mesh.mesh_toolkit.regions import (
    RegionSpec,
    canonical_position_groups,
    select_vertex_weights,
)


def compact_part_faces(part: MeshPart, keep_face_mask: np.ndarray) -> Tuple[int, int]:
    """Filter faces by boolean mask and drop unreferenced vertices. Returns (removed_tris, removed_verts)."""
    old_f = len(part.F)
    old_v = len(part.V)
    keep = np.asarray(keep_face_mask, dtype=bool)
    F_new = part.F[keep]
    if len(F_new) == 0:
        part.V = np.zeros((0, 3), dtype=np.float32)
        part.F = np.zeros((0, 3), dtype=np.int32)
        if part.N is not None:
            part.N = np.zeros((0, 3), dtype=np.float32)
        if part.UV is not None:
            part.UV = np.zeros((0, 2), dtype=np.float32)
        if part.TAN is not None:
            part.TAN = np.zeros((0, 4), dtype=np.float32)
        if part.COL is not None:
            part.COL = np.zeros((0, 3), dtype=np.float32)
        return old_f, old_v

    used_v = np.unique(F_new.reshape(-1))
    remap = np.full(old_v, -1, dtype=np.int32)
    remap[used_v] = np.arange(len(used_v), dtype=np.int32)

    part.V = part.V[used_v]
    part.F = remap[F_new]
    if part.N is not None and len(part.N) == old_v:
        part.N = part.N[used_v]
    if part.UV is not None and len(part.UV) == old_v:
        part.UV = part.UV[used_v]
    if part.TAN is not None and len(part.TAN) == old_v:
        part.TAN = part.TAN[used_v]
    if part.COL is not None and len(part.COL) == old_v:
        part.COL = part.COL[used_v]

    return old_f - len(part.F), old_v - len(part.V)


def _canonical_adjacency_laplacian(
    V: np.ndarray,
    F: np.ndarray,
    canon: np.ndarray,
    n_canon: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute canonical unique positions (n_canon, 3) and umbrella-Laplacian neighbor averages."""
    # Canonical position = mean of vertices in each group
    c_pos = np.zeros((n_canon, 3), dtype=np.float64)
    c_cnt = np.zeros(n_canon, dtype=np.float64)
    np.add.at(c_pos, canon, V.astype(np.float64))
    np.add.at(c_cnt, canon, 1.0)
    c_pos /= np.maximum(c_cnt[:, None], 1.0)

    Fc = canon[F]
    e0 = Fc[:, [0, 1]]
    e1 = Fc[:, [1, 2]]
    e2 = Fc[:, [2, 0]]
    edges = np.vstack([e0, e1, e2])
    edges = np.sort(edges, axis=1)
    # Remove self loops and deduplicate undirected edges
    valid = edges[:, 0] != edges[:, 1]
    edges = edges[valid]
    if len(edges) == 0:
        return c_pos, np.zeros((0, 2), dtype=np.int32)
    keys = edges[:, 0].astype(np.int64) * np.int64(n_canon) + edges[:, 1].astype(np.int64)
    _, uidx = np.unique(keys, return_index=True)
    return c_pos, edges[uidx].astype(np.int32)


def _step_laplacian(c_pos: np.ndarray, u_edges: np.ndarray, weight: np.ndarray, factor: float) -> np.ndarray:
    """Single damped umbrella-Laplacian step over canonical vertices."""
    n = len(c_pos)
    if len(u_edges) == 0:
        return c_pos
    nbr_sum = np.zeros_like(c_pos)
    nbr_deg = np.zeros(n, dtype=np.float64)
    a = u_edges[:, 0]
    b = u_edges[:, 1]
    np.add.at(nbr_sum, a, c_pos[b])
    np.add.at(nbr_sum, b, c_pos[a])
    np.add.at(nbr_deg, a, 1.0)
    np.add.at(nbr_deg, b, 1.0)
    has_nbr = nbr_deg > 0
    avg = c_pos.copy()
    avg[has_nbr] = nbr_sum[has_nbr] / nbr_deg[has_nbr, None]
    return c_pos + (avg - c_pos) * (factor * weight[:, None])


def clean_scene(
    scene: SceneModel,
    *,
    part_filter: Optional[str] = None,
    remove_floaters: bool = True,
    min_component_ratio: float = 0.005,
    keep_largest: Optional[int] = None,
    remove_degenerate: bool = True,
    fix_folds: bool = False,
    fold_angle_deg: float = 165.0,
    fold_iters: int = 3,
    weld_eps: float = 0.0,
    recompute_normals: bool = True,
) -> Dict[str, Any]:
    """Clean topology hygiene issues (floaters, degenerates, duplicates, micro-folds, UV-safe weld)."""
    indices = scene.part_indices(part_filter)
    report: List[Dict[str, Any]] = []

    for idx in indices:
        part = scene.parts[idx]
        if len(part.F) == 0:
            continue
        init_tris = len(part.F)
        init_verts = len(part.V)
        removed_degen = 0
        removed_dup = 0
        removed_floaters = 0
        removed_islands = 0
        relaxed_fold_verts = 0
        welded_verts = 0

        # 1. Remove degenerate & duplicate faces
        if remove_degenerate:
            V = part.V
            F = part.F
            p0 = V[F[:, 0]].astype(np.float64)
            p1 = V[F[:, 1]].astype(np.float64)
            p2 = V[F[:, 2]].astype(np.float64)
            areas = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
            ok_area = (areas >= 1e-12) & (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])
            removed_degen = int(np.sum(~ok_area))

            # Duplicate unordered triangles
            sf = np.sort(F, axis=1)
            dt_f = np.dtype([("a", np.int32), ("b", np.int32), ("c", np.int32)])
            _, first_idx = np.unique(np.ascontiguousarray(sf).view(dt_f), return_index=True)
            ok_dup = np.zeros(len(F), dtype=bool)
            ok_dup[first_idx] = True
            removed_dup = int(np.sum(ok_area & ~ok_dup))

            keep = ok_area & ok_dup
            if not np.all(keep):
                compact_part_faces(part, keep)

        # 2. Remove disconnected floating debris islands (UV-seam-safe via canonical positions)
        if remove_floaters and len(part.F) > 0:
            canon, _, n_canon = canonical_position_groups(part.V, eps=1e-6)
            comp_id, comp_sizes = connected_components_faces(canon[part.F], n_canon)
            if len(comp_sizes) > 1:
                if keep_largest is not None and keep_largest > 0:
                    keep_cids = set(range(min(keep_largest, len(comp_sizes))))
                else:
                    min_faces = max(1, int(round(len(part.F) * float(min_component_ratio))))
                    keep_cids = {0}
                    for cid, sz in enumerate(comp_sizes):
                        if sz >= min_faces:
                            keep_cids.add(cid)
                keep_mask = np.isin(comp_id, list(keep_cids))
                removed_islands = len(comp_sizes) - len(keep_cids)
                if not np.all(keep_mask):
                    removed_floaters, _ = compact_part_faces(part, keep_mask)

        # 3. Optional UV-safe spatial vertex weld
        if weld_eps > 0.0 and len(part.V) > 0:
            scale = 1.0 / float(weld_eps)
            q_pos = np.rint(part.V.astype(np.float64) * scale).astype(np.int64)
            if part.UV is not None and len(part.UV) == len(part.V):
                q_uv = np.rint(part.UV.astype(np.float64) * 10000.0).astype(np.int64)
                key_arr = np.ascontiguousarray(np.hstack([q_pos, q_uv]))
                dt = np.dtype([(f"c{k}", np.int64) for k in range(5)])
            else:
                key_arr = np.ascontiguousarray(q_pos)
                dt = np.dtype([(f"c{k}", np.int64) for k in range(3)])
            _, uniq_idx, inv = np.unique(key_arr.view(dt).reshape(-1), return_index=True, return_inverse=True)
            if len(uniq_idx) < len(part.V):
                welded_verts = len(part.V) - len(uniq_idx)
                part.V = part.V[uniq_idx]
                part.F = inv[part.F].astype(np.int32)
                if part.N is not None:
                    part.N = part.N[uniq_idx]
                if part.UV is not None:
                    part.UV = part.UV[uniq_idx]
                if part.TAN is not None:
                    part.TAN = part.TAN[uniq_idx]
                if part.COL is not None:
                    part.COL = part.COL[uniq_idx]
                # Drop any newly collapsed faces
                F = part.F
                keep = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])
                if not np.all(keep):
                    compact_part_faces(part, keep)

        # 4. Relax isolated micro-fold spike vertices (> fold_angle_deg dihedral)
        if fix_folds and len(part.F) > 0 and fold_iters > 0:
            canon, _, n_canon = canonical_position_groups(part.V, eps=1e-6)
            c_pos, u_edges = _canonical_adjacency_laplacian(part.V, part.F, canon, n_canon)
            Fc = canon[part.F]
            cos_thresh = float(np.cos(np.radians(fold_angle_deg)))
            for _ in range(fold_iters):
                p0 = c_pos[Fc[:, 0]]
                fn = np.cross(c_pos[Fc[:, 1]] - p0, c_pos[Fc[:, 2]] - p0)
                fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
                ok = fn_len[:, 0] > 1e-12
                fn[ok] /= fn_len[ok]

                e0 = np.sort(Fc[:, [0, 1]], axis=1)
                e1 = np.sort(Fc[:, [1, 2]], axis=1)
                e2 = np.sort(Fc[:, [2, 0]], axis=1)
                all_e = np.vstack([e0, e1, e2]).astype(np.int64)
                fids = np.tile(np.arange(len(Fc), dtype=np.int32), 3)
                keys = all_e[:, 0] * np.int64(n_canon) + all_e[:, 1]
                order = np.argsort(keys, kind="mergesort")
                sk = keys[order]
                sf = fids[order]
                se = all_e[order]
                chg = np.empty(len(sk) + 1, dtype=bool)
                chg[0] = True
                chg[-1] = True
                chg[1:-1] = sk[1:] != sk[:-1]
                starts = np.nonzero(chg)[0]
                rl = np.diff(starts)
                pidx = starts[:-1][rl == 2]
                if len(pidx) == 0:
                    break
                fa = sf[pidx]
                fb = sf[pidx + 1]
                bv = ok[fa] & ok[fb]
                dots = np.sum(fn[fa[bv]] * fn[fb[bv]], axis=1)
                bad_e = se[pidx[bv]][dots < cos_thresh]
                if len(bad_e) == 0:
                    break
                w = np.zeros(n_canon, dtype=np.float64)
                w[bad_e[:, 0]] = 1.0
                w[bad_e[:, 1]] = 1.0
                relaxed_fold_verts = max(relaxed_fold_verts, int(np.sum(w > 0)))
                c_pos = _step_laplacian(c_pos, u_edges, w, 0.45)
            part.V = c_pos[canon].astype(np.float32)

        if recompute_normals:
            recompute_normals_and_tangents(part)

        report.append(
            {
                "part": part.name,
                "tris_before": init_tris,
                "tris_after": len(part.F),
                "verts_before": init_verts,
                "verts_after": len(part.V),
                "removed_degenerate_tris": removed_degen,
                "removed_duplicate_tris": removed_dup,
                "removed_floating_islands": removed_islands,
                "removed_floater_tris": removed_floaters,
                "welded_verts": welded_verts,
                "relaxed_fold_verts": relaxed_fold_verts,
            }
        )

    return {"ok": True, "op": "clean", "parts": report}


def smooth_scene(
    scene: SceneModel,
    region: RegionSpec,
    *,
    iterations: int = 5,
    lam: float = 0.50,
    mu: float = -0.53,
    mode: str = "taubin",
    preserve_creases_deg: Optional[float] = None,
) -> Dict[str, Any]:
    """Volume-preserving Taubin (or Laplacian) smoothing on canonical positions (never tears UV seams)."""
    indices = scene.part_indices(region.part)
    report: List[Dict[str, Any]] = []

    for idx in indices:
        part = scene.parts[idx]
        if len(part.V) == 0 or len(part.F) == 0:
            continue
        w_vert = select_vertex_weights(part.V, region).astype(np.float64)
        affected = int(np.sum(w_vert > 1e-4))
        if affected == 0:
            report.append({"part": part.name, "affected_verts": 0, "mean_disp": 0.0})
            continue

        canon, _, n_canon = canonical_position_groups(part.V, eps=1e-6)
        c_pos, u_edges = _canonical_adjacency_laplacian(part.V, part.F, canon, n_canon)
        orig_c = c_pos.copy()

        # Project per-vertex weights onto canonical vertices (max weight)
        c_w = np.zeros(n_canon, dtype=np.float64)
        np.maximum.at(c_w, canon, w_vert)

        # Optional sharp-crease preservation: dampen smoothing on vertices touching sharp dihedral edges
        if preserve_creases_deg is not None and preserve_creases_deg > 0.0:
            Fc = canon[part.F]
            p0 = c_pos[Fc[:, 0]]
            fn = np.cross(c_pos[Fc[:, 1]] - p0, c_pos[Fc[:, 2]] - p0)
            fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
            ok = fn_len[:, 0] > 1e-12
            fn[ok] /= fn_len[ok]

            e0 = np.sort(Fc[:, [0, 1]], axis=1)
            e1 = np.sort(Fc[:, [1, 2]], axis=1)
            e2 = np.sort(Fc[:, [2, 0]], axis=1)
            all_e = np.vstack([e0, e1, e2]).astype(np.int64)
            fids = np.tile(np.arange(len(Fc), dtype=np.int32), 3)
            keys = all_e[:, 0] * np.int64(n_canon) + all_e[:, 1]
            order = np.argsort(keys, kind="mergesort")
            sk = keys[order]
            sf = fids[order]
            se = all_e[order]
            chg = np.empty(len(sk) + 1, dtype=bool)
            chg[0] = True
            chg[-1] = True
            chg[1:-1] = sk[1:] != sk[:-1]
            starts = np.nonzero(chg)[0]
            rl = np.diff(starts)
            pidx = starts[:-1][rl == 2]
            if len(pidx) > 0:
                fa = sf[pidx]
                fb = sf[pidx + 1]
                bv = ok[fa] & ok[fb]
                dots = np.sum(fn[fa[bv]] * fn[fb[bv]], axis=1)
                cos_c = float(np.cos(np.radians(preserve_creases_deg)))
                crease_e = se[pidx[bv]][dots < cos_c]
                if len(crease_e) > 0:
                    c_w[crease_e[:, 0]] *= 0.08
                    c_w[crease_e[:, 1]] *= 0.08

        for _ in range(max(1, int(iterations))):
            c_pos = _step_laplacian(c_pos, u_edges, c_w, float(lam))
            if mode.lower() == "taubin":
                c_pos = _step_laplacian(c_pos, u_edges, c_w, float(mu))

        disp = np.linalg.norm(c_pos - orig_c, axis=1)
        part.V = c_pos[canon].astype(np.float32)
        recompute_normals_and_tangents(part)

        sel_disp = disp[c_w > 1e-4]
        report.append(
            {
                "part": part.name,
                "mode": mode,
                "iterations": int(iterations),
                "affected_verts": affected,
                "mean_disp": round(float(sel_disp.mean()) if len(sel_disp) else 0.0, 6),
                "max_disp": round(float(sel_disp.max()) if len(sel_disp) else 0.0, 6),
            }
        )

    return {"ok": True, "op": "smooth", "parts": report}


def clip_scene(
    scene: SceneModel,
    region: RegionSpec,
) -> Dict[str, Any]:
    """Delete triangles whose centroids fall inside `region` (use invert=True to keep ONLY inside)."""
    if not region.has_spatial_filter():
        raise ValueError("clip requires at least one spatial selector (--box, --sphere, --y-range, or --plane).")
    indices = scene.part_indices(region.part)
    report: List[Dict[str, Any]] = []

    for idx in indices:
        part = scene.parts[idx]
        if len(part.F) == 0:
            continue
        centroids = (part.V[part.F[:, 0]] + part.V[part.F[:, 1]] + part.V[part.F[:, 2]]) / 3.0
        sel = select_vertex_weights(centroids, region) > 0.5
        keep = ~sel
        rem_f, rem_v = compact_part_faces(part, keep)
        if rem_f > 0 and len(part.F) > 0:
            recompute_normals_and_tangents(part)
        report.append(
            {
                "part": part.name,
                "removed_tris": int(rem_f),
                "removed_verts": int(rem_v),
                "remaining_tris": len(part.F),
            }
        )

    return {"ok": True, "op": "clip", "parts": report}


def _euler_xyz_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = np.radians([rx_deg, ry_deg, rz_deg])
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def transform_scene(
    scene: SceneModel,
    *,
    part_filter: Optional[str] = None,
    center: bool = False,
    center_xz: bool = False,
    ground: bool = False,
    normalize_height: Optional[float] = None,
    translate: Optional[Tuple[float, float, float]] = None,
    rotate_deg: Optional[Tuple[float, float, float]] = None,
    scale: Optional[Tuple[float, float, float]] = None,
) -> Dict[str, Any]:
    """Apply exact 3D transforms (rotate, scale, normalize-height, center, ground, translate)."""
    indices = scene.part_indices(part_filter)
    sel_verts = [scene.parts[i].V for i in indices if len(scene.parts[i].V) > 0]
    if not sel_verts:
        return {"ok": True, "op": "transform", "parts": []}

    bmin_before = np.min([v.min(axis=0) for v in sel_verts], axis=0).astype(np.float64)
    bmax_before = np.max([v.max(axis=0) for v in sel_verts], axis=0).astype(np.float64)
    pivot = 0.5 * (bmin_before + bmax_before)

    # 1. Rotation around selection center
    if rotate_deg is not None and any(abs(a) > 1e-6 for a in rotate_deg):
        R = _euler_xyz_matrix(*rotate_deg)
        for i in indices:
            p = scene.parts[i]
            if len(p.V) == 0:
                continue
            p.V = ((p.V.astype(np.float64) - pivot) @ R.T + pivot).astype(np.float32)
            if p.N is not None:
                p.N = (p.N.astype(np.float64) @ R.T).astype(np.float32)
            if p.TAN is not None:
                t3 = (p.TAN[:, :3].astype(np.float64) @ R.T).astype(np.float32)
                p.TAN = np.column_stack([t3, p.TAN[:, 3]]).astype(np.float32)

    # 2. Scale (explicit or normalize_height)
    svec = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    if scale is not None:
        svec *= np.array(scale, dtype=np.float64)
    if normalize_height is not None and normalize_height > 0.0:
        cur_vs = [scene.parts[i].V for i in indices if len(scene.parts[i].V) > 0]
        cur_min_y = min(float(v[:, 1].min()) for v in cur_vs)
        cur_max_y = max(float(v[:, 1].max()) for v in cur_vs)
        h = max(cur_max_y - cur_min_y, 1e-6)
        svec *= float(normalize_height) / h

    if not np.allclose(svec, [1.0, 1.0, 1.0], atol=1e-7):
        cur_vs = [scene.parts[i].V for i in indices if len(scene.parts[i].V) > 0]
        p_c = 0.5 * (
            np.min([v.min(axis=0) for v in cur_vs], axis=0)
            + np.max([v.max(axis=0) for v in cur_vs], axis=0)
        ).astype(np.float64)
        flip_winding = float(svec[0] * svec[1] * svec[2]) < 0.0
        for i in indices:
            p = scene.parts[i]
            if len(p.V) == 0:
                continue
            p.V = ((p.V.astype(np.float64) - p_c) * svec + p_c).astype(np.float32)
            if flip_winding and len(p.F) > 0:
                p.F = p.F[:, [0, 2, 1]].copy()
            recompute_normals_and_tangents(p)

    # 3. Center / Ground / Translate
    shift = np.zeros(3, dtype=np.float64)
    cur_vs = [scene.parts[i].V for i in indices if len(scene.parts[i].V) > 0]
    c_min = np.min([v.min(axis=0) for v in cur_vs], axis=0).astype(np.float64)
    c_max = np.max([v.max(axis=0) for v in cur_vs], axis=0).astype(np.float64)
    c_mid = 0.5 * (c_min + c_max)

    if center:
        shift -= c_mid
    elif center_xz:
        shift[0] -= c_mid[0]
        shift[2] -= c_mid[2]
    if ground:
        shift[1] = -c_min[1]
    if translate is not None:
        shift += np.array(translate, dtype=np.float64)

    if np.linalg.norm(shift) > 1e-9:
        s32 = shift.astype(np.float32)
        for i in indices:
            p = scene.parts[i]
            if len(p.V) > 0:
                p.V = p.V + s32

    bmin_after, bmax_after = scene.bbox()
    return {
        "ok": True,
        "op": "transform",
        "parts_affected": [scene.parts[i].name for i in indices],
        "bbox_before": [
            [round(float(x), 4) for x in bmin_before],
            [round(float(x), 4) for x in bmax_before],
        ],
        "bbox_after": [
            [round(float(x), 4) for x in bmin_after],
            [round(float(x), 4) for x in bmax_after],
        ],
    }


def _compute_vertex_quadrics(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Compute per-vertex symmetric 4x4 Garland-Heckbert quadrics packed as (N, 10) float64."""
    nv = len(V)
    Q = np.zeros((nv, 10), dtype=np.float64)
    if len(F) == 0:
        return Q

    p0 = V[F[:, 0]].astype(np.float64)
    p1 = V[F[:, 1]].astype(np.float64)
    p2 = V[F[:, 2]].astype(np.float64)
    fn = np.cross(p1 - p0, p2 - p0)
    lens = np.linalg.norm(fn, axis=1, keepdims=True)
    ok = lens[:, 0] > 1e-12
    fn_u = np.zeros_like(fn)
    fn_u[ok] = fn[ok] / lens[ok]
    # Weight plane quadric by triangle area (0.5 * |cross|) for scale-consistent QEM
    w = (0.5 * lens[:, 0])
    a = fn_u[:, 0]
    b = fn_u[:, 1]
    c = fn_u[:, 2]
    d = -np.sum(fn_u * p0, axis=1)

    qf = np.column_stack(
        [
            a * a, a * b, a * c, a * d,
            b * b, b * c, b * d,
            c * c, c * d,
            d * d,
        ]
    ) * w[:, None]

    for col in range(3):
        np.add.at(Q, F[:, col], qf)
    return Q


def _eval_quadric_cost(Q10: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Evaluate v^T Q v for batched (K, 10) quadrics and (K, 3) points."""
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    return (
        Q10[:, 0] * x * x
        + 2.0 * Q10[:, 1] * x * y
        + 2.0 * Q10[:, 2] * x * z
        + 2.0 * Q10[:, 3] * x
        + Q10[:, 4] * y * y
        + 2.0 * Q10[:, 5] * y * z
        + 2.0 * Q10[:, 6] * y
        + Q10[:, 7] * z * z
        + 2.0 * Q10[:, 8] * z
        + Q10[:, 9]
    )


def _decimate_part_qem(
    part: MeshPart,
    target_tris: int,
    preserve_seams: bool = True,
) -> Dict[str, Any]:
    """UV-seam-safe vectorized independent-set Garland-Heckbert QEM edge-collapse decimation."""
    init_tris = len(part.F)
    init_verts = len(part.V)
    if init_tris <= target_tris or target_tris < 4:
        return {"part": part.name, "tris_before": init_tris, "tris_after": init_tris, "verts_after": init_verts}

    V = part.V.astype(np.float64).copy()
    F = part.F.astype(np.int32).copy()
    UV = part.UV.astype(np.float64).copy() if part.UV is not None else None
    COL = part.COL.astype(np.float64).copy() if part.COL is not None else None
    nv = len(V)

    # Identify seam-split vertices & open-boundary vertices so UV chart boundaries NEVER tear open!
    canon, counts, _ = canonical_position_groups(part.V, eps=1e-6)
    locked = np.zeros(nv, dtype=bool)
    if preserve_seams:
        # Lock UV chart seam vertices (any vertex sharing a 3D position with another UV vertex)
        locked |= counts[canon] > 1
        # Also lock geometric boundary vertices (edges belonging to only 1 triangle)
        e0 = np.sort(F[:, [0, 1]], axis=1)
        e1 = np.sort(F[:, [1, 2]], axis=1)
        e2 = np.sort(F[:, [2, 0]], axis=1)
        ae = np.vstack([e0, e1, e2]).astype(np.int64)
        keys = ae[:, 0] * np.int64(nv) + ae[:, 1]
        order = np.argsort(keys, kind="mergesort")
        sk = keys[order]
        se = ae[order]
        chg = np.empty(len(sk) + 1, dtype=bool)
        chg[0] = True
        chg[-1] = True
        chg[1:-1] = sk[1:] != sk[:-1]
        starts = np.nonzero(chg)[0]
        rl = np.diff(starts)
        bnd_e = se[starts[:-1][rl == 1]]
        if len(bnd_e) > 0:
            locked[bnd_e[:, 0]] = True
            locked[bnd_e[:, 1]] = True

    Q = _compute_vertex_quadrics(V, F)
    # Add small regularization to prevent degenerate solves
    Q[:, 0] += 1e-10
    Q[:, 4] += 1e-10
    Q[:, 7] += 1e-10

    max_passes = 40
    for _ in range(max_passes):
        cur_tris = len(F)
        if cur_tris <= target_tris:
            break
        need_remove = cur_tris - target_tris
        # Each interior edge collapse removes ~2 triangles
        batch_cap = max(1, min(int(need_remove * 0.55) + 1, max(32, cur_tris // 6)))

        # Unique undirected edges
        e0 = np.sort(F[:, [0, 1]], axis=1)
        e1 = np.sort(F[:, [1, 2]], axis=1)
        e2 = np.sort(F[:, [2, 0]], axis=1)
        edges = np.vstack([e0, e1, e2])
        valid = edges[:, 0] != edges[:, 1]
        edges = edges[valid]
        if len(edges) == 0:
            break

        # Exclude edges where BOTH endpoints are locked, or where collapsing moves a locked vertex
        u = edges[:, 0]
        v = edges[:, 1]
        both_locked = locked[u] & locked[v]
        edges = edges[~both_locked]
        if len(edges) == 0:
            break

        keys = edges[:, 0].astype(np.int64) * np.int64(nv) + edges[:, 1].astype(np.int64)
        _, uidx = np.unique(keys, return_index=True)
        edges = edges[uidx]
        u = edges[:, 0]
        v = edges[:, 1]

        # Batch QEM cost evaluation
        Qe = Q[u] + Q[v]
        # Candidate points: u, v, and midpoint (or locked endpoint when one side is locked!)
        pu = V[u]
        pv = V[v]
        pm = 0.5 * (pu + pv)

        # Solve 3x3 linear system A * x = -b where A is symmetric upper 3x3 of Qe
        A = np.empty((len(edges), 3, 3), dtype=np.float64)
        A[:, 0, 0] = Qe[:, 0]
        A[:, 0, 1] = A[:, 1, 0] = Qe[:, 1]
        A[:, 0, 2] = A[:, 2, 0] = Qe[:, 2]
        A[:, 1, 1] = Qe[:, 4]
        A[:, 1, 2] = A[:, 2, 1] = Qe[:, 5]
        A[:, 2, 2] = Qe[:, 7]
        rhs = -np.column_stack([Qe[:, 3], Qe[:, 6], Qe[:, 8]])

        det = np.linalg.det(A)
        good_solve = np.abs(det) > 1e-12
        popt = pm.copy()
        if np.any(good_solve):
            solved = np.linalg.solve(A[good_solve], rhs[good_solve, :, None])[..., 0]
            # Clamp wild extrapolations to within 1.5x edge length of midpoint
            elen = np.linalg.norm(pv[good_solve] - pu[good_solve], axis=1)
            dist_m = np.linalg.norm(solved - pm[good_solve], axis=1)
            sane = dist_m <= (1.5 * elen + 1e-6)
            gs_idx = np.nonzero(good_solve)[0]
            popt[gs_idx[sane]] = solved[sane]

        # Compute costs for {pu, pv, pm, popt} and pick best (enforcing locked endpoint!)
        cu = np.maximum(0.0, _eval_quadric_cost(Qe, pu))
        cv = np.maximum(0.0, _eval_quadric_cost(Qe, pv))
        cm = np.maximum(0.0, _eval_quadric_cost(Qe, pm))
        co = np.maximum(0.0, _eval_quadric_cost(Qe, popt))

        # Slight edge-length regularization so ultra-long sliver edges don't win over tiny flat edges
        elen2 = np.sum((pv - pu) ** 2, axis=1)
        reg = 1e-7 * elen2

        u_lock = locked[u]
        v_lock = locked[v]

        best_p = popt.copy()
        best_c = co.copy()
        best_t = np.full(len(edges), 0.5, dtype=np.float64)  # UV interpolation factor (0=u, 1=v)

        # Fallback to midpoint/endpoints if lower cost
        use_m = cm < best_c
        best_p[use_m] = pm[use_m]
        best_c[use_m] = cm[use_m]
        best_t[use_m] = 0.5

        use_u = cu < best_c
        best_p[use_u] = pu[use_u]
        best_c[use_u] = cu[use_u]
        best_t[use_u] = 0.0

        use_v = cv < best_c
        best_p[use_v] = pv[use_v]
        best_c[use_v] = cv[use_v]
        best_t[use_v] = 1.0

        # If one endpoint is locked (seam/boundary), MUST collapse onto the locked endpoint!
        best_p[u_lock] = pu[u_lock]
        best_c[u_lock] = cu[u_lock]
        best_t[u_lock] = 0.0

        best_p[v_lock] = pv[v_lock]
        best_c[v_lock] = cv[v_lock]
        best_t[v_lock] = 1.0

        # Approximate interpolation t for popt via projection onto edge (u, v)
        free_opt = (~u_lock) & (~v_lock) & (~use_m) & (~use_u) & (~use_v)
        if np.any(free_opt):
            dv = pv[free_opt] - pu[free_opt]
            t_proj = np.sum((best_p[free_opt] - pu[free_opt]) * dv, axis=1) / np.maximum(elen2[free_opt], 1e-12)
            best_t[free_opt] = np.clip(t_proj, 0.0, 1.0)

        scores = best_c + reg
        order = np.argsort(scores)

        # Build vertex -> 1-ring neighbor sets & incident faces for exact topological link-condition
        # and face normal-flip verification (prevents non-manifold fins, duplicate tris, and folds!)
        nbrs: List[set[int]] = [set() for _ in range(nv)]
        v_faces: List[List[int]] = [[] for _ in range(nv)]
        f0_l = F[:, 0].tolist()
        f1_l = F[:, 1].tolist()
        f2_l = F[:, 2].tolist()
        for fi, (a_i, b_i, c_i) in enumerate(zip(f0_l, f1_l, f2_l)):
            nbrs[a_i].add(b_i)
            nbrs[a_i].add(c_i)
            nbrs[b_i].add(a_i)
            nbrs[b_i].add(c_i)
            nbrs[c_i].add(a_i)
            nbrs[c_i].add(b_i)
            v_faces[a_i].append(fi)
            v_faces[b_i].append(fi)
            v_faces[c_i].append(fi)

        # Precompute unit face normals for flip detection
        fp0 = V[F[:, 0]]
        f_cross = np.cross(V[F[:, 1]] - fp0, V[F[:, 2]] - fp0)
        f_len = np.linalg.norm(f_cross, axis=1, keepdims=True)
        f_nrm = np.divide(f_cross, np.maximum(f_len, 1e-12))

        # 1-ring-exclusive greedy selection with link condition + normal-flip guard
        blocked_v = np.zeros(nv, dtype=bool)
        sel_u: List[int] = []
        sel_v: List[int] = []
        sel_idx: List[int] = []

        u_list = u.tolist()
        v_list = v.tolist()
        for ei in order.tolist():
            ui = u_list[ei]
            vi = v_list[ei]
            if blocked_v[ui] or blocked_v[vi]:
                continue
            # Topological link condition for manifold interior edges: exactly 2 common neighbors!
            common = nbrs[ui] & nbrs[vi]
            if len(common) != 2:
                continue

            # Normal-flip check: moving ui/vi -> target must not invert any surviving incident triangle
            tgt = best_p[ei]
            flip = False
            for vi_end in (ui, vi):
                for fi in v_faces[vi_end]:
                    a_i, b_i, c_i = f0_l[fi], f1_l[fi], f2_l[fi]
                    if (a_i == ui or b_i == ui or c_i == ui) and (a_i == vi or b_i == vi or c_i == vi):
                        continue  # triangle collapses cleanly
                    pa = tgt if (a_i == ui or a_i == vi) else V[a_i]
                    pb = tgt if (b_i == ui or b_i == vi) else V[b_i]
                    pc = tgt if (c_i == ui or c_i == vi) else V[c_i]
                    nc = np.cross(pb - pa, pc - pa)
                    nl = float(np.linalg.norm(nc))
                    if nl < 1e-11 or float(np.dot(nc, f_nrm[fi])) <= 0.25 * nl:
                        flip = True
                        break
                if flip:
                    break
            if flip:
                continue

            # Block endpoints AND their 1-ring neighbors so batch collapses never interfere topologically
            blocked_v[ui] = True
            blocked_v[vi] = True
            for nb in nbrs[ui]:
                blocked_v[nb] = True
            for nb in nbrs[vi]:
                blocked_v[nb] = True

            sel_u.append(ui)
            sel_v.append(vi)
            sel_idx.append(ei)
            if len(sel_idx) >= batch_cap:
                break

        if not sel_idx:
            break

        su = np.array(sel_u, dtype=np.int32)
        sv = np.array(sel_v, dtype=np.int32)
        si = np.array(sel_idx, dtype=np.int32)

        # Collapse sv -> su (or keep locked vertex as survivor)
        keep_v = np.where(locked[sv], sv, su)
        drop_v = np.where(locked[sv], su, sv)

        # Compute interpolated attributes on surviving vertex
        t_sel = best_t[si]
        # best_t was relative to (u -> v); flip if survivor is v (Wait: target pos is best_p[si] regardless!)
        V[keep_v] = best_p[si]
        if UV is not None:
            UV[keep_v] = UV[su] * (1.0 - t_sel[:, None]) + UV[sv] * t_sel[:, None]
        if COL is not None:
            COL[keep_v] = COL[su] * (1.0 - t_sel[:, None]) + COL[sv] * t_sel[:, None]
        Q[keep_v] = Q[su] + Q[sv]

        remap = np.arange(nv, dtype=np.int32)
        remap[drop_v] = keep_v
        F = remap[F]

        # Drop degenerate collapsed triangles
        keep_f = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])
        F = F[keep_f]
        if len(F) == cur_tris:
            break

    part.V = V.astype(np.float32)
    part.F = F.astype(np.int32)
    if UV is not None:
        part.UV = UV.astype(np.float32)
    if COL is not None:
        part.COL = COL.astype(np.float32)
    # Compact unused vertices & recompute clean normals/tangents
    compact_part_faces(part, np.ones(len(part.F), dtype=bool))
    recompute_normals_and_tangents(part)
    return {
        "part": part.name,
        "tris_before": init_tris,
        "tris_after": len(part.F),
        "verts_before": init_verts,
        "verts_after": len(part.V),
        "reduction_pct": round(100.0 * (1.0 - len(part.F) / max(init_tris, 1)), 2),
    }


def decimate_scene(
    scene: SceneModel,
    *,
    target_tris: Optional[int] = None,
    ratio: Optional[float] = None,
    part_filter: Optional[str] = None,
    preserve_seams: bool = True,
) -> Dict[str, Any]:
    """Decimate selected parts via UV-seam-safe Garland-Heckbert QEM edge collapse."""
    if target_tris is None and ratio is None:
        raise ValueError("Specify either --target-tris or --ratio for decimate.")
    indices = scene.part_indices(part_filter)
    total_sel_tris = sum(len(scene.parts[i].F) for i in indices)
    report: List[Dict[str, Any]] = []

    for idx in indices:
        part = scene.parts[idx]
        if len(part.F) == 0:
            continue
        if ratio is not None:
            t_goal = max(4, int(round(len(part.F) * float(ratio))))
        else:
            assert target_tris is not None
            share = len(part.F) / max(total_sel_tris, 1)
            t_goal = max(4, int(round(float(target_tris) * share)))
        report.append(_decimate_part_qem(part, target_tris=t_goal, preserve_seams=preserve_seams))

    return {"ok": True, "op": "decimate", "parts": report}
