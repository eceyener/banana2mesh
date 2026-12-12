"""Curvature-aligned Quad Retopology (quad-dominant & 100% all-quad Catmull-Clark shrinkwrap) + native quad OBJ export."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from banana2mesh.mesh_toolkit.geometry_ops import _decimate_part_qem
from banana2mesh.mesh_toolkit.glb_io import (
    MeshPart,
    SceneModel,
    recompute_normals_and_tangents,
)
from banana2mesh.mesh_toolkit.sculpt_ops import _nearest_points_spatial_hash


def _tri_to_quad_pairing(
    V: np.ndarray,
    F: np.ndarray,
    crease_angle_deg: float = 42.0,
) -> Tuple[List[Tuple[int, int, int, int]], List[Tuple[int, int, int]]]:
    """Pair adjacent triangles into high-quality convex quads (preserving UV seams and sharp creases)."""
    nf = len(F)
    if nf == 0:
        return [], []
    nv = len(V)
    V64 = V.astype(np.float64)

    # Precompute unit face normals
    p0 = V64[F[:, 0]]
    fn = np.cross(V64[F[:, 1]] - p0, V64[F[:, 2]] - p0)
    fl = np.linalg.norm(fn, axis=1, keepdims=True)
    ok_f = fl[:, 0] > 1e-12
    fn[ok_f] /= fl[ok_f]

    # Collect directed half-edges (using raw vertex indices -> automatically respects UV chart seams!)
    # Half-edge (a -> b) in face f has opposite vertex c
    ha = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    hb = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    hc = np.concatenate([F[:, 2], F[:, 0], F[:, 1]])
    hf = np.tile(np.arange(nf, dtype=np.int32), 3)

    u_lo = np.minimum(ha, hb).astype(np.int64)
    u_hi = np.maximum(ha, hb).astype(np.int64)
    keys = u_lo * np.int64(nv) + u_hi
    order = np.argsort(keys, kind="mergesort")
    sk = keys[order]

    chg = np.empty(len(sk) + 1, dtype=bool)
    chg[0] = True
    chg[-1] = True
    chg[1:-1] = sk[1:] != sk[:-1]
    starts = np.nonzero(chg)[0]
    rl = np.diff(starts)
    pair_starts = starts[:-1][rl == 2]

    cos_crease = float(np.cos(np.radians(crease_angle_deg)))
    candidates: List[Tuple[float, int, int, Tuple[int, int, int, int]]] = []

    for ps in pair_starts.tolist():
        i1 = int(order[ps])
        i2 = int(order[ps + 1])
        f1 = int(hf[i1])
        f2 = int(hf[i2])
        if f1 == f2 or not (ok_f[f1] and ok_f[f2]):
            continue
        # Must be oppositely oriented half-edges (a1 == b2 and b1 == a2) for consistent CCW quad winding!
        a1, b1, c1 = int(ha[i1]), int(hb[i1]), int(hc[i1])
        a2, b2, c2 = int(ha[i2]), int(hb[i2]), int(hc[i2])
        if not (a1 == b2 and b1 == a2) or c1 == c2:
            continue

        dot_n = float(np.dot(fn[f1], fn[f2]))
        if dot_n < cos_crease:
            continue

        # CCW quad order: (a1 -> c2 -> b1 -> c1)
        # Verify: triangle 1 was (a1, b1, c1), triangle 2 was (b1, a1, c2) => quad boundary is (a1, c2, b1, c1)
        q = (a1, c2, b1, c1)
        pts = V64[[a1, c2, b1, c1]]
        e = np.roll(pts, -1, axis=0) - pts
        el = np.linalg.norm(e, axis=1)
        if np.any(el < 1e-10):
            continue
        eu = e / el[:, None]

        # Corner angles & convexity via mean normal
        n_avg = fn[f1] + fn[f2]
        n_avg /= max(float(np.linalg.norm(n_avg)), 1e-12)
        angles: List[float] = []
        convex = True
        for k in range(4):
            prev_dir = -eu[(k - 1) % 4]
            next_dir = eu[k]
            # Check convex turn relative to n_avg
            if float(np.dot(np.cross(next_dir, prev_dir), n_avg)) <= 0.0:
                convex = False
                break
            ca = float(np.clip(np.dot(prev_dir, next_dir), -1.0, 1.0))
            ang = float(np.degrees(np.arccos(ca)))
            if ang < 22.0 or ang > 158.0:
                convex = False
                break
            angles.append(ang)
        if not convex:
            continue

        ang_score = 1.0 - sum(abs(a - 90.0) for a in angles) / 360.0
        aspect_score = float(el.min() / max(el.max(), 1e-10))
        score = 0.50 * dot_n + 0.35 * ang_score + 0.15 * aspect_score
        candidates.append((score, f1, f2, q))

    candidates.sort(key=lambda x: x[0], reverse=True)
    used_face = np.zeros(nf, dtype=bool)
    quads: List[Tuple[int, int, int, int]] = []
    for _, f1, f2, q in candidates:
        if used_face[f1] or used_face[f2]:
            continue
        used_face[f1] = True
        used_face[f2] = True
        quads.append(q)

    rem_tris: List[Tuple[int, int, int]] = []
    for fi in np.nonzero(~used_face)[0].tolist():
        rem_tris.append((int(F[fi, 0]), int(F[fi, 1]), int(F[fi, 2])))

    return quads, rem_tris


def _midpoint_all_quad_subdivide(
    part: MeshPart,
    quads: List[Tuple[int, int, int, int]],
    tris: List[Tuple[int, int, int]],
) -> List[Tuple[int, int, int, int]]:
    """1-step midpoint quad subdivision: splits every quad into 4 quads and every tri into 3 quads (100% ALL-QUAD!)."""
    V_list = part.V.astype(np.float64).tolist()
    UV_list = part.UV.astype(np.float64).tolist() if part.UV is not None else None
    COL_list = part.COL.astype(np.float64).tolist() if part.COL is not None else None

    edge_mid: Dict[Tuple[int, int], int] = {}

    def get_edge_mid(u: int, v: int) -> int:
        key = (u, v) if u < v else (v, u)
        if key in edge_mid:
            return edge_mid[key]
        idx = len(V_list)
        pu, pv = V_list[u], V_list[v]
        V_list.append([(pu[0] + pv[0]) * 0.5, (pu[1] + pv[1]) * 0.5, (pu[2] + pv[2]) * 0.5])
        if UV_list is not None:
            uvu, uvv = UV_list[u], UV_list[v]
            UV_list.append([(uvu[0] + uvv[0]) * 0.5, (uvu[1] + uvv[1]) * 0.5])
        if COL_list is not None:
            cu, cv = COL_list[u], COL_list[v]
            COL_list.append([(cu[0] + cv[0]) * 0.5, (cu[1] + cv[1]) * 0.5, (cu[2] + cv[2]) * 0.5])
        edge_mid[key] = idx
        return idx

    def add_face_center(verts: Tuple[int, ...]) -> int:
        idx = len(V_list)
        k = float(len(verts))
        V_list.append([sum(V_list[i][c] for i in verts) / k for c in range(3)])
        if UV_list is not None:
            UV_list.append([sum(UV_list[i][c] for i in verts) / k for c in range(2)])
        if COL_list is not None:
            COL_list.append([sum(COL_list[i][c] for i in verts) / k for c in range(3)])
        return idx

    out_quads: List[Tuple[int, int, int, int]] = []
    for a, b, c, d in quads:
        mab = get_edge_mid(a, b)
        mbc = get_edge_mid(b, c)
        mcd = get_edge_mid(c, d)
        mda = get_edge_mid(d, a)
        fc = add_face_center((a, b, c, d))
        out_quads.append((a, mab, fc, mda))
        out_quads.append((b, mbc, fc, mab))
        out_quads.append((c, mcd, fc, mbc))
        out_quads.append((d, mda, fc, mcd))

    for a, b, c in tris:
        mab = get_edge_mid(a, b)
        mbc = get_edge_mid(b, c)
        mca = get_edge_mid(c, a)
        fc = add_face_center((a, b, c))
        out_quads.append((a, mab, fc, mca))
        out_quads.append((b, mbc, fc, mab))
        out_quads.append((c, mca, fc, mbc))

    part.V = np.array(V_list, dtype=np.float32)
    if UV_list is not None:
        part.UV = np.array(UV_list, dtype=np.float32)
    if COL_list is not None:
        part.COL = np.array(COL_list, dtype=np.float32)
    return out_quads


def _quads_to_tris(
    V: np.ndarray,
    quads: List[Tuple[int, int, int, int]],
    rem_tris: List[Tuple[int, int, int]],
) -> np.ndarray:
    """Triangulate quads along their shorter diagonal for glTF 2.0 export."""
    out: List[Tuple[int, int, int]] = list(rem_tris)
    for a, b, c, d in quads:
        d_ac = float(np.sum((V[a] - V[c]) ** 2))
        d_bd = float(np.sum((V[b] - V[d]) ** 2))
        if d_ac <= d_bd:
            out.append((a, b, c))
            out.append((a, c, d))
        else:
            out.append((a, b, d))
            out.append((b, c, d))
    return np.array(out, dtype=np.int32) if out else np.zeros((0, 3), dtype=np.int32)


def save_quad_obj(
    scene: SceneModel,
    part_quads: Dict[int, Tuple[List[Tuple[int, int, int, int]], List[Tuple[int, int, int]]]],
    out_obj: Path | str,
) -> Dict[str, Any]:
    """Export native quad faces (`f v1/vt1/vn1 v2/vt2/vn2 v3/vt3/vn3 v4/vt4/vn4`) to Wavefront .obj + .mtl."""
    out = Path(out_obj)
    out.parent.mkdir(parents=True, exist_ok=True)
    mtl_path = out.with_suffix(".mtl")

    mtl_lines: List[str] = ["# Generated by banana2mesh quad-retopo\n"]
    obj_lines: List[str] = [f"# Generated by banana2mesh quad-retopo\nmtllib {mtl_path.name}\n"]

    v_off = 1
    vt_off = 1
    vn_off = 1
    total_quads = 0
    total_tris = 0

    for idx, part in enumerate(scene.parts):
        safe = (part.name or f"part_{idx}").replace(" ", "_")
        mat_name = f"mat_{safe}"
        mat = part.material
        r, g, b = mat.base_color_factor[:3]
        mtl_lines.append(f"\nnewmtl {mat_name}\nKd {r:.4f} {g:.4f} {b:.4f}\nNs 64.0\n")
        if mat.albedo_png is not None:
            alb_f = out.parent / f"{out.stem}_{safe}_albedo.png"
            alb_f.write_bytes(mat.albedo_png)
            mtl_lines.append(f"map_Kd {alb_f.name}\n")
        if mat.normal_png is not None:
            nrm_f = out.parent / f"{out.stem}_{safe}_normal.png"
            nrm_f.write_bytes(mat.normal_png)
            mtl_lines.append(f"map_Bump {nrm_f.name}\n")

        obj_lines.append(f"\no {safe}\nusemtl {mat_name}\n")
        V = part.V
        UV = part.UV
        N = part.N
        has_uv = UV is not None and len(UV) == len(V)
        has_n = N is not None and len(N) == len(V)
        for x, y, z in V:
            obj_lines.append(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        if has_uv and UV is not None:
            for u, v in UV:
                obj_lines.append(f"vt {u:.6f} {1.0 - v:.6f}\n")
        if has_n and N is not None:
            for nx, ny, nz in N:
                obj_lines.append(f"vn {nx:.6f} {ny:.6f} {nz:.6f}\n")

        def fmt_v(vi: int) -> str:
            if has_uv and has_n:
                return f"{vi+v_off}/{vi+vt_off}/{vi+vn_off}"
            if has_uv:
                return f"{vi+v_off}/{vi+vt_off}"
            if has_n:
                return f"{vi+v_off}//{vi+vn_off}"
            return f"{vi+v_off}"

        if idx in part_quads:
            quads, tris = part_quads[idx]
            total_quads += len(quads)
            total_tris += len(tris)
            for a, b, c, d in quads:
                obj_lines.append(f"f {fmt_v(a)} {fmt_v(b)} {fmt_v(c)} {fmt_v(d)}\n")
            for a, b, c in tris:
                obj_lines.append(f"f {fmt_v(a)} {fmt_v(b)} {fmt_v(c)}\n")
        else:
            total_tris += len(part.F)
            for a, b, c in part.F:
                obj_lines.append(f"f {fmt_v(int(a))} {fmt_v(int(b))} {fmt_v(int(c))}\n")

        v_off += len(V)
        if has_uv:
            vt_off += len(V)
        if has_n:
            vn_off += len(V)

    mtl_path.write_text("".join(mtl_lines), encoding="utf-8")
    out.write_text("".join(obj_lines), encoding="utf-8")
    return {
        "path": str(out),
        "mtl": str(mtl_path),
        "quads": total_quads,
        "tris": total_tris,
        "size_kb": round(out.stat().st_size / 1024.0, 2),
    }


def retopo_scene(
    scene: SceneModel,
    *,
    part_filter: Optional[str] = None,
    target_quads: Optional[int] = None,
    all_quad: bool = False,
    crease_angle_deg: float = 42.0,
    shrinkwrap: bool = True,
) -> Tuple[Dict[str, Any], Dict[int, Tuple[List[Tuple[int, int, int, int]], List[Tuple[int, int, int]]]]]:
    """Perform UV-preserving curvature-aligned quad retopology (quad-dominant or 100% all-quad)."""
    indices = scene.part_indices(part_filter)
    total_sel_tris = sum(len(scene.parts[i].F) for i in indices)
    part_quads: Dict[int, Tuple[List[Tuple[int, int, int, int]], List[Tuple[int, int, int]]]] = {}
    report: List[Dict[str, Any]] = []

    for idx in indices:
        part = scene.parts[idx]
        if len(part.F) == 0:
            continue
        init_tris = len(part.F)
        orig_V = part.V.astype(np.float64).copy()

        # 1. Optional QEM decimation to approach target_quads
        if target_quads is not None and target_quads > 0:
            share = len(part.F) / max(total_sel_tris, 1)
            part_goal_q = max(4, int(round(float(target_quads) * share)))
            # In all-quad mode, 1-step midpoint subdiv multiplies face count by ~3.8x (from ~1.9 tris/quad -> 4 quads)
            pre_tris = int(round(part_goal_q * 0.52)) if all_quad else int(round(part_goal_q * 1.95))
            if pre_tris < len(part.F):
                _decimate_part_qem(part, target_tris=max(8, pre_tris), preserve_seams=True)

        # 2. Curvature-aligned convex tri-to-quad pairing
        quads, rem_tris = _tri_to_quad_pairing(part.V, part.F, crease_angle_deg=crease_angle_deg)

        # 3. Optional 1-step midpoint quad subdivision -> 100.0% PURE ALL-QUAD topology!
        if all_quad:
            quads = _midpoint_all_quad_subdivide(part, quads, rem_tris)
            rem_tris = []
            # Optional shrinkwrap onto original high-res vertices so sharp silhouette stays crisp
            if shrinkwrap and len(orig_V) > 0 and len(part.V) > 0:
                bsize = float(np.max(orig_V.max(axis=0) - orig_V.min(axis=0)))
                cell = max(bsize / 42.0, 1e-3)
                q_pts = part.V.astype(np.float64)
                nn_idx, nn_dist = _nearest_points_spatial_hash(q_pts, orig_V, cell_size=cell)
                # Blend subtly toward original surface on midpoints that drifted slightly
                max_snap = bsize * 0.015
                ok_snap = nn_dist <= max_snap
                q_pts[ok_snap] = 0.55 * q_pts[ok_snap] + 0.45 * orig_V[nn_idx[ok_snap]]
                part.V = q_pts.astype(np.float32)

        # Update triangulated F for GLB compatibility + recompute clean normals & tangents
        part.F = _quads_to_tris(part.V, quads, rem_tris)
        recompute_normals_and_tangents(part)
        part_quads[idx] = (quads, rem_tris)

        total_polys = len(quads) + len(rem_tris)
        quad_pct = round(100.0 * len(quads) / max(total_polys, 1), 2)
        report.append(
            {
                "part": part.name,
                "tris_before": init_tris,
                "quads": len(quads),
                "remaining_tris": len(rem_tris),
                "quad_ratio_pct": quad_pct,
                "all_quad": bool(all_quad),
                "verts_after": len(part.V),
                "glb_tris_after": len(part.F),
            }
        )

    return {"ok": True, "op": "retopo", "parts": report}, part_quads
