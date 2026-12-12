"""Quantitative 3D mesh diagnostics & topology health inspector (UV-seam aware)."""
from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Tuple

import numpy as np

from banana2mesh.mesh_toolkit.glb_io import MeshPart, SceneModel
from banana2mesh.mesh_toolkit.regions import canonical_position_groups


def connected_components_faces(
    F_canon: np.ndarray,
    n_canon: int,
) -> Tuple[np.ndarray, List[int]]:
    """Compute face-level connected components via shared canonical vertices.

    Returns:
        comp_id: (M,) int32 component id per face, sorted descending by face count (0 = largest)
        comp_sizes: list of face counts per component (descending)
    """
    m = len(F_canon)
    if m == 0:
        return np.zeros(0, dtype=np.int32), []

    # Union-Find over canonical vertices using faces' 3 vertices (fast & O(M * alpha(N)))
    parent = np.arange(n_canon, dtype=np.int32)

    def find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = int(parent[root])
        cur = x
        while parent[cur] != root:
            nxt = int(parent[cur])
            parent[cur] = root
            cur = nxt
        return root

    f0 = F_canon[:, 0].tolist()
    f1 = F_canon[:, 1].tolist()
    f2 = F_canon[:, 2].tolist()
    for a, b, c in zip(f0, f1, f2):
        ra = find(a)
        rb = find(b)
        if ra != rb:
            parent[rb] = ra
        rc = find(c)
        if ra != rc:
            parent[rc] = ra

    # Path compress all face first-vertices
    roots = np.empty(m, dtype=np.int32)
    for i, a in enumerate(f0):
        roots[i] = find(a)

    uniq, inv, counts = np.unique(roots, return_inverse=True, return_counts=True)
    order = np.argsort(-counts)
    remap = np.empty(len(uniq), dtype=np.int32)
    remap[order] = np.arange(len(uniq), dtype=np.int32)
    comp_id = remap[inv]
    comp_sizes = [int(counts[idx]) for idx in order]
    return comp_id, comp_sizes


def edge_topology_stats(
    V: np.ndarray,
    F: np.ndarray,
    canon: np.ndarray,
    fold_angle_deg: float = 165.0,
) -> Dict[str, Any]:
    """Compute boundary edges, non-manifold edges, and dihedral micro-fold count on canonical geometry."""
    m = len(F)
    if m == 0:
        return {
            "boundary_edges": 0,
            "non_manifold_edges": 0,
            "micro_fold_edges": 0,
            "watertight": True,
        }

    Fc = canon[F]
    e0 = np.sort(Fc[:, [0, 1]], axis=1)
    e1 = np.sort(Fc[:, [1, 2]], axis=1)
    e2 = np.sort(Fc[:, [2, 0]], axis=1)
    edges = np.vstack([e0, e1, e2]).astype(np.int64)
    face_ids = np.tile(np.arange(m, dtype=np.int32), 3)

    # Encode undirected edge as single int64 key
    max_v = int(canon.max()) + 1 if len(canon) else 1
    keys = edges[:, 0] * np.int64(max_v) + edges[:, 1]
    order = np.argsort(keys, kind="mergesort")
    s_keys = keys[order]
    s_faces = face_ids[order]

    # Run-length encode sorted edge keys
    change = np.empty(len(s_keys) + 1, dtype=bool)
    change[0] = True
    change[-1] = True
    change[1:-1] = s_keys[1:] != s_keys[:-1]
    starts = np.nonzero(change)[0]
    run_lens = np.diff(starts)

    boundary_edges = int(np.sum(run_lens == 1))
    non_manifold_edges = int(np.sum(run_lens > 2))

    # Dihedral micro-folds on manifold interior edges (run_lens == 2)
    pair_idx = starts[:-1][run_lens == 2]
    micro_fold_edges = 0
    if len(pair_idx) > 0:
        fa = s_faces[pair_idx]
        fb = s_faces[pair_idx + 1]
        p0 = V[F[:, 0]]
        fn = np.cross(V[F[:, 1]] - p0, V[F[:, 2]] - p0).astype(np.float64)
        fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
        valid_f = fn_len[:, 0] > 1e-12
        fn[valid_f] /= fn_len[valid_f]
        both_valid = valid_f[fa] & valid_f[fb]
        if np.any(both_valid):
            dots = np.sum(fn[fa[both_valid]] * fn[fb[both_valid]], axis=1)
            cos_thresh = float(np.cos(np.radians(fold_angle_deg)))
            micro_fold_edges = int(np.sum(dots < cos_thresh))

    return {
        "boundary_edges": boundary_edges,
        "non_manifold_edges": non_manifold_edges,
        "micro_fold_edges": micro_fold_edges,
        "watertight": bool(boundary_edges == 0 and non_manifold_edges == 0),
    }


def inspect_part(part: MeshPart, fold_angle_deg: float = 165.0) -> Dict[str, Any]:
    """Compute comprehensive geometric, topological, and material diagnostics for a MeshPart."""
    V = part.V
    F = part.F
    nv = len(V)
    nf = len(F)

    if nv == 0 or nf == 0:
        return {
            "name": part.name,
            "vertices": nv,
            "triangles": nf,
            "empty": True,
        }

    bmin = V.min(axis=0)
    bmax = V.max(axis=0)
    size = bmax - bmin
    centroid = V.mean(axis=0)

    p0 = V[F[:, 0]].astype(np.float64)
    p1 = V[F[:, 1]].astype(np.float64)
    p2 = V[F[:, 2]].astype(np.float64)
    cross = np.cross(p1 - p0, p2 - p0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    degenerate_tris = int(
        np.sum((areas < 1e-12) | (F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 2] == F[:, 0]))
    )
    surface_area = float(np.sum(areas))
    signed_vol = float(np.sum(np.sum(p0 * cross, axis=1)) / 6.0)

    # Duplicate triangles (unordered vertex sets)
    sf = np.sort(F, axis=1)
    dt_f = np.dtype([("a", np.int32), ("b", np.int32), ("c", np.int32)])
    uniq_f = len(np.unique(np.ascontiguousarray(sf).view(dt_f)))
    duplicate_tris = int(nf - uniq_f)

    # Canonical position topology (UV-seam-invariant)
    canon, _, n_canon = canonical_position_groups(V, eps=1e-6)
    F_canon = canon[F]
    comp_id, comp_sizes = connected_components_faces(F_canon, n_canon)
    topo = edge_topology_stats(V, F, canon, fold_angle_deg=fold_angle_deg)

    # Top-5 components with bboxes (helps agent locate floaters!)
    top_components: List[Dict[str, Any]] = []
    for cid in range(min(len(comp_sizes), 5)):
        fmask = comp_id == cid
        v_ids = np.unique(F[fmask].reshape(-1))
        cv = V[v_ids]
        top_components.append(
            {
                "id": cid,
                "triangles": comp_sizes[cid],
                "ratio": round(comp_sizes[cid] / max(nf, 1), 5),
                "bbox_min": [round(float(x), 4) for x in cv.min(axis=0)],
                "bbox_max": [round(float(x), 4) for x in cv.max(axis=0)],
            }
        )
    small_islands = sum(1 for s in comp_sizes[1:] if s < max(10, int(nf * 0.01)))

    # Material & texture info
    mat = part.material
    alb_res = None
    if mat.albedo_png is not None:
        rgb = mat.get_albedo_rgb()
        if rgb is not None:
            alb_res = [int(rgb.shape[1]), int(rgb.shape[0])]
    nrm_res = None
    if mat.normal_png is not None:
        nrgb = mat.get_normal_rgb()
        if nrgb is not None:
            nrm_res = [int(nrgb.shape[1]), int(nrgb.shape[0])]

    return {
        "name": part.name,
        "vertices": int(nv),
        "unique_positions": int(n_canon),
        "seam_split_vertices": int(nv - n_canon),
        "triangles": int(nf),
        "bbox_min": [round(float(x), 4) for x in bmin],
        "bbox_max": [round(float(x), 4) for x in bmax],
        "size": [round(float(x), 4) for x in size],
        "centroid": [round(float(x), 4) for x in centroid],
        "surface_area": round(surface_area, 5),
        "signed_volume": round(signed_vol, 5),
        "degenerate_tris": degenerate_tris,
        "duplicate_tris": duplicate_tris,
        "connected_components": int(len(comp_sizes)),
        "small_floating_islands": int(small_islands),
        "top_components": top_components,
        **topo,
        "attributes": {
            "has_normals": part.N is not None,
            "has_uv": part.UV is not None,
            "has_tangent": part.TAN is not None,
            "has_vertex_color": part.COL is not None,
        },
        "material": {
            "name": mat.name,
            "metallic": round(float(mat.metallic_factor), 3),
            "roughness": round(float(mat.roughness_factor), 3),
            "normal_scale": round(float(mat.normal_scale), 3),
            "double_sided": bool(mat.double_sided),
            "albedo_tex": alb_res,
            "normal_tex": nrm_res,
            "albedo_kb": round(len(mat.albedo_png) / 1024.0, 1) if mat.albedo_png else 0.0,
            "normal_kb": round(len(mat.normal_png) / 1024.0, 1) if mat.normal_png else 0.0,
        },
    }


def inspect_scene(scene: SceneModel, fold_angle_deg: float = 165.0) -> Dict[str, Any]:
    """Run full scene inspection with actionable post-processing hints for agents."""
    part_reports = [inspect_part(p, fold_angle_deg=fold_angle_deg) for p in scene.parts]
    bmin, bmax = scene.bbox()
    size = bmax - bmin
    total_v = sum(int(r.get("vertices", 0)) for r in part_reports)
    total_f = sum(int(r.get("triangles", 0)) for r in part_reports)
    file_kb = (
        round(scene.source_path.stat().st_size / 1024.0, 2)
        if scene.source_path and scene.source_path.is_file()
        else None
    )

    hints: List[str] = []
    for r in part_reports:
        if r.get("empty"):
            continue
        pname = r["name"]
        if r["small_floating_islands"] > 0:
            hints.append(
                f"Part '{pname}' has {r['small_floating_islands']} small floating island(s) -> "
                f"run `banana2mesh mesh clean --remove-floaters`."
            )
        if r["degenerate_tris"] > 0 or r["duplicate_tris"] > 0:
            hints.append(
                f"Part '{pname}' has {r['degenerate_tris']} degenerate / {r['duplicate_tris']} duplicate tris -> "
                f"run `banana2mesh mesh clean --remove-degenerate`."
            )
        if r["micro_fold_edges"] > 10:
            hints.append(
                f"Part '{pname}' has {r['micro_fold_edges']} sharp micro-fold edges (>{fold_angle_deg:.0f} deg) -> "
                f"run `banana2mesh mesh clean --fix-folds`."
            )
        if r["signed_volume"] < -1e-5 and r["watertight"]:
            hints.append(f"Part '{pname}' appears inside-out (negative signed volume).")

    if abs(float(bmin[1])) > 0.02:
        hints.append(
            f"Asset base is at y={float(bmin[1]):.4f} (not grounded at y=0) -> "
            f"run `banana2mesh mesh transform --ground` if needed for game engines."
        )
    if total_f > 120_000:
        hints.append(
            f"High polygon count ({total_f:,} tris) -> "
            f"run `banana2mesh mesh decimate --target-tris 40000` for real-time engines."
        )

    return {
        "ok": True,
        "source": str(scene.source_path) if scene.source_path else None,
        "file_size_kb": file_kb,
        "parts_count": len(scene.parts),
        "total_vertices": total_v,
        "total_triangles": total_f,
        "bbox_min": [round(float(x), 4) for x in bmin],
        "bbox_max": [round(float(x), 4) for x in bmax],
        "size": [round(float(x), 4) for x in size],
        "parts": part_reports,
        "hints": hints,
    }
