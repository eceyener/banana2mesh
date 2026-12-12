"""Hybrid AI-CAD Bridge: exact multi-view orthographic guide rendering, pixel-locked Nano Banana 3
conditioning, and direct multi-view UV albedo + tangent-space normal projection.

Enables two zero-drift workflows on any CAD solid, parametric mannequin, or existing 3D mesh:
  - ``mode="project"``: renders pixel-registered 4-view/6-view clay/normal/depth/mask guides,
    conditions Nano Banana 3 on ``guide_clay.png`` to paint rich unlit PBR albedo + normal sheets
    with zero silhouette drift, and projects them directly onto the input mesh's UV atlas
    (ZERO voxelization loss — sharp CAD edges and 5-finger hands stay 100% intact).
  - ``mode="fuse"``: masks the generated sheets with the locked guide silhouette and invokes the
    C++20 Surface Nets reconstructor so organic 3D surface relief is physically carved onto the
    locked guide silhouette.
"""
from __future__ import annotations

import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFilter

from banana2mesh.mesh_toolkit.glb_io import (
    MeshPart,
    SceneModel,
    load_mesh,
    recompute_normals_and_tangents,
    save_glb,
    save_obj,
)
from banana2mesh.mesh_toolkit.render_ops import _sample_tex_bilinear
from banana2mesh.mesh_toolkit.texture_ops import _harmonic_inpaint_rgb
from banana2mesh.mesh_toolkit.uv_ops import _dilate_atlas, unwrap_uv_scene
from banana2mesh.presets import DEFAULT_PRESET, get_preset
from banana2mesh.prompts import aspect_for_layout
from banana2mesh.providers import DEFAULT_PROVIDER, PROVIDER_REGISTRY, get_provider
from banana2mesh.reconstruct import reconstruct_mesh


@dataclass(frozen=True)
class OrthoViewSpec:
    """Exact orthographic camera basis matching ``cpp/banana2mesh.cpp``."""

    name: str
    qx: int
    qy: int
    right: Tuple[float, float, float]
    up: Tuple[float, float, float]
    toward: Tuple[float, float, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "qx": self.qx,
            "qy": self.qy,
            "right": list(self.right),
            "up": list(self.up),
            "toward": list(self.toward),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OrthoViewSpec":
        return cls(
            name=str(data["name"]),
            qx=int(data["qx"]),
            qy=int(data["qy"]),
            right=tuple(float(x) for x in data["right"]),  # type: ignore[arg-type]
            up=tuple(float(x) for x in data["up"]),  # type: ignore[arg-type]
            toward=tuple(float(x) for x in data["toward"]),  # type: ignore[arg-type]
        )


# Exact camera bases copied verbatim from cpp/banana2mesh.cpp (lines 3162-3175)
VIEW_SPECS_4: Tuple[OrthoViewSpec, ...] = (
    OrthoViewSpec("Front", 0, 0, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    OrthoViewSpec("Right", 1, 0, (0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
    OrthoViewSpec("Back", 0, 1, (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
    OrthoViewSpec("Top", 1, 1, (1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
)

# 2x2 horizontal turnaround (Front / Right / Back / Left — ideal for characters: 0 wasted Top/Bottom tiles!)
VIEW_SPECS_4_HORIZ: Tuple[OrthoViewSpec, ...] = (
    OrthoViewSpec("Front", 0, 0, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    OrthoViewSpec("Right", 1, 0, (0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
    OrthoViewSpec("Back", 0, 1, (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
    OrthoViewSpec("Left", 1, 1, (0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0)),
)

# 2x2 tight head/bust portrait views (Front, +32deg Front-Right, -32deg Front-Left, Back)
_C32 = float(np.cos(np.radians(32.0)))
_S32 = float(np.sin(np.radians(32.0)))
VIEW_SPECS_4_HEAD: Tuple[OrthoViewSpec, ...] = (
    OrthoViewSpec("Front", 0, 0, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    OrthoViewSpec("FrontRight", 1, 0, (_C32, 0.0, -_S32), (0.0, 1.0, 0.0), (_S32, 0.0, _C32)),
    OrthoViewSpec("FrontLeft", 0, 1, (_C32, 0.0, _S32), (0.0, 1.0, 0.0), (-_S32, 0.0, _C32)),
    OrthoViewSpec("Back", 1, 1, (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
)

VIEW_SPECS_6: Tuple[OrthoViewSpec, ...] = (
    OrthoViewSpec("Front", 0, 0, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    OrthoViewSpec("Right", 1, 0, (0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
    OrthoViewSpec("Back", 2, 0, (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
    OrthoViewSpec("Left", 0, 1, (0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0)),
    OrthoViewSpec("Top", 1, 1, (1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
    OrthoViewSpec("Bottom", 2, 1, (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)),
)


def get_view_specs(layout: str) -> Tuple[int, int, Tuple[OrthoViewSpec, ...]]:
    """Return ``(cols, rows, view_specs)`` for ``4view``, ``4view_horiz``, ``4view_head``, or ``6view``."""
    key = layout.strip().lower()
    if key == "4view":
        return 2, 2, VIEW_SPECS_4
    if key == "4view_horiz":
        return 2, 2, VIEW_SPECS_4_HORIZ
    if key == "4view_head":
        return 2, 2, VIEW_SPECS_4_HEAD
    if key == "6view":
        return 3, 2, VIEW_SPECS_6
    raise ValueError(
        f"Unsupported orthographic layout '{layout}' (expected '4view', '4view_horiz', '4view_head', or '6view')."
    )


@dataclass
class GuideCalibration:
    """Pixel-exact shared orthographic calibration metadata for a rendered guide sheet."""

    layout: str
    cols: int
    rows: int
    tile_w: int
    tile_h: int
    center: Tuple[float, float, float]
    bbox_min: Tuple[float, float, float]
    bbox_max: Tuple[float, float, float]
    max_extent: float
    px_per_world: float
    fill_ratio: float
    view_specs: Tuple[OrthoViewSpec, ...]

    @property
    def sheet_size(self) -> Tuple[int, int]:
        return (self.cols * self.tile_w, self.rows * self.tile_h)

    def project_points(
        self,
        pts: np.ndarray,
        spec: OrthoViewSpec,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project world 3D points ``(K, 3)`` into tile pixel coordinates ``(u, v)`` and camera depth ``z``."""
        p_rel = np.asarray(pts, dtype=np.float32) - np.asarray(self.center, dtype=np.float32)[None, :]
        right = np.asarray(spec.right, dtype=np.float32)
        up = np.asarray(spec.up, dtype=np.float32)
        toward = np.asarray(spec.toward, dtype=np.float32)
        cx = 0.5 * float(self.tile_w - 1)
        cy = 0.5 * float(self.tile_h - 1)
        u = cx + (p_rel @ right) * float(self.px_per_world)
        v = cy - (p_rel @ up) * float(self.px_per_world)
        z = p_rel @ toward
        return u, v, z

    def to_dict(self) -> Dict[str, Any]:
        return {
            "layout": self.layout,
            "cols": self.cols,
            "rows": self.rows,
            "tile_w": self.tile_w,
            "tile_h": self.tile_h,
            "sheet_size": list(self.sheet_size),
            "center": [float(x) for x in self.center],
            "bbox_min": [float(x) for x in self.bbox_min],
            "bbox_max": [float(x) for x in self.bbox_max],
            "max_extent": float(self.max_extent),
            "px_per_world": float(self.px_per_world),
            "fill_ratio": float(self.fill_ratio),
            "view_specs": [s.to_dict() for s in self.view_specs],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GuideCalibration":
        return cls(
            layout=str(data["layout"]),
            cols=int(data["cols"]),
            rows=int(data["rows"]),
            tile_w=int(data["tile_w"]),
            tile_h=int(data["tile_h"]),
            center=tuple(float(x) for x in data["center"]),  # type: ignore[arg-type]
            bbox_min=tuple(float(x) for x in data["bbox_min"]),  # type: ignore[arg-type]
            bbox_max=tuple(float(x) for x in data["bbox_max"]),  # type: ignore[arg-type]
            max_extent=float(data["max_extent"]),
            px_per_world=float(data["px_per_world"]),
            fill_ratio=float(data.get("fill_ratio", 0.90)),
            view_specs=tuple(OrthoViewSpec.from_dict(s) for s in data["view_specs"]),
        )


def _compute_calibration(
    scene: SceneModel,
    part_indices: Sequence[int],
    layout: str,
    tile_res: int,
    fill_ratio: float = 0.90,
    focus_bbox: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = None,
) -> GuideCalibration:
    """Compute global orthographic calibration fitting max(bbox_size) cleanly inside [-0.90, 0.90]^3."""
    if focus_bbox is not None:
        bmin = np.asarray(focus_bbox[0], dtype=np.float64)
        bmax = np.asarray(focus_bbox[1], dtype=np.float64)
    else:
        verts = [scene.parts[i].V for i in part_indices if len(scene.parts[i].V) > 0]
        if not verts:
            raise ValueError("Cannot build orthographic calibration for an empty scene.")
        bmin = np.min([v.min(axis=0) for v in verts], axis=0).astype(np.float64)
        bmax = np.max([v.max(axis=0) for v in verts], axis=0).astype(np.float64)
    center = 0.5 * (bmin + bmax)
    max_extent = float(max(np.max(bmax - bmin), 1e-6))
    cols, rows, specs = get_view_specs(layout)
    tile_w = int(tile_res)
    tile_h = int(tile_res)
    # Single global px_per_world: maps max_extent to fill_ratio * tile_res (exact match to [-0.90, 0.90]^3)
    px_per_world = (float(fill_ratio) * float(min(tile_w, tile_h))) / max_extent
    return GuideCalibration(
        layout=layout.strip().lower(),
        cols=cols,
        rows=rows,
        tile_w=tile_w,
        tile_h=tile_h,
        center=(float(center[0]), float(center[1]), float(center[2])),
        bbox_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
        bbox_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
        max_extent=max_extent,
        px_per_world=float(px_per_world),
        fill_ratio=float(fill_ratio),
        view_specs=specs,
    )


def _rasterize_view_gbuffer(
    scene: SceneModel,
    part_indices: Sequence[int],
    calibration: GuideCalibration,
    spec: OrthoViewSpec,
    *,
    need_normals: bool = True,
    use_mesh_normal_map: bool = True,
    out_part_id: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Exact 3-bucket software rasterizer returning ``(zbuf, world_nrm_map)`` for one orthographic view.

    Uses dense vectorized barycentric grids for small/medium triangles and exact bounding-box
    edge-function rasterization for large CAD triangles so there are ZERO pinhole gaps.
    """
    W = calibration.tile_w
    H = calibration.tile_h
    zbuf = np.full((H, W), -1e30, dtype=np.float32)
    nrm_map = np.zeros((H, W, 3), dtype=np.float32) if need_normals else None

    toward = np.asarray(spec.toward, dtype=np.float32)

    for pi in part_indices:
        part = scene.parts[pi]
        if len(part.V) == 0 or len(part.F) == 0:
            continue
        if need_normals:
            part.ensure_normals()

        V = part.V.astype(np.float32, copy=False)
        F = part.F
        N = part.N
        UV = part.UV
        TAN = part.TAN
        mat = part.material

        nrm_tex = None
        if need_normals and use_mesh_normal_map and mat.normal_png is not None and UV is not None and TAN is not None:
            nrgb = mat.get_normal_rgb()
            if nrgb is not None:
                nrm_tex = nrgb.astype(np.float32) / 255.0
        nrm_scale = float(mat.normal_scale)

        p0, p1, p2 = F[:, 0], F[:, 1], F[:, 2]
        face_n = np.cross(V[p1] - V[p0], V[p2] - V[p0])
        dots = face_n @ toward
        if mat.double_sided:
            vis = np.abs(dots) > 1e-10
        else:
            vis = dots > -1e-7
        if not np.any(vis):
            continue
        p0, p1, p2 = p0[vis], p1[vis], p2[vis]
        face_flip = (dots[vis] < 0.0) if mat.double_sided else None

        u_all, v_all, z_all = calibration.project_points(V, spec)
        u0, v0, z0 = u_all[p0], v_all[p0], z_all[p0]
        u1, v1, z1 = u_all[p1], v_all[p1], z_all[p1]
        u2, v2, z2 = u_all[p2], v_all[p2], z_all[p2]

        in_view = (
            (np.maximum(np.maximum(u0, u1), u2) >= -0.5)
            & (np.minimum(np.minimum(u0, u1), u2) <= W - 0.5)
            & (np.maximum(np.maximum(v0, v1), v2) >= -0.5)
            & (np.minimum(np.minimum(v0, v1), v2) <= H - 0.5)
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

        def _shade_and_write(
            pa: np.ndarray,
            pb: np.ndarray,
            pc: np.ndarray,
            a: np.ndarray | float,
            b: np.ndarray | float,
            c: np.ndarray | float,
            uu: np.ndarray,
            vv: np.ndarray,
            zz: np.ndarray,
            flip_mask: Optional[np.ndarray],
        ) -> None:
            # Sort ascending by z so farthest writes first and nearest wins cleanly on pixel collisions
            order = np.argsort(zz)
            uu = uu[order]
            vv = vv[order]
            zz = zz[order]
            front = zz > zbuf[vv, uu]
            if not np.any(front):
                return
            idx_ok = order[front]
            uu = uu[front]
            vv = vv[front]
            zz = zz[front]
            zbuf[vv, uu] = zz
            if out_part_id is not None:
                out_part_id[vv, uu] = pi

            if not need_normals or nrm_map is None or N is None:
                return

            pa_f = pa[idx_ok]
            pb_f = pb[idx_ok]
            pc_f = pc[idx_ok]
            if isinstance(a, np.ndarray):
                af = a[idx_ok][:, None]
                bf = b[idx_ok][:, None]  # type: ignore[index]
                cf = c[idx_ok][:, None]  # type: ignore[index]
            else:
                af = a
                bf = b
                cf = c

            nv_vec = af * N[pa_f] + bf * N[pb_f] + cf * N[pc_f]
            nv_vec /= np.maximum(np.linalg.norm(nv_vec, axis=1, keepdims=True), 1e-6)

            if nrm_tex is not None and UV is not None and TAN is not None:
                tuv = af * UV[pa_f] + bf * UV[pb_f] + cf * UV[pc_f]
                ts = _sample_tex_bilinear(nrm_tex, tuv[:, 0], tuv[:, 1]) * 2.0 - 1.0
                ts[:, 0] *= nrm_scale
                ts[:, 1] *= nrm_scale
                t_v = af * TAN[pa_f, :3] + bf * TAN[pb_f, :3] + cf * TAN[pc_f, :3]
                t_v -= nv_vec * np.sum(t_v * nv_vec, axis=1, keepdims=True)
                t_v /= np.maximum(np.linalg.norm(t_v, axis=1, keepdims=True), 1e-6)
                if isinstance(a, np.ndarray):
                    tw_s = a[idx_ok] * TAN[pa_f, 3] + b[idx_ok] * TAN[pb_f, 3] + c[idx_ok] * TAN[pc_f, 3]  # type: ignore[index]
                else:
                    tw_s = a * TAN[pa_f, 3] + b * TAN[pb_f, 3] + c * TAN[pc_f, 3]  # type: ignore[operator]
                tw = np.where(tw_s >= 0.0, 1.0, -1.0)[:, None]
                b_v = np.cross(nv_vec, t_v) * tw
                nw = t_v * ts[:, 0:1] + b_v * ts[:, 1:2] + nv_vec * np.maximum(ts[:, 2:3], 0.05)
                nv_vec = nw / np.maximum(np.linalg.norm(nw, axis=1, keepdims=True), 1e-6)

            if flip_mask is not None:
                fm = flip_mask[idx_ok]
                if np.any(fm):
                    nv_vec[fm] = -nv_vec[fm]

            nrm_map[vv, uu] = nv_vec

        # Bucket 1 & 2: tiny (<=2.5 px) and small (2.5..6.5 px) triangles via dense vectorized barycentric grid
        for mask_bucket in (max_span <= 2.5, (max_span > 2.5) & (max_span <= 6.5)):
            b_ids = np.nonzero(mask_bucket)[0]
            if len(b_ids) == 0:
                continue
            k = int(np.clip(np.ceil(float(max_span[b_ids].max()) * 1.75) + 1, 3, 14))
            bu0, bv0, bz0 = u0[b_ids], v0[b_ids], z0[b_ids]
            bu1, bv1, bz1 = u1[b_ids], v1[b_ids], z1[b_ids]
            bu2, bv2, bz2 = u2[b_ids], v2[b_ids], z2[b_ids]
            bp0, bp1, bp2 = p0[b_ids], p1[b_ids], p2[b_ids]
            bflip = face_flip[b_ids] if face_flip is not None else None

            for i in range(k + 1):
                ai = i / k
                for j in range(k + 1 - i):
                    bj = j / k
                    ck = 1.0 - ai - bj
                    uu = np.rint(ai * bu0 + bj * bu1 + ck * bu2).astype(np.int32)
                    vv = np.rint(ai * bv0 + bj * bv1 + ck * bv2).astype(np.int32)
                    ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
                    if not np.any(ok):
                        continue
                    zz = (ai * bz0[ok] + bj * bz1[ok] + ck * bz2[ok]).astype(np.float32)
                    _shade_and_write(
                        bp0[ok],
                        bp1[ok],
                        bp2[ok],
                        ai,
                        bj,
                        ck,
                        uu[ok],
                        vv[ok],
                        zz,
                        bflip[ok] if bflip is not None else None,
                    )

        # Bucket 3: larger triangles (>6.5 px, including CAD solids) via exact bounding-box rasterizer
        large_ids = np.nonzero(max_span > 6.5)[0]
        for ti in large_ids.tolist():
            x0_f, y0_f, z0_f = float(u0[ti]), float(v0[ti]), float(z0[ti])
            x1_f, y1_f, z1_f = float(u1[ti]), float(v1[ti]), float(z1[ti])
            x2_f, y2_f, z2_f = float(u2[ti]), float(v2[ti]), float(z2[ti])
            bx0 = max(0, int(np.floor(min(x0_f, x1_f, x2_f))))
            bx1 = min(W - 1, int(np.ceil(max(x0_f, x1_f, x2_f))))
            by0 = max(0, int(np.floor(min(y0_f, y1_f, y2_f))))
            by1 = min(H - 1, int(np.ceil(max(y0_f, y1_f, y2_f))))
            if bx0 > bx1 or by0 > by1:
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
            a = ((y1_f - y2_f) * (gx - x2_f) + (x2_f - x1_f) * (gy - y2_f)) / denom
            b = ((y2_f - y0_f) * (gx - x2_f) + (x0_f - x2_f) * (gy - y2_f)) / denom
            c = 1.0 - a - b
            inside = (a >= -1e-4) & (b >= -1e-4) & (c >= -1e-4)
            if not np.any(inside):
                continue
            aa = np.clip(a[inside], 0.0, 1.0)
            bb = np.clip(b[inside], 0.0, 1.0)
            cc = np.clip(c[inside], 0.0, 1.0)
            uu = gx[inside].astype(np.int32)
            vv = gy[inside].astype(np.int32)
            zz = (aa * z0_f + bb * z1_f + cc * z2_f).astype(np.float32)

            front = zz > zbuf[vv, uu]
            if not np.any(front):
                continue
            uu = uu[front]
            vv = vv[front]
            zz = zz[front]
            zbuf[vv, uu] = zz
            if out_part_id is not None:
                out_part_id[vv, uu] = pi

            if not need_normals or nrm_map is None or N is None:
                continue
            aa = aa[front][:, None]
            bb = bb[front][:, None]
            cc = cc[front][:, None]
            ia, ib, ic = int(p0[ti]), int(p1[ti]), int(p2[ti])
            nv_vec = aa * N[ia] + bb * N[ib] + cc * N[ic]
            nv_vec /= np.maximum(np.linalg.norm(nv_vec, axis=1, keepdims=True), 1e-6)

            if nrm_tex is not None and UV is not None and TAN is not None:
                tuv = aa * UV[ia] + bb * UV[ib] + cc * UV[ic]
                ts = _sample_tex_bilinear(nrm_tex, tuv[:, 0], tuv[:, 1]) * 2.0 - 1.0
                ts[:, 0] *= nrm_scale
                ts[:, 1] *= nrm_scale
                t_v = aa * TAN[ia, :3] + bb * TAN[ib, :3] + cc * TAN[ic, :3]
                t_v -= nv_vec * np.sum(t_v * nv_vec, axis=1, keepdims=True)
                t_v /= np.maximum(np.linalg.norm(t_v, axis=1, keepdims=True), 1e-6)
                tw_s = aa[:, 0] * TAN[ia, 3] + bb[:, 0] * TAN[ib, 3] + cc[:, 0] * TAN[ic, 3]
                tw = np.where(tw_s >= 0.0, 1.0, -1.0)[:, None]
                b_v = np.cross(nv_vec, t_v) * tw
                nw = t_v * ts[:, 0:1] + b_v * ts[:, 1:2] + nv_vec * np.maximum(ts[:, 2:3], 0.05)
                nv_vec = nw / np.maximum(np.linalg.norm(nw, axis=1, keepdims=True), 1e-6)

            if face_flip is not None and bool(face_flip[ti]):
                nv_vec = -nv_vec
            nrm_map[vv, uu] = nv_vec

    return zbuf, nrm_map


def render_ortho_guides(
    scene: SceneModel | Path | str,
    out_dir: Optional[Path | str] = None,
    *,
    layout: str = "6view",
    tile_res: int = 512,
    fill_ratio: float = 0.90,
    part_filter: Optional[str] = None,
    use_mesh_normal_map: bool = True,
    clay_rgb: Tuple[float, float, float] = (0.84, 0.82, 0.80),
    focus_bbox: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = None,
) -> Dict[str, Any]:
    """Render pixel-registered 4-view (2x2) or 6-view (3x2) orthographic guide sheets.

    Produces:
      - ``guide_clay.png``: RGBA neutral studio clay turnaround (transparent background)
      - ``guide_normal.png``: OpenGL camera-space normal map (lavender ``(128,128,255)`` bg)
      - ``guide_depth.png``: high-contrast per-view linear Z-depth (``255`` nearest, ``35`` farthest, ``0`` bg)
      - ``guide_mask.png``: binary alpha silhouette mask (``255`` fg, ``0`` bg)
    """
    t0 = time.perf_counter()
    scene_model = load_mesh(scene) if isinstance(scene, (str, Path)) else scene
    part_indices = scene_model.part_indices(part_filter)
    calib = _compute_calibration(
        scene_model,
        part_indices,
        layout=layout,
        tile_res=int(tile_res),
        fill_ratio=float(fill_ratio),
        focus_bbox=focus_bbox,
    )

    tw, th = calib.tile_w, calib.tile_h
    sheet_w, sheet_h = calib.sheet_size
    clay_sheet = np.zeros((sheet_h, sheet_w, 4), dtype=np.uint8)
    normal_sheet = np.full((sheet_h, sheet_w, 3), (128, 128, 255), dtype=np.uint8)
    depth_sheet = np.zeros((sheet_h, sheet_w, 3), dtype=np.uint8)
    mask_sheet = np.zeros((sheet_h, sheet_w), dtype=np.uint8)

    clay_base = np.asarray(clay_rgb, dtype=np.float32)

    for spec in calib.view_specs:
        zbuf, nrm_world = _rasterize_view_gbuffer(
            scene_model,
            part_indices,
            calib,
            spec,
            need_normals=True,
            use_mesh_normal_map=use_mesh_normal_map,
        )
        assert nrm_world is not None
        fg = zbuf > -1e29
        x0, y0 = spec.qx * tw, spec.qy * th
        x1, y1 = x0 + tw, y0 + th

        if not np.any(fg):
            continue

        right = np.asarray(spec.right, dtype=np.float32)
        up = np.asarray(spec.up, dtype=np.float32)
        toward = np.asarray(spec.toward, dtype=np.float32)

        nw = nrm_world[fg]
        # 1. Neutral studio clay shading (soft diffuse key + fill + hemisphere, zero dark shadow crush)
        l_key = right * 0.35 + up * 0.55 + toward * 0.76
        l_key /= np.linalg.norm(l_key)
        l_fill = -right * 0.45 + up * 0.25 + toward * 0.85
        l_fill /= np.linalg.norm(l_fill)
        nd1 = np.maximum(0.0, nw @ l_key)
        nd2 = np.maximum(0.0, nw @ l_fill)
        ndv = np.maximum(0.0, nw @ toward)
        shade = np.clip(0.36 + 0.42 * nd1 + 0.16 * nd2 + 0.08 * ndv, 0.24, 0.98)
        clay_tile = np.zeros((th, tw, 4), dtype=np.uint8)
        clay_tile[fg, :3] = np.clip(np.rint((clay_base[None, :] * shade[:, None]) * 255.0), 0, 255).astype(np.uint8)
        clay_tile[fg, 3] = 255
        clay_sheet[y0:y1, x0:x1] = clay_tile

        # 2. Exact OpenGL camera-space normal map: RGB = N_cam * 0.5 + 0.5
        nc = np.column_stack([nw @ right, nw @ up, np.maximum(nw @ toward, 0.05)])
        nc /= np.maximum(np.linalg.norm(nc, axis=1, keepdims=True), 1e-6)
        nrm_tile = np.full((th, tw, 3), (128, 128, 255), dtype=np.uint8)
        nrm_tile[fg] = np.clip(np.rint((nc * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
        normal_sheet[y0:y1, x0:x1] = nrm_tile

        # 3. High-contrast per-view linear Z-depth: 255 nearest, 35 farthest fg, 0 empty bg
        z_fg = zbuf[fg]
        z_min = float(z_fg.min())
        z_max = float(z_fg.max())
        dep_tile = np.zeros((th, tw, 3), dtype=np.uint8)
        if z_max - z_min > 1e-6:
            d01 = (z_fg - z_min) / (z_max - z_min)
            d_u8 = np.clip(np.rint(35.0 + 220.0 * d01), 35, 255).astype(np.uint8)
        else:
            d_u8 = np.full(len(z_fg), 255, dtype=np.uint8)
        dep_tile[fg] = d_u8[:, None]
        depth_sheet[y0:y1, x0:x1] = dep_tile

        # 4. Exact binary alpha silhouette mask
        m_tile = np.zeros((th, tw), dtype=np.uint8)
        m_tile[fg] = 255
        mask_sheet[y0:y1, x0:x1] = m_tile

    paths: Dict[str, str] = {}
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        p_clay = out / "guide_clay.png"
        p_nrm = out / "guide_normal.png"
        p_dep = out / "guide_depth.png"
        p_msk = out / "guide_mask.png"
        p_cal = out / "guide_calibration.json"

        Image.fromarray(clay_sheet, mode="RGBA").save(p_clay)
        Image.fromarray(normal_sheet, mode="RGB").save(p_nrm)
        Image.fromarray(depth_sheet, mode="RGB").save(p_dep)
        Image.fromarray(mask_sheet, mode="L").save(p_msk)
        p_cal.write_text(json.dumps(calib.to_dict(), indent=2), encoding="utf-8")

        paths = {
            "clay": str(p_clay),
            "normal": str(p_nrm),
            "depth": str(p_dep),
            "mask": str(p_msk),
            "calibration": str(p_cal),
        }

    return {
        "ok": True,
        "op": "render_ortho_guides",
        "layout": calib.layout,
        "sheet_size": [sheet_w, sheet_h],
        "tile_size": [tw, th],
        "calibration": calib,
        "calibration_dict": calib.to_dict(),
        "paths": paths,
        "images": {
            "clay": clay_sheet,
            "normal": normal_sheet,
            "depth": depth_sheet,
            "mask": mask_sheet,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def build_guided_albedo_prompt(subject: str, layout: str = "6view") -> str:
    """Build pixel-locked unlit PBR albedo prompt conditioned on a rendered orthographic clay guide."""
    if layout == "6view":
        grid_name = "3x2 (6-view: Front, Right, Back / Left, Top, Bottom)"
    else:
        grid_name = "2x2 (4-view: Front, Right / Back, Top)"

    return (
        f"Paint rich, production-grade 3D PBR unlit ALBEDO textures, materials, colors, and fine surface details "
        f"for: {subject.strip()} — strictly ONTO the exact 3D clay model shown in this {grid_name} orthographic turnaround guide.\n\n"
        "ABSOLUTE PIXEL-EXACT SILHOUETTE & CAMERA LOCK (HIGHEST PRIORITY):\n"
        f"- Treat the input {grid_name} clay turnaround as a RIGIDLY LOCKED 3D GEOMETRY BLUEPRINT.\n"
        "- Preserve the EXACT pixel coordinates, outer silhouette, scale, pose, proportions, camera orientation, and "
        "tile grid boundaries of EVERY SINGLE VIEW with ZERO drift — do NOT shift, resize, crop, rotate, expand, "
        "or alter ANY silhouette edge by even 1 pixel.\n"
        "- Paint ONLY inside the exact clay silhouettes of the input image. Keep the ENTIRE background outside the "
        "silhouettes completely clean and empty (transparent / pure flat background) with NO grid lines, NO borders, "
        "NO text labels, NO cast shadows, and NO floor reflections.\n\n"
        "CROSS-VIEW CONSISTENCY & UNLIT PBR ALBEDO RULES:\n"
        "- Maintain 100% physically consistent colors, material boundaries, patterns, seams, logos, fasteners, and "
        "surface markings across ALL views (Front, Right, Back, Left, Top, Bottom).\n"
        "- Flat, even, diffuse UNLIT studio albedo lighting ONLY: remove strong directional clay shading, avoid harsh "
        "specular glare, cast shadows, or dark ambient vignette so colors project cleanly onto the 3D UV atlas.\n"
        "- NO 2D black ink outlines, NO comic contour strokes, NO wireframe lines."
    )


def build_guided_normal_prompt(layout: str = "6view") -> str:
    """Build pixel-locked OpenGL camera-space normal map prompt for guided generation."""
    grid_name = "3x2 (6-view)" if layout == "6view" else "2x2 (4-view)"
    return (
        f"Convert this exact {grid_name} orthographic turnaround sheet into a PIXEL-EXACT OpenGL Camera-Space Surface Normal Map.\n\n"
        "ABSOLUTE PIXEL-EXACT REGISTRATION RULES:\n"
        f"- Preserve the EXACT pixel coordinates, silhouette, scale, and {grid_name} tile grid layout of EVERY view. "
        "Do NOT shift, resize, crop, rotate, or alter ANY silhouette edge by even 1 pixel.\n"
        "- NO text, NO borders, NO grid lines, NO lighting/shading, NO albedo colors.\n"
        "- Encode surface normals per-view in each view's own OpenGL camera space: RGB = (N * 0.5 + 0.5) where:\n"
        "  * Camera-facing (+Z): lavender-blue RGB(128, 128, 255)\n"
        "  * Right-facing (+X): pink/red RGB(255, 128, 128)\n"
        "  * Left-facing (-X): cyan/teal RGB(0, 128, 128)\n"
        "  * Up-facing (+Y): bright green RGB(128, 255, 128)\n"
        "  * Down-facing (-Y): magenta/purple RGB(128, 0, 128)\n"
        "- Fill the ENTIRE background outside the silhouettes with pure flat neutral normal lavender-blue RGB(128, 128, 255).\n"
        "- Translate painted panel seams, bevels, engravings, fabric weave, and micro-details into crisp accurate 3D normal relief."
    )


def build_guided_depth_prompt(layout: str = "6view") -> str:
    """Build pixel-locked high-contrast linear orthographic depth map prompt for guided generation."""
    grid_name = "3x2 (6-view)" if layout == "6view" else "2x2 (4-view)"
    return (
        f"Convert this exact {grid_name} orthographic turnaround sheet into a PIXEL-EXACT, HIGH-CONTRAST "
        "Full-Range Linear Orthographic Depth Map (Z-buffer).\n\n"
        "ABSOLUTE PIXEL-EXACT REGISTRATION RULES:\n"
        f"- Preserve the EXACT pixel coordinates, silhouette, scale, and {grid_name} tile grid layout of EVERY view. "
        "Do NOT shift, resize, crop, rotate, or alter ANY silhouette edge by even 1 pixel.\n"
        "- ONLY render depth inside the exact foreground silhouettes; every pixel outside the silhouettes MUST be "
        "pure solid black RGB(0, 0, 0).\n"
        "- NO text, NO borders, NO grid lines, NO lighting/shading, NO albedo colors — pure grayscale linear Z-depth ONLY.\n"
        "- Per-view linear Z encoding: closest foreground point = RGB(255, 255, 255), farthest visible foreground "
        "rim = RGB(35, 35, 35), empty background = RGB(0, 0, 0)."
    )


def _load_image_rgba(src: Path | str | Image.Image | np.ndarray) -> np.ndarray:
    """Load an image source into an ``(H, W, 4)`` uint8 RGBA array."""
    if isinstance(src, np.ndarray):
        arr = np.asarray(src)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr, np.full_like(arr, 255)], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 3:
            alpha = np.full(arr.shape[:2] + (1,), 255, dtype=arr.dtype)
            arr = np.concatenate([arr, alpha], axis=-1)
        if arr.dtype != np.uint8:
            arr = np.clip(np.rint(arr * 255.0 if arr.max(initial=0.0) <= 1.0 else arr), 0, 255).astype(np.uint8)
        return arr
    if isinstance(src, Image.Image):
        return np.asarray(src.convert("RGBA"), dtype=np.uint8)
    return np.asarray(Image.open(Path(src)).convert("RGBA"), dtype=np.uint8)


def _load_image_rgb(src: Path | str | Image.Image | np.ndarray) -> np.ndarray:
    """Load an image source into an ``(H, W, 3)`` uint8 RGB array."""
    if isinstance(src, np.ndarray):
        arr = np.asarray(src)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] >= 3:
            arr = arr[..., :3]
        if arr.dtype != np.uint8:
            arr = np.clip(np.rint(arr * 255.0 if arr.max(initial=0.0) <= 1.0 else arr), 0, 255).astype(np.uint8)
        return arr
    if isinstance(src, Image.Image):
        return np.asarray(src.convert("RGB"), dtype=np.uint8)
    return np.asarray(Image.open(Path(src)).convert("RGB"), dtype=np.uint8)


def mask_sheet_with_guide(
    sheet_bytes: bytes,
    guide_mask: np.ndarray | Path | str | Image.Image,
    *,
    dilate_px: int = 0,
    bg_fill: Optional[Tuple[int, int, int]] = None,
) -> bytes:
    """Mask an AI-generated turnaround sheet with ``guide_mask`` (resized cleanly to match sheet size).

    If ``bg_fill`` is ``None``, outputs RGBA with transparent background outside the mask.
    If ``bg_fill`` is an RGB triple (e.g. ``(0, 0, 0)`` for depth or ``(128, 128, 255)`` for normal),
    outputs RGB composited onto that exact flat background color.
    """
    with Image.open(io.BytesIO(sheet_bytes)) as src_im:
        src_rgba = src_im.convert("RGBA")
        w, h = src_rgba.size

    if isinstance(guide_mask, np.ndarray):
        m_img = Image.fromarray(guide_mask.astype(np.uint8), mode="L")
    elif isinstance(guide_mask, Image.Image):
        m_img = guide_mask.convert("L")
    else:
        m_img = Image.open(Path(guide_mask)).convert("L")

    if m_img.size != (w, h):
        m_img = m_img.resize((w, h), resample=Image.Resampling.BILINEAR)
    m_img = m_img.point(lambda v: 255 if v >= 127 else 0)
    if dilate_px > 0:
        m_img = m_img.filter(ImageFilter.MaxFilter(size=2 * int(dilate_px) + 1))

    m_arr = np.asarray(m_img, dtype=np.uint8) > 127
    src_arr = np.asarray(src_rgba, dtype=np.uint8).copy()

    buf = io.BytesIO()
    if bg_fill is None:
        out_rgba = src_arr
        out_rgba[~m_arr, :3] = 0
        out_rgba[~m_arr, 3] = 0
        # Ensure foreground inside locked silhouette is opaque unless source itself was explicitly keyed
        out_rgba[m_arr, 3] = np.where(out_rgba[m_arr, 3] > 16, 255, 255).astype(np.uint8)
        Image.fromarray(out_rgba, mode="RGBA").save(buf, format="PNG")
    else:
        out_rgb = src_arr[..., :3].copy()
        out_rgb[~m_arr] = np.asarray(bg_fill, dtype=np.uint8)
        Image.fromarray(out_rgb, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _rasterize_uv_gbuffer(
    part: MeshPart,
    tex_size: int,
    *,
    need_tangent: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray]:
    """Rasterize ``part`` triangles into UV space ``(tex_size, tex_size)`` G-buffers.

    Returns ``(pos_map, nrm_map, tan_map, covered_mask)``.
    """
    W = H = int(tex_size)
    pos_map = np.zeros((H, W, 3), dtype=np.float32)
    nrm_map = np.zeros((H, W, 3), dtype=np.float32)
    tan_map = np.zeros((H, W, 4), dtype=np.float32) if (need_tangent and part.TAN is not None) else None
    covered = np.zeros((H, W), dtype=bool)

    if part.UV is None or len(part.F) == 0:
        return pos_map, nrm_map, tan_map, covered

    part.ensure_normals()
    V = part.V.astype(np.float32, copy=False)
    N = part.N
    assert N is not None
    TAN = part.TAN
    UV = part.UV.astype(np.float32, copy=False)
    F = part.F

    u0 = UV[F[:, 0], 0] * (W - 1)
    v0 = UV[F[:, 0], 1] * (H - 1)
    u1 = UV[F[:, 1], 0] * (W - 1)
    v1 = UV[F[:, 1], 1] * (H - 1)
    u2 = UV[F[:, 2], 0] * (W - 1)
    v2 = UV[F[:, 2], 1] * (H - 1)

    max_span = np.maximum(
        np.maximum(np.abs(u1 - u0), np.abs(u2 - u0)),
        np.maximum(np.abs(v1 - v0), np.abs(v2 - v0)),
    )

    # Buckets 1 & 2: tiny (<=3.5 px) and small (3.5..9 px) triangles via vectorized barycentric grid
    for mask_bucket in (max_span <= 3.5, (max_span > 3.5) & (max_span <= 9.0)):
        b_ids = np.nonzero(mask_bucket)[0]
        if len(b_ids) == 0:
            continue
        k = int(np.clip(np.ceil(float(max_span[b_ids].max()) * 1.75) + 1, 3, 18))
        su0, sv0 = u0[b_ids], v0[b_ids]
        su1, sv1 = u1[b_ids], v1[b_ids]
        su2, sv2 = u2[b_ids], v2[b_ids]
        fa, fb, fc = F[b_ids, 0], F[b_ids, 1], F[b_ids, 2]

        for i in range(k + 1):
            ai = i / k
            for j in range(k + 1 - i):
                bj = j / k
                ck = 1.0 - ai - bj
                px = np.rint(ai * su0 + bj * su1 + ck * su2).astype(np.int32)
                py = np.rint(ai * sv0 + bj * sv1 + ck * sv2).astype(np.int32)
                ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
                if not np.any(ok):
                    continue
                px, py = px[ok], py[ok]
                ia, ib, ic = fa[ok], fb[ok], fc[ok]
                pos_map[py, px] = ai * V[ia] + bj * V[ib] + ck * V[ic]
                nv = ai * N[ia] + bj * N[ib] + ck * N[ic]
                nv /= np.maximum(np.linalg.norm(nv, axis=1, keepdims=True), 1e-6)
                nrm_map[py, px] = nv
                if tan_map is not None and TAN is not None:
                    tv = ai * TAN[ia, :3] + bj * TAN[ib, :3] + ck * TAN[ic, :3]
                    tv -= nv * np.sum(tv * nv, axis=1, keepdims=True)
                    tv /= np.maximum(np.linalg.norm(tv, axis=1, keepdims=True), 1e-6)
                    tw = np.where((ai * TAN[ia, 3] + bj * TAN[ib, 3] + ck * TAN[ic, 3]) >= 0.0, 1.0, -1.0)
                    tan_map[py, px, :3] = tv
                    tan_map[py, px, 3] = tw
                covered[py, px] = True

    # Bucket 3: larger triangles (>9 px) via exact bounding-box rasterization
    large_ids = np.nonzero(max_span > 9.0)[0]
    for fi in large_ids.tolist():
        x0_f, y0_f = float(u0[fi]), float(v0[fi])
        x1_f, y1_f = float(u1[fi]), float(v1[fi])
        x2_f, y2_f = float(u2[fi]), float(v2[fi])
        bx0 = max(0, int(np.floor(min(x0_f, x1_f, x2_f))))
        bx1 = min(W - 1, int(np.ceil(max(x0_f, x1_f, x2_f))))
        by0 = max(0, int(np.floor(min(y0_f, y1_f, y2_f))))
        by1 = min(H - 1, int(np.ceil(max(y0_f, y1_f, y2_f))))
        if bx0 > bx1 or by0 > by1:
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
        a = ((y1_f - y2_f) * (gx - x2_f) + (x2_f - x1_f) * (gy - y2_f)) / denom
        b = ((y2_f - y0_f) * (gx - x2_f) + (x0_f - x2_f) * (gy - y2_f)) / denom
        c = 1.0 - a - b
        inside = (a >= -1e-4) & (b >= -1e-4) & (c >= -1e-4)
        if not np.any(inside):
            continue
        aa = np.clip(a[inside], 0.0, 1.0)[:, None]
        bb = np.clip(b[inside], 0.0, 1.0)[:, None]
        cc = np.clip(c[inside], 0.0, 1.0)[:, None]
        px = gx[inside].astype(np.int32)
        py = gy[inside].astype(np.int32)
        ia, ib, ic = int(F[fi, 0]), int(F[fi, 1]), int(F[fi, 2])
        pos_map[py, px] = aa * V[ia] + bb * V[ib] + cc * V[ic]
        nv = aa * N[ia] + bb * N[ib] + cc * N[ic]
        nv /= np.maximum(np.linalg.norm(nv, axis=1, keepdims=True), 1e-6)
        nrm_map[py, px] = nv
        if tan_map is not None and TAN is not None:
            tv = aa * TAN[ia, :3] + bb * TAN[ib, :3] + cc * TAN[ic, :3]
            tv -= nv * np.sum(tv * nv, axis=1, keepdims=True)
            tv /= np.maximum(np.linalg.norm(tv, axis=1, keepdims=True), 1e-6)
            tw = np.where((aa[:, 0] * TAN[ia, 3] + bb[:, 0] * TAN[ib, 3] + cc[:, 0] * TAN[ic, 3]) >= 0.0, 1.0, -1.0)
            tan_map[py, px, :3] = tv
            tan_map[py, px, 3] = tw
        covered[py, px] = True

    return pos_map, nrm_map, tan_map, covered


def _dilate_with_mask(img: np.ndarray, written: np.ndarray, passes: int) -> Tuple[np.ndarray, np.ndarray]:
    """4-neighbor morphological bleed returning ``(dilated_img, reached_mask)``."""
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
    return out, mask


def _fill_occluded_and_bleed(
    img: np.ndarray,
    projected: np.ndarray,
    covered: np.ndarray,
    *,
    is_normal: bool = False,
    inpaint_iters: int = 160,
    dilate_passes: int = 6,
) -> Tuple[np.ndarray, int]:
    """Fill self-occluded UV texels via seeded harmonic diffusion, then bleed chart gutters."""
    occluded = covered & (~projected)
    n_occluded = int(np.sum(occluded))
    out = img.copy()

    if n_occluded > 0:
        # 1. Seed pixels bordering projected regions with valid surface colors (prevents black bg bleed)
        seeded, reached = _dilate_with_mask(out, projected, passes=12)
        if np.any(projected):
            fallback = (
                np.array([128, 128, 255], dtype=np.uint8)
                if is_normal
                else np.clip(np.rint(out[projected].mean(axis=0)), 0, 255).astype(np.uint8)
            )
        else:
            fallback = np.array([128, 128, 255], dtype=np.uint8) if is_normal else np.array([180, 180, 180], dtype=np.uint8)

        still_empty = ~reached
        if np.any(still_empty):
            seeded[still_empty] = fallback
        seeded[projected] = out[projected]
        out = _harmonic_inpaint_rgb(seeded, occluded, iters=inpaint_iters, is_normal=is_normal)

    # 2. Bleed UV chart edges outward into gutter texels for clean mipmapping
    if dilate_passes > 0 and np.any(covered):
        out = _dilate_atlas(out, covered, passes=dilate_passes)
    return out, n_occluded


def _bleed_alpha_rim_tile(
    rgb: np.ndarray,
    alpha: np.ndarray,
    erode_px: int = 2,
    alpha_thresh: float = 0.45,
) -> np.ndarray:
    """Replace 1-2px anti-aliased silhouette rim pixels with nearest deep-interior color (anti-outline bleed)."""
    if erode_px <= 0:
        return rgb
    fg = alpha[..., 0] >= alpha_thresh
    if not np.any(fg):
        return rgb
    interior = fg.copy()
    for _ in range(int(erode_px)):
        shrunk = interior.copy()
        shrunk[1:, :] &= interior[:-1, :]
        shrunk[:-1, :] &= interior[1:, :]
        shrunk[:, 1:] &= interior[:, :-1]
        shrunk[:, :-1] &= interior[:, 1:]
        shrunk[0, :] = False
        shrunk[-1, :] = False
        shrunk[:, 0] = False
        shrunk[:, -1] = False
        if not np.any(shrunk):
            break
        interior = shrunk
    if not np.any(interior):
        return rgb

    out = rgb.copy()
    valid = interior.copy()
    for _ in range(int(erode_px) + 2):
        acc = np.zeros_like(out)
        cnt = np.zeros(valid.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sy0 = max(0, -dy)
            sy1 = out.shape[0] - max(0, dy)
            sx0 = max(0, -dx)
            sx1 = out.shape[1] - max(0, dx)
            ty0 = max(0, dy)
            ty1 = out.shape[0] - max(0, -dy)
            tx0 = max(0, dx)
            tx1 = out.shape[1] - max(0, -dx)
            m = valid[sy0:sy1, sx0:sx1]
            acc[ty0:ty1, tx0:tx1] += out[sy0:sy1, sx0:sx1] * m[..., None]
            cnt[ty0:ty1, tx0:tx1] += m
        fill = (~valid) & (cnt > 0)
        if not np.any(fill):
            break
        out[fill] = acc[fill] / cnt[fill, None]
        valid[fill] = True
    return out


def _dilate_depth_max(arr: np.ndarray, radius: int) -> np.ndarray:
    """Separable 2D morphological maximum filter over a (2*radius+1) square window."""
    r = int(radius)
    if r <= 0:
        return arr
    padded = np.pad(arr, ((r, r), (0, 0)), mode="constant", constant_values=-1e30)
    out_y = padded[r : r + arr.shape[0]].copy()
    for dy in range(-r, r + 1):
        if dy != 0:
            np.maximum(out_y, padded[r + dy : r + dy + arr.shape[0]], out=out_y)
    padded_x = np.pad(out_y, ((0, 0), (r, r)), mode="constant", constant_values=-1e30)
    out = padded_x[:, r : r + arr.shape[1]].copy()
    for dx in range(-r, r + 1):
        if dx != 0:
            np.maximum(out, padded_x[:, r + dx : r + dx + arr.shape[1]], out=out)
    return out


def project_multiview_to_mesh(
    scene: SceneModel,
    calibration: GuideCalibration,
    albedo_sheet: Path | str | Image.Image | np.ndarray,
    normal_sheet: Optional[Path | str | Image.Image | np.ndarray] = None,
    *,
    tex_size: int = 2048,
    unwrap_if_missing: bool = True,
    force_unwrap: bool = False,
    part_filter: Optional[str] = None,
    angle_power: float = 4.0,
    z_eps_ratio: float = 0.012,
    alpha_threshold: float = 0.25,
    inpaint_iters: int = 160,
    dilate_passes: int = 6,
    rim_erode_px: int = 2,
    occluder_margin_px: int = 0,
    overlay_existing: bool = False,
) -> Dict[str, Any]:
    """Project 4-view/6-view Albedo (and optional camera-space Normal) sheets directly onto mesh UVs.

    Preserves 100% of the input mesh geometry (zero Surface Nets voxelization loss), performs exact
    per-view z-buffer visibility testing across all parts in the scene, blends front-facing samples
    with ``w = max(0, dot(n, toward))**angle_power``, converts blended world normals into each part's
    exact tangent space ``(T, B, N)``, fills self-occluded UV texels via harmonic diffusion, and bakes
    PNGs directly into ``part.material``.
    """
    t0 = time.perf_counter()
    alb_rgba = _load_image_rgba(albedo_sheet)
    alb_h, alb_w = alb_rgba.shape[:2]
    alb_tw = alb_w // calibration.cols
    alb_th = alb_h // calibration.rows
    if alb_tw <= 0 or alb_th <= 0:
        raise ValueError(f"Invalid albedo sheet dimensions ({alb_w}x{alb_h}) for {calibration.layout}.")

    nrm_rgb_full: Optional[np.ndarray] = None
    nrm_tw = nrm_th = 0
    if normal_sheet is not None:
        nrm_rgb_full = _load_image_rgb(normal_sheet)
        nrm_h, nrm_w = nrm_rgb_full.shape[:2]
        nrm_tw = nrm_w // calibration.cols
        nrm_th = nrm_h // calibration.rows
        if nrm_tw <= 0 or nrm_th <= 0:
            raise ValueError(f"Invalid normal sheet dimensions ({nrm_w}x{nrm_h}) for {calibration.layout}.")

    # Slice per-view tiles once
    alb_tiles: List[np.ndarray] = []
    alp_tiles: List[np.ndarray] = []
    nrm_tiles: List[Optional[np.ndarray]] = []
    for spec in calibration.view_specs:
        ax0, ay0 = spec.qx * alb_tw, spec.qy * alb_th
        tile_rgba = alb_rgba[ay0 : ay0 + alb_th, ax0 : ax0 + alb_tw]
        t_rgb = tile_rgba[..., :3].astype(np.float32) / 255.0
        t_alp = tile_rgba[..., 3:4].astype(np.float32) / 255.0
        if rim_erode_px > 0:
            t_rgb = _bleed_alpha_rim_tile(t_rgb, t_alp, erode_px=rim_erode_px)
        alb_tiles.append(t_rgb)
        alp_tiles.append(t_alp)
        if nrm_rgb_full is not None:
            nx0, ny0 = spec.qx * nrm_tw, spec.qy * nrm_th
            nrm_tiles.append(nrm_rgb_full[ny0 : ny0 + nrm_th, nx0 : nx0 + nrm_tw].astype(np.float32) / 255.0)
        else:
            nrm_tiles.append(None)

    # Rasterize whole-scene exact z-buffers (and per-pixel part ownership IDs for cross-part occlusion guard)
    all_part_indices = list(range(len(scene.parts)))
    zbufs: List[np.ndarray] = []
    part_ids: List[np.ndarray] = []
    use_part_guard = len(scene.parts) > 1 and int(occluder_margin_px) > 0
    for spec in calibration.view_specs:
        pid_buf = np.full((calibration.tile_h, calibration.tile_w), -1, dtype=np.int32) if use_part_guard else None
        zb, _ = _rasterize_view_gbuffer(
            scene,
            all_part_indices,
            calibration,
            spec,
            need_normals=False,
            use_mesh_normal_map=False,
            out_part_id=pid_buf,
        )
        zbufs.append(zb)
        if pid_buf is not None:
            part_ids.append(pid_buf)

    target_indices = scene.part_indices(part_filter)
    part_reports: List[Dict[str, Any]] = []
    W = H = int(tex_size)
    inv_cal_w = 1.0 / max(float(calibration.tile_w - 1), 1.0)
    inv_cal_h = 1.0 / max(float(calibration.tile_h - 1), 1.0)
    pixel_world = 1.0 / max(float(calibration.px_per_world), 1e-6)
    base_z_eps = max(float(z_eps_ratio) * float(calibration.max_extent), 1.6 * pixel_world)

    for idx in target_indices:
        pt0 = time.perf_counter()
        part = scene.parts[idx]
        if len(part.V) == 0 or len(part.F) == 0:
            continue

        unwrapped = False
        need_unwrap = False if overlay_existing else force_unwrap
        if not overlay_existing and not need_unwrap and unwrap_if_missing:
            if part.UV is None or len(part.UV) != len(part.V):
                need_unwrap = True
            else:
                # Auto-detect overlapping/tiling per-primitive CAD UVs or out-of-bounds UVs
                uv_c = part.UV.astype(np.float64)
                oob = bool(np.any((uv_c < -0.02) | (uv_c > 1.02)))
                du1 = uv_c[part.F[:, 1]] - uv_c[part.F[:, 0]]
                du2 = uv_c[part.F[:, 2]] - uv_c[part.F[:, 0]]
                uv_area_sum = float(np.sum(0.5 * np.abs(du1[:, 0] * du2[:, 1] - du1[:, 1] * du2[:, 0])))
                if oob or uv_area_sum > 1.05 or uv_area_sum < 0.02:
                    need_unwrap = True
        if need_unwrap:
            unwrap_uv_scene(SceneModel(parts=[part]), tex_size=W, rebake=False)
            unwrapped = True

        if part.UV is None or len(part.UV) != len(part.V):
            raise ValueError(f"Part '{part.name}' has no UVs and unwrap_if_missing=False.")

        if part.N is None or len(part.N) != len(part.V) or part.TAN is None or len(part.TAN) != len(part.V):
            recompute_normals_and_tangents(part, recompute_tangents=True)

        want_nrm = nrm_rgb_full is not None and part.TAN is not None
        pos_map, nrm_map, tan_map, covered = _rasterize_uv_gbuffer(part, W, need_tangent=want_nrm)

        # Precompute per-view dilated foreground depth of all OTHER parts so thin occluders
        # (e.g., hair strands over cheeks) cannot bleed across part boundaries due to 1-3px AI jitter.
        other_z_max_views: Optional[List[np.ndarray]] = None
        if use_part_guard:
            other_z_max_views = []
            for vi in range(len(calibration.view_specs)):
                other_z = np.where((part_ids[vi] >= 0) & (part_ids[vi] != idx), zbufs[vi], np.float32(-1e30))
                other_z_max_views.append(_dilate_depth_max(other_z, int(occluder_margin_px)))

        ys, xs = np.nonzero(covered)
        n_cov = len(ys)
        alb_out = np.zeros((H, W, 3), dtype=np.uint8)
        nrm_out = np.full((H, W, 3), (128, 128, 255), dtype=np.uint8)
        projected = np.zeros((H, W), dtype=bool)
        projected_nrm = np.zeros((H, W), dtype=bool)

        if n_cov > 0:
            chunk = 250_000
            for start in range(0, n_cov, chunk):
                end = min(n_cov, start + chunk)
                cy = ys[start:end]
                cx = xs[start:end]
                P = pos_map[cy, cx]
                N = nrm_map[cy, cx]
                m = end - start

                alb_sum = np.zeros((m, 3), dtype=np.float32)
                w_sum = np.zeros(m, dtype=np.float32)
                nw_sum = np.zeros((m, 3), dtype=np.float32) if want_nrm else None
                wn_sum = np.zeros(m, dtype=np.float32) if want_nrm else None

                for vi, spec in enumerate(calibration.view_specs):
                    toward = np.asarray(spec.toward, dtype=np.float32)
                    ndotv = N @ toward
                    front_face = ndotv > 0.04
                    if not np.any(front_face):
                        continue

                    ff_idx = np.nonzero(front_face)[0]
                    P_f = P[ff_idx]
                    nd_f = ndotv[ff_idx]

                    u_cal, v_cal, z_val = calibration.project_points(P_f, spec)
                    ix = np.rint(u_cal).astype(np.int32)
                    iy = np.rint(v_cal).astype(np.int32)
                    in_b = (ix >= 0) & (ix < calibration.tile_w) & (iy >= 0) & (iy < calibration.tile_h)
                    if not np.any(in_b):
                        continue

                    ff_idx = ff_idx[in_b]
                    u_cal = u_cal[in_b]
                    v_cal = v_cal[in_b]
                    z_val = z_val[in_b]
                    ix = ix[in_b]
                    iy = iy[in_b]
                    nd_f = nd_f[in_b]

                    # Slope-adaptive z-buffer visibility test (prevents curved grazing self-shadowing)
                    z_front = zbufs[vi][iy, ix]
                    slope_bias = pixel_world * np.minimum(4.0, (1.0 - nd_f) / np.maximum(nd_f, 0.12))
                    vis = (z_front > -1e29) & (z_val >= (z_front - (base_z_eps + slope_bias)))
                    if use_part_guard and other_z_max_views is not None:
                        pid_here = part_ids[vi][iy, ix]
                        oz_here = other_z_max_views[vi][iy, ix]
                        vis &= (pid_here == idx) | (pid_here < 0)
                        vis &= oz_here <= (z_val - 0.5 * pixel_world)
                        # Also reject grazing silhouettes (< 47 deg from edge) adjacent to ANY other part in 2D
                        vis &= ~((oz_here > -1e29) & (nd_f < 0.68))
                    if not np.any(vis):
                        continue

                    ff_idx = ff_idx[vis]
                    u_norm = np.clip(u_cal[vis] * inv_cal_w, 0.0, 1.0)
                    v_norm = np.clip(v_cal[vis] * inv_cal_h, 0.0, 1.0)
                    nd_v = nd_f[vis]

                    alp_s = _sample_tex_bilinear(alp_tiles[vi], u_norm, v_norm)[:, 0]
                    ok_a = alp_s >= float(alpha_threshold)
                    if not np.any(ok_a):
                        continue

                    ff_idx = ff_idx[ok_a]
                    u_norm = u_norm[ok_a]
                    v_norm = v_norm[ok_a]
                    nd_v = nd_v[ok_a]
                    alp_v = alp_s[ok_a]

                    w = np.power(np.clip(nd_v, 0.0, 1.0), float(angle_power)) * alp_v
                    alb_s = _sample_tex_bilinear(alb_tiles[vi], u_norm, v_norm)
                    alb_sum[ff_idx] += alb_s * w[:, None]
                    w_sum[ff_idx] += w

                    if want_nrm and nw_sum is not None and wn_sum is not None and nrm_tiles[vi] is not None:
                        n_rgb = _sample_tex_bilinear(nrm_tiles[vi], u_norm, v_norm)  # type: ignore[arg-type]
                        nc = n_rgb * 2.0 - 1.0
                        nc[:, 2] = np.maximum(nc[:, 2], 0.05)
                        nc /= np.maximum(np.linalg.norm(nc, axis=1, keepdims=True), 1e-6)
                        right = np.asarray(spec.right, dtype=np.float32)
                        up = np.asarray(spec.up, dtype=np.float32)
                        nw = (
                            nc[:, 0:1] * right[None, :]
                            + nc[:, 1:2] * up[None, :]
                            + nc[:, 2:3] * toward[None, :]
                        )
                        nw /= np.maximum(np.linalg.norm(nw, axis=1, keepdims=True), 1e-6)
                        # Guard against inverted normal fringes at grazing silhouettes
                        agree = np.sum(nw * N[ff_idx], axis=1) > -0.15
                        if np.any(agree):
                            ag_idx = ff_idx[agree]
                            ag_w = w[agree]
                            nw_sum[ag_idx] += nw[agree] * ag_w[:, None]
                            wn_sum[ag_idx] += ag_w

                has_alb = w_sum > 1e-6
                if np.any(has_alb):
                    ay = cy[has_alb]
                    ax = cx[has_alb]
                    col = alb_sum[has_alb] / w_sum[has_alb, None]
                    alb_out[ay, ax] = np.clip(np.rint(col * 255.0), 0, 255).astype(np.uint8)
                    projected[ay, ax] = True

                if want_nrm and tan_map is not None and nw_sum is not None and wn_sum is not None:
                    has_n = wn_sum > 1e-6
                    if np.any(has_n):
                        ny = cy[has_n]
                        nx = cx[has_n]
                        nw_avg = nw_sum[has_n]
                        nw_avg /= np.maximum(np.linalg.norm(nw_avg, axis=1, keepdims=True), 1e-6)
                        nn_v = N[has_n]
                        t_raw = tan_map[ny, nx, :3]
                        t_v = t_raw - nn_v * np.sum(t_raw * nn_v, axis=1, keepdims=True)
                        t_v /= np.maximum(np.linalg.norm(t_v, axis=1, keepdims=True), 1e-6)
                        tw_v = np.where(tan_map[ny, nx, 3] >= 0.0, 1.0, -1.0)[:, None]
                        b_v = np.cross(nn_v, t_v) * tw_v

                        ts_x = np.sum(nw_avg * t_v, axis=1)
                        ts_y = np.sum(nw_avg * b_v, axis=1)
                        ts_z = np.maximum(np.sum(nw_avg * nn_v, axis=1), 0.05)
                        ts = np.column_stack([ts_x, ts_y, ts_z])
                        ts /= np.maximum(np.linalg.norm(ts, axis=1, keepdims=True), 1e-6)
                        nrm_out[ny, nx] = np.clip(np.rint((ts * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
                        projected_nrm[ny, nx] = True

        if overlay_existing and part.material.albedo_png is not None:
            base_alb = part.material.get_albedo_rgb()
            assert base_alb is not None
            if base_alb.shape[:2] != (H, W):
                base_alb = np.asarray(Image.fromarray(base_alb).resize((W, H), Image.Resampling.BILINEAR), dtype=np.uint8)
            merged_alb = base_alb.copy()
            merged_alb[projected] = alb_out[projected]
            alb_final = _dilate_atlas(merged_alb, covered | projected, passes=dilate_passes)
            n_occ_alb = 0
        else:
            alb_final, n_occ_alb = _fill_occluded_and_bleed(
                alb_out,
                projected,
                covered,
                is_normal=False,
                inpaint_iters=inpaint_iters,
                dilate_passes=dilate_passes,
            )
        part.material.set_albedo_rgb(alb_final)
        part.material.base_color_factor = (1.0, 1.0, 1.0, 1.0)

        n_occ_nrm = 0
        if want_nrm:
            if overlay_existing and part.material.normal_png is not None:
                base_nrm = part.material.get_normal_rgb()
                assert base_nrm is not None
                if base_nrm.shape[:2] != (H, W):
                    base_nrm = np.asarray(Image.fromarray(base_nrm).resize((W, H), Image.Resampling.BILINEAR), dtype=np.uint8)
                merged_nrm = base_nrm.copy()
                merged_nrm[projected_nrm] = nrm_out[projected_nrm]
                nrm_final = _dilate_atlas(merged_nrm, covered | projected_nrm, passes=dilate_passes)
                n_occ_nrm = 0
            else:
                nrm_final, n_occ_nrm = _fill_occluded_and_bleed(
                    nrm_out,
                    projected_nrm,
                    covered,
                    is_normal=True,
                    inpaint_iters=inpaint_iters,
                    dilate_passes=dilate_passes,
                )
            part.material.set_normal_rgb(nrm_final)

        part_reports.append(
            {
                "part": part.name,
                "tex_size": W,
                "unwrapped": unwrapped,
                "covered_pct": round(100.0 * float(n_cov) / float(W * H), 2),
                "projected_pct": round(100.0 * float(np.sum(projected)) / float(max(n_cov, 1)), 2),
                "inpainted_albedo_texels": n_occ_alb,
                "has_normal_map": bool(want_nrm),
                "inpainted_normal_texels": n_occ_nrm,
                "elapsed_sec": round(time.perf_counter() - pt0, 3),
            }
        )

    return {
        "ok": True,
        "op": "project_multiview_to_mesh",
        "layout": calibration.layout,
        "tex_size": W,
        "parts": part_reports,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def run_hybrid_guided_generation(
    guide_mesh_path: Path | str | SceneModel,
    prompt: str,
    out_dir: Path | str,
    *,
    mode: str = "project",
    preset_name: str = DEFAULT_PRESET,
    provider_name: str = DEFAULT_PROVIDER,
    model: Optional[str] = None,
    layout: Optional[str] = None,
    image_size: Optional[str] = None,
    tex_size: int = 2048,
    guide_tile_res: int = 512,
    grid_res: Optional[int] = None,
    depth_carve: Optional[float] = None,
    generate_normal: Optional[bool] = None,
    generate_depth: Optional[bool] = None,
    unwrap_if_missing: bool = True,
    mask_dilate_px: int = 2,
    albedo_file: Optional[Path | str] = None,
    normal_file: Optional[Path | str] = None,
    depth_file: Optional[Path | str] = None,
    dry_run: bool = False,
    quiet: bool = False,
    progress_cb: Optional[Callable[[str, int], None]] = None,
) -> Dict[str, Any]:
    """End-to-end CAD/Mannequin-guided Nano Banana 3 hybrid 3D generation pipeline.

    Modes:
      - ``"project"``: project generated multi-view Albedo + Normal maps directly onto the exact
        guide mesh UV atlas (zero Surface Nets voxelization loss).
      - ``"fuse"``: mask generated sheets with the locked guide silhouette and run C++20 Surface Nets
        to carve organic 3D surface relief onto the locked guide silhouette.
    """
    mode_low = mode.strip().lower()
    if mode_low not in ("project", "fuse"):
        raise ValueError(f"Unsupported hybrid mode '{mode}' (expected 'project' or 'fuse').")

    preset = get_preset(preset_name)
    resolved_layout = layout or preset.layout
    resolved_size = image_size or preset.image_size
    resolved_aspect = aspect_for_layout(resolved_layout)
    resolved_grid = int(grid_res) if grid_res is not None else preset.grid_res
    resolved_carve = float(depth_carve) if depth_carve is not None else preset.depth_carve
    gen_normal = preset.generate_normal if generate_normal is None else bool(generate_normal)
    gen_depth = (
        (preset.generate_depth if mode_low == "fuse" else False)
        if generate_depth is None
        else bool(generate_depth)
    )

    prov_key = provider_name.strip().lower()
    provider_cls = PROVIDER_REGISTRY.get(prov_key)
    if provider_cls is None:
        valid = ", ".join(PROVIDER_REGISTRY.keys())
        raise ValueError(f"Unknown provider '{provider_name}'. Available: {valid}")
    resolved_model = model or provider_cls.default_model

    prompts_bundle: Dict[str, Optional[str]] = {
        "albedo_prompt": build_guided_albedo_prompt(prompt, layout=resolved_layout),
        "normal_prompt": build_guided_normal_prompt(layout=resolved_layout) if gen_normal else None,
        "depth_prompt": build_guided_depth_prompt(layout=resolved_layout) if gen_depth else None,
    }

    api_calls = 0 if prov_key == "local" else (1 + int(gen_normal) + int(gen_depth))
    est_cost_usd = 0.0 if prov_key == "local" else round(preset.est_cost_usd * (api_calls / max(preset.api_calls, 1)), 3)
    out_path = Path(out_dir)

    plan: Dict[str, Any] = {
        "ok": True,
        "dry_run": dry_run,
        "mode": mode_low,
        "subject": prompt,
        "guide_mesh": str(guide_mesh_path) if not isinstance(guide_mesh_path, SceneModel) else "<SceneModel>",
        "preset": preset.name,
        "provider": prov_key,
        "model": resolved_model,
        "layout": resolved_layout,
        "aspect_ratio": resolved_aspect,
        "image_size": resolved_size,
        "tex_size": int(tex_size),
        "guide_tile_res": int(guide_tile_res),
        "api_calls": api_calls,
        "est_cost_usd": est_cost_usd,
        "generate_normal": gen_normal,
        "generate_depth": gen_depth,
        "grid_res": resolved_grid,
        "depth_carve": resolved_carve,
        "out_dir": str(out_path),
        "prompts": prompts_bundle,
    }
    if dry_run:
        return plan

    t0 = time.perf_counter()
    out_path.mkdir(parents=True, exist_ok=True)

    def notify(msg: str, pct: int) -> None:
        if progress_cb:
            progress_cb(msg, pct)
        if not quiet:
            print(f"[{pct:3d}%] {msg}", file=sys.stderr, flush=True)

    # Step 1: Load guide mesh & render pixel-exact orthographic guide sheets
    notify(f"Rendering {resolved_layout} orthographic guides ({guide_tile_res}px/tile)...", 10)
    scene = load_mesh(guide_mesh_path) if not isinstance(guide_mesh_path, SceneModel) else guide_mesh_path
    guides_dir = out_path / "guides"
    guide_res = render_ortho_guides(
        scene,
        guides_dir,
        layout=resolved_layout,
        tile_res=int(guide_tile_res),
    )
    calib: GuideCalibration = guide_res["calibration"]
    guide_clay_path = Path(guide_res["paths"]["clay"])
    guide_mask_arr: np.ndarray = guide_res["images"]["mask"]
    guide_clay_bytes = guide_clay_path.read_bytes()

    # Step 2: Condition Nano Banana 3 on guide_clay.png -> pixel-locked Albedo (+ Normal / Depth in parallel)
    provider_kwargs: Dict[str, Any] = {}
    if prov_key == "local":
        provider_kwargs = {
            "albedo_path": albedo_file,
            "normal_path": normal_file,
            "depth_path": depth_file,
        }
    elif model:
        provider_kwargs["model"] = model
    provider = get_provider(prov_key, **provider_kwargs)

    notify(f"Generating pixel-locked {resolved_layout} Albedo ({resolved_size}) via {provider.name}...", 28)
    if prov_key == "local":
        raw_albedo_bytes = provider.generate_albedo(
            prompt=prompts_bundle["albedo_prompt"] or "",
            aspect=resolved_aspect,
            image_size=resolved_size,
            transparent=True,
            thinking_level=preset.thinking_level,
        )
    else:
        raw_albedo_bytes = provider.generate_conditioned(
            ref_png=guide_clay_bytes,
            prompt=prompts_bundle["albedo_prompt"] or "",
            aspect=resolved_aspect,
            image_size=resolved_size,
            thinking_level=preset.thinking_level,
        )

    albedo_raw_path = out_path / "albedo_raw.png"
    albedo_raw_path.write_bytes(raw_albedo_bytes)

    dilate_for_mask = int(mask_dilate_px) if mode_low == "fuse" else 0
    albedo_masked_bytes = mask_sheet_with_guide(raw_albedo_bytes, guide_mask_arr, dilate_px=dilate_for_mask, bg_fill=None)
    albedo_path = out_path / "albedo.png"
    albedo_path.write_bytes(albedo_masked_bytes)

    normal_path: Optional[Path] = None
    depth_path: Optional[Path] = None
    if gen_normal or gen_depth:
        notify("Generating pixel-locked Normal & Depth passes in parallel...", 55)
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_nrm = (
                pool.submit(
                    provider.generate_conditioned,
                    albedo_masked_bytes,
                    prompts_bundle["normal_prompt"] or "",
                    resolved_aspect,
                    resolved_size,
                    preset.thinking_level,
                )
                if gen_normal
                else None
            )
            f_dep = (
                pool.submit(
                    provider.generate_conditioned,
                    albedo_masked_bytes,
                    prompts_bundle["depth_prompt"] or "",
                    resolved_aspect,
                    resolved_size,
                    preset.thinking_level,
                )
                if gen_depth
                else None
            )
            if f_nrm is not None:
                nrm_bytes = mask_sheet_with_guide(
                    f_nrm.result(),
                    guide_mask_arr,
                    dilate_px=dilate_for_mask,
                    bg_fill=(128, 128, 255),
                )
                normal_path = out_path / "normal.png"
                normal_path.write_bytes(nrm_bytes)
            if f_dep is not None:
                dep_bytes = mask_sheet_with_guide(
                    f_dep.result(),
                    guide_mask_arr,
                    dilate_px=dilate_for_mask,
                    bg_fill=(0, 0, 0),
                )
                depth_path = out_path / "depth.png"
                depth_path.write_bytes(dep_bytes)

    # Step 3: Project directly onto guide mesh OR fuse via C++20 Surface Nets
    glb_path = out_path / "asset.glb"
    obj_path = out_path / "asset.obj"
    step3_metrics: Dict[str, Any]

    if mode_low == "project":
        notify(f"Projecting {resolved_layout} PBR Albedo + Normal onto guide mesh UV atlas ({tex_size}px)...", 80)
        scene_out = SceneModel(parts=[p.clone() for p in scene.parts], source_path=scene.source_path)
        proj_info = project_multiview_to_mesh(
            scene_out,
            calib,
            albedo_path,
            normal_sheet=normal_path,
            tex_size=int(tex_size),
            unwrap_if_missing=unwrap_if_missing,
        )
        glb_info = save_glb(scene_out, glb_path)
        obj_info = save_obj(scene_out, obj_path)
        step3_metrics = {"projection": proj_info, "glb_export": glb_info, "obj_export": obj_info}
    else:
        notify(f"Fusing silhouette-locked sheets via C++20 Surface Nets ({resolved_grid}^3)...", 80)
        recon = reconstruct_mesh(
            albedo=albedo_path,
            normal=normal_path,
            depth=depth_path,
            out_prefix=out_path / "asset",
            grid=resolved_grid,
            depth_carve=resolved_carve,
            layout=resolved_layout,
            tex_size=int(tex_size),
            json_output=True,
        )
        step3_metrics = {"reconstruction": recon.get("metrics"), "cpp_elapsed_sec": recon.get("elapsed_sec")}

    elapsed = round(time.perf_counter() - t0, 2)
    notify(f"Hybrid {mode_low} complete in {elapsed}s!", 100)

    meta = {
        "mode": mode_low,
        "subject": prompt,
        "preset": preset.name,
        "provider": provider.name,
        "model": resolved_model,
        "layout": resolved_layout,
        "image_size": resolved_size,
        "tex_size": int(tex_size),
        "est_cost_usd": est_cost_usd,
        "elapsed_sec": elapsed,
    }
    (out_path / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "ok": True,
        "dry_run": False,
        "mode": mode_low,
        "subject": prompt,
        "preset": preset.name,
        "provider": provider.name,
        "model": resolved_model,
        "layout": resolved_layout,
        "image_size": resolved_size,
        "tex_size": int(tex_size),
        "est_cost_usd": est_cost_usd,
        "out_dir": str(out_path),
        "guides": guide_res["paths"],
        "albedo": str(albedo_path),
        "normal": str(normal_path) if normal_path else None,
        "depth": str(depth_path) if depth_path else None,
        "glb": str(glb_path),
        "obj": str(obj_path),
        "metrics": step3_metrics,
        "elapsed_sec": elapsed,
    }


from banana2mesh.hybrid_character import (  # noqa: E402,F401
    build_hybrid_character_body_prompt,
    build_hybrid_character_head_prompt,
    run_hybrid_character_generation,
)


__all__ = [
    "GuideCalibration",
    "OrthoViewSpec",
    "VIEW_SPECS_4",
    "VIEW_SPECS_6",
    "build_guided_albedo_prompt",
    "build_guided_depth_prompt",
    "build_guided_normal_prompt",
    "get_view_specs",
    "mask_sheet_with_guide",
    "project_multiview_to_mesh",
    "render_ortho_guides",
    "run_hybrid_guided_generation",
]
