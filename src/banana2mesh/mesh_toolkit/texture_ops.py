"""Material PBR tuning, texture export/import, grading, and 3D-region harmonic UV texture inpainting."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from banana2mesh.mesh_toolkit.glb_io import MeshPart, SceneModel
from banana2mesh.mesh_toolkit.regions import RegionSpec, select_vertex_weights


def edit_material_scene(
    scene: SceneModel,
    *,
    part_filter: Optional[str] = None,
    metallic: Optional[float] = None,
    roughness: Optional[float] = None,
    normal_scale: Optional[float] = None,
    double_sided: Optional[bool] = None,
    base_color_factor: Optional[Tuple[float, float, float, float]] = None,
    name: Optional[str] = None,
) -> Dict[str, Any]:
    """Update glTF 2.0 PBR metallic-roughness material factors per part or globally."""
    indices = scene.part_indices(part_filter)
    report: List[Dict[str, Any]] = []
    for idx in indices:
        part = scene.parts[idx]
        mat = part.material
        if metallic is not None:
            mat.metallic_factor = float(np.clip(metallic, 0.0, 1.0))
        if roughness is not None:
            mat.roughness_factor = float(np.clip(roughness, 0.0, 1.0))
        if normal_scale is not None:
            mat.normal_scale = float(max(0.0, normal_scale))
        if double_sided is not None:
            mat.double_sided = bool(double_sided)
        if base_color_factor is not None:
            mat.base_color_factor = tuple(float(np.clip(x, 0.0, 1.0)) for x in base_color_factor)  # type: ignore[arg-type]
        if name is not None:
            mat.name = str(name)
        report.append(
            {
                "part": part.name,
                "material": mat.name,
                "metallic": round(mat.metallic_factor, 3),
                "roughness": round(mat.roughness_factor, 3),
                "normal_scale": round(mat.normal_scale, 3),
                "double_sided": mat.double_sided,
                "base_color_factor": [round(x, 3) for x in mat.base_color_factor],
            }
        )
    return {"ok": True, "op": "material", "parts": report}


def export_textures_scene(
    scene: SceneModel,
    out_dir: Path | str,
    *,
    part_filter: Optional[str] = None,
    include_uv_layout: bool = False,
) -> Dict[str, Any]:
    """Extract embedded albedo/normal PNGs (and optional UV wireframe overlay) to out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    indices = scene.part_indices(part_filter)
    exported: List[Dict[str, Any]] = []

    for idx in indices:
        part = scene.parts[idx]
        safe = (part.name or f"part_{idx}").replace(" ", "_")
        entry: Dict[str, Any] = {"part": part.name}
        if part.material.albedo_png is not None:
            p_alb = out / f"{safe}_albedo.png"
            p_alb.write_bytes(part.material.albedo_png)
            entry["albedo"] = str(p_alb)
        if part.material.normal_png is not None:
            p_nrm = out / f"{safe}_normal.png"
            p_nrm.write_bytes(part.material.normal_png)
            entry["normal"] = str(p_nrm)
        if include_uv_layout and part.UV is not None and len(part.F) > 0:
            rgb = part.material.get_albedo_rgb()
            if rgb is not None:
                h, w = rgb.shape[:2]
                canvas = Image.fromarray((rgb.astype(np.float32) * 0.55).astype(np.uint8), mode="RGB")
            else:
                w, h = 1024, 1024
                canvas = Image.new("RGB", (w, h), (20, 20, 24))
            draw = ImageDraw.Draw(canvas)
            uv = part.UV
            step = max(1, len(part.F) // 40_000)
            for a, b, c in part.F[::step]:
                pts = [
                    (float(uv[a, 0]) * (w - 1), float(uv[a, 1]) * (h - 1)),
                    (float(uv[b, 0]) * (w - 1), float(uv[b, 1]) * (h - 1)),
                    (float(uv[c, 0]) * (w - 1), float(uv[c, 1]) * (h - 1)),
                ]
                draw.line([pts[0], pts[1], pts[2], pts[0]], fill=(80, 235, 190), width=1)
            p_uv = out / f"{safe}_uv_layout.png"
            canvas.save(p_uv)
            entry["uv_layout"] = str(p_uv)
        exported.append(entry)

    return {"ok": True, "op": "texture_export", "out_dir": str(out), "parts": exported}


def _harmonic_inpaint_rgb(
    rgb: np.ndarray,
    mask: np.ndarray,
    iters: int = 180,
    is_normal: bool = False,
) -> np.ndarray:
    """Fast vectorized harmonic diffusion inpainting strictly within the masked bounding box."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return rgb
    h, w, _ = rgb.shape
    pad = 8
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + pad + 1)

    sub = rgb[y0:y1, x0:x1].astype(np.float32).copy()
    m = mask[y0:y1, x0:x1].copy()

    # Seed masked pixels with mean of clean boundary ring (fast convergence!)
    # Dilate mask by 2px using shifts to find clean boundary ring
    ring = np.zeros_like(m)
    ring[1:, :] |= m[:-1, :]
    ring[:-1, :] |= m[1:, :]
    ring[:, 1:] |= m[:, :-1]
    ring[:, :-1] |= m[:, 1:]
    ring &= ~m

    if np.any(ring):
        seed_col = sub[ring].mean(axis=0)
    else:
        seed_col = np.array([128.0, 128.0, 255.0], dtype=np.float32) if is_normal else sub.mean(axis=(0, 1))
    sub[m] = seed_col

    # Over-relaxed Jacobi (omega=1.0 safe guaranteed convergence on masked interior)
    inner_y, inner_x = np.nonzero(m[1:-1, 1:-1])
    iy = inner_y + 1
    ix = inner_x + 1
    if len(iy) > 0:
        for _ in range(max(20, int(iters))):
            avg = 0.25 * (
                sub[iy - 1, ix] + sub[iy + 1, ix] + sub[iy, ix - 1] + sub[iy, ix + 1]
            )
            sub[iy, ix] = avg

    if is_normal:
        # Renormalize interpolated tangent-space normals to unit length
        n = (sub[m] / 255.0) * 2.0 - 1.0
        n[:, 2] = np.maximum(n[:, 2], 0.05)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
        sub[m] = np.clip((n * 0.5 + 0.5) * 255.0, 0.0, 255.0)

    out = rgb.copy()
    out[y0:y1, x0:x1] = np.clip(np.rint(sub), 0, 255).astype(np.uint8)
    return out


def _rasterize_region_uv_mask(
    part: MeshPart,
    region: RegionSpec,
    w: int,
    h: int,
    dilate_px: int = 2,
) -> Tuple[np.ndarray, int]:
    """Rasterize triangles inside a 3D RegionSpec into a binary (h, w) UV texel mask."""
    if part.UV is None or len(part.F) == 0:
        return np.zeros((h, w), dtype=bool), 0
    centroids = (part.V[part.F[:, 0]] + part.V[part.F[:, 1]] + part.V[part.F[:, 2]]) / 3.0
    sel_faces = select_vertex_weights(centroids, region) > 0.5
    f_idx = np.nonzero(sel_faces)[0]
    if len(f_idx) == 0:
        return np.zeros((h, w), dtype=bool), 0

    mask_img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask_img)
    uv = part.UV
    F_sel = part.F[f_idx]
    for a, b, c in F_sel:
        pts = [
            (float(uv[a, 0]) * (w - 1), float(uv[a, 1]) * (h - 1)),
            (float(uv[b, 0]) * (w - 1), float(uv[b, 1]) * (h - 1)),
            (float(uv[c, 0]) * (w - 1), float(uv[c, 1]) * (h - 1)),
        ]
        draw.polygon(pts, fill=255)

    if dilate_px > 0:
        mask_img = mask_img.filter(ImageFilter.MaxFilter(size=2 * int(dilate_px) + 1))

    mask = np.asarray(mask_img) > 127
    return mask, int(len(f_idx))


def edit_texture_scene(
    scene: SceneModel,
    *,
    part_filter: Optional[str] = None,
    replace_albedo: Optional[Path | str] = None,
    replace_normal: Optional[Path | str] = None,
    brightness: float = 1.0,
    contrast: float = 1.0,
    saturation: float = 1.0,
    gamma: float = 1.0,
    sharpen: float = 0.0,
    normal_strength: float = 1.0,
    inpaint_region: Optional[RegionSpec] = None,
    inpaint_dilate: int = 2,
    inpaint_iters: int = 180,
    inpaint_normal: bool = True,
) -> Dict[str, Any]:
    """Grade, hot-swap, adjust normal-map strength, or 3D-region harmonically inpaint embedded GLB textures."""
    indices = scene.part_indices(part_filter)
    report: List[Dict[str, Any]] = []

    for idx in indices:
        part = scene.parts[idx]
        mat = part.material
        info: Dict[str, Any] = {"part": part.name}

        if replace_albedo is not None:
            rgb = np.asarray(Image.open(Path(replace_albedo)).convert("RGB"), dtype=np.uint8)
            mat.set_albedo_rgb(rgb)
            info["replaced_albedo"] = str(replace_albedo)
        if replace_normal is not None:
            nrgb = np.asarray(Image.open(Path(replace_normal)).convert("RGB"), dtype=np.uint8)
            mat.set_normal_rgb(nrgb)
            info["replaced_normal"] = str(replace_normal)

        # Albedo grading
        need_grade = (
            abs(brightness - 1.0) > 1e-4
            or abs(contrast - 1.0) > 1e-4
            or abs(saturation - 1.0) > 1e-4
            or abs(gamma - 1.0) > 1e-4
            or sharpen > 1e-4
        )
        if need_grade and mat.albedo_png is not None:
            rgb = mat.get_albedo_rgb()
            assert rgb is not None
            arr = rgb.astype(np.float32) / 255.0
            if abs(gamma - 1.0) > 1e-4:
                arr = np.power(np.clip(arr, 0.0, 1.0), 1.0 / max(gamma, 1e-3))
            if abs(brightness - 1.0) > 1e-4:
                arr = arr * float(brightness)
            if abs(contrast - 1.0) > 1e-4:
                arr = (arr - 0.5) * float(contrast) + 0.5
            if abs(saturation - 1.0) > 1e-4:
                luma = 0.2126 * arr[..., 0:1] + 0.7152 * arr[..., 1:2] + 0.0722 * arr[..., 2:3]
                arr = luma + (arr - luma) * float(saturation)
            out_u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
            if sharpen > 1e-4:
                pil_img = Image.fromarray(out_u8, mode="RGB")
                blurred = np.asarray(pil_img.filter(ImageFilter.GaussianBlur(radius=1.2)), dtype=np.float32)
                sharp = out_u8.astype(np.float32) + float(sharpen) * (out_u8.astype(np.float32) - blurred)
                out_u8 = np.clip(np.rint(sharp), 0, 255).astype(np.uint8)
            mat.set_albedo_rgb(out_u8)
            info["albedo_graded"] = True

        # Tangent-space normal strength scaling (re-normalizes Z properly!)
        if abs(normal_strength - 1.0) > 1e-4 and mat.normal_png is not None:
            nrgb = mat.get_normal_rgb()
            assert nrgb is not None
            n = (nrgb.astype(np.float32) / 255.0) * 2.0 - 1.0
            n[..., 0] *= float(normal_strength)
            n[..., 1] *= float(normal_strength)
            n[..., 2] = np.maximum(n[..., 2], 0.05)
            n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6)
            out_n = np.clip(np.rint((n * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
            mat.set_normal_rgb(out_n)
            info["normal_strength"] = round(float(normal_strength), 3)

        # 3D-region-to-UV harmonic texture inpainting
        if inpaint_region is not None and inpaint_region.has_spatial_filter():
            if mat.albedo_png is not None:
                rgb = mat.get_albedo_rgb()
                assert rgb is not None
                h, w = rgb.shape[:2]
                mask, n_faces = _rasterize_region_uv_mask(part, inpaint_region, w, h, dilate_px=inpaint_dilate)
                n_px = int(np.sum(mask))
                if n_px > 0:
                    repaired = _harmonic_inpaint_rgb(rgb, mask, iters=inpaint_iters, is_normal=False)
                    mat.set_albedo_rgb(repaired)
                    if inpaint_normal and mat.normal_png is not None:
                        nrgb = mat.get_normal_rgb()
                        assert nrgb is not None
                        if nrgb.shape[:2] == (h, w):
                            n_rep = _harmonic_inpaint_rgb(nrgb, mask, iters=inpaint_iters, is_normal=True)
                        else:
                            nh, nw = nrgb.shape[:2]
                            nmask, _ = _rasterize_region_uv_mask(part, inpaint_region, nw, nh, dilate_px=inpaint_dilate)
                            n_rep = _harmonic_inpaint_rgb(nrgb, nmask, iters=inpaint_iters, is_normal=True)
                        mat.set_normal_rgb(n_rep)
                info["inpaint_faces"] = n_faces
                info["inpaint_texels"] = n_px

        report.append(info)

    return {"ok": True, "op": "texture", "parts": report}
