"""Unified Fluent Python SDK for Banana2Mesh v1.0.

Provides ergonomic, chainable wrappers around the 3D mesh toolkit, hybrid AI-CAD bridge,
optional C++20 CAD / parametric character engines, and multi-view generation orchestrators:

    from banana2mesh.sdk import Mesh, Scene, Studio

    scene = (
        Scene.load("model.glb")
        .clean(remove_floaters=True)
        .transform(ground=True, center_xz=True)
    )
    scene.part(0).decimate(target_tris=24000).uv_unwrap(tex_size=2048).material(roughness=0.45)
    scene.save("game_ready.glb")
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from banana2mesh.hybrid import (
    GuideCalibration,
    project_multiview_to_mesh,
    render_ortho_guides,
    run_hybrid_guided_generation,
)
from banana2mesh.mesh_toolkit.geometry_ops import (
    clean_scene,
    clip_scene,
    decimate_scene,
    smooth_scene,
    transform_scene,
)
from banana2mesh.mesh_toolkit.glb_io import (
    MaterialData,
    MeshPart,
    SceneModel,
    load_mesh,
    recompute_normals_and_tangents,
    save_mesh,
)
from banana2mesh.mesh_toolkit.inspect_ops import inspect_part, inspect_scene
from banana2mesh.mesh_toolkit.regions import RegionSpec
from banana2mesh.mesh_toolkit.render_ops import render_scene
from banana2mesh.mesh_toolkit.retopo_ops import retopo_scene, save_quad_obj
from banana2mesh.mesh_toolkit.sculpt_ops import (
    fill_holes_scene,
    probe_scene,
    sculpt_scene,
    symmetry_scene,
)
from banana2mesh.mesh_toolkit.texture_ops import (
    edit_material_scene,
    edit_texture_scene,
    export_textures_scene,
)
from banana2mesh.mesh_toolkit.uv_ops import (
    inspect_uv_part,
    repack_uv_scene,
    unwrap_uv_scene,
)
from banana2mesh.presets import DEFAULT_PRESET
from banana2mesh.providers import DEFAULT_PROVIDER
from banana2mesh.reconstruct import reconstruct_mesh


def _coerce_region(
    region: Optional[RegionSpec] = None,
    *,
    part: Optional[str] = None,
    box: Optional[Tuple[float, float, float, float, float, float]] = None,
    sphere: Optional[Tuple[float, float, float, float]] = None,
    y_range: Optional[Tuple[float, float]] = None,
    plane: Optional[Tuple[float, float, float, float]] = None,
    falloff: float = 0.0,
    invert: bool = False,
) -> RegionSpec:
    """Build a ``RegionSpec`` from an explicit spec or inline spatial kwargs."""
    if region is not None:
        return region
    return RegionSpec(
        part=part,
        box=box,
        sphere=sphere,
        y_range=y_range,
        plane=plane,
        falloff=float(falloff),
        invert=bool(invert),
    )


def _extract_mesh_part(obj: Any, default_name: str = "mesh") -> MeshPart:
    """Extract a ``MeshPart`` from a ``Mesh``, ``MeshPart``, ``Scene``, or ``SceneModel``."""
    if isinstance(obj, Mesh):
        return obj.part
    if isinstance(obj, MeshPart):
        return obj
    if isinstance(obj, Scene):
        if not obj.model.parts:
            raise ValueError("Cannot extract MeshPart from an empty Scene.")
        return obj.model.parts[0]
    if isinstance(obj, SceneModel):
        if not obj.parts:
            raise ValueError("Cannot extract MeshPart from an empty SceneModel.")
        return obj.parts[0]
    if hasattr(obj, "to_mesh_part") and callable(obj.to_mesh_part):
        res = obj.to_mesh_part()
        if isinstance(res, MeshPart):
            return res
    if hasattr(obj, "to_mesh") and callable(obj.to_mesh):
        res = obj.to_mesh()
        return _extract_mesh_part(res, default_name=default_name)
    raise TypeError(f"Expected Mesh or MeshPart (got {type(obj).__name__}).")


class Mesh:
    """Chainable wrapper around a single ``MeshPart`` (geometry, UVs, PBR material)."""

    def __init__(self, part: MeshPart) -> None:
        self._part: MeshPart = part
        self.last_report: Dict[str, Any] = {}

    @classmethod
    def from_arrays(
        cls,
        V: np.ndarray,
        F: np.ndarray,
        *,
        name: str = "mesh",
        N: Optional[np.ndarray] = None,
        UV: Optional[np.ndarray] = None,
        TAN: Optional[np.ndarray] = None,
        COL: Optional[np.ndarray] = None,
        material: Optional[MaterialData] = None,
    ) -> "Mesh":
        part = MeshPart(
            name=name,
            V=np.asarray(V, dtype=np.float32),
            F=np.asarray(F, dtype=np.int32),
            N=None if N is None else np.asarray(N, dtype=np.float32),
            UV=None if UV is None else np.asarray(UV, dtype=np.float32),
            TAN=None if TAN is None else np.asarray(TAN, dtype=np.float32),
            COL=None if COL is None else np.asarray(COL, dtype=np.float32),
            material=material if material is not None else MaterialData(name=f"{name}_mat"),
        )
        if part.N is None and len(part.V) > 0 and len(part.F) > 0:
            recompute_normals_and_tangents(part)
        return cls(part)

    @classmethod
    def load(cls, path: Path | str, part: Optional[Union[str, int]] = None) -> "Mesh":
        """Load a ``.glb`` or ``.obj`` file and return the requested (or first) ``Mesh``."""
        scene = Scene.load(path)
        if not scene.model.parts:
            raise ValueError(f"Loaded mesh file contains no parts: {path}")
        if part is None:
            return scene.part(0)
        return scene.part(part)

    @property
    def part(self) -> MeshPart:
        return self._part

    @property
    def name(self) -> str:
        return self._part.name

    @name.setter
    def name(self, value: str) -> None:
        self._part.name = str(value)

    @property
    def V(self) -> np.ndarray:
        return self._part.V

    @property
    def F(self) -> np.ndarray:
        return self._part.F

    @property
    def N(self) -> Optional[np.ndarray]:
        return self._part.N

    @property
    def UV(self) -> Optional[np.ndarray]:
        return self._part.UV

    @property
    def TAN(self) -> Optional[np.ndarray]:
        return self._part.TAN

    @property
    def COL(self) -> Optional[np.ndarray]:
        return self._part.COL

    @property
    def material_data(self) -> MaterialData:
        return self._part.material

    @property
    def vertices(self) -> int:
        return int(len(self._part.V))

    @property
    def triangles(self) -> int:
        return int(len(self._part.F))

    @property
    def bbox(self) -> Tuple[np.ndarray, np.ndarray]:
        return self._wrap_scene().bbox()

    @property
    def size(self) -> np.ndarray:
        bmin, bmax = self.bbox
        return (bmax - bmin).astype(np.float32)

    @property
    def center(self) -> np.ndarray:
        bmin, bmax = self.bbox
        return (0.5 * (bmin + bmax)).astype(np.float32)

    def _wrap_scene(self) -> SceneModel:
        return SceneModel(parts=[self._part])

    def clone(self, name: Optional[str] = None) -> "Mesh":
        cloned = self._part.clone()
        if name is not None:
            cloned.name = str(name)
        return Mesh(cloned)

    def to_scene(self) -> "Scene":
        """Wrap this ``Mesh`` in a single-part ``Scene``."""
        return Scene(SceneModel(parts=[self._part]))

    def inspect(self, *, fold_angle_deg: float = 165.0) -> Dict[str, Any]:
        """Return quantitative geometry, topology, and material diagnostics."""
        report = inspect_part(self._part, fold_angle_deg=fold_angle_deg)
        self.last_report = report
        return report

    def render(
        self,
        out_png: Path | str,
        *,
        mode: str = "turntable",
        res: int = 512,
        shade: str = "pbr",
        angles: Optional[List[Tuple[float, float]]] = None,
        focus_point: Optional[Tuple[float, float, float]] = None,
        focus_region: Optional[str] = None,
        zoom: float = 1.0,
        annotate: bool = False,
    ) -> Dict[str, Any]:
        """Render a multi-panel diagnostic or turntable PNG contact sheet."""
        report = render_scene(
            self._wrap_scene(),
            out_png,
            mode=mode,
            res=res,
            shade=shade,
            angles=angles,
            focus_point=focus_point,
            focus_region=focus_region,
            zoom=zoom,
            annotate=annotate,
        )
        self.last_report = report
        return report

    def clean(
        self,
        *,
        remove_floaters: bool = True,
        min_component_ratio: float = 0.005,
        keep_largest: Optional[int] = None,
        remove_degenerate: bool = True,
        fix_folds: bool = False,
        fold_angle_deg: float = 165.0,
        fold_iters: int = 3,
        weld_eps: float = 0.0,
        recompute_normals: bool = True,
    ) -> "Mesh":
        """Clean topology hygiene issues (floaters, degenerates, duplicates, micro-folds)."""
        self.last_report = clean_scene(
            self._wrap_scene(),
            remove_floaters=remove_floaters,
            min_component_ratio=min_component_ratio,
            keep_largest=keep_largest,
            remove_degenerate=remove_degenerate,
            fix_folds=fix_folds,
            fold_angle_deg=fold_angle_deg,
            fold_iters=fold_iters,
            weld_eps=weld_eps,
            recompute_normals=recompute_normals,
        )
        return self

    def smooth(
        self,
        *,
        region: Optional[RegionSpec] = None,
        iterations: int = 5,
        lam: float = 0.50,
        mu: float = -0.53,
        mode: str = "taubin",
        preserve_creases_deg: Optional[float] = None,
        box: Optional[Tuple[float, float, float, float, float, float]] = None,
        sphere: Optional[Tuple[float, float, float, float]] = None,
        y_range: Optional[Tuple[float, float]] = None,
        plane: Optional[Tuple[float, float, float, float]] = None,
        falloff: float = 0.0,
        invert: bool = False,
    ) -> "Mesh":
        """Apply UV-seam-safe volume-preserving Taubin or Laplacian smoothing."""
        reg = _coerce_region(
            region, box=box, sphere=sphere, y_range=y_range, plane=plane, falloff=falloff, invert=invert
        )
        self.last_report = smooth_scene(
            self._wrap_scene(),
            reg,
            iterations=iterations,
            lam=lam,
            mu=mu,
            mode=mode,
            preserve_creases_deg=preserve_creases_deg,
        )
        return self

    def sculpt(
        self,
        op: str,
        *,
        region: Optional[RegionSpec] = None,
        amount: float = 0.005,
        strength: float = 0.5,
        iters: int = 2,
        delta: Optional[Tuple[float, float, float]] = None,
        line: Optional[Tuple[float, float, float, float, float, float]] = None,
        radius: float = 0.05,
        box: Optional[Tuple[float, float, float, float, float, float]] = None,
        sphere: Optional[Tuple[float, float, float, float]] = None,
        y_range: Optional[Tuple[float, float]] = None,
        plane: Optional[Tuple[float, float, float, float]] = None,
        falloff: float = 0.0,
        invert: bool = False,
    ) -> "Mesh":
        """Apply surgical 3D sculpting brushes (push, pull, move, flatten, pinch, sharpen, crease)."""
        reg = _coerce_region(
            region, box=box, sphere=sphere, y_range=y_range, plane=plane, falloff=falloff, invert=invert
        )
        self.last_report = sculpt_scene(
            self._wrap_scene(),
            reg,
            op=op,
            amount=amount,
            strength=strength,
            iters=iters,
            delta=delta,
            line=line,
            radius=radius,
        )
        return self

    def symmetry(
        self,
        *,
        axis: str = "x",
        source: str = "+",
        plane_offset: float = 0.0,
        blend: float = 1.0,
        max_search_dist: float = 0.08,
        region: Optional[RegionSpec] = None,
        box: Optional[Tuple[float, float, float, float, float, float]] = None,
        sphere: Optional[Tuple[float, float, float, float]] = None,
        y_range: Optional[Tuple[float, float]] = None,
        plane: Optional[Tuple[float, float, float, float]] = None,
        falloff: float = 0.0,
        invert: bool = False,
    ) -> "Mesh":
        """Enforce bilateral symmetry across an axis plane."""
        reg = _coerce_region(
            region, box=box, sphere=sphere, y_range=y_range, plane=plane, falloff=falloff, invert=invert
        )
        self.last_report = symmetry_scene(
            self._wrap_scene(),
            reg,
            axis=axis,
            source=source,
            plane_offset=plane_offset,
            blend=blend,
            max_search_dist=max_search_dist,
        )
        return self

    def clip(
        self,
        *,
        region: Optional[RegionSpec] = None,
        box: Optional[Tuple[float, float, float, float, float, float]] = None,
        sphere: Optional[Tuple[float, float, float, float]] = None,
        y_range: Optional[Tuple[float, float]] = None,
        plane: Optional[Tuple[float, float, float, float]] = None,
        falloff: float = 0.0,
        invert: bool = False,
    ) -> "Mesh":
        """Delete faces whose centroids fall inside the selected spatial region (use ``invert=True`` to keep inside)."""
        reg = _coerce_region(
            region, box=box, sphere=sphere, y_range=y_range, plane=plane, falloff=falloff, invert=invert
        )
        self.last_report = clip_scene(self._wrap_scene(), reg)
        return self

    def fill_holes(self, *, max_edges: int = 128) -> "Mesh":
        """Detect closed boundary loops (up to ``max_edges``) and cap them cleanly."""
        self.last_report = fill_holes_scene(self._wrap_scene(), max_edges=max_edges)
        return self

    def decimate(
        self,
        *,
        target_tris: Optional[int] = None,
        ratio: Optional[float] = None,
        preserve_seams: bool = True,
    ) -> "Mesh":
        """UV-seam-safe Garland-Heckbert QEM edge-collapse decimation."""
        self.last_report = decimate_scene(
            self._wrap_scene(),
            target_tris=target_tris,
            ratio=ratio,
            preserve_seams=preserve_seams,
        )
        return self

    def retopo(
        self,
        *,
        target_quads: Optional[int] = None,
        all_quad: bool = False,
        crease_angle_deg: float = 42.0,
        shrinkwrap: bool = True,
        quad_obj_path: Optional[Path | str] = None,
    ) -> "Mesh":
        """Curvature-aligned quad retopology (quad-dominant or 100% all-quad)."""
        sc = self._wrap_scene()
        report, part_quads = retopo_scene(
            sc,
            target_quads=target_quads,
            all_quad=all_quad,
            crease_angle_deg=crease_angle_deg,
            shrinkwrap=shrinkwrap,
        )
        if quad_obj_path is not None:
            report["quad_obj"] = save_quad_obj(sc, part_quads, quad_obj_path)
        self.last_report = report
        return self

    def uv_inspect(self) -> Dict[str, Any]:
        """Inspect UV island count, coverage %, flipped tris, and texel stretch."""
        report = inspect_uv_part(self._part)
        self.last_report = report
        return report

    def uv_unwrap(
        self,
        *,
        angle_threshold_deg: float = 48.0,
        min_chart_faces: int = 8,
        tex_size: int = 2048,
        margin_px: int = 6,
        rebake: bool = True,
    ) -> "Mesh":
        """Generate angle-based UV charts with skyline packing and optional PBR texture rebaking."""
        self.last_report = unwrap_uv_scene(
            self._wrap_scene(),
            angle_threshold_deg=angle_threshold_deg,
            min_chart_faces=min_chart_faces,
            tex_size=tex_size,
            margin_px=margin_px,
            rebake=rebake,
        )
        return self

    def uv_repack(
        self,
        *,
        tex_size: int = 2048,
        margin_px: int = 6,
        rebake: bool = True,
    ) -> "Mesh":
        """Repack existing UV islands with uniform world texel density and rebake textures."""
        self.last_report = repack_uv_scene(
            self._wrap_scene(),
            tex_size=tex_size,
            margin_px=margin_px,
            rebake=rebake,
        )
        return self

    def material(
        self,
        *,
        metallic: Optional[float] = None,
        roughness: Optional[float] = None,
        normal_scale: Optional[float] = None,
        double_sided: Optional[bool] = None,
        base_color_factor: Optional[Tuple[float, float, float, float]] = None,
        name: Optional[str] = None,
    ) -> "Mesh":
        """Update glTF 2.0 PBR metallic-roughness material factors."""
        self.last_report = edit_material_scene(
            self._wrap_scene(),
            metallic=metallic,
            roughness=roughness,
            normal_scale=normal_scale,
            double_sided=double_sided,
            base_color_factor=base_color_factor,
            name=name,
        )
        return self

    def texture(
        self,
        *,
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
    ) -> "Mesh":
        """Grade, hot-swap, adjust normal strength, or 3D-region harmonically inpaint textures."""
        self.last_report = edit_texture_scene(
            self._wrap_scene(),
            replace_albedo=replace_albedo,
            replace_normal=replace_normal,
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            gamma=gamma,
            sharpen=sharpen,
            normal_strength=normal_strength,
            inpaint_region=inpaint_region,
            inpaint_dilate=inpaint_dilate,
            inpaint_iters=inpaint_iters,
            inpaint_normal=inpaint_normal,
        )
        return self

    def transform(
        self,
        *,
        center: bool = False,
        center_xz: bool = False,
        ground: bool = False,
        normalize_height: Optional[float] = None,
        translate: Optional[Tuple[float, float, float]] = None,
        rotate_deg: Optional[Tuple[float, float, float]] = None,
        scale: Optional[Tuple[float, float, float]] = None,
    ) -> "Mesh":
        """Apply exact 3D transforms (rotate, scale, normalize-height, center, ground, translate)."""
        self.last_report = transform_scene(
            self._wrap_scene(),
            center=center,
            center_xz=center_xz,
            ground=ground,
            normalize_height=normalize_height,
            translate=translate,
            rotate_deg=rotate_deg,
            scale=scale,
        )
        return self

    def probe(
        self,
        *,
        point: Optional[Tuple[float, float, float]] = None,
        ray: Optional[Tuple[float, float, float, float, float, float]] = None,
        slice_axis: Optional[str] = None,
        slice_value: Optional[float] = None,
        slice_band: float = 0.015,
    ) -> Dict[str, Any]:
        """Exact millimeter-level surface probe (nearest point, raycast hit, or cross-section slice)."""
        report = probe_scene(
            self._wrap_scene(),
            point=point,
            ray=ray,
            slice_axis=slice_axis,
            slice_value=slice_value,
            slice_band=slice_band,
        )
        self.last_report = report
        return report

    def save(self, out_path: Path | str) -> Dict[str, Any]:
        """Save this mesh to ``.glb`` or ``.obj``."""
        report = save_mesh(self._wrap_scene(), out_path)
        self.last_report = report
        return report

    # --- Lazy CAD CSG Boolean Shortcuts (banana2mesh.cad) ---

    def _cad_boolean(self, op: str, other: Union["Mesh", MeshPart], **kwargs: Any) -> "Mesh":
        try:
            import banana2mesh.cad as cad_mod
        except ImportError as exc:
            raise ImportError(
                f"Mesh.{op}() requires the optional banana2mesh.cad module, which is not available."
            ) from exc

        other_part = _extract_mesh_part(other)
        from_part = getattr(cad_mod, "from_mesh_part", None)
        if callable(from_part):
            sa = from_part(self._part)
            sb = from_part(other_part)
            meth_name = "intersection" if op == "intersect" else op
            meth = getattr(sa, meth_name, None) or getattr(sa, op, None)
            if callable(meth):
                res_solid = meth(sb, **kwargs)
                if hasattr(res_solid, "to_mesh_part"):
                    return Mesh(res_solid.to_mesh_part(name=self._part.name, material=self._part.material.clone()))
                return Mesh(_extract_mesh_part(res_solid, default_name=self._part.name))

        fn_candidates = {
            "union": ("mesh_union", "boolean_union", "csg_union", "union"),
            "difference": ("mesh_difference", "boolean_difference", "csg_difference", "difference", "subtract"),
            "intersect": ("mesh_intersect", "boolean_intersect", "boolean_intersection", "csg_intersect", "intersect"),
            "smooth_union": ("mesh_smooth_union", "boolean_smooth_union", "smooth_union"),
        }[op]

        for fn_name in fn_candidates:
            fn = getattr(cad_mod, fn_name, None)
            if callable(fn):
                res = fn(self._part, other_part, **kwargs)
                return Mesh(_extract_mesh_part(res, default_name=self._part.name))

        raise AttributeError(
            f"banana2mesh.cad does not expose a compatible '{op}' boolean operation for MeshPart."
        )

    def union(self, other: Union["Mesh", MeshPart], **kwargs: Any) -> "Mesh":
        """Boolean CSG union with ``other`` (lazy import from ``banana2mesh.cad``)."""
        return self._cad_boolean("union", other, **kwargs)

    def difference(self, other: Union["Mesh", MeshPart], **kwargs: Any) -> "Mesh":
        """Boolean CSG subtraction ``self - other`` (lazy import from ``banana2mesh.cad``)."""
        return self._cad_boolean("difference", other, **kwargs)

    def intersect(self, other: Union["Mesh", MeshPart], **kwargs: Any) -> "Mesh":
        """Boolean CSG intersection with ``other`` (lazy import from ``banana2mesh.cad``)."""
        return self._cad_boolean("intersect", other, **kwargs)

    def smooth_union(
        self,
        other: Union["Mesh", MeshPart],
        radius: Optional[float] = None,
        *,
        k: Optional[float] = None,
        **kwargs: Any,
    ) -> "Mesh":
        """Smooth SDF CSG union with fillet radius ``radius`` (or alias ``k``, lazy import from ``banana2mesh.cad``)."""
        r = float(radius if radius is not None else (k if k is not None else 0.05))
        return self._cad_boolean("smooth_union", other, radius=r, **kwargs)

    # --- Lazy Parametric Character Auto-Fit Shortcut (banana2mesh.character_param) ---

    def auto_fit(self, body: Union["Mesh", MeshPart, "Scene", SceneModel], **kwargs: Any) -> "Mesh":
        """Auto-fit this garment/armor mesh onto a parametric body mesh (lazy import from ``banana2mesh.character_param``)."""
        try:
            import banana2mesh.character_param as char_mod
        except ImportError as exc:
            raise ImportError(
                "Mesh.auto_fit() requires the optional banana2mesh.character_param module, which is not available."
            ) from exc

        body_part = _extract_mesh_part(body)
        for fn_name in ("auto_fit_garment", "auto_fit", "fit_garment_to_body", "fit_to_body"):
            fn = getattr(char_mod, fn_name, None)
            if callable(fn):
                res = fn(self._part, body_part, **kwargs)
                if isinstance(res, tuple) and len(res) >= 1 and isinstance(res[0], MeshPart):
                    out_mesh = Mesh(res[0])
                    if len(res) >= 2 and isinstance(res[1], dict):
                        out_mesh.last_report = res[1]
                    return out_mesh
                if isinstance(res, dict) and "part" in res and isinstance(res["part"], MeshPart):
                    out_mesh = Mesh(res["part"])
                    out_mesh.last_report = res
                    return out_mesh
                return Mesh(_extract_mesh_part(res, default_name=self._part.name))

        raise AttributeError(
            "banana2mesh.character_param does not expose a compatible auto_fit function."
        )

    def __repr__(self) -> str:
        return f"Mesh(name={self.name!r}, vertices={self.vertices}, triangles={self.triangles})"


class Scene:
    """Chainable multi-part 3D scene wrapper around ``SceneModel``."""

    def __init__(self, model: Optional[SceneModel] = None) -> None:
        self._model: SceneModel = model if model is not None else SceneModel(parts=[])
        self.last_report: Dict[str, Any] = {}

    @classmethod
    def load(cls, path: Path | str) -> "Scene":
        """Load a ``.glb`` or ``.obj`` file into a ``Scene``."""
        return cls(load_mesh(path))

    @classmethod
    def from_parts(cls, *parts: Union[Mesh, MeshPart, Sequence[Union[Mesh, MeshPart]]]) -> "Scene":
        """Construct a ``Scene`` from one or more ``Mesh`` or ``MeshPart`` objects."""
        collected: List[MeshPart] = []
        for item in parts:
            if isinstance(item, (list, tuple)):
                for sub in item:
                    collected.append(_extract_mesh_part(sub))
            else:
                collected.append(_extract_mesh_part(item))
        return cls(SceneModel(parts=collected))

    @property
    def model(self) -> SceneModel:
        return self._model

    @property
    def parts(self) -> List[MeshPart]:
        return self._model.parts

    @property
    def part_names(self) -> List[str]:
        return [p.name for p in self._model.parts]

    @property
    def bbox(self) -> Tuple[np.ndarray, np.ndarray]:
        return self._model.bbox()

    @property
    def size(self) -> np.ndarray:
        bmin, bmax = self.bbox
        return (bmax - bmin).astype(np.float32)

    @property
    def center(self) -> np.ndarray:
        bmin, bmax = self.bbox
        return (0.5 * (bmin + bmax)).astype(np.float32)

    def __len__(self) -> int:
        return len(self._model.parts)

    def __iter__(self) -> Iterator[Mesh]:
        for p in self._model.parts:
            yield Mesh(p)

    def __getitem__(self, key: Union[str, int]) -> Mesh:
        return self.part(key)

    def clone(self) -> "Scene":
        return Scene(
            SceneModel(
                parts=[p.clone() for p in self._model.parts],
                source_path=self._model.source_path,
            )
        )

    def add(
        self,
        part: Union[Mesh, MeshPart, "Scene", SceneModel],
        *,
        name: Optional[str] = None,
        clone: bool = False,
    ) -> "Scene":
        """Append a ``Mesh``, ``MeshPart``, or all parts from another ``Scene``."""
        if isinstance(part, Scene):
            incoming = part.model.parts
        elif isinstance(part, SceneModel):
            incoming = part.parts
        else:
            incoming = [_extract_mesh_part(part)]

        for p in incoming:
            mp = p.clone() if clone else p
            if name is not None and len(incoming) == 1:
                mp.name = str(name)
            self._model.parts.append(mp)
        return self

    def part(self, name_or_index: Union[str, int]) -> Mesh:
        """Return a live ``Mesh`` wrapper for the matching part by index or name."""
        if isinstance(name_or_index, int):
            return Mesh(self._model.parts[name_or_index])
        idxs = self._model.part_indices(str(name_or_index))
        return Mesh(self._model.parts[idxs[0]])

    def remove(self, name_or_index: Union[str, int]) -> "Scene":
        """Remove a part from the scene by index or name."""
        if isinstance(name_or_index, int):
            del self._model.parts[name_or_index]
            return self
        idxs = set(self._model.part_indices(str(name_or_index)))
        self._model.parts = [p for i, p in enumerate(self._model.parts) if i not in idxs]
        return self

    def inspect(self, *, fold_angle_deg: float = 165.0) -> Dict[str, Any]:
        """Run full multi-part scene diagnostics with actionable hints."""
        report = inspect_scene(self._model, fold_angle_deg=fold_angle_deg)
        self.last_report = report
        return report

    def render(
        self,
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
        """Render a multi-panel diagnostic or turntable PNG contact sheet."""
        report = render_scene(
            self._model,
            out_png,
            mode=mode,
            part_filter=part_filter,
            res=res,
            shade=shade,
            angles=angles,
            focus_point=focus_point,
            focus_region=focus_region,
            zoom=zoom,
            annotate=annotate,
        )
        self.last_report = report
        return report

    def transform(
        self,
        *,
        part_filter: Optional[str] = None,
        center: bool = False,
        center_xz: bool = False,
        ground: bool = False,
        normalize_height: Optional[float] = None,
        translate: Optional[Tuple[float, float, float]] = None,
        rotate_deg: Optional[Tuple[float, float, float]] = None,
        scale: Optional[Tuple[float, float, float]] = None,
    ) -> "Scene":
        """Apply exact 3D transforms across all (or filtered) parts."""
        self.last_report = transform_scene(
            self._model,
            part_filter=part_filter,
            center=center,
            center_xz=center_xz,
            ground=ground,
            normalize_height=normalize_height,
            translate=translate,
            rotate_deg=rotate_deg,
            scale=scale,
        )
        return self

    def clean(self, *, part_filter: Optional[str] = None, **kwargs: Any) -> "Scene":
        """Clean topology hygiene issues across all (or filtered) parts."""
        self.last_report = clean_scene(self._model, part_filter=part_filter, **kwargs)
        return self

    def decimate(
        self,
        *,
        target_tris: Optional[int] = None,
        ratio: Optional[float] = None,
        part_filter: Optional[str] = None,
        preserve_seams: bool = True,
    ) -> "Scene":
        """Decimate all (or filtered) parts via UV-seam-safe QEM edge collapse."""
        self.last_report = decimate_scene(
            self._model,
            target_tris=target_tris,
            ratio=ratio,
            part_filter=part_filter,
            preserve_seams=preserve_seams,
        )
        return self

    def uv_unwrap(self, *, part_filter: Optional[str] = None, **kwargs: Any) -> "Scene":
        """Angle-based UV unwrapping + packing across all (or filtered) parts."""
        self.last_report = unwrap_uv_scene(self._model, part_filter=part_filter, **kwargs)
        return self

    def material(self, *, part_filter: Optional[str] = None, **kwargs: Any) -> "Scene":
        """Update glTF 2.0 PBR material factors across all (or filtered) parts."""
        self.last_report = edit_material_scene(self._model, part_filter=part_filter, **kwargs)
        return self

    def export_textures(
        self,
        out_dir: Path | str,
        *,
        part_filter: Optional[str] = None,
        include_uv_layout: bool = False,
    ) -> Dict[str, Any]:
        """Extract embedded albedo/normal PNGs (and optional UV wireframe overlays)."""
        report = export_textures_scene(
            self._model,
            out_dir,
            part_filter=part_filter,
            include_uv_layout=include_uv_layout,
        )
        self.last_report = report
        return report

    def render_guides(
        self,
        out_dir: Optional[Path | str] = None,
        *,
        layout: str = "6view",
        tile_res: int = 512,
        fill_ratio: float = 0.90,
        part_filter: Optional[str] = None,
        use_mesh_normal_map: bool = True,
    ) -> Dict[str, Any]:
        """Render pixel-registered 4-view/6-view clay, normal, depth, and mask orthographic guides."""
        report = render_ortho_guides(
            self._model,
            out_dir,
            layout=layout,
            tile_res=tile_res,
            fill_ratio=fill_ratio,
            part_filter=part_filter,
            use_mesh_normal_map=use_mesh_normal_map,
        )
        self.last_report = report
        return report

    def project_sheets(
        self,
        calibration: GuideCalibration,
        albedo_sheet: Path | str | np.ndarray,
        normal_sheet: Optional[Path | str | np.ndarray] = None,
        *,
        tex_size: int = 2048,
        unwrap_if_missing: bool = True,
        force_unwrap: bool = False,
        part_filter: Optional[str] = None,
        **kwargs: Any,
    ) -> "Scene":
        """Project multi-view Albedo (+ optional Normal) sheets directly onto this scene's UV atlas."""
        self.last_report = project_multiview_to_mesh(
            self._model,
            calibration,
            albedo_sheet,
            normal_sheet=normal_sheet,
            tex_size=tex_size,
            unwrap_if_missing=unwrap_if_missing,
            force_unwrap=force_unwrap,
            part_filter=part_filter,
            **kwargs,
        )
        return self

    def paint_with_ai(
        self,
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
        dry_run: bool = False,
        quiet: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Condition Nano Banana 3 on this scene's orthographic guides to paint or fuse PBR 3D textures."""
        report = run_hybrid_guided_generation(
            self._model,
            prompt,
            out_dir,
            mode=mode,
            preset_name=preset_name,
            provider_name=provider_name,
            model=model,
            layout=layout,
            image_size=image_size,
            tex_size=tex_size,
            guide_tile_res=guide_tile_res,
            grid_res=grid_res,
            depth_carve=depth_carve,
            dry_run=dry_run,
            quiet=quiet,
            **kwargs,
        )
        self.last_report = report
        return report

    def auto_rig(
        self,
        rig_profile: Optional[Dict[str, Any]] = None,
        *,
        smooth_iters: int = 6,
    ) -> "Scene":
        """Compute 20-bone humanoid glTF 2.0 skeleton & smooth 4-influence skinning weights in-place."""
        from banana2mesh import rig as rig_mod

        self._model = rig_mod.auto_rig_scene(self._model, rig_profile=rig_profile, smooth_iters=smooth_iters)
        self.last_report = {
            "ok": True,
            "op": "rig:auto",
            "joints": len(self._model.skeleton.joints) if self._model.skeleton else 0,
        }
        return self

    def pose(
        self,
        pose: Union[str, Dict[str, Tuple[float, float, float]]] = "hero_idle",
        *,
        use_dqs: bool = True,
        root_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> "Scene":
        """Return a new posed Scene deformed via Dual-Quaternion or Linear Blend Skinning."""
        from banana2mesh import rig as rig_mod

        posed = rig_mod.pose_scene(self._model, pose=pose, use_dqs=use_dqs, root_offset=root_offset)
        return Scene(posed)

    def add_animation(
        self,
        clip_name: str = "idle_breathe",
        *,
        duration: float = 3.0,
        fps: int = 24,
    ) -> "Scene":
        """Append a looping procedural glTF 2.0 AnimationClip (`idle_breathe`, `hero_turn`, `walk_cycle`)."""
        from banana2mesh import rig as rig_mod

        if self._model.skeleton is None:
            rig_mod.auto_rig_scene(self._model)
        assert self._model.skeleton is not None
        clip = rig_mod.build_animation_clip(self._model.skeleton, clip_name, duration=duration, fps=fps)
        self._model.animations.append(clip)
        self.last_report = {"ok": True, "op": "rig:add_animation", "clip": clip.name, "tracks": len(clip.tracks)}
        return self

    def attach_prop(
        self,
        prop: Union["Mesh", "Scene", SceneModel, Path, str],
        *,
        bone_name: str = "hand_r",
        pose: Optional[Union[str, Dict[str, Tuple[float, float, float]]]] = None,
        local_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        local_euler_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        scale: float = 1.0,
        part_prefix: str = "prop_",
        prop_pivot: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        world_up_align: bool = False,
        socket: Optional[str] = None,
        refine_sword: bool = False,
        blade_length: float = 1.06,
    ) -> "Scene":
        """Attach a weapon/lantern/CAD prop directly to a bone or anatomical palm socket."""
        from banana2mesh import rig as rig_mod

        if isinstance(prop, Mesh):
            prop_model = prop.to_scene().model
        elif isinstance(prop, Scene):
            prop_model = prop.model
        elif isinstance(prop, (str, Path)):
            prop_model = load_mesh(prop)
        else:
            prop_model = prop
        if refine_sword:
            prop_model = rig_mod.refine_sword_proportions(prop_model, blade_length=blade_length)
        self._model = rig_mod.attach_prop_to_bone(
            self._model,
            prop_model,
            bone_name=bone_name,
            pose=pose,
            local_offset=local_offset,
            local_euler_deg=local_euler_deg,
            scale=scale,
            part_prefix=part_prefix,
            prop_pivot=prop_pivot,
            world_up_align=world_up_align,
            socket=socket,
        )
        self.last_report = {"ok": True, "op": "rig:attach_prop", "bone": bone_name}
        return self

    def simulate_physics(
        self,
        *,
        rig_profile: Optional[Dict[str, Any]] = None,
        pose: Optional[Union[str, Dict[str, Tuple[float, float, float]]]] = None,
        wind: Tuple[float, float, float] = (2.8, 0.3, 0.8),
        steps: int = 75,
        dt: float = 1.0 / 60.0,
        hair_preset: str = "anime_hair",
        cloth_preset: str = "silk_cape",
        skirt_preset: str = "pleated_skirt",
        use_dqs: bool = True,
        sim_parts: Sequence[str] = ("hair", "outfit"),
    ) -> "Scene":
        """Return a new Scene with C++20 XPBD cloth & hair physics settled around posed body capsules."""
        from banana2mesh import physics as phys_mod

        draped, metrics = phys_mod.simulate_scene_physics(
            self._model,
            rig_profile=rig_profile,
            pose=pose,
            wind=wind,
            steps=steps,
            dt=dt,
            hair_preset=hair_preset,
            cloth_preset=cloth_preset,
            skirt_preset=skirt_preset,
            use_dqs=use_dqs,
            sim_parts=sim_parts,
        )
        out = Scene(draped)
        out.last_report = metrics
        return out

    def equip_weapon(
        self,
        weapon: Union["Mesh", "Scene", SceneModel, Path, str],
        *,
        rig_profile: Optional[Dict[str, Any]] = None,
        weapon_type: str = "katana",
        bone_name: str = "hand_r",
        refine_proportions: bool = True,
        blade_length: Optional[float] = None,
        ulnar_deg: Optional[float] = None,
        pose: Optional[Union[str, Dict[str, Tuple[float, float, float]]]] = None,
        two_hand_ik: bool = False,
        offhand_weapon: Optional[Union["Mesh", "Scene", SceneModel, Path, str]] = None,
        offhand_type: Optional[str] = None,
    ) -> "Scene":
        """Auto-orient, radius-fit 5 fingers, wrist-align, and equip a weapon (with optional 2-hand IK)."""
        from banana2mesh import combat as combat_mod

        def _unwrap(obj: Union["Mesh", "Scene", SceneModel, Path, str]) -> SceneModel:
            if isinstance(obj, Mesh):
                return obj.to_scene().model
            if isinstance(obj, Scene):
                return obj.model
            if isinstance(obj, (str, Path)):
                return load_mesh(obj)
            return obj

        equipped, info = combat_mod.equip_weapon(
            self._model,
            _unwrap(weapon),
            rig_profile=rig_profile,
            weapon_type=weapon_type,
            bone_name=bone_name,
            refine_proportions=refine_proportions,
            blade_length=blade_length,
            ulnar_deg=ulnar_deg,
            pose=pose,
            two_hand_ik=two_hand_ik,
            offhand_weapon=_unwrap(offhand_weapon) if offhand_weapon is not None else None,
            offhand_type=offhand_type,
        )
        out = Scene(equipped)
        out.last_report = info
        return out

    def add_combat_animation(
        self,
        move: str = "katana_slash_combo",
        *,
        weapon_type: str = "katana",
        grip_radius_m: float = 0.016,
        duration: Optional[float] = None,
        fps: int = 24,
        two_hand_ik: Optional[bool] = None,
        ulnar_deg: Optional[float] = None,
    ) -> "Scene":
        """Append a martial-arts glTF 2.0 AnimationClip (with 2-bone IK & radius-fitted fingers) in-place."""
        from banana2mesh import combat as combat_mod, rig as rig_mod

        if self._model.skeleton is None:
            rig_mod.auto_rig_scene(self._model)
        assert self._model.skeleton is not None
        clip = combat_mod.build_combat_animation(
            self._model.skeleton,
            move=move,
            weapon_type=weapon_type,
            grip_radius_m=grip_radius_m,
            duration=duration,
            fps=fps,
            two_hand_ik=two_hand_ik,
            ulnar_deg=ulnar_deg,
        )
        self._model.animations.append(clip)
        self.last_report = {"ok": True, "op": "combat:add_animation", "move": clip.name, "tracks": len(clip.tracks)}
        return self

    def resolve_penetration(
        self,
        *,
        pose: Optional[Union[str, Dict[str, Tuple[float, float, float]]]] = None,
        root_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        clearance: float = 0.004,
        relax_iters: int = 6,
    ) -> "Scene":
        """Run C++20 posed garment/armor anti-penetration against all posed body & hand capsules in-place."""
        from banana2mesh import physics as phys_mod, rig as rig_mod

        if self._model.skeleton is None:
            rig_mod.auto_rig_scene(self._model)
        assert self._model.skeleton is not None
        world_mats, _ = rig_mod.compute_world_bone_matrices(
            self._model.skeleton, pose=pose, root_offset=root_offset
        )
        disp = phys_mod.resolve_scene_penetration(
            self._model,
            self._model.skeleton,
            world_mats,
            clearance=clearance,
            relax_iters=relax_iters,
        )
        self.last_report = {"ok": True, "op": "physics:resolve_penetration", "displaced": disp}
        return self

    def add_animation_clip(
        self,
        clip_or_builder: Any,
        *,
        rig_profile: Optional[Dict[str, Any]] = None,
    ) -> "Scene":
        """Bake a `b2m.animation.Clip` builder or embed an `AnimationClip` into this scene."""
        from banana2mesh import animation as anim_mod, rig as rig_mod

        if self._model.skeleton is None:
            rig_mod.auto_rig_scene(self._model, rig_profile=rig_profile)
        assert self._model.skeleton is not None
        if isinstance(clip_or_builder, anim_mod.ClipBuilder):
            clip = clip_or_builder.bake(self._model.skeleton)
        else:
            clip = clip_or_builder
        self._model.animations.append(clip)
        metrics = anim_mod.clip_metrics(self._model.skeleton, clip)
        self.last_report = {"ok": True, "op": "animate:add_clip", "name": clip.name, "metrics": metrics}
        return self

    def blend_animations(
        self,
        clip_a: Union[str, int, Any],
        clip_b: Union[str, int, Any],
        *,
        weight: float = 0.5,
        mask: Any = "all",
        fps: int = 24,
        name: Optional[str] = None,
    ) -> "Scene":
        """C++20 masked geodesic SLERP blend of two embedded clips (or preset clip names) onto this scene."""
        from banana2mesh import animation as anim_mod, rig as rig_mod

        if self._model.skeleton is None:
            rig_mod.auto_rig_scene(self._model)
        assert self._model.skeleton is not None
        ca = self._resolve_anim_clip(clip_a)
        cb = self._resolve_anim_clip(clip_b)
        blended = anim_mod.blend_clips(self._model.skeleton, ca, cb, weight=weight, mask=mask, fps=fps, name=name)
        self._model.animations.append(blended)
        self.last_report = {
            "ok": True,
            "op": "animate:blend",
            "name": blended.name,
            "metrics": anim_mod.clip_metrics(self._model.skeleton, blended, fps=fps),
        }
        return self

    def concat_animations(
        self,
        clips: Sequence[Union[str, int, Any]],
        *,
        crossfade_s: float = 0.22,
        fps: int = 24,
        loop: bool = True,
        name: Optional[str] = None,
    ) -> "Scene":
        """C++20 crossfade-stitch a sequence of animations into a seamless glTF 2.0 clip."""
        from banana2mesh import animation as anim_mod, rig as rig_mod

        if self._model.skeleton is None:
            rig_mod.auto_rig_scene(self._model)
        assert self._model.skeleton is not None
        resolved = [self._resolve_anim_clip(c) for c in clips]
        stitched = anim_mod.concat_clips(
            self._model.skeleton, resolved, crossfade_s=crossfade_s, fps=fps, loop=loop, name=name
        )
        self._model.animations.append(stitched)
        self.last_report = {
            "ok": True,
            "op": "animate:concat",
            "name": stitched.name,
            "metrics": anim_mod.clip_metrics(self._model.skeleton, stitched, fps=fps),
        }
        return self

    def mirror_animation(
        self,
        clip_ref: Union[str, int, Any] = -1,
        *,
        fps: int = 24,
        name: Optional[str] = None,
    ) -> "Scene":
        """C++20 exact sagittal YZ-plane L<->R mirror of an embedded or preset animation clip."""
        from banana2mesh import animation as anim_mod, rig as rig_mod

        if self._model.skeleton is None:
            rig_mod.auto_rig_scene(self._model)
        assert self._model.skeleton is not None
        src = self._resolve_anim_clip(clip_ref)
        mir = anim_mod.mirror_clip(self._model.skeleton, src, fps=fps, name=name)
        self._model.animations.append(mir)
        self.last_report = {
            "ok": True,
            "op": "animate:mirror",
            "name": mir.name,
            "metrics": anim_mod.clip_metrics(self._model.skeleton, mir, fps=fps),
        }
        return self

    def animation_metrics(self, clip_ref: Union[str, int, Any] = -1, *, fps: int = 24) -> Dict[str, Any]:
        """Compute C++20 quantitative smoothness, velocity, loop-seam, and floor-clearance metrics."""
        from banana2mesh import animation as anim_mod

        if self._model.skeleton is None:
            raise ValueError("Scene has no skeleton; run auto_rig() first.")
        src = self._resolve_anim_clip(clip_ref)
        rep = anim_mod.clip_metrics(self._model.skeleton, src, fps=fps)
        self.last_report = {"ok": True, "op": "animate:metrics", "name": src.name, **rep}
        return rep

    def _resolve_anim_clip(self, ref: Union[str, int, Any]) -> Any:
        from banana2mesh import animation as anim_mod, combat as combat_mod, rig as rig_mod

        if isinstance(ref, int):
            return self._model.animations[ref]
        if isinstance(ref, str):
            for a in self._model.animations:
                if a.name == ref:
                    return a
            assert self._model.skeleton is not None
            if ref in combat_mod.COMBAT_MOVES:
                return anim_mod.from_combat_move(self._model.skeleton, ref)
            if ref in ("idle_breathe", "hero_turn", "walk_cycle", "sword_flourish", "hand_gesture"):
                return anim_mod.from_rig_clip(self._model.skeleton, ref)
            raise KeyError(f"Animation clip '{ref}' not found in scene, COMBAT_MOVES, or built-in rig clips.")
        if isinstance(ref, anim_mod.ClipBuilder):
            assert self._model.skeleton is not None
            return ref.bake(self._model.skeleton)
        return ref

    def save(self, out_path: Path | str) -> Dict[str, Any]:
        """Save the full multi-part scene to ``.glb`` or ``.obj``."""
        report = save_mesh(self._model, out_path)
        self.last_report = report
        return report

    def __repr__(self) -> str:
        return f"Scene(parts={self.part_names!r})"


class Studio:
    """High-level Banana2Mesh studio entry point for text-to-3D, modular characters, hybrid painting, and reconstruction."""

    def __init__(
        self,
        provider: str = DEFAULT_PROVIDER,
        preset: str = DEFAULT_PRESET,
        *,
        model: Optional[str] = None,
        quiet: bool = False,
    ) -> None:
        self.provider = provider
        self.preset = preset
        self.model = model
        self.quiet = quiet

    def load(self, path: Path | str) -> Scene:
        """Load an existing ``.glb`` or ``.obj`` asset as a fluent ``Scene``."""
        return Scene.load(path)

    def generate(
        self,
        prompt: str,
        out_dir: Path | str,
        *,
        preset: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        layout: Optional[str] = None,
        image_size: Optional[str] = None,
        grid_res: Optional[int] = None,
        depth_carve: Optional[float] = None,
        albedo_file: Optional[Path | str] = None,
        normal_file: Optional[Path | str] = None,
        depth_file: Optional[Path | str] = None,
        dry_run: bool = False,
        progress_cb: Optional[Callable[[str, int], None]] = None,
    ) -> Dict[str, Any]:
        """Run the full Text -> Multi-View -> C++20 Surface Nets 3D asset generation pipeline."""
        from banana2mesh.cli import run_generation

        return run_generation(
            subject=prompt,
            out_dir=out_dir,
            preset_name=preset or self.preset,
            provider_name=provider or self.provider,
            model=model or self.model,
            layout=layout,
            image_size=image_size,
            grid_res=grid_res,
            depth_carve=depth_carve,
            albedo_file=albedo_file,
            normal_file=normal_file,
            depth_file=depth_file,
            dry_run=dry_run,
            quiet=self.quiet,
            progress_cb=progress_cb,
        )

    def generate_character(
        self,
        prompt: str,
        out_dir: Path | str,
        *,
        parts: Sequence[str] | str = ("base", "hair", "outfit"),
        preset: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        grid_res: Optional[int] = None,
        depth_carve: Optional[float] = None,
        skip_views: Optional[str] = "top,bottom",
        dry_run: bool = False,
        progress_cb: Optional[Callable[[str, int], None]] = None,
    ) -> Dict[str, Any]:
        """Run the modular multi-part 3D character pipeline (base + hair + outfit)."""
        from banana2mesh.character import run_character_generation

        return run_character_generation(
            subject=prompt,
            out_dir=out_dir,
            preset_name=preset or self.preset,
            provider_name=provider or self.provider,
            parts=parts,
            model=model or self.model,
            grid_res=grid_res,
            depth_carve=depth_carve,
            skip_views=skip_views,
            dry_run=dry_run,
            quiet=self.quiet,
            progress_cb=progress_cb,
        )

    def paint_mesh(
        self,
        mesh_or_scene: Union[Mesh, MeshPart, Scene, SceneModel, Path, str],
        prompt: str,
        out_dir: Path | str,
        *,
        mode: str = "project",
        preset: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        layout: Optional[str] = None,
        image_size: Optional[str] = None,
        tex_size: int = 2048,
        guide_tile_res: int = 512,
        grid_res: Optional[int] = None,
        depth_carve: Optional[float] = None,
        dry_run: bool = False,
        progress_cb: Optional[Callable[[str, int], None]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Paint or fuse AI-generated PBR multi-view sheets onto a CAD solid, mannequin, or existing mesh."""
        if isinstance(mesh_or_scene, Mesh):
            guide: Path | str | SceneModel = mesh_or_scene.to_scene().model
        elif isinstance(mesh_or_scene, MeshPart):
            guide = SceneModel(parts=[mesh_or_scene])
        elif isinstance(mesh_or_scene, Scene):
            guide = mesh_or_scene.model
        else:
            guide = mesh_or_scene

        return run_hybrid_guided_generation(
            guide_mesh_path=guide,
            prompt=prompt,
            out_dir=out_dir,
            mode=mode,
            preset_name=preset or self.preset,
            provider_name=provider or self.provider,
            model=model or self.model,
            layout=layout,
            image_size=image_size,
            tex_size=tex_size,
            guide_tile_res=guide_tile_res,
            grid_res=grid_res,
            depth_carve=depth_carve,
            dry_run=dry_run,
            quiet=self.quiet,
            progress_cb=progress_cb,
            **kwargs,
        )

    def reconstruct(
        self,
        albedo: Path | str,
        out_prefix: Path | str,
        *,
        normal: Optional[Path | str] = None,
        depth: Optional[Path | str] = None,
        grid: int = 224,
        depth_carve: float = 0.35,
        layout: str = "auto",
        calib_ref: Optional[Path | str] = None,
        skip_views: Optional[str] = None,
        sdf_offset: float = 0.0,
        tex_size: Optional[int] = None,
        binary: Optional[Path | str] = None,
    ) -> Dict[str, Any]:
        """Run the deterministic C++20 Surface Nets reconstructor directly on local multi-view PNGs ($0)."""
        return reconstruct_mesh(
            albedo=albedo,
            out_prefix=out_prefix,
            normal=normal,
            depth=depth,
            grid=grid,
            depth_carve=depth_carve,
            layout=layout,
            calib_ref=calib_ref,
            skip_views=skip_views,
            sdf_offset=sdf_offset,
            tex_size=tex_size,
            json_output=True,
            binary=binary,
        )

    def __repr__(self) -> str:
        return f"Studio(provider={self.provider!r}, preset={self.preset!r}, model={self.model!r})"


__all__ = [
    "Mesh",
    "RegionSpec",
    "Scene",
    "Studio",
]
