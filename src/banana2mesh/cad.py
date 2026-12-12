"""Fluent Python CAD & CSG SDK backed by the zero-dependency Banana2Mesh C++20 kernel.

Provides RAII handle management (`Solid`), constructive primitives, Bishop RMF
lofts/sweeps, 5-mode CSG booleans (`auto`, `exact_bsp`, `arrangements`,
`dual_contour`, `sdf_blend`), dihedral-angle-aware SDF fillets (`rolling_ball`,
`poly_smin`, `chamfer`, `c2_quintic`), space deformers (`twist`, `taper`, `bend`),
procedural displacement (`noise`, `worley`, `flutes`, `tooling`), QEF remeshing,
and direct export to glTF 2.0 (`.glb`) / Wavefront (`.obj`).
"""
from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple, Union

import numpy as np

from banana2mesh.mesh_toolkit.glb_io import (
    MaterialData,
    MeshPart,
    SceneModel,
    save_glb,
    save_obj,
)
from banana2mesh.native import load_native_core

_c_void_p = ctypes.c_void_p
_c_float = ctypes.c_float
_c_int = ctypes.c_int
_c_size_t = ctypes.c_size_t
_c_char_p = ctypes.c_char_p
_c_float_p = ctypes.POINTER(ctypes.c_float)
_c_uint32_p = ctypes.POINTER(ctypes.c_uint32)

_OP_MAP = {
    "union": 0,
    "unite": 0,
    "add": 0,
    "difference": 1,
    "subtract": 1,
    "sub": 1,
    "diff": 1,
    "intersection": 2,
    "intersect": 2,
    "and": 2,
}

_METHOD_MAP = {
    "auto": 0,
    "exact_bsp": 1,
    "bsp": 1,
    "exact": 1,
    "arrangements": 2,
    "arrangement": 2,
    "fwn": 2,
    "dual_contour": 3,
    "dc": 3,
    "qef": 3,
    "sdf_blend": 4,
    "sdf": 4,
    "fillet": 4,
}

_FILLET_MAP = {
    "poly_smin": 0,
    "smin_poly": 0,
    "smin": 0,
    "poly": 0,
    "rolling_ball": 1,
    "rolling": 1,
    "dihedral": 1,
    "chamfer": 2,
    "bevel": 2,
    "c2_quintic": 3,
    "quintic": 3,
    "c2": 3,
}

_AXIS_MAP = {
    "x": 0,
    "y": 1,
    "z": 2,
}

_DEFORM_MAP = {
    "twist": 0,
    "taper": 1,
    "bend": 2,
}

_DISPLACE_MAP = {
    "noise": 0,
    "fbm": 0,
    "worley": 1,
    "cellular": 1,
    "flutes": 2,
    "flute": 2,
    "tooling": 3,
    "hammer": 3,
}


class CadError(RuntimeError):
    """Raised when a native C++20 CAD kernel operation fails."""


@dataclass(frozen=True)
class SolidStats:
    """Topological and geometric diagnostics for a CAD solid."""

    is_closed: bool
    defect_edges: int
    signed_volume: float
    vertices: int
    triangles: int


_BOUND_LIBS: set[int] = set()


def _cad_lib() -> ctypes.CDLL:
    lib = load_native_core()
    lib_id = id(lib)
    if lib_id not in _BOUND_LIBS:
        _configure_bindings(lib)
        _BOUND_LIBS.add(lib_id)
    return lib


def _configure_bindings(lib: ctypes.CDLL) -> None:
    # Memory & errors
    lib.b2m_cad_last_error.argtypes = []
    lib.b2m_cad_last_error.restype = _c_char_p

    lib.b2m_cad_free_buf.argtypes = [_c_void_p]
    lib.b2m_cad_free_buf.restype = None

    lib.b2m_cad_mesh_free.argtypes = [_c_void_p]
    lib.b2m_cad_mesh_free.restype = None

    lib.b2m_cad_mesh_clone.argtypes = [_c_void_p]
    lib.b2m_cad_mesh_clone.restype = _c_void_p

    # Import / export / stats
    lib.b2m_cad_mesh_from_buffers.argtypes = [
        _c_float_p,
        _c_size_t,
        _c_uint32_p,
        _c_size_t,
        _c_float_p,
    ]
    lib.b2m_cad_mesh_from_buffers.restype = _c_void_p

    lib.b2m_cad_mesh_get_buffers.argtypes = [
        _c_void_p,
        ctypes.POINTER(_c_float_p),
        ctypes.POINTER(_c_float_p),
        ctypes.POINTER(_c_float_p),
        ctypes.POINTER(_c_size_t),
        ctypes.POINTER(_c_uint32_p),
        ctypes.POINTER(_c_size_t),
    ]
    lib.b2m_cad_mesh_get_buffers.restype = _c_int

    lib.b2m_cad_mesh_stats.argtypes = [
        _c_void_p,
        ctypes.POINTER(_c_int),
        ctypes.POINTER(_c_int),
        ctypes.POINTER(_c_float),
    ]
    lib.b2m_cad_mesh_stats.restype = _c_int

    # Primitives
    lib.b2m_cad_box.argtypes = [_c_float, _c_float, _c_float, _c_float]
    lib.b2m_cad_box.restype = _c_void_p

    lib.b2m_cad_sphere.argtypes = [_c_float, _c_int, _c_int]
    lib.b2m_cad_sphere.restype = _c_void_p

    lib.b2m_cad_cylinder.argtypes = [_c_float, _c_float, _c_float, _c_int]
    lib.b2m_cad_cylinder.restype = _c_void_p

    lib.b2m_cad_capsule.argtypes = [_c_float, _c_float, _c_int, _c_int]
    lib.b2m_cad_capsule.restype = _c_void_p

    lib.b2m_cad_torus.argtypes = [_c_float, _c_float, _c_int, _c_int]
    lib.b2m_cad_torus.restype = _c_void_p

    lib.b2m_cad_extrude_poly.argtypes = [_c_float_p, _c_size_t, _c_float, _c_float]
    lib.b2m_cad_extrude_poly.restype = _c_void_p

    lib.b2m_cad_revolve_poly.argtypes = [_c_float_p, _c_size_t, _c_int, _c_float]
    lib.b2m_cad_revolve_poly.restype = _c_void_p

    lib.b2m_cad_sweep_profile.argtypes = [
        _c_float_p,
        _c_size_t,
        _c_float_p,
        _c_size_t,
        _c_float_p,
        _c_int,
        _c_int,
    ]
    lib.b2m_cad_sweep_profile.restype = _c_void_p

    lib.b2m_cad_crystal.argtypes = [_c_float, _c_int, _c_int]
    lib.b2m_cad_crystal.restype = _c_void_p

    lib.b2m_cad_text.argtypes = [_c_char_p, _c_float, _c_float, _c_float]
    lib.b2m_cad_text.restype = _c_void_p

    # Transforms & arrays
    lib.b2m_cad_transform.argtypes = [
        _c_void_p,
        _c_float, _c_float, _c_float,
        _c_float, _c_float, _c_float,
        _c_float, _c_float, _c_float,
    ]
    lib.b2m_cad_transform.restype = _c_void_p

    lib.b2m_cad_merge.argtypes = [ctypes.POINTER(_c_void_p), _c_size_t]
    lib.b2m_cad_merge.restype = _c_void_p

    lib.b2m_cad_mirror.argtypes = [_c_void_p, _c_int, _c_int]
    lib.b2m_cad_mirror.restype = _c_void_p

    lib.b2m_cad_polar_array.argtypes = [_c_void_p, _c_int, _c_int, _c_float]
    lib.b2m_cad_polar_array.restype = _c_void_p

    # Booleans
    lib.b2m_cad_boolean.argtypes = [
        _c_void_p,
        _c_void_p,
        _c_int,
        _c_int,
        _c_int,
        _c_float,
        _c_int,
    ]
    lib.b2m_cad_boolean.restype = _c_void_p

    # Deformers & surface ops
    lib.b2m_cad_deform.argtypes = [_c_void_p, _c_int, _c_float, _c_int]
    lib.b2m_cad_deform.restype = _c_void_p

    lib.b2m_cad_displace.argtypes = [_c_void_p, _c_int, _c_float, _c_float, _c_int]
    lib.b2m_cad_displace.restype = _c_void_p

    lib.b2m_cad_refine.argtypes = [_c_void_p, _c_float]
    lib.b2m_cad_refine.restype = _c_void_p

    lib.b2m_cad_remesh_dual_contour.argtypes = [_c_void_p, _c_int, _c_float]
    lib.b2m_cad_remesh_dual_contour.restype = _c_void_p


def _last_error(lib: ctypes.CDLL) -> str:
    raw = lib.b2m_cad_last_error()
    if not raw:
        return "unknown CAD kernel error"
    return raw.decode("utf-8", errors="replace")


def _check_handle(lib: ctypes.CDLL, ptr: Optional[int], op_name: str) -> int:
    if not ptr:
        raise CadError(f"{op_name} failed: {_last_error(lib)}")
    return int(ptr)


def _resolve_enum(val: Union[int, str], mapping: dict[str, int], kind_name: str) -> int:
    if isinstance(val, int):
        return val
    key = str(val).strip().lower().replace("-", "_").replace(" ", "_")
    if key in mapping:
        return mapping[key]
    valid = ", ".join(sorted(mapping.keys()))
    raise ValueError(f"Unknown {kind_name} '{val}'. Expected one of: {valid}")


def _resolve_axis(axis: Union[int, str]) -> int:
    if isinstance(axis, int):
        if axis not in (0, 1, 2):
            raise ValueError(f"Axis index must be 0 (X), 1 (Y), or 2 (Z), got {axis}")
        return axis
    return _resolve_enum(axis, _AXIS_MAP, "axis")


class Solid:
    """RAII wrapper around a native C++20 `b2m_cad_mesh*` solid handle."""

    __slots__ = ("_handle", "_lib")

    def __init__(self, handle: int, lib: Optional[ctypes.CDLL] = None) -> None:
        if not handle:
            raise CadError("Cannot construct Solid from a null native handle")
        self._handle: int = int(handle)
        self._lib: ctypes.CDLL = lib if lib is not None else _cad_lib()

    @property
    def handle(self) -> int:
        if not self._handle:
            raise CadError("Solid handle has already been freed")
        return self._handle

    def close(self) -> None:
        """Explicitly release the underlying C++ mesh memory."""
        h = self._handle
        if h:
            self._handle = 0
            self._lib.b2m_cad_mesh_free(_c_void_p(h))

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                self._lib.b2m_cad_mesh_free(_c_void_p(h))
            except Exception:
                pass

    def __enter__(self) -> "Solid":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def clone(self) -> "Solid":
        ptr = _check_handle(self._lib, self._lib.b2m_cad_mesh_clone(_c_void_p(self.handle)), "clone")
        return Solid(ptr, self._lib)

    # ---------------- Export & Diagnostics ----------------

    def buffers(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Extract `(V, N, UV, F)` numpy arrays (`float32` / `int32`) from the native mesh."""
        pos_p = _c_float_p()
        nrm_p = _c_float_p()
        uv_p = _c_float_p()
        tri_p = _c_uint32_p()
        nv = _c_size_t(0)
        nf = _c_size_t(0)

        rc = self._lib.b2m_cad_mesh_get_buffers(
            _c_void_p(self.handle),
            ctypes.byref(pos_p),
            ctypes.byref(nrm_p),
            ctypes.byref(uv_p),
            ctypes.byref(nv),
            ctypes.byref(tri_p),
            ctypes.byref(nf),
        )
        if rc != 0:
            raise CadError(f"get_buffers failed: {_last_error(self._lib)}")

        try:
            n_verts = int(nv.value)
            n_tris = int(nf.value)
            if n_verts > 0:
                V = np.ctypeslib.as_array(pos_p, shape=(n_verts, 3)).astype(np.float32, copy=True)
                N = np.ctypeslib.as_array(nrm_p, shape=(n_verts, 3)).astype(np.float32, copy=True)
                UV = np.ctypeslib.as_array(uv_p, shape=(n_verts, 2)).astype(np.float32, copy=True)
            else:
                V = np.zeros((0, 3), dtype=np.float32)
                N = np.zeros((0, 3), dtype=np.float32)
                UV = np.zeros((0, 2), dtype=np.float32)
            if n_tris > 0:
                F = np.ctypeslib.as_array(tri_p, shape=(n_tris, 3)).astype(np.int32, copy=True)
            else:
                F = np.zeros((0, 3), dtype=np.int32)
            return V, N, UV, F
        finally:
            if pos_p:
                self._lib.b2m_cad_free_buf(pos_p)
            if nrm_p:
                self._lib.b2m_cad_free_buf(nrm_p)
            if uv_p:
                self._lib.b2m_cad_free_buf(uv_p)
            if tri_p:
                self._lib.b2m_cad_free_buf(tri_p)

    def stats(self) -> SolidStats:
        """Return closedness, defect edge count, signed volume, and vertex/triangle counts."""
        is_closed = _c_int(0)
        defects = _c_int(0)
        vol = _c_float(0.0)
        rc = self._lib.b2m_cad_mesh_stats(
            _c_void_p(self.handle),
            ctypes.byref(is_closed),
            ctypes.byref(defects),
            ctypes.byref(vol),
        )
        if rc != 0:
            raise CadError(f"stats failed: {_last_error(self._lib)}")

        nv = _c_size_t(0)
        nf = _c_size_t(0)
        rc2 = self._lib.b2m_cad_mesh_get_buffers(
            _c_void_p(self.handle),
            None,
            None,
            None,
            ctypes.byref(nv),
            None,
            ctypes.byref(nf),
        )
        if rc2 != 0:
            raise CadError(f"stats count query failed: {_last_error(self._lib)}")

        return SolidStats(
            is_closed=bool(is_closed.value),
            defect_edges=int(defects.value),
            signed_volume=float(vol.value),
            vertices=int(nv.value),
            triangles=int(nf.value),
        )

    def to_mesh_part(
        self,
        name: str = "solid",
        material: Optional[MaterialData] = None,
    ) -> MeshPart:
        """Convert this solid into a `MeshPart` compatible with `mesh_toolkit`."""
        V, N, UV, F = self.buffers()
        mat = material.clone() if material is not None else MaterialData(name=f"{name}_mat")
        return MeshPart(name=name, V=V, F=F, N=N, UV=UV, material=mat)

    def to_scene(
        self,
        name: str = "solid",
        material: Optional[MaterialData] = None,
    ) -> SceneModel:
        """Wrap this solid as a single-part `SceneModel`."""
        return SceneModel(parts=[self.to_mesh_part(name=name, material=material)])

    def save(
        self,
        path: Path | str,
        *,
        name: str = "solid",
        material: Optional[MaterialData] = None,
    ) -> dict:
        """Save this solid to `.glb` or `.obj` via `mesh_toolkit.glb_io`."""
        out = Path(path)
        scene = self.to_scene(name=name, material=material)
        ext = out.suffix.lower()
        if ext == ".obj":
            return save_obj(scene, out)
        return save_glb(scene, out)

    # ---------------- Transforms & Arrays ----------------

    def transform(
        self,
        *,
        translate: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotate: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        scale: Union[float, Tuple[float, float, float]] = (1.0, 1.0, 1.0),
    ) -> "Solid":
        tx, ty, tz = (float(translate[0]), float(translate[1]), float(translate[2]))
        rx, ry, rz = (float(rotate[0]), float(rotate[1]), float(rotate[2]))
        if isinstance(scale, (int, float)):
            sx = sy = sz = float(scale)
        else:
            sx, sy, sz = (float(scale[0]), float(scale[1]), float(scale[2]))
        ptr = _check_handle(
            self._lib,
            self._lib.b2m_cad_transform(
                _c_void_p(self.handle), tx, ty, tz, rx, ry, rz, sx, sy, sz
            ),
            "transform",
        )
        return Solid(ptr, self._lib)

    def translate(
        self,
        tx: Union[float, Sequence[float]] = 0.0,
        ty: float = 0.0,
        tz: float = 0.0,
    ) -> "Solid":
        if isinstance(tx, (tuple, list, np.ndarray)):
            t = (float(tx[0]), float(tx[1]), float(tx[2]))
        else:
            t = (float(tx), float(ty), float(tz))
        return self.transform(translate=t)

    def rotate(
        self,
        rx: Union[float, Sequence[float]] = 0.0,
        ry: float = 0.0,
        rz: float = 0.0,
    ) -> "Solid":
        """Rotate by Euler degrees (Rx then Ry then Rz)."""
        if isinstance(rx, (tuple, list, np.ndarray)):
            r = (float(rx[0]), float(rx[1]), float(rx[2]))
        else:
            r = (float(rx), float(ry), float(rz))
        return self.transform(rotate=r)

    def scale(
        self,
        sx: Union[float, Sequence[float]],
        sy: Optional[float] = None,
        sz: Optional[float] = None,
    ) -> "Solid":
        if isinstance(sx, (tuple, list, np.ndarray)):
            s = (float(sx[0]), float(sx[1]), float(sx[2]))
        elif sy is None and sz is None:
            v = float(sx)
            s = (v, v, v)
        else:
            s = (float(sx), float(sy if sy is not None else sx), float(sz if sz is not None else sx))
        return self.transform(scale=s)

    def mirror(self, axis: Union[int, str] = "x", merge_original: bool = True) -> "Solid":
        ax = _resolve_axis(axis)
        ptr = _check_handle(
            self._lib,
            self._lib.b2m_cad_mirror(_c_void_p(self.handle), ax, 1 if merge_original else 0),
            "mirror",
        )
        return Solid(ptr, self._lib)

    def polar_array(
        self,
        count: int,
        axis: Union[int, str] = "y",
        radius_offset: float = 0.0,
    ) -> "Solid":
        ax = _resolve_axis(axis)
        ptr = _check_handle(
            self._lib,
            self._lib.b2m_cad_polar_array(_c_void_p(self.handle), int(count), ax, float(radius_offset)),
            "polar_array",
        )
        return Solid(ptr, self._lib)

    # ---------------- 5-Mode CSG Booleans & Fillets ----------------

    def boolean(
        self,
        other: "Solid",
        *,
        op: Union[int, str] = "union",
        method: Union[int, str] = "auto",
        resolution: int = 0,
        blend_radius: float = 0.0,
        fillet: Union[int, str] = "rolling_ball",
    ) -> "Solid":
        op_code = _resolve_enum(op, _OP_MAP, "boolean op")
        method_code = _resolve_enum(method, _METHOD_MAP, "boolean method")
        fillet_code = _resolve_enum(fillet, _FILLET_MAP, "fillet kind")
        ptr = _check_handle(
            self._lib,
            self._lib.b2m_cad_boolean(
                _c_void_p(self.handle),
                _c_void_p(other.handle),
                op_code,
                method_code,
                int(resolution),
                float(blend_radius),
                fillet_code,
            ),
            f"boolean({op}, method={method})",
        )
        return Solid(ptr, self._lib)

    def union(self, other: "Solid", *, method: Union[int, str] = "auto", resolution: int = 0) -> "Solid":
        return self.boolean(other, op="union", method=method, resolution=resolution)

    def difference(self, other: "Solid", *, method: Union[int, str] = "auto", resolution: int = 0) -> "Solid":
        return self.boolean(other, op="difference", method=method, resolution=resolution)

    def intersection(self, other: "Solid", *, method: Union[int, str] = "auto", resolution: int = 0) -> "Solid":
        return self.boolean(other, op="intersection", method=method, resolution=resolution)

    def smooth_union(
        self,
        other: "Solid",
        radius: float,
        *,
        fillet: Union[int, str] = "rolling_ball",
        resolution: int = 64,
    ) -> "Solid":
        return self.boolean(
            other,
            op="union",
            method="sdf_blend",
            resolution=resolution,
            blend_radius=float(radius),
            fillet=fillet,
        )

    def smooth_difference(
        self,
        other: "Solid",
        radius: float,
        *,
        fillet: Union[int, str] = "rolling_ball",
        resolution: int = 64,
    ) -> "Solid":
        return self.boolean(
            other,
            op="difference",
            method="sdf_blend",
            resolution=resolution,
            blend_radius=float(radius),
            fillet=fillet,
        )

    def smooth_intersection(
        self,
        other: "Solid",
        radius: float,
        *,
        fillet: Union[int, str] = "rolling_ball",
        resolution: int = 64,
    ) -> "Solid":
        return self.boolean(
            other,
            op="intersection",
            method="sdf_blend",
            resolution=resolution,
            blend_radius=float(radius),
            fillet=fillet,
        )

    def __or__(self, other: "Solid") -> "Solid":
        return self.boolean(other, op="union", method="auto")

    def __sub__(self, other: "Solid") -> "Solid":
        return self.boolean(other, op="difference", method="auto")

    def __and__(self, other: "Solid") -> "Solid":
        return self.boolean(other, op="intersection", method="auto")

    # ---------------- Deformers & Surface Ops ----------------

    def deform(
        self,
        kind: Union[int, str],
        amount: float,
        axis: Union[int, str] = "y",
    ) -> "Solid":
        k = _resolve_enum(kind, _DEFORM_MAP, "deform kind")
        ax = _resolve_axis(axis)
        ptr = _check_handle(
            self._lib,
            self._lib.b2m_cad_deform(_c_void_p(self.handle), k, float(amount), ax),
            f"deform({kind})",
        )
        return Solid(ptr, self._lib)

    def twist(self, angle_deg: float, axis: Union[int, str] = "y") -> "Solid":
        """Twist the solid by `angle_deg` degrees from min to max along `axis`."""
        return self.deform("twist", float(angle_deg), axis=axis)

    def taper(self, end_scale: float, axis: Union[int, str] = "y") -> "Solid":
        """Linearly taper cross-section perpendicular to `axis` from 1.0 to `end_scale`."""
        return self.deform("taper", float(end_scale), axis=axis)

    def bend(self, angle_deg: float, axis: Union[int, str] = "y") -> "Solid":
        """Bend the solid by `angle_deg` degrees along `axis`."""
        return self.deform("bend", float(angle_deg), axis=axis)

    def displace(
        self,
        kind: Union[int, str] = "noise",
        amplitude: float = 0.01,
        freq: float = 10.0,
        seed: int = 42,
    ) -> "Solid":
        k = _resolve_enum(kind, _DISPLACE_MAP, "displace kind")
        ptr = _check_handle(
            self._lib,
            self._lib.b2m_cad_displace(
                _c_void_p(self.handle), k, float(amplitude), float(freq), int(seed)
            ),
            f"displace({kind})",
        )
        return Solid(ptr, self._lib)

    def refine(self, max_edge_len: float) -> "Solid":
        ptr = _check_handle(
            self._lib,
            self._lib.b2m_cad_refine(_c_void_p(self.handle), float(max_edge_len)),
            "refine",
        )
        return Solid(ptr, self._lib)

    def remesh_dc(self, resolution: int = 64, offset: float = 0.0) -> "Solid":
        """Watertight QEF Dual-Contouring remesh and optional SDF shell offset."""
        ptr = _check_handle(
            self._lib,
            self._lib.b2m_cad_remesh_dual_contour(_c_void_p(self.handle), int(resolution), float(offset)),
            "remesh_dc",
        )
        return Solid(ptr, self._lib)

    def __repr__(self) -> str:
        if not self._handle:
            return "Solid(<freed>)"
        st = self.stats()
        return (
            f"Solid(verts={st.vertices}, tris={st.triangles}, "
            f"closed={st.is_closed}, vol={st.signed_volume:.6g})"
        )


# ---------------- Factory Functions ----------------


def box(
    sx: float = 1.0,
    sy: Optional[float] = None,
    sz: Optional[float] = None,
    *,
    bevel: float = 0.0,
) -> Solid:
    """Create a box centered at origin with extents `(sx, sy, sz)` and optional edge/corner `bevel`."""
    lib = _cad_lib()
    y = float(sx if sy is None else sy)
    z = float(sx if sz is None else sz)
    ptr = _check_handle(lib, lib.b2m_cad_box(float(sx), y, z, float(bevel)), "box")
    return Solid(ptr, lib)


def sphere(radius: float = 0.5, segs: int = 32, rings: int = 16) -> Solid:
    """Create a watertight UV sphere centered at origin."""
    lib = _cad_lib()
    ptr = _check_handle(lib, lib.b2m_cad_sphere(float(radius), int(segs), int(rings)), "sphere")
    return Solid(ptr, lib)


def cylinder(
    r_bot: float = 0.5,
    r_top: Optional[float] = None,
    height: float = 1.0,
    segs: int = 32,
) -> Solid:
    """Create a cylinder or frustum/cone along +Y centered at origin."""
    lib = _cad_lib()
    rt = float(r_bot if r_top is None else r_top)
    ptr = _check_handle(lib, lib.b2m_cad_cylinder(float(r_bot), rt, float(height), int(segs)), "cylinder")
    return Solid(ptr, lib)


def capsule(radius: float = 0.25, height: float = 1.0, segs: int = 24, rings: int = 16) -> Solid:
    """Create a capsule along +Y with total height `height` and hemispherical end-cap `radius`."""
    lib = _cad_lib()
    ptr = _check_handle(
        lib,
        lib.b2m_cad_capsule(float(radius), float(height), int(segs), int(rings)),
        "capsule",
    )
    return Solid(ptr, lib)


def torus(
    major_r: float = 0.5,
    minor_r: float = 0.15,
    major_segs: int = 36,
    minor_segs: int = 18,
) -> Solid:
    """Create a watertight torus in the XZ plane around +Y."""
    lib = _cad_lib()
    ptr = _check_handle(
        lib,
        lib.b2m_cad_torus(float(major_r), float(minor_r), int(major_segs), int(minor_segs)),
        "torus",
    )
    return Solid(ptr, lib)


def extrude(polygon_xy: Sequence[Sequence[float]] | np.ndarray, height: float = 1.0, bevel: float = 0.0) -> Solid:
    """Extrude a simple 2D XY polygon along Z in `[-height/2, height/2]` with optional bevel."""
    lib = _cad_lib()
    arr = np.ascontiguousarray(polygon_xy, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"extrude expects (N, 2) polygon coordinates, got shape {arr.shape}")
    ptr = _check_handle(
        lib,
        lib.b2m_cad_extrude_poly(
            arr.ctypes.data_as(_c_float_p),
            int(arr.shape[0]),
            float(height),
            float(bevel),
        ),
        "extrude",
    )
    return Solid(ptr, lib)


def revolve(
    profile_rz: Sequence[Sequence[float]] | np.ndarray,
    segs: int = 32,
    arc_deg: float = 360.0,
) -> Solid:
    """Revolve a 2D `(radius, y)` profile around +Y by `arc_deg` degrees."""
    lib = _cad_lib()
    arr = np.ascontiguousarray(profile_rz, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"revolve expects (N, 2) (radius, height) coordinates, got shape {arr.shape}")
    ptr = _check_handle(
        lib,
        lib.b2m_cad_revolve_poly(
            arr.ctypes.data_as(_c_float_p),
            int(arr.shape[0]),
            int(segs),
            float(arc_deg),
        ),
        "revolve",
    )
    return Solid(ptr, lib)


def sweep(
    path_xyz: Sequence[Sequence[float]] | np.ndarray,
    profile_xy: Sequence[Sequence[float]] | np.ndarray,
    scales: Optional[Sequence[float] | np.ndarray] = None,
    *,
    closed_path: bool = False,
    cap_ends: bool = True,
) -> Solid:
    """Sweep a 2D closed profile along a 3D polyline using Bishop rotation-minimizing frames."""
    lib = _cad_lib()
    path_arr = np.ascontiguousarray(path_xyz, dtype=np.float32)
    prof_arr = np.ascontiguousarray(profile_xy, dtype=np.float32)
    if path_arr.ndim != 2 or path_arr.shape[1] != 3:
        raise ValueError(f"sweep expects (N, 3) path points, got shape {path_arr.shape}")
    if prof_arr.ndim != 2 or prof_arr.shape[1] != 2:
        raise ValueError(f"sweep expects (M, 2) profile points, got shape {prof_arr.shape}")

    scales_ptr = _c_float_p()
    scales_arr = None
    if scales is not None:
        scales_arr = np.ascontiguousarray(scales, dtype=np.float32).reshape(-1)
        if len(scales_arr) != len(path_arr):
            raise ValueError(f"scales length ({len(scales_arr)}) must match path length ({len(path_arr)})")
        scales_ptr = scales_arr.ctypes.data_as(_c_float_p)

    ptr = _check_handle(
        lib,
        lib.b2m_cad_sweep_profile(
            path_arr.ctypes.data_as(_c_float_p),
            int(path_arr.shape[0]),
            prof_arr.ctypes.data_as(_c_float_p),
            int(prof_arr.shape[0]),
            scales_ptr,
            1 if closed_path else 0,
            1 if cap_ends else 0,
        ),
        "sweep",
    )
    return Solid(ptr, lib)


def crystal(radius: float = 0.5, seed: int = 42, n_planes: int = 0) -> Solid:
    """Create a convex faceted crystal (Wulff point-group preset when `n_planes <= 0`, or seeded half-spaces)."""
    lib = _cad_lib()
    ptr = _check_handle(
        lib,
        lib.b2m_cad_crystal(float(radius), int(seed), int(n_planes)),
        "crystal",
    )
    return Solid(ptr, lib)


def text(
    content: str,
    height: float = 0.2,
    depth: float = 0.04,
    stroke_width: float = 0.0,
) -> Solid:
    """Create extruded 3D lettering from the built-in Roman capital stroke font."""
    lib = _cad_lib()
    raw = str(content).encode("utf-8")
    ptr = _check_handle(
        lib,
        lib.b2m_cad_text(raw, float(height), float(depth), float(stroke_width)),
        "text",
    )
    return Solid(ptr, lib)


def from_mesh_part(part: MeshPart) -> Solid:
    """Import a `MeshPart` into the native C++20 CAD kernel."""
    lib = _cad_lib()
    V = np.ascontiguousarray(part.V, dtype=np.float32)
    F = np.ascontiguousarray(part.F, dtype=np.uint32)
    if V.ndim != 2 or V.shape[1] != 3:
        raise ValueError(f"from_mesh_part expects V shape (N, 3), got {V.shape}")
    if F.ndim != 2 or F.shape[1] != 3:
        raise ValueError(f"from_mesh_part expects F shape (M, 3), got {F.shape}")

    uv_ptr = _c_float_p()
    UV = None
    if part.UV is not None and len(part.UV) == len(V):
        UV = np.ascontiguousarray(part.UV, dtype=np.float32)
        uv_ptr = UV.ctypes.data_as(_c_float_p)

    ptr = _check_handle(
        lib,
        lib.b2m_cad_mesh_from_buffers(
            V.ctypes.data_as(_c_float_p),
            int(len(V)),
            F.ctypes.data_as(_c_uint32_p),
            int(len(F)),
            uv_ptr,
        ),
        "from_mesh_part",
    )
    return Solid(ptr, lib)


def merge(solids: Iterable[Solid]) -> Solid:
    """Merge multiple solids into a single multi-shell Solid without boolean clipping."""
    items = list(solids)
    if not items:
        raise ValueError("merge requires at least one Solid")
    lib = _cad_lib()
    arr = (_c_void_p * len(items))(*(_c_void_p(s.handle) for s in items))
    ptr = _check_handle(lib, lib.b2m_cad_merge(arr, len(items)), "merge")
    return Solid(ptr, lib)


def blade_profile(
    width: float = 0.05,
    thickness: float = 0.008,
    *,
    kind: str = "diamond",
    fuller_width: float = 0.0,
    fuller_depth: float = 0.0,
    n: int = 16,
) -> np.ndarray:
    """Generate a CCW 2D blade cross-section `(n, 2)` float32 array for `sweep()`.

    `kind` is one of `"lenticular"`, `"diamond"`, or `"hollow"`.
    """
    if n < 8 or n % 2 != 0:
        raise ValueError("blade_profile requires an even vertex count n >= 8")
    k_norm = kind.strip().lower()
    if k_norm not in ("lenticular", "diamond", "hollow"):
        raise ValueError(f"Unknown blade_profile kind '{kind}'; expected 'lenticular', 'diamond', or 'hollow'")
    if k_norm != "lenticular" and n % 4 != 0:
        raise ValueError("diamond and hollow blade profiles require n divisible by 4")
    if width <= 0.0 or thickness <= 0.0:
        raise ValueError("blade_profile requires positive width and thickness")

    hw = 0.5 * float(width)
    ht = 0.5 * float(thickness)
    half_n = n // 2
    pts = np.empty((n, 2), dtype=np.float32)

    for j in range(n):
        if 2 * j == half_n or 2 * j == 3 * half_n:
            x = 0.0
        else:
            x = hw * math.cos(math.pi * j / half_n)

        if j == 0 or j == half_n:
            h = 0.0
        else:
            u = min(abs(x) / hw, 1.0)
            if k_norm == "lenticular":
                R = (hw * hw + ht * ht) / float(thickness)
                h = math.sqrt(max(R * R - x * x, 0.0)) - (R - ht)
            elif k_norm == "diamond":
                h = ht * (1.0 - u)
            else:
                h = ht * (1.0 - u) * (1.0 - u)
            if fuller_width > 0.0 and abs(x) < 0.5 * fuller_width:
                g = 0.5 * (1.0 + math.cos(2.0 * math.pi * x / fuller_width))
                h -= fuller_depth * g
            h = max(h, 0.0)

        pts[j, 0] = x
        pts[j, 1] = h if j <= half_n else -h

    return pts


__all__ = [
    "CadError",
    "Solid",
    "SolidStats",
    "blade_profile",
    "box",
    "capsule",
    "crystal",
    "cylinder",
    "extrude",
    "from_mesh_part",
    "merge",
    "revolve",
    "sphere",
    "sweep",
    "text",
    "torus",
]
