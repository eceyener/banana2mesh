"""Parametric 3D Character Generator & Spatial-Grid Garment AutoFit SDK.

Zero-dependency ctypes wrapper around the Banana2Mesh C++20 character engine
(`b2m_char_*` C11 ABI). Generates articulated anime/stylized characters with
9 anatomical body sliders, 8 hairstyles, 7 outfit sets, 5 wing presets,
transferred smooth-ellipsoid face normals, and universal garment auto-fitting
for both procedural and AI-generated outfits.
"""
from __future__ import annotations

import ctypes
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from banana2mesh.mesh_toolkit.glb_io import (
    MaterialData,
    MeshPart,
    SceneModel,
    recompute_normals_and_tangents,
)
from banana2mesh.native import load_native_core

# ============================================================================
# Preset Lookup Tables (canonical studio names -> C++ integer IDs)
# ============================================================================
HAIR_STYLE_MAP: Dict[str, int] = {
    "long_flowing": 0,
    "high_ponytail": 1,
    "short_spiky": 2,
    "side_sweep": 3,
    "cascading_waves": 4,
    "swept_mane": 5,
    "braided_long": 6,
    "wolf_cut": 7,
}

OUTFIT_SET_MAP: Dict[str, int] = {
    "coat_set": 0,
    "valkyrie_armor": 1,
    "tunic_set": 2,
    "scholar_robe": 3,
    "dragon_armor": 4,
    "gothic_dress": 5,
    "athletic_set": 6,
}

WING_STYLE_MAP: Dict[str, int] = {
    "feathered_angel": 0,
    "demon_bat": 1,
    "crystal_prism": 2,
    "phoenix_flame": 3,
    "ethereal_energy": 4,
}

HAND_POSE_MAP: Dict[str, int] = {
    "relaxed": 0,
    "grip": 1,
}

# Realistic default PBR palettes per outfit / wing preset
_OUTFIT_FABRIC_PBR: Dict[int, Tuple[Tuple[float, float, float, float], float, float]] = {
    0: ((0.13, 0.13, 0.17, 1.0), 0.06, 0.62),  # coat_set: obsidian velvet
    1: ((0.92, 0.90, 0.88, 1.0), 0.08, 0.52),  # valkyrie_armor: ivory silk
    2: ((0.56, 0.11, 0.15, 1.0), 0.06, 0.58),  # tunic_set: crimson brocade
    3: ((0.14, 0.20, 0.42, 1.0), 0.08, 0.54),  # scholar_robe: midnight sapphire
    4: ((0.38, 0.10, 0.10, 1.0), 0.10, 0.56),  # dragon_armor: imperial crimson weave
    5: ((0.15, 0.11, 0.19, 1.0), 0.06, 0.60),  # gothic_dress: cathedral plum-black
    6: ((0.18, 0.20, 0.24, 1.0), 0.02, 0.72),  # athletic_set: matte performance fabric
}

_OUTFIT_METAL_PBR: Dict[int, Tuple[Tuple[float, float, float, float], float, float]] = {
    0: ((0.83, 0.68, 0.34, 1.0), 0.88, 0.26),  # engraved gold
    1: ((0.88, 0.69, 0.62, 1.0), 0.86, 0.24),  # burnished rose-gold
    2: ((0.36, 0.38, 0.42, 1.0), 0.90, 0.30),  # dark forged steel
    3: ((0.82, 0.86, 0.92, 1.0), 0.90, 0.22),  # starlight silver
    4: ((0.86, 0.67, 0.26, 1.0), 0.92, 0.24),  # gilded lamellar brass
    5: ((0.85, 0.82, 0.76, 1.0), 0.88, 0.24),  # cathedral filigree silver-gold
}

_WING_PBR: Dict[int, Tuple[Tuple[float, float, float, float], float, float]] = {
    0: ((0.96, 0.96, 0.98, 1.0), 0.05, 0.42),  # feathered_angel: pearl feather
    1: ((0.20, 0.11, 0.16, 1.0), 0.12, 0.56),  # demon_bat: obsidian-crimson membrane
    2: ((0.58, 0.86, 0.98, 1.0), 0.35, 0.14),  # crystal_prism: glacial diamond
    3: ((0.96, 0.44, 0.12, 1.0), 0.18, 0.32),  # phoenix_flame: blazing amber-gold
    4: ((0.42, 0.68, 0.96, 1.0), 0.62, 0.20),  # ethereal_energy: arcane azure alloy
}


# ============================================================================
# C11 Struct & Binding Configuration
# ============================================================================
class _CBodyParams(ctypes.Structure):
    _fields_ = [
        ("gender", ctypes.c_int32),
        ("height", ctypes.c_float),
        ("shoulder_width", ctypes.c_float),
        ("bust_size", ctypes.c_float),
        ("bust_lift", ctypes.c_float),
        ("waist_ratio", ctypes.c_float),
        ("hip_ratio", ctypes.c_float),
        ("chin_sharpness", ctypes.c_float),
        ("leg_length_ratio", ctypes.c_float),
    ]


_CONFIGURED_LIBS: set[int] = set()


def _get_char_lib(lib_path: Optional[Union[Path, str]] = None) -> ctypes.CDLL:
    """Load the native Banana2Mesh core library and bind all `b2m_char_*` signatures."""
    lib = load_native_core(explicit=lib_path)
    lib_id = id(lib)
    if lib_id in _CONFIGURED_LIBS:
        return lib

    vp = ctypes.c_void_p
    vp_ptr = ctypes.POINTER(ctypes.c_void_p)
    bp_ptr = ctypes.POINTER(_CBodyParams)
    f_ptr = ctypes.POINTER(ctypes.c_float)
    u32_ptr = ctypes.POINTER(ctypes.c_uint32)
    sz = ctypes.c_size_t
    sz_ptr = ctypes.POINTER(ctypes.c_size_t)

    lib.b2m_char_last_error.argtypes = []
    lib.b2m_char_last_error.restype = ctypes.c_char_p

    lib.b2m_char_free_buf.argtypes = [vp]
    lib.b2m_char_free_buf.restype = None

    lib.b2m_char_presets_json.argtypes = [vp_ptr]
    lib.b2m_char_presets_json.restype = ctypes.c_int32

    lib.b2m_char_rig_profile_json.argtypes = [bp_ptr, vp_ptr]
    lib.b2m_char_rig_profile_json.restype = ctypes.c_int32

    lib.b2m_char_build_part.argtypes = [
        bp_ptr,
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.c_int32,
        vp_ptr,
        vp_ptr,
        vp_ptr,
        sz_ptr,
        vp_ptr,
        sz_ptr,
    ]
    lib.b2m_char_build_part.restype = ctypes.c_int32

    lib.b2m_char_autofit_garment.argtypes = [
        f_ptr,
        sz,
        u32_ptr,
        sz,
        f_ptr,
        sz,
        u32_ptr,
        sz,
        ctypes.c_float,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_int32,
        vp_ptr,
        vp_ptr,
        f_ptr,
    ]
    lib.b2m_char_autofit_garment.restype = ctypes.c_int32

    lib.b2m_char_transfer_face_normals.argtypes = [
        f_ptr,
        sz,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        vp_ptr,
    ]
    lib.b2m_char_transfer_face_normals.restype = ctypes.c_int32

    _CONFIGURED_LIBS.add(lib_id)
    return lib


def _raise_native_error(lib: ctypes.CDLL, context: str, rc: int) -> None:
    raw = lib.b2m_char_last_error()
    msg = raw.decode("utf-8", errors="replace") if raw else "unknown native error"
    raise RuntimeError(f"{context} failed (rc={rc}): {msg}")


# ============================================================================
# BodyParams Dataclass & Presets
# ============================================================================
@dataclass
class BodyParams:
    """9-slider parametric character anatomy blueprint."""

    gender: int = 0               # 0 = Female, 1 = Male
    height: float = 1.86          # Target height in meters
    shoulder_width: float = 0.195 # Half-shoulder span (~0.195 F, ~0.245 M)
    bust_size: float = 1.02       # Bust fullness (0.0 .. 1.55)
    bust_lift: float = 0.08       # Vertical lift balance (-0.15 .. 0.25)
    waist_ratio: float = 0.96     # Waist slimness (0.75 .. 1.25)
    hip_ratio: float = 1.04       # Hip fullness (0.80 .. 1.25)
    chin_sharpness: float = 1.02  # V-line chin sharpness (0.50 .. 1.35)
    leg_length_ratio: float = 1.0 # Leg proportion multiplier (0.65 .. 1.35)

    @classmethod
    def female_anime(cls) -> "BodyParams":
        """Graceful stylized anime female archetype."""
        return cls(
            gender=0,
            height=1.86,
            shoulder_width=0.195,
            bust_size=1.05,
            bust_lift=0.08,
            waist_ratio=0.95,
            hip_ratio=1.05,
            chin_sharpness=1.04,
            leg_length_ratio=1.0,
        )

    @classmethod
    def male_heroic(cls) -> "BodyParams":
        """Athletic V-taper heroic male archetype."""
        return cls(
            gender=1,
            height=1.94,
            shoulder_width=0.245,
            bust_size=0.0,
            bust_lift=0.0,
            waist_ratio=0.98,
            hip_ratio=1.00,
            chin_sharpness=0.96,
            leg_length_ratio=1.0,
        )

    @classmethod
    def stylized_chibi(cls) -> "BodyParams":
        """Compact stylized chibi-leaning proportions."""
        return cls(
            gender=0,
            height=1.28,
            shoulder_width=0.182,
            bust_size=0.35,
            bust_lift=0.04,
            waist_ratio=1.10,
            hip_ratio=1.06,
            chin_sharpness=0.82,
            leg_length_ratio=0.72,
        )

    def to_c(self) -> _CBodyParams:
        return _CBodyParams(
            gender=int(self.gender),
            height=float(self.height),
            shoulder_width=float(self.shoulder_width),
            bust_size=float(self.bust_size),
            bust_lift=float(self.bust_lift),
            waist_ratio=float(self.waist_ratio),
            hip_ratio=float(self.hip_ratio),
            chin_sharpness=float(self.chin_sharpness),
            leg_length_ratio=float(self.leg_length_ratio),
        )


# ============================================================================
# Preset Resolution Helpers
# ============================================================================
def _resolve_enum(
    value: Union[int, str],
    mapping: Dict[str, int],
    kind: str,
) -> int:
    if isinstance(value, int):
        valid_ids = set(mapping.values())
        if value not in valid_ids:
            raise ValueError(f"Unknown {kind} id {value}. Valid IDs: {sorted(valid_ids)}")
        return value
    key = value.strip().lower()
    if key in mapping:
        return mapping[key]
    raise ValueError(f"Unknown {kind} '{value}'. Available: {', '.join(mapping.keys())}")


# ============================================================================
# Core Public API
# ============================================================================
def list_presets(lib_path: Optional[Union[Path, str]] = None) -> Dict[str, Any]:
    """Return dictionary of all available hair styles, outfit sets, wing styles, and parts."""
    lib = _get_char_lib(lib_path)
    out_ptr = ctypes.c_void_p()
    rc = lib.b2m_char_presets_json(ctypes.byref(out_ptr))
    if rc != 0:
        _raise_native_error(lib, "b2m_char_presets_json", rc)
    try:
        raw = ctypes.string_at(out_ptr.value).decode("utf-8")
        return json.loads(raw)
    finally:
        if out_ptr.value:
            lib.b2m_char_free_buf(out_ptr)


def build_rig_profile(
    params: Optional[BodyParams] = None,
    *,
    lib_path: Optional[Union[Path, str]] = None,
) -> Dict[str, Any]:
    """Compute exact anatomical joint hierarchy anchors and scale metadata for `params`."""
    lib = _get_char_lib(lib_path)
    bp = (params or BodyParams.female_anime()).to_c()
    out_ptr = ctypes.c_void_p()
    rc = lib.b2m_char_rig_profile_json(ctypes.byref(bp), ctypes.byref(out_ptr))
    if rc != 0:
        _raise_native_error(lib, "b2m_char_rig_profile_json", rc)
    try:
        raw = ctypes.string_at(out_ptr.value).decode("utf-8")
        return json.loads(raw)
    finally:
        if out_ptr.value:
            lib.b2m_char_free_buf(out_ptr)


def build_part(
    params: Optional[BodyParams],
    part_name: str,
    style: Union[int, str] = 0,
    pose: Union[int, str] = 0,
    *,
    name: Optional[str] = None,
    material: Optional[MaterialData] = None,
    lib_path: Optional[Union[Path, str]] = None,
) -> MeshPart:
    """Build a single anatomical, hair, garment, accessory, or wing MeshPart in local coordinates."""
    lib = _get_char_lib(lib_path)
    bp_obj = params or BodyParams.female_anime()
    bp = bp_obj.to_c()

    part_key = part_name.strip().lower()
    if isinstance(style, str):
        if part_key == "hair":
            style_idx = _resolve_enum(style, HAIR_STYLE_MAP, "hair style")
        elif part_key in ("wing", "wing_l", "wing_r", "wings"):
            style_idx = _resolve_enum(style, WING_STYLE_MAP, "wing style")
        else:
            style_idx = _resolve_enum(style, OUTFIT_SET_MAP, "outfit set")
    else:
        style_idx = int(style)

    if isinstance(pose, str):
        pose_flag = _resolve_enum(pose, HAND_POSE_MAP, "hand pose")
    else:
        pose_flag = int(pose)

    pos_p = ctypes.c_void_p()
    nrm_p = ctypes.c_void_p()
    uv_p = ctypes.c_void_p()
    tri_p = ctypes.c_void_p()
    n_verts = ctypes.c_size_t(0)
    n_tris = ctypes.c_size_t(0)

    rc = lib.b2m_char_build_part(
        ctypes.byref(bp),
        part_key.encode("utf-8"),
        ctypes.c_int32(style_idx),
        ctypes.c_int32(pose_flag),
        ctypes.byref(pos_p),
        ctypes.byref(nrm_p),
        ctypes.byref(uv_p),
        ctypes.byref(n_verts),
        ctypes.byref(tri_p),
        ctypes.byref(n_tris),
    )
    if rc != 0:
        _raise_native_error(lib, f"b2m_char_build_part('{part_key}')", rc)

    try:
        nv = int(n_verts.value)
        nt = int(n_tris.value)
        if nv > 0:
            V = np.ctypeslib.as_array(
                ctypes.cast(pos_p, ctypes.POINTER(ctypes.c_float)), shape=(nv, 3)
            ).astype(np.float32, copy=True)
            N = np.ctypeslib.as_array(
                ctypes.cast(nrm_p, ctypes.POINTER(ctypes.c_float)), shape=(nv, 3)
            ).astype(np.float32, copy=True)
            UV = np.ctypeslib.as_array(
                ctypes.cast(uv_p, ctypes.POINTER(ctypes.c_float)), shape=(nv, 2)
            ).astype(np.float32, copy=True)
        else:
            V = np.zeros((0, 3), dtype=np.float32)
            N = np.zeros((0, 3), dtype=np.float32)
            UV = np.zeros((0, 2), dtype=np.float32)

        if nt > 0:
            F = np.ctypeslib.as_array(
                ctypes.cast(tri_p, ctypes.POINTER(ctypes.c_uint32)), shape=(nt, 3)
            ).astype(np.int32, copy=True)
        else:
            F = np.zeros((0, 3), dtype=np.int32)
    finally:
        for p in (pos_p, nrm_p, uv_p, tri_p):
            if p.value:
                lib.b2m_char_free_buf(p)

    return MeshPart(
        name=name or part_key,
        V=V,
        F=F,
        N=N,
        UV=UV,
        material=material or MaterialData(name=name or part_key),
    )


def auto_fit_garment(
    garment: MeshPart,
    body: MeshPart,
    min_clearance_mm: float = 12.0,
    relax_iters: int = 12,
    stiffness: float = 0.35,
    bust_bridge: bool = False,
    *,
    lib_path: Optional[Union[Path, str]] = None,
) -> Tuple[MeshPart, Dict[str, Any]]:
    """Auto-fit ANY garment MeshPart onto ANY body MeshPart with zero penetration.

    Works seamlessly on both built-in parametric outfits and external AI-generated
    garments (e.g. from `banana2mesh gen-character` or loaded `.glb` meshes).
    """
    lib = _get_char_lib(lib_path)

    g_pos = np.ascontiguousarray(garment.V, dtype=np.float32)
    g_tri = np.ascontiguousarray(garment.F, dtype=np.uint32)
    b_pos = np.ascontiguousarray(body.V, dtype=np.float32)
    b_tri = np.ascontiguousarray(body.F, dtype=np.uint32)

    if len(g_pos) == 0 or len(b_pos) == 0 or len(b_tri) == 0:
        raise ValueError("auto_fit_garment requires non-empty garment and body meshes.")

    out_pos_p = ctypes.c_void_p()
    out_nrm_p = ctypes.c_void_p()
    out_min_c = ctypes.c_float(0.0)

    rc = lib.b2m_char_autofit_garment(
        g_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_size_t(len(g_pos)),
        g_tri.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if len(g_tri) > 0 else None,
        ctypes.c_size_t(len(g_tri)),
        b_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_size_t(len(b_pos)),
        b_tri.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        ctypes.c_size_t(len(b_tri)),
        ctypes.c_float(float(min_clearance_mm)),
        ctypes.c_int32(int(relax_iters)),
        ctypes.c_float(float(stiffness)),
        ctypes.c_int32(1 if bust_bridge else 0),
        ctypes.byref(out_pos_p),
        ctypes.byref(out_nrm_p),
        ctypes.byref(out_min_c),
    )
    if rc != 0:
        _raise_native_error(lib, "b2m_char_autofit_garment", rc)

    try:
        nv = len(g_pos)
        new_V = np.ctypeslib.as_array(
            ctypes.cast(out_pos_p, ctypes.POINTER(ctypes.c_float)), shape=(nv, 3)
        ).astype(np.float32, copy=True)
        new_N = np.ctypeslib.as_array(
            ctypes.cast(out_nrm_p, ctypes.POINTER(ctypes.c_float)), shape=(nv, 3)
        ).astype(np.float32, copy=True)
        min_clear_mm = float(out_min_c.value)
    finally:
        for p in (out_pos_p, out_nrm_p):
            if p.value:
                lib.b2m_char_free_buf(p)

    fitted = garment.clone()
    fitted.V = new_V
    fitted.N = new_N
    if fitted.UV is not None and len(fitted.UV) == len(new_V):
        recompute_normals_and_tangents(fitted, recompute_tangents=True)
        fitted.N = new_N

    disp = np.linalg.norm(new_V - g_pos, axis=1)
    metrics: Dict[str, Any] = {
        "vertices_processed": int(len(new_V)),
        "vertices_adjusted": int(np.sum(disp > 1e-5)),
        "max_displacement_mm": round(float(np.max(disp) * 1000.0), 3),
        "target_clearance_mm": float(min_clearance_mm),
        "min_clearance_mm": round(min_clear_mm, 3),
        "relax_iters": int(relax_iters),
        "stiffness": float(stiffness),
        "bust_bridge": bool(bust_bridge),
    }
    return fitted, metrics


def apply_transferred_face_normals(
    head: MeshPart,
    blend: float = 0.85,
    *,
    center: Optional[Tuple[float, float, float]] = None,
    radii: Optional[Tuple[float, float, float]] = None,
    face_mask: bool = True,
    lib_path: Optional[Union[Path, str]] = None,
) -> MeshPart:
    """Apply smooth transferred ellipsoid face normals to any stylized head MeshPart.

    Eliminates harsh shadow smudges around the nose bridge and lips in front/3-4
    lighting while preserving crisp geometric jaw, ear, and neck shading.
    """
    lib = _get_char_lib(lib_path)
    out = head.clone()
    out.ensure_normals()
    assert out.N is not None

    V = np.ascontiguousarray(out.V, dtype=np.float32)
    nv = len(V)
    if nv == 0:
        return out

    bmin = V.min(axis=0)
    bmax = V.max(axis=0)
    span = np.maximum(bmax - bmin, 1e-4)

    if center is None:
        cx = float(0.5 * (bmin[0] + bmax[0]))
        cy = float(bmin[1] + 0.58 * span[1])
        cz = float(0.5 * (bmin[2] + bmax[2]) - 0.05 * span[2])
    else:
        cx, cy, cz = (float(center[0]), float(center[1]), float(center[2]))

    if radii is None:
        rx = float(max(0.48 * span[0], 1e-3))
        ry = float(max(0.46 * span[1], 1e-3))
        rz = float(max(0.48 * span[2], 1e-3))
    else:
        rx, ry, rz = (float(radii[0]), float(radii[1]), float(radii[2]))

    out_nrm_p = ctypes.c_void_p()
    rc = lib.b2m_char_transfer_face_normals(
        V.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_size_t(nv),
        ctypes.c_float(cx),
        ctypes.c_float(cy),
        ctypes.c_float(cz),
        ctypes.c_float(rx),
        ctypes.c_float(ry),
        ctypes.c_float(rz),
        ctypes.c_float(1.0),
        ctypes.byref(out_nrm_p),
    )
    if rc != 0:
        _raise_native_error(lib, "b2m_char_transfer_face_normals", rc)

    try:
        n_ellip = np.ctypeslib.as_array(
            ctypes.cast(out_nrm_p, ctypes.POINTER(ctypes.c_float)), shape=(nv, 3)
        ).astype(np.float32, copy=True)
    finally:
        if out_nrm_p.value:
            lib.b2m_char_free_buf(out_nrm_p)

    clamped_blend = float(max(0.0, min(1.0, blend)))
    if face_mask:
        yn = np.clip((V[:, 1] - bmin[1]) / span[1], 0.0, 1.0)
        zn = (V[:, 2] - cz) / max(rz, 1e-4)
        mask_y = _smoothstep_np(0.22, 0.36, yn) * _smoothstep_np(0.92, 0.72, yn)
        mask_z = _smoothstep_np(0.05, 0.42, zn)
        w = (mask_y * mask_z * clamped_blend)[:, None].astype(np.float32)
    else:
        w = np.full((nv, 1), clamped_blend, dtype=np.float32)

    blended = out.N * (1.0 - w) + n_ellip * w
    lens = np.linalg.norm(blended, axis=1, keepdims=True)
    good = lens[:, 0] > 1e-8
    blended[good] /= lens[good]
    out.N = blended.astype(np.float32)
    return out


# ============================================================================
# Scene Assembly Helpers
# ============================================================================
def _smoothstep_np(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    denom = e1 - e0
    if abs(denom) < 1e-8:
        return (x >= e0).astype(np.float32)
    t = np.clip((x - e0) / denom, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _transform_part(
    part: MeshPart,
    *,
    translate: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot_z_rad: float = 0.0,
) -> MeshPart:
    """Return a copy of `part` rotated around Z (local origin) then translated."""
    out = part.clone()
    if len(out.V) == 0:
        return out
    V = out.V.copy()
    N = out.N.copy() if out.N is not None else None
    if abs(rot_z_rad) > 1e-7:
        c = math.cos(rot_z_rad)
        s = math.sin(rot_z_rad)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        V = V @ rot.T
        if N is not None:
            N = N @ rot.T
    tx, ty, tz = translate
    V[:, 0] += float(tx)
    V[:, 1] += float(ty)
    V[:, 2] += float(tz)
    out.V = V
    out.N = N
    return out


def _merge_parts(
    parts: Sequence[MeshPart],
    name: str,
    material: MaterialData,
) -> MeshPart:
    """Concatenate multiple MeshParts into one single MeshPart preserving normals and UVs."""
    non_empty = [p for p in parts if len(p.V) > 0 and len(p.F) > 0]
    if not non_empty:
        return MeshPart(
            name=name,
            V=np.zeros((0, 3), dtype=np.float32),
            F=np.zeros((0, 3), dtype=np.int32),
            N=np.zeros((0, 3), dtype=np.float32),
            UV=np.zeros((0, 2), dtype=np.float32),
            material=material,
        )

    vs: List[np.ndarray] = []
    ns: List[np.ndarray] = []
    uvs: List[np.ndarray] = []
    fs: List[np.ndarray] = []
    offset = 0
    for p in non_empty:
        nv = len(p.V)
        vs.append(p.V.astype(np.float32, copy=False))
        if p.N is not None and len(p.N) == nv:
            ns.append(p.N.astype(np.float32, copy=False))
        else:
            p.ensure_normals()
            assert p.N is not None
            ns.append(p.N.astype(np.float32, copy=False))
        if p.UV is not None and len(p.UV) == nv:
            uvs.append(p.UV.astype(np.float32, copy=False))
        else:
            uvs.append(np.zeros((nv, 2), dtype=np.float32))
        fs.append(p.F.astype(np.int32, copy=False) + offset)
        offset += nv

    return MeshPart(
        name=name,
        V=np.vstack(vs),
        F=np.vstack(fs),
        N=np.vstack(ns),
        UV=np.vstack(uvs),
        material=material,
    )


def build_character(
    params: Optional[BodyParams] = None,
    *,
    hair: Optional[Union[str, int]] = "long_flowing",
    outfit: Optional[Union[str, int]] = "coat_set",
    wings: Optional[Union[str, int]] = None,
    bare_feet: bool = False,
    hand_pose: str = "relaxed",
    auto_fit: bool = True,
    clearance_mm: float = 12.0,
    include_cape: bool = True,
    include_metal: bool = True,
    include_crown: bool = False,
    a_pose_deg: float = 14.0,
    separate_head: bool = False,
    lib_path: Optional[Union[Path, str]] = None,
) -> Tuple[SceneModel, Dict[str, Any]]:
    """Assemble a complete multi-part 3D character SceneModel and rig profile dict.

    Returns `(SceneModel, rig_profile_dict)` with clean named glTF parts:
    - `body`: articulated head + torso + arms + hands + legs/feet (feet on Y=0)
    - `hair`: sculpted layered hairstyle (when `hair` is not None)
    - `outfit`: tailored fabric garment / athletic wear (auto-fitted when `auto_fit=True`)
    - `outfit_metal`: metallic armor/filigree/gauntlets/clasp (when outfit has metal & `include_metal=True`)
    - `wings`: symmetric articulated wing pair (when `wings` is not None)
    """
    bp = params or BodyParams.female_anime()
    rig = build_rig_profile(bp, lib_path=lib_path)

    pelvis_y = float(rig["pelvisY"])
    neck_y = float(rig["neckY"])
    shoulder_x = float(rig["shoulderX"])
    shoulder_y = float(rig["shoulderY"])
    upper_arm_len = float(rig["upperArmLen"])
    forearm_len = float(rig["forearmLen"])
    hip_x = float(rig["hipX"])
    thigh_len = float(rig["thighLen"])
    cape_y = float(rig["capeAnchorY"])
    cape_z = float(rig["capeAnchorZ"])
    wing_y = float(rig["wingAnchorY"])
    wing_z = float(rig["wingAnchorZ"])
    height_scale = float(rig["heightScale"])

    pose_flag = _resolve_enum(hand_pose, HAND_POSE_MAP, "hand pose")
    a_rad = math.radians(float(a_pose_deg))

    def _arm_anchors(side: int) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], float]:
        # side: +1 = Left (+X), -1 = Right (-X)
        # Positive Z rotation swings a -Y vector toward +X (outward for Left arm)
        rz = float(side) * a_rad
        sh = (float(side) * shoulder_x, pelvis_y + shoulder_y, 0.0)
        dx_u = math.sin(rz) * upper_arm_len
        dy_u = -math.cos(rz) * upper_arm_len
        elb = (sh[0] + dx_u, sh[1] + dy_u, 0.0)
        dx_f = math.sin(rz) * forearm_len
        dy_f = -math.cos(rz) * forearm_len
        wri = (elb[0] + dx_f, elb[1] + dy_f, 0.0)
        return sh, elb, wri, rz

    sh_l, elb_l, wri_l, rz_l = _arm_anchors(+1)
    sh_r, elb_r, wri_r, rz_r = _arm_anchors(-1)

    # 1. Core Anatomical Body
    head_mesh = _transform_part(build_part(bp, "head", lib_path=lib_path), translate=(0.0, pelvis_y + neck_y, 0.0))
    limb_torso_pieces: List[MeshPart] = [
        _transform_part(build_part(bp, "torso", lib_path=lib_path), translate=(0.0, pelvis_y, 0.0)),
        _transform_part(build_part(bp, "upper_arm_l", lib_path=lib_path), rot_z_rad=rz_l, translate=sh_l),
        _transform_part(build_part(bp, "upper_arm_r", lib_path=lib_path), rot_z_rad=rz_r, translate=sh_r),
        _transform_part(build_part(bp, "forearm_l", lib_path=lib_path), rot_z_rad=rz_l, translate=elb_l),
        _transform_part(build_part(bp, "forearm_r", lib_path=lib_path), rot_z_rad=rz_r, translate=elb_r),
        _transform_part(build_part(bp, "hand_l", pose=pose_flag, lib_path=lib_path), rot_z_rad=rz_l, translate=wri_l),
        _transform_part(build_part(bp, "hand_r", pose=pose_flag, lib_path=lib_path), rot_z_rad=rz_r, translate=wri_r),
        _transform_part(build_part(bp, "thigh_l", lib_path=lib_path), translate=(+hip_x, pelvis_y, 0.0)),
        _transform_part(build_part(bp, "thigh_r", lib_path=lib_path), translate=(-hip_x, pelvis_y, 0.0)),
    ]
    if bare_feet:
        limb_torso_pieces.append(
            _transform_part(build_part(bp, "calf_bare_l", lib_path=lib_path), translate=(+hip_x, pelvis_y - thigh_len, 0.0))
        )
        limb_torso_pieces.append(
            _transform_part(build_part(bp, "calf_bare_r", lib_path=lib_path), translate=(-hip_x, pelvis_y - thigh_len, 0.0))
        )
    else:
        limb_torso_pieces.append(
            _transform_part(build_part(bp, "calf_boot_l", lib_path=lib_path), translate=(+hip_x, pelvis_y - thigh_len, 0.0))
        )
        limb_torso_pieces.append(
            _transform_part(build_part(bp, "calf_boot_r", lib_path=lib_path), translate=(-hip_x, pelvis_y - thigh_len, 0.0))
        )

    skin_mat = MaterialData(
        name="body_skin",
        base_color_factor=(0.96, 0.84, 0.77, 1.0) if bp.gender == 0 else (0.92, 0.79, 0.71, 1.0),
        metallic_factor=0.0,
        roughness_factor=0.58,
        double_sided=False,
    )
    body_for_autofit = _merge_parts([head_mesh, *limb_torso_pieces], "body", skin_mat)
    if separate_head:
        head_mat = skin_mat.clone()
        head_mat.name = "head_skin"
        head_mesh.name = "head"
        head_mesh.material = head_mat
        body_part = _merge_parts(limb_torso_pieces, "body", skin_mat)
        scene_parts: List[MeshPart] = [head_mesh, body_part]
    else:
        body_part = body_for_autofit
        scene_parts = [body_part]

    # 2. Sculpted Layered Hair
    if hair is not None:
        hair_id = _resolve_enum(hair, HAIR_STYLE_MAP, "hair style")
        hair_mesh = _transform_part(
            build_part(bp, "hair", style=hair_id, lib_path=lib_path),
            translate=(0.0, pelvis_y + neck_y, 0.0),
        )
        hair_mesh.name = "hair"
        hair_mesh.material = MaterialData(
            name="hair_pbr",
            base_color_factor=(0.15, 0.13, 0.24, 1.0) if bp.gender == 0 else (0.11, 0.12, 0.16, 1.0),
            metallic_factor=0.08,
            roughness_factor=0.38,
            double_sided=True,
        )
        scene_parts.append(hair_mesh)

    # 3. Parametric Wardrobe / Outfit + AutoFit Solver
    if outfit is not None:
        outfit_id = _resolve_enum(outfit, OUTFIT_SET_MAP, "outfit set")
        fab_col, fab_met, fab_rough = _OUTFIT_FABRIC_PBR.get(
            outfit_id, ((0.22, 0.24, 0.30, 1.0), 0.05, 0.62)
        )
        fabric_mat = MaterialData(
            name="outfit_fabric",
            base_color_factor=fab_col,
            metallic_factor=fab_met,
            roughness_factor=fab_rough,
            double_sided=True,
        )

        fabric_pieces: List[MeshPart] = []
        metal_pieces: List[MeshPart] = []

        if outfit_id == 6:
            # Athletic showcase set (pelvis shorts + thigh shorts + optional female crop-top)
            fabric_pieces.append(
                _transform_part(
                    build_part(bp, "athletic_shorts_pelvis", lib_path=lib_path),
                    translate=(0.0, pelvis_y, 0.0),
                )
            )
            fabric_pieces.append(
                _transform_part(
                    build_part(bp, "athletic_shorts_thigh_l", lib_path=lib_path),
                    translate=(+hip_x, pelvis_y, 0.0),
                )
            )
            fabric_pieces.append(
                _transform_part(
                    build_part(bp, "athletic_shorts_thigh_r", lib_path=lib_path),
                    translate=(-hip_x, pelvis_y, 0.0),
                )
            )
            if bp.gender == 0:
                fabric_pieces.append(
                    _transform_part(
                        build_part(bp, "athletic_top", lib_path=lib_path),
                        translate=(0.0, pelvis_y, 0.0),
                    )
                )
        else:
            fabric_pieces.append(
                _transform_part(
                    build_part(bp, "outfit_fabric", style=outfit_id, lib_path=lib_path),
                    translate=(0.0, pelvis_y, 0.0),
                )
            )
            if include_cape:
                fabric_pieces.append(
                    _transform_part(
                        build_part(bp, "cape", style=outfit_id, lib_path=lib_path),
                        translate=(0.0, pelvis_y + cape_y, cape_z),
                    )
                )
            if include_metal:
                metal_pieces.append(
                    _transform_part(
                        build_part(bp, "outfit_metal", style=outfit_id, lib_path=lib_path),
                        translate=(0.0, pelvis_y, 0.0),
                    )
                )
                if include_cape:
                    metal_pieces.append(
                        _transform_part(
                            build_part(bp, "cape_clasp", style=outfit_id, lib_path=lib_path),
                            translate=(0.0, pelvis_y, 0.0),
                        )
                    )
                metal_pieces.append(
                    _transform_part(
                        build_part(bp, "gauntlet_l", style=outfit_id, lib_path=lib_path),
                        rot_z_rad=rz_l,
                        translate=elb_l,
                    )
                )
                metal_pieces.append(
                    _transform_part(
                        build_part(bp, "gauntlet_r", style=outfit_id, lib_path=lib_path),
                        rot_z_rad=rz_r,
                        translate=elb_r,
                    )
                )
                if include_crown:
                    metal_pieces.append(
                        _transform_part(
                            build_part(bp, "crown", style=outfit_id, lib_path=lib_path),
                            translate=(0.0, pelvis_y + neck_y, 0.0),
                        )
                    )

        outfit_part = _merge_parts(fabric_pieces, "outfit", fabric_mat)
        if auto_fit and len(outfit_part.V) > 0:
            outfit_part, af_metrics = auto_fit_garment(
                outfit_part,
                body_for_autofit,
                min_clearance_mm=float(clearance_mm),
                relax_iters=4 if outfit_id == 6 else 6,
                stiffness=0.40 if outfit_id == 6 else 0.36,
                bust_bridge=(bp.gender == 0),
                lib_path=lib_path,
            )
            rig["autofit"] = af_metrics
        scene_parts.append(outfit_part)

        if metal_pieces:
            m_col, m_met, m_rough = _OUTFIT_METAL_PBR.get(
                outfit_id, ((0.82, 0.72, 0.42, 1.0), 0.88, 0.26)
            )
            metal_mat = MaterialData(
                name="outfit_metal",
                base_color_factor=m_col,
                metallic_factor=m_met,
                roughness_factor=m_rough,
                double_sided=True,
            )
            metal_part = _merge_parts(metal_pieces, "outfit_metal", metal_mat)
            if len(metal_part.V) > 0:
                scene_parts.append(metal_part)

    # 4. Articulated Symmetric Wings
    if wings is not None:
        wing_id = _resolve_enum(wings, WING_STYLE_MAP, "wing style")
        w_col, w_met, w_rough = _WING_PBR.get(
            wing_id, ((0.94, 0.94, 0.98, 1.0), 0.12, 0.36)
        )
        wing_mat = MaterialData(
            name="wings_pbr",
            base_color_factor=w_col,
            metallic_factor=w_met,
            roughness_factor=w_rough,
            double_sided=True,
        )
        wings_part = _transform_part(
            build_part(bp, "wings", style=wing_id, lib_path=lib_path),
            translate=(0.0, pelvis_y + wing_y, wing_z),
        )
        wings_part.name = "wings"
        wings_part.material = wing_mat
        scene_parts.append(wings_part)

    # Apply uniform height scaling if target height differs from archetype base height
    if abs(height_scale - 1.0) > 1e-4:
        for p in scene_parts:
            if len(p.V) > 0:
                p.V = (p.V * np.float32(height_scale)).astype(np.float32)

    rig["joints_world"] = {
        "pelvis": [0.0, round(pelvis_y * height_scale, 5), 0.0],
        "neck": [0.0, round((pelvis_y + neck_y) * height_scale, 5), 0.0],
        "shoulder_l": [round(sh_l[0] * height_scale, 5), round(sh_l[1] * height_scale, 5), 0.0],
        "shoulder_r": [round(sh_r[0] * height_scale, 5), round(sh_r[1] * height_scale, 5), 0.0],
        "elbow_l": [round(elb_l[0] * height_scale, 5), round(elb_l[1] * height_scale, 5), 0.0],
        "elbow_r": [round(elb_r[0] * height_scale, 5), round(elb_r[1] * height_scale, 5), 0.0],
        "wrist_l": [round(wri_l[0] * height_scale, 5), round(wri_l[1] * height_scale, 5), 0.0],
        "wrist_r": [round(wri_r[0] * height_scale, 5), round(wri_r[1] * height_scale, 5), 0.0],
        "hip_l": [round(hip_x * height_scale, 5), round(pelvis_y * height_scale, 5), 0.0],
        "hip_r": [round(-hip_x * height_scale, 5), round(pelvis_y * height_scale, 5), 0.0],
        "knee_l": [round(hip_x * height_scale, 5), round((pelvis_y - thigh_len) * height_scale, 5), 0.0],
        "knee_r": [round(-hip_x * height_scale, 5), round((pelvis_y - thigh_len) * height_scale, 5), 0.0],
    }

    return SceneModel(parts=scene_parts), rig


__all__ = [
    "HAIR_STYLE_MAP",
    "OUTFIT_SET_MAP",
    "WING_STYLE_MAP",
    "HAND_POSE_MAP",
    "BodyParams",
    "list_presets",
    "build_rig_profile",
    "build_part",
    "build_character",
    "auto_fit_garment",
    "apply_transferred_face_normals",
]
