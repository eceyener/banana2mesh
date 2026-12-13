"""Humanoid Skeleton Rigging, Dual-Quaternion Skinning, Posing & glTF Animation SDK.

Provides a standard 20-bone anatomical humanoid skeleton built from Banana2Mesh
`rig_profile` metadata (or inferred from any humanoid SceneModel), exact quaternion
and forward-kinematics math, hero pose presets, bone-socket prop attachment,
procedural looping glTF 2.0 animations, and zero-dependency ctypes bindings to
the native C++20 skinning engine (`b2m_rig_compute_weights`, `b2m_rig_skin_mesh`).
"""
from __future__ import annotations

import ctypes
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from banana2mesh.mesh_toolkit.glb_io import (
    AnimationClip,
    AnimationTrack,
    JointDef,
    MeshPart,
    SceneModel,
    SkeletonData,
    recompute_normals_and_tangents,
)
from banana2mesh.native import load_native_core

# ============================================================================
# Canonical Bone Order & Part Kind Mappings (locked to C11 ABI)
# ============================================================================
BONE_NAMES: Tuple[str, ...] = (
    "pelvis",      # 0
    "spine",       # 1
    "chest",       # 2
    "neck",        # 3
    "head",        # 4
    "shoulder_l",  # 5
    "upper_arm_l", # 6
    "forearm_l",   # 7
    "hand_l",      # 8
    "shoulder_r",  # 9
    "upper_arm_r", # 10
    "forearm_r",   # 11
    "hand_r",      # 12
    "thigh_l",     # 13
    "shin_l",      # 14
    "foot_l",      # 15
    "thigh_r",     # 16
    "shin_r",      # 17
    "foot_r",      # 18
    "cape_root",   # 19
)

# Matches b2m_rig_compute_weights part_kind contract in b2m_physics_capi.h:
# 0=body, 1=head, 2=hair, 3=outfit, 4=outfit_metal, 5=wings
PART_KIND_MAP: Dict[str, int] = {
    "body": 0,
    "head": 1,
    "hair": 2,
    "outfit": 3,
    "outfit_metal": 4,
    "wings": 5,
}


# ============================================================================
# C11 ABI Structs & Binding Configuration
# ============================================================================
class CBoneDef(ctypes.Structure):
    """ctypes mirror of C11 `B2mBoneDef`."""

    _fields_ = [
        ("head", ctypes.c_float * 3),
        ("tail", ctypes.c_float * 3),
        ("radius", ctypes.c_float),
        ("parent", ctypes.c_int32),
        ("group_id", ctypes.c_int32),
    ]


_CONFIGURED_RIG_LIBS: set[int] = set()


def _get_rig_lib(lib_path: Optional[Union[Path, str]] = None) -> ctypes.CDLL:
    """Load `banana2mesh_core` and bind `b2m_rig_*` + `b2m_phys_last_error`."""
    lib = load_native_core(explicit=lib_path)
    lib_id = id(lib)
    if lib_id in _CONFIGURED_RIG_LIBS:
        return lib

    f_ptr = ctypes.POINTER(ctypes.c_float)
    u16_ptr = ctypes.POINTER(ctypes.c_uint16)
    u32_ptr = ctypes.POINTER(ctypes.c_uint32)
    bone_ptr = ctypes.POINTER(CBoneDef)

    lib.b2m_phys_last_error.argtypes = []
    lib.b2m_phys_last_error.restype = ctypes.c_char_p

    lib.b2m_rig_compute_weights.argtypes = [
        f_ptr,          # positions
        ctypes.c_int32, # n_verts
        u32_ptr,        # tris
        ctypes.c_int32, # n_tris
        bone_ptr,       # bones
        ctypes.c_int32, # n_bones
        ctypes.c_int32, # part_kind
        ctypes.c_int32, # smooth_iters
        u16_ptr,        # out_joints4
        f_ptr,          # out_weights4
    ]
    lib.b2m_rig_compute_weights.restype = ctypes.c_int32

    lib.b2m_rig_skin_mesh.argtypes = [
        f_ptr,          # bind_pos
        f_ptr,          # bind_nrm
        ctypes.c_int32, # n_verts
        u16_ptr,        # joints4
        f_ptr,          # weights4
        f_ptr,          # bone_mats16 (row-major 4x4 per bone)
        ctypes.c_int32, # n_bones
        ctypes.c_int32, # use_dqs
        f_ptr,          # out_pos
        f_ptr,          # out_nrm
    ]
    lib.b2m_rig_skin_mesh.restype = ctypes.c_int32

    _CONFIGURED_RIG_LIBS.add(lib_id)
    return lib


def _raise_phys_error(lib: ctypes.CDLL, context: str, rc: int) -> None:
    raw = lib.b2m_phys_last_error()
    msg = raw.decode("utf-8", errors="replace") if raw else "unknown native physics/rig error"
    raise RuntimeError(f"{context} failed (rc={rc}): {msg}")


def infer_part_kind(part_name: str) -> int:
    """Map a MeshPart name to the C11 `part_kind` enum."""
    low = (part_name or "").strip().lower()
    if low in PART_KIND_MAP:
        return PART_KIND_MAP[low]
    if "metal" in low or "armor" in low or "clasp" in low or "gauntlet" in low or "crown" in low:
        return 4
    if "wing" in low:
        return 5
    if "hair" in low or "braid" in low or "ponytail" in low:
        return 2
    if "head" in low or "face" in low or "eye" in low:
        return 1
    if "outfit" in low or "cloth" in low or "cape" in low or "skirt" in low or "dress" in low or "coat" in low:
        return 3
    return 0


# ============================================================================
# Quaternion, Euler & Forward-Kinematics Math (Right-Handed, +Y Up, +Z Front)
# ============================================================================
def quat_normalize(q: Sequence[float]) -> np.ndarray:
    """Return unit quaternion `(x, y, z, w)` as float64 ndarray."""
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(arr))
    if n < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return arr / n


def euler_xyz_to_quat(
    rx_deg: float,
    ry_deg: float,
    rz_deg: float,
) -> Tuple[float, float, float, float]:
    """Convert Euler XYZ angles in degrees to a unit quaternion `(x, y, z, w)`.

    Corresponds to the rotation matrix `R = Rz(rz) @ Ry(ry) @ Rx(rx)` acting on
    column vectors (intrinsic XYZ / extrinsic ZYX).
    """
    hx = math.radians(float(rx_deg)) * 0.5
    hy = math.radians(float(ry_deg)) * 0.5
    hz = math.radians(float(rz_deg)) * 0.5

    cx, sx = math.cos(hx), math.sin(hx)
    cy, sy = math.cos(hy), math.sin(hy)
    cz, sz = math.cos(hz), math.sin(hz)

    x = sx * cy * cz - cx * sy * sz
    y = cx * sy * cz + sx * cy * sz
    z = cx * cy * sz - sx * sy * cz
    w = cx * cy * cz + sx * sy * sz

    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return (x / n, y / n, z / n, w / n)


def quat_mul(
    q1: Sequence[float],
    q2: Sequence[float],
) -> Tuple[float, float, float, float]:
    """Hamilton product `q1 * q2` for `(x, y, z, w)` quaternions."""
    x1, y1, z1, w1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    x2, y2, z2, w2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return (x / n, y / n, z / n, w / n)


def quat_slerp(
    q0: Sequence[float],
    q1: Sequence[float],
    t: float,
) -> Tuple[float, float, float, float]:
    """Shortest-arc spherical linear interpolation between unit `(x, y, z, w)` quaternions."""
    a = quat_normalize(q0)
    b = quat_normalize(q1)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    u = max(0.0, min(1.0, float(t)))
    if dot > 0.9995:
        out = a + u * (b - a)
        out /= max(float(np.linalg.norm(out)), 1e-12)
        return (float(out[0]), float(out[1]), float(out[2]), float(out[3]))
    theta_0 = math.acos(max(-1.0, min(1.0, dot)))
    sin_0 = math.sin(theta_0)
    theta = theta_0 * u
    s0 = math.sin(theta_0 - theta) / sin_0
    s1 = math.sin(theta) / sin_0
    out = s0 * a + s1 * b
    out /= max(float(np.linalg.norm(out)), 1e-12)
    return (float(out[0]), float(out[1]), float(out[2]), float(out[3]))


def quat_to_mat4(q: Sequence[float]) -> np.ndarray:
    """Convert unit quaternion `(x, y, z, w)` to a 4x4 row-major rotation matrix."""
    x, y, z, w = quat_normalize(q)
    M = np.eye(4, dtype=np.float64)
    M[0, 0] = 1.0 - 2.0 * (y * y + z * z)
    M[0, 1] = 2.0 * (x * y - z * w)
    M[0, 2] = 2.0 * (x * z + y * w)
    M[1, 0] = 2.0 * (x * y + z * w)
    M[1, 1] = 1.0 - 2.0 * (x * x + z * z)
    M[1, 2] = 2.0 * (y * z - x * w)
    M[2, 0] = 2.0 * (x * z - y * w)
    M[2, 1] = 2.0 * (y * z + x * w)
    M[2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return M


def _trs_mat4(
    translation: Sequence[float],
    rotation: Sequence[float] = (0.0, 0.0, 0.0, 1.0),
    scale: Union[float, Sequence[float]] = 1.0,
) -> np.ndarray:
    """Compose row-major `T @ R @ S` 4x4 homogeneous transform."""
    M = quat_to_mat4(rotation)
    if isinstance(scale, (int, float)):
        sx = sy = sz = float(scale)
    else:
        sx, sy, sz = float(scale[0]), float(scale[1]), float(scale[2])
    M[:3, 0] *= sx
    M[:3, 1] *= sy
    M[:3, 2] *= sz
    M[0, 3] = float(translation[0])
    M[1, 3] = float(translation[1])
    M[2, 3] = float(translation[2])
    return M


# ============================================================================
# Hero Pose Presets (Right-Handed: +Y Up, +Z Front, +X Character Left)
# ============================================================================
# Verified sign rules:
# - Around +X (rx): +rx bows torso/head forward; for hanging limbs (-Y): -rx swings
#   limb FORWARD (+Z) [arm raise, thigh lift, elbow bend], +rx swings BACKWARD (-Z)
#   [knee bend, rear leg/arm sweep]; for feet (+Z): +rx points toes downward.
# - Around +Y (ry): +ry turns character toward +X (character's LEFT), -ry toward RIGHT.
# - Around +Z (rz): for hanging limbs (-Y): +rz swings toward +X (OUTWARD for LEFT limb,
#   INWARD for RIGHT limb), -rz swings toward -X (OUTWARD for RIGHT limb).
POSE_PRESETS: Dict[str, Dict[str, Tuple[float, float, float]]] = {
    "bind": {},
    "hero_idle": {
        "pelvis": (0.0, 5.0, -2.0),
        "spine": (2.0, 4.0, 2.0),
        "chest": (-2.0, 4.0, 1.0),
        "neck": (2.0, -5.0, -1.0),
        "head": (1.0, -7.0, 2.0),
        "shoulder_l": (0.0, 0.0, -3.0),
        "upper_arm_l": (6.0, 0.0, 4.0),
        "forearm_l": (-18.0, 0.0, -4.0),
        "shoulder_r": (0.0, 0.0, 3.0),
        "upper_arm_r": (-8.0, 0.0, -5.0),
        "forearm_r": (-22.0, 0.0, 5.0),
        "thigh_l": (-6.0, 6.0, 5.0),
        "shin_l": (8.0, 0.0, -2.0),
        "foot_l": (-2.0, 0.0, 0.0),
        "thigh_r": (5.0, -5.0, -4.0),
        "shin_r": (4.0, 0.0, 2.0),
        "foot_r": (-4.0, 0.0, 0.0),
        "cape_root": (4.0, 0.0, 0.0),
    },
    "sword_ready": {
        "pelvis": (4.0, 14.0, 0.0),
        "spine": (3.0, 6.0, -2.0),
        "chest": (-4.0, 6.0, 2.0),
        "neck": (2.0, -10.0, 0.0),
        "head": (2.0, -14.0, -2.0),
        "shoulder_r": (-6.0, 8.0, -6.0),
        "upper_arm_r": (-58.0, 22.0, -14.0),
        "forearm_r": (-46.0, 12.0, 8.0),
        "hand_r": (-10.0, 0.0, -12.0),
        "shoulder_l": (4.0, -8.0, 4.0),
        "upper_arm_l": (22.0, -10.0, 18.0),
        "forearm_l": (-28.0, -8.0, 4.0),
        "thigh_l": (-20.0, 8.0, 10.0),
        "shin_l": (26.0, 0.0, -4.0),
        "foot_l": (-6.0, 0.0, 0.0),
        "thigh_r": (14.0, -12.0, -10.0),
        "shin_r": (16.0, 0.0, 4.0),
        "foot_r": (-12.0, 0.0, 0.0),
        "cape_root": (8.0, -6.0, 0.0),
    },
    "lantern_hold": {
        "pelvis": (0.0, -6.0, 1.5),
        "spine": (2.0, -4.0, -1.5),
        "chest": (-2.0, -4.0, 0.0),
        "neck": (3.0, -4.0, 3.0),
        "head": (4.0, -6.0, 5.0),
        "shoulder_r": (-6.0, 0.0, -8.0),
        "upper_arm_r": (-68.0, -10.0, -12.0),
        "forearm_r": (-42.0, 0.0, 6.0),
        "hand_r": (24.0, 0.0, 0.0),
        "shoulder_l": (0.0, 0.0, -4.0),
        "upper_arm_l": (10.0, 0.0, 14.0),
        "forearm_l": (-48.0, 0.0, -18.0),
        "thigh_l": (-4.0, 4.0, 4.0),
        "shin_l": (6.0, 0.0, -2.0),
        "thigh_r": (4.0, -4.0, -3.0),
        "shin_r": (4.0, 0.0, 1.5),
        "cape_root": (3.0, 0.0, 0.0),
    },
    "valkyrie_hover": {
        "pelvis": (-8.0, 8.0, -4.0),
        "spine": (-6.0, 4.0, 2.0),
        "chest": (-8.0, 4.0, 2.0),
        "neck": (8.0, -6.0, 0.0),
        "head": (10.0, -8.0, 3.0),
        "shoulder_l": (-4.0, -6.0, 10.0),
        "upper_arm_l": (10.0, -12.0, 36.0),
        "forearm_l": (-24.0, 0.0, 12.0),
        "hand_l": (12.0, 0.0, 10.0),
        "shoulder_r": (-4.0, 6.0, -10.0),
        "upper_arm_r": (10.0, 12.0, -36.0),
        "forearm_r": (-24.0, 0.0, -12.0),
        "hand_r": (12.0, 0.0, -10.0),
        "thigh_l": (-24.0, 6.0, 6.0),
        "shin_l": (42.0, 0.0, -2.0),
        "foot_l": (28.0, 0.0, 0.0),
        "thigh_r": (14.0, -6.0, -5.0),
        "shin_r": (18.0, 0.0, 2.0),
        "foot_r": (32.0, 0.0, 0.0),
        "cape_root": (14.0, 0.0, 0.0),
    },
    "dramatic_turn": {
        "pelvis": (2.0, 34.0, -2.0),
        "spine": (2.0, 14.0, 2.0),
        "chest": (-4.0, 14.0, 2.0),
        "neck": (0.0, -24.0, -2.0),
        "head": (2.0, -34.0, -4.0),
        "shoulder_l": (4.0, -6.0, 6.0),
        "upper_arm_l": (16.0, -8.0, 22.0),
        "forearm_l": (-34.0, 0.0, -8.0),
        "shoulder_r": (-4.0, 8.0, -8.0),
        "upper_arm_r": (-34.0, 14.0, -16.0),
        "forearm_r": (-32.0, 10.0, 8.0),
        "thigh_l": (-12.0, 8.0, 6.0),
        "shin_l": (16.0, 0.0, -2.0),
        "thigh_r": (10.0, -8.0, -6.0),
        "shin_r": (10.0, 0.0, 2.0),
        "cape_root": (10.0, -12.0, 4.0),
    },
}


def resolve_pose(
    pose: Optional[Union[str, Mapping[str, Sequence[float]]]],
) -> Dict[str, Tuple[float, float, float]]:
    """Resolve a pose preset name or custom Euler-degree dictionary."""
    if pose is None:
        return {}
    if isinstance(pose, str):
        key = pose.strip().lower()
        if key not in POSE_PRESETS:
            avail = ", ".join(sorted(POSE_PRESETS.keys()))
            raise ValueError(f"Unknown pose preset '{pose}'. Available: {avail}")
        return {k: (float(v[0]), float(v[1]), float(v[2])) for k, v in POSE_PRESETS[key].items()}
    return {str(k): (float(v[0]), float(v[1]), float(v[2])) for k, v in pose.items()}


# ============================================================================
# Standard 20-Bone Humanoid Skeleton Construction & Inference
# ============================================================================
def infer_rig_profile_from_scene(scene: SceneModel) -> Dict[str, Any]:
    """Infer an anatomical `rig_profile` dict from a SceneModel's bounding box."""
    core_parts = [
        p for p in scene.parts
        if len(p.V) > 0 and p.name.lower() in ("body", "head")
    ]
    if not core_parts:
        core_parts = [
            p for p in scene.parts
            if len(p.V) > 0 and "wing" not in p.name.lower()
        ]
    if not core_parts:
        core_parts = [p for p in scene.parts if len(p.V) > 0]

    if not core_parts:
        bmin = np.array([-0.25, 0.0, -0.15], dtype=np.float64)
        bmax = np.array([0.25, 1.86, 0.15], dtype=np.float64)
    else:
        bmin = np.min([p.V.min(axis=0) for p in core_parts], axis=0).astype(np.float64)
        bmax = np.max([p.V.max(axis=0) for p in core_parts], axis=0).astype(np.float64)

    y0 = float(bmin[1])
    height = max(float(bmax[1] - bmin[1]), 0.5)
    cx = 0.5 * float(bmin[0] + bmax[0])
    cz = 0.5 * float(bmin[2] + bmax[2])
    base_h = 1.86
    hs = height / base_h

    pelvis_y = 0.945
    neck_y = 0.522
    shoulder_x = 0.134
    shoulder_y = 0.442
    upper_arm_len = 0.275
    forearm_len = 0.245
    hip_x = 0.078
    thigh_len = 0.440
    calf_len = 0.400
    foot_h = 0.105
    cape_y = 0.478
    cape_z = -0.105
    wing_x = 0.042
    wing_y = 0.410
    wing_z = -0.112
    a_rad = math.radians(14.0)

    def _arm(side: int) -> Tuple[List[float], List[float], List[float]]:
        rz = float(side) * a_rad
        sh = [
            cx + float(side) * shoulder_x * hs,
            y0 + (pelvis_y + shoulder_y) * hs,
            cz,
        ]
        elb = [
            sh[0] + math.sin(rz) * upper_arm_len * hs,
            sh[1] - math.cos(rz) * upper_arm_len * hs,
            cz,
        ]
        wri = [
            elb[0] + math.sin(rz) * forearm_len * hs,
            elb[1] - math.cos(rz) * forearm_len * hs,
            cz,
        ]
        return sh, elb, wri

    sh_l, elb_l, wri_l = _arm(+1)
    sh_r, elb_r, wri_r = _arm(-1)

    return {
        "gender": 0,
        "pelvisY": pelvis_y,
        "neckY": neck_y,
        "shoulderX": shoulder_x,
        "shoulderY": shoulder_y,
        "upperArmLen": upper_arm_len,
        "forearmLen": forearm_len,
        "hipX": hip_x,
        "thighLen": thigh_len,
        "calfLen": calf_len,
        "footHeight": foot_h,
        "capeAnchorY": cape_y,
        "capeAnchorZ": cape_z,
        "wingAnchorX": wing_x,
        "wingAnchorY": wing_y,
        "wingAnchorZ": wing_z,
        "height": height,
        "baseHeight": base_h,
        "heightScale": hs,
        "originY": y0,
        "originX": cx,
        "originZ": cz,
        "joints_world": {
            "pelvis": [cx, y0 + pelvis_y * hs, cz],
            "neck": [cx, y0 + (pelvis_y + neck_y) * hs, cz],
            "shoulder_l": sh_l,
            "shoulder_r": sh_r,
            "elbow_l": elb_l,
            "elbow_r": elb_r,
            "wrist_l": wri_l,
            "wrist_r": wri_r,
            "hip_l": [cx + hip_x * hs, y0 + pelvis_y * hs, cz],
            "hip_r": [cx - hip_x * hs, y0 + pelvis_y * hs, cz],
            "knee_l": [cx + hip_x * hs, y0 + (pelvis_y - thigh_len) * hs, cz],
            "knee_r": [cx - hip_x * hs, y0 + (pelvis_y - thigh_len) * hs, cz],
        },
    }


def build_skeleton_from_rig_profile(
    rig_profile: Mapping[str, Any],
    name: str = "HumanoidSkeleton",
) -> SkeletonData:
    """Build the standard 20-bone anatomical humanoid SkeletonData from a rig_profile dict."""
    hs = float(rig_profile.get("heightScale", 1.0))
    base_h = float(rig_profile.get("baseHeight", 1.86))
    total_h = float(rig_profile.get("height", base_h * hs))
    s = max(total_h / 1.86, 0.2)

    origin_x = float(rig_profile.get("originX", 0.0))
    origin_y = float(rig_profile.get("originY", 0.0))
    origin_z = float(rig_profile.get("originZ", 0.0))

    pelvis_y = float(rig_profile.get("pelvisY", 0.945))
    neck_y = float(rig_profile.get("neckY", 0.522))
    shoulder_x = float(rig_profile.get("shoulderX", 0.134))
    shoulder_y = float(rig_profile.get("shoulderY", 0.442))
    upper_arm_len = float(rig_profile.get("upperArmLen", 0.275))
    forearm_len = float(rig_profile.get("forearmLen", 0.245))
    hip_x = float(rig_profile.get("hipX", 0.078))
    thigh_len = float(rig_profile.get("thighLen", 0.440))
    calf_len = float(rig_profile.get("calfLen", 0.400))
    foot_h = float(rig_profile.get("footHeight", 0.105))
    cape_y = float(rig_profile.get("capeAnchorY", 0.478))
    cape_z = float(rig_profile.get("capeAnchorZ", -0.105))

    jw = rig_profile.get("joints_world") or {}

    def _pt(key: str, fallback: Tuple[float, float, float]) -> np.ndarray:
        if key in jw and len(jw[key]) >= 3:
            return np.array([float(jw[key][0]), float(jw[key][1]), float(jw[key][2])], dtype=np.float64)
        return np.array(fallback, dtype=np.float64)

    a_rad = math.radians(14.0)

    def _default_arm(side: int) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
        rz = float(side) * a_rad
        sh = (origin_x + float(side) * shoulder_x * hs, origin_y + (pelvis_y + shoulder_y) * hs, origin_z)
        elb = (sh[0] + math.sin(rz) * upper_arm_len * hs, sh[1] - math.cos(rz) * upper_arm_len * hs, origin_z)
        wri = (elb[0] + math.sin(rz) * forearm_len * hs, elb[1] - math.cos(rz) * forearm_len * hs, origin_z)
        return sh, elb, wri

    def_sh_l, def_elb_l, def_wri_l = _default_arm(+1)
    def_sh_r, def_elb_r, def_wri_r = _default_arm(-1)

    pelvis = _pt("pelvis", (origin_x, origin_y + pelvis_y * hs, origin_z))
    neck = _pt("neck", (origin_x, origin_y + (pelvis_y + neck_y) * hs, origin_z))
    shoulder_l = _pt("shoulder_l", def_sh_l)
    shoulder_r = _pt("shoulder_r", def_sh_r)
    elbow_l = _pt("elbow_l", def_elb_l)
    elbow_r = _pt("elbow_r", def_elb_r)
    wrist_l = _pt("wrist_l", def_wri_l)
    wrist_r = _pt("wrist_r", def_wri_r)
    hip_l = _pt("hip_l", (origin_x + hip_x * hs, origin_y + pelvis_y * hs, origin_z))
    hip_r = _pt("hip_r", (origin_x - hip_x * hs, origin_y + pelvis_y * hs, origin_z))
    knee_l = _pt("knee_l", (origin_x + hip_x * hs, origin_y + (pelvis_y - thigh_len) * hs, origin_z))
    knee_r = _pt("knee_r", (origin_x - hip_x * hs, origin_y + (pelvis_y - thigh_len) * hs, origin_z))

    spine = pelvis + 0.40 * (neck - pelvis)
    chest = pelvis + 0.78 * (neck - pelvis)
    head_pivot = neck + np.array([0.0, 0.075 * hs, 0.0], dtype=np.float64)
    head_top = np.array([neck[0], max(origin_y + total_h, head_pivot[1] + 0.22 * hs), neck[2]], dtype=np.float64)

    clav_l = np.array([
        pelvis[0] + 0.30 * (shoulder_l[0] - pelvis[0]),
        shoulder_l[1] + 0.010 * hs,
        shoulder_l[2],
    ], dtype=np.float64)
    clav_r = np.array([
        pelvis[0] + 0.30 * (shoulder_r[0] - pelvis[0]),
        shoulder_r[1] + 0.010 * hs,
        shoulder_r[2],
    ], dtype=np.float64)

    def _unit_dir(a: np.ndarray, b: np.ndarray, fb: Tuple[float, float, float]) -> np.ndarray:
        d = b - a
        n = float(np.linalg.norm(d))
        if n < 1e-6:
            return np.array(fb, dtype=np.float64)
        return d / n

    hand_l_tail = wrist_l + _unit_dir(elbow_l, wrist_l, (0.24, -0.97, 0.0)) * (0.12 * hs)
    hand_r_tail = wrist_r + _unit_dir(elbow_r, wrist_r, (-0.24, -0.97, 0.0)) * (0.12 * hs)

    ankle_y = origin_y + foot_h * hs
    ankle_l = np.array([knee_l[0], min(knee_l[1] - 0.15 * hs, max(ankle_y, knee_l[1] - calf_len * hs)), knee_l[2]], dtype=np.float64)
    ankle_r = np.array([knee_r[0], min(knee_r[1] - 0.15 * hs, max(ankle_y, knee_r[1] - calf_len * hs)), knee_r[2]], dtype=np.float64)
    foot_l_tail = np.array([ankle_l[0], max(origin_y + 0.02 * hs, ankle_l[1] - 0.05 * hs), ankle_l[2] + 0.13 * hs], dtype=np.float64)
    foot_r_tail = np.array([ankle_r[0], max(origin_y + 0.02 * hs, ankle_r[1] - 0.05 * hs), ankle_r[2] + 0.13 * hs], dtype=np.float64)

    cape_head = np.array([pelvis[0], pelvis[1] + cape_y * hs, pelvis[2] + cape_z * hs], dtype=np.float64)
    cape_tail = np.array([
        cape_head[0],
        max(origin_y + 0.20 * hs, cape_head[1] - 0.85 * hs),
        cape_head[2] - 0.12 * hs,
    ], dtype=np.float64)

    # (name, parent_idx, group_id, world_head, world_tail, radius)
    # group_id: 0=core/torso, 1=head, 2=arm_l, 3=arm_r, 4=leg_l, 5=leg_r, 6=cape, 7=hair, 8=wings
    specs: List[Tuple[str, int, int, np.ndarray, np.ndarray, float]] = [
        ("pelvis",      -1, 0, pelvis,     spine,       0.135 * s),
        ("spine",        0, 0, spine,      chest,       0.125 * s),
        ("chest",        1, 0, chest,      neck,        0.145 * s),
        ("neck",         2, 1, neck,       head_pivot,  0.062 * s),
        ("head",         3, 1, head_pivot, head_top,    0.120 * s),
        ("shoulder_l",   2, 2, clav_l,     shoulder_l,  0.058 * s),
        ("upper_arm_l",  5, 2, shoulder_l, elbow_l,     0.055 * s),
        ("forearm_l",    6, 2, elbow_l,    wrist_l,     0.045 * s),
        ("hand_l",       7, 2, wrist_l,    hand_l_tail, 0.042 * s),
        ("shoulder_r",   2, 3, clav_r,     shoulder_r,  0.058 * s),
        ("upper_arm_r",  9, 3, shoulder_r, elbow_r,     0.055 * s),
        ("forearm_r",   10, 3, elbow_r,    wrist_r,     0.045 * s),
        ("hand_r",      11, 3, wrist_r,    hand_r_tail, 0.042 * s),
        ("thigh_l",      0, 4, hip_l,      knee_l,      0.088 * s),
        ("shin_l",      13, 4, knee_l,     ankle_l,     0.062 * s),
        ("foot_l",      14, 4, ankle_l,    foot_l_tail, 0.055 * s),
        ("thigh_r",      0, 5, hip_r,      knee_r,      0.088 * s),
        ("shin_r",      16, 5, knee_r,     ankle_r,     0.062 * s),
        ("foot_r",      17, 5, ankle_r,    foot_r_tail, 0.055 * s),
        ("cape_root",    2, 6, cape_head,  cape_tail,   0.140 * s),
    ]

    joints: List[JointDef] = []
    ibms = np.zeros((len(specs), 4, 4), dtype=np.float32)

    for j_idx, (jname, parent_idx, grp, wh, wt, rad) in enumerate(specs):
        if parent_idx < 0:
            local_t = wh
        else:
            local_t = wh - specs[parent_idx][3]
        joints.append(
            JointDef(
                name=jname,
                parent=parent_idx,
                translation=(float(local_t[0]), float(local_t[1]), float(local_t[2])),
                rotation=(0.0, 0.0, 0.0, 1.0),
                world_head=(float(wh[0]), float(wh[1]), float(wh[2])),
                world_tail=(float(wt[0]), float(wt[1]), float(wt[2])),
                radius=float(rad),
                group_id=int(grp),
            )
        )
        # In bind pose every joint has identity orientation, so W_bind = T(wh) and IBM = T(-wh)
        ibm = np.eye(4, dtype=np.float32)
        ibm[0, 3] = np.float32(-wh[0])
        ibm[1, 3] = np.float32(-wh[1])
        ibm[2, 3] = np.float32(-wh[2])
        ibms[j_idx] = ibm

    return SkeletonData(name=name, joints=joints, inverse_bind_matrices=ibms)


# ============================================================================
# Forward Kinematics Solver
# ============================================================================
def compute_world_bone_matrices(
    skeleton: SkeletonData,
    pose: Optional[Union[str, Mapping[str, Sequence[float]]]] = None,
    root_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    quat_overrides: Optional[Mapping[str, Sequence[float]]] = None,
    translation_overrides: Optional[Mapping[str, Sequence[float]]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate forward kinematics for a skeleton and pose.

    Parameters
    ----------
    skeleton:
        `SkeletonData` with parent-before-child joint ordering (general DAG order
        is also handled safely via recursive evaluation).
    pose:
        Preset name (`"hero_idle"`, `"sword_ready"`, etc.) or mapping of
        `joint_name -> (rx_deg, ry_deg, rz_deg)` local Euler XYZ rotations.
    root_offset:
        World-space translation added to root joint(s) (`parent < 0`).
    quat_overrides:
        Optional mapping `joint_name -> (x, y, z, w)` local quaternion overrides
        (multiplied on top of rest rotation, taking precedence over Euler `pose`).
    translation_overrides:
        Optional mapping `joint_name -> (tx, ty, tz)` local translation overrides.

    Returns
    -------
    world_mats : np.ndarray of shape (J, 4, 4), float32 (row-major)
        World transform `W[j]` for every joint.
    skin_mats : np.ndarray of shape (J, 4, 4), float32 (row-major)
        Skinning matrix `S[j] = W[j] @ inverse_bind_matrices[j]` for every joint.
    """
    pose_dict = resolve_pose(pose)
    n_joints = len(skeleton.joints)
    world_cache: List[Optional[np.ndarray]] = [None] * n_joints
    ro = np.array([float(root_offset[0]), float(root_offset[1]), float(root_offset[2])], dtype=np.float64)

    def _eval(j: int) -> np.ndarray:
        cached = world_cache[j]
        if cached is not None:
            return cached
        jd = skeleton.joints[j]
        if translation_overrides and jd.name in translation_overrides:
            t_loc = np.array(translation_overrides[jd.name][:3], dtype=np.float64)
        else:
            t_loc = np.array(jd.translation[:3], dtype=np.float64)
        if jd.parent < 0:
            t_loc = t_loc + ro

        rest_q = jd.rotation
        if quat_overrides and jd.name in quat_overrides:
            q_loc = quat_mul(rest_q, quat_overrides[jd.name])
        elif jd.name in pose_dict:
            rx, ry, rz = pose_dict[jd.name]
            q_loc = quat_mul(rest_q, euler_xyz_to_quat(rx, ry, rz))
        else:
            q_loc = rest_q

        local_m = _trs_mat4(t_loc, q_loc)
        if 0 <= jd.parent < n_joints:
            wm = _eval(jd.parent) @ local_m
        else:
            wm = local_m
        world_cache[j] = wm
        return wm

    world_mats = np.empty((n_joints, 4, 4), dtype=np.float32)
    skin_mats = np.empty((n_joints, 4, 4), dtype=np.float32)
    ibm64 = np.asarray(skeleton.inverse_bind_matrices, dtype=np.float64).reshape(n_joints, 4, 4)

    for j in range(n_joints):
        wm = _eval(j)
        world_mats[j] = wm.astype(np.float32)
        skin_mats[j] = (wm @ ibm64[j]).astype(np.float32)

    return world_mats, skin_mats


# ============================================================================
# Native Auto-Rigging & Skinning Wrappers
# ============================================================================
def _skeleton_to_cbones(skeleton: SkeletonData) -> ctypes.Array:
    n_bones = len(skeleton.joints)
    arr_t = CBoneDef * n_bones
    cbones = arr_t()
    for i, jd in enumerate(skeleton.joints):
        cbones[i].head[0] = float(jd.world_head[0])
        cbones[i].head[1] = float(jd.world_head[1])
        cbones[i].head[2] = float(jd.world_head[2])
        cbones[i].tail[0] = float(jd.world_tail[0])
        cbones[i].tail[1] = float(jd.world_tail[1])
        cbones[i].tail[2] = float(jd.world_tail[2])
        cbones[i].radius = float(jd.radius)
        cbones[i].parent = int(jd.parent)
        cbones[i].group_id = int(jd.group_id)
    return cbones


def _recompute_tangents_only(part: MeshPart) -> None:
    """Recompute Lengyel tangents while preserving existing `part.N` verbatim."""
    if part.N is None or part.UV is None or len(part.V) == 0 or len(part.F) == 0:
        return
    if len(part.N) != len(part.V) or len(part.UV) != len(part.V):
        return
    V = part.V.astype(np.float64, copy=False)
    F = part.F.astype(np.int32, copy=False)
    nv = len(V)
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1 = p1 - p0
    e2 = p2 - p0
    uv = part.UV.astype(np.float64, copy=False)
    duv1 = uv[F[:, 1]] - uv[F[:, 0]]
    duv2 = uv[F[:, 2]] - uv[F[:, 0]]
    det = duv1[:, 0] * duv2[:, 1] - duv1[:, 1] * duv2[:, 0]
    valid = np.abs(det) > 1e-12
    inv_det = np.zeros_like(det)
    inv_det[valid] = 1.0 / det[valid]

    t_face = (e1 * duv2[:, 1:2] - e2 * duv1[:, 1:2]) * inv_det[:, None]
    b_face = (e2 * duv1[:, 0:1] - e1 * duv2[:, 0:1]) * inv_det[:, None]

    tan1 = np.zeros((nv, 3), dtype=np.float64)
    tan2 = np.zeros((nv, 3), dtype=np.float64)
    for col in range(3):
        np.add.at(tan1, F[:, col], t_face)
        np.add.at(tan2, F[:, col], b_face)

    N64 = part.N.astype(np.float64)
    dot_nt = np.sum(N64 * tan1, axis=1, keepdims=True)
    t_ortho = tan1 - N64 * dot_nt
    t_len = np.linalg.norm(t_ortho, axis=1, keepdims=True)
    bad = t_len[:, 0] < 1e-8
    if np.any(bad):
        nb = N64[bad]
        ref = np.where(np.abs(nb[:, 1:2]) < 0.9, np.array([[0.0, 1.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]))
        fb = np.cross(ref, nb)
        fb /= np.maximum(np.linalg.norm(fb, axis=1, keepdims=True), 1e-12)
        t_ortho[bad] = fb
        t_len[bad] = 1.0
    t_ortho /= np.maximum(t_len, 1e-12)
    w = np.where(np.sum(np.cross(N64, tan1) * tan2, axis=1) < 0.0, -1.0, 1.0)
    tan_out = np.empty((nv, 4), dtype=np.float32)
    tan_out[:, :3] = t_ortho.astype(np.float32)
    tan_out[:, 3] = w.astype(np.float32)
    part.TAN = tan_out


def auto_rig_scene(
    scene: SceneModel,
    rig_profile: Optional[Mapping[str, Any]] = None,
    smooth_iters: int = 6,
    *,
    overwrite_existing: bool = True,
    lib_path: Optional[Union[Path, str]] = None,
) -> SceneModel:
    """Attach the 20-bone humanoid skeleton and compute 4-bone skin weights for every part.

    Uses the native C++20 engine (`b2m_rig_compute_weights`) with UV-seam welding
    and part-aware anatomical group affinities. Modifies and returns `scene`.
    """
    lib = _get_rig_lib(lib_path=lib_path)

    if scene.skeleton is None or rig_profile is not None:
        rp = rig_profile if rig_profile is not None else infer_rig_profile_from_scene(scene)
        scene.skeleton = build_skeleton_from_rig_profile(rp)

    assert scene.skeleton is not None
    cbones = _skeleton_to_cbones(scene.skeleton)
    n_bones = len(scene.skeleton.joints)

    f_ptr = ctypes.POINTER(ctypes.c_float)
    u16_ptr = ctypes.POINTER(ctypes.c_uint16)
    u32_ptr = ctypes.POINTER(ctypes.c_uint32)

    for part in scene.parts:
        nv = len(part.V)
        if nv == 0:
            part.JOINTS = np.zeros((0, 4), dtype=np.uint16)
            part.WEIGHTS = np.zeros((0, 4), dtype=np.float32)
            continue
        if (
            not overwrite_existing
            and part.JOINTS is not None
            and part.WEIGHTS is not None
            and len(part.JOINTS) == nv
            and len(part.WEIGHTS) == nv
        ):
            continue

        pos = np.ascontiguousarray(part.V, dtype=np.float32)
        tris = np.ascontiguousarray(part.F, dtype=np.uint32).reshape(-1, 3)
        nt = len(tris)
        part_kind = infer_part_kind(part.name)

        out_joints = np.zeros((nv, 4), dtype=np.uint16)
        out_weights = np.zeros((nv, 4), dtype=np.float32)

        rc = lib.b2m_rig_compute_weights(
            pos.ctypes.data_as(f_ptr),
            ctypes.c_int32(nv),
            tris.ctypes.data_as(u32_ptr) if nt > 0 else u32_ptr(),
            ctypes.c_int32(nt),
            cbones,
            ctypes.c_int32(n_bones),
            ctypes.c_int32(part_kind),
            ctypes.c_int32(int(smooth_iters)),
            out_joints.ctypes.data_as(u16_ptr),
            out_weights.ctypes.data_as(f_ptr),
        )
        if rc != 0:
            _raise_phys_error(lib, f"b2m_rig_compute_weights({part.name})", rc)

        part.JOINTS = out_joints
        part.WEIGHTS = out_weights

    return scene


def skin_part(
    part: MeshPart,
    skin_mats: np.ndarray,
    *,
    use_dqs: bool = True,
    preserve_normals: bool = False,
    head_bone_idx: Optional[int] = None,
    lib_path: Optional[Union[Path, str]] = None,
) -> MeshPart:
    """Skin a single MeshPart using native `b2m_rig_skin_mesh` and return a cloned posed part."""
    out = part.clone()
    nv = len(out.V)
    if nv == 0 or out.JOINTS is None or out.WEIGHTS is None:
        return out

    lib = _get_rig_lib(lib_path=lib_path)
    f_ptr = ctypes.POINTER(ctypes.c_float)
    u16_ptr = ctypes.POINTER(ctypes.c_uint16)

    bind_pos = np.ascontiguousarray(out.V, dtype=np.float32)
    had_normals = out.N is not None and len(out.N) == nv
    if had_normals and out.N is not None:
        bind_nrm = np.ascontiguousarray(out.N, dtype=np.float32)
    else:
        bind_nrm = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (nv, 1))

    joints4 = np.ascontiguousarray(out.JOINTS, dtype=np.uint16).reshape(nv, 4)
    weights4 = np.ascontiguousarray(out.WEIGHTS, dtype=np.float32).reshape(nv, 4)
    mats16 = np.ascontiguousarray(skin_mats, dtype=np.float32)
    n_bones = int(mats16.shape[0])

    out_pos = np.empty((nv, 3), dtype=np.float32)
    out_nrm = np.empty((nv, 3), dtype=np.float32)

    rc = lib.b2m_rig_skin_mesh(
        bind_pos.ctypes.data_as(f_ptr),
        bind_nrm.ctypes.data_as(f_ptr),
        ctypes.c_int32(nv),
        joints4.ctypes.data_as(u16_ptr),
        weights4.ctypes.data_as(f_ptr),
        mats16.ctypes.data_as(f_ptr),
        ctypes.c_int32(n_bones),
        ctypes.c_int32(1 if use_dqs else 0),
        out_pos.ctypes.data_as(f_ptr),
        out_nrm.ctypes.data_as(f_ptr),
    )
    if rc != 0:
        _raise_phys_error(lib, f"b2m_rig_skin_mesh({out.name})", rc)

    out.V = out_pos

    # Normalize skinned normals defensively
    n_lens = np.linalg.norm(out_nrm.astype(np.float64), axis=1, keepdims=True)
    good = n_lens[:, 0] > 1e-8
    out_nrm_unit = out_nrm.astype(np.float64)
    out_nrm_unit[good] /= n_lens[good]
    out_nrm_unit[~good] = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    skinned_nrm = out_nrm_unit.astype(np.float32)

    if preserve_normals and had_normals:
        out.N = skinned_nrm
        _recompute_tangents_only(out)
    else:
        recompute_normals_and_tangents(out, recompute_tangents=True)
        # If head is merged into body, preserve smooth transferred face normals on head vertices
        if head_bone_idx is not None and had_normals and out.N is not None:
            is_head_v = np.sum(
                np.where(joints4 == head_bone_idx, weights4, 0.0),
                axis=1,
            ) > 0.65
            if np.any(is_head_v):
                out.N[is_head_v] = skinned_nrm[is_head_v]
                _recompute_tangents_only(out)

    return out


def pose_scene(
    scene: SceneModel,
    pose: Union[str, Mapping[str, Sequence[float]]] = "hero_idle",
    *,
    use_dqs: bool = True,
    root_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    quat_overrides: Optional[Mapping[str, Sequence[float]]] = None,
    translation_overrides: Optional[Mapping[str, Sequence[float]]] = None,
    lib_path: Optional[Union[Path, str]] = None,
) -> SceneModel:
    """Evaluate a skeletal pose on `scene` via native DQS/LBS and return a new posed SceneModel.

    Preserves transferred smooth-ellipsoid face normals on the `head` part (and on
    head-weighted vertices if head is merged inside `body`).
    """
    if scene.skeleton is None:
        raise ValueError("SceneModel has no skeleton; run `auto_rig_scene(scene)` before calling `pose_scene`.")

    _, skin_mats = compute_world_bone_matrices(
        scene.skeleton,
        pose=pose,
        root_offset=root_offset,
        quat_overrides=quat_overrides,
        translation_overrides=translation_overrides,
    )

    has_separate_head = any(p.name.lower() == "head" for p in scene.parts)
    try:
        head_bone_idx: Optional[int] = scene.skeleton.joint_index("head")
    except KeyError:
        head_bone_idx = None

    posed_parts: List[MeshPart] = []
    for part in scene.parts:
        low = part.name.lower()
        is_head_part = (low == "head")
        preserve_body_head_nrm = (low == "body" and not has_separate_head)
        posed_parts.append(
            skin_part(
                part,
                skin_mats,
                use_dqs=use_dqs,
                preserve_normals=is_head_part,
                head_bone_idx=head_bone_idx if preserve_body_head_nrm else None,
                lib_path=lib_path,
            )
        )

    return SceneModel(
        parts=posed_parts,
        source_path=scene.source_path,
        skeleton=scene.skeleton.clone(),
        animations=[a.clone() for a in scene.animations],
    )


# ============================================================================
# Bone-Socket Prop Attachment
# ============================================================================
def attach_prop_to_bone(
    scene: SceneModel,
    prop_scene: SceneModel,
    bone_name: str = "hand_r",
    pose: Optional[Union[str, Mapping[str, Sequence[float]]]] = None,
    local_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    local_euler_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: float = 1.0,
    part_prefix: str = "prop_",
    root_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    prop_pivot: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    world_up_align: bool = False,
) -> SceneModel:
    """Attach every part of `prop_scene` into the exact posed frame of `bone_name`.

    Computes `M = W[bone_idx] @ T(local_offset) @ R_xyz(local_euler_deg) @ S(scale)`
    and merges the transformed prop parts into a cloned copy of `scene`. When
    attached in bind pose (`pose is None` or `pose == "bind"`), prop parts also
    receive rigid 100% skinning weights to `bone_idx` so they follow subsequent
    glTF animations and `pose_scene()` calls.
    """
    if scene.skeleton is None:
        raise ValueError("SceneModel has no skeleton; run `auto_rig_scene(scene)` before attaching props.")

    bone_idx = scene.skeleton.joint_index(bone_name)
    world_mats, _ = compute_world_bone_matrices(
        scene.skeleton,
        pose=pose,
        root_offset=root_offset,
    )
    W_bone = world_mats[bone_idx].astype(np.float64)
    if world_up_align:
        # Snap to the bone's posed world grip point while keeping +Y gravity-aligned
        jd = scene.skeleton.joints[bone_idx]
        bone_vec = np.array(jd.world_tail, dtype=np.float64) - np.array(jd.world_head, dtype=np.float64)
        palm_local = np.array([*(0.45 * bone_vec), 1.0], dtype=np.float64) if "hand" in jd.name else np.array([0.0, 0.0, 0.0, 1.0])
        grip_world = (W_bone @ palm_local)[:3]
        W_socket = np.eye(4, dtype=np.float64)
        W_socket[:3, 3] = grip_world
    else:
        W_socket = W_bone
    q_loc = euler_xyz_to_quat(local_euler_deg[0], local_euler_deg[1], local_euler_deg[2])
    local_m = _trs_mat4(local_offset, q_loc, scale=scale)
    pivot_m = np.eye(4, dtype=np.float64)
    pivot_m[:3, 3] = [-float(prop_pivot[0]), -float(prop_pivot[1]), -float(prop_pivot[2])]
    M = W_socket @ local_m @ pivot_m

    rot3 = M[:3, :3]
    inv_t = np.linalg.inv(rot3).T
    bind_attach = (pose is None) or (isinstance(pose, str) and pose.strip().lower() == "bind")

    out_scene = scene.clone()
    for p in prop_scene.parts:
        cp = p.clone()
        if part_prefix and not cp.name.startswith(part_prefix):
            cp.name = f"{part_prefix}{cp.name}"
        nv = len(cp.V)
        if nv > 0:
            Vh = np.hstack([cp.V.astype(np.float64), np.ones((nv, 1), dtype=np.float64)])
            cp.V = (Vh @ M.T)[:, :3].astype(np.float32)
            if cp.N is not None and len(cp.N) == nv:
                Nt = cp.N.astype(np.float64) @ inv_t.T
                Nt /= np.maximum(np.linalg.norm(Nt, axis=1, keepdims=True), 1e-12)
                cp.N = Nt.astype(np.float32)
            else:
                recompute_normals_and_tangents(cp, recompute_tangents=True)
            if cp.TAN is not None and len(cp.TAN) == nv:
                Tt = cp.TAN[:, :3].astype(np.float64) @ rot3.T
                Tt /= np.maximum(np.linalg.norm(Tt, axis=1, keepdims=True), 1e-12)
                cp.TAN = np.column_stack([Tt.astype(np.float32), cp.TAN[:, 3]]).astype(np.float32)
            if bind_attach:
                joints = np.zeros((nv, 4), dtype=np.uint16)
                joints[:, 0] = np.uint16(bone_idx)
                weights = np.zeros((nv, 4), dtype=np.float32)
                weights[:, 0] = 1.0
                cp.JOINTS = joints
                cp.WEIGHTS = weights
            else:
                cp.JOINTS = None
                cp.WEIGHTS = None
        out_scene.parts.append(cp)

    return out_scene


# ============================================================================
# Procedural Looping glTF 2.0 Animation Clips
# ============================================================================
def _make_euler_rot_track(
    skeleton: SkeletonData,
    joint_name: str,
    times: np.ndarray,
    euler_fn: Any,
) -> Optional[AnimationTrack]:
    try:
        j_idx = skeleton.joint_index(joint_name)
    except KeyError:
        return None
    rest_q = skeleton.joints[j_idx].rotation
    vals = np.empty((len(times), 4), dtype=np.float32)
    prev_q: Optional[np.ndarray] = None
    for k, t in enumerate(times):
        rx, ry, rz = euler_fn(float(t))
        q = np.array(quat_mul(rest_q, euler_xyz_to_quat(rx, ry, rz)), dtype=np.float64)
        if prev_q is not None and float(np.dot(prev_q, q)) < 0.0:
            q = -q
        prev_q = q
        vals[k] = q.astype(np.float32)
    return AnimationTrack(joint_index=j_idx, path="rotation", times=times.copy(), values=vals)


def _make_trans_track(
    skeleton: SkeletonData,
    joint_name: str,
    times: np.ndarray,
    offset_fn: Any,
) -> Optional[AnimationTrack]:
    try:
        j_idx = skeleton.joint_index(joint_name)
    except KeyError:
        return None
    base_t = np.array(skeleton.joints[j_idx].translation, dtype=np.float64)
    vals = np.empty((len(times), 3), dtype=np.float32)
    for k, t in enumerate(times):
        dx, dy, dz = offset_fn(float(t))
        vals[k] = (base_t + np.array([dx, dy, dz], dtype=np.float64)).astype(np.float32)
    return AnimationTrack(joint_index=j_idx, path="translation", times=times.copy(), values=vals)


def build_animation_clip(
    skeleton: SkeletonData,
    name: str = "idle_breathe",
    duration: float = 3.0,
    fps: int = 24,
) -> AnimationClip:
    """Build a smooth, seamlessly looping glTF 2.0 AnimationClip for `skeleton`.

    Supported animation names:
    - `idle_breathe`: gentle breathing, shoulder rise, gaze sway, and relaxed arms.
    - `hero_turn`: confident heroic combat stance sway + sword guard flourish loop.
    - `walk_cycle`: smooth looping bipedal walk cycle with pelvis bob and counter-twist.
    """
    dur = max(float(duration), 0.25)
    n_frames = max(int(round(dur * max(int(fps), 4))), 8)
    times = np.linspace(0.0, dur, n_frames + 1, dtype=np.float32)
    omega = 2.0 * math.pi / dur

    key = name.strip().lower()
    tracks: List[AnimationTrack] = []

    def _add(tr: Optional[AnimationTrack]) -> None:
        if tr is not None:
            tracks.append(tr)

    if key == "idle_breathe":
        base = POSE_PRESETS["hero_idle"]

        def _b(j: str) -> Tuple[float, float, float]:
            return base.get(j, (0.0, 0.0, 0.0))

        _add(_make_euler_rot_track(skeleton, "pelvis", times, lambda t: (
            _b("pelvis")[0],
            _b("pelvis")[1] + 1.5 * math.sin(omega * t),
            _b("pelvis")[2] + 0.8 * math.cos(omega * t),
        )))
        _add(_make_euler_rot_track(skeleton, "spine", times, lambda t: (
            _b("spine")[0] + 1.4 * math.sin(omega * t),
            _b("spine")[1],
            _b("spine")[2],
        )))
        _add(_make_euler_rot_track(skeleton, "chest", times, lambda t: (
            _b("chest")[0] - 2.6 * math.sin(omega * t),
            _b("chest")[1] + 1.2 * math.sin(omega * t),
            _b("chest")[2],
        )))
        _add(_make_euler_rot_track(skeleton, "neck", times, lambda t: (
            _b("neck")[0] + 1.2 * math.sin(omega * t),
            _b("neck")[1] - 1.5 * math.sin(omega * t),
            _b("neck")[2],
        )))
        _add(_make_euler_rot_track(skeleton, "head", times, lambda t: (
            _b("head")[0] + 1.5 * math.sin(omega * t - 0.3),
            _b("head")[1] + 4.0 * math.sin(omega * t),
            _b("head")[2] + 1.5 * math.cos(omega * t),
        )))
        _add(_make_euler_rot_track(skeleton, "shoulder_l", times, lambda t: (
            _b("shoulder_l")[0],
            _b("shoulder_l")[1],
            _b("shoulder_l")[2] + 2.2 * math.sin(omega * t),
        )))
        _add(_make_euler_rot_track(skeleton, "shoulder_r", times, lambda t: (
            _b("shoulder_r")[0],
            _b("shoulder_r")[1],
            _b("shoulder_r")[2] - 2.2 * math.sin(omega * t),
        )))
        _add(_make_euler_rot_track(skeleton, "upper_arm_l", times, lambda t: (
            _b("upper_arm_l")[0] + 2.0 * math.sin(omega * t),
            _b("upper_arm_l")[1],
            _b("upper_arm_l")[2] + 1.8 * math.sin(omega * t),
        )))
        _add(_make_euler_rot_track(skeleton, "forearm_l", times, lambda t: (
            _b("forearm_l")[0] - 3.0 * math.sin(omega * t),
            _b("forearm_l")[1],
            _b("forearm_l")[2],
        )))
        _add(_make_euler_rot_track(skeleton, "upper_arm_r", times, lambda t: (
            _b("upper_arm_r")[0] - 2.0 * math.sin(omega * t),
            _b("upper_arm_r")[1],
            _b("upper_arm_r")[2] - 1.8 * math.sin(omega * t),
        )))
        _add(_make_euler_rot_track(skeleton, "forearm_r", times, lambda t: (
            _b("forearm_r")[0] - 3.0 * math.sin(omega * t),
            _b("forearm_r")[1],
            _b("forearm_r")[2],
        )))
        _add(_make_euler_rot_track(skeleton, "cape_root", times, lambda t: (
            _b("cape_root")[0] + 3.5 * math.sin(omega * t - 0.6),
            2.0 * math.cos(omega * t),
            0.0,
        )))

    elif key == "hero_turn":
        base = POSE_PRESETS["sword_ready"]

        def _s(j: str) -> Tuple[float, float, float]:
            return base.get(j, (0.0, 0.0, 0.0))

        _add(_make_euler_rot_track(skeleton, "pelvis", times, lambda t: (
            _s("pelvis")[0] + 1.5 * math.sin(omega * t),
            _s("pelvis")[1] + 10.0 * math.sin(omega * t),
            _s("pelvis")[2] + 1.5 * math.cos(omega * t),
        )))
        _add(_make_euler_rot_track(skeleton, "spine", times, lambda t: (
            _s("spine")[0] + 2.0 * math.sin(2.0 * omega * t),
            _s("spine")[1] + 6.0 * math.sin(omega * t),
            _s("spine")[2],
        )))
        _add(_make_euler_rot_track(skeleton, "chest", times, lambda t: (
            _s("chest")[0] - 3.0 * math.sin(omega * t),
            _s("chest")[1] + 6.0 * math.sin(omega * t),
            _s("chest")[2],
        )))
        _add(_make_euler_rot_track(skeleton, "neck", times, lambda t: (
            _s("neck")[0],
            _s("neck")[1] - 8.0 * math.sin(omega * t),
            _s("neck")[2],
        )))
        _add(_make_euler_rot_track(skeleton, "head", times, lambda t: (
            _s("head")[0] + 2.0 * math.sin(omega * t),
            _s("head")[1] - 12.0 * math.sin(omega * t),
            _s("head")[2] + 2.5 * math.cos(omega * t),
        )))
        _add(_make_euler_rot_track(skeleton, "upper_arm_r", times, lambda t: (
            _s("upper_arm_r")[0] - 12.0 * math.sin(omega * t),
            _s("upper_arm_r")[1] + 10.0 * math.cos(omega * t),
            _s("upper_arm_r")[2] - 6.0 * math.sin(omega * t),
        )))
        _add(_make_euler_rot_track(skeleton, "forearm_r", times, lambda t: (
            _s("forearm_r")[0] - 10.0 * math.sin(omega * t - 0.4),
            _s("forearm_r")[1],
            _s("forearm_r")[2] + 5.0 * math.cos(omega * t),
        )))
        _add(_make_euler_rot_track(skeleton, "hand_r", times, lambda t: (
            _s("hand_r")[0] + 8.0 * math.sin(omega * t),
            0.0,
            _s("hand_r")[2] + 10.0 * math.cos(omega * t),
        )))
        _add(_make_euler_rot_track(skeleton, "upper_arm_l", times, lambda t: (
            _s("upper_arm_l")[0] + 8.0 * math.sin(omega * t),
            _s("upper_arm_l")[1],
            _s("upper_arm_l")[2] + 6.0 * math.cos(omega * t),
        )))
        _add(_make_euler_rot_track(skeleton, "forearm_l", times, lambda t: (
            _s("forearm_l")[0] - 6.0 * math.sin(omega * t),
            _s("forearm_l")[1],
            _s("forearm_l")[2],
        )))
        for leg_j in ("thigh_l", "shin_l", "foot_l", "thigh_r", "shin_r", "foot_r"):
            base_leg = _s(leg_j)
            _add(_make_euler_rot_track(skeleton, leg_j, times, lambda t, bl=base_leg: bl))
        _add(_make_euler_rot_track(skeleton, "cape_root", times, lambda t: (
            _s("cape_root")[0] + 6.0 * math.sin(omega * t - 0.5),
            _s("cape_root")[1] - 10.0 * math.cos(omega * t),
            4.0 * math.sin(omega * t),
        )))

    elif key == "walk_cycle":
        # Two steps per cycle (0..2*pi): left leg forward at phi=pi/2, right leg forward at phi=3*pi/2
        pelvis_y = skeleton.joints[0].world_head[1] if skeleton.joints else 0.945
        bob_amp = 0.022 * max(pelvis_y / 0.945, 0.3)

        _add(_make_trans_track(skeleton, "pelvis", times, lambda t: (
            0.012 * math.sin(omega * t),
            bob_amp * (math.cos(2.0 * omega * t) - 1.0) * 0.5,
            0.0,
        )))
        _add(_make_euler_rot_track(skeleton, "pelvis", times, lambda t: (
            3.0,
            6.5 * math.sin(omega * t),
            3.0 * math.sin(omega * t),
        )))
        _add(_make_euler_rot_track(skeleton, "spine", times, lambda t: (
            2.0,
            -5.0 * math.sin(omega * t),
            -2.0 * math.sin(omega * t),
        )))
        _add(_make_euler_rot_track(skeleton, "chest", times, lambda t: (
            -2.0,
            -6.0 * math.sin(omega * t),
            -1.0 * math.sin(omega * t),
        )))
        _add(_make_euler_rot_track(skeleton, "neck", times, lambda t: (
            1.0,
            2.5 * math.sin(omega * t),
            0.0,
        )))
        _add(_make_euler_rot_track(skeleton, "head", times, lambda t: (
            1.0 + 1.5 * math.cos(2.0 * omega * t),
            2.5 * math.sin(omega * t),
            0.0,
        )))

        # Legs: -rx swings thigh FORWARD (+Z); +rx bends knee BACKWARD (-Z)
        def _thigh_rx(phase: float) -> float:
            return -26.0 * math.sin(phase)

        def _shin_rx(phase: float) -> float:
            # Peak knee flexion during swing-through (~46 deg), slight cushion on stance (~8 deg)
            swing = max(0.0, -math.cos(phase))
            stance = max(0.0, math.cos(phase))
            return 8.0 + 40.0 * (swing ** 1.3) + 6.0 * stance

        def _foot_rx(phase: float) -> float:
            return 14.0 * math.cos(phase + 0.5)

        _add(_make_euler_rot_track(skeleton, "thigh_l", times, lambda t: (_thigh_rx(omega * t), 0.0, 2.0)))
        _add(_make_euler_rot_track(skeleton, "shin_l", times, lambda t: (_shin_rx(omega * t), 0.0, 0.0)))
        _add(_make_euler_rot_track(skeleton, "foot_l", times, lambda t: (_foot_rx(omega * t), 0.0, 0.0)))

        _add(_make_euler_rot_track(skeleton, "thigh_r", times, lambda t: (_thigh_rx(omega * t + math.pi), 0.0, -2.0)))
        _add(_make_euler_rot_track(skeleton, "shin_r", times, lambda t: (_shin_rx(omega * t + math.pi), 0.0, 0.0)))
        _add(_make_euler_rot_track(skeleton, "foot_r", times, lambda t: (_foot_rx(omega * t + math.pi), 0.0, 0.0)))

        # Arms swing opposite to ipsilateral legs
        _add(_make_euler_rot_track(skeleton, "upper_arm_l", times, lambda t: (
            20.0 * math.sin(omega * t),
            0.0,
            4.0,
        )))
        _add(_make_euler_rot_track(skeleton, "forearm_l", times, lambda t: (
            -18.0 - 12.0 * max(0.0, -math.sin(omega * t)),
            0.0,
            -3.0,
        )))
        _add(_make_euler_rot_track(skeleton, "upper_arm_r", times, lambda t: (
            -20.0 * math.sin(omega * t),
            0.0,
            -4.0,
        )))
        _add(_make_euler_rot_track(skeleton, "forearm_r", times, lambda t: (
            -18.0 - 12.0 * max(0.0, math.sin(omega * t)),
            0.0,
            3.0,
        )))
        _add(_make_euler_rot_track(skeleton, "cape_root", times, lambda t: (
            12.0 + 4.5 * math.cos(2.0 * omega * t),
            -4.0 * math.sin(omega * t),
            2.5 * math.sin(omega * t),
        )))
    else:
        raise ValueError(
            f"Unknown animation clip '{name}'. Available: idle_breathe, hero_turn, walk_cycle"
        )

    return AnimationClip(name=key, tracks=tracks)


__all__ = [
    "BONE_NAMES",
    "PART_KIND_MAP",
    "POSE_PRESETS",
    "CBoneDef",
    "infer_part_kind",
    "quat_normalize",
    "euler_xyz_to_quat",
    "quat_mul",
    "quat_slerp",
    "quat_to_mat4",
    "resolve_pose",
    "infer_rig_profile_from_scene",
    "build_skeleton_from_rig_profile",
    "compute_world_bone_matrices",
    "auto_rig_scene",
    "skin_part",
    "pose_scene",
    "attach_prop_to_bone",
    "build_animation_clip",
]
