"""XPBD Cloth & Hair Physics Simulation SDK for Banana2Mesh.

Provides ergonomic Python material presets, bind-space anatomical pin-weight
computation (scalp/bangs, cape collar, bodice, skirt waistband), posed tapered
body-capsule collision generation, a leak-safe `XpbdClothSolver` context manager
wrapping the C++20 `b2m_xpbd_*` C11 ABI, single-shot cloth/hair draping
(`simulate_scene_physics`), and frame-accurate animated simulation sequences
(`simulate_scene_sequence`).
"""
from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from banana2mesh.mesh_toolkit.glb_io import (
    AnimationClip,
    MeshPart,
    SceneModel,
    SkeletonData,
    recompute_normals_and_tangents,
)
from banana2mesh.native import load_native_core
from banana2mesh.rig import (
    auto_rig_scene,
    build_animation_clip,
    compute_world_bone_matrices,
    pose_scene,
    quat_slerp,
    skin_part,
)


# ============================================================================
# C11 ABI Structs & Binding Configuration
# ============================================================================
class CCapsule(ctypes.Structure):
    """ctypes mirror of C11 `B2mCapsule`."""

    _fields_ = [
        ("p0", ctypes.c_float * 3),
        ("p1", ctypes.c_float * 3),
        ("r0", ctypes.c_float),
        ("r1", ctypes.c_float),
    ]


class CXpbdConfig(ctypes.Structure):
    """ctypes mirror of C11 `B2mXpbdConfig`."""

    _fields_ = [
        ("gravity", ctypes.c_float * 3),
        ("wind", ctypes.c_float * 3),
        ("wind_turbulence", ctypes.c_float),
        ("drag", ctypes.c_float),
        ("damping", ctypes.c_float),
        ("stretch_compliance", ctypes.c_float),
        ("bend_compliance", ctypes.c_float),
        ("tether_stiffness", ctypes.c_float),
        ("collision_margin", ctypes.c_float),
        ("friction", ctypes.c_float),
        ("floor_y", ctypes.c_float),
        ("substeps", ctypes.c_int32),
        ("constraint_iters", ctypes.c_int32),
    ]


_CONFIGURED_XPBD_LIBS: set[int] = set()


def _get_xpbd_lib(lib_path: Optional[Union[Path, str]] = None) -> ctypes.CDLL:
    """Load `banana2mesh_core` and bind all `b2m_xpbd_*` symbols."""
    lib = load_native_core(explicit=lib_path)
    lib_id = id(lib)
    if lib_id in _CONFIGURED_XPBD_LIBS:
        return lib

    vp = ctypes.c_void_p
    f_ptr = ctypes.POINTER(ctypes.c_float)
    u32_ptr = ctypes.POINTER(ctypes.c_uint32)
    cfg_ptr = ctypes.POINTER(CXpbdConfig)
    cap_ptr = ctypes.POINTER(CCapsule)

    lib.b2m_phys_last_error.argtypes = []
    lib.b2m_phys_last_error.restype = ctypes.c_char_p

    lib.b2m_xpbd_create.argtypes = [
        f_ptr,          # rest_pos
        ctypes.c_int32, # n_verts
        u32_ptr,        # tris
        ctypes.c_int32, # n_tris
        f_ptr,          # pin_weights (nullable)
        cfg_ptr,        # cfg
    ]
    lib.b2m_xpbd_create.restype = vp

    lib.b2m_xpbd_destroy.argtypes = [vp]
    lib.b2m_xpbd_destroy.restype = None

    lib.b2m_xpbd_set_config.argtypes = [vp, cfg_ptr]
    lib.b2m_xpbd_set_config.restype = ctypes.c_int32

    lib.b2m_xpbd_set_capsules.argtypes = [vp, cap_ptr, ctypes.c_int32]
    lib.b2m_xpbd_set_capsules.restype = ctypes.c_int32

    lib.b2m_xpbd_set_targets.argtypes = [vp, f_ptr, ctypes.c_int32]
    lib.b2m_xpbd_set_targets.restype = ctypes.c_int32

    lib.b2m_xpbd_step.argtypes = [vp, ctypes.c_float, ctypes.c_int32]
    lib.b2m_xpbd_step.restype = ctypes.c_int32

    lib.b2m_xpbd_get_positions.argtypes = [vp, f_ptr, ctypes.c_int32]
    lib.b2m_xpbd_get_positions.restype = ctypes.c_int32

    lib.b2m_phys_resolve_penetration.argtypes = [
        f_ptr,          # in_pos
        ctypes.c_int32, # n_verts
        u32_ptr,        # tris
        ctypes.c_int32, # n_tris
        cap_ptr,        # capsules
        ctypes.c_int32, # n_capsules
        f_ptr,          # pin_weights (nullable)
        ctypes.c_float, # clearance
        ctypes.c_int32, # relax_iters
        ctypes.c_float, # stiffness
        f_ptr,          # out_pos
    ]
    lib.b2m_phys_resolve_penetration.restype = ctypes.c_int32

    _CONFIGURED_XPBD_LIBS.add(lib_id)
    return lib


def _raise_xpbd_error(lib: ctypes.CDLL, context: str, rc: int = -1) -> None:
    raw = lib.b2m_phys_last_error()
    msg = raw.decode("utf-8", errors="replace") if raw else "unknown native XPBD error"
    raise RuntimeError(f"{context} failed (rc={rc}): {msg}")


# ============================================================================
# Material Presets
# ============================================================================
@dataclass(frozen=True)
class MaterialPreset:
    """Physical material parameters for XPBD cloth and hair simulation."""

    name: str
    stretch_compliance: float
    bend_compliance: float
    drag: float
    tether_stiffness: float
    wind_turbulence: float
    damping: float
    collision_margin: float = 0.010
    friction: float = 0.28
    substeps: int = 8
    constraint_iters: int = 4

    def to_c_config(
        self,
        *,
        gravity: Tuple[float, float, float] = (0.0, -9.81, 0.0),
        wind: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        floor_y: float = 0.0,
    ) -> CXpbdConfig:
        cfg = CXpbdConfig()
        cfg.gravity[0] = float(gravity[0])
        cfg.gravity[1] = float(gravity[1])
        cfg.gravity[2] = float(gravity[2])
        cfg.wind[0] = float(wind[0])
        cfg.wind[1] = float(wind[1])
        cfg.wind[2] = float(wind[2])
        cfg.wind_turbulence = float(self.wind_turbulence)
        cfg.drag = float(self.drag)
        cfg.damping = float(self.damping)
        cfg.stretch_compliance = float(self.stretch_compliance)
        cfg.bend_compliance = float(self.bend_compliance)
        cfg.tether_stiffness = float(self.tether_stiffness)
        cfg.collision_margin = float(self.collision_margin)
        cfg.friction = float(self.friction)
        cfg.floor_y = float(floor_y)
        cfg.substeps = int(self.substeps)
        cfg.constraint_iters = int(self.constraint_iters)
        return cfg


MATERIAL_PRESETS: Dict[str, MaterialPreset] = {
    "silk_cape": MaterialPreset(
        name="silk_cape",
        stretch_compliance=1e-5,
        bend_compliance=2.5e-3,
        drag=1.6,
        tether_stiffness=0.0,
        wind_turbulence=0.9,
        damping=0.035,
        collision_margin=0.010,
        friction=0.22,
        substeps=8,
        constraint_iters=4,
    ),
    "heavy_cloak": MaterialPreset(
        name="heavy_cloak",
        stretch_compliance=5e-6,
        bend_compliance=8e-4,
        drag=1.0,
        tether_stiffness=0.0,
        wind_turbulence=0.6,
        damping=0.045,
        collision_margin=0.012,
        friction=0.35,
        substeps=8,
        constraint_iters=4,
    ),
    "pleated_skirt": MaterialPreset(
        name="pleated_skirt",
        stretch_compliance=1e-5,
        bend_compliance=1.2e-3,
        drag=1.1,
        tether_stiffness=0.08,
        wind_turbulence=0.5,
        damping=0.05,
        collision_margin=0.012,
        friction=0.30,
        substeps=8,
        constraint_iters=4,
    ),
    "anime_hair": MaterialPreset(
        name="anime_hair",
        stretch_compliance=1e-5,
        bend_compliance=3e-3,
        drag=1.35,
        tether_stiffness=0.14,
        wind_turbulence=0.75,
        damping=0.055,
        collision_margin=0.010,
        friction=0.25,
        substeps=8,
        constraint_iters=4,
    ),
    "ribbon": MaterialPreset(
        name="ribbon",
        stretch_compliance=2e-5,
        bend_compliance=6e-3,
        drag=2.2,
        tether_stiffness=0.02,
        wind_turbulence=1.2,
        damping=0.025,
        collision_margin=0.008,
        friction=0.20,
        substeps=8,
        constraint_iters=4,
    ),
    "leather_strap": MaterialPreset(
        name="leather_strap",
        stretch_compliance=1e-6,
        bend_compliance=2e-4,
        drag=0.4,
        tether_stiffness=0.25,
        wind_turbulence=0.2,
        damping=0.08,
        collision_margin=0.010,
        friction=0.45,
        substeps=8,
        constraint_iters=4,
    ),
}


def resolve_material_preset(preset: Union[str, MaterialPreset]) -> MaterialPreset:
    if isinstance(preset, MaterialPreset):
        return preset
    key = preset.strip().lower()
    if key not in MATERIAL_PRESETS:
        avail = ", ".join(sorted(MATERIAL_PRESETS.keys()))
        raise ValueError(f"Unknown material preset '{preset}'. Available: {avail}")
    return MATERIAL_PRESETS[key]


# ============================================================================
# Anatomical Pin Weight Computation (Bind Space)
# ============================================================================
def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    denom = float(edge1 - edge0)
    if abs(denom) < 1e-8:
        return (x >= edge1).astype(np.float32)
    t = np.clip((x - edge0) / denom, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _skeleton_landmarks(skeleton: SkeletonData) -> Dict[str, Any]:
    by_name = {j.name: j for j in skeleton.joints}

    def _head(name: str, fb: Tuple[float, float, float]) -> np.ndarray:
        if name in by_name:
            return np.array(by_name[name].world_head, dtype=np.float64)
        return np.array(fb, dtype=np.float64)

    def _tail(name: str, fb: Tuple[float, float, float]) -> np.ndarray:
        if name in by_name:
            return np.array(by_name[name].world_tail, dtype=np.float64)
        return np.array(fb, dtype=np.float64)

    pelvis = _head("pelvis", (0.0, 0.945, 0.0))
    neck = _head("neck", (0.0, 1.467, 0.0))
    head_base = _head("head", (0.0, 1.542, 0.0))
    head_top = _tail("head", (0.0, 1.86, 0.0))
    head_center = 0.5 * (head_base + head_top)

    sh_l = _head("upper_arm_l", (0.134, 1.387, 0.0))
    sh_r = _head("upper_arm_r", (-0.134, 1.387, 0.0))
    shoulder_y = 0.5 * (sh_l[1] + sh_r[1])

    knee_l = _head("shin_l", (0.078, 0.505, 0.0))
    knee_r = _head("shin_r", (-0.078, 0.505, 0.0))
    knee_y = 0.5 * (knee_l[1] + knee_r[1])

    foot_l_tail = _tail("foot_l", (0.078, 0.05, 0.13))
    floor_est = max(0.0, float(foot_l_tail[1]) - 0.05)
    height = max(float(head_top[1]) - floor_est, 0.5)
    scale = max(height / 1.86, 0.25)

    return {
        "pelvis": pelvis,
        "neck": neck,
        "head_base": head_base,
        "head_top": head_top,
        "head_center": head_center,
        "shoulder_y": float(shoulder_y),
        "knee_y": float(knee_y),
        "height": float(height),
        "scale": float(scale),
    }


def compute_pin_weights(
    part: MeshPart,
    skeleton: SkeletonData,
    part_kind: str = "outfit",
) -> np.ndarray:
    """Compute per-vertex XPBD pin weights in `[0.0, 1.0]` (1.0 = pinned, 0.0 = free).

    Should be evaluated on bind-pose geometry so anatomical masks (scalp crown,
    bangs, cape shoulder clasp, bodice, skirt waistband) remain pose-invariant.
    """
    V = np.asarray(part.V, dtype=np.float64)
    nv = len(V)
    if nv == 0:
        return np.zeros(0, dtype=np.float32)

    lm = _skeleton_landmarks(skeleton)
    s = float(lm["scale"])
    kind = (part_kind or part.name or "outfit").strip().lower()

    if kind == "hair" or "hair" in kind:
        hc = lm["head_center"]
        hb = lm["head_base"]
        nk = lm["neck"]
        dx = V[:, 0] - hc[0]
        dz = V[:, 2] - hc[2]
        r_xz = np.sqrt(dx * dx + dz * dz)
        y = V[:, 1]

        # Rear braid / ponytail / lower hair unlocks smoothly below head base
        y_cut_back = hb[1] + 0.02 * s
        pin = _smoothstep(y_cut_back - 0.16 * s, y_cut_back, y)

        # Keep entire scalp dome rock-solid on the cranium
        scalp = (y >= hb[1]) & (r_xz <= 0.125 * s)
        # Keep frontal bangs & upper cheek-framing strands anchored so wind never covers eyes/face
        front_upper = (dz >= -0.025 * s) & (y >= nk[1] + 0.04 * s)
        # Lower tips of long side-locks below neck/chin ramp smoothly to sway gently
        front_lower = (dz >= -0.025 * s) & (y < nk[1] + 0.04 * s)
        side_pin = 0.25 + 0.75 * _smoothstep(nk[1] - 0.14 * s, nk[1] + 0.04 * s, y)
        pin = np.where(front_lower, np.maximum(pin, side_pin), pin)
        pin = np.where(scalp | front_upper, 1.0, pin)

        # Allow elevated rear ponytail tail tips extending far behind skull to sway slightly
        outer_back = (y >= hb[1]) & (r_xz > 0.125 * s) & (dz < -0.025 * s)
        if np.any(outer_back):
            back_pin = 1.0 - 0.75 * _smoothstep(0.125 * s, 0.22 * s, r_xz)
            pin = np.where(outer_back, np.minimum(pin, back_pin), pin)

        return np.clip(pin, 0.0, 1.0).astype(np.float32)

    if kind in ("outfit", "cloth", "cape", "skirt") or any(
        tok in kind for tok in ("outfit", "cloth", "cape", "skirt", "dress", "coat", "cloak")
    ):
        pelvis = lm["pelvis"]
        shoulder_y = float(lm["shoulder_y"])
        knee_y = float(lm["knee_y"])
        y = V[:, 1]
        z_rel = V[:, 2] - pelvis[2]

        if kind == "cape":
            # Pure cape mesh: pin collar/shoulder line, ramp free over 0.14m below
            y_attach = shoulder_y - 0.06 * s
            pin = _smoothstep(y_attach - 0.14 * s, y_attach, y)
            return np.clip(pin, 0.0, 1.0).astype(np.float32)

        if kind == "skirt":
            y_waist = pelvis[1] + 0.02 * s
            ramp_len = max(0.16 * s, 0.45 * (pelvis[1] - knee_y))
            pin = _smoothstep(y_waist - ramp_len, y_waist, y)
            return np.clip(pin, 0.0, 1.0).astype(np.float32)

        # Combined outfit (bodice + pleated skirt + rear cape):
        pin = np.ones(nv, dtype=np.float32)

        # 1. Rear cape region: behind back (z < -0.06) and below shoulder crest
        is_cape = ((z_rel < -0.06 * s) & (y < shoulder_y - 0.03 * s)) | (z_rel < -0.125 * s)
        y_cape_top = shoulder_y - 0.06 * s
        cape_pin = _smoothstep(y_cape_top - 0.14 * s, y_cape_top, y)

        # 2. Skirt / lower coat hem region (below pelvis+0.02, non-cape)
        is_skirt = (~is_cape) & (y < pelvis[1] + 0.02 * s)
        y_waist_hi = pelvis[1] + 0.02 * s
        skirt_ramp = max(0.18 * s, 0.50 * (pelvis[1] - knee_y))
        skirt_pin = _smoothstep(y_waist_hi - skirt_ramp, y_waist_hi, y)

        # 3. Bodice (y >= pelvis_y + 0.03 and z >= -0.07) stays pinned at 1.0
        pin = np.where(is_skirt, skirt_pin, pin)
        pin = np.where(is_cape, cape_pin, pin)
        is_bodice = (y >= pelvis[1] + 0.03 * s) & (z_rel >= -0.06 * s)
        pin = np.where(is_bodice, 1.0, pin)

        return np.clip(pin, 0.0, 1.0).astype(np.float32)

    # Rigid parts (body, head, outfit_metal, wings, etc.)
    return np.ones(nv, dtype=np.float32)


# ============================================================================
# Posed Anatomical Body Collision Capsules
# ============================================================================
def build_body_capsules(
    skeleton: SkeletonData,
    bone_world_mats: np.ndarray,
    extra_margin: float = 0.012,
    *,
    tight: bool = False,
) -> List[CCapsule]:
    """Convert posed skeleton segments into world-space tapered `CCapsule` colliders.

    When `tight=True`, uses snug anatomical limb/torso radii calibrated for posed garment
    anti-penetration so fitted bodices, corsets, and bracers never inflate artificially.
    """
    lm = _skeleton_landmarks(skeleton)
    s = float(lm["scale"])
    m = float(extra_margin)
    n_joints = len(skeleton.joints)
    W = np.asarray(bone_world_mats, dtype=np.float64).reshape(n_joints, 4, 4)
    ibm = np.asarray(skeleton.inverse_bind_matrices, dtype=np.float64).reshape(n_joints, 4, 4)

    by_name = {j.name: i for i, j in enumerate(skeleton.joints)}

    def _posed_segment(j_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        jd = skeleton.joints[j_idx]
        S = W[j_idx] @ ibm[j_idx]
        h4 = np.array([jd.world_head[0], jd.world_head[1], jd.world_head[2], 1.0], dtype=np.float64)
        t4 = np.array([jd.world_tail[0], jd.world_tail[1], jd.world_tail[2], 1.0], dtype=np.float64)
        return (S @ h4)[:3], (S @ t4)[:3]

    # (bone_name, r0_base, r1_base, frac_start, frac_end)
    if tight:
        capsule_specs: List[Tuple[str, float, float, float, float]] = [
            ("pelvis",      0.098, 0.088, 0.00, 1.00),
            ("spine",       0.086, 0.092, 0.00, 1.00),
            ("chest",       0.094, 0.056, 0.00, 0.92),
            ("neck",        0.044, 0.042, 0.00, 1.00),
            ("head",        0.092, 0.088, 0.30, 0.72),
            ("shoulder_l",  0.042, 0.038, 0.00, 1.00),
            ("shoulder_r",  0.042, 0.038, 0.00, 1.00),
            ("upper_arm_l", 0.036, 0.031, 0.05, 0.95),
            ("upper_arm_r", 0.036, 0.031, 0.05, 0.95),
            ("forearm_l",   0.030, 0.023, 0.05, 0.95),
            ("forearm_r",   0.030, 0.023, 0.05, 0.95),
            ("hand_l",      0.022, 0.018, 0.05, 0.90),
            ("hand_r",      0.022, 0.018, 0.05, 0.90),
            ("thigh_l",     0.068, 0.048, 0.04, 0.98),
            ("thigh_r",     0.068, 0.048, 0.04, 0.98),
            ("shin_l",      0.046, 0.032, 0.04, 0.96),
            ("shin_r",      0.046, 0.032, 0.04, 0.96),
            ("foot_l",      0.034, 0.028, 0.00, 1.00),
            ("foot_r",      0.034, 0.028, 0.00, 1.00),
        ]
    else:
        capsule_specs = [
            ("pelvis",      0.146, 0.118, 0.00, 1.00),
            ("spine",       0.116, 0.132, 0.00, 1.00),
            ("chest",       0.126, 0.068, 0.00, 0.95),
            ("neck",        0.054, 0.052, 0.00, 1.00),
            ("head",        0.106, 0.100, 0.30, 0.72),
            ("shoulder_l",  0.058, 0.052, 0.00, 1.00),
            ("shoulder_r",  0.058, 0.052, 0.00, 1.00),
            ("upper_arm_l", 0.048, 0.040, 0.00, 1.00),
            ("upper_arm_r", 0.048, 0.040, 0.00, 1.00),
            ("forearm_l",   0.039, 0.030, 0.00, 1.00),
            ("forearm_r",   0.039, 0.030, 0.00, 1.00),
            ("hand_l",      0.032, 0.028, 0.00, 1.00),
            ("hand_r",      0.032, 0.028, 0.00, 1.00),
            ("thigh_l",     0.084, 0.056, 0.00, 1.00),
            ("thigh_r",     0.084, 0.056, 0.00, 1.00),
            ("shin_l",      0.054, 0.038, 0.00, 1.00),
            ("shin_r",      0.054, 0.038, 0.00, 1.00),
            ("foot_l",      0.042, 0.036, 0.00, 1.00),
            ("foot_r",      0.042, 0.036, 0.00, 1.00),
        ]

    capsules: List[CCapsule] = []
    for bname, r0_b, r1_b, f0, f1 in capsule_specs:
        if bname not in by_name:
            continue
        p0_raw, p1_raw = _posed_segment(by_name[bname])
        p0 = p0_raw + f0 * (p1_raw - p0_raw)
        p1 = p0_raw + f1 * (p1_raw - p0_raw)
        cap = CCapsule()
        cap.p0[0], cap.p0[1], cap.p0[2] = float(p0[0]), float(p0[1]), float(p0[2])
        cap.p1[0], cap.p1[1], cap.p1[2] = float(p1[0]), float(p1[1]), float(p1[2])
        cap.r0 = float(r0_b * s + m)
        cap.r1 = float(r1_b * s + m)
        capsules.append(cap)

    return capsules


def make_capsule(
    p0: Sequence[float],
    p1: Sequence[float],
    r0: float,
    r1: Optional[float] = None,
) -> CCapsule:
    """Create a tapered `CCapsule` collider between world points `p0` and `p1`."""
    cap = CCapsule()
    cap.p0[0], cap.p0[1], cap.p0[2] = float(p0[0]), float(p0[1]), float(p0[2])
    cap.p1[0], cap.p1[1], cap.p1[2] = float(p1[0]), float(p1[1]), float(p1[2])
    cap.r0 = float(r0)
    cap.r1 = float(r0 if r1 is None else r1)
    return cap


def build_weapon_capsules(
    blade_base_world: Sequence[float],
    blade_tip_world: Sequence[float],
    *,
    hilt_end_world: Optional[Sequence[float]] = None,
    blade_radius: float = 0.022,
    hilt_radius: float = 0.024,
) -> List[CCapsule]:
    """Build tapered collision capsules for an equipped weapon (blade + optional hilt)
    so XPBD cloth/cape/skirt/hair deflect physically around the weapon during combat."""
    b0 = np.asarray(blade_base_world, dtype=np.float64).reshape(3)
    b1 = np.asarray(blade_tip_world, dtype=np.float64).reshape(3)
    caps: List[CCapsule] = []
    if float(np.linalg.norm(b1 - b0)) > 1e-3:
        caps.append(make_capsule(b0, b1, blade_radius, blade_radius * 0.72))
    if hilt_end_world is not None:
        h0 = np.asarray(hilt_end_world, dtype=np.float64).reshape(3)
        if float(np.linalg.norm(b0 - h0)) > 1e-3:
            caps.append(make_capsule(h0, b0, hilt_radius, hilt_radius * 1.15))
    return caps


def resolve_part_penetration(
    part: MeshPart,
    capsules: Sequence[CCapsule],
    *,
    clearance: float = 0.004,
    relax_iters: int = 6,
    stiffness: float = 0.35,
    pin_weights: Optional[np.ndarray] = None,
    lib_path: Optional[Union[Path, str]] = None,
) -> int:
    """Push any penetrating vertices of `part` cleanly outside `capsules` in-place (C++20, UV-seam safe).

    Returns the number of displaced canonical particles.
    """
    if len(part.V) == 0 or len(capsules) == 0:
        return 0
    lib = _get_xpbd_lib(lib_path=lib_path)
    in_pos = np.ascontiguousarray(part.V, dtype=np.float32).reshape(-1, 3)
    out_pos = np.empty_like(in_pos)
    tris = np.ascontiguousarray(part.F, dtype=np.uint32).reshape(-1, 3) if len(part.F) > 0 else np.zeros((0, 3), dtype=np.uint32)
    n_verts = int(len(in_pos))
    n_tris = int(len(tris))
    n_caps = len(capsules)

    f_ptr = ctypes.POINTER(ctypes.c_float)
    u32_ptr = ctypes.POINTER(ctypes.c_uint32)
    cap_arr = (CCapsule * n_caps)(*capsules)

    pins_ptr = f_ptr()
    pins_arr: Optional[np.ndarray] = None
    if pin_weights is not None:
        pins_arr = np.ascontiguousarray(pin_weights, dtype=np.float32).reshape(-1)
        if len(pins_arr) == n_verts:
            pins_ptr = pins_arr.ctypes.data_as(f_ptr)

    rc = int(
        lib.b2m_phys_resolve_penetration(
            in_pos.ctypes.data_as(f_ptr),
            ctypes.c_int32(n_verts),
            tris.ctypes.data_as(u32_ptr) if n_tris > 0 else u32_ptr(),
            ctypes.c_int32(n_tris),
            cap_arr,
            ctypes.c_int32(n_caps),
            pins_ptr,
            ctypes.c_float(float(clearance)),
            ctypes.c_int32(int(relax_iters)),
            ctypes.c_float(float(stiffness)),
            out_pos.ctypes.data_as(f_ptr),
        )
    )
    if rc < 0:
        _raise_xpbd_error(lib, "b2m_phys_resolve_penetration", rc)
    if rc > 0:
        part.V = out_pos
        recompute_normals_and_tangents(part, recompute_tangents=True)
    return rc


def resolve_scene_penetration(
    scene: SceneModel,
    skeleton: SkeletonData,
    bone_world_mats: np.ndarray,
    *,
    extra_capsules: Optional[Sequence[CCapsule]] = None,
    pin_weights_map: Optional[Mapping[str, np.ndarray]] = None,
    target_parts: Sequence[str] = ("outfit", "outfit_metal", "cape", "skirt"),
    capsule_margin: float = 0.004,
    clearance: float = 0.004,
    relax_iters: int = 6,
    stiffness: float = 0.35,
    lib_path: Optional[Union[Path, str]] = None,
) -> Dict[str, int]:
    """Run C++20 posed garment/armor anti-penetration against all posed body, hand & weapon capsules.

    Eliminates thigh/knee poke-through in lunges, wrist/forearm clipping into bracers,
    and weapon blades slicing through garments. Returns `{part_name: displaced_particles}`.
    """
    caps = build_body_capsules(skeleton, bone_world_mats, extra_margin=capsule_margin, tight=True)
    if extra_capsules:
        caps.extend(extra_capsules)

    displaced: Dict[str, int] = {}
    for part in scene.parts:
        if len(part.V) == 0:
            continue
        low = part.name.lower()
        if not any(tok in low for tok in target_parts):
            continue
        is_metal = "metal" in low or "armor" in low or "plate" in low
        part_clr = clearance * (0.65 if is_metal else 1.0)
        part_stiff = min(0.75, stiffness + 0.25) if is_metal else stiffness
        pw = pin_weights_map.get(part.name) if pin_weights_map is not None else None
        n_disp = resolve_part_penetration(
            part,
            caps,
            clearance=part_clr,
            relax_iters=relax_iters,
            stiffness=part_stiff,
            pin_weights=pw,
            lib_path=lib_path,
        )
        displaced[part.name] = n_disp
    return displaced


# ============================================================================
# XPBD Cloth/Hair Solver Context Manager
# ============================================================================
class XpbdClothSolver:
    """Managed wrapper around the C++20 XPBD cloth & hair physics engine."""

    def __init__(
        self,
        rest_pos: np.ndarray,
        tris: np.ndarray,
        pin_weights: Optional[np.ndarray] = None,
        config: Optional[Union[CXpbdConfig, MaterialPreset, str]] = None,
        *,
        gravity: Tuple[float, float, float] = (0.0, -9.81, 0.0),
        wind: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        floor_y: float = 0.0,
        lib_path: Optional[Union[Path, str]] = None,
    ) -> None:
        self._lib = _get_xpbd_lib(lib_path=lib_path)
        self._handle: Optional[ctypes.c_void_p] = None

        pos = np.ascontiguousarray(rest_pos, dtype=np.float32).reshape(-1, 3)
        f_arr = np.ascontiguousarray(tris, dtype=np.uint32).reshape(-1, 3)
        self._n_verts = int(len(pos))
        n_tris = int(len(f_arr))

        if isinstance(config, CXpbdConfig):
            c_cfg = config
        elif config is None:
            c_cfg = MATERIAL_PRESETS["silk_cape"].to_c_config(
                gravity=gravity, wind=wind, floor_y=floor_y
            )
        else:
            c_cfg = resolve_material_preset(config).to_c_config(
                gravity=gravity, wind=wind, floor_y=floor_y
            )

        f_ptr = ctypes.POINTER(ctypes.c_float)
        u32_ptr = ctypes.POINTER(ctypes.c_uint32)

        pins_ptr = f_ptr()
        pins_arr: Optional[np.ndarray] = None
        if pin_weights is not None:
            pins_arr = np.ascontiguousarray(pin_weights, dtype=np.float32).reshape(-1)
            if len(pins_arr) != self._n_verts:
                raise ValueError(
                    f"pin_weights length ({len(pins_arr)}) must match n_verts ({self._n_verts})"
                )
            pins_ptr = pins_arr.ctypes.data_as(f_ptr)

        h = self._lib.b2m_xpbd_create(
            pos.ctypes.data_as(f_ptr),
            ctypes.c_int32(self._n_verts),
            f_arr.ctypes.data_as(u32_ptr) if n_tris > 0 else u32_ptr(),
            ctypes.c_int32(n_tris),
            pins_ptr,
            ctypes.byref(c_cfg),
        )
        if not h:
            _raise_xpbd_error(self._lib, "b2m_xpbd_create")
        self._handle = ctypes.c_void_p(h)

    @property
    def n_verts(self) -> int:
        return self._n_verts

    def _require_open(self) -> ctypes.c_void_p:
        if self._handle is None:
            raise RuntimeError("XpbdClothSolver has already been closed.")
        return self._handle

    def set_config(self, config: CXpbdConfig) -> None:
        h = self._require_open()
        rc = self._lib.b2m_xpbd_set_config(h, ctypes.byref(config))
        if rc != 0:
            _raise_xpbd_error(self._lib, "b2m_xpbd_set_config", rc)

    def set_capsules(self, capsules: Sequence[CCapsule]) -> None:
        h = self._require_open()
        n_caps = len(capsules)
        if n_caps == 0:
            rc = self._lib.b2m_xpbd_set_capsules(h, ctypes.POINTER(CCapsule)(), ctypes.c_int32(0))
        else:
            arr = (CCapsule * n_caps)(*capsules)
            rc = self._lib.b2m_xpbd_set_capsules(h, arr, ctypes.c_int32(n_caps))
        if rc != 0:
            _raise_xpbd_error(self._lib, "b2m_xpbd_set_capsules", rc)

    def set_targets(self, target_pos: np.ndarray) -> None:
        h = self._require_open()
        arr = np.ascontiguousarray(target_pos, dtype=np.float32).reshape(-1, 3)
        if len(arr) != self._n_verts:
            raise ValueError(f"target_pos vertex count ({len(arr)}) != solver n_verts ({self._n_verts})")
        f_ptr = ctypes.POINTER(ctypes.c_float)
        rc = self._lib.b2m_xpbd_set_targets(h, arr.ctypes.data_as(f_ptr), ctypes.c_int32(self._n_verts))
        if rc != 0:
            _raise_xpbd_error(self._lib, "b2m_xpbd_set_targets", rc)

    def step(self, dt: float = 1.0 / 60.0, n_frames: int = 1) -> None:
        h = self._require_open()
        rc = self._lib.b2m_xpbd_step(h, ctypes.c_float(float(dt)), ctypes.c_int32(int(n_frames)))
        if rc != 0:
            _raise_xpbd_error(self._lib, "b2m_xpbd_step", rc)

    def get_positions(self) -> np.ndarray:
        h = self._require_open()
        out = np.empty((self._n_verts, 3), dtype=np.float32)
        f_ptr = ctypes.POINTER(ctypes.c_float)
        rc = self._lib.b2m_xpbd_get_positions(h, out.ctypes.data_as(f_ptr), ctypes.c_int32(self._n_verts))
        if rc != 0:
            _raise_xpbd_error(self._lib, "b2m_xpbd_get_positions", rc)
        return out

    def close(self) -> None:
        if self._handle is not None:
            self._lib.b2m_xpbd_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "XpbdClothSolver":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ============================================================================
# High-Level Scene Physics Simulation & Animated Sequence Generator
# ============================================================================
def _choose_part_preset(
    part_name: str,
    bind_part: MeshPart,
    skeleton: SkeletonData,
    hair_preset: MaterialPreset,
    cloth_preset: MaterialPreset,
    skirt_preset: MaterialPreset,
) -> MaterialPreset:
    low = part_name.lower()
    if "hair" in low:
        return hair_preset
    if "skirt" in low:
        return skirt_preset
    if "cape" in low or "cloak" in low:
        return cloth_preset
    # For combined "outfit": check whether a rear cape is present; if only a skirt, use skirt_preset
    if "outfit" in low and len(bind_part.V) > 0:
        lm = _skeleton_landmarks(skeleton)
        s = float(lm["scale"])
        z_rel = bind_part.V[:, 2] - lm["pelvis"][2]
        y = bind_part.V[:, 1]
        has_cape_verts = int(np.sum((z_rel < -0.10 * s) & (y < lm["shoulder_y"] - 0.12 * s))) > 40
        return cloth_preset if has_cape_verts else skirt_preset
    return cloth_preset


def _part_matches_sim_list(part_name: str, sim_parts: Sequence[str]) -> bool:
    low = part_name.strip().lower()
    for token in sim_parts:
        t = token.strip().lower()
        if not t:
            continue
        if t in ("*", "all") or low == t:
            return True
    return False


def simulate_scene_physics(
    scene: SceneModel,
    *,
    rig_profile: Optional[Mapping[str, Any]] = None,
    pose: Optional[Union[str, Mapping[str, Sequence[float]]]] = None,
    root_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    wind: Tuple[float, float, float] = (2.8, 0.3, 0.8),
    gravity: Tuple[float, float, float] = (0.0, -9.81, 0.0),
    steps: int = 75,
    dt: float = 1.0 / 60.0,
    hair_preset: Union[str, MaterialPreset] = "anime_hair",
    cloth_preset: Union[str, MaterialPreset] = "silk_cape",
    skirt_preset: Union[str, MaterialPreset] = "pleated_skirt",
    use_dqs: bool = True,
    sim_parts: Sequence[str] = ("hair", "outfit"),
    capsule_margin: float = 0.012,
    floor_y: float = 0.0,
    extra_capsules: Optional[Sequence[CCapsule]] = None,
    anti_penetration: bool = True,
    lib_path: Optional[Union[Path, str]] = None,
) -> Tuple[SceneModel, Dict[str, Any]]:
    """Auto-rig if needed, apply pose via DQS, and drape cloth/hair via C++20 XPBD.

    Returns `(draped_scene, metrics_dict)` with per-part displacement and
    stability statistics.
    """
    bind_scene = scene.clone()
    needs_rig = bind_scene.skeleton is None or any(
        len(p.V) > 0 and (p.JOINTS is None or p.WEIGHTS is None)
        for p in bind_scene.parts
    )
    if needs_rig:
        auto_rig_scene(bind_scene, rig_profile=rig_profile, lib_path=lib_path)

    assert bind_scene.skeleton is not None
    skel = bind_scene.skeleton

    hp = resolve_material_preset(hair_preset)
    cp = resolve_material_preset(cloth_preset)
    sp = resolve_material_preset(skirt_preset)

    # Compute anatomical pin weights in bind space BEFORE posing
    pin_map: Dict[int, np.ndarray] = {}
    preset_map: Dict[int, MaterialPreset] = {}
    for idx, bpart in enumerate(bind_scene.parts):
        if len(bpart.V) == 0 or not _part_matches_sim_list(bpart.name, sim_parts):
            continue
        pins = compute_pin_weights(bpart, skel, part_kind=bpart.name)
        if float(np.min(pins)) >= 0.999:
            continue
        pin_map[idx] = pins
        preset_map[idx] = _choose_part_preset(bpart.name, bpart, skel, hp, cp, sp)

    # Pose scene & build posed body capsules
    world_mats, _ = compute_world_bone_matrices(skel, pose=pose, root_offset=root_offset)
    draped_scene = pose_scene(
        bind_scene,
        pose=pose if pose is not None else "bind",
        use_dqs=use_dqs,
        root_offset=root_offset,
        lib_path=lib_path,
    )
    capsules = build_body_capsules(skel, world_mats, extra_margin=capsule_margin)
    if extra_capsules:
        capsules.extend(extra_capsules)

    parts_metrics: Dict[str, Dict[str, Any]] = {}
    for idx, pins in pin_map.items():
        part = draped_scene.parts[idx]
        preset = preset_map[idx]
        cfg = preset.to_c_config(gravity=gravity, wind=wind, floor_y=floor_y)
        start_pos = part.V.copy()

        with XpbdClothSolver(
            rest_pos=start_pos,
            tris=part.F,
            pin_weights=pins,
            config=cfg,
            lib_path=lib_path,
        ) as solver:
            solver.set_capsules(capsules)
            solver.set_targets(start_pos)
            if int(steps) > 0:
                solver.step(dt=float(dt), n_frames=int(steps))
            sim_pos = solver.get_positions()

        disp = np.linalg.norm((sim_pos - start_pos).astype(np.float64), axis=1)
        free_mask = pins < 0.5
        n_free = int(np.sum(free_mask))
        n_pinned = int(np.sum(pins >= 0.99))
        has_nan = bool(not np.all(np.isfinite(sim_pos)))

        part.V = sim_pos
        recompute_normals_and_tangents(part, recompute_tangents=True)

        parts_metrics[part.name] = {
            "preset": preset.name,
            "n_verts": int(len(sim_pos)),
            "n_pinned": n_pinned,
            "n_free": n_free,
            "max_displacement_m": round(float(np.max(disp)) if len(disp) else 0.0, 5),
            "mean_free_displacement_m": round(
                float(np.mean(disp[free_mask])) if n_free > 0 else 0.0, 5
            ),
            "min_y": round(float(np.min(sim_pos[:, 1])) if len(sim_pos) else 0.0, 5),
            "has_nan": has_nan,
        }

    anti_pen_counts: Dict[str, int] = {}
    if anti_penetration:
        pw_by_name = {draped_scene.parts[idx].name: pins for idx, pins in pin_map.items()}
        anti_pen_counts = resolve_scene_penetration(
            draped_scene,
            skel,
            world_mats,
            extra_capsules=extra_capsules,
            pin_weights_map=pw_by_name,
            capsule_margin=0.004,
            clearance=0.004,
            relax_iters=5,
            lib_path=lib_path,
        )

    metrics: Dict[str, Any] = {
        "pose": pose if isinstance(pose, str) else ("custom" if pose is not None else "bind"),
        "steps": int(steps),
        "dt": float(dt),
        "wind": [float(wind[0]), float(wind[1]), float(wind[2])],
        "n_capsules": len(capsules),
        "anti_penetration_displaced": anti_pen_counts,
        "simulated_parts": parts_metrics,
    }
    return draped_scene, metrics


def _sample_animation_clip(
    skeleton: SkeletonData,
    clip: AnimationClip,
    t: float,
) -> Tuple[Dict[str, Tuple[float, float, float, float]], Dict[str, Tuple[float, float, float]]]:
    """Sample an AnimationClip at time `t` (wrapping cyclically) into joint overrides."""
    quat_ov: Dict[str, Tuple[float, float, float, float]] = {}
    trans_ov: Dict[str, Tuple[float, float, float]] = {}

    for track in clip.tracks:
        if not (0 <= track.joint_index < len(skeleton.joints)) or len(track.times) == 0:
            continue
        jname = skeleton.joints[track.joint_index].name
        ts = track.times
        t_end = float(ts[-1])
        t_q = (t % t_end) if t_end > 1e-6 else 0.0
        idx = int(np.searchsorted(ts, t_q, side="right")) - 1
        idx = max(0, min(idx, len(ts) - 1))
        nxt = min(idx + 1, len(ts) - 1)
        span = float(ts[nxt] - ts[idx])
        alpha = float((t_q - ts[idx]) / span) if span > 1e-8 else 0.0

        if track.path == "rotation":
            q = quat_slerp(track.values[idx], track.values[nxt], alpha)
            quat_ov[jname] = q
        elif track.path == "translation":
            v = (1.0 - alpha) * track.values[idx] + alpha * track.values[nxt]
            trans_ov[jname] = (float(v[0]), float(v[1]), float(v[2]))

    return quat_ov, trans_ov


def simulate_scene_sequence(
    scene: SceneModel,
    *,
    num_frames: int = 72,
    fps: float = 24.0,
    rig_profile: Optional[Mapping[str, Any]] = None,
    pose: Optional[Union[str, Mapping[str, Sequence[float]]]] = "hero_idle",
    animation: Optional[Union[str, AnimationClip]] = None,
    pose_fn: Optional[Callable[[int, float], Mapping[str, Sequence[float]]]] = None,
    root_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    wind: Tuple[float, float, float] = (2.8, 0.3, 0.8),
    wind_fn: Optional[Callable[[int, float], Tuple[float, float, float]]] = None,
    gravity: Tuple[float, float, float] = (0.0, -9.81, 0.0),
    warmup_steps: int = 24,
    hair_preset: Union[str, MaterialPreset] = "anime_hair",
    cloth_preset: Union[str, MaterialPreset] = "silk_cape",
    skirt_preset: Union[str, MaterialPreset] = "pleated_skirt",
    use_dqs: bool = True,
    sim_parts: Sequence[str] = ("hair", "outfit"),
    capsule_margin: float = 0.012,
    floor_y: float = 0.0,
    extra_capsules_fn: Optional[Callable[[int, float, np.ndarray], Sequence[CCapsule]]] = None,
    anti_penetration: bool = True,
    lib_path: Optional[Union[Path, str]] = None,
) -> Iterator[SceneModel]:
    """Yield per-frame posed & XPBD-simulated SceneModel snapshots for video rendering.

    Maintains persistent native XPBD solvers across frames so cloth and hair carry
    continuous momentum as the character animates and wind gusts evolve.
    """
    bind_scene = scene.clone()
    needs_rig = bind_scene.skeleton is None or any(
        len(p.V) > 0 and (p.JOINTS is None or p.WEIGHTS is None)
        for p in bind_scene.parts
    )
    if needs_rig:
        auto_rig_scene(bind_scene, rig_profile=rig_profile, lib_path=lib_path)

    assert bind_scene.skeleton is not None
    skel = bind_scene.skeleton
    dt = 1.0 / max(float(fps), 1.0)
    duration = max(float(num_frames) * dt, dt)

    clip: Optional[AnimationClip] = None
    if isinstance(animation, AnimationClip):
        clip = animation
    elif isinstance(animation, str):
        clip = build_animation_clip(skel, name=animation, duration=duration, fps=int(round(fps)))

    hp = resolve_material_preset(hair_preset)
    cp = resolve_material_preset(cloth_preset)
    sp = resolve_material_preset(skirt_preset)

    has_separate_head = any(p.name.lower() == "head" for p in bind_scene.parts)
    try:
        head_bone_idx: Optional[int] = skel.joint_index("head")
    except KeyError:
        head_bone_idx = None

    pin_map: Dict[int, np.ndarray] = {}
    preset_map: Dict[int, MaterialPreset] = {}
    for idx, bpart in enumerate(bind_scene.parts):
        if len(bpart.V) == 0 or not _part_matches_sim_list(bpart.name, sim_parts):
            continue
        pins = compute_pin_weights(bpart, skel, part_kind=bpart.name)
        if float(np.min(pins)) >= 0.999:
            continue
        pin_map[idx] = pins
        preset_map[idx] = _choose_part_preset(bpart.name, bpart, skel, hp, cp, sp)

    def _eval_frame_fk(frame_idx: int, t: float) -> Tuple[np.ndarray, np.ndarray]:
        if clip is not None:
            q_ov, t_ov = _sample_animation_clip(skel, clip, t)
            return compute_world_bone_matrices(
                skel,
                pose=None,
                root_offset=root_offset,
                quat_overrides=q_ov,
                translation_overrides=t_ov,
            )
        cur_pose = pose_fn(frame_idx, t) if pose_fn is not None else pose
        return compute_world_bone_matrices(skel, pose=cur_pose, root_offset=root_offset)

    solvers: Dict[int, XpbdClothSolver] = {}
    try:
        # Initialize solvers at frame 0 pose
        w0, s0 = _eval_frame_fk(0, 0.0)
        caps0 = build_body_capsules(skel, w0, extra_margin=capsule_margin)
        if extra_capsules_fn is not None:
            caps0.extend(extra_capsules_fn(0, 0.0, w0))
        wind0 = wind_fn(0, 0.0) if wind_fn is not None else wind

        for idx, pins in pin_map.items():
            skinned0 = skin_part(bind_scene.parts[idx], s0, use_dqs=use_dqs, lib_path=lib_path)
            cfg0 = preset_map[idx].to_c_config(gravity=gravity, wind=wind0, floor_y=floor_y)
            solver = XpbdClothSolver(
                rest_pos=skinned0.V,
                tris=skinned0.F,
                pin_weights=pins,
                config=cfg0,
                lib_path=lib_path,
            )
            solver.set_capsules(caps0)
            solver.set_targets(skinned0.V)
            if int(warmup_steps) > 0:
                solver.step(dt=dt, n_frames=int(warmup_steps))
            solvers[idx] = solver

        for frame_idx in range(int(num_frames)):
            t = frame_idx * dt
            w_m, s_m = _eval_frame_fk(frame_idx, t)
            extra_c: List[CCapsule] = list(extra_capsules_fn(frame_idx, t, w_m)) if extra_capsules_fn is not None else []
            caps = build_body_capsules(skel, w_m, extra_margin=capsule_margin)
            if extra_c:
                caps.extend(extra_c)

            if wind_fn is not None:
                cur_wind = wind_fn(frame_idx, t)
            else:
                # Subtle organic gust envelope around nominal wind
                gust = 1.0 + 0.18 * math.sin(2.0 * math.pi * t * 0.55)
                cur_wind = (wind[0] * gust, wind[1], wind[2] * gust)

            frame_parts: List[MeshPart] = []
            for idx, bpart in enumerate(bind_scene.parts):
                low = bpart.name.lower()
                is_head_part = (low == "head")
                preserve_body_head_nrm = (low == "body" and not has_separate_head)
                posed_p = skin_part(
                    bpart,
                    s_m,
                    use_dqs=use_dqs,
                    preserve_normals=is_head_part,
                    head_bone_idx=head_bone_idx if preserve_body_head_nrm else None,
                    lib_path=lib_path,
                )
                if idx in solvers:
                    solver = solvers[idx]
                    cfg = preset_map[idx].to_c_config(gravity=gravity, wind=cur_wind, floor_y=floor_y)
                    solver.set_config(cfg)
                    solver.set_capsules(caps)
                    solver.set_targets(posed_p.V)
                    solver.step(dt=dt, n_frames=1)
                    posed_p.V = solver.get_positions()
                    recompute_normals_and_tangents(posed_p, recompute_tangents=True)
                frame_parts.append(posed_p)

            frame_scene = SceneModel(
                parts=frame_parts,
                source_path=bind_scene.source_path,
                skeleton=skel.clone(),
                animations=[a.clone() for a in bind_scene.animations],
            )
            if anti_penetration:
                pw_by_name = {frame_scene.parts[idx].name: pins for idx, pins in pin_map.items()}
                resolve_scene_penetration(
                    frame_scene,
                    skel,
                    w_m,
                    extra_capsules=extra_c if extra_c else None,
                    pin_weights_map=pw_by_name,
                    capsule_margin=0.004,
                    clearance=0.004,
                    relax_iters=4,
                    lib_path=lib_path,
                )
            yield frame_scene
    finally:
        for solver in solvers.values():
            solver.close()


__all__ = [
    "CCapsule",
    "CXpbdConfig",
    "MaterialPreset",
    "MATERIAL_PRESETS",
    "resolve_material_preset",
    "compute_pin_weights",
    "build_body_capsules",
    "make_capsule",
    "build_weapon_capsules",
    "resolve_part_penetration",
    "resolve_scene_penetration",
    "XpbdClothSolver",
    "simulate_scene_physics",
    "simulate_scene_sequence",
]
