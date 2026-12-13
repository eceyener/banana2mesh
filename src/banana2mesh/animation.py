"""High-Level Skeletal Animation Authoring, Blending, IK & Dynamics SDK for Banana2Mesh.

Provides an ergonomic, typed Python API backed by the native C++20 animation engine
in ``banana2mesh_core`` (``b2m_anim_*`` C11 ABI):

- **Bone Masks**: Built-in anatomical masks (``BONE_MASKS``), composable ``BoneMask``
  algebra (union, intersection, difference, invert, scale), and ``resolve_bone_mask``.
- **Fluent 50-Bone Poses**: Immutable-style ``Pose`` builder with preset loading
  (``POSE_PRESETS`` + ``COMBAT_MOVES``), 5-finger hand pose presets, exact sagittal
  YZ mirroring, geodesic blending, and skeleton-ready quaternion evaluation.
- **Keyframe Clip Authoring**: Fluent ``ClipBuilder`` (aliased as ``Clip``) with
  C^1 Shoemake SQUAD + PCHIP spline sampling, hit-stop holds, pole-safe 2-hand weapon
  IK, general 2-bone limb IK, damped Look-At/Aim IK, stance foot grounding, 2nd-order
  angular spring follow-through, and zero-phase geodesic smoothing.
- **Clip Algebra & Diagnostics**: Dense conversion, batched C++20 forward kinematics,
  masked SLERP blending, quintic crossfade concatenation, additive layering, exact
  sagittal mirroring, retiming, slicing, quality metrics, and XPBD cloth/hair-coupled
  animation sequence simulation.
"""
from __future__ import annotations

import ctypes
import inspect
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np

from banana2mesh.combat import (
    COMBAT_MOVES,
    build_combat_animation,
    build_slash_trail_part,
    compute_fitted_hand_pose,
    compute_wrist_aligned_socket,
    equip_weapon,
    quat_conj,
    resolve_weapon_profile,
    solve_arm_ik_2bone,
)
from banana2mesh.mesh_toolkit.glb_io import (
    AnimationClip,
    AnimationTrack,
    MeshPart,
    SceneModel,
    SkeletonData,
    recompute_normals_and_tangents,
)
from banana2mesh.native import load_native_core
from banana2mesh.physics import (
    CCapsule,
    MaterialPreset,
    XpbdClothSolver,
    build_body_capsules,
    build_weapon_capsules,
    compute_pin_weights,
    resolve_material_preset,
    resolve_scene_penetration,
)
from banana2mesh.rig import (
    BONE_NAMES,
    FINGER_NAMES,
    HAND_POSE_PRESETS,
    POSE_PRESETS,
    auto_rig_scene,
    build_animation_clip,
    build_hand_pose,
    euler_xyz_to_quat,
    quat_mul,
    quat_normalize,
    quat_slerp,
    quat_to_mat4,
    skin_part,
)


# ============================================================================
# 1. C11 ABI Structs, Easing Enum & Native Bindings (`b2m_anim_*`)
# ============================================================================
class CAnimMetrics(ctypes.Structure):
    """ctypes mirror of C11 ``B2mAnimMetrics``."""

    _fields_ = [
        ("max_joint_delta_deg", ctypes.c_float),
        ("max_joint_vel_deg_s", ctypes.c_float),
        ("max_pelvis_step_mm", ctypes.c_float),
        ("max_pelvis_vel_m_s", ctypes.c_float),
        ("loop_seam_rot_deg", ctypes.c_float),
        ("loop_seam_pos_mm", ctypes.c_float),
        ("max_floor_pen_mm", ctypes.c_float),
        ("worst_joint_index", ctypes.c_int32),
        ("worst_frame_index", ctypes.c_int32),
    ]


EASING_MODES: Dict[str, int] = {
    "linear": 0,
    "smooth": 1,
    "quintic": 2,
    "ease_in": 3,
    "ease_out": 4,
    "ease_strike": 5,
    "hold": 6,
    "squad": 7,
}

_EASING_ALIASES: Dict[str, int] = {
    **EASING_MODES,
    "ease_smooth": 1,
    "smoothstep": 1,
    "cubic": 1,
    "smootherstep": 2,
    "pchip": 7,
    "spline": 7,
}


def resolve_easing(easing: Union[str, int]) -> int:
    """Resolve an easing name or integer enum to the locked C11 ABI easing code (0..7)."""
    if isinstance(easing, (int, np.integer)):
        val = int(easing)
        if 0 <= val <= 7:
            return val
        raise ValueError(f"Invalid easing enum {val}; expected integer in 0..7.")
    key = str(easing or "squad").strip().lower()
    if key in _EASING_ALIASES:
        return _EASING_ALIASES[key]
    avail = ", ".join(sorted(EASING_MODES.keys()))
    raise ValueError(f"Unknown easing mode '{easing}'. Available: {avail}")


_CONFIGURED_ANIM_LIBS: set[int] = set()


def _get_anim_lib(lib_path: Optional[Union[Path, str]] = None) -> ctypes.CDLL:
    """Load ``banana2mesh_core`` and bind all 12 ``b2m_anim_*`` C11 ABI symbols."""
    lib = load_native_core(explicit=lib_path)
    lib_id = id(lib)
    if lib_id in _CONFIGURED_ANIM_LIBS:
        return lib

    f_ptr = ctypes.POINTER(ctypes.c_float)
    i32_ptr = ctypes.POINTER(ctypes.c_int32)
    i32 = ctypes.c_int32
    f32 = ctypes.c_float
    metrics_ptr = ctypes.POINTER(CAnimMetrics)

    # 1. b2m_anim_last_error
    lib.b2m_anim_last_error.argtypes = []
    lib.b2m_anim_last_error.restype = ctypes.c_char_p

    # 2. b2m_anim_eval_fk_batch
    lib.b2m_anim_eval_fk_batch.argtypes = [
        i32_ptr,  # parents [J]
        f_ptr,    # rest_trans [J * 3]
        f_ptr,    # inv_bind_mats [J * 16] (nullable if out_skin_mats is NULL)
        i32,      # n_joints
        f_ptr,    # frame_local_rot [N * J * 4]
        f_ptr,    # frame_root_trans [N * 3] (nullable)
        i32,      # n_frames
        f_ptr,    # out_world_mats [N * J * 16] (nullable)
        f_ptr,    # out_skin_mats [N * J * 16] (nullable)
    ]
    lib.b2m_anim_eval_fk_batch.restype = i32

    # 3. b2m_anim_sample_keyframes
    lib.b2m_anim_sample_keyframes.argtypes = [
        f_ptr,    # kf_times [K]
        f_ptr,    # kf_rots [K * J * 4]
        f_ptr,    # kf_root_trans [K * 3] (nullable)
        i32_ptr,  # kf_easings [K] (nullable)
        i32,      # n_keys
        i32,      # n_joints
        f_ptr,    # out_times [N]
        i32,      # n_out
        i32,      # loop (0 or 1)
        f_ptr,    # out_rots [N * J * 4]
        f_ptr,    # out_root_trans [N * 3] (nullable)
    ]
    lib.b2m_anim_sample_keyframes.restype = i32

    # 4. b2m_anim_solve_2bone_ik
    lib.b2m_anim_solve_2bone_ik.argtypes = [
        i32_ptr,  # parents [J]
        f_ptr,    # rest_trans [J * 3]
        f_ptr,    # rest_rot [J * 4]
        i32,      # n_joints
        i32,      # idx_upper
        i32,      # idx_mid
        i32,      # idx_end
        f_ptr,    # target_end_world [3]
        f_ptr,    # pole_hint_world [3] (nullable when adaptive_mode != 0)
        i32,      # adaptive_mode
        i32,      # chest_idx
        f32,      # ik_weight
        f_ptr,    # in_out_local_rot [J * 4]
        f_ptr,    # root_trans [3] (nullable)
    ]
    lib.b2m_anim_solve_2bone_ik.restype = i32

    # 5. b2m_anim_solve_look_at
    lib.b2m_anim_solve_look_at.argtypes = [
        i32_ptr,  # parents [J]
        f_ptr,    # rest_trans [J * 3]
        i32,      # n_joints
        i32_ptr,  # chain_indices [chain_len]
        f_ptr,    # chain_weights [chain_len]
        i32,      # chain_len
        f_ptr,    # target_world [3]
        f_ptr,    # forward_axis_local [3]
        f32,      # max_angle_deg
        f32,      # global_weight
        f_ptr,    # in_out_local_rot [J * 4]
        f_ptr,    # root_trans [3] (nullable)
    ]
    lib.b2m_anim_solve_look_at.restype = i32

    # 6. b2m_anim_blend_clips
    lib.b2m_anim_blend_clips.argtypes = [
        f_ptr,    # rots_a [N * J * 4]
        f_ptr,    # root_a [N * 3] (nullable)
        f_ptr,    # rots_b [N * J * 4]
        f_ptr,    # root_b [N * 3] (nullable)
        i32,      # n_frames
        i32,      # n_joints
        f_ptr,    # joint_mask [J] (nullable)
        f_ptr,    # frame_weights [N] (nullable)
        f32,      # global_weight
        f_ptr,    # out_rots [N * J * 4]
        f_ptr,    # out_root [N * 3] (nullable)
    ]
    lib.b2m_anim_blend_clips.restype = i32

    # 7. b2m_anim_additive_clip
    lib.b2m_anim_additive_clip.argtypes = [
        f_ptr,    # base_rots [N * J * 4]
        f_ptr,    # base_root [N * 3] (nullable)
        f_ptr,    # add_rots [N * J * 4]
        f_ptr,    # add_root [N * 3] (nullable)
        f_ptr,    # ref_rots [J * 4]
        f_ptr,    # ref_root [3] (nullable)
        i32,      # n_frames
        i32,      # n_joints
        f_ptr,    # joint_mask [J] (nullable)
        f32,      # weight
        f_ptr,    # out_rots [N * J * 4]
        f_ptr,    # out_root [N * 3] (nullable)
    ]
    lib.b2m_anim_additive_clip.restype = i32

    # 8. b2m_anim_mirror_clip
    lib.b2m_anim_mirror_clip.argtypes = [
        f_ptr,    # in_rots [N * J * 4]
        f_ptr,    # in_root [N * 3] (nullable)
        f_ptr,    # rest_rot [J * 4]
        i32_ptr,  # mirror_map [J]
        i32,      # n_frames
        i32,      # n_joints
        f_ptr,    # out_rots [N * J * 4]
        f_ptr,    # out_root [N * 3] (nullable)
    ]
    lib.b2m_anim_mirror_clip.restype = i32

    # 9. b2m_anim_smooth_clip
    lib.b2m_anim_smooth_clip.argtypes = [
        f_ptr,    # in_out_rots [N * J * 4]
        f_ptr,    # in_out_root [N * 3] (nullable)
        i32,      # n_frames
        i32,      # n_joints
        i32,      # passes
        f32,      # strength
        i32,      # loop (0 or 1)
    ]
    lib.b2m_anim_smooth_clip.restype = i32

    # 10. b2m_anim_spring_follow
    lib.b2m_anim_spring_follow.argtypes = [
        f_ptr,    # in_out_rots [N * J * 4]
        i32,      # n_frames
        i32,      # n_joints
        f_ptr,    # joint_mask [J] (nullable)
        f32,      # freq_hz
        f32,      # damping_ratio
        f32,      # dt_s
        i32,      # loop (0 or 1)
    ]
    lib.b2m_anim_spring_follow.restype = i32

    # 11. b2m_anim_ground_feet
    lib.b2m_anim_ground_feet.argtypes = [
        i32_ptr,  # parents [J]
        f_ptr,    # rest_trans [J * 3]
        f_ptr,    # rest_rot [J * 4]
        i32,      # n_joints
        i32,      # thigh_l
        i32,      # shin_l
        i32,      # foot_l
        i32,      # thigh_r
        i32,      # shin_r
        i32,      # foot_r
        f32,      # floor_y
        f32,      # lock_height_thresh_m
        f32,      # lock_speed_thresh_m_s
        f32,      # dt_s
        i32,      # n_frames
        f_ptr,    # in_out_rots [N * J * 4]
        f_ptr,    # in_out_root [N * 3]
    ]
    lib.b2m_anim_ground_feet.restype = i32

    # 12. b2m_anim_clip_metrics
    lib.b2m_anim_clip_metrics.argtypes = [
        i32_ptr,      # parents [J]
        f_ptr,        # rest_trans [J * 3]
        i32,          # n_joints
        i32,          # foot_l
        i32,          # foot_r
        f32,          # floor_y
        f_ptr,        # rots [N * J * 4]
        f_ptr,        # root_trans [N * 3] (nullable)
        f_ptr,        # times [N]
        i32,          # n_frames
        metrics_ptr,  # out_metrics
    ]
    lib.b2m_anim_clip_metrics.restype = i32

    _CONFIGURED_ANIM_LIBS.add(lib_id)
    return lib


def _raise_anim_error(lib: ctypes.CDLL, context: str, rc: int) -> None:
    raw = lib.b2m_anim_last_error()
    msg = raw.decode("utf-8", errors="replace") if raw else "unknown native animation error"
    raise RuntimeError(f"{context} failed (rc={rc}): {msg}")


# ============================================================================
# 2. Internal Skeleton, Quaternion & Sampling Helpers
# ============================================================================
def _root_joint_index(skeleton: SkeletonData) -> int:
    for i, j in enumerate(skeleton.joints):
        if j.parent < 0:
            return i
    return 0


def _skeleton_height_scale(skeleton: SkeletonData) -> float:
    if not skeleton.joints:
        return 1.0
    head_y = max(max(j.world_head[1], j.world_tail[1]) for j in skeleton.joints)
    min_y = min(min(j.world_head[1], j.world_tail[1]) for j in skeleton.joints)
    return max((head_y - min_y) / 1.86, 0.25)


def _extract_skeleton_arrays(
    skeleton: SkeletonData,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Extract contiguous C11-ready arrays ``(parents, rest_trans, rest_rot, inv_bind_mats, root_idx)``."""
    n_joints = len(skeleton.joints)
    if n_joints == 0:
        raise ValueError("SkeletonData contains zero joints.")
    parents = np.array([int(j.parent) for j in skeleton.joints], dtype=np.int32)
    rest_trans = np.array([j.translation[:3] for j in skeleton.joints], dtype=np.float32)
    rest_rot = np.array([quat_normalize(j.rotation) for j in skeleton.joints], dtype=np.float32)
    inv_bind_mats = np.ascontiguousarray(
        np.asarray(skeleton.inverse_bind_matrices, dtype=np.float32).reshape(n_joints, 4, 4)
    )
    root_idx = _root_joint_index(skeleton)
    return (
        np.ascontiguousarray(parents, dtype=np.int32),
        np.ascontiguousarray(rest_trans, dtype=np.float32),
        np.ascontiguousarray(rest_rot, dtype=np.float32),
        inv_bind_mats,
        root_idx,
    )


def _mirror_bone_name(name: str) -> str:
    if name.endswith("_l"):
        return name[:-2] + "_r"
    if name.endswith("_r"):
        return name[:-2] + "_l"
    return name


def _build_mirror_map(skeleton: SkeletonData) -> np.ndarray:
    """Build contiguous ``int32[J]`` mapping each joint to its sagittal L<->R counterpart."""
    by_name = {j.name: i for i, j in enumerate(skeleton.joints)}
    m = np.arange(len(skeleton.joints), dtype=np.int32)
    for i, j in enumerate(skeleton.joints):
        mir = _mirror_bone_name(j.name)
        if mir in by_name:
            m[i] = by_name[mir]
    return np.ascontiguousarray(m, dtype=np.int32)


def _find_joint_optional(skeleton: SkeletonData, name: str) -> int:
    for i, j in enumerate(skeleton.joints):
        if j.name == name:
            return i
    return -1


def _default_foot_floor_y(skeleton: SkeletonData) -> float:
    """Derive bind-pose foot joint floor plane Y (ankle height) from skeleton joints."""
    ys: List[float] = []
    for fname in ("foot_l", "foot_r"):
        idx = _find_joint_optional(skeleton, fname)
        if idx >= 0:
            ys.append(float(skeleton.joints[idx].world_head[1]))
    return min(ys) if ys else 0.0


def _quat_to_euler_xyz_deg(q: Sequence[float]) -> Tuple[float, float, float]:
    """Convert unit quaternion ``(x, y, z, w)`` back to Euler XYZ degrees matching ``euler_xyz_to_quat``."""
    M = quat_to_mat4(q)
    r20 = float(np.clip(-M[2, 0], -1.0, 1.0))
    ry = math.asin(r20)
    if abs(abs(r20) - 1.0) > 1e-6:
        rx = math.atan2(float(M[2, 1]), float(M[2, 2]))
        rz = math.atan2(float(M[1, 0]), float(M[0, 0]))
    else:
        rx = math.atan2(-float(M[1, 2]), float(M[1, 1]))
        rz = 0.0
    return (math.degrees(rx), math.degrees(ry), math.degrees(rz))


def _normalize_and_hemisphere_align(rots: np.ndarray) -> np.ndarray:
    """Ensure unit-length quaternions and continuous hemisphere alignment across frames ``(N, J, 4)``."""
    out = np.ascontiguousarray(rots, dtype=np.float32)
    if out.ndim != 3 or out.shape[2] != 4:
        raise ValueError(f"Expected rots shape (N, J, 4), got {out.shape}")
    if out.shape[0] == 0 or out.shape[1] == 0:
        return out
    norms = np.linalg.norm(out.astype(np.float64), axis=2, keepdims=True)
    bad = norms[:, :, 0] < 1e-8
    safe_norms = np.where(bad[:, :, None], 1.0, norms)
    out = (out.astype(np.float64) / safe_norms).astype(np.float32)
    if np.any(bad):
        out[bad] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    for f in range(1, out.shape[0]):
        dots = np.sum(out[f - 1] * out[f], axis=1)
        flip = dots < 0.0
        if np.any(flip):
            out[f, flip] = -out[f, flip]
    return np.ascontiguousarray(out, dtype=np.float32)


def _slerp_batch(qa: np.ndarray, qb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Vectorized shortest-arc SLERP for ``qa, qb: (N, 4)`` and ``alpha: (N,)``."""
    a = np.asarray(qa, dtype=np.float64)
    b = np.asarray(qb, dtype=np.float64)
    u = np.clip(np.asarray(alpha, dtype=np.float64), 0.0, 1.0)

    na = np.linalg.norm(a, axis=1, keepdims=True)
    nb = np.linalg.norm(b, axis=1, keepdims=True)
    a = np.where(na > 1e-12, a / np.maximum(na, 1e-12), np.array([0.0, 0.0, 0.0, 1.0]))
    b = np.where(nb > 1e-12, b / np.maximum(nb, 1e-12), np.array([0.0, 0.0, 0.0, 1.0]))

    dot = np.sum(a * b, axis=1)
    neg = dot < 0.0
    if np.any(neg):
        b = np.where(neg[:, None], -b, b)
        dot = np.abs(dot)

    dot = np.clip(dot, 0.0, 1.0)
    near = dot > 0.9995
    out = np.empty_like(a)

    if np.any(near):
        lin = a[near] + u[near, None] * (b[near] - a[near])
        lin /= np.maximum(np.linalg.norm(lin, axis=1, keepdims=True), 1e-12)
        out[near] = lin

    far = ~near
    if np.any(far):
        theta0 = np.arccos(dot[far])
        sin0 = np.maximum(np.sin(theta0), 1e-12)
        theta = theta0 * u[far]
        s0 = np.sin(theta0 - theta) / sin0
        s1 = np.sin(theta) / sin0
        res = s0[:, None] * a[far] + s1[:, None] * b[far]
        res /= np.maximum(np.linalg.norm(res, axis=1, keepdims=True), 1e-12)
        out[far] = res

    return out.astype(np.float32)


def _clip_time_bounds(clip: AnimationClip) -> Tuple[float, float]:
    starts = [float(tr.times[0]) for tr in clip.tracks if len(tr.times) > 0]
    ends = [float(tr.times[-1]) for tr in clip.tracks if len(tr.times) > 0]
    if not starts:
        return 0.0, 0.0
    return min(starts), max(ends)


def _sample_clip_at_times(
    skeleton: SkeletonData,
    clip: AnimationClip,
    out_times: np.ndarray,
    *,
    wrap: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample ``clip`` onto arbitrary ``out_times[N]`` -> ``(rots[N, J, 4], root_trans[N, 3])``."""
    n_frames = int(len(out_times))
    n_joints = len(skeleton.joints)
    root_idx = _root_joint_index(skeleton)

    rots = np.empty((n_frames, n_joints, 4), dtype=np.float32)
    for j, jd in enumerate(skeleton.joints):
        rots[:, j, :] = quat_normalize(jd.rotation).astype(np.float32)

    root_trans = np.tile(
        np.asarray(skeleton.joints[root_idx].translation[:3], dtype=np.float32)[None, :],
        (n_frames, 1),
    )

    q_raw = np.asarray(out_times, dtype=np.float64).reshape(-1)
    if n_frames == 0:
        return rots, root_trans

    for track in clip.tracks:
        j_idx = int(track.joint_index)
        if not (0 <= j_idx < n_joints) or len(track.times) == 0:
            continue
        ts = np.asarray(track.times, dtype=np.float64).reshape(-1)
        vals = np.asarray(track.values, dtype=np.float64)
        k_len = len(ts)

        if k_len == 1:
            if track.path == "rotation":
                q0 = quat_normalize(vals[0, :4]).astype(np.float32)
                rots[:, j_idx, :] = q0[None, :]
            elif track.path == "translation" and j_idx == root_idx:
                root_trans[:, :] = vals[0, :3].astype(np.float32)[None, :]
            continue

        t0 = float(ts[0])
        t1 = float(ts[-1])
        span_total = t1 - t0
        if wrap and span_total > 1e-6:
            q = t0 + np.mod(q_raw - t0, span_total)
        else:
            q = np.clip(q_raw, t0, t1)

        idx = np.clip(np.searchsorted(ts, q, side="right") - 1, 0, k_len - 2)
        nxt = idx + 1
        seg = np.maximum(ts[nxt] - ts[idx], 1e-8)
        alpha = np.clip((q - ts[idx]) / seg, 0.0, 1.0)

        if track.path == "rotation":
            rots[:, j_idx, :] = _slerp_batch(vals[idx, :4], vals[nxt, :4], alpha)
        elif track.path == "translation" and j_idx == root_idx:
            v = (1.0 - alpha[:, None]) * vals[idx, :3] + alpha[:, None] * vals[nxt, :3]
            root_trans[:, :] = v.astype(np.float32)

    rots = _normalize_and_hemisphere_align(rots)
    return rots, np.ascontiguousarray(root_trans, dtype=np.float32)


def _eval_vec3_spec(
    spec: Any,
    frame_idx: int,
    time_s: float,
    world_mats: Optional[np.ndarray],
    arity: Optional[int],
) -> np.ndarray:
    if callable(spec):
        if arity == 1:
            val = spec(time_s)
        elif arity == 2:
            val = spec(frame_idx, time_s)
        else:
            val = spec(frame_idx, time_s, world_mats)
        return np.asarray(val, dtype=np.float32).reshape(3)
    arr = np.asarray(spec, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[1] == 3:
        return np.ascontiguousarray(arr[min(frame_idx, len(arr) - 1)], dtype=np.float32)
    return np.ascontiguousarray(arr.reshape(3), dtype=np.float32)


def _callable_arity(fn: Any) -> Optional[int]:
    if not callable(fn):
        return None
    try:
        params = [
            p
            for p in inspect.signature(fn).parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        return len(params)
    except (TypeError, ValueError):
        return 3


# ============================================================================
# 3. Bone Masks (`BONE_MASKS`, `BoneMask`, `resolve_bone_mask`)
# ============================================================================
_LEFT_FINGERS: Tuple[str, ...] = tuple(
    f"{fn}_{seg}_l" for fn in FINGER_NAMES for seg in ("prox", "mid", "dist")
)
_RIGHT_FINGERS: Tuple[str, ...] = tuple(
    f"{fn}_{seg}_r" for fn in FINGER_NAMES for seg in ("prox", "mid", "dist")
)

_LEFT_HAND_BONES: Tuple[str, ...] = ("hand_l",) + _LEFT_FINGERS
_RIGHT_HAND_BONES: Tuple[str, ...] = ("hand_r",) + _RIGHT_FINGERS
_LEFT_ARM_BONES: Tuple[str, ...] = ("shoulder_l", "upper_arm_l", "forearm_l") + _LEFT_HAND_BONES
_RIGHT_ARM_BONES: Tuple[str, ...] = ("shoulder_r", "upper_arm_r", "forearm_r") + _RIGHT_HAND_BONES
_LEFT_LEG_BONES: Tuple[str, ...] = ("thigh_l", "shin_l", "foot_l")
_RIGHT_LEG_BONES: Tuple[str, ...] = ("thigh_r", "shin_r", "foot_r")

BONE_MASKS: Dict[str, Tuple[str, ...]] = {
    "all": BONE_NAMES,
    "upper_body": (
        "spine",
        "chest",
        "neck",
        "head",
        "cape_root",
    )
    + _LEFT_ARM_BONES
    + _RIGHT_ARM_BONES,
    "lower_body": ("pelvis",) + _LEFT_LEG_BONES + _RIGHT_LEG_BONES,
    "torso": ("pelvis", "spine", "chest", "cape_root"),
    "spine": ("spine", "chest"),
    "head_neck": ("neck", "head"),
    "left_arm": _LEFT_ARM_BONES,
    "right_arm": _RIGHT_ARM_BONES,
    "arms": _LEFT_ARM_BONES + _RIGHT_ARM_BONES,
    "left_hand": _LEFT_HAND_BONES,
    "right_hand": _RIGHT_HAND_BONES,
    "hands": _LEFT_HAND_BONES + _RIGHT_HAND_BONES,
    "left_leg": _LEFT_LEG_BONES,
    "right_leg": _RIGHT_LEG_BONES,
    "legs": _LEFT_LEG_BONES + _RIGHT_LEG_BONES,
    "cape": ("cape_root",),
}


@dataclass(frozen=True)
class BoneMask:
    """Composable per-bone weight mask in ``[0.0, 1.0]`` with set-algebra operators."""

    weights: Dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_preset(cls, name: str, weight: float = 1.0) -> "BoneMask":
        key = (name or "all").strip().lower()
        if key not in BONE_MASKS:
            avail = ", ".join(sorted(BONE_MASKS.keys()))
            raise ValueError(f"Unknown bone mask preset '{name}'. Available: {avail}")
        w = float(np.clip(weight, 0.0, 1.0))
        return cls(weights={b: w for b in BONE_MASKS[key]})

    @classmethod
    def from_bones(cls, bones: Sequence[str], weight: float = 1.0) -> "BoneMask":
        w = float(np.clip(weight, 0.0, 1.0))
        out: Dict[str, float] = {}
        for token in bones:
            low = str(token).strip().lower()
            if low in BONE_MASKS:
                for b in BONE_MASKS[low]:
                    out[b] = w
            else:
                out[str(token)] = w
        return cls(weights=out)

    @classmethod
    def from_weights(cls, weights: Mapping[str, float]) -> "BoneMask":
        out: Dict[str, float] = {}
        for k, v in weights.items():
            w = float(np.clip(v, 0.0, 1.0))
            low = str(k).strip().lower()
            if low in BONE_MASKS:
                for b in BONE_MASKS[low]:
                    out[b] = w
            else:
                out[str(k)] = w
        return cls(weights=out)

    def with_bone(self, name: str, weight: float = 1.0) -> "BoneMask":
        nxt = dict(self.weights)
        nxt[str(name)] = float(np.clip(weight, 0.0, 1.0))
        return BoneMask(weights=nxt)

    def scale(self, factor: float) -> "BoneMask":
        sc = float(factor)
        return BoneMask(
            weights={k: float(np.clip(v * sc, 0.0, 1.0)) for k, v in self.weights.items()}
        )

    def invert(self, all_bones: Sequence[str] = BONE_NAMES) -> "BoneMask":
        keys = list(dict.fromkeys(list(all_bones) + list(self.weights.keys())))
        return BoneMask(weights={k: float(np.clip(1.0 - self.weights.get(k, 0.0), 0.0, 1.0)) for k in keys})

    def __or__(self, other: Union["BoneMask", str]) -> "BoneMask":
        rhs = BoneMask.from_preset(other) if isinstance(other, str) else other
        keys = set(self.weights.keys()) | set(rhs.weights.keys())
        return BoneMask(weights={k: max(self.weights.get(k, 0.0), rhs.weights.get(k, 0.0)) for k in keys})

    def __and__(self, other: Union["BoneMask", str]) -> "BoneMask":
        rhs = BoneMask.from_preset(other) if isinstance(other, str) else other
        keys = set(self.weights.keys()) | set(rhs.weights.keys())
        return BoneMask(weights={k: min(self.weights.get(k, 0.0), rhs.weights.get(k, 0.0)) for k in keys})

    def __sub__(self, other: Union["BoneMask", str]) -> "BoneMask":
        rhs = BoneMask.from_preset(other) if isinstance(other, str) else other
        return BoneMask(
            weights={
                k: max(0.0, self.weights.get(k, 0.0) - rhs.weights.get(k, 0.0))
                for k in self.weights.keys()
            }
        )

    def __invert__(self) -> "BoneMask":
        return self.invert()

    def to_array(self, skeleton: SkeletonData) -> np.ndarray:
        """Materialize a contiguous ``np.float32`` array of shape ``(J,)`` for ``skeleton``."""
        arr = np.zeros(len(skeleton.joints), dtype=np.float32)
        for i, jd in enumerate(skeleton.joints):
            if jd.name in self.weights:
                arr[i] = np.float32(np.clip(self.weights[jd.name], 0.0, 1.0))
        return np.ascontiguousarray(arr, dtype=np.float32)


MaskSpec = Union[str, BoneMask, Sequence[str], Mapping[str, float], np.ndarray, None]


def resolve_bone_mask(skeleton: SkeletonData, mask: MaskSpec) -> np.ndarray:
    """Resolve a preset name, ``BoneMask``, bone sequence, weight dict, or array to ``float32[J]``."""
    n_joints = len(skeleton.joints)
    if mask is None:
        return np.ones(n_joints, dtype=np.float32)
    if isinstance(mask, np.ndarray):
        arr = np.ascontiguousarray(mask, dtype=np.float32).reshape(-1)
        if len(arr) != n_joints:
            raise ValueError(f"Bone mask array length ({len(arr)}) must match skeleton joints ({n_joints}).")
        return np.ascontiguousarray(np.clip(arr, 0.0, 1.0), dtype=np.float32)
    if isinstance(mask, BoneMask):
        return mask.to_array(skeleton)
    if isinstance(mask, str):
        tokens = [t.strip() for t in mask.split(",") if t.strip()]
        if not tokens:
            return np.ones(n_joints, dtype=np.float32)
        by_name = {j.name: i for i, j in enumerate(skeleton.joints)}
        arr = np.zeros(n_joints, dtype=np.float32)
        for tok in tokens:
            low = tok.lower()
            if low in BONE_MASKS:
                for b in BONE_MASKS[low]:
                    if b in by_name:
                        arr[by_name[b]] = 1.0
            elif tok in by_name:
                arr[by_name[tok]] = 1.0
            elif low in by_name:
                arr[by_name[low]] = 1.0
            else:
                avail = ", ".join(sorted(BONE_MASKS.keys()))
                raise ValueError(f"Unknown bone mask or bone '{tok}'. Available presets: {avail}")
        return np.ascontiguousarray(arr, dtype=np.float32)
    if isinstance(mask, Mapping):
        by_name = {j.name: i for i, j in enumerate(skeleton.joints)}
        arr = np.zeros(n_joints, dtype=np.float32)
        for k, v in mask.items():
            w = float(np.clip(v, 0.0, 1.0))
            low = str(k).strip().lower()
            if k in by_name:
                arr[by_name[k]] = np.float32(w)
            elif low in by_name:
                arr[by_name[low]] = np.float32(w)
            elif low in BONE_MASKS:
                for b in BONE_MASKS[low]:
                    if b in by_name:
                        arr[by_name[b]] = np.float32(w)
            else:
                avail = ", ".join(sorted(BONE_MASKS.keys()))
                raise ValueError(f"Unknown bone or mask key '{k}'. Available presets: {avail}")
        return np.ascontiguousarray(arr, dtype=np.float32)
    if isinstance(mask, Sequence):
        return BoneMask.from_bones(mask).to_array(skeleton)
    raise TypeError(f"Unsupported bone mask type: {type(mask).__name__}")


# ============================================================================
# 4. Fluent Immutable-Style 50-Bone Pose Object (`Pose`)
# ============================================================================
def _expand_hand_spec(
    preset_or_style: str,
    side: str,
    scale: float = 1.0,
    grip_radius_m: float = 0.016,
) -> Dict[str, Tuple[float, float, float]]:
    key = preset_or_style.strip().lower()
    if key in HAND_POSE_PRESETS:
        return build_hand_pose(key, side=side, scale=scale)
    if key in ("power", "fencing", "precision", "reverse"):
        raw = compute_fitted_hand_pose(grip_radius_m, side=side, style=key)
        sc = float(scale)
        if abs(sc - 1.0) < 1e-6:
            return raw
        return {k: (v[0] * sc, v[1] * sc, v[2] * sc) for k, v in raw.items()}
    avail = ", ".join(sorted(list(HAND_POSE_PRESETS.keys()) + ["power", "fencing", "precision", "reverse"]))
    raise ValueError(f"Unknown hand pose '{preset_or_style}'. Available: {avail}")


@dataclass(frozen=True)
class Pose:
    """Immutable-style fluent 50-bone pose representation (Euler XYZ degrees + root offset)."""

    bones: Dict[str, Tuple[float, float, float]] = field(default_factory=dict)
    root_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    hand_l: Optional[str] = None
    hand_r: Optional[str] = None
    ik_weight_l: float = 0.0
    ik_weight_r: float = 0.0

    @classmethod
    def bind(cls) -> "Pose":
        """Return the neutral bind/rest pose."""
        return cls()

    @classmethod
    def from_preset(cls, name: str, *, keyframe_index: int = 0) -> "Pose":
        """Construct a ``Pose`` from any ``rig.POSE_PRESETS`` or ``combat.COMBAT_MOVES`` entry."""
        key = (name or "bind").strip().lower()
        if key in POSE_PRESETS:
            bones = {
                b: (float(ang[0]), float(ang[1]), float(ang[2]))
                for b, ang in POSE_PRESETS[key].items()
            }
            return cls(bones=bones)
        if key in COMBAT_MOVES:
            cm = COMBAT_MOVES[key]
            idx = max(0, min(int(keyframe_index), len(cm.keyframes) - 1))
            kf = cm.keyframes[idx]
            bones = {
                b: (float(ang[0]), float(ang[1]), float(ang[2]))
                for b, ang in kf.pose.items()
            }
            ro = (float(kf.root_offset[0]), float(kf.root_offset[1]), float(kf.root_offset[2]))
            hand_l = kf.hand_l_style or ("power" if cm.default_two_hand else None)
            hand_r = kf.hand_r_style or "power"
            if hand_l is not None:
                for b, ang in _expand_hand_spec(hand_l, "l").items():
                    bones.setdefault(b, ang)
            if hand_r is not None:
                for b, ang in _expand_hand_spec(hand_r, "r").items():
                    bones.setdefault(b, ang)
            ik_l = float(np.clip(kf.ik_weight, 0.0, 1.0)) if cm.default_two_hand else 0.0
            return cls(
                bones=bones,
                root_offset=ro,
                hand_l=hand_l,
                hand_r=hand_r,
                ik_weight_l=ik_l,
                ik_weight_r=0.0,
            )
        avail = ", ".join(sorted(list(POSE_PRESETS.keys()) + list(COMBAT_MOVES.keys())))
        raise ValueError(f"Unknown pose preset or combat move '{name}'. Available: {avail}")

    @classmethod
    def from_dict(
        cls,
        d: Mapping[str, Sequence[float]],
        *,
        root_offset: Sequence[float] = (0.0, 0.0, 0.0),
        hand_l: Optional[str] = None,
        hand_r: Optional[str] = None,
        ik_weight_l: float = 0.0,
        ik_weight_r: float = 0.0,
    ) -> "Pose":
        """Construct a ``Pose`` from a mapping of ``bone_name -> (rx, ry, rz)`` degrees."""
        bones = {
            str(k): (float(v[0]), float(v[1]), float(v[2]))
            for k, v in d.items()
        }
        ro = (float(root_offset[0]), float(root_offset[1]), float(root_offset[2]))
        return cls(
            bones=bones,
            root_offset=ro,
            hand_l=hand_l,
            hand_r=hand_r,
            ik_weight_l=float(np.clip(ik_weight_l, 0.0, 1.0)),
            ik_weight_r=float(np.clip(ik_weight_r, 0.0, 1.0)),
        )

    def set_bone(self, name: str, rx: float, ry: float, rz: float) -> "Pose":
        """Return a new ``Pose`` with ``name`` set to Euler XYZ ``(rx, ry, rz)`` degrees."""
        nxt = dict(self.bones)
        nxt[str(name)] = (float(rx), float(ry), float(rz))
        return Pose(
            bones=nxt,
            root_offset=self.root_offset,
            hand_l=self.hand_l,
            hand_r=self.hand_r,
            ik_weight_l=self.ik_weight_l,
            ik_weight_r=self.ik_weight_r,
        )

    def set_bones(self, mapping: Mapping[str, Sequence[float]]) -> "Pose":
        """Return a new ``Pose`` with multiple bone Euler angles updated."""
        nxt = dict(self.bones)
        for k, v in mapping.items():
            nxt[str(k)] = (float(v[0]), float(v[1]), float(v[2]))
        return Pose(
            bones=nxt,
            root_offset=self.root_offset,
            hand_l=self.hand_l,
            hand_r=self.hand_r,
            ik_weight_l=self.ik_weight_l,
            ik_weight_r=self.ik_weight_r,
        )

    def set_hand(
        self,
        side: str,
        preset: str,
        scale: float = 1.0,
        *,
        grip_radius_m: float = 0.016,
    ) -> "Pose":
        """Return a new ``Pose`` with articulated 5-finger preset applied to ``'l'``, ``'r'``, or ``'both'``."""
        sd = (side or "r").strip().lower()
        if sd not in ("l", "r", "both", "lr", "rl", "all"):
            raise ValueError(f"Invalid hand side '{side}' (expected 'l', 'r', or 'both').")
        finger_map = _expand_hand_spec(preset, sd, scale=scale, grip_radius_m=grip_radius_m)
        nxt = dict(self.bones)
        nxt.update(finger_map)
        hl = preset if sd in ("l", "both", "lr", "rl", "all") else self.hand_l
        hr = preset if sd in ("r", "both", "lr", "rl", "all") else self.hand_r
        return Pose(
            bones=nxt,
            root_offset=self.root_offset,
            hand_l=hl,
            hand_r=hr,
            ik_weight_l=self.ik_weight_l,
            ik_weight_r=self.ik_weight_r,
        )

    def set_root(self, x: float, y: float, z: float) -> "Pose":
        """Return a new ``Pose`` with pelvis ``root_offset`` set to ``(x, y, z)`` meters."""
        return Pose(
            bones=dict(self.bones),
            root_offset=(float(x), float(y), float(z)),
            hand_l=self.hand_l,
            hand_r=self.hand_r,
            ik_weight_l=self.ik_weight_l,
            ik_weight_r=self.ik_weight_r,
        )

    def with_ik(
        self,
        *,
        left: Optional[float] = None,
        right: Optional[float] = None,
    ) -> "Pose":
        """Return a new ``Pose`` with updated left/right arm IK blend weights in ``[0.0, 1.0]``."""
        wl = self.ik_weight_l if left is None else float(np.clip(left, 0.0, 1.0))
        wr = self.ik_weight_r if right is None else float(np.clip(right, 0.0, 1.0))
        return Pose(
            bones=dict(self.bones),
            root_offset=self.root_offset,
            hand_l=self.hand_l,
            hand_r=self.hand_r,
            ik_weight_l=wl,
            ik_weight_r=wr,
        )

    def mirror(self) -> "Pose":
        """Return the exact sagittal YZ-plane mirror: ``(rx, -ry, -rz)``, ``_l <-> _r``, ``(-root_x, y, z)``."""
        mir_bones: Dict[str, Tuple[float, float, float]] = {}
        for bname, (rx, ry, rz) in self.bones.items():
            mir_bones[_mirror_bone_name(bname)] = (float(rx), float(-ry), float(-rz))
        rx0, ry0, rz0 = self.root_offset
        return Pose(
            bones=mir_bones,
            root_offset=(-float(rx0), float(ry0), float(rz0)),
            hand_l=self.hand_r,
            hand_r=self.hand_l,
            ik_weight_l=self.ik_weight_r,
            ik_weight_r=self.ik_weight_l,
        )

    def blend(self, other: "Pose", weight: float = 0.5) -> "Pose":
        """Geodesically blend this pose toward ``other`` by ``weight`` in ``[0.0, 1.0]``."""
        w = float(np.clip(weight, 0.0, 1.0))
        if w <= 0.0:
            return Pose(
                bones=dict(self.bones),
                root_offset=self.root_offset,
                hand_l=self.hand_l,
                hand_r=self.hand_r,
                ik_weight_l=self.ik_weight_l,
                ik_weight_r=self.ik_weight_r,
            )
        if w >= 1.0:
            return Pose(
                bones=dict(other.bones),
                root_offset=other.root_offset,
                hand_l=other.hand_l,
                hand_r=other.hand_r,
                ik_weight_l=other.ik_weight_l,
                ik_weight_r=other.ik_weight_r,
            )

        out_bones: Dict[str, Tuple[float, float, float]] = {}
        all_keys = set(self.bones.keys()) | set(other.bones.keys())
        for b in all_keys:
            a = self.bones.get(b, (0.0, 0.0, 0.0))
            c = other.bones.get(b, (0.0, 0.0, 0.0))
            if a == c:
                out_bones[b] = a
            elif abs(a[1]) > 80.0 or abs(c[1]) > 80.0:
                out_bones[b] = (
                    a[0] + (c[0] - a[0]) * w,
                    a[1] + (c[1] - a[1]) * w,
                    a[2] + (c[2] - a[2]) * w,
                )
            else:
                qa = euler_xyz_to_quat(a[0], a[1], a[2])
                qc = euler_xyz_to_quat(c[0], c[1], c[2])
                qm = quat_slerp(qa, qc, w)
                out_bones[b] = _quat_to_euler_xyz_deg(qm)

        ro = (
            self.root_offset[0] + (other.root_offset[0] - self.root_offset[0]) * w,
            self.root_offset[1] + (other.root_offset[1] - self.root_offset[1]) * w,
            self.root_offset[2] + (other.root_offset[2] - self.root_offset[2]) * w,
        )
        return Pose(
            bones=out_bones,
            root_offset=ro,
            hand_l=self.hand_l if w < 0.5 else other.hand_l,
            hand_r=self.hand_r if w < 0.5 else other.hand_r,
            ik_weight_l=self.ik_weight_l + (other.ik_weight_l - self.ik_weight_l) * w,
            ik_weight_r=self.ik_weight_r + (other.ik_weight_r - self.ik_weight_r) * w,
        )

    def to_local_quats(
        self,
        skeleton: SkeletonData,
        *,
        scale_root_by_height: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate this pose on ``skeleton`` into ``(local_quats[J, 4], root_trans[3])`` float32.

        Each joint quaternion is the absolute local rotation ``q_rest * q_delta``;
        ``root_trans`` is the absolute pelvis local translation ``rest_trans[root] + root_offset``.
        """
        n_joints = len(skeleton.joints)
        if n_joints == 0:
            raise ValueError("SkeletonData contains zero joints.")

        eff_bones = dict(self.bones)
        if self.hand_l is not None:
            for b, ang in _expand_hand_spec(self.hand_l, "l").items():
                eff_bones.setdefault(b, ang)
        if self.hand_r is not None:
            for b, ang in _expand_hand_spec(self.hand_r, "r").items():
                eff_bones.setdefault(b, ang)

        local_quats = np.empty((n_joints, 4), dtype=np.float32)
        for j, jd in enumerate(skeleton.joints):
            rest_q = jd.rotation
            if jd.name in eff_bones:
                rx, ry, rz = eff_bones[jd.name]
                q_abs = quat_mul(rest_q, euler_xyz_to_quat(rx, ry, rz))
            else:
                q_abs = tuple(float(v) for v in quat_normalize(rest_q))  # type: ignore[assignment]
            local_quats[j] = np.asarray(q_abs, dtype=np.float32)

        root_idx = _root_joint_index(skeleton)
        base_root = np.asarray(skeleton.joints[root_idx].translation[:3], dtype=np.float64)
        sc = _skeleton_height_scale(skeleton) if scale_root_by_height else 1.0
        root_trans = (
            base_root + sc * np.asarray(self.root_offset, dtype=np.float64)
        ).astype(np.float32)

        return (
            np.ascontiguousarray(local_quats, dtype=np.float32),
            np.ascontiguousarray(root_trans, dtype=np.float32),
        )


# ============================================================================
# 5. Dense Conversion & Core C++20 Clip Operations / Algebra
# ============================================================================
def clip_to_dense(
    skeleton: SkeletonData,
    clip: AnimationClip,
    fps: int = 24,
    *,
    times: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert any ``AnimationClip`` into dense synchronized ``(times[N], rots[N, J, 4], root_trans[N, 3])``."""
    if times is not None:
        out_times = np.ascontiguousarray(times, dtype=np.float32).reshape(-1)
    else:
        t0, t1 = _clip_time_bounds(clip)
        dur = t1 - t0
        if dur <= 1e-6:
            out_times = np.array([t0], dtype=np.float32)
        else:
            n_steps = max(int(round(dur * max(int(fps), 1))), 1)
            out_times = np.linspace(t0, t1, n_steps + 1, dtype=np.float32)

    rots, root_trans = _sample_clip_at_times(skeleton, clip, out_times, wrap=False)
    return out_times, rots, root_trans


def dense_to_clip(
    skeleton: SkeletonData,
    name: str,
    times: np.ndarray,
    rots: np.ndarray,
    root_trans: Optional[np.ndarray] = None,
) -> AnimationClip:
    """Pack dense ``(times[N], rots[N, J, 4], root_trans[N, 3])`` into a glTF 2.0 ``AnimationClip``."""
    t_arr = np.ascontiguousarray(times, dtype=np.float32).reshape(-1)
    r_arr = _normalize_and_hemisphere_align(rots)
    n_frames, n_joints, _ = r_arr.shape
    if len(t_arr) != n_frames:
        raise ValueError(f"times length ({len(t_arr)}) != rots frame count ({n_frames}).")
    if n_joints != len(skeleton.joints):
        raise ValueError(f"rots joint count ({n_joints}) != skeleton joints ({len(skeleton.joints)}).")

    tracks: List[AnimationTrack] = []
    if root_trans is not None and n_joints > 0:
        rt = np.ascontiguousarray(root_trans, dtype=np.float32).reshape(n_frames, 3)
        tracks.append(
            AnimationTrack(
                joint_index=_root_joint_index(skeleton),
                path="translation",
                times=t_arr.copy(),
                values=rt.copy(),
            )
        )

    for j in range(n_joints):
        tracks.append(
            AnimationTrack(
                joint_index=j,
                path="rotation",
                times=t_arr.copy(),
                values=np.ascontiguousarray(r_arr[:, j, :], dtype=np.float32),
            )
        )

    return AnimationClip(name=str(name), tracks=tracks)


def eval_fk_batch(
    skeleton: SkeletonData,
    rots: np.ndarray,
    root_trans: Optional[np.ndarray] = None,
    compute_skin_mats: bool = False,
    *,
    lib_path: Optional[Union[Path, str]] = None,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Evaluate forward kinematics across ``N`` frames in a single native C++20 call.

    Accepts ``rots`` of shape ``(N, J, 4)`` or single-frame ``(J, 4)``.
    Returns ``world_mats`` of shape ``(N, J, 4, 4)`` (or ``(J, 4, 4)`` for single frame),
    or ``(world_mats, skin_mats)`` when ``compute_skin_mats=True``.
    """
    lib = _get_anim_lib(lib_path=lib_path)
    parents, rest_trans, _, inv_bind_mats, _ = _extract_skeleton_arrays(skeleton)
    n_joints = len(skeleton.joints)

    r_in = np.asarray(rots, dtype=np.float32)
    single_frame = (r_in.ndim == 2)
    if single_frame:
        r_batch = np.ascontiguousarray(r_in.reshape(1, n_joints, 4), dtype=np.float32)
    else:
        r_batch = np.ascontiguousarray(r_in.reshape(-1, n_joints, 4), dtype=np.float32)
    n_frames = int(r_batch.shape[0])

    f_ptr = ctypes.POINTER(ctypes.c_float)
    i32_ptr = ctypes.POINTER(ctypes.c_int32)

    rt_ptr = f_ptr()
    rt_arr: Optional[np.ndarray] = None
    if root_trans is not None:
        rt_arr = np.ascontiguousarray(root_trans, dtype=np.float32).reshape(n_frames, 3)
        rt_ptr = rt_arr.ctypes.data_as(f_ptr)

    out_world = np.empty((n_frames, n_joints, 4, 4), dtype=np.float32)
    out_skin: Optional[np.ndarray] = None
    skin_ptr = f_ptr()
    ibm_ptr = f_ptr()
    if compute_skin_mats:
        out_skin = np.empty((n_frames, n_joints, 4, 4), dtype=np.float32)
        skin_ptr = out_skin.ctypes.data_as(f_ptr)
        ibm_ptr = inv_bind_mats.ctypes.data_as(f_ptr)

    rc = int(
        lib.b2m_anim_eval_fk_batch(
            parents.ctypes.data_as(i32_ptr),
            rest_trans.ctypes.data_as(f_ptr),
            ibm_ptr,
            ctypes.c_int32(n_joints),
            r_batch.ctypes.data_as(f_ptr),
            rt_ptr,
            ctypes.c_int32(n_frames),
            out_world.ctypes.data_as(f_ptr),
            skin_ptr,
        )
    )
    if rc != 0:
        _raise_anim_error(lib, "b2m_anim_eval_fk_batch", rc)

    if single_frame:
        if compute_skin_mats:
            assert out_skin is not None
            return out_world[0], out_skin[0]
        return out_world[0]
    if compute_skin_mats:
        assert out_skin is not None
        return out_world, out_skin
    return out_world


def _common_timeline_for_pair(
    clip_a: AnimationClip,
    clip_b: AnimationClip,
    fps: int,
) -> Tuple[np.ndarray, bool, bool]:
    a0, a1 = _clip_time_bounds(clip_a)
    b0, b1 = _clip_time_bounds(clip_b)
    dur_a = max(a1 - a0, 0.0)
    dur_b = max(b1 - b0, 0.0)
    dur = max(dur_a, dur_b)
    if dur <= 1e-6:
        return np.array([0.0], dtype=np.float32), False, False
    n_steps = max(int(round(dur * max(int(fps), 1))), 1)
    times = np.linspace(0.0, dur, n_steps + 1, dtype=np.float32)
    wrap_a = dur_a > 1e-6 and (dur - dur_a) > 1e-3
    wrap_b = dur_b > 1e-6 and (dur - dur_b) > 1e-3
    return times, wrap_a, wrap_b


def _blend_dense_native(
    rots_a: np.ndarray,
    root_a: Optional[np.ndarray],
    rots_b: np.ndarray,
    root_b: Optional[np.ndarray],
    *,
    joint_mask: Optional[np.ndarray] = None,
    frame_weights: Optional[np.ndarray] = None,
    global_weight: float = 0.5,
    lib_path: Optional[Union[Path, str]] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    lib = _get_anim_lib(lib_path=lib_path)
    ra = np.ascontiguousarray(rots_a, dtype=np.float32)
    rb = np.ascontiguousarray(rots_b, dtype=np.float32)
    n_frames, n_joints, _ = ra.shape

    f_ptr = ctypes.POINTER(ctypes.c_float)

    rta_arr = np.ascontiguousarray(root_a, dtype=np.float32).reshape(n_frames, 3) if root_a is not None else None
    rtb_arr = np.ascontiguousarray(root_b, dtype=np.float32).reshape(n_frames, 3) if root_b is not None else None
    has_root = rta_arr is not None and rtb_arr is not None

    mask_arr = np.ascontiguousarray(joint_mask, dtype=np.float32).reshape(n_joints) if joint_mask is not None else None
    fw_arr = np.ascontiguousarray(frame_weights, dtype=np.float32).reshape(n_frames) if frame_weights is not None else None

    out_rots = np.empty_like(ra)
    out_root = np.empty((n_frames, 3), dtype=np.float32) if has_root else None

    rc = int(
        lib.b2m_anim_blend_clips(
            ra.ctypes.data_as(f_ptr),
            rta_arr.ctypes.data_as(f_ptr) if has_root and rta_arr is not None else f_ptr(),
            rb.ctypes.data_as(f_ptr),
            rtb_arr.ctypes.data_as(f_ptr) if has_root and rtb_arr is not None else f_ptr(),
            ctypes.c_int32(n_frames),
            ctypes.c_int32(n_joints),
            mask_arr.ctypes.data_as(f_ptr) if mask_arr is not None else f_ptr(),
            fw_arr.ctypes.data_as(f_ptr) if fw_arr is not None else f_ptr(),
            ctypes.c_float(float(global_weight)),
            out_rots.ctypes.data_as(f_ptr),
            out_root.ctypes.data_as(f_ptr) if out_root is not None else f_ptr(),
        )
    )
    if rc != 0:
        _raise_anim_error(lib, "b2m_anim_blend_clips", rc)

    return _normalize_and_hemisphere_align(out_rots), out_root


def blend_clips(
    skeleton: SkeletonData,
    clip_a: AnimationClip,
    clip_b: AnimationClip,
    weight: Union[float, Sequence[float], np.ndarray] = 0.5,
    *,
    mask: MaskSpec = "all",
    fps: int = 24,
    name: Optional[str] = None,
    lib_path: Optional[Union[Path, str]] = None,
) -> AnimationClip:
    """Blend ``clip_b`` over ``clip_a`` using native C++20 masked shortest-arc SLERP.

    Supports both scalar ``weight`` (e.g. ``1.0`` with ``mask="upper_body"`` to layer
    ``katana_slash_combo`` upper body onto ``walk_cycle`` legs) and per-frame weight arrays.
    """
    times, wrap_a, wrap_b = _common_timeline_for_pair(clip_a, clip_b, fps=fps)
    rots_a, root_a = _sample_clip_at_times(skeleton, clip_a, times, wrap=wrap_a)
    rots_b, root_b = _sample_clip_at_times(skeleton, clip_b, times, wrap=wrap_b)
    j_mask = resolve_bone_mask(skeleton, mask)

    if isinstance(weight, (int, float, np.floating, np.integer)):
        frame_w: Optional[np.ndarray] = None
        global_w = float(np.clip(weight, 0.0, 1.0))
    else:
        w_arr = np.asarray(weight, dtype=np.float32).reshape(-1)
        if len(w_arr) != len(times):
            u_src = np.linspace(0.0, 1.0, len(w_arr), dtype=np.float64)
            u_dst = np.linspace(0.0, 1.0, len(times), dtype=np.float64)
            w_arr = np.interp(u_dst, u_src, w_arr.astype(np.float64)).astype(np.float32)
        frame_w = np.ascontiguousarray(np.clip(w_arr, 0.0, 1.0), dtype=np.float32)
        global_w = 1.0

    out_rots, out_root = _blend_dense_native(
        rots_a,
        root_a,
        rots_b,
        root_b,
        joint_mask=j_mask,
        frame_weights=frame_w,
        global_weight=global_w,
        lib_path=lib_path,
    )
    out_name = name or f"{clip_a.name}_blend_{clip_b.name}"
    return dense_to_clip(skeleton, out_name, times, out_rots, out_root)


def _quintic_ramp(n: int) -> np.ndarray:
    if n <= 1:
        return np.array([1.0], dtype=np.float32)
    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    w = u * u * u * (u * (6.0 * u - 15.0) + 10.0)
    return np.ascontiguousarray(w, dtype=np.float32)


def concat_clips(
    skeleton: SkeletonData,
    clips: Sequence[AnimationClip],
    *,
    crossfade_s: float = 0.22,
    fps: int = 24,
    loop: bool = True,
    name: Optional[str] = None,
    lib_path: Optional[Union[Path, str]] = None,
) -> AnimationClip:
    """Stitch a sequence of clips with C++20 quintic-ramped crossfades."""
    if not clips:
        raise ValueError("concat_clips requires at least one AnimationClip.")
    eff_fps = max(int(fps), 1)
    dt = 1.0 / float(eff_fps)

    if len(clips) == 1:
        t0, r0, rt0 = clip_to_dense(skeleton, clips[0], fps=eff_fps)
        return dense_to_clip(skeleton, name or clips[0].name, t0, r0, rt0)

    xf_target = max(int(round(max(float(crossfade_s), 0.0) * eff_fps)), 0)

    _, acc_rots, acc_root = clip_to_dense(skeleton, clips[0], fps=eff_fps)

    for nxt_clip in clips[1:]:
        _, nxt_rots, nxt_root = clip_to_dense(skeleton, nxt_clip, fps=eff_fps)
        xf = min(xf_target, len(acc_rots) - 1, len(nxt_rots) - 1)
        if xf >= 2:
            ramp = _quintic_ramp(xf)
            blended_r, blended_rt = _blend_dense_native(
                acc_rots[-xf:],
                acc_root[-xf:],
                nxt_rots[:xf],
                nxt_root[:xf],
                joint_mask=None,
                frame_weights=ramp,
                global_weight=1.0,
                lib_path=lib_path,
            )
            assert blended_rt is not None
            acc_rots = np.concatenate([acc_rots[:-xf], blended_r, nxt_rots[xf:]], axis=0)
            acc_root = np.concatenate([acc_root[:-xf], blended_rt, nxt_root[xf:]], axis=0)
        else:
            acc_rots = np.concatenate([acc_rots, nxt_rots[1:] if len(nxt_rots) > 1 else nxt_rots], axis=0)
            acc_root = np.concatenate([acc_root, nxt_root[1:] if len(nxt_root) > 1 else nxt_root], axis=0)

    if loop and len(acc_rots) >= 4:
        xf_loop = min(max(xf_target, 2), max(len(acc_rots) // 4, 2))
        ramp = _quintic_ramp(xf_loop)
        head_r = np.tile(acc_rots[0:1], (xf_loop, 1, 1))
        head_rt = np.tile(acc_root[0:1], (xf_loop, 1))
        blended_r, blended_rt = _blend_dense_native(
            acc_rots[-xf_loop:],
            acc_root[-xf_loop:],
            head_r,
            head_rt,
            joint_mask=None,
            frame_weights=ramp,
            global_weight=1.0,
            lib_path=lib_path,
        )
        assert blended_rt is not None
        acc_rots[-xf_loop:] = blended_r
        acc_root[-xf_loop:] = blended_rt

    n_total = len(acc_rots)
    out_times = np.arange(n_total, dtype=np.float32) * np.float32(dt)
    out_name = name or "_then_".join(c.name for c in clips)
    return dense_to_clip(skeleton, out_name, out_times, acc_rots, acc_root)


def additive_layer(
    skeleton: SkeletonData,
    base_clip: AnimationClip,
    delta_clip: AnimationClip,
    *,
    ref_pose: Optional[Union[Pose, str, Mapping[str, Sequence[float]], AnimationClip]] = None,
    weight: float = 1.0,
    mask: MaskSpec = "all",
    fps: int = 24,
    name: Optional[str] = None,
    lib_path: Optional[Union[Path, str]] = None,
) -> AnimationClip:
    """Apply ``delta_clip`` additively on top of ``base_clip`` relative to ``ref_pose`` (C++20).

    When ``ref_pose`` is ``None``, uses the skeleton bind pose (``Pose.bind()``). Pass an
    explicit ``Pose``, preset name, Euler dict, or ``AnimationClip`` (uses frame 0) to
    subtract a custom reference stance.
    """
    lib = _get_anim_lib(lib_path=lib_path)
    times, wrap_base, wrap_delta = _common_timeline_for_pair(base_clip, delta_clip, fps=fps)
    base_rots, base_root = _sample_clip_at_times(skeleton, base_clip, times, wrap=wrap_base)
    add_rots, add_root = _sample_clip_at_times(skeleton, delta_clip, times, wrap=wrap_delta)

    if ref_pose is None:
        ref_rots, ref_root = Pose.bind().to_local_quats(skeleton)
    elif isinstance(ref_pose, Pose):
        ref_rots, ref_root = ref_pose.to_local_quats(skeleton)
    elif isinstance(ref_pose, AnimationClip):
        _, r_tmp, rt_tmp = clip_to_dense(skeleton, ref_pose, fps=fps, times=np.array([0.0], dtype=np.float32))
        ref_rots = np.ascontiguousarray(r_tmp[0], dtype=np.float32)
        ref_root = np.ascontiguousarray(rt_tmp[0], dtype=np.float32)
    elif isinstance(ref_pose, str):
        ref_rots, ref_root = Pose.from_preset(ref_pose).to_local_quats(skeleton)
    else:
        ref_rots, ref_root = Pose.from_dict(ref_pose).to_local_quats(skeleton)

    j_mask = resolve_bone_mask(skeleton, mask)
    n_frames, n_joints, _ = base_rots.shape
    out_rots = np.empty_like(base_rots)
    out_root = np.empty_like(base_root)

    f_ptr = ctypes.POINTER(ctypes.c_float)
    rc = int(
        lib.b2m_anim_additive_clip(
            base_rots.ctypes.data_as(f_ptr),
            base_root.ctypes.data_as(f_ptr),
            add_rots.ctypes.data_as(f_ptr),
            add_root.ctypes.data_as(f_ptr),
            ref_rots.ctypes.data_as(f_ptr),
            ref_root.ctypes.data_as(f_ptr),
            ctypes.c_int32(n_frames),
            ctypes.c_int32(n_joints),
            j_mask.ctypes.data_as(f_ptr),
            ctypes.c_float(float(weight)),
            out_rots.ctypes.data_as(f_ptr),
            out_root.ctypes.data_as(f_ptr),
        )
    )
    if rc != 0:
        _raise_anim_error(lib, "b2m_anim_additive_clip", rc)

    out_name = name or f"{base_clip.name}_add_{delta_clip.name}"
    return dense_to_clip(skeleton, out_name, times, out_rots, out_root)


def mirror_clip(
    skeleton: SkeletonData,
    clip: AnimationClip,
    *,
    fps: int = 24,
    name: Optional[str] = None,
    lib_path: Optional[Union[Path, str]] = None,
) -> AnimationClip:
    """Mirror ``clip`` across the sagittal YZ plane with exact L<->R bone swapping (C++20)."""
    lib = _get_anim_lib(lib_path=lib_path)
    times, in_rots, in_root = clip_to_dense(skeleton, clip, fps=fps)
    _, _, rest_rot, _, _ = _extract_skeleton_arrays(skeleton)
    mirror_map = _build_mirror_map(skeleton)

    n_frames, n_joints, _ = in_rots.shape
    out_rots = np.empty_like(in_rots)
    out_root = np.empty_like(in_root)

    f_ptr = ctypes.POINTER(ctypes.c_float)
    i32_ptr = ctypes.POINTER(ctypes.c_int32)
    rc = int(
        lib.b2m_anim_mirror_clip(
            in_rots.ctypes.data_as(f_ptr),
            in_root.ctypes.data_as(f_ptr),
            rest_rot.ctypes.data_as(f_ptr),
            mirror_map.ctypes.data_as(i32_ptr),
            ctypes.c_int32(n_frames),
            ctypes.c_int32(n_joints),
            out_rots.ctypes.data_as(f_ptr),
            out_root.ctypes.data_as(f_ptr),
        )
    )
    if rc != 0:
        _raise_anim_error(lib, "b2m_anim_mirror_clip", rc)

    return dense_to_clip(skeleton, name or f"{clip.name}_mirrored", times, out_rots, out_root)


def _smooth_dense_inplace(
    rots: np.ndarray,
    root_trans: Optional[np.ndarray],
    *,
    passes: int = 1,
    strength: float = 0.75,
    loop: bool = True,
    lib_path: Optional[Union[Path, str]] = None,
) -> None:
    if len(rots) < 3 or int(passes) <= 0 or float(strength) <= 0.0:
        return
    lib = _get_anim_lib(lib_path=lib_path)
    n_frames, n_joints, _ = rots.shape
    f_ptr = ctypes.POINTER(ctypes.c_float)
    rc = int(
        lib.b2m_anim_smooth_clip(
            rots.ctypes.data_as(f_ptr),
            root_trans.ctypes.data_as(f_ptr) if root_trans is not None else f_ptr(),
            ctypes.c_int32(n_frames),
            ctypes.c_int32(n_joints),
            ctypes.c_int32(int(passes)),
            ctypes.c_float(float(np.clip(strength, 0.0, 1.0))),
            ctypes.c_int32(1 if loop else 0),
        )
    )
    if rc != 0:
        _raise_anim_error(lib, "b2m_anim_smooth_clip", rc)


def smooth_clip(
    skeleton: SkeletonData,
    clip: AnimationClip,
    *,
    passes: int = 1,
    strength: float = 0.75,
    loop: bool = True,
    fps: int = 24,
    name: Optional[str] = None,
    lib_path: Optional[Union[Path, str]] = None,
) -> AnimationClip:
    """Apply C++20 zero-phase geodesic Savitzky-Golay / Laplacian smoothing to ``clip``."""
    times, rots, root_trans = clip_to_dense(skeleton, clip, fps=fps)
    _smooth_dense_inplace(
        rots,
        root_trans,
        passes=passes,
        strength=strength,
        loop=loop,
        lib_path=lib_path,
    )
    return dense_to_clip(skeleton, name or f"{clip.name}_smooth", times, rots, root_trans)


def _spring_dense_inplace(
    skeleton: SkeletonData,
    rots: np.ndarray,
    *,
    mask: MaskSpec = "torso",
    freq_hz: float = 4.5,
    damping_ratio: float = 0.72,
    dt_s: float = 1.0 / 24.0,
    loop: bool = True,
    lib_path: Optional[Union[Path, str]] = None,
) -> None:
    if len(rots) < 2:
        return
    lib = _get_anim_lib(lib_path=lib_path)
    j_mask = resolve_bone_mask(skeleton, mask)
    n_frames, n_joints, _ = rots.shape
    f_ptr = ctypes.POINTER(ctypes.c_float)
    rc = int(
        lib.b2m_anim_spring_follow(
            rots.ctypes.data_as(f_ptr),
            ctypes.c_int32(n_frames),
            ctypes.c_int32(n_joints),
            j_mask.ctypes.data_as(f_ptr),
            ctypes.c_float(max(float(freq_hz), 0.1)),
            ctypes.c_float(max(float(damping_ratio), 0.05)),
            ctypes.c_float(max(float(dt_s), 1e-4)),
            ctypes.c_int32(1 if loop else 0),
        )
    )
    if rc != 0:
        _raise_anim_error(lib, "b2m_anim_spring_follow", rc)


def apply_spring_follow(
    skeleton: SkeletonData,
    clip: AnimationClip,
    *,
    mask: MaskSpec = "torso",
    freq_hz: float = 4.5,
    damping_ratio: float = 0.72,
    loop: bool = True,
    fps: int = 24,
    name: Optional[str] = None,
    lib_path: Optional[Union[Path, str]] = None,
) -> AnimationClip:
    """Apply C++20 2nd-order critically/under-damped angular spring follow-through to masked joints."""
    times, rots, root_trans = clip_to_dense(skeleton, clip, fps=fps)
    dt_s = float(times[1] - times[0]) if len(times) >= 2 else (1.0 / max(float(fps), 1.0))
    _spring_dense_inplace(
        skeleton,
        rots,
        mask=mask,
        freq_hz=freq_hz,
        damping_ratio=damping_ratio,
        dt_s=dt_s,
        loop=loop,
        lib_path=lib_path,
    )
    return dense_to_clip(skeleton, name or f"{clip.name}_spring", times, rots, root_trans)


def _default_chain_weights(chain_len: int) -> np.ndarray:
    if chain_len <= 0:
        return np.zeros(0, dtype=np.float32)
    if chain_len == 4:
        return np.array([0.15, 0.25, 0.25, 0.35], dtype=np.float32)
    raw = np.arange(1, chain_len + 1, dtype=np.float64)
    return np.ascontiguousarray((raw / np.sum(raw)).astype(np.float32))


def _look_at_dense_inplace(
    skeleton: SkeletonData,
    times: np.ndarray,
    rots: np.ndarray,
    root_trans: np.ndarray,
    target: Union[Sequence[float], np.ndarray, Callable[..., Sequence[float]]],
    *,
    weight: float = 0.75,
    max_angle_deg: float = 55.0,
    chain: Sequence[str] = ("spine", "chest", "neck", "head"),
    forward_axis_local: Tuple[float, float, float] = (0.0, 0.0, 1.0),
    chain_weights: Optional[Sequence[float]] = None,
    lib_path: Optional[Union[Path, str]] = None,
) -> None:
    lib = _get_anim_lib(lib_path=lib_path)
    parents, rest_trans, _, _, _ = _extract_skeleton_arrays(skeleton)
    n_joints = len(skeleton.joints)

    c_indices: List[int] = []
    c_weights_filtered: List[float] = []
    for k, bname in enumerate(chain):
        idx = _find_joint_optional(skeleton, str(bname))
        if idx >= 0:
            c_indices.append(idx)
            if chain_weights is not None and k < len(chain_weights):
                c_weights_filtered.append(float(chain_weights[k]))
    if not c_indices:
        raise ValueError(f"None of the look-at chain joints {tuple(chain)} exist in skeleton.")

    chain_idx_arr = np.ascontiguousarray(c_indices, dtype=np.int32)
    if chain_weights is not None and len(c_weights_filtered) == len(c_indices):
        cw_raw = np.asarray(c_weights_filtered, dtype=np.float64)
        cw_sum = float(np.sum(cw_raw))
        cw_arr = np.ascontiguousarray((cw_raw / cw_sum if cw_sum > 1e-8 else cw_raw).astype(np.float32))
    else:
        cw_arr = _default_chain_weights(len(c_indices))

    fwd_arr = np.ascontiguousarray(forward_axis_local, dtype=np.float32).reshape(3)
    arity = _callable_arity(target)
    needs_wm = callable(target) and (arity is None or arity >= 3)
    all_wm = eval_fk_batch(skeleton, rots, root_trans, compute_skin_mats=False, lib_path=lib_path) if needs_wm else None

    f_ptr = ctypes.POINTER(ctypes.c_float)
    i32_ptr = ctypes.POINTER(ctypes.c_int32)

    for f in range(len(rots)):
        wm_f = all_wm[f] if all_wm is not None else None
        tgt = _eval_vec3_spec(target, f, float(times[f]), wm_f, arity)
        rc = int(
            lib.b2m_anim_solve_look_at(
                parents.ctypes.data_as(i32_ptr),
                rest_trans.ctypes.data_as(f_ptr),
                ctypes.c_int32(n_joints),
                chain_idx_arr.ctypes.data_as(i32_ptr),
                cw_arr.ctypes.data_as(f_ptr),
                ctypes.c_int32(len(chain_idx_arr)),
                tgt.ctypes.data_as(f_ptr),
                fwd_arr.ctypes.data_as(f_ptr),
                ctypes.c_float(float(max_angle_deg)),
                ctypes.c_float(float(np.clip(weight, 0.0, 1.0))),
                rots[f].ctypes.data_as(f_ptr),
                root_trans[f].ctypes.data_as(f_ptr),
            )
        )
        if rc != 0:
            _raise_anim_error(lib, f"b2m_anim_solve_look_at(frame={f})", rc)


def apply_look_at(
    skeleton: SkeletonData,
    clip: AnimationClip,
    target: Union[Sequence[float], np.ndarray, Callable[..., Sequence[float]]],
    *,
    weight: float = 0.75,
    max_angle_deg: float = 55.0,
    chain: Sequence[str] = ("spine", "chest", "neck", "head"),
    forward_axis_local: Tuple[float, float, float] = (0.0, 0.0, 1.0),
    chain_weights: Optional[Sequence[float]] = None,
    fps: int = 24,
    name: Optional[str] = None,
    lib_path: Optional[Union[Path, str]] = None,
) -> AnimationClip:
    """Apply C++20 damped Look-At/Aim IK along ``chain`` toward ``target`` across all frames."""
    times, rots, root_trans = clip_to_dense(skeleton, clip, fps=fps)
    _look_at_dense_inplace(
        skeleton,
        times,
        rots,
        root_trans,
        target,
        weight=weight,
        max_angle_deg=max_angle_deg,
        chain=chain,
        forward_axis_local=forward_axis_local,
        chain_weights=chain_weights,
        lib_path=lib_path,
    )
    return dense_to_clip(skeleton, name or f"{clip.name}_lookat", times, rots, root_trans)


def _ground_feet_dense_inplace(
    skeleton: SkeletonData,
    times: np.ndarray,
    rots: np.ndarray,
    root_trans: np.ndarray,
    *,
    floor_y: Optional[float] = None,
    lock_height_thresh_m: float = 0.018,
    lock_speed_thresh_m_s: float = 0.18,
    lib_path: Optional[Union[Path, str]] = None,
) -> None:
    if len(rots) == 0:
        return
    lib = _get_anim_lib(lib_path=lib_path)
    parents, rest_trans, rest_rot, _, _ = _extract_skeleton_arrays(skeleton)
    n_joints = len(skeleton.joints)

    thigh_l = _find_joint_optional(skeleton, "thigh_l")
    shin_l = _find_joint_optional(skeleton, "shin_l")
    foot_l = _find_joint_optional(skeleton, "foot_l")
    thigh_r = _find_joint_optional(skeleton, "thigh_r")
    shin_r = _find_joint_optional(skeleton, "shin_r")
    foot_r = _find_joint_optional(skeleton, "foot_r")

    eff_floor = _default_foot_floor_y(skeleton) if floor_y is None else float(floor_y)
    dt_s = float(times[1] - times[0]) if len(times) >= 2 else (1.0 / 24.0)

    f_ptr = ctypes.POINTER(ctypes.c_float)
    i32_ptr = ctypes.POINTER(ctypes.c_int32)
    rc = int(
        lib.b2m_anim_ground_feet(
            parents.ctypes.data_as(i32_ptr),
            rest_trans.ctypes.data_as(f_ptr),
            rest_rot.ctypes.data_as(f_ptr),
            ctypes.c_int32(n_joints),
            ctypes.c_int32(thigh_l),
            ctypes.c_int32(shin_l),
            ctypes.c_int32(foot_l),
            ctypes.c_int32(thigh_r),
            ctypes.c_int32(shin_r),
            ctypes.c_int32(foot_r),
            ctypes.c_float(eff_floor),
            ctypes.c_float(float(lock_height_thresh_m)),
            ctypes.c_float(float(lock_speed_thresh_m_s)),
            ctypes.c_float(max(dt_s, 1e-4)),
            ctypes.c_int32(len(rots)),
            rots.ctypes.data_as(f_ptr),
            root_trans.ctypes.data_as(f_ptr),
        )
    )
    if rc != 0:
        _raise_anim_error(lib, "b2m_anim_ground_feet", rc)


def ground_clip_feet(
    skeleton: SkeletonData,
    clip: AnimationClip,
    *,
    floor_y: Optional[float] = None,
    lock_height_thresh_m: float = 0.018,
    lock_speed_thresh_m_s: float = 0.18,
    fps: int = 24,
    name: Optional[str] = None,
    lib_path: Optional[Union[Path, str]] = None,
) -> AnimationClip:
    """Enforce zero floor penetration and stance foot contact locking via C++20 leg IK."""
    times, rots, root_trans = clip_to_dense(skeleton, clip, fps=fps)
    _ground_feet_dense_inplace(
        skeleton,
        times,
        rots,
        root_trans,
        floor_y=floor_y,
        lock_height_thresh_m=lock_height_thresh_m,
        lock_speed_thresh_m_s=lock_speed_thresh_m_s,
        lib_path=lib_path,
    )
    return dense_to_clip(skeleton, name or f"{clip.name}_grounded", times, rots, root_trans)


def retime_clip(
    clip: AnimationClip,
    *,
    speed: float = 1.0,
    target_duration: Optional[float] = None,
    name: Optional[str] = None,
) -> AnimationClip:
    """Scale playback speed or stretch/compress ``clip`` to an exact ``target_duration`` (seconds)."""
    t0, t1 = _clip_time_bounds(clip)
    cur_dur = t1 - t0
    if target_duration is not None:
        td = float(target_duration)
        if td <= 0.0:
            raise ValueError(f"target_duration must be positive, got {target_duration}.")
        scale = (td / cur_dur) if cur_dur > 1e-8 else 1.0
    else:
        sp = float(speed)
        if sp <= 0.0:
            raise ValueError(f"speed must be positive, got {speed}.")
        scale = 1.0 / sp

    out_tracks: List[AnimationTrack] = []
    for tr in clip.tracks:
        ts = np.asarray(tr.times, dtype=np.float64)
        new_ts = ((ts - t0) * scale).astype(np.float32)
        out_tracks.append(
            AnimationTrack(
                joint_index=int(tr.joint_index),
                path=str(tr.path),
                times=new_ts,
                values=np.asarray(tr.values, dtype=np.float32).copy(),
            )
        )
    return AnimationClip(name=name or clip.name, tracks=out_tracks)


def slice_clip(
    skeleton: SkeletonData,
    clip: AnimationClip,
    t_start: float,
    t_end: float,
    *,
    fps: int = 24,
    name: Optional[str] = None,
) -> AnimationClip:
    """Extract a time-rebased sub-clip over ``[t_start, t_end]`` seconds."""
    ts0 = float(t_start)
    ts1 = float(t_end)
    if ts1 < ts0:
        raise ValueError(f"t_end ({ts1}) must be >= t_start ({ts0}).")
    span = ts1 - ts0
    if span <= 1e-6:
        sample_times = np.array([ts0], dtype=np.float32)
        out_times = np.array([0.0], dtype=np.float32)
    else:
        n_steps = max(int(round(span * max(int(fps), 1))), 1)
        sample_times = np.linspace(ts0, ts1, n_steps + 1, dtype=np.float32)
        out_times = np.linspace(0.0, span, n_steps + 1, dtype=np.float32)

    rots, root_trans = _sample_clip_at_times(skeleton, clip, sample_times, wrap=False)
    return dense_to_clip(skeleton, name or f"{clip.name}_slice", out_times, rots, root_trans)


def clip_metrics(
    skeleton: SkeletonData,
    clip: AnimationClip,
    *,
    floor_y: Optional[float] = None,
    fps: int = 24,
    lib_path: Optional[Union[Path, str]] = None,
) -> Dict[str, Any]:
    """Evaluate C++20 motion quality, velocity, loop seam, and floor-penetration diagnostics."""
    lib = _get_anim_lib(lib_path=lib_path)
    times, rots, root_trans = clip_to_dense(skeleton, clip, fps=fps)
    parents, rest_trans, _, _, _ = _extract_skeleton_arrays(skeleton)
    n_joints = len(skeleton.joints)
    n_frames = int(len(times))

    foot_l = _find_joint_optional(skeleton, "foot_l")
    foot_r = _find_joint_optional(skeleton, "foot_r")
    eff_floor = _default_foot_floor_y(skeleton) if floor_y is None else float(floor_y)

    c_metrics = CAnimMetrics()
    f_ptr = ctypes.POINTER(ctypes.c_float)
    i32_ptr = ctypes.POINTER(ctypes.c_int32)
    rc = int(
        lib.b2m_anim_clip_metrics(
            parents.ctypes.data_as(i32_ptr),
            rest_trans.ctypes.data_as(f_ptr),
            ctypes.c_int32(n_joints),
            ctypes.c_int32(foot_l),
            ctypes.c_int32(foot_r),
            ctypes.c_float(eff_floor),
            rots.ctypes.data_as(f_ptr),
            root_trans.ctypes.data_as(f_ptr),
            times.ctypes.data_as(f_ptr),
            ctypes.c_int32(n_frames),
            ctypes.byref(c_metrics),
        )
    )
    if rc != 0:
        _raise_anim_error(lib, "b2m_anim_clip_metrics", rc)

    wj = int(c_metrics.worst_joint_index)
    worst_jname = skeleton.joints[wj].name if 0 <= wj < n_joints else ""

    return {
        "name": clip.name,
        "n_frames": n_frames,
        "duration_s": round(float(times[-1] - times[0]) if n_frames > 1 else 0.0, 5),
        "fps": float(fps),
        "floor_y": round(float(eff_floor), 5),
        "max_joint_delta_deg": round(float(c_metrics.max_joint_delta_deg), 4),
        "max_joint_vel_deg_s": round(float(c_metrics.max_joint_vel_deg_s), 4),
        "max_pelvis_step_mm": round(float(c_metrics.max_pelvis_step_mm), 4),
        "max_pelvis_vel_m_s": round(float(c_metrics.max_pelvis_vel_m_s), 4),
        "loop_seam_rot_deg": round(float(c_metrics.loop_seam_rot_deg), 4),
        "loop_seam_pos_mm": round(float(c_metrics.loop_seam_pos_mm), 4),
        "max_floor_pen_mm": round(float(c_metrics.max_floor_pen_mm), 4),
        "worst_joint_index": wj,
        "worst_joint_name": worst_jname,
        "worst_frame_index": int(c_metrics.worst_frame_index),
    }


def from_combat_move(
    skeleton: SkeletonData,
    move: str = "katana_slash_combo",
    **kwargs: Any,
) -> AnimationClip:
    """Build a looping martial-arts combat ``AnimationClip`` via ``combat.build_combat_animation``."""
    return build_combat_animation(skeleton, move=move, **kwargs)


def from_rig_clip(
    skeleton: SkeletonData,
    clip_name: str = "idle_breathe",
    **kwargs: Any,
) -> AnimationClip:
    """Build a procedural looping ``AnimationClip`` via ``rig.build_animation_clip``."""
    return build_animation_clip(skeleton, name=clip_name, **kwargs)


# ============================================================================
# 6. Fluent Keyframe Authoring (`Keyframe`, `ClipBuilder` / `Clip`)
# ============================================================================
_LIMB_CHAINS: Dict[str, Tuple[str, str, str, int]] = {
    "arm_l": ("upper_arm_l", "forearm_l", "hand_l", 1),
    "arm_r": ("upper_arm_r", "forearm_r", "hand_r", 2),
    "leg_l": ("thigh_l", "shin_l", "foot_l", 0),
    "leg_r": ("thigh_r", "shin_r", "foot_r", 0),
}


@dataclass(frozen=True)
class Keyframe:
    """Single authored pose keyframe inside a ``ClipBuilder`` timeline."""

    time_s: float
    pose: Pose
    easing: str = "squad"
    hold: float = 0.0


@dataclass(frozen=True)
class _TwoHandIkPass:
    weapon_type: str
    grip_radius_m: float
    secondary_grip_local: Optional[Tuple[float, float, float]]
    ulnar_deg: Optional[float]
    side: str
    primary_bone: str
    default_weight: float


@dataclass(frozen=True)
class _LimbIkPass:
    limb: str
    target: Any
    weight: Any
    pole_hint: Any
    adaptive_mode: Optional[int]


@dataclass(frozen=True)
class _LookAtPass:
    target: Any
    weight: float
    max_angle_deg: float
    chain: Tuple[str, ...]
    forward_axis_local: Tuple[float, float, float]
    chain_weights: Optional[Tuple[float, ...]]


@dataclass(frozen=True)
class _FootGroundPass:
    floor_y: Optional[float]
    lock_height_thresh_m: float
    lock_speed_thresh_m_s: float


@dataclass(frozen=True)
class _SpringPass:
    mask: MaskSpec
    freq_hz: float
    damping_ratio: float


@dataclass(frozen=True)
class _SmoothPass:
    passes: int
    strength: float


class ClipBuilder:
    """Fluent keyframe-to-glTF animation builder powered by the C++20 animation core.

    Example::

        clip = (
            Clip("hero_slash", fps=24, loop=True)
            .at(0.0, Pose.from_preset("sword_ready"), easing="ease_in")
            .at(0.5, windup_pose, easing="ease_strike")
            .at(0.9, impact_pose, easing="smooth", hold=0.18)
            .at(1.8, Pose.from_preset("sword_ready"))
            .with_two_hand_ik("katana")
            .with_foot_grounding()
            .with_secondary_spring("torso", freq_hz=4.5, damping_ratio=0.72)
            .with_smoothing(passes=1, strength=0.65)
            .bake(skeleton)
        )
    """

    def __init__(self, name: str, fps: int = 24, loop: bool = True) -> None:
        self.name = str(name)
        self.fps = max(int(fps), 1)
        self.loop = bool(loop)
        self._keyframes: List[Keyframe] = []
        self._two_hand_ik: Optional[_TwoHandIkPass] = None
        self._limb_iks: List[_LimbIkPass] = []
        self._look_ats: List[_LookAtPass] = []
        self._foot_ground: Optional[_FootGroundPass] = None
        self._springs: List[_SpringPass] = []
        self._smooths: List[_SmoothPass] = []

    @property
    def keyframes(self) -> Tuple[Keyframe, ...]:
        return tuple(self._keyframes)

    def at(
        self,
        time_s: float,
        pose: Union[Pose, str, Mapping[str, Sequence[float]]],
        easing: str = "squad",
        hold: float = 0.0,
    ) -> "ClipBuilder":
        """Add a keyframe at ``time_s`` seconds.

        ``pose`` may be a ``Pose``, a preset/combat-move name, or an Euler-degree dict.
        ``easing`` supports ``linear``, ``smooth``, ``quintic``, ``ease_in``, ``ease_out``,
        ``ease_strike``, ``hold``, and ``squad`` (C^1 Shoemake SQUAD + PCHIP).
        When ``hold > 0``, inserts a clean hit-stop hold keyframe at ``time_s + hold``.
        """
        resolve_easing(easing)  # validate eagerly
        if isinstance(pose, Pose):
            p = pose
        elif isinstance(pose, str):
            p = Pose.from_preset(pose)
        else:
            p = Pose.from_dict(pose)

        t = float(time_s)
        h = max(float(hold), 0.0)
        if h > 1e-6:
            self._keyframes.append(Keyframe(time_s=t, pose=p, easing="hold", hold=h))
            self._keyframes.append(Keyframe(time_s=t + h, pose=p, easing=easing, hold=0.0))
        else:
            self._keyframes.append(Keyframe(time_s=t, pose=p, easing=easing, hold=0.0))
        return self

    def with_two_hand_ik(
        self,
        weapon_type: str = "katana",
        grip_radius_m: float = 0.016,
        secondary_grip_local: Optional[Tuple[float, float, float]] = None,
        ulnar_deg: Optional[float] = None,
        *,
        side: str = "l",
        primary_bone: str = "hand_r",
        default_weight: float = 1.0,
    ) -> "ClipBuilder":
        """Enable pole-safe 2-bone off-hand IK locking onto the weapon's lower hilt."""
        resolve_weapon_profile(weapon_type)  # validate eagerly
        self._two_hand_ik = _TwoHandIkPass(
            weapon_type=weapon_type,
            grip_radius_m=float(grip_radius_m),
            secondary_grip_local=(
                (float(secondary_grip_local[0]), float(secondary_grip_local[1]), float(secondary_grip_local[2]))
                if secondary_grip_local is not None
                else None
            ),
            ulnar_deg=float(ulnar_deg) if ulnar_deg is not None else None,
            side=side.strip().lower(),
            primary_bone=primary_bone,
            default_weight=float(np.clip(default_weight, 0.0, 1.0)),
        )
        return self

    def with_limb_ik(
        self,
        limb: str,
        target_fn_or_xyz: Union[Sequence[float], np.ndarray, Callable[..., Sequence[float]]],
        weight: Union[float, Sequence[float], Callable[..., float]] = 1.0,
        pole_hint: Optional[Union[Sequence[float], np.ndarray, Callable[..., Sequence[float]]]] = None,
        *,
        adaptive_mode: Optional[int] = None,
    ) -> "ClipBuilder":
        """Add a C++20 2-bone IK constraint on ``arm_l``, ``arm_r``, ``leg_l``, or ``leg_r``."""
        key = (limb or "").strip().lower()
        if key not in _LIMB_CHAINS:
            avail = ", ".join(sorted(_LIMB_CHAINS.keys()))
            raise ValueError(f"Unknown limb '{limb}'. Available: {avail}")
        self._limb_iks.append(
            _LimbIkPass(
                limb=key,
                target=target_fn_or_xyz,
                weight=weight,
                pole_hint=pole_hint,
                adaptive_mode=adaptive_mode,
            )
        )
        return self

    def with_look_at(
        self,
        target: Union[Sequence[float], np.ndarray, Callable[..., Sequence[float]]],
        weight: float = 0.75,
        max_angle_deg: float = 55.0,
        chain: Sequence[str] = ("spine", "chest", "neck", "head"),
        *,
        forward_axis_local: Tuple[float, float, float] = (0.0, 0.0, 1.0),
        chain_weights: Optional[Sequence[float]] = None,
    ) -> "ClipBuilder":
        """Add a C++20 damped Look-At / Aim IK pass over ``chain``."""
        self._look_ats.append(
            _LookAtPass(
                target=target,
                weight=float(np.clip(weight, 0.0, 1.0)),
                max_angle_deg=float(max_angle_deg),
                chain=tuple(str(c) for c in chain),
                forward_axis_local=(
                    float(forward_axis_local[0]),
                    float(forward_axis_local[1]),
                    float(forward_axis_local[2]),
                ),
                chain_weights=tuple(float(w) for w in chain_weights) if chain_weights is not None else None,
            )
        )
        return self

    def with_foot_grounding(
        self,
        floor_y: Optional[float] = None,
        lock_height_thresh_m: float = 0.018,
        lock_speed_thresh_m_s: float = 0.18,
    ) -> "ClipBuilder":
        """Enable C++20 floor grounding and stance foot contact locking."""
        self._foot_ground = _FootGroundPass(
            floor_y=float(floor_y) if floor_y is not None else None,
            lock_height_thresh_m=float(lock_height_thresh_m),
            lock_speed_thresh_m_s=float(lock_speed_thresh_m_s),
        )
        return self

    def with_secondary_spring(
        self,
        mask: MaskSpec = "torso",
        freq_hz: float = 4.5,
        damping_ratio: float = 0.72,
    ) -> "ClipBuilder":
        """Add a C++20 2nd-order angular spring follow-through pass on masked bones."""
        self._springs.append(
            _SpringPass(
                mask=mask,
                freq_hz=float(freq_hz),
                damping_ratio=float(damping_ratio),
            )
        )
        return self

    def with_smoothing(self, passes: int = 1, strength: float = 0.65) -> "ClipBuilder":
        """Add a C++20 zero-phase geodesic smoothing pass."""
        self._smooths.append(_SmoothPass(passes=int(passes), strength=float(strength)))
        return self

    def _apply_two_hand_ik_pass(
        self,
        skeleton: SkeletonData,
        kf_times: np.ndarray,
        kf_list: Sequence[Keyframe],
        out_times: np.ndarray,
        rots: np.ndarray,
        root_trans: np.ndarray,
        cfg: _TwoHandIkPass,
        lib_path: Optional[Union[Path, str]],
    ) -> None:
        joint_map = {j.name: i for i, j in enumerate(skeleton.joints)}
        off_hand = f"hand_{cfg.side}"
        if cfg.primary_bone not in joint_map or off_hand not in joint_map:
            return

        profile = resolve_weapon_profile(cfg.weapon_type)
        eff_ulnar = profile.ulnar_deg if cfg.ulnar_deg is None else cfg.ulnar_deg
        sec_local = np.array(
            cfg.secondary_grip_local
            if cfg.secondary_grip_local is not None
            else (0.0, -max(profile.two_hand_gap, 0.115), 0.0),
            dtype=np.float64,
        )
        sec_h = np.array([sec_local[0], sec_local[1], sec_local[2], 1.0], dtype=np.float64)

        # Derive per-frame IK weight from keyframe pose weights (or default_weight if none set)
        kf_weights = np.array(
            [kf.pose.ik_weight_l if cfg.side == "l" else kf.pose.ik_weight_r for kf in kf_list],
            dtype=np.float64,
        )
        if float(np.max(kf_weights)) > 1e-4:
            frame_weights = np.interp(out_times.astype(np.float64), kf_times.astype(np.float64), kf_weights)
        else:
            frame_weights = np.full(len(out_times), cfg.default_weight, dtype=np.float64)

        active = np.where(frame_weights > 0.01)[0]
        if len(active) == 0:
            return

        # Batch FK across all frames in one native C++20 call (fast!)
        all_wm = eval_fk_batch(skeleton, rots, root_trans, compute_skin_mats=False, lib_path=lib_path)

        up_name = f"upper_arm_{cfg.side}"
        fa_name = f"forearm_{cfg.side}"
        ha_name = f"hand_{cfg.side}"
        arm_bones = (up_name, fa_name, ha_name)

        for f in active:
            ik_w = float(np.clip(frame_weights[f], 0.0, 1.0))
            wm_f = all_wm[f]
            W_sock = compute_wrist_aligned_socket(
                skeleton,
                cfg.primary_bone,
                wm_f,
                weapon_type=cfg.weapon_type,
                ulnar_deg=eff_ulnar,
                grip_radius_m=cfg.grip_radius_m,
            )
            target_palm = (W_sock @ sec_h)[:3]
            target_grip_axis = W_sock[:3, 1].copy()

            fk_quats: Dict[str, Tuple[float, float, float, float]] = {}
            for bn in arm_bones:
                j_idx = joint_map[bn]
                rest_q = skeleton.joints[j_idx].rotation
                fk_quats[bn] = quat_mul(quat_conj(rest_q), rots[f, j_idx])

            ik_quats = solve_arm_ik_2bone(
                skeleton,
                wm_f,
                side=cfg.side,
                target_palm_world=target_palm,
                target_grip_axis_world=target_grip_axis,
                target_edge_axis_world=None,
                grip_radius_m=cfg.grip_radius_m,
                ik_weight=ik_w,
                fk_quats=fk_quats,
            )
            for bn, q_delta in ik_quats.items():
                j_idx = joint_map[bn]
                rest_q = skeleton.joints[j_idx].rotation
                rots[f, j_idx] = np.asarray(quat_mul(rest_q, q_delta), dtype=np.float32)

    def _apply_limb_ik_pass(
        self,
        skeleton: SkeletonData,
        out_times: np.ndarray,
        rots: np.ndarray,
        root_trans: np.ndarray,
        cfg: _LimbIkPass,
        lib_path: Optional[Union[Path, str]],
    ) -> None:
        lib = _get_anim_lib(lib_path=lib_path)
        parents, rest_trans, rest_rot, _, _ = _extract_skeleton_arrays(skeleton)
        n_joints = len(skeleton.joints)

        up_name, mid_name, end_name, default_adaptive = _LIMB_CHAINS[cfg.limb]
        idx_upper = skeleton.joint_index(up_name)
        idx_mid = skeleton.joint_index(mid_name)
        idx_end = skeleton.joint_index(end_name)
        chest_idx = _find_joint_optional(skeleton, "chest")
        if chest_idx < 0:
            chest_idx = _root_joint_index(skeleton)

        if cfg.adaptive_mode is not None:
            eff_adaptive = int(cfg.adaptive_mode)
        elif cfg.pole_hint is not None:
            eff_adaptive = 0
        else:
            eff_adaptive = default_adaptive

        tgt_arity = _callable_arity(cfg.target)
        pole_arity = _callable_arity(cfg.pole_hint)
        w_arity = _callable_arity(cfg.weight)

        needs_wm = (
            (callable(cfg.target) and (tgt_arity is None or tgt_arity >= 3))
            or (callable(cfg.pole_hint) and (pole_arity is None or pole_arity >= 3))
        )
        all_wm = eval_fk_batch(skeleton, rots, root_trans, compute_skin_mats=False, lib_path=lib_path) if needs_wm else None

        f_ptr = ctypes.POINTER(ctypes.c_float)
        i32_ptr = ctypes.POINTER(ctypes.c_int32)

        n_frames = len(rots)
        for f in range(n_frames):
            t = float(out_times[f])
            wm_f = all_wm[f] if all_wm is not None else None
            tgt = _eval_vec3_spec(cfg.target, f, t, wm_f, tgt_arity)

            pole_arr: Optional[np.ndarray] = None
            pole_ptr = f_ptr()
            if cfg.pole_hint is not None:
                pole_arr = _eval_vec3_spec(cfg.pole_hint, f, t, wm_f, pole_arity)
                pole_ptr = pole_arr.ctypes.data_as(f_ptr)

            if callable(cfg.weight):
                if w_arity == 1:
                    w_val = float(cfg.weight(t))
                elif w_arity == 2:
                    w_val = float(cfg.weight(f, t))
                else:
                    w_val = float(cfg.weight(f, t, wm_f))
            elif isinstance(cfg.weight, (int, float, np.floating, np.integer)):
                w_val = float(cfg.weight)
            else:
                w_seq = np.asarray(cfg.weight, dtype=np.float64).reshape(-1)
                w_val = float(w_seq[min(f, len(w_seq) - 1)])
            w_val = float(np.clip(w_val, 0.0, 1.0))
            if w_val <= 1e-4:
                continue

            rc = int(
                lib.b2m_anim_solve_2bone_ik(
                    parents.ctypes.data_as(i32_ptr),
                    rest_trans.ctypes.data_as(f_ptr),
                    rest_rot.ctypes.data_as(f_ptr),
                    ctypes.c_int32(n_joints),
                    ctypes.c_int32(idx_upper),
                    ctypes.c_int32(idx_mid),
                    ctypes.c_int32(idx_end),
                    tgt.ctypes.data_as(f_ptr),
                    pole_ptr,
                    ctypes.c_int32(eff_adaptive),
                    ctypes.c_int32(chest_idx),
                    ctypes.c_float(w_val),
                    rots[f].ctypes.data_as(f_ptr),
                    root_trans[f].ctypes.data_as(f_ptr),
                )
            )
            if rc != 0:
                _raise_anim_error(lib, f"b2m_anim_solve_2bone_ik({cfg.limb}, frame={f})", rc)

    def bake(
        self,
        skeleton: SkeletonData,
        *,
        lib_path: Optional[Union[Path, str]] = None,
    ) -> AnimationClip:
        """Sample keyframes via C++20 SQUAD/PCHIP, run all IK & dynamics passes, and emit glTF 2.0 ``AnimationClip``."""
        if not self._keyframes:
            raise ValueError(f"ClipBuilder '{self.name}' has no keyframes; add at least one via .at(...).")

        lib = _get_anim_lib(lib_path=lib_path)
        n_joints = len(skeleton.joints)
        if n_joints == 0:
            raise ValueError("SkeletonData contains zero joints.")

        # Sort keyframes stably by time and guarantee strictly increasing timestamps
        kf_sorted = sorted(self._keyframes, key=lambda kf: kf.time_s)
        if len(kf_sorted) == 1:
            kf0 = kf_sorted[0]
            kf_sorted.append(
                Keyframe(
                    time_s=kf0.time_s + 1.0 / float(self.fps),
                    pose=kf0.pose,
                    easing="linear",
                    hold=0.0,
                )
            )

        n_keys = len(kf_sorted)
        kf_times = np.empty(n_keys, dtype=np.float32)
        kf_rots = np.empty((n_keys, n_joints, 4), dtype=np.float32)
        kf_root = np.empty((n_keys, 3), dtype=np.float32)
        kf_easings = np.empty(n_keys, dtype=np.int32)

        for k, kf in enumerate(kf_sorted):
            t_val = float(kf.time_s)
            if k > 0 and t_val <= float(kf_times[k - 1]) + 1e-6:
                t_val = float(kf_times[k - 1]) + 1e-4
            kf_times[k] = np.float32(t_val)
            q_k, rt_k = kf.pose.to_local_quats(skeleton)
            kf_rots[k] = q_k
            kf_root[k] = rt_k
            kf_easings[k] = np.int32(resolve_easing(kf.easing))

        kf_rots = _normalize_and_hemisphere_align(kf_rots)

        t_start = float(kf_times[0])
        t_end = float(kf_times[-1])
        dur = max(t_end - t_start, 1.0 / float(self.fps))
        n_steps = max(int(round(dur * float(self.fps))), 2)
        out_times = np.linspace(t_start, t_end, n_steps + 1, dtype=np.float32)
        n_out = int(len(out_times))

        rots = np.empty((n_out, n_joints, 4), dtype=np.float32)
        root_trans = np.empty((n_out, 3), dtype=np.float32)

        f_ptr = ctypes.POINTER(ctypes.c_float)
        i32_ptr = ctypes.POINTER(ctypes.c_int32)
        rc = int(
            lib.b2m_anim_sample_keyframes(
                kf_times.ctypes.data_as(f_ptr),
                kf_rots.ctypes.data_as(f_ptr),
                kf_root.ctypes.data_as(f_ptr),
                kf_easings.ctypes.data_as(i32_ptr),
                ctypes.c_int32(n_keys),
                ctypes.c_int32(n_joints),
                out_times.ctypes.data_as(f_ptr),
                ctypes.c_int32(n_out),
                ctypes.c_int32(1 if self.loop else 0),
                rots.ctypes.data_as(f_ptr),
                root_trans.ctypes.data_as(f_ptr),
            )
        )
        if rc != 0:
            _raise_anim_error(lib, "b2m_anim_sample_keyframes", rc)

        # Rebase output times to 0.0 for clean glTF 2.0 playback if t_start != 0.0
        rel_times = (out_times - np.float32(t_start)).astype(np.float32)

        # Pass 1: Two-hand weapon IK
        if self._two_hand_ik is not None:
            self._apply_two_hand_ik_pass(
                skeleton,
                kf_times,
                kf_sorted,
                out_times,
                rots,
                root_trans,
                self._two_hand_ik,
                lib_path=lib_path,
            )

        # Pass 2: Explicit 2-bone limb IK passes
        for limb_cfg in self._limb_iks:
            self._apply_limb_ik_pass(
                skeleton,
                rel_times,
                rots,
                root_trans,
                limb_cfg,
                lib_path=lib_path,
            )

        # Pass 3: Foot grounding & stance contact lock
        if self._foot_ground is not None:
            _ground_feet_dense_inplace(
                skeleton,
                rel_times,
                rots,
                root_trans,
                floor_y=self._foot_ground.floor_y,
                lock_height_thresh_m=self._foot_ground.lock_height_thresh_m,
                lock_speed_thresh_m_s=self._foot_ground.lock_speed_thresh_m_s,
                lib_path=lib_path,
            )

        # Pass 4: Damped Look-At / Aim IK (post-grounding so gaze tracks exact world target)
        for la_cfg in self._look_ats:
            _look_at_dense_inplace(
                skeleton,
                rel_times,
                rots,
                root_trans,
                la_cfg.target,
                weight=la_cfg.weight,
                max_angle_deg=la_cfg.max_angle_deg,
                chain=la_cfg.chain,
                forward_axis_local=la_cfg.forward_axis_local,
                chain_weights=la_cfg.chain_weights,
                lib_path=lib_path,
            )

        # Pass 5: 2nd-order angular spring secondary motion
        dt_s = float(rel_times[1] - rel_times[0]) if n_out >= 2 else (1.0 / float(self.fps))
        for sp_cfg in self._springs:
            _spring_dense_inplace(
                skeleton,
                rots,
                mask=sp_cfg.mask,
                freq_hz=sp_cfg.freq_hz,
                damping_ratio=sp_cfg.damping_ratio,
                dt_s=dt_s,
                loop=self.loop,
                lib_path=lib_path,
            )

        # Pass 6: Zero-phase geodesic smoothing
        for sm_cfg in self._smooths:
            _smooth_dense_inplace(
                rots,
                root_trans,
                passes=sm_cfg.passes,
                strength=sm_cfg.strength,
                loop=self.loop,
                lib_path=lib_path,
            )

        return dense_to_clip(skeleton, self.name, rel_times, rots, root_trans)


Clip = ClipBuilder


# ============================================================================
# 7. High-Throughput C++20 Animation + XPBD Cloth/Hair Simulation Pipeline
# ============================================================================
def _part_matches_sim_list(part_name: str, sim_parts: Sequence[str]) -> bool:
    low = (part_name or "").strip().lower()
    for token in sim_parts:
        t = str(token).strip().lower()
        if not t:
            continue
        if t in ("*", "all") or low == t:
            return True
    return False


def _select_part_preset(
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
    if "outfit" in low and len(bind_part.V) > 0:
        pelvis_idx = _find_joint_optional(skeleton, "pelvis")
        sh_l = _find_joint_optional(skeleton, "upper_arm_l")
        sh_r = _find_joint_optional(skeleton, "upper_arm_r")
        pelvis_z = float(skeleton.joints[pelvis_idx].world_head[2]) if pelvis_idx >= 0 else 0.0
        sh_y = (
            0.5 * (float(skeleton.joints[sh_l].world_head[1]) + float(skeleton.joints[sh_r].world_head[1]))
            if (sh_l >= 0 and sh_r >= 0)
            else 1.387
        )
        s = _skeleton_height_scale(skeleton)
        z_rel = bind_part.V[:, 2] - pelvis_z
        y = bind_part.V[:, 1]
        has_cape = int(np.sum((z_rel < -0.10 * s) & (y < sh_y - 0.12 * s))) > 40
        return cloth_preset if has_cape else skirt_preset
    return cloth_preset


def simulate_animation_sequence(
    scene: SceneModel,
    clip: AnimationClip,
    *,
    rig_profile: Optional[Mapping[str, Any]] = None,
    weapon_scene: Optional[SceneModel] = None,
    weapon_type: str = "katana",
    fps: float = 24.0,
    wind: Tuple[float, float, float] = (2.4, 0.25, -0.8),
    warmup_steps: int = 14,
    sim_parts: Sequence[str] = ("hair", "outfit"),
    anti_penetration: bool = True,
    slash_trail: bool = False,
    use_dqs: bool = True,
    num_frames: Optional[int] = None,
    gravity: Tuple[float, float, float] = (0.0, -9.81, 0.0),
    hair_preset: Union[str, MaterialPreset] = "anime_hair",
    cloth_preset: Union[str, MaterialPreset] = "silk_cape",
    skirt_preset: Union[str, MaterialPreset] = "pleated_skirt",
    capsule_margin: float = 0.012,
    floor_y: float = 0.0,
    trail_window: int = 7,
    weapon_collision: bool = True,
    refine_proportions: bool = True,
    blade_length: Optional[float] = None,
    offhand_weapon: Optional[SceneModel] = None,
    lib_path: Optional[Union[Path, str]] = None,
) -> Iterator[SceneModel]:
    """Stream posed, DQS-skinned, XPBD cloth/hair-simulated frames for any ``AnimationClip``.

    Evaluates forward kinematics across the entire animation in a single C++20
    ``eval_fk_batch`` call, skins all mesh parts with C++20 Dual-Quaternion Skinning
    (``skin_part``), couples persistent C++20 XPBD cloth & hair solvers against posed body
    and weapon capsules, resolves residual garment penetration via C++20
    ``resolve_scene_penetration``, and optionally attaches a luminous 3D ``slash_trail``.
    """
    profile = resolve_weapon_profile(weapon_type)
    work = scene.clone()

    if weapon_scene is not None:
        work, eq_info = equip_weapon(
            work,
            weapon_scene,
            rig_profile=rig_profile,
            weapon_type=weapon_type,
            bone_name="hand_r",
            refine_proportions=refine_proportions,
            blade_length=blade_length,
            pose=None,
            two_hand_ik=False,
            offhand_weapon=offhand_weapon,
        )
        grip_radius_m = float(eq_info["grip_radius_m"])
        sec_local = tuple(float(v) for v in eq_info["secondary_grip_local"])
        blade_base_local = np.array([*eq_info["blade_base_local"], 1.0], dtype=np.float64)
        blade_tip_local = np.array([*eq_info["blade_tip_local"], 1.0], dtype=np.float64)
        eff_ulnar = float(eq_info["ulnar_deg"])
    else:
        needs_rig = work.skeleton is None or any(
            len(p.V) > 0 and (p.JOINTS is None or p.WEIGHTS is None)
            for p in work.parts
        )
        if needs_rig:
            auto_rig_scene(work, rig_profile=rig_profile, lib_path=lib_path)
        grip_radius_m = 0.25 * (profile.hilt_width + profile.hilt_thickness)
        sec_local = (0.0, -profile.two_hand_gap, 0.0)
        blade_base_local = np.array([0.0, 0.08, 0.0, 1.0], dtype=np.float64)
        blade_tip_local = np.array(
            [0.0, float(blade_length if blade_length is not None else profile.blade_length), 0.0, 1.0],
            dtype=np.float64,
        )
        eff_ulnar = profile.ulnar_deg

    assert work.skeleton is not None
    skel = work.skeleton

    eff_fps = max(float(fps), 1.0)
    dt = 1.0 / eff_fps
    t0, t1 = _clip_time_bounds(clip)
    clip_dur = max(t1 - t0, 0.0)

    if num_frames is not None:
        n_frames = max(int(num_frames), 1)
    elif clip_dur > 1e-6:
        n_frames = max(int(round(clip_dur * eff_fps)), 1)
    else:
        n_frames = 1

    sample_times = t0 + np.arange(n_frames, dtype=np.float32) * np.float32(dt)
    wrap_playback = clip_dur > 1e-6 and float(sample_times[-1]) > (t1 + 1e-4)
    rots, root_trans = _sample_clip_at_times(skel, clip, sample_times, wrap=wrap_playback)

    # Single C++20 batched FK evaluation across all frames
    all_world_mats, all_skin_mats = eval_fk_batch(
        skel,
        rots,
        root_trans,
        compute_skin_mats=True,
        lib_path=lib_path,
    )

    hp = resolve_material_preset(hair_preset)
    cp = resolve_material_preset(cloth_preset)
    sp = resolve_material_preset(skirt_preset)

    has_separate_head = any(p.name.lower() == "head" for p in work.parts)
    head_idx_opt = _find_joint_optional(skel, "head")
    head_bone_idx: Optional[int] = head_idx_opt if head_idx_opt >= 0 else None
    has_hand_r = _find_joint_optional(skel, "hand_r") >= 0

    pin_map: Dict[int, np.ndarray] = {}
    preset_map: Dict[int, MaterialPreset] = {}
    for idx, bpart in enumerate(work.parts):
        if len(bpart.V) == 0 or not _part_matches_sim_list(bpart.name, sim_parts):
            continue
        pins = compute_pin_weights(bpart, skel, part_kind=bpart.name)
        if float(np.min(pins)) >= 0.999:
            continue
        pin_map[idx] = pins
        preset_map[idx] = _select_part_preset(bpart.name, bpart, skel, hp, cp, sp)

    sec_h = np.array([sec_local[0], sec_local[1], sec_local[2], 1.0], dtype=np.float64)

    def _weapon_frame_state(w_mats: np.ndarray) -> Tuple[List[CCapsule], Optional[Tuple[np.ndarray, np.ndarray]]]:
        if not has_hand_r or (weapon_scene is None and not slash_trail):
            return [], None
        W_sock = compute_wrist_aligned_socket(
            skel,
            "hand_r",
            w_mats,
            weapon_type=weapon_type,
            ulnar_deg=eff_ulnar,
            grip_radius_m=grip_radius_m,
        )
        b_base_w = (W_sock @ blade_base_local)[:3]
        b_tip_w = (W_sock @ blade_tip_local)[:3]
        caps_w: List[CCapsule] = []
        if weapon_collision and weapon_scene is not None:
            h_end_w = (W_sock @ sec_h)[:3]
            caps_w = build_weapon_capsules(b_base_w, b_tip_w, hilt_end_world=h_end_w)
        return caps_w, (b_base_w, b_tip_w)

    solvers: Dict[int, XpbdClothSolver] = {}
    win = max(int(trail_window), 3)
    trail_history: List[Tuple[np.ndarray, np.ndarray]] = []

    try:
        # Warm up XPBD solvers at frame 0
        w0 = all_world_mats[0]
        s0 = all_skin_mats[0]
        caps0 = build_body_capsules(skel, w0, extra_margin=capsule_margin)
        w_caps0, _ = _weapon_frame_state(w0)
        if w_caps0:
            caps0.extend(w_caps0)

        for idx, pins in pin_map.items():
            skinned0 = skin_part(work.parts[idx], s0, use_dqs=use_dqs, lib_path=lib_path)
            cfg0 = preset_map[idx].to_c_config(gravity=gravity, wind=wind, floor_y=floor_y)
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

        for frame_idx in range(n_frames):
            t = frame_idx * dt
            w_m = all_world_mats[frame_idx]
            s_m = all_skin_mats[frame_idx]

            w_caps, blade_pts = _weapon_frame_state(w_m)
            caps = build_body_capsules(skel, w_m, extra_margin=capsule_margin)
            if w_caps:
                caps.extend(w_caps)

            gust = 1.0 + 0.18 * math.sin(2.0 * math.pi * t * 0.55)
            cur_wind = (wind[0] * gust, wind[1], wind[2] * gust)

            frame_parts: List[MeshPart] = []
            for idx, bpart in enumerate(work.parts):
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
                source_path=work.source_path,
                skeleton=skel.clone(),
                animations=[a.clone() for a in work.animations],
            )
            if anti_penetration:
                pw_by_name = {frame_scene.parts[idx].name: pins for idx, pins in pin_map.items()}
                resolve_scene_penetration(
                    frame_scene,
                    skel,
                    w_m,
                    extra_capsules=w_caps if w_caps else None,
                    pin_weights_map=pw_by_name,
                    capsule_margin=0.004,
                    clearance=0.004,
                    relax_iters=4,
                    lib_path=lib_path,
                )

            if slash_trail and blade_pts is not None:
                trail_history.append(blade_pts)
                if len(trail_history) > win:
                    trail_history.pop(0)
                trail_part = build_slash_trail_part(trail_history, min_speed_m_s=1.8, name="slash_trail")
                if trail_part is not None:
                    frame_scene.parts.append(trail_part)

            yield frame_scene
    finally:
        for solver in solvers.values():
            solver.close()


__all__ = [
    "CAnimMetrics",
    "EASING_MODES",
    "resolve_easing",
    "BONE_MASKS",
    "BoneMask",
    "resolve_bone_mask",
    "Pose",
    "Keyframe",
    "ClipBuilder",
    "Clip",
    "clip_to_dense",
    "dense_to_clip",
    "eval_fk_batch",
    "blend_clips",
    "concat_clips",
    "additive_layer",
    "mirror_clip",
    "smooth_clip",
    "apply_spring_follow",
    "apply_look_at",
    "ground_clip_feet",
    "retime_clip",
    "slice_clip",
    "clip_metrics",
    "from_combat_move",
    "from_rig_clip",
    "simulate_animation_sequence",
]
