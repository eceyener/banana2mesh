"""Multi-Layer Pose & Weapon Collision Resolution Pipeline with 48-Bit Clearance Certification.

Implements a three-layer analytical collision solver for articulated humanoid rigs:

1. Layer 1 (`TorsoSuperellipsoidSDF`):
   Tapered superellipsoid implicit torso field in pelvis-local coordinates, calibrated
   automatically from character mesh vertices, with exact radial-bisection + Newton-retraction
   signed distance, C^1 quadratic spatial anticipation margin, and Hildreth dual QP arm
   resolution on SO(3).
2. Layer 2 (`resolve_limb_capsules`):
   Rigid-hand sphere-vs-capsule contact resolution against posed torso and thigh capsules
   paired with 2-link analytical rotation lift (60% distal pole shift) so fingers remain
   rigidly attached to the palm without shear.
3. Layer 3 (`WeaponClearanceSolver`):
   SO(3) active-set QP weapon-vs-body clearance solver rotating about the shoulder or wrist
   via exp(x) with exact transpose exponential Jacobian, Hildreth dual sweeps, 1/2/3-plane
   combinatorial active-set fallback, and branch-anchored warm start.

The top-level `PoseCollisionPipeline` orchestrates alternating projections across all three
layers, respects `AllowContactWindow` schedules with smoothstep exit-blend authority ramps,
supports `strict`, `auto`, and `flex` modes, quantizes rotations via 48-bit Smallest-Three
quaternions (`pack_quat48` / `unpack_quat48`), and emits Top-8 `FrameClearanceCertificate`
records for O(1) unperturbed runtime verification.

License: MIT
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from banana2mesh.combat import mat3_to_quat, quat_conj, quat_from_two_vectors
from banana2mesh.mesh_toolkit.glb_io import MeshPart, SceneModel, SkeletonData
from banana2mesh.physics import CCapsule, build_body_capsules
from banana2mesh.rig import (
    BONE_NAMES,
    compute_world_bone_matrices,
    euler_xyz_to_quat,
    quat_mul,
    quat_normalize,
    quat_slerp,
    quat_to_mat4,
    resolve_pose,
)

__all__ = [
    "AllowContactWindow",
    "ClearanceWitness",
    "CollisionDiagnostic",
    "FrameClearanceCertificate",
    "FrameSolveResult",
    "NamedCapsule",
    "PoseCollisionPipeline",
    "TorsoSuperellipsoidSDF",
    "WeaponClearanceSolver",
    "anticipation_margin",
    "pack_quat48",
    "pack_quat48_bytes",
    "quat_angular_error_deg",
    "resolve_arm_vs_torso_qp",
    "resolve_limb_capsules",
    "so3_exp",
    "so3_exp_quat",
    "so3_log",
    "transpose_exp_jacobian",
    "unpack_quat48",
]

_INV_SQRT2: float = 0.70710678118654752440
_Q48_RADIX: int = 41285  # 41285^3 = 70,368,149,394,125 < 2^46 (full 46-bit precision)
_Q48_MAX: float = float(_Q48_RADIX - 1)


# ============================================================================
# SO(3) Lie Algebra, Quaternion Math & 48-Bit Smallest-Three Quantization
# ============================================================================
def _skew(v: np.ndarray) -> np.ndarray:
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            [0.0, -vz, vy],
            [vz, 0.0, -vx],
            [-vy, vx, 0.0],
        ],
        dtype=np.float64,
    )


def so3_exp(omega: Sequence[float]) -> np.ndarray:
    """Exponential map ``exp([omega]_x)`` from so(3) axis-angle (rad) to 3x3 SO(3) matrix."""
    w = np.asarray(omega, dtype=np.float64).reshape(3)
    theta2 = float(np.dot(w, w))
    K = _skew(w)
    if theta2 < 1e-8:
        a = 1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0
        b = 0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0
    else:
        theta = math.sqrt(theta2)
        a = math.sin(theta) / theta
        b = (1.0 - math.cos(theta)) / theta2
    return np.eye(3, dtype=np.float64) + a * K + b * (K @ K)


def so3_exp_quat(omega: Sequence[float]) -> Tuple[float, float, float, float]:
    """Exponential map from so(3) axis-angle (rad) to unit ``(x, y, z, w)`` quaternion."""
    w = np.asarray(omega, dtype=np.float64).reshape(3)
    theta2 = float(np.dot(w, w))
    if theta2 < 1e-10:
        half_sinc = 0.5 - theta2 / 48.0 + (theta2 * theta2) / 3840.0
        cw = 1.0 - theta2 / 8.0 + (theta2 * theta2) / 384.0
    else:
        theta = math.sqrt(theta2)
        half = 0.5 * theta
        half_sinc = math.sin(half) / theta
        cw = math.cos(half)
    qx = float(w[0] * half_sinc)
    qy = float(w[1] * half_sinc)
    qz = float(w[2] * half_sinc)
    n = math.sqrt(qx * qx + qy * qy + qz * qz + cw * cw)
    if n < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return (qx / n, qy / n, qz / n, cw / n)


def so3_log(R: np.ndarray) -> np.ndarray:
    """Logarithmic map from a 3x3 SO(3) rotation matrix to an axis-angle vector (rad)."""
    q = mat3_to_quat(R)
    vx, vy, vz, qw = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    if qw < 0.0:
        vx, vy, vz, qw = -vx, -vy, -vz, -qw
    v = np.array([vx, vy, vz], dtype=np.float64)
    vn = float(np.linalg.norm(v))
    if vn < 1e-10:
        return 2.0 * v
    theta = 2.0 * math.atan2(vn, max(qw, 0.0))
    return (theta / vn) * v


def transpose_exp_jacobian(x: Sequence[float]) -> np.ndarray:
    """Return exact transpose left-Jacobian ``J_l(x)^T = J_r(x)`` of ``exp([x]_x)``.

    For ``r(x) = exp([x]_x) r0`` and unit normal ``n``, the exact gradient of
    ``g(x) = n^T r(x)`` with respect to ``x in R^3`` is::

        grad_x g(x) = transpose_exp_jacobian(x) @ (r(x) x n)

    Uses a 4-term Taylor series for ``||x||^2 < 0.25`` to eliminate catastrophic
    cancellation near the identity.
    """
    xv = np.asarray(x, dtype=np.float64).reshape(3)
    theta2 = float(np.dot(xv, xv))
    if theta2 < 0.25:
        t4 = theta2 * theta2
        t6 = t4 * theta2
        c1 = 0.5 - theta2 / 24.0 + t4 / 720.0 - t6 / 40320.0
        c2 = (1.0 / 6.0) - theta2 / 120.0 + t4 / 5040.0 - t6 / 362880.0
    else:
        theta = math.sqrt(theta2)
        c1 = (1.0 - math.cos(theta)) / theta2
        c2 = (theta - math.sin(theta)) / (theta2 * theta)
    K = _skew(xv)
    return np.eye(3, dtype=np.float64) - c1 * K + c2 * (K @ K)


def quat_angular_error_deg(q0: Sequence[float], q1: Sequence[float]) -> float:
    """Return geodesic angular difference in degrees between two ``(x, y, z, w)`` quaternions."""
    a = quat_normalize(q0)
    b = quat_normalize(q1)
    dot = abs(float(np.dot(a, b)))
    dot = min(1.0, max(0.0, dot))
    return math.degrees(2.0 * math.acos(dot))


def pack_quat48(q: Sequence[float]) -> int:
    """Quantize a unit ``(x, y, z, w)`` quaternion into a 48-bit Smallest-Three integer.

    Layout (exact 48 bits, < 0.005 deg worst-case angular error across SO(3)):
    - Bits 46..47 (2 bits): index of largest-magnitude component (0..3).
    - Bits  0..45 (46 bits): mixed-radix base-41285 encoding of the 3 remaining
      components in ``[-1/sqrt(2), +1/sqrt(2)]``.
    """
    arr = quat_normalize(q)
    max_idx = int(np.argmax(np.abs(arr)))
    if arr[max_idx] < 0.0:
        arr = -arr
    rem = [float(arr[i]) for i in range(4) if i != max_idx]
    vals: List[int] = []
    for c in rem:
        u = ((c / _INV_SQRT2) * 0.5 + 0.5) * _Q48_MAX
        vals.append(int(max(0, min(_Q48_RADIX - 1, round(u)))))
    payload = (vals[0] * _Q48_RADIX + vals[1]) * _Q48_RADIX + vals[2]
    return (max_idx << 46) | payload


def pack_quat48_bytes(q: Sequence[float]) -> bytes:
    """Quantize a unit ``(x, y, z, w)`` quaternion to 6 big-endian bytes."""
    return pack_quat48(q).to_bytes(6, byteorder="big", signed=False)


def unpack_quat48(packed: Union[int, bytes, bytearray]) -> Tuple[float, float, float, float]:
    """Decode a 48-bit Smallest-Three integer or 6-byte payload into ``(x, y, z, w)``."""
    if isinstance(packed, (bytes, bytearray)):
        if len(packed) != 6:
            raise ValueError(f"Expected 6 bytes for packed quat48, got {len(packed)}.")
        val = int.from_bytes(packed, byteorder="big", signed=False)
    else:
        val = int(packed)
    max_idx = (val >> 46) & 0x3
    payload = val & ((1 << 46) - 1)
    u2 = payload % _Q48_RADIX
    payload //= _Q48_RADIX
    u1 = payload % _Q48_RADIX
    u0 = payload // _Q48_RADIX
    rem = [((u / _Q48_MAX) * 2.0 - 1.0) * _INV_SQRT2 for u in (u0, u1, u2)]
    sq_sum = rem[0] * rem[0] + rem[1] * rem[1] + rem[2] * rem[2]
    largest = math.sqrt(max(0.0, 1.0 - sq_sum))
    out = [0.0, 0.0, 0.0, 0.0]
    ri = 0
    for i in range(4):
        if i == max_idx:
            out[i] = largest
        else:
            out[i] = rem[ri]
            ri += 1
    n = math.sqrt(sum(c * c for c in out))
    if n < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return (out[0] / n, out[1] / n, out[2] / n, out[3] / n)


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def anticipation_margin(g: Union[float, np.ndarray], b: float = 0.005) -> Union[float, np.ndarray]:
    """Evaluate C^1 quadratic spatial anticipation margin ``m(g)`` with half-band ``b`` (m).

    Given violation ``g = target_clearance - signed_distance`` (positive when penetrating):
    - ``g <= -b``: ``0``
    - ``-b < g < b``: ``(g + b)^2 / (4 b)``
    - ``g >= b``: ``g``
    """
    bw = max(float(b), 1e-7)
    if np.ndim(g) == 0:
        gv = float(g)
        if gv <= -bw:
            return 0.0
        if gv >= bw:
            return gv
        return ((gv + bw) ** 2) / (4.0 * bw)
    arr = np.asarray(g, dtype=np.float64)
    out = np.zeros_like(arr)
    mid = (arr > -bw) & (arr < bw)
    out[mid] = ((arr[mid] + bw) ** 2) / (4.0 * bw)
    hi = arr >= bw
    out[hi] = arr[hi]
    return out


# ============================================================================
# Shared Geometry, Capsule & QP Helpers
# ============================================================================
@dataclass
class NamedCapsule:
    """Posed tapered world-space capsule with semantic bone identifier."""

    name: str
    p0: np.ndarray  # (3,) float64
    p1: np.ndarray  # (3,) float64
    r0: float
    r1: float


def _skeleton_height_scale(skeleton: SkeletonData) -> float:
    if not skeleton.joints:
        return 1.0
    max_y = max(max(j.world_head[1], j.world_tail[1]) for j in skeleton.joints)
    min_y = min(min(j.world_head[1], j.world_tail[1]) for j in skeleton.joints)
    return max((max_y - min_y) / 1.86, 0.25)


def _extract_named_body_capsules(
    skeleton: SkeletonData,
    world_mats: np.ndarray,
    *,
    extra_margin: float = 0.006,
    tight: bool = True,
    bone_subset: Optional[Sequence[str]] = None,
) -> List[NamedCapsule]:
    """Build posed named capsules consistent with `banana2mesh.physics.build_body_capsules`."""
    s = _skeleton_height_scale(skeleton)
    m = float(extra_margin)
    n_joints = len(skeleton.joints)
    W = np.asarray(world_mats, dtype=np.float64).reshape(n_joints, 4, 4)
    ibm = np.asarray(skeleton.inverse_bind_matrices, dtype=np.float64).reshape(n_joints, 4, 4)
    by_name = {j.name: i for i, j in enumerate(skeleton.joints)}

    if tight:
        specs = [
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
        specs = [
            ("pelvis",      0.146, 0.118, 0.00, 1.00),
            ("spine",       0.116, 0.132, 0.00, 1.00),
            ("chest",       0.126, 0.068, 0.00, 0.95),
            ("neck",        0.054, 0.052, 0.00, 1.00),
            ("head",        0.106, 0.100, 0.30, 0.72),
            ("shoulder_l",  0.058, 0.052, 0.00, 1.00),
            ("shoulder_r",  0.058, 0.052, 0.00, 1.00),
            ("upper_arm_l", 0.048, 0.040, 0.00, 1.00),
            ("upper_arm_r", 0.048, 0.040, 0.00, 1.00),
            ("forearm_l",   0.040, 0.032, 0.00, 1.00),
            ("forearm_r",   0.040, 0.032, 0.00, 1.00),
            ("hand_l",      0.030, 0.024, 0.00, 0.90),
            ("hand_r",      0.030, 0.024, 0.00, 0.90),
            ("thigh_l",     0.088, 0.062, 0.04, 0.98),
            ("thigh_r",     0.088, 0.062, 0.04, 0.98),
            ("shin_l",      0.056, 0.040, 0.04, 0.96),
            ("shin_r",      0.056, 0.040, 0.04, 0.96),
            ("foot_l",      0.040, 0.032, 0.00, 1.00),
            ("foot_r",      0.040, 0.032, 0.00, 1.00),
        ]

    allowed = set(bone_subset) if bone_subset is not None else None
    out: List[NamedCapsule] = []
    for bname, r0_b, r1_b, f0, f1 in specs:
        if allowed is not None and bname not in allowed:
            continue
        idx = by_name.get(bname)
        if idx is None:
            continue
        jd = skeleton.joints[idx]
        S = W[idx] @ ibm[idx]
        h4 = np.array([jd.world_head[0], jd.world_head[1], jd.world_head[2], 1.0], dtype=np.float64)
        t4 = np.array([jd.world_tail[0], jd.world_tail[1], jd.world_tail[2], 1.0], dtype=np.float64)
        wh = (S @ h4)[:3]
        wt = (S @ t4)[:3]
        p0 = wh + (wt - wh) * f0
        p1 = wh + (wt - wh) * f1
        out.append(NamedCapsule(name=bname, p0=p0, p1=p1, r0=r0_b * s + m, r1=r1_b * s + m))
    return out


def _closest_point_on_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, float]:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return a.copy(), 0.0
    t = max(0.0, min(1.0, float(np.dot(p - a, ab)) / denom))
    return a + t * ab, t


def _closest_points_segments(
    p1: np.ndarray,
    q1: np.ndarray,
    p2: np.ndarray,
    q2: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Exact closest points between 3D line segments ``[p1, q1]`` and ``[p2, q2]``."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = float(np.dot(d1, d1))
    e = float(np.dot(d2, d2))
    f = float(np.dot(d2, r))

    eps = 1e-12
    if a <= eps and e <= eps:
        return p1.copy(), p2.copy(), 0.0, 0.0
    if a <= eps:
        s = 0.0
        t = max(0.0, min(1.0, f / e))
    else:
        c = float(np.dot(d1, r))
        if e <= eps:
            t = 0.0
            s = max(0.0, min(1.0, -c / a))
        else:
            b = float(np.dot(d1, d2))
            denom = a * e - b * b
            if denom > eps:
                s = max(0.0, min(1.0, (b * f - c * e) / denom))
            else:
                s = 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = max(0.0, min(1.0, -c / a))
            elif t > 1.0:
                t = 1.0
                s = max(0.0, min(1.0, (b - c) / a))
    c1 = p1 + d1 * s
    c2 = p2 + d2 * t
    return c1, c2, float(s), float(t)


def _point_vs_capsule(
    pt: np.ndarray,
    cap: NamedCapsule,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Return ``(signed_distance, outward_normal, closest_axis_point)`` for a tapered capsule."""
    c_pt, t = _closest_point_on_segment(pt, cap.p0, cap.p1)
    rad = cap.r0 + (cap.r1 - cap.r0) * t
    diff = pt - c_pt
    dist = float(np.linalg.norm(diff))
    if dist < 1e-9:
        axis = cap.p1 - cap.p0
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        n = np.cross(axis, ref)
        nn = float(np.linalg.norm(n))
        if nn < 1e-9:
            n = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            n /= nn
        return -rad, n, c_pt
    return dist - rad, diff / dist, c_pt


def _posed_joint_head_tail(
    skeleton: SkeletonData,
    world_mats: np.ndarray,
    joint_idx: int,
) -> Tuple[np.ndarray, np.ndarray]:
    jd = skeleton.joints[joint_idx]
    W = np.asarray(world_mats[joint_idx], dtype=np.float64).reshape(4, 4)
    ibm = np.asarray(skeleton.inverse_bind_matrices[joint_idx], dtype=np.float64).reshape(4, 4)
    S = W @ ibm
    h4 = np.array([jd.world_head[0], jd.world_head[1], jd.world_head[2], 1.0], dtype=np.float64)
    t4 = np.array([jd.world_tail[0], jd.world_tail[1], jd.world_tail[2], 1.0], dtype=np.float64)
    return (S @ h4)[:3], (S @ t4)[:3]


def _effective_quat_overrides(
    skeleton: SkeletonData,
    pose_euler: Optional[Union[str, Mapping[str, Sequence[float]]]] = None,
    quat_overrides: Optional[Mapping[str, Sequence[float]]] = None,
) -> Dict[str, Tuple[float, float, float, float]]:
    """Build complete local-override quaternion dict (x, y, z, w) for all joints."""
    pose_dict = resolve_pose(pose_euler)
    out: Dict[str, Tuple[float, float, float, float]] = {}
    for jd in skeleton.joints:
        if quat_overrides and jd.name in quat_overrides:
            q = quat_normalize(quat_overrides[jd.name])
            out[jd.name] = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
        elif jd.name in pose_dict:
            rx, ry, rz = pose_dict[jd.name]
            out[jd.name] = euler_xyz_to_quat(rx, ry, rz)
        else:
            out[jd.name] = (0.0, 0.0, 0.0, 1.0)
    return out


def _apply_world_delta_rot_to_joint(
    skeleton: SkeletonData,
    world_mats: np.ndarray,
    joint_idx: int,
    R_delta_world: np.ndarray,
) -> Tuple[float, float, float, float]:
    """Convert a world-space incremental rotation ``R_delta_world`` on joint ``j`` to its new local override quat."""
    jd = skeleton.joints[joint_idx]
    R_j = np.asarray(world_mats[joint_idx][:3, :3], dtype=np.float64)
    if 0 <= jd.parent < len(skeleton.joints):
        R_p = np.asarray(world_mats[jd.parent][:3, :3], dtype=np.float64)
    else:
        R_p = np.eye(3, dtype=np.float64)
    R_rest = quat_to_mat4(jd.rotation)[:3, :3]
    R_override_new = R_rest.T @ R_p.T @ R_delta_world @ R_j
    return mat3_to_quat(R_override_new)


def _solve_hildreth_qp(
    A: np.ndarray,
    b: np.ndarray,
    inv_w_diag: Optional[np.ndarray] = None,
    sweeps: int = 16,
    reg: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve ``min 0.5 u^T W u  s.t.  A u >= b`` via Hildreth dual coordinate descent."""
    A64 = np.asarray(A, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64).reshape(-1)
    m, n = A64.shape
    if m == 0:
        return np.zeros(n, dtype=np.float64), np.zeros(0, dtype=np.float64)
    inv_w = np.ones(n, dtype=np.float64) if inv_w_diag is None else np.asarray(inv_w_diag, dtype=np.float64).reshape(n)
    AW = A64 * inv_w[None, :]
    H = AW @ A64.T
    diag = np.diag(H) + reg
    lam = np.zeros(m, dtype=np.float64)
    for _ in range(max(1, int(sweeps))):
        max_delta = 0.0
        for i in range(m):
            resid = float(b64[i] - np.dot(H[i], lam))
            new_l = max(0.0, float(lam[i]) + resid / float(diag[i]))
            dl = abs(new_l - float(lam[i]))
            if dl > max_delta:
                max_delta = dl
            lam[i] = new_l
        if max_delta < 1e-10:
            break
    u = AW.T @ lam
    return u, lam


def _solve_active_set_123_so3(
    A: np.ndarray,
    b: np.ndarray,
    x_reg: Optional[np.ndarray] = None,
    max_candidates: int = 8,
    feas_tol: float = 1e-5,
) -> np.ndarray:
    """Exact 1/2/3-plane combinatorial active-set solver for ``min 0.5||x - x_reg||^2 s.t. A x >= b`` on R^3."""
    A64 = np.asarray(A, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64).reshape(-1)
    xr = np.zeros(3, dtype=np.float64) if x_reg is None else np.asarray(x_reg, dtype=np.float64).reshape(3)
    m = A64.shape[0]
    if m == 0:
        return xr.copy()

    # Shift y = x - xr -> min 0.5 ||y||^2 s.t. A y >= b_tilde
    bt = b64 - A64 @ xr
    if float(np.max(bt)) <= feas_tol:
        return xr.copy()

    # Rank rows by normalized violation and keep up to max_candidates
    row_norms = np.linalg.norm(A64, axis=1)
    valid = row_norms > 1e-10
    if not np.any(valid):
        return xr.copy()
    valid_idx = np.nonzero(valid)[0]
    scores = bt[valid_idx] / row_norms[valid_idx]
    order = valid_idx[np.argsort(-scores)]
    cand_idx = order[: max(1, min(len(order), int(max_candidates)))]
    k = len(cand_idx)

    best_feas_y: Optional[np.ndarray] = None
    best_feas_n2 = float("inf")
    best_fallback_y = np.zeros(3, dtype=np.float64)
    best_fallback_viol = float(np.max(bt))
    best_fallback_n2 = 0.0

    def _evaluate_candidate(y_cand: np.ndarray) -> None:
        nonlocal best_feas_y, best_feas_n2, best_fallback_y, best_fallback_viol, best_fallback_n2
        n2 = float(np.dot(y_cand, y_cand))
        max_viol = float(np.max(bt - A64 @ y_cand))
        if max_viol <= feas_tol:
            if n2 < best_feas_n2:
                best_feas_n2 = n2
                best_feas_y = y_cand.copy()
        else:
            if max_viol < best_fallback_viol - 1e-9 or (
                abs(max_viol - best_fallback_viol) <= 1e-9 and n2 < best_fallback_n2
            ):
                best_fallback_viol = max_viol
                best_fallback_n2 = n2
                best_fallback_y = y_cand.copy()

    # 1-plane subsets
    for ii in range(k):
        i = int(cand_idx[ii])
        if bt[i] <= 0.0:
            continue
        ai = A64[i]
        denom = float(np.dot(ai, ai))
        if denom > 1e-12:
            _evaluate_candidate((bt[i] / denom) * ai)

    # 2-plane subsets
    for ii in range(k):
        i = int(cand_idx[ii])
        for jj in range(ii + 1, k):
            j = int(cand_idx[jj])
            As = A64[[i, j]]
            bs = bt[[i, j]]
            G = As @ As.T
            det = float(G[0, 0] * G[1, 1] - G[0, 1] * G[1, 0])
            if abs(det) < 1e-12:
                continue
            l0 = (G[1, 1] * bs[0] - G[0, 1] * bs[1]) / det
            l1 = (-G[1, 0] * bs[0] + G[0, 0] * bs[1]) / det
            if l0 >= -1e-9 and l1 >= -1e-9:
                lam = np.array([max(0.0, l0), max(0.0, l1)], dtype=np.float64)
                _evaluate_candidate(As.T @ lam)

    # 3-plane subsets
    for ii in range(k):
        i = int(cand_idx[ii])
        for jj in range(ii + 1, k):
            j = int(cand_idx[jj])
            for kk in range(jj + 1, k):
                idx3 = [i, j, int(cand_idx[kk])]
                As = A64[idx3]
                bs = bt[idx3]
                G = As @ As.T
                try:
                    if abs(float(np.linalg.det(G))) < 1e-12:
                        continue
                    lam = np.linalg.solve(G, bs)
                except np.linalg.LinAlgError:
                    continue
                if np.all(lam >= -1e-9):
                    _evaluate_candidate(As.T @ np.maximum(lam, 0.0))

    if best_feas_y is not None:
        return xr + best_feas_y
    return xr + best_fallback_y


# ============================================================================
# Layer 1: Torso Superellipsoid SDF & Hildreth Dual QP on SO(3)
# ============================================================================
@dataclass
class TorsoSuperellipsoidSDF:
    """Tapered superellipsoid torso SDF in pelvis-local coordinates.

    Implicit surface::

        normY(y) = clip((y - (y_c - h)) / (2 h), 0, 1)
        s(y)     = 0.85 + 0.35 * sin(normY(y) * 0.8 * pi)
        r_x(y)   = r_x0 * s(y)
        r_z(y)   = r_z0 * s(y)
        F(x,y,z) = (x / r_x(y))^4 + (z / r_z(y))^4 + ((y - y_c) / h)^6 = 1
    """

    r_x0: float = 0.148
    r_z0: float = 0.106
    y_c: float = 0.250
    h: float = 0.275
    margin_b: float = 0.005

    @classmethod
    def fit_from_scene(
        cls,
        scene: Optional[SceneModel],
        skeleton: SkeletonData,
        *,
        margin_b: float = 0.005,
    ) -> "TorsoSuperellipsoidSDF":
        """Auto-calibrate ``(r_x0, r_z0, y_c, h)`` from the ``body`` mesh torso vertices.

        Falls back cleanly to anatomical proportions derived from `skeleton` when no
        ``body`` mesh part is present or when torso vertex coverage is sparse.
        """
        s = _skeleton_height_scale(skeleton)
        by_name = {j.name: i for i, j in enumerate(skeleton.joints)}
        pelvis_idx = by_name.get("pelvis", 0)
        pelvis_head = np.array(skeleton.joints[pelvis_idx].world_head, dtype=np.float64)

        neck_idx = by_name.get("neck")
        chest_idx = by_name.get("chest")
        if neck_idx is not None:
            top_y_rel = float(skeleton.joints[neck_idx].world_head[1] - pelvis_head[1])
        elif chest_idx is not None:
            top_y_rel = float(skeleton.joints[chest_idx].world_tail[1] - pelvis_head[1])
        else:
            top_y_rel = 0.50 * s

        bot_y_rel = -0.05 * s
        top_y_rel = max(top_y_rel, 0.25 * s)
        y_c_fallback = 0.5 * (bot_y_rel + top_y_rel)
        h_fallback = max(0.5 * (top_y_rel - bot_y_rel), 0.14 * s)

        # Keep ribcage lateral half-width medial to the glenohumeral shoulder joints
        sh_x_vals = [
            abs(float(skeleton.joints[by_name[k]].world_head[0] - pelvis_head[0]))
            for k in ("upper_arm_l", "upper_arm_r")
            if k in by_name
        ]
        sh_x = float(np.mean(sh_x_vals)) if sh_x_vals else (0.134 * s)
        rx_fallback = min(0.105 * s, 0.78 * sh_x)
        rz_fallback = 0.088 * s

        body_part: Optional[MeshPart] = None
        if scene is not None and getattr(scene, "parts", None):
            for p in scene.parts:
                if (p.name or "").strip().lower() == "body":
                    body_part = p
                    break
            if body_part is None:
                for p in scene.parts:
                    low = (p.name or "").strip().lower()
                    if "body" in low or "torso" in low:
                        body_part = p
                        break

        if body_part is None or body_part.V is None or len(body_part.V) < 16:
            return cls(
                r_x0=rx_fallback,
                r_z0=rz_fallback,
                y_c=y_c_fallback,
                h=h_fallback,
                margin_b=float(margin_b),
            )

        pts = np.asarray(body_part.V, dtype=np.float64) - pelvis_head[None, :]
        torso_bones = {by_name[b] for b in ("pelvis", "spine", "chest") if b in by_name}

        mask = (pts[:, 1] >= bot_y_rel - 0.04 * s) & (pts[:, 1] <= top_y_rel + 0.02 * s)
        if (
            body_part.JOINTS is not None
            and body_part.WEIGHTS is not None
            and len(body_part.JOINTS) == len(pts)
            and torso_bones
        ):
            j_arr = np.asarray(body_part.JOINTS, dtype=np.int32)
            w_arr = np.asarray(body_part.WEIGHTS, dtype=np.float64)
            is_torso_j = np.isin(j_arr, list(torso_bones))
            torso_w = np.sum(np.where(is_torso_j, w_arr, 0.0), axis=1)
            skinned_mask = mask & (torso_w >= 0.55)
            if int(np.sum(skinned_mask)) >= 24:
                mask = skinned_mask
            else:
                mask = mask & (np.abs(pts[:, 0]) <= 0.24 * s)
        else:
            mask = mask & (np.abs(pts[:, 0]) <= 0.24 * s)

        torso_pts = pts[mask]
        if len(torso_pts) < 16:
            return cls(
                r_x0=rx_fallback,
                r_z0=rz_fallback,
                y_c=y_c_fallback,
                h=h_fallback,
                margin_b=float(margin_b),
            )

        y_lo = float(np.percentile(torso_pts[:, 1], 4.0))
        y_hi = float(np.percentile(torso_pts[:, 1], 96.0))
        y_c = 0.5 * (y_lo + y_hi)
        h = max(0.5 * (y_hi - y_lo), 0.14 * s)

        mid_mask = np.abs((torso_pts[:, 1] - y_c) / h) <= 0.78
        fit_pts = torso_pts[mid_mask] if int(np.sum(mid_mask)) >= 12 else torso_pts
        norm_y = np.clip((fit_pts[:, 1] - (y_c - h)) / (2.0 * h), 0.0, 1.0)
        taper = 0.85 + 0.35 * np.sin(norm_y * (0.8 * math.pi))
        taper = np.maximum(taper, 0.35)

        rx_est = float(np.percentile(np.abs(fit_pts[:, 0]) / taper, 92.0))
        rz_est = float(np.percentile(np.abs(fit_pts[:, 2]) / taper, 92.0))
        r_x0 = float(np.clip(rx_est, 0.075 * s, min(0.22 * s, 0.84 * sh_x)))
        r_z0 = float(np.clip(rz_est, 0.060 * s, 0.18 * s))
        return cls(r_x0=r_x0, r_z0=r_z0, y_c=y_c, h=h, margin_b=float(margin_b))

    def _eval_F_and_grad(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate implicit value ``F(x, y, z)`` and analytical gradient ``grad F``."""
        x = pts[:, 0]
        y = pts[:, 1]
        z = pts[:, 2]
        two_h = 2.0 * self.h
        raw_ny = (y - (self.y_c - self.h)) / two_h
        norm_y = np.clip(raw_ny, 0.0, 1.0)
        phase = norm_y * (0.8 * math.pi)
        s_y = 0.85 + 0.35 * np.sin(phase)
        in_band = (raw_ny > 0.0) & (raw_ny < 1.0)
        ds_dy = np.where(in_band, 0.35 * (0.8 * math.pi / two_h) * np.cos(phase), 0.0)

        rx = self.r_x0 * s_y
        rz = self.r_z0 * s_y
        ux = x / rx
        uz = z / rz
        uy = (y - self.y_c) / self.h

        ux4 = ux ** 4
        uz4 = uz ** 4
        uy6 = uy ** 6
        F = ux4 + uz4 + uy6

        dF_dx = 4.0 * (ux ** 3) / rx
        dF_dz = 4.0 * (uz ** 3) / rz
        dF_dy = 6.0 * (uy ** 5) / self.h - 4.0 * (ds_dy / s_y) * (ux4 + uz4)
        grad = np.stack([dF_dx, dF_dy, dF_dz], axis=-1)
        return F, grad

    def eval_F(self, pts_pelvis: np.ndarray) -> np.ndarray:
        """Evaluate implicit superellipsoid value ``F(x, y, z)`` (``F = 1`` on surface)."""
        arr = np.asarray(pts_pelvis, dtype=np.float64)
        single = arr.ndim == 1
        pts = arr.reshape(1, 3) if single else arr.reshape(-1, 3)
        F, _ = self._eval_F_and_grad(pts)
        return float(F[0]) if single else F

    def eval_sdf(
        self,
        pts_pelvis: np.ndarray,
    ) -> Tuple[Union[float, np.ndarray], np.ndarray]:
        """Compute exact signed distance and outward unit normal in pelvis-local space.

        Uses radial bisection onto ``F = 1`` followed by tangent closest-point projection
        and Newton retraction ``q <- q - grad_F * (F - 1) / ||grad_F||^2``.

        Parameters
        ----------
        pts_pelvis:
            Pelvis-local coordinates of shape ``(N, 3)`` or ``(3,)``.

        Returns
        -------
        signed_dist:
            Negative inside the torso, zero on ``F = 1``, positive outside. Shape ``(N,)``
            (or scalar ``float`` if 1D input).
        normals:
            Outward unit normals of shape ``(N, 3)`` (or ``(3,)`` if 1D input).
        """
        arr = np.asarray(pts_pelvis, dtype=np.float64)
        single = arr.ndim == 1
        pts = arr.reshape(1, 3) if single else arr.reshape(-1, 3)
        n_pts = pts.shape[0]
        if n_pts == 0:
            return np.zeros(0, dtype=np.float64), np.zeros((0, 3), dtype=np.float64)

        center = np.array([0.0, self.y_c, 0.0], dtype=np.float64)
        d = pts - center[None, :]
        d_norm = np.linalg.norm(d, axis=1)
        degen = d_norm < 1e-9
        d_safe = np.where(degen[:, None], np.array([[0.0, 0.0, 1e-6]], dtype=np.float64), d)

        F0, _ = self._eval_F_and_grad(pts)
        outside = F0 > 1.0

        t_lo = np.where(outside, 0.0, 1.0)
        t_hi = np.where(outside, 1.0, 2.0)

        # Expand upper bracket for interior points until F(c + t_hi * d) >= 1
        for _ in range(18):
            q_hi = center[None, :] + t_hi[:, None] * d_safe
            F_hi, _ = self._eval_F_and_grad(q_hi)
            need = (~outside) & (F_hi < 1.0)
            if not np.any(need):
                break
            t_lo = np.where(need, t_hi, t_lo)
            t_hi = np.where(need, t_hi * 2.0, t_hi)

        # Radial bisection onto F = 1
        for _ in range(22):
            t_mid = 0.5 * (t_lo + t_hi)
            q_mid = center[None, :] + t_mid[:, None] * d_safe
            F_mid, _ = self._eval_F_and_grad(q_mid)
            hi_side = F_mid >= 1.0
            t_hi = np.where(hi_side, t_mid, t_hi)
            t_lo = np.where(hi_side, t_lo, t_mid)

        q = center[None, :] + (0.5 * (t_lo + t_hi))[:, None] * d_safe

        # Closest-point tangent refinement + Newton retraction onto F = 1
        for _ in range(4):
            Fq, gq = self._eval_F_and_grad(q)
            gn2 = np.sum(gq * gq, axis=1) + 1e-16
            # Newton retraction onto F = 1
            q = q - gq * ((Fq - 1.0) / gn2)[:, None]

            # Tangent slide toward foot of perpendicular from pts
            Fq, gq = self._eval_F_and_grad(q)
            gn = np.sqrt(np.sum(gq * gq, axis=1) + 1e-16)
            nq = gq / gn[:, None]
            diff = pts - q
            cur_d2 = np.sum(diff * diff, axis=1)
            dot_n = np.sum(diff * nq, axis=1)
            tan_step = diff - dot_n[:, None] * nq
            q_try = q + 0.5 * tan_step
            # Retract q_try back onto F = 1 (2 Newton steps)
            for _ in range(2):
                Ft, gt = self._eval_F_and_grad(q_try)
                gtn2 = np.sum(gt * gt, axis=1) + 1e-16
                q_try = q_try - gt * ((Ft - 1.0) / gtn2)[:, None]
            try_d2 = np.sum((pts - q_try) ** 2, axis=1)
            accept = try_d2 < cur_d2
            q = np.where(accept[:, None], q_try, q)

        # Final Newton polish onto F = 1
        Fq, gq = self._eval_F_and_grad(q)
        gn2 = np.sum(gq * gq, axis=1) + 1e-16
        q = q - gq * ((Fq - 1.0) / gn2)[:, None]
        _, gq = self._eval_F_and_grad(q)
        gn = np.sqrt(np.sum(gq * gq, axis=1))
        normals = np.where(
            gn[:, None] > 1e-10,
            gq / np.maximum(gn[:, None], 1e-10),
            np.array([[0.0, 0.0, 1.0]], dtype=np.float64),
        )

        dist = np.linalg.norm(pts - q, axis=1)
        sd = np.where(F0 >= 1.0, dist, -dist)
        if np.any(degen):
            min_r = min(self.r_x0 * 0.85, self.r_z0 * 0.85, self.h)
            sd = np.where(degen, -min_r, sd)
            normals = np.where(degen[:, None], np.array([[0.0, 0.0, 1.0]], dtype=np.float64), normals)

        if single:
            return float(sd[0]), normals[0]
        return sd, normals

    def anticipated_violation(self, signed_dist: np.ndarray, radius: np.ndarray) -> np.ndarray:
        """Compute C^1 anticipated violation ``m(radius - signed_dist)`` using ``margin_b``."""
        return np.asarray(anticipation_margin(radius - signed_dist, b=self.margin_b), dtype=np.float64)


def resolve_arm_vs_torso_qp(
    skeleton: SkeletonData,
    torso_sdf: TorsoSuperellipsoidSDF,
    *,
    pose_euler: Optional[Union[str, Mapping[str, Sequence[float]]]] = None,
    quat_overrides: Optional[Mapping[str, Sequence[float]]] = None,
    root_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    sides: Sequence[str] = ("l", "r"),
    clearance_m: float = 0.004,
    authority: float = 1.0,
    max_outer_iters: int = 10,
    dual_sweeps: int = 16,
    step_clamp_rad: float = 0.18,
    n_samples_per_segment: int = 6,
) -> Tuple[Dict[str, Tuple[float, float, float, float]], float]:
    """Resolve upper-arm and forearm vs torso penetration via Hildreth Dual QP on SO(3).

    Samples 6 fractions per segment along ``upper_arm_{side}`` and ``forearm_{side}``,
    linearizes the tapered superellipsoid SDF with C^1 anticipation margin, and minimizes
    ``||theta||^2`` from the authored pose using up to 10 Gauss-Newton iterations and
    16 Hildreth dual sweeps per iteration (clamped to ``0.18 rad`` per joint step).
    """
    eff_quats = _effective_quat_overrides(skeleton, pose_euler, quat_overrides)
    auth = max(0.0, min(1.0, float(authority)))
    if auth <= 1e-6:
        return eff_quats, 0.0

    by_name = {j.name: i for i, j in enumerate(skeleton.joints)}
    pelvis_idx = by_name.get("pelvis", 0)
    s = _skeleton_height_scale(skeleton)

    fracs_up = np.linspace(0.30, 0.96, max(2, int(n_samples_per_segment)))
    fracs_fa = np.linspace(0.12, 0.96, max(2, int(n_samples_per_segment)))
    max_pen_remaining = 0.0

    # Joint regularization weights (slightly prefer shoulder swing over unnatural elbow twist)
    inv_w = np.array([1.2, 1.2, 1.2, 0.85, 0.85, 0.85], dtype=np.float64)

    for sd in sides:
        up_name = f"upper_arm_{sd}"
        fa_name = f"forearm_{sd}"
        if up_name not in by_name or fa_name not in by_name:
            continue
        up_idx = by_name[up_name]
        fa_idx = by_name[fa_name]

        q_up_auth = eff_quats[up_name]
        q_fa_auth = eff_quats[fa_name]
        theta = np.zeros(6, dtype=np.float64)  # [theta_up (3), theta_fa (3)] in world-aligned pivot delta

        # Baseline world transforms at authored pose
        W_auth, _ = compute_world_bone_matrices(skeleton, pose=None, root_offset=root_offset, quat_overrides=eff_quats)
        W_pelvis = np.asarray(W_auth[pelvis_idx], dtype=np.float64).reshape(4, 4)
        R_pelvis = W_pelvis[:3, :3]
        t_pelvis = W_pelvis[:3, 3]

        up_rad0 = max(float(skeleton.joints[up_idx].radius), 0.036 * s)
        up_rad1 = max(float(skeleton.joints[up_idx].radius) * 0.86, 0.031 * s)
        fa_rad0 = max(float(skeleton.joints[fa_idx].radius), 0.030 * s)
        fa_rad1 = max(float(skeleton.joints[fa_idx].radius) * 0.78, 0.024 * s)

        trial_quats = dict(eff_quats)

        for _outer in range(max(1, int(max_outer_iters))):
            # Apply current theta = [theta_up, theta_fa] relative to authored pose
            R_dup = so3_exp(theta[:3])
            trial_quats[up_name] = _apply_world_delta_rot_to_joint(skeleton, W_auth, up_idx, R_dup)
            trial_quats[fa_name] = q_fa_auth
            W_mid, _ = compute_world_bone_matrices(skeleton, pose=None, root_offset=root_offset, quat_overrides=trial_quats)
            R_dfa = so3_exp(theta[3:])
            trial_quats[fa_name] = _apply_world_delta_rot_to_joint(skeleton, W_mid, fa_idx, R_dfa)
            W_cur, _ = compute_world_bone_matrices(skeleton, pose=None, root_offset=root_offset, quat_overrides=trial_quats)

            up_h, up_t = _posed_joint_head_tail(skeleton, W_cur, up_idx)
            fa_h, fa_t = _posed_joint_head_tail(skeleton, W_cur, fa_idx)

            pts_w: List[np.ndarray] = []
            rads: List[float] = []
            is_forearm: List[bool] = []
            for f in fracs_up:
                pts_w.append(up_h + (up_t - up_h) * float(f))
                rads.append(up_rad0 + (up_rad1 - up_rad0) * float(f) + clearance_m)
                is_forearm.append(False)
            for f in fracs_fa:
                pts_w.append(fa_h + (fa_t - fa_h) * float(f))
                rads.append(fa_rad0 + (fa_rad1 - fa_rad0) * float(f) + clearance_m)
                is_forearm.append(True)

            pts_w_arr = np.asarray(pts_w, dtype=np.float64)
            rads_arr = np.asarray(rads, dtype=np.float64)
            pts_pel = (pts_w_arr - t_pelvis[None, :]) @ R_pelvis

            sd_vals, n_pel = torso_sdf.eval_sdf(pts_pel)
            sd_arr = np.asarray(sd_vals, dtype=np.float64)
            v_arr = torso_sdf.anticipated_violation(sd_arr, rads_arr) * auth

            active = np.nonzero(v_arr > 1e-5)[0]
            if len(active) == 0:
                break

            n_world = n_pel @ R_pelvis.T
            J_up_T = transpose_exp_jacobian(theta[:3])
            J_fa_T = transpose_exp_jacobian(theta[3:])

            rows: List[np.ndarray] = []
            rhs: List[float] = []
            for idx_s in active:
                p_i = pts_w_arr[idx_s]
                n_i = n_world[idx_s]
                g_up = J_up_T @ np.cross(p_i - up_h, n_i)
                if is_forearm[idx_s]:
                    g_fa = J_fa_T @ np.cross(p_i - fa_h, n_i)
                else:
                    g_fa = np.zeros(3, dtype=np.float64)
                a_row = np.concatenate([g_up, g_fa])
                if float(np.dot(a_row, a_row)) < 1e-12:
                    continue
                rows.append(a_row)
                # Linearize around current theta: a^T (u - theta) >= v  =>  a^T u >= v + a^T theta
                rhs.append(float(v_arr[idx_s]) + float(np.dot(a_row, theta)))

            if not rows:
                break

            A_mat = np.asarray(rows, dtype=np.float64)
            b_vec = np.asarray(rhs, dtype=np.float64)
            u_new, _ = _solve_hildreth_qp(A_mat, b_vec, inv_w_diag=inv_w, sweeps=dual_sweeps)
            d_theta = u_new - theta

            # Clamp per-joint SO(3) step to step_clamp_rad
            for sl in (slice(0, 3), slice(3, 6)):
                dn = float(np.linalg.norm(d_theta[sl]))
                if dn > step_clamp_rad:
                    d_theta[sl] *= step_clamp_rad / dn

            theta = theta + d_theta
            if float(np.linalg.norm(d_theta)) < 1e-5:
                break

        # Commit solved arm rotations (blend smoothly by authority if < 1)
        R_dup = so3_exp(theta[:3])
        q_up_final = _apply_world_delta_rot_to_joint(skeleton, W_auth, up_idx, R_dup)
        if auth < 1.0:
            q_up_final = quat_slerp(q_up_auth, q_up_final, auth)
        eff_quats[up_name] = q_up_final

        W_mid, _ = compute_world_bone_matrices(skeleton, pose=None, root_offset=root_offset, quat_overrides=eff_quats)
        R_dfa = so3_exp(theta[3:])
        q_fa_final = _apply_world_delta_rot_to_joint(skeleton, W_mid, fa_idx, R_dfa)
        if auth < 1.0:
            q_fa_final = quat_slerp(q_fa_auth, q_fa_final, auth)
        eff_quats[fa_name] = q_fa_final

        # Measure remaining hard penetration
        W_end, _ = compute_world_bone_matrices(skeleton, pose=None, root_offset=root_offset, quat_overrides=eff_quats)
        up_h, up_t = _posed_joint_head_tail(skeleton, W_end, up_idx)
        fa_h, fa_t = _posed_joint_head_tail(skeleton, W_end, fa_idx)
        pts_check = np.asarray(
            [up_h + (up_t - up_h) * float(f) for f in fracs_up]
            + [fa_h + (fa_t - fa_h) * float(f) for f in fracs_fa],
            dtype=np.float64,
        )
        rads_check = np.asarray(
            [up_rad0 + (up_rad1 - up_rad0) * float(f) for f in fracs_up]
            + [fa_rad0 + (fa_rad1 - fa_rad0) * float(f) for f in fracs_fa],
            dtype=np.float64,
        )
        pts_pel = (pts_check - t_pelvis[None, :]) @ R_pelvis
        sd_end, _ = torso_sdf.eval_sdf(pts_pel)
        pen = float(np.max(np.maximum(0.0, rads_check - np.asarray(sd_end, dtype=np.float64))))
        if pen > max_pen_remaining:
            max_pen_remaining = pen

    return eff_quats, max_pen_remaining


# ============================================================================
# Layer 2: Rigid-Hand Sphere-vs-Capsule + 2-Link Analytical Rotation Lift
# ============================================================================
def _analytical_2link_elbow(
    p_shoulder: np.ndarray,
    p_elbow_hint: np.ndarray,
    p_wrist_target: np.ndarray,
    L1: float,
    L2: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact 2-link analytical elbow & reachable wrist positions via Law of Cosines."""
    sw = p_wrist_target - p_shoulder
    d = float(np.linalg.norm(sw))
    d_min = abs(L1 - L2) + 1e-4
    d_max = (L1 + L2) - 1e-4
    if d < 1e-8:
        dir_sw = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        d_clamped = d_min
    else:
        dir_sw = sw / d
        d_clamped = max(d_min, min(d_max, d))
    p_wrist_eff = p_shoulder + dir_sw * d_clamped

    cos_a = (L1 * L1 + d_clamped * d_clamped - L2 * L2) / max(2.0 * L1 * d_clamped, 1e-9)
    cos_a = max(-1.0, min(1.0, cos_a))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))

    pole_vec = p_elbow_hint - p_shoulder
    pole_perp = pole_vec - float(np.dot(pole_vec, dir_sw)) * dir_sw
    pn = float(np.linalg.norm(pole_perp))
    if pn < 1e-8:
        ref = np.array([0.0, 0.0, -1.0], dtype=np.float64) if abs(dir_sw[2]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        pole_perp = np.cross(dir_sw, ref)
        pn = max(float(np.linalg.norm(pole_perp)), 1e-8)
    pole_unit = pole_perp / pn

    p_elbow_new = p_shoulder + dir_sw * (L1 * cos_a) + pole_unit * (L1 * sin_a)
    return p_elbow_new, p_wrist_eff


def resolve_limb_capsules(
    skeleton: SkeletonData,
    *,
    pose_euler: Optional[Union[str, Mapping[str, Sequence[float]]]] = None,
    quat_overrides: Optional[Mapping[str, Sequence[float]]] = None,
    root_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    sides: Sequence[str] = ("l", "r"),
    clearance_m: float = 0.004,
    pole_shift_ratio: float = 0.60,
    authority_fn: Optional[Any] = None,
    max_passes: int = 3,
) -> Tuple[Dict[str, Tuple[float, float, float, float]], List[Tuple[str, str, float]]]:
    """Resolve mobile arm/hand spheres against posed torso & thigh capsules with 2-link rotation lift.

    Translates each ipsilateral hand rigidly (wrist, palm, and fingertips share a single
    push vector so fingers never shear off the palm), then lifts positional deltas back into
    clean ``upper_arm`` / ``forearm`` rotations via 2-link analytical parent-swing with
    60% of the distal hand delta shifting the elbow pole hint.
    """
    eff_quats = _effective_quat_overrides(skeleton, pose_euler, quat_overrides)
    by_name = {j.name: i for i, j in enumerate(skeleton.joints)}
    s = _skeleton_height_scale(skeleton)
    static_bones = ("pelvis", "spine", "chest", "neck", "head", "thigh_l", "thigh_r")

    contacts_log: List[Tuple[str, str, float]] = []

    for _pass in range(max(1, int(max_passes))):
        W_cur, _ = compute_world_bone_matrices(skeleton, pose=None, root_offset=root_offset, quat_overrides=eff_quats)
        body_caps = _extract_named_body_capsules(
            skeleton, W_cur, extra_margin=clearance_m, tight=True, bone_subset=static_bones
        )
        any_push = False

        for sd in sides:
            up_name = f"upper_arm_{sd}"
            fa_name = f"forearm_{sd}"
            ha_name = f"hand_{sd}"
            if up_name not in by_name or fa_name not in by_name or ha_name not in by_name:
                continue
            up_idx = by_name[up_name]
            fa_idx = by_name[fa_name]
            ha_idx = by_name[ha_name]

            p_shoulder, _ = _posed_joint_head_tail(skeleton, W_cur, up_idx)
            p_elbow, _ = _posed_joint_head_tail(skeleton, W_cur, fa_idx)
            p_wrist, p_hand_tail = _posed_joint_head_tail(skeleton, W_cur, ha_idx)
            p_palm = 0.55 * p_wrist + 0.45 * p_hand_tail

            # 1) Elbow sphere vs torso & thigh capsules
            r_elbow = 0.036 * s
            delta_elbow = np.zeros(3, dtype=np.float64)
            for cap in body_caps:
                auth = 1.0 if authority_fn is None else float(authority_fn(f"elbow_{sd}", cap.name))
                if auth <= 1e-6:
                    continue
                sd_val, n_out, _ = _point_vs_capsule(p_elbow, cap)
                pen = r_elbow - sd_val
                if pen > 1e-5:
                    push = n_out * (pen * auth)
                    # Accumulate directional max so multiple capsules do not double-push
                    proj = float(np.dot(delta_elbow, n_out))
                    if proj < pen * auth:
                        delta_elbow += n_out * (pen * auth - proj)
                    contacts_log.append((f"elbow_{sd}", cap.name, float(pen)))

            # 2) Rigid hand spheres (wrist, palm, fingertip envelope) -> single rigid delta_hand
            hand_spheres = [
                (f"wrist_{sd}", p_wrist, 0.028 * s),
                (f"palm_{sd}", p_palm, 0.034 * s),
                (f"hand_{sd}", p_hand_tail, 0.026 * s),
            ]
            delta_hand = np.zeros(3, dtype=np.float64)
            for s_name, s_pos, s_rad in hand_spheres:
                for cap in body_caps:
                    auth = 1.0 if authority_fn is None else float(authority_fn(s_name, cap.name))
                    if auth <= 1e-6:
                        continue
                    sd_val, n_out, _ = _point_vs_capsule(s_pos, cap)
                    pen = s_rad - sd_val
                    if pen > 1e-5:
                        req = pen * auth
                        proj = float(np.dot(delta_hand, n_out))
                        if proj < req:
                            delta_hand += n_out * (req - proj)
                        contacts_log.append((s_name, cap.name, float(pen)))

            if float(np.linalg.norm(delta_elbow)) < 1e-5 and float(np.linalg.norm(delta_hand)) < 1e-5:
                continue

            any_push = True
            L1 = float(np.linalg.norm(p_elbow - p_shoulder))
            L2 = float(np.linalg.norm(p_wrist - p_elbow))
            if L1 < 1e-5 or L2 < 1e-5:
                continue

            # 60% of distal hand delta shifts elbow pole so the shoulder swings naturally
            p_elbow_hint = p_elbow + delta_elbow + float(pole_shift_ratio) * delta_hand
            p_wrist_target = p_wrist + delta_hand
            p_elbow_new, p_wrist_new = _analytical_2link_elbow(p_shoulder, p_elbow_hint, p_wrist_target, L1, L2)

            # Analytical parent-swing lift: upper_arm then forearm
            q_swing_up = quat_from_two_vectors(p_elbow - p_shoulder, p_elbow_new - p_shoulder)
            R_swing_up = quat_to_mat4(q_swing_up)[:3, :3]
            eff_quats[up_name] = _apply_world_delta_rot_to_joint(skeleton, W_cur, up_idx, R_swing_up)

            # Recompute forearm world frame after upper_arm swing
            W_after_up, _ = compute_world_bone_matrices(skeleton, pose=None, root_offset=root_offset, quat_overrides=eff_quats)
            p_e_mid, _ = _posed_joint_head_tail(skeleton, W_after_up, fa_idx)
            p_w_mid, _ = _posed_joint_head_tail(skeleton, W_after_up, ha_idx)
            q_swing_fa = quat_from_two_vectors(p_w_mid - p_e_mid, p_wrist_new - p_e_mid)
            R_swing_fa = quat_to_mat4(q_swing_fa)[:3, :3]
            eff_quats[fa_name] = _apply_world_delta_rot_to_joint(skeleton, W_after_up, fa_idx, R_swing_fa)
            # Hand & all 15 finger bones retain their exact local rotations -> rigid hand, zero shear!

        if not any_push:
            break

    return eff_quats, contacts_log


# ============================================================================
# Layer 3: WeaponClearanceSolver (SO(3) Active-Set QP + Branch-Anchored Warm Start)
# ============================================================================
class WeaponClearanceSolver:
    """SO(3) active-set QP solver preventing weapon blade/hilt clipping against body capsules.

    Rotates the weapon assembly about ``pivot_bone`` (default ``"shoulder_r"`` or ``"hand_r"``)
    via ``exp([x]_x) in SO(3)``, using exact ``transpose_exp_jacobian(x)`` gradients,
    Hildreth dual sweeps, 1/2/3-plane combinatorial active-set fallback, and branch-anchored
    temporal warm-starting so blades never clip the torso/legs or flip topological branches.
    """

    def __init__(
        self,
        *,
        pivot_bone: str = "shoulder_r",
        clearance_m: float = 0.012,
        warm_decay: float = 0.85,
        branch_weight: float = 0.25,
        max_outer_iters: int = 12,
        dual_sweeps: int = 16,
        step_clamp_rad: float = 0.28,
        max_angle_rad: float = 1.85,
        n_blade_samples: int = 7,
    ) -> None:
        self.pivot_bone = str(pivot_bone)
        self.clearance_m = float(clearance_m)
        self.warm_decay = float(warm_decay)
        self.branch_weight = float(branch_weight)
        self.max_outer_iters = int(max_outer_iters)
        self.dual_sweeps = int(dual_sweeps)
        self.step_clamp_rad = float(step_clamp_rad)
        self.max_angle_rad = float(max_angle_rad)
        self.n_blade_samples = max(2, int(n_blade_samples))
        self.prev_x: np.ndarray = np.zeros(3, dtype=np.float64)

    def reset(self) -> None:
        """Reset branch-anchored temporal warm-start state."""
        self.prev_x = np.zeros(3, dtype=np.float64)

    def solve(
        self,
        skeleton: SkeletonData,
        *,
        pose_euler: Optional[Union[str, Mapping[str, Sequence[float]]]] = None,
        quat_overrides: Optional[Mapping[str, Sequence[float]]] = None,
        root_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        weapon_segment_world: Optional[Tuple[Sequence[float], Sequence[float]]] = None,
        weapon_segment_hand_local: Optional[Tuple[Sequence[float], Sequence[float]]] = None,
        hand_bone: str = "hand_r",
        weapon_radius_m: float = 0.015,
        pivot_bone: Optional[str] = None,
        body_bones: Optional[Sequence[str]] = None,
        authority_fn: Optional[Any] = None,
        dt: Optional[float] = None,
    ) -> Tuple[Dict[str, Tuple[float, float, float, float]], np.ndarray, float]:
        """Resolve weapon segment clearance against posed body capsules.

        Returns
        -------
        updated_quats:
            Updated local quaternion overrides with pivot clearance rotation applied.
        x_sol:
            Solved SO(3) axis-angle vector (rad) applied around ``pivot_bone``.
        max_penetration_m:
            Remaining maximum blade/hilt penetration after solving.
        """
        eff_quats = _effective_quat_overrides(skeleton, pose_euler, quat_overrides)
        by_name = {j.name: i for i, j in enumerate(skeleton.joints)}
        p_bone = pivot_bone or self.pivot_bone
        if p_bone not in by_name:
            p_bone = hand_bone if hand_bone in by_name else skeleton.joints[0].name
        p_idx = by_name[p_bone]

        W0, _ = compute_world_bone_matrices(skeleton, pose=None, root_offset=root_offset, quat_overrides=eff_quats)
        pivot_pos, _ = _posed_joint_head_tail(skeleton, W0, p_idx)

        if weapon_segment_world is not None:
            seg_a0 = np.asarray(weapon_segment_world[0], dtype=np.float64).reshape(3)
            seg_b0 = np.asarray(weapon_segment_world[1], dtype=np.float64).reshape(3)
        elif weapon_segment_hand_local is not None and hand_bone in by_name:
            W_hand = np.asarray(W0[by_name[hand_bone]], dtype=np.float64).reshape(4, 4)
            la = np.array([*weapon_segment_hand_local[0][:3], 1.0], dtype=np.float64)
            lb = np.array([*weapon_segment_hand_local[1][:3], 1.0], dtype=np.float64)
            seg_a0 = (W_hand @ la)[:3]
            seg_b0 = (W_hand @ lb)[:3]
        else:
            self.prev_x *= self.warm_decay
            return eff_quats, np.zeros(3, dtype=np.float64), 0.0

        # Default body capsules excluding the weapon-bearing ipsilateral arm
        if body_bones is None:
            side_sfx = "_r" if p_bone.endswith("_r") or hand_bone.endswith("_r") else "_l"
            other_sfx = "_l" if side_sfx == "_r" else "_r"
            body_bones = (
                "pelvis",
                "spine",
                "chest",
                "neck",
                "head",
                "thigh_l",
                "thigh_r",
                "shin_l",
                "shin_r",
                f"upper_arm{other_sfx}",
                f"forearm{other_sfx}",
            )

        caps = _extract_named_body_capsules(
            skeleton, W0, extra_margin=self.clearance_m, tight=True, bone_subset=body_bones
        )
        r_a0 = seg_a0 - pivot_pos
        r_b0 = seg_b0 - pivot_pos
        sample_ts = np.linspace(0.0, 1.0, self.n_blade_samples)
        w_rad = float(weapon_radius_m)

        # Branch-anchored exponential relaxation warm start
        if dt is not None and dt > 0.0:
            decay = math.exp(-float(dt) / 0.14)
        else:
            decay = self.warm_decay
        x_anchor = decay * self.prev_x
        x_reg = self.branch_weight * x_anchor

        def _collect_contacts(x_vec: np.ndarray) -> List[Tuple[str, np.ndarray, np.ndarray, float]]:
            R = so3_exp(x_vec)
            sa = pivot_pos + R @ r_a0
            sb = pivot_pos + R @ r_b0
            contacts: List[Tuple[str, np.ndarray, np.ndarray, float]] = []
            for cap in caps:
                auth = 1.0 if authority_fn is None else float(authority_fn("weapon", cap.name))
                if auth <= 1e-6:
                    continue
                cap_axis = cap.p1 - cap.p0
                ca_n = float(np.linalg.norm(cap_axis))
                u_axis = cap_axis / ca_n if ca_n > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)

                # Analytic closest-point contact between full weapon segment and capsule axis
                cw, cc, tw, tc = _closest_points_segments(sa, sb, cap.p0, cap.p1)
                cap_r = cap.r0 + (cap.r1 - cap.r0) * tc
                diff = cw - cc
                dist = float(np.linalg.norm(diff))

                # Stable outward escape normal perpendicular to both capsule axis and blade direction
                u_blade = sb - sa
                ub_n = float(np.linalg.norm(u_blade))
                u_blade = u_blade / ub_n if ub_n > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)

                pref = np.array([0.0, 0.0, 1.0], dtype=np.float64) + 0.5 * (pivot_pos - cc)
                esc_perp = np.cross(u_blade, u_axis)
                ep_n = float(np.linalg.norm(esc_perp))
                if ep_n > 1e-6:
                    esc_u = esc_perp / ep_n
                    if float(np.dot(esc_u, pref)) < 0.0:
                        esc_u = -esc_u
                else:
                    esc = pref - u_axis * float(np.dot(pref, u_axis))
                    en = float(np.linalg.norm(esc))
                    esc_u = esc / en if en > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

                if dist < 0.35 * cap_r:
                    # Deep core piercing: avoid noisy/flipping normals across the capsule centerline
                    n_out = esc_u
                else:
                    n_out = diff / dist
                    if float(np.dot(n_out, esc_u)) < -0.25 and dist < cap_r:
                        # Deep on far side of capsule: keep consistent outward branch toward pivot
                        n_out = esc_u

                pen = (cap_r + w_rad) - dist
                best_r = cw - pivot_pos
                best_n = n_out
                best_pen = pen

                # Also check interior blade samples, keeping only the single deepest consistent contact
                for t_s in sample_ts[1:-1]:
                    ps = sa + (sb - sa) * float(t_s)
                    sd_s, n_s, c_s = _point_vs_capsule(ps, cap)
                    pen_s = w_rad - sd_s
                    if pen_s > best_pen:
                        if float(np.dot(n_s, esc_u)) < 0.0:
                            n_s = esc_u
                        best_pen = pen_s
                        best_r = ps - pivot_pos
                        best_n = n_s

                if best_pen > -0.005:
                    contacts.append(
                        (cap.name, best_r, best_n, float(anticipation_margin(best_pen, 0.005)) * auth)
                    )
            return contacts

        # Quick check at identity when warm start is near zero
        if float(np.linalg.norm(x_anchor)) < 1e-4:
            init_contacts = _collect_contacts(np.zeros(3, dtype=np.float64))
            if not any(c[3] > 1e-5 for c in init_contacts):
                self.prev_x = np.zeros(3, dtype=np.float64)
                return eff_quats, np.zeros(3, dtype=np.float64), 0.0

        x = x_anchor.copy()
        for _outer in range(max(1, self.max_outer_iters)):
            contacts = _collect_contacts(x)
            active = [c for c in contacts if c[3] > 1e-5]
            if not active:
                # Clear of obstacles: relax cleanly toward identity along current branch
                x = 0.5 * x_reg
                if not any(c[3] > 1e-5 for c in _collect_contacts(x)):
                    x = np.zeros(3, dtype=np.float64)
                    if any(c[3] > 1e-5 for c in _collect_contacts(x)):
                        x = 0.5 * x_reg
                break

            JT = transpose_exp_jacobian(x)
            rows: List[np.ndarray] = []
            rhs: List[float] = []
            for _cname, r_rel, n_out, viol in active:
                g = JT @ np.cross(r_rel, n_out)
                if float(np.dot(g, g)) < 1e-12:
                    continue
                rows.append(g)
                rhs.append(float(viol) + float(np.dot(g, x)))

            if not rows:
                break

            A_mat = np.asarray(rows, dtype=np.float64)
            b_vec = np.asarray(rhs, dtype=np.float64)

            # 1) Primary solve: Hildreth dual sweeps centered at branch-anchored x_reg
            bt = b_vec - A_mat @ x_reg
            dy_h, _ = _solve_hildreth_qp(A_mat, bt, sweeps=self.dual_sweeps)
            x_h = x_reg + dy_h
            h_viol = float(np.max(b_vec - A_mat @ x_h))

            # 2) Exact 1/2/3-plane combinatorial active-set fallback if Hildreth has residual
            if h_viol > 2e-4:
                x_as = _solve_active_set_123_so3(A_mat, b_vec, x_reg=x_reg)
                as_viol = float(np.max(b_vec - A_mat @ x_as))
                x_target = x_as if as_viol < h_viol - 1e-6 else x_h
            else:
                x_target = x_h

            dx = x_target - x
            dx_norm = float(np.linalg.norm(dx))
            if dx_norm > self.step_clamp_rad:
                dx *= self.step_clamp_rad / dx_norm
            x = x + dx
            xn = float(np.linalg.norm(x))
            if xn > self.max_angle_rad:
                x *= self.max_angle_rad / xn
            if dx_norm < 1e-5:
                break

        self.prev_x = x.copy()

        # Apply solved rotation to pivot_bone
        if float(np.linalg.norm(x)) > 1e-7:
            R_x = so3_exp(x)
            eff_quats[p_bone] = _apply_world_delta_rot_to_joint(skeleton, W0, p_idx, R_x)

        # Measure exact remaining hard penetration (excluding anticipation band)
        R_final = so3_exp(x)
        sa_f = pivot_pos + R_final @ r_a0
        sb_f = pivot_pos + R_final @ r_b0
        max_pen = 0.0
        for cap in caps:
            auth = 1.0 if authority_fn is None else float(authority_fn("weapon", cap.name))
            if auth <= 1e-6:
                continue
            cw, cc, _tw, tc = _closest_points_segments(sa_f, sb_f, cap.p0, cap.p1)
            cap_r = (cap.r0 - self.clearance_m) + ((cap.r1 - self.clearance_m) - (cap.r0 - self.clearance_m)) * tc
            pen = (cap_r + w_rad) - float(np.linalg.norm(cw - cc))
            if pen > max_pen:
                max_pen = float(pen)

        return eff_quats, x, max_pen


# ============================================================================
# Compile-Time / Bake-Time Verifier, Contact Windows & 48-Bit Certificates
# ============================================================================
@dataclass
class AllowContactWindow:
    """Authorized contact schedule between two primitive names with smoothstep exit blend."""

    prim_a: str
    prim_b: str
    t_start: float
    t_end: float
    exit_blend: float = 0.08

    def matches(self, a: str, b: str) -> bool:
        pa = self.prim_a.strip().lower()
        pb = self.prim_b.strip().lower()
        xa = a.strip().lower()
        xb = b.strip().lower()

        def _m(pat: str, val: str) -> bool:
            return pat == "*" or pat == val or val.startswith(pat)

        return (_m(pa, xa) and _m(pb, xb)) or (_m(pa, xb) and _m(pb, xa))

    def authority(self, time_s: float) -> float:
        """Return collision enforcement authority ``alpha in [0, 1]`` at ``time_s``.

        - Inside ``[t_start, t_end]``: ``0.0`` (contact permitted).
        - On ``(t_end, t_end + exit_blend)``: smoothstep ramp ``0 -> 1``.
        - Outside window: ``1.0`` (full enforcement).
        """
        t = float(time_s)
        if self.t_start <= t <= self.t_end:
            return 0.0
        if t > self.t_end and self.exit_blend > 1e-9 and t < self.t_end + self.exit_blend:
            return _smoothstep(self.t_end, self.t_end + self.exit_blend, t)
        return 1.0


@dataclass
class CollisionDiagnostic:
    """Actionable collision or deviation-budget diagnostic entry."""

    frame: int
    time_s: float
    prim_a: str
    prim_b: str
    penetration_m: float
    message: str

    @classmethod
    def from_penetration(
        cls,
        frame: int,
        time_s: float,
        prim_a: str,
        prim_b: str,
        penetration_m: float,
    ) -> "CollisionDiagnostic":
        msg = f"frame {frame} (t={time_s:.3f}s): {prim_a} \u2229 {prim_b}, pen {penetration_m * 100.0:.2f} cm"
        return cls(
            frame=int(frame),
            time_s=float(time_s),
            prim_a=str(prim_a),
            prim_b=str(prim_b),
            penetration_m=float(penetration_m),
            message=msg,
        )


@dataclass
class ClearanceWitness:
    """Pairwise clearance witness stored inside a frame certificate."""

    prim_a: str
    prim_b: str
    clearance_m: float
    witness_a: Tuple[float, float, float]
    witness_b: Tuple[float, float, float]


@dataclass
class FrameClearanceCertificate:
    """Baked 48-bit rotation + Top-8 clearance witness certificate for O(1) runtime check."""

    frame: int
    time_s: float
    packed_quats48: Dict[str, int]
    top8_witnesses: List[ClearanceWitness]
    min_clearance_m: float
    max_deviation_deg: float
    verified: bool

    def verify_o1(
        self,
        quat_overrides: Mapping[str, Sequence[float]],
        *,
        tol_deg: float = 0.05,
    ) -> bool:
        """Verify in O(1) that an unperturbed runtime frame matches this baked certificate."""
        if not self.verified:
            return False
        for jname, packed in self.packed_quats48.items():
            if jname not in quat_overrides:
                return False
            q_cert = unpack_quat48(packed)
            if quat_angular_error_deg(quat_overrides[jname], q_cert) > tol_deg:
                return False
        return True


@dataclass
class FrameSolveResult:
    """Outcome of `PoseCollisionPipeline.solve_frame`."""

    ok: bool
    mode: str
    frame: int
    time_s: float
    quat_overrides: Dict[str, Tuple[float, float, float, float]]
    max_penetration_m: float
    max_deviation_deg: float
    diagnostics: List[CollisionDiagnostic] = field(default_factory=list)
    certificate: Optional[FrameClearanceCertificate] = None


class PoseCollisionPipeline:
    """Compile-time / bake-time 3-layer pose & weapon collision pipeline.

    Orchestrates alternating projections:
        ``[Torso Lattice QP -> Capsule Push + Rotation Lift -> Weapon SO(3) Clearance]``
    with `strict`, `auto`, and `flex` enforcement modes, `AllowContactWindow` schedules,
    48-bit Smallest-Three quantization, and Top-8 `FrameClearanceCertificate` generation.
    """

    def __init__(
        self,
        skeleton: SkeletonData,
        *,
        scene: Optional[SceneModel] = None,
        torso_sdf: Optional[TorsoSuperellipsoidSDF] = None,
        weapon_solver: Optional[WeaponClearanceSolver] = None,
        mode: str = "auto",
        penetration_tol_m: float = 0.004,
        deviation_budget_deg: float = 35.0,
        allow_contact: Sequence[AllowContactWindow] = (),
        max_alternating_passes: int = 3,
    ) -> None:
        self.skeleton = skeleton
        self.torso_sdf = torso_sdf or TorsoSuperellipsoidSDF.fit_from_scene(scene, skeleton)
        self.weapon_solver = weapon_solver or WeaponClearanceSolver()
        self.mode = self._validate_mode(mode)
        self.penetration_tol_m = float(penetration_tol_m)
        self.deviation_budget_deg = float(deviation_budget_deg)
        self.allow_contact: List[AllowContactWindow] = list(allow_contact)
        self.max_alternating_passes = max(1, int(max_alternating_passes))

    @staticmethod
    def _validate_mode(mode: str) -> str:
        m = (mode or "auto").strip().lower()
        if m not in ("strict", "auto", "flex"):
            raise ValueError(f"Invalid collision mode '{mode}' (expected 'strict', 'auto', or 'flex').")
        return m

    def _pair_authority(
        self,
        prim_a: str,
        prim_b: str,
        time_s: float,
        windows: Sequence[AllowContactWindow],
    ) -> float:
        alpha = 1.0
        for w in windows:
            if w.matches(prim_a, prim_b):
                alpha = min(alpha, w.authority(time_s))
        return alpha

    def _audit_frame(
        self,
        frame: int,
        time_s: float,
        quats: Mapping[str, Tuple[float, float, float, float]],
        root_offset: Tuple[float, float, float],
        weapon_segment_hand_local: Optional[Tuple[Sequence[float], Sequence[float]]],
        weapon_radius_m: float,
        hand_bone: str,
        windows: Sequence[AllowContactWindow],
    ) -> Tuple[float, List[CollisionDiagnostic], List[ClearanceWitness]]:
        """Evaluate all pairwise clearances across Layers 1, 2, and 3."""
        W, _ = compute_world_bone_matrices(self.skeleton, pose=None, root_offset=root_offset, quat_overrides=quats)
        by_name = {j.name: i for i, j in enumerate(self.skeleton.joints)}
        s = _skeleton_height_scale(self.skeleton)
        pelvis_idx = by_name.get("pelvis", 0)
        W_pelvis = np.asarray(W[pelvis_idx], dtype=np.float64).reshape(4, 4)
        R_pelvis = W_pelvis[:3, :3]
        t_pelvis = W_pelvis[:3, 3]

        witnesses: List[ClearanceWitness] = []
        diagnostics: List[CollisionDiagnostic] = []
        max_pen = 0.0

        # Layer 1: arms vs torso SDF
        for sd in ("l", "r"):
            alpha_t = self._pair_authority(f"arm_{sd}", "torso", time_s, windows)
            if alpha_t <= 1e-6:
                continue
            for bprefix, r_scale, f_lo in (("upper_arm", 0.034, 0.30), ("forearm", 0.027, 0.12)):
                bname = f"{bprefix}_{sd}"
                if bname not in by_name:
                    continue
                h_pt, t_pt = _posed_joint_head_tail(self.skeleton, W, by_name[bname])
                fracs = np.linspace(f_lo, 0.96, 6)
                pts_w = np.asarray([h_pt + (t_pt - h_pt) * float(f) for f in fracs], dtype=np.float64)
                pts_p = (pts_w - t_pelvis[None, :]) @ R_pelvis
                sd_vals, n_pel = self.torso_sdf.eval_sdf(pts_p)
                sd_arr = np.asarray(sd_vals, dtype=np.float64)
                rad = r_scale * s
                clearances = sd_arr - rad
                worst_i = int(np.argmin(clearances))
                c_min = float(clearances[worst_i])
                p_w = pts_w[worst_i]
                n_w = R_pelvis @ n_pel[worst_i]
                p_surf = p_w - n_w * float(sd_arr[worst_i])
                witnesses.append(
                    ClearanceWitness(
                        prim_a=bname,
                        prim_b="torso",
                        clearance_m=c_min,
                        witness_a=(float(p_w[0]), float(p_w[1]), float(p_w[2])),
                        witness_b=(float(p_surf[0]), float(p_surf[1]), float(p_surf[2])),
                    )
                )
                pen = max(0.0, -c_min) * alpha_t
                if pen > max_pen:
                    max_pen = pen
                if pen > self.penetration_tol_m:
                    diagnostics.append(CollisionDiagnostic.from_penetration(frame, time_s, bname, "torso", pen))

        # Layer 2: limb spheres vs torso & thigh capsules
        body_caps = _extract_named_body_capsules(
            self.skeleton,
            W,
            extra_margin=0.0,
            tight=True,
            bone_subset=("pelvis", "spine", "chest", "neck", "head", "thigh_l", "thigh_r"),
        )
        for sd in ("l", "r"):
            ha_name = f"hand_{sd}"
            fa_name = f"forearm_{sd}"
            if ha_name not in by_name or fa_name not in by_name:
                continue
            p_elbow, _ = _posed_joint_head_tail(self.skeleton, W, by_name[fa_name])
            p_wrist, p_ht = _posed_joint_head_tail(self.skeleton, W, by_name[ha_name])
            p_palm = 0.55 * p_wrist + 0.45 * p_ht
            for sname, spos, srad in (
                (f"elbow_{sd}", p_elbow, 0.034 * s),
                (f"palm_{sd}", p_palm, 0.032 * s),
            ):
                for cap in body_caps:
                    alpha = self._pair_authority(sname, cap.name, time_s, windows)
                    if alpha <= 1e-6:
                        continue
                    sd_v, n_o, c_pt = _point_vs_capsule(spos, cap)
                    clr = sd_v - srad
                    witnesses.append(
                        ClearanceWitness(
                            prim_a=sname,
                            prim_b=cap.name,
                            clearance_m=float(clr),
                            witness_a=(float(spos[0]), float(spos[1]), float(spos[2])),
                            witness_b=(float(c_pt[0]), float(c_pt[1]), float(c_pt[2])),
                        )
                    )
                    pen = max(0.0, -clr) * alpha
                    if pen > max_pen:
                        max_pen = pen
                    if pen > self.penetration_tol_m:
                        diagnostics.append(CollisionDiagnostic.from_penetration(frame, time_s, sname, cap.name, pen))

        # Layer 3: weapon segment vs body capsules
        if weapon_segment_hand_local is not None and hand_bone in by_name:
            W_hand = np.asarray(W[by_name[hand_bone]], dtype=np.float64).reshape(4, 4)
            sa = (W_hand @ np.array([*weapon_segment_hand_local[0][:3], 1.0], dtype=np.float64))[:3]
            sb = (W_hand @ np.array([*weapon_segment_hand_local[1][:3], 1.0], dtype=np.float64))[:3]
            side_sfx = "_r" if hand_bone.endswith("_r") else "_l"
            other_sfx = "_l" if side_sfx == "_r" else "_r"
            w_caps = _extract_named_body_capsules(
                self.skeleton,
                W,
                extra_margin=0.0,
                tight=True,
                bone_subset=(
                    "pelvis", "spine", "chest", "neck", "head",
                    "thigh_l", "thigh_r", "shin_l", "shin_r",
                    f"upper_arm{other_sfx}", f"forearm{other_sfx}",
                ),
            )
            for cap in w_caps:
                alpha = self._pair_authority("weapon", cap.name, time_s, windows)
                if alpha <= 1e-6:
                    continue
                cw, cc, _tw, tc = _closest_points_segments(sa, sb, cap.p0, cap.p1)
                cap_r = cap.r0 + (cap.r1 - cap.r0) * tc
                clr = float(np.linalg.norm(cw - cc)) - (cap_r + float(weapon_radius_m))
                witnesses.append(
                    ClearanceWitness(
                        prim_a="weapon",
                        prim_b=cap.name,
                        clearance_m=clr,
                        witness_a=(float(cw[0]), float(cw[1]), float(cw[2])),
                        witness_b=(float(cc[0]), float(cc[1]), float(cc[2])),
                    )
                )
                pen = max(0.0, -clr) * alpha
                if pen > max_pen:
                    max_pen = pen
                if pen > self.penetration_tol_m:
                    diagnostics.append(CollisionDiagnostic.from_penetration(frame, time_s, "weapon", cap.name, pen))

        witnesses.sort(key=lambda w: w.clearance_m)
        return max_pen, diagnostics, witnesses[:8]

    def solve_frame(
        self,
        frame: int,
        time_s: float,
        *,
        pose_euler: Optional[Union[str, Mapping[str, Sequence[float]]]] = None,
        quat_overrides: Optional[Mapping[str, Sequence[float]]] = None,
        authored_quats: Optional[Mapping[str, Sequence[float]]] = None,
        root_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        weapon_segment_hand_local: Optional[Tuple[Sequence[float], Sequence[float]]] = None,
        weapon_radius_m: float = 0.015,
        hand_bone: str = "hand_r",
        pivot_bone: str = "shoulder_r",
        allow_contact: Optional[Sequence[AllowContactWindow]] = None,
        mode: Optional[str] = None,
        dt: Optional[float] = None,
    ) -> FrameSolveResult:
        """Run the 3-layer collision pipeline on a single animation frame.

        Modes
        -----
        - ``"strict"``: Audits the frame without mutating rotations; fails (``ok=False``)
          with actionable diagnostics if penetration exceeds ``penetration_tol_m`` or
          angular deviation exceeds ``deviation_budget_deg``.
        - ``"auto"``: Runs alternating projections across Layers 1–3, quantizes active
          rotations via 48-bit Smallest-Three, and emits a Top-8 `FrameClearanceCertificate`.
        - ``"flex"``: Runs alternating projections without failing on deviation budget.
        """
        eff_mode = self._validate_mode(mode or self.mode)
        windows = list(self.allow_contact) if allow_contact is None else list(allow_contact)

        base_quats = _effective_quat_overrides(self.skeleton, pose_euler, quat_overrides)
        ref_quats = (
            _effective_quat_overrides(self.skeleton, None, authored_quats)
            if authored_quats is not None
            else dict(base_quats)
        )
        cur_quats = dict(base_quats)

        def _auth_fn(pa: str, pb: str) -> float:
            return self._pair_authority(pa, pb, time_s, windows)

        if eff_mode in ("auto", "flex"):
            for _ap in range(self.max_alternating_passes):
                # Layer 1: Torso Superellipsoid Lattice QP (per-side authority)
                for sd in ("l", "r"):
                    a_torso = _auth_fn(f"arm_{sd}", "torso")
                    if a_torso > 1e-6:
                        cur_quats, _ = resolve_arm_vs_torso_qp(
                            self.skeleton,
                            self.torso_sdf,
                            quat_overrides=cur_quats,
                            root_offset=root_offset,
                            sides=(sd,),
                            authority=a_torso,
                        )
                # Layer 2: Rigid-Hand Sphere-vs-Capsule + 2-Link Analytical Rotation Lift
                cur_quats, _ = resolve_limb_capsules(
                    self.skeleton,
                    quat_overrides=cur_quats,
                    root_offset=root_offset,
                    authority_fn=_auth_fn,
                    max_passes=2,
                )
                # Layer 3: Weapon SO(3) Active-Set Clearance
                if weapon_segment_hand_local is not None:
                    cur_quats, _, _ = self.weapon_solver.solve(
                        self.skeleton,
                        quat_overrides=cur_quats,
                        root_offset=root_offset,
                        weapon_segment_hand_local=weapon_segment_hand_local,
                        hand_bone=hand_bone,
                        weapon_radius_m=weapon_radius_m,
                        pivot_bone=pivot_bone,
                        authority_fn=_auth_fn,
                        dt=dt,
                    )

        # Quantize via 48-bit Smallest-Three in auto/flex so certificate matches exact runtime pose
        packed_map: Dict[str, int] = {}
        if eff_mode in ("auto", "flex"):
            for jname, qv in list(cur_quats.items()):
                p48 = pack_quat48(qv)
                packed_map[jname] = p48
                cur_quats[jname] = unpack_quat48(p48)

        # Measure maximum angular deviation from authored pose
        max_dev_deg = 0.0
        worst_dev_bone = ""
        for jname, qv in cur_quats.items():
            q_ref = ref_quats.get(jname, (0.0, 0.0, 0.0, 1.0))
            dev = quat_angular_error_deg(q_ref, qv)
            if dev > max_dev_deg:
                max_dev_deg = dev
                worst_dev_bone = jname

        max_pen, diagnostics, top8 = self._audit_frame(
            frame=frame,
            time_s=time_s,
            quats=cur_quats,
            root_offset=root_offset,
            weapon_segment_hand_local=weapon_segment_hand_local,
            weapon_radius_m=weapon_radius_m,
            hand_bone=hand_bone,
            windows=windows,
        )

        if eff_mode != "flex" and max_dev_deg > self.deviation_budget_deg:
            diagnostics.append(
                CollisionDiagnostic(
                    frame=int(frame),
                    time_s=float(time_s),
                    prim_a=worst_dev_bone or "pose",
                    prim_b="deviation_budget",
                    penetration_m=0.0,
                    message=(
                        f"frame {frame} (t={time_s:.3f}s): {worst_dev_bone or 'pose'} "
                        f"deviation {max_dev_deg:.1f} deg > budget {self.deviation_budget_deg:.1f} deg"
                    ),
                )
            )

        pen_ok = max_pen <= self.penetration_tol_m
        dev_ok = (eff_mode == "flex") or (max_dev_deg <= self.deviation_budget_deg)
        ok = pen_ok and dev_ok

        min_clr = top8[0].clearance_m if top8 else float("inf")
        cert: Optional[FrameClearanceCertificate] = None
        if eff_mode in ("auto", "flex"):
            cert = FrameClearanceCertificate(
                frame=int(frame),
                time_s=float(time_s),
                packed_quats48=packed_map,
                top8_witnesses=top8,
                min_clearance_m=float(min_clr),
                max_deviation_deg=float(max_dev_deg),
                verified=bool(ok),
            )

        return FrameSolveResult(
            ok=ok,
            mode=eff_mode,
            frame=int(frame),
            time_s=float(time_s),
            quat_overrides=cur_quats,
            max_penetration_m=float(max_pen),
            max_deviation_deg=float(max_dev_deg),
            diagnostics=diagnostics,
            certificate=cert,
        )
