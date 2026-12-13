"""Foot-Lock Locomotion, Analytical 2-Bone Anchored Leg IK, Wrist Decoupling & 1-Euro SLERP Filter.

Provides zero-foot-skate bipedal locomotion and kinematic post-processing utilities
aligned with the 50-bone `banana2mesh.rig` skeleton conventions:
- Right-handed +Y up, +Z front, +X character left.
- Unit `(x, y, z, w)` quaternions (`banana2mesh.rig` / `banana2mesh.combat`).

Exports:
- `FootLockState`, `LegIKResult`, `solve_leg_ik_2bone_anchored`
- `FootLockLocomotion`
- `decouple_wrist_rotation`
- `OneEuroQuatFilter`
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from banana2mesh.anim.dsl import FootCommand, eval_easing
from banana2mesh.combat import mat3_to_quat, quat_conj
from banana2mesh.mesh_toolkit.glb_io import SkeletonData
from banana2mesh.rig import (
    compute_world_bone_matrices,
    euler_xyz_to_quat,
    quat_mul,
    quat_normalize,
    quat_slerp,
    quat_to_mat4,
)


# ============================================================================
# 1. Internal Vector & Quaternion Helpers
# ============================================================================
def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _safe_unit(v: np.ndarray, fallback: Tuple[float, float, float]) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(arr))
    if n < 1e-12:
        fb = np.asarray(fallback, dtype=np.float64).reshape(3)
        nf = float(np.linalg.norm(fb))
        return fb / max(nf, 1e-12)
    return arr / n


def _quat_geodesic_angle(q0: Sequence[float], q1: Sequence[float]) -> float:
    """Return shortest SO(3) geodesic angle in radians `[0, pi]` between unit quaternions."""
    a = quat_normalize(q0)
    b = quat_normalize(q1)
    dot = abs(float(np.dot(a, b)))
    return 2.0 * math.acos(_clamp(dot, 0.0, 1.0))


def _rot_y_mat3(rad: float) -> np.ndarray:
    c = math.cos(rad)
    s = math.sin(rad)
    return np.array(
        [
            [c, 0.0, s],
            [0.0, 1.0, 0.0],
            [-s, 0.0, c],
        ],
        dtype=np.float64,
    )


def _bind_world_quat(skeleton: SkeletonData, joint_idx: int) -> Tuple[float, float, float, float]:
    """Compute bind-pose world quaternion of `joint_idx` by chaining rest rotations."""
    chain: List[int] = []
    cur = joint_idx
    n = len(skeleton.joints)
    seen = set()
    while 0 <= cur < n and cur not in seen:
        seen.add(cur)
        chain.append(cur)
        cur = skeleton.joints[cur].parent
    q: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    for idx in reversed(chain):
        q = quat_mul(q, skeleton.joints[idx].rotation)
    return q


def _yaw_deg_from_mat3(R: np.ndarray) -> float:
    """Extract world +Y heading yaw in degrees from a 3x3 rotation matrix (`+Z` forward)."""
    fwd = np.asarray(R, dtype=np.float64).reshape(3, 3) @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if float(fwd[0] * fwd[0] + fwd[2] * fwd[2]) < 1e-10:
        return 0.0
    return math.degrees(math.atan2(float(fwd[0]), float(fwd[2])))


def _wrap_angle_deg(deg: float) -> float:
    """Wrap angle in degrees to `[-180, 180]`."""
    a = (float(deg) + 180.0) % 360.0 - 180.0
    return a


def _frame_from_bone_and_hinge(
    bone_dir: np.ndarray,
    hinge_axis: np.ndarray,
) -> np.ndarray:
    """Build right-handed 3x3 orthonormal basis `[hinge, bone_dir, cross(hinge, bone_dir)]`."""
    b1 = _safe_unit(bone_dir, (0.0, -1.0, 0.0))
    h_proj = hinge_axis - float(np.dot(hinge_axis, b1)) * b1
    if float(np.linalg.norm(h_proj)) < 1e-8:
        alt = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(b1[0]) < 0.9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        h_proj = alt - float(np.dot(alt, b1)) * b1
    b0 = _safe_unit(h_proj, (1.0, 0.0, 0.0))
    b2 = _safe_unit(np.cross(b0, b1), (0.0, 0.0, -1.0))
    return np.column_stack([b0, b1, b2])


# ============================================================================
# 2. Analytical 2-Bone Anchored Leg IK with Heading Sharing & Ankle Cone Clamp
# ============================================================================
@dataclass
class LegIKResult:
    """Output of `solve_leg_ik_2bone_anchored` including overrides and diagnostics."""

    quats: Dict[str, Tuple[float, float, float, float]]
    reachable: bool
    reach_deficit_m: float
    hip_world: Tuple[float, float, float]
    knee_world: Tuple[float, float, float]
    ankle_world: Tuple[float, float, float]
    heading_yaw_deg: float
    ankle_angle_deg: float
    ankle_clamped: bool


def solve_leg_ik_2bone_anchored(
    skeleton: SkeletonData,
    world_mats: np.ndarray,
    side: str,
    target_ankle_world: Sequence[float],
    *,
    target_foot_yaw_deg: Optional[float] = None,
    pole_hint_world: Optional[Sequence[float]] = None,
    ik_weight: float = 1.0,
    max_ankle_cone_deg: float = 45.0,
    heading_share: float = 0.65,
    keep_foot_level: bool = True,
    fk_quats: Optional[Mapping[str, Sequence[float]]] = None,
) -> LegIKResult:
    """Solve analytical Law-of-Cosines 2-bone hip-knee-ankle IK for one leg.

    Features:
    - **Exact bone-length preservation** (`Delta L == 0`) using skeleton rest translations.
    - **Heading sharing**: rotates the entire leg plane about `+Y` at the hip before
      bending the knee, distributing yaw between pelvis and foot to minimize ankle twist.
    - **Bind-relative ankle cone clamp** (default `45 deg` / `pi/4`):
      `q_neutral = q_knee * q_bind_knee^{-1} * q_bind_ankle`, SLERP-clamped to
      `<= max_ankle_cone_deg`.
    - Reports reachability and `reach_deficit_m` in meters.
    """
    sd = side.strip().lower()
    if sd in ("left", "l"):
        sd = "l"
    elif sd in ("right", "r"):
        sd = "r"
    else:
        raise ValueError(f"Invalid leg side '{side}' (expected 'l' or 'r').")

    name_to_idx = {j.name: i for i, j in enumerate(skeleton.joints)}
    th_name = f"thigh_{sd}"
    sh_name = f"shin_{sd}"
    ft_name = f"foot_{sd}"
    for req in (th_name, sh_name, ft_name):
        if req not in name_to_idx:
            raise ValueError(f"Skeleton missing required leg joint '{req}'.")

    th_idx = name_to_idx[th_name]
    sh_idx = name_to_idx[sh_name]
    ft_idx = name_to_idx[ft_name]
    pelvis_idx = skeleton.joints[th_idx].parent
    if pelvis_idx < 0:
        pelvis_idx = name_to_idx.get("pelvis", 0)

    W = np.asarray(world_mats, dtype=np.float64)
    H = W[th_idx, :3, 3].copy()
    T = np.asarray(target_ankle_world, dtype=np.float64).reshape(3)
    R_pelvis = W[pelvis_idx, :3, :3].copy()

    # Exact local bone vectors from skeleton rest pose (guarantees Delta L === 0)
    v1_loc = np.asarray(skeleton.joints[sh_idx].translation, dtype=np.float64).reshape(3)
    v2_loc = np.asarray(skeleton.joints[ft_idx].translation, dtype=np.float64).reshape(3)
    L1 = float(np.linalg.norm(v1_loc))
    L2 = float(np.linalg.norm(v2_loc))
    if L1 < 1e-6 or L2 < 1e-6:
        raise ValueError(f"Degenerate leg bone length on side '{sd}': L1={L1}, L2={L2}.")
    u1_loc = v1_loc / L1
    u2_loc = v2_loc / L2

    # Hip-to-target vector & reachability
    d_vec = T - H
    D = float(np.linalg.norm(d_vec))
    d_min = abs(L1 - L2) + 1e-6
    d_max = (L1 + L2) - 1e-6
    if D > L1 + L2:
        reachable = False
        reach_deficit_m = D - (L1 + L2)
    elif D < abs(L1 - L2):
        reachable = False
        reach_deficit_m = abs(L1 - L2) - D
    else:
        reachable = True
        reach_deficit_m = 0.0

    u_t = _safe_unit(d_vec, (0.0, -1.0, 0.0))
    d_clamped = _clamp(D, d_min, d_max)

    # Heading sharing: align knee pole plane around +Y between pelvis heading & foot heading
    pelvis_yaw_deg = _yaw_deg_from_mat3(R_pelvis)
    foot_yaw_deg = (
        float(target_foot_yaw_deg)
        if target_foot_yaw_deg is not None
        else _yaw_deg_from_mat3(W[ft_idx, :3, :3])
    )
    yaw_delta_deg = _wrap_angle_deg(foot_yaw_deg - pelvis_yaw_deg)
    share_frac = _clamp(float(heading_share), 0.0, 1.0)
    shared_yaw_deg = _wrap_angle_deg(pelvis_yaw_deg + share_frac * yaw_delta_deg)
    shared_yaw_rad = math.radians(shared_yaw_deg)

    if pole_hint_world is not None:
        raw_pole = np.asarray(pole_hint_world, dtype=np.float64).reshape(3)
    else:
        # Rotate world +Z forward by shared heading yaw around +Y, with slight anatomical outward bias
        out_bias = 0.06 if sd == "l" else -0.06
        raw_pole = _rot_y_mat3(shared_yaw_rad) @ np.array([out_bias, 0.0, 1.0], dtype=np.float64)

    # Orthogonalize knee pole against leg chord u_t
    p_ortho = raw_pole - float(np.dot(raw_pole, u_t)) * u_t
    if float(np.linalg.norm(p_ortho)) < 1e-6:
        fallback_pole = _rot_y_mat3(shared_yaw_rad) @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
        p_ortho = fallback_pole - float(np.dot(fallback_pole, u_t)) * u_t
    p_hat = _safe_unit(p_ortho, (0.0, 0.0, 1.0))

    # Law of Cosines in the (u_t, p_hat) leg plane
    cos_alpha = _clamp((L1 * L1 + d_clamped * d_clamped - L2 * L2) / (2.0 * L1 * d_clamped), -1.0, 1.0)
    sin_alpha = math.sqrt(max(0.0, 1.0 - cos_alpha * cos_alpha))

    K_world = H + L1 * (cos_alpha * u_t + sin_alpha * p_hat)
    A_world = H + d_clamped * u_t
    u1_new = _safe_unit(K_world - H, u1_loc)
    u2_new = _safe_unit(A_world - K_world, u2_loc)

    # Twist-free world frames: hinge_axis = cross(p_hat, u_t) points along rotated +X
    # (for u_t ~ -Y and p_hat ~ +Z, cross(+Z, -Y) = +X).
    hinge_world = _safe_unit(np.cross(p_hat, u_t), (1.0, 0.0, 0.0))
    hinge_bind = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    B1_bind = _frame_from_bone_and_hinge(u1_loc, hinge_bind)
    B1_new = _frame_from_bone_and_hinge(u1_new, hinge_world)
    R_thigh_w = B1_new @ B1_bind.T

    B2_bind = _frame_from_bone_and_hinge(u2_loc, hinge_bind)
    B2_new = _frame_from_bone_and_hinge(u2_new, hinge_world)
    R_shin_w = B2_new @ B2_bind.T

    q_pelvis_w = mat3_to_quat(R_pelvis)
    q_thigh_w = mat3_to_quat(R_thigh_w)
    q_shin_w = mat3_to_quat(R_shin_w)

    # Bind-relative ankle cone clamp (default <= 45 deg = pi/4)
    q_bind_knee = _bind_world_quat(skeleton, sh_idx)
    q_bind_ankle = _bind_world_quat(skeleton, ft_idx)
    q_neutral = quat_mul(q_shin_w, quat_mul(quat_conj(q_bind_knee), q_bind_ankle))

    if keep_foot_level:
        q_foot_desired = quat_mul(euler_xyz_to_quat(0.0, foot_yaw_deg, 0.0), q_bind_ankle)
    else:
        q_foot_desired = mat3_to_quat(W[ft_idx, :3, :3])

    ankle_angle_rad = _quat_geodesic_angle(q_neutral, q_foot_desired)
    max_cone_rad = math.radians(max(0.0, float(max_ankle_cone_deg)))
    if ankle_angle_rad > max_cone_rad and ankle_angle_rad > 1e-8:
        q_foot_w = quat_slerp(q_neutral, q_foot_desired, max_cone_rad / ankle_angle_rad)
        ankle_clamped = True
    else:
        q_foot_w = q_foot_desired
        ankle_clamped = False

    # Convert world orientations to parent-relative local overrides (matching rig.py FK)
    q_th_local = quat_mul(
        quat_conj(skeleton.joints[th_idx].rotation),
        quat_mul(quat_conj(q_pelvis_w), q_thigh_w),
    )
    q_sh_local = quat_mul(
        quat_conj(skeleton.joints[sh_idx].rotation),
        quat_mul(quat_conj(q_thigh_w), q_shin_w),
    )
    q_ft_local = quat_mul(
        quat_conj(skeleton.joints[ft_idx].rotation),
        quat_mul(quat_conj(q_shin_w), q_foot_w),
    )

    quats: Dict[str, Tuple[float, float, float, float]] = {
        th_name: q_th_local,
        sh_name: q_sh_local,
        ft_name: q_ft_local,
    }

    # Optional FK/IK SLERP blend
    w_ik = _clamp(float(ik_weight), 0.0, 1.0)
    if w_ik < 1.0:
        fk_map: Dict[str, Tuple[float, float, float, float]] = {}
        if fk_quats is not None:
            for k in (th_name, sh_name, ft_name):
                if k in fk_quats:
                    q_in = quat_normalize(fk_quats[k])
                    fk_map[k] = (float(q_in[0]), float(q_in[1]), float(q_in[2]), float(q_in[3]))
        if th_name not in fk_map:
            fk_map[th_name] = quat_mul(
                quat_conj(skeleton.joints[th_idx].rotation),
                quat_mul(quat_conj(q_pelvis_w), mat3_to_quat(W[th_idx, :3, :3])),
            )
        if sh_name not in fk_map:
            fk_map[sh_name] = quat_mul(
                quat_conj(skeleton.joints[sh_idx].rotation),
                quat_mul(quat_conj(mat3_to_quat(W[th_idx, :3, :3])), mat3_to_quat(W[sh_idx, :3, :3])),
            )
        if ft_name not in fk_map:
            fk_map[ft_name] = quat_mul(
                quat_conj(skeleton.joints[ft_idx].rotation),
                quat_mul(quat_conj(mat3_to_quat(W[sh_idx, :3, :3])), mat3_to_quat(W[ft_idx, :3, :3])),
            )
        for k in (th_name, sh_name, ft_name):
            quats[k] = quat_slerp(fk_map[k], quats[k], w_ik)

    return LegIKResult(
        quats=quats,
        reachable=reachable,
        reach_deficit_m=float(reach_deficit_m),
        hip_world=(float(H[0]), float(H[1]), float(H[2])),
        knee_world=(float(K_world[0]), float(K_world[1]), float(K_world[2])),
        ankle_world=(float(A_world[0]), float(A_world[1]), float(A_world[2])),
        heading_yaw_deg=float(shared_yaw_deg),
        ankle_angle_deg=float(math.degrees(ankle_angle_rad)),
        ankle_clamped=ankle_clamped,
    )


# ============================================================================
# 3. Persistent Foot-Lock State & Locomotion Controller
# ============================================================================
@dataclass
class _ActiveStep:
    t0: float
    t1: float
    start_pos: np.ndarray
    end_pos: np.ndarray
    start_yaw_deg: float
    end_yaw_deg: float
    lift_m: float
    easing: str


@dataclass
class FootLockState:
    """Persistent world-space foot anchors and root commit state."""

    anchor_l: Optional[np.ndarray] = None
    anchor_r: Optional[np.ndarray] = None
    yaw_l_deg: float = 0.0
    yaw_r_deg: float = 0.0
    locked_l: bool = False
    locked_r: bool = False
    committed_root: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    active_step_l: Optional[_ActiveStep] = None
    active_step_r: Optional[_ActiveStep] = None

    def copy(self) -> "FootLockState":
        return FootLockState(
            anchor_l=None if self.anchor_l is None else self.anchor_l.copy(),
            anchor_r=None if self.anchor_r is None else self.anchor_r.copy(),
            yaw_l_deg=self.yaw_l_deg,
            yaw_r_deg=self.yaw_r_deg,
            locked_l=self.locked_l,
            locked_r=self.locked_r,
            committed_root=self.committed_root.copy(),
            active_step_l=self.active_step_l,
            active_step_r=self.active_step_r,
        )


class FootLockLocomotion:
    """Stateful foot-lock & parabolic step-arc locomotion evaluator.

    Tracks persistent world anchors (`anchor_l`, `anchor_r`, `locked_l`, `locked_r`,
    `committed_root`), applies `FootCommand` directives (`lock`, `step`, `release`,
    `recenter`), and solves anchored 2-bone leg IK with automatic pelvis reach
    pull-in to guarantee zero foot-skate while locked.
    """

    def __init__(
        self,
        skeleton: SkeletonData,
        *,
        max_ankle_cone_deg: float = 45.0,
        heading_share: float = 0.65,
        default_step_duration_s: float = 0.30,
        default_step_lift_m: float = 0.12,
        ground_ankle_y: Optional[float] = None,
    ) -> None:
        self.skeleton = skeleton
        self.max_ankle_cone_deg = float(max_ankle_cone_deg)
        self.heading_share = float(heading_share)
        self.default_step_duration_s = max(1e-3, float(default_step_duration_s))
        self.default_step_lift_m = max(0.0, float(default_step_lift_m))

        self._name_to_idx = {j.name: i for i, j in enumerate(skeleton.joints)}
        for req in ("pelvis", "thigh_l", "shin_l", "foot_l", "thigh_r", "shin_r", "foot_r"):
            if req not in self._name_to_idx:
                raise ValueError(f"Skeleton missing required joint '{req}' for FootLockLocomotion.")

        W_bind, _ = compute_world_bone_matrices(skeleton)
        self._bind_foot_l = W_bind[self._name_to_idx["foot_l"], :3, 3].astype(np.float64)
        self._bind_foot_r = W_bind[self._name_to_idx["foot_r"], :3, 3].astype(np.float64)
        self._bind_pelvis = W_bind[self._name_to_idx["pelvis"], :3, 3].astype(np.float64)
        if ground_ankle_y is None:
            self.ground_ankle_y = float(min(self._bind_foot_l[1], self._bind_foot_r[1]))
        else:
            self.ground_ankle_y = float(ground_ankle_y)

        self.state = FootLockState()
        self._last_cmd_index = 0
        self._last_t = -math.inf
        self.reset()

    def reset(
        self,
        initial_world_mats: Optional[np.ndarray] = None,
    ) -> None:
        """Reset anchors and command cursor to initial or bind-pose foot positions."""
        if initial_world_mats is not None:
            W = np.asarray(initial_world_mats, dtype=np.float64)
            fl = W[self._name_to_idx["foot_l"], :3, 3].copy()
            fr = W[self._name_to_idx["foot_r"], :3, 3].copy()
            yl = _yaw_deg_from_mat3(W[self._name_to_idx["foot_l"], :3, :3])
            yr = _yaw_deg_from_mat3(W[self._name_to_idx["foot_r"], :3, :3])
        else:
            fl = self._bind_foot_l.copy()
            fr = self._bind_foot_r.copy()
            yl = 0.0
            yr = 0.0
        self.state = FootLockState(
            anchor_l=fl,
            anchor_r=fr,
            yaw_l_deg=yl,
            yaw_r_deg=yr,
            locked_l=False,
            locked_r=False,
            committed_root=np.zeros(3, dtype=np.float64),
            active_step_l=None,
            active_step_r=None,
        )
        self._last_cmd_index = 0
        self._last_t = -math.inf

    def _apply_command(
        self,
        cmd: FootCommand,
        W_current: np.ndarray,
        base_root_offset: np.ndarray,
    ) -> None:
        sides = ("l", "r") if cmd.side == "both" else (cmd.side,)
        if cmd.mode == "lock":
            for sd in sides:
                idx = self._name_to_idx[f"foot_{sd}"]
                cur_pos = W_current[idx, :3, 3].astype(np.float64).copy()
                cur_yaw = _yaw_deg_from_mat3(W_current[idx, :3, :3])
                step = self.state.active_step_l if sd == "l" else self.state.active_step_r
                if step is not None and cmd.time_s >= step.t1 - 1e-6:
                    cur_pos = step.end_pos.copy()
                    cur_yaw = step.end_yaw_deg
                if sd == "l":
                    if not self.state.locked_l or self.state.anchor_l is None:
                        self.state.anchor_l = cur_pos
                        self.state.yaw_l_deg = cmd.yaw_deg if abs(cmd.yaw_deg) > 1e-6 else cur_yaw
                    elif abs(cmd.yaw_deg) > 1e-6:
                        self.state.yaw_l_deg = cmd.yaw_deg
                    self.state.locked_l = True
                    self.state.active_step_l = None
                else:
                    if not self.state.locked_r or self.state.anchor_r is None:
                        self.state.anchor_r = cur_pos
                        self.state.yaw_r_deg = cmd.yaw_deg if abs(cmd.yaw_deg) > 1e-6 else cur_yaw
                    elif abs(cmd.yaw_deg) > 1e-6:
                        self.state.yaw_r_deg = cmd.yaw_deg
                    self.state.locked_r = True
                    self.state.active_step_r = None
        elif cmd.mode == "step":
            dur = cmd.duration_s if cmd.duration_s > 1e-4 else self.default_step_duration_s
            lift = cmd.lift_m if cmd.lift_m > 0.0 else self.default_step_lift_m
            off = np.asarray(cmd.target_offset, dtype=np.float64).reshape(3)
            for sd in sides:
                idx = self._name_to_idx[f"foot_{sd}"]
                prev_anchor = self.state.anchor_l if sd == "l" else self.state.anchor_r
                if prev_anchor is not None:
                    start_pos = prev_anchor.copy()
                else:
                    start_pos = W_current[idx, :3, 3].astype(np.float64).copy()
                end_pos = start_pos + off
                # Keep foot grounded at ankle rest elevation unless explicit vertical step offset given
                if abs(off[1]) < 1e-6:
                    end_pos[1] = self.ground_ankle_y
                start_yaw = self.state.yaw_l_deg if sd == "l" else self.state.yaw_r_deg
                end_yaw = _wrap_angle_deg(start_yaw + cmd.yaw_deg)
                step = _ActiveStep(
                    t0=cmd.time_s,
                    t1=cmd.time_s + dur,
                    start_pos=start_pos,
                    end_pos=end_pos,
                    start_yaw_deg=start_yaw,
                    end_yaw_deg=end_yaw,
                    lift_m=lift,
                    easing=cmd.easing,
                )
                if sd == "l":
                    self.state.active_step_l = step
                    self.state.locked_l = False
                else:
                    self.state.active_step_r = step
                    self.state.locked_r = False
        elif cmd.mode == "release":
            for sd in sides:
                if sd == "l":
                    self.state.locked_l = False
                    self.state.active_step_l = None
                else:
                    self.state.locked_r = False
                    self.state.active_step_r = None
        elif cmd.mode == "recenter":
            # Commit horizontal midpoint shift into committed_root and release locks
            if self.state.anchor_l is not None and self.state.anchor_r is not None:
                mid_feet = 0.5 * (self.state.anchor_l + self.state.anchor_r)
                bind_mid = 0.5 * (self._bind_foot_l + self._bind_foot_r)
                delta_xz = mid_feet - bind_mid
                self.state.committed_root = np.array(
                    [delta_xz[0] - base_root_offset[0], 0.0, delta_xz[2] - base_root_offset[2]],
                    dtype=np.float64,
                )
            self.state.locked_l = False
            self.state.locked_r = False
            self.state.active_step_l = None
            self.state.active_step_r = None

    def _eval_active_step(
        self,
        side: str,
        t: float,
    ) -> Tuple[Optional[np.ndarray], Optional[float], bool]:
        """Evaluate parabolic foot-lift arc `4 * u * (1 - u) * lift_m` for a stepping foot."""
        step = self.state.active_step_l if side == "l" else self.state.active_step_r
        if step is None:
            return None, None, False
        if t <= step.t0:
            return step.start_pos.copy(), step.start_yaw_deg, True
        if t >= step.t1:
            # Commit landing anchor and lock cleanly
            if side == "l":
                self.state.anchor_l = step.end_pos.copy()
                self.state.yaw_l_deg = step.end_yaw_deg
                self.state.locked_l = True
                self.state.active_step_l = None
            else:
                self.state.anchor_r = step.end_pos.copy()
                self.state.yaw_r_deg = step.end_yaw_deg
                self.state.locked_r = True
                self.state.active_step_r = None
            return step.end_pos.copy(), step.end_yaw_deg, False

        span = max(1e-6, step.t1 - step.t0)
        u = _clamp((t - step.t0) / span, 0.0, 1.0)
        ue = eval_easing(u, step.easing)
        pos = (1.0 - ue) * step.start_pos + ue * step.end_pos
        # Parabolic foot clearance arc: 0 at u=0 and u=1, peak lift_m at u=0.5
        pos[1] += 4.0 * u * (1.0 - u) * step.lift_m
        yaw_diff = _wrap_angle_deg(step.end_yaw_deg - step.start_yaw_deg)
        yaw = _wrap_angle_deg(step.start_yaw_deg + ue * yaw_diff)
        return pos, yaw, True

    def evaluate_frame(
        self,
        t: float,
        *,
        base_pose: Optional[Union[str, Mapping[str, Sequence[float]]]] = None,
        base_root_offset: Sequence[float] = (0.0, 0.0, 0.0),
        foot_commands: Sequence[FootCommand] = (),
        quat_overrides: Optional[Mapping[str, Sequence[float]]] = None,
    ) -> Tuple[
        Dict[str, Tuple[float, float, float, float]],
        Tuple[float, float, float],
        Dict[str, Any],
    ]:
        """Evaluate foot-lock locomotion at time `t` (seconds).

        Returns
        -------
        merged_quats : dict[str, tuple[float, float, float, float]]
            Input `quat_overrides` merged with solved leg IK local quaternions.
        pelvis_translation : tuple[float, float, float]
            Final root/pelvis offset guaranteeing zero foot-skate for locked feet.
        diagnostics : dict[str, Any]
            Per-foot lock/step state, reachability, deficit, ankle angle, and skate error.
        """
        qt = float(t)
        sorted_cmds = sorted(foot_commands, key=lambda c: c.time_s)
        if qt < self._last_t - 1e-9:
            self.reset()

        base_ro = np.asarray(base_root_offset, dtype=np.float64).reshape(3)
        merged_quats: Dict[str, Tuple[float, float, float, float]] = {}
        if quat_overrides:
            for k, q in quat_overrides.items():
                qn = quat_normalize(q)
                merged_quats[k] = (float(qn[0]), float(qn[1]), float(qn[2]), float(qn[3]))

        # Base FK before command ingestion
        pelvis_vec = self.state.committed_root + base_ro
        W_base, _ = compute_world_bone_matrices(
            self.skeleton,
            pose=base_pose,
            root_offset=(float(pelvis_vec[0]), float(pelvis_vec[1]), float(pelvis_vec[2])),
            quat_overrides=merged_quats,
        )

        # Ingest all commands with time_s <= qt
        while self._last_cmd_index < len(sorted_cmds) and sorted_cmds[self._last_cmd_index].time_s <= qt + 1e-9:
            cmd = sorted_cmds[self._last_cmd_index]
            self._apply_command(cmd, W_base, base_ro)
            self._last_cmd_index += 1
        self._last_t = qt

        # Determine per-foot IK targets
        targets: Dict[str, Tuple[np.ndarray, float, bool]] = {}
        for sd in ("l", "r"):
            step_pos, step_yaw, is_stepping = self._eval_active_step(sd, qt)
            if is_stepping and step_pos is not None and step_yaw is not None:
                targets[sd] = (step_pos, step_yaw, True)
            else:
                locked = self.state.locked_l if sd == "l" else self.state.locked_r
                anchor = self.state.anchor_l if sd == "l" else self.state.anchor_r
                yaw = self.state.yaw_l_deg if sd == "l" else self.state.yaw_r_deg
                if locked and anchor is not None:
                    targets[sd] = (anchor.copy(), yaw, False)

        # Solve leg IK; if any locked foot has reach deficit, pull pelvis toward anchor to guarantee zero skate
        pelvis_vec = self.state.committed_root + base_ro
        pelvis_pull = np.zeros(3, dtype=np.float64)
        ik_results: Dict[str, LegIKResult] = {}

        for _pass in range(2):
            W_eval, _ = compute_world_bone_matrices(
                self.skeleton,
                pose=base_pose,
                root_offset=(float(pelvis_vec[0]), float(pelvis_vec[1]), float(pelvis_vec[2])),
                quat_overrides=merged_quats,
            )
            ik_results.clear()
            pull_accum = np.zeros(3, dtype=np.float64)
            pull_count = 0
            for sd, (tgt_pos, tgt_yaw, is_stepping) in targets.items():
                res = solve_leg_ik_2bone_anchored(
                    self.skeleton,
                    W_eval,
                    sd,
                    tgt_pos,
                    target_foot_yaw_deg=tgt_yaw,
                    ik_weight=1.0,
                    max_ankle_cone_deg=self.max_ankle_cone_deg,
                    heading_share=self.heading_share,
                    keep_foot_level=True,
                    fk_quats=merged_quats,
                )
                ik_results[sd] = res
                if not is_stepping and not res.reachable and res.reach_deficit_m > 1e-5:
                    hip_w = np.asarray(res.hip_world, dtype=np.float64)
                    pull_dir = _safe_unit(tgt_pos - hip_w, (0.0, -1.0, 0.0))
                    # Pull slightly past exact boundary (+0.05 mm) to avoid knee-lock singularity
                    pull_accum += pull_dir * (res.reach_deficit_m + 5e-5)
                    pull_count += 1
            if _pass == 0 and pull_count > 0:
                step_pull = pull_accum / float(pull_count)
                pelvis_pull += step_pull
                pelvis_vec = pelvis_vec + step_pull
            else:
                break

        for res in ik_results.values():
            merged_quats.update(res.quats)

        # Verification FK pass for exact foot-skate error diagnostics
        pelvis_tuple = (float(pelvis_vec[0]), float(pelvis_vec[1]), float(pelvis_vec[2]))
        W_final, _ = compute_world_bone_matrices(
            self.skeleton,
            pose=base_pose,
            root_offset=pelvis_tuple,
            quat_overrides=merged_quats,
        )

        foot_diag: Dict[str, Any] = {}
        max_locked_skate_m = 0.0
        for sd in ("l", "r"):
            f_idx = self._name_to_idx[f"foot_{sd}"]
            actual_w = W_final[f_idx, :3, 3].astype(np.float64)
            locked = self.state.locked_l if sd == "l" else self.state.locked_r
            stepping = (self.state.active_step_l if sd == "l" else self.state.active_step_r) is not None
            if sd in targets:
                tgt_pos, tgt_yaw, _ = targets[sd]
                skate_err = float(np.linalg.norm(actual_w - tgt_pos))
                if locked and not stepping:
                    max_locked_skate_m = max(max_locked_skate_m, skate_err)
                res = ik_results[sd]
                foot_diag[sd] = {
                    "locked": locked,
                    "stepping": stepping,
                    "reachable": res.reachable,
                    "reach_deficit_m": res.reach_deficit_m,
                    "skate_error_m": skate_err,
                    "ankle_angle_deg": res.ankle_angle_deg,
                    "ankle_clamped": res.ankle_clamped,
                    "heading_yaw_deg": res.heading_yaw_deg,
                    "target_world": (float(tgt_pos[0]), float(tgt_pos[1]), float(tgt_pos[2])),
                    "actual_world": (float(actual_w[0]), float(actual_w[1]), float(actual_w[2])),
                }
            else:
                foot_diag[sd] = {
                    "locked": False,
                    "stepping": False,
                    "reachable": True,
                    "reach_deficit_m": 0.0,
                    "skate_error_m": 0.0,
                    "ankle_angle_deg": 0.0,
                    "ankle_clamped": False,
                    "heading_yaw_deg": _yaw_deg_from_mat3(W_final[f_idx, :3, :3]),
                    "target_world": None,
                    "actual_world": (float(actual_w[0]), float(actual_w[1]), float(actual_w[2])),
                }

        diagnostics: Dict[str, Any] = {
            "time_s": qt,
            "feet": foot_diag,
            "max_locked_skate_m": max_locked_skate_m,
            "pelvis_pull_m": float(np.linalg.norm(pelvis_pull)),
            "committed_root": (
                float(self.state.committed_root[0]),
                float(self.state.committed_root[1]),
                float(self.state.committed_root[2]),
            ),
        }
        return merged_quats, pelvis_tuple, diagnostics


# ============================================================================
# 4. Forearm-Decoupled Wrist Rotation Baking
# ============================================================================
def decouple_wrist_rotation(
    q_forearm_delta: Sequence[float],
    q_hand_delta: Sequence[float],
) -> Tuple[float, float, float, float]:
    """Compute forearm-decoupled local wrist rotation eliminating candy-wrapper twist.

    Exact formulation:
        `q_wrist_local = q_forearm_delta^{-1} * q_hand_delta`

    Returns a unit `(x, y, z, w)` quaternion on the canonical `w >= 0` hemisphere
    such that `q_forearm_delta * q_wrist_local == q_hand_delta` in `SO(3)`.
    """
    qf = quat_normalize(q_forearm_delta)
    qh = quat_normalize(q_hand_delta)
    q_local = quat_mul(quat_conj(qf), qh)
    if q_local[3] < 0.0:
        q_local = (-q_local[0], -q_local[1], -q_local[2], -q_local[3])
    return q_local


# ============================================================================
# 5. 4x Sub-Stepped Adaptive One-Euro Quaternion SLERP Filter
# ============================================================================
class OneEuroQuatFilter:
    """4x sub-stepped adaptive One-Euro quaternion SLERP filter.

    Smooths high-frequency jitter at rest while preserving crisp, near-zero-lag
    response on rapid martial-arts strikes via adaptive cutoff frequency:
        `f_c = f_min + beta * |dtheta_hat / dt|`
    with derivative low-pass cutoff `f_d = 10.0 Hz` and 4x temporal sub-stepping.
    """

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.05,
        d_cutoff: float = 10.0,
        substeps: int = 4,
    ) -> None:
        self.min_cutoff = max(1e-4, float(min_cutoff))
        self.beta = max(0.0, float(beta))
        self.d_cutoff = max(1e-4, float(d_cutoff))
        self.substeps = max(1, int(substeps))

        self._q_prev: Optional[Tuple[float, float, float, float]] = None
        self._q_raw_prev: Optional[Tuple[float, float, float, float]] = None
        self._dtheta_hat: float = 0.0

    def reset(self) -> None:
        """Clear filter history for a new track or discontinuous jump."""
        self._q_prev = None
        self._q_raw_prev = None
        self._dtheta_hat = 0.0

    @staticmethod
    def _alpha(cutoff_hz: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff_hz, 1e-6))
        return 1.0 / (1.0 + tau / max(dt, 1e-9))

    def filter(
        self,
        q_raw: Sequence[float],
        dt: float,
    ) -> Tuple[float, float, float, float]:
        """Filter a single incoming unit `(x, y, z, w)` quaternion over timestep `dt` (s)."""
        qn = quat_normalize(q_raw)
        q_in = (float(qn[0]), float(qn[1]), float(qn[2]), float(qn[3]))

        if self._q_prev is None or self._q_raw_prev is None or dt <= 1e-9:
            self._q_prev = q_in
            self._q_raw_prev = q_in
            self._dtheta_hat = 0.0
            return q_in

        # Hemisphere-align incoming sample to previous raw sample
        dot_raw = (
            self._q_raw_prev[0] * q_in[0]
            + self._q_raw_prev[1] * q_in[1]
            + self._q_raw_prev[2] * q_in[2]
            + self._q_raw_prev[3] * q_in[3]
        )
        if dot_raw < 0.0:
            q_in = (-q_in[0], -q_in[1], -q_in[2], -q_in[3])

        sub_dt = float(dt) / float(self.substeps)
        alpha_d = self._alpha(self.d_cutoff, sub_dt)
        q_est = self._q_prev
        dtheta_hat = self._dtheta_hat

        for step in range(1, self.substeps + 1):
            frac = float(step) / float(self.substeps)
            q_sub = quat_slerp(self._q_raw_prev, q_in, frac)
            theta = _quat_geodesic_angle(q_est, q_sub)
            dtheta = theta / max(sub_dt, 1e-9)
            dtheta_hat = alpha_d * dtheta + (1.0 - alpha_d) * dtheta_hat
            fc = self.min_cutoff + self.beta * abs(dtheta_hat)
            alpha_c = self._alpha(fc, sub_dt)
            q_est = quat_slerp(q_est, q_sub, alpha_c)

        self._q_prev = q_est
        self._q_raw_prev = q_in
        self._dtheta_hat = dtheta_hat
        return q_est

    def filter_track(
        self,
        quats: Sequence[Sequence[float]],
        dt: Union[float, Sequence[float]],
    ) -> List[Tuple[float, float, float, float]]:
        """Reset and filter an entire sequence of unit `(x, y, z, w)` quaternions.

        Parameters
        ----------
        quats:
            Sequence of `(x, y, z, w)` quaternions.
        dt:
            Either a constant timestep in seconds (`float`) or a per-frame
            sequence of timesteps (`len(dt) == len(quats)` or `len(quats) - 1`).
        """
        self.reset()
        if not quats:
            return []
        out: List[Tuple[float, float, float, float]] = []
        if isinstance(dt, (int, float)):
            step_dt = float(dt)
            for idx, q in enumerate(quats):
                out.append(self.filter(q, 0.0 if idx == 0 else step_dt))
        else:
            dt_list = [float(x) for x in dt]
            for idx, q in enumerate(quats):
                if idx == 0:
                    step_dt = 0.0
                elif len(dt_list) == len(quats):
                    step_dt = dt_list[idx]
                else:
                    step_dt = dt_list[min(idx - 1, len(dt_list) - 1)]
                out.append(self.filter(q, step_dt))
        return out


__all__ = [
    "FootLockLocomotion",
    "FootLockState",
    "LegIKResult",
    "OneEuroQuatFilter",
    "decouple_wrist_rotation",
    "solve_leg_ik_2bone_anchored",
]
