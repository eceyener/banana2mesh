"""Universal Weapon Auto-Grip, Wrist-Alignment, Analytic 2-Bone Arm IK & Martial-Arts Combat Engine.

Provides:
- Exact quaternion / rotation utilities (`quat_conj`, `mat3_to_quat`,
  `quat_from_two_vectors`, `eval_pose_with_ik`).
- Canonical `WeaponProfile` presets (`katana`, `broadsword`, `greatsword`, `rapier`,
  `dagger`, `dagger_reverse`, `spear`, `axe`), PCA weapon auto-analysis & canonical
  re-orientation (`analyze_weapon_mesh`, `prepare_weapon_mesh`), radius-calibrated
  5-finger grip synthesis (`compute_fitted_hand_pose`), and anatomical wrist-forearm
  ulnar-plane grip sockets (`compute_wrist_aligned_socket`).
- Exact closed-form Law-of-Cosines 2-bone arm IK (`solve_arm_ik_2bone`) targeting the
  anatomical palm pocket (< 0.5 mm accuracy when reachable) with twist-free elbow hinge
  frames and smooth FK/IK slerp blending.
- High-level `equip_weapon` (bind-pose rigid glTF skinning or posed DQS + 2-hand IK).
- 7 looping martial-arts combat animations (`COMBAT_MOVES`, `build_combat_animation`),
  3D luminous slash-trail ribbon mesh generation (`build_slash_trail_part`), and
  XPBD cloth/hair-coupled combat simulation sequences (`simulate_combat_sequence`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from banana2mesh.mesh_toolkit.glb_io import (
    AnimationClip,
    AnimationTrack,
    MaterialData,
    MeshPart,
    SceneModel,
    SkeletonData,
    recompute_normals_and_tangents,
)
from banana2mesh.physics import (
    _sample_animation_clip,
    build_weapon_capsules,
    resolve_scene_penetration,
    simulate_scene_sequence,
)
from banana2mesh.rig import (
    FINGER_NAMES,
    HAND_POSE_PRESETS,
    POSE_PRESETS,
    auto_rig_scene,
    build_hand_pose,
    compute_world_bone_matrices,
    euler_xyz_to_quat,
    pose_scene,
    quat_mul,
    quat_normalize,
    quat_slerp,
    quat_to_mat4,
    refine_sword_proportions,
    resolve_pose,
)


# ============================================================================
# 1. Math Utilities (Unit XYZW Quaternions, Right-Handed +Y Up, +Z Front)
# ============================================================================
def quat_conj(q: Sequence[float]) -> Tuple[float, float, float, float]:
    """Return quaternion conjugate `(-qx, -qy, -qz, qw)` for unit `(x, y, z, w)`."""
    return (-float(q[0]), -float(q[1]), -float(q[2]), float(q[3]))


def mat3_to_quat(R: np.ndarray) -> Tuple[float, float, float, float]:
    """Convert a 3x3 proper rotation matrix to a unit `(x, y, z, w)` quaternion via Shepperd's method."""
    M = np.asarray(R, dtype=np.float64).reshape(3, 3)
    m00, m01, m02 = float(M[0, 0]), float(M[0, 1]), float(M[0, 2])
    m10, m11, m12 = float(M[1, 0]), float(M[1, 1]), float(M[1, 2])
    m20, m21, m22 = float(M[2, 0]), float(M[2, 1]), float(M[2, 2])

    tr = m00 + m11 + m22
    if tr > 0.0:
        s = 2.0 * math.sqrt(max(tr + 1.0, 1e-16))
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif m00 >= m11 and m00 >= m22:
        s = 2.0 * math.sqrt(max(1.0 + m00 - m11 - m22, 1e-16))
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 >= m22:
        s = 2.0 * math.sqrt(max(1.0 + m11 - m00 - m22, 1e-16))
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = 2.0 * math.sqrt(max(1.0 + m22 - m00 - m11, 1e-16))
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s

    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return (x / n, y / n, z / n, w / n)


def quat_from_two_vectors(
    v_from: Sequence[float],
    v_to: Sequence[float],
) -> Tuple[float, float, float, float]:
    """Return shortest-arc unit `(x, y, z, w)` quaternion rotating `v_from` onto `v_to`.

    Safely handles degenerate and antiparallel (`dot ~ -1`) vector pairs.
    """
    u = np.asarray(v_from, dtype=np.float64).reshape(3)
    v = np.asarray(v_to, dtype=np.float64).reshape(3)
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu < 1e-12 or nv < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    u = u / nu
    v = v / nv

    d = float(np.dot(u, v))
    if d >= 1.0 - 1e-10:
        return (0.0, 0.0, 0.0, 1.0)
    if d <= -1.0 + 1e-7:
        # 180-degree rotation around any unit axis orthogonal to u
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = np.cross(ref, u)
        na = float(np.linalg.norm(axis))
        if na < 1e-12:
            axis = np.cross(np.array([0.0, 0.0, 1.0], dtype=np.float64), u)
            na = max(float(np.linalg.norm(axis)), 1e-12)
        axis /= na
        return (float(axis[0]), float(axis[1]), float(axis[2]), 0.0)

    c = np.cross(u, v)
    w = 1.0 + d
    n = math.sqrt(float(c[0] * c[0] + c[1] * c[1] + c[2] * c[2] + w * w))
    if n < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return (float(c[0] / n), float(c[1] / n), float(c[2] / n), float(w / n))


def eval_pose_with_ik(
    skeleton: SkeletonData,
    pose_euler: Optional[Union[str, Mapping[str, Sequence[float]]]],
    root_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    quat_overrides: Optional[Mapping[str, Sequence[float]]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate forward kinematics combining Euler pose with quaternion IK overrides."""
    return compute_world_bone_matrices(
        skeleton,
        pose=pose_euler,
        root_offset=root_offset,
        quat_overrides=quat_overrides,
    )


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _safe_unit(v: np.ndarray, fallback: Tuple[float, float, float]) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(arr))
    if n < 1e-9 or not np.all(np.isfinite(arr)):
        fb = np.array(fallback, dtype=np.float64)
        return fb / max(float(np.linalg.norm(fb)), 1e-12)
    return arr / n


# ============================================================================
# 2. Weapon Profiles, Auto-Analysis & Wrist-Aligned Palm Grip
# ============================================================================
@dataclass(frozen=True)
class WeaponProfile:
    """Canonical physical proportions, ulnar grip angle, and grip ergonomics for a weapon class."""

    name: str
    ulnar_deg: float
    blade_length: float
    hilt_length: float
    hilt_width: float
    hilt_thickness: float
    tsuba_width: float
    blade_width: float
    blade_thickness: float
    two_hand_gap: float
    reverse_grip: bool = False
    grip_style: str = "power"
    is_sword: bool = True


WEAPON_PROFILES: Dict[str, WeaponProfile] = {
    "katana": WeaponProfile(
        name="katana",
        ulnar_deg=16.0,
        blade_length=1.12,
        hilt_length=0.28,
        hilt_width=0.032,
        hilt_thickness=0.025,
        tsuba_width=0.092,
        blade_width=0.038,
        blade_thickness=0.011,
        two_hand_gap=0.125,
        reverse_grip=False,
        grip_style="power",
        is_sword=True,
    ),
    "broadsword": WeaponProfile(
        name="broadsword",
        ulnar_deg=14.0,
        blade_length=0.92,
        hilt_length=0.22,
        hilt_width=0.034,
        hilt_thickness=0.026,
        tsuba_width=0.160,
        blade_width=0.052,
        blade_thickness=0.014,
        two_hand_gap=0.095,
        reverse_grip=False,
        grip_style="power",
        is_sword=True,
    ),
    "greatsword": WeaponProfile(
        name="greatsword",
        ulnar_deg=14.0,
        blade_length=1.34,
        hilt_length=0.34,
        hilt_width=0.036,
        hilt_thickness=0.028,
        tsuba_width=0.210,
        blade_width=0.068,
        blade_thickness=0.016,
        two_hand_gap=0.155,
        reverse_grip=False,
        grip_style="power",
        is_sword=True,
    ),
    "rapier": WeaponProfile(
        name="rapier",
        ulnar_deg=36.0,
        blade_length=1.04,
        hilt_length=0.18,
        hilt_width=0.026,
        hilt_thickness=0.022,
        tsuba_width=0.110,
        blade_width=0.022,
        blade_thickness=0.008,
        two_hand_gap=0.0,
        reverse_grip=False,
        grip_style="fencing",
        is_sword=True,
    ),
    "dagger": WeaponProfile(
        name="dagger",
        ulnar_deg=12.0,
        blade_length=0.34,
        hilt_length=0.13,
        hilt_width=0.026,
        hilt_thickness=0.020,
        tsuba_width=0.065,
        blade_width=0.032,
        blade_thickness=0.009,
        two_hand_gap=0.0,
        reverse_grip=False,
        grip_style="power",
        is_sword=True,
    ),
    "dagger_reverse": WeaponProfile(
        name="dagger_reverse",
        ulnar_deg=-164.0,
        blade_length=0.34,
        hilt_length=0.13,
        hilt_width=0.026,
        hilt_thickness=0.020,
        tsuba_width=0.065,
        blade_width=0.032,
        blade_thickness=0.009,
        two_hand_gap=0.0,
        reverse_grip=True,
        grip_style="reverse",
        is_sword=True,
    ),
    "spear": WeaponProfile(
        name="spear",
        ulnar_deg=8.0,
        blade_length=1.95,
        hilt_length=0.60,
        hilt_width=0.032,
        hilt_thickness=0.032,
        tsuba_width=0.050,
        blade_width=0.055,
        blade_thickness=0.014,
        two_hand_gap=0.45,
        reverse_grip=False,
        grip_style="power",
        is_sword=False,
    ),
    "axe": WeaponProfile(
        name="axe",
        ulnar_deg=10.0,
        blade_length=0.88,
        hilt_length=0.48,
        hilt_width=0.034,
        hilt_thickness=0.028,
        tsuba_width=0.180,
        blade_width=0.160,
        blade_thickness=0.018,
        two_hand_gap=0.20,
        reverse_grip=False,
        grip_style="power",
        is_sword=False,
    ),
}


def resolve_weapon_profile(weapon_type: str) -> WeaponProfile:
    """Resolve a weapon class name (case-insensitive) to its `WeaponProfile`."""
    key = (weapon_type or "katana").strip().lower()
    if key not in WEAPON_PROFILES:
        avail = ", ".join(sorted(WEAPON_PROFILES.keys()))
        raise ValueError(f"Unknown weapon_type '{weapon_type}'. Available: {avail}")
    return WEAPON_PROFILES[key]


@dataclass
class WeaponAnalysis:
    """Geometric PCA and grip/blade landmark analysis of a weapon SceneModel."""

    principal_axis: np.ndarray
    total_length: float
    grip_radius_m: float
    primary_grip_local: Tuple[float, float, float]
    secondary_grip_local: Tuple[float, float, float]
    blade_base_local: Tuple[float, float, float]
    blade_tip_local: Tuple[float, float, float]
    guard_y: float
    orientation_mat3: np.ndarray
    was_reoriented: bool


def _collect_scene_vertices(scene: SceneModel) -> np.ndarray:
    chunks = [p.V.astype(np.float64) for p in scene.parts if len(p.V) > 0]
    if not chunks:
        return np.zeros((0, 3), dtype=np.float64)
    return np.vstack(chunks)


def _measure_oriented_profile(
    Vo: np.ndarray,
    profile: WeaponProfile,
) -> Tuple[float, float, float, Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
    """Measure guard_y, total_length, grip_radius_m, and local landmarks on +Y-oriented vertices."""
    y_min = float(Vo[:, 1].min())
    y_max = float(Vo[:, 1].max())
    total_len = max(y_max - y_min, 1e-4)

    n_bins = 48
    edges = np.linspace(y_min, y_max, n_bins + 1)
    y_centers = 0.5 * (edges[:-1] + edges[1:])
    wx = np.zeros(n_bins, dtype=np.float64)
    wz = np.zeros(n_bins, dtype=np.float64)
    cx = np.zeros(n_bins, dtype=np.float64)
    cz = np.zeros(n_bins, dtype=np.float64)
    has_v = np.zeros(n_bins, dtype=bool)

    for bi in range(n_bins):
        m = (Vo[:, 1] >= edges[bi]) & (Vo[:, 1] <= edges[bi + 1])
        if np.any(m):
            has_v[bi] = True
            vx = Vo[m, 0]
            vz = Vo[m, 2]
            wx[bi] = float(vx.max() - vx.min())
            wz[bi] = float(vz.max() - vz.min())
            cx[bi] = 0.5 * float(vx.min() + vx.max())
            cz[bi] = 0.5 * float(vz.min() + vz.max())

    # Fill empty bins via linear interpolation for smooth centerline queries
    valid_idx = np.where(has_v)[0]
    if len(valid_idx) >= 2:
        cx = np.interp(np.arange(n_bins), valid_idx, cx[valid_idx])
        cz = np.interp(np.arange(n_bins), valid_idx, cz[valid_idx])

    if profile.is_sword:
        lower_lim = max(4, int(n_bins * 0.55))
        comb_w = np.maximum(wx, wz)
        tsuba_bi = int(np.argmax(comb_w[:lower_lim]))
        tsuba_w = max(float(comb_w[tsuba_bi]), 1e-4)
        guard_y = float(y_centers[tsuba_bi])

        lo_b = tsuba_bi
        while lo_b > 0 and comb_w[lo_b - 1] > 0.65 * tsuba_w:
            lo_b -= 1
        hi_b = tsuba_bi
        while hi_b + 1 < n_bins and comb_w[hi_b + 1] > 0.65 * tsuba_w:
            hi_b += 1

        tsuba_bot = float(edges[lo_b])
        tsuba_top = float(edges[hi_b + 1])

        hilt_wx = wx[: max(lo_b, 1)]
        hilt_wz = wz[: max(lo_b, 1)]
        med_wx = float(np.median(hilt_wx[hilt_wx > 1e-4])) if np.any(hilt_wx > 1e-4) else profile.hilt_width
        med_wz = float(np.median(hilt_wz[hilt_wz > 1e-4])) if np.any(hilt_wz > 1e-4) else profile.hilt_thickness
        grip_radius_m = max(0.25 * (med_wx + med_wz), 0.005)

        grip_below = min(0.055, 0.38 * max(tsuba_bot - y_min, 0.02))
        est_grip_y = max(y_min + 0.02 * total_len, tsuba_bot - grip_below)

        # If the mesh is already normalized around (0, 0, 0) (e.g. post refine_sword_proportions)
        already_centered = (
            y_min < -0.02
            and y_max > 0.10
            and 0.0 <= tsuba_bot <= 0.12
            and abs(float(np.interp(0.0, y_centers, cx))) < 0.03
            and abs(float(np.interp(0.0, y_centers, cz))) < 0.03
        )
        if already_centered:
            primary_grip = (0.0, 0.0, 0.0)
        else:
            primary_grip = (
                float(np.interp(est_grip_y, y_centers, cx)),
                float(est_grip_y),
                float(np.interp(est_grip_y, y_centers, cz)),
            )

        base_y = min(y_max - 0.02 * total_len, tsuba_top + 0.02)
        blade_base = (
            float(np.interp(base_y, y_centers, cx)),
            float(base_y),
            float(np.interp(base_y, y_centers, cz)),
        )
    else:
        # Polearm / Spear / Axe: shaft occupies lower/middle portion, head/blade in upper portion
        comb_w = np.maximum(wx, wz)
        shaft_slice = comb_w[max(2, int(n_bins * 0.12)) : max(6, int(n_bins * 0.65))]
        shaft_wx = wx[max(2, int(n_bins * 0.12)) : max(6, int(n_bins * 0.65))]
        shaft_wz = wz[max(2, int(n_bins * 0.12)) : max(6, int(n_bins * 0.65))]
        med_wx = float(np.median(shaft_wx[shaft_wx > 1e-4])) if np.any(shaft_wx > 1e-4) else profile.hilt_width
        med_wz = float(np.median(shaft_wz[shaft_wz > 1e-4])) if np.any(shaft_wz > 1e-4) else profile.hilt_thickness
        grip_radius_m = max(0.25 * (med_wx + med_wz), 0.006)

        med_shaft = max(float(np.median(shaft_slice[shaft_slice > 1e-4])) if np.any(shaft_slice > 1e-4) else 0.032, 1e-4)
        head_bins = np.where(comb_w[int(n_bins * 0.55) :] > 1.55 * med_shaft)[0]
        if len(head_bins) > 0:
            guard_bi = int(n_bins * 0.55) + int(head_bins[0])
        else:
            guard_bi = int(n_bins * 0.78)
        guard_y = float(y_centers[min(guard_bi, n_bins - 1)])

        grip_frac = 0.42 if profile.name == "spear" else 0.34
        est_grip_y = y_min + grip_frac * total_len
        already_centered = (
            y_min < -0.05
            and y_max > 0.15
            and abs(float(np.interp(0.0, y_centers, cx))) < 0.03
            and abs(float(np.interp(0.0, y_centers, cz))) < 0.03
        )
        if already_centered:
            primary_grip = (0.0, 0.0, 0.0)
        else:
            primary_grip = (
                float(np.interp(est_grip_y, y_centers, cx)),
                float(est_grip_y),
                float(np.interp(est_grip_y, y_centers, cz)),
            )
        base_y = min(y_max - 0.02 * total_len, guard_y)
        blade_base = (
            float(np.interp(base_y, y_centers, cx)),
            float(base_y),
            float(np.interp(base_y, y_centers, cz)),
        )

    # Tip landmark from top 2% vertices along +Y
    tip_mask = Vo[:, 1] >= (y_max - max(0.02 * total_len, 0.005))
    if np.any(tip_mask):
        tip_pts = Vo[tip_mask]
        blade_tip = (
            float(np.mean(tip_pts[:, 0])),
            float(y_max),
            float(np.mean(tip_pts[:, 2])),
        )
    else:
        blade_tip = (float(cx[-1]), float(y_max), float(cz[-1]))

    if profile.two_hand_gap > 1e-4:
        sec_y = max(y_min + 0.015, primary_grip[1] - profile.two_hand_gap)
        if primary_grip == (0.0, 0.0, 0.0):
            secondary_grip = (0.0, float(sec_y), 0.0)
        else:
            secondary_grip = (
                float(np.interp(sec_y, y_centers, cx)),
                float(sec_y),
                float(np.interp(sec_y, y_centers, cz)),
            )
    else:
        secondary_grip = primary_grip

    return guard_y, total_len, grip_radius_m, primary_grip, secondary_grip, blade_base, blade_tip


def analyze_weapon_mesh(
    prop_scene: SceneModel,
    weapon_type: str = "katana",
) -> WeaponAnalysis:
    """Analyze a weapon mesh via covariance PCA to detect principal axis, orientation, grip radius, and landmarks.

    If the weapon is already roughly vertical (`|axis_y| > 0.85`), canonical axes are preserved.
    If horizontal or tilted, constructs an exact right-handed `orientation_mat3` aligning
    the principal axis to `+Y` (wider guard/hilt end at `-Y`, sharper tapering tip at `+Y`,
    and wider blade/edge cross-section along `+X`).
    """
    profile = resolve_weapon_profile(weapon_type)
    V = _collect_scene_vertices(prop_scene)
    if len(V) < 4:
        return WeaponAnalysis(
            principal_axis=np.array([0.0, 1.0, 0.0], dtype=np.float64),
            total_length=profile.blade_length + profile.hilt_length,
            grip_radius_m=0.25 * (profile.hilt_width + profile.hilt_thickness),
            primary_grip_local=(0.0, 0.0, 0.0),
            secondary_grip_local=(0.0, -profile.two_hand_gap, 0.0),
            blade_base_local=(0.0, 0.08, 0.0),
            blade_tip_local=(0.0, profile.blade_length, 0.0),
            guard_y=0.06,
            orientation_mat3=np.eye(3, dtype=np.float64),
            was_reoriented=False,
        )

    mean_v = V.mean(axis=0)
    Vc = V - mean_v
    cov = (Vc.T @ Vc) / float(len(V))
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    e0 = eigvecs[:, order[0]].astype(np.float64)
    e1 = eigvecs[:, order[1]].astype(np.float64)

    if abs(float(e0[1])) > 0.85:
        principal_axis = e0 if e0[1] >= 0.0 else -e0
        orientation_mat3 = np.eye(3, dtype=np.float64)
        was_reoriented = False
        Vo = V
    else:
        was_reoriented = True
        # Determine which end of e0 is the tip (+Y) vs hilt/pommel (-Y)
        proj = Vc @ e0
        p_min, p_max = float(proj.min()), float(proj.max())
        p_span = max(p_max - p_min, 1e-4)
        n_bins = 32
        edges = np.linspace(p_min, p_max, n_bins + 1)
        radii = np.zeros(n_bins, dtype=np.float64)
        for bi in range(n_bins):
            m = (proj >= edges[bi]) & (proj <= edges[bi + 1])
            if np.any(m):
                pts = Vc[m]
                trans = pts - np.outer(pts @ e0, e0)
                t_center = trans.mean(axis=0)
                radii[bi] = float(np.max(np.linalg.norm(trans - t_center, axis=1)))

        low_tip_r = float(np.mean(radii[: max(3, n_bins // 8)]))
        high_tip_r = float(np.mean(radii[-max(3, n_bins // 8) :]))
        peak_idx = int(np.argmax(radii))

        if profile.is_sword:
            # Guard (widest point) sits in lower half; tip tapers sharply at +e0
            should_flip = False
            if peak_idx > int(n_bins * 0.52):
                should_flip = True
            elif peak_idx >= int(n_bins * 0.45) and low_tip_r < high_tip_r * 0.85:
                should_flip = True
            if should_flip:
                e0 = -e0
        elif profile.name == "axe":
            # Axe head is the widest region and belongs at +Y
            if peak_idx < n_bins // 2:
                e0 = -e0
        else:
            # Spear: sharper tip or spearhead flare belongs at +Y
            if low_tip_r < high_tip_r * 0.85 and peak_idx < n_bins // 2:
                e0 = -e0

        principal_axis = _safe_unit(e0, (0.0, 1.0, 0.0))
        y_src = principal_axis
        x_raw = e1 - y_src * float(np.dot(e1, y_src))
        if float(np.linalg.norm(x_raw)) < 1e-6:
            ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(y_src[0]) < 0.9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
            x_raw = np.cross(ref, y_src)
        x_src = _safe_unit(x_raw, (1.0, 0.0, 0.0))
        # Ensure consistent blade-edge sign (+X)
        if x_src[0] < -0.5:
            x_src = -x_src
        z_src = _safe_unit(np.cross(x_src, y_src), (0.0, 0.0, 1.0))
        # Re-orthogonalize x_src to guarantee exact SO(3) right-handed basis (det = +1)
        x_src = _safe_unit(np.cross(y_src, z_src), (1.0, 0.0, 0.0))

        # Rows [x_src, y_src, z_src] map x_src -> +X, y_src -> +Y, z_src -> +Z
        orientation_mat3 = np.vstack([x_src, y_src, z_src])
        Vo = V @ orientation_mat3.T

    guard_y, total_len, grip_radius_m, primary_grip, secondary_grip, blade_base, blade_tip = _measure_oriented_profile(
        Vo, profile
    )

    return WeaponAnalysis(
        principal_axis=principal_axis,
        total_length=float(total_len),
        grip_radius_m=float(grip_radius_m),
        primary_grip_local=primary_grip,
        secondary_grip_local=secondary_grip,
        blade_base_local=blade_base,
        blade_tip_local=blade_tip,
        guard_y=float(guard_y),
        orientation_mat3=orientation_mat3,
        was_reoriented=was_reoriented,
    )


def prepare_weapon_mesh(
    prop_scene: SceneModel,
    weapon_type: str = "katana",
    *,
    refine_proportions: bool = True,
    blade_length: Optional[float] = None,
) -> Tuple[SceneModel, WeaponAnalysis]:
    """Re-orient, proportion-refine, and center a weapon mesh with grip at `(0, 0, 0)` and blade along `+Y`."""
    profile = resolve_weapon_profile(weapon_type)
    analysis0 = analyze_weapon_mesh(prop_scene, weapon_type=weapon_type)
    out = prop_scene.clone()

    if analysis0.was_reoriented:
        R = analysis0.orientation_mat3
        for p in out.parts:
            if len(p.V) == 0:
                continue
            p.V = (p.V.astype(np.float64) @ R.T).astype(np.float32)
            if p.N is not None and len(p.N) == len(p.V):
                Nt = p.N.astype(np.float64) @ R.T
                Nt /= np.maximum(np.linalg.norm(Nt, axis=1, keepdims=True), 1e-12)
                p.N = Nt.astype(np.float32)
            if p.TAN is not None and len(p.TAN) == len(p.V):
                Tt = p.TAN[:, :3].astype(np.float64) @ R.T
                Tt /= np.maximum(np.linalg.norm(Tt, axis=1, keepdims=True), 1e-12)
                p.TAN = np.column_stack([Tt.astype(np.float32), p.TAN[:, 3]]).astype(np.float32)

    if profile.is_sword and refine_proportions:
        target_blade_len = float(blade_length) if blade_length is not None else profile.blade_length
        grip_below = min(0.055, 0.38 * profile.hilt_length)
        out = refine_sword_proportions(
            out,
            blade_length=target_blade_len,
            hilt_length=profile.hilt_length,
            hilt_width=profile.hilt_width,
            hilt_thickness=profile.hilt_thickness,
            tsuba_width=profile.tsuba_width,
            blade_width=profile.blade_width,
            blade_thickness=profile.blade_thickness,
            grip_below_tsuba=grip_below,
        )
    elif (not profile.is_sword) and refine_proportions:
        # Scale polearm / axe cleanly so shaft grip radius matches hilt_width/2 and grip sits at (0,0,0)
        V_all = _collect_scene_vertices(out)
        if len(V_all) > 0:
            cur_analysis = analyze_weapon_mesh(out, weapon_type=weapon_type)
            raw_len = max(cur_analysis.total_length, 1e-4)
            target_len = float(blade_length) if blade_length is not None else profile.blade_length
            sy = target_len / raw_len
            raw_grip_d = max(2.0 * cur_analysis.grip_radius_m, 1e-4)
            s_xz = _clamp(profile.hilt_width / raw_grip_d, 0.45 * sy, 1.85 * sy)
            gx, gy, gz = cur_analysis.primary_grip_local
            for p in out.parts:
                if len(p.V) == 0:
                    continue
                V = p.V.astype(np.float64)
                V[:, 0] = (V[:, 0] - gx) * s_xz
                V[:, 1] = (V[:, 1] - gy) * sy
                V[:, 2] = (V[:, 2] - gz) * s_xz
                p.V = V.astype(np.float32)
                recompute_normals_and_tangents(p, recompute_tangents=True)
    else:
        # Preserve raw proportions, just center the primary grip at (0, 0, 0)
        cur_analysis = analyze_weapon_mesh(out, weapon_type=weapon_type)
        gx, gy, gz = cur_analysis.primary_grip_local
        if math.sqrt(gx * gx + gy * gy + gz * gz) > 1e-4:
            shift = np.array([gx, gy, gz], dtype=np.float32)
            for p in out.parts:
                if len(p.V) > 0:
                    p.V = (p.V - shift).astype(np.float32)

    final_analysis = analyze_weapon_mesh(out, weapon_type=weapon_type)
    V_post = _collect_scene_vertices(out)
    y_min_post = float(V_post[:, 1].min()) if len(V_post) > 0 else -profile.hilt_length
    sec_local = (
        (0.0, float(max(y_min_post + 0.015, -profile.two_hand_gap)), 0.0)
        if profile.two_hand_gap > 1e-4
        else (0.0, 0.0, 0.0)
    )
    final_analysis = WeaponAnalysis(
        principal_axis=final_analysis.principal_axis,
        total_length=final_analysis.total_length,
        grip_radius_m=final_analysis.grip_radius_m,
        primary_grip_local=(0.0, 0.0, 0.0),
        secondary_grip_local=sec_local,
        blade_base_local=final_analysis.blade_base_local,
        blade_tip_local=final_analysis.blade_tip_local,
        guard_y=final_analysis.guard_y,
        orientation_mat3=analysis0.orientation_mat3,
        was_reoriented=analysis0.was_reoriented,
    )
    return out, final_analysis


def compute_fitted_hand_pose(
    grip_radius_m: float = 0.016,
    side: str = "r",
    style: str = "power",
) -> Dict[str, Tuple[float, float, float]]:
    """Analytically calibrate all 15 3-phalanx finger joint Euler angles per hand to wrap `grip_radius_m`.

    Distributes anatomical curl smoothly across MCP (`prox`), PIP (`mid`), and DIP (`dist`) joints.
    `side` may be `'r'`, `'l'`, or `'both'`.
    `style` may be `'power'`, `'fencing'`, `'precision'`, `'reverse'`, or any preset in `rig.HAND_POSE_PRESETS`.
    """
    st = (style or "power").strip().lower()
    if st == "precision":
        st = "fencing"
    if st in HAND_POSE_PRESETS:
        return build_hand_pose(st, side=side)

    r = _clamp(float(grip_radius_m), 0.008, 0.032)
    tightness = _clamp((0.026 - r) / 0.016, 0.0, 1.0)

    # Smooth 3-phalanx curl distribution (MCP ~ 40%, PIP ~ 38%, DIP ~ 22% of total wrap)
    mcp_base = 44.0 + 22.0 * tightness  # 44..66 deg
    pip_base = 46.0 + 22.0 * tightness  # 46..68 deg
    dip_base = 26.0 + 16.0 * tightness  # 26..42 deg
    thumb_flex = 18.0 + 10.0 * tightness     # 18..28 deg
    thumb_oppose = 34.0 + 14.0 * tightness   # 34..48 deg
    thumb_curl = 18.0 + 10.0 * tightness     # 18..28 deg
    thumb_m_flex = 10.0 + 6.0 * tightness    # 10..16 deg
    thumb_m_opp = 10.0 + 6.0 * tightness     # 10..16 deg
    thumb_m_curl = 20.0 + 10.0 * tightness   # 20..30 deg
    thumb_d_flex = 8.0 + 4.0 * tightness     # 8..12 deg
    thumb_d_opp = 8.0 + 4.0 * tightness      # 8..12 deg
    thumb_d_curl = 16.0 + 8.0 * tightness    # 16..24 deg

    if st == "fencing":
        # Rapier / epee grip: index finger extended along ricasso, thumb pressed forward on flat
        tpl: Dict[str, Tuple[float, float, float]] = {
            "thumb_prox":  (thumb_flex - 4.0, thumb_oppose - 8.0, thumb_curl - 4.0),
            "thumb_mid":   (thumb_m_flex - 3.0, thumb_m_opp - 3.0, thumb_m_curl - 6.0),
            "thumb_dist":  (thumb_d_flex - 2.0, thumb_d_opp - 2.0, thumb_d_curl - 4.0),
            "index_prox":  (6.0, 0.0, _clamp(mcp_base * 0.44, 18.0, 34.0)),
            "index_mid":   (0.0, 0.0, _clamp(pip_base * 0.46, 20.0, 36.0)),
            "index_dist":  (0.0, 0.0, _clamp(dip_base * 0.45, 12.0, 22.0)),
            "middle_prox": (0.0, 0.0, _clamp(mcp_base + 2.0, 44.0, 70.0)),
            "middle_mid":  (0.0, 0.0, _clamp(pip_base + 2.0, 46.0, 72.0)),
            "middle_dist": (0.0, 0.0, _clamp(dip_base + 2.0, 26.0, 44.0)),
            "ring_prox":   (2.0, 0.0, _clamp(mcp_base + 5.0, 46.0, 72.0)),
            "ring_mid":    (0.0, 0.0, _clamp(pip_base + 4.0, 48.0, 74.0)),
            "ring_dist":   (0.0, 0.0, _clamp(dip_base + 3.0, 28.0, 46.0)),
            "pinky_prox":  (4.0, 0.0, _clamp(mcp_base + 8.0, 48.0, 74.0)),
            "pinky_mid":   (0.0, 0.0, _clamp(pip_base + 5.0, 50.0, 76.0)),
            "pinky_dist":  (0.0, 0.0, _clamp(dip_base + 4.0, 30.0, 48.0)),
        }
    elif st == "reverse":
        # Tight reverse icepick fist wrap with thumb locked firmly over index/middle knuckles
        tpl = {
            "thumb_prox":  (_clamp(thumb_flex + 4.0, 20.0, 34.0), _clamp(thumb_oppose + 6.0, 38.0, 54.0), _clamp(thumb_curl + 4.0, 20.0, 34.0)),
            "thumb_mid":   (_clamp(thumb_m_flex + 3.0, 12.0, 22.0), _clamp(thumb_m_opp + 3.0, 12.0, 22.0), _clamp(thumb_m_curl + 4.0, 22.0, 36.0)),
            "thumb_dist":  (_clamp(thumb_d_flex + 2.0, 10.0, 18.0), _clamp(thumb_d_opp + 2.0, 10.0, 18.0), _clamp(thumb_d_curl + 4.0, 18.0, 30.0)),
            "index_prox":  (-1.0, 0.0, _clamp(mcp_base + 4.0, 48.0, 72.0)),
            "index_mid":   (0.0, 0.0, _clamp(pip_base + 4.0, 50.0, 74.0)),
            "index_dist":  (0.0, 0.0, _clamp(dip_base + 3.0, 28.0, 46.0)),
            "middle_prox": (0.0, 0.0, _clamp(mcp_base + 6.0, 50.0, 74.0)),
            "middle_mid":  (0.0, 0.0, _clamp(pip_base + 5.0, 52.0, 76.0)),
            "middle_dist": (0.0, 0.0, _clamp(dip_base + 4.0, 30.0, 48.0)),
            "ring_prox":   (2.0, 0.0, _clamp(mcp_base + 8.0, 52.0, 76.0)),
            "ring_mid":    (0.0, 0.0, _clamp(pip_base + 6.0, 54.0, 76.0)),
            "ring_dist":   (0.0, 0.0, _clamp(dip_base + 4.0, 30.0, 48.0)),
            "pinky_prox":  (4.0, 0.0, _clamp(mcp_base + 10.0, 54.0, 78.0)),
            "pinky_mid":   (0.0, 0.0, _clamp(pip_base + 6.0, 54.0, 78.0)),
            "pinky_dist":  (0.0, 0.0, _clamp(dip_base + 4.0, 30.0, 48.0)),
        }
    else:
        # "power": natural progressive 3-phalanx sword/polearm grip wrap
        tpl = {
            "thumb_prox":  (thumb_flex, thumb_oppose, thumb_curl),
            "thumb_mid":   (thumb_m_flex, thumb_m_opp, thumb_m_curl),
            "thumb_dist":  (thumb_d_flex, thumb_d_opp, thumb_d_curl),
            "index_prox":  (-3.0, 0.0, _clamp(mcp_base - 3.0, 40.0, 68.0)),
            "index_mid":   (0.0, 0.0, _clamp(pip_base - 2.0, 44.0, 70.0)),
            "index_dist":  (0.0, 0.0, _clamp(dip_base - 2.0, 24.0, 42.0)),
            "middle_prox": (0.0, 0.0, _clamp(mcp_base + 1.0, 44.0, 70.0)),
            "middle_mid":  (0.0, 0.0, _clamp(pip_base + 1.0, 46.0, 72.0)),
            "middle_dist": (0.0, 0.0, _clamp(dip_base + 1.0, 26.0, 44.0)),
            "ring_prox":   (2.0, 0.0, _clamp(mcp_base + 4.0, 46.0, 72.0)),
            "ring_mid":    (0.0, 0.0, _clamp(pip_base + 3.0, 48.0, 74.0)),
            "ring_dist":   (0.0, 0.0, _clamp(dip_base + 2.0, 28.0, 46.0)),
            "pinky_prox":  (4.0, 0.0, _clamp(mcp_base + 7.0, 48.0, 74.0)),
            "pinky_mid":   (0.0, 0.0, _clamp(pip_base + 4.0, 50.0, 74.0)),
            "pinky_dist":  (0.0, 0.0, _clamp(dip_base + 3.0, 30.0, 46.0)),
        }

    sd_key = (side or "r").strip().lower()
    sides = ("l", "r") if sd_key in ("both", "lr", "rl", "all") else (sd_key,)
    out: Dict[str, Tuple[float, float, float]] = {}
    for sd in sides:
        if sd not in ("l", "r"):
            raise ValueError(f"Invalid hand side '{side}' (expected 'l', 'r', or 'both').")
        sgn = 1.0 if sd == "r" else -1.0
        for j_stem, (rx, ry, rz) in tpl.items():
            out[f"{j_stem}_{sd}"] = (float(rx), float(ry * sgn), float(rz * sgn))
    return out


def _skeleton_height_scale(skeleton: SkeletonData) -> float:
    if not skeleton.joints:
        return 1.0
    head_y = max(max(j.world_head[1], j.world_tail[1]) for j in skeleton.joints)
    min_y = min(min(j.world_head[1], j.world_tail[1]) for j in skeleton.joints)
    return max((head_y - min_y) / 1.86, 0.25)


def _hand_local_basis(
    skeleton: SkeletonData,
    bone_name: str,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute `(scale, fdir, u_in, u_z, side_sign)` in bind-pose bone-local coordinates."""
    bone_idx = skeleton.joint_index(bone_name)
    jd = skeleton.joints[bone_idx]
    s = _skeleton_height_scale(skeleton)
    is_right = bone_name.lower().endswith("_r") or jd.group_id == 3
    side_sign = -1.0 if is_right else 1.0

    parent_idx = jd.parent
    if 0 <= parent_idx < len(skeleton.joints):
        p_head = np.array(skeleton.joints[parent_idx].world_head, dtype=np.float64)
        w_pos = np.array(jd.world_head, dtype=np.float64)
        fdir = w_pos - p_head
    else:
        fdir = np.array(jd.world_tail, dtype=np.float64) - np.array(jd.world_head, dtype=np.float64)
    fdir = _safe_unit(fdir, (0.44 * side_sign, -0.90, 0.0))

    u_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    u_in = np.cross(u_z, fdir)
    un = float(np.linalg.norm(u_in))
    u_in = u_in / un if un > 1e-6 else np.array([-side_sign, 0.0, 0.0], dtype=np.float64)
    if u_in[0] * (-side_sign) < 0.0:
        u_in = -u_in
    return s, fdir, u_in, u_z, side_sign


def _compute_hand_socket_local(
    skeleton: SkeletonData,
    bone_name: str,
    *,
    weapon_type: str = "katana",
    ulnar_deg: Optional[float] = None,
    grip_radius_m: float = 0.016,
    reverse_grip: Optional[bool] = None,
) -> np.ndarray:
    """Compute the 4x4 bone-local weapon grip socket matrix `L_sock`."""
    profile = resolve_weapon_profile(weapon_type)
    eff_reverse = profile.reverse_grip if reverse_grip is None else bool(reverse_grip)
    eff_ulnar = profile.ulnar_deg if ulnar_deg is None else float(ulnar_deg)
    r = _clamp(float(grip_radius_m), 0.006, 0.040)

    s, fdir, u_in, u_z, _ = _hand_local_basis(skeleton, bone_name)

    # Dynamic palm pocket scaled with grip radius
    pocket = fdir * (0.068 * s) + u_in * ((0.025 + r) * s) + u_z * (0.002 * s)

    # Weapon +Y axis strictly in the wrist-forearm ulnar deviation plane (u_z, fdir)
    theta = math.radians(eff_ulnar)
    g_y = _safe_unit(math.cos(theta) * u_z + math.sin(theta) * fdir, (0.0, 0.0, 1.0))
    if eff_reverse and math.cos(theta) > 0.0:
        g_y = -g_y

    # Cutting edge +X points cleanly outward away from palm (-u_in orthogonalized against g_y)
    g_x_raw = -u_in - g_y * float(np.dot(-u_in, g_y))
    g_x = _safe_unit(g_x_raw, (1.0, 0.0, 0.0))
    g_z = _safe_unit(np.cross(g_x, g_y), (0.0, 1.0, 0.0))

    L_sock = np.eye(4, dtype=np.float64)
    L_sock[:3, 0] = g_x
    L_sock[:3, 1] = g_y
    L_sock[:3, 2] = g_z
    L_sock[:3, 3] = pocket
    return L_sock


def compute_wrist_aligned_socket(
    skeleton: SkeletonData,
    bone_name: str,
    world_mats: np.ndarray,
    *,
    weapon_type: str = "katana",
    ulnar_deg: Optional[float] = None,
    grip_radius_m: float = 0.016,
    reverse_grip: Optional[bool] = None,
) -> np.ndarray:
    """Compute exact 4x4 row-major world weapon grip socket aligned to the wrist ulnar plane.

    Sign conventions:
    - `ulnar_deg = 0`: perpendicular across palm pinky -> index (`+u_z`).
    - `ulnar_deg = +16`: natural katana forward tilt toward distal hand (`+fdir`).
    - `ulnar_deg = +36`: rapier thrust alignment collinear with forearm.
    - `ulnar_deg = -164`: reverse icepick dagger pointing out pinky side (`-u_z`).
    """
    bone_idx = skeleton.joint_index(bone_name)
    W_bone = np.asarray(world_mats[bone_idx], dtype=np.float64).reshape(4, 4)
    L_sock = _compute_hand_socket_local(
        skeleton,
        bone_name,
        weapon_type=weapon_type,
        ulnar_deg=ulnar_deg,
        grip_radius_m=grip_radius_m,
        reverse_grip=reverse_grip,
    )
    return W_bone @ L_sock


# ============================================================================
# 3. Analytic Closed-Form 2-Bone Arm IK (`solve_arm_ik_2bone`)
# ============================================================================
def solve_arm_ik_2bone(
    skeleton: SkeletonData,
    world_mats: np.ndarray,
    *,
    side: str = "l",
    target_palm_world: np.ndarray,
    target_grip_axis_world: Optional[np.ndarray] = None,
    target_edge_axis_world: Optional[np.ndarray] = None,
    grip_radius_m: float = 0.016,
    pole_hint_chest: Optional[Tuple[float, float, float]] = None,
    ik_weight: float = 1.0,
    fk_quats: Optional[Mapping[str, Tuple[float, float, float, float]]] = None,
) -> Dict[str, Tuple[float, float, float, float]]:
    """Solve exact closed-form Law-of-Cosines 2-bone arm IK targeting the palm grip pocket.

    Returns parent-relative local quaternion overrides `{upper_arm_{side}, forearm_{side}, hand_{side}}`
    that place the palm grip pocket directly onto `target_palm_world` (< 0.5 mm error when reachable)
    with twist-free anatomical elbow hinge frames.
    """
    sd = side.strip().lower()
    if sd not in ("l", "r"):
        raise ValueError(f"Invalid arm side '{side}' (expected 'l' or 'r').")

    sh_name = f"shoulder_{sd}"
    up_name = f"upper_arm_{sd}"
    fa_name = f"forearm_{sd}"
    ha_name = f"hand_{sd}"

    sh_idx = skeleton.joint_index(sh_name)
    up_idx = skeleton.joint_index(up_name)
    fa_idx = skeleton.joint_index(fa_name)
    ha_idx = skeleton.joint_index(ha_name)

    W = np.asarray(world_mats, dtype=np.float64)
    R_sh_w = W[sh_idx, :3, :3]
    S = W[up_idx, :3, 3].copy()

    # Exact bind-pose bone offsets in parent frame
    v1_bind = np.array(skeleton.joints[fa_idx].translation, dtype=np.float64)
    v2_bind = np.array(skeleton.joints[ha_idx].translation, dtype=np.float64)
    L1 = max(float(np.linalg.norm(v1_bind)), 1e-5)
    L2 = max(float(np.linalg.norm(v2_bind)), 1e-5)
    u1_bind = v1_bind / L1
    u2_bind = v2_bind / L2

    # Local palm socket geometry (ulnar_deg=12 gives natural ergonomic off-hand wrist angle)
    L_sock_hand = _compute_hand_socket_local(
        skeleton,
        ha_name,
        weapon_type="katana",
        ulnar_deg=12.0,
        grip_radius_m=grip_radius_m,
        reverse_grip=False,
    )
    pocket_local = L_sock_hand[:3, 3].copy()
    B_local = L_sock_hand[:3, :3].copy()  # columns: [g_x, g_y, g_z]

    # Bind-pose elbow-bend reference frames (pole points backward -Z)
    pole_ref_bind = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    p1_bind = _safe_unit(pole_ref_bind - u1_bind * float(np.dot(pole_ref_bind, u1_bind)), (0.0, 0.0, -1.0))
    n1_bind = _safe_unit(np.cross(u1_bind, p1_bind), (1.0, 0.0, 0.0))
    F1_bind = np.column_stack([u1_bind, p1_bind, n1_bind])

    p2_bind = _safe_unit(pole_ref_bind - u2_bind * float(np.dot(pole_ref_bind, u2_bind)), (0.0, 0.0, -1.0))
    n2_bind = _safe_unit(np.cross(u2_bind, p2_bind), (1.0, 0.0, 0.0))
    F2_bind = np.column_stack([u2_bind, p2_bind, n2_bind])

    # Chest orientation for anatomical elbow pole direction
    try:
        chest_idx = skeleton.joint_index("chest")
        R_chest = W[chest_idx, :3, :3]
    except KeyError:
        R_chest = R_sh_w

    default_pole_low = np.array([0.65, -0.55, -0.52] if sd == "l" else [-0.65, -0.55, -0.52], dtype=np.float64)
    default_pole_high = np.array([0.78, -0.42, 0.46] if sd == "l" else [-0.78, -0.42, 0.46], dtype=np.float64)
    explicit_pole_world = (
        _safe_unit(R_chest @ np.asarray(pole_hint_chest, dtype=np.float64), tuple(default_pole_low))
        if pole_hint_chest is not None
        else None
    )

    target_palm = np.asarray(target_palm_world, dtype=np.float64).reshape(3)

    def _solve_2bone_for_wrist(target_wrist: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        vec_sw = target_wrist - S
        d_raw = float(np.linalg.norm(vec_sw))
        u_sw = (vec_sw / d_raw) if d_raw > 1e-8 else u1_bind.copy()

        d_min = abs(L1 - L2) + 0.015
        d_max = L1 + L2 - 0.004
        d = _clamp(d_raw, d_min, d_max)
        T_w = S + d * u_sw

        if explicit_pole_world is not None:
            pole_world = explicit_pole_world
        else:
            # Elevation-adaptive C^2 chest pole: smoothly swings elbow outward-forward
            # as the arm rises overhead (eliminating the antiparallel overhead pole flip).
            u_c = R_chest.T @ u_sw
            t_el = _clamp((float(u_c[1]) - 0.05) / 0.65, 0.0, 1.0)
            w_el = t_el * t_el * t_el * (t_el * (6.0 * t_el - 15.0) + 10.0)
            pole_c = (1.0 - w_el) * default_pole_low + w_el * default_pole_high
            pole_world = _safe_unit(R_chest @ pole_c, tuple(default_pole_low))

        # Smooth near-collinearity guard so pole_perp never whips around a zero crossing
        col_abs = abs(float(np.dot(pole_world, u_sw)))
        if col_abs > 0.72:
            t_col = _clamp((col_abs - 0.72) / 0.24, 0.0, 1.0)
            w_col = t_col * t_col * t_col * (t_col * (6.0 * t_col - 15.0) + 10.0)
            alt_c = np.array([1.0 if sd == "l" else -1.0, -0.35, 0.0], dtype=np.float64)
            alt_w = _safe_unit(R_chest @ alt_c, (1.0 if sd == "l" else -1.0, 0.0, 0.0))
            pole_world = _safe_unit((1.0 - w_col) * pole_world + w_col * alt_w, tuple(default_pole_low))

        pole_p = pole_world - u_sw * float(np.dot(pole_world, u_sw))
        if float(np.linalg.norm(pole_p)) < 1e-5:
            alt = R_chest @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
            pole_p = alt - u_sw * float(np.dot(alt, u_sw))
        if float(np.linalg.norm(pole_p)) < 1e-5:
            ref = np.array([0.0, 1.0, 0.0], dtype=np.float64) if abs(u_sw[1]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            pole_p = np.cross(ref, u_sw)
        pole_perp = _safe_unit(pole_p, (0.0, 0.0, -1.0))

        cos_a = _clamp((L1 * L1 + d * d - L2 * L2) / (2.0 * L1 * d), -1.0, 1.0)
        sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
        E = S + (L1 * cos_a) * u_sw + (L1 * sin_a) * pole_perp

        u1_posed = _safe_unit(E - S, u1_bind)
        u2_posed = _safe_unit(T_w - E, u2_bind)

        # Shared exact hinge normal keeps elbow flexion purely planar (zero axial twist)
        hinge_n = _safe_unit(np.cross(u_sw, pole_perp), (1.0, 0.0, 0.0))
        p1_posed = _safe_unit(np.cross(hinge_n, u1_posed), pole_perp)
        p2_posed = _safe_unit(np.cross(hinge_n, u2_posed), pole_perp)

        F1_posed = np.column_stack([u1_posed, p1_posed, hinge_n])
        F2_posed = np.column_stack([u2_posed, p2_posed, hinge_n])

        R_upper_w = F1_posed @ F1_bind.T
        R_forearm_w = F2_posed @ F2_bind.T
        return E, T_w, R_upper_w, R_forearm_w

    def _build_hand_rot_from_axes(
        ty: np.ndarray,
        tx_hint: np.ndarray,
    ) -> np.ndarray:
        ty_u = _safe_unit(ty, (0.0, 1.0, 0.0))
        tx_raw = tx_hint - ty_u * float(np.dot(tx_hint, ty_u))
        if float(np.linalg.norm(tx_raw)) < 1e-5:
            fallback_vec = R_chest @ np.array([1.0 if sd == "l" else -1.0, 0.0, 0.5], dtype=np.float64)
            tx_raw = fallback_vec - ty_u * float(np.dot(fallback_vec, ty_u))
        tx_u = _safe_unit(tx_raw, (1.0, 0.0, 0.0))
        tz_u = _safe_unit(np.cross(tx_u, ty_u), (0.0, 0.0, 1.0))
        tx_u = _safe_unit(np.cross(ty_u, tz_u), (1.0, 0.0, 0.0))
        B_target = np.column_stack([tx_u, ty_u, tz_u])
        return B_target @ B_local.T

    # Determine desired world hand orientation R_hand_w and solve exact wrist target
    if target_grip_axis_world is not None and target_edge_axis_world is not None:
        R_hand_w = _build_hand_rot_from_axes(
            np.asarray(target_grip_axis_world, dtype=np.float64),
            np.asarray(target_edge_axis_world, dtype=np.float64),
        )
        target_wrist = target_palm - R_hand_w @ pocket_local
        _, _, R_upper_w, R_forearm_w = _solve_2bone_for_wrist(target_wrist)
    elif target_grip_axis_world is not None:
        # Align grip axis strictly and derive twist-free anatomical outward edge from solved forearm
        ty = _safe_unit(np.asarray(target_grip_axis_world, dtype=np.float64), (0.0, 1.0, 0.0))
        init_out = R_chest @ np.array([1.0 if sd == "l" else -1.0, 0.0, 0.25], dtype=np.float64)
        R_hand_w = _build_hand_rot_from_axes(ty, init_out)
        for _ in range(3):
            target_wrist = target_palm - R_hand_w @ pocket_local
            E, T_w, R_upper_w, R_forearm_w = _solve_2bone_for_wrist(target_wrist)
            forearm_dir = _safe_unit(T_w - E, u2_bind)
            # In bind pose: left -u_in = cross(u_z, fdir); right -u_in = cross(fdir, u_z)
            tx_cross = np.cross(ty, forearm_dir) if sd == "l" else np.cross(forearm_dir, ty)
            c_norm = float(np.linalg.norm(tx_cross))
            if c_norm < 0.35:
                # Smoothly blend with chest outward hint when forearm aligns with grip axis
                t_c = _clamp(c_norm / 0.35, 0.0, 1.0)
                w_c = t_c * t_c * (3.0 - 2.0 * t_c)
                tx_u = tx_cross / max(c_norm, 1e-8) if c_norm > 1e-6 else init_out
                tx_nat = w_c * tx_u + (1.0 - w_c) * init_out
            else:
                tx_nat = tx_cross
            R_hand_w = _build_hand_rot_from_axes(ty, tx_nat)
        # Final exact wrist solve locked to final R_hand_w
        target_wrist = target_palm - R_hand_w @ pocket_local
        _, _, R_upper_w, R_forearm_w = _solve_2bone_for_wrist(target_wrist)
    else:
        # Smooth neutral wrist aligned directly along solved forearm (zero wrist kink)
        R_hand_w = W[ha_idx, :3, :3].copy()
        for _ in range(3):
            target_wrist = target_palm - R_hand_w @ pocket_local
            _, _, R_upper_w, R_forearm_w = _solve_2bone_for_wrist(target_wrist)
            R_hand_w = R_forearm_w
        target_wrist = target_palm - R_hand_w @ pocket_local
        _, _, R_upper_w, R_forearm_w = _solve_2bone_for_wrist(target_wrist)
        R_hand_w = R_forearm_w

    # Convert world rotations to parent-relative local quaternion overrides
    q_sh_w = mat3_to_quat(R_sh_w)
    q_up_w = mat3_to_quat(R_upper_w)
    q_fa_w = mat3_to_quat(R_forearm_w)
    q_ha_w = mat3_to_quat(R_hand_w)

    q_up = quat_mul(quat_conj(skeleton.joints[up_idx].rotation), quat_mul(quat_conj(q_sh_w), q_up_w))
    q_fa = quat_mul(quat_conj(skeleton.joints[fa_idx].rotation), quat_mul(quat_conj(q_up_w), q_fa_w))
    q_ha = quat_mul(quat_conj(skeleton.joints[ha_idx].rotation), quat_mul(quat_conj(q_fa_w), q_ha_w))

    result: Dict[str, Tuple[float, float, float, float]] = {
        up_name: q_up,
        fa_name: q_fa,
        ha_name: q_ha,
    }

    w_ik = _clamp(float(ik_weight), 0.0, 1.0)
    if w_ik < 1.0:
        # Build fallback FK local quats from current world_mats if fk_quats wasn't explicitly supplied
        fk_map: Dict[str, Tuple[float, float, float, float]] = {}
        if fk_quats is not None:
            for k in (up_name, fa_name, ha_name):
                if k in fk_quats:
                    fk_map[k] = tuple(float(v) for v in fk_quats[k])  # type: ignore[assignment]
        if up_name not in fk_map:
            fk_map[up_name] = quat_mul(quat_conj(q_sh_w), mat3_to_quat(W[up_idx, :3, :3]))
        if fa_name not in fk_map:
            fk_map[fa_name] = quat_mul(quat_conj(mat3_to_quat(W[up_idx, :3, :3])), mat3_to_quat(W[fa_idx, :3, :3]))
        if ha_name not in fk_map:
            fk_map[ha_name] = quat_mul(quat_conj(mat3_to_quat(W[fa_idx, :3, :3])), mat3_to_quat(W[ha_idx, :3, :3]))

        for k in (up_name, fa_name, ha_name):
            result[k] = quat_slerp(fk_map[k], result[k], w_ik)

    return result


# ============================================================================
# 4. High-Level Weapon Equipping (`equip_weapon`)
# ============================================================================
def _append_weapon_parts(
    target_scene: SceneModel,
    weapon_scene: SceneModel,
    W_socket: np.ndarray,
    bone_idx: int,
    part_prefix: str,
    bind_attach: bool,
) -> List[str]:
    rot3 = W_socket[:3, :3]
    inv_t = np.linalg.inv(rot3).T
    added_names: List[str] = []

    for p in weapon_scene.parts:
        cp = p.clone()
        if part_prefix and not cp.name.startswith(part_prefix):
            cp.name = f"{part_prefix}{cp.name}"
        nv = len(cp.V)
        if nv > 0:
            Vh = np.hstack([cp.V.astype(np.float64), np.ones((nv, 1), dtype=np.float64)])
            cp.V = (Vh @ W_socket.T)[:, :3].astype(np.float32)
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
        target_scene.parts.append(cp)
        added_names.append(cp.name)
    return added_names


def equip_weapon(
    scene: SceneModel,
    weapon_scene: SceneModel,
    *,
    rig_profile: Optional[Mapping[str, Any]] = None,
    weapon_type: str = "katana",
    bone_name: str = "hand_r",
    refine_proportions: bool = True,
    blade_length: Optional[float] = None,
    ulnar_deg: Optional[float] = None,
    pose: Optional[Union[str, Mapping[str, Sequence[float]]]] = None,
    two_hand_ik: bool = False,
    offhand_weapon: Optional[SceneModel] = None,
    offhand_type: Optional[str] = None,
    part_prefix: str = "weapon_",
    anti_penetration: bool = True,
) -> Tuple[SceneModel, Dict[str, Any]]:
    """Prepare and attach primary (and optional offhand) weapon(s) to a character SceneModel.

    - In bind pose (`pose is None` or `pose == 'bind'`), rigidly skins weapon vertices
      100% to `bone_name` (`hand_r`) and offhand to `hand_l` so they track every glTF
      animation clip natively.
    - When `pose` is provided, applies radius-fitted 5-finger grips, optional exact 2-bone
      left-arm IK onto `secondary_grip_local`, DQS character skinning, and wrist-aligned
      world weapon attachment.
    """
    work = scene.clone()
    needs_rig = work.skeleton is None or any(
        len(p.V) > 0 and (p.JOINTS is None or p.WEIGHTS is None)
        for p in work.parts
    )
    if needs_rig:
        auto_rig_scene(work, rig_profile=rig_profile)
    assert work.skeleton is not None
    skel = work.skeleton

    profile = resolve_weapon_profile(weapon_type)
    eff_ulnar = profile.ulnar_deg if ulnar_deg is None else float(ulnar_deg)

    prep_primary, analysis = prepare_weapon_mesh(
        weapon_scene,
        weapon_type=weapon_type,
        refine_proportions=refine_proportions,
        blade_length=blade_length,
    )

    off_type = offhand_type or weapon_type
    prep_offhand: Optional[SceneModel] = None
    off_analysis: Optional[WeaponAnalysis] = None
    if offhand_weapon is not None:
        prep_offhand, off_analysis = prepare_weapon_mesh(
            offhand_weapon,
            weapon_type=off_type,
            refine_proportions=refine_proportions,
        )

    is_right = bone_name.strip().lower().endswith("_r")
    primary_side = "r" if is_right else "l"
    off_side = "l" if is_right else "r"
    off_bone = f"hand_{off_side}"
    primary_bone_idx = skel.joint_index(bone_name)
    off_bone_idx = skel.joint_index(off_bone)

    is_bind = (pose is None) or (isinstance(pose, str) and pose.strip().lower() == "bind")
    added_parts: List[str] = []
    ik_error_mm = 0.0
    used_two_hand_ik = False

    if is_bind:
        world_mats, _ = compute_world_bone_matrices(skel, pose=None)
        W_sock = compute_wrist_aligned_socket(
            skel,
            bone_name,
            world_mats,
            weapon_type=weapon_type,
            ulnar_deg=eff_ulnar,
            grip_radius_m=analysis.grip_radius_m,
        )
        out_scene = work
        added_parts.extend(
            _append_weapon_parts(out_scene, prep_primary, W_sock, primary_bone_idx, part_prefix, bind_attach=True)
        )
        if prep_offhand is not None and off_analysis is not None:
            W_off = compute_wrist_aligned_socket(
                skel,
                off_bone,
                world_mats,
                weapon_type=off_type,
                grip_radius_m=off_analysis.grip_radius_m,
            )
            off_prefix = f"offhand_{part_prefix}" if not part_prefix.startswith("offhand_") else part_prefix
            added_parts.extend(
                _append_weapon_parts(out_scene, prep_offhand, W_off, off_bone_idx, off_prefix, bind_attach=True)
            )
    else:
        # Resolve pose from rig.POSE_PRESETS, COMBAT_MOVES keyframe 0, or custom Euler dict
        root_off = (0.0, 0.0, 0.0)
        if isinstance(pose, str) and pose.strip().lower() in COMBAT_MOVES:
            cm = COMBAT_MOVES[pose.strip().lower()]
            pose_dict = dict(cm.keyframes[0].pose)
            s_h = _skeleton_height_scale(skel)
            ro = cm.keyframes[0].root_offset
            root_off = (ro[0] * s_h, ro[1] * s_h, ro[2] * s_h)
        else:
            pose_dict = resolve_pose(pose)

        # Calibrate primary hand fingers to exact hilt radius
        pose_dict.update(
            compute_fitted_hand_pose(analysis.grip_radius_m, side=primary_side, style=profile.grip_style)
        )
        if prep_offhand is not None and off_analysis is not None:
            off_prof = resolve_weapon_profile(off_type)
            pose_dict.update(
                compute_fitted_hand_pose(off_analysis.grip_radius_m, side=off_side, style=off_prof.grip_style)
            )

        world_mats, _ = compute_world_bone_matrices(skel, pose=pose_dict, root_offset=root_off)
        W_sock = compute_wrist_aligned_socket(
            skel,
            bone_name,
            world_mats,
            weapon_type=weapon_type,
            ulnar_deg=eff_ulnar,
            grip_radius_m=analysis.grip_radius_m,
        )

        quat_overrides: Optional[Dict[str, Tuple[float, float, float, float]]] = None
        if two_hand_ik and prep_offhand is None:
            used_two_hand_ik = True
            sec_h = np.array(
                [
                    analysis.secondary_grip_local[0],
                    analysis.secondary_grip_local[1],
                    analysis.secondary_grip_local[2],
                    1.0,
                ],
                dtype=np.float64,
            )
            target_palm_world = (W_sock @ sec_h)[:3]
            target_grip_axis = W_sock[:3, 1].copy()

            pose_dict.update(
                compute_fitted_hand_pose(analysis.grip_radius_m, side=off_side, style="power")
            )
            quat_overrides = solve_arm_ik_2bone(
                skel,
                world_mats,
                side=off_side,
                target_palm_world=target_palm_world,
                target_grip_axis_world=target_grip_axis,
                target_edge_axis_world=None,
                grip_radius_m=analysis.grip_radius_m,
                ik_weight=1.0,
            )
            # Analytically verify achieved offhand palm-pocket error in mm
            w_check, _ = compute_world_bone_matrices(
                skel,
                pose=pose_dict,
                root_offset=root_off,
                quat_overrides=quat_overrides,
            )
            L_off = _compute_hand_socket_local(
                skel,
                off_bone,
                weapon_type="katana",
                ulnar_deg=12.0,
                grip_radius_m=analysis.grip_radius_m,
                reverse_grip=False,
            )
            actual_palm = (w_check[off_bone_idx].astype(np.float64) @ np.array([*L_off[:3, 3], 1.0]))[:3]
            ik_error_mm = float(np.linalg.norm(actual_palm - target_palm_world)) * 1000.0
            world_mats = w_check

        out_scene = pose_scene(
            work,
            pose=pose_dict,
            use_dqs=True,
            root_offset=root_off,
            quat_overrides=quat_overrides,
        )
        if anti_penetration:
            b_base_w = (W_sock @ np.array([*analysis.blade_base_local, 1.0], dtype=np.float64))[:3]
            b_tip_w = (W_sock @ np.array([*analysis.blade_tip_local, 1.0], dtype=np.float64))[:3]
            h_end_w = (W_sock @ np.array([*analysis.secondary_grip_local, 1.0], dtype=np.float64))[:3]
            w_caps = build_weapon_capsules(b_base_w, b_tip_w, hilt_end_world=h_end_w)
            resolve_scene_penetration(
                out_scene,
                skel,
                world_mats,
                extra_capsules=w_caps,
                capsule_margin=0.004,
                clearance=0.004,
                relax_iters=5,
            )
        added_parts.extend(
            _append_weapon_parts(out_scene, prep_primary, W_sock, primary_bone_idx, part_prefix, bind_attach=False)
        )
        if prep_offhand is not None and off_analysis is not None:
            W_off = compute_wrist_aligned_socket(
                skel,
                off_bone,
                world_mats,
                weapon_type=off_type,
                grip_radius_m=off_analysis.grip_radius_m,
            )
            off_prefix = f"offhand_{part_prefix}" if not part_prefix.startswith("offhand_") else part_prefix
            added_parts.extend(
                _append_weapon_parts(out_scene, prep_offhand, W_off, off_bone_idx, off_prefix, bind_attach=False)
            )

    info: Dict[str, Any] = {
        "weapon_type": profile.name,
        "bone_name": bone_name,
        "ulnar_deg": float(eff_ulnar),
        "grip_radius_m": round(float(analysis.grip_radius_m), 5),
        "total_length": round(float(analysis.total_length), 4),
        "was_reoriented": bool(analysis.was_reoriented),
        "two_hand_ik": bool(used_two_hand_ik),
        "ik_error_mm": round(float(ik_error_mm), 4),
        "primary_grip_local": tuple(float(v) for v in analysis.primary_grip_local),
        "secondary_grip_local": tuple(float(v) for v in analysis.secondary_grip_local),
        "blade_base_local": tuple(float(v) for v in analysis.blade_base_local),
        "blade_tip_local": tuple(float(v) for v in analysis.blade_tip_local),
        "parts": added_parts,
    }
    return out_scene, info


# ============================================================================
# 5. Martial-Arts & Combat Animation Choreographer
# ============================================================================
@dataclass(frozen=True)
class CombatKeyframe:
    """Single pose-graph node in a looping martial-arts combat animation."""

    t_norm: float
    pose: Dict[str, Tuple[float, float, float]]
    root_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    easing: str = "ease_smooth"
    ik_weight: float = 0.0
    hand_r_style: Optional[str] = None
    hand_l_style: Optional[str] = None


@dataclass(frozen=True)
class CombatMoveSpec:
    """Definition of a signature looping martial-arts combat animation move."""

    name: str
    description: str
    default_duration: float
    default_two_hand: bool
    keyframes: Tuple[CombatKeyframe, ...]


def _apply_easing(u: float, kind: str) -> float:
    t = _clamp(float(u), 0.0, 1.0)
    k = (kind or "ease_smooth").strip().lower()
    if k == "linear":
        return t
    if k == "ease_in":
        return t * t * t
    if k == "ease_out":
        inv = 1.0 - t
        return 1.0 - inv * inv * inv
    if k == "ease_strike":
        # Explosive whip acceleration in first 35%, decisive snap into impact
        return 0.5 * (1.0 - math.cos(math.pi * (t ** 0.52)))
    if k == "hold":
        # Hit-stop lock: stays tight near impact pose before releasing smoothly
        return 0.14 * t + 0.86 * (t ** 4)
    # Default: smoothstep
    return t * t * (3.0 - 2.0 * t)


# Reusable anatomical stance pose templates (Euler XYZ degrees; +X=left, +Y=up, +Z=front)
_CHUDAN_READY: Dict[str, Tuple[float, float, float]] = {
    "pelvis":      (6.0, 14.0, 0.0),
    "spine":       (4.0, 6.0, 0.0),
    "chest":       (-2.0, 6.0, 0.0),
    "neck":        (2.0, -10.0, 0.0),
    "head":        (2.0, -14.0, 0.0),
    "shoulder_r":  (-4.0, 6.0, -4.0),
    "upper_arm_r": (-44.0, 10.0, 18.0),
    "forearm_r":   (-44.0, 10.0, 12.0),
    "hand_r":      (-10.0, -6.0, -8.0),
    "shoulder_l":  (-4.0, -6.0, 4.0),
    "upper_arm_l": (-38.0, -12.0, -14.0),
    "forearm_l":   (-48.0, -10.0, -10.0),
    "hand_l":      (-8.0, 6.0, 8.0),
    "thigh_l":     (-22.0, 8.0, 8.0),
    "shin_l":      (28.0, 0.0, -2.0),
    "foot_l":      (-6.0, 0.0, 0.0),
    "thigh_r":     (16.0, -10.0, -8.0),
    "shin_r":      (18.0, 0.0, 2.0),
    "foot_r":      (-14.0, 0.0, 0.0),
    "cape_root":   (8.0, -6.0, 0.0),
}

_CHUDAN_BREATHE_UP: Dict[str, Tuple[float, float, float]] = {
    **_CHUDAN_READY,
    "pelvis":      (5.0, 16.0, 1.0),
    "spine":       (2.5, 7.0, 0.0),
    "chest":       (-4.5, 7.0, 0.0),
    "neck":        (3.0, -11.0, 0.0),
    "head":        (1.0, -15.0, 1.5),
    "shoulder_r":  (-6.0, 6.0, -6.0),
    "upper_arm_r": (-48.0, 10.0, 18.0),
    "forearm_r":   (-46.0, 10.0, 12.0),
    "hand_r":      (-12.0, -6.0, -8.0),
    "cape_root":   (11.0, -4.0, 2.0),
}

_CHUDAN_BREATHE_LOW: Dict[str, Tuple[float, float, float]] = {
    **_CHUDAN_READY,
    "pelvis":      (8.0, 12.0, -1.0),
    "spine":       (5.5, 5.0, 0.0),
    "chest":       (-1.0, 5.0, 0.0),
    "neck":        (1.5, -9.0, 0.0),
    "head":        (2.5, -13.0, -1.5),
    "upper_arm_r": (-40.0, 10.0, 18.0),
    "forearm_r":   (-42.0, 10.0, 12.0),
    "hand_r":      (-8.0, -6.0, -8.0),
    "cape_root":   (6.0, -8.0, -2.0),
}

_JODAN_OVERHEAD: Dict[str, Tuple[float, float, float]] = {
    "pelvis":      (-2.0, 8.0, 0.0),
    "spine":       (-5.0, 4.0, 0.0),
    "chest":       (-8.0, 4.0, 0.0),
    "neck":        (5.0, -6.0, 0.0),
    "head":        (6.0, -8.0, 0.0),
    "shoulder_r":  (-12.0, 10.0, -10.0),
    "upper_arm_r": (-108.0, 14.0, 26.0),
    "forearm_r":   (-72.0, 12.0, 14.0),
    "hand_r":      (-18.0, -4.0, -6.0),
    "shoulder_l":  (-12.0, -10.0, 10.0),
    "upper_arm_l": (-104.0, -14.0, -24.0),
    "forearm_l":   (-74.0, -12.0, -14.0),
    "hand_l":      (-16.0, 4.0, 6.0),
    "thigh_l":     (-18.0, 8.0, 9.0),
    "shin_l":      (22.0, 0.0, -2.0),
    "foot_l":      (-4.0, 0.0, 0.0),
    "thigh_r":     (18.0, -10.0, -9.0),
    "shin_r":      (16.0, 0.0, 2.0),
    "foot_r":      (-12.0, 0.0, 0.0),
    "cape_root":   (18.0, 0.0, 0.0),
}

_KESA_WINDUP: Dict[str, Tuple[float, float, float]] = {
    "pelvis":      (2.0, -16.0, -2.0),
    "spine":       (-2.0, -12.0, 2.0),
    "chest":       (-6.0, -14.0, 2.0),
    "neck":        (4.0, 18.0, 0.0),
    "head":        (4.0, 22.0, -2.0),
    "shoulder_r":  (-10.0, 12.0, -8.0),
    "upper_arm_r": (-102.0, 12.0, 28.0),
    "forearm_r":   (-78.0, 12.0, 18.0),
    "hand_r":      (-22.0, 6.0, -10.0),
    "shoulder_l":  (-8.0, -10.0, 8.0),
    "upper_arm_l": (-96.0, -16.0, -22.0),
    "forearm_l":   (-70.0, -10.0, -12.0),
    "hand_l":      (-12.0, 8.0, 8.0),
    "thigh_l":     (-16.0, 10.0, 9.0),
    "shin_l":      (24.0, 0.0, -2.0),
    "foot_l":      (-6.0, 0.0, 0.0),
    "thigh_r":     (20.0, -12.0, -9.0),
    "shin_r":      (24.0, 0.0, 2.0),
    "foot_r":      (-14.0, 0.0, 0.0),
    "cape_root":   (16.0, 18.0, -4.0),
}

_KESA_IMPACT: Dict[str, Tuple[float, float, float]] = {
    "pelvis":      (14.0, 28.0, 2.0),
    "spine":       (10.0, 14.0, -2.0),
    "chest":       (8.0, 16.0, -2.0),
    "neck":        (-6.0, -24.0, 0.0),
    "head":        (-4.0, -30.0, 2.0),
    "shoulder_r":  (4.0, 14.0, 6.0),
    "upper_arm_r": (-32.0, 16.0, 28.0),
    "forearm_r":   (-22.0, 10.0, 14.0),
    "hand_r":      (24.0, -10.0, -10.0),
    "shoulder_l":  (2.0, -8.0, -4.0),
    "upper_arm_l": (-26.0, -10.0, -8.0),
    "forearm_l":   (-34.0, -6.0, -6.0),
    "hand_l":      (12.0, 6.0, 8.0),
    "thigh_l":     (-34.0, 8.0, 10.0),
    "shin_l":      (42.0, 0.0, -2.0),
    "foot_l":      (-8.0, 0.0, 0.0),
    "thigh_r":     (22.0, -14.0, -10.0),
    "shin_r":      (26.0, 0.0, 2.0),
    "foot_r":      (-18.0, 0.0, 0.0),
    "cape_root":   (24.0, -24.0, 8.0),
}

_KESA_HOLD: Dict[str, Tuple[float, float, float]] = {
    **_KESA_IMPACT,
    "chest":       (9.0, 18.0, -2.0),
    "upper_arm_r": (-30.0, 17.0, 30.0),
    "hand_r":      (27.0, -11.0, -10.0),
    "cape_root":   (28.0, -28.0, 10.0),
}

_GYAKU_CHAMBER: Dict[str, Tuple[float, float, float]] = {
    "pelvis":      (12.0, 32.0, 2.0),
    "spine":       (8.0, 16.0, -2.0),
    "chest":       (4.0, 16.0, -2.0),
    "neck":        (-4.0, -26.0, 0.0),
    "head":        (-2.0, -34.0, 2.0),
    "shoulder_r":  (6.0, 14.0, 8.0),
    "upper_arm_r": (-20.0, 24.0, 34.0),
    "forearm_r":   (-46.0, 16.0, 18.0),
    "hand_r":      (16.0, 18.0, 14.0),
    "shoulder_l":  (2.0, -8.0, -4.0),
    "upper_arm_l": (-16.0, -8.0, 6.0),
    "forearm_l":   (-44.0, -8.0, -8.0),
    "hand_l":      (10.0, 6.0, 8.0),
    "thigh_l":     (-30.0, 8.0, 10.0),
    "shin_l":      (38.0, 0.0, -2.0),
    "foot_l":      (-8.0, 0.0, 0.0),
    "thigh_r":     (20.0, -12.0, -10.0),
    "shin_r":      (22.0, 0.0, 2.0),
    "foot_r":      (-16.0, 0.0, 0.0),
    "cape_root":   (20.0, -26.0, 6.0),
}

_GYAKU_RISING: Dict[str, Tuple[float, float, float]] = {
    "pelvis":      (-4.0, -22.0, -3.0),
    "spine":       (-6.0, -14.0, 2.0),
    "chest":       (-8.0, -16.0, 3.0),
    "neck":        (4.0, 22.0, 0.0),
    "head":        (4.0, 28.0, -2.0),
    "shoulder_r":  (-10.0, -8.0, -14.0),
    "upper_arm_r": (-102.0, -16.0, -24.0),
    "forearm_r":   (-28.0, -10.0, 10.0),
    "hand_r":      (-24.0, 12.0, -16.0),
    "shoulder_l":  (4.0, -8.0, 8.0),
    "upper_arm_l": (16.0, -14.0, 28.0),
    "forearm_l":   (-34.0, -8.0, 6.0),
    "hand_l":      (8.0, 6.0, 12.0),
    "thigh_l":     (-18.0, 8.0, 10.0),
    "shin_l":      (22.0, 0.0, -2.0),
    "foot_l":      (-4.0, 0.0, 0.0),
    "thigh_r":     (18.0, -12.0, -10.0),
    "shin_r":      (20.0, 0.0, 2.0),
    "foot_r":      (-14.0, 0.0, 0.0),
    "cape_root":   (24.0, 26.0, -8.0),
}

_FLOURISH_SPIN: Dict[str, Tuple[float, float, float]] = {
    "pelvis":      (4.0, -6.0, 0.0),
    "spine":       (2.0, -4.0, 0.0),
    "chest":       (-4.0, -4.0, 0.0),
    "neck":        (2.0, 6.0, 0.0),
    "head":        (2.0, 8.0, 0.0),
    "shoulder_r":  (-6.0, 4.0, -10.0),
    "upper_arm_r": (-68.0, 16.0, -14.0),
    "forearm_r":   (-46.0, 22.0, 10.0),
    "hand_r":      (14.0, -26.0, -22.0),
    "shoulder_l":  (0.0, -6.0, 6.0),
    "upper_arm_l": (-22.0, -10.0, 14.0),
    "forearm_l":   (-46.0, -10.0, -8.0),
    "hand_l":      (4.0, 8.0, 10.0),
    "thigh_l":     (-20.0, 8.0, 8.0),
    "shin_l":      (26.0, 0.0, -2.0),
    "foot_l":      (-6.0, 0.0, 0.0),
    "thigh_r":     (16.0, -10.0, -8.0),
    "shin_r":      (18.0, 0.0, 2.0),
    "foot_r":      (-14.0, 0.0, 0.0),
    "cape_root":   (14.0, 10.0, -4.0),
}

# Iaido quickdraw poses
_IAI_COILED: Dict[str, Tuple[float, float, float]] = {
    "pelvis":      (18.0, 28.0, 0.0),
    "spine":       (12.0, 12.0, 0.0),
    "chest":       (8.0, 12.0, 0.0),
    "neck":        (-8.0, -22.0, 0.0),
    "head":        (-6.0, -28.0, 0.0),
    "shoulder_r":  (6.0, 16.0, 8.0),
    "upper_arm_r": (-18.0, 24.0, 34.0),
    "forearm_r":   (-68.0, 22.0, 18.0),
    "hand_r":      (10.0, 14.0, 12.0),
    "shoulder_l":  (4.0, -6.0, -2.0),
    "upper_arm_l": (12.0, 12.0, 10.0),
    "forearm_l":   (-58.0, 14.0, -16.0),
    "hand_l":      (6.0, -10.0, -8.0),
    "thigh_l":     (-42.0, 10.0, 12.0),
    "shin_l":      (58.0, 0.0, -4.0),
    "foot_l":      (-14.0, 0.0, 0.0),
    "thigh_r":     (22.0, -14.0, -12.0),
    "shin_r":      (42.0, 0.0, 4.0),
    "foot_r":      (-24.0, 0.0, 0.0),
    "cape_root":   (12.0, -16.0, 0.0),
}

_IAI_FLASH_CUT: Dict[str, Tuple[float, float, float]] = {
    "pelvis":      (10.0, -34.0, -2.0),
    "spine":       (8.0, -18.0, 2.0),
    "chest":       (4.0, -22.0, 2.0),
    "neck":        (-4.0, 32.0, 0.0),
    "head":        (-4.0, 38.0, -2.0),
    "shoulder_r":  (-8.0, -14.0, -12.0),
    "upper_arm_r": (-76.0, -28.0, -46.0),
    "forearm_r":   (-14.0, -18.0, 6.0),
    "hand_r":      (18.0, -24.0, -28.0),
    "shoulder_l":  (4.0, 10.0, 10.0),
    "upper_arm_l": (28.0, -16.0, 32.0),
    "forearm_l":   (-42.0, -10.0, 8.0),
    "hand_l":      (10.0, 10.0, 12.0),
    "thigh_l":     (-30.0, 12.0, 12.0),
    "shin_l":      (38.0, 0.0, -4.0),
    "foot_l":      (-8.0, 0.0, 0.0),
    "thigh_r":     (28.0, -16.0, -12.0),
    "shin_r":      (28.0, 0.0, 4.0),
    "foot_r":      (-20.0, 0.0, 0.0),
    "cape_root":   (32.0, 36.0, -10.0),
}

_IAI_CHIBURI: Dict[str, Tuple[float, float, float]] = {
    "pelvis":      (4.0, -14.0, 0.0),
    "spine":       (2.0, -8.0, 0.0),
    "chest":       (-4.0, -8.0, 0.0),
    "neck":        (2.0, 14.0, 0.0),
    "head":        (2.0, 16.0, -2.0),
    "shoulder_r":  (-4.0, -6.0, -8.0),
    "upper_arm_r": (-34.0, -18.0, -38.0),
    "forearm_r":   (-18.0, -10.0, 4.0),
    "hand_r":      (34.0, -12.0, -18.0),
    "shoulder_l":  (2.0, 4.0, 4.0),
    "upper_arm_l": (12.0, 6.0, 14.0),
    "forearm_l":   (-48.0, 10.0, -10.0),
    "hand_l":      (6.0, -6.0, -6.0),
    "thigh_l":     (-18.0, 8.0, 8.0),
    "shin_l":      (22.0, 0.0, -2.0),
    "foot_l":      (-4.0, 0.0, 0.0),
    "thigh_r":     (14.0, -10.0, -8.0),
    "shin_r":      (16.0, 0.0, 2.0),
    "foot_r":      (-12.0, 0.0, 0.0),
    "cape_root":   (14.0, 12.0, -4.0),
}

# Overhead cleave impact
_OVERHEAD_CLEAVE_IMPACT: Dict[str, Tuple[float, float, float]] = {
    "pelvis":      (16.0, 12.0, 0.0),
    "spine":       (12.0, 6.0, 0.0),
    "chest":       (10.0, 6.0, 0.0),
    "neck":        (-8.0, -10.0, 0.0),
    "head":        (-6.0, -12.0, 0.0),
    "shoulder_r":  (6.0, 10.0, 4.0),
    "upper_arm_r": (-26.0, 8.0, 20.0),
    "forearm_r":   (-20.0, 8.0, 10.0),
    "hand_r":      (32.0, -4.0, -6.0),
    "shoulder_l":  (6.0, -10.0, -4.0),
    "upper_arm_l": (-24.0, -8.0, -14.0),
    "forearm_l":   (-24.0, -8.0, -10.0),
    "hand_l":      (24.0, 4.0, 6.0),
    "thigh_l":     (-36.0, 8.0, 10.0),
    "shin_l":      (48.0, 0.0, -2.0),
    "foot_l":      (-10.0, 0.0, 0.0),
    "thigh_r":     (26.0, -12.0, -10.0),
    "shin_r":      (28.0, 0.0, 2.0),
    "foot_r":      (-20.0, 0.0, 0.0),
    "cape_root":   (28.0, -8.0, 0.0),
}

# Valkyrie fencing thrust poses
_FENCING_ENGARDE: Dict[str, Tuple[float, float, float]] = {
    "pelvis":      (6.0, 42.0, 0.0),
    "spine":       (4.0, 16.0, -2.0),
    "chest":       (-2.0, 16.0, 2.0),
    "neck":        (2.0, -32.0, 0.0),
    "head":        (2.0, -40.0, 0.0),
    "shoulder_r":  (-4.0, -10.0, -10.0),
    "upper_arm_r": (-32.0, -24.0, -42.0),
    "forearm_r":   (-66.0, 18.0, 16.0),
    "hand_r":      (-14.0, -16.0, -16.0),
    "shoulder_l":  (-4.0, -6.0, 12.0),
    "upper_arm_l": (22.0, -18.0, 56.0),
    "forearm_l":   (-64.0, -14.0, 16.0),
    "hand_l":      (14.0, 10.0, 16.0),
    "thigh_l":     (-24.0, 12.0, 14.0),
    "shin_l":      (34.0, 0.0, -4.0),
    "foot_l":      (-8.0, 0.0, 0.0),
    "thigh_r":     (18.0, -14.0, -14.0),
    "shin_r":      (24.0, 0.0, 4.0),
    "foot_r":      (-14.0, 0.0, 0.0),
    "cape_root":   (12.0, -18.0, 4.0),
}

_FENCING_COIL: Dict[str, Tuple[float, float, float]] = {
    **_FENCING_ENGARDE,
    "pelvis":      (10.0, 48.0, 0.0),
    "upper_arm_r": (-18.0, -28.0, -36.0),
    "forearm_r":   (-86.0, 22.0, 20.0),
    "hand_r":      (-18.0, -18.0, -14.0),
    "thigh_l":     (-32.0, 12.0, 16.0),
    "shin_l":      (46.0, 0.0, -4.0),
    "thigh_r":     (22.0, -14.0, -16.0),
    "shin_r":      (34.0, 0.0, 4.0),
    "cape_root":   (10.0, -22.0, 4.0),
}

_FENCING_LUNGE: Dict[str, Tuple[float, float, float]] = {
    "pelvis":      (12.0, 32.0, -2.0),
    "spine":       (10.0, 12.0, 0.0),
    "chest":       (8.0, 10.0, 2.0),
    "neck":        (-6.0, -24.0, 0.0),
    "head":        (-4.0, -28.0, 0.0),
    "shoulder_r":  (-8.0, 14.0, -8.0),
    "upper_arm_r": (-86.0, -8.0, -14.0),
    "forearm_r":   (-8.0, 0.0, 4.0),
    "hand_r":      (58.0, -6.0, -12.0),
    "shoulder_l":  (6.0, -12.0, 10.0),
    "upper_arm_l": (44.0, -18.0, 42.0),
    "forearm_l":   (-16.0, -8.0, 8.0),
    "hand_l":      (14.0, 8.0, 14.0),
    "thigh_l":     (-20.0, 10.0, 14.0),
    "shin_l":      (18.0, 0.0, -4.0),
    "foot_l":      (-6.0, 0.0, 0.0),
    "thigh_r":     (-42.0, -12.0, -12.0),
    "shin_r":      (54.0, 0.0, 4.0),
    "foot_r":      (-14.0, 0.0, 0.0),
    "cape_root":   (30.0, -20.0, 8.0),
}

# Guard parry & riposte poses
_PARRY_HIGH: Dict[str, Tuple[float, float, float]] = {
    "pelvis":      (6.0, 22.0, -2.0),
    "spine":       (2.0, 10.0, 2.0),
    "chest":       (-4.0, 10.0, 2.0),
    "neck":        (2.0, -18.0, 0.0),
    "head":        (2.0, -22.0, -2.0),
    "shoulder_r":  (-10.0, 10.0, -8.0),
    "upper_arm_r": (-106.0, 16.0, 28.0),
    "forearm_r":   (-56.0, 20.0, 18.0),
    "hand_r":      (-12.0, -24.0, -26.0),
    "shoulder_l":  (-2.0, -6.0, 6.0),
    "upper_arm_l": (-34.0, -14.0, 14.0),
    "forearm_l":   (-62.0, -12.0, -12.0),
    "hand_l":      (8.0, 10.0, 12.0),
    "thigh_l":     (-24.0, 8.0, 10.0),
    "shin_l":      (32.0, 0.0, -2.0),
    "foot_l":      (-8.0, 0.0, 0.0),
    "thigh_r":     (18.0, -12.0, -10.0),
    "shin_r":      (24.0, 0.0, 2.0),
    "foot_r":      (-14.0, 0.0, 0.0),
    "cape_root":   (14.0, -12.0, 4.0),
}

_PARRY_ABSORB: Dict[str, Tuple[float, float, float]] = {
    **_PARRY_HIGH,
    "pelvis":      (10.0, 26.0, -3.0),
    "chest":       (-2.0, 14.0, 3.0),
    "upper_arm_r": (-98.0, 20.0, 32.0),
    "forearm_r":   (-64.0, 22.0, 22.0),
    "thigh_l":     (-30.0, 8.0, 12.0),
    "shin_l":      (40.0, 0.0, -2.0),
    "cape_root":   (18.0, -16.0, 6.0),
}

_RIPOSTE_SLASH: Dict[str, Tuple[float, float, float]] = {
    "pelvis":      (12.0, -26.0, 2.0),
    "spine":       (8.0, -16.0, -2.0),
    "chest":       (6.0, -18.0, -2.0),
    "neck":        (-4.0, 24.0, 0.0),
    "head":        (-2.0, 30.0, 2.0),
    "shoulder_r":  (-4.0, -12.0, -12.0),
    "upper_arm_r": (-52.0, -20.0, -38.0),
    "forearm_r":   (-18.0, -14.0, 8.0),
    "hand_r":      (24.0, -18.0, -20.0),
    "shoulder_l":  (4.0, 8.0, 10.0),
    "upper_arm_l": (26.0, -14.0, 30.0),
    "forearm_l":   (-42.0, -10.0, 8.0),
    "hand_l":      (10.0, 8.0, 12.0),
    "thigh_l":     (-28.0, 10.0, 10.0),
    "shin_l":      (34.0, 0.0, -2.0),
    "foot_l":      (-6.0, 0.0, 0.0),
    "thigh_r":     (22.0, -14.0, -10.0),
    "shin_r":      (24.0, 0.0, 2.0),
    "foot_r":      (-18.0, 0.0, 0.0),
    "cape_root":   (28.0, 28.0, -8.0),
}

# Dual blade dance poses
_DUAL_READY: Dict[str, Tuple[float, float, float]] = {
    "pelvis":      (8.0, 16.0, 0.0),
    "spine":       (5.0, 6.0, 0.0),
    "chest":       (-2.0, 6.0, 0.0),
    "neck":        (2.0, -12.0, 0.0),
    "head":        (2.0, -14.0, 0.0),
    "shoulder_r":  (-4.0, 6.0, -8.0),
    "upper_arm_r": (-44.0, -8.0, -24.0),
    "forearm_r":   (-48.0, 10.0, 12.0),
    "hand_r":      (-12.0, -14.0, -18.0),
    "shoulder_l":  (-4.0, -6.0, 8.0),
    "upper_arm_l": (-52.0, 10.0, 28.0),
    "forearm_l":   (-42.0, -10.0, -12.0),
    "hand_l":      (-10.0, 14.0, 18.0),
    "thigh_l":     (-24.0, 10.0, 10.0),
    "shin_l":      (32.0, 0.0, -2.0),
    "foot_l":      (-8.0, 0.0, 0.0),
    "thigh_r":     (16.0, -12.0, -10.0),
    "shin_r":      (22.0, 0.0, 2.0),
    "foot_r":      (-14.0, 0.0, 0.0),
    "cape_root":   (10.0, -8.0, 0.0),
}

_DUAL_OPEN_WINDUP: Dict[str, Tuple[float, float, float]] = {
    "pelvis":      (4.0, 4.0, 0.0),
    "spine":       (-4.0, 0.0, 0.0),
    "chest":       (-10.0, 0.0, 0.0),
    "neck":        (6.0, 0.0, 0.0),
    "head":        (4.0, 0.0, 0.0),
    "shoulder_r":  (-8.0, -14.0, -14.0),
    "upper_arm_r": (-34.0, -24.0, -64.0),
    "forearm_r":   (-28.0, -12.0, 6.0),
    "hand_r":      (-16.0, -10.0, -16.0),
    "shoulder_l":  (-8.0, 14.0, 14.0),
    "upper_arm_l": (-34.0, 24.0, 64.0),
    "forearm_l":   (-28.0, 12.0, -6.0),
    "hand_l":      (-16.0, 10.0, 16.0),
    "thigh_l":     (-20.0, 10.0, 12.0),
    "shin_l":      (28.0, 0.0, -2.0),
    "foot_l":      (-6.0, 0.0, 0.0),
    "thigh_r":     (18.0, -12.0, -12.0),
    "shin_r":      (24.0, 0.0, 2.0),
    "foot_r":      (-14.0, 0.0, 0.0),
    "cape_root":   (20.0, 0.0, 0.0),
}

_DUAL_X_SLASH: Dict[str, Tuple[float, float, float]] = {
    "pelvis":      (16.0, 0.0, 0.0),
    "spine":       (12.0, 0.0, 0.0),
    "chest":       (10.0, 0.0, 0.0),
    "neck":        (-8.0, 0.0, 0.0),
    "head":        (-6.0, 0.0, 0.0),
    "shoulder_r":  (6.0, 18.0, 8.0),
    "upper_arm_r": (-52.0, 18.0, 34.0),
    "forearm_r":   (-34.0, 14.0, 18.0),
    "hand_r":      (22.0, -14.0, -18.0),
    "shoulder_l":  (6.0, -18.0, -8.0),
    "upper_arm_l": (-46.0, -18.0, -34.0),
    "forearm_l":   (-38.0, -14.0, -18.0),
    "hand_l":      (22.0, 14.0, 18.0),
    "thigh_l":     (-34.0, 10.0, 12.0),
    "shin_l":      (46.0, 0.0, -2.0),
    "foot_l":      (-10.0, 0.0, 0.0),
    "thigh_r":     (22.0, -12.0, -12.0),
    "shin_r":      (32.0, 0.0, 2.0),
    "foot_r":      (-18.0, 0.0, 0.0),
    "cape_root":   (28.0, 0.0, 0.0),
}

_DUAL_TWIN_RIP: Dict[str, Tuple[float, float, float]] = {
    "pelvis":      (2.0, -28.0, -3.0),
    "spine":       (-2.0, -16.0, 2.0),
    "chest":       (-8.0, -18.0, 3.0),
    "neck":        (4.0, 26.0, 0.0),
    "head":        (4.0, 32.0, -2.0),
    "shoulder_r":  (-10.0, -14.0, -16.0),
    "upper_arm_r": (-86.0, -22.0, -56.0),
    "forearm_r":   (-22.0, -10.0, 8.0),
    "hand_r":      (-18.0, -16.0, -18.0),
    "shoulder_l":  (-6.0, 12.0, 14.0),
    "upper_arm_l": (-24.0, 18.0, 58.0),
    "forearm_l":   (-24.0, 10.0, -8.0),
    "hand_l":      (16.0, 16.0, 18.0),
    "thigh_l":     (-20.0, 10.0, 12.0),
    "shin_l":      (26.0, 0.0, -2.0),
    "foot_l":      (-6.0, 0.0, 0.0),
    "thigh_r":     (20.0, -14.0, -12.0),
    "shin_r":      (22.0, 0.0, 2.0),
    "foot_r":      (-14.0, 0.0, 0.0),
    "cape_root":   (30.0, 34.0, -10.0),
}

_DUAL_FLURRY_ALT: Dict[str, Tuple[float, float, float]] = {
    "pelvis":      (10.0, 24.0, 2.0),
    "spine":       (6.0, 14.0, -2.0),
    "chest":       (2.0, 14.0, -2.0),
    "neck":        (-4.0, -22.0, 0.0),
    "head":        (-2.0, -28.0, 2.0),
    "shoulder_r":  (-8.0, 10.0, -10.0),
    "upper_arm_r": (-98.0, 12.0, 14.0),
    "forearm_r":   (-34.0, 10.0, 12.0),
    "hand_r":      (-18.0, -12.0, -14.0),
    "shoulder_l":  (4.0, -14.0, -6.0),
    "upper_arm_l": (-32.0, -18.0, -28.0),
    "forearm_l":   (-26.0, -14.0, -14.0),
    "hand_l":      (24.0, 14.0, 18.0),
    "thigh_l":     (-30.0, 10.0, 10.0),
    "shin_l":      (38.0, 0.0, -2.0),
    "foot_l":      (-8.0, 0.0, 0.0),
    "thigh_r":     (20.0, -12.0, -10.0),
    "shin_r":      (26.0, 0.0, 2.0),
    "foot_r":      (-16.0, 0.0, 0.0),
    "cape_root":   (24.0, -26.0, 8.0),
}


COMBAT_MOVES: Dict[str, CombatMoveSpec] = {
    "combat_idle_stance": CombatMoveSpec(
        name="combat_idle_stance",
        description="Looping 2-handed Chudan-no-Kamae martial-arts ready breathing stance.",
        default_duration=2.8,
        default_two_hand=True,
        keyframes=(
            CombatKeyframe(0.00, _CHUDAN_READY,       (0.0, -0.025, 0.00), "ease_smooth", ik_weight=1.0),
            CombatKeyframe(0.35, _CHUDAN_BREATHE_UP,  (0.0, -0.014, 0.01), "ease_smooth", ik_weight=1.0),
            CombatKeyframe(0.70, _CHUDAN_BREATHE_LOW, (0.0, -0.034, -0.005), "ease_smooth", ik_weight=1.0),
            CombatKeyframe(1.00, _CHUDAN_READY,       (0.0, -0.025, 0.00), "ease_smooth", ik_weight=1.0),
        ),
    ),
    "katana_slash_combo": CombatMoveSpec(
        name="katana_slash_combo",
        description="3-hit Samurai/Valkyrie combo: Chudan -> Windup -> 2-Hand Kesa-Giri w/ hit-stop -> Rising Gyaku-Kesa -> Flourish & Zanshin.",
        default_duration=3.2,
        default_two_hand=True,
        keyframes=(
            CombatKeyframe(0.00, _CHUDAN_READY,  (0.0, -0.025, 0.00), "ease_in",     ik_weight=1.0),
            CombatKeyframe(0.15, _KESA_WINDUP,   (0.0, -0.010, -0.03), "ease_strike", ik_weight=1.0),
            CombatKeyframe(0.28, _KESA_IMPACT,   (0.0, -0.065, 0.11), "hold",        ik_weight=1.0),
            CombatKeyframe(0.36, _KESA_HOLD,     (0.0, -0.068, 0.12), "ease_smooth", ik_weight=1.0),
            CombatKeyframe(0.50, _GYAKU_CHAMBER, (0.0, -0.058, 0.08), "ease_strike", ik_weight=0.85),
            CombatKeyframe(0.63, _GYAKU_RISING,  (0.0, -0.015, 0.04), "hold",        ik_weight=0.0, hand_l_style="spell_cast"),
            CombatKeyframe(0.71, _GYAKU_RISING,  (0.0, -0.018, 0.04), "ease_out",    ik_weight=0.0, hand_l_style="spell_cast"),
            CombatKeyframe(0.84, _FLOURISH_SPIN, (0.0, -0.022, 0.02), "ease_smooth", ik_weight=0.25, hand_l_style="relaxed"),
            CombatKeyframe(1.00, _CHUDAN_READY,  (0.0, -0.025, 0.00), "ease_smooth", ik_weight=1.0),
        ),
    ),
    "iaido_quickdraw": CombatMoveSpec(
        name="iaido_quickdraw",
        description="Coiled low Iaijutsu waist draw -> explosive horizontal flash-cut w/ torso whip & hit-stop -> Chiburi flick -> guard.",
        default_duration=2.6,
        default_two_hand=False,
        keyframes=(
            CombatKeyframe(0.00, _IAI_COILED,    (0.0, -0.085, -0.01), "ease_in",     ik_weight=0.0, hand_l_style="fist"),
            CombatKeyframe(0.20, _IAI_COILED,    (0.0, -0.100, -0.03), "ease_strike", ik_weight=0.0, hand_l_style="fist"),
            CombatKeyframe(0.34, _IAI_FLASH_CUT, (0.0, -0.055, 0.14),  "hold",        ik_weight=0.0, hand_l_style="spell_cast"),
            CombatKeyframe(0.48, _IAI_FLASH_CUT, (0.0, -0.058, 0.14),  "ease_out",    ik_weight=0.0, hand_l_style="spell_cast"),
            CombatKeyframe(0.66, _IAI_CHIBURI,   (0.0, -0.020, 0.06),  "ease_smooth", ik_weight=0.0, hand_l_style="relaxed"),
            CombatKeyframe(0.84, _CHUDAN_READY,  (0.0, -0.030, 0.02),  "ease_smooth", ik_weight=0.0, hand_l_style="relaxed"),
            CombatKeyframe(1.00, _IAI_COILED,    (0.0, -0.085, -0.01), "ease_smooth", ik_weight=0.0, hand_l_style="fist"),
        ),
    ),
    "overhead_cleave": CombatMoveSpec(
        name="overhead_cleave",
        description="2-handed Jodan-no-Kamae high overhead raise -> forward lunge heavy downward cleave w/ impact hit-stop -> recovery.",
        default_duration=2.6,
        default_two_hand=True,
        keyframes=(
            CombatKeyframe(0.00, _CHUDAN_READY,           (0.0, -0.025, 0.00), "ease_in",     ik_weight=1.0),
            CombatKeyframe(0.28, _JODAN_OVERHEAD,         (0.0,  0.020, -0.04), "ease_strike", ik_weight=1.0),
            CombatKeyframe(0.44, _OVERHEAD_CLEAVE_IMPACT, (0.0, -0.080, 0.14), "hold",        ik_weight=1.0),
            CombatKeyframe(0.60, _OVERHEAD_CLEAVE_IMPACT, (0.0, -0.084, 0.15), "ease_smooth", ik_weight=1.0),
            CombatKeyframe(0.82, _CHUDAN_BREATHE_UP,      (0.0, -0.018, 0.04), "ease_smooth", ik_weight=1.0),
            CombatKeyframe(1.00, _CHUDAN_READY,           (0.0, -0.025, 0.00), "ease_smooth", ik_weight=1.0),
        ),
    ),
    "valkyrie_thrust": CombatMoveSpec(
        name="valkyrie_thrust",
        description="Coiled fencing stance -> straight forearm-aligned piercing lunge -> parry recoil & recovery.",
        default_duration=2.4,
        default_two_hand=False,
        keyframes=(
            CombatKeyframe(0.00, _FENCING_ENGARDE, (0.0, -0.035, 0.00),  "ease_in",     ik_weight=0.0, hand_r_style="fencing", hand_l_style="spell_cast"),
            CombatKeyframe(0.24, _FENCING_COIL,    (0.0, -0.060, -0.05), "ease_strike", ik_weight=0.0, hand_r_style="fencing", hand_l_style="spell_cast"),
            CombatKeyframe(0.40, _FENCING_LUNGE,   (0.0, -0.075, 0.18),  "hold",        ik_weight=0.0, hand_r_style="fencing", hand_l_style="open"),
            CombatKeyframe(0.56, _FENCING_LUNGE,   (0.0, -0.078, 0.18),  "ease_out",    ik_weight=0.0, hand_r_style="fencing", hand_l_style="open"),
            CombatKeyframe(0.76, _PARRY_HIGH,      (0.0, -0.030, 0.04),  "ease_smooth", ik_weight=0.0, hand_r_style="fencing", hand_l_style="spell_cast"),
            CombatKeyframe(1.00, _FENCING_ENGARDE, (0.0, -0.035, 0.00),  "ease_smooth", ik_weight=0.0, hand_r_style="fencing", hand_l_style="spell_cast"),
        ),
    ),
    "guard_parry_riposte": CombatMoveSpec(
        name="guard_parry_riposte",
        description="Angled high parry block -> recoil absorb -> lightning diagonal counter-slash -> guard.",
        default_duration=2.6,
        default_two_hand=False,
        keyframes=(
            CombatKeyframe(0.00, _CHUDAN_READY,  (0.0, -0.025, 0.00),  "ease_out",    ik_weight=0.0, hand_l_style="spell_cast"),
            CombatKeyframe(0.18, _PARRY_HIGH,    (0.0, -0.035, -0.02), "hold",        ik_weight=0.0, hand_l_style="fist"),
            CombatKeyframe(0.32, _PARRY_ABSORB,  (0.0, -0.055, -0.04), "ease_strike", ik_weight=0.0, hand_l_style="fist"),
            CombatKeyframe(0.48, _RIPOSTE_SLASH, (0.0, -0.048, 0.12),  "hold",        ik_weight=0.0, hand_l_style="spell_cast"),
            CombatKeyframe(0.64, _RIPOSTE_SLASH, (0.0, -0.050, 0.12),  "ease_smooth", ik_weight=0.0, hand_l_style="spell_cast"),
            CombatKeyframe(0.84, _FLOURISH_SPIN, (0.0, -0.025, 0.03),  "ease_smooth", ik_weight=0.0, hand_l_style="relaxed"),
            CombatKeyframe(1.00, _CHUDAN_READY,  (0.0, -0.025, 0.00),  "ease_smooth", ik_weight=0.0, hand_l_style="spell_cast"),
        ),
    ),
    "dual_blade_dance": CombatMoveSpec(
        name="dual_blade_dance",
        description="Dual-wield crisscross X-slash flurry, twin outward rip-spin, and alternating high/low strikes for hand_r + hand_l.",
        default_duration=3.0,
        default_two_hand=False,
        keyframes=(
            CombatKeyframe(0.00, _DUAL_READY,       (0.0, -0.035, 0.00),  "ease_in",     ik_weight=0.0, hand_r_style="power", hand_l_style="power"),
            CombatKeyframe(0.16, _DUAL_OPEN_WINDUP, (0.0, -0.015, -0.04), "ease_strike", ik_weight=0.0, hand_r_style="power", hand_l_style="power"),
            CombatKeyframe(0.30, _DUAL_X_SLASH,     (0.0, -0.072, 0.10),  "hold",        ik_weight=0.0, hand_r_style="power", hand_l_style="power"),
            CombatKeyframe(0.40, _DUAL_X_SLASH,     (0.0, -0.074, 0.10),  "ease_strike", ik_weight=0.0, hand_r_style="power", hand_l_style="power"),
            CombatKeyframe(0.56, _DUAL_TWIN_RIP,    (0.0, -0.025, 0.05),  "ease_strike", ik_weight=0.0, hand_r_style="power", hand_l_style="power"),
            CombatKeyframe(0.72, _DUAL_FLURRY_ALT,  (0.0, -0.052, 0.09),  "hold",        ik_weight=0.0, hand_r_style="power", hand_l_style="power"),
            CombatKeyframe(0.84, _DUAL_FLURRY_ALT,  (0.0, -0.050, 0.08),  "ease_smooth", ik_weight=0.0, hand_r_style="power", hand_l_style="power"),
            CombatKeyframe(1.00, _DUAL_READY,       (0.0, -0.035, 0.00),  "ease_smooth", ik_weight=0.0, hand_r_style="power", hand_l_style="power"),
        ),
    ),
}


def resolve_combat_move(move: str) -> CombatMoveSpec:
    """Resolve a combat animation move name (case-insensitive) to its `CombatMoveSpec`."""
    key = (move or "katana_slash_combo").strip().lower()
    if key not in COMBAT_MOVES:
        avail = ", ".join(sorted(COMBAT_MOVES.keys()))
        raise ValueError(f"Unknown combat move '{move}'. Available: {avail}")
    return COMBAT_MOVES[key]


def build_combat_animation(
    skeleton: SkeletonData,
    move: str = "katana_slash_combo",
    *,
    weapon_type: str = "katana",
    grip_radius_m: float = 0.016,
    duration: Optional[float] = None,
    fps: int = 24,
    two_hand_ik: Optional[bool] = None,
    secondary_grip_local: Optional[Tuple[float, float, float]] = None,
    ulnar_deg: Optional[float] = None,
) -> AnimationClip:
    """Build a spec-compliant looping glTF 2.0 combat `AnimationClip` with per-frame 2-hand Arm IK.

    Evaluates the combat keyframe pose graph with non-linear martial-arts easing and hit-stop,
    solves closed-form 2-bone Arm IK on `hand_l` whenever `ik_weight > 0.01`, enforces continuous
    quaternion hemisphere alignment (`dot(prev_q, q) >= 0`), and emits body, arm, wrist,
    radius-fitted 5-finger, and pelvis-translation tracks.
    """
    spec = resolve_combat_move(move)
    profile = resolve_weapon_profile(weapon_type)
    dur = max(float(duration) if duration is not None else spec.default_duration, 0.25)
    n_frames = max(int(round(dur * max(int(fps), 4))), 8)
    times = np.linspace(0.0, dur, n_frames + 1, dtype=np.float32)

    if two_hand_ik is None:
        use_2h = spec.default_two_hand and (profile.two_hand_gap > 1e-4)
    else:
        use_2h = bool(two_hand_ik)

    eff_ulnar = profile.ulnar_deg if ulnar_deg is None else float(ulnar_deg)
    sec_local = np.array(
        secondary_grip_local if secondary_grip_local is not None else (0.0, -max(profile.two_hand_gap, 0.115), 0.0),
        dtype=np.float64,
    )
    scale_h = _skeleton_height_scale(skeleton)
    joint_map = {j.name: i for i, j in enumerate(skeleton.joints)}

    # Collect every active body & finger joint present in skeleton
    body_joints: set[str] = set()
    for kf in spec.keyframes:
        body_joints.update(kf.pose.keys())
    if use_2h:
        body_joints.update(("upper_arm_l", "forearm_l", "hand_l"))
    body_joints = {j for j in body_joints if j in joint_map}

    finger_joints: List[str] = []
    for sd in ("l", "r"):
        for fn in FINGER_NAMES:
            for seg in ("prox", "mid", "dist"):
                jn = f"{fn}_{seg}_{sd}"
                if jn in joint_map:
                    finger_joints.append(jn)

    all_rot_joints = sorted(body_joints | set(finger_joints), key=lambda n: joint_map[n])
    has_root_motion = any(
        abs(kf.root_offset[0]) > 1e-6 or abs(kf.root_offset[1]) > 1e-6 or abs(kf.root_offset[2]) > 1e-6
        for kf in spec.keyframes
    )

    # Pre-cache fitted hand pose dicts per (side, style)
    hand_cache: Dict[Tuple[str, str], Dict[str, Tuple[float, float, float, float]]] = {}

    def _get_hand_quats(sd: str, st: str) -> Dict[str, Tuple[float, float, float, float]]:
        key = (sd, st)
        if key not in hand_cache:
            eulers = compute_fitted_hand_pose(grip_radius_m, side=sd, style=st)
            hand_cache[key] = {jn: euler_xyz_to_quat(*ang) for jn, ang in eulers.items()}
        return hand_cache[key]

    rot_buffers: Dict[str, np.ndarray] = {
        jn: np.empty((n_frames + 1, 4), dtype=np.float32) for jn in all_rot_joints
    }
    prev_quats: Dict[str, np.ndarray] = {}
    pelvis_trans = np.empty((n_frames + 1, 3), dtype=np.float32) if (has_root_motion and "pelvis" in joint_map) else None
    pelvis_base = np.array(skeleton.joints[joint_map["pelvis"]].translation, dtype=np.float64) if "pelvis" in joint_map else np.zeros(3)

    kfs = spec.keyframes
    n_kfs = len(kfs)

    for k in range(n_frames + 1):
        u_t = float(k) / float(n_frames)
        # Locate keyframe segment [i0, i1]
        i0 = 0
        for idx in range(n_kfs - 1):
            if u_t >= kfs[idx].t_norm - 1e-9:
                i0 = idx
        i1 = min(i0 + 1, n_kfs - 1)
        kf0, kf1 = kfs[i0], kfs[i1]
        span = kf1.t_norm - kf0.t_norm
        alpha = _clamp((u_t - kf0.t_norm) / span, 0.0, 1.0) if span > 1e-8 else 0.0
        e = _apply_easing(alpha, kf0.easing)

        # 1. Interpolate body rotations via shortest-arc quaternion SLERP
        q_frame: Dict[str, Tuple[float, float, float, float]] = {}
        for jn in body_joints:
            e0 = kf0.pose.get(jn, (0.0, 0.0, 0.0))
            e1 = kf1.pose.get(jn, (0.0, 0.0, 0.0))
            q0 = euler_xyz_to_quat(e0[0], e0[1], e0[2])
            q1 = euler_xyz_to_quat(e1[0], e1[1], e1[2])
            q_frame[jn] = quat_slerp(q0, q1, e)

        # 2. Interpolate pelvis root translation
        ro0 = kf0.root_offset
        ro1 = kf1.root_offset
        root_off = (
            (ro0[0] + (ro1[0] - ro0[0]) * e) * scale_h,
            (ro0[1] + (ro1[1] - ro0[1]) * e) * scale_h,
            (ro0[2] + (ro1[2] - ro0[2]) * e) * scale_h,
        )
        if pelvis_trans is not None:
            pelvis_trans[k] = (pelvis_base + np.array(root_off, dtype=np.float64)).astype(np.float32)

        # 3. Interpolate dynamic 2-hand IK weight
        ik_w = (kf0.ik_weight + (kf1.ik_weight - kf0.ik_weight) * e) if use_2h else 0.0

        # 4. Interpolate radius-calibrated 5-finger hand poses
        sr0 = kf0.hand_r_style or profile.grip_style
        sr1 = kf1.hand_r_style or profile.grip_style
        hq_r0 = _get_hand_quats("r", sr0)
        hq_r1 = _get_hand_quats("r", sr1)

        sl0 = kf0.hand_l_style or ("power" if use_2h else "relaxed")
        sl1 = kf1.hand_l_style or ("power" if use_2h else "relaxed")
        hq_l0 = _get_hand_quats("l", sl0)
        hq_l1 = _get_hand_quats("l", sl1)
        hq_l_grip = _get_hand_quats("l", "power")

        for jn in finger_joints:
            if jn.endswith("_r"):
                q_frame[jn] = quat_slerp(hq_r0[jn], hq_r1[jn], e)
            else:
                q_base_l = quat_slerp(hq_l0[jn], hq_l1[jn], e)
                q_frame[jn] = quat_slerp(q_base_l, hq_l_grip[jn], ik_w) if ik_w > 0.01 else q_base_l

        # 5. Solve exact 2-bone left-arm IK onto lower katana/sword hilt when active
        if use_2h and ik_w > 0.01 and "hand_r" in joint_map and "hand_l" in joint_map:
            world_mats, _ = compute_world_bone_matrices(
                skeleton,
                pose=None,
                root_offset=root_off,
                quat_overrides=q_frame,
            )
            W_sock = compute_wrist_aligned_socket(
                skeleton,
                "hand_r",
                world_mats,
                weapon_type=weapon_type,
                ulnar_deg=eff_ulnar,
                grip_radius_m=grip_radius_m,
            )
            target_palm = (W_sock @ np.array([sec_local[0], sec_local[1], sec_local[2], 1.0], dtype=np.float64))[:3]
            target_grip_axis = W_sock[:3, 1].copy()

            ik_quats = solve_arm_ik_2bone(
                skeleton,
                world_mats,
                side="l",
                target_palm_world=target_palm,
                target_grip_axis_world=target_grip_axis,
                target_edge_axis_world=None,
                grip_radius_m=grip_radius_m,
                ik_weight=ik_w,
                fk_quats=q_frame,
            )
            q_frame.update(ik_quats)

        # 6. Write tracks with continuous quaternion hemisphere alignment
        for jn in all_rot_joints:
            j_idx = joint_map[jn]
            rest_q = skeleton.joints[j_idx].rotation
            q_abs = np.array(quat_mul(rest_q, q_frame.get(jn, (0.0, 0.0, 0.0, 1.0))), dtype=np.float64)
            q_abs = quat_normalize(q_abs)
            if jn in prev_quats and float(np.dot(prev_quats[jn], q_abs)) < 0.0:
                q_abs = -q_abs
            prev_quats[jn] = q_abs
            rot_buffers[jn][k] = q_abs.astype(np.float32)

    tracks: List[AnimationTrack] = []
    if pelvis_trans is not None:
        tracks.append(
            AnimationTrack(
                joint_index=joint_map["pelvis"],
                path="translation",
                times=times.copy(),
                values=pelvis_trans,
            )
        )
    for jn in all_rot_joints:
        tracks.append(
            AnimationTrack(
                joint_index=joint_map[jn],
                path="rotation",
                times=times.copy(),
                values=rot_buffers[jn],
            )
        )

    return AnimationClip(name=spec.name, tracks=tracks)


def _catmull_rom_resample(pts: np.ndarray, subdiv: int = 3) -> np.ndarray:
    """Smooth Catmull-Rom spline resampling of an `(M, 3)` polyline."""
    m = len(pts)
    if m < 3 or subdiv <= 1:
        return pts.copy()
    out: List[np.ndarray] = []
    for i in range(m - 1):
        p0 = pts[max(0, i - 1)]
        p1 = pts[i]
        p2 = pts[i + 1]
        p3 = pts[min(m - 1, i + 2)]
        steps = subdiv if i < m - 2 else subdiv + 1
        for s_i in range(steps):
            t = float(s_i) / float(subdiv)
            t2 = t * t
            t3 = t2 * t
            val = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append(val)
    return np.vstack(out)


def build_slash_trail_part(
    trail_samples: Sequence[Tuple[np.ndarray, np.ndarray]],
    *,
    color_rgb: Tuple[float, float, float] = (0.35, 0.72, 1.0),
    min_speed_m_s: float = 0.0,
    name: str = "slash_trail",
) -> Optional[MeshPart]:
    """Build a smooth double-sided 3D slash-trail ribbon `MeshPart` from recent `(base, tip)` world samples.

    Vertex colors fade smoothly from deep sapphire at the oldest tail through `color_rgb` to a
    luminous cyan-gold leading blade edge, with zero degenerate triangles.
    """
    if len(trail_samples) < 3:
        return None

    bases_raw: List[np.ndarray] = []
    tips_raw: List[np.ndarray] = []
    for b_pt, t_pt in trail_samples:
        b = np.asarray(b_pt, dtype=np.float64).reshape(3)
        t = np.asarray(t_pt, dtype=np.float64).reshape(3)
        if not (np.all(np.isfinite(b)) and np.all(np.isfinite(t))):
            continue
        if float(np.linalg.norm(t - b)) < 1e-4:
            continue
        if tips_raw and float(np.linalg.norm(t - tips_raw[-1])) < 1e-4 and float(np.linalg.norm(b - bases_raw[-1])) < 1e-4:
            continue
        bases_raw.append(b)
        tips_raw.append(t)

    if len(tips_raw) < 3:
        return None

    bases_arr = np.vstack(bases_raw)
    tips_arr = np.vstack(tips_raw)

    # Check tip motion threshold (assuming nominal 24fps interval when min_speed_m_s > 0)
    tip_steps = np.linalg.norm(np.diff(tips_arr, axis=0), axis=1)
    peak_step = float(np.max(tip_steps)) if len(tip_steps) > 0 else 0.0
    total_arc = float(np.sum(tip_steps))
    if total_arc < 1e-3:
        return None
    if float(min_speed_m_s) > 0.0 and (peak_step * 24.0) < float(min_speed_m_s):
        return None

    # Smooth spline subdivision along arc
    bases_sm = _catmull_rom_resample(bases_arr, subdiv=3)
    tips_sm = _catmull_rom_resample(tips_arr, subdiv=3)
    n_sec = len(tips_sm)
    if n_sec < 2:
        return None

    mid_col = np.array([float(color_rgb[0]), float(color_rgb[1]), float(color_rgb[2])], dtype=np.float64)
    tail_col = np.clip(mid_col * np.array([0.22, 0.30, 0.62]), 0.02, 1.0)
    lead_col = np.clip(0.45 * mid_col + 0.55 * np.array([1.0, 0.95, 0.72]), 0.0, 1.0)

    verts_front: List[np.ndarray] = []
    uvs_front: List[Tuple[float, float]] = []
    cols_front: List[np.ndarray] = []

    for i in range(n_sec):
        u = float(i) / float(n_sec - 1)  # 0 = oldest tail, 1 = leading blade edge
        # Razor-sleek anime crescent arc hugging the outer 38% of the blade and tapering to a point at tail
        taper = 0.03 + 0.36 * (u ** 0.78)
        b_pt = tips_sm[i] + taper * (bases_sm[i] - tips_sm[i])
        t_pt = tips_sm[i]

        if u < 0.55:
            w = u / 0.55
            c_tip = tail_col * (1.0 - w) + mid_col * w
        else:
            w = (u - 0.55) / 0.45
            c_tip = mid_col * (1.0 - w) + lead_col * w
        c_base = np.clip(c_tip * (0.35 + 0.45 * u), 0.0, 1.0)

        verts_front.append(b_pt)
        verts_front.append(t_pt)
        uvs_front.append((u, 0.0))
        uvs_front.append((u, 1.0))
        cols_front.append(c_base)
        cols_front.append(c_tip)

    Vf = np.vstack(verts_front).astype(np.float64)
    UVf = np.array(uvs_front, dtype=np.float32)
    COLf = np.clip(np.vstack(cols_front), 0.0, 1.0).astype(np.float32)

    front_tris: List[Tuple[int, int, int]] = []
    for i in range(n_sec - 1):
        i0 = 2 * i
        i1 = 2 * i + 1
        i2 = 2 * (i + 1)
        i3 = 2 * (i + 1) + 1
        for a, b, c in ((i0, i1, i3), (i0, i3, i2)):
            area2 = float(np.linalg.norm(np.cross(Vf[b] - Vf[a], Vf[c] - Vf[a])))
            if area2 > 1e-9:
                front_tris.append((a, b, c))

    if not front_tris:
        return None

    # Duplicate ribbon with opposite winding for crisp double-sided shading in all renderers
    nf = len(Vf)
    V_all = np.vstack([Vf, Vf]).astype(np.float32)
    UV_all = np.vstack([UVf, UVf]).astype(np.float32)
    COL_all = np.vstack([COLf, COLf]).astype(np.float32)
    back_tris = [(a + nf, c + nf, b + nf) for (a, b, c) in front_tris]
    F_all = np.array(front_tris + back_tris, dtype=np.int32)

    mat = MaterialData(
        name=f"{name}_mat",
        base_color_factor=(1.0, 1.0, 1.0, 0.58),
        metallic_factor=0.05,
        roughness_factor=0.18,
        double_sided=True,
        alpha_mode="BLEND",
    )
    part = MeshPart(
        name=name,
        V=V_all,
        F=F_all,
        UV=UV_all,
        COL=COL_all,
        material=mat,
    )
    recompute_normals_and_tangents(part, recompute_tangents=True)
    return part


def simulate_combat_sequence(
    scene: SceneModel,
    weapon_scene: Optional[SceneModel] = None,
    *,
    move: str = "katana_slash_combo",
    weapon_type: str = "katana",
    rig_profile: Optional[Mapping[str, Any]] = None,
    num_frames: int = 72,
    fps: float = 24.0,
    wind: Tuple[float, float, float] = (2.8, 0.3, -1.0),
    warmup_steps: int = 24,
    refine_proportions: bool = True,
    blade_length: Optional[float] = None,
    two_hand_ik: Optional[bool] = None,
    offhand_weapon: Optional[SceneModel] = None,
    slash_trail: bool = False,
    trail_window: int = 7,
    sim_parts: Sequence[str] = ("hair", "outfit"),
    use_dqs: bool = True,
    anti_penetration: bool = True,
    weapon_collision: bool = True,
) -> Iterator[SceneModel]:
    """Yield per-frame combat-animated, XPBD cloth/hair-simulated SceneModel snapshots.

    Equips weapon(s) rigidly in bind pose to `hand_r` (and optional `offhand_weapon` to `hand_l`),
    generates the IK-locked martial-arts `AnimationClip`, drives `physics.simulate_scene_sequence`
    so cape, pleated skirt, and long hair react physically to every slash and lunge, and optionally
    appends a luminous 3D `slash_trail` ribbon on high-speed swing frames.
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
            auto_rig_scene(work, rig_profile=rig_profile)
        grip_radius_m = 0.25 * (profile.hilt_width + profile.hilt_thickness)
        sec_local = (0.0, -profile.two_hand_gap, 0.0)
        blade_base_local = np.array([0.0, 0.08, 0.0, 1.0], dtype=np.float64)
        blade_tip_local = np.array([0.0, float(blade_length if blade_length is not None else profile.blade_length), 0.0, 1.0], dtype=np.float64)
        eff_ulnar = profile.ulnar_deg

    assert work.skeleton is not None
    skel = work.skeleton

    dt = 1.0 / max(float(fps), 1.0)
    duration = max(float(num_frames) * dt, dt)
    eff_2h = False if offhand_weapon is not None else two_hand_ik

    clip = build_combat_animation(
        skel,
        move=move,
        weapon_type=weapon_type,
        grip_radius_m=grip_radius_m,
        duration=duration,
        fps=int(round(fps)),
        two_hand_ik=eff_2h,
        secondary_grip_local=sec_local,  # type: ignore[arg-type]
        ulnar_deg=eff_ulnar,
    )

    def _weapon_caps_fn(_f_idx: int, _t: float, w_mats: np.ndarray) -> List[Any]:
        if not weapon_collision or weapon_scene is None:
            return []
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
        h_end_w = (W_sock @ np.array([sec_local[0], sec_local[1], sec_local[2], 1.0], dtype=np.float64))[:3]
        return build_weapon_capsules(b_base_w, b_tip_w, hilt_end_world=h_end_w)

    seq_iter = simulate_scene_sequence(
        work,
        num_frames=num_frames,
        fps=fps,
        animation=clip,
        wind=wind,
        warmup_steps=warmup_steps,
        sim_parts=sim_parts,
        use_dqs=use_dqs,
        extra_capsules_fn=_weapon_caps_fn if (weapon_collision and weapon_scene is not None) else None,
        anti_penetration=anti_penetration,
    )

    if not slash_trail:
        yield from seq_iter
        return

    win = max(int(trail_window), 3)
    trail_history: List[Tuple[np.ndarray, np.ndarray]] = []

    for frame_idx, frame_scene in enumerate(seq_iter):
        t = frame_idx * dt
        q_ov, t_ov = _sample_animation_clip(skel, clip, t)
        w_m, _ = compute_world_bone_matrices(
            skel,
            pose=None,
            quat_overrides=q_ov,
            translation_overrides=t_ov,
        )
        W_sock = compute_wrist_aligned_socket(
            skel,
            "hand_r",
            w_m,
            weapon_type=weapon_type,
            ulnar_deg=eff_ulnar,
            grip_radius_m=grip_radius_m,
        )
        base_w = (W_sock @ blade_base_local)[:3]
        tip_w = (W_sock @ blade_tip_local)[:3]
        trail_history.append((base_w, tip_w))
        if len(trail_history) > win:
            trail_history.pop(0)

        trail_part = build_slash_trail_part(trail_history, min_speed_m_s=1.8, name="slash_trail")
        if trail_part is not None:
            frame_scene.parts.append(trail_part)

        yield frame_scene


__all__ = [
    "quat_conj",
    "mat3_to_quat",
    "quat_from_two_vectors",
    "eval_pose_with_ik",
    "WeaponProfile",
    "WEAPON_PROFILES",
    "resolve_weapon_profile",
    "WeaponAnalysis",
    "analyze_weapon_mesh",
    "prepare_weapon_mesh",
    "compute_fitted_hand_pose",
    "compute_wrist_aligned_socket",
    "solve_arm_ik_2bone",
    "equip_weapon",
    "CombatKeyframe",
    "CombatMoveSpec",
    "COMBAT_MOVES",
    "resolve_combat_move",
    "build_combat_animation",
    "build_slash_trail_part",
    "simulate_combat_sequence",
]
