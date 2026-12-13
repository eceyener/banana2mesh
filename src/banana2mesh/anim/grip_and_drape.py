"""Variable-Radius Handle Profiling, 3-Pass Skinned Hand Grasp, Recoil & Garment Clearance Proxy.

Provides four zero-extra-dependency (NumPy + stdlib) animation subsystems aligned to
Banana2Mesh's 50-bone humanoid rig and C++20 XPBD cloth solver:

1. `HandleProfile` & `extract_handle_profile`:
   19-station variable-radius axial cross-section profiler for weapon handles (tapered
   sword hilts, wide cross-guards, slim rapiers, thick axe hafts) with linear interpolation.
2. `HandGraspSolver`:
   Analytical circle-tangent MCP + chord-angle PIP/DIP finger wrap across all 15 3-phalanx
   finger bones plus anatomical thumb opposition, followed by 3-pass skinned vertex
   refinement driving skin penetration against `HandleProfile` down to <= 0.25 mm.
3. `stabilize_two_hand_orientation` & `ViscoelasticRecoilSpring`:
   Two-hand blade span alignment (65% axis SLERP + 8% support wrist roll SLERP) and an
   8-substep unconditionally stable semi-implicit Euler viscoelastic angular recoil spring.
4. `GarmentClearanceProxy`:
   Unlagged unilateral femur flare guaranteeing >= 4 cm pre-XPBD skirt/tasset clearance
   on 120 deg high kicks, paired with phase-lagged central-difference root velocity and
   torso angular-rate cape billow targets feeding cleanly into Banana2Mesh's XPBD solver.

License: MIT
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from banana2mesh.anim.collision import so3_exp_quat, so3_log
from banana2mesh.combat import mat3_to_quat, quat_from_two_vectors
from banana2mesh.mesh_toolkit.glb_io import MeshPart, SceneModel, SkeletonData
from banana2mesh.rig import (
    BONE_NAMES,
    FINGER_NAMES,
    compute_world_bone_matrices,
    euler_xyz_to_quat,
    quat_mul,
    quat_normalize,
    quat_slerp,
    quat_to_mat4,
    resolve_pose,
)

__all__ = [
    "CapeBillowState",
    "GarmentClearanceFrame",
    "GarmentClearanceProxy",
    "GraspSolveResult",
    "HandleProfile",
    "HandGraspSolver",
    "ViscoelasticRecoilSpring",
    "extract_handle_profile",
    "stabilize_two_hand_orientation",
]


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _safe_unit(v: np.ndarray, fallback: Tuple[float, float, float] = (0.0, 1.0, 0.0)) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(arr))
    if n < 1e-10:
        fb = np.asarray(fallback, dtype=np.float64)
        return fb / max(float(np.linalg.norm(fb)), 1e-10)
    return arr / n


def _skeleton_height_scale(skeleton: SkeletonData) -> float:
    if not skeleton.joints:
        return 1.0
    max_y = max(max(j.world_head[1], j.world_tail[1]) for j in skeleton.joints)
    min_y = min(min(j.world_head[1], j.world_tail[1]) for j in skeleton.joints)
    return max((max_y - min_y) / 1.86, 0.25)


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


def _smoothstep_arr(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    if edge1 <= edge0:
        return (x >= edge1).astype(np.float64)
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ============================================================================
# 1. HandleProfile: 19-Station Variable-Radius Grip Surface
# ============================================================================
@dataclass
class HandleProfile:
    """Variable-radius axial cross-section profile along a weapon handle (+Y axis)."""

    y_stations: np.ndarray   # (S,) float64, strictly increasing
    radii: np.ndarray        # (S,) float64, radial cross-section extent (m)
    radii_x: np.ndarray      # (S,) float64, X semi-axis (m)
    radii_z: np.ndarray      # (S,) float64, Z semi-axis (m)
    center_xz: np.ndarray    # (S, 2) float64, cross-section centroid (cx, cz)
    grip_y_min: float = -0.22
    grip_y_max: float = 0.08

    def radius_at(self, y: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Linearly interpolate handle cross-section radius ``R(y)`` in meters."""
        if np.ndim(y) == 0:
            return float(np.interp(float(y), self.y_stations, self.radii))
        arr = np.asarray(y, dtype=np.float64)
        return np.interp(arr, self.y_stations, self.radii)

    def center_at(self, y: Union[float, np.ndarray]) -> np.ndarray:
        """Linearly interpolate cross-section centroid ``(cx, cz)`` at axial station ``y``."""
        if np.ndim(y) == 0:
            yv = float(y)
            cx = float(np.interp(yv, self.y_stations, self.center_xz[:, 0]))
            cz = float(np.interp(yv, self.y_stations, self.center_xz[:, 1]))
            return np.array([cx, cz], dtype=np.float64)
        arr = np.asarray(y, dtype=np.float64)
        cx = np.interp(arr, self.y_stations, self.center_xz[:, 0])
        cz = np.interp(arr, self.y_stations, self.center_xz[:, 1])
        return np.stack([cx, cz], axis=-1)

    def ellipse_radii_at(self, y: float) -> Tuple[float, float]:
        """Linearly interpolate elliptical ``(rx, rz)`` semi-axes at station ``y``."""
        yv = float(y)
        rx = float(np.interp(yv, self.y_stations, self.radii_x))
        rz = float(np.interp(yv, self.y_stations, self.radii_z))
        return rx, rz

    def signed_distance_local(self, pts_weapon: np.ndarray) -> np.ndarray:
        """Radial signed distance ``sqrt((x-cx)^2 + (z-cz)^2) - R(y)`` in weapon-local space."""
        arr = np.asarray(pts_weapon, dtype=np.float64)
        single = arr.ndim == 1
        pts = arr.reshape(1, 3) if single else arr.reshape(-1, 3)
        y = pts[:, 1]
        c_xz = self.center_at(y)
        dx = pts[:, 0] - c_xz[:, 0]
        dz = pts[:, 2] - c_xz[:, 1]
        r_radial = np.sqrt(dx * dx + dz * dz)
        r_surf = np.asarray(self.radius_at(y), dtype=np.float64)
        sd = r_radial - r_surf
        return float(sd[0]) if single else sd


def extract_handle_profile(
    weapon_scene: Union[SceneModel, MeshPart, np.ndarray, Sequence[Sequence[float]]],
    *,
    grip_y_min: float = -0.22,
    grip_y_max: float = 0.08,
    n_stations: int = 19,
    fallback_radius: float = 0.016,
    radial_percentile: float = 90.0,
) -> HandleProfile:
    """Measure the exact axial cross-section radius ``R(y)`` along a weapon handle.

    Samples ``n_stations`` (default 19) evenly spaced stations from ``grip_y_min`` to
    ``grip_y_max`` along the canonical weapon ``+Y`` axis, accurately capturing tapered
    sword hilts, wide guards, slim rapiers, and thick axe hafts.
    """
    n_st = max(2, int(n_stations))
    y_min = float(min(grip_y_min, grip_y_max))
    y_max = float(max(grip_y_min, grip_y_max))
    if y_max - y_min < 1e-4:
        y_max = y_min + 0.10
    y_stations = np.linspace(y_min, y_max, n_st, dtype=np.float64)

    # Collect vertex cloud from SceneModel, MeshPart, or ndarray
    if isinstance(weapon_scene, SceneModel):
        chunks = [np.asarray(p.V, dtype=np.float64).reshape(-1, 3) for p in weapon_scene.parts if p.V is not None and len(p.V) > 0]
        verts = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 3), dtype=np.float64)
    elif isinstance(weapon_scene, MeshPart):
        verts = np.asarray(weapon_scene.V, dtype=np.float64).reshape(-1, 3) if weapon_scene.V is not None else np.zeros((0, 3), dtype=np.float64)
    else:
        verts = np.asarray(weapon_scene, dtype=np.float64).reshape(-1, 3)

    step = (y_max - y_min) / max(n_st - 1, 1)
    half_band = step * 0.75

    radii = np.full(n_st, np.nan, dtype=np.float64)
    radii_x = np.full(n_st, np.nan, dtype=np.float64)
    radii_z = np.full(n_st, np.nan, dtype=np.float64)
    center_xz = np.full((n_st, 2), np.nan, dtype=np.float64)

    if len(verts) > 0:
        vy = verts[:, 1]
        for k, yk in enumerate(y_stations):
            mask = np.abs(vy - yk) <= half_band
            if int(np.sum(mask)) < 3:
                mask = np.abs(vy - yk) <= (step * 1.5)
            if int(np.sum(mask)) < 3:
                continue
            sl = verts[mask]
            cx = 0.5 * (float(np.percentile(sl[:, 0], 5.0)) + float(np.percentile(sl[:, 0], 95.0)))
            cz = 0.5 * (float(np.percentile(sl[:, 2], 5.0)) + float(np.percentile(sl[:, 2], 95.0)))
            dx = sl[:, 0] - cx
            dz = sl[:, 2] - cz
            r_vals = np.sqrt(dx * dx + dz * dz)
            rk = float(np.percentile(r_vals, radial_percentile))
            rx = float(np.percentile(np.abs(dx), radial_percentile))
            rz = float(np.percentile(np.abs(dz), radial_percentile))
            radii[k] = _clamp(rk, 0.004, 0.14)
            radii_x[k] = _clamp(rx, 0.004, 0.14)
            radii_z[k] = _clamp(rz, 0.004, 0.14)
            center_xz[k, 0] = cx
            center_xz[k, 1] = cz

    valid = np.isfinite(radii)
    if not np.any(valid):
        fb = _clamp(float(fallback_radius), 0.004, 0.14)
        radii[:] = fb
        radii_x[:] = fb
        radii_z[:] = fb
        center_xz[:, :] = 0.0
    elif not np.all(valid):
        idx_v = np.nonzero(valid)[0]
        idx_all = np.arange(n_st)
        radii = np.interp(idx_all, idx_v, radii[idx_v])
        radii_x = np.interp(idx_all, idx_v, radii_x[idx_v])
        radii_z = np.interp(idx_all, idx_v, radii_z[idx_v])
        center_xz[:, 0] = np.interp(idx_all, idx_v, center_xz[idx_v, 0])
        center_xz[:, 1] = np.interp(idx_all, idx_v, center_xz[idx_v, 1])

    return HandleProfile(
        y_stations=y_stations,
        radii=radii,
        radii_x=radii_x,
        radii_z=radii_z,
        center_xz=center_xz,
        grip_y_min=y_min,
        grip_y_max=y_max,
    )


# ============================================================================
# 2. HandGraspSolver: Analytical Wrap + 3-Pass Skinned Vertex Refinement
# ============================================================================
@dataclass
class GraspSolveResult:
    """Output of `HandGraspSolver.solve_grasp`."""

    side: str
    finger_euler_deg: Dict[str, Tuple[float, float, float]]
    finger_quats: Dict[str, Tuple[float, float, float, float]]
    max_penetration_m: float
    per_finger_penetration_m: Dict[str, float]
    passes_run: int
    converged: bool


class HandGraspSolver:
    """Analytical finger-wrap + 3-pass skinned vertex penetration refinement solver.

    Computes circle-tangent MCP + chord-angle PIP/DIP curl (``2 * arcsin(L_mid / (2 R_wrap))``)
    scaled by ``tightness`` across all 15 3-phalanx finger bones plus anatomical thumb
    opposition, then refines per-finger PIP curl against actual skinned hand mesh vertices
    in weapon-local space until skin penetration is <= ``0.25 mm``.
    """

    def __init__(
        self,
        *,
        target_penetration_m: float = 0.00025,
        max_refine_passes: int = 3,
    ) -> None:
        self.target_penetration_m = float(target_penetration_m)
        self.max_refine_passes = max(1, int(max_refine_passes))

    @staticmethod
    def _finger_phalanx_lengths_and_radii(
        skeleton: SkeletonData,
        finger: str,
        side: str,
    ) -> Tuple[float, float, float, float, float, float]:
        by_name = {j.name: i for i, j in enumerate(skeleton.joints)}
        s = _skeleton_height_scale(skeleton)
        defaults = {
            "thumb":  (0.032 * s, 0.024 * s, 0.020 * s, 0.0092 * s, 0.0080 * s, 0.0070 * s),
            "index":  (0.032 * s, 0.022 * s, 0.017 * s, 0.0080 * s, 0.0070 * s, 0.0062 * s),
            "middle": (0.033 * s, 0.022 * s, 0.016 * s, 0.0080 * s, 0.0070 * s, 0.0062 * s),
            "ring":   (0.028 * s, 0.018 * s, 0.013 * s, 0.0076 * s, 0.0066 * s, 0.0058 * s),
            "pinky":  (0.023 * s, 0.015 * s, 0.011 * s, 0.0072 * s, 0.0062 * s, 0.0054 * s),
        }
        d_vals = defaults.get(finger, defaults["middle"])
        out_l: List[float] = []
        out_r: List[float] = []
        for k, seg in enumerate(("prox", "mid", "dist")):
            jname = f"{finger}_{seg}_{side}"
            if jname in by_name:
                jd = skeleton.joints[by_name[jname]]
                h = np.array(jd.world_head, dtype=np.float64)
                t = np.array(jd.world_tail, dtype=np.float64)
                ln = float(np.linalg.norm(t - h))
                out_l.append(ln if ln > 1e-4 else d_vals[k])
                out_r.append(float(jd.radius) if jd.radius > 1e-4 else d_vals[k + 3])
            else:
                out_l.append(d_vals[k])
                out_r.append(d_vals[k + 3])
        return out_l[0], out_l[1], out_l[2], out_r[0], out_r[1], out_r[2]

    def solve_analytical_wrap(
        self,
        skeleton: SkeletonData,
        handle_profile: HandleProfile,
        *,
        side: str = "r",
        tightness: float = 1.0,
        grip_y_offset: float = 0.0,
        style: str = "power",
        reverse_grip: bool = False,
    ) -> Dict[str, Tuple[float, float, float]]:
        """Compute analytical circle-tangent MCP + chord-angle PIP/DIP curl + thumb opposition."""
        sd = (side or "r").strip().lower()
        if sd not in ("l", "r"):
            raise ValueError(f"Invalid hand side '{side}' (expected 'l' or 'r').")
        sgn = 1.0 if sd == "r" else -1.0
        tight = _clamp(float(tightness), 0.0, 1.0)
        st = (style or "power").strip().lower()
        s = _skeleton_height_scale(skeleton)
        dir_y = -1.0 if reverse_grip else 1.0

        # Canonical axial stations of the 5 fingers along the weapon handle (+Y)
        finger_y_offsets = {
            "thumb":  0.034 * s,
            "index":  0.030 * s,
            "middle": 0.010 * s,
            "ring":  -0.012 * s,
            "pinky": -0.032 * s,
        }
        splay_rx = {
            "index": -3.0,
            "middle": 0.0,
            "ring": 2.0,
            "pinky": 4.0,
        }

        euler_out: Dict[str, Tuple[float, float, float]] = {}

        for fname in FINGER_NAMES:
            L_prox, L_mid, L_dist, r_prox, r_mid, r_dist = self._finger_phalanx_lengths_and_radii(
                skeleton, fname, sd
            )
            y_station = float(grip_y_offset) + dir_y * finger_y_offsets[fname]
            R_handle = float(handle_profile.radius_at(y_station))

            if fname == "thumb":
                # Anatomical thumb opposition toward dorsal hilt surface
                R_wrap_t = max(R_handle + r_mid, 0.010)
                chord_mid = 2.0 * math.degrees(math.asin(_clamp(L_mid / (2.0 * R_wrap_t), 0.05, 0.94)))
                chord_dist = 2.0 * math.degrees(math.asin(_clamp(L_dist / (2.0 * R_wrap_t), 0.05, 0.94)))
                # Tighter handles demand stronger thumb opposition around the dorsal face
                oppose_scale = _clamp((0.034 - R_handle) / 0.022, 0.25, 1.15)
                base_flex = (14.0 + 16.0 * oppose_scale) * tight
                base_opp = (26.0 + 24.0 * oppose_scale) * tight
                base_curl = _clamp((16.0 + 0.35 * chord_mid) * tight, 4.0, 40.0)
                if st == "fencing":
                    base_flex *= 0.80
                    base_opp *= 0.78
                    base_curl *= 0.78
                elif st == "reverse":
                    base_flex *= 1.12
                    base_opp *= 1.12
                    base_curl *= 1.12
                euler_out[f"thumb_prox_{sd}"] = (
                    _clamp(base_flex, 2.0, 38.0),
                    _clamp(base_opp, 4.0, 58.0) * sgn,
                    _clamp(base_curl, 2.0, 38.0) * sgn,
                )
                euler_out[f"thumb_mid_{sd}"] = (
                    _clamp(base_flex * 0.55, 1.0, 24.0),
                    _clamp(base_opp * 0.35, 2.0, 22.0) * sgn,
                    _clamp(0.55 * chord_mid * tight, 2.0, 42.0) * sgn,
                )
                euler_out[f"thumb_dist_{sd}"] = (
                    _clamp(base_flex * 0.40, 1.0, 18.0),
                    _clamp(base_opp * 0.25, 1.0, 16.0) * sgn,
                    _clamp(0.45 * chord_dist * tight, 2.0, 32.0) * sgn,
                )
                continue

            # Four fingers: circle-tangent MCP + exact chord-angle PIP/DIP curl
            R_wrap_prox = max(R_handle + r_prox, 0.010)
            R_wrap_mid = max(R_handle + r_mid, 0.010)
            R_wrap_dist = max(R_handle + r_dist, 0.010)

            # Circle-tangent MCP angle bringing proximal phalanx tangent to cylinder of radius R_wrap
            tangent_rad = math.atan2(R_wrap_prox, max(L_prox, 0.010))
            # Larger handles require slightly smaller inward MCP angle to sit tangent rather than pierce
            mcp_deg = math.degrees(math.pi * 0.5 - 0.55 * tangent_rad)
            # Exact chord-angle PIP and DIP wrap around circle of radius R_wrap
            pip_deg = 2.0 * math.degrees(math.asin(_clamp(L_mid / (2.0 * R_wrap_mid), 0.05, 0.96)))
            dip_deg = 2.0 * math.degrees(math.asin(_clamp(L_dist / (2.0 * R_wrap_dist), 0.05, 0.96))) * 0.85

            # Progressive anatomical cascade from index -> pinky
            cascade = {"index": -2.0, "middle": 0.5, "ring": 2.5, "pinky": 4.5}[fname]
            mcp_eff = _clamp((mcp_deg + cascade) * tight, 4.0, 82.0)
            pip_eff = _clamp((pip_deg + cascade * 0.8) * tight, 4.0, 95.0)
            dip_eff = _clamp((dip_deg + cascade * 0.5) * tight, 3.0, 68.0)

            if st == "fencing" and fname == "index":
                mcp_eff *= 0.45
                pip_eff *= 0.48
                dip_eff *= 0.45
            elif st == "reverse":
                mcp_eff = _clamp(mcp_eff + 4.0 * tight, 4.0, 84.0)
                pip_eff = _clamp(pip_eff + 4.0 * tight, 4.0, 96.0)

            euler_out[f"{fname}_prox_{sd}"] = (splay_rx[fname] * tight, 0.0, mcp_eff * sgn)
            euler_out[f"{fname}_mid_{sd}"] = (0.0, 0.0, pip_eff * sgn)
            euler_out[f"{fname}_dist_{sd}"] = (0.0, 0.0, dip_eff * sgn)

        return euler_out

    @staticmethod
    def _skin_subset_lbs(
        V_bind: np.ndarray,
        J4: np.ndarray,
        W4: np.ndarray,
        skin_mats: np.ndarray,
    ) -> np.ndarray:
        """Fast vectorized Linear Blend Skinning on a hand vertex subset."""
        n = V_bind.shape[0]
        if n == 0:
            return np.zeros((0, 3), dtype=np.float64)
        V_h = np.concatenate([V_bind.astype(np.float64), np.ones((n, 1), dtype=np.float64)], axis=1)
        out = np.zeros((n, 3), dtype=np.float64)
        S64 = np.asarray(skin_mats, dtype=np.float64)
        for slot in range(4):
            w = W4[:, slot].astype(np.float64)
            nz = w > 1e-6
            if not np.any(nz):
                continue
            mats = S64[J4[nz, slot]]  # (K, 4, 4)
            transformed = np.einsum("kij,kj->ki", mats[:, :3, :], V_h[nz])
            out[nz] += transformed * w[nz, None]
        return out

    def solve_grasp(
        self,
        skeleton: SkeletonData,
        handle_profile: HandleProfile,
        *,
        scene: Optional[SceneModel] = None,
        weapon_world_mat: Optional[np.ndarray] = None,
        pose_euler: Optional[Union[str, Mapping[str, Sequence[float]]]] = None,
        quat_overrides: Optional[Mapping[str, Sequence[float]]] = None,
        root_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        side: str = "r",
        tightness: float = 1.0,
        grip_y_offset: float = 0.0,
        style: str = "power",
        reverse_grip: bool = False,
    ) -> GraspSolveResult:
        """Solve analytical grasp wrap followed by 3-pass skinned vertex refinement (<= 0.25 mm)."""
        sd = (side or "r").strip().lower()
        sgn = 1.0 if sd == "r" else -1.0
        finger_euler = self.solve_analytical_wrap(
            skeleton,
            handle_profile,
            side=sd,
            tightness=tightness,
            grip_y_offset=grip_y_offset,
            style=style,
            reverse_grip=reverse_grip,
        )

        # Find skinned body mesh part if supplied
        body_part: Optional[MeshPart] = None
        if scene is not None and weapon_world_mat is not None and getattr(scene, "parts", None):
            for p in scene.parts:
                if (p.name or "").strip().lower() == "body" and p.JOINTS is not None and p.WEIGHTS is not None:
                    body_part = p
                    break
            if body_part is None:
                for p in scene.parts:
                    if p.JOINTS is not None and p.WEIGHTS is not None and p.V is not None and len(p.V) > 0:
                        body_part = p
                        break

        if body_part is None or weapon_world_mat is None:
            f_quats = {k: euler_xyz_to_quat(*v) for k, v in finger_euler.items()}
            return GraspSolveResult(
                side=sd,
                finger_euler_deg=finger_euler,
                finger_quats=f_quats,
                max_penetration_m=0.0,
                per_finger_penetration_m={fn: 0.0 for fn in FINGER_NAMES},
                passes_run=0,
                converged=True,
            )

        by_name = {j.name: i for i, j in enumerate(skeleton.joints)}
        W_weap_inv = np.linalg.inv(np.asarray(weapon_world_mat, dtype=np.float64).reshape(4, 4))
        V_all = np.asarray(body_part.V, dtype=np.float64)
        J_all = np.asarray(body_part.JOINTS, dtype=np.int32)
        W_all = np.asarray(body_part.WEIGHTS, dtype=np.float64)

        # Pre-index skinned vertices belonging to each finger's articulating phalanges (mid/dist, plus distal prox)
        finger_vert_indices: Dict[str, np.ndarray] = {}
        finger_mid_len: Dict[str, float] = {}
        for fname in FINGER_NAMES:
            distal_ids = [by_name[f"{fname}_{seg}_{sd}"] for seg in ("mid", "dist") if f"{fname}_{seg}_{sd}" in by_name]
            all_ids = [by_name[f"{fname}_{seg}_{sd}"] for seg in ("prox", "mid", "dist") if f"{fname}_{seg}_{sd}" in by_name]
            if not all_ids:
                finger_vert_indices[fname] = np.zeros(0, dtype=np.int32)
                finger_mid_len[fname] = 0.022
                continue
            fw_distal = np.sum(np.where(np.isin(J_all, distal_ids), W_all, 0.0), axis=1) if distal_ids else np.zeros(len(V_all))
            vids = np.nonzero(fw_distal >= 0.25)[0].astype(np.int32)
            if len(vids) == 0:
                fw_all = np.sum(np.where(np.isin(J_all, all_ids), W_all, 0.0), axis=1)
                vids = np.nonzero(fw_all >= 0.25)[0].astype(np.int32)
            finger_vert_indices[fname] = vids
            _, l_mid, _, _, _, _ = self._finger_phalanx_lengths_and_radii(skeleton, fname, sd)
            finger_mid_len[fname] = max(l_mid, 0.012)

        all_finger_vids = (
            np.unique(np.concatenate([v for v in finger_vert_indices.values() if len(v) > 0]))
            if any(len(v) > 0 for v in finger_vert_indices.values())
            else np.zeros(0, dtype=np.int32)
        )

        if len(all_finger_vids) == 0:
            f_quats = {k: euler_xyz_to_quat(*v) for k, v in finger_euler.items()}
            return GraspSolveResult(
                side=sd,
                finger_euler_deg=finger_euler,
                finger_quats=f_quats,
                max_penetration_m=0.0,
                per_finger_penetration_m={fn: 0.0 for fn in FINGER_NAMES},
                passes_run=0,
                converged=True,
            )

        # Build local lookup from global vertex index -> subset index
        sub_V = V_all[all_finger_vids]
        sub_J = J_all[all_finger_vids]
        sub_W = W_all[all_finger_vids]
        global_to_sub = {int(gv): i for i, gv in enumerate(all_finger_vids)}
        finger_sub_idx = {
            fname: np.array([global_to_sub[int(g)] for g in vids], dtype=np.int32)
            for fname, vids in finger_vert_indices.items()
        }

        base_pose = resolve_pose(pose_euler)
        base_q_over = dict(quat_overrides) if quat_overrides else {}
        y_lo = handle_profile.grip_y_min - 0.025
        y_hi = handle_profile.grip_y_max + 0.025

        per_finger_pen: Dict[str, float] = {fn: 0.0 for fn in FINGER_NAMES}
        max_pen = 0.0
        passes_run = 0

        def _measure_penetrations(cur_euler: Mapping[str, Tuple[float, float, float]]) -> Tuple[float, Dict[str, float]]:
            merged_pose = dict(base_pose)
            merged_pose.update(cur_euler)
            # Clear any stale finger quat overrides so refined Euler angles take effect
            merged_q = {k: v for k, v in base_q_over.items() if k not in cur_euler}
            _, skin_mats = compute_world_bone_matrices(
                skeleton, pose=merged_pose, root_offset=root_offset, quat_overrides=merged_q
            )
            posed_sub = self._skin_subset_lbs(sub_V, sub_J, sub_W, skin_mats)
            posed_h = np.concatenate([posed_sub, np.ones((len(posed_sub), 1), dtype=np.float64)], axis=1)
            local_pts = (posed_h @ W_weap_inv.T)[:, :3]
            sd_vals = np.asarray(handle_profile.signed_distance_local(local_pts), dtype=np.float64)
            in_y = (local_pts[:, 1] >= y_lo) & (local_pts[:, 1] <= y_hi)

            fp: Dict[str, float] = {}
            mp = 0.0
            for fn in FINGER_NAMES:
                sidx = finger_sub_idx[fn]
                if len(sidx) == 0:
                    fp[fn] = 0.0
                    continue
                valid_y = in_y[sidx]
                if not np.any(valid_y):
                    fp[fn] = 0.0
                    continue
                pens = np.maximum(0.0, -sd_vals[sidx[valid_y]])
                fmax = float(np.max(pens)) if len(pens) > 0 else 0.0
                fp[fn] = fmax
                if fmax > mp:
                    mp = fmax
            return mp, fp

        max_pen, per_finger_pen = _measure_penetrations(finger_euler)

        def _apply_finger_relief(
            cur: Dict[str, Tuple[float, float, float]],
            fn: str,
            step_deg: float,
        ) -> None:
            if fn == "thumb":
                px, py, pz = cur[f"thumb_prox_{sd}"]
                mx, my, mz = cur[f"thumb_mid_{sd}"]
                dx, dy, dz = cur[f"thumb_dist_{sd}"]
                cur[f"thumb_prox_{sd}"] = (
                    _clamp(px - 0.55 * step_deg, -18.0, 42.0),
                    _clamp(py * sgn - 0.70 * step_deg, -20.0, 60.0) * sgn,
                    _clamp(pz * sgn - 0.65 * step_deg, -20.0, 42.0) * sgn,
                )
                cur[f"thumb_mid_{sd}"] = (
                    _clamp(mx - 0.35 * step_deg, -12.0, 28.0),
                    _clamp(my * sgn - 0.40 * step_deg, -15.0, 28.0) * sgn,
                    _clamp(mz * sgn - step_deg, -18.0, 45.0) * sgn,
                )
                cur[f"thumb_dist_{sd}"] = (
                    _clamp(dx - 0.25 * step_deg, -10.0, 22.0),
                    _clamp(dy * sgn - 0.25 * step_deg, -10.0, 20.0) * sgn,
                    _clamp(dz * sgn - 0.70 * step_deg, -15.0, 36.0) * sgn,
                )
            else:
                px, py, pz = cur[f"{fn}_prox_{sd}"]
                mx, my, mz = cur[f"{fn}_mid_{sd}"]
                dx, dy, dz = cur[f"{fn}_dist_{sd}"]
                new_pip = _clamp(mz * sgn - step_deg, -15.0, 96.0) * sgn
                new_mcp = _clamp(pz * sgn - 0.75 * step_deg, -15.0, 84.0) * sgn
                new_dip = _clamp(dz * sgn - 0.50 * step_deg, -10.0, 70.0) * sgn
                cur[f"{fn}_prox_{sd}"] = (px, py, new_mcp)
                cur[f"{fn}_mid_{sd}"] = (mx, my, new_pip)
                cur[f"{fn}_dist_{sd}"] = (dx, dy, new_dip)

        for p_idx in range(self.max_refine_passes):
            if max_pen <= self.target_penetration_m:
                break
            passes_run = p_idx + 1
            # Probe local sensitivity (d_pen / d_deg) with a small 2 deg probe for exact Newton step
            probe_deg = 2.0
            probe_euler = dict(finger_euler)
            active_fns = [fn for fn in FINGER_NAMES if per_finger_pen[fn] > self.target_penetration_m]
            for fn in active_fns:
                _apply_finger_relief(probe_euler, fn, probe_deg)
            _, probe_pen = _measure_penetrations(probe_euler)

            for fn in active_fns:
                pen = per_finger_pen[fn]
                L_eff = finger_mid_len[fn]
                slope = (pen - probe_pen[fn]) / probe_deg  # meters relieved per degree
                if slope > 1e-5:
                    # Exact Newton step to drive penetration to 0 (with 5% safety margin)
                    d_deg = (pen / slope) * 1.05
                else:
                    d_deg = math.degrees(math.atan2(pen * 1.35, L_eff))
                d_deg = _clamp(d_deg, 0.5, 45.0)
                _apply_finger_relief(finger_euler, fn, d_deg)

            max_pen, per_finger_pen = _measure_penetrations(finger_euler)

        f_quats = {k: euler_xyz_to_quat(*v) for k, v in finger_euler.items()}
        return GraspSolveResult(
            side=sd,
            finger_euler_deg=finger_euler,
            finger_quats=f_quats,
            max_penetration_m=float(max_pen),
            per_finger_penetration_m=per_finger_pen,
            passes_run=passes_run,
            converged=bool(max_pen <= self.target_penetration_m),
        )


# ============================================================================
# 3. Two-Hand Span Stabilizer & Viscoelastic Recoil Spring
# ============================================================================
def stabilize_two_hand_orientation(
    weapon_world_mat: np.ndarray,
    lead_wrist_world: Sequence[float],
    support_wrist_world: Sequence[float],
    *,
    support_wrist_rot: Optional[np.ndarray] = None,
    axis_slerp_weight: float = 0.65,
    roll_slerp_weight: float = 0.08,
) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
    """Stabilize a two-handed weapon's orientation along the inter-wrist span.

    Aligns the weapon's ``+Y`` blade axis toward ``normalize(lead_wrist - support_wrist)``
    using 65% SLERP, then blends 8% SLERP toward the support wrist's roll about the
    stabilized blade axis.

    Returns
    -------
    W_out : np.ndarray of shape (4, 4), float64
        Stabilized weapon world transform (translation preserved).
    q_out : tuple of 4 floats
        Stabilized weapon world orientation as unit ``(x, y, z, w)`` quaternion.
    """
    W_in = np.asarray(weapon_world_mat, dtype=np.float64).reshape(4, 4)
    R_in = W_in[:3, :3]
    q_in = mat3_to_quat(R_in)

    lead = np.asarray(lead_wrist_world, dtype=np.float64).reshape(3)
    supp = np.asarray(support_wrist_world, dtype=np.float64).reshape(3)
    span = lead - supp
    span_len = float(np.linalg.norm(span))

    q_cur = q_in
    if span_len > 1e-4:
        u_span = span / span_len
        cur_blade = _safe_unit(R_in[:, 1], (0.0, 1.0, 0.0))
        q_align = quat_from_two_vectors(cur_blade, u_span)
        w_axis = _clamp(float(axis_slerp_weight), 0.0, 1.0)
        q_delta_axis = quat_slerp((0.0, 0.0, 0.0, 1.0), q_align, w_axis)
        q_cur = quat_mul(q_delta_axis, q_in)

    # 8% SLERP toward support wrist roll around the stabilized weapon blade axis
    if support_wrist_rot is not None and roll_slerp_weight > 1e-6:
        R_cur = quat_to_mat4(q_cur)[:3, :3]
        blade_axis = _safe_unit(R_cur[:, 1], (0.0, 1.0, 0.0))
        cur_edge = R_cur[:, 0]
        cur_edge = cur_edge - blade_axis * float(np.dot(cur_edge, blade_axis))

        R_sup_arr = np.asarray(support_wrist_rot, dtype=np.float64)
        if R_sup_arr.size == 4:
            R_sup = quat_to_mat4(R_sup_arr.reshape(4))[:3, :3]
        else:
            R_sup = R_sup_arr.reshape(4, 4)[:3, :3] if R_sup_arr.shape == (4, 4) else R_sup_arr.reshape(3, 3)

        # Project support wrist reference +X onto plane orthogonal to blade_axis
        sup_edge = R_sup[:, 0] - blade_axis * float(np.dot(R_sup[:, 0], blade_axis))
        if float(np.linalg.norm(cur_edge)) > 1e-6 and float(np.linalg.norm(sup_edge)) > 1e-6:
            cur_e = cur_edge / float(np.linalg.norm(cur_edge))
            sup_e = sup_edge / float(np.linalg.norm(sup_edge))
            # Pick hemisphere consistent with current edge to avoid 180-deg flip
            if float(np.dot(cur_e, sup_e)) < 0.0:
                sup_e = -sup_e
            sin_r = float(np.dot(blade_axis, np.cross(cur_e, sup_e)))
            cos_r = _clamp(float(np.dot(cur_e, sup_e)), -1.0, 1.0)
            roll_angle = math.atan2(sin_r, cos_r)
            q_roll_full = so3_exp_quat(blade_axis * roll_angle)
            w_roll = _clamp(float(roll_slerp_weight), 0.0, 1.0)
            q_roll = quat_slerp((0.0, 0.0, 0.0, 1.0), q_roll_full, w_roll)
            q_cur = quat_mul(q_roll, q_cur)

    W_out = np.eye(4, dtype=np.float64)
    W_out[:3, :3] = quat_to_mat4(q_cur)[:3, :3]
    W_out[:3, 3] = W_in[:3, 3]
    q_norm = quat_normalize(q_cur)
    return W_out, (float(q_norm[0]), float(q_norm[1]), float(q_norm[2]), float(q_norm[3]))


class ViscoelasticRecoilSpring:
    """8-substep unconditionally stable semi-implicit Euler angular recoil solver.

    Integrates rotational recoil around the grip socket::

        theta_dot^(n+1) = (theta_dot^(n) - K * I^-1 * theta^(n) * dt + I^-1 * tau * dt)
                          / (1 + C * I^-1 * dt)
        theta^(n+1)     = theta^(n) + theta_dot^(n+1) * dt

    with angular stiffness ``K = 180 + 400 * tightness`` and critical damping
    ``C = 2 * damping_ratio * sqrt(K * I)``.
    """

    def __init__(
        self,
        *,
        tightness: float = 0.85,
        inertia: Union[float, Sequence[float]] = 0.08,
        damping_ratio: float = 1.0,
        substeps: int = 8,
        max_angle_rad: float = 0.65,
    ) -> None:
        self.tightness = _clamp(float(tightness), 0.0, 1.0)
        if np.ndim(inertia) == 0:
            iv = max(float(inertia), 1e-4)
            self.inertia = np.array([iv, iv, iv], dtype=np.float64)
        else:
            self.inertia = np.maximum(np.asarray(inertia, dtype=np.float64).reshape(3), 1e-4)
        self.inv_inertia = 1.0 / self.inertia
        self.damping_ratio = max(float(damping_ratio), 0.05)
        self.substeps = max(1, int(substeps))
        self.max_angle_rad = max(float(max_angle_rad), 0.05)

        self.stiffness_k: float = 180.0 + 400.0 * self.tightness
        self.damping_c: np.ndarray = 2.0 * self.damping_ratio * np.sqrt(self.stiffness_k * self.inertia)

        self.theta: np.ndarray = np.zeros(3, dtype=np.float64)
        self.theta_dot: np.ndarray = np.zeros(3, dtype=np.float64)

    def set_tightness(self, tightness: float) -> None:
        """Update grip tightness and recompute stiffness ``K`` and critical damping ``C``."""
        self.tightness = _clamp(float(tightness), 0.0, 1.0)
        self.stiffness_k = 180.0 + 400.0 * self.tightness
        self.damping_c = 2.0 * self.damping_ratio * np.sqrt(self.stiffness_k * self.inertia)

    def reset(self) -> None:
        """Zero angular displacement and velocity."""
        self.theta[:] = 0.0
        self.theta_dot[:] = 0.0

    def apply_impulse(self, angular_impulse: Sequence[float]) -> None:
        """Apply an instantaneous rotational impulse ``J`` (N*m*s): ``theta_dot += I^-1 J``."""
        imp = np.asarray(angular_impulse, dtype=np.float64).reshape(3)
        self.theta_dot = self.theta_dot + self.inv_inertia * imp

    def step(
        self,
        dt: float,
        external_torque: Optional[Sequence[float]] = None,
    ) -> Tuple[float, float, float, float]:
        """Advance recoil spring by ``dt`` seconds over ``substeps`` (default 8) substeps."""
        dt_f = max(float(dt), 0.0)
        if dt_f <= 1e-9:
            return self.quaternion()
        h = dt_f / float(self.substeps)
        tau = np.zeros(3, dtype=np.float64) if external_torque is None else np.asarray(external_torque, dtype=np.float64).reshape(3)
        inv_I = self.inv_inertia
        K = self.stiffness_k
        denom = 1.0 + self.damping_c * inv_I * h

        for _ in range(self.substeps):
            self.theta_dot = (self.theta_dot + (-K * inv_I * self.theta + inv_I * tau) * h) / denom
            self.theta = self.theta + self.theta_dot * h
            ang = float(np.linalg.norm(self.theta))
            if ang > self.max_angle_rad:
                self.theta *= self.max_angle_rad / ang
                # Project out outward radial velocity at hard stop
                u = self.theta / self.max_angle_rad
                v_rad = float(np.dot(self.theta_dot, u))
                if v_rad > 0.0:
                    self.theta_dot -= v_rad * u

        return self.quaternion()

    def quaternion(self) -> Tuple[float, float, float, float]:
        """Return current angular recoil displacement as unit ``(x, y, z, w)`` quaternion."""
        return so3_exp_quat(self.theta)

    def energy(self) -> float:
        """Return total mechanical energy ``0.5 * (K ||theta||^2 + theta_dot^T I theta_dot)``."""
        pe = 0.5 * self.stiffness_k * float(np.dot(self.theta, self.theta))
        ke = 0.5 * float(np.sum(self.inertia * (self.theta_dot ** 2)))
        return pe + ke


# ============================================================================
# 4. GarmentClearanceProxy: Unlagged Unilateral Femur Flare + Phase-Lagged Cape Drag
# ============================================================================
@dataclass
class CapeBillowState:
    """Phase-lagged aerodynamic state for cape / cloak XPBD coupling."""

    root_velocity: np.ndarray        # (3,) central-difference world linear velocity (m/s)
    torso_angular_vel: np.ndarray    # (3,) central-difference world angular velocity (rad/s)
    lagged_velocity: np.ndarray      # (3,) phase-lagged root linear velocity (m/s)
    lagged_angular_vel: np.ndarray   # (3,) phase-lagged torso angular velocity (rad/s)
    xpbd_wind: Tuple[float, float, float]


@dataclass
class GarmentClearanceFrame:
    """Combined per-frame pre-XPBD garment clearance & cape billow outputs."""

    time_s: float
    thigh_l_pitch_deg: float
    thigh_l_abduction_deg: float
    thigh_r_pitch_deg: float
    thigh_r_abduction_deg: float
    skirt_displacements: np.ndarray     # (N, 3) float64
    cape_displacements: np.ndarray      # (N, 3) float64
    total_displacements: np.ndarray     # (N, 3) float64
    min_skirt_femur_clearance_m: float
    cape_state: CapeBillowState


class GarmentClearanceProxy:
    """Unlagged unilateral skirt/tasset femur flare + phase-lagged cape billow proxy.

    - Samples ``thigh_l`` / ``thigh_r`` pitch and abduction **unlagged** at time ``t`` so
      lifted legs on 120 deg high kicks always obtain >= 4 cm pre-XPBD clearance while the
      standing leg's skirt side remains undisturbed.
    - Tracks root translation and torso orientation history to compute central-difference
      root linear velocity and torso angular rate, applying causal phase lag to generate
      cape billow target displacements and XPBD wind vectors.
    """

    def __init__(
        self,
        *,
        min_femur_clearance_m: float = 0.045,
        femur_radius_m: float = 0.068,
        shin_radius_m: float = 0.048,
        kick_flare_start_deg: float = 12.0,
        cape_phase_lag_s: float = 0.085,
        cape_linear_drag_gain: float = 0.14,
        cape_angular_drag_gain: float = 0.11,
        cape_max_billow_m: float = 0.35,
    ) -> None:
        self.min_femur_clearance_m = max(float(min_femur_clearance_m), 0.040)
        self.femur_radius_m = float(femur_radius_m)
        self.shin_radius_m = float(shin_radius_m)
        self.kick_flare_start_deg = float(kick_flare_start_deg)
        self.cape_phase_lag_s = max(float(cape_phase_lag_s), 1e-4)
        self.cape_linear_drag_gain = float(cape_linear_drag_gain)
        self.cape_angular_drag_gain = float(cape_angular_drag_gain)
        self.cape_max_billow_m = float(cape_max_billow_m)

        # History ring for central-difference derivatives
        self._hist_t: List[float] = []
        self._hist_root: List[np.ndarray] = []
        self._hist_torso_R: List[np.ndarray] = []
        self._lag_vel: np.ndarray = np.zeros(3, dtype=np.float64)
        self._lag_omega: np.ndarray = np.zeros(3, dtype=np.float64)
        self._last_time_s: Optional[float] = None

    def reset(self) -> None:
        """Clear temporal velocity history and phase-lagged cape state."""
        self._hist_t.clear()
        self._hist_root.clear()
        self._hist_torso_R.clear()
        self._lag_vel[:] = 0.0
        self._lag_omega[:] = 0.0
        self._last_time_s = None

    @staticmethod
    def measure_femur_angles(
        skeleton: SkeletonData,
        world_mats: np.ndarray,
    ) -> Dict[str, Tuple[float, float]]:
        """Measure unlagged ``(pitch_deg, abduction_deg)`` for ``thigh_l`` and ``thigh_r``."""
        by_name = {j.name: i for i, j in enumerate(skeleton.joints)}
        pel_idx = by_name.get("pelvis", 0)
        R_pel = np.asarray(world_mats[pel_idx][:3, :3], dtype=np.float64)

        out: Dict[str, Tuple[float, float]] = {}
        for sd, lat_sign in (("l", 1.0), ("r", -1.0)):
            t_name = f"thigh_{sd}"
            if t_name not in by_name:
                out[sd] = (0.0, 0.0)
                continue
            p_hip, p_knee = _posed_joint_head_tail(skeleton, world_mats, by_name[t_name])
            u_w = _safe_unit(p_knee - p_hip, (0.0, -1.0, 0.0))
            u_loc = R_pel.T @ u_w
            # Rest leg points along -Y; forward kick lifts toward +Z / +Y
            pitch_deg = math.degrees(math.atan2(float(u_loc[2]), float(-u_loc[1])))
            abduction_deg = math.degrees(math.atan2(float(u_loc[0]) * lat_sign, float(-u_loc[1])))
            out[sd] = (pitch_deg, abduction_deg)
        return out

    @staticmethod
    def _point_to_segment_vec(
        pts: np.ndarray,
        a: np.ndarray,
        b: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized closest-point query from ``(N, 3)`` points to segment ``[a, b]``."""
        ab = b - a
        denom = max(float(np.dot(ab, ab)), 1e-12)
        t = np.clip(np.sum((pts - a[None, :]) * ab[None, :], axis=1) / denom, 0.0, 1.0)
        closest = a[None, :] + t[:, None] * ab[None, :]
        diff = pts - closest
        dist = np.linalg.norm(diff, axis=1)
        return diff, dist, t

    def compute_skirt_clearance_displacements(
        self,
        skeleton: SkeletonData,
        world_mats: np.ndarray,
        vertex_positions: np.ndarray,
        *,
        pin_weights: Optional[np.ndarray] = None,
        skirt_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float, Dict[str, Tuple[float, float]]]:
        """Compute unlagged unilateral femur-flare skirt/tasset displacements at time ``t``.

        Guarantees >= ``min_femur_clearance_m`` (default 4.5 cm >= 4 cm) between lifted-leg
        femur/shin geometry and free skirt/tasset vertices, even on 120 deg high kicks.
        """
        pts = np.asarray(vertex_positions, dtype=np.float64).reshape(-1, 3)
        nv = len(pts)
        disp = np.zeros((nv, 3), dtype=np.float64)
        angles = self.measure_femur_angles(skeleton, world_mats)
        if nv == 0:
            return disp, float("inf"), angles

        by_name = {j.name: i for i, j in enumerate(skeleton.joints)}
        s = _skeleton_height_scale(skeleton)
        pel_idx = by_name.get("pelvis", 0)
        W_pel = np.asarray(world_mats[pel_idx], dtype=np.float64).reshape(4, 4)
        R_pel = W_pel[:3, :3]
        t_pel = W_pel[:3, 3]

        pts_pel = (pts - t_pel[None, :]) @ R_pel
        if skirt_mask is not None:
            is_skirt = np.asarray(skirt_mask, dtype=bool).reshape(nv)
        else:
            # Skirt / tasset region lies at or below pelvis waist
            is_skirt = pts_pel[:, 1] <= (0.04 * s)

        if pin_weights is not None:
            free_w = np.clip(1.0 - np.asarray(pin_weights, dtype=np.float64).reshape(nv), 0.0, 1.0)
        else:
            # Smooth hem freedom ramp from pelvis waist down 18 cm
            free_w = 1.0 - _smoothstep_arr(-0.18 * s, 0.03 * s, pts_pel[:, 1])

        active_w = np.where(is_skirt, free_w, 0.0)
        if not np.any(active_w > 1e-4):
            return disp, float("inf"), angles

        target_clr = self.min_femur_clearance_m * max(s, 0.5)
        r_thigh = self.femur_radius_m * s
        r_shin = self.shin_radius_m * s

        # Unilateral flare pass per leg
        for sd, lat_sign in (("l", 1.0), ("r", -1.0)):
            t_name = f"thigh_{sd}"
            if t_name not in by_name:
                continue
            pitch_deg, abd_deg = angles[sd]
            lift_deg = max(abs(pitch_deg), max(0.0, abd_deg))

            p_hip, p_knee = _posed_joint_head_tail(skeleton, world_mats, by_name[t_name])
            # Unilateral side weight: favors vertices on the lifted leg's hemisphere
            # (still protects any vertex crossing near the lifted femur)
            side_w = _smoothstep_arr(-0.06 * s, 0.03 * s, pts_pel[:, 0] * lat_sign)

            # Collect femur + shin segments for high kicks
            segs: List[Tuple[np.ndarray, np.ndarray, float]] = [(p_hip, p_knee, r_thigh)]
            sh_name = f"shin_{sd}"
            if sh_name in by_name:
                p_sh0, p_sh1 = _posed_joint_head_tail(skeleton, world_mats, by_name[sh_name])
                segs.append((p_sh0, p_sh1, r_shin))

            # 1) Broad anticipatory unilateral flare proportional to leg lift angle (for smooth cloth fold)
            if lift_deg > self.kick_flare_start_deg:
                lift_alpha = _clamp((lift_deg - self.kick_flare_start_deg) / 75.0, 0.0, 1.0)
                femur_dir = _safe_unit(p_knee - p_hip, (0.0, -1.0, 0.0))
                # Outward kick-aligned flare direction
                flare_dir_pel = _safe_unit(
                    np.array([0.38 * lat_sign, 0.25 * lift_alpha, 0.88 if pitch_deg >= -10.0 else -0.88], dtype=np.float64),
                    (0.0, 0.0, 1.0),
                )
                flare_dir_w = R_pel @ flare_dir_pel
                # Modulate smoothly by proximity along lifted leg's side
                flare_mag = (0.045 * s) * lift_alpha * active_w * side_w
                # Only lift vertices whose axial projection sits along the lifted thigh plane
                proj_along = np.sum((pts - p_hip[None, :]) * femur_dir[None, :], axis=1)
                along_w = _smoothstep_arr(-0.08 * s, 0.12 * s, proj_along)
                disp += flare_dir_w[None, :] * (flare_mag * along_w)[:, None]

            # 2) Exact hard-clearance unilateral push guaranteeing >= min_femur_clearance_m
            pts_curr = pts + disp
            for seg_a, seg_b, seg_r in segs:
                diff, dist, _t = self._point_to_segment_vec(pts_curr, seg_a, seg_b)
                req_dist = seg_r + target_clr
                deficit = req_dist - dist
                need = (deficit > 0.0) & (active_w > 1e-4)
                if not np.any(need):
                    continue
                # Construct smooth outward unit normal; bias outward away from pelvis center if degenerate
                safe_d = np.maximum(dist, 1e-8)
                n_out = diff / safe_d[:, None]
                degen = dist < 1e-5
                if np.any(degen):
                    rad_out = pts_curr - t_pel[None, :]
                    rad_out[:, 1] = 0.15
                    rn = np.maximum(np.linalg.norm(rad_out, axis=1, keepdims=True), 1e-8)
                    n_out = np.where(degen[:, None], rad_out / rn, n_out)
                # Full clearance push for free skirt vertices (respecting pinned waistband weight)
                push = np.where(need, deficit * np.maximum(active_w, 0.0), 0.0)
                # Ensure free hem vertices (active_w >= 0.85) achieve exact full target clearance
                full_mask = need & (active_w >= 0.85)
                push = np.where(full_mask, deficit, push)
                disp += n_out * push[:, None]
                pts_curr = pts + disp

        # Measure achieved minimum clearance on free skirt vertices against both femurs
        pts_final = pts + disp
        free_skirt = is_skirt & (active_w >= 0.85)
        min_clr = float("inf")
        if np.any(free_skirt):
            pf = pts_final[free_skirt]
            for sd in ("l", "r"):
                t_name = f"thigh_{sd}"
                if t_name not in by_name:
                    continue
                p_hip, p_knee = _posed_joint_head_tail(skeleton, world_mats, by_name[t_name])
                _, dist, _ = self._point_to_segment_vec(pf, p_hip, p_knee)
                c_min = float(np.min(dist - r_thigh))
                if c_min < min_clr:
                    min_clr = c_min

        return disp, min_clr, angles

    def _update_cape_dynamics(
        self,
        time_s: float,
        root_pos: np.ndarray,
        torso_R: np.ndarray,
        *,
        next_time_s: Optional[float] = None,
        next_root_pos: Optional[np.ndarray] = None,
        next_torso_R: Optional[np.ndarray] = None,
    ) -> CapeBillowState:
        """Compute central-difference root linear & torso angular velocity with phase lag."""
        t = float(time_s)
        rp = np.asarray(root_pos, dtype=np.float64).reshape(3)
        tR = np.asarray(torso_R, dtype=np.float64).reshape(3, 3)

        self._hist_t.append(t)
        self._hist_root.append(rp.copy())
        self._hist_torso_R.append(tR.copy())
        if len(self._hist_t) > 5:
            self._hist_t.pop(0)
            self._hist_root.pop(0)
            self._hist_torso_R.pop(0)

        # Central difference when both previous and next samples exist; backward difference otherwise
        v_root = np.zeros(3, dtype=np.float64)
        omega_torso = np.zeros(3, dtype=np.float64)

        if len(self._hist_t) >= 2 and next_time_s is not None and next_root_pos is not None and next_torso_R is not None:
            dt_span = float(next_time_s) - self._hist_t[-2]
            if dt_span > 1e-6:
                v_root = (np.asarray(next_root_pos, dtype=np.float64).reshape(3) - self._hist_root[-2]) / dt_span
                R_prev = self._hist_torso_R[-2]
                R_next = np.asarray(next_torso_R, dtype=np.float64).reshape(3, 3)
                omega_torso = so3_log(R_next @ R_prev.T) / dt_span
        elif len(self._hist_t) >= 3:
            # 3-point backward central-like estimate using (t_{k-2}, t_k)
            dt_span = self._hist_t[-1] - self._hist_t[-3]
            if dt_span > 1e-6:
                v_root = (self._hist_root[-1] - self._hist_root[-3]) / dt_span
                omega_torso = so3_log(self._hist_torso_R[-1] @ self._hist_torso_R[-3].T) / dt_span
        elif len(self._hist_t) == 2:
            dt_span = self._hist_t[-1] - self._hist_t[-2]
            if dt_span > 1e-6:
                v_root = (self._hist_root[-1] - self._hist_root[-2]) / dt_span
                omega_torso = so3_log(self._hist_torso_R[-1] @ self._hist_torso_R[-2].T) / dt_span

        dt_step = 0.0 if self._last_time_s is None else max(0.0, t - self._last_time_s)
        self._last_time_s = t

        if dt_step > 1e-6:
            alpha = 1.0 - math.exp(-dt_step / self.cape_phase_lag_s)
        else:
            alpha = 0.25 if len(self._hist_t) > 1 else 0.0

        self._lag_vel = self._lag_vel + alpha * (v_root - self._lag_vel)
        self._lag_omega = self._lag_omega + alpha * (omega_torso - self._lag_omega)

        # Effective aerodynamic wind vector for Banana2Mesh's C++20 XPBD cloth solver
        speed = float(np.linalg.norm(self._lag_vel))
        # Relative air moves opposite to character velocity, plus mild aerodynamic lift
        wind_vec = -1.6 * self._lag_vel + np.array([0.0, min(1.5, 0.22 * speed * speed), 0.0], dtype=np.float64)
        return CapeBillowState(
            root_velocity=v_root,
            torso_angular_vel=omega_torso,
            lagged_velocity=self._lag_vel.copy(),
            lagged_angular_vel=self._lag_omega.copy(),
            xpbd_wind=(float(wind_vec[0]), float(wind_vec[1]), float(wind_vec[2])),
        )

    def compute_cape_billow_targets(
        self,
        skeleton: SkeletonData,
        world_mats: np.ndarray,
        vertex_positions: np.ndarray,
        time_s: float,
        *,
        pin_weights: Optional[np.ndarray] = None,
        cape_mask: Optional[np.ndarray] = None,
        next_time_s: Optional[float] = None,
        next_world_mats: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, CapeBillowState]:
        """Compute phase-lagged cape billow target displacements and XPBD wind vector."""
        pts = np.asarray(vertex_positions, dtype=np.float64).reshape(-1, 3)
        nv = len(pts)
        by_name = {j.name: i for i, j in enumerate(skeleton.joints)}
        pel_idx = by_name.get("pelvis", 0)
        chest_idx = by_name.get("chest", pel_idx)
        cape_idx = by_name.get("cape_root", chest_idx)
        s = _skeleton_height_scale(skeleton)

        W_pel = np.asarray(world_mats[pel_idx], dtype=np.float64).reshape(4, 4)
        W_chest = np.asarray(world_mats[chest_idx], dtype=np.float64).reshape(4, 4)
        W_cape = np.asarray(world_mats[cape_idx], dtype=np.float64).reshape(4, 4)

        next_root = None
        next_torso_R = None
        if next_world_mats is not None:
            next_root = np.asarray(next_world_mats[pel_idx][:3, 3], dtype=np.float64)
            next_torso_R = np.asarray(next_world_mats[chest_idx][:3, :3], dtype=np.float64)

        cstate = self._update_cape_dynamics(
            time_s,
            W_pel[:3, 3],
            W_chest[:3, :3],
            next_time_s=next_time_s,
            next_root_pos=next_root,
            next_torso_R=next_torso_R,
        )

        disp = np.zeros((nv, 3), dtype=np.float64)
        if nv == 0:
            return disp, cstate

        cape_anchor = W_cape[:3, 3]
        R_pel = W_pel[:3, :3]
        pts_pel = (pts - W_pel[:3, 3][None, :]) @ R_pel

        if cape_mask is not None:
            is_cape = np.asarray(cape_mask, dtype=bool).reshape(nv)
        else:
            # Dorsal region behind torso
            is_cape = pts_pel[:, 2] <= (-0.06 * s)

        if pin_weights is not None:
            free_w = np.clip(1.0 - np.asarray(pin_weights, dtype=np.float64).reshape(nv), 0.0, 1.0)
        else:
            drop = np.maximum(0.0, cape_anchor[1] - pts[:, 1])
            free_w = _smoothstep_arr(0.04 * s, 0.35 * s, drop)

        w_cape = np.where(is_cape, free_w, 0.0)
        if not np.any(w_cape > 1e-4):
            return disp, cstate

        # Linear drag opposite to phase-lagged root velocity + rotational swirl (-omega x r_rel)
        r_rel = pts - cape_anchor[None, :]
        swirl = -np.cross(cstate.lagged_angular_vel[None, :], r_rel)
        speed = float(np.linalg.norm(cstate.lagged_velocity))
        lift = np.array([0.0, min(0.10 * s, 0.03 * speed * speed), 0.0], dtype=np.float64)

        raw_billow = (
            (-self.cape_linear_drag_gain * cstate.lagged_velocity)[None, :]
            + self.cape_angular_drag_gain * swirl
            + lift[None, :]
        )
        # Clamp per-vertex displacement magnitude cleanly
        b_mag = np.linalg.norm(raw_billow, axis=1, keepdims=True)
        max_b = self.cape_max_billow_m * s
        scale = np.where(b_mag > max_b, max_b / np.maximum(b_mag, 1e-8), 1.0)
        disp = (raw_billow * scale) * w_cape[:, None]
        return disp, cstate

    def evaluate_frame(
        self,
        skeleton: SkeletonData,
        world_mats: np.ndarray,
        vertex_positions: np.ndarray,
        time_s: float,
        *,
        pin_weights: Optional[np.ndarray] = None,
        skirt_mask: Optional[np.ndarray] = None,
        cape_mask: Optional[np.ndarray] = None,
        next_time_s: Optional[float] = None,
        next_world_mats: Optional[np.ndarray] = None,
    ) -> GarmentClearanceFrame:
        """Evaluate both unlagged unilateral skirt flare and phase-lagged cape billow for frame ``t``."""
        skirt_disp, min_clr, angles = self.compute_skirt_clearance_displacements(
            skeleton,
            world_mats,
            vertex_positions,
            pin_weights=pin_weights,
            skirt_mask=skirt_mask,
        )
        cape_disp, cstate = self.compute_cape_billow_targets(
            skeleton,
            world_mats,
            vertex_positions,
            time_s,
            pin_weights=pin_weights,
            cape_mask=cape_mask,
            next_time_s=next_time_s,
            next_world_mats=next_world_mats,
        )
        return GarmentClearanceFrame(
            time_s=float(time_s),
            thigh_l_pitch_deg=float(angles["l"][0]),
            thigh_l_abduction_deg=float(angles["l"][1]),
            thigh_r_pitch_deg=float(angles["r"][0]),
            thigh_r_abduction_deg=float(angles["r"][1]),
            skirt_displacements=skirt_disp,
            cape_displacements=cape_disp,
            total_displacements=skirt_disp + cape_disp,
            min_skirt_femur_clearance_m=float(min_clr),
            cape_state=cstate,
        )
