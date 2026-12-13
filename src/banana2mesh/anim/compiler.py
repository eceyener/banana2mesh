"""MotionScript (.b2m.anim) Compiler, Validator, Live XPBD Runner & AI Script Author.

Unifies all layers of the Banana2Mesh v1.4 declarative animation engine:
  1. Continuous seconds-based additive-prefix track sampling (`dsl.py`)
  2. Analytical 2-bone foot-locked locomotion & 45 deg ankle cone (`locomotion.py`)
  3. Multi-layer SO(3) compile-time/bake-time collision pipeline (`collision.py`)
  4. 19-station HandleProfile skinned finger-wrap, 2-hand stabilization & viscoelastic recoil (`grip_and_drape.py`)
  5. Unlagged unilateral femur skirt flare + phase-lagged cape drag -> C++20 XPBD (`grip_and_drape.py` + `physics.py`)
  6. Closed-loop AI MotionScript authoring (`author_motion_script`: LLM -> parse -> validate -> repair)
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from banana2mesh.anim.collision import (
    AllowContactWindow as ColAllowContactWindow,
    FrameClearanceCertificate,
    PoseCollisionPipeline,
    TorsoSuperellipsoidSDF,
    WeaponClearanceSolver,
)
from banana2mesh.anim.dsl import (
    MOTION_MACROS,
    MotionClipSpec,
    MotionEvent,
    parse_motion_file,
    parse_motion_script,
    sample_quat_additive,
    sample_vec3_additive,
)
from banana2mesh.anim.grip_and_drape import (
    GarmentClearanceProxy,
    HandGraspSolver,
    HandleProfile,
    ViscoelasticRecoilSpring,
    extract_handle_profile,
)
from banana2mesh.anim.locomotion import (
    FootLockLocomotion,
    OneEuroQuatFilter,
    decouple_wrist_rotation,
)
from banana2mesh.combat import (
    build_slash_trail_part,
    compute_wrist_aligned_socket,
    equip_weapon,
    prepare_weapon_mesh,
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
from banana2mesh.physics import (
    _choose_part_preset,
    _part_matches_sim_list,
    _sample_animation_clip,
    XpbdClothSolver,
    build_body_capsules,
    build_weapon_capsules,
    compute_pin_weights,
    resolve_material_preset,
    resolve_scene_penetration,
)
from banana2mesh.providers import DEFAULT_PROVIDER
from banana2mesh.rig import (
    BONE_NAMES,
    FINGER_NAMES,
    auto_rig_scene,
    compute_world_bone_matrices,
    euler_xyz_to_quat,
    quat_mul,
    quat_normalize,
    skin_part,
)


def _coerce_clip(clip_or_text: Union[MotionClipSpec, str, Path]) -> MotionClipSpec:
    if isinstance(clip_or_text, MotionClipSpec):
        return clip_or_text
    if isinstance(clip_or_text, Path):
        return parse_motion_file(clip_or_text)
    s = str(clip_or_text)
    if "\n" not in s and Path(s).is_file():
        return parse_motion_file(Path(s))
    return parse_motion_script(s)


def _convert_allow_contacts(spec: MotionClipSpec) -> List[ColAllowContactWindow]:
    out: List[ColAllowContactWindow] = []
    for win in spec.collision.allow_contacts:
        for pa, pb in win.pairs:
            out.append(
                ColAllowContactWindow(
                    prim_a=pa,
                    prim_b=pb,
                    t_start=float(win.t0),
                    t_end=float(win.t1),
                    exit_blend=float(win.exit_blend),
                )
            )
    return out


def _active_grip_state(spec: MotionClipSpec, t: float) -> Tuple[float, bool, float]:
    """Return `(tightness, two_handed, hilt_offset_m)` active at continuous time `t`."""
    if not spec.grip_keys:
        return 0.92, False, 0.0
    keys = sorted(spec.grip_keys, key=lambda k: k.time_s)
    chosen = keys[0]
    for k in keys:
        if k.time_s <= t + 1e-6:
            chosen = k
        else:
            break
    return float(chosen.tightness), bool(chosen.two_handed), float(chosen.hilt_offset_m)


@dataclass
class CompileReport:
    """Comprehensive diagnostic and certification summary for a compiled MotionScript clip."""

    ok: bool
    clip_name: str
    mode: str
    duration_s: float
    fps: int
    num_frames: int
    joints: int
    tracks: int
    max_penetration_mm: float
    max_deviation_deg: float
    max_foot_skate_mm: float
    unreachable_frames: int
    grip_penetration_mm: float
    certified_frames: int
    events: List[Dict[str, Any]] = field(default_factory=list)
    diagnostics: List[str] = field(default_factory=list)
    certificates: List[FrameClearanceCertificate] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "clip_name": self.clip_name,
            "mode": self.mode,
            "duration_s": round(float(self.duration_s), 4),
            "fps": int(self.fps),
            "num_frames": int(self.num_frames),
            "joints": int(self.joints),
            "tracks": int(self.tracks),
            "max_penetration_mm": round(float(self.max_penetration_mm), 4),
            "max_deviation_deg": round(float(self.max_deviation_deg), 3),
            "max_foot_skate_mm": round(float(self.max_foot_skate_mm), 4),
            "unreachable_frames": int(self.unreachable_frames),
            "grip_penetration_mm": round(float(self.grip_penetration_mm), 4),
            "certified_frames": int(self.certified_frames),
            "events": list(self.events),
            "diagnostics": list(self.diagnostics),
        }


def compile_motion_clip(
    scene: SceneModel,
    clip_or_text: Union[MotionClipSpec, str, Path],
    *,
    rig_profile: Optional[Mapping[str, Any]] = None,
    weapon_scene: Optional[SceneModel] = None,
    weapon_type: str = "katana",
    fps: Optional[int] = None,
    collision_mode: Optional[str] = None,
    smooth_filter: bool = True,
    decouple_wrists: bool = False,
    refine_weapon: bool = True,
    blade_length: Optional[float] = None,
) -> Tuple[AnimationClip, CompileReport]:
    """Compile a declarative MotionScript (`.b2m.anim`) into a verified 50-bone glTF 2.0 `AnimationClip`.

    Executes the full biomechanical pipeline:
      - Optional `pre_roll` equilibrium stepping before t=0
      - Continuous seconds-based additive-prefix track sampling ($C^2$ quintic / cubic / slerp)
      - Persistent world-space foot-locking + analytical 2-bone leg IK + 45 deg ankle cone
      - Variable-radius 19-station `HandleProfile` skinned finger-wrap (<= 0.25 mm) + 2-hand IK + viscoelastic recoil
      - Multi-layer SO(3) compile-time collision pipeline (`strict` / `auto` / `flex` + `allow_contact`)
      - Optional 4x sub-stepped Adaptive One-Euro quaternion filter
    """
    spec = _coerce_clip(clip_or_text)
    work = scene.clone()
    needs_rig = work.skeleton is None or any(
        len(p.V) > 0 and (p.JOINTS is None or p.WEIGHTS is None) for p in work.parts
    )
    if needs_rig:
        auto_rig_scene(work, rig_profile=rig_profile)
    assert work.skeleton is not None
    skel = work.skeleton

    eff_fps = max(int(fps if fps is not None else spec.fps_hint), 6)
    dt = 1.0 / float(eff_fps)
    dur = max(float(spec.duration), dt)
    n_frames = max(int(round(dur * float(eff_fps))) + 1, 2)
    times = np.linspace(0.0, dur, n_frames, dtype=np.float32)
    loop_dur = dur if spec.loop else None
    eff_mode = (collision_mode or spec.collision.mode or "auto").strip().lower()

    jmap = {j.name: i for i, j in enumerate(skel.joints)}
    all_joints = [j.name for j in skel.joints]

    # Prepare optional weapon handle profile & local blade segment
    handle_prof: Optional[HandleProfile] = None
    weapon_seg_hand_local: Optional[Tuple[np.ndarray, np.ndarray]] = None
    sec_grip_local = (0.0, -0.135, 0.0)
    grip_radius_m = 0.015
    w_prof = resolve_weapon_profile(weapon_type)
    eff_ulnar = w_prof.ulnar_deg

    if weapon_scene is not None:
        prep_w, w_an = prepare_weapon_mesh(
            weapon_scene,
            weapon_type=weapon_type,
            refine_proportions=refine_weapon,
            blade_length=blade_length,
        )
        handle_prof = extract_handle_profile(prep_w)
        grip_radius_m = float(w_an.grip_radius_m)
        sec_grip_local = tuple(float(v) for v in w_an.secondary_grip_local)  # type: ignore[assignment]
        # Compute blade segment in hand_r local frame for SO(3) weapon-vs-body clearance
        w_bind, _ = compute_world_bone_matrices(skel, pose=None)
        W_sock_bind = compute_wrist_aligned_socket(
            skel, "hand_r", w_bind, weapon_type=weapon_type, ulnar_deg=eff_ulnar, grip_radius_m=grip_radius_m
        )
        W_hand_inv = np.linalg.inv(w_bind[jmap["hand_r"]].astype(np.float64))
        L_sock = W_hand_inv @ W_sock_bind
        p_base_loc = (L_sock @ np.array([*w_an.blade_base_local, 1.0], dtype=np.float64))[:3]
        p_tip_loc = (L_sock @ np.array([*w_an.blade_tip_local, 1.0], dtype=np.float64))[:3]
        weapon_seg_hand_local = (p_base_loc, p_tip_loc)

    # Initialize solvers
    loco = FootLockLocomotion(skel)
    torso_sdf = TorsoSuperellipsoidSDF.fit_from_scene(work, skel)
    weapon_col = WeaponClearanceSolver(pivot_bone="shoulder_r", clearance_m=0.014) if weapon_seg_hand_local is not None else None
    col_allow = _convert_allow_contacts(spec)
    col_pipe = PoseCollisionPipeline(
        skel,
        scene=work,
        torso_sdf=torso_sdf,
        weapon_solver=weapon_col,
        mode=eff_mode,
        penetration_tol_m=float(spec.collision.penetration_tolerance_m),
        deviation_budget_deg=float(spec.collision.deviation_budget_deg),
        allow_contact=col_allow,
        max_alternating_passes=min(max(int(spec.collision.iteration_budget // 2), 2), 4),
    )
    grasp_solver = HandGraspSolver(target_penetration_m=0.00025, max_refine_passes=3)
    recoil_spring = ViscoelasticRecoilSpring(tightness=0.90)
    filters: Dict[str, OneEuroQuatFilter] = (
        {jn: OneEuroQuatFilter(min_cutoff=5.5, beta=0.35, d_cutoff=10.0, substeps=4) for jn in all_joints}
        if smooth_filter
        else {}
    )

    # Cache skinned grasp solve per (side, tightness_bucket) so per-frame compile stays blazingly fast
    grasp_cache: Dict[Tuple[str, int], Tuple[Dict[str, Tuple[float, float, float, float]], float]] = {}

    def _get_grasp_quats(side: str, tightness: float) -> Tuple[Dict[str, Tuple[float, float, float, float]], float]:
        key = (side, int(round(tightness * 20.0)))
        if key not in grasp_cache:
            if handle_prof is not None:
                res = grasp_solver.solve_grasp(
                    skel, handle_prof, scene=work, side=side, tightness=tightness
                )
                grasp_cache[key] = (res.finger_quats, float(res.max_penetration_m))
            else:
                from banana2mesh.combat import compute_fitted_hand_pose

                eulers = compute_fitted_hand_pose(grip_radius_m, side=side, style="power")
                quats = {jn: euler_xyz_to_quat(*ang) for jn, ang in eulers.items() if jn in jmap}
                grasp_cache[key] = (quats, 0.0)
        return grasp_cache[key]

    # Optional pre-roll equilibrium stepping (t < 0 holding t=0 state)
    if float(spec.pre_roll) > 1e-4:
        n_pre = max(int(round(float(spec.pre_roll) / dt)), 1)
        for _ in range(n_pre):
            recoil_spring.step(dt)

    # Sort grip impulses so each triggers once when clock crosses its timestamp
    impulse_keys = [k for k in spec.grip_keys if sum(x * x for x in k.impulse_nm) > 1e-8]
    fired_impulses: set[int] = set()

    pelvis_idx = jmap.get("pelvis", 0)
    pelvis_rest = np.array(skel.joints[pelvis_idx].translation, dtype=np.float64)
    pelvis_trans = np.zeros((n_frames, 3), dtype=np.float32)
    rot_buffers: Dict[str, np.ndarray] = {jn: np.zeros((n_frames, 4), dtype=np.float32) for jn in all_joints}
    prev_q: Dict[str, np.ndarray] = {}

    # Track diagnostics across frames
    max_pen_m = 0.0
    max_dev_deg = 0.0
    max_skate_m = 0.0
    unreachable_cnt = 0
    max_grip_pen_m = 0.0
    certified_cnt = 0
    all_diags: List[str] = []
    certs: List[FrameClearanceCertificate] = []
    strict_ok = True

    has_foot_cmds = len(spec.foot_commands) > 0
    prev_locked_ankle: Dict[str, np.ndarray] = {}

    for fi, t_val in enumerate(times):
        t = float(t_val)
        q_frame: Dict[str, Tuple[float, float, float, float]] = {}

        # 1. Sample continuous additive-prefix joint tracks
        for jn in all_joints:
            q_delta = sample_quat_additive(spec.tracks, jn, t, loop_duration=loop_dur)
            q_frame[jn] = q_delta

        # Root stage translation & rotation
        root_off = sample_vec3_additive(spec.tracks, "root.pos", t, loop_duration=loop_dur)
        stage_pos = sample_vec3_additive(spec.tracks, "stage.position", t, loop_duration=loop_dur)
        root_off = (root_off[0] + stage_pos[0], root_off[1] + stage_pos[1], root_off[2] + stage_pos[2])

        stage_rot = sample_quat_additive(spec.tracks, "stage.orientation", t, loop_duration=loop_dur)
        if abs(stage_rot[3] - 1.0) > 1e-6 or (stage_rot[0] ** 2 + stage_rot[1] ** 2 + stage_rot[2] ** 2) > 1e-8:
            q_frame["pelvis"] = quat_normalize(quat_mul(stage_rot, q_frame["pelvis"]))

        # 2. Foot-Locked Analytical 2-Bone Leg IK (when foot commands exist)
        if has_foot_cmds:
            q_loco, root_off, l_diag = loco.evaluate_frame(
                t,
                base_root_offset=root_off,
                foot_commands=spec.foot_commands,
                quat_overrides=q_frame,
            )
            q_frame.update(q_loco)
            feet_d = l_diag.get("feet") or {}
            if not feet_d.get("l", {}).get("reachable", True) or not feet_d.get("r", {}).get("reachable", True):
                unreachable_cnt += 1
            skate_now = float(l_diag.get("max_locked_skate_m", 0.0))
            if skate_now > max_skate_m:
                max_skate_m = skate_now

        # 3. Hand IK targets (additive prefix `ik.hand.L` / `ik.hand.R` if authored)
        for sd, b_hand in (("l", "hand_l"), ("r", "hand_r")):
            pref = f"ik.hand.{sd.upper()}"
            if any(tn == pref or tn.startswith(f"{pref}.") for tn in spec.tracks):
                tgt_rel = sample_vec3_additive(spec.tracks, pref, t, loop_duration=loop_dur)
                w_cur, _ = compute_world_bone_matrices(skel, pose=None, root_offset=root_off, quat_overrides=q_frame)
                pel_w = w_cur[pelvis_idx, :3, 3].astype(np.float64)
                tgt_w = pel_w + np.array(tgt_rel, dtype=np.float64)
                ik_q = solve_arm_ik_2bone(
                    skel, w_cur, side=sd, target_palm_world=tgt_w, grip_radius_m=grip_radius_m, ik_weight=1.0, fk_quats=q_frame
                )
                q_frame.update(ik_q)

        # 4. Weapon Grip, 19-Station Skinned Finger Wrap, 2-Hand IK & Viscoelastic Recoil
        tightness, two_handed, _hilt_off = _active_grip_state(spec, t)
        for idx_imp, ik in enumerate(impulse_keys):
            if idx_imp not in fired_impulses and ik.time_s <= t + 1e-6:
                recoil_spring.apply_impulse(ik.impulse_nm)
                fired_impulses.add(idx_imp)
        recoil_spring.set_tightness(tightness)
        q_rec = recoil_spring.step(dt)
        if weapon_scene is not None and "hand_r" in jmap:
            q_frame["hand_r"] = quat_normalize(quat_mul(q_frame["hand_r"], q_rec))
            gq_r, gpen_r = _get_grasp_quats("r", tightness)
            q_frame.update(gq_r)
            max_grip_pen_m = max(max_grip_pen_m, gpen_r)

            if two_handed and "hand_l" in jmap:
                w_pre2h, _ = compute_world_bone_matrices(skel, pose=None, root_offset=root_off, quat_overrides=q_frame)
                W_sock = compute_wrist_aligned_socket(
                    skel, "hand_r", w_pre2h, weapon_type=weapon_type, ulnar_deg=eff_ulnar, grip_radius_m=grip_radius_m
                )
                t_palm = (W_sock @ np.array([sec_grip_local[0], sec_grip_local[1], sec_grip_local[2], 1.0], dtype=np.float64))[:3]
                t_axis = W_sock[:3, 1].copy()
                ik_l = solve_arm_ik_2bone(
                    skel, w_pre2h, side="l", target_palm_world=t_palm, target_grip_axis_world=t_axis,
                    grip_radius_m=grip_radius_m, ik_weight=1.0, fk_quats=q_frame
                )
                q_frame.update(ik_l)
                gq_l, gpen_l = _get_grasp_quats("l", tightness)
                q_frame.update(gq_l)
                max_grip_pen_m = max(max_grip_pen_m, gpen_l)

        # Optional forearm-decoupled wrist baking
        if decouple_wrists:
            for sd in ("l", "r"):
                fa, ha = f"forearm_{sd}", f"hand_{sd}"
                if fa in q_frame and ha in q_frame:
                    q_frame[ha] = decouple_wrist_rotation(q_frame[fa], q_frame[ha])

        # 5. Multi-Layer SO(3) Compile-Time / Bake-Time Collision Pipeline
        col_res = col_pipe.solve_frame(
            frame=fi,
            time_s=t,
            quat_overrides=q_frame,
            authored_quats=dict(q_frame),
            root_offset=root_off,
            weapon_segment_hand_local=weapon_seg_hand_local,
            weapon_radius_m=max(grip_radius_m, 0.015),
            hand_bone="hand_r",
            pivot_bone="shoulder_r",
            mode=eff_mode,
            dt=dt,
        )
        if eff_mode == "auto":
            q_frame.update(col_res.quat_overrides)
            # Re-lock support arm onto lower hilt after primary arm/weapon clearance so 2-hand grip stays < 0.5 mm!
            if weapon_scene is not None and two_handed and "hand_r" in jmap and "hand_l" in jmap:
                w_post, _ = compute_world_bone_matrices(skel, pose=None, root_offset=root_off, quat_overrides=q_frame)
                W_sock2 = compute_wrist_aligned_socket(
                    skel, "hand_r", w_post, weapon_type=weapon_type, ulnar_deg=eff_ulnar, grip_radius_m=grip_radius_m
                )
                t_palm2 = (W_sock2 @ np.array([sec_grip_local[0], sec_grip_local[1], sec_grip_local[2], 1.0], dtype=np.float64))[:3]
                t_axis2 = W_sock2[:3, 1].copy()
                ik_l2 = solve_arm_ik_2bone(
                    skel, w_post, side="l", target_palm_world=t_palm2, target_grip_axis_world=t_axis2,
                    grip_radius_m=grip_radius_m, ik_weight=1.0, fk_quats=q_frame
                )
                q_frame.update(ik_l2)
        if not col_res.ok and eff_mode == "strict":
            strict_ok = False
        max_pen_m = max(max_pen_m, float(col_res.max_penetration_m))
        max_dev_deg = max(max_dev_deg, float(col_res.max_deviation_deg))
        for d in col_res.diagnostics:
            all_diags.append(f"{spec.name}:{d.message}")
        if col_res.certificate is not None:
            certs.append(col_res.certificate)
            if col_res.certificate.verified:
                certified_cnt += 1

        # 6. Auto-ground pelvis if no explicit foot lock and foot dips below bind floor
        if not has_foot_cmds and ("foot_l" in jmap or "foot_r" in jmap):
            w_g, _ = compute_world_bone_matrices(skel, pose=None, root_offset=root_off, quat_overrides=q_frame)
            bind_min = min(float(skel.joints[jmap[fn]].world_head[1]) for fn in ("foot_l", "foot_r") if fn in jmap)
            cur_min = min(float(w_g[jmap[fn], 1, 3]) for fn in ("foot_l", "foot_r") if fn in jmap)
            if cur_min < bind_min - 0.002 or abs(root_off[1]) < 1e-5:
                root_off = (root_off[0], root_off[1] + (bind_min - cur_min), root_off[2])

        pelvis_trans[fi] = (pelvis_rest + np.array(root_off, dtype=np.float64)).astype(np.float32)

        # 7. Write hemisphere-continuous glTF rotation tracks (with optional One-Euro filter)
        for jn in all_joints:
            ji = jmap[jn]
            rest_q = skel.joints[ji].rotation
            q_delta = q_frame.get(jn, (0.0, 0.0, 0.0, 1.0))
            if smooth_filter and jn in filters:
                q_delta = filters[jn].filter(q_delta, dt)
            q_abs = np.array(quat_normalize(quat_mul(rest_q, q_delta)), dtype=np.float64)
            if jn in prev_q and float(np.dot(prev_q[jn], q_abs)) < 0.0:
                q_abs = -q_abs
            prev_q[jn] = q_abs
            rot_buffers[jn][fi] = q_abs.astype(np.float32)

    tracks: List[AnimationTrack] = [
        AnimationTrack(
            joint_index=pelvis_idx,
            path="translation",
            times=times.copy(),
            values=pelvis_trans,
        )
    ]
    for jn in all_joints:
        tracks.append(
            AnimationTrack(
                joint_index=jmap[jn],
                path="rotation",
                times=times.copy(),
                values=rot_buffers[jn],
            )
        )

    clip = AnimationClip(name=spec.name, tracks=tracks)
    events_out = [
        {"time_s": round(float(ev.time_s), 4), "name": ev.name, "params": dict(ev.params)}
        for ev in sorted(spec.events, key=lambda e: e.time_s)
    ]
    report = CompileReport(
        ok=strict_ok,
        clip_name=spec.name,
        mode=eff_mode,
        duration_s=dur,
        fps=eff_fps,
        num_frames=n_frames,
        joints=len(all_joints),
        tracks=len(tracks),
        max_penetration_mm=max_pen_m * 1000.0,
        max_deviation_deg=max_dev_deg,
        max_foot_skate_mm=max_skate_m * 1000.0,
        unreachable_frames=unreachable_cnt,
        grip_penetration_mm=max_grip_pen_m * 1000.0,
        certified_frames=certified_cnt,
        events=events_out,
        diagnostics=all_diags[:32],
        certificates=certs,
    )
    return clip, report


def validate_motion_script(
    clip_or_text: Union[MotionClipSpec, str, Path],
    scene: Optional[SceneModel] = None,
    *,
    rig_profile: Optional[Mapping[str, Any]] = None,
    weapon_scene: Optional[SceneModel] = None,
    weapon_type: str = "katana",
    fps: int = 24,
    mode: Optional[str] = None,
) -> CompileReport:
    """Validate a `.b2m.anim` script against a character rig (or a default parametric mannequin if `scene=None`)."""
    if scene is None:
        from banana2mesh import BodyParams, character

        scene, rig_profile = character.build_character(
            BodyParams.female_anime(), hair=None, outfit=None, separate_head=True, auto_fit=False
        )
    _clip, report = compile_motion_clip(
        scene,
        clip_or_text,
        rig_profile=rig_profile,
        weapon_scene=weapon_scene,
        weapon_type=weapon_type,
        fps=fps,
        collision_mode=mode,
    )
    return report


def bake_clip_to_scene(
    scene: SceneModel,
    clip_or_text: Union[MotionClipSpec, str, Path],
    *,
    rig_profile: Optional[Mapping[str, Any]] = None,
    weapon_scene: Optional[SceneModel] = None,
    weapon_type: str = "katana",
    fps: Optional[int] = None,
    collision_mode: Optional[str] = None,
    refine_weapon: bool = True,
    blade_length: Optional[float] = None,
) -> Tuple[SceneModel, CompileReport]:
    """Auto-rig, optionally equip weapon in bind pose, compile MotionScript, and embed glTF 2.0 clip."""
    work = scene.clone()
    if weapon_scene is not None:
        work, _ = equip_weapon(
            work,
            weapon_scene,
            rig_profile=rig_profile,
            weapon_type=weapon_type,
            bone_name="hand_r",
            refine_proportions=refine_weapon,
            blade_length=blade_length,
            pose=None,
            two_hand_ik=False,
        )
    else:
        needs_rig = work.skeleton is None or any(
            len(p.V) > 0 and (p.JOINTS is None or p.WEIGHTS is None) for p in work.parts
        )
        if needs_rig:
            auto_rig_scene(work, rig_profile=rig_profile)

    clip, report = compile_motion_clip(
        work,
        clip_or_text,
        rig_profile=rig_profile,
        weapon_scene=weapon_scene,
        weapon_type=weapon_type,
        fps=fps,
        collision_mode=collision_mode,
        refine_weapon=refine_weapon,
        blade_length=blade_length,
    )
    work.animations.append(clip)
    return work, report


def simulate_motionscript_sequence(
    scene: SceneModel,
    clip_or_text: Union[MotionClipSpec, str, Path],
    *,
    rig_profile: Optional[Mapping[str, Any]] = None,
    weapon_scene: Optional[SceneModel] = None,
    weapon_type: str = "katana",
    fps: float = 24.0,
    wind: Tuple[float, float, float] = (2.2, 0.25, -0.8),
    warmup_steps: int = 16,
    sim_parts: Sequence[str] = ("hair", "outfit"),
    slash_trail: bool = False,
    trail_window: int = 6,
    collision_mode: Optional[str] = None,
    refine_weapon: bool = True,
    blade_length: Optional[float] = None,
    anti_penetration: bool = True,
    use_dqs: bool = True,
) -> Iterator[SceneModel]:
    """Stream live MotionScript frames with Unlagged Femur Skirt Flare + Phase-Lagged Cape Drag + C++20 XPBD + Anti-Penetration."""
    spec = _coerce_clip(clip_or_text)
    work = scene.clone()

    blade_base_local = np.array([0.0, 0.08, 0.0, 1.0], dtype=np.float64)
    blade_tip_local = np.array([0.0, 1.12, 0.0, 1.0], dtype=np.float64)
    sec_local = (0.0, -0.135, 0.0)
    grip_radius_m = 0.015
    eff_ulnar = resolve_weapon_profile(weapon_type).ulnar_deg

    if weapon_scene is not None:
        work, eq_info = equip_weapon(
            work,
            weapon_scene,
            rig_profile=rig_profile,
            weapon_type=weapon_type,
            bone_name="hand_r",
            refine_proportions=refine_weapon,
            blade_length=blade_length,
            pose=None,
            two_hand_ik=False,
        )
        grip_radius_m = float(eq_info["grip_radius_m"])
        sec_local = tuple(float(v) for v in eq_info["secondary_grip_local"])  # type: ignore[assignment]
        blade_base_local = np.array([*eq_info["blade_base_local"], 1.0], dtype=np.float64)
        blade_tip_local = np.array([*eq_info["blade_tip_local"], 1.0], dtype=np.float64)
        eff_ulnar = float(eq_info["ulnar_deg"])
    else:
        needs_rig = work.skeleton is None or any(
            len(p.V) > 0 and (p.JOINTS is None or p.WEIGHTS is None) for p in work.parts
        )
        if needs_rig:
            auto_rig_scene(work, rig_profile=rig_profile)

    assert work.skeleton is not None
    skel = work.skeleton

    clip, _report = compile_motion_clip(
        work,
        spec,
        rig_profile=rig_profile,
        weapon_scene=weapon_scene,
        weapon_type=weapon_type,
        fps=int(round(fps)),
        collision_mode=collision_mode,
        refine_weapon=refine_weapon,
        blade_length=blade_length,
    )

    dt = 1.0 / max(float(fps), 1.0)
    n_frames = max(int(round(float(spec.duration) * float(fps))), 2)

    hp = resolve_material_preset("anime_hair")
    cp = resolve_material_preset("silk_cape")
    sp = resolve_material_preset("pleated_skirt")

    has_separate_head = any(p.name.lower() == "head" for p in work.parts)
    head_bone_idx = skel.joint_index("head") if "head" in {j.name for j in skel.joints} else None

    pin_map: Dict[int, np.ndarray] = {}
    preset_map: Dict[int, Any] = {}
    for idx, bpart in enumerate(work.parts):
        if len(bpart.V) == 0 or not _part_matches_sim_list(bpart.name, sim_parts):
            continue
        pins = compute_pin_weights(bpart, skel, part_kind=bpart.name)
        if float(np.min(pins)) >= 0.999:
            continue
        pin_map[idx] = pins
        preset_map[idx] = _choose_part_preset(bpart.name, bpart, skel, hp, cp, sp)

    garment_proxy = GarmentClearanceProxy(
        min_femur_clearance_m=float(spec.garment.thigh_clearance_m),
        cape_phase_lag_s=float(spec.garment.lag_tau_s),
    )

    def _eval_w(frame_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        t = frame_idx * dt
        q_ov, t_ov = _sample_animation_clip(skel, clip, t)
        return compute_world_bone_matrices(skel, pose=None, quat_overrides=q_ov, translation_overrides=t_ov)

    def _weapon_caps(w_m: np.ndarray) -> List[Any]:
        if weapon_scene is None:
            return []
        W_sock = compute_wrist_aligned_socket(
            skel, "hand_r", w_m, weapon_type=weapon_type, ulnar_deg=eff_ulnar, grip_radius_m=grip_radius_m
        )
        b0 = (W_sock @ blade_base_local)[:3]
        b1 = (W_sock @ blade_tip_local)[:3]
        h0 = (W_sock @ np.array([sec_local[0], sec_local[1], sec_local[2], 1.0], dtype=np.float64))[:3]
        return build_weapon_capsules(b0, b1, hilt_end_world=h0)

    solvers: Dict[int, XpbdClothSolver] = {}
    trail_hist: List[Tuple[np.ndarray, np.ndarray]] = []
    try:
        w0, s0 = _eval_w(0)
        caps0 = build_body_capsules(skel, w0, extra_margin=0.012) + _weapon_caps(w0)
        for idx, pins in pin_map.items():
            sk0 = skin_part(work.parts[idx], s0, use_dqs=use_dqs)
            cfg0 = preset_map[idx].to_c_config(gravity=(0.0, -9.81, 0.0), wind=wind, floor_y=0.0)
            slv = XpbdClothSolver(rest_pos=sk0.V, tris=sk0.F, pin_weights=pins, config=cfg0)
            slv.set_capsules(caps0)
            slv.set_targets(sk0.V)
            if warmup_steps > 0:
                slv.step(dt=dt, n_frames=int(warmup_steps))
            solvers[idx] = slv

        for fi in range(n_frames):
            t = fi * dt
            w_m, s_m = _eval_w(fi)
            w_next, _ = _eval_w(min(fi + 1, n_frames - 1))
            w_caps = _weapon_caps(w_m)
            caps = build_body_capsules(skel, w_m, extra_margin=0.012) + w_caps

            frame_parts: List[MeshPart] = []
            for idx, bpart in enumerate(work.parts):
                low = bpart.name.lower()
                is_head = low == "head"
                posed_p = skin_part(
                    bpart,
                    s_m,
                    use_dqs=use_dqs,
                    preserve_normals=is_head,
                    head_bone_idx=head_bone_idx if (low == "body" and not has_separate_head) else None,
                )
                if idx in solvers:
                    pins = pin_map[idx]
                    eff_wind = wind
                    target_v = posed_p.V
                    if "outfit" in low or "skirt" in low or "cape" in low:
                        # Unlagged unilateral femur skirt flare + phase-lagged cape velocity drag
                        g_frame = garment_proxy.evaluate_frame(
                            skel, w_m, posed_p.V, t,
                            pin_weights=pins,
                            next_time_s=(fi + 1) * dt,
                            next_world_mats=w_next,
                        )
                        target_v = (posed_p.V.astype(np.float64) + g_frame.skirt_displacements).astype(np.float32)
                        cw = g_frame.cape_state.xpbd_wind
                        eff_wind = (wind[0] + cw[0], wind[1] + cw[1], wind[2] + cw[2])

                    slv = solvers[idx]
                    cfg = preset_map[idx].to_c_config(gravity=(0.0, -9.81, 0.0), wind=eff_wind, floor_y=0.0)
                    slv.set_config(cfg)
                    slv.set_capsules(caps)
                    slv.set_targets(target_v)
                    slv.step(dt=dt, n_frames=1)
                    posed_p.V = slv.get_positions()
                    recompute_normals_and_tangents(posed_p, recompute_tangents=True)
                frame_parts.append(posed_p)

            f_scene = SceneModel(
                parts=frame_parts,
                source_path=work.source_path,
                skeleton=skel.clone(),
                animations=[a.clone() for a in work.animations],
            )
            if anti_penetration:
                pw_map = {f_scene.parts[idx].name: pins for idx, pins in pin_map.items()}
                resolve_scene_penetration(
                    f_scene,
                    skel,
                    w_m,
                    extra_capsules=w_caps if w_caps else None,
                    pin_weights_map=pw_map,
                    capsule_margin=0.004,
                    clearance=0.004,
                    relax_iters=4,
                )

            if slash_trail and weapon_scene is not None:
                W_sock = compute_wrist_aligned_socket(
                    skel, "hand_r", w_m, weapon_type=weapon_type, ulnar_deg=eff_ulnar, grip_radius_m=grip_radius_m
                )
                b0 = (W_sock @ blade_base_local)[:3]
                b1 = (W_sock @ blade_tip_local)[:3]
                trail_hist.append((b0, b1))
                if len(trail_hist) > max(int(trail_window), 3):
                    trail_hist.pop(0)
                tp = build_slash_trail_part(trail_hist, min_speed_m_s=1.8, name="slash_trail")
                if tp is not None:
                    f_scene.parts.append(tp)

            yield f_scene
    finally:
        for slv in solvers.values():
            slv.close()


# ============================================================================
# Closed-Loop AI MotionScript Authoring (Gemini -> Parse -> Validate -> Repair)
# ============================================================================
MOTIONSCRIPT_AUTHOR_GUIDE = """You are an expert 3D martial-arts & character biomechanical animator writing Banana2Mesh MotionScript (`.b2m.anim`).
Return ONLY valid `.b2m.anim` text (no prose, no markdown fences).

SIGN RULES (50-bone skeleton, bind pose faces +Z, +Y up, +X character's LEFT, -X character's RIGHT):
- Around +X (rx deg): +rx bows torso/head forward; for hanging limbs (-Y): -rx swings arm/thigh FORWARD (+Z) or bends elbow forward; +rx bends knee BACKWARD (-Z) or pulls limb behind torso.
- Around +Y (ry deg): +ry turns toward character's LEFT (+X); -ry turns toward RIGHT (-X).
- Around +Z (rz deg): for hanging limbs (-Y): +rz swings LEFT limb OUTWARD (+X) / RIGHT limb INWARD; -rz swings RIGHT limb OUTWARD (-X).

CORE BONES: pelvis, spine, chest, neck, head, shoulder_l, upper_arm_l, forearm_l, hand_l, shoulder_r, upper_arm_r, forearm_r, hand_r, thigh_l, shin_l, foot_l, thigh_r, shin_r, foot_r.
HAND PRESETS: open, relaxed, sword_grip, lantern_grip, fist, point, peace, spell_cast.
BUILT-IN MACROS: strike.punch(side: R|L, reach: 0.45, chamber: 0.18, axial_turn: 32), strike.slash(side: R|L, arc: diagonal|horizontal|overhead, two_handed: true|false, power: 1.0), strike.kick(side: L|R, kind: roundhouse|side|front, height: 1.15), stance.guard(style: martial|chudan|jodan|crouch_land, two_handed: false), loco.step(side: L|R, stride: 0.45, lift: 0.14).

SYNTAX EXAMPLE:
clip "hero_kick" {
  duration: 2.2s;
  loop: true;
  pre_roll: 0.15s;
  fps: 24;
  collision { mode: auto; iteration_budget: 8; penetration_tolerance: 0.003m; deviation_budget: 12deg; }
  garments { profile: heavy_cloak; thigh_clearance: 0.048m; cape_drag: 0.82; skirt_flare_limit: 58deg; }
  timeline {
    phase "guard" {
      duration: 0.35s;
      easing: quintic;
      parallel {
        macro stance.guard(style: martial, two_handed: false);
        foot.lock(both);
      }
    }
    phase "kick" {
      duration: 0.65s;
      easing: quintic;
      parallel {
        foot.release(L);
        foot.lock(R);
        macro strike.kick(side: L, kind: side, height: 1.15);
        event("impact_kick", power: 1.0);
      }
    }
    phase "recover" {
      duration: 1.20s;
      easing: quintic;
      parallel {
        macro stance.guard(style: martial, two_handed: false);
        foot.lock(both);
      }
    }
  }
}"""


def _strip_code_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_.-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def author_motion_script(
    motion_prompt: str,
    *,
    scene: Optional[SceneModel] = None,
    reference_sheet: Optional[Union[Path, str]] = None,
    weapon_type: Optional[str] = None,
    provider_name: str = DEFAULT_PROVIDER,
    model: str = "gemini-3.5-flash",
    max_repairs: int = 2,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Ask Gemini to author a `.b2m.anim` MotionScript (optionally conditioned on a reference image),
    then parse & biomechanically validate it in a closed self-repair loop!
    """
    user_msg = (
        f"Choreograph a rich, athletic, expressive MotionScript (`.b2m.anim`) for:\n"
        f"{motion_prompt}\n"
        + (f"Weapon equipped: {weapon_type}. Use grip(...) and strike/guard phases cleanly.\n" if weapon_type else "")
        + "Ensure natural weight transfer, distinct anticipation -> strike/peak -> follow-through -> recovery phases, "
        "foot.lock / foot.release hygiene, and readable silhouette angles."
    )

    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "model": model,
            "motion_prompt": motion_prompt,
            "reference_sheet": str(reference_sheet) if reference_sheet else None,
            "est_cost_usd": 0.002,
            "system_guide_chars": len(MOTIONSCRIPT_AUTHOR_GUIDE),
            "prompt": user_msg,
        }

    from google.genai import types
    from banana2mesh.motion import VISION_MODEL_FALLBACKS, _resolve_gemini_vision_client

    client = _resolve_gemini_vision_client(provider_name=provider_name)
    models_to_try = [model] + [m for m in VISION_MODEL_FALLBACKS if m != model]

    def _call_llm(parts: List[Any]) -> str:
        last_err: Optional[Exception] = None
        for m_name in models_to_try:
            try:
                resp = client.models.generate_content(
                    model=m_name,
                    contents=parts,
                    config=types.GenerateContentConfig(temperature=0.25),
                )
                txt = getattr(resp, "text", None) or ""
                if txt:
                    return _strip_code_fences(txt)
            except Exception as exc:
                last_err = exc
                if any(tok in str(exc) for tok in ("404", "NOT_FOUND", "503")):
                    continue
                raise
        raise RuntimeError(f"AI MotionScript authoring failed: {last_err}")

    base_parts: List[Any] = [MOTIONSCRIPT_AUTHOR_GUIDE]
    if reference_sheet is not None and Path(reference_sheet).is_file():
        base_parts.append("Visual choreography reference sheet to translate into biomechanical phases:")
        base_parts.append(types.Part.from_bytes(data=Path(reference_sheet).read_bytes(), mime_type="image/png"))
    base_parts.append(user_msg)

    script_text = _call_llm(base_parts)
    last_report: Optional[CompileReport] = None
    attempts = 0

    for attempt in range(max_repairs + 1):
        attempts = attempt + 1
        try:
            spec = parse_motion_script(script_text)
            rep = validate_motion_script(spec, scene=scene, weapon_type=weapon_type or "katana", fps=16)
            last_report = rep
            if rep.ok and rep.unreachable_frames == 0:
                return {
                    "ok": True,
                    "attempts": attempts,
                    "script": script_text,
                    "validation": rep.to_dict(),
                }
            feedback = (
                f"Validation reported issues: unreachable_frames={rep.unreachable_frames}, "
                f"max_penetration_mm={rep.max_penetration_mm:.2f}, diagnostics={rep.diagnostics[:5]}. "
                "Please repair the `.b2m.anim` script and return ONLY the fixed script."
            )
        except Exception as exc:
            feedback = f"Parser error: {exc}. Fix the `.b2m.anim` syntax and return ONLY valid `.b2m.anim` text."

        if attempt < max_repairs:
            script_text = _call_llm(base_parts + [f"Previous draft:\n{script_text}\n\n{feedback}"])

    return {
        "ok": bool(last_report is not None),
        "attempts": attempts,
        "script": script_text,
        "validation": last_report.to_dict() if last_report else None,
    }


__all__ = [
    "CompileReport",
    "MOTIONSCRIPT_AUTHOR_GUIDE",
    "compile_motion_clip",
    "validate_motion_script",
    "bake_clip_to_scene",
    "simulate_motionscript_sequence",
    "author_motion_script",
]
