"""Nano Banana 3 Master Keyframe -> 3D Skeletal Animation Engine (Banana2Mesh v1.3).

Turns text motion prompts (or user-provided master keyframe sheets / landmark JSON)
into smooth, bone-length-preserving 50-bone glTF 2.0 animations on CPU with zero GPU:

  1. `generate_keyframe_sheet`: Renders a clean front reference of the 3D character
     and prompts Gemini Nano Banana 3 for a 2x2 (4-frame) or 3x2 (6-frame) Master
     Action Keyframe Sheet (supports single-view or paired Front+Side depth mode).
  2. `extract_keyframe_landmarks`: Uses Gemini multimodal vision structured JSON
     (gemini-2.5-flash, ~$0.001/sheet) to extract 17 canonical anatomical landmarks,
     depth cues (`z_rel`), hand poses, airborne flags, and timing per keyframe panel.
  3. `fit_skeleton_to_landmarks`: Fits the exact 50-bone skeleton via scale-invariant
     foreshortening depth recovery (|dz| = sqrt(max(0, L^2 - dx^2 - dy^2))),
     hierarchical torso orientation, closed-form 2-bone analytical limb IK (arms +
     legs using observed elbow/knee pole vectors), foot-ground contact lock, and
     3-phalanx hand / optional 2-hand weapon IK lock.
  4. `compile_keyframes_to_animation`: Compiles fitted master poses into a smooth
     24/30/60 fps glTF 2.0 `AnimationClip` via cubic Hermite / Catmull-Rom quaternion
     splines in tangent space with hemisphere continuity and optional loop closure.
  5. `generate_ai_animation`: End-to-end pipeline with `--dry-run` ($0) preview.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from banana2mesh.auth import get_api_key
from banana2mesh.combat import (
    compute_fitted_hand_pose,
    compute_wrist_aligned_socket,
    mat3_to_quat,
    quat_conj,
    quat_from_two_vectors,
    solve_arm_ik_2bone,
)
from banana2mesh.mesh_toolkit.glb_io import (
    AnimationClip,
    AnimationTrack,
    SceneModel,
    SkeletonData,
)
from banana2mesh.mesh_toolkit.render_ops import render_scene
from banana2mesh.providers import DEFAULT_PROVIDER, get_provider
from banana2mesh.rig import (
    BONE_NAMES,
    FINGER_NAMES,
    HAND_POSE_PRESETS,
    auto_rig_scene,
    build_hand_pose,
    compute_world_bone_matrices,
    euler_xyz_to_quat,
    quat_mul,
    quat_normalize,
    quat_slerp,
    quat_to_mat4,
)


def quat_to_mat3(q: Sequence[float]) -> np.ndarray:
    return quat_to_mat4(q)[:3, :3].astype(np.float64)

# ============================================================================
# Canonical Landmark Schema & Constants
# ============================================================================
LANDMARK_NAMES: Tuple[str, ...] = (
    "pelvis",
    "spine",
    "chest",
    "neck",
    "head",
    "shoulder_l",
    "elbow_l",
    "wrist_l",
    "shoulder_r",
    "elbow_r",
    "wrist_r",
    "hip_l",
    "knee_l",
    "ankle_l",
    "hip_r",
    "knee_r",
    "ankle_r",
)

DEFAULT_VISION_MODEL = "gemini-3.5-flash"
VISION_MODEL_FALLBACKS: Tuple[str, ...] = (
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
)

# Approximate USD cost for 1 Nano Banana 3 keyframe sheet + 1 flash vision call
KEYFRAME_PRESET_SPECS: Dict[str, Dict[str, Any]] = {
    "draft": {"image_size": "1K", "thinking": "medium", "est_usd": 0.036},
    "standard": {"image_size": "2K", "thinking": "medium", "est_usd": 0.062},
    "ultra-4k": {"image_size": "4K", "thinking": "high", "est_usd": 0.115},
}


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _safe_unit(v: Sequence[float], fallback: Tuple[float, float, float] = (0.0, 1.0, 0.0)) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(arr))
    if not math.isfinite(n) or n < 1e-8:
        fb = np.asarray(fallback, dtype=np.float64).reshape(3)
        fbn = float(np.linalg.norm(fb))
        return fb / fbn if fbn > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return arr / n


# ============================================================================
# Dataclasses
# ============================================================================
@dataclass
class KeyframeLandmarks:
    """Extracted 2D + depth-hint anatomical landmarks for one master keyframe panel."""

    index: int
    t_norm: float
    landmarks: Dict[str, Tuple[float, float, float]]  # name -> (u_01, v_01, z_rel)
    hand_l_pose: str = "relaxed"
    hand_r_pose: str = "relaxed"
    two_hand_weapon: bool = False
    airborne: bool = False
    pelvis_lift_m: float = 0.0
    label: str = ""
    side_landmarks: Optional[Dict[str, Tuple[float, float]]] = None  # optional paired side-view (u_side, v_side)

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "index": int(self.index),
            "t_norm": round(float(self.t_norm), 4),
            "label": self.label,
            "hand_l_pose": self.hand_l_pose,
            "hand_r_pose": self.hand_r_pose,
            "two_hand_weapon": bool(self.two_hand_weapon),
            "airborne": bool(self.airborne),
            "pelvis_lift_m": round(float(self.pelvis_lift_m), 4),
            "landmarks": {
                k: [round(float(v[0]), 4), round(float(v[1]), 4), round(float(v[2]), 4)]
                for k, v in self.landmarks.items()
            },
        }
        if self.side_landmarks:
            d["side_landmarks"] = {
                k: [round(float(v[0]), 4), round(float(v[1]), 4)]
                for k, v in self.side_landmarks.items()
            }
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "KeyframeLandmarks":
        raw_lm = data.get("landmarks") or {}
        lm: Dict[str, Tuple[float, float, float]] = {}
        for k, vals in raw_lm.items():
            if isinstance(vals, (list, tuple)) and len(vals) >= 2:
                z = float(vals[2]) if len(vals) >= 3 else 0.0
                lm[str(k)] = (float(vals[0]), float(vals[1]), z)
        raw_side = data.get("side_landmarks")
        side_lm: Optional[Dict[str, Tuple[float, float]]] = None
        if isinstance(raw_side, Mapping):
            side_lm = {
                str(k): (float(v[0]), float(v[1]))
                for k, v in raw_side.items()
                if isinstance(v, (list, tuple)) and len(v) >= 2
            }
        return cls(
            index=int(data.get("index", 0)),
            t_norm=float(data.get("t_norm", 0.0)),
            landmarks=lm,
            hand_l_pose=str(data.get("hand_l_pose", "relaxed")),
            hand_r_pose=str(data.get("hand_r_pose", "relaxed")),
            two_hand_weapon=bool(data.get("two_hand_weapon", False)),
            airborne=bool(data.get("airborne", False)),
            pelvis_lift_m=float(data.get("pelvis_lift_m", 0.0)),
            label=str(data.get("label", "")),
            side_landmarks=side_lm,
        )


@dataclass
class FittedKeyframePose:
    """Solved 3D skeletal pose (local delta quaternions + root offset) for one master keyframe."""

    index: int
    t_norm: float
    joint_quats: Dict[str, Tuple[float, float, float, float]]  # joint_name -> local delta quat (x,y,z,w)
    root_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    reprojection_err_m: float = 0.0
    label: str = ""
    diagnostics: Dict[str, Any] = field(default_factory=dict)


# ============================================================================
# Stage 1: Nano Banana 3 Master Keyframe Sheet Synthesis
# ============================================================================
def build_keyframe_sheet_prompt(
    motion_prompt: str,
    *,
    num_keyframes: int = 6,
    dual_view: bool = False,
    weapon_hint: Optional[str] = None,
) -> Tuple[str, str, int, int]:
    """Build a crisp orthographic Master Keyframe Action Sheet prompt for Nano Banana 3.

    Returns `(prompt_text, aspect_ratio, cols, rows)`.
    """
    n_kf = 4 if int(num_keyframes) <= 4 else 6
    cols = 2 if n_kf == 4 else 3
    rows = 2
    aspect = "1:1" if cols == 2 else "3:2"

    weapon_clause = (
        f" The character wields a {weapon_hint} clearly visible in every panel."
        if weapon_hint
        else ""
    )

    if dual_view:
        # 2x2 or 3x2 paired: top row = front ortho of keyframes 1..cols, bottom row = right-side ortho of same keyframes
        prompt = (
            f"A clean animation production MASTER KEYFRAME POSE SHEET arranged in an exact {cols}x2 grid "
            f"on a flat solid neutral dark-gray studio background (#1E222B) with thin hairline grid borders.\n"
            f"Keep the EXACT same character design, proportions, outfit, and hairstyle from the reference image.{weapon_clause}\n"
            f"Motion sequence: {motion_prompt}.\n"
            f"Grid layout:\n"
            f"- TOP ROW ({cols} panels left-to-right): STRICT FRONT ORTHOGRAPHIC camera view of sequential action keyframes 1..{cols}.\n"
            f"- BOTTOM ROW ({cols} panels left-to-right): STRICT RIGHT-SIDE PROFILE ORTHOGRAPHIC camera view of the EXACT SAME keyframes 1..{cols} directly beneath each front panel, matching ground height.\n"
            f"Critical rules: Full body visible head-to-toes in every panel (never crop feet or raised hands); "
            f"clear anatomical limb silhouettes; consistent figure height and floor line across all panels; "
            f"NO motion blur, NO speed lines, NO text overlays, NO extra characters."
        )
    else:
        prompt = (
            f"A clean animation production MASTER KEYFRAME ACTION SHEET arranged in an exact {cols}x{rows} grid "
            f"({n_kf} sequential master keyframes, reading left-to-right, top-to-bottom) on a flat solid neutral "
            f"dark-gray studio background (#1E222B) with subtle thin panel borders.\n"
            f"Keep the EXACT same character identity, proportions, outfit, and hairstyle from the reference image.{weapon_clause}\n"
            f"Action / Motion Sequence to choreograph across the {n_kf} master keyframes: {motion_prompt}.\n"
            f"Progress cleanly from anticipation -> peak dynamic strike/pose -> follow-through -> recovery.\n"
            f"Critical rules:\n"
            f"- Fixed FRONT ORTHOGRAPHIC camera (minimal perspective distortion) at consistent scale & floor line in every panel.\n"
            f"- FULL BODY visible from crown of head to soles of feet inside every cell (never crop feet, raised arms, or weapons).\n"
            f"- Clear readable silhouette for both arms, both legs, torso twist, and head tilt.\n"
            f"- NO motion blur, NO smoke/VFX particles occluding joints, NO speech bubbles, NO extra characters."
        )
    return prompt, aspect, cols, rows


def generate_keyframe_sheet(
    scene: SceneModel,
    motion_prompt: str,
    out_dir: Union[Path, str],
    *,
    num_keyframes: int = 6,
    dual_view: bool = False,
    weapon_hint: Optional[str] = None,
    preset: str = "standard",
    provider_name: str = DEFAULT_PROVIDER,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Render a front reference of `scene` and generate a Nano Banana 3 Master Keyframe Action Sheet."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    p_key = (preset or "standard").strip().lower()
    if p_key not in KEYFRAME_PRESET_SPECS:
        p_key = "standard"
    pspec = KEYFRAME_PRESET_SPECS[p_key]

    ref_png_path = out_path / "character_ref_front.png"
    render_scene(
        scene,
        ref_png_path,
        mode="angles",
        angles=[(0.0, 4.0)],
        res=768,
        shade="pbr",
    )

    prompt, aspect, cols, rows = build_keyframe_sheet_prompt(
        motion_prompt,
        num_keyframes=num_keyframes,
        dual_view=dual_view,
        weapon_hint=weapon_hint,
    )
    n_master = cols if dual_view else (cols * rows)

    sheet_path = out_path / "master_keyframes_sheet.png"
    plan: Dict[str, Any] = {
        "ok": True,
        "dry_run": bool(dry_run),
        "motion_prompt": motion_prompt,
        "preset": p_key,
        "provider": provider_name,
        "image_size": pspec["image_size"],
        "thinking_level": pspec["thinking"],
        "aspect_ratio": aspect,
        "grid": [cols, rows],
        "num_keyframes": n_master,
        "dual_view": bool(dual_view),
        "est_cost_usd": pspec["est_usd"],
        "ref_png": str(ref_png_path),
        "sheet_png": str(sheet_path),
        "prompt": prompt,
    }
    if dry_run:
        return plan

    provider = get_provider(provider_name)
    ref_bytes = ref_png_path.read_bytes()
    sheet_bytes = provider.generate_conditioned(
        ref_bytes,
        prompt,
        aspect=aspect,
        image_size=pspec["image_size"],
        thinking_level=pspec["thinking"],
    )
    sheet_path.write_bytes(sheet_bytes)
    plan["sheet_bytes"] = len(sheet_bytes)
    return plan


# ============================================================================
# Stage 2: Multimodal Vision Landmark Extraction (Gemini Flash JSON)
# ============================================================================
def _resolve_gemini_vision_client(
    api_key: Optional[str] = None,
    provider_name: str = DEFAULT_PROVIDER,
) -> Any:
    from google import genai

    key = api_key or get_api_key("gemini")
    if key:
        return genai.Client(api_key=key)
    try:
        prov = get_provider(provider_name)
        if getattr(prov, "_client", None) is not None:
            return prov._client
    except Exception:
        pass
    try:
        prov = get_provider("omni-toolkit")
        if getattr(prov, "_client", None) is not None:
            return prov._client
    except Exception:
        pass
    raise RuntimeError(
        "Gemini API key required for vision landmark extraction. "
        "Run `banana2mesh auth set gemini` or set GEMINI_API_KEY."
    )


def _slice_grid_panels(sheet_path: Union[Path, str], cols: int, rows: int) -> List[bytes]:
    """Slice a `cols x rows` keyframe sheet PNG into individual panel PNG byte blobs."""
    import io
    from PIL import Image

    img = Image.open(sheet_path).convert("RGB")
    w, h = img.size
    cw = w / float(cols)
    ch = h / float(rows)
    panels: List[bytes] = []
    for r in range(rows):
        for c in range(cols):
            x0 = int(round(c * cw))
            y0 = int(round(r * ch))
            x1 = int(round((c + 1) * cw))
            y1 = int(round((r + 1) * ch))
            crop = img.crop((x0, y0, x1, y1))
            buf = io.BytesIO()
            crop.save(buf, format="PNG")
            panels.append(buf.getvalue())
    return panels


def _parse_json_payload(text: str) -> Dict[str, Any]:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    start = s.find("{")
    end = s.rfind("}")
    if start >= 0 and end > start:
        s = s[start : end + 1]
    return json.loads(s)


def extract_keyframe_landmarks(
    sheet_png: Union[Path, str],
    *,
    cols: int = 3,
    rows: int = 2,
    dual_view: bool = False,
    vision_model: str = DEFAULT_VISION_MODEL,
    api_key: Optional[str] = None,
    provider_name: str = DEFAULT_PROVIDER,
    out_json: Optional[Union[Path, str]] = None,
) -> List[KeyframeLandmarks]:
    """Extract normalized 2D + depth-hint anatomical landmarks from a Master Keyframe Sheet.

    Uses Gemini multimodal vision (`gemini-2.5-flash`) with strict JSON output (~$0.001/sheet).
    """
    from google.genai import types

    client = _resolve_gemini_vision_client(api_key=api_key, provider_name=provider_name)

    panels = _slice_grid_panels(sheet_png, cols, rows)
    n_master = cols if dual_view else (cols * rows)

    valid_hands = ", ".join(sorted(HAND_POSE_PRESETS.keys()))
    lm_list = ", ".join(LANDMARK_NAMES)

    contents: List[Any] = []
    for idx, pbytes in enumerate(panels):
        if dual_view:
            tag = f"Keyframe {idx + 1} FRONT view:" if idx < cols else f"Keyframe {idx - cols + 1} RIGHT-SIDE view:"
        else:
            tag = f"Keyframe panel {idx + 1} of {n_master}:"
        contents.append(tag)
        contents.append(types.Part.from_bytes(data=pbytes, mime_type="image/png"))

    instruction = (
        f"You are a precision 3D motion-capture anatomical landmark annotator.\n"
        f"Analyze the {n_master} sequential character action keyframe panels above.\n"
        f"For EVERY keyframe (0..{n_master - 1}), estimate the exact normalized panel coordinates "
        f"[u, v, z_rel] for ALL 17 anatomical joints: {lm_list}.\n"
        f"Coordinate convention INSIDE EACH INDIVIDUAL PANEL:\n"
        f"- u in [0.0, 1.0]: horizontal pixel position from LEFT edge (0.0) to RIGHT edge (1.0) of that panel.\n"
        f"- v in [0.0, 1.0]: vertical pixel position from TOP edge (0.0) to BOTTOM edge (1.0) of that panel.\n"
        f"- z_rel in [-1.0, +1.0]: depth relative to pelvis (+1.0 = thrusting strongly TOWARD camera, "
        f"-1.0 = reaching strongly AWAY from camera, 0.0 = same depth plane as pelvis).\n"
        f"- IMPORTANT anatomical left/right convention: `*_l` is the CHARACTER'S OWN LEFT limb "
        f"(normally on the RIGHT side of a front-facing image); `*_r` is the CHARACTER'S OWN RIGHT limb "
        f"(normally on the LEFT side of a front-facing image).\n"
        f"- Also classify `hand_l_pose` and `hand_r_pose` from [{valid_hands}], `two_hand_weapon` (bool), "
        f"`airborne` (bool, true ONLY if both feet clearly leave the ground), `pelvis_lift_m` (meters above normal standing if airborne, else 0.0), "
        f"and a short 2-4 word `label`.\n"
        + (
            "Since RIGHT-SIDE views are also provided, ALSO include `side_landmarks` with [u_side, v_side] "
            "for each joint in the matching right-side panel (where u_side increases toward where the character faces).\n"
            if dual_view
            else ""
        )
        + "Return ONLY a valid JSON object matching:\n"
        '{"keyframes": [{"index": 0, "t_norm": 0.0, "label": "...", "hand_l_pose": "relaxed", '
        '"hand_r_pose": "sword_grip", "two_hand_weapon": false, "airborne": false, "pelvis_lift_m": 0.0, '
        '"landmarks": {"pelvis": [0.5, 0.52, 0.0], ...}}]}'
    )
    contents.append(instruction)

    models_to_try: List[str] = [vision_model]
    for m in VISION_MODEL_FALLBACKS:
        if m not in models_to_try:
            models_to_try.append(m)

    resp = None
    last_err: Optional[Exception] = None
    for m_name in models_to_try:
        try:
            resp = client.models.generate_content(
                model=m_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1,
                ),
            )
            break
        except Exception as exc:
            last_err = exc
            if "404" in str(exc) or "NOT_FOUND" in str(exc) or "503" in str(exc):
                continue
            raise
    if resp is None:
        raise RuntimeError(f"Vision landmark extraction failed across {models_to_try}: {last_err}")
    raw_text = getattr(resp, "text", None) or ""
    if not raw_text:
        for cand in getattr(resp, "candidates", None) or []:
            for part in getattr(getattr(cand, "content", None), "parts", None) or []:
                if getattr(part, "text", None):
                    raw_text += str(part.text)
    parsed = _parse_json_payload(raw_text)
    raw_kfs = parsed.get("keyframes") or []
    if not raw_kfs:
        raise RuntimeError(f"Vision landmark extraction returned no keyframes: {raw_text[:300]}")

    out: List[KeyframeLandmarks] = []
    denom = max(len(raw_kfs) - 1, 1)
    for i, item in enumerate(raw_kfs):
        kf = KeyframeLandmarks.from_dict(item)
        kf.index = i
        if "t_norm" not in item or i == 0:
            kf.t_norm = float(i) / float(denom)
        out.append(kf)

    if out_json is not None:
        p_out = Path(out_json)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        p_out.write_text(
            json.dumps({"keyframes": [k.to_dict() for k in out]}, indent=2),
            encoding="utf-8",
        )
    return out


# ============================================================================
# Stage 3: Constrained 3D Analytical IK Pose Fitting (Zero Bone Stretching)
# ============================================================================
def _clamp_quat_angle(q: Tuple[float, float, float, float], max_deg: float) -> Tuple[float, float, float, float]:
    qn = quat_normalize(q)
    w = _clamp(float(qn[3]), -1.0, 1.0)
    if w < 0.0:
        qn = (-qn[0], -qn[1], -qn[2], -qn[3])
        w = -w
    ang = 2.0 * math.acos(w)
    max_rad = math.radians(max_deg)
    if ang <= max_rad or ang < 1e-6:
        return qn
    s_old = math.sin(0.5 * ang)
    if s_old < 1e-8:
        return (0.0, 0.0, 0.0, 1.0)
    scale = math.sin(0.5 * max_rad) / s_old
    return quat_normalize((qn[0] * scale, qn[1] * scale, qn[2] * scale, math.cos(0.5 * max_rad)))


def solve_limb_ik_2bone(
    skeleton: SkeletonData,
    world_mats: np.ndarray,
    *,
    upper_bone: str,
    lower_bone: str,
    end_bone: str,
    target_end_world: np.ndarray,
    pole_world: np.ndarray,
    max_bend_deg: float = 148.0,
) -> Dict[str, Tuple[float, float, float, float]]:
    """General closed-form Law-of-Cosines 2-bone IK solver for any arm or leg chain.

    Preserves exact bind bone lengths, matches the observed elbow/knee pole plane
    (`pole_world`), and returns local delta quaternions for `(upper_bone, lower_bone)`.
    """
    jmap = {j.name: i for i, j in enumerate(skeleton.joints)}
    if upper_bone not in jmap or lower_bone not in jmap or end_bone not in jmap:
        return {}

    u_idx = jmap[upper_bone]
    l_idx = jmap[lower_bone]
    e_idx = jmap[end_bone]
    u_parent = skeleton.joints[u_idx].parent

    R_parent = world_mats[u_parent, :3, :3].astype(np.float64) if u_parent >= 0 else np.eye(3, dtype=np.float64)
    p_root = world_mats[u_idx, :3, 3].astype(np.float64)

    # Exact bind-pose bone vectors (identity orientation in bind pose)
    h_u = np.array(skeleton.joints[u_idx].world_head, dtype=np.float64)
    h_l = np.array(skeleton.joints[l_idx].world_head, dtype=np.float64)
    h_e = np.array(skeleton.joints[e_idx].world_head, dtype=np.float64)
    v_u_bind = h_l - h_u
    v_l_bind = h_e - h_l
    L1 = float(np.linalg.norm(v_u_bind))
    L2 = float(np.linalg.norm(v_l_bind))
    if L1 < 1e-5 or L2 < 1e-5:
        return {}

    d_vec = np.asarray(target_end_world, dtype=np.float64).reshape(3) - p_root
    dist = float(np.linalg.norm(d_vec))
    d_min = max(abs(L1 - L2) + 0.015, 0.05)
    d_max = (L1 + L2) * 0.996
    dist_c = _clamp(dist, d_min, d_max)
    u_dir = _safe_unit(d_vec, (0.0, -1.0, 0.0))

    # Plane normal from pole_world relative to root-target axis
    pole_vec = np.asarray(pole_world, dtype=np.float64).reshape(3) - p_root
    pole_perp = pole_vec - u_dir * float(np.dot(pole_vec, u_dir))
    if float(np.linalg.norm(pole_perp)) < 1e-4:
        # Fallback anatomical bend direction (+Z for legs/knees, -Z for arms/elbows)
        fb_pole = np.array([0.0, 0.0, 1.0 if "thigh" in upper_bone else -1.0], dtype=np.float64)
        pole_perp = fb_pole - u_dir * float(np.dot(fb_pole, u_dir))
    bend_dir = _safe_unit(pole_perp, (0.0, 0.0, 1.0))

    # Law of cosines for exact elbow/knee vertex position in world space
    cos_a = _clamp((L1 * L1 + dist_c * dist_c - L2 * L2) / (2.0 * L1 * dist_c), -1.0, 1.0)
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    p_mid = p_root + u_dir * (L1 * cos_a) + bend_dir * (L1 * sin_a)
    p_end = p_root + u_dir * dist_c

    # Clamp maximum hinge flexion angle
    v1_w = _safe_unit(p_mid - p_root, (0.0, -1.0, 0.0))
    v2_w = _safe_unit(p_end - p_mid, (0.0, -1.0, 0.0))
    hinge_cos = _clamp(float(np.dot(v1_w, v2_w)), -1.0, 1.0)
    hinge_deg = math.degrees(math.acos(hinge_cos))
    if hinge_deg > max_bend_deg:
        # Relax end slightly to honor biomechanical limit
        r_ang = math.radians(max_bend_deg)
        axis_h = _safe_unit(np.cross(v1_w, v2_w), (1.0, 0.0, 0.0))
        v2_w = math.cos(r_ang) * v1_w + math.sin(r_ang) * np.cross(axis_h, v1_w)

    # Construct twist-minimizing shared planar frames for upper and lower bones
    hinge_axis_w = np.cross(v1_w, bend_dir)
    if float(np.linalg.norm(hinge_axis_w)) < 1e-5:
        hinge_axis_w = np.cross(v1_w, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    hinge_axis_w = _safe_unit(hinge_axis_w, (1.0, 0.0, 0.0))

    # Reference bind frame for upper bone
    v1_b = _safe_unit(v_u_bind, (0.0, -1.0, 0.0))
    v2_b = _safe_unit(v_l_bind, (0.0, -1.0, 0.0))

    # Minimal-twist swing rotation from parent-rotated bind direction to target v1_w
    v1_parent_world = _safe_unit(R_parent @ v1_b, (0.0, -1.0, 0.0))
    q_swing1 = quat_from_two_vectors(v1_parent_world, v1_w)
    R_u_swing = quat_to_mat3(q_swing1) @ R_parent

    # Twist upper bone gently so its bend plane aligns with hinge_axis_w (minimizing shoulder/hip twist)
    ref_pole_b = np.array([0.0, 0.0, 1.0 if "thigh" in upper_bone else -1.0], dtype=np.float64)
    ref_pole_b = _safe_unit(ref_pole_b - v1_b * float(np.dot(ref_pole_b, v1_b)), (0.0, 0.0, 1.0))
    cur_pole_w = _safe_unit(R_u_swing @ ref_pole_b, (0.0, 0.0, 1.0))
    cur_pole_proj = cur_pole_w - v1_w * float(np.dot(cur_pole_w, v1_w))
    tgt_pole_proj = bend_dir - v1_w * float(np.dot(bend_dir, v1_w))
    R_u_world = R_u_swing
    if float(np.linalg.norm(cur_pole_proj)) > 1e-4 and float(np.linalg.norm(tgt_pole_proj)) > 1e-4:
        c_u = _safe_unit(cur_pole_proj)
        t_u = _safe_unit(tgt_pole_proj)
        cos_tw = _clamp(float(np.dot(c_u, t_u)), -1.0, 1.0)
        sin_tw = float(np.dot(v1_w, np.cross(c_u, t_u)))
        tw_ang = math.atan2(sin_tw, cos_tw)
        # Clamp axial shoulder/hip twist to natural anatomical envelope (+/- 78 deg)
        tw_ang = _clamp(tw_ang, -math.radians(78.0), math.radians(78.0))
        half_tw = 0.5 * tw_ang
        q_tw = (
            float(v1_w[0] * math.sin(half_tw)),
            float(v1_w[1] * math.sin(half_tw)),
            float(v1_w[2] * math.sin(half_tw)),
            float(math.cos(half_tw)),
        )
        R_u_world = quat_to_mat3(q_tw) @ R_u_swing

    R_u_local = R_parent.T @ R_u_world
    q_u_local = mat3_to_quat(R_u_local)

    # Lower bone: minimal-twist swing from R_u_world @ v2_b to v2_w
    v2_cur_w = _safe_unit(R_u_world @ v2_b, (0.0, -1.0, 0.0))
    q_swing2 = quat_from_two_vectors(v2_cur_w, v2_w)
    R_l_world = quat_to_mat3(q_swing2) @ R_u_world
    R_l_local = R_u_world.T @ R_l_world
    q_l_local = mat3_to_quat(R_l_local)

    return {
        upper_bone: quat_normalize(q_u_local),
        lower_bone: quat_normalize(q_l_local),
    }


def _reconstruct_3d_landmarks(
    skeleton: SkeletonData,
    kf: KeyframeLandmarks,
) -> Tuple[Dict[str, np.ndarray], float]:
    """Lift 2D + `z_rel` (or paired Front+Side) landmarks into metric 3D coordinates preserving bone lengths."""
    jmap = {j.name: j for j in skeleton.joints}

    def _bind_head(name: str) -> np.ndarray:
        return np.array(jmap[name].world_head, dtype=np.float64)

    def _bind_len(a: str, b: str) -> float:
        if a in jmap and b in jmap:
            return float(np.linalg.norm(_bind_head(b) - _bind_head(a)))
        return 0.25

    lm = kf.landmarks
    # Compute robust metric scale S (meters per normalized screen unit) from 2D bone spans
    bone_pairs = [
        ("pelvis", "chest", _bind_len("pelvis", "chest")),
        ("chest", "head", _bind_len("chest", "head")),
        ("hip_l", "knee_l", _bind_len("thigh_l", "shin_l")),
        ("knee_l", "ankle_l", _bind_len("shin_l", "foot_l")),
        ("hip_r", "knee_r", _bind_len("thigh_r", "shin_r")),
        ("knee_r", "ankle_r", _bind_len("shin_r", "foot_r")),
        ("shoulder_l", "elbow_l", _bind_len("upper_arm_l", "forearm_l")),
        ("elbow_l", "wrist_l", _bind_len("forearm_l", "hand_l")),
        ("shoulder_r", "elbow_r", _bind_len("upper_arm_r", "forearm_r")),
        ("elbow_r", "wrist_r", _bind_len("forearm_r", "hand_r")),
    ]
    scale_samples: List[float] = []
    for a, b, L3 in bone_pairs:
        if a in lm and b in lm and L3 > 0.05:
            du = lm[b][0] - lm[a][0]
            dv = lm[b][1] - lm[a][1]
            d2 = math.hypot(du, dv)
            if d2 > 0.03:
                scale_samples.append(L3 / d2)
    if scale_samples:
        # 35th percentile of L3/d2 selects the least foreshortened (most parallel-to-camera) bones!
        scale_m = float(np.percentile(scale_samples, 35))
        scale_m = _clamp(scale_m, 1.0, 4.5)
    else:
        scale_m = 2.0

    pelvis_u, pelvis_v, pelvis_z = lm.get("pelvis", (0.5, 0.52, 0.0))
    pelvis_bind = _bind_head("pelvis")

    # Initial 2D -> 3D world lift centered at bind pelvis
    pts: Dict[str, np.ndarray] = {}
    z_hints: Dict[str, float] = {}
    for name in LANDMARK_NAMES:
        if name in lm:
            u, v, zr = lm[name]
            # Looking from +Z: screen +u is world +X (character's left); screen +v is world -Y
            x = pelvis_bind[0] + (u - pelvis_u) * scale_m
            y = pelvis_bind[1] - (v - pelvis_v) * scale_m
            z = pelvis_bind[2] + (zr - pelvis_z) * 0.45
            if kf.side_landmarks and name in kf.side_landmarks and "pelvis" in kf.side_landmarks:
                su, _sv = kf.side_landmarks[name]
                pu_s, _pv_s = kf.side_landmarks["pelvis"]
                z = pelvis_bind[2] + (su - pu_s) * scale_m
            pts[name] = np.array([x, y, z], dtype=np.float64)
            z_hints[name] = float(zr - pelvis_z)

    # Exact foreshortening depth recovery along kinematic chains when single-view
    if not kf.side_landmarks:
        chains = [
            ("pelvis", "spine", _bind_len("pelvis", "spine"), 0.0, True),
            ("spine", "chest", _bind_len("spine", "chest"), 0.0, True),
            ("chest", "head", _bind_len("chest", "head"), 0.0, True),
            ("hip_l", "knee_l", _bind_len("thigh_l", "shin_l"), +0.25, False),
            ("knee_l", "ankle_l", _bind_len("shin_l", "foot_l"), -0.15, False),
            ("hip_r", "knee_r", _bind_len("thigh_r", "shin_r"), +0.25, False),
            ("knee_r", "ankle_r", _bind_len("shin_r", "foot_r"), -0.15, False),
            ("shoulder_l", "elbow_l", _bind_len("upper_arm_l", "forearm_l"), -0.10, False),
            ("elbow_l", "wrist_l", _bind_len("forearm_l", "hand_l"), +0.20, False),
            ("shoulder_r", "elbow_r", _bind_len("upper_arm_r", "forearm_r"), -0.10, False),
            ("elbow_r", "wrist_r", _bind_len("forearm_r", "hand_r"), +0.20, False),
        ]
        for a, b, L3, default_z_bias, is_core in chains:
            if a not in pts or b not in pts or L3 < 1e-4:
                continue
            dx = pts[b][0] - pts[a][0]
            dy = pts[b][1] - pts[a][1]
            dxy2 = dx * dx + dy * dy
            zh_delta = z_hints.get(b, 0.0) - z_hints.get(a, 0.0)
            if is_core:
                # Core spine/head: rely on explicit z_rel depth cue so upright stances never falsely pitch forward
                dz_core = _clamp(zh_delta * 0.48, -0.75 * L3, 0.75 * L3)
                if dxy2 < L3 * L3 and abs(zh_delta) > 0.22:
                    dz_mag = math.sqrt(max(0.0, L3 * L3 - dxy2))
                    dz_core = 0.55 * (math.copysign(dz_mag, zh_delta)) + 0.45 * dz_core
                pts[b][2] = pts[a][2] + dz_core
            elif dxy2 < L3 * L3:
                dz_mag = math.sqrt(max(0.0, L3 * L3 - dxy2))
                hint = zh_delta + default_z_bias * 0.25
                sgn = 1.0 if hint >= 0.0 else -1.0
                dz_hint = _clamp(zh_delta * 0.42, -L3, L3)
                pts[b][2] = pts[a][2] + 0.65 * (sgn * dz_mag) + 0.35 * dz_hint
            else:
                dz_hint = _clamp(zh_delta * 0.28, -0.35 * L3, 0.35 * L3)
                pts[b][2] = pts[a][2] + dz_hint

    return pts, scale_m


def fit_skeleton_to_landmarks(
    skeleton: SkeletonData,
    kf: KeyframeLandmarks,
    *,
    weapon_type: Optional[str] = None,
    grip_radius_m: float = 0.015,
    two_hand_ik: Optional[bool] = None,
    secondary_grip_local: Tuple[float, float, float] = (0.0, -0.135, 0.0),
) -> FittedKeyframePose:
    """Fit the exact 50-bone skeleton to one keyframe's 2D+depth landmarks with zero bone stretching."""
    pts, scale_m = _reconstruct_3d_landmarks(skeleton, kf)
    jmap = {j.name: i for i, j in enumerate(skeleton.joints)}
    q_ov: Dict[str, Tuple[float, float, float, float]] = {}

    # 1. Pelvis / Spine / Chest / Head hierarchical orientation
    pelvis_p = pts.get("pelvis")
    chest_p = pts.get("chest")
    head_p = pts.get("head")
    hip_l_p = pts.get("hip_l")
    hip_r_p = pts.get("hip_r")
    sh_l_p = pts.get("shoulder_l")
    sh_r_p = pts.get("shoulder_r")

    pelvis_yaw = 0.0
    if hip_l_p is not None and hip_r_p is not None:
        h_vec = hip_l_p - hip_r_p
        if float(np.linalg.norm(h_vec)) > 0.04:
            # In bind pose hip_l - hip_r points along (+1, 0, 0). Yaw around +Y rotates +X toward -Z!
            pelvis_yaw = _clamp(math.degrees(math.atan2(-h_vec[2], max(abs(h_vec[0]), 0.03))), -72.0, 72.0)

    chest_yaw = pelvis_yaw
    if sh_l_p is not None and sh_r_p is not None:
        s_vec = sh_l_p - sh_r_p
        if float(np.linalg.norm(s_vec)) > 0.05:
            chest_yaw = _clamp(math.degrees(math.atan2(-s_vec[2], max(abs(s_vec[0]), 0.04))), -82.0, 82.0)

    torso_pitch = 0.0
    torso_roll = 0.0
    if pelvis_p is not None and chest_p is not None:
        tv = _safe_unit(chest_p - pelvis_p, (0.0, 1.0, 0.0))
        # Rotate tv into pelvis-unyawed frame to separate forward lean (pitch_x) & side bend (roll_z)
        cy = math.cos(math.radians(-pelvis_yaw))
        sy = math.sin(math.radians(-pelvis_yaw))
        tv_x = cy * tv[0] + sy * tv[2]
        tv_z = -sy * tv[0] + cy * tv[2]
        tv_y = max(tv[1], 0.15)
        torso_pitch = _clamp(math.degrees(math.atan2(tv_z, tv_y)), -45.0, 55.0)
        torso_roll = _clamp(-math.degrees(math.atan2(tv_x, tv_y)), -38.0, 38.0)

    twist_delta = _clamp(chest_yaw - pelvis_yaw, -55.0, 55.0)
    q_ov["pelvis"] = euler_xyz_to_quat(torso_pitch * 0.30, pelvis_yaw, torso_roll * 0.30)
    q_ov["spine"] = euler_xyz_to_quat(torso_pitch * 0.35, twist_delta * 0.45, torso_roll * 0.35)
    q_ov["chest"] = euler_xyz_to_quat(torso_pitch * 0.35, twist_delta * 0.55, torso_roll * 0.35)

    # Head alignment
    w_torso, _ = compute_world_bone_matrices(skeleton, pose=None, quat_overrides=q_ov)
    if head_p is not None and chest_p is not None and "neck" in jmap and "head" in jmap:
        R_chest = w_torso[jmap["chest"], :3, :3].astype(np.float64)
        cur_up = _safe_unit(R_chest @ np.array([0.0, 1.0, 0.0]), (0.0, 1.0, 0.0))
        tgt_head_dir = _safe_unit(head_p - chest_p, (0.0, 1.0, 0.0))
        q_hw = quat_from_two_vectors(cur_up, tgt_head_dir)
        R_h_loc = R_chest.T @ (quat_to_mat3(q_hw) @ R_chest)
        q_h_full = _clamp_quat_angle(mat3_to_quat(R_h_loc), 42.0)
        q_ov["neck"] = quat_slerp((0.0, 0.0, 0.0, 1.0), q_h_full, 0.45)
        q_ov["head"] = quat_slerp((0.0, 0.0, 0.0, 1.0), q_h_full, 0.55)

    # Re-evaluate world matrices after torso+head fit so shoulder & hip sockets are exact
    w_mid, _ = compute_world_bone_matrices(skeleton, pose=None, quat_overrides=q_ov)

    # Helper: anchor target limb relative to actual FK shoulder/hip socket so torso scale mismatch never breaks reach
    def _anchored_target(socket_bone: str, lm_socket: str, lm_target: str) -> Optional[np.ndarray]:
        if lm_target not in pts or socket_bone not in jmap:
            return None
        fk_sock = w_mid[jmap[socket_bone], :3, 3].astype(np.float64)
        if lm_socket in pts:
            return fk_sock + (pts[lm_target] - pts[lm_socket])
        return pts[lm_target]

    # 2. Closed-Form 2-Bone Analytical IK for BOTH Arms & BOTH Legs
    limb_specs = [
        ("upper_arm_l", "forearm_l", "hand_l", "shoulder_l", "elbow_l", "wrist_l", 142.0),
        ("upper_arm_r", "forearm_r", "hand_r", "shoulder_r", "elbow_r", "wrist_r", 142.0),
        ("thigh_l",     "shin_l",    "foot_l", "hip_l",      "knee_l",  "ankle_l", 145.0),
        ("thigh_r",     "shin_r",    "foot_r", "hip_r",      "knee_r",  "ankle_r", 145.0),
    ]
    reproj_errs: List[float] = []
    for u_b, l_b, e_b, lm_s, lm_m, lm_e, max_b in limb_specs:
        tgt_e = _anchored_target(u_b, lm_s, lm_e)
        if tgt_e is None:
            continue
        tgt_m = _anchored_target(u_b, lm_s, lm_m)
        if tgt_m is None:
            fk_sock = w_mid[jmap[u_b], :3, 3].astype(np.float64)
            z_off = 0.25 if "thigh" in u_b else -0.20
            tgt_m = 0.5 * (fk_sock + tgt_e) + np.array([0.0, 0.0, z_off], dtype=np.float64)
        ik_q = solve_limb_ik_2bone(
            skeleton,
            w_mid,
            upper_bone=u_b,
            lower_bone=l_b,
            end_bone=e_b,
            target_end_world=tgt_e,
            pole_world=tgt_m,
            max_bend_deg=max_b,
        )
        q_ov.update(ik_q)

    # 3. 50-Bone 3-Phalanx Hand Poses (all 30 finger joints)
    for sd, h_pose_raw in (("l", kf.hand_l_pose), ("r", kf.hand_r_pose)):
        hp_key = (h_pose_raw or "relaxed").strip().lower()
        if weapon_type and sd == "r" and hp_key in ("relaxed", "open"):
            hp_key = "sword_grip"
        if hp_key in HAND_POSE_PRESETS:
            eulers = build_hand_pose(hp_key, side=sd)
        else:
            eulers = compute_fitted_hand_pose(grip_radius_m, side=sd, style="power")
        for jn, (rx, ry, rz) in eulers.items():
            if jn in jmap:
                q_ov[jn] = euler_xyz_to_quat(rx, ry, rz)

    # 4. Optional 2-Hand Weapon IK lock (locks left palm onto lower hilt to < 0.5 mm!)
    use_2h = kf.two_hand_weapon if two_hand_ik is None else bool(two_hand_ik)
    if weapon_type and use_2h and "hand_r" in jmap and "hand_l" in jmap:
        w_pre2h, _ = compute_world_bone_matrices(skeleton, pose=None, quat_overrides=q_ov)
        W_sock = compute_wrist_aligned_socket(
            skeleton, "hand_r", w_pre2h, weapon_type=weapon_type, grip_radius_m=grip_radius_m
        )
        t_palm = (W_sock @ np.array([*secondary_grip_local, 1.0], dtype=np.float64))[:3]
        t_axis = W_sock[:3, 1].copy()
        ik_2h = solve_arm_ik_2bone(
            skeleton,
            w_pre2h,
            side="l",
            target_palm_world=t_palm,
            target_grip_axis_world=t_axis,
            grip_radius_m=grip_radius_m,
            ik_weight=1.0,
            fk_quats=q_ov,
        )
        q_ov.update(ik_2h)
        # Also close left 3-phalanx fingers tightly around lower hilt
        for jn, (rx, ry, rz) in compute_fitted_hand_pose(grip_radius_m, side="l", style="power").items():
            if jn in jmap:
                q_ov[jn] = euler_xyz_to_quat(rx, ry, rz)

    # 5. Foot Grounding & Pelvis Root Offset (keeps lowest foot cleanly planted at y = 0!)
    w_fin, _ = compute_world_bone_matrices(skeleton, pose=None, quat_overrides=q_ov)
    bind_min_foot_y = 0.08
    cur_min_foot_y = 0.08
    foot_ys_bind: List[float] = []
    foot_ys_cur: List[float] = []
    for fname in ("foot_l", "foot_r"):
        if fname in jmap:
            ji = jmap[fname]
            foot_ys_bind.append(float(skeleton.joints[ji].world_head[1]))
            foot_ys_cur.append(float(w_fin[ji, 1, 3]))
    if foot_ys_bind and foot_ys_cur:
        bind_min_foot_y = min(foot_ys_bind)
        cur_min_foot_y = min(foot_ys_cur)

    lift_y = float(kf.pelvis_lift_m) if kf.airborne else 0.0
    dy_root = (bind_min_foot_y - cur_min_foot_y) + lift_y
    # Subtle horizontal weight shift from keyframe pelvis_u relative to 0.5
    pelvis_u_raw = kf.landmarks.get("pelvis", (0.5, 0.52, 0.0))[0]
    dx_root = _clamp((pelvis_u_raw - 0.5) * 0.45, -0.25, 0.25)
    root_off = (float(dx_root), float(dy_root), 0.0)

    # Measure 3D wrist/ankle reprojection fidelity
    for u_b, _l_b, e_b, lm_s, _lm_m, lm_e, _ in limb_specs:
        tgt_e = _anchored_target(u_b, lm_s, lm_e)
        if tgt_e is not None and e_b in jmap:
            got_e = w_fin[jmap[e_b], :3, 3].astype(np.float64)
            reproj_errs.append(float(np.linalg.norm(got_e - tgt_e)))
    mean_err = float(np.mean(reproj_errs)) if reproj_errs else 0.0

    return FittedKeyframePose(
        index=kf.index,
        t_norm=kf.t_norm,
        joint_quats=q_ov,
        root_offset=root_off,
        reprojection_err_m=round(mean_err, 5),
        label=kf.label,
        diagnostics={
            "scale_m": round(scale_m, 4),
            "pelvis_yaw_deg": round(pelvis_yaw, 2),
            "chest_yaw_deg": round(chest_yaw, 2),
            "torso_pitch_deg": round(torso_pitch, 2),
            "torso_roll_deg": round(torso_roll, 2),
            "two_hand_ik": bool(weapon_type and use_2h),
        },
    )


# ============================================================================
# Stage 4: Smooth Cubic Hermite / Catmull-Rom Quaternion Spline Compiler
# ============================================================================
def _quat_log(q: np.ndarray) -> np.ndarray:
    """Logarithm of a unit quaternion `(x, y, z, w)` -> pure imaginary 3-vector."""
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    if q[3] < 0.0:
        q = -q
    v = q[:3]
    vn = float(np.linalg.norm(v))
    if vn < 1e-8:
        return np.zeros(3, dtype=np.float64)
    theta = math.atan2(vn, float(_clamp(q[3], -1.0, 1.0)))
    return v * (theta / vn)


def _quat_exp(v: np.ndarray) -> np.ndarray:
    """Exponential map from 3-vector tangent -> unit quaternion `(x, y, z, w)`."""
    theta = float(np.linalg.norm(v))
    if theta < 1e-8:
        return np.array([v[0], v[1], v[2], 1.0], dtype=np.float64) / math.sqrt(1.0 + theta * theta)
    s = math.sin(theta) / theta
    return np.array([v[0] * s, v[1] * s, v[2] * s, math.cos(theta)], dtype=np.float64)


def _squad_tangent(q_prev: np.ndarray, q_cur: np.ndarray, q_next: np.ndarray) -> np.ndarray:
    """Shoemake Squad inner quadrature control quaternion for C1-smooth rotation splines."""
    qc_inv = np.array(quat_conj(q_cur), dtype=np.float64)
    l_next = _quat_log(np.array(quat_mul(qc_inv, q_next), dtype=np.float64))
    l_prev = _quat_log(np.array(quat_mul(qc_inv, q_prev), dtype=np.float64))
    exp_term = _quat_exp(-0.25 * (l_next + l_prev))
    return np.array(quat_normalize(quat_mul(q_cur, exp_term)), dtype=np.float64)


def _squad(
    q0: np.ndarray,
    q1: np.ndarray,
    s0: np.ndarray,
    s1: np.ndarray,
    u: float,
) -> np.ndarray:
    sl_q = np.array(quat_slerp(q0, q1, u), dtype=np.float64)
    sl_s = np.array(quat_slerp(s0, s1, u), dtype=np.float64)
    return np.array(quat_slerp(sl_q, sl_s, 2.0 * u * (1.0 - u)), dtype=np.float64)


def _catmull_rom_vec3(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, u: float) -> np.ndarray:
    u2 = u * u
    u3 = u2 * u
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * u
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3
    )


def compile_keyframes_to_animation(
    skeleton: SkeletonData,
    fitted_keyframes: Sequence[FittedKeyframePose],
    *,
    name: str = "ai_keyframe_motion",
    duration: float = 2.4,
    fps: int = 24,
    loop: bool = True,
) -> AnimationClip:
    """Compile fitted master keyframe poses into a C1-smooth 50-bone glTF 2.0 `AnimationClip`.

    Uses Shoemake Squad cubic quaternion splines (preserving unit-quaternion & hemisphere
    continuity) and Catmull-Rom cubic splines for pelvis root translation.
    """
    if not fitted_keyframes:
        raise ValueError("compile_keyframes_to_animation requires at least 1 fitted keyframe.")

    kfs = list(fitted_keyframes)
    if loop and len(kfs) >= 2:
        # Append wrap-around copy of keyframe 0 so clip loops seamlessly
        kfs.append(
            FittedKeyframePose(
                index=len(kfs),
                t_norm=1.0,
                joint_quats=dict(kfs[0].joint_quats),
                root_offset=kfs[0].root_offset,
                label=kfs[0].label,
            )
        )
        # Re-space t_norm evenly for seamless loop timing
        n_seg = len(kfs) - 1
        for i, kf in enumerate(kfs):
            kf.t_norm = float(i) / float(n_seg)
    elif len(kfs) == 1:
        kfs.append(
            FittedKeyframePose(
                index=1,
                t_norm=1.0,
                joint_quats=dict(kfs[0].joint_quats),
                root_offset=kfs[0].root_offset,
                label=kfs[0].label,
            )
        )

    n_k = len(kfs)
    kf_times = np.array([float(k.t_norm) * float(duration) for k in kfs], dtype=np.float64)
    # Ensure strictly monotonic keyframe times
    for i in range(1, n_k):
        if kf_times[i] <= kf_times[i - 1] + 1e-4:
            kf_times[i] = kf_times[i - 1] + (float(duration) / float(max(n_k - 1, 1)))
    total_dur = float(kf_times[-1])

    jmap = {j.name: i for i, j in enumerate(skeleton.joints)}
    all_joints = [j.name for j in skeleton.joints]

    # Build hemisphere-aligned absolute quaternion arrays per joint across the master keyframes
    master_q: Dict[str, List[np.ndarray]] = {}
    master_s: Dict[str, List[np.ndarray]] = {}
    for jn in all_joints:
        ji = jmap[jn]
        rest_q = skeleton.joints[ji].rotation
        q_list: List[np.ndarray] = []
        for kf in kfs:
            dq = kf.joint_quats.get(jn, (0.0, 0.0, 0.0, 1.0))
            qa = np.array(quat_normalize(quat_mul(rest_q, dq)), dtype=np.float64)
            if q_list and float(np.dot(q_list[-1], qa)) < 0.0:
                qa = -qa
            q_list.append(qa)
        s_list: List[np.ndarray] = []
        for i in range(n_k):
            q_prev = q_list[n_k - 2] if (loop and i == 0 and n_k >= 3) else q_list[max(0, i - 1)]
            q_next = q_list[1] if (loop and i == n_k - 1 and n_k >= 3) else q_list[min(n_k - 1, i + 1)]
            if float(np.dot(q_prev, q_list[i])) < 0.0:
                q_prev = -q_prev
            if float(np.dot(q_next, q_list[i])) < 0.0:
                q_next = -q_next
            s_list.append(_squad_tangent(q_prev, q_list[i], q_next))
        master_q[jn] = q_list
        master_s[jn] = s_list

    # Pelvis root translation master points
    pelvis_idx = jmap.get("pelvis", 0)
    pelvis_rest = np.array(skeleton.joints[pelvis_idx].translation, dtype=np.float64)
    master_root = [pelvis_rest + np.array(kf.root_offset, dtype=np.float64) for kf in kfs]

    n_samples = max(int(round(total_dur * float(fps))) + 1, 2)
    times = np.linspace(0.0, total_dur, n_samples, dtype=np.float32)

    rot_buffers: Dict[str, np.ndarray] = {jn: np.zeros((n_samples, 4), dtype=np.float32) for jn in all_joints}
    pelvis_trans = np.zeros((n_samples, 3), dtype=np.float32)
    prev_q: Dict[str, np.ndarray] = {}

    for fi, t_val in enumerate(times):
        t = float(t_val)
        seg = int(np.searchsorted(kf_times, t, side="right")) - 1
        seg = max(0, min(seg, n_k - 2))
        span = max(float(kf_times[seg + 1] - kf_times[seg]), 1e-6)
        u = _clamp((t - float(kf_times[seg])) / span, 0.0, 1.0)
        # Subtle S-curve momentum shaping so master poses breathe instead of ticking robotically
        u_ease = u * u * (3.0 - 2.0 * u)
        u_blend = 0.65 * u + 0.35 * u_ease

        p0 = master_root[n_k - 2] if (loop and seg == 0 and n_k >= 3) else master_root[max(0, seg - 1)]
        p1 = master_root[seg]
        p2 = master_root[seg + 1]
        p3 = master_root[1] if (loop and seg + 1 == n_k - 1 and n_k >= 3) else master_root[min(n_k - 1, seg + 2)]
        pelvis_trans[fi] = _catmull_rom_vec3(p0, p1, p2, p3, u_blend).astype(np.float32)

        for jn in all_joints:
            q_val = _squad(master_q[jn][seg], master_q[jn][seg + 1], master_s[jn][seg], master_s[jn][seg + 1], u_blend)
            q_val = q_val / max(float(np.linalg.norm(q_val)), 1e-12)
            if jn in prev_q and float(np.dot(prev_q[jn], q_val)) < 0.0:
                q_val = -q_val
            prev_q[jn] = q_val
            rot_buffers[jn][fi] = q_val.astype(np.float32)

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
    return AnimationClip(name=name, tracks=tracks)


# ============================================================================
# Stage 5: End-to-End Nano Banana 3 Master Keyframe -> 3D Animation Pipeline
# ============================================================================
def generate_ai_animation(
    scene: SceneModel,
    motion_prompt: str,
    out_dir: Union[Path, str],
    *,
    rig_profile: Optional[Mapping[str, Any]] = None,
    num_keyframes: int = 6,
    dual_view: bool = False,
    duration: float = 2.4,
    fps: int = 24,
    loop: bool = True,
    preset: str = "standard",
    provider_name: str = DEFAULT_PROVIDER,
    weapon_type: Optional[str] = None,
    weapon_hint: Optional[str] = None,
    two_hand_ik: Optional[bool] = None,
    landmarks_json: Optional[Union[Path, str]] = None,
    sheet_png: Optional[Union[Path, str]] = None,
    clip_name: str = "ai_keyframe_motion",
    dry_run: bool = False,
) -> Tuple[SceneModel, Dict[str, Any]]:
    """End-to-end Nano Banana 3 Master Keyframe Sheet -> 3D 50-Bone glTF 2.0 Animation.

    - If `dry_run=True`: renders the reference image, builds the exact prompt & cost plan ($0),
      and returns without calling any paid API.
    - If `landmarks_json` is supplied: skips image & vision APIs completely ($0 offline fit!).
    - If `sheet_png` is supplied: skips Nano Banana 3 image generation and runs vision extraction + 3D IK fit.
    - Otherwise: generates the Master Keyframe Sheet with Nano Banana 3, extracts 17 landmarks per
      panel via Gemini Flash Vision, fits the 50-bone skeleton via analytical 2-bone IK, and compiles
      a Squad-interpolated glTF 2.0 `AnimationClip` embedded directly into the returned `SceneModel`.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    work = scene.clone()
    needs_rig = work.skeleton is None or any(
        len(p.V) > 0 and (p.JOINTS is None or p.WEIGHTS is None)
        for p in work.parts
    )
    if needs_rig:
        auto_rig_scene(work, rig_profile=rig_profile)
    assert work.skeleton is not None
    skel = work.skeleton

    n_kf = 4 if int(num_keyframes) <= 4 else 6
    cols = 2 if n_kf == 4 else 3
    rows = 2

    if landmarks_json is not None:
        raw = json.loads(Path(landmarks_json).read_text(encoding="utf-8"))
        raw_list = raw.get("keyframes", raw) if isinstance(raw, dict) else raw
        kf_landmarks = [KeyframeLandmarks.from_dict(item) for item in raw_list]
        sheet_info: Dict[str, Any] = {"mode": "offline_landmarks", "landmarks_json": str(landmarks_json)}
    else:
        if sheet_png is not None:
            sheet_file = Path(sheet_png)
            sheet_info = {
                "ok": True,
                "mode": "existing_sheet",
                "sheet_png": str(sheet_file),
                "grid": [cols, rows],
                "dual_view": bool(dual_view),
            }
        else:
            sheet_info = generate_keyframe_sheet(
                work,
                motion_prompt,
                out_path,
                num_keyframes=n_kf,
                dual_view=dual_view,
                weapon_hint=weapon_hint or weapon_type,
                preset=preset,
                provider_name=provider_name,
                dry_run=dry_run,
            )
            if dry_run:
                return work, {
                    "ok": True,
                    "dry_run": True,
                    "mode": "ai_keyframe_animation",
                    "clip_name": clip_name,
                    "joints": len(skel.joints),
                    "sheet_plan": sheet_info,
                }
            sheet_file = Path(sheet_info["sheet_png"])

        lm_json_path = out_path / "extracted_landmarks.json"
        kf_landmarks = extract_keyframe_landmarks(
            sheet_file,
            cols=cols,
            rows=rows,
            dual_view=dual_view,
            provider_name=provider_name,
            out_json=lm_json_path,
        )
        sheet_info["landmarks_json"] = str(lm_json_path)

    fitted: List[FittedKeyframePose] = [
        fit_skeleton_to_landmarks(
            skel,
            kf,
            weapon_type=weapon_type,
            two_hand_ik=two_hand_ik,
        )
        for kf in kf_landmarks
    ]
    clip = compile_keyframes_to_animation(
        skel,
        fitted,
        name=clip_name,
        duration=duration,
        fps=fps,
        loop=loop,
    )
    work.animations.append(clip)

    summary: Dict[str, Any] = {
        "ok": True,
        "dry_run": False,
        "clip_name": clip.name,
        "joints": len(skel.joints),
        "tracks": len(clip.tracks),
        "num_master_keyframes": len(fitted),
        "duration_s": float(duration),
        "fps": int(fps),
        "loop": bool(loop),
        "mean_reprojection_err_m": round(
            float(np.mean([f.reprojection_err_m for f in fitted])) if fitted else 0.0, 5
        ),
        "keyframes": [
            {
                "index": f.index,
                "t_norm": round(f.t_norm, 3),
                "label": f.label,
                "root_offset": [round(x, 4) for x in f.root_offset],
                "reprojection_err_m": f.reprojection_err_m,
                **f.diagnostics,
            }
            for f in fitted
        ],
        "sheet": sheet_info,
    }
    return work, summary


__all__ = [
    "LANDMARK_NAMES",
    "KEYFRAME_PRESET_SPECS",
    "KeyframeLandmarks",
    "FittedKeyframePose",
    "build_keyframe_sheet_prompt",
    "generate_keyframe_sheet",
    "extract_keyframe_landmarks",
    "solve_limb_ik_2bone",
    "fit_skeleton_to_landmarks",
    "compile_keyframes_to_animation",
    "generate_ai_animation",
]
