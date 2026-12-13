"""MotionScript (`.b2m.anim`) Declarative Animation DSL, AST, Parser, Macros & Builder.

Continuous seconds-based animation specification language designed for human and
programmatic authoring of 50-bone humanoid animations in Banana2Mesh.

Conventions (matched to `banana2mesh.rig`):
- Right-handed coordinate system: +Y up, +Z front, +X character left.
- Unit quaternions stored as `(x, y, z, w)`.
- Euler XYZ rotations in degrees correspond to `R = Rz(rz) @ Ry(ry) @ Rx(rx)`.
- Anatomical L/R mirroring is performed *pre-quaternion* across the YZ sagittal
  plane: `(dx, dy, dz) -> (-dx, dy, dz)`, `(rx, ry, rz) -> (rx, -ry, -rz)`,
  and `_r` <-> `_l` joint suffixes.

Exports:
- AST & Policy dataclasses: `InterpKind`, `TrackKey`, `MotionTrack`,
  `AllowContactWindow`, `CollisionPolicy`, `GarmentProxySpec`, `GripKey`,
  `FootCommand`, `MotionEvent`, `MotionClipSpec`.
- Easing & additive track sampling: `eval_easing`, `sample_vec3_additive`,
  `sample_quat_additive`, `sample_scalar_additive`.
- Parser & serializer: `parse_motion_script`, `parse_motion_file`,
  `serialize_motion_script`, `MotionScriptParseError`.
- Compile-time motion macros: `MOTION_MACROS`, `expand_macro`, `mirror_bone_name`,
  `mirror_euler_deg`.
- Fluent Python authoring API: `ClipBuilder`.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from banana2mesh.rig import (
    BONE_NAMES,
    HAND_POSE_PRESETS,
    build_hand_pose,
    euler_xyz_to_quat,
    quat_mul,
    quat_normalize,
    quat_slerp,
)

# ============================================================================
# 1. Easing & Interpolation Primitives
# ============================================================================
class InterpKind(str, Enum):
    """Supported continuous-time interpolation and easing modes."""

    LINEAR = "linear"
    SMOOTH = "smooth"
    CUBIC = "cubic"
    QUINTIC = "quintic"
    EASE_IN_OUT = "ease_in_out"
    EASE_IN = "ease_in"
    EASE_OUT = "ease_out"
    SLERP = "slerp"
    STEP = "step"


_INTERP_ALIASES: Dict[str, InterpKind] = {
    "linear": InterpKind.LINEAR,
    "lerp": InterpKind.LINEAR,
    "smooth": InterpKind.SMOOTH,
    "smoothstep": InterpKind.SMOOTH,
    "cubic": InterpKind.CUBIC,
    "quintic": InterpKind.QUINTIC,
    "smootherstep": InterpKind.QUINTIC,
    "ease_in_out": InterpKind.EASE_IN_OUT,
    "ease-in-out": InterpKind.EASE_IN_OUT,
    "easeinout": InterpKind.EASE_IN_OUT,
    "ease_in": InterpKind.EASE_IN,
    "ease-in": InterpKind.EASE_IN,
    "easein": InterpKind.EASE_IN,
    "ease_out": InterpKind.EASE_OUT,
    "ease-out": InterpKind.EASE_OUT,
    "easeout": InterpKind.EASE_OUT,
    "slerp": InterpKind.SLERP,
    "step": InterpKind.STEP,
    "hold": InterpKind.STEP,
    "constant": InterpKind.STEP,
}


def normalize_interp(kind: Union[str, InterpKind]) -> InterpKind:
    """Resolve string/enum easing names into a canonical `InterpKind`."""
    if isinstance(kind, InterpKind):
        return kind
    key = str(kind).strip().lower()
    if key in _INTERP_ALIASES:
        return _INTERP_ALIASES[key]
    valid = ", ".join(sorted({m.value for m in InterpKind}))
    raise ValueError(f"Unknown interpolation kind '{kind}'. Expected one of: {valid}")


def eval_easing(u: float, kind: Union[str, InterpKind] = InterpKind.QUINTIC) -> float:
    """Evaluate exact normalized easing warp `f(u) -> [0, 1]` for `u in [0, 1]`.

    - `linear` / `slerp`: `u`
    - `smooth` / `cubic`: C^1 Hermite smoothstep `u^2 * (3 - 2*u)`
    - `quintic` / `ease_in_out`: C^2 Perlin smootherstep `u^3 * (u * (6*u - 15) + 10)`
    - `ease_in`: cubic acceleration `u^3`
    - `ease_out`: cubic deceleration `1 - (1 - u)^3`
    - `step`: piecewise constant `0.0` for `u < 1.0`, else `1.0`
    """
    t = max(0.0, min(1.0, float(u)))
    k = normalize_interp(kind)
    if k in (InterpKind.LINEAR, InterpKind.SLERP):
        return t
    if k in (InterpKind.SMOOTH, InterpKind.CUBIC):
        return t * t * (3.0 - 2.0 * t)
    if k in (InterpKind.QUINTIC, InterpKind.EASE_IN_OUT):
        return t * t * t * (t * (6.0 * t - 15.0) + 10.0)
    if k == InterpKind.EASE_IN:
        return t * t * t
    if k == InterpKind.EASE_OUT:
        inv = 1.0 - t
        return 1.0 - inv * inv * inv
    if k == InterpKind.STEP:
        return 0.0 if t < 1.0 else 1.0
    return t


# ============================================================================
# 2. Pre-Quaternion Anatomical L/R Mirroring Utilities
# ============================================================================
_BONE_NAME_SET = frozenset(BONE_NAMES)


def mirror_bone_name(bone_name: str) -> str:
    """Swap anatomical left/right suffix (`_l` <-> `_r`) on a bone name."""
    if bone_name.endswith("_r"):
        return bone_name[:-2] + "_l"
    if bone_name.endswith("_l"):
        return bone_name[:-2] + "_r"
    return bone_name


def mirror_euler_deg(
    rx: float,
    ry: float,
    rz: float,
) -> Tuple[float, float, float]:
    """Exact pre-quaternion sagittal mirror across the YZ plane (`X -> -X`).

    For `R = Rz(rz) @ Ry(ry) @ Rx(rx)` and `S = diag(-1, 1, 1)`:
        `S @ R(rx, ry, rz) @ S == R(rx, -ry, -rz)`.
    """
    return (float(rx), -float(ry), -float(rz))


def mirror_vec3(v: Sequence[float]) -> Tuple[float, float, float]:
    """Mirror a 3D translation/vector across the YZ sagittal plane (`X -> -X`)."""
    return (-float(v[0]), float(v[1]), float(v[2]))


def _normalize_side(side: str, allow_both: bool = False) -> str:
    s = str(side).strip().lower()
    if s in ("l", "left"):
        return "l"
    if s in ("r", "right"):
        return "r"
    if allow_both and s in ("both", "lr", "rl", "all"):
        return "both"
    expected = "'L', 'R', or 'both'" if allow_both else "'L' or 'R'"
    raise ValueError(f"Invalid side '{side}' (expected {expected}).")


# ============================================================================
# 3. Core AST & Policy Data Structures
# ============================================================================
TrackValue = Union[float, Tuple[float, ...]]
VALID_TRACK_KINDS = ("rot_euler", "rot_quat", "pos", "scalar")
VALID_COLLISION_MODES = ("strict", "auto", "flex")
VALID_FOOT_MODES = ("lock", "step", "release", "recenter")


def _coerce_track_value(kind: str, value: Any) -> TrackValue:
    if kind == "scalar":
        if isinstance(value, (list, tuple)):
            return float(value[0])
        return float(value)
    if kind in ("rot_euler", "pos"):
        if isinstance(value, (int, float)):
            return (float(value), 0.0, 0.0)
        vals = tuple(float(v) for v in value)
        if len(vals) != 3:
            raise ValueError(f"Track kind '{kind}' requires 3 floats, got {len(vals)}.")
        return vals
    if kind == "rot_quat":
        vals = tuple(float(v) for v in value)
        if len(vals) != 4:
            raise ValueError(f"Track kind 'rot_quat' requires 4 floats, got {len(vals)}.")
        q = quat_normalize(vals)
        return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    raise ValueError(f"Unsupported track kind '{kind}'. Expected one of {VALID_TRACK_KINDS}.")


@dataclass
class TrackKey:
    """Single keyframe on a `MotionTrack` at continuous time `time_s` (seconds)."""

    time_s: float
    value: TrackValue
    interp: str = InterpKind.QUINTIC.value

    def __post_init__(self) -> None:
        self.time_s = float(self.time_s)
        self.interp = normalize_interp(self.interp).value
        if isinstance(self.value, list):
            self.value = tuple(float(v) for v in self.value)
        elif isinstance(self.value, tuple):
            self.value = tuple(float(v) for v in self.value)
        else:
            self.value = float(self.value)


@dataclass
class MotionTrack:
    """Continuous-time keyframed channel (`rot_euler`, `rot_quat`, `pos`, or `scalar`)."""

    name: str
    kind: str = "rot_euler"
    keys: List[TrackKey] = field(default_factory=list)
    additive: bool = False

    def __post_init__(self) -> None:
        if self.kind not in VALID_TRACK_KINDS:
            raise ValueError(f"Invalid track kind '{self.kind}'. Valid: {VALID_TRACK_KINDS}")
        self.additive = bool(self.additive)
        coerced: List[TrackKey] = []
        for k in self.keys:
            coerced.append(
                TrackKey(
                    time_s=k.time_s,
                    value=_coerce_track_value(self.kind, k.value),
                    interp=k.interp,
                )
            )
        coerced.sort(key=lambda item: item.time_s)
        self.keys = coerced

    def identity_value(self) -> TrackValue:
        if self.kind == "scalar":
            return 0.0
        if self.kind == "rot_quat":
            return (0.0, 0.0, 0.0, 1.0)
        return (0.0, 0.0, 0.0)

    def add_key(
        self,
        time_s: float,
        value: Any,
        interp: Union[str, InterpKind] = InterpKind.QUINTIC,
    ) -> TrackKey:
        """Insert or update a key at `time_s`, keeping keys sorted in ascending time."""
        t = float(time_s)
        coerced = _coerce_track_value(self.kind, value)
        key = TrackKey(time_s=t, value=coerced, interp=normalize_interp(interp).value)
        for idx, existing in enumerate(self.keys):
            if abs(existing.time_s - t) <= 1e-9:
                self.keys[idx] = key
                return key
        self.keys.append(key)
        self.keys.sort(key=lambda item: item.time_s)
        return key

    def has_key_at(self, time_s: float, tol: float = 1e-6) -> bool:
        t = float(time_s)
        return any(abs(k.time_s - t) <= tol for k in self.keys)

    def _find_bracket(
        self,
        t: float,
        loop_duration: Optional[float] = None,
    ) -> Tuple[Optional[TrackKey], Optional[TrackKey], float]:
        if not self.keys:
            return None, None, 0.0
        qt = float(t)
        if loop_duration is not None and loop_duration > 1e-9:
            qt = qt % float(loop_duration)
        if len(self.keys) == 1 or qt <= self.keys[0].time_s:
            return self.keys[0], self.keys[0], 0.0
        if qt >= self.keys[-1].time_s:
            return self.keys[-1], self.keys[-1], 0.0

        # Binary search for bracket [lo, lo + 1]
        lo = 0
        hi = len(self.keys) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if self.keys[mid].time_s <= qt:
                lo = mid
            else:
                hi = mid
        k0 = self.keys[lo]
        k1 = self.keys[lo + 1]
        span = k1.time_s - k0.time_s
        if span <= 1e-12:
            return k1, k1, 0.0
        u = max(0.0, min(1.0, (qt - k0.time_s) / span))
        return k0, k1, u

    def sample(
        self,
        t: float,
        loop_duration: Optional[float] = None,
    ) -> TrackValue:
        """Evaluate the track in its native representation at time `t` (seconds)."""
        k0, k1, u = self._find_bracket(t, loop_duration=loop_duration)
        if k0 is None or k1 is None:
            return self.identity_value()
        if k0 is k1 or u <= 0.0:
            return k0.value
        if u >= 1.0:
            return k1.value
        if k0.interp == InterpKind.STEP.value:
            return k0.value

        w = eval_easing(u, k1.interp)
        if self.kind == "scalar":
            v0 = float(k0.value)  # type: ignore[arg-type]
            v1 = float(k1.value)  # type: ignore[arg-type]
            return v0 + (v1 - v0) * w
        if self.kind in ("pos", "rot_euler"):
            a = k0.value  # type: ignore[assignment]
            b = k1.value  # type: ignore[assignment]
            return (
                float(a[0]) + (float(b[0]) - float(a[0])) * w,
                float(a[1]) + (float(b[1]) - float(a[1])) * w,
                float(a[2]) + (float(b[2]) - float(a[2])) * w,
            )
        if self.kind == "rot_quat":
            return quat_slerp(k0.value, k1.value, w)  # type: ignore[arg-type]
        return self.identity_value()

    def sample_quat(
        self,
        t: float,
        loop_duration: Optional[float] = None,
    ) -> Tuple[float, float, float, float]:
        """Evaluate a rotation track as a unit `(x, y, z, w)` quaternion at time `t`."""
        if self.kind not in ("rot_euler", "rot_quat"):
            raise TypeError(f"Track '{self.name}' has kind '{self.kind}', not a rotation track.")
        k0, k1, u = self._find_bracket(t, loop_duration=loop_duration)
        if k0 is None or k1 is None:
            return (0.0, 0.0, 0.0, 1.0)
        if self.kind == "rot_quat":
            val = self.sample(t, loop_duration=loop_duration)
            return (float(val[0]), float(val[1]), float(val[2]), float(val[3]))  # type: ignore[index]

        # rot_euler track
        if k0 is k1 or u <= 0.0 or k0.interp == InterpKind.STEP.value:
            e = k0.value  # type: ignore[assignment]
            return euler_xyz_to_quat(float(e[0]), float(e[1]), float(e[2]))
        if u >= 1.0:
            e = k1.value  # type: ignore[assignment]
            return euler_xyz_to_quat(float(e[0]), float(e[1]), float(e[2]))
        if k1.interp == InterpKind.SLERP.value:
            e0 = k0.value  # type: ignore[assignment]
            e1 = k1.value  # type: ignore[assignment]
            q0 = euler_xyz_to_quat(float(e0[0]), float(e0[1]), float(e0[2]))
            q1 = euler_xyz_to_quat(float(e1[0]), float(e1[1]), float(e1[2]))
            return quat_slerp(q0, q1, u)
        e = self.sample(t, loop_duration=loop_duration)
        return euler_xyz_to_quat(float(e[0]), float(e[1]), float(e[2]))  # type: ignore[index]


@dataclass
class AllowContactWindow:
    """Explicit temporal allowance for intentional body/prop contact pairs."""

    pairs: List[Tuple[str, str]]
    t0: float
    t1: float
    exit_blend: float = 0.15
    reason: str = ""

    def __post_init__(self) -> None:
        self.pairs = [(str(a).strip(), str(b).strip()) for a, b in self.pairs]
        self.t0 = float(self.t0)
        self.t1 = float(self.t1)
        if self.t1 < self.t0:
            self.t0, self.t1 = self.t1, self.t0
        self.exit_blend = max(0.0, float(self.exit_blend))
        self.reason = str(self.reason)

    def allowance_weight(self, t: float) -> float:
        """Return `[0, 1]` allowance strength at time `t` (with smooth exit blend)."""
        qt = float(t)
        if qt < self.t0:
            return 0.0
        if qt <= self.t1:
            return 1.0
        if self.exit_blend <= 1e-9 or qt >= self.t1 + self.exit_blend:
            return 0.0
        u = (qt - self.t1) / self.exit_blend
        return 1.0 - eval_easing(u, InterpKind.QUINTIC)


@dataclass
class CollisionPolicy:
    """Self-collision & anti-penetration solver policy for clip compilation."""

    mode: str = "auto"
    iteration_budget: int = 8
    penetration_tolerance_m: float = 0.002
    deviation_budget_deg: float = 8.0
    allow_contacts: List[AllowContactWindow] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.mode = str(self.mode).strip().lower()
        if self.mode not in VALID_COLLISION_MODES:
            raise ValueError(
                f"Invalid collision mode '{self.mode}'. Expected one of {VALID_COLLISION_MODES}."
            )
        self.iteration_budget = max(0, int(self.iteration_budget))
        self.penetration_tolerance_m = max(0.0, float(self.penetration_tolerance_m))
        self.deviation_budget_deg = max(0.0, float(self.deviation_budget_deg))


@dataclass
class GarmentProxySpec:
    """Cloth / garment clearance and secondary-motion proxy parameters."""

    profile: str = "standard"
    thigh_clearance_m: float = 0.042
    cape_drag: float = 0.78
    skirt_flare_limit_deg: float = 56.0
    lag_tau_s: float = 0.12

    def __post_init__(self) -> None:
        self.profile = str(self.profile).strip()
        self.thigh_clearance_m = max(0.0, float(self.thigh_clearance_m))
        self.cape_drag = max(0.0, min(1.0, float(self.cape_drag)))
        self.skirt_flare_limit_deg = max(0.0, min(180.0, float(self.skirt_flare_limit_deg)))
        self.lag_tau_s = max(0.0, float(self.lag_tau_s))


@dataclass
class GripKey:
    """Weapon grip coupling and impact-recoil keyframe."""

    time_s: float
    weapon: str = "primary"
    tightness: float = 0.9
    two_handed: bool = False
    hilt_offset_m: float = 0.0
    impulse_nm: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        self.time_s = float(self.time_s)
        self.weapon = str(self.weapon).strip() or "primary"
        self.tightness = max(0.0, min(1.0, float(self.tightness)))
        self.two_handed = bool(self.two_handed)
        self.hilt_offset_m = float(self.hilt_offset_m)
        imp = tuple(float(v) for v in self.impulse_nm)
        if len(imp) != 3:
            raise ValueError("GripKey.impulse_nm must be a 3-tuple (ix, iy, iz).")
        self.impulse_nm = imp


@dataclass
class FootCommand:
    """Foot-lock locomotion directive (`lock`, `step`, `release`, or `recenter`)."""

    time_s: float
    side: str
    mode: str
    target_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw_deg: float = 0.0
    load_n: float = 0.0
    easing: str = InterpKind.QUINTIC.value
    duration_s: float = 0.0
    lift_m: float = 0.12

    def __post_init__(self) -> None:
        self.time_s = float(self.time_s)
        self.mode = str(self.mode).strip().lower()
        if self.mode not in VALID_FOOT_MODES:
            raise ValueError(
                f"Invalid FootCommand mode '{self.mode}'. Expected one of {VALID_FOOT_MODES}."
            )
        self.side = _normalize_side(self.side, allow_both=True)
        off = tuple(float(v) for v in self.target_offset)
        if len(off) != 3:
            raise ValueError("FootCommand.target_offset must be a 3-tuple (dx, dy, dz).")
        self.target_offset = off
        self.yaw_deg = float(self.yaw_deg)
        self.load_n = float(self.load_n)
        self.easing = normalize_interp(self.easing).value
        self.duration_s = max(0.0, float(self.duration_s))
        self.lift_m = max(0.0, float(self.lift_m))


@dataclass
class MotionEvent:
    """Discrete semantic event marker on the timeline (impact, footstep, VFX, audio)."""

    time_s: float
    name: str
    params: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.time_s = float(self.time_s)
        self.name = str(self.name).strip()


# ============================================================================
# 4. Additive Semantic Prefix Layering Helpers
# ============================================================================
def _iter_tracks(
    tracks: Union[Mapping[str, MotionTrack], Sequence[MotionTrack]],
) -> Iterable[MotionTrack]:
    if isinstance(tracks, Mapping):
        return tracks.values()
    return tracks


def _matches_prefix(track_name: str, prefix: str) -> bool:
    if track_name == prefix:
        return True
    if track_name.startswith(prefix + "."):
        return True
    if track_name.startswith(prefix + ":"):
        return True
    if track_name.startswith(prefix + "/"):
        return True
    return False


def sample_vec3_additive(
    tracks: Union[Mapping[str, MotionTrack], Sequence[MotionTrack]],
    prefix: str,
    t: float,
    loop_duration: Optional[float] = None,
) -> Tuple[float, float, float]:
    """Sum all 3-vector (`pos` or `rot_euler`) tracks matching `<prefix>` or `<prefix>.*`.

    Base (non-additive) lanes and additive lanes matching the semantic prefix
    are accumulated cleanly in declaration order.
    """
    sx, sy, sz = 0.0, 0.0, 0.0
    for tr in _iter_tracks(tracks):
        if tr.kind not in ("pos", "rot_euler"):
            continue
        if not _matches_prefix(tr.name, prefix):
            continue
        val = tr.sample(t, loop_duration=loop_duration)
        sx += float(val[0])  # type: ignore[index]
        sy += float(val[1])  # type: ignore[index]
        sz += float(val[2])  # type: ignore[index]
    return (sx, sy, sz)


def sample_quat_additive(
    tracks: Union[Mapping[str, MotionTrack], Sequence[MotionTrack]],
    joint: str,
    t: float,
    loop_duration: Optional[float] = None,
) -> Tuple[float, float, float, float]:
    """Compose all rotation tracks matching `<joint>` or `<joint>.*` via Hamilton product.

    Non-additive base tracks are applied first; additive delta tracks are
    right-multiplied in declaration order (`q_total = q_base * q_add1 * q_add2 ...`).
    """
    base_lanes: List[MotionTrack] = []
    add_lanes: List[MotionTrack] = []
    for tr in _iter_tracks(tracks):
        if tr.kind not in ("rot_euler", "rot_quat"):
            continue
        if not _matches_prefix(tr.name, joint):
            continue
        if tr.additive:
            add_lanes.append(tr)
        else:
            base_lanes.append(tr)

    q_total: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    for tr in base_lanes:
        q_total = quat_mul(q_total, tr.sample_quat(t, loop_duration=loop_duration))
    for tr in add_lanes:
        q_total = quat_mul(q_total, tr.sample_quat(t, loop_duration=loop_duration))
    return q_total


def sample_scalar_additive(
    tracks: Union[Mapping[str, MotionTrack], Sequence[MotionTrack]],
    prefix: str,
    t: float,
    loop_duration: Optional[float] = None,
) -> float:
    """Sum all `scalar` tracks matching `<prefix>` or `<prefix>.*`."""
    total = 0.0
    for tr in _iter_tracks(tracks):
        if tr.kind != "scalar":
            continue
        if not _matches_prefix(tr.name, prefix):
            continue
        total += float(tr.sample(t, loop_duration=loop_duration))  # type: ignore[arg-type]
    return total


@dataclass
class MotionClipSpec:
    """Complete parsed/compiled specification of a MotionScript animation clip."""

    name: str = "untitled"
    duration: float = 1.0
    loop: bool = False
    pre_roll: float = 0.0
    fps_hint: int = 24
    collision: CollisionPolicy = field(default_factory=CollisionPolicy)
    garment: GarmentProxySpec = field(default_factory=GarmentProxySpec)
    tracks: Dict[str, MotionTrack] = field(default_factory=dict)
    grip_keys: List[GripKey] = field(default_factory=list)
    foot_commands: List[FootCommand] = field(default_factory=list)
    events: List[MotionEvent] = field(default_factory=list)
    phase_meta: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.name = str(self.name).strip() or "untitled"
        self.duration = max(1e-4, float(self.duration))
        self.loop = bool(self.loop)
        self.pre_roll = max(0.0, float(self.pre_roll))
        self.fps_hint = max(1, int(self.fps_hint))
        self.grip_keys.sort(key=lambda g: g.time_s)
        self.foot_commands.sort(key=lambda f: f.time_s)
        self.events.sort(key=lambda e: e.time_s)

    def get_or_create_track(
        self,
        name: str,
        kind: str = "rot_euler",
        additive: bool = False,
    ) -> MotionTrack:
        if name in self.tracks:
            tr = self.tracks[name]
            if tr.kind != kind:
                raise ValueError(
                    f"Track '{name}' already exists with kind '{tr.kind}', cannot access as '{kind}'."
                )
            return tr
        tr = MotionTrack(name=name, kind=kind, keys=[], additive=additive)
        self.tracks[name] = tr
        return tr

    def sample_vec3_additive(self, prefix: str, t: float) -> Tuple[float, float, float]:
        """Sample and sum all matching `<prefix>` / `<prefix>.*` 3-vector lanes at time `t`."""
        ld = self.duration if self.loop else None
        return sample_vec3_additive(self.tracks, prefix, t, loop_duration=ld)

    def sample_quat_additive(self, joint: str, t: float) -> Tuple[float, float, float, float]:
        """Sample and multiply all matching `<joint>` / `<joint>.*` rotation lanes at time `t`."""
        ld = self.duration if self.loop else None
        return sample_quat_additive(self.tracks, joint, t, loop_duration=ld)

    def sample_scalar_additive(self, prefix: str, t: float) -> float:
        """Sample and sum all matching `<prefix>` / `<prefix>.*` scalar lanes at time `t`."""
        ld = self.duration if self.loop else None
        return sample_scalar_additive(self.tracks, prefix, t, loop_duration=ld)

    def sample_pose_quats(self, t: float) -> Dict[str, Tuple[float, float, float, float]]:
        """Evaluate local `(x, y, z, w)` quaternions for all animated skeleton bones at time `t`."""
        roots: List[str] = []
        seen = set()
        for name, tr in self.tracks.items():
            if tr.kind not in ("rot_euler", "rot_quat"):
                continue
            base = name.split(".", 1)[0].split(":", 1)[0].split("/", 1)[0]
            if base not in seen:
                seen.add(base)
                roots.append(base)
        return {joint: self.sample_quat_additive(joint, t) for joint in roots}

    def to_script(self) -> str:
        """Serialize this `MotionClipSpec` to valid `.b2m.anim` MotionScript text."""
        return serialize_motion_script(self)


# ============================================================================
# 5. Compile-Time Motion Macros Registry (`MOTION_MACROS` + `expand_macro`)
# ============================================================================
@dataclass
class MacroExpansion:
    """Artifacts emitted by a compile-time motion macro over `[t0, t1]`."""

    tracks: Dict[str, MotionTrack] = field(default_factory=dict)
    grip_keys: List[GripKey] = field(default_factory=list)
    foot_commands: List[FootCommand] = field(default_factory=list)
    events: List[MotionEvent] = field(default_factory=list)


def _add_euler_curve(
    out_tracks: Dict[str, MotionTrack],
    bone_name: str,
    t0: float,
    span: float,
    samples: Sequence[Tuple[float, Tuple[float, float, float], str]],
    *,
    mirror: bool = False,
    suffix: str = "",
    additive: bool = False,
) -> None:
    target_bone = mirror_bone_name(bone_name) if mirror else bone_name
    track_name = f"{target_bone}.{suffix}" if suffix else target_bone
    tr = out_tracks.get(track_name)
    if tr is None:
        tr = MotionTrack(name=track_name, kind="rot_euler", keys=[], additive=additive)
        out_tracks[track_name] = tr
    for frac, (rx, ry, rz), interp in samples:
        val = mirror_euler_deg(rx, ry, rz) if mirror else (float(rx), float(ry), float(rz))
        tr.add_key(t0 + span * float(frac), val, interp=interp)


def _add_hand_pose_curve(
    out_tracks: Dict[str, MotionTrack],
    side: str,
    preset: str,
    t0: float,
    t1: float,
    *,
    easing: str = "quintic",
    scale: float = 1.0,
    suffix: str = "",
) -> None:
    finger_map = build_hand_pose(preset, side=side, scale=scale)
    for bname, euler in finger_map.items():
        track_name = f"{bname}.{suffix}" if suffix else bname
        tr = out_tracks.get(track_name)
        if tr is None:
            tr = MotionTrack(name=track_name, kind="rot_euler", keys=[], additive=False)
            out_tracks[track_name] = tr
        if not tr.has_key_at(t0):
            tr.add_key(t0, euler, interp=easing)
        tr.add_key(t1, euler, interp=easing)


def _macro_strike_punch(
    t0: float,
    t1: float,
    easing: str = "quintic",
    *,
    side: str = "R",
    reach: float = 0.45,
    chamber: float = 0.18,
    axial_turn: float = 32.0,
    layer_suffix: str = "",
) -> MacroExpansion:
    """Right-canonical straight/cross punch mirrored pre-quaternion for `side='L'`."""
    sd = _normalize_side(side)
    mirror = sd == "l"
    span = max(1e-4, float(t1) - float(t0))
    reach_s = max(0.1, float(reach)) / 0.45
    chamb_s = max(0.0, float(chamber)) / 0.18
    turn = float(axial_turn)

    exp = MacroExpansion()
    # Canonical RIGHT punch: coil right (-ry), drive left (+ry), extend right arm (-rx forward)
    curves: Dict[str, List[Tuple[float, Tuple[float, float, float], str]]] = {
        "pelvis": [
            (0.00, (3.0, -4.0, 0.0), easing),
            (0.24, (5.0, -turn * 0.45 * chamb_s, 2.0), "ease_in"),
            (0.56, (7.0, turn * 0.55, -3.0), "ease_out"),
            (1.00, (3.0, 6.0, 0.0), easing),
        ],
        "spine": [
            (0.00, (2.0, -2.0, 0.0), easing),
            (0.24, (4.0, -turn * 0.35 * chamb_s, 3.0), "ease_in"),
            (0.56, (8.0, turn * 0.45, -3.0), "ease_out"),
            (1.00, (3.0, 4.0, 0.0), easing),
        ],
        "chest": [
            (0.00, (2.0, -2.0, 0.0), easing),
            (0.24, (3.0, -turn * 0.40 * chamb_s, 2.0), "ease_in"),
            (0.56, (6.0, turn * 0.55, -2.0), "ease_out"),
            (1.00, (2.0, 4.0, 0.0), easing),
        ],
        "neck": [
            (0.00, (0.0, 4.0, 0.0), easing),
            (0.24, (2.0, turn * 0.40 * chamb_s, -1.0), "ease_in"),
            (0.56, (4.0, -turn * 0.55, 2.0), "ease_out"),
            (1.00, (1.0, -4.0, 0.0), easing),
        ],
        "head": [
            (0.00, (0.0, 4.0, 0.0), easing),
            (0.24, (2.0, turn * 0.45 * chamb_s, -1.0), "ease_in"),
            (0.56, (3.0, -turn * 0.65, 2.0), "ease_out"),
            (1.00, (1.0, -6.0, 0.0), easing),
        ],
        # Striking arm (right)
        "shoulder_r": [
            (0.00, (-4.0, 0.0, -4.0), easing),
            (0.24, (8.0 * chamb_s, -12.0 * chamb_s, -8.0), "ease_in"),
            (0.56, (-14.0 * reach_s, 18.0 * reach_s, -6.0), "ease_out"),
            (1.00, (-4.0, 4.0, -4.0), easing),
        ],
        "upper_arm_r": [
            (0.00, (-34.0, -6.0, -14.0), easing),
            (0.24, (22.0 * chamb_s, -10.0, -22.0), "ease_in"),
            (0.56, (-86.0 - 8.0 * (reach_s - 1.0), 12.0, -6.0), "ease_out"),
            (1.00, (-38.0, -4.0, -14.0), easing),
        ],
        "forearm_r": [
            (0.00, (-78.0, 0.0, 8.0), easing),
            (0.24, (-104.0, -12.0, 14.0), "ease_in"),
            (0.56, (-8.0, 42.0, 4.0), "ease_out"),
            (1.00, (-82.0, 4.0, 8.0), easing),
        ],
        "hand_r": [
            (0.00, (0.0, 0.0, 0.0), easing),
            (0.24, (4.0, -6.0, 0.0), "ease_in"),
            (0.56, (-4.0, 8.0, 0.0), "ease_out"),
            (1.00, (0.0, 0.0, 0.0), easing),
        ],
        # Non-striking guard arm (left) counter-pulls to protect jaw
        "shoulder_l": [
            (0.00, (-4.0, 0.0, 4.0), easing),
            (0.24, (-8.0, 6.0, 6.0), "ease_in"),
            (0.56, (6.0, -10.0, 4.0), "ease_out"),
            (1.00, (-4.0, 0.0, 4.0), easing),
        ],
        "upper_arm_l": [
            (0.00, (-46.0, 8.0, 14.0), easing),
            (0.24, (-54.0, 12.0, 16.0), "ease_in"),
            (0.56, (-36.0, -10.0, 18.0), "ease_out"),
            (1.00, (-48.0, 8.0, 14.0), easing),
        ],
        "forearm_l": [
            (0.00, (-86.0, 0.0, -10.0), easing),
            (0.24, (-92.0, 4.0, -12.0), "ease_in"),
            (0.56, (-108.0, -8.0, -14.0), "ease_out"),
            (1.00, (-88.0, 0.0, -10.0), easing),
        ],
        # Stance drive in legs
        "thigh_l": [
            (0.00, (-16.0, 6.0, 8.0), easing),
            (0.24, (-18.0, 8.0, 8.0), "ease_in"),
            (0.56, (-26.0, 4.0, 10.0), "ease_out"),
            (1.00, (-16.0, 6.0, 8.0), easing),
        ],
        "shin_l": [
            (0.00, (22.0, 0.0, -2.0), easing),
            (0.24, (24.0, 0.0, -2.0), "ease_in"),
            (0.56, (32.0, 0.0, -2.0), "ease_out"),
            (1.00, (22.0, 0.0, -2.0), easing),
        ],
        "thigh_r": [
            (0.00, (12.0, -8.0, -8.0), easing),
            (0.24, (16.0, -12.0, -8.0), "ease_in"),
            (0.56, (22.0, 10.0, -6.0), "ease_out"),
            (1.00, (12.0, -8.0, -8.0), easing),
        ],
        "shin_r": [
            (0.00, (16.0, 0.0, 2.0), easing),
            (0.24, (20.0, 0.0, 2.0), "ease_in"),
            (0.56, (14.0, 0.0, 2.0), "ease_out"),
            (1.00, (16.0, 0.0, 2.0), easing),
        ],
    }

    for bname, pts in curves.items():
        _add_euler_curve(exp.tracks, bname, t0, span, pts, mirror=mirror, suffix=layer_suffix)

    _add_hand_pose_curve(exp.tracks, "both", "fist", t0, t1, easing=easing, suffix=layer_suffix)

    # Subtle forward weight transfer on root.pos
    dx_chamber = -0.02 if not mirror else 0.02
    dx_apex = 0.025 if not mirror else -0.025
    pos_name = f"root.pos.{layer_suffix}" if layer_suffix else "root.pos.punch"
    pos_tr = MotionTrack(name=pos_name, kind="pos", additive=True)
    pos_tr.add_key(t0, (0.0, 0.0, 0.0), easing)
    pos_tr.add_key(t0 + span * 0.24, (dx_chamber, -0.015, -0.03 * chamb_s), "ease_in")
    pos_tr.add_key(t0 + span * 0.56, (dx_apex, -0.025, 0.08 * reach_s), "ease_out")
    pos_tr.add_key(t1, (0.0, 0.0, 0.0), easing)
    exp.tracks[pos_name] = pos_tr

    exp.foot_commands.append(FootCommand(time_s=t0, side="both", mode="lock", easing=easing))
    exp.events.append(
        MotionEvent(
            time_s=t0 + span * 0.56,
            name="strike.impact",
            params={"kind": "punch", "side": sd.upper(), "reach": float(reach)},
        )
    )
    return exp


def _macro_strike_slash(
    t0: float,
    t1: float,
    easing: str = "quintic",
    *,
    side: str = "R",
    arc: str = "diagonal",
    two_handed: bool = False,
    power: float = 1.0,
    layer_suffix: str = "",
) -> MacroExpansion:
    """Weapon slash macro supporting `diagonal`, `horizontal`, and `overhead` arcs."""
    sd = _normalize_side(side)
    mirror = sd == "l"
    arc_k = str(arc).strip().lower()
    if arc_k not in ("diagonal", "horizontal", "overhead"):
        raise ValueError(f"Unknown slash arc '{arc}'. Expected 'diagonal', 'horizontal', or 'overhead'.")
    span = max(1e-4, float(t1) - float(t0))
    pwr = max(0.25, min(1.8, float(power)))
    exp = MacroExpansion()

    # Right-canonical slash curves by arc type
    if arc_k == "overhead":
        arm_r_windup = (-158.0, -8.0, -14.0)
        arm_r_apex = (-56.0, 10.0, -6.0)
        arm_r_follow = (-12.0, 14.0, 6.0)
        fa_r_windup = (-52.0, 0.0, 8.0)
        fa_r_apex = (-16.0, 12.0, 4.0)
        fa_r_follow = (-24.0, 8.0, 4.0)
        chest_windup = (-12.0 * pwr, -10.0, 0.0)
        chest_apex = (16.0 * pwr, 12.0, -3.0)
        chest_follow = (12.0 * pwr, 16.0, -4.0)
        recoil = (0.0, -18.0 * pwr, -8.0 * pwr)
    elif arc_k == "horizontal":
        arm_r_windup = (-64.0, -28.0, -62.0)
        arm_r_apex = (-76.0, 32.0, 18.0)
        arm_r_follow = (-48.0, 44.0, 36.0)
        fa_r_windup = (-38.0, -16.0, 12.0)
        fa_r_apex = (-14.0, 26.0, 6.0)
        fa_r_follow = (-34.0, 32.0, 10.0)
        chest_windup = (4.0, -34.0 * pwr, 4.0)
        chest_apex = (8.0, 36.0 * pwr, -4.0)
        chest_follow = (6.0, 46.0 * pwr, -6.0)
        recoil = (-16.0 * pwr, 0.0, -6.0 * pwr)
    else:  # diagonal (kesa-giri high-right to low-left)
        arm_r_windup = (-138.0, -18.0, -36.0)
        arm_r_apex = (-58.0, 22.0, 10.0)
        arm_r_follow = (-16.0, 32.0, 24.0)
        fa_r_windup = (-48.0, -10.0, 10.0)
        fa_r_apex = (-16.0, 20.0, 6.0)
        fa_r_follow = (-28.0, 24.0, 8.0)
        chest_windup = (-8.0 * pwr, -26.0 * pwr, 5.0)
        chest_apex = (12.0 * pwr, 28.0 * pwr, -5.0)
        chest_follow = (10.0 * pwr, 38.0 * pwr, -6.0)
        recoil = (-12.0 * pwr, -12.0 * pwr, -6.0 * pwr)

    curves: Dict[str, List[Tuple[float, Tuple[float, float, float], str]]] = {
        "pelvis": [
            (0.00, (4.0, 6.0, 0.0), easing),
            (0.28, (2.0, -16.0 * pwr, 3.0), "ease_in"),
            (0.56, (8.0, 22.0 * pwr, -3.0), "ease_out"),
            (0.78, (6.0, 28.0 * pwr, -4.0), easing),
            (1.00, (4.0, 10.0, 0.0), easing),
        ],
        "spine": [
            (0.00, (3.0, 4.0, 0.0), easing),
            (0.28, (chest_windup[0] * 0.5, chest_windup[1] * 0.5, chest_windup[2] * 0.5), "ease_in"),
            (0.56, (chest_apex[0] * 0.5, chest_apex[1] * 0.5, chest_apex[2] * 0.5), "ease_out"),
            (0.78, (chest_follow[0] * 0.5, chest_follow[1] * 0.5, chest_follow[2] * 0.5), easing),
            (1.00, (3.0, 6.0, 0.0), easing),
        ],
        "chest": [
            (0.00, (2.0, 4.0, 0.0), easing),
            (0.28, chest_windup, "ease_in"),
            (0.56, chest_apex, "ease_out"),
            (0.78, chest_follow, easing),
            (1.00, (2.0, 6.0, 0.0), easing),
        ],
        "neck": [
            (0.00, (2.0, -6.0, 0.0), easing),
            (0.28, (4.0, 18.0 * pwr, -2.0), "ease_in"),
            (0.56, (2.0, -24.0 * pwr, 2.0), "ease_out"),
            (0.78, (2.0, -30.0 * pwr, 3.0), easing),
            (1.00, (2.0, -8.0, 0.0), easing),
        ],
        "head": [
            (0.00, (2.0, -6.0, 0.0), easing),
            (0.28, (4.0, 20.0 * pwr, -2.0), "ease_in"),
            (0.56, (1.0, -26.0 * pwr, 2.0), "ease_out"),
            (0.78, (2.0, -34.0 * pwr, 3.0), easing),
            (1.00, (2.0, -8.0, 0.0), easing),
        ],
        "shoulder_r": [
            (0.00, (-6.0, 4.0, -8.0), easing),
            (0.28, (-14.0, -14.0, -14.0), "ease_in"),
            (0.56, (-10.0, 18.0, -6.0), "ease_out"),
            (0.78, (4.0, 22.0, 4.0), easing),
            (1.00, (-6.0, 6.0, -8.0), easing),
        ],
        "upper_arm_r": [
            (0.00, (-44.0, -6.0, -28.0), easing),
            (0.28, arm_r_windup, "ease_in"),
            (0.56, arm_r_apex, "ease_out"),
            (0.78, arm_r_follow, easing),
            (1.00, (-44.0, -6.0, -28.0), easing),
        ],
        "forearm_r": [
            (0.00, (-44.0, 8.0, 12.0), easing),
            (0.28, fa_r_windup, "ease_in"),
            (0.56, fa_r_apex, "ease_out"),
            (0.78, fa_r_follow, easing),
            (1.00, (-44.0, 8.0, 12.0), easing),
        ],
        "hand_r": [
            (0.00, (-10.0, -12.0, -18.0), easing),
            (0.28, (-24.0, -16.0, -26.0), "ease_in"),
            (0.56, (14.0, 8.0, -12.0), "ease_out"),
            (0.78, (18.0, 12.0, -8.0), easing),
            (1.00, (-10.0, -12.0, -18.0), easing),
        ],
        "thigh_l": [
            (0.00, (-18.0, 8.0, 10.0), easing),
            (0.28, (-16.0, 10.0, 10.0), "ease_in"),
            (0.56, (-28.0, 6.0, 12.0), "ease_out"),
            (0.78, (-26.0, 6.0, 12.0), easing),
            (1.00, (-18.0, 8.0, 10.0), easing),
        ],
        "shin_l": [
            (0.00, (24.0, 0.0, -4.0), easing),
            (0.28, (22.0, 0.0, -4.0), "ease_in"),
            (0.56, (34.0, 0.0, -4.0), "ease_out"),
            (0.78, (30.0, 0.0, -4.0), easing),
            (1.00, (24.0, 0.0, -4.0), easing),
        ],
        "thigh_r": [
            (0.00, (14.0, -10.0, -10.0), easing),
            (0.28, (18.0, -14.0, -10.0), "ease_in"),
            (0.56, (20.0, 4.0, -8.0), "ease_out"),
            (0.78, (18.0, 6.0, -8.0), easing),
            (1.00, (14.0, -10.0, -10.0), easing),
        ],
        "shin_r": [
            (0.00, (16.0, 0.0, 4.0), easing),
            (0.28, (22.0, 0.0, 4.0), "ease_in"),
            (0.56, (16.0, 0.0, 4.0), "ease_out"),
            (0.78, (18.0, 0.0, 4.0), easing),
            (1.00, (16.0, 0.0, 4.0), easing),
        ],
    }

    if two_handed:
        curves["shoulder_l"] = [
            (0.00, (-6.0, -8.0, 8.0), easing),
            (0.28, (-12.0, -18.0, 10.0), "ease_in"),
            (0.56, (-10.0, -16.0, 6.0), "ease_out"),
            (0.78, (-2.0, -6.0, 4.0), easing),
            (1.00, (-6.0, -8.0, 8.0), easing),
        ]
        curves["upper_arm_l"] = [
            (0.00, (-48.0, -18.0, -12.0), easing),
            (0.28, (arm_r_windup[0] * 0.88, -26.0, -24.0), "ease_in"),
            (0.56, (arm_r_apex[0] * 0.92, -16.0, -16.0), "ease_out"),
            (0.78, (arm_r_follow[0] * 0.85, 8.0, 12.0), easing),
            (1.00, (-48.0, -18.0, -12.0), easing),
        ]
        curves["forearm_l"] = [
            (0.00, (-54.0, -10.0, -10.0), easing),
            (0.28, (-58.0, -14.0, -12.0), "ease_in"),
            (0.56, (-26.0, 12.0, -8.0), "ease_out"),
            (0.78, (-40.0, 14.0, -6.0), easing),
            (1.00, (-54.0, -10.0, -10.0), easing),
        ]
    else:
        curves["upper_arm_l"] = [
            (0.00, (18.0, -8.0, 18.0), easing),
            (0.28, (-18.0, 14.0, 24.0), "ease_in"),
            (0.56, (30.0, -16.0, 26.0), "ease_out"),
            (0.78, (24.0, -12.0, 22.0), easing),
            (1.00, (18.0, -8.0, 18.0), easing),
        ]
        curves["forearm_l"] = [
            (0.00, (-34.0, -6.0, 4.0), easing),
            (0.28, (-64.0, 0.0, -6.0), "ease_in"),
            (0.56, (-28.0, -8.0, 6.0), "ease_out"),
            (0.78, (-32.0, -6.0, 4.0), easing),
            (1.00, (-34.0, -6.0, 4.0), easing),
        ]

    for bname, pts in curves.items():
        _add_euler_curve(exp.tracks, bname, t0, span, pts, mirror=mirror, suffix=layer_suffix)

    _add_hand_pose_curve(
        exp.tracks,
        "both" if two_handed else sd,
        "sword_grip",
        t0,
        t1,
        easing=easing,
        suffix=layer_suffix,
    )
    if not two_handed:
        off_sd = "l" if sd == "r" else "r"
        _add_hand_pose_curve(exp.tracks, off_sd, "fist", t0, t1, easing=easing, suffix=layer_suffix)

    imp = mirror_vec3(recoil) if mirror else recoil
    exp.grip_keys.append(
        GripKey(time_s=t0, weapon="primary", tightness=0.88, two_handed=bool(two_handed))
    )
    exp.grip_keys.append(
        GripKey(
            time_s=t0 + span * 0.56,
            weapon="primary",
            tightness=0.96,
            two_handed=bool(two_handed),
            impulse_nm=imp,
        )
    )
    exp.foot_commands.append(FootCommand(time_s=t0, side="both", mode="lock", easing=easing))
    exp.events.append(
        MotionEvent(
            time_s=t0 + span * 0.56,
            name="strike.slash_apex",
            params={"side": sd.upper(), "arc": arc_k, "two_handed": bool(two_handed), "power": pwr},
        )
    )
    return exp


def _macro_strike_kick(
    t0: float,
    t1: float,
    easing: str = "quintic",
    *,
    side: str = "L",
    kind: str = "roundhouse",
    height: float = 1.15,
    layer_suffix: str = "",
) -> MacroExpansion:
    """High martial-arts kick with support-leg pivot, counter-leaning torso, chambered knee, and guard."""
    sd = _normalize_side(side)
    # Define canonically for RIGHT leg kicking, LEFT leg supporting; mirror pre-quaternion when sd == "l"
    mirror = sd == "l"
    kind_k = str(kind).strip().lower()
    if kind_k not in ("roundhouse", "side", "front"):
        raise ValueError(f"Unknown kick kind '{kind}'. Expected 'roundhouse', 'side', or 'front'.")
    span = max(1e-4, float(t1) - float(t0))
    h_scale = max(0.5, min(1.5, float(height)))
    exp = MacroExpansion()

    # Right-leg kicking, left-leg supporting
    if kind_k == "roundhouse":
        pelvis_apex = (-10.0 * h_scale, 46.0, -24.0 * h_scale)
        torso_lean = (-8.0 * h_scale, -24.0, -18.0 * h_scale)
        thigh_chamb = (-86.0 * h_scale, -14.0, -32.0)
        shin_chamb = (108.0, 0.0, 0.0)
        thigh_apex = (-82.0 * h_scale, -26.0, -56.0 * min(1.25, h_scale))
        shin_apex = (6.0, 0.0, 0.0)
        foot_apex = (28.0, 0.0, 0.0)
        support_thigh = (-10.0, 38.0, 8.0)
    elif kind_k == "side":
        pelvis_apex = (-6.0 * h_scale, 62.0, -28.0 * h_scale)
        torso_lean = (-6.0 * h_scale, -36.0, -22.0 * h_scale)
        thigh_chamb = (-88.0 * h_scale, -12.0, -36.0)
        shin_chamb = (112.0, 0.0, 0.0)
        thigh_apex = (-34.0, -18.0, -82.0 * min(1.25, h_scale))
        shin_apex = (6.0, 0.0, 0.0)
        foot_apex = (-14.0, 0.0, 16.0)
        support_thigh = (-8.0, 44.0, 8.0)
    else:  # front snap/thrust kick
        pelvis_apex = (-14.0 * h_scale, 10.0, -6.0)
        torso_lean = (-12.0 * h_scale, -6.0, -4.0)
        thigh_chamb = (-98.0 * h_scale, 0.0, -6.0)
        shin_chamb = (106.0, 0.0, 0.0)
        thigh_apex = (-104.0 * min(1.22, h_scale), 0.0, -6.0)
        shin_apex = (5.0, 0.0, 0.0)
        foot_apex = (24.0, 0.0, 0.0)
        support_thigh = (-10.0, 12.0, 6.0)

    curves: Dict[str, List[Tuple[float, Tuple[float, float, float], str]]] = {
        "pelvis": [
            (0.00, (3.0, 4.0, 0.0), easing),
            (0.24, (pelvis_apex[0] * 0.65, pelvis_apex[1] * 0.65, pelvis_apex[2] * 0.65), "ease_in"),
            (0.54, pelvis_apex, "ease_out"),
            (0.78, (pelvis_apex[0] * 0.55, pelvis_apex[1] * 0.55, pelvis_apex[2] * 0.55), easing),
            (1.00, (3.0, 4.0, 0.0), easing),
        ],
        "spine": [
            (0.00, (2.0, 0.0, 0.0), easing),
            (0.24, (torso_lean[0] * 0.4, torso_lean[1] * 0.4, torso_lean[2] * 0.4), "ease_in"),
            (0.54, (torso_lean[0] * 0.55, torso_lean[1] * 0.55, torso_lean[2] * 0.55), "ease_out"),
            (0.78, (torso_lean[0] * 0.35, torso_lean[1] * 0.35, torso_lean[2] * 0.35), easing),
            (1.00, (2.0, 0.0, 0.0), easing),
        ],
        "chest": [
            (0.00, (2.0, 0.0, 0.0), easing),
            (0.24, (torso_lean[0] * 0.35, torso_lean[1] * 0.35, torso_lean[2] * 0.35), "ease_in"),
            (0.54, (torso_lean[0] * 0.45, torso_lean[1] * 0.45, torso_lean[2] * 0.45), "ease_out"),
            (0.78, (torso_lean[0] * 0.3, torso_lean[1] * 0.3, torso_lean[2] * 0.3), easing),
            (1.00, (2.0, 0.0, 0.0), easing),
        ],
        "neck": [
            (0.00, (0.0, -2.0, 0.0), easing),
            (0.24, (6.0, -14.0, 10.0), "ease_in"),
            (0.54, (10.0, -24.0, 14.0), "ease_out"),
            (0.78, (6.0, -12.0, 8.0), easing),
            (1.00, (0.0, -2.0, 0.0), easing),
        ],
        "head": [
            (0.00, (0.0, -2.0, 0.0), easing),
            (0.24, (6.0, -16.0, 10.0), "ease_in"),
            (0.54, (8.0, -28.0, 14.0), "ease_out"),
            (0.78, (4.0, -14.0, 8.0), easing),
            (1.00, (0.0, -2.0, 0.0), easing),
        ],
        # Support leg (left) pivots and braces
        "thigh_l": [
            (0.00, (-12.0, 6.0, 6.0), easing),
            (0.24, (support_thigh[0], support_thigh[1] * 0.7, support_thigh[2]), "ease_in"),
            (0.54, support_thigh, "ease_out"),
            (0.78, (support_thigh[0], support_thigh[1] * 0.6, support_thigh[2]), easing),
            (1.00, (-12.0, 6.0, 6.0), easing),
        ],
        "shin_l": [
            (0.00, (16.0, 0.0, -2.0), easing),
            (0.24, (18.0, 0.0, -2.0), "ease_in"),
            (0.54, (12.0, 0.0, -2.0), "ease_out"),
            (0.78, (18.0, 0.0, -2.0), easing),
            (1.00, (16.0, 0.0, -2.0), easing),
        ],
        "foot_l": [
            (0.00, (-4.0, 0.0, 0.0), easing),
            (0.54, (-2.0, 0.0, 0.0), "ease_out"),
            (1.00, (-4.0, 0.0, 0.0), easing),
        ],
        # Kicking leg (right): chamber -> snap extension -> re-chamber -> re-plant
        "thigh_r": [
            (0.00, (8.0, -6.0, -6.0), easing),
            (0.24, thigh_chamb, "ease_in"),
            (0.54, thigh_apex, "ease_out"),
            (0.78, (thigh_chamb[0] * 0.85, thigh_chamb[1], thigh_chamb[2] * 0.85), easing),
            (1.00, (8.0, -6.0, -6.0), easing),
        ],
        "shin_r": [
            (0.00, (12.0, 0.0, 2.0), easing),
            (0.24, shin_chamb, "ease_in"),
            (0.54, shin_apex, "ease_out"),
            (0.78, (96.0, 0.0, 0.0), easing),
            (1.00, (12.0, 0.0, 2.0), easing),
        ],
        "foot_r": [
            (0.00, (-4.0, 0.0, 0.0), easing),
            (0.24, (18.0, 0.0, 0.0), "ease_in"),
            (0.54, foot_apex, "ease_out"),
            (0.78, (12.0, 0.0, 0.0), easing),
            (1.00, (-4.0, 0.0, 0.0), easing),
        ],
        # Arm guard counterbalance (kicking-side arm sweeps slightly back/down, lead arm guards face)
        "upper_arm_r": [
            (0.00, (-38.0, -6.0, -14.0), easing),
            (0.24, (-44.0, -8.0, -20.0), "ease_in"),
            (0.54, (14.0, -12.0, -34.0), "ease_out"),
            (0.78, (-30.0, -6.0, -18.0), easing),
            (1.00, (-38.0, -6.0, -14.0), easing),
        ],
        "forearm_r": [
            (0.00, (-82.0, 0.0, 8.0), easing),
            (0.24, (-90.0, 0.0, 10.0), "ease_in"),
            (0.54, (-62.0, 0.0, 12.0), "ease_out"),
            (0.78, (-84.0, 0.0, 8.0), easing),
            (1.00, (-82.0, 0.0, 8.0), easing),
        ],
        "upper_arm_l": [
            (0.00, (-44.0, 8.0, 14.0), easing),
            (0.24, (-52.0, 10.0, 18.0), "ease_in"),
            (0.54, (-56.0, 16.0, 22.0), "ease_out"),
            (0.78, (-48.0, 10.0, 16.0), easing),
            (1.00, (-44.0, 8.0, 14.0), easing),
        ],
        "forearm_l": [
            (0.00, (-88.0, 0.0, -10.0), easing),
            (0.24, (-96.0, 0.0, -12.0), "ease_in"),
            (0.54, (-102.0, 0.0, -14.0), "ease_out"),
            (0.78, (-92.0, 0.0, -10.0), easing),
            (1.00, (-88.0, 0.0, -10.0), easing),
        ],
    }

    for bname, pts in curves.items():
        _add_euler_curve(exp.tracks, bname, t0, span, pts, mirror=mirror, suffix=layer_suffix)

    _add_hand_pose_curve(exp.tracks, "both", "fist", t0, t1, easing=easing, suffix=layer_suffix)

    # Shift pelvis laterally over support foot during apex
    shift_x = 0.08 if not mirror else -0.08
    pos_name = f"root.pos.{layer_suffix}" if layer_suffix else "root.pos.kick"
    pos_tr = MotionTrack(name=pos_name, kind="pos", additive=True)
    pos_tr.add_key(t0, (0.0, 0.0, 0.0), easing)
    pos_tr.add_key(t0 + span * 0.24, (shift_x * 0.8, -0.02, 0.01), "ease_in")
    pos_tr.add_key(t0 + span * 0.54, (shift_x, -0.03, 0.02), "ease_out")
    pos_tr.add_key(t0 + span * 0.78, (shift_x * 0.6, -0.02, 0.01), easing)
    pos_tr.add_key(t1, (0.0, 0.0, 0.0), easing)
    exp.tracks[pos_name] = pos_tr

    support_side = "r" if sd == "l" else "l"
    exp.foot_commands.append(FootCommand(time_s=t0, side=support_side, mode="lock", easing=easing))
    exp.foot_commands.append(FootCommand(time_s=t0, side=sd, mode="release", easing=easing))
    exp.foot_commands.append(FootCommand(time_s=t1, side=sd, mode="lock", easing=easing))
    exp.events.append(
        MotionEvent(
            time_s=t0 + span * 0.54,
            name="strike.kick_impact",
            params={"side": sd.upper(), "kind": kind_k, "height": float(height)},
        )
    )
    return exp


def _macro_stance_guard(
    t0: float,
    t1: float,
    easing: str = "quintic",
    *,
    style: str = "martial",
    two_handed: bool = False,
    layer_suffix: str = "",
) -> MacroExpansion:
    """Grounded guard stance (`martial`, `chudan`, `jodan`, or `crouch_land`)."""
    st = str(style).strip().lower()
    if st not in ("martial", "chudan", "jodan", "crouch_land"):
        raise ValueError(
            f"Unknown guard style '{style}'. Expected 'martial', 'chudan', 'jodan', or 'crouch_land'."
        )
    span = max(1e-4, float(t1) - float(t0))
    exp = MacroExpansion()

    if st == "chudan":
        pose = {
            "pelvis": (5.0, 14.0, 0.0),
            "spine": (4.0, 6.0, -1.0),
            "chest": (2.0, 6.0, 1.0),
            "neck": (2.0, -12.0, 0.0),
            "head": (2.0, -14.0, 0.0),
            "shoulder_r": (-8.0, 8.0, -8.0),
            "upper_arm_r": (-46.0, 6.0, -18.0),
            "forearm_r": (-52.0, 12.0, 10.0),
            "hand_r": (-10.0, -10.0, -18.0),
            "shoulder_l": (-6.0, -8.0, 8.0),
            "upper_arm_l": (-48.0, -16.0, -10.0) if two_handed else (16.0, -6.0, 16.0),
            "forearm_l": (-56.0, -10.0, -10.0) if two_handed else (-32.0, -6.0, 6.0),
            "thigh_l": (-22.0, 8.0, 10.0),
            "shin_l": (28.0, 0.0, -4.0),
            "foot_l": (-6.0, 0.0, 0.0),
            "thigh_r": (14.0, -12.0, -10.0),
            "shin_r": (18.0, 0.0, 4.0),
            "foot_r": (-10.0, 0.0, 0.0),
        }
        root_drop = -0.045
        hand_preset = "sword_grip"
    elif st == "jodan":
        pose = {
            "pelvis": (2.0, 10.0, 0.0),
            "spine": (-4.0, 4.0, 0.0),
            "chest": (-6.0, 6.0, 0.0),
            "neck": (4.0, -8.0, 0.0),
            "head": (4.0, -10.0, 0.0),
            "shoulder_r": (-18.0, 6.0, -12.0),
            "upper_arm_r": (-144.0, -8.0, -16.0),
            "forearm_r": (-48.0, 8.0, 8.0),
            "hand_r": (-18.0, -8.0, -14.0),
            "shoulder_l": (-16.0, -6.0, 12.0),
            "upper_arm_l": (-138.0, -12.0, -8.0) if two_handed else (-46.0, 8.0, 18.0),
            "forearm_l": (-52.0, -8.0, -8.0) if two_handed else (-84.0, 0.0, -10.0),
            "thigh_l": (-20.0, 8.0, 10.0),
            "shin_l": (24.0, 0.0, -3.0),
            "foot_l": (-4.0, 0.0, 0.0),
            "thigh_r": (16.0, -10.0, -10.0),
            "shin_r": (18.0, 0.0, 3.0),
            "foot_r": (-8.0, 0.0, 0.0),
        }
        root_drop = -0.035
        hand_preset = "sword_grip"
    elif st == "crouch_land":
        pose = {
            "pelvis": (26.0, 12.0, 0.0),
            "spine": (18.0, 8.0, -4.0),
            "chest": (16.0, 8.0, -4.0),
            "neck": (-18.0, -10.0, 2.0),
            "head": (-22.0, -10.0, 2.0),
            "shoulder_r": (6.0, 4.0, -6.0),
            "upper_arm_r": (-34.0, -6.0, 10.0),
            "forearm_r": (-14.0, 0.0, 6.0),
            "shoulder_l": (-10.0, -8.0, 12.0),
            "upper_arm_l": (36.0, 24.0, 58.0),
            "forearm_l": (-22.0, 0.0, -8.0),
            "thigh_l": (-82.0, 18.0, 26.0),
            "shin_l": (108.0, 0.0, -6.0),
            "foot_l": (-24.0, 0.0, 0.0),
            "thigh_r": (-52.0, -14.0, -18.0),
            "shin_r": (96.0, 0.0, 6.0),
            "foot_r": (-28.0, 0.0, 0.0),
        }
        root_drop = -0.34
        hand_preset = "open"
    else:  # martial
        pose = {
            "pelvis": (4.0, 14.0, 0.0),
            "spine": (4.0, 4.0, 0.0),
            "chest": (3.0, 6.0, 0.0),
            "neck": (2.0, -10.0, 0.0),
            "head": (2.0, -14.0, 0.0),
            "shoulder_r": (-4.0, 4.0, -6.0),
            "upper_arm_r": (-42.0, -4.0, -14.0),
            "forearm_r": (-88.0, 4.0, 10.0),
            "shoulder_l": (-6.0, -4.0, 6.0),
            "upper_arm_l": (-52.0, 8.0, 14.0),
            "forearm_l": (-92.0, -4.0, -10.0),
            "thigh_l": (-20.0, 8.0, 10.0),
            "shin_l": (26.0, 0.0, -3.0),
            "foot_l": (-6.0, 0.0, 0.0),
            "thigh_r": (12.0, -10.0, -10.0),
            "shin_r": (18.0, 0.0, 3.0),
            "foot_r": (-8.0, 0.0, 0.0),
        }
        root_drop = -0.04
        hand_preset = "fist"

    for bname, angles in pose.items():
        _add_euler_curve(
            exp.tracks,
            bname,
            t0,
            span,
            [(0.55, angles, easing), (1.0, angles, easing)],
            mirror=False,
            suffix=layer_suffix,
        )

    _add_hand_pose_curve(
        exp.tracks,
        "both" if (two_handed or hand_preset in ("fist", "open")) else "r",
        hand_preset,
        t0,
        t1,
        easing=easing,
        suffix=layer_suffix,
    )
    pos_name = f"root.pos.{layer_suffix}" if layer_suffix else "root.pos.stance"
    pos_tr = MotionTrack(name=pos_name, kind="pos", additive=True)
    if t0 <= 1e-6:
        pos_tr.add_key(t0, (0.0, root_drop, 0.0), easing)
    pos_tr.add_key(t0 + 0.55 * span, (0.0, root_drop, 0.0), easing)
    pos_tr.add_key(t1, (0.0, root_drop, 0.0), easing)
    exp.tracks[pos_name] = pos_tr

    if two_handed or st in ("chudan", "jodan"):
        exp.grip_keys.append(
            GripKey(time_s=t0, weapon="primary", tightness=0.9, two_handed=bool(two_handed))
        )
    exp.foot_commands.append(FootCommand(time_s=t0, side="both", mode="lock", easing=easing))
    return exp


def _macro_loco_step(
    t0: float,
    t1: float,
    easing: str = "quintic",
    *,
    side: str = "L",
    stride: float = 0.45,
    lift: float = 0.14,
    layer_suffix: str = "",
) -> MacroExpansion:
    """Grounded locomotion step with foot-lock stance, parabolic swing arc, and arm counter-swing."""
    sd = _normalize_side(side)
    # Canonical right-foot swing; mirror pre-quaternion when left foot swings
    mirror = sd == "l"
    stance_side = "r" if sd == "l" else "l"
    span = max(1e-4, float(t1) - float(t0))
    st_m = float(stride)
    lf_m = max(0.0, float(lift))
    st_scale = st_m / 0.45
    exp = MacroExpansion()

    curves: Dict[str, List[Tuple[float, Tuple[float, float, float], str]]] = {
        "pelvis": [
            (0.00, (3.0, -4.0 * st_scale, 2.0), easing),
            (0.50, (5.0, 2.0 * st_scale, -3.0), easing),
            (1.00, (3.0, 6.0 * st_scale, -2.0), easing),
        ],
        "chest": [
            (0.00, (2.0, 5.0 * st_scale, -1.0), easing),
            (0.50, (3.0, -2.0 * st_scale, 2.0), easing),
            (1.00, (2.0, -7.0 * st_scale, 1.0), easing),
        ],
        # Swing leg (right canonical)
        "thigh_r": [
            (0.00, (14.0 * st_scale, 0.0, -3.0), easing),
            (0.45, (-34.0 * st_scale, 0.0, -4.0), easing),
            (1.00, (-22.0 * st_scale, 0.0, -3.0), easing),
        ],
        "shin_r": [
            (0.00, (18.0, 0.0, 0.0), easing),
            (0.45, (54.0 * min(1.3, max(0.5, lf_m / 0.14)), 0.0, 0.0), easing),
            (1.00, (12.0, 0.0, 0.0), easing),
        ],
        # Stance leg (left canonical)
        "thigh_l": [
            (0.00, (-16.0 * st_scale, 0.0, 3.0), easing),
            (0.50, (2.0, 0.0, 3.0), easing),
            (1.00, (16.0 * st_scale, 0.0, 3.0), easing),
        ],
        "shin_l": [
            (0.00, (18.0, 0.0, 0.0), easing),
            (0.50, (12.0, 0.0, 0.0), easing),
            (1.00, (16.0, 0.0, 0.0), easing),
        ],
        # Counter-swinging arms (opposite arm swings forward with swing leg)
        "upper_arm_l": [
            (0.00, (14.0 * st_scale, 0.0, 6.0), easing),
            (1.00, (-20.0 * st_scale, 0.0, 6.0), easing),
        ],
        "forearm_l": [
            (0.00, (-18.0, 0.0, -4.0), easing),
            (1.00, (-30.0, 0.0, -4.0), easing),
        ],
        "upper_arm_r": [
            (0.00, (-18.0 * st_scale, 0.0, -6.0), easing),
            (1.00, (16.0 * st_scale, 0.0, -6.0), easing),
        ],
        "forearm_r": [
            (0.00, (-28.0, 0.0, 4.0), easing),
            (1.00, (-16.0, 0.0, 4.0), easing),
        ],
    }

    for bname, pts in curves.items():
        _add_euler_curve(exp.tracks, bname, t0, span, pts, mirror=mirror, suffix=layer_suffix)

    # Root advances half-stride per step with subtle vertical double-bounce
    pos_name = f"root.pos.{layer_suffix}" if layer_suffix else f"root.pos.step_{sd}"
    pos_tr = MotionTrack(name=pos_name, kind="pos", additive=True)
    pos_tr.add_key(t0, (0.0, -0.012, 0.0), easing)
    pos_tr.add_key(t0 + span * 0.50, (0.0, 0.018, st_m * 0.50), easing)
    pos_tr.add_key(t1, (0.0, -0.012, st_m), easing)
    exp.tracks[pos_name] = pos_tr

    exp.foot_commands.append(FootCommand(time_s=t0, side=stance_side, mode="lock", easing=easing))
    exp.foot_commands.append(
        FootCommand(
            time_s=t0,
            side=sd,
            mode="step",
            target_offset=(0.0, 0.0, st_m),
            easing=easing,
            duration_s=span,
            lift_m=lf_m,
        )
    )
    exp.foot_commands.append(FootCommand(time_s=t1, side=sd, mode="lock", easing=easing))
    exp.events.append(
        MotionEvent(
            time_s=t1,
            name="loco.foot_plant",
            params={"side": sd.upper(), "stride": st_m},
        )
    )
    return exp


MOTION_MACROS: Dict[str, Callable[..., MacroExpansion]] = {
    "strike.punch": _macro_strike_punch,
    "strike.slash": _macro_strike_slash,
    "strike.kick": _macro_strike_kick,
    "stance.guard": _macro_stance_guard,
    "loco.step": _macro_loco_step,
}


def expand_macro(
    macro_name: str,
    t0: float,
    t1: float,
    easing: str = "quintic",
    **params: Any,
) -> MacroExpansion:
    """Expand a registered compile-time motion macro over `[t0, t1]`."""
    key = str(macro_name).strip().lower()
    if key not in MOTION_MACROS:
        avail = ", ".join(sorted(MOTION_MACROS.keys()))
        raise ValueError(f"Unknown motion macro '{macro_name}'. Available: {avail}")
    fn = MOTION_MACROS[key]
    return fn(float(t0), float(t1), easing=normalize_interp(easing).value, **params)


def _merge_macro_into_clip(
    clip: MotionClipSpec,
    exp: MacroExpansion,
) -> None:
    for name, tr in exp.tracks.items():
        if name in clip.tracks and clip.tracks[name].kind == tr.kind:
            target = clip.tracks[name]
            for k in tr.keys:
                target.add_key(k.time_s, k.value, k.interp)
        else:
            clip.tracks[name] = tr
    clip.grip_keys.extend(exp.grip_keys)
    clip.foot_commands.extend(exp.foot_commands)
    clip.events.extend(exp.events)


# ============================================================================
# 6. Recursive-Descent Lexer & Parser for `.b2m.anim` MotionScript
# ============================================================================
class MotionScriptParseError(ValueError):
    """Syntax or semantic error while parsing a `.b2m.anim` MotionScript."""

    def __init__(self, message: str, line: int = 1, col: int = 1) -> None:
        super().__init__(f"MotionScript error at line {line}, col {col}: {message}")
        self.line = line
        self.col = col


@dataclass(frozen=True)
class _Token:
    kind: str
    value: Any
    line: int
    col: int
    raw: str = ""


_NUM_RE = re.compile(
    r"^[+-]?(?:(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+(?:[eE][+-]?\d+)?)"
    r"(ms|deg|rad|mm|cm|nm|s|m|n)?(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_\-\.]*")


def _tokenize_motion_script(text: str) -> List[_Token]:
    tokens: List[_Token] = []
    n = len(text)
    i = 0
    line = 1
    col = 1

    while i < n:
        ch = text[i]
        # Whitespace
        if ch in " \t\r\n":
            if ch == "\n":
                line += 1
                col = 1
            else:
                col += 1
            i += 1
            continue

        # Line comments: # or //
        if ch == "#" or (ch == "/" and i + 1 < n and text[i + 1] == "/"):
            while i < n and text[i] != "\n":
                i += 1
                col += 1
            continue

        # Block comments: /* ... */
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            col += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                if text[i] == "\n":
                    line += 1
                    col = 1
                else:
                    col += 1
                i += 1
            i += 2
            col += 2
            continue

        # Range operator '..'
        if ch == "." and i + 1 < n and text[i + 1] == ".":
            tokens.append(_Token("RANGE", "..", line, col, ".."))
            i += 2
            col += 2
            continue

        # String literal "..." or '...'
        if ch in ('"', "'"):
            quote = ch
            start_line, start_col = line, col
            i += 1
            col += 1
            buf: List[str] = []
            while i < n and text[i] != quote:
                c = text[i]
                if c == "\\" and i + 1 < n:
                    nxt = text[i + 1]
                    esc = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"', "'": "'"}
                    buf.append(esc.get(nxt, nxt))
                    i += 2
                    col += 2
                    continue
                if c == "\n":
                    line += 1
                    col = 1
                else:
                    col += 1
                buf.append(c)
                i += 1
            if i >= n:
                raise MotionScriptParseError("Unterminated string literal", start_line, start_col)
            i += 1
            col += 1
            sval = "".join(buf)
            tokens.append(_Token("STRING", sval, start_line, start_col, sval))
            continue

        # Numbers (including optional leading +/- and units like s, ms, m, mm, cm, deg, rad)
        # Be careful not to match '.' followed by '.' (already handled above)
        m_num = _NUM_RE.match(text[i:])
        if m_num is not None:
            raw = m_num.group(0)
            unit = (m_num.group(1) or "").lower()
            num_part = raw[: len(raw) - len(unit)] if unit else raw
            # Handle trailing '..' range immediately after number like `0.1s..0.4s` or `0.1..0.4`
            if num_part.endswith(".") and i + len(raw) < n and text[i + len(raw)] == ".":
                num_part = num_part[:-1]
                raw = num_part
                unit = ""
            val = float(num_part)
            if unit == "ms":
                val *= 1e-3
            elif unit == "mm":
                val *= 1e-3
            elif unit == "cm":
                val *= 1e-2
            elif unit == "rad":
                val = math.degrees(val)
            tokens.append(_Token("NUMBER", val, line, col, raw))
            i += len(raw)
            col += len(raw)
            continue

        # Single-char punctuation
        if ch in "{}()[],:;~=":
            kind_map = {
                "{": "LBRACE",
                "}": "RBRACE",
                "(": "LPAREN",
                ")": "RPAREN",
                "[": "LBRACKET",
                "]": "RBRACKET",
                ",": "COMMA",
                ":": "COLON",
                ";": "SEMI",
                "~": "TILDE",
                "=": "EQ",
            }
            tokens.append(_Token(kind_map[ch], ch, line, col, ch))
            i += 1
            col += 1
            continue

        # Identifiers (may contain dots like `joint.upper_arm_r`, `strike.punch`, `root.move`)
        m_id = _IDENT_RE.match(text[i:])
        if m_id is not None:
            raw = m_id.group(0)
            # Strip trailing dot if followed by '..'
            while raw.endswith("."):
                raw = raw[:-1]
            tokens.append(_Token("IDENT", raw, line, col, raw))
            i += len(raw)
            col += len(raw)
            continue

        raise MotionScriptParseError(f"Unexpected character {ch!r}", line, col)

    tokens.append(_Token("EOF", None, line, col, ""))
    return tokens


class _MotionScriptParser:
    """Recursive-descent parser producing a `MotionClipSpec`."""

    def __init__(self, tokens: List[_Token]) -> None:
        self.tokens = tokens
        self.pos = 0
        self._has_explicit_duration = False
        self._timeline_cursor = 0.0
        self._root_pos_accum = [0.0, 0.0, 0.0]
        self._last_grip_state: Dict[str, Any] = {
            "weapon": "primary",
            "tightness": 0.9,
            "two_handed": False,
            "hilt_offset_m": 0.0,
        }

    def peek(self, offset: int = 0) -> _Token:
        idx = self.pos + offset
        if idx < 0:
            idx = 0
        if idx >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[idx]

    def advance(self) -> _Token:
        tok = self.peek()
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def match(self, kind: str, value: Optional[str] = None) -> Optional[_Token]:
        tok = self.peek()
        if tok.kind != kind:
            return None
        if value is not None and str(tok.value).lower() != value.lower():
            return None
        return self.advance()

    def expect(self, kind: str, value: Optional[str] = None) -> _Token:
        tok = self.peek()
        if tok.kind != kind or (value is not None and str(tok.value).lower() != value.lower()):
            want = f"{kind}({value!r})" if value is not None else kind
            raise MotionScriptParseError(
                f"Expected {want}, found {tok.kind}({tok.raw!r})",
                tok.line,
                tok.col,
            )
        return self.advance()

    def skip_seps(self) -> None:
        while self.peek().kind in ("SEMI", "COMMA"):
            self.advance()

    def parse(self) -> MotionClipSpec:
        clip = MotionClipSpec(name="untitled", duration=1.0)
        self.skip_seps()
        if self.peek().kind == "IDENT" and self.peek().value.lower() == "clip":
            self.advance()
            if self.peek().kind in ("STRING", "IDENT"):
                clip.name = str(self.advance().value)
            self.expect("LBRACE")
            self._parse_clip_body(clip, stop_rbrace=True)
            self.expect("RBRACE")
            self.skip_seps()
        else:
            self._parse_clip_body(clip, stop_rbrace=False)

        if self.peek().kind != "EOF":
            tok = self.peek()
            raise MotionScriptParseError(f"Unexpected trailing token {tok.raw!r}", tok.line, tok.col)

        # Infer duration if not explicitly declared
        if not self._has_explicit_duration:
            inferred = self._timeline_cursor
            for tr in clip.tracks.values():
                if tr.keys:
                    inferred = max(inferred, tr.keys[-1].time_s)
            for fc in clip.foot_commands:
                inferred = max(inferred, fc.time_s + fc.duration_s)
            for ev in clip.events:
                inferred = max(inferred, ev.time_s)
            clip.duration = max(1e-4, inferred if inferred > 0.0 else 1.0)

        clip.grip_keys.sort(key=lambda g: g.time_s)
        clip.foot_commands.sort(key=lambda f: f.time_s)
        clip.events.sort(key=lambda e: e.time_s)
        return clip

    def _parse_clip_body(self, clip: MotionClipSpec, stop_rbrace: bool) -> None:
        while self.peek().kind != "EOF":
            self.skip_seps()
            if stop_rbrace and self.peek().kind == "RBRACE":
                return
            if self.peek().kind == "EOF":
                return
            tok = self.expect("IDENT")
            kw = tok.value.lower()
            if kw in ("duration", "loop", "pre_roll", "preroll", "fps", "fps_hint", "name"):
                if self.peek().kind in ("COLON", "EQ"):
                    self.advance()
                val = self._parse_value()
                if kw == "duration":
                    clip.duration = max(1e-4, float(val))
                    self._has_explicit_duration = True
                elif kw == "loop":
                    clip.loop = _as_bool(val)
                elif kw in ("pre_roll", "preroll"):
                    clip.pre_roll = max(0.0, float(val))
                elif kw in ("fps", "fps_hint"):
                    clip.fps_hint = max(1, int(round(float(val))))
                elif kw == "name":
                    clip.name = str(val)
                self.skip_seps()
            elif kw == "collision":
                self._parse_collision_block(clip)
            elif kw in ("garments", "garment"):
                self._parse_garment_block(clip)
            elif kw == "timeline":
                self._parse_timeline_block(clip)
            elif kw == "tracks":
                self._parse_tracks_block(clip)
            elif kw == "phase":
                # Allow top-level phase without explicit `timeline { ... }` wrapper
                self._parse_phase_block(clip)
            else:
                raise MotionScriptParseError(f"Unknown top-level directive '{tok.value}'", tok.line, tok.col)

    def _parse_collision_block(self, clip: MotionClipSpec) -> None:
        self.expect("LBRACE")
        while self.peek().kind not in ("RBRACE", "EOF"):
            self.skip_seps()
            if self.peek().kind == "RBRACE":
                break
            tok = self.expect("IDENT")
            kw = tok.value.lower()
            if kw == "allow_contact":
                clip.collision.allow_contacts.append(self._parse_allow_contact())
            else:
                if self.peek().kind in ("COLON", "EQ"):
                    self.advance()
                val = self._parse_value()
                if kw == "mode":
                    m = str(val).strip().lower()
                    if m not in VALID_COLLISION_MODES:
                        raise MotionScriptParseError(
                            f"Invalid collision mode '{m}'", tok.line, tok.col
                        )
                    clip.collision.mode = m
                elif kw == "iteration_budget":
                    clip.collision.iteration_budget = max(0, int(round(float(val))))
                elif kw in ("penetration_tolerance", "penetration_tolerance_m"):
                    clip.collision.penetration_tolerance_m = max(0.0, float(val))
                elif kw in ("deviation_budget", "deviation_budget_deg"):
                    clip.collision.deviation_budget_deg = max(0.0, float(val))
                else:
                    raise MotionScriptParseError(
                        f"Unknown collision field '{tok.value}'", tok.line, tok.col
                    )
            self.skip_seps()
        self.expect("RBRACE")

    def _parse_allow_contact(self) -> AllowContactWindow:
        pairs: List[Tuple[str, str]] = []
        t0, t1 = 0.0, 0.0
        exit_blend = 0.15
        reason = ""

        # Optional keyword `pairs`
        if self.peek().kind == "IDENT" and self.peek().value.lower() == "pairs":
            self.advance()
            if self.peek().kind in ("COLON", "EQ"):
                self.advance()

        if self.peek().kind == "LBRACKET":
            self.advance()
            while self.peek().kind not in ("RBRACKET", "EOF"):
                a = self._parse_atom_as_str()
                self.expect("TILDE")
                b = self._parse_atom_as_str()
                pairs.append((a, b))
                if self.peek().kind == "COMMA":
                    self.advance()
            self.expect("RBRACKET")
        else:
            a = self._parse_atom_as_str()
            self.expect("TILDE")
            b = self._parse_atom_as_str()
            pairs.append((a, b))

        while self.peek().kind == "IDENT":
            kw = self.peek().value.lower()
            if kw == "during":
                self.advance()
                if self.peek().kind in ("COLON", "EQ"):
                    self.advance()
                t0 = float(self.expect("NUMBER").value)
                self.expect("RANGE")
                t1 = float(self.expect("NUMBER").value)
            elif kw == "exit_blend":
                self.advance()
                if self.peek().kind in ("COLON", "EQ"):
                    self.advance()
                exit_blend = float(self.expect("NUMBER").value)
            elif kw == "reason":
                self.advance()
                if self.peek().kind in ("COLON", "EQ"):
                    self.advance()
                reason = str(self._parse_value())
            else:
                break

        return AllowContactWindow(pairs=pairs, t0=t0, t1=t1, exit_blend=exit_blend, reason=reason)

    def _parse_garment_block(self, clip: MotionClipSpec) -> None:
        self.expect("LBRACE")
        while self.peek().kind not in ("RBRACE", "EOF"):
            self.skip_seps()
            if self.peek().kind == "RBRACE":
                break
            tok = self.expect("IDENT")
            kw = tok.value.lower()
            if self.peek().kind in ("COLON", "EQ"):
                self.advance()
            val = self._parse_value()
            if kw == "profile":
                clip.garment.profile = str(val)
            elif kw in ("thigh_clearance", "thigh_clearance_m"):
                clip.garment.thigh_clearance_m = max(0.0, float(val))
            elif kw == "cape_drag":
                clip.garment.cape_drag = max(0.0, min(1.0, float(val)))
            elif kw in ("skirt_flare_limit", "skirt_flare_limit_deg"):
                clip.garment.skirt_flare_limit_deg = max(0.0, min(180.0, float(val)))
            elif kw in ("lag_tau", "lag_tau_s"):
                clip.garment.lag_tau_s = max(0.0, float(val))
            else:
                raise MotionScriptParseError(f"Unknown garment field '{tok.value}'", tok.line, tok.col)
            self.skip_seps()
        self.expect("RBRACE")

    def _parse_timeline_block(self, clip: MotionClipSpec) -> None:
        self.expect("LBRACE")
        while self.peek().kind not in ("RBRACE", "EOF"):
            self.skip_seps()
            if self.peek().kind == "RBRACE":
                break
            tok = self.peek()
            if tok.kind == "IDENT" and tok.value.lower() == "phase":
                self.advance()
                self._parse_phase_block(clip)
            else:
                # Allow direct statements inside timeline using a 0.3s implicit phase
                t0 = self._timeline_cursor
                t1 = t0 + 0.3
                self._parse_action_statement(clip, t0, t1, InterpKind.QUINTIC.value)
                self.skip_seps()
        self.expect("RBRACE")

    def _parse_phase_block(self, clip: MotionClipSpec) -> None:
        phase_name = f"phase_{len(clip.phase_meta)}"
        if self.peek().kind in ("STRING", "IDENT"):
            phase_name = str(self.advance().value)
        self.expect("LBRACE")

        # First pass inside phase: collect metadata (duration, easing, start) and deferred body tokens?
        # Even cleaner: parse directives in order, allowing duration/easing before actions (standard).
        # If actions appear before duration, default duration = 0.3s; we parse header fields first.
        t0 = self._timeline_cursor
        duration = 0.30
        easing = InterpKind.QUINTIC.value
        duration_seen = False

        # Scan leading phase header fields before actions/parallel
        while self.peek().kind == "IDENT" and self.peek().value.lower() in (
            "duration",
            "easing",
            "interp",
            "start",
            "t0",
        ):
            kw = self.advance().value.lower()
            if self.peek().kind in ("COLON", "EQ"):
                self.advance()
            val = self._parse_value()
            if kw == "duration":
                duration = max(1e-4, float(val))
                duration_seen = True
            elif kw in ("easing", "interp"):
                easing = normalize_interp(str(val)).value
            elif kw in ("start", "t0"):
                t0 = max(0.0, float(val))
            self.skip_seps()

        t1 = t0 + duration
        while self.peek().kind not in ("RBRACE", "EOF"):
            self.skip_seps()
            if self.peek().kind == "RBRACE":
                break
            tok = self.peek()
            if tok.kind == "IDENT" and tok.value.lower() == "parallel":
                self.advance()
                self.expect("LBRACE")
                while self.peek().kind not in ("RBRACE", "EOF"):
                    self.skip_seps()
                    if self.peek().kind == "RBRACE":
                        break
                    self._parse_action_statement(clip, t0, t1, easing)
                    self.skip_seps()
                self.expect("RBRACE")
            elif tok.kind == "IDENT" and tok.value.lower() in ("duration", "easing", "interp"):
                kw = self.advance().value.lower()
                if self.peek().kind in ("COLON", "EQ"):
                    self.advance()
                val = self._parse_value()
                if kw == "duration" and not duration_seen:
                    duration = max(1e-4, float(val))
                    t1 = t0 + duration
                elif kw in ("easing", "interp"):
                    easing = normalize_interp(str(val)).value
            else:
                self._parse_action_statement(clip, t0, t1, easing)
            self.skip_seps()

        self.expect("RBRACE")
        clip.phase_meta.append(
            {
                "name": phase_name,
                "t0": t0,
                "t1": t1,
                "duration": duration,
                "easing": easing,
            }
        )
        self._timeline_cursor = max(self._timeline_cursor, t1)

    def _parse_call_args(self) -> Tuple[List[Any], Dict[str, Any]]:
        """Parse `(arg1, arg2, key: val, ...)` inside parentheses."""
        self.expect("LPAREN")
        pos_args: List[Any] = []
        kw_args: Dict[str, Any] = {}
        while self.peek().kind not in ("RPAREN", "EOF"):
            if self.peek().kind == "IDENT" and self.peek(1).kind in ("COLON", "EQ"):
                key = str(self.advance().value)
                self.advance()
                kw_args[key] = self._parse_value()
            else:
                pos_args.append(self._parse_value())
            if self.peek().kind == "COMMA":
                self.advance()
        self.expect("RPAREN")
        return pos_args, kw_args

    def _parse_action_statement(
        self,
        clip: MotionClipSpec,
        t0: float,
        t1: float,
        phase_easing: str,
    ) -> None:
        tok = self.expect("IDENT")
        name = tok.value
        low = name.lower()

        # pose { bone("<name>") { rx: ...; ry: ...; rz: ...; preset: ...; position: [x, y, z]; } }
        if low == "pose":
            self.expect("LBRACE")
            t_hold = t0 + 0.55 * max(t1 - t0, 1e-4)
            while self.peek().kind != "RBRACE":
                b_tok = self.expect("IDENT")
                if b_tok.value.lower() != "bone":
                    raise MotionScriptParseError(f"Expected 'bone(...)' inside pose block, got '{b_tok.value}'", b_tok.line, b_tok.col)
                self.expect("LPAREN")
                bname_val = self._parse_value()
                self.expect("RPAREN")
                bname = str(bname_val).strip()
                self.expect("LBRACE")
                rx = ry = rz = 0.0
                has_rot = False
                pos_vec: Optional[Tuple[float, float, float]] = None
                preset_val: Optional[str] = None
                while self.peek().kind != "RBRACE":
                    k_tok = self.expect("IDENT")
                    self.expect("COLON")
                    v_raw = self._parse_value()
                    while self.peek().kind == "SEMI":
                        self.advance()
                    kl = k_tok.value.lower()
                    if kl == "rx":
                        rx = float(v_raw); has_rot = True
                    elif kl == "ry":
                        ry = float(v_raw); has_rot = True
                    elif kl == "rz":
                        rz = float(v_raw); has_rot = True
                    elif kl == "preset":
                        preset_val = str(v_raw).strip()
                    elif kl in ("position", "pos") and isinstance(v_raw, (list, tuple)) and len(v_raw) >= 3:
                        pos_vec = (float(v_raw[0]), float(v_raw[1]), float(v_raw[2]))
                self.expect("RBRACE")
                while self.peek().kind == "SEMI":
                    self.advance()
                if preset_val and bname.lower() in ("hand_l", "hand_r"):
                    sd = "l" if bname.lower().endswith("_l") else "r"
                    _add_hand_pose_curve(clip.tracks, sd, preset_val, t0, t1, easing=phase_easing)
                if has_rot:
                    tr = clip.get_or_create_track(bname, kind="rot_euler", additive=False)
                    if not tr.keys:
                        tr.add_key(t0, (rx, ry, rz) if t0 <= 1e-6 else (0.0, 0.0, 0.0), interp=phase_easing)
                    tr.add_key(t_hold, (rx, ry, rz), interp=phase_easing)
                    tr.add_key(t1, (rx, ry, rz), interp=phase_easing)
                if pos_vec is not None and bname.lower() in ("pelvis", "root"):
                    trp = clip.get_or_create_track("root.pos", kind="pos", additive=False)
                    if not trp.keys:
                        trp.add_key(t0, pos_vec if t0 <= 1e-6 else (0.0, 0.0, 0.0), interp=phase_easing)
                    trp.add_key(t_hold, pos_vec, interp=phase_easing)
                    trp.add_key(t1, pos_vec, interp=phase_easing)
            self.expect("RBRACE")
            return

        # macro <macro_name>(k: v, ...)
        if low == "macro":
            m_tok = self.expect("IDENT")
            m_name = m_tok.value
            pos_args, kw_args = self._parse_call_args()
            if pos_args:
                raise MotionScriptParseError(
                    f"Macro '{m_name}' expects keyword arguments (e.g. side: R), got positional args",
                    m_tok.line,
                    m_tok.col,
                )
            exp = expand_macro(m_name, t0=t0, t1=t1, easing=phase_easing, **kw_args)
            _merge_macro_into_clip(clip, exp)
            return

        # joint.<bone_name>(rx, ry, rz, ...)
        if low.startswith("joint."):
            bone_name = name[6:]
            pos_args, kw_args = self._parse_call_args()
            if len(pos_args) == 1 and isinstance(pos_args[0], (tuple, list)):
                vals = pos_args[0]
            else:
                vals = pos_args
            if len(vals) != 3:
                raise MotionScriptParseError(
                    f"joint.{bone_name} expects 3 Euler degrees (rx, ry, rz), got {len(vals)}",
                    tok.line,
                    tok.col,
                )
            easing = normalize_interp(kw_args.get("easing", phase_easing)).value
            additive = _as_bool(kw_args.get("additive", False))
            track_name = str(kw_args.get("track", bone_name))
            tr = clip.get_or_create_track(track_name, kind="rot_euler", additive=additive)
            if not tr.keys:
                tr.add_key(t0, (0.0, 0.0, 0.0), interp=easing)
            elif not tr.has_key_at(t0) and tr.keys[-1].time_s < t0 - 1e-6:
                tr.add_key(t0, tr.sample(t0), interp=easing)
            target_t = float(kw_args["at"]) if "at" in kw_args else t1
            tr.add_key(target_t, (float(vals[0]), float(vals[1]), float(vals[2])), interp=easing)
            return

        # root.move(dx, dy, dz)
        if low == "root.move":
            pos_args, kw_args = self._parse_call_args()
            if len(pos_args) != 3:
                raise MotionScriptParseError(
                    f"root.move expects (dx, dy, dz), got {len(pos_args)} args", tok.line, tok.col
                )
            easing = normalize_interp(kw_args.get("easing", phase_easing)).value
            absolute = _as_bool(kw_args.get("absolute", False))
            tr = clip.get_or_create_track("root.pos", kind="pos", additive=False)
            if not tr.keys:
                tr.add_key(t0, tuple(self._root_pos_accum), interp=easing)
            elif not tr.has_key_at(t0) and tr.keys[-1].time_s < t0 - 1e-6:
                tr.add_key(t0, tuple(self._root_pos_accum), interp=easing)
            if absolute:
                self._root_pos_accum = [float(pos_args[0]), float(pos_args[1]), float(pos_args[2])]
            else:
                self._root_pos_accum[0] += float(pos_args[0])
                self._root_pos_accum[1] += float(pos_args[1])
                self._root_pos_accum[2] += float(pos_args[2])
            tr.add_key(t1, tuple(self._root_pos_accum), interp=easing)
            return

        # root.rotate(rx, ry, rz)
        if low == "root.rotate":
            pos_args, kw_args = self._parse_call_args()
            if len(pos_args) != 3:
                raise MotionScriptParseError(
                    f"root.rotate expects (rx, ry, rz), got {len(pos_args)} args", tok.line, tok.col
                )
            easing = normalize_interp(kw_args.get("easing", phase_easing)).value
            tr = clip.get_or_create_track("pelvis.root", kind="rot_euler", additive=True)
            if not tr.keys:
                tr.add_key(t0, (0.0, 0.0, 0.0), interp=easing)
            elif not tr.has_key_at(t0) and tr.keys[-1].time_s < t0 - 1e-6:
                tr.add_key(t0, tr.sample(t0), interp=easing)
            tr.add_key(t1, (float(pos_args[0]), float(pos_args[1]), float(pos_args[2])), interp=easing)
            return

        # foot.lock(L|R|both)
        if low == "foot.lock":
            pos_args, kw_args = self._parse_call_args()
            side = str(pos_args[0]) if pos_args else str(kw_args.get("side", "both"))
            yaw = float(kw_args.get("yaw", kw_args.get("yaw_deg", 0.0)))
            load = float(kw_args.get("load", kw_args.get("load_n", 0.0)))
            easing = normalize_interp(kw_args.get("easing", phase_easing)).value
            clip.foot_commands.append(
                FootCommand(
                    time_s=t0,
                    side=side,
                    mode="lock",
                    target_offset=(0.0, 0.0, 0.0),
                    yaw_deg=yaw,
                    load_n=load,
                    easing=easing,
                )
            )
            return

        # foot.step(L|R, dx, dy, dz)
        if low == "foot.step":
            pos_args, kw_args = self._parse_call_args()
            if len(pos_args) < 4:
                raise MotionScriptParseError(
                    f"foot.step expects (side, dx, dy, dz), got {len(pos_args)} args",
                    tok.line,
                    tok.col,
                )
            side = str(pos_args[0])
            off = (float(pos_args[1]), float(pos_args[2]), float(pos_args[3]))
            yaw = float(kw_args.get("yaw", kw_args.get("yaw_deg", 0.0)))
            load = float(kw_args.get("load", kw_args.get("load_n", 0.0)))
            lift = float(kw_args.get("lift", kw_args.get("lift_m", 0.12)))
            easing = normalize_interp(kw_args.get("easing", phase_easing)).value
            dur = float(kw_args.get("duration", max(0.0, t1 - t0)))
            clip.foot_commands.append(
                FootCommand(
                    time_s=t0,
                    side=side,
                    mode="step",
                    target_offset=off,
                    yaw_deg=yaw,
                    load_n=load,
                    easing=easing,
                    duration_s=dur,
                    lift_m=lift,
                )
            )
            return

        # foot.release(L|R|both)
        if low == "foot.release":
            pos_args, kw_args = self._parse_call_args()
            side = str(pos_args[0]) if pos_args else str(kw_args.get("side", "both"))
            easing = normalize_interp(kw_args.get("easing", phase_easing)).value
            clip.foot_commands.append(
                FootCommand(
                    time_s=t0,
                    side=side,
                    mode="release",
                    target_offset=(0.0, 0.0, 0.0),
                    easing=easing,
                )
            )
            return

        # recenter.release() / foot.recenter()
        if low in ("recenter.release", "foot.recenter"):
            _, kw_args = self._parse_call_args()
            easing = normalize_interp(kw_args.get("easing", phase_easing)).value
            clip.foot_commands.append(
                FootCommand(
                    time_s=t0,
                    side="both",
                    mode="recenter",
                    target_offset=(0.0, 0.0, 0.0),
                    easing=easing,
                )
            )
            return

        # grip(tightness: 0.92, two_handed: true, hilt_offset: 0.01m)
        if low == "grip":
            _, kw_args = self._parse_call_args()
            weapon = str(kw_args.get("weapon", self._last_grip_state["weapon"]))
            tightness = float(kw_args.get("tightness", self._last_grip_state["tightness"]))
            two_handed = _as_bool(kw_args.get("two_handed", self._last_grip_state["two_handed"]))
            hilt_offset = float(
                kw_args.get("hilt_offset", kw_args.get("hilt_offset_m", self._last_grip_state["hilt_offset_m"]))
            )
            imp = kw_args.get("impulse", kw_args.get("impulse_nm", (0.0, 0.0, 0.0)))
            self._last_grip_state = {
                "weapon": weapon,
                "tightness": tightness,
                "two_handed": two_handed,
                "hilt_offset_m": hilt_offset,
            }
            at_t = float(kw_args.get("at", t0))
            clip.grip_keys.append(
                GripKey(
                    time_s=at_t,
                    weapon=weapon,
                    tightness=tightness,
                    two_handed=two_handed,
                    hilt_offset_m=hilt_offset,
                    impulse_nm=(float(imp[0]), float(imp[1]), float(imp[2])),
                )
            )
            return

        # grip.recoil(ix, iy, iz)
        if low == "grip.recoil":
            pos_args, kw_args = self._parse_call_args()
            if len(pos_args) != 3:
                raise MotionScriptParseError(
                    f"grip.recoil expects (ix, iy, iz), got {len(pos_args)} args", tok.line, tok.col
                )
            at_t = float(kw_args.get("at", t0))
            clip.grip_keys.append(
                GripKey(
                    time_s=at_t,
                    weapon=str(kw_args.get("weapon", self._last_grip_state["weapon"])),
                    tightness=float(kw_args.get("tightness", self._last_grip_state["tightness"])),
                    two_handed=_as_bool(kw_args.get("two_handed", self._last_grip_state["two_handed"])),
                    hilt_offset_m=float(kw_args.get("hilt_offset", self._last_grip_state["hilt_offset_m"])),
                    impulse_nm=(float(pos_args[0]), float(pos_args[1]), float(pos_args[2])),
                )
            )
            return

        # hand(L|R|both, "<preset>")
        if low == "hand":
            pos_args, kw_args = self._parse_call_args()
            if len(pos_args) < 2:
                raise MotionScriptParseError(
                    f"hand expects (side, preset), got {len(pos_args)} args", tok.line, tok.col
                )
            side = _normalize_side(str(pos_args[0]), allow_both=True)
            preset = str(pos_args[1])
            scale = float(kw_args.get("scale", 1.0))
            easing = normalize_interp(kw_args.get("easing", phase_easing)).value
            finger_map = build_hand_pose(preset, side=side, scale=scale)
            for bname, euler in finger_map.items():
                tr = clip.get_or_create_track(bname, kind="rot_euler", additive=False)
                if not tr.keys:
                    tr.add_key(t0, (0.0, 0.0, 0.0), interp=easing)
                elif not tr.has_key_at(t0) and tr.keys[-1].time_s < t0 - 1e-6:
                    tr.add_key(t0, tr.sample(t0), interp=easing)
                tr.add_key(t1, euler, interp=easing)
            return

        # ik.hand(L|R, x, y, z)
        if low == "ik.hand":
            pos_args, kw_args = self._parse_call_args()
            if len(pos_args) < 4:
                raise MotionScriptParseError(
                    f"ik.hand expects (side, x, y, z), got {len(pos_args)} args", tok.line, tok.col
                )
            side = _normalize_side(str(pos_args[0]))
            xyz = (float(pos_args[1]), float(pos_args[2]), float(pos_args[3]))
            easing = normalize_interp(kw_args.get("easing", phase_easing)).value
            weight = float(kw_args.get("weight", 1.0))
            space = str(kw_args.get("space", "pelvis")).strip().lower()
            additive = _as_bool(kw_args.get("additive", False))
            tr_name = f"ik.hand_{side}" if space == "pelvis" else f"ik.hand_{side}.{space}"
            tr = clip.get_or_create_track(tr_name, kind="pos", additive=additive)
            if not tr.keys:
                tr.add_key(t0, xyz, interp=easing)
            tr.add_key(t1, xyz, interp=easing)
            w_tr = clip.get_or_create_track(f"ik.hand_{side}.weight", kind="scalar", additive=False)
            if not w_tr.keys:
                w_tr.add_key(t0, weight, interp=easing)
            w_tr.add_key(t1, weight, interp=easing)
            return

        # event("<name>", key: val, ...)
        if low == "event":
            pos_args, kw_args = self._parse_call_args()
            if not pos_args:
                raise MotionScriptParseError("event expects a name string", tok.line, tok.col)
            ev_name = str(pos_args[0])
            at_t = float(kw_args.pop("at", t0))
            clip.events.append(MotionEvent(time_s=at_t, name=ev_name, params=dict(kw_args)))
            return

        raise MotionScriptParseError(f"Unknown phase action '{name}'", tok.line, tok.col)

    def _parse_tracks_block(self, clip: MotionClipSpec) -> None:
        self.expect("LBRACE")
        while self.peek().kind not in ("RBRACE", "EOF"):
            self.skip_seps()
            if self.peek().kind == "RBRACE":
                break
            self.expect("IDENT", "track")
            tr_name = self._parse_atom_as_str()
            tr_kind: Optional[str] = None
            additive = False

            # Optional track modifiers before `{`: kind name and/or `additive`
            while self.peek().kind == "IDENT":
                mod = self.peek().value.lower()
                if mod in VALID_TRACK_KINDS:
                    tr_kind = self.advance().value.lower()
                elif mod == "additive":
                    self.advance()
                    additive = True
                else:
                    break

            self.expect("LBRACE")
            raw_keys: List[Tuple[float, Optional[str], TrackValue, str]] = []
            while self.peek().kind not in ("RBRACE", "EOF"):
                self.skip_seps()
                if self.peek().kind == "RBRACE":
                    break
                # Key format: (0.0s rot_euler (0 0 0) quintic) or (0.0s (0 0 0) quintic)
                self.expect("LPAREN")
                t_val = float(self.expect("NUMBER").value)
                k_kind: Optional[str] = None
                if self.peek().kind == "IDENT" and self.peek().value.lower() in VALID_TRACK_KINDS:
                    k_kind = self.advance().value.lower()
                val = self._parse_track_key_value()
                interp = InterpKind.QUINTIC.value
                if self.peek().kind in ("IDENT", "STRING"):
                    interp = normalize_interp(str(self.advance().value)).value
                self.expect("RPAREN")
                raw_keys.append((t_val, k_kind, val, interp))
                self.skip_seps()
            self.expect("RBRACE")

            resolved_kind = tr_kind
            if resolved_kind is None:
                for _, kk, _, _ in raw_keys:
                    if kk is not None:
                        resolved_kind = kk
                        break
            if resolved_kind is None:
                if raw_keys and isinstance(raw_keys[0][2], float):
                    resolved_kind = "scalar"
                elif raw_keys and isinstance(raw_keys[0][2], tuple) and len(raw_keys[0][2]) == 4:
                    resolved_kind = "rot_quat"
                else:
                    resolved_kind = "rot_euler"

            keys = [
                TrackKey(time_s=tk, value=_coerce_track_value(resolved_kind, kv), interp=ki)
                for tk, _, kv, ki in raw_keys
            ]
            # Explicit track block replaces an existing track of identical name (or layers if distinct name)
            clip.tracks[tr_name] = MotionTrack(
                name=tr_name,
                kind=resolved_kind,
                keys=keys,
                additive=additive,
            )
            self.skip_seps()
        self.expect("RBRACE")

    def _parse_track_key_value(self) -> TrackValue:
        if self.peek().kind == "LPAREN":
            self.advance()
            nums: List[float] = []
            while self.peek().kind not in ("RPAREN", "EOF"):
                nums.append(float(self.expect("NUMBER").value))
                if self.peek().kind == "COMMA":
                    self.advance()
            self.expect("RPAREN")
            if len(nums) == 1:
                return nums[0]
            return tuple(nums)
        if self.peek().kind == "LBRACKET":
            self.advance()
            nums = []
            while self.peek().kind not in ("RBRACKET", "EOF"):
                nums.append(float(self.expect("NUMBER").value))
                if self.peek().kind == "COMMA":
                    self.advance()
            self.expect("RBRACKET")
            if len(nums) == 1:
                return nums[0]
            return tuple(nums)
        return float(self.expect("NUMBER").value)

    def _parse_atom_as_str(self) -> str:
        tok = self.peek()
        if tok.kind in ("IDENT", "STRING"):
            return str(self.advance().value)
        raise MotionScriptParseError(f"Expected identifier or string, found {tok.kind}({tok.raw!r})", tok.line, tok.col)

    def _parse_value(self) -> Any:
        tok = self.peek()
        if tok.kind == "NUMBER":
            return self.advance().value
        if tok.kind == "STRING":
            return self.advance().value
        if tok.kind == "IDENT":
            val = self.advance().value
            low = val.lower()
            if low == "true":
                return True
            if low == "false":
                return False
            return val
        if tok.kind == "LPAREN":
            self.advance()
            items: List[Any] = []
            while self.peek().kind not in ("RPAREN", "EOF"):
                items.append(self._parse_value())
                if self.peek().kind == "COMMA":
                    self.advance()
            self.expect("RPAREN")
            return tuple(items)
        if tok.kind == "LBRACKET":
            self.advance()
            items = []
            while self.peek().kind not in ("RBRACKET", "EOF"):
                items.append(self._parse_value())
                if self.peek().kind == "COMMA":
                    self.advance()
            self.expect("RBRACKET")
            return items
        raise MotionScriptParseError(f"Unexpected token {tok.kind}({tok.raw!r}) while parsing value", tok.line, tok.col)


def _as_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val).strip().lower()
    if s in ("true", "yes", "1", "on"):
        return True
    if s in ("false", "no", "0", "off"):
        return False
    raise ValueError(f"Cannot interpret {val!r} as boolean.")


def parse_motion_script(text: str) -> MotionClipSpec:
    """Parse a `.b2m.anim` MotionScript string into a `MotionClipSpec`."""
    tokens = _tokenize_motion_script(text)
    return _MotionScriptParser(tokens).parse()


def parse_motion_file(path: Union[str, Path]) -> MotionClipSpec:
    """Load and parse a `.b2m.anim` MotionScript file from disk."""
    p = Path(path)
    return parse_motion_script(p.read_text(encoding="utf-8"))


# ============================================================================
# 7. Serializer (`serialize_motion_script`)
# ============================================================================
def _fmt_num(x: float) -> str:
    val = float(x)
    if abs(val) < 1e-9:
        val = 0.0
    s = f"{val:.6f}".rstrip("0").rstrip(".")
    return s if s else "0"


def _fmt_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return _fmt_num(float(v))
    if isinstance(v, (tuple, list)):
        return "(" + ", ".join(_fmt_value(x) for x in v) + ")"
    esc = str(v).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{esc}"'


def serialize_motion_script(clip: MotionClipSpec) -> str:
    """Serialize a `MotionClipSpec` into canonical, re-parseable `.b2m.anim` text."""
    lines: List[str] = []
    esc_name = clip.name.replace("\\", "\\\\").replace('"', '\\"')
    lines.append(f'clip "{esc_name}" {{')
    lines.append(f"  duration: {_fmt_num(clip.duration)}s;")
    lines.append(f"  loop: {'true' if clip.loop else 'false'};")
    if clip.pre_roll > 0.0:
        lines.append(f"  pre_roll: {_fmt_num(clip.pre_roll)}s;")
    lines.append(f"  fps: {int(clip.fps_hint)};")

    # Collision block
    col = clip.collision
    lines.append("")
    lines.append("  collision {")
    lines.append(f"    mode: {col.mode};")
    lines.append(f"    iteration_budget: {int(col.iteration_budget)};")
    lines.append(f"    penetration_tolerance: {_fmt_num(col.penetration_tolerance_m)}m;")
    lines.append(f"    deviation_budget: {_fmt_num(col.deviation_budget_deg)}deg;")
    for ac in col.allow_contacts:
        pair_str = ", ".join(f"{a} ~ {b}" for a, b in ac.pairs)
        reason_esc = ac.reason.replace("\\", "\\\\").replace('"', '\\"')
        lines.append(
            f"    allow_contact pairs [{pair_str}] "
            f"during {_fmt_num(ac.t0)}s..{_fmt_num(ac.t1)}s "
            f"exit_blend {_fmt_num(ac.exit_blend)}s "
            f'reason "{reason_esc}";'
        )
    lines.append("  }")

    # Garments block
    gar = clip.garment
    lines.append("")
    lines.append("  garments {")
    lines.append(f'    profile: "{gar.profile}";')
    lines.append(f"    thigh_clearance: {_fmt_num(gar.thigh_clearance_m)}m;")
    lines.append(f"    cape_drag: {_fmt_num(gar.cape_drag)};")
    lines.append(f"    skirt_flare_limit: {_fmt_num(gar.skirt_flare_limit_deg)}deg;")
    lines.append(f"    lag_tau: {_fmt_num(gar.lag_tau_s)}s;")
    lines.append("  }")

    # Emit timeline section for grip_keys, foot_commands, and events so round-trips preserve them
    if clip.grip_keys or clip.foot_commands or clip.events:
        lines.append("")
        lines.append("  timeline {")
        grouped_times = sorted(
            {
                *(round(g.time_s, 6) for g in clip.grip_keys),
                *(round(f.time_s, 6) for f in clip.foot_commands),
                *(round(e.time_s, 6) for e in clip.events),
            }
        )
        for idx, ts in enumerate(grouped_times):
            lines.append(f'    phase "cue_{idx}" {{')
            lines.append(f"      start: {_fmt_num(ts)}s;")
            # Determine duration for any stepping foot command starting at ts
            step_dur = max(
                (f.duration_s for f in clip.foot_commands if abs(f.time_s - ts) <= 1e-5 and f.mode == "step"),
                default=0.01,
            )
            lines.append(f"      duration: {_fmt_num(max(0.001, step_dur))}s;")
            lines.append("      parallel {")
            for fc in clip.foot_commands:
                if abs(fc.time_s - ts) > 1e-5:
                    continue
                sd_tok = fc.side.upper() if fc.side in ("l", "r") else "both"
                if fc.mode == "lock":
                    lines.append(
                        f"        foot.lock({sd_tok}, yaw: {_fmt_num(fc.yaw_deg)}deg, load: {_fmt_num(fc.load_n)});"
                    )
                elif fc.mode == "step":
                    dx, dy, dz = fc.target_offset
                    lines.append(
                        f"        foot.step({sd_tok}, {_fmt_num(dx)}, {_fmt_num(dy)}, {_fmt_num(dz)}, "
                        f"yaw: {_fmt_num(fc.yaw_deg)}deg, lift: {_fmt_num(fc.lift_m)}m, "
                        f"duration: {_fmt_num(fc.duration_s)}s, easing: {fc.easing});"
                    )
                elif fc.mode == "release":
                    lines.append(f"        foot.release({sd_tok});")
                elif fc.mode == "recenter":
                    lines.append("        recenter.release();")
            for gk in clip.grip_keys:
                if abs(gk.time_s - ts) > 1e-5:
                    continue
                lines.append(
                    f'        grip(weapon: "{gk.weapon}", tightness: {_fmt_num(gk.tightness)}, '
                    f"two_handed: {'true' if gk.two_handed else 'false'}, "
                    f"hilt_offset: {_fmt_num(gk.hilt_offset_m)}m);"
                )
                if any(abs(c) > 1e-9 for c in gk.impulse_nm):
                    ix, iy, iz = gk.impulse_nm
                    lines.append(
                        f'        grip.recoil({_fmt_num(ix)}, {_fmt_num(iy)}, {_fmt_num(iz)}, weapon: "{gk.weapon}");'
                    )
            for ev in clip.events:
                if abs(ev.time_s - ts) > 1e-5:
                    continue
                ev_esc = ev.name.replace("\\", "\\\\").replace('"', '\\"')
                if ev.params:
                    p_str = ", ".join(f"{k}: {_fmt_value(v)}" for k, v in ev.params.items())
                    lines.append(f'        event("{ev_esc}", {p_str});')
                else:
                    lines.append(f'        event("{ev_esc}");')
            lines.append("      }")
            lines.append("    }")
        lines.append("  }")

    # Raw tracks block (exact preservation of all compiled & layered tracks)
    if clip.tracks:
        lines.append("")
        lines.append("  tracks {")
        for tr in clip.tracks.values():
            add_kw = " additive" if tr.additive else ""
            lines.append(f"    track {tr.name} {tr.kind}{add_kw} {{")
            for k in tr.keys:
                if tr.kind == "scalar":
                    val_s = _fmt_num(float(k.value))  # type: ignore[arg-type]
                else:
                    val_s = "(" + " ".join(_fmt_num(float(c)) for c in k.value) + ")"  # type: ignore[union-attr]
                lines.append(f"      ({_fmt_num(k.time_s)}s {tr.kind} {val_s} {k.interp})")
            lines.append("    }")
        lines.append("  }")

    lines.append("}")
    return "\n".join(lines) + "\n"


# ============================================================================
# 8. Fluent Python Authoring API (`ClipBuilder`)
# ============================================================================
class ClipBuilder:
    """Fluent Python builder for authoring `MotionClipSpec` objects and `.b2m.anim` scripts."""

    def __init__(
        self,
        name: str = "untitled",
        *,
        duration: Optional[float] = None,
        loop: bool = False,
        pre_roll: float = 0.0,
        fps_hint: int = 24,
    ) -> None:
        self._explicit_duration = duration is not None
        self._clip = MotionClipSpec(
            name=name,
            duration=float(duration) if duration is not None else 1.0,
            loop=loop,
            pre_roll=pre_roll,
            fps_hint=fps_hint,
        )
        self._t0 = 0.0
        self._t1 = 0.0
        self._phase_easing = InterpKind.QUINTIC.value
        self._root_pos = [0.0, 0.0, 0.0]
        self._last_grip = {
            "weapon": "primary",
            "tightness": 0.9,
            "two_handed": False,
            "hilt_offset_m": 0.0,
        }

    def collision(
        self,
        *,
        mode: str = "auto",
        iteration_budget: int = 8,
        penetration_tolerance_m: float = 0.002,
        deviation_budget_deg: float = 8.0,
    ) -> "ClipBuilder":
        self._clip.collision = CollisionPolicy(
            mode=mode,
            iteration_budget=iteration_budget,
            penetration_tolerance_m=penetration_tolerance_m,
            deviation_budget_deg=deviation_budget_deg,
            allow_contacts=list(self._clip.collision.allow_contacts),
        )
        return self

    def allow_contact(
        self,
        pairs: Sequence[Tuple[str, str]],
        t0: float,
        t1: float,
        *,
        exit_blend: float = 0.15,
        reason: str = "",
    ) -> "ClipBuilder":
        self._clip.collision.allow_contacts.append(
            AllowContactWindow(pairs=list(pairs), t0=t0, t1=t1, exit_blend=exit_blend, reason=reason)
        )
        return self

    def garment(
        self,
        *,
        profile: str = "standard",
        thigh_clearance_m: float = 0.042,
        cape_drag: float = 0.78,
        skirt_flare_limit_deg: float = 56.0,
        lag_tau_s: float = 0.12,
    ) -> "ClipBuilder":
        self._clip.garment = GarmentProxySpec(
            profile=profile,
            thigh_clearance_m=thigh_clearance_m,
            cape_drag=cape_drag,
            skirt_flare_limit_deg=skirt_flare_limit_deg,
            lag_tau_s=lag_tau_s,
        )
        return self

    def phase(
        self,
        name: str,
        duration: float,
        *,
        easing: Union[str, InterpKind] = InterpKind.QUINTIC,
        start: Optional[float] = None,
    ) -> "ClipBuilder":
        dur = max(1e-4, float(duration))
        t0 = self._t1 if start is None else max(0.0, float(start))
        t1 = t0 + dur
        self._t0 = t0
        self._t1 = t1
        self._phase_easing = normalize_interp(easing).value
        self._clip.phase_meta.append(
            {"name": str(name), "t0": t0, "t1": t1, "duration": dur, "easing": self._phase_easing}
        )
        return self

    def joint(
        self,
        bone_name: str,
        rx: float,
        ry: float,
        rz: float,
        *,
        easing: Optional[Union[str, InterpKind]] = None,
        additive: bool = False,
        track_name: Optional[str] = None,
        at: Optional[float] = None,
    ) -> "ClipBuilder":
        e = normalize_interp(easing or self._phase_easing).value
        tname = track_name or bone_name
        tr = self._clip.get_or_create_track(tname, kind="rot_euler", additive=additive)
        if not tr.keys:
            tr.add_key(self._t0, (0.0, 0.0, 0.0), interp=e)
        elif not tr.has_key_at(self._t0) and tr.keys[-1].time_s < self._t0 - 1e-6:
            tr.add_key(self._t0, tr.sample(self._t0), interp=e)
        tr.add_key(self._t1 if at is None else float(at), (float(rx), float(ry), float(rz)), interp=e)
        return self

    def root_move(
        self,
        dx: float,
        dy: float,
        dz: float,
        *,
        easing: Optional[Union[str, InterpKind]] = None,
        absolute: bool = False,
    ) -> "ClipBuilder":
        e = normalize_interp(easing or self._phase_easing).value
        tr = self._clip.get_or_create_track("root.pos", kind="pos", additive=False)
        if not tr.keys:
            tr.add_key(self._t0, tuple(self._root_pos), interp=e)
        elif not tr.has_key_at(self._t0) and tr.keys[-1].time_s < self._t0 - 1e-6:
            tr.add_key(self._t0, tuple(self._root_pos), interp=e)
        if absolute:
            self._root_pos = [float(dx), float(dy), float(dz)]
        else:
            self._root_pos[0] += float(dx)
            self._root_pos[1] += float(dy)
            self._root_pos[2] += float(dz)
        tr.add_key(self._t1, tuple(self._root_pos), interp=e)
        return self

    def root_rotate(
        self,
        rx: float,
        ry: float,
        rz: float,
        *,
        easing: Optional[Union[str, InterpKind]] = None,
    ) -> "ClipBuilder":
        return self.joint(
            "pelvis",
            rx,
            ry,
            rz,
            easing=easing,
            additive=True,
            track_name="pelvis.root",
        )

    def foot_lock(
        self,
        side: str = "both",
        *,
        yaw_deg: float = 0.0,
        load_n: float = 0.0,
        easing: Optional[Union[str, InterpKind]] = None,
    ) -> "ClipBuilder":
        self._clip.foot_commands.append(
            FootCommand(
                time_s=self._t0,
                side=side,
                mode="lock",
                target_offset=(0.0, 0.0, 0.0),
                yaw_deg=yaw_deg,
                load_n=load_n,
                easing=normalize_interp(easing or self._phase_easing).value,
            )
        )
        return self

    def foot_step(
        self,
        side: str,
        dx: float,
        dy: float,
        dz: float,
        *,
        yaw_deg: float = 0.0,
        lift_m: float = 0.12,
        load_n: float = 0.0,
        duration_s: Optional[float] = None,
        easing: Optional[Union[str, InterpKind]] = None,
    ) -> "ClipBuilder":
        dur = max(0.0, self._t1 - self._t0) if duration_s is None else float(duration_s)
        self._clip.foot_commands.append(
            FootCommand(
                time_s=self._t0,
                side=side,
                mode="step",
                target_offset=(float(dx), float(dy), float(dz)),
                yaw_deg=yaw_deg,
                load_n=load_n,
                easing=normalize_interp(easing or self._phase_easing).value,
                duration_s=dur,
                lift_m=lift_m,
            )
        )
        return self

    def foot_release(self, side: str = "both") -> "ClipBuilder":
        self._clip.foot_commands.append(
            FootCommand(
                time_s=self._t0,
                side=side,
                mode="release",
                target_offset=(0.0, 0.0, 0.0),
                easing=self._phase_easing,
            )
        )
        return self

    def recenter_release(self) -> "ClipBuilder":
        self._clip.foot_commands.append(
            FootCommand(
                time_s=self._t0,
                side="both",
                mode="recenter",
                target_offset=(0.0, 0.0, 0.0),
                easing=self._phase_easing,
            )
        )
        return self

    def grip(
        self,
        *,
        tightness: float = 0.9,
        two_handed: bool = False,
        hilt_offset_m: float = 0.0,
        weapon: str = "primary",
        impulse_nm: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        at: Optional[float] = None,
    ) -> "ClipBuilder":
        self._last_grip = {
            "weapon": weapon,
            "tightness": tightness,
            "two_handed": two_handed,
            "hilt_offset_m": hilt_offset_m,
        }
        self._clip.grip_keys.append(
            GripKey(
                time_s=self._t0 if at is None else float(at),
                weapon=weapon,
                tightness=tightness,
                two_handed=two_handed,
                hilt_offset_m=hilt_offset_m,
                impulse_nm=impulse_nm,
            )
        )
        return self

    def grip_recoil(
        self,
        ix: float,
        iy: float,
        iz: float,
        *,
        weapon: Optional[str] = None,
        at: Optional[float] = None,
    ) -> "ClipBuilder":
        self._clip.grip_keys.append(
            GripKey(
                time_s=self._t0 if at is None else float(at),
                weapon=weapon or str(self._last_grip["weapon"]),
                tightness=float(self._last_grip["tightness"]),
                two_handed=bool(self._last_grip["two_handed"]),
                hilt_offset_m=float(self._last_grip["hilt_offset_m"]),
                impulse_nm=(float(ix), float(iy), float(iz)),
            )
        )
        return self

    def hand(
        self,
        side: str,
        preset: str,
        *,
        scale: float = 1.0,
        easing: Optional[Union[str, InterpKind]] = None,
    ) -> "ClipBuilder":
        e = normalize_interp(easing or self._phase_easing).value
        finger_map = build_hand_pose(preset, side=_normalize_side(side, allow_both=True), scale=scale)
        for bname, (rx, ry, rz) in finger_map.items():
            self.joint(bname, rx, ry, rz, easing=e)
        return self

    def ik_hand(
        self,
        side: str,
        x: float,
        y: float,
        z: float,
        *,
        weight: float = 1.0,
        space: str = "pelvis",
        easing: Optional[Union[str, InterpKind]] = None,
        additive: bool = False,
    ) -> "ClipBuilder":
        sd = _normalize_side(side)
        e = normalize_interp(easing or self._phase_easing).value
        tr_name = f"ik.hand_{sd}" if space == "pelvis" else f"ik.hand_{sd}.{space}"
        tr = self._clip.get_or_create_track(tr_name, kind="pos", additive=additive)
        xyz = (float(x), float(y), float(z))
        if not tr.keys:
            tr.add_key(self._t0, xyz, interp=e)
        tr.add_key(self._t1, xyz, interp=e)
        w_tr = self._clip.get_or_create_track(f"ik.hand_{sd}.weight", kind="scalar", additive=False)
        if not w_tr.keys:
            w_tr.add_key(self._t0, float(weight), interp=e)
        w_tr.add_key(self._t1, float(weight), interp=e)
        return self

    def event(self, name: str, *, at: Optional[float] = None, **params: Any) -> "ClipBuilder":
        self._clip.events.append(
            MotionEvent(time_s=self._t0 if at is None else float(at), name=name, params=dict(params))
        )
        return self

    def macro(self, macro_name: str, **params: Any) -> "ClipBuilder":
        t0 = self._t0
        t1 = self._t1 if self._t1 > self._t0 else self._t0 + 0.5
        exp = expand_macro(macro_name, t0=t0, t1=t1, easing=self._phase_easing, **params)
        _merge_macro_into_clip(self._clip, exp)
        return self

    def track(
        self,
        name: str,
        kind: str = "rot_euler",
        keys: Optional[Sequence[TrackKey]] = None,
        *,
        additive: bool = False,
    ) -> "ClipBuilder":
        self._clip.tracks[name] = MotionTrack(
            name=name,
            kind=kind,
            keys=list(keys) if keys else [],
            additive=additive,
        )
        return self

    def build(self) -> MotionClipSpec:
        if not self._explicit_duration:
            inferred = self._t1
            for tr in self._clip.tracks.values():
                if tr.keys:
                    inferred = max(inferred, tr.keys[-1].time_s)
            for fc in self._clip.foot_commands:
                inferred = max(inferred, fc.time_s + fc.duration_s)
            for ev in self._clip.events:
                inferred = max(inferred, ev.time_s)
            self._clip.duration = max(1e-4, inferred if inferred > 0.0 else 1.0)
        self._clip.grip_keys.sort(key=lambda g: g.time_s)
        self._clip.foot_commands.sort(key=lambda f: f.time_s)
        self._clip.events.sort(key=lambda e: e.time_s)
        return self._clip

    def to_script(self) -> str:
        return self.build().to_script()


__all__ = [
    "AllowContactWindow",
    "ClipBuilder",
    "CollisionPolicy",
    "FootCommand",
    "GarmentProxySpec",
    "GripKey",
    "InterpKind",
    "MOTION_MACROS",
    "MacroExpansion",
    "MotionClipSpec",
    "MotionEvent",
    "MotionScriptParseError",
    "MotionTrack",
    "TrackKey",
    "eval_easing",
    "expand_macro",
    "mirror_bone_name",
    "mirror_euler_deg",
    "mirror_vec3",
    "normalize_interp",
    "parse_motion_file",
    "parse_motion_script",
    "sample_quat_additive",
    "sample_scalar_additive",
    "sample_vec3_additive",
    "serialize_motion_script",
]
