# C++20-Accelerated Python Animation Library (`b2m.animation`, v1.4)

`banana2mesh.animation` is a **zero-dependency C++20 + Python skeletal animation library** built directly on top of Banana2Mesh's 50-bone 3-phalanx humanoid rig (`b2m.rig`), weapon auto-grip / pole-safe 2-bone Arm IK (`b2m.combat`), and C++20 XPBD cloth/hair physics (`b2m.physics`).

All heavy math — batch Forward Kinematics, $C^1$ Shoemake SQUAD quaternion splines, Fritsch-Carlson monotone PCHIP translation splines, analytical 2-bone limb IK, multi-joint Look-At IK, masked SLERP blending, additive layering, sagittal mirroring, 4× sub-stepped $\mathrm{SO}(3)$ spring dynamics, floor foot-grounding, zero-phase periodic smoothing, and quality metrics — runs natively in **`cpp/core/anim/`** inside `banana2mesh_core.dll/.so/.dylib` at **`$0` CPU cost**.

---

## 1. Fluent Keyframe Authoring (`b2m.Pose` & `b2m.Clip`)

```python
import banana2mesh as b2m

ready = b2m.Pose.from_preset("combat_idle_stance").set_hand("r", "sword_grip").with_ik(left=1.0)
windup = (
    ready.set_bone("chest", -10, -24, 3)
    .set_bone("upper_arm_r", -142, -14, -26)
    .set_bone("forearm_r", -46, 8, 10)
    .set_root(0.0, 0.01, -0.04)
)
strike = (
    ready.set_bone("chest", 14, 28, -5)
    .set_bone("upper_arm_r", -26, 26, 20)
    .set_bone("forearm_r", -18, 16, 8)
    .set_root(0.0, -0.08, 0.14)
)

clip = (
    b2m.Clip("valkyrie_cleave", fps=24, loop=True)
    .at(0.00, ready, easing="squad")
    .at(0.60, windup, easing="squad")
    .at(1.10, strike, easing="ease_strike", hold=0.14)  # built-in hit-stop hold
    .at(1.95, ready, easing="squad")
    .with_two_hand_ik(weapon_type="katana")
    .with_look_at(target=(0.1, 1.55, 2.2), weight=0.6)
    .with_foot_grounding()
    .with_secondary_spring(mask="torso", freq_hz=4.5, damping_ratio=0.72)
    .with_smoothing(passes=1, strength=0.65)
    .bake(skeleton)
)
```

Supported easing & interpolation modes (compiled in C++20):
- `linear`, `smooth` (cubic smoothstep), `quintic` (Perlin smootherstep), `ease_in`, `ease_out`, `ease_strike` (cusp-free strike acceleration), `hold` (step), and **`squad`** ($C^1$ Shoemake SQUAD on $\mathrm{SO}(3)$ + Fritsch-Carlson monotone PCHIP on root translations).

---

## 2. C++20 Clip Algebra & Composition

Operate on **any** `AnimationClip` (authored via `b2m.Clip`, `b2m.combat.build_combat_animation`, `b2m.rig.build_animation_clip`, or loaded from `.glb`):

- **Masked Body-Part Blending (`blend_clips`)**: Combine `walk_cycle` legs with `katana_slash_combo` upper body using any of 16 built-in `BONE_MASKS` (`all`, `upper_body`, `lower_body`, `torso`, `spine`, `head_neck`, `left_arm`, `right_arm`, `arms`, `left_hand`, `right_hand`, `hands`, `left_leg`, `right_leg`, `legs`, `cape`) or custom `BoneMask` algebra (`|`, `&`, `-`, `~`).
- **Crossfade Stitching (`concat_clips`)**: Stitch multi-move combos (`combat_idle_stance` → `katana_slash_combo` → `overhead_cleave`) with smooth quintic overlap crossfades and periodic loop closure.
- **Additive Layering (`additive_layer`)**: Layer breathing, flinch, recoil, or head-turn deltas onto any base animation via Hamilton product (`q_out = q_base * slerp(I, q_ref^{-1} * q_add, w)`).
- **Exact Sagittal Mirroring (`mirror_clip`)**: Reflects rest-relative joint deltas across the YZ plane (`(x, -y, -z, w)`) and swaps `_l <-> _r` bones with exact involution (`mirror(mirror(clip)) == clip`).
- **Secondary Spring Follow-Through (`apply_spring_follow`)**: 4× sub-stepped 2nd-order damped $\mathrm{SO}(3)$ spring with periodic warm-up (`0.00°` loop seam).
- **Damped Look-At / Aim IK (`apply_look_at`)**: Distributes target tracking across `spine → chest → neck → head` with cone clamping.
- **Floor Foot-Grounding (`ground_clip_feet`)**: Clamps feet above `floor_y` and solves smooth 2-bone leg IK contact for stance phases.
- **Quality Diagnostics (`clip_metrics`)**: Reports `max_joint_delta_deg`, `max_joint_vel_deg_s`, `max_pelvis_step_mm`, `loop_seam_rot_deg`, and `max_floor_pen_mm` in `< 1 ms`.

---

## 3. CLI Subcommands (`banana2mesh animate`, `$0`)

```bash
# List all 16 bone masks and 8 C++20 easing/SQUAD modes
banana2mesh animate masks --json

# Masked upper/lower body blend (walk_cycle legs + katana_slash_combo upper body)
banana2mesh animate blend valkyrie.glb walk_cycle katana_slash_combo \
  --mask upper_body --weight 1.0 -o valkyrie_walk_slash.glb --json

# Crossfade-stitch multiple combat clips seamlessly
banana2mesh animate concat valkyrie.glb \
  --clips combat_idle_stance,katana_slash_combo,overhead_cleave \
  --crossfade 0.25 -o valkyrie_combo.glb --json

# Exact sagittal L<->R mirror
banana2mesh animate mirror valkyrie.glb katana_slash_combo \
  -o valkyrie_slash_left.glb --json

# Polish with C++20 Look-At IK, foot grounding, secondary torso spring & zero-phase smoothing
banana2mesh animate polish valkyrie_combo.glb combo_sequence \
  --look-at 0.15,1.55,2.2 --ground-feet --spring-mask torso --smooth-passes 1 \
  -o valkyrie_polished.glb --json

# Quantitative clip smoothness & loop-seam diagnostics
banana2mesh animate metrics valkyrie_polished.glb --json
```

---

## 4. C11 Native ABI (`cpp/core/anim/b2m_anim_capi.h`)

Compiled automatically into `banana2mesh_core.dll` / `libbanana2mesh_core.so` / `.dylib` via `banana2mesh build-cpp`:
- `b2m_anim_eval_fk_batch`
- `b2m_anim_sample_keyframes`
- `b2m_anim_solve_2bone_ik`
- `b2m_anim_solve_look_at`
- `b2m_anim_blend_clips`
- `b2m_anim_additive_clip`
- `b2m_anim_mirror_clip`
- `b2m_anim_smooth_clip`
- `b2m_anim_spring_follow`
- `b2m_anim_ground_feet`
- `b2m_anim_clip_metrics`
- `b2m_anim_last_error`
