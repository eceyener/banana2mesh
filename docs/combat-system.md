# Weapon Auto-Grip, 2-Hand Arm IK & Martial-Arts Combat System (v1.2)

Banana2Mesh v1.2 extends the 40-bone articulated 5-finger skeleton (`b2m.rig`) and C++20 XPBD physics engine (`b2m.physics`) with a complete **$0 CPU Weapon Auto-Grip & Martial-Arts Combat Choreography** stack (`b2m.combat` / `banana2mesh combat`).

---

## 1. Weapon Auto-Grip & Wrist-Aligned Palm Sockets

Any 3D weapon `.glb`/`.obj` — whether sculpted via C++20 CAD or generated with Gemini Nano Banana 3 — can be snapped cleanly into a character's palm and aligned anatomically along the forearm-wrist strike line:

1. **Covariance-PCA Orientation Analysis (`analyze_weapon_mesh`)**: Computes the principal inertia axis of the weapon mesh via covariance eigen-decomposition (`det(R) = +1`), automatically reorienting horizontal, diagonal, or inverted meshes upright onto `+Y` with the guard/tsuba and grip segments located accurately.
2. **8 Weapon Profiles (`WEAPON_PROFILES`)**: Built-in proportion & wrist-angle presets for `katana`, `broadsword`, `greatsword`, `rapier`, `dagger`, `dagger_reverse`, `spear`, and `axe`.
3. **Radius-Calibrated 5-Finger Curl (`compute_fitted_hand_pose`)**: Solves all 10 finger joint angles (`thumb/index/middle/ring/pinky` proximal & distal) as a smooth function of the measured weapon handle radius `grip_radius_m` (`power`, `precision`, `reverse`, `relaxed` styles), wrapping fingers physically around slim rapiers or thick axes without interpenetration.
4. **Wrist-Aligned Socket Frame (`compute_wrist_aligned_socket`)**: Builds an orthonormal right-handed socket frame (`det = +1`) centered in the radius-scaled palm pocket (`R_pocket = grip_radius_m`) with natural **ulnar deviation** (`ulnar_deg`, e.g., `24°` for katana, `48°` for rapier thrusts, `180°` flip for `dagger_reverse`) so the blade flows seamlessly along the forearm strike vector.

---

## 2. Analytic 2-Bone Arm IK (`solve_arm_ik_2bone`)

For two-handed weapons (`katana`, `greatsword`, `spear`), forward kinematics alone leaves the off-hand drifting off the lower hilt during torso twists and overhead raises. `solve_arm_ik_2bone` eliminates hilt drift with a closed-form Law-of-Cosines solver:

- Computes the target wrist origin directly from the lower-hilt palm pocket (`target_wrist = target_palm - R_hand @ pocket_local`).
- Solves the upper-arm and forearm joint angles in a shared planar elbow-hinge frame (guided by a chest-relative pole hint) with smooth `ik_weight` quaternion slerp blending (`0 → 1`) during 1-hand ↔ 2-hand transitions.
- Achieves **`< 0.5 mm`** dual-hand hilt lock precision across stances, overhead cleaves, and multi-hit combos.

---

## 3. 7 Martial-Arts Combat Moves & Luminous Slash Trails

`build_combat_animation(skeleton, move=...)` generates full 41-track glTF 2.0 `AnimationClip`s (`pelvis` translation + 40 joint rotations with continuous quaternion hemisphere alignment, non-linear anticipation/follow-through easing, and impact **hit-stop** frames):

| Move Name | 2-Hand IK | Default Duration | Description |
| :--- | :---: | :---: | :--- |
| `combat_idle_stance` | Yes | `2.0 s` | Chudan-no-kamae breathing combat guard with subtle weight shift |
| `katana_slash_combo` | Yes | `2.8 s` | 3-hit martial combo: diagonal kesa-giri → horizontal gyaku-kesa → finisher with hit-stop |
| `iaido_quickdraw` | Hybrid | `2.2 s` | Low crouched battōjutsu draw → explosive horizontal flash cut → chiburi flourish |
| `overhead_cleave` | Yes | `2.2 s` | Jodan-no-kamae two-hand overhead raise → full-body lunging downward cleave |
| `valkyrie_thrust` | No | `2.0 s` | Deep athletic fencing lunge with wrist-aligned piercing thrust & off-hand counterweight |
| `guard_parry_riposte` | No | `2.2 s` | High overhead blade parry deflection → tight counter-slash riposte |
| `dual_blade_dance` | No | `2.4 s` | Dual-wielding spinning twin-blade X-slash choreography (`hand_r` + `hand_l`) |

### Dynamic Slash-Trail Ribbons (`build_slash_trail_part`)
During live combat simulation (`simulate_combat_sequence(..., slash_trail=True)`), the blade's world `(base, tip)` trajectory is resampled via Catmull-Rom splines into a tapered double-sided crescent ribbon (`alpha_mode="BLEND"`) hugging the outer 38% of the blade edge with a sapphire-to-cyan-gold gradient — automatically gated by tip velocity (`min_speed_m_s`) so trails appear strictly on high-speed slashes.

---

## 4. Python SDK & CLI Quickstart (`$0`)

### Fluent Python SDK
```python
import banana2mesh as b2m

char_scene, rig_profile = b2m.character.build_character(
    b2m.BodyParams.female_anime(), hair="braided_long", outfit="valkyrie_armor", include_cape=True
)
katana = b2m.Scene.load("katana_4k.glb").model

# Equip rigidly in bind pose + embed glTF 2.0 combat animations
scene = (
    b2m.Scene(char_scene)
    .equip_weapon(katana, rig_profile=rig_profile, weapon_type="katana")
    .add_combat_animation("combat_idle_stance")
    .add_combat_animation("katana_slash_combo")
    .add_combat_animation("overhead_cleave")
)
scene.save("valkyrie_combat.glb")

# Or stream live 2-hand IK + C++20 XPBD cloth/hair + glowing slash-trail frames
for frame_idx, frame_scene in enumerate(
    b2m.combat.simulate_combat_sequence(
        char_scene, katana, move="katana_slash_combo", num_frames=48, slash_trail=True
    )
):
    pass
```

### Agent-First CLI (`banana2mesh combat`)
```bash
# List all 7 martial-arts moves and 8 weapon profiles
banana2mesh combat moves --json
banana2mesh combat weapons --json

# Equip a katana with wrist alignment + embed 3 glTF 2.0 combat animations ($0)
banana2mesh combat equip valkyrie.glb katana_4k.glb \
  --weapon-type katana \
  --anim combat_idle_stance,katana_slash_combo,overhead_cleave \
  -o valkyrie_combat.glb --json

# Bake a static 2-hand IK hero pose with sub-mm off-hand hilt lock ($0)
banana2mesh combat equip valkyrie.glb katana_4k.glb \
  --weapon-type katana --pose combat_idle_stance --two-hand-ik \
  -o valkyrie_chudan_2h.glb --json

# Dual-wielding (katana in hand_r + reverse-grip dagger in hand_l)
banana2mesh combat equip valkyrie.glb katana_4k.glb \
  --weapon-type katana --offhand dagger.glb --offhand-type dagger_reverse \
  --anim dual_blade_dance -o valkyrie_dual.glb --json
```
