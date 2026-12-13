# glTF 2.0 Rigging, DQS Posing, Prop Sockets & C++20 XPBD Cloth/Hair Physics (`b2m.rig` & `b2m.physics`)

Banana2Mesh v1.1 extends the zero-dependency C++20 native core (`banana2mesh_core`) with a complete **skeletal rigging, Dual-Quaternion Skinning (DQS), bone-socket prop attachment, and Extended Position Based Dynamics (XPBD) cloth & hair physics engine** — all running at **`$0` API cost on CPU**.

```python
import banana2mesh as b2m

# 1. Build parametric character + procedural CAD sword ($0)
char_model, rig_profile = b2m.character.build_character(
    b2m.BodyParams.female_anime(),
    hair="braided_long",
    outfit="valkyrie_armor",
    separate_head=True,
    include_cape=True,
)
sword = b2m.Mesh(b2m.cad.cylinder(0.015, 0.010, 0.80, segs=20).to_mesh_part(name="blade"))

# 2. Auto-rig 20-bone glTF 2.0 skeleton + embed looping animations
rigged = (
    b2m.Scene(char_model)
    .auto_rig(rig_profile=rig_profile)
    .add_animation("idle_breathe")
    .add_animation("walk_cycle")
)
rigged.save("valkyrie_animated.glb")

# 3. Pose via DQS, drape cloth & hair in wind via C++20 XPBD, and attach prop to hand_r
draped = rigged.simulate_physics(
    rig_profile=rig_profile,
    pose="sword_ready",
    wind=(3.4, 0.35, -1.1),
    steps=60,
    hair_preset="anime_hair",
    cloth_preset="silk_cape",
)
draped.attach_prop(sword, bone_name="hand_r", pose="sword_ready", prop_pivot=(0.0, -0.25, 0.0))
draped.save("valkyrie_sword_wind.glb")
```

---

## 1. Standard 20-Bone Humanoid Skeleton & glTF 2.0 Skinning

`b2m.rig.build_skeleton_from_rig_profile()` constructs a canonical 20-joint humanoid hierarchy directly from `rig_profile.json` (emitted by `b2m.character.build_character()` or `banana2mesh char mannequin`), or infers anatomical joint placements automatically from any humanoid `SceneModel` via `infer_rig_profile_from_scene()`.

### Canonical Bone Hierarchy (`b2m.rig.BONE_NAMES`)

| Index | Bone Name | Parent | Group ID | Role |
| :---: | :--- | :--- | :---: | :--- |
| `0` | `pelvis` | *(root)* | `0` (torso) | Root joint & pelvis pivot |
| `1` | `spine` | `pelvis` | `0` (torso) | Lower spine |
| `2` | `chest` | `spine` | `0` (torso) | Upper torso / ribcage |
| `3` | `neck` | `chest` | `1` (head) | Cervical pivot |
| `4` | `head` | `neck` | `1` (head) | Cranium / face anchor |
| `5–8` | `shoulder_l` → `upper_arm_l` → `forearm_l` → `hand_l` | `chest` | `2` (arm_l) | Left arm & palm socket |
| `9–12` | `shoulder_r` → `upper_arm_r` → `forearm_r` → `hand_r` | `chest` | `3` (arm_r) | Right arm & palm socket |
| `13–15` | `thigh_l` → `shin_l` → `foot_l` | `pelvis` | `4` (leg_l) | Left leg & foot |
| `16–18` | `thigh_r` → `shin_r` → `foot_r` | `pelvis` | `5` (leg_r) | Right leg & foot |
| `19` | `cape_root` | `chest` | `6` (cape) | Rear cape/cloak anchor |

### Native Weight Binding (`b2m_rig_compute_weights`)

Calling `b2m.rig.auto_rig_scene(scene, rig_profile=..., smooth_iters=6)` invokes the C++20 `b2m_rig_compute_weights` C11 ABI on every mesh part:
- **UV-Seam Canonical Welding (`eps = 1e-5 m`)**: Coincident seam vertices share identical bone indices and weights so UV seams never split during animation.
- **Part-Aware Anatomical Affinities**: Maps part names (`body`, `head`, `hair`, `outfit`, `outfit_metal`, `wings`) to anatomical group constraints so hair never binds to shoulders, limbs do not bleed into the torso, and rigid armor clasps track their parent bones cleanly.
- **Normalized 4-Influence Output**: Produces `JOINTS` `(N, 4) uint16` and `WEIGHTS` `(N, 4) float32` summing to `1.0` per vertex after `smooth_iters` canonical Laplacian smoothing passes.

### Spec-Compliant glTF 2.0 Export & Procedural Animations

`save_mesh()` / `Scene.save()` serializes full glTF 2.0 `skins` and `animations` chunks into `.glb` files compatible with **Blender, Unity, Godot, Three.js, and the Khronos glTF Validator**:
- Vertex attributes: `JOINTS_0` (`VEC4`, `UNSIGNED_SHORT`) and `WEIGHTS_0` (`VEC4`, `FLOAT`).
- Column-major `MAT4` `inverseBindMatrices` and animation sampler `input`/`output` accessors omit `bufferView.target` per the glTF 2.0 specification.
- **3 Built-In Seamlessly Looping Animations (`build_animation_clip`)**:
  - `idle_breathe`: gentle breathing, shoulder rise, gaze sway, and subtle cape drift.
  - `hero_turn`: heroic combat stance sway with right-hand weapon guard flourish.
  - `walk_cycle`: bipedal walk cycle with pelvis bob, counter-rotating spine/arms, and knee flexion.

---

## 2. Dual-Quaternion Skinning (DQS) vs. Linear Blend Skinning (LBS) & Hero Poses

`b2m.rig.pose_scene(scene, pose=..., use_dqs=True)` evaluates forward kinematics (`compute_world_bone_matrices`) and deforms every mesh part via the native C++20 `b2m_rig_skin_mesh` C11 ABI:

- **Dual-Quaternion Skinning (`use_dqs=True`, default)**: Blends rigid-body dual quaternions with antipodal sign alignment and renormalizes, eliminating LBS "candy-wrapper" volume collapse at twisted shoulders, forearms, hips, and waist.
- **Linear Blend Skinning (`use_dqs=False` / `--lbs`)**: Fast linear matrix blending when matching legacy game-engine shaders.
- **Transferred Smooth Face Normal Preservation**: On separate `head` parts (and on head-weighted vertices when merged into `body`), `pose_scene` rotates the existing transferred smooth-ellipsoid face normals directly rather than overwriting them with raw geometric face normals, keeping stylized anime/NPR facial lighting clean at every head angle.

### Built-In Hero Pose Presets (`b2m.rig.POSE_PRESETS`)

Coordinate system is right-handed glTF standard: **`+Y` up, `+Z` front, `+X` character left**.

| Pose Name | Description |
| :--- | :--- |
| `bind` | Neutral bind A-pose (identity joint rotations) |
| `hero_idle` | Relaxed contrapposto hero idle stance with slight torso/head turn |
| `sword_ready` | Dynamic combat stance with right arm raised & weapon-ready guard |
| `lantern_hold` | Right arm lifted forward holding a hanging lantern; left arm balanced |
| `valkyrie_hover` | Airborne levitation pose with arched torso, spread arms, and pointed feet |
| `dramatic_turn` | Over-the-shoulder twist with strong pelvis/spine counter-rotation |

You can also pass any custom dictionary mapping bone names to local Euler XYZ degree tuples, e.g. `{"upper_arm_r": (-45.0, 15.0, -10.0), "head": (0.0, -18.0, 0.0)}`.

---

## 3. Bone-Socket Prop Attachment (`prop_pivot` & `world_up_align`)

`b2m.rig.attach_prop_to_bone()` (and `Scene.attach_prop()` / `banana2mesh rig attach`) mounts any CAD weapon, lantern, shield, or `.glb`/`.obj` prop onto any of the 20 humanoid bones using:

```text
M = W_socket @ T(local_offset) @ R_xyz(local_euler_deg) @ S(scale) @ T(-prop_pivot)
```

- **`prop_pivot=(px, py, pz)` (`--pivot`)**: Identifies the prop-local grip point (such as a sword handle center or lantern bail ring) and snaps it cleanly into the bone socket without requiring manual prop re-centering.
- **`world_up_align=True` (`--hang`)**: Computes the bone's posed world grip point (for `hand_l`/`hand_r`, `0.45 * (tail - head)` in palm space) while replacing the socket rotation with world identity so the prop's `+Y` axis stays vertically aligned with gravity — ideal for hanging lanterns, pendants, and chains.
- **Bind vs. Posed Attachment**:
  - When attached in bind pose (`pose=None` or `"bind"`), prop parts automatically receive **100% rigid skinning weights** (`JOINTS[:, 0] = bone_idx`, `WEIGHTS[:, 0] = 1.0`) so the weapon or accessory follows all exported glTF animations and subsequent `pose_scene()` calls.
  - When attached onto an already-posed hero scene (`pose="sword_ready"`), vertices, normals, and tangents are baked directly into the posed world frame.

---

## 4. C++20 XPBD Cloth & Hair Physics (`b2m.physics`)

The native C++20 solver (`XpbdSolver`, exposed via `b2m_xpbd_*` C11 ABI and wrapped by the leak-safe `XpbdClothSolver` context manager) simulates realistic cloth, capes, pleated skirts, ribbons, and stylized hair on CPU with zero external dependencies:

1. **UV-Seam Canonical Welding (`eps = 1e-5 m`)**: Welds duplicate UV-seam vertices into canonical simulation particles before building constraints, then scatters solved positions back to all raw vertices — guaranteeing zero seam tearing on textured meshes.
2. **XPBD Constraint Projection**: Solves distance stretch constraints (`stretch_compliance`), bending constraints across shared triangle edges (`bend_compliance`), and geodesic **Long-Range Attachment (LRA)** tethers anchored to the nearest pinned particle (`tether_stiffness`), preventing over-stretching under strong wind gusts.
3. **Aerodynamic Drag, Turbulence & Floor Plane**: Applies surface-normal aerodynamic wind forces with spatial-temporal turbulence (`wind`, `wind_turbulence`, `drag`), velocity damping, and a hard floor plane (`floor_y = 0.0`).
4. **Anatomical Bind-Space Pin Weights (`compute_pin_weights`)**: Computed in bind space *before* posing so masks remain pose-invariant:
   - **`hair`**: Pins the scalp dome and frontal bangs/upper cheek strands (`1.0`) so wind never blows hair across the eyes or face, while smoothly ramping free (`< 0.5`) along rear braids, ponytails, and lower side-lock tips.
   - **`outfit` / `cape` / `skirt`**: Pins the bodice and shoulder cape clasps (`1.0`) and smoothly releases rear cape panels and lower skirt hems.
5. **17 Posed Tapered Body Collision Capsules (`build_body_capsules`)**: Converts posed bone segments (`pelvis`, `spine`, `chest`, `neck`, `head`, `shoulder_*`, `upper_arm_*`, `forearm_*`, `thigh_*`, `shin_*`, `foot_*`) into world-space tapered capsules (`r0`, `r1`, `extra_margin = 0.012 m`) with Coulomb friction so cloth and hair drape cleanly around arms, torso, and legs without clipping.

### Built-In Material Presets (`b2m.physics.MATERIAL_PRESETS`)

| Preset | `stretch_compliance` | `bend_compliance` | `drag` | `tether_stiffness` | `wind_turbulence` | `damping` | Best For |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `silk_cape` | `1e-5` | `2.5e-3` | `1.60` | `0.00` | `0.90` | `0.035` | Flowing lightweight capes & mantles |
| `heavy_cloak` | `5e-6` | `8.0e-4` | `1.00` | `0.00` | `0.60` | `0.045` | Thick wool/velvet cloaks & coats |
| `pleated_skirt` | `1e-5` | `1.2e-3` | `1.10` | `0.08` | `0.50` | `0.050` | Structured pleated skirts & tunics |
| `anime_hair` | `1e-5` | `3.0e-3` | `1.35` | `0.14` | `0.75` | `0.055` | Stylized braids, ponytails & flowing locks |
| `ribbon` | `2e-5` | `6.0e-3` | `2.20` | `0.02` | `1.20` | `0.025` | Fluttering ribbons, sashes & streamers |
| `leather_strap` | `1e-6` | `2.0e-4` | `0.40` | `0.25` | `0.20` | `0.080` | Stiff belts, straps & armored tassets |

### Single-Shot Draping vs. Animated Physics Sequences

- **`b2m.physics.simulate_scene_physics(...)` / `Scene.simulate_physics(...)`**: Auto-rigs if needed, computes bind-space pin weights, poses via DQS, builds 17 body capsules, runs `steps` XPBD frames, recomputes smooth normals/tangents, and returns `(draped_scene, metrics)` with per-part `max_displacement_m`, `mean_free_displacement_m`, `min_y`, and `has_nan`.
- **`b2m.physics.simulate_scene_sequence(...)`**: Generator yielding frame-accurate `SceneModel` snapshots while keeping native `XpbdClothSolver` instances alive across frames so cloth and hair carry continuous momentum through animations (`idle_breathe`, `hero_turn`, `walk_cycle`) or custom `pose_fn` / `wind_fn` callbacks — ready for turntable videos and wind-gust GIFs.

---

## 5. CLI Quick Reference (`banana2mesh rig` & `banana2mesh physics`)

```bash
# List poses, animations, bones, and XPBD material presets ($0)
banana2mesh rig poses --json
banana2mesh physics presets --json

# Auto-rig a character .glb with 20-bone skinning + looping glTF animations
banana2mesh rig auto valkyrie.glb --rig-profile rig_profile.json \
  --anim idle_breathe,walk_cycle -o valkyrie_rigged.glb --json

# Attach a CAD sword or hanging lantern to a bone socket
banana2mesh rig attach valkyrie_rigged.glb lantern.glb \
  --bone hand_r --pose lantern_hold --pivot 0,0.22,0 --hang -o valkyrie_lantern.glb --json

# Pose + run C++20 XPBD wind cloth/hair simulation + attach a weapon in one command
banana2mesh physics simulate valkyrie.glb --rig-profile rig_profile.json \
  --pose sword_ready --wind 3.4,0.35,-1.1 --steps 75 \
  --hair-preset anime_hair --cloth-preset silk_cape \
  --prop cad_sword.glb --prop-bone hand_r --prop-pivot 0,-0.11,0 --prop-euler 78,0,12 \
  -o valkyrie_sword_wind.glb --json
```

See [`examples/04_rig_and_cloth_physics.py`](../examples/04_rig_and_cloth_physics.py) for a complete runnable `$0` script.
