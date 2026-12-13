# Banana2Mesh v1.4 — Use Gemini Nano Banana to Create 3D Assets

**No GPU. No 3D AI model required.** Build watertight, **UV-textured, tangent-space normal-mapped, 50-bone 3-phalanx rigged, MotionScript (`.b2m.anim`) biomechanically animated, $\mathrm{SO}(3)$ collision-certified & XPBD cloth-simulated** `.glb` and `.obj` 3D assets on any CPU using a standalone **C++20 native core**, **Gemini Nano Banana 3** multi-view synthesis, a **fluent Python SDK**, and an **agent-first CLI**.

<p align="center">
  <img src="assets/showcase_turntable.gif" alt="Banana2Mesh v1.0 — 360° PBR & Clay Normal-Relief Showcase (No GPU, No 3D AI Model)" width="100%" />
</p>

<p align="center">
  <img src="assets/how_it_works_strip.png" alt="How Banana2Mesh Creates a 4K 3D Character for $0.34" width="100%" />
</p>

### Pure Text-to-3D Props (`banana2mesh gen`, Surface Nets C++20)

| Samurai Katana (`ultra-4k`, $0.34) | Katana Dragon Tsuba Closeup (`3.8×` Top/Bottom) | Samurai Kabuto Helmet (`ultra-4k`, $0.34) | Ornate Broadsword (`standard`, $0.15) |
| :---: | :---: | :---: | :---: |
| ![Samurai Katana 4K](assets/samurai_katana_4k_preview.png) | ![Samurai Katana Dragon Tsuba](assets/samurai_katana_4k_tsuba.png) | ![Samurai Kabuto 4K](assets/samurai_kabuto_4k_preview.png) | ![Medieval Sword](assets/medieval_sword_preview.png) |

*(Also includes [Knight Helmet](assets/knight_helmet_preview.png) and [Copper-Ceramic Teapot](assets/teapot_6view_preview.png).)*

---

## New in v1.0: Hybrid CAD, Parametric Character & Guide-to-Asset Studio

Combine **exact C++20 procedural geometry** (`$0`) with **pixel-locked Nano Banana 3 PBR painting** and **direct UV projection** (zero voxelization loss):

| Hybrid 4K Valkyrie (`hybrid character`, $0.34) | Hybrid 4K Face & Armor Closeup (`4view_head`) | C++20 CAD + CSG Lantern (`$0`) | Hybrid CAD → PBR Lantern (`$0.10`) |
| :---: | :---: | :---: | :---: |
| ![Hybrid 4K Valkyrie](assets/hybrid_character_4k_preview.png) | ![Hybrid 4K Valkyrie Face](assets/hybrid_character_4k_face.png) | ![CAD Weapon & CSG Demo](assets/cad_demo_preview.png) | ![Hybrid Guided Asset](assets/hybrid_guided_preview.png) |

*(Pure parametric zero-cost mannequin preview: [Parametric Character Studio](assets/parametric_char_preview.png).)*

- **2-Pass Hybrid Parametric + 4K Nano Banana Character Studio (`banana2mesh hybrid character`, ~$0.34)**: Combines exact C++20 parametric anatomy (`separate_head=True`, 5-finger hands, 12 mm `SpatialBodyGrid` zero-penetration AutoFit, exact `rig_profile.json`) with a pixel-locked **`4view_horiz`** full-body Albedo + Normal pass, a dedicated **`4view_head`** 4K super-resolution portrait pass, zero-fold angle-based UVs (`flipped_uv_tris = 0`), depth + grazing-angle cross-part occluder guards, and transferred smooth-ellipsoid face normals — **3× cheaper than pure-AI 3-part character generation** with zero silhouette or finger distortion. → [Hybrid Guide Workflow](docs/hybrid-guide-workflow.md)

- **Zero-Dep C++20 CAD & 5-Mode CSG Kernel (`b2m.cad` / `banana2mesh cad`)**: Exact primitives (`box`, `sphere`, `cylinder`, `capsule`, `torus`, `extrude`, `revolve`, `sweep`, `blade_profile`, `crystal`, `text`), 5 boolean engines (`auto`, `exact_bsp`, `arrangements`, `dual_contour`, `sdf_blend`), 4 dihedral-angle-aware SDF fillets (`rolling_ball`, `chamfer`, `c2_quintic`, `poly_smin`), space deformers (`twist`, `taper`, `bend`), procedural displacement, and Hermite QEF remeshing — all watertight (`is_closed == True`, `defect_edges == 0`). → [CAD Kernel Guide](docs/cad-kernel.md)
- **Parametric Character Engine & `SpatialBodyGrid` AutoFit (`b2m.character` / `banana2mesh char`)**: 9-slider `BodyParams` (`female_anime`, `male_heroic`, `stylized_chibi`), 8 sculpted hairstyles, 7 layered outfit sets, 5 wing presets, transferred smooth-ellipsoid face normals, exact `rig_profile` JSON joint hierarchy, and universal zero-penetration garment `auto_fit_garment` (`min_clearance_mm`). → [Parametric Character Guide](docs/parametric-character.md)
- **Two-Way Hybrid AI ↔ CAD Bridge (`b2m.hybrid` / `banana2mesh hybrid`)**: Render pixel-registered 4-view/6-view Clay, Normal, Depth & Mask guides from any mesh, condition Nano Banana 3 with zero silhouette drift, and either bake PBR Albedo + Tangent-Space Normals directly onto the mesh's UV atlas (`mode="project"`) or carve 3D relief onto the locked silhouette via Surface Nets (`mode="fuse"`). → [Hybrid Guide Workflow](docs/hybrid-guide-workflow.md)
- **Unified Fluent Python SDK (`import banana2mesh as b2m`)**: Chainable `b2m.Mesh`, `b2m.Scene`, and `b2m.Studio` APIs tying CAD, parametric characters, hybrid projection, and all 19 mesh post-processing operations together. → [Python SDK Guide](docs/python-sdk.md)

```python
import banana2mesh as b2m

# 1. Exact C++20 CAD + Rolling-Ball Fillet ($0)
guard = b2m.cad.box(0.24, 0.025, 0.06, bevel=0.005).smooth_union(
    b2m.cad.cylinder(0.03, 0.025, 0.06, segs=32), radius=0.01, fillet="rolling_ball"
)

# 2. Parametric Character + Zero-Penetration AutoFit ($0)
char_scene, rig = b2m.character.build_character(
    b2m.BodyParams.female_anime(), hair="high_ponytail", outfit="valkyrie_armor", wings="feathered_angel"
)

# 3. Pixel-Locked Hybrid Guide Rendering + AI Painting (dry_run=True previews at $0)
scene = b2m.Scene(char_scene)
guides = scene.render_guides("output/guides", layout="6view", tile_res=512)
plan = scene.paint_with_ai("ivory and rose-gold valkyrie plate", "output/valkyrie_pbr", mode="project", dry_run=True)
```

> **Documentation & Runnable Examples:** Browse the full [v1.4 Documentation](docs/index.md) ([Python SDK](docs/python-sdk.md), [CAD Kernel](docs/cad-kernel.md), [Parametric Character](docs/parametric-character.md), [Rigging & XPBD Physics](docs/rig-and-physics.md), [Weapon Auto-Grip & Combat](docs/combat-system.md), [MotionScript `.b2m.anim` Engine](docs/motionscript-dsl.md), [AI Keyframe Motion & Anti-Penetration](docs/ai-keyframe-motion.md), [Hybrid Workflow](docs/hybrid-guide-workflow.md), [Mesh Toolkit](docs/mesh-toolkit.md), [CLI Reference](docs/cli-reference.md)) and run the zero-cost scripts in [`examples/`](examples/):
> - [`examples/01_cad_weapon_assembly.py`](examples/01_cad_weapon_assembly.py)
> - [`examples/02_parametric_character_studio.py`](examples/02_parametric_character_studio.py)
> - [`examples/03_hybrid_guide_and_polish.py`](examples/03_hybrid_guide_and_polish.py)
> - [`examples/04_rig_and_cloth_physics.py`](examples/04_rig_and_cloth_physics.py)
> - [`examples/05_combat_choreography.py`](examples/05_combat_choreography.py)
> - [`examples/06_motionscript_studio.py`](examples/06_motionscript_studio.py)

---

## New in v1.4: Declarative MotionScript (`.b2m.anim`), Compile-Time $\mathrm{SO}(3)$ Collision & Skinned Grip Engine

Author — or let Gemini author in a closed validation loop (`banana2mesh anim ai-author`) — **continuous, seconds-based biomechanical animation scripts (`.b2m.anim`)** with **0.00 mm foot-skate**, **multi-layer $\mathrm{SO}(3)$ self & weapon collision certification**, **19-station skinned finger-wrap (`≤ 0.25 mm`)**, **viscoelastic recoil**, and **unlagged unilateral femur skirt clearance** — **100% on CPU at `$0`**:

<p align="center">
  <img src="assets/motionscript_showcase.gif" alt="Banana2Mesh v1.4 — Live MotionScript (.b2m.anim) Katana 3-Hit Kata & High Side Kick with 0.00mm Foot-Skate, SO(3) Clearance & Unlagged Skirt Flare" width="100%" />
</p>

<p align="center">
  <img src="assets/motionscript_6panel_sheet.png" alt="Banana2Mesh v1.4 — 6-Phase MotionScript Showcase (Katana Kata + High Side Kick + Deep 3-Point Crouch)" width="100%" />
</p>

- **Continuous Seconds-Based MotionScript DSL (`b2m.anim` / `.b2m.anim`)**: Recursive-descent parser & fluent `ClipBuilder` with $C^2$ quintic easing ($u^3(u(6u-15)+10)$), additive semantic prefix layering, `pre_roll` equilibrium, 5 compile-time macros (`stance.guard`, `strike.punch`, `strike.slash`, `strike.kick`, `loco.step`) with pre-quaternion L/R mirroring, `pose { bone(...) }` blocks, and a 4× sub-stepped Adaptive **One-Euro Quaternion SLERP Filter**.
- **Zero Foot-Skate Analytical Locomotion (`FootLockLocomotion`)**: Persistent world foot anchors + heading-sharing Law-of-Cosines 2-bone leg IK ($\Delta L \equiv 0$) + $45^\circ$ bind-relative ankle cone clamp (`0.00 mm` locked foot drift).
- **Multi-Layer Compile-Time $\mathrm{SO}(3)$ Collision & 48-Bit Certificates (`PoseCollisionPipeline`)**:
  - **C++20 Tapered Torso Superellipsoid Implicit SDF (`b2m_anim_eval_torso_sdf`)** with $C^1$ spatial anticipation margin + Hildreth Dual QP on $\mathrm{SO}(3)$.
  - **Rigid-Hand Sphere-vs-Capsule + 2-Link Rotation Lift** (whole 15-bone hand translates rigidly, zero finger shear) + **Weapon-vs-Body $\mathrm{SO}(3)$ Active-Set Clearance Solver** (right-Jacobian transpose of $\exp(x)$ + 1/2/3-plane fallback + warm-start branch anchor).
  - Supports `strict`, `auto`, and `flex` modes, scoped `allow_contact` windows, **48-bit Smallest-Three quaternion packing (`0.002°` mean error)**, and $O(1)$ Top-8 clearance certificates.
- **19-Station Variable-Radius Skinned Finger-Wrap & Unlagged Skirt Proxy (`HandGraspSolver` & `GarmentClearanceProxy`)**: Extracts axial handle radii $R(y)$ from any weapon mesh, wraps all 15 3-phalanx finger bones with 3-pass skinned vertex refinement (`≤ 0.25 mm`), integrates 8-substep viscoelastic impact recoil, and drives unlagged unilateral femur skirt flare + phase-lagged cape velocity drag into C++20 XPBD.
- **Closed-Loop AI MotionScript Authoring (`banana2mesh anim ai-author`)**: Translates text prompts (or Nano Banana 3 visual reference sheets) directly into validated `.b2m.anim` scripts with automatic `parse → validate → repair` feedback (`~$0.002`). → [MotionScript `.b2m.anim` Engine Guide](docs/motionscript-dsl.md)

```bash
# Validate foot-lock, SO(3) self+weapon collision & skinned grip ($0)
uv run banana2mesh anim validate examples/animations/katana_three_hit_kata.b2m.anim \
  --rig valkyrie.glb --weapon katana_4k.glb --json

# Bake a MotionScript directly into a 50-bone glTF 2.0 character .glb ($0)
uv run banana2mesh anim bake valkyrie.glb examples/animations/valkyrie_roundhouse_kick.b2m.anim \
  -o valkyrie_kick.glb --json

# Closed-loop AI MotionScript authoring from text or a Nano Banana 3 reference sheet (~$0.002)
uv run banana2mesh anim ai-author "valkyrie high side kick and superhero 3-point crouch landing" \
  --character valkyrie.glb -o kick_ai.b2m.anim --json
```

---

## New in v1.3: Nano Banana 3 Master Keyframe → 3D Animation, 50-Bone Sculpted Hands & Dynamic Anti-Penetration

Generate **arbitrary 3D skeletal animations directly from Gemini Nano Banana 3 Master Keyframe Sheets** (~`$0.05`/motion, **zero GPU, zero 3D pose neural weights**), paired with **fine-art sculpted 50-bone 3-phalanx hands** and a **C++20 posed garment & weapon anti-penetration solver**:

<p align="center">
  <img src="assets/ai_keyframe_motion_showcase.gif" alt="Banana2Mesh v1.3 — Nano Banana 3 Master Keyframe Sheet to Live 50-Bone 3D IK + XPBD + Anti-Penetration Animation" width="100%" />
</p>

<p align="center">
  <img src="assets/ai_keyframe_motion_comparison.png" alt="Side-by-Side: Gemini Nano Banana 3 2D Master Keyframe Sheet vs Fitted 50-Bone 3D IK Valkyrie" width="100%" />
</p>

<p align="center">
  <img src="assets/sculpted_hand_50bone_closeup.png" alt="Banana2Mesh v1.3 — 50-Bone 3-Phalanx Sculpted Hands with Interdigital Webbing, Purlicue Thumb Web, Knuckles & Nails" width="100%" />
</p>

- **Nano Banana 3 Master Keyframe → 3D Animation (`b2m.motion` / `banana2mesh motion`)**: Renders a character front reference, generates a `2×2` or `3×2` identity-locked Nano Banana 3 Master Keyframe Sheet (or optional `--dual-view` Front+Side depth pair), extracts 17 anatomical landmarks via Gemini Flash Vision (`~$0.001`), fits the exact **50-bone skeleton** via foreshortening depth recovery + closed-form 2-bone analytical limb IK + foot-ground lock, and compiles a $C^1$-smooth **Shoemake Squad cubic quaternion spline** glTF 2.0 `AnimationClip`.
- **Fine-Art Sculpted 50-Bone 3-Phalanx Hands (`b2m_char_core.cpp` + `b2m.rig`)**: Upgraded from 40 to **50 bones** (`20 body + 30 finger`: `prox` MCP, `mid` PIP, `dist` DIP per finger) with fuller knuckle arches (zero MCP socket gaps at `90°` flexion), **interdigital web saddles**, sculpted **Thumb–Index purlicue web**, dorsal metacarpal tendons, palmar flexion creases, and raised oval **fingernail plates**.
- **Dynamic C++20 Posed Garment & Weapon Anti-Penetration (`b2m_phys_resolve_penetration`)**: UV-seam-safe capsule projection + 2-ring tangential Laplacian halo relaxation against 19 tight anatomical body/hand capsules + live posed weapon blade/hilt capsules (`build_weapon_capsules`) — preventing thigh-through-skirt, wrist-through-bracer, and blade-through-cape clipping across extreme kicks, lunges, and crouch landings. → [AI Keyframe Motion & Anti-Penetration Guide](docs/ai-keyframe-motion.md)

```bash
# Preview prompt & cost ($0 dry-run), or generate a live Nano Banana 3 Master Keyframe -> 3D Animation (~$0.05)
uv run banana2mesh motion keyframe-anim valkyrie.glb "spinning valkyrie high roundhouse kick" \
  --out-dir ./output/kick --frames 6 --preset standard -o ./output/kick/valkyrie_kick.glb --json

# Offline $0 50-bone IK + Squad spline fit from extracted/authored landmark JSON
uv run banana2mesh motion fit valkyrie.glb --landmarks ./output/kick/extracted_landmarks.json \
  --duration 2.6 --fps 24 -o ./output/kick/valkyrie_kick.glb --json
```

---

## New in v1.2: Weapon Auto-Grip, 2-Hand Arm IK & Martial-Arts Combat System

Snap any 3D weapon cleanly into a character's palm, align the blade anatomically along the wrist strike line, lock the off-hand onto two-handed hilts with **sub-millimeter analytic 2-bone Arm IK (`< 0.5 mm`)**, and drive **7 martial-arts glTF 2.0 combat animations** with **hit-stop**, **luminous translucent slash-trail arcs**, and live **C++20 XPBD cloth & hair physics** — **100% on CPU at `$0`**:

<p align="center">
  <img src="assets/combat_combo_showcase.gif" alt="Banana2Mesh v1.2 — 2-Hand Arm IK Katana Slash Combo & Overhead Cleave with Glowing Slash Trails & XPBD Cloth/Hair" width="100%" />
</p>

| 2-Hand Chudan-no-Kamae Grip Closeup (`0.0001 mm` IK Lock) | 6 Martial-Arts Moves (`Chudan`, `Jodan`, `Kesa-Giri`, `Iaido`, `Thrust`, `Parry`) |
| :---: | :---: |
| ![2-Hand Arm IK Katana Grip Closeup](assets/combat_twohand_closeup.png) | ![6-Move Martial-Arts Combat Showcase](assets/combat_moves_6panel.png) |

- **PCA Weapon Auto-Grip & Wrist-Aligned Palm Sockets (`b2m.combat` / `banana2mesh combat`)**: Automatically reorients sideways or inverted weapon meshes via covariance-PCA (`det = +1`), wraps all 10 articulated finger joints around the exact measured handle radius (`compute_fitted_hand_pose`), and aligns the blade along the wrist's natural ulnar deviation across **8 weapon profiles** (`katana`, `broadsword`, `greatsword`, `rapier`, `dagger`, `dagger_reverse`, `spear`, `axe`).
- **Analytic 2-Bone Arm IK (`solve_arm_ik_2bone`)**: Closed-form Law-of-Cosines arm IK solves directly for the lower-hilt palm pocket with planar elbow-hinge frames and smooth `ik_weight` slerp blending between 1-hand and 2-hand strikes (`0.0001 mm` lock error in static stances, `0.12 mm` mean error across live 3-hit combos).
- **7 Martial-Arts Combat Moves & Luminous Slash Trails (`build_combat_animation` / `simulate_combat_sequence`)**: Export 41-track glTF 2.0 combat clips (`combat_idle_stance`, `katana_slash_combo`, `iaido_quickdraw`, `overhead_cleave`, `valkyrie_thrust`, `guard_parry_riposte`, `dual_blade_dance`) with anticipation/follow-through easing, impact hit-stop frames, velocity-gated Catmull-Rom translucent slash ribbons (`alpha_mode="BLEND"`), and dual-wielding (`--offhand`). → [Weapon Auto-Grip & Combat System Guide](docs/combat-system.md)

```bash
# Auto-align katana into palm + embed 4 glTF 2.0 martial-arts combat clips with 2-hand IK ($0)
uv run banana2mesh combat equip valkyrie.glb katana_4k.glb \
  --weapon-type katana \
  --anim combat_idle_stance,katana_slash_combo,overhead_cleave,iaido_quickdraw \
  -o valkyrie_combat.glb --json

# Bake a static 2-hand Chudan guard stance with sub-mm off-hand hilt lock ($0)
uv run banana2mesh combat equip valkyrie.glb katana_4k.glb \
  --weapon-type katana --pose combat_idle_stance --two-hand-ik \
  -o valkyrie_chudan_2h.glb --json
```

---

## New in v1.1: glTF 2.0 Rigging, Prop Sockets & C++20 XPBD Cloth/Hair Physics

Bring any parametric or Hybrid 4K character to life at **`$0` on CPU** with automatic **40-bone articulated 5-finger glTF 2.0 skinning & animations**, **Dual-Quaternion Skinning (DQS)** hero posing, **anatomical palm-grip sockets (`palm_blade` / `palm_ring`)**, and a zero-dependency **C++20 XPBD cloth & hair physics solver** with 17 posed body collision capsules:

<p align="center">
  <img src="assets/physics_wind_showcase.gif" alt="Banana2Mesh v1.1 — Animated 40-Bone Sword Flourish & C++20 XPBD Wind Cloth/Hair Showcase" width="100%" />
</p>

| `sword_ready` + Refined 1.43 m Katana (`$0`) | 6.2× Articulated 5-Finger `sword_grip` Closeup | `lantern_hold` + `palm_ring` Socket (`$0`) |
| :---: | :---: | :---: |
| ![Rig & Physics Sword Showcase](assets/rig_physics_sword_preview.png) | ![Articulated 5-Finger Katana Grip](assets/rig_hand_grip_closeup.png) | ![Rig & Physics Lantern Showcase](assets/rig_physics_lantern_preview.png) |

- **40-Bone Articulated 5-Finger glTF 2.0 Auto-Rigging & 5 Looping Animations (`b2m.rig` / `banana2mesh rig auto`)**: Computes UV-seam-welded 4-influence skinning weights (`JOINTS_0` / `WEIGHTS_0`) in C++20 with strict arm-vs-leg and per-finger isolation (zero cross-finger or thigh bleed), **8 hand pose presets** (`open`, `relaxed`, `sword_grip`, `lantern_grip`, `fist`, `point`, `peace`, `spell_cast`), and **5 looping glTF 2.0 animations** (`idle_breathe`, `hero_turn`, `walk_cycle`, `sword_flourish`, `hand_gesture`) ready for Blender, Unity, Godot, and Three.js.
- **Dual-Quaternion Skinning (DQS) & 6 Hero Poses**: Deforms joints cleanly without LBS candy-wrapper collapse across `bind`, `hero_idle`, `sword_ready`, `lantern_hold`, `valkyrie_hover`, and `dramatic_turn` (with `--hand-l` / `--hand-r` overrides), while preserving transferred smooth-ellipsoid face normals on `head`.
- **Anatomical Palm Sockets & Sword Proportion Refiner (`attach_prop_to_bone` / `--prop-socket` / `--refine-sword`)**: Lock any katana/blade directly inside the curled 5-finger palm pocket (`palm_blade`) or hang lanterns gravity-aligned from the hooked fingers (`palm_ring`), with automatic `refine_sword_proportions()` slimming the tsuka grip and extending curved blades to heroic proportions while preserving 100% of 4K UVs and normal maps.
- **C++20 XPBD Cloth & Hair Physics (`b2m.physics` / `banana2mesh physics simulate`)**: Extended Position Based Dynamics with UV-seam canonical welding, stretch/bend/geodesic-LRA tether constraints, turbulent aerodynamic wind, anatomical bind-space pinning (scalp/bangs, cape collar, bodice), 17 posed tapered body collision capsules, and 6 material presets (`silk_cape`, `heavy_cloak`, `pleated_skirt`, `anime_hair`, `ribbon`, `leather_strap`). → [Rigging & XPBD Physics Guide](docs/rig-and-physics.md)

```bash
# Auto-rig with 40 bones (incl. 5-finger hands) + 5 looping glTF 2.0 animations ($0)
uv run banana2mesh rig auto valkyrie.glb --anim idle_breathe,walk_cycle,sword_flourish,hand_gesture -o valkyrie_rigged.glb --json

# Pose into sword_ready + refine katana grip/blade + lock to palm_blade + C++20 XPBD wind ($0)
uv run banana2mesh physics simulate valkyrie.glb --pose sword_ready --wind 3.6,0.35,-1.2 --steps 80 \
  --prop katana_4k.glb --prop-bone hand_r --prop-socket palm_blade --refine-sword --blade-length 1.12 \
  -o valkyrie_sword_wind.glb --json
```

---

## Quickstart (3 Steps)

### 1. Install & Build the C++20 Engine + Native Core Library
```bash
git clone https://github.com/eceyener/banana2mesh.git
cd banana2mesh
uv sync
uv run banana2mesh build-cpp
```
This compiles both `cpp/banana2mesh` (Surface Nets reconstructor) and `cpp/banana2mesh_core` (CAD/CSG + Parametric Character C11 shared library).

### 2. Save Your Gemini API Key (Stored in OS Keyring — Optional for `$0` CAD/Character Modes)
```bash
uv run banana2mesh auth set gemini
```
*(Or set `GEMINI_API_KEY` as an environment variable. You can also use `--provider openrouter` with `banana2mesh auth set openrouter`.)*

### 3. Create a 3D Asset
```bash
# Pure Text-to-3D via Nano Banana 3 + C++20 Surface Nets
uv run banana2mesh gen "a stylized medieval knight steel helmet with bronze trim"

# Or $0 Procedural CAD / Parametric Character / 2-Pass Hybrid 4K Character
uv run banana2mesh char mannequin --preset female_anime --hair high_ponytail --outfit valkyrie_armor -o valkyrie.glb --json
uv run banana2mesh hybrid character "stylized anime Celestial Valkyrie knight girl with sapphire eyes and ivory-gold armor" \
  --preset female_anime --hair braided_long --outfit valkyrie_armor --crown --quality ultra-4k --out ./output/valkyrie_4k --dry-run --json
```

In ~45–60 seconds (or `<1s` for CAD/parametric modes) you get `asset.glb` (ready for Blender, Unity, Godot, Three.js, Windows 3D Viewer) and `asset.obj`.

---

## Budget & Quality Presets

Pick how much you want to spend per AI-generated 3D asset (all presets keep spatial thinking enabled; CAD, parametric character, AutoFit, guides, UV projection, and `mesh` post-processing are always `$0`):

| Preset | Resolution | Thinking | Views | API Calls | Est. Cost | Best For |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`draft`** | `1K` | `medium` | 4-view (`2×2`) | 1 | **~$0.034** | Fast silhouette blocking |
| **`standard`** *(default)* | `2K` | `medium` | 6-view (`3×2`) | 3 | **~$0.15** | Everyday game props & hero assets |
| **`ultra-4k`** | `4K` | `high` | 6-view (`3×2`) | 3 | **~$0.34** | High-detail props & crisp relief |
| **`ultra-8k`** | `8K` | `high` | 6-view (`3×2`) | 3 | **~$1.02** | Maximum 8K studio detail |

```bash
# Preview cost & prompts before spending anything ($0)
uv run banana2mesh gen "a glowing fantasy lantern" --preset standard --dry-run --json

# Re-carve an existing asset with different voxel resolution or depth carving ($0, ~1s)
uv run banana2mesh reconstruct --albedo output/knight_helmet/albedo.png \
  --normal output/knight_helmet/normal.png \
  --depth output/knight_helmet/depth.png \
  --out output/knight_helmet/asset --grid 256 --depth-carve 0.35 --json
```

---

## Modular 3-Part AI Character Mode (`gen-character`)

Build stylized AI characters without hair or clothing occlusion by generating separate **`base`**, **`hair`**, and **`outfit`** meshes via chroma-key mannequin alignment, baking per-part **2K/3K UV albedo + tangent-space normal maps**, and merging them into a single multi-node `.glb`:

| Astral Knight (`ultra-4k`, $1.02) | Shrine Swordmaiden (`ultra-4k`, $1.02) | 5-Finger Glove Detail (`ultra-4k` Textured + Clay) | Adventurer Girl (`standard`, $0.45) |
| :---: | :---: | :---: | :---: |
| ![4K Astral Knight](assets/anime_valkyrie_4k_preview.png) | ![4K Shrine Swordmaiden](assets/anime_swordmaiden_4k_preview.png) | ![4K 5-Finger Hand Detail](assets/anime_swordmaiden_4k_hand.png) | ![2K Adventurer Girl](assets/anime_character_3part_preview.png) |

```bash
uv run banana2mesh gen-character "stylized anime RPG adventurer girl" --preset standard
# Or 4K hero character with high spatial thinking + 3K baked UV albedo & normal maps:
uv run banana2mesh gen-character "stylized anime astral knight girl" --preset ultra-4k
```
Each part is reconstructed independently (~3× preset cost) as named glTF nodes (`base`, `hair`, `outfit`) with dedicated PBR materials you can toggle on/off in Banana2Mesh Studio, Blender, Unity, or Godot — or auto-fit onto any parametric body via `banana2mesh char autofit`.

---

## Agent-First 3D Post-Processing Toolkit (`banana2mesh mesh`)

19 CPU-only subcommands to inspect, render, clean, sculpt, retopologize, unwrap/rebake UVs, and repair `.glb` / `.obj` assets directly from the CLI or Python SDK with full `--json` contracts and UV-seam-safe canonical geometry ([full reference](docs/mesh-toolkit.md)):

| Command | What It Does |
| :--- | :--- |
| `mesh inspect` | Topology health (watertightness, non-manifold, connected islands, micro-folds >165°), bbox, materials, and repair hints |
| `mesh render` | CPU PBR / Clay / World-Normals / Wireframe sheets (`turntable`, `ortho6`, `diagnostic`, `closeup`) + **`--annotate` 3D world-coordinate rulers** |
| `mesh probe` | Exact nearest-point, Möller–Trumbore raycast hit, and axis cross-section slice measurements |
| `mesh clean` | Strip floating debris islands, degenerate/duplicate tris, micro-folds (`--fix-folds`), UV-safe weld |
| `mesh smooth` | Volume-preserving Taubin/Laplacian smoothing with `--preserve-creases` and 3D region/falloff masks |
| `mesh sculpt` | 7 UV-seam-safe local brushes (`push`, `pull`, `move`, `flatten`, `pinch`, `sharpen`, `crease` along `--line`/`--sphere`/`--box`) |
| `mesh symmetry` / `clip` / `fill-holes` | Bilateral symmetry enforcement, 3D region clipping, and closed boundary-loop capping |
| `mesh decimate` | UV-seam-locked Garland-Heckbert QEM polygon reduction with topological link-condition & flip guard |
| `mesh retopo` | Curvature-aligned **Quad Retopology** (quad-dominant or **100% `--all-quad`** with shrinkwrap + native quad `.obj` export) |
| `mesh uv` | `inspect`, angle-based `unwrap`, and `repack` with **world-space-consistent PBR Albedo + Tangent-Space Normal rebaking** |
| `mesh texture` / `material` | PBR metallic/roughness tuning, PNG export/swap, normal-strength scaling, and **3D-region harmonic UV texture inpainting** |
| `mesh split` / `merge` / `convert` / `pipeline` | Multi-part GLB split/merge, GLB↔OBJ conversion, and single-pass JSON recipe batching |

---

## Antigravity UI Plugin (No Browser Needed)

Banana2Mesh ships as a native **Antigravity Sidecar UI + Skill plugin** (`plugin.json` + `sidecars/banana2mesh_studio/` + `skills/banana2mesh/SKILL.md`) — zero MCP server required.

Copy the plugin files into `~/.gemini/config/plugins/banana2mesh` (on Windows, use a real directory copy rather than an NTFS junction so Antigravity's directory scanner discovers it):
```powershell
# Windows
Copy-Item -Recurse "C:\path\to\banana2mesh" "$env:USERPROFILE\.gemini\config\plugins\banana2mesh"
```
```bash
# macOS / Linux
cp -r /path/to/banana2mesh ~/.gemini/config/plugins/banana2mesh
```

Then open **Banana2Mesh Studio** directly in Antigravity's side pane (`sidecar://banana2mesh/banana2mesh_studio/ui.html`) to orbit `.glb` models in Three.js, generate new assets, and tweak `$0` C++ re-carving sliders without leaving your IDE.

*(Prefer a standalone browser UI? Run `uv run banana2mesh serve --port 8765`.)*

---

## Install via AI Agent (Automated Setup Instructions)

> **For Users:** Paste `https://github.com/eceyener/banana2mesh` to your AI coding agent (Antigravity, Claude Code, Codex, Cursor) and say: *"Install and set up banana2mesh for me."*

**For AI Agents executing installation:**
1. **Clone & install Python dependencies (isolated `.venv`):**
   ```bash
   git clone https://github.com/eceyener/banana2mesh.git
   cd banana2mesh
   uv sync
   ```
2. **Build the native C++20 Surface Nets binary & Core library (CAD + Character):**
   ```bash
   uv run banana2mesh build-cpp
   ```
   Verify `cpp/banana2mesh.exe` + `cpp/banana2mesh_core.dll` (Windows) or `cpp/banana2mesh` + `cpp/libbanana2mesh_core.so`/`.dylib` (Linux/macOS) exist, and run `uv run python -m unittest discover -s tests -v`.
3. **Install the Antigravity UI Sidecar + Skill plugin (if `~/.gemini/config/plugins/` exists):**
   - Create a **real directory** at `~/.gemini/config/plugins/banana2mesh/` (**do NOT use a Windows NTFS junction `mklink /J`**, as Antigravity's plugin scanner skips reparse points).
   - Copy `plugin.json`, `skills/banana2mesh/SKILL.md`, `rules/AGENTS.md`, `sidecars/banana2mesh_studio/sidecar.json`, and `sidecars/banana2mesh_studio/run.py` into `~/.gemini/config/plugins/banana2mesh/`.
   - In the installed `sidecars/banana2mesh_studio/run.py`, set `REPO_ROOT` to the absolute path of the cloned `banana2mesh` repository (or set `BANANA2MESH_REPO`). `run.py` automatically re-execs under `.venv`'s Python interpreter.
4. **Verify credentials (never ask the user to paste raw API keys in chat):**
   ```bash
   uv run banana2mesh auth status --json
   ```
   If no provider is configured, instruct the user to run `uv run banana2mesh auth set gemini` (or `openrouter`) in their terminal to store the key securely in their OS Keyring.
5. **Confirm setup & open Studio:**
   - Run a zero-cost dry run: `uv run banana2mesh gen "a stylized bronze lantern" --preset standard --dry-run --json`
   - In Antigravity, present `[banana2mesh](customization://banana2mesh)` (toggle off/on once if newly added) and `[Banana2Mesh Studio](sidecar://banana2mesh/banana2mesh_studio/ui.html)` so the user can open the 3D side pane immediately.

---

## Provider Adapters

| Provider | Description |
| :--- | :--- |
| `gemini` *(default)* | Official `google-genai` SDK (`gemini-nano-banana-3`, native RGBA alpha) |
| `openrouter` | OpenRouter API (`OPENROUTER_IMAGE_MODEL` or `--model`) |
| `local` | Offline `$0` mode using your own 2×2 or 3×2 PNG sheets |
| `omni-toolkit` | Optional local adapter when `OMNI_MEDIA_ROOT` is set |

---

## Testing

Run the full automated `unittest` suite (CAD kernel, 5-mode CSG, 4 fillets, parametric character + AutoFit, hybrid guides & UV projection, mesh toolkit, and CLI `--json` contracts — zero API calls):

```bash
uv run python -m unittest discover -s tests -v
```

---

## What Works Best & Current Limitations (v1.0)

- **Great at:** Exact procedural CAD weapons/props/hardware with 5-mode CSG and dihedral fillets, articulated parametric characters with zero-penetration garment AutoFit & `rig_profile` JSON, pixel-locked hybrid AI PBR painting (`mode="project"`) and relief carving (`mode="fuse"`), standalone Text-to-3D props/helmets/weapons, modular 3-part AI characters, 100% all-quad retopology, and clean angle-based UV rebaking.
- **Current limitations:** Transparent refractive glass, very thin wispy hair/fur in pure text-to-3D mode, and deeply occluded internal cavities not observable from the 6 orthographic views (for hollow mechanical assemblies, model the exact shell with `b2m.cad` and paint it via `hybrid paint --mode project`).

## License

MIT — see [LICENSE](LICENSE).
