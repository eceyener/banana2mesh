# Unified CLI Reference (`banana2mesh`)

Every Banana2Mesh CLI command follows a strict **agent-first `--json` contract**:
- On success (`exit 0`): stdout emits a single valid JSON object containing `"ok": true` plus structured paths, stats, and diagnostics (all progress chatter is suppressed or routed to stderr).
- On error (`exit 1`, or `130` on interrupt): stdout emits `{"ok": false, "error": "..."}`.

Check installed version:
```bash
banana2mesh --version   # banana2mesh 1.4.0
```

---

## Top-Level Command Groups

| Command | Cost | Summary |
| :--- | :---: | :--- |
| `gen` | API / `$0` dry-run | Text-to-3D (or `--guide-mesh` hybrid guided) generation |
| `gen-character` | API (~3× preset) | Modular multi-part AI character (`base`, `hair`, `outfit`) |
| `reconstruct` | `$0` | Direct C++20 Surface Nets reconstruction from local PNG sheets |
| `cad` | `$0` | Native C++20 procedural CAD primitives, 5-mode CSG booleans, deformers, QEF remesh |
| `char` | `$0` | Native C++20 parametric character, `rig_profile`, transferred face normals, `SpatialBodyGrid` AutoFit |
| `hybrid` | `$0` / API | Orthographic guide rendering, direct UV projection, and end-to-end guided painting/fusion |
| `rig` | `$0` | 50-bone 3-phalanx articulated 5-finger glTF 2.0 auto-rigging, DQS posing, looping animations & palm-socket prop attachment |
| `physics` | `$0` | C++20 XPBD cloth, cape, skirt & hair physics simulation + posed garment/weapon anti-penetration |
| `combat` | `$0` | Weapon PCA auto-grip, wrist-aligned palm sockets, analytic 2-bone Arm IK & 7 martial-arts glTF 2.0 combos |
| `motion` | `$0` / ~$0.05 | Nano Banana 3 Master Keyframe sheets (or offline landmark JSON) → 50-bone 3D IK + Squad spline glTF 2.0 animations |
| `anim` | `$0` / ~$0.002 | Declarative MotionScript (`.b2m.anim`) DSL, $\mathrm{SO}(3)$ collision validator, glTF 2.0 baker & closed-loop AI script author |
| `mesh` | `$0` | 19-subcommand CPU inspection, rendering, sculpting, retopo, UV, and texture toolkit |
| `presets` | `$0` | List budget/quality presets (`draft`, `standard`, `ultra-4k`, `ultra-8k`) |
| `auth` | `$0` | Manage API keys securely in the OS keyring (`set`, `status`, `delete`) |
| `serve` | `$0` | Launch local Banana2Mesh Studio 3D web UI (`http://127.0.0.1:8765`) |
| `build-cpp` | `$0` | Compile both `banana2mesh` (Surface Nets) and `banana2mesh_core` (CAD + Character DLL/SO) |

---

## 1. AI Generation & Offline Reconstruction

```bash
# Preview prompts & cost ($0)
banana2mesh gen "stylized bronze crystal lantern" --preset standard --dry-run --json

# Full Text-to-3D generation
banana2mesh gen "stylized bronze crystal lantern" \
  --preset standard --provider gemini --out ./output/lantern --json

# Hybrid guide-conditioned generation via `gen`
banana2mesh gen "damascus steel katana with gold dragon tsuba" \
  --guide-mesh ./sword_cad.glb --hybrid-mode project --tex-size 2048 \
  --preset standard --out ./output/katana_hybrid --json

# Modular 3-part AI character
banana2mesh gen-character "stylized anime astral knight girl" \
  --preset ultra-4k --parts base,hair,outfit --skip-views top,bottom \
  --out ./output/astral_knight --json

# Offline C++20 Surface Nets reconstruction ($0)
banana2mesh reconstruct \
  --albedo ./albedo.png --normal ./normal.png --depth ./depth.png \
  --out ./output/recarved --grid 256 --depth-carve 0.35 --layout auto --tex-size 2048 --json
```

---

## 2. Procedural CAD & CSG (`banana2mesh cad`)

```bash
# Primitives
banana2mesh cad box --sx 0.8 --sy 0.4 --sz 0.4 --bevel 0.03 -o box.glb --json
banana2mesh cad sphere --radius 0.5 --segs 32 --rings 16 -o sphere.glb --json
banana2mesh cad cylinder --r-bot 0.3 --r-top 0.2 --height 1.0 --segs 32 -o cyl.glb --json
banana2mesh cad capsule --radius 0.2 --height 1.0 -o cap.glb --json
banana2mesh cad torus --major-r 0.5 --minor-r 0.14 -o torus.glb --json
banana2mesh cad crystal --radius 0.5 --seed 42 --planes 14 -o crystal.glb --json
banana2mesh cad text "FORGE" --height 0.25 --depth 0.05 --stroke 0.03 -o label.glb --json

# 5-Mode CSG Boolean & Dihedral SDF Fillets
banana2mesh cad boolean box.glb sphere.glb \
  --op difference --method exact_bsp -o cut.glb --json

banana2mesh cad boolean box.glb sphere.glb \
  --op union --method sdf_blend --resolution 64 --blend-radius 0.05 --fillet rolling_ball \
  -o filleted.glb --json

# Analytic Deformers & Hermite QEF Dual-Contouring Remesh
banana2mesh cad deform box.glb --kind twist --amount 45 --axis y -o twisted.glb --json
banana2mesh cad remesh-dc cut.glb --resolution 64 --offset 0.01 -o remeshed.glb --json
```

---

## 3. Parametric Character & AutoFit (`banana2mesh char`)

```bash
# Inspect all built-in hair, outfit, wing, and body part presets
banana2mesh char presets --json

# Generate a full parametric character + rig_profile JSON
banana2mesh char mannequin \
  --preset female_anime --height 1.76 --waist-ratio 0.92 \
  --hair high_ponytail --outfit valkyrie_armor --wings feathered_angel \
  --cape --crown --clearance-mm 12.0 \
  -o valkyrie.glb --rig-out valkyrie_rig.json --json

# Compute rig_profile JSON only
banana2mesh char rig-profile --preset male_heroic --height 1.94 --json

# Auto-fit any external/AI garment onto any body mesh with zero penetration
banana2mesh char autofit \
  --garment outfit.glb --body body.glb \
  --clearance-mm 12.0 --relax-iters 12 --stiffness 0.35 --bust-bridge \
  -o fitted_outfit.glb --json

# Apply transferred smooth-ellipsoid face normals to any head mesh
banana2mesh char face-normals head.glb --blend 0.85 -o smooth_head.glb --json
```

---

## 4. Hybrid Guide & Projection (`banana2mesh hybrid`)

```bash
# Render pixel-locked 4view/6view Clay, Normal, Depth & Mask guides ($0)
banana2mesh hybrid guides model.glb --out ./guides --layout 6view --tile-res 512 --json

# Direct multi-view UV projection from aligned sheets ($0)
banana2mesh hybrid project model.glb \
  --calibration ./guides/guide_calibration.json \
  --albedo ./albedo.png --normal ./normal.png \
  --tex-size 2048 -o textured.glb --json

# Full Guide -> Nano Banana 3 -> Direct UV Project / Surface Nets Fuse
banana2mesh hybrid paint model.glb \
  "weathered brushed titanium with cobalt enamel accents" \
  --mode project --preset standard --tex-size 2048 --out ./painted --dry-run --json

# 2-Pass Hybrid Parametric + 4K Nano Banana Character Studio (~$0.34 at ultra-4k)
banana2mesh hybrid character \
  "stylized anime Celestial Valkyrie knight girl with sapphire eyes and ivory-gold armor" \
  --preset female_anime --hair braided_long --outfit valkyrie_armor --crown \
  --quality ultra-4k --tex-size 2048 --out ./valkyrie_4k --dry-run --json
```

---

## 5. Humanoid Rigging, 5-Finger Hand Poses & Prop Sockets (`banana2mesh rig`, `$0`)

```bash
# List 6 hero poses, 8 hand poses, 5 animations (incl. sword_flourish, hand_gesture), sockets, and 40 humanoid bones
banana2mesh rig poses --json

# Auto-rig a character .glb with 40-bone articulated 5-finger glTF 2.0 skinning + looping animations
banana2mesh rig auto valkyrie.glb \
  --rig-profile valkyrie_rig.json \
  --smooth-iters 6 \
  --anim idle_breathe,walk_cycle,sword_flourish,hand_gesture \
  -o valkyrie_rigged.glb --json

# Auto-rig and bake a static Dual-Quaternion Skinning pose + custom hand pose overrides
banana2mesh rig auto valkyrie.glb \
  --rig-profile valkyrie_rig.json \
  --pose sword_ready --hand-r sword_grip --hand-l spell_cast \
  -o valkyrie_posed.glb --json

# Attach a katana/sword to the curled palm_blade socket with automatic grip & blade proportion refinement
banana2mesh rig attach valkyrie_rigged.glb katana_4k.glb \
  --bone hand_r --socket palm_blade --refine-sword --blade-length 1.12 \
  --pose sword_ready -o valkyrie_with_sword.glb --json

# Attach a hanging lantern to the gravity-aligned palm_ring socket
banana2mesh rig attach valkyrie_rigged.glb lantern.glb \
  --bone hand_r --socket palm_ring --pose lantern_hold \
  --pivot 0,0.72,0 --scale 0.28 -o valkyrie_with_lantern.glb --json
```

---

## 6. C++20 XPBD Cloth & Hair Physics (`banana2mesh physics`, `$0`)

```bash
# List all 6 XPBD cloth & hair material presets (silk_cape, heavy_cloak, pleated_skirt, anime_hair, ribbon, leather_strap)
banana2mesh physics presets --json

# Pose via DQS, simulate wind-driven cloth & hair with 17 body collision capsules, and attach a refined katana
banana2mesh physics simulate valkyrie.glb \
  --rig-profile valkyrie_rig.json \
  --pose sword_ready \
  --wind 3.6,0.35,-1.2 \
  --steps 80 \
  --hair-preset anime_hair \
  --cloth-preset silk_cape \
  --skirt-preset pleated_skirt \
  --parts hair,outfit \
  --prop katana_4k.glb --prop-bone hand_r --prop-socket palm_blade --refine-sword --blade-length 1.12 \
  -o valkyrie_sword_wind.glb --json
```

See [Rigging, Prop Sockets & XPBD Physics](rig-and-physics.md) for full mathematical and SDK details.

---

## 7. Weapon Auto-Grip, 2-Hand Arm IK & Martial-Arts Combat (`banana2mesh combat`, `$0`)

```bash
# List all 7 martial-arts combat moves and 8 weapon profiles
banana2mesh combat moves --json
banana2mesh combat weapons --json

# Auto-align weapon into palm + embed glTF 2.0 combat animations (with 2-hand IK)
banana2mesh combat equip valkyrie.glb katana_4k.glb \
  --weapon-type katana \
  --anim combat_idle_stance,katana_slash_combo,overhead_cleave,iaido_quickdraw \
  -o valkyrie_combat.glb --json

# Bake a static 2-hand IK hero stance with sub-mm off-hand hilt lock
banana2mesh combat equip valkyrie.glb katana_4k.glb \
  --weapon-type katana --pose combat_idle_stance --two-hand-ik \
  -o valkyrie_chudan_2h.glb --json

# Dual-wielding (katana in hand_r + reverse-grip dagger in hand_l)
banana2mesh combat equip valkyrie.glb katana_4k.glb \
  --weapon-type katana --offhand dagger.glb --offhand-type dagger_reverse \
  --anim dual_blade_dance -o valkyrie_dual.glb --json
```

See [Weapon Auto-Grip & Combat System](combat-system.md) for full IK math, weapon profiles, and slash-trail sequence usage.

---

## 8. Nano Banana 3 Master Keyframe → 3D Animation (`banana2mesh motion`)

```bash
# Preview reference render, prompt & cost ($0 dry-run)
banana2mesh motion keyframe-anim valkyrie.glb "spinning valkyrie high roundhouse kick" \
  --out-dir ./output/kick --frames 6 --preset standard --dry-run --json

# Live Nano Banana 3 Master Keyframe Sheet -> 50-Bone 3D glTF 2.0 Animation (~$0.05)
banana2mesh motion keyframe-anim valkyrie.glb "spinning valkyrie high roundhouse kick" \
  --out-dir ./output/kick --frames 6 --preset standard -o ./output/kick/valkyrie_kick.glb --json

# Offline $0 50-bone IK + Squad spline fit from existing/authored landmarks JSON
banana2mesh motion fit valkyrie.glb --landmarks ./output/kick/extracted_landmarks.json \
  --duration 2.6 --fps 24 -o ./output/kick/valkyrie_kick.glb --json
```

See [AI Keyframe Motion & Anti-Penetration](ai-keyframe-motion.md) for full details.

---

## 9. Declarative MotionScript (`.b2m.anim`) Engine (`banana2mesh anim`)

```bash
# List all 5 compile-time biomechanical MotionScript macros ($0)
banana2mesh anim macros --json

# Validate foot-locking, SO(3) self+weapon collision, deviation & skinned grip ($0)
banana2mesh anim validate examples/animations/katana_three_hit_kata.b2m.anim \
  --rig valkyrie.glb --weapon katana_4k.glb --json

# Compile & bake a .b2m.anim script onto a 50-bone character .glb ($0)
banana2mesh anim bake valkyrie.glb examples/animations/valkyrie_roundhouse_kick.b2m.anim \
  -o valkyrie_kick.glb --json

# Closed-loop AI MotionScript authoring from prompt or Nano Banana 3 sheet (~$0.002)
banana2mesh anim ai-author "acrobatic spinning high side kick and crouch landing" \
  --character valkyrie.glb -o kick_ai.b2m.anim --json
```

See [MotionScript `.b2m.anim` Engine](motionscript-dsl.md) for full DSL syntax and solver details.

---

## 10. Mesh Toolkit (`banana2mesh mesh`)

See [Mesh Toolkit Reference](mesh-toolkit.md) for all 19 subcommands (`inspect`, `render`, `probe`, `clean`, `smooth`, `sculpt`, `symmetry`, `clip`, `fill-holes`, `decimate`, `retopo`, `uv`, `transform`, `material`, `texture`, `split`, `merge`, `convert`, `pipeline`).

---

## 8. Presets, Auth, Studio UI & Native Build

```bash
banana2mesh presets --json
banana2mesh auth status --json
banana2mesh auth set gemini
banana2mesh auth delete gemini
banana2mesh serve --host 127.0.0.1 --port 8765
banana2mesh build-cpp --json              # optional: --compiler g++|clang++|cmake
```
