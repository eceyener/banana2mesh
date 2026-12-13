---
name: banana2mesh
description: Generate watertight 3D meshes (.glb / .obj) from text prompts, procedural C++20 CAD/CSG, parametric characters with zero-penetration AutoFit, 50-bone 3-phalanx sculpted hands & glTF 2.0 auto-rigging, C++20 XPBD cloth/hair physics & posed anti-penetration, weapon auto-grip / 2-hand Arm IK martial-arts combat animations, declarative MotionScript (.b2m.anim) biomechanical animations with SO(3) collision certification, or pixel-locked hybrid guides with zero GPU using the banana2mesh v1.4 CLI and Python SDK.
---

# Banana2Mesh v1.4 Agent Skill

Use `banana2mesh` to create, assemble, paint, inspect, sculpt, retopologize, and export watertight, UV-textured, tangent-space normal-mapped 3D assets on any CPU-only machine. All CLI commands support `--json` for deterministic machine parsing.

## 1. Check Authentication First (for Paid AI Generation)

Procedural CAD (`cad`), parametric characters (`char`), glTF 2.0 rigging & prop sockets (`rig`), C++20 XPBD cloth/hair physics (`physics`), weapon auto-grip & 2-hand Arm IK combat choreography (`combat`), orthographic guides (`hybrid guides`), UV projection (`hybrid project`), offline Surface Nets (`reconstruct`), and all 19 `mesh` toolkit commands run at **$0 API cost** with no key required.

Before running paid AI generation (`gen`, `gen-character`, `hybrid paint` without `--dry-run`), check configured credentials:

```bash
banana2mesh auth status --json
```

If no provider is authenticated, instruct the user to store a key interactively via the OS keyring (never echo or log raw API keys):

```bash
banana2mesh auth set gemini
# or: banana2mesh auth set openrouter
```

## 2. Select a Budget Preset

Choose the lowest-cost preset that fits the user's fidelity needs:

| Preset | Views | Resolution | Thinking | API Calls | Default Grid / Carve | Est. Cost (USD) | Best For |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `draft` | 4-view (2×2) | 1K | `medium` | 1 (Albedo) | `160³` / `0.00` | `~$0.034` | Fast silhouette blocking & visual hull prototypes |
| `standard` | 6-view (3×2) | 2K | `medium` | 3 (Albedo + Normal + Depth) | `224³` / `0.35` | `~$0.15` | **Default.** Production props with 6-view closure |
| `ultra-4k` | 6-view (3×2) | 4K | `high` | 3 (Albedo + Normal + Depth) | `288³` / `0.40` | `~$0.34` | High-detail hero props & crisp relief carving |
| `ultra-8k` | 6-view (3×2) | 8K | `high` | 3 (Albedo + Normal + Depth) | `320³` / `0.40` | `~$1.02` | Maximum 8K studio hero assets |

## 3. Preview Cost with `--dry-run`

Always offer or run a zero-cost dry run when estimating spend or validating parameters:

```bash
banana2mesh gen "a stylized medieval bronze crystal lantern" \
  --preset standard \
  --out ./output/lantern \
  --dry-run \
  --json
```

## 4. Text-to-3D & Modular 3-Part Character Generation

```bash
# Single-asset Text -> Multi-View -> C++20 Surface Nets
banana2mesh gen "a stylized medieval bronze crystal lantern" \
  --preset standard \
  --provider gemini \
  --out ./output/lantern \
  --json

# Modular 3-part AI character (base + hair + outfit, ~3x preset cost)
banana2mesh gen-character "stylized anime RPG adventurer girl" \
  --preset standard \
  --provider gemini \
  --out ./output/adventurer \
  --json
```

Supported `--provider` values: `gemini`, `openrouter`, `omni-toolkit` (plus `local` on `gen` and `hybrid paint`).

## 5. Procedural CAD & 5-Mode CSG Kernel (`banana2mesh cad`, $0)

Build exact watertight mechanical parts, weapons, architectural props, crystals, and 3D lettering directly in the native C++20 kernel (`is_closed == true`, `defect_edges == 0`):

```bash
# Primitives: box, sphere, cylinder, capsule, torus, crystal, text
banana2mesh cad box --sx 0.8 --sy 0.4 --sz 0.4 --bevel 0.03 -o body.glb --json
banana2mesh cad sphere --radius 0.35 -o cutter.glb --json
banana2mesh cad crystal --radius 0.4 --seed 42 --planes 14 -o gem.glb --json
banana2mesh cad text "FORGE" --height 0.2 --depth 0.04 --stroke 0.025 -o label.glb --json

# 5-Mode CSG Booleans (auto, exact_bsp, arrangements, dual_contour, sdf_blend)
# & 4 Dihedral Fillets (rolling_ball, chamfer, c2_quintic, poly_smin)
banana2mesh cad boolean body.glb cutter.glb --op difference --method exact_bsp -o cut.glb --json
banana2mesh cad boolean body.glb cutter.glb --op union --method sdf_blend \
  --resolution 64 --blend-radius 0.04 --fillet rolling_ball -o filleted.glb --json

# Analytic deformers (twist, taper, bend) & QEF Dual-Contouring remesh
banana2mesh cad deform body.glb --kind twist --amount 45 --axis y -o twisted.glb --json
banana2mesh cad remesh-dc cut.glb --resolution 64 --offset 0.01 -o shell.glb --json
```

## 6. Parametric Character Studio & Zero-Penetration AutoFit (`banana2mesh char`, $0)

Generate articulated 3D characters with 9 `BodyParams` sliders, 8 hair styles, 7 outfit sets, 5 wing styles, exact `rig_profile` JSON, transferred ellipsoid face normals, and `SpatialBodyGrid` garment auto-fitting:

```bash
# List all native hair, outfit, wing, and body/garment part presets
banana2mesh char presets --json

# Generate a full parametric character + rig_profile JSON
banana2mesh char mannequin \
  --preset female_anime --height 1.78 --waist-ratio 0.92 \
  --hair high_ponytail --outfit valkyrie_armor --wings feathered_angel \
  --cape --crown --clearance-mm 12.0 \
  -o valkyrie.glb --rig-out valkyrie_rig.json --json

# Compute rig_profile JSON only
banana2mesh char rig-profile --preset male_heroic --height 1.94 --json

# Auto-fit ANY external or AI-generated garment onto ANY body mesh (zero penetration)
banana2mesh char autofit \
  --garment outfit.glb --body body.glb \
  --clearance-mm 12.0 --relax-iters 12 --stiffness 0.35 --bust-bridge \
  -o fitted_outfit.glb --json

# Smooth stylized anime face shading via transferred ellipsoid normals
banana2mesh char face-normals head.glb --blend 0.85 -o smooth_head.glb --json
```

## 7. Pixel-Locked Hybrid AI ↔ CAD Workflows (`banana2mesh hybrid`)

Combine exact CAD or parametric character geometry with Nano Banana 3 PBR textures — zero silhouette drift:
- `--mode project` *(default)*: Bakes AI-painted Albedo + Tangent-Space Normal maps directly onto the input mesh's UV atlas (**zero voxelization loss**; preserves razor-sharp CAD edges and 5-finger hands).
- `--mode fuse`: Masks the generated sheets with the locked guide silhouette and runs C++20 Surface Nets to carve organic 3D surface relief.

```bash
# 1) Render pixel-locked 4view/6view Clay, Normal, Depth & Mask guides + calibration JSON ($0)
banana2mesh hybrid guides sword_cad.glb --out ./guides --layout 6view --tile-res 512 --json

# 2) Project any calibrated multi-view Albedo + Normal sheets onto a mesh's UV atlas ($0)
banana2mesh hybrid project sword_cad.glb \
  --calibration ./guides/guide_calibration.json \
  --albedo ./albedo.png --normal ./normal.png \
  --tex-size 2048 -o sword_textured.glb --json

# 3) End-to-end Guide -> Nano Banana 3 -> Direct UV Project / Surface Nets Fuse
banana2mesh hybrid paint sword_cad.glb \
  "damascus steel katana blade with hammered bronze dragon guard" \
  --mode project --preset standard --tex-size 2048 --out ./out_hybrid --dry-run --json

# 4) 2-Pass Hybrid Parametric + 4K Nano Banana Character Studio (~$0.34 at ultra-4k)
#    Pass 1: 4view_horiz full-body Albedo + Normal | Pass 2: 4view_head super-res portrait + transferred face normals
banana2mesh hybrid character \
  "stylized anime Celestial Valkyrie knight girl with sapphire eyes and ivory-gold armor" \
  --preset female_anime --hair braided_long --outfit valkyrie_armor --crown \
  --quality ultra-4k --tex-size 2048 --out ./out_valkyrie_4k --dry-run --json

# Shortcut via `gen --guide-mesh`
banana2mesh gen "damascus steel katana blade with hammered bronze dragon guard" \
  --guide-mesh sword_cad.glb --hybrid-mode project --preset standard \
  --out ./out_hybrid --dry-run --json
```

## 8. Humanoid glTF 2.0 40-Bone Rigging, Hand Poses & Prop Sockets (`banana2mesh rig`, $0)

Auto-rig any parametric or humanoid character `.glb` with a **40-bone articulated 5-finger glTF 2.0 skeleton** (`JOINTS_0`/`WEIGHTS_0` + spec-compliant `skins`, **8 hand poses**, and **5 looping animations**), pose via Dual-Quaternion Skinning (DQS), refine sword grip/blade proportions (`--refine-sword`), and lock props into anatomical palm sockets (`palm_blade`, `palm_ring`):

```bash
# List 6 hero poses, 8 hand poses, 5 animations (incl. sword_flourish, hand_gesture), sockets, and 40 bones
banana2mesh rig poses --json

# Auto-rig + embed looping glTF 2.0 animations (optional --pose / --hand-l / --hand-r)
banana2mesh rig auto valkyrie.glb --rig-profile valkyrie_rig.json \
  --anim idle_breathe,walk_cycle,sword_flourish,hand_gesture -o valkyrie_rigged.glb --json

# Attach a refined katana into the curled 5-finger palm_blade socket, or a lantern into palm_ring
banana2mesh rig attach valkyrie_rigged.glb katana_4k.glb \
  --bone hand_r --socket palm_blade --refine-sword --blade-length 1.12 --pose sword_ready -o valkyrie_sword.glb --json
banana2mesh rig attach valkyrie_rigged.glb lantern.glb \
  --bone hand_r --socket palm_ring --pose lantern_hold --pivot 0,0.72,0 --scale 0.28 -o valkyrie_lantern.glb --json
```

## 9. C++20 XPBD Cloth & Hair Physics (`banana2mesh physics`, $0)

Simulate wind-driven capes, pleated skirts, ribbons, and stylized hair around 17 posed tapered body collision capsules with bind-space anatomical pinning (scalp/bangs, cape collar, bodice) and zero UV-seam tearing:

```bash
# List all 6 material presets (silk_cape, heavy_cloak, pleated_skirt, anime_hair, ribbon, leather_strap)
banana2mesh physics presets --json

# Pose via DQS + run XPBD wind simulation + refined katana palm_blade attachment in one command
banana2mesh physics simulate valkyrie.glb --rig-profile valkyrie_rig.json \
  --pose sword_ready --wind 3.6,0.35,-1.2 --steps 80 \
  --hair-preset anime_hair --cloth-preset silk_cape --skirt-preset pleated_skirt \
  --prop katana_4k.glb --prop-bone hand_r --prop-socket palm_blade --refine-sword --blade-length 1.12 \
  -o valkyrie_sword_wind.glb --json
```

## 10. Weapon Auto-Grip, 2-Hand Arm IK & Martial-Arts Combat (`banana2mesh combat`, $0)

Automatically orient any weapon via covariance-PCA, calibrate 10 articulated finger curls to the exact handle radius, align the blade along the wrist's ulnar strike line, lock the off-hand onto two-handed hilts via closed-form 2-bone Arm IK (`< 0.5 mm`), and embed 7 martial-arts glTF 2.0 combat animations (`combat_idle_stance`, `katana_slash_combo`, `iaido_quickdraw`, `overhead_cleave`, `valkyrie_thrust`, `guard_parry_riposte`, `dual_blade_dance`) across 8 weapon profiles (`katana`, `broadsword`, `greatsword`, `rapier`, `dagger`, `dagger_reverse`, `spear`, `axe`):

```bash
# List all 7 martial-arts combat moves and 8 weapon profiles
banana2mesh combat moves --json
banana2mesh combat weapons --json

# Equip katana with wrist alignment + embed glTF 2.0 combat clips (2-hand IK)
banana2mesh combat equip valkyrie.glb katana_4k.glb \
  --weapon-type katana \
  --anim combat_idle_stance,katana_slash_combo,overhead_cleave \
  -o valkyrie_combat.glb --json

# Bake static 2-hand IK stance or dual-wield with offhand weapon
banana2mesh combat equip valkyrie.glb katana_4k.glb \
  --weapon-type katana --pose combat_idle_stance --two-hand-ik -o valkyrie_chudan.glb --json
```

## 11. Nano Banana 3 Master Keyframe → 3D Skeletal Animation (`banana2mesh motion`)

Generate arbitrary 50-bone glTF 2.0 animations from Nano Banana 3 Master Keyframe Action Sheets (`~$0.05`/motion, zero GPU) or fit offline landmark JSON (`$0`) via closed-form 2-bone limb IK, foreshortening depth recovery, and Shoemake Squad cubic quaternion splines:

```bash
# Preview prompt & cost ($0 dry-run)
banana2mesh motion keyframe-anim valkyrie.glb "spinning valkyrie high roundhouse kick" \
  --out-dir ./output/kick --frames 6 --preset standard --dry-run --json

# Live Master Keyframe -> 50-Bone 3D glTF 2.0 Animation (~$0.05)
banana2mesh motion keyframe-anim valkyrie.glb "spinning valkyrie high roundhouse kick" \
  --out-dir ./output/kick --frames 6 --preset standard -o ./output/kick/valkyrie_kick.glb --json

# Offline $0 fit from landmarks JSON
banana2mesh motion fit valkyrie.glb --landmarks ./output/kick/extracted_landmarks.json \
  --duration 2.6 --fps 24 -o ./output/kick/valkyrie_kick.glb --json
```

## 12. Declarative MotionScript (`.b2m.anim`) Biomechanical Engine (`banana2mesh anim`)

Author, validate, and bake continuous seconds-based `.b2m.anim` scripts with $C^2$ quintic easing, 0.00 mm foot-locking, multi-layer $\mathrm{SO}(3)$ self & weapon collision (`strict`/`auto`/`flex`), 19-station skinned finger-wrap (`≤ 0.25 mm`), unlagged femur skirt flare, and closed-loop AI script authoring (`ai-author`):

```bash
# List compile-time biomechanical macros ($0)
banana2mesh anim macros --json

# Validate foot-lock, SO(3) collision & skinned grip ($0)
banana2mesh anim validate examples/animations/katana_three_hit_kata.b2m.anim \
  --rig valkyrie.glb --weapon katana_4k.glb --json

# Bake .b2m.anim onto a 50-bone character .glb ($0)
banana2mesh anim bake valkyrie.glb examples/animations/valkyrie_roundhouse_kick.b2m.anim \
  -o valkyrie_kick.glb --json

# Closed-loop AI MotionScript authoring (~$0.002)
banana2mesh anim ai-author "spinning high side kick and superhero crouch landing" \
  --character valkyrie.glb -o kick_ai.b2m.anim --json
```

## 13. Offline Surface Nets Reconstruction ($0)

```bash
banana2mesh reconstruct \
  --albedo ./albedo.png --normal ./normal.png --depth ./depth.png \
  --out ./output/recarved --grid 256 --depth-carve 0.35 --tex-size 2048 --json
```

## 11. Agent-First 3D Mesh Post-Processing (`banana2mesh mesh`, 19 Subcommands, $0)

**Recommended Agent Loop (`Inspect → Render(--annotate) → Repair → Retopo/UV → Verify`):**

```bash
# 1) Quantitative topology & spatial diagnostics
banana2mesh mesh inspect ./output/asset.glb --json

# 2) Render multi-angle PBR/Clay/Normals/Wireframe or annotated 3D coordinate rulers
banana2mesh mesh render ./output/asset.glb --mode diagnostic --focus-region widest --zoom 2.8 -o diag.png --json
banana2mesh mesh render ./output/asset.glb --mode closeup --focus-region bottom --zoom 3.5 --annotate --angles "0,0;90,0;0,-89.9" -o rulers.png --json

# 3) Clean, probe, smooth, sculpt, symmetry, clip, fill-holes
banana2mesh mesh clean ./output/asset.glb --fix-folds -o clean.glb --json
banana2mesh mesh probe clean.glb --ray 0,0.2,1,0,0,-1 --slice-y -0.40 --json
banana2mesh mesh smooth clean.glb --sphere 0,-0.4,0,0.12 --falloff 0.03 --iters 4 --preserve-creases 35 -o smooth.glb --json
banana2mesh mesh sculpt smooth.glb --op push --sphere 0,-0.4,0.02,0.06 --amount 0.004 -o sculpted.glb --json
banana2mesh mesh symmetry sculpted.glb --axis x --source + --blend 1.0 -o sym.glb --json
banana2mesh mesh clip sym.glb --y-range -1.0,-0.88 -o clipped.glb --json
banana2mesh mesh fill-holes clipped.glb -o watertight.glb --json

# 4) Curvature-aligned Quad Retopology (quad-dominant or 100% --all-quad + native quad .obj)
banana2mesh mesh retopo clean.glb --target-quads 14000 --all-quad -o allquad.glb --quad-obj allquad.obj --json

# 5) UV inspection, clean angle-based unwrap, repack & world-space PBR rebaking
banana2mesh mesh uv inspect clean.glb --json
banana2mesh mesh uv unwrap clean.glb --angle-threshold 48 --tex-size 2048 --margin-px 6 -o clean_uv.glb --json
banana2mesh mesh uv repack clean.glb --tex-size 2048 --margin-px 6 -o repacked.glb --json

# 6) 3D-region harmonic UV texture inpainting, grading, normal-strength, or PNG export/swap
banana2mesh mesh texture clean.glb --inpaint-region --box 0.03,-0.91,-0.03,0.07,-0.88,0.03 --normal-strength 1.15 -o healed.glb --json
banana2mesh mesh texture clean.glb --export-dir ./tex_dump --uv-layout --json

# 7) PBR materials, QEM decimation, grounding/scaling, atomic pipeline, split/merge/convert
banana2mesh mesh material healed.glb --metallic 0.45 --roughness 0.32 -o mat.glb --json
banana2mesh mesh decimate mat.glb --target-tris 24000 -o game.glb --json
banana2mesh mesh transform game.glb --ground --center-xz --normalize-height 1.0 -o final.glb --json
banana2mesh mesh pipeline ./output/asset.glb --ops recipe.json -o final.glb --json
banana2mesh mesh split ./output/character/asset.glb --out-dir ./parts --json
banana2mesh mesh merge base=parts/base.glb hair=parts/hair.glb outfit=parts/outfit.glb -o merged.glb --json
banana2mesh mesh convert final.glb -o final.obj --json
```

## 12. Unified Fluent Python SDK (`import banana2mesh as b2m`)

For complex multi-part CAD assemblies, custom sweeps, parametric characters, or scripted pipelines, prefer the Python SDK directly:

```python
import banana2mesh as b2m

# CAD solid -> Mesh -> Retopo -> UV -> GLB
solid = b2m.cad.box(0.6, 0.4, 0.4, bevel=0.04).smooth_union(
    b2m.cad.cylinder(0.15, 0.15, 0.6, segs=32), radius=0.02, fillet="rolling_ball"
)
mesh = (
    b2m.Mesh(solid.to_mesh_part(name="bracket"))
    .retopo(target_quads=2400, all_quad=True)
    .uv_unwrap(tex_size=1024)
    .material(metallic=0.85, roughness=0.28)
    .transform(ground=True, center_xz=True)
)
mesh.save("bracket.glb")

# Parametric character + AutoFit + 6-view guides
scene_model, rig = b2m.character.build_character(
    b2m.BodyParams.female_anime(), hair="high_ponytail", outfit="valkyrie_armor", wings="feathered_angel"
)
scene = b2m.Scene(scene_model)
scene.render_guides("./guides", layout="6view", tile_res=512)
scene.save("valkyrie.glb")

# High-level Studio orchestrator
studio = b2m.Studio(provider="gemini", preset="standard")
plan = studio.paint_mesh(scene, "ivory silk and rose-gold plate armor", "./out", mode="project", dry_run=True)
```

## 13. Launch the 3D Studio UI

Run the local web UI (`http://127.0.0.1:8765`) or open the Antigravity sidecar (`[Banana2Mesh Studio](sidecar://banana2mesh/banana2mesh_studio/ui.html)`):

```bash
banana2mesh serve
```
