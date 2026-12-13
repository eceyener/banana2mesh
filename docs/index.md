# Banana2Mesh v1.4 Architecture & Studio Guide

**Banana2Mesh v1.4** is a **zero-GPU, zero-3D-neural-weights** hybrid 3D asset studio built on a standalone **C++20 native core** and a fluent **Python SDK + Agent-first CLI**. It combines exact procedural CAD/CSG modeling, parametric character anatomy with sculpted 50-bone 3-phalanx hands & garment auto-fitting, glTF 2.0 auto-rigging & Dual-Quaternion Skinning (DQS), C++20 XPBD cloth/hair physics & posed anti-penetration, weapon auto-grip/wrist-alignment + 2-hand Arm IK martial-arts combat, the **MotionScript (`.b2m.anim`)** declarative biomechanical animation engine with compile-time $\mathrm{SO}(3)$ collision & 19-station skinned grip, pixel-locked hybrid UV painting/fusion, and a 19-command CPU mesh post-processing toolkit.

---

## 4-Layer Hybrid Studio Architecture

```text
+-------------------------------------------------------------------------+
| Layer 4: Agent-First CLI (`banana2mesh ... --json`) & Studio Sidecar UI |
|   gen | gen-character | reconstruct | cad | char | hybrid | rig | physics|
|   combat | mesh | presets | auth | serve | build-cpp                     |
+-------------------------------------------------------------------------+
| Layer 3: Unified Python SDK (`import banana2mesh as b2m`)               |
|   b2m.Mesh | b2m.Scene | b2m.Studio | cad | character | hybrid | rig    |
|   b2m.physics (XPBD cloth & hair) | b2m.combat (2-hand IK & combos)     |
+-------------------------------------------------------------------------+
| Layer 2: Hybrid AI <-> CAD Bridge & 19-Command Mesh Post-Processing     |
|   Ortho Clay/Normal/Depth/Mask Guides -> Pixel-Locked Nano Banana 3 ->  |
|   Direct UV Projection (`mode="project"`) OR Surface Nets (`mode="fuse"`)|
|   Inspect | Render(--annotate) | Clean | Sculpt | Retopo | UV | Texture |
+-------------------------------------------------------------------------+
| Layer 1: Zero-Dependency C++20 Native Core (`banana2mesh` + `_core` DLL)|
|   1. Surface Nets Multi-View Reconstructor (IRLS + glTF 2.0 PNG Baking) |
|   2. Procedural CAD & 5-Mode CSG Kernel (`b2m_cad_*` C11 ABI)           |
|   3. Parametric Character & SpatialBodyGrid AutoFit (`b2m_char_*` ABI)  |
|   4. Skeletal Skinning (DQS/LBS) & XPBD Cloth/Hair (`b2m_rig_*/xpbd_*`) |
+-------------------------------------------------------------------------+
```

### Layer 1 — Zero-Dependency C++20 Native Core
Compiled locally via `banana2mesh build-cpp` into two artifacts under `cpp/`:
1. **`banana2mesh` / `banana2mesh.exe`**: Deterministic Surface Nets multi-view reconstructor. Turns 4-view (`2×2`) or 6-view (`3×2`) orthographic Albedo/Normal/Depth PNGs into watertight, UV-baked glTF 2.0 (`.glb`) and Wavefront (`.obj`) meshes in ~1–3 seconds on CPU.
2. **`banana2mesh_core.dll` / `libbanana2mesh_core.so` / `.dylib`**: Shared library exposing three pure **C11 ABIs** (loaded via Python `ctypes`, zero third-party C++ dependencies):
   - **CAD/CSG Kernel (`b2m_cad_*`)**: Analytic primitives, extrude/revolve, Bishop rotation-minimizing frame sweeps, Wulff crystals, 3D lettering, 5-mode CSG booleans, 4 dihedral-angle-aware SDF fillet profiles, deformers, procedural displacement, and QEF Dual-Contouring remesh.
   - **Parametric Character Engine (`b2m_char_*`)**: 9-slider `BodyParams` anatomy, 8 sculpted hairstyles, 7 layered outfit sets, 5 wing styles, transferred smooth-ellipsoid face normals, exact `rig_profile` joint hierarchy, and a 5.5 cm `SpatialBodyGrid` zero-penetration garment `auto_fit_garment` solver.
   - **Rigging & XPBD Cloth/Hair Physics Engine (`b2m_rig_*` & `b2m_xpbd_*`, new in v1.1)**: 20-bone humanoid skin weight computation with UV-seam welding, Dual-Quaternion Skinning (DQS) & LBS deformation, glTF 2.0 `skins` + looping `animations` export, bone-socket prop attachment (`prop_pivot` / `world_up_align`), and an Extended Position Based Dynamics (XPBD) solver with stretch/bend/LRA tether constraints, aerodynamic wind, and 17 posed tapered body collision capsules.

### Layer 2 — Hybrid Guide → Project / Fuse Bridge
Eliminates silhouette drift and voxelization blur when combining exact 3D structure with AI-painted materials:
- **Direct UV Projection (`mode="project"`)**: Renders pixel-exact 4-view or 6-view Clay/Normal/Depth/Mask guides from any CAD solid or parametric character, conditions Nano Banana 3 on `guide_clay.png` with zero silhouette drift, and projects the resulting Albedo + camera-space Normal sheets directly onto the mesh's UV atlas with per-view z-buffer occlusion testing and harmonic occlusion inpainting. Sharp CAD edges and 5-finger hands remain 100% intact.
- **Surface Nets Fusion (`mode="fuse"`)**: Masks the AI-generated Albedo/Normal/Depth sheets against the locked guide silhouette and invokes the C++20 Surface Nets reconstructor to physically carve organic 3D surface relief onto the locked blueprint.

### Layer 3 — Unified Python SDK & 19-Command `mesh` Toolkit
`import banana2mesh as b2m` exposes chainable `Mesh`, `Scene`, and `Studio` objects alongside `b2m.cad`, `b2m.character`, and `b2m.hybrid`. Every geometry, sculpting, quad-retopology, UV unwrap/rebake, texture grading, and harmonic inpainting operation operates on CPU in pure NumPy + Pillow with UV-seam-safe topology invariants.

### Layer 4 — Agent-First CLI & Interactive Studio UI
Every CLI subcommand (`gen`, `gen-character`, `reconstruct`, `cad`, `char`, `hybrid`, `mesh`, `presets`, `auth`, `build-cpp`) supports `--json` for deterministic single-object machine output. For interactive inspection, run `banana2mesh serve` or open the Antigravity sidecar UI (`sidecar://banana2mesh/banana2mesh_studio/ui.html`).

---

## Documentation Map

| Guide | What It Covers |
| :--- | :--- |
| [Python SDK](python-sdk.md) | `b2m.Mesh`, `b2m.Scene`, `b2m.Studio`, chaining, lazy CAD CSG & AutoFit shortcuts |
| [CAD & CSG Kernel](cad-kernel.md) | All primitives, sweeps, 5-mode CSG, 4 dihedral fillets, deformers, remeshing, C11 ABI |
| [Parametric Character & AutoFit](parametric-character.md) | 9-slider `BodyParams`, presets, hair/outfits/wings, `rig_profile`, face normals, `SpatialBodyGrid` |
| [Rigging, Prop Sockets & XPBD Physics](rig-and-physics.md) | 40-bone articulated 5-finger glTF 2.0 skinning & animations, DQS posing, 8 hand poses, prop sockets, C++20 XPBD cloth & hair physics |
| [Weapon Auto-Grip & Combat System](combat-system.md) | PCA weapon alignment, radius-fitted palm grip, wrist-aligned sockets, analytic 2-bone Arm IK, 7 martial-arts combos & slash trails |
| [AI Keyframe Motion & Anti-Penetration](ai-keyframe-motion.md) | Nano Banana 3 Master Keyframes → 50-bone 3D IK & Squad spline animations, sculpted 3-phalanx hands, C++20 garment/weapon anti-penetration |
| [MotionScript (`.b2m.anim`) Engine](motionscript-dsl.md) | **New in v1.4:** Declarative seconds-based DSL, 5 macros, 0.00 mm foot-locking, C++20 torso superellipsoid SDF & $\mathrm{SO}(3)$ collision verifier, 19-station skinned grip, unlagged skirt flare & closed-loop AI script authoring |
| [Hybrid Guide Workflow](hybrid-guide-workflow.md) | `render_ortho_guides`, `GuideCalibration`, Nano Banana 3 conditioning, `project` vs `fuse` |
| [Mesh Post-Processing Toolkit](mesh-toolkit.md) | All 19 `banana2mesh mesh` subcommands & the Agent `Inspect → Render → Repair → Verify` loop |
| [CLI Reference](cli-reference.md) | Complete CLI cheat sheet across all command groups + `--json` output contract |

---

## Runnable Examples

All example scripts run immediately with zero paid API calls by default:

- [`examples/01_cad_weapon_assembly.py`](../examples/01_cad_weapon_assembly.py) — Procedural fantasy/samurai sword with Bishop sweep blade, beveled guard, rolling-ball fillets, and engraved 3D text.
- [`examples/02_parametric_character_studio.py`](../examples/02_parametric_character_studio.py) — Full parametric character (`BodyParams`, hair, auto-fitted armor, wings, `rig_profile`), clearance verification, turntable + 6-view orthographic guides.
- [`examples/03_hybrid_guide_and_polish.py`](../examples/03_hybrid_guide_and_polish.py) — End-to-end Hybrid Guide → Nano Banana 3 (`--dry-run` default, `--live` for API) → Direct UV Projection → 100% All-Quad Retopo → Clean UV Unwrap → Game-Ready GLB.
- [`examples/04_rig_and_cloth_physics.py`](../examples/04_rig_and_cloth_physics.py) — Parametric Valkyrie + procedural CAD sword → 40-bone glTF 2.0 auto-rigging & animations (`idle_breathe`, `walk_cycle`) → `sword_ready` DQS pose → `hand_r` prop socket → C++20 XPBD wind cloth & hair simulation.
- [`examples/05_combat_choreography.py`](../examples/05_combat_choreography.py) — Sideways CAD katana PCA auto-reorientation → wrist-aligned palm grip & analytic 2-bone Arm IK (`< 0.5 mm` error) → 4 embedded martial-arts glTF 2.0 clips → live 2-hand IK + XPBD cloth/hair + glowing slash-trail render.
- [`examples/06_motionscript_studio.py`](../examples/06_motionscript_studio.py) — **New in v1.4:** Compiles & validates `valkyrie_roundhouse_kick.b2m.anim` and `katana_three_hit_kata.b2m.anim` with 0.00 mm foot-skate, compile-time $\mathrm{SO}(3)$ clearance, and 19-station skinned finger-wrap.
