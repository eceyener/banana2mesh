# AI Keyframe-to-3D Animation, 50-Bone Hands & Anti-Penetration (v1.3)

Banana2Mesh v1.3 introduces three major upgrades across the C++20 native core and Python SDK:

1. **Fine-Art Sculpted 50-Bone 3-Phalanx Hands (`b2m_char_core.cpp` + `b2m.rig`)**
2. **Dynamic C++20 Posed Garment & Weapon Anti-Penetration (`b2m_phys_resolve_penetration`)**
3. **Nano Banana 3 Master Keyframe → 3D Skeletal Animation Engine (`b2m.motion` / `banana2mesh motion`)**

---

## 1. Fine-Art Sculpted 50-Bone 3-Phalanx Hands

- **Upgraded C++20 Hand Geometry:** Fuller distal metacarpal knuckle arch (eliminating MCP peg-in-socket creases even at `90°` sword flexion), anatomical **interdigital web saddles** between Index–Middle–Ring–Pinky, sculpted **Thumb–Index purlicue web**, `25×20` high-res 3-phalanx fingers with raised **fingernail plates & cuticle grooves**, palmar flexion creases, and dorsal metacarpal tendon lines.
- **50-Bone Skeleton (`20 body + 30 finger`):** Every finger has **3 anatomical phalanges** (`prox` MCP, `mid` PIP, `dist` DIP) matching the exact `46% / 31% / 23%` C++20 phalanx geometry, with smooth $1/d^3$ knuckle falloff and strict per-finger isolation in `b2m_rig_compute_weights`.
- **3-Segment Radius-Calibrated Weapon Grip:** `compute_fitted_hand_pose` distributes finger curl cleanly across MCP (`~40%`), PIP (`~38%`), and DIP (`~22%`) joints for any handle radius.

---

## 2. C++20 Posed Garment & Weapon Anti-Penetration

Bind-pose `SpatialBodyGrid` AutoFit keeps garments penetration-free in A-pose; **v1.3 adds dynamic pose-time and animation-time protection** via `b2m_phys_resolve_penetration`:

- **Tight Anatomical Body Capsules (`build_body_capsules(..., tight=True)`):** Covers torso, pelvis, thighs, shins, upper arms, forearms, and hands (`19` tapered capsules) with snug radii so fitted armor/corsets never inflate artificially while extreme lunges, high kicks, and crouch landings push thighs/knees/hands cleanly outside skirts and capes.
- **UV-Seam-Safe Projection + Halo Relaxation:** Welds UV seams into canonical particles (`eps = 1e-5 m`), projects penetrating vertices cleanly outside every capsule, applies 2-ring neighborhood tangential Laplacian smoothing, and finishes with a hard non-penetration pass — running in ~1–2 ms per frame on CPU.
- **Dynamic Weapon Collision Capsules (`build_weapon_capsules`):** Feeds the live posed weapon blade & hilt directly into C++20 XPBD and anti-penetration on every combat frame so capes, skirts, and hair physically part around the blade.

```python
import banana2mesh as b2m

# Run anti-penetration on any posed Scene in-place ($0, ~2 ms CPU)
scene.resolve_penetration(pose="valkyrie_thrust", clearance=0.004, relax_iters=6)
```

---

## 3. Nano Banana 3 Master Keyframe → 3D Skeletal Animation (`b2m.motion`)

Instead of hand-coding Euler angles for every move, let **Gemini Nano Banana 3** choreograph arbitrary martial-arts, dance, or spellcasting **Master Keyframe Sheets** (`2×2` = 4 frames or `3×2` = 6 frames, `~$0.05/sheet`), then lift them onto your 50-bone 3D skeleton with **zero GPU and zero 3D pose neural weights**:

1. **Stage 1 — Master Keyframe Sheet (`generate_keyframe_sheet`):** Renders a clean front reference of your 3D character and prompts Nano Banana 3 for an identity-locked orthographic Master Keyframe Action Sheet (`--dual-view` optionally generates paired Front + Side sheets for direct depth triangulation).
2. **Stage 2 — Multimodal Landmark Extraction (`extract_keyframe_landmarks`):** Uses Gemini Flash Vision (`gemini-3.5-flash` structured JSON, `~$0.001/sheet`) to extract all **17 anatomical landmarks** (`pelvis..ankle_r`), relative depth cues (`z_rel`), hand pose tags, and airborne flags per panel — or loads offline JSON landmarks directly (`$0`).
3. **Stage 3 — Constrained Analytical 2-Bone IK (`fit_skeleton_to_landmarks`):**
   - Lifts 2D + depth landmarks into metric 3D preserving exact skeleton bone lengths via foreshortening recovery ($|\Delta z| = \sqrt{\max(0, L^2 - \Delta x^2 - \Delta y^2)}$ on limbs, explicit depth gating on torso so upright poses never falsely lean forward).
   - Solves **all 4 limbs** (`upper_arm_l/r -> forearm_l/r`, `thigh_l/r -> shin_l/r`) via closed-form Law-of-Cosines 2-bone IK using the observed elbow/knee positions as exact bend-plane pole targets.
   - Automatically plants the lowest foot cleanly on $y = 0$ (`root_offset`), applies 30-bone hand poses, and optionally locks 2-hand weapon IK (`< 0.5 mm`).
4. **Stage 4 — Shoemake Squad Spline Compiler (`compile_keyframes_to_animation`):** Compiles fitted master poses into a $C^1$-smooth 24/30/60 fps **51-track glTF 2.0 `AnimationClip`** via Shoemake Squad cubic quaternion splines + Catmull-Rom root splines.

### CLI Quickstart
```bash
# Preview reference render, prompt & cost ($0 dry-run)
banana2mesh motion keyframe-anim valkyrie.glb "spinning valkyrie high roundhouse kick" \
  --out-dir ./output/kick --frames 6 --preset standard --dry-run --json

# Live Nano Banana 3 Master Keyframes -> 50-Bone 3D glTF 2.0 Animation (~$0.05)
banana2mesh motion keyframe-anim valkyrie.glb "spinning valkyrie high roundhouse kick" \
  --out-dir ./output/kick --frames 6 --preset standard -o ./output/kick/valkyrie_kick.glb --json

# Offline $0 fit from existing/authored landmarks JSON
banana2mesh motion fit valkyrie.glb --landmarks ./output/kick/extracted_landmarks.json \
  --duration 2.6 --fps 24 -o ./output/kick/valkyrie_kick.glb --json
```
