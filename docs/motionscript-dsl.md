# MotionScript (`.b2m.anim`) Biomechanical Animation Engine (v1.4)

Banana2Mesh v1.4 introduces a **continuous, seconds-based declarative biomechanical animation DSL (`MotionScript` / `.b2m.anim`)**, paired with a **multi-layer $\mathrm{SO}(3)$ compile-time collision verifier & solver**, **persistent world-space foot-locking**, **19-station skinned finger-wrap**, **unlagged unilateral femur skirt clearance**, and **closed-loop AI MotionScript authoring** — 100% CPU-only.

---

## 1. Why Declarative MotionScript Beats Raw Euler / 2D Landmark Lifting

- **Continuous Seconds Timeline:** Clips are authored in continuous seconds (`duration: 2.60s; pre_roll: 0.15s;`) with $C^2$ quintic easing ($f(u) = u^3(u(6u - 15) + 10)$) — zero boundary velocity or jerk impulses at strike endpoints.
- **Additive Semantic Prefix Layering:** Overlapping trajectories (e.g., chamber pullback + punch extension) live in separate named prefix lanes and compose smoothly without artificial mid-motion stops.
- **Zero Foot-Skate (`0.00 mm`):** Persistent world foot anchors + heading-sharing Law-of-Cosines 2-bone analytical leg IK ($\Delta L \equiv 0$) + $45^\circ$ bind-relative ankle cone clamp.
- **Multi-Layer $\mathrm{SO}(3)$ Collision Verification (`strict` / `auto` / `flex`):**
  1. **Layer 1 — C++20 Tapered Torso Superellipsoid Implicit SDF (`b2m_anim_eval_torso_sdf`):** Exact radial-bisection + Newton-retracted SDF ($F = (x/r_x(y))^4 + (z/r_z(y))^4 + ((y-y_c)/h)^6 = 1$) with a $5\text{ mm}$ $C^1$ quadratic anticipation band + Hildreth dual QP directly on $\mathrm{SO}(3)$.
  2. **Layer 2 — Rigid-Hand Sphere-vs-Capsule + 2-Link Rotation Lift:** Translates all 15 finger bones + wrist rigidly on contact so fingers never shear off the palm, lifting adjustments cleanly into shoulder/elbow swings.
  3. **Layer 3 — Weapon-vs-Body $\mathrm{SO}(3)$ Clearance Solver:** Uses exact right-Jacobian transpose of $\exp(x)$ (`transpose_exp_jacobian`), Hildreth dual sweeps + 1/2/3-plane combinatorial active-set fallback, and branch-anchored warm starts.
  4. **48-Bit Smallest-Three Certificates:** Quantizes solved joints to 48-bit Smallest-Three quaternions ($\sim 0.002^\circ$ mean error) and emits Top-8 witness clearance certificates (`verify_o1`) per frame.
- **19-Station Variable-Radius Skinned Finger-Wrap (`HandGraspSolver`):** Measures exact axial cross-section radii along any weapon hilt (`extract_handle_profile`), wraps all 15 3-phalanx finger bones via circle-tangent MCP + chord PIP/DIP + dorsal thumb opposition, refines against actual skinned hand vertices ($\le 0.25\text{ mm}$), stabilizes two-hand blade orientation along the inter-wrist span, and integrates 8-substep semi-implicit **viscoelastic recoil springs** on impact impulses.
- **Unlagged Unilateral Femur Skirt Flare + Phase-Lagged Cape Drag (`GarmentClearanceProxy`):** Samples femur pitch/abduction **unlagged** at time $t$ to flare skirt panels cleanly before XPBD runs, while driving cape/hair billowing from phase-lagged central-difference root velocity & torso angular rates.

---

## 2. MotionScript (`.b2m.anim`) Syntax & Macros

Built-in compile-time macros (with exact pre-quaternion anatomical L/R mirroring):
- `stance.guard(style: martial|chudan|jodan|crouch_land, two_handed: true|false)`
- `strike.punch(side: R|L, reach: 0.45, chamber: 0.18, axial_turn: 32)`
- `strike.slash(side: R|L, arc: diagonal|horizontal|overhead, two_handed: true|false, power: 1.0)`
- `strike.kick(side: L|R, kind: roundhouse|side|front, height: 1.15)`
- `loco.step(side: L|R, stride: 0.45, lift: 0.14)`

```text
clip "katana_three_hit_kata" {
  duration: 2.80s;
  loop: true;
  pre_roll: 0.12s;
  fps: 24;

  collision {
    mode: auto;
    iteration_budget: 8;
    penetration_tolerance: 0.003m;
    deviation_budget: 14deg;
    allow_contact pairs [hand_l ~ hand_r] during 0.0s..2.8s exit_blend 0.10s reason "two-handed hilt grip";
  }

  garments { profile: heavy_cloak; thigh_clearance: 0.048m; cape_drag: 0.88; skirt_flare_limit: 58deg; }

  timeline {
    phase "chudan_ready" {
      duration: 0.40s;
      easing: quintic;
      parallel {
        foot.lock(both);
        grip(tightness: 0.94, two_handed: true, hilt_offset: 0.0m);
        macro stance.guard(style: chudan, two_handed: true);
      }
    }
    phase "kesa_giri_slash" {
      duration: 0.80s;
      easing: quintic;
      parallel {
        foot.lock(L);
        foot.step(R, -0.08, 0.0, 0.22);
        grip(tightness: 0.96, two_handed: true, hilt_offset: 0.0m);
        macro strike.slash(side: R, arc: diagonal, two_handed: true, power: 1.0);
        grip.recoil(14.0, -6.0, 4.0);
        event("slash_impact_1", arc: "diagonal");
      }
    }
  }
}
```

---

## 3. CLI & Closed-Loop AI Authoring

```bash
# List all built-in MotionScript macros ($0)
banana2mesh anim macros --json

# Validate foot-lock, SO(3) self+weapon collision, and skinned grip ($0)
banana2mesh anim validate examples/animations/katana_three_hit_kata.b2m.anim \
  --rig valkyrie.glb --weapon katana_4k.glb --json

# Compile & bake a .b2m.anim clip onto any 50-bone character .glb ($0)
banana2mesh anim bake valkyrie.glb examples/animations/katana_three_hit_kata.b2m.anim \
  --weapon katana_4k.glb --weapon-type katana -o valkyrie_kata.glb --json

# Closed-loop AI MotionScript authoring (~$0.002; Gemini writes .b2m.anim -> validates -> self-repairs)
banana2mesh anim ai-author "acrobatic spinning high side kick and 3-point crouch landing" \
  --character valkyrie.glb --ref-sheet master_keyframes_sheet.png -o kick_ai.b2m.anim --json
```
