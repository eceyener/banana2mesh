# Hybrid AI ↔ CAD Guide Workflow (`banana2mesh.hybrid`)

Pure text-to-3D generation struggles with exact dimensions, crisp mechanical symmetry, and anatomical finger/joint accuracy. Pure procedural CAD and parametric mannequins have exact geometry, but lack hand-painted PBR surface storytelling.

`banana2mesh.hybrid` bridges both worlds with **pixel-locked orthographic guide conditioning**:

```text
  CAD Solid / Parametric Character / Existing .glb/.obj
                          │
                          ▼  render_ortho_guides()  ($0, CPU)
  guide_clay.png + guide_normal.png + guide_depth.png + guide_mask.png
                  + guide_calibration.json
                          │
                          ▼  Nano Banana 3 conditioned on guide_clay.png
         Pixel-Locked Albedo (+ Normal / Depth) Sheets
                 │                            │
    mode="project"                            │ mode="fuse"
    (Zero Voxelization Loss)                  │ (3D Surface Relief Carving)
                 ▼                            ▼
   project_multiview_to_mesh()      mask_sheet_with_guide() + C++20 Surface Nets
   Direct UV Albedo + Tangent       Carves organic 3D displacement onto the
   Normal Baking + Harmonic Fill    locked guide silhouette
                 │                            │
                 └──────────┬─────────────────┘
                            ▼
                asset.glb + asset.obj
```

---

## 1. Choosing Between `mode="project"` and `mode="fuse"`

| Property | `mode="project"` *(default)* | `mode="fuse"` |
| :--- | :--- | :--- |
| **Input geometry preserved?** | **100% exact** — zero voxelization, sharp CAD edges & 5-finger hands stay untouched | Replaced by watertight C++20 Surface Nets mesh locked to the guide silhouette |
| **3D relief carving** | Encoded in baked **Tangent-Space Normal Map** | Physically carved into 3D triangle geometry via Depth + Normal Surface Nets |
| **Default API calls (`standard`)** | **2 calls** (Albedo + Normal; depth disabled by default) | **3 calls** (Albedo + Normal + Depth) |
| **Best for** | Hard-surface weapons, props, mechanical CAD, articulated parametric characters with exact `rig_profile` | Turning coarse CAD/mannequin blockouts into sculpted organic statues, ornate relief armor, or weathered stone |

---

## 2. Step 1 — Pixel-Exact Orthographic Guides (`render_ortho_guides`)

`render_ortho_guides` supports four calibrated orthographic layouts (`4view` 2×2 Front/Right/Back/Top, `6view` 3×2 Front/Right/Back/Left/Top/Bottom, `4view_horiz` 2×2 full-height character Front/Right/Back/Left with zero wasted Top/Bottom resolution, and `4view_head` 2×2 Front/+32°/-32°/Back portrait framing with optional `focus_bbox`) using the exact camera bases of `cpp/banana2mesh.cpp` and a single global `px_per_world` fitting `max_extent` cleanly to `fill_ratio = 0.90` of each tile.

```python
import banana2mesh as b2m

scene = b2m.Scene.load("sword_cad.glb")
res = b2m.hybrid.render_ortho_guides(
    scene.model,
    out_dir="out/guides",
    layout="6view",        # "4view" (2x2) or "6view" (3x2)
    tile_res=512,          # 512 -> 1536x1024 (6view) or 1024x1024 (4view)
    fill_ratio=0.90,
)
calib = res["calibration"]          # GuideCalibration instance
print(res["paths"])                 # clay, normal, depth, mask, calibration JSON
```

Generated files in `out/guides/`:
- `guide_clay.png`: RGBA neutral studio clay turnaround (transparent background) used as the visual conditioning input to Nano Banana 3.
- `guide_normal.png`: OpenGL camera-space normal sheet (`RGB = N_cam * 0.5 + 0.5`, lavender `(128, 128, 255)` background).
- `guide_depth.png`: High-contrast per-view linear Z-depth (`255` nearest foreground, `35` farthest foreground rim, `0` background).
- `guide_mask.png`: Binary alpha silhouette mask (`255` foreground, `0` background).
- `guide_calibration.json`: Serializable `GuideCalibration` (`GuideCalibration.from_dict(json.loads(...))`) recording `center`, `bbox_min`, `bbox_max`, `max_extent`, `px_per_world`, `fill_ratio`, and `view_specs`.

---

## 3. Step 2 — Direct Multi-View UV Projection (`project_multiview_to_mesh`)

`project_multiview_to_mesh` bakes any calibrated 4-view or 6-view Albedo sheet (plus optional camera-space Normal sheet) directly onto the target mesh's UV atlas:

1. Auto-unwraps any part missing UVs or having overlapping/out-of-bounds CAD UVs (`unwrap_if_missing=True`, or `force_unwrap=True`) using zero-fold, orientation-preserving charts (`flipped_uv_tris = 0`).
2. Rasterizes whole-scene exact orthographic z-buffers and per-pixel part ownership IDs (`out_part_id`) for cross-part and self-occlusion visibility testing, with optional `occluder_margin_px` depth-aware + grazing-angle (`ndotv < 0.68`) silhouette guards that prevent hair strands or armor edges from bleeding onto adjacent skin parts.
3. Rasterizes each part's `(P, N, T, B)` UV G-buffer at `tex_size × tex_size`.
4. Blends visible front-facing camera samples using angular weights $w_v = \max(0, \mathbf{n} \cdot \mathbf{d}_v)^{\text{angle\_power}} \cdot \alpha_v$ (default `angle_power=4.0`), with optional `overlay_existing=True` for multi-pass portrait super-resolution.
5. Transforms blended world-space normals back into each part's exact tangent frame `(T, B, N)` for glTF 2.0 `normalTexture`.
6. Fills self-occluded UV texels via seeded harmonic diffusion (`inpaint_iters=160`) and bleeds chart gutters (`dilate_passes=6`) to prevent mipmap seams.

```python
import json
from pathlib import Path
import banana2mesh as b2m

scene = b2m.Scene.load("sword_cad.glb")
calib = b2m.hybrid.GuideCalibration.from_dict(
    json.loads(Path("out/guides/guide_calibration.json").read_text(encoding="utf-8"))
)

report = b2m.hybrid.project_multiview_to_mesh(
    scene.model,
    calib,
    albedo_sheet="out/painted/albedo.png",
    normal_sheet="out/painted/normal.png",
    tex_size=2048,
    unwrap_if_missing=True,
)
scene.save("out/sword_textured.glb")
```

---

## 4. End-to-End Orchestrator (`run_hybrid_guided_generation`)

Run all three steps (render guides → pixel-locked Nano Banana 3 conditioning → `project` or `fuse`) in one call via Python or CLI:

### Python SDK

```python
import banana2mesh as b2m

# Preview plan, prompts & cost at $0
plan = b2m.hybrid.run_hybrid_guided_generation(
    guide_mesh_path="out/sword_cad.glb",
    prompt="damascus steel katana blade with hammered bronze dragon guard and black silk tsuka wrap",
    out_dir="out/sword_hybrid",
    mode="project",          # or "fuse"
    preset_name="standard",
    provider_name="gemini",
    tex_size=2048,
    guide_tile_res=512,
    dry_run=True,
)
print(plan["api_calls"], plan["est_cost_usd"])
```

You can also invoke it directly from `Scene.paint_with_ai(...)` or `Studio.paint_mesh(...)`.

### CLI Equivalents

```bash
# 1) Render pixel-locked guides only ($0)
banana2mesh hybrid guides sword_cad.glb --out ./guides --layout 6view --tile-res 512 --json

# 2) Project existing calibrated sheets directly onto mesh UVs ($0)
banana2mesh hybrid project sword_cad.glb \
  --calibration ./guides/guide_calibration.json \
  --albedo ./albedo.png \
  --normal ./normal.png \
  --tex-size 2048 \
  -o sword_projected.glb --json

# 3) Full Guide -> Nano Banana 3 -> Direct UV Project (preview with --dry-run first)
banana2mesh hybrid paint sword_cad.glb \
  "damascus steel blade with gilded bronze guard" \
  --mode project --preset standard --out ./out_hybrid --dry-run --json

# 4) Shortcut via `banana2mesh gen --guide-mesh`
banana2mesh gen "damascus steel blade with gilded bronze guard" \
  --guide-mesh sword_cad.glb --hybrid-mode fuse \
  --preset standard --out ./out_fused --dry-run --json
```

---

## 5. 2-Pass Hybrid Character Studio (`banana2mesh hybrid character`)

For studio-grade anime/stylized characters with exact 5-finger hands, zero garment poke-through, and 4K eyes/hair/armor at **3× lower API cost** (`~$0.34` at `ultra-4k` vs `$1.02` for pure-AI `gen-character`), use `hybrid character` (`run_hybrid_character_generation`):

1. **Parametric Assembly + AutoFit (`$0`)**: Builds the C++20 parametric body with `separate_head=True`, wide A-pose (`a_pose_deg=26.0`), `SpatialBodyGrid` AutoFit (`min_clearance_mm >= 12.0 mm`), and exact `rig_profile.json`.
2. **Pass 1 (`4view_horiz` Full Body)**: Renders a semantic-clay 2×2 Front/Right/Back/Left guide -> Nano Banana 3 pixel-locked Albedo + Normal -> projects onto clean zero-fold 2K UVs for `head`, `body`, `hair`, `outfit`, and `outfit_metal` (`occluder_margin_px=3`).
3. **Pass 2 (`4view_head` Super-Resolution Portrait)**: Renders a tight Front/`+32°`/`-32°`/Back portrait guide from the Pass-1 textured head+shoulders -> Nano Banana 3 4K portrait pass -> clean Pass-2 bake onto `head` (`occluder_margin_px=5`) + overlay onto `hair` and `outfit_metal` + pure transferred smooth-ellipsoid vertex normals (`blend=0.88`) on `head`.

```bash
# Preview plan & cost ($0)
banana2mesh hybrid character \
  "stylized anime Celestial Valkyrie knight girl with sapphire eyes, silver-lavender braided hair, ivory-and-gold breastplate, midnight-navy pleated skirt and twin-winged mantle" \
  --preset female_anime --hair braided_long --outfit valkyrie_armor --crown \
  --quality ultra-4k --out ./output/valkyrie_4k --dry-run --json
```

---

## 6. Offline Zero-Cost Local Provider Testing

Because `run_hybrid_guided_generation` supports `provider_name="local"` with `albedo_file`, `normal_file`, and `depth_file`, you can test or script deterministic CI pipelines using pre-rendered or externally painted 2D sheets at `$0` API cost.
