---
name: banana2mesh
description: Generate watertight 3D meshes (.glb / .obj) from text prompts or offline orthographic sheets with zero GPU and zero 3D neural weights using the banana2mesh CLI (frontier 2D multimodal views + deterministic C++20 Surface Nets).
---

# Banana2Mesh Agent Skill

Use `banana2mesh` to synthesize watertight, UV-textured, tangent-space normal-mapped 3D props, weapons, helmets, furniture, and modular 3-part characters on any CPU-only machine. All CLI commands support `--json` for deterministic machine parsing.

## 1. Check Authentication First

Before running any paid generation, check which providers have configured credentials (OS keyring or environment variables):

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
  --preset high \
  --out ./output/lantern \
  --dry-run \
  --json
```

## 4. Generate a 3D Mesh (`.glb` + `.obj`)

Run full generation with `--json` to capture structured artifact paths, triangle counts, and elapsed time:

```bash
banana2mesh gen "a stylized medieval bronze crystal lantern" \
  --preset high \
  --provider gemini \
  --out ./output/lantern \
  --json
```

Supported `--provider` values: `gemini`, `openrouter`, `omni-toolkit`.

**Prompting Tips for Clean Orthographic Reconstruction:**
- Describe a **single isolated solid object** (e.g., helmet, teapot, anvil, sword, lantern, stylized chair).
- Avoid requesting transparent glass refraction, wispy hair/fur, thin foliage, or deep occluded internal cavities (orthographic depth maps cannot observe hidden interiors).

## 5. Modular 3-Part Character Mode (`gen-character`)

For stylized characters or avatars where hair and clothing would otherwise self-occlude in a single turnaround, use `gen-character`. It generates separate **`base`**, **`hair`**, and **`outfit`** meshes via chroma-key mannequin alignment (skipping `top,bottom` by default), bakes per-part 2K/3K UV albedo + tangent-space normal maps, and merges them into a single multi-node `.glb` (~3× preset cost):

```bash
# Preview cost & per-part plan ($0)
banana2mesh gen-character "stylized anime RPG adventurer girl" \
  --preset standard \
  --dry-run \
  --json

# Full 3-part modular character generation
banana2mesh gen-character "stylized anime RPG adventurer girl" \
  --preset standard \
  --provider gemini \
  --out ./output/adventurer \
  --json
```

The output `asset.glb` preserves named glTF nodes (`base`, `hair`, `outfit`) so each layer can be toggled independently in Blender, Unity, Godot, or the Banana2Mesh Studio 3D viewport toolbar.

## 6. Offline Reconstruction ($0 API Cost)

If you already have orthographic sheets (from a previous run, Blender render, or external 2D generator), run the C++20 Surface Nets carver directly with zero API calls:

```bash
banana2mesh reconstruct \
  --albedo ./albedo.png \
  --normal ./normal.png \
  --depth ./depth.png \
  --out ./output/recarved \
  --grid 256 \
  --depth-carve 0.35 \
  --tex-size 2048 \
  --json
```

`--normal` and `--depth` are optional; omitting them performs pure visual-hull carving from `--albedo`. Pass `--tex-size 0` to export legacy per-vertex colors (`COLOR_0`) instead of baked UV `baseColorTexture` + `normalTexture`.

## 7. Agent-First 3D Mesh Post-Processing & Visual Inspection (`banana2mesh mesh`)

After `gen` / `reconstruct`, use the built-in CPU post-processing toolkit (`banana2mesh mesh ...`) to inspect topology, render annotated PBR views, clean artifacts, sculpt regions, decimate for game engines, tune PBR materials, and surgically repair UV textures — with zero GPU/Blender dependencies and full `--json` contracts.

**Recommended Agent Loop (`Inspect → Render(--annotate) → Repair → Verify`):**

```bash
# 1) Quantitative topology & spatial diagnostics (UV-seam aware)
banana2mesh mesh inspect ./output/katana/asset.glb --json

# 2) Render multi-angle PBR/Clay/Normals/Wireframe or annotated 3D coordinate rulers
banana2mesh mesh render ./output/katana/asset.glb --mode diagnostic --focus-region widest --zoom 2.8 -o diag.png --json
banana2mesh mesh render ./output/katana/asset.glb --mode closeup --focus-region bottom --zoom 3.5 --annotate --angles "0,0;90,0;0,-89.9" -o rulers.png --json

# 3) Clean topology (strip floaters, degenerates, micro-folds)
banana2mesh mesh clean ./output/katana/asset.glb --fix-folds -o clean.glb --json

# 4) Regional UV-seam-safe smoothing, clipping, hole filling, bilateral symmetry, and precision sculpting
banana2mesh mesh probe ./output/katana/asset.glb --ray 0,0.2,1,0,0,-1 --slice-y -0.402 --json
banana2mesh mesh smooth clean.glb --sphere 0,-0.4,0,0.12 --falloff 0.03 --iters 4 --preserve-creases 35 -o smooth.glb --json
banana2mesh mesh sculpt smooth.glb --op push --sphere 0,-0.4,0.02,0.06 --amount 0.004 -o sculpted.glb --json
banana2mesh mesh sculpt sculpted.glb --op pinch --line 0.04,-0.25,0,0.06,0.70,0 --radius 0.02 --strength 0.3 -o sharp.glb --json
banana2mesh mesh symmetry sharp.glb --axis z --source + --y-range -0.30,0.85 --blend 0.9 -o sym.glb --json
banana2mesh mesh clip sym.glb --y-range -1.0,-0.88 -o clipped.glb --json
banana2mesh mesh fill-holes clipped.glb -o watertight.glb --json

# 5) Curvature-aligned Quad Retopology (quad-dominant or 100% all-quad native .obj + .glb)
banana2mesh mesh retopo clean.glb --target-quads 14000 -o qdom.glb --quad-obj qdom.obj --json
banana2mesh mesh retopo clean.glb --target-quads 28000 --all-quad -o allquad.glb --quad-obj allquad.obj --json

# 6) UV Map Inspection, Clean Angle-Based Unwrap, Repack & World-Space PBR Rebaking
banana2mesh mesh uv inspect clean.glb --json
banana2mesh mesh uv unwrap clean.glb --angle-threshold 48 --tex-size 2048 --margin-px 6 -o clean_uv.glb --json
banana2mesh mesh uv repack clean.glb --tex-size 2048 --margin-px 6 -o repacked.glb --json

# 7) 3D-region harmonic UV texture inpainting, grading, normal-strength, or PNG export/swap
banana2mesh mesh texture clean.glb --inpaint-region --box 0.03,-0.91,-0.03,0.07,-0.88,0.03 --normal-strength 1.15 -o healed.glb --json
banana2mesh mesh texture clean.glb --export-dir ./tex_dump --uv-layout --json

# 8) PBR metallic/roughness tuning, QEM decimation, and game-engine grounding/scaling
banana2mesh mesh material healed.glb --metallic 0.45 --roughness 0.32 -o mat.glb --json
banana2mesh mesh decimate mat.glb --target-tris 24000 -o game.glb --json
banana2mesh mesh transform game.glb --ground --center-xz --normalize-height 1.0 -o final.glb --json

# 9) Multi-step atomic JSON recipe in one load/save pass
banana2mesh mesh pipeline ./output/katana/asset.glb --ops recipe.json -o final.glb --json

# 10) Multi-part GLB split / merge / GLB↔OBJ convert
banana2mesh mesh split ./output/character/asset.glb --out-dir ./parts --json
banana2mesh mesh merge base=parts/base.glb hair=parts/hair.glb outfit=parts/outfit.glb -o merged.glb --json
banana2mesh mesh convert final.glb -o final.obj --json
```

**Key Agent Tips:**
- Always pass `--annotate` on orthographic `render` panels (`0,0`, `90,0`, `0,-89.9`) to read exact world `(X, Y, Z)` coordinates directly off the image before calling regional `--box` / `--sphere` edits (`smooth`, `clip`, `texture --inpaint-region`).
- `smooth`, `clean`, and `decimate` operate over canonical 3D positions / locked UV seams so glTF UV chart boundaries never tear open.
- On multi-part character GLBs, pass `--part base`, `--part hair`, or `--part outfit` to target one layer while preserving all other nodes untouched.

## 8. Launch the Minimal 3D Studio UI

To let the user inspect meshes interactively (Textured / Clay Normals / Wireframe, plus live `Base` / `Hair` / `Outfit` layer toggles on multi-part characters) and re-carve C++ parameters live at `$0`:

```bash
banana2mesh serve
```

Default URL: `http://127.0.0.1:8765` (pass `--port <N>` if needed).
