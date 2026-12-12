# Banana2Mesh - Use Gemini Nano Banana to create 3D assets

**No GPU. No 3D AI model required.** Turn text prompts into `.glb` and `.obj` 3D meshes using Gemini Nano Banana 3 and a fast deterministic C++20 engine.

Banana2Mesh asks a 2D image model (like **Google Gemini Nano Banana 3**) for aligned orthographic views (**Albedo**, **Normal Map**, **Depth Map**) and turns them into a watertight, **UV-textured, tangent-space normal-mapped** 3D mesh on your CPU in ~2–3 seconds using a standalone C++20 engine (Surface Nets + IRLS Gauss-Newton silhouette/MVS refinement + harmonic occlusion inpainting + native glTF 2.0 PNG atlas baking).

| Samurai Katana (`ultra-4k`, $0.34) | Katana Dragon Tsuba Closeup (`3.8×` Top/Bottom) | Samurai Kabuto Helmet (`ultra-4k`, $0.34) | Ornate Broadsword (`standard`, $0.15) |
| :---: | :---: | :---: | :---: |
| ![Samurai Katana 4K](assets/samurai_katana_4k_preview.png) | ![Samurai Katana Dragon Tsuba](assets/samurai_katana_4k_tsuba.png) | ![Samurai Kabuto 4K](assets/samurai_kabuto_4k_preview.png) | ![Medieval Sword](assets/medieval_sword_preview.png) |

*(Also includes [Knight Helmet](assets/knight_helmet_preview.png) and [Copper-Ceramic Teapot](assets/teapot_6view_preview.png).)*

---

## Quickstart (3 Steps)

### 1. Install & Build the C++20 Engine
```bash
git clone https://github.com/eceyener/banana2mesh.git
cd banana2mesh
uv sync
uv run banana2mesh build-cpp
```

### 2. Save Your Gemini API Key (Stored in OS Keyring)
```bash
uv run banana2mesh auth set gemini
```
*(Or set `GEMINI_API_KEY` as an environment variable. You can also use `--provider openrouter` with `banana2mesh auth set openrouter`.)*

### 3. Create a 3D Asset
```bash
uv run banana2mesh gen "a stylized medieval knight steel helmet with bronze trim"
```

That's it! In ~45–60 seconds you get `asset.glb` (ready for Blender, Unity, Godot, Three.js, Windows 3D Viewer) and `asset.obj` in `./output/<asset_name>/`.

---

## Budget & Quality Presets

Pick how much you want to spend per 3D asset (all presets keep spatial thinking enabled):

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

## Modular 3-Part Character Mode (`gen-character`)

Build stylized characters without hair or clothing occlusion by generating separate **`base`**, **`hair`**, and **`outfit`** meshes via chroma-key mannequin alignment, baking per-part **2K/3K UV albedo + tangent-space normal maps**, and merging them into a single multi-node `.glb`:

| Astral Knight (`ultra-4k`, $1.02) | Shrine Swordmaiden (`ultra-4k`, $1.02) | 5-Finger Glove Detail (`ultra-4k` Textured + Clay) | Adventurer Girl (`standard`, $0.45) |
| :---: | :---: | :---: | :---: |
| ![4K Astral Knight](assets/anime_valkyrie_4k_preview.png) | ![4K Shrine Swordmaiden](assets/anime_swordmaiden_4k_preview.png) | ![4K 5-Finger Hand Detail](assets/anime_swordmaiden_4k_hand.png) | ![2K Adventurer Girl](assets/anime_character_3part_preview.png) |

```bash
uv run banana2mesh gen-character "stylized anime RPG adventurer girl" --preset standard
# Or 4K hero character with high spatial thinking + 3K baked UV albedo & normal maps:
uv run banana2mesh gen-character "stylized anime astral knight girl" --preset ultra-4k
```
Each part is reconstructed independently (~3× preset cost) as named glTF nodes (`base`, `hair`, `outfit`) with dedicated PBR materials you can toggle on/off in Banana2Mesh Studio, Blender, Unity, or Godot.

---

## Agent-First 3D Post-Processing Toolkit (`banana2mesh mesh`)

Inspect, render, clean, sculpt, retopologize, unwrap/rebake UVs, and repair `.glb` / `.obj` assets directly from the CLI on CPU (zero GPU or Blender required) with full `--json` contracts and UV-seam-safe canonical geometry:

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

```bash
# Inspect, render with 3D coordinate rulers, heal a 3D spot, decimate to 24k tris, and re-unwrap UVs:
uv run banana2mesh mesh inspect output/samurai_katana_4k/asset.glb --json
uv run banana2mesh mesh render output/samurai_katana_4k/asset.glb --mode closeup --focus-region bottom --annotate -o rulers.png
uv run banana2mesh mesh texture output/samurai_katana_4k/asset.glb --inpaint-region --box 0.03,-0.91,-0.03,0.07,-0.88,0.03 -o healed.glb
uv run banana2mesh mesh retopo healed.glb --target-quads 28000 --all-quad -o allquad.glb --quad-obj allquad.obj
uv run banana2mesh mesh uv unwrap healed.glb --angle-threshold 48 --tex-size 2048 -o clean_uv.glb
```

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
2. **Build the native C++20 Surface Nets binary:**
   ```bash
   uv run banana2mesh build-cpp
   ```
   Verify `cpp/banana2mesh.exe` (Windows) or `cpp/banana2mesh` (macOS/Linux) exists and runs `uv run banana2mesh presets --json`.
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

## What Works Best & Current Limitations (v0.4)

- **Great at:** Hero props, helmets, armor, weapons (including slender swords with automatic zoomed/rotated Top & Bottom `viewScale` registration), furniture, pottery, modular stylized characters (with embedded 2K/3K UV albedo + tangent-space normal maps), game-ready quad-retopo & clean UV rebaking.
- **Current limitations *(planned for future updates)*:** Very thin wispy hair/fur, transparent refractive glass, deeply occluded hollow interiors not visible from the 6 orthographic views, and procedural CAD/parametric hybrid generation (on the v1.0 roadmap).

## License

MIT — see [LICENSE](LICENSE).
