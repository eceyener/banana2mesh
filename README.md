# Banana2Mesh

**Use Gemini Nano Banana 3 to create 3D assets (`.glb` & `.obj`) — no GPU and no 3D AI model required.**

Banana2Mesh asks a 2D image model (like **Google Gemini Nano Banana 3**) for aligned orthographic views (**Albedo**, **Normal Map**, **Depth Map**) and turns them into a watertight, textured 3D mesh on your CPU in ~1–2 seconds using a standalone C++20 engine.

| Medieval Knight Helmet (`standard` 6-view) | Ornate Broadsword (`standard` 6-view) | Copper-Ceramic Teapot (`standard` 6-view) |
| :---: | :---: | :---: |
| ![Knight Helmet](assets/knight_helmet_preview.png) | ![Medieval Sword](assets/medieval_sword_preview.png) | ![Teapot](assets/teapot_6view_preview.png) |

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

## Provider Adapters

| Provider | Description |
| :--- | :--- |
| `gemini` *(default)* | Official `google-genai` SDK (`gemini-nano-banana-3`, native RGBA alpha) |
| `openrouter` | OpenRouter API (`OPENROUTER_IMAGE_MODEL` or `--model`) |
| `local` | Offline `$0` mode using your own 2×2 or 3×2 PNG sheets |
| `omni-toolkit` | Optional local adapter when `OMNI_MEDIA_ROOT` is set |

---

## What Works Best (and Current Limits)

- **Great at:** Hero props, helmets, armor, weapons, furniture, pottery, stylized characters, vehicles, architectural pieces.
- **Not ideal for:** Wispy hair/fur, transparent refractive glass, or deep hollow interiors invisible from outside orthographic cameras.

## License

MIT — see [LICENSE](LICENSE).
