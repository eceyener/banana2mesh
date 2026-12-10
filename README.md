# Banana2Mesh

**Zero GPU. Zero 3D neural weights.** Pure frontier 2D multimodal orthographic views + deterministic C++20 Surface Nets.

![Banana2Mesh 6-View C++20 3D Reconstruction Preview](assets/teapot_6view_preview.png)

Banana2Mesh turns a text prompt into a watertight, vertex-colored `.glb` and `.obj` mesh on any CPU-only machine. Instead of hosting multi-gigabyte 3D diffusion or Gaussian splatting weights on a GPU, it delegates spatial understanding to frontier 2D image models (generating aligned orthographic **Albedo**, **Normal**, and **Depth** sheets) and fuses them locally in ~250 ms using a standalone, zero-dependency C++20 voxel carver.

```text
Text Prompt
   │
   ▼  (1–3 multimodal API calls: Gemini / OpenRouter / Omni-Toolkit)
Orthographic Sheets: Albedo (RGBA) + Normal Map + Depth Map
   │
   ▼  (Deterministic C++20 Surface Nets on CPU, ~250 ms, $0 re-carve)
Watertight 3D Mesh: asset.glb + asset.obj
```

---

## Budget Presets

Pick the cost/fidelity trade-off per asset—from `$0.034` visual-hull drafts to 4K/8K 6-view hero props (all presets keep spatial thinking enabled):

| Preset | Views | Sheet Resolution | Thinking | API Calls | Passes | Default Grid / Carve | Est. Cost (USD) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`draft`** | 4-view (`2×2`) | `1K` | `medium` | 1 | Albedo only (Visual Hull) | `160³` / `0.00` | **~$0.034** |
| **`standard`** *(default)* | 6-view (`3×2`) | `2K` | `medium` | 3 | Albedo + Normal + Depth | `224³` / `0.35` | **~$0.15** |
| **`ultra-4k`** | 6-view (`3×2`) | `4K` | `high` | 3 | Albedo + Normal + Depth | `288³` / `0.40` | **~$0.34** |
| **`ultra-8k`** | 6-view (`3×2`) | `8K` | `high` | 3 | Albedo + Normal + Depth | `320³` / `0.40` | **~$1.02** |

> Re-carving an existing sheet with new voxel resolution or depth-carving weights runs locally in C++20 and costs **$0.00**.

---

## Provider Adapters & OS Keyring Auth

Banana2Mesh supports four provider modes out of the box:

| Provider | Mode | Description |
| :--- | :--- | :--- |
| **`gemini`** | Direct API | Native Google Gemini multimodal image generation |
| **`openrouter`** | Proxy API | OpenRouter unified endpoint for multimodal image models |
| **`omni-toolkit`** | Local Bridge | Routes through an existing local `omni-toolkit` vault/bridge |
| **`local`** | Offline (`$0`) | Reconstructs existing orthographic sheets via `reconstruct` with zero network calls |

### Storing Credentials Securely

Keys are stored in your native OS Keyring (Windows Credential Manager, macOS Keychain, Linux Secret Service) rather than plaintext config files:

```bash
# Store an API key securely in the OS Keyring
banana2mesh auth set gemini
banana2mesh auth set openrouter

# Verify active providers (safe for scripts & AI agents)
banana2mesh auth status --json
```

Environment variable fallbacks (`GEMINI_API_KEY`, `OPENROUTER_API_KEY`) are also respected in CI/headless environments.

---

## Installation & Build

### 1. Build the C++20 Surface Nets Engine

Requires a C++20 compiler (`MSVC`, `g++`, or `clang++`) and `cmake` (3.16+):

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
```

Prebuilt binaries for `windows-x64`, `linux-x64`, and `macos-arm64` are also built automatically in GitHub Actions (`.github/workflows/build.yml`).

### 2. Install the Python CLI

```bash
pip install -e .
```

---

## Agent-First CLI Examples

Every command supports `--json` for clean, structured output that AI coding agents and pipelines can parse directly.

### Preview Cost (`--dry-run`)

```bash
banana2mesh gen "a stylized medieval bronze crystal lantern" \
  --preset high \
  --dry-run \
  --json
```

### Generate a 3D Asset (`.glb` + `.obj`)

```bash
banana2mesh gen "a stylized medieval bronze crystal lantern" \
  --preset high \
  --provider gemini \
  --out ./output/lantern \
  --json
```

### Reconstruct Offline Sheets (`$0`)

```bash
banana2mesh reconstruct \
  --albedo ./output/lantern/albedo.png \
  --normal ./output/lantern/normal.png \
  --depth ./output/lantern/depth.png \
  --out ./output/lantern_recarved \
  --grid 256 \
  --depth-carve 0.40 \
  --json
```

### Launch the Minimal 3D Studio UI

Inspect meshes in a dark-studio Three.js viewport (Textured, Clay Normals, Wireframe) and re-carve C++20 parameters interactively at `$0`:

```bash
banana2mesh serve
# Open http://127.0.0.1:8765
```

---

## Antigravity Plugin

This repository ships as a ready-to-use **Antigravity Plugin** (`plugin.json` + `skills/banana2mesh/SKILL.md`).

To enable the `banana2mesh` agent skill in Antigravity, clone or symlink this repository into your plugins directory:

```bash
# macOS / Linux
ln -s /path/to/banana2mesh ~/.gemini/config/plugins/banana2mesh

# Windows (PowerShell)
New-Item -ItemType SymbolicLink -Path "$env:USERPROFILE\.gemini\config\plugins\banana2mesh" -Target "C:\path\to\banana2mesh"
```

Once installed, agents automatically know how to check `auth status --json`, select budget presets, preview spend with `--dry-run`, generate `.glb`/`.obj` assets, and reconstruct offline sheets.

---

## Honest Engineering Limitations

Orthographic visual-hull + depth-carving reconstruction is fast, deterministic, and GPU-free, with clear geometric boundaries:

- **Where it excels:** Solid hero props, weapons, shields, helmets, stylized furniture, ceramics/pottery, vehicles, architectural trims, and mechanical hard-surface parts with clear silhouettes.
- **Where orthographic projection struggles:**
  - **Thin hair, fur, grass, and wispy foliage:** Sub-voxel strands break up or thicken during Surface Nets extraction.
  - **Transparent glass & refractive surfaces:** Alpha masks and depth maps assume opaque surfaces; clear glass loses silhouette contrast.
  - **Deep internal cavities & heavily occluded concavities:** Any pocket hidden from all 6 cardinal orthographic axes (`±X, ±Y, ±Z`) cannot be carved away.
  - **Exact metric CAD tolerances:** Cross-view alignment depends on the 2D model's orthographic consistency; expect stylized/game-ready fidelity rather than sub-millimeter engineering CAD.

---

## License

MIT License — see [LICENSE](LICENSE).
