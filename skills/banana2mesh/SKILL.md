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

## 7. Launch the Minimal 3D Studio UI

To let the user inspect meshes interactively (Textured / Clay Normals / Wireframe, plus live `Base` / `Hair` / `Outfit` layer toggles on multi-part characters) and re-carve C++ parameters live at `$0`:

```bash
banana2mesh serve
```

Default URL: `http://127.0.0.1:8765` (pass `--port <N>` if needed).
