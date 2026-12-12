# Agent-First Mesh Post-Processing Toolkit (`banana2mesh mesh`)

`banana2mesh mesh` provides **19 CPU-only, zero-GPU, zero-Blender subcommands** for inspecting, rendering, repairing, sculpting, retopologizing, unwrapping, texturing, and packaging `.glb` and `.obj` assets. Every command emits deterministic `--json` output and respects UV-seam-safe canonical geometry so glTF texture seams never tear open.

---

## The Recommended Agent Visual-Verification Loop

```text
Inspect (--json) ──► Render (--mode diagnostic / --annotate) ──► Repair (clean / sculpt / inpaint)
       ▲                                                                       │
       └────────────── Verify (inspect + render) ◄── Retopo / UV / Transform ◄─┘
```

1. **Inspect** quantitatively (`mesh inspect --json`) to detect floating islands, non-manifold edges, micro-folds (`>165°`), missing UVs, or off-ground pivots.
2. **Render with world coordinate rulers** (`mesh render --mode closeup --annotate`) to read exact `(X, Y, Z)` coordinates directly off the PNG before issuing regional `--box`, `--sphere`, `--y-range`, or `--plane` edits.
3. **Repair** surgically (`clean`, `smooth`, `sculpt`, `symmetry`, `clip`, `fill-holes`, `texture --inpaint-region`).
4. **Retopo & UV** (`retopo --all-quad`, `uv unwrap`, `decimate`, `material`, `transform --ground --center-xz`).
5. **Verify** with a final `inspect` + `render` pass.

---

## Complete 19-Subcommand Reference

| # | Subcommand | Purpose & Key Flags |
| :---: | :--- | :--- |
| 1 | `mesh inspect` | Topology health (watertightness, boundary/non-manifold edges, connected islands, micro-folds `--fold-angle 165`), bbox, PBR materials, and repair hints. |
| 2 | `mesh render` | CPU PBR / Clay / Normals / Wireframe sheets (`--mode turntable\|ortho6\|diagnostic\|closeup`, `--shade pbr\|clay\|normals\|wireframe`, `--angles`, `--focus-point`, `--focus-region top\|bottom\|widest\|box:...`, `--zoom`, **`--annotate`**). |
| 3 | `mesh probe` | Exact millimeter-level surface query: `--point x,y,z` (nearest point), `--ray ox,oy,oz,dx,dy,dz` (Möller–Trumbore raycast), or cross-section slice (`--slice-x`, `--slice-y`, `--slice-z`, `--slice-band`). |
| 4 | `mesh clean` | Drop floating islands (`--min-component-ratio`, `--keep-largest`, `--keep-floaters`), strip degenerate/duplicate tris (`--keep-degenerate`), relax micro-folds (`--fix-folds`, `--fold-angle`, `--fold-iters`), UV-safe spatial `--weld`, and recompute normals/tangents. |
| 5 | `mesh smooth` | Volume-preserving `--mode taubin` (`--lam 0.50`, `--mu -0.53`) or `laplacian` smoothing with `--iters`, `--preserve-creases <deg>`, and full 3D region/falloff masks. |
| 6 | `mesh sculpt` | 7 UV-seam-safe local brushes (`--op push\|pull\|move\|flatten\|pinch\|sharpen\|crease`) controlled by `--amount`, `--strength`, `--iters`, `--delta dx,dy,dz`, `--line x0,y0,z0,x1,y1,z1`, `--radius`, and 3D region masks. |
| 7 | `mesh symmetry` | Enforce bilateral symmetry across `--axis x\|y\|z` from `--source +\|-`, `--plane-offset`, `--blend`, `--max-dist`, optionally masked to a 3D region. |
| 8 | `mesh clip` | Delete triangles inside a 3D region (`--box`, `--sphere`, `--y-range`, `--plane`), or keep only the inside with `--invert`. |
| 9 | `mesh fill-holes` | Detect closed open boundary loops up to `--max-edges 128`, cap them cleanly, and recompute normals/tangents. |
| 10 | `mesh decimate` | UV-seam-locked Garland-Heckbert QEM polygon reduction (`--target-tris` or `--ratio`, optional `--allow-seam-collapse`). |
| 11 | `mesh retopo` | Curvature-aligned quad retopology (`--target-quads`, `--crease-angle 42`, **`--all-quad`** for 100% pure all-quad SubD + shrinkwrap, `--no-shrinkwrap`, `--quad-obj` for native quad `.obj` export). |
| 12 | `mesh uv` | Three sub-actions: `uv inspect` (islands, coverage %, flipped/OOB UVs, stretch), `uv unwrap` (`--angle-threshold 48`, `--min-chart-faces 8`, `--tex-size 2048`, `--margin-px 6`, `--no-rebake`), and `uv repack` (`--tex-size`, `--margin-px`, `--no-rebake`). |
| 13 | `mesh transform` | Exact 3D transforms: `--center`, `--center-xz`, `--ground` (`min_y = 0`), `--normalize-height`, `--translate tx,ty,tz`, `--rotate rx,ry,rz`, `--scale s\|sx,sy,sz`. |
| 14 | `mesh material` | Tune glTF 2.0 PBR material factors: `--metallic`, `--roughness`, `--normal-scale`, `--double-sided true\|false`, `--base-color r,g,b,a`, `--name`. |
| 15 | `mesh texture` | Extract embedded PNGs (`--export-dir`, `--uv-layout`), hot-swap PNGs (`--replace-albedo`, `--replace-normal`), color-grade (`--brightness`, `--contrast`, `--saturation`, `--gamma`, `--sharpen`), scale `--normal-strength`, or **3D-region harmonic UV inpainting** (`--inpaint-region`, `--inpaint-dilate`, `--inpaint-iters`, `--skip-normal-inpaint`). |
| 16 | `mesh split` | Split a multi-part `.glb` into standalone per-part `.glb` files in `--out-dir`. |
| 17 | `mesh merge` | Merge multiple `.glb` parts (`name=path.glb` or `path.glb`) into one multi-node `.glb`. |
| 18 | `mesh convert` | Convert cleanly between `.glb` and `.obj` (+ `.mtl` & PNG textures). |
| 19 | `mesh pipeline` | Execute an ordered JSON array of operations (`--ops recipe.json` or inline JSON string) in a single load/save cycle. |

---

## 3D Region Selectors (Shared by `smooth`, `sculpt`, `symmetry`, `clip`, `texture`)

Every regional command accepts composable spatial selectors (negative coordinates work cleanly without needing `--flag=...` quoting thanks to CLI arg normalization):

- `--part <name|index,...>` — Target specific glTF nodes (e.g., `--part body,outfit`).
- `--box xmin,ymin,zmin,xmax,ymax,zmax` — Axis-aligned bounding box.
- `--sphere cx,cy,cz,radius` — Spherical brush/mask volume.
- `--y-range ymin,ymax` — Horizontal height slab.
- `--plane nx,ny,nz,d` — Half-space $\mathbf{n}\cdot\mathbf{p} + d \le 0$.
- `--falloff <dist>` — Smooth cosine feather distance in world units.
- `--invert` — Invert the spatial mask.

---

## Single-Pass JSON Pipeline Example (`mesh pipeline`)

Supported `op` values inside `recipe.json`: `clean`, `smooth`, `clip`, `decimate`, `transform`, `material`, `texture`, `sculpt`, `symmetry`, `fill-holes`, `retopo`, `uv-unwrap`, `uv-repack`.

```json
[
  {"op": "clean", "fix_folds": true, "min_component_ratio": 0.005},
  {"op": "smooth", "iters": 3, "mode": "taubin", "preserve_creases": 42.0},
  {"op": "retopo", "target_quads": 12000, "all_quad": true},
  {"op": "uv-unwrap", "angle_threshold": 48.0, "tex_size": 2048},
  {"op": "material", "metallic": 0.4, "roughness": 0.35},
  {"op": "transform", "ground": true, "center_xz": true, "normalize_height": 1.0}
]
```

```bash
banana2mesh mesh pipeline raw_asset.glb --ops recipe.json -o game_ready.glb --json
```
