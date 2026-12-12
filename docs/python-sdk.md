# Python SDK Guide (`import banana2mesh as b2m`)

The Banana2Mesh v1.0 Python SDK provides a single, consistent entry point over the C++20 CAD kernel, parametric character generator, hybrid AI-CAD bridge, multi-view Surface Nets reconstructor, and the 19-command CPU mesh toolkit.

```python
import banana2mesh as b2m

print(b2m.__version__)               # "1.0.0"
print(b2m.is_native_core_available()) # True once `banana2mesh build-cpp` has been run
```

## Top-Level Exports

| Symbol | Kind | Purpose |
| :--- | :--- | :--- |
| `b2m.Mesh` | Class | Chainable single-part mesh wrapper (`MeshPart`: `V`, `F`, `N`, `UV`, `TAN`, `COL`, `MaterialData`) |
| `b2m.Scene` | Class | Chainable multi-part 3D scene wrapper (`SceneModel`) |
| `b2m.Studio` | Class | High-level orchestrator for `generate`, `generate_character`, `paint_mesh`, `reconstruct`, `load` |
| `b2m.cad` | Module | Native C++20 CAD & 5-mode CSG kernel (`Solid`, primitives, sweeps, fillets, deformers) |
| `b2m.character` | Module | Alias for `banana2mesh.character_param` (`BodyParams`, `build_character`, `auto_fit_garment`, `apply_transferred_face_normals`) |
| `b2m.hybrid` | Module | Orthographic guide renderer, `GuideCalibration`, direct multi-view UV projection & hybrid orchestration |
| `b2m.BodyParams` | Dataclass | 9-slider parametric anatomy blueprint (`female_anime()`, `male_heroic()`, `stylized_chibi()`) |
| `b2m.PRESETS`, `b2m.get_preset` | Config | Budget presets (`draft`, `standard`, `ultra-4k`, `ultra-8k`) |
| `b2m.reconstruct_mesh`, `b2m.build_cpp` | Functions | Direct C++20 Surface Nets invocation & compilation |
| `b2m.is_native_core_available`, `b2m.find_native_core` | Functions | Native core library discovery |

---

## `b2m.Mesh` — Fluent Single-Part Manipulation

`Mesh` wraps a single `MeshPart` and mutates it cleanly in place for geometry/UV/material steps (returning `self` for chaining) while storing the latest structured diagnostics dict in `mesh.last_report`.

### Construction & Inspection

```python
import numpy as np
import banana2mesh as b2m

# Load from .glb or .obj (first part, or by name/index)
m = b2m.Mesh.load("asset.glb", part=0)

# Or construct from NumPy arrays
V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
F = np.array([[0, 1, 2]], dtype=np.int32)
tri = b2m.Mesh.from_arrays(V, F, name="triangle")

# Or bridge directly from a C++20 CAD Solid
solid = b2m.cad.box(0.5, 0.5, 0.5, bevel=0.04)
m = b2m.Mesh(solid.to_mesh_part(name="beveled_cube"))

print(m.vertices, m.triangles, m.size, m.center)
report = m.inspect(fold_angle_deg=165.0)
print(report["watertight"], report["connected_components"])
```

### Chaining Geometry, Retopo, UVs, Materials & Rendering

```python
from banana2mesh.mesh_toolkit.regions import RegionSpec

(
    m.clean(remove_floaters=True, fix_folds=True)
    .smooth(iterations=3, mode="taubin", preserve_creases_deg=40.0)
    .sculpt("push", sphere=(0.0, 0.2, 0.0, 0.12), falloff=0.03, amount=0.004)
    .symmetry(axis="x", source="+", blend=1.0)
    .decimate(target_tris=12000, preserve_seams=True)
    .retopo(target_quads=4000, all_quad=True, quad_obj_path="out/model_quads.obj")
    .uv_unwrap(angle_threshold_deg=48.0, tex_size=2048, margin_px=6, rebake=True)
    .material(metallic=0.35, roughness=0.40, normal_scale=1.0)
    .transform(ground=True, center_xz=True, normalize_height=1.0)
)

m.render("out/turntable.png", mode="turntable", res=512, shade="pbr")
m.save("out/game_ready.glb")
```

### Spatial Probe & Texture Inpainting

```python
# Millimeter-level surface probe (nearest point, raycast, or cross-section slice)
hit = m.probe(ray=(0.0, 0.5, 2.0, 0.0, 0.0, -1.0))
slc = m.probe(slice_axis="y", slice_value=0.5, slice_band=0.015)

# Color grade, adjust normal strength, or harmonically inpaint a 3D region
m.texture(
    brightness=1.05,
    contrast=1.08,
    normal_strength=1.15,
    inpaint_region=RegionSpec(sphere=(0.0, 0.5, 0.25, 0.05)),
    inpaint_iters=180,
)
```

### Lazy CAD Boolean & Character AutoFit Shortcuts on `Mesh`

`Mesh` exposes convenience bridges that lazily invoke `b2m.cad` and `b2m.character`:

```python
a = b2m.Mesh(b2m.cad.box(0.6, 0.6, 0.6).to_mesh_part(name="base"))
b = b2m.Mesh(b2m.cad.sphere(0.38).to_mesh_part(name="cutter"))

carved = a.difference(b, method="exact_bsp")          # also: .union(), .intersect()
blended = a.smooth_union(b, radius=0.04, resolution=64)

# Auto-fit any garment Mesh onto any body Mesh
fitted_armor = garment_mesh.auto_fit(body_mesh, min_clearance_mm=12.0, relax_iters=8)
print(fitted_armor.last_report["min_clearance_mm"])
```

---

## `b2m.Scene` — Multi-Part Assembly & Hybrid Workflows

`Scene` manages multi-node `.glb` / `.obj` scenes (such as characters with `body`, `hair`, `outfit`, `outfit_metal`, `wings`, or multi-material CAD assemblies).

```python
import banana2mesh as b2m

# Assemble from parts
blade = b2m.Mesh(b2m.cad.box(0.05, 0.9, 0.012, bevel=0.002).to_mesh_part(name="blade"))
guard = b2m.Mesh(b2m.cad.cylinder(0.08, 0.08, 0.02).to_mesh_part(name="guard"))
scene = b2m.Scene.from_parts(blade, guard)

# Access, iterate, filter, and edit individual parts live
scene.part("blade").material(metallic=0.92, roughness=0.22)
scene.part("guard").material(metallic=0.88, roughness=0.30)

# Scene-wide operations with optional part_filter
scene.transform(ground=True, center_xz=True)
scene.inspect()
scene.render("out/assembly.png", mode="turntable", res=512)

# Render pixel-exact orthographic guides ($0)
guides = scene.render_guides("out/guides", layout="6view", tile_res=512)
calib = guides["calibration"]

# Direct multi-view UV projection from any aligned sheets ($0)
scene.project_sheets(
    calib,
    albedo_sheet="out/guides/guide_clay.png",
    normal_sheet="out/guides/guide_normal.png",
    tex_size=1024,
)

# Or run the full AI-conditioned Hybrid Paint / Fuse loop (dry_run=True costs $0)
plan = scene.paint_with_ai(
    "damascus steel blade with engraved gold tsuba guard",
    out_dir="out/hybrid_sword",
    mode="project",
    preset_name="standard",
    dry_run=True,
)
scene.save("out/assembly.glb")
```

---

## `b2m.Studio` — High-Level Pipeline Entry Point

`Studio` stores default `provider`, `preset`, `model`, and `quiet` configuration for end-to-end text-to-3D, modular character generation, hybrid mesh painting, and local C++20 reconstruction.

```python
import banana2mesh as b2m

studio = b2m.Studio(provider="gemini", preset="standard")

# 1. Text -> 3D asset (dry_run=True previews prompts, calls & cost at $0)
plan = studio.generate("a stylized bronze crystal lantern", "out/lantern", dry_run=True)

# 2. Modular 3-part AI character (base + hair + outfit)
char_plan = studio.generate_character("stylized anime valkyrie", "out/valkyrie", dry_run=True)

# 3. Paint or fuse AI PBR textures onto an existing CAD/mannequin mesh
paint_plan = studio.paint_mesh(
    "out/sword.glb",
    "forged obsidian blade with gilded bronze guard",
    out_dir="out/sword_painted",
    mode="project",
    dry_run=True,
)

# 4. Offline deterministic C++20 Surface Nets reconstruction ($0)
recon = studio.reconstruct(
    albedo="sheets/albedo.png",
    normal="sheets/normal.png",
    depth="sheets/depth.png",
    out_prefix="out/recarved",
    grid=256,
    depth_carve=0.35,
)
```

---

## Error Handling & Native Core Availability

- `b2m.cad.CadError` (subclass of `RuntimeError`) is raised whenever a native `b2m_cad_*` call fails; it includes the C++ thread-local error message from `b2m_cad_last_error()`.
- `b2m.character` functions raise `RuntimeError` with `b2m_char_last_error()` details if a native character call fails.
- If `banana2mesh_core` has not been built yet, `b2m.is_native_core_available()` returns `False` and `load_native_core()` instructs you to run `banana2mesh build-cpp`.
- `b2m.cad.Solid` implements RAII cleanup via `__del__` and context-manager (`with b2m.cad.box(...) as s:`) support, or manual `s.close()`.
