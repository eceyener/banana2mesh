# Procedural CAD & 5-Mode CSG Kernel (`banana2mesh.cad`)

The Banana2Mesh C++20 CAD kernel is a zero-dependency constructive solid geometry engine exposed through a pure **C11 ABI** (`b2m_cad_*`) and wrapped in Python as `banana2mesh.cad` (`b2m.cad`). Every primitive and CSG boolean is engineered to produce watertight, manifold meshes with positive signed volume (`is_closed == True`, `defect_edges == 0`).

```python
import banana2mesh as b2m

body = b2m.cad.box(0.6, 0.4, 0.4, bevel=0.03)
bore = b2m.cad.cylinder(0.12, 0.12, 0.8, segs=32).rotate(90, 0, 0)
part = body.difference(bore, method="exact_bsp")

st = part.stats()
print(st)  # SolidStats(is_closed=True, defect_edges=0, signed_volume=..., vertices=..., triangles=...)
part.save("bracket.glb", name="bracket")
```

---

## 1. Primitives & Constructive Solids

| Function | Signature | Description |
| :--- | :--- | :--- |
| `box` | `box(sx=1.0, sy=None, sz=None, *, bevel=0.0)` | Centered box of extents `(sx, sy, sz)` (defaults to cube if `sy`/`sz` omitted) with optional edge/corner bevel. |
| `sphere` | `sphere(radius=0.5, segs=32, rings=16)` | Watertight UV sphere centered at origin. |
| `cylinder` | `cylinder(r_bot=0.5, r_top=None, height=1.0, segs=32)` | Cylinder or frustum/cone along `+Y` centered at origin (`r_top` defaults to `r_bot`). |
| `capsule` | `capsule(radius=0.25, height=1.0, segs=24, rings=16)` | Watertight capsule along `+Y` with total height `height` and hemispherical end-cap `radius`. |
| `torus` | `torus(major_r=0.5, minor_r=0.15, major_segs=36, minor_segs=18)` | Watertight torus in the XZ plane around `+Y`. |
| `extrude` | `extrude(polygon_xy, height=1.0, bevel=0.0)` | Extrudes a simple 2D `(N, 2)` XY polygon along `Z` in `[-height/2, +height/2]` with optional bevel. |
| `revolve` | `revolve(profile_rz, segs=32, arc_deg=360.0)` | Revolves a 2D `(N, 2)` `(radius, y)` profile around `+Y` by `arc_deg` degrees. |
| `sweep` | `sweep(path_xyz, profile_xy, scales=None, *, closed_path=False, cap_ends=True)` | Sweeps a closed 2D `(M, 2)` profile along a 3D `(N, 3)` polyline using twist-free **Bishop rotation-minimizing frames** (RMF) with optional per-station `scales`. |
| `blade_profile` | `blade_profile(width=0.05, thickness=0.008, *, kind="diamond", fuller_width=0.0, fuller_depth=0.0, n=16)` | Generates a CCW `(n, 2)` float32 cross-section for `sweep()`. `kind`: `"lenticular"`, `"diamond"`, or `"hollow"`, with optional central fuller groove. |
| `crystal` | `crystal(radius=0.5, seed=42, n_planes=0)` | Convex faceted crystal via half-space intersection (Wulff point-group preset when `n_planes <= 0`, or `n_planes` seeded planes). |
| `text` | `text(content, height=0.2, depth=0.04, stroke_width=0.0)` | Extruded 3D lettering from the built-in Roman capital stroke font (`stroke_width=0.0` picks proportional default). |
| `from_mesh_part` | `from_mesh_part(part)` | Imports any `MeshPart` (from `.glb`/`.obj` or `mesh_toolkit`) into a native `Solid`. |
| `merge` | `merge(solids)` | Concatenates multiple `Solid` objects into a single multi-shell `Solid` without boolean clipping. |

### Example: Sweeping a Curved Fullered Blade

```python
import numpy as np
import banana2mesh as b2m

t = np.linspace(0.0, 1.0, 24, dtype=np.float32)
path = np.column_stack([0.04 * t**2, 0.85 * t, np.zeros_like(t)])
scales = np.where(t < 0.82, 1.0 - 0.12 * t, np.maximum(0.04, (1.0 - t) / 0.18 * 0.90))
prof = b2m.cad.blade_profile(0.044, 0.008, kind="diamond", fuller_width=0.014, fuller_depth=0.0015, n=16)

blade = b2m.cad.sweep(path, prof, scales=scales, cap_ends=True)
assert blade.stats().is_closed
```

---

## 2. Transforms & Pattern Arrays

All `Solid` transforms return a **new** immutable `Solid` (leaving the original untouched):

- `solid.transform(translate=(tx, ty, tz), rotate=(rx, ry, rz), scale=(sx, sy, sz))`
- `solid.translate(tx, ty=0.0, tz=0.0)` (also accepts a 3-sequence)
- `solid.rotate(rx, ry=0.0, rz=0.0)` — Euler degrees applied `Rx` → `Ry` → `Rz`
- `solid.scale(sx, sy=None, sz=None)` — uniform scalar or 3-axis scale
- `solid.mirror(axis="x", merge_original=True)` — mirror across `"x"`, `"y"`, or `"z"`
- `solid.polar_array(count, axis="y", radius_offset=0.0)` — radially instance `count` copies around `axis`
- `solid.clone()` — deep native copy

---

## 3. 5-Mode CSG Boolean Engine

The kernel implements **5 complementary boolean solvers** behind `solid.boolean(other, op=..., method=..., resolution=..., blend_radius=..., fillet=...)`:

| Method (`method=`) | C Enum | Algorithm | Best Used For |
| :--- | :--- | :--- | :--- |
| `"auto"` *(default)* | `B2M_CAD_METHOD_AUTO` | Automatic dispatch (`exact_bsp` / `arrangements` / `sdf_blend` when `blend_radius > 0`) | General CSG with zero boilerplate |
| `"exact_bsp"` | `B2M_CAD_METHOD_EXACT_BSP` | Exact binary space partitioning with predicate-exact plane splits | Crisp polyhedral primitives, hard-surface cuts, exact planar intersections |
| `"arrangements"` | `B2M_CAD_METHOD_ARRANGEMENTS` | Triangle-triangle arrangement + Fast Winding Number (FWN) classification | Complex curved meshes, overlapping sweeps, self-touching shells |
| `"dual_contour"` | `B2M_CAD_METHOD_DUAL_CONTOUR` | Hermite SDF + QEF Dual Contouring (`resolution`, e.g. `48..128`) | Guaranteed watertight manifold extraction preserving sharp features |
| `"sdf_blend"` | `B2M_CAD_METHOD_SDF_BLEND` | Exact Mesh SDF + dihedral-aware smooth fillet + QEF Dual Contouring | Smooth organic/machined fillets and chamfers along boolean seams |

### Operator & Method Shortcuts

```python
# Operator overloads use method="auto"
u = a | b          # union
d = a - b          # difference (a minus b)
i = a & b          # intersection

# Explicit method selection
u_bsp = a.union(b, method="exact_bsp")
d_arr = a.difference(b, method="arrangements")
i_dc  = a.intersection(b, method="dual_contour", resolution=64)
```

---

## 4. Dihedral-Angle-Aware SDF Fillets (`sdf_blend`)

Unlike naive polynomial smooth-min blends that bloat flat or grazing surfaces, `banana2mesh.cad` supports **4 fillet profiles** with dihedral-angle awareness:

| Fillet (`fillet=`) | C Enum | Profile Geometry |
| :--- | :--- | :--- |
| `"poly_smin"` | `B2M_CAD_FILLET_POLY_SMIN` | Classic quadratic polynomial smooth-min blend (fast organic rounding) |
| `"rolling_ball"` *(default)* | `B2M_CAD_FILLET_ROLLING_BALL` | Constant-radius circular rolling-ball fillet adjusted by local dihedral angle |
| `"chamfer"` | `B2M_CAD_FILLET_CHAMFER` | Crisp 45° planar machined chamfer along the boolean seam |
| `"c2_quintic"` | `B2M_CAD_FILLET_C2_QUINTIC` | $C^2$-continuous quintic curvature-matched fillet (zero highlight kink) |

```python
filleted_union = a.smooth_union(b, radius=0.05, fillet="rolling_ball", resolution=64)
chamfered_cut  = a.smooth_difference(b, radius=0.04, fillet="chamfer", resolution=64)
c2_intersect   = a.smooth_intersection(b, radius=0.04, fillet="c2_quintic", resolution=64)
```

---

## 5. Deformers, Procedural Displacement & QEF Remeshing

### Space Deformers (`axis` in `"x"`, `"y"`, `"z"`)
- `solid.twist(angle_deg, axis="y")` — twists linearly by `angle_deg` from min to max along `axis`.
- `solid.taper(end_scale, axis="y")` — linearly scales cross-sections perpendicular to `axis` from `1.0` to `end_scale`.
- `solid.bend(angle_deg, axis="y")` — circularly bends the solid by `angle_deg` along `axis`.
- `solid.deform(kind, amount, axis="y")` — unified dispatcher (`"twist"`, `"taper"`, `"bend"`).

### Procedural Surface Displacement
- `solid.displace(kind="noise", amplitude=0.01, freq=10.0, seed=42)`
  - `kind="noise"` (alias `"fbm"`): multi-octave gradient FBM surface texture
  - `kind="worley"` (alias `"cellular"`): cellular Voronoi stone/scale relief
  - `kind="flutes"` (alias `"flute"`): architectural/blade fluting grooves
  - `kind="tooling"` (alias `"hammer"`): hand-hammered forged metal dimples

### Subdivision & Dual-Contouring Remesh
- `solid.refine(max_edge_len)` — midpoint-subdivides edges longer than `max_edge_len` before bending/displacing.
- `solid.remesh_dc(resolution=64, offset=0.0)` — watertight Hermite QEF Dual-Contouring remesh; positive `offset` inflates a shell outward, negative `offset` erodes inward.

---

## 6. Inspection, Buffer Extraction & Export

```python
st = solid.stats()
# SolidStats(is_closed: bool, defect_edges: int, signed_volume: float, vertices: int, triangles: int)

V, N, UV, F = solid.buffers()          # numpy float32 / int32 arrays
part = solid.to_mesh_part(name="gear") # banana2mesh.mesh_toolkit.MeshPart
scene_model = solid.to_scene(name="gear")
solid.save("gear.glb", name="gear")    # supports .glb and .obj
```

---

## 7. C11 ABI Overview (`cpp/core/cad/b2m_cad_capi.h`)

The native core library exports a pure C11 ABI usable directly from C, C++, Rust, C#, Zig, or Python `ctypes`:

- **Handle & Buffer Lifecycle**: `b2m_cad_last_error`, `b2m_cad_free_buf`, `b2m_cad_mesh_free`, `b2m_cad_mesh_clone`
- **I/O & Stats**: `b2m_cad_mesh_from_buffers`, `b2m_cad_mesh_get_buffers`, `b2m_cad_mesh_stats`
- **Primitives**: `b2m_cad_box`, `b2m_cad_sphere`, `b2m_cad_cylinder`, `b2m_cad_capsule`, `b2m_cad_torus`, `b2m_cad_extrude_poly`, `b2m_cad_revolve_poly`, `b2m_cad_sweep_profile`, `b2m_cad_crystal`, `b2m_cad_text`
- **Transforms & Arrays**: `b2m_cad_transform`, `b2m_cad_merge`, `b2m_cad_mirror`, `b2m_cad_polar_array`
- **Booleans & Surface Ops**: `b2m_cad_boolean`, `b2m_cad_deform`, `b2m_cad_displace`, `b2m_cad_refine`, `b2m_cad_remesh_dual_contour`
