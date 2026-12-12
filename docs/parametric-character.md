# Parametric Character Engine & SpatialBodyGrid AutoFit (`banana2mesh.character`)

`banana2mesh.character` (module `banana2mesh.character_param`, backed by the C++20 `b2m_char_*` C11 ABI) generates articulated stylized characters with 9 anatomical sliders, 8 layered hairstyles, 7 multi-layer outfit sets, 5 articulated wing types, transferred smooth-ellipsoid face normals, an exact joint-anchor `rig_profile` JSON, and a universal zero-penetration garment `auto_fit_garment` solver.

```python
import banana2mesh as b2m

params = b2m.BodyParams.female_anime()
params.height = 1.78
params.waist_ratio = 0.92

scene_model, rig = b2m.character.build_character(
    params,
    hair="high_ponytail",
    outfit="valkyrie_armor",
    wings="feathered_angel",
    auto_fit=True,
    clearance_mm=12.0,
)
print("Parts:", [p.name for p in scene_model.parts])
print("AutoFit min clearance (mm):", rig["autofit"]["min_clearance_mm"])
b2m.Scene(scene_model).save("valkyrie.glb")
```

---

## 1. 9-Slider `BodyParams` & Archetype Presets

| Field | Type | Default (`female_anime`) | Typical Range | Effect |
| :--- | :--- | :---: | :---: | :--- |
| `gender` | `int` | `0` | `0` (Female), `1` (Male) | Switches anatomical skeleton proportions, pelvis/torso curves, and facial structure |
| `height` | `float` | `1.86` | `1.10 .. 2.20` (m) | Uniform target standing height (feet planted on `Y = 0`) |
| `shoulder_width` | `float` | `0.195` | `0.17 .. 0.27` | Half-shoulder span (~`0.195` Female, ~`0.245` Male) |
| `bust_size` | `float` | `1.05` | `0.00 .. 1.55` | Bust fullness multiplier (`0.0` for male archetypes) |
| `bust_lift` | `float` | `0.08` | `-0.15 .. 0.25` | Vertical bust lift balance |
| `waist_ratio` | `float` | `0.95` | `0.75 .. 1.25` | Waist slimness multiplier |
| `hip_ratio` | `float` | `1.05` | `0.80 .. 1.25` | Hip fullness multiplier |
| `chin_sharpness` | `float` | `1.04` | `0.50 .. 1.35` | V-line chin / jaw taper sharpness |
| `leg_length_ratio` | `float` | `1.00` | `0.65 .. 1.35` | Lower-body leg proportion multiplier |

### Built-In Presets

| Factory | `gender` | `height` | `shoulder_width` | `bust_size` | `waist_ratio` | `hip_ratio` | `leg_length_ratio` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BodyParams.female_anime()` | `0` | `1.86` | `0.195` | `1.05` | `0.95` | `1.05` | `1.00` |
| `BodyParams.male_heroic()` | `1` | `1.94` | `0.245` | `0.00` | `0.98` | `1.00` | `1.00` |
| `BodyParams.stylized_chibi()` | `0` | `1.28` | `0.182` | `0.35` | `1.10` | `1.06` | `0.72` |

---

## 2. Preset Catalog (`list_presets()`)

Call `b2m.character.list_presets()` (or `banana2mesh char presets --json`) to inspect all native presets at runtime.

### Hair Styles (8)

| ID | Name | Description |
| :---: | :--- | :--- |
| `0` | `long_flowing` | Dual-tier layered flowing long hair |
| `1` | `high_ponytail` | High swept ponytail with sculpted gather cuff |
| `2` | `short_spiky` | Layered short/mid angular cut with nape feathering |
| `3` | `side_sweep` | Mid-length curtain-parted swept waves |
| `4` | `cascading_waves` | Dual-tier cascading princess waves with side ribbons |
| `5` | `swept_mane` | Swept layered warrior mane with upper crest |
| `6` | `braided_long` | Braided crown halo with 3D woven back plait and tail |
| `7` | `wolf_cut` | Layered feathered wolf-cut with crown lift and nape flicks |

### Outfit Sets (7)

| ID | Name | Layers Included |
| :---: | :--- | :--- |
| `0` | `coat_set` | Tailored split-tail coat, engraved gold filigree plate, cloak, clasp, crown, gauntlets |
| `1` | `valkyrie_armor` | Ivory silk bodice, burnished rose-gold plate, twin-winged mantle, tiara, gauntlets |
| `2` | `tunic_set` | Crimson brocade war-tunic, forged steel trim, asymmetric shawl cape, crown, gauntlets |
| `3` | `scholar_robe` | Midnight sapphire robe bodice, starlight silver filigree, twin-ribbon cloak, circlet, gauntlets |
| `4` | `dragon_armor` | High-collared war-tunic, pleated tassets, gilded lamellar chestplate, horned pauldrons, cloak, gauntlets |
| `5` | `gothic_dress` | Corseted bodice, dual-tier scalloped cathedral overskirt, filigree gorget, yoke cape, halo crown, cuffs |
| `6` | `athletic_set` | Auto-fitted pelvic & thigh athletic shorts + optional female crop-top (no metal layer) |

### Wing Styles (5)

| ID | Name | Default PBR Style |
| :---: | :--- | :--- |
| `0` | `feathered_angel` | Multi-tiered pearl feathered angel wing |
| `1` | `demon_bat` | Ribbed obsidian-crimson bat-membrane wing |
| `2` | `crystal_prism` | Faceted glacial-diamond prism crystal wing |
| `3` | `phoenix_flame` | Blazing layered amber-gold flame-plume wing |
| `4` | `ethereal_energy` | Ethereal arcane azure sword-pinion wing |

---

## 3. Full Assembly & Per-Part Generation

### `build_character(...)`

```python
scene_model, rig = b2m.character.build_character(
    params=b2m.BodyParams.female_anime(),
    hair="long_flowing",      # name, id 0..7, or None
    outfit="coat_set",        # name, id 0..6, or None
    wings=None,               # name, id 0..4, or None
    bare_feet=False,          # False = boots, True = bare 5-toe feet
    hand_pose="relaxed",      # "relaxed" or "grip"
    auto_fit=True,            # run SpatialBodyGrid zero-penetration AutoFit
    clearance_mm=12.0,        # minimum standoff clearance in millimeters
    include_cape=True,        # include cape + cape_clasp
    include_metal=True,       # include outfit_metal + gauntlets
    include_crown=False,      # include crown/circlet/tiara
    a_pose_deg=14.0,          # outward A-pose arm abduction angle in degrees
)
```

Named glTF parts produced: `body`, `hair` (optional), `outfit` (optional), `outfit_metal` (optional), `wings` (optional).

### `build_part(...)`

Generate any individual local-space anatomical or wardrobe part directly:
- **Body parts**: `head`, `torso`, `upper_arm_l`, `upper_arm_r`, `forearm_l`, `forearm_r`, `thigh_l`, `thigh_r`, `calf_boot_l`, `calf_boot_r`, `calf_bare_l`, `calf_bare_r`, `hand_l`, `hand_r`.
- **Garment / accessory parts**: `hair`, `outfit_fabric`, `outfit_metal`, `cape`, `cape_clasp`, `crown`, `gauntlet_l`, `gauntlet_r`, `athletic_shorts_pelvis`, `athletic_shorts_thigh_l`, `athletic_shorts_thigh_r`, `athletic_top`, `wing_l`, `wing_r`, `wings`.

---

## 4. `rig_profile` JSON Schema

`build_rig_profile(params)` (and the second return value of `build_character`) emits exact anatomical anchor dimensions and world-space joint coordinates for downstream skeletal rigging in Blender, Unity, or Godot:

```json
{
  "gender": 0,
  "pelvisY": 0.945,
  "neckY": 0.522,
  "shoulderX": 0.134,
  "shoulderY": 0.442,
  "upperArmLen": 0.275,
  "forearmLen": 0.245,
  "hipX": 0.078,
  "thighLen": 0.44,
  "calfLen": 0.4,
  "footHeight": 0.105,
  "capeAnchorY": 0.478,
  "capeAnchorZ": -0.105,
  "wingAnchorX": 0.042,
  "wingAnchorY": 0.41,
  "wingAnchorZ": -0.112,
  "height": 1.86,
  "baseHeight": 1.86,
  "heightScale": 1.0,
  "shoulderWidth": 0.195,
  "bustScale": 1.05,
  "bustLift": 0.08,
  "waistRatio": 0.95,
  "hipRatio": 1.05,
  "chinSharpness": 1.04,
  "legLengthRatio": 1.0,
  "autofit": {
    "vertices_processed": 6420,
    "vertices_adjusted": 1824,
    "max_displacement_mm": 21.4,
    "target_clearance_mm": 12.0,
    "min_clearance_mm": 12.0,
    "relax_iters": 6,
    "stiffness": 0.36,
    "bust_bridge": true
  },
  "joints_world": {
    "pelvis": [0.0, 0.945, 0.0],
    "neck": [0.0, 1.467, 0.0],
    "shoulder_l": [0.134, 1.387, 0.0],
    "shoulder_r": [-0.134, 1.387, 0.0],
    "elbow_l": [0.20053, 1.12017, 0.0],
    "elbow_r": [-0.20053, 1.12017, 0.0],
    "wrist_l": [0.2598, 0.88245, 0.0],
    "wrist_r": [-0.2598, 0.88245, 0.0],
    "hip_l": [0.078, 0.945, 0.0],
    "hip_r": [-0.078, 0.945, 0.0],
    "knee_l": [0.078, 0.505, 0.0],
    "knee_r": [-0.078, 0.505, 0.0]
  }
}
```
*(Note: `autofit` and `joints_world` are added by `build_character()`; `build_rig_profile()` returns the base anatomical scalar dictionary.)*

---

## 5. `SpatialBodyGrid` Zero-Penetration `auto_fit_garment`

`auto_fit_garment` works on **any** garment `MeshPart` and **any** body `MeshPart` — including external `.glb` / `.obj` outfits or AI-generated `gen-character` layers.

Under the hood (`b2m_char_autofit_garment`), the C++20 solver:
1. Inserts all body triangles into a **5.5 cm spatial hash grid** (`SpatialBodyGrid`).
2. Computes exact closest-point-on-triangle distances and signed side classification against the body surface.
3. Projects penetrating or sub-clearance garment vertices outward to at least `min_clearance_mm` (with optional `bust_bridge=True` sternum bridging for female garments).
4. Runs `relax_iters` passes of stiffness-weighted Taubin drapery relaxation (`stiffness` in `[0.0, 1.0]`: `0.0` flowing silk → `1.0` rigid plate armor).
5. Executes a final strict zero-penetration clearance enforcement pass and reports the verified `min_clearance_mm`.

```python
fitted, metrics = b2m.character.auto_fit_garment(
    garment_part,
    body_part,
    min_clearance_mm=12.0,
    relax_iters=12,
    stiffness=0.35,
    bust_bridge=True,
)
assert metrics["min_clearance_mm"] >= 11.5
```

---

## 6. Transferred Ellipsoid Face Normals

Stylized anime/NPR faces suffer from harsh nose-bridge and cheek shadow smudges under directional lighting when rendered with raw geometric normals. `apply_transferred_face_normals` computes smooth outward normals on a fitted cranial ellipsoid (`b2m_char_transfer_face_normals`) and blends them smoothly over the front facial mask (`face_mask=True`) while keeping jaw, ear, and neck normals crisp:

```python
head = b2m.character.build_part(b2m.BodyParams.female_anime(), "head")
smooth_head = b2m.character.apply_transferred_face_normals(
    head,
    blend=0.85,
    face_mask=True,
)
```
