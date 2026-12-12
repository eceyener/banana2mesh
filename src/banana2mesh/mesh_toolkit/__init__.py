"""Agent-first 3D mesh inspection, rendering, cleaning, sculpting, decimation, and PBR texture toolkit."""
from __future__ import annotations

from banana2mesh.mesh_toolkit.geometry_ops import (
    clean_scene,
    clip_scene,
    decimate_scene,
    smooth_scene,
    transform_scene,
)
from banana2mesh.mesh_toolkit.glb_io import (
    MaterialData,
    MeshPart,
    SceneModel,
    load_glb,
    load_mesh,
    load_obj,
    recompute_normals_and_tangents,
    save_glb,
    save_mesh,
    save_obj,
)
from banana2mesh.mesh_toolkit.inspect_ops import inspect_part, inspect_scene
from banana2mesh.mesh_toolkit.regions import RegionSpec
from banana2mesh.mesh_toolkit.render_ops import render_scene
from banana2mesh.mesh_toolkit.retopo_ops import retopo_scene, save_quad_obj
from banana2mesh.mesh_toolkit.sculpt_ops import (
    fill_holes_scene,
    probe_scene,
    sculpt_scene,
    symmetry_scene,
)
from banana2mesh.mesh_toolkit.texture_ops import (
    edit_material_scene,
    edit_texture_scene,
    export_textures_scene,
)
from banana2mesh.mesh_toolkit.uv_ops import inspect_uv_scene, repack_uv_scene, unwrap_uv_scene

__all__ = [
    "MaterialData",
    "MeshPart",
    "RegionSpec",
    "SceneModel",
    "clean_scene",
    "clip_scene",
    "decimate_scene",
    "edit_material_scene",
    "edit_texture_scene",
    "export_textures_scene",
    "fill_holes_scene",
    "inspect_part",
    "inspect_scene",
    "inspect_uv_scene",
    "load_glb",
    "load_mesh",
    "load_obj",
    "probe_scene",
    "recompute_normals_and_tangents",
    "render_scene",
    "repack_uv_scene",
    "retopo_scene",
    "save_glb",
    "save_mesh",
    "save_obj",
    "save_quad_obj",
    "sculpt_scene",
    "smooth_scene",
    "symmetry_scene",
    "transform_scene",
    "unwrap_uv_scene",
]
