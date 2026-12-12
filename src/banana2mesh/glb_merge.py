"""Multi-part glTF 2.0 (.glb) and Wavefront (.obj) assembler for Banana2Mesh.

Combines multiple single-mesh .glb files (e.g. base, hair, outfit) into a single
binary glTF 2.0 container with separate named scene nodes and materials so Blender,
Unity, Godot, and Three.js can toggle or edit every part independently.
"""
from __future__ import annotations

import copy
import json
import struct
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

GLB_MAGIC = 0x46546C67  # b"glTF"
GLB_VERSION = 2
CHUNK_JSON = 0x4E4F534A  # b"JSON"
CHUNK_BIN = 0x004E4942   # b"BIN\0"


def _parse_glb(path: Path) -> Tuple[Dict[str, Any], bytes]:
    """Read and validate a glTF 2.0 binary (.glb) file, returning (json_dict, bin_bytes)."""
    raw = path.read_bytes()
    if len(raw) < 20:
        raise ValueError(f"GLB file too small ({len(raw)} bytes): {path}")

    magic, version, total_len = struct.unpack_from("<III", raw, 0)
    if magic != GLB_MAGIC:
        raise ValueError(f"Invalid GLB magic 0x{magic:08x} in {path}")
    if version != GLB_VERSION:
        raise ValueError(f"Unsupported GLB version {version} in {path} (expected 2)")
    if total_len > len(raw):
        raise ValueError(
            f"Truncated GLB file {path}: header declares {total_len} bytes, file has {len(raw)}"
        )

    offset = 12
    gltf_json: Dict[str, Any] | None = None
    bin_bytes = b""

    while offset + 8 <= total_len:
        chunk_len, chunk_type = struct.unpack_from("<II", raw, offset)
        offset += 8
        if offset + chunk_len > total_len:
            raise ValueError(f"Chunk overflows GLB length in {path}")
        chunk_data = raw[offset : offset + chunk_len]
        offset += chunk_len

        if chunk_type == CHUNK_JSON:
            gltf_json = json.loads(chunk_data.decode("utf-8"))
        elif chunk_type == CHUNK_BIN:
            bin_bytes = chunk_data

    if gltf_json is None:
        raise ValueError(f"Missing JSON chunk in GLB: {path}")

    return gltf_json, bin_bytes


def _pad4(buf: bytearray, pad_byte: int = 0) -> None:
    rem = len(buf) % 4
    if rem:
        buf.extend(bytes([pad_byte]) * (4 - rem))


def merge_glbs(
    parts: Sequence[Tuple[str, Path | str]],
    out_glb: Path | str,
) -> Dict[str, Any]:
    """Merge multiple glTF 2.0 .glb files into one multi-node .glb.

    Each entry in ``parts`` is ``(part_name, glb_path)``. Every part becomes its
    own named node (and dedicated material/mesh) in the output scene graph, with
    binary buffer views concatenated at 4-byte aligned offsets.
    """
    if not parts:
        raise ValueError("At least one (part_name, glb_path) entry is required to merge.")

    merged_bin = bytearray()
    merged_buffer_views: List[Dict[str, Any]] = []
    merged_accessors: List[Dict[str, Any]] = []
    merged_samplers: List[Dict[str, Any]] = []
    merged_images: List[Dict[str, Any]] = []
    merged_textures: List[Dict[str, Any]] = []
    merged_materials: List[Dict[str, Any]] = []
    merged_meshes: List[Dict[str, Any]] = []
    merged_nodes: List[Dict[str, Any]] = []
    scene_nodes: List[int] = []

    part_summaries: List[Dict[str, Any]] = []
    total_vertices = 0
    total_triangles = 0
    global_min: List[float] | None = None
    global_max: List[float] | None = None

    for part_name, raw_path in parts:
        glb_path = Path(raw_path)
        if not glb_path.is_file():
            raise FileNotFoundError(f"GLB part '{part_name}' not found: {glb_path}")

        src_json, src_bin = _parse_glb(glb_path)

        # Ensure 4-byte alignment before appending this part's binary chunk
        _pad4(merged_bin, 0)
        base_byte_offset = len(merged_bin)

        # Trim to buffer[0].byteLength if present and valid, else use full BIN chunk
        src_buffers = src_json.get("buffers") or []
        if src_buffers and isinstance(src_buffers[0], dict) and "byteLength" in src_buffers[0]:
            declared_len = int(src_buffers[0]["byteLength"])
            part_bin = src_bin[:declared_len] if declared_len <= len(src_bin) else src_bin
        else:
            part_bin = src_bin

        merged_bin.extend(part_bin)
        _pad4(merged_bin, 0)

        # Remap bufferViews
        bv_offset = len(merged_buffer_views)
        for bv in src_json.get("bufferViews") or []:
            nbv = copy.deepcopy(bv)
            nbv["buffer"] = 0
            nbv["byteOffset"] = int(nbv.get("byteOffset", 0)) + base_byte_offset
            merged_buffer_views.append(nbv)

        # Remap accessors
        acc_offset = len(merged_accessors)
        src_accessors = src_json.get("accessors") or []
        for acc in src_accessors:
            nacc = copy.deepcopy(acc)
            if "bufferView" in nacc:
                nacc["bufferView"] = int(nacc["bufferView"]) + bv_offset
            if "sparse" in nacc and isinstance(nacc["sparse"], dict):
                sp = nacc["sparse"]
                if isinstance(sp.get("indices"), dict) and "bufferView" in sp["indices"]:
                    sp["indices"]["bufferView"] = int(sp["indices"]["bufferView"]) + bv_offset
                if isinstance(sp.get("values"), dict) and "bufferView" in sp["values"]:
                    sp["values"]["bufferView"] = int(sp["values"]["bufferView"]) + bv_offset
            merged_accessors.append(nacc)

        # Remap samplers, images, and textures (preserving embedded PNG UV albedo & normal maps!)
        smp_offset = len(merged_samplers)
        for smp in src_json.get("samplers") or []:
            merged_samplers.append(copy.deepcopy(smp))

        img_offset = len(merged_images)
        for img in src_json.get("images") or []:
            nimg = copy.deepcopy(img)
            if "bufferView" in nimg:
                nimg["bufferView"] = int(nimg["bufferView"]) + bv_offset
            merged_images.append(nimg)

        tex_offset = len(merged_textures)
        for tex in src_json.get("textures") or []:
            ntex = copy.deepcopy(tex)
            if "source" in ntex:
                ntex["source"] = int(ntex["source"]) + img_offset
            if "sampler" in ntex:
                ntex["sampler"] = int(ntex["sampler"]) + smp_offset
            merged_textures.append(ntex)

        # Remap materials (give each part its own named material & remapped texture indices)
        mat_offset = len(merged_materials)
        src_materials = src_json.get("materials") or []
        if src_materials:
            for idx, mat in enumerate(src_materials):
                nmat = copy.deepcopy(mat)
                nmat["name"] = f"mat_{part_name}" if idx == 0 else f"mat_{part_name}_{idx}"
                pbr = nmat.get("pbrMetallicRoughness")
                if isinstance(pbr, dict):
                    for tk in ("baseColorTexture", "metallicRoughnessTexture"):
                        if isinstance(pbr.get(tk), dict) and "index" in pbr[tk]:
                            pbr[tk]["index"] = int(pbr[tk]["index"]) + tex_offset
                for tk in ("normalTexture", "occlusionTexture", "emissiveTexture"):
                    if isinstance(nmat.get(tk), dict) and "index" in nmat[tk]:
                        nmat[tk]["index"] = int(nmat[tk]["index"]) + tex_offset
                merged_materials.append(nmat)
        else:
            merged_materials.append(
                {
                    "name": f"mat_{part_name}",
                    "pbrMetallicRoughness": {
                        "metallicFactor": 0.15,
                        "roughnessFactor": 0.55,
                    },
                }
            )

        # Remap meshes & collect metrics
        src_meshes = src_json.get("meshes") or []
        part_mesh_indices: List[int] = []
        part_verts = 0
        part_tris = 0

        for m_idx, mesh in enumerate(src_meshes):
            nmesh = copy.deepcopy(mesh)
            nmesh["name"] = part_name if len(src_meshes) == 1 else f"{part_name}_{m_idx}"
            for prim in nmesh.get("primitives") or []:
                attrs = prim.get("attributes") or {}
                for attr_key, attr_acc in list(attrs.items()):
                    attrs[attr_key] = int(attr_acc) + acc_offset

                pos_acc_idx = attrs.get("POSITION")
                pos_count = 0
                if pos_acc_idx is not None and 0 <= pos_acc_idx < len(merged_accessors):
                    pos_acc = merged_accessors[pos_acc_idx]
                    pos_count = int(pos_acc.get("count", 0))
                    part_verts += pos_count
                    pmin = pos_acc.get("min")
                    pmax = pos_acc.get("max")
                    if isinstance(pmin, list) and len(pmin) == 3:
                        if global_min is None:
                            global_min = [float(v) for v in pmin]
                        else:
                            global_min = [min(global_min[i], float(pmin[i])) for i in range(3)]
                    if isinstance(pmax, list) and len(pmax) == 3:
                        if global_max is None:
                            global_max = [float(v) for v in pmax]
                        else:
                            global_max = [max(global_max[i], float(pmax[i])) for i in range(3)]

                if "indices" in prim:
                    idx_acc_idx = int(prim["indices"]) + acc_offset
                    prim["indices"] = idx_acc_idx
                    if 0 <= idx_acc_idx < len(merged_accessors):
                        part_tris += int(merged_accessors[idx_acc_idx].get("count", 0)) // 3
                else:
                    part_tris += pos_count // 3

                if "material" in prim:
                    prim["material"] = int(prim["material"]) + mat_offset
                else:
                    prim["material"] = mat_offset

            mesh_index = len(merged_meshes)
            merged_meshes.append(nmesh)
            part_mesh_indices.append(mesh_index)

        # Create named node(s) in the scene graph
        if len(part_mesh_indices) == 1:
            node_idx = len(merged_nodes)
            merged_nodes.append({"name": part_name, "mesh": part_mesh_indices[0]})
            scene_nodes.append(node_idx)
        elif len(part_mesh_indices) > 1:
            child_indices: List[int] = []
            for m_i, mesh_index in enumerate(part_mesh_indices):
                c_idx = len(merged_nodes)
                merged_nodes.append({"name": f"{part_name}_{m_i}", "mesh": mesh_index})
                child_indices.append(c_idx)
            parent_idx = len(merged_nodes)
            merged_nodes.append({"name": part_name, "children": child_indices})
            scene_nodes.append(parent_idx)

        total_vertices += part_verts
        total_triangles += part_tris
        part_summaries.append(
            {
                "name": part_name,
                "source": str(glb_path),
                "vertices": part_verts,
                "triangles": part_tris,
            }
        )

    _pad4(merged_bin, 0)

    gltf: Dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "banana2mesh"},
        "scene": 0,
        "scenes": [{"name": "banana2mesh_assembly", "nodes": scene_nodes}],
        "nodes": merged_nodes,
        "materials": merged_materials,
        "meshes": merged_meshes,
        "buffers": [{"byteLength": len(merged_bin)}],
        "bufferViews": merged_buffer_views,
        "accessors": merged_accessors,
    }
    if merged_samplers:
        gltf["samplers"] = merged_samplers
    if merged_images:
        gltf["images"] = merged_images
    if merged_textures:
        gltf["textures"] = merged_textures

    json_bytes = bytearray(json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    _pad4(json_bytes, 0x20)  # glTF 2.0 spec requires 0x20 space padding for JSON chunk

    total_length = 12 + 8 + len(json_bytes) + 8 + len(merged_bin)

    out_path = Path(out_glb)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<III", GLB_MAGIC, GLB_VERSION, total_length))
        f.write(struct.pack("<II", len(json_bytes), CHUNK_JSON))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(merged_bin), CHUNK_BIN))
        f.write(merged_bin)

    return {
        "ok": True,
        "glb": str(out_path),
        "byte_length": total_length,
        "part_count": len(part_summaries),
        "nodes": [p["name"] for p in part_summaries],
        "total_vertices": total_vertices,
        "total_triangles": total_triangles,
        "parts": part_summaries,
        "bounds": {"min": global_min, "max": global_max},
    }


def _offset_obj_face_token(token: str, v_off: int, vt_off: int, vn_off: int) -> str:
    """Shift 1-based positive OBJ face indices (v, v/vt, v//vn, v/vt/vn)."""
    pieces = token.split("/")
    offsets = (v_off, vt_off, vn_off)
    out_pieces: List[str] = []
    for i, piece in enumerate(pieces):
        if not piece:
            out_pieces.append("")
        else:
            val = int(piece)
            if val > 0 and i < len(offsets):
                val += offsets[i]
            out_pieces.append(str(val))
    return "/".join(out_pieces)


def merge_objs(
    parts: Sequence[Tuple[str, Path | str]],
    out_obj: Path | str,
) -> Dict[str, Any]:
    """Merge multiple Wavefront .obj files into one grouped .obj with ``o <part_name>``."""
    if not parts:
        raise ValueError("At least one (part_name, obj_path) entry is required to merge.")

    out_path = Path(out_obj)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    v_offset = 0
    vt_offset = 0
    vn_offset = 0
    total_vertices = 0
    total_triangles = 0
    part_summaries: List[Dict[str, Any]] = []

    with out_path.open("w", encoding="utf-8", newline="\n") as out:
        out.write("# Generated by banana2mesh multi-part OBJ assembler\n")
        for part_name, raw_path in parts:
            obj_path = Path(raw_path)
            if not obj_path.is_file():
                raise FileNotFoundError(f"OBJ part '{part_name}' not found: {obj_path}")

            out.write(f"\no {part_name}\n")
            part_v = 0
            part_vt = 0
            part_vn = 0
            part_tris = 0

            with obj_path.open("r", encoding="utf-8", errors="replace") as src:
                for line in src:
                    stripped = line.strip()
                    if not stripped or stripped.startswith("#"):
                        continue
                    if stripped.startswith("v "):
                        part_v += 1
                        out.write(stripped + "\n")
                    elif stripped.startswith("vt "):
                        part_vt += 1
                        out.write(stripped + "\n")
                    elif stripped.startswith("vn "):
                        part_vn += 1
                        out.write(stripped + "\n")
                    elif stripped.startswith("f "):
                        tokens = stripped.split()[1:]
                        shifted = [
                            _offset_obj_face_token(tok, v_offset, vt_offset, vn_offset)
                            for tok in tokens
                        ]
                        out.write("f " + " ".join(shifted) + "\n")
                        if len(shifted) >= 3:
                            part_tris += len(shifted) - 2

            v_offset += part_v
            vt_offset += part_vt
            vn_offset += part_vn
            total_vertices += part_v
            total_triangles += part_tris
            part_summaries.append(
                {
                    "name": part_name,
                    "source": str(obj_path),
                    "vertices": part_v,
                    "triangles": part_tris,
                }
            )

    return {
        "ok": True,
        "obj": str(out_path),
        "part_count": len(part_summaries),
        "objects": [p["name"] for p in part_summaries],
        "total_vertices": total_vertices,
        "total_triangles": total_triangles,
        "parts": part_summaries,
    }
