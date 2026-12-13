"""Full glTF 2.0 (.glb) and Wavefront (.obj) reader/writer for Banana2Mesh Post-Processing Toolkit.

Preserves multi-part scene graphs, named nodes, UVs, tangents, vertex colors,
PBR material factors, and embedded PNG albedo/normal textures with atomic writes.
"""
from __future__ import annotations

import io
import json
import os
import struct
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

GLB_MAGIC = 0x46546C67  # b"glTF"
GLB_VERSION = 2
CHUNK_JSON = 0x4E4F534A  # b"JSON"
CHUNK_BIN = 0x004E4942   # b"BIN\0"

_COMP_DTYPE: Dict[int, Any] = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_COUNT: Dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT4": 16,
}


@dataclass
class MaterialData:
    """glTF 2.0 PBR metallic-roughness material."""

    name: str = "Material"
    base_color_factor: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    metallic_factor: float = 0.0
    roughness_factor: float = 0.65
    normal_scale: float = 1.0
    double_sided: bool = False
    alpha_mode: str = "OPAQUE"
    albedo_png: Optional[bytes] = None
    normal_png: Optional[bytes] = None
    _albedo_rgb: Optional[np.ndarray] = field(default=None, repr=False)
    _normal_rgb: Optional[np.ndarray] = field(default=None, repr=False)

    def get_albedo_rgb(self) -> Optional[np.ndarray]:
        """Return HxWx3 uint8 RGB array for baseColorTexture (cached)."""
        if self._albedo_rgb is not None:
            return self._albedo_rgb
        if self.albedo_png is None:
            return None
        img = Image.open(io.BytesIO(self.albedo_png)).convert("RGB")
        self._albedo_rgb = np.asarray(img, dtype=np.uint8)
        return self._albedo_rgb

    def set_albedo_rgb(self, rgb: np.ndarray) -> None:
        arr = np.clip(np.asarray(rgb), 0, 255).astype(np.uint8)
        self._albedo_rgb = arr
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG", optimize=False)
        self.albedo_png = buf.getvalue()

    def get_normal_rgb(self) -> Optional[np.ndarray]:
        """Return HxWx3 uint8 RGB array for normalTexture (cached)."""
        if self._normal_rgb is not None:
            return self._normal_rgb
        if self.normal_png is None:
            return None
        img = Image.open(io.BytesIO(self.normal_png)).convert("RGB")
        self._normal_rgb = np.asarray(img, dtype=np.uint8)
        return self._normal_rgb

    def set_normal_rgb(self, rgb: np.ndarray) -> None:
        arr = np.clip(np.asarray(rgb), 0, 255).astype(np.uint8)
        self._normal_rgb = arr
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG", optimize=False)
        self.normal_png = buf.getvalue()

    def clone(self) -> "MaterialData":
        return MaterialData(
            name=self.name,
            base_color_factor=tuple(float(x) for x in self.base_color_factor),  # type: ignore[arg-type]
            metallic_factor=float(self.metallic_factor),
            roughness_factor=float(self.roughness_factor),
            normal_scale=float(self.normal_scale),
            double_sided=bool(self.double_sided),
            alpha_mode=str(self.alpha_mode),
            albedo_png=self.albedo_png,
            normal_png=self.normal_png,
            _albedo_rgb=None if self._albedo_rgb is None else self._albedo_rgb.copy(),
            _normal_rgb=None if self._normal_rgb is None else self._normal_rgb.copy(),
        )


@dataclass
class JointDef:
    """Single joint in a glTF 2.0 skin skeleton hierarchy."""

    name: str
    parent: int
    translation: Tuple[float, float, float]
    rotation: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    world_head: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    world_tail: Tuple[float, float, float] = (0.0, 0.1, 0.0)
    radius: float = 0.05
    group_id: int = 0

    def clone(self) -> "JointDef":
        return JointDef(
            name=str(self.name),
            parent=int(self.parent),
            translation=tuple(float(x) for x in self.translation),  # type: ignore[arg-type]
            rotation=tuple(float(x) for x in self.rotation),        # type: ignore[arg-type]
            world_head=tuple(float(x) for x in self.world_head),    # type: ignore[arg-type]
            world_tail=tuple(float(x) for x in self.world_tail),    # type: ignore[arg-type]
            radius=float(self.radius),
            group_id=int(self.group_id),
        )


@dataclass
class SkeletonData:
    """glTF 2.0 skin skeleton with row-major (J, 4, 4) inverse bind matrices."""

    name: str
    joints: List[JointDef]
    inverse_bind_matrices: np.ndarray  # (J, 4, 4) float32, row-major math convention

    def joint_index(self, name: str) -> int:
        for i, j in enumerate(self.joints):
            if j.name == name:
                return i
        avail = ", ".join(j.name for j in self.joints)
        raise KeyError(f"Unknown joint '{name}'. Available: {avail}")

    def clone(self) -> "SkeletonData":
        return SkeletonData(
            name=str(self.name),
            joints=[j.clone() for j in self.joints],
            inverse_bind_matrices=np.asarray(self.inverse_bind_matrices, dtype=np.float32).copy(),
        )


@dataclass
class AnimationTrack:
    """Single joint channel keyframe track (rotation VEC4 xyzw or translation VEC3)."""

    joint_index: int
    path: str
    times: np.ndarray   # (K,) float32
    values: np.ndarray  # (K, 4) or (K, 3) float32

    def clone(self) -> "AnimationTrack":
        return AnimationTrack(
            joint_index=int(self.joint_index),
            path=str(self.path),
            times=np.asarray(self.times, dtype=np.float32).copy(),
            values=np.asarray(self.values, dtype=np.float32).copy(),
        )


@dataclass
class AnimationClip:
    """Named glTF 2.0 skeletal animation clip."""

    name: str
    tracks: List[AnimationTrack]

    def clone(self) -> "AnimationClip":
        return AnimationClip(
            name=str(self.name),
            tracks=[t.clone() for t in self.tracks],
        )


@dataclass
class MeshPart:
    """Single named mesh primitive with geometry attributes and PBR material."""

    name: str
    V: np.ndarray                        # (N, 3) float32
    F: np.ndarray                        # (M, 3) int32
    N: Optional[np.ndarray] = None       # (N, 3) float32
    UV: Optional[np.ndarray] = None      # (N, 2) float32
    TAN: Optional[np.ndarray] = None     # (N, 4) float32
    COL: Optional[np.ndarray] = None     # (N, 3) or (N, 4) float32 in [0, 1]
    JOINTS: Optional[np.ndarray] = None  # (N, 4) uint16
    WEIGHTS: Optional[np.ndarray] = None # (N, 4) float32
    material: MaterialData = field(default_factory=MaterialData)

    def ensure_normals(self) -> np.ndarray:
        if self.N is None or len(self.N) != len(self.V):
            recompute_normals_and_tangents(self)
        assert self.N is not None
        return self.N

    def clone(self) -> "MeshPart":
        return MeshPart(
            name=self.name,
            V=self.V.copy(),
            F=self.F.copy(),
            N=None if self.N is None else self.N.copy(),
            UV=None if self.UV is None else self.UV.copy(),
            TAN=None if self.TAN is None else self.TAN.copy(),
            COL=None if self.COL is None else self.COL.copy(),
            JOINTS=None if self.JOINTS is None else self.JOINTS.copy(),
            WEIGHTS=None if self.WEIGHTS is None else self.WEIGHTS.copy(),
            material=self.material.clone(),
        )


@dataclass
class SceneModel:
    """Multi-part 3D scene container (mirrors a glTF 2.0 asset)."""

    parts: List[MeshPart]
    source_path: Optional[Path] = None
    skeleton: Optional[SkeletonData] = None
    animations: List[AnimationClip] = field(default_factory=list)

    def clone(self) -> "SceneModel":
        return SceneModel(
            parts=[p.clone() for p in self.parts],
            source_path=self.source_path,
            skeleton=None if self.skeleton is None else self.skeleton.clone(),
            animations=[a.clone() for a in self.animations],
        )

    def bbox(self) -> Tuple[np.ndarray, np.ndarray]:
        non_empty = [p.V for p in self.parts if len(p.V) > 0]
        if not non_empty:
            z = np.zeros(3, dtype=np.float32)
            return z, z
        bmin = np.min([v.min(axis=0) for v in non_empty], axis=0).astype(np.float32)
        bmax = np.max([v.max(axis=0) for v in non_empty], axis=0).astype(np.float32)
        return bmin, bmax

    def part_indices(self, part_filter: Optional[str] = None) -> List[int]:
        if not part_filter or part_filter.strip().lower() in ("*", "all"):
            return list(range(len(self.parts)))
        tokens = [t.strip().lower() for t in part_filter.split(",") if t.strip()]
        out: List[int] = []
        for i, p in enumerate(self.parts):
            low = p.name.lower()
            if any(tok == low or tok in low or tok == str(i) for tok in tokens):
                out.append(i)
        if not out:
            avail = ", ".join(p.name for p in self.parts)
            raise ValueError(f"No parts matched --part '{part_filter}'. Available: {avail}")
        return out


def recompute_normals_and_tangents(
    part: MeshPart,
    *,
    recompute_tangents: bool = True,
) -> None:
    """Compute vectorized area-weighted smooth vertex normals and Lengyel tangents."""
    V = part.V.astype(np.float32, copy=False)
    F = part.F.astype(np.int32, copy=False)
    nv = len(V)
    if nv == 0:
        part.N = np.zeros((0, 3), dtype=np.float32)
        if recompute_tangents and part.UV is not None:
            part.TAN = np.zeros((0, 4), dtype=np.float32)
        return

    if len(F) == 0:
        part.N = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (nv, 1))
        if recompute_tangents and part.UV is not None:
            part.TAN = np.tile(np.array([[1.0, 0.0, 0.0, 1.0]], dtype=np.float32), (nv, 1))
        return

    p0 = V[F[:, 0]]
    p1 = V[F[:, 1]]
    p2 = V[F[:, 2]]
    e1 = p1 - p0
    e2 = p2 - p0
    fn = np.cross(e1, e2)  # magnitude = 2 * area

    nrm = np.zeros((nv, 3), dtype=np.float64)
    np.add.at(nrm, F[:, 0], fn)
    np.add.at(nrm, F[:, 1], fn)
    np.add.at(nrm, F[:, 2], fn)

    # Share smooth normals across coincident UV-seam vertices so UV seams have zero shading crease
    from banana2mesh.mesh_toolkit.regions import canonical_position_groups

    canon, _, n_canon = canonical_position_groups(V, eps=1e-6)
    if n_canon < nv:
        cnrm = np.zeros((n_canon, 3), dtype=np.float64)
        np.add.at(cnrm, canon, nrm)
        nrm = cnrm[canon]

    lens = np.linalg.norm(nrm, axis=1, keepdims=True)
    good = lens[:, 0] > 1e-12
    nrm[good] /= lens[good]
    nrm[~good] = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    part.N = nrm.astype(np.float32)

    if recompute_tangents and part.UV is not None and len(part.UV) == nv:
        uv = part.UV.astype(np.float64, copy=False)
        duv1 = uv[F[:, 1]] - uv[F[:, 0]]
        duv2 = uv[F[:, 2]] - uv[F[:, 0]]
        det = duv1[:, 0] * duv2[:, 1] - duv1[:, 1] * duv2[:, 0]
        valid = np.abs(det) > 1e-12
        inv_det = np.zeros_like(det)
        inv_det[valid] = 1.0 / det[valid]

        t_face = (e1 * duv2[:, 1:2] - e2 * duv1[:, 1:2]) * inv_det[:, None]
        b_face = (e2 * duv1[:, 0:1] - e1 * duv2[:, 0:1]) * inv_det[:, None]

        tan1 = np.zeros((nv, 3), dtype=np.float64)
        tan2 = np.zeros((nv, 3), dtype=np.float64)
        for col in range(3):
            np.add.at(tan1, F[:, col], t_face)
            np.add.at(tan2, F[:, col], b_face)

        N64 = part.N.astype(np.float64)
        # Gram-Schmidt orthogonalization: t_ortho = normalize(t - n * dot(n, t))
        dot_nt = np.sum(N64 * tan1, axis=1, keepdims=True)
        t_ortho = tan1 - N64 * dot_nt
        t_len = np.linalg.norm(t_ortho, axis=1, keepdims=True)
        bad = t_len[:, 0] < 1e-8
        if np.any(bad):
            nb = N64[bad]
            ref = np.where(np.abs(nb[:, 1:2]) < 0.9, np.array([[0.0, 1.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]))
            fb = np.cross(ref, nb)
            fb_len = np.linalg.norm(fb, axis=1, keepdims=True)
            fb /= np.maximum(fb_len, 1e-12)
            t_ortho[bad] = fb
            t_len[bad] = 1.0
        t_ortho /= np.maximum(t_len, 1e-12)

        # Handedness w = sign(dot(cross(n, t), b))
        w = np.where(np.sum(np.cross(N64, tan1) * tan2, axis=1) < 0.0, -1.0, 1.0)
        tan_out = np.empty((nv, 4), dtype=np.float32)
        tan_out[:, :3] = t_ortho.astype(np.float32)
        tan_out[:, 3] = w.astype(np.float32)
        part.TAN = tan_out


def _mat3_to_quat_xyzw(R: np.ndarray) -> Tuple[float, float, float, float]:
    """Convert a 3x3 rotation matrix to a unit quaternion (x, y, z, w)."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = float(np.sqrt(tr + 1.0) * 2.0)
        w = 0.25 * s
        x = (float(R[2, 1]) - float(R[1, 2])) / s
        y = (float(R[0, 2]) - float(R[2, 0])) / s
        z = (float(R[1, 0]) - float(R[0, 1])) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = float(np.sqrt(max(1.0 + R[0, 0] - R[1, 1] - R[2, 2], 1e-12)) * 2.0)
        w = (float(R[2, 1]) - float(R[1, 2])) / s
        x = 0.25 * s
        y = (float(R[0, 1]) + float(R[1, 0])) / s
        z = (float(R[0, 2]) + float(R[2, 0])) / s
    elif R[1, 1] > R[2, 2]:
        s = float(np.sqrt(max(1.0 + R[1, 1] - R[0, 0] - R[2, 2], 1e-12)) * 2.0)
        w = (float(R[0, 2]) - float(R[2, 0])) / s
        x = (float(R[0, 1]) + float(R[1, 0])) / s
        y = 0.25 * s
        z = (float(R[1, 2]) + float(R[2, 1])) / s
    else:
        s = float(np.sqrt(max(1.0 + R[2, 2] - R[0, 0] - R[1, 1], 1e-12)) * 2.0)
        w = (float(R[1, 0]) - float(R[0, 1])) / s
        x = (float(R[0, 2]) + float(R[2, 0])) / s
        y = (float(R[1, 2]) + float(R[2, 1])) / s
        z = 0.25 * s
    norm = float(np.sqrt(x * x + y * y + z * z + w * w))
    if norm < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return (x / norm, y / norm, z / norm, w / norm)


def _node_local_matrix(node: Dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    M = np.eye(4, dtype=np.float64)
    if "scale" in node:
        sx, sy, sz = node["scale"]
        S = np.diag([float(sx), float(sy), float(sz), 1.0])
        M = S @ M
    if "rotation" in node:
        x, y, z, w = [float(v) for v in node["rotation"]]
        R = np.eye(4, dtype=np.float64)
        R[0, 0] = 1 - 2 * (y * y + z * z)
        R[0, 1] = 2 * (x * y - z * w)
        R[0, 2] = 2 * (x * z + y * w)
        R[1, 0] = 2 * (x * y + z * w)
        R[1, 1] = 1 - 2 * (x * x + z * z)
        R[1, 2] = 2 * (y * z - x * w)
        R[2, 0] = 2 * (x * z - y * w)
        R[2, 1] = 2 * (y * z + x * w)
        R[2, 2] = 1 - 2 * (x * x + y * y)
        M = R @ M
    if "translation" in node:
        tx, ty, tz = node["translation"]
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = [float(tx), float(ty), float(tz)]
        M = T @ M
    return M


def _read_accessor(
    gltf: Dict[str, Any],
    bin_bytes: bytes,
    acc_idx: int,
) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    dt = np.dtype(_COMP_DTYPE[acc["componentType"]])
    nc = _TYPE_COUNT[acc["type"]]
    count = int(acc["count"])
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = bv.get("byteStride")
    elem_bytes = dt.itemsize * nc
    if stride is not None and int(stride) > elem_bytes:
        raw = np.frombuffer(bin_bytes, dtype=np.uint8, count=count * int(stride), offset=offset)
        raw = raw.reshape(count, int(stride))[:, :elem_bytes]
        arr = np.frombuffer(np.ascontiguousarray(raw).tobytes(), dtype=dt).reshape(count, nc)
    else:
        arr = np.frombuffer(bin_bytes, dtype=dt, count=count * nc, offset=offset)
        if nc > 1:
            arr = arr.reshape((count, nc))
    arr = arr.copy()
    if acc.get("normalized"):
        if dt == np.uint8:
            arr = arr.astype(np.float32) / 255.0
        elif dt == np.uint16:
            arr = arr.astype(np.float32) / 65535.0
    return arr


def load_glb(path: Path | str) -> SceneModel:
    """Load a glTF 2.0 binary (.glb) file into a SceneModel."""
    p = Path(path)
    raw = p.read_bytes()
    if len(raw) < 20:
        raise ValueError(f"GLB file too small ({len(raw)} bytes): {p}")
    magic, version, total_len = struct.unpack_from("<III", raw, 0)
    if magic != GLB_MAGIC or version != GLB_VERSION:
        raise ValueError(f"Invalid GLB header in {p}")

    off = 12
    gltf: Optional[Dict[str, Any]] = None
    bin_bytes = b""
    while off + 8 <= min(total_len, len(raw)):
        clen, ctype = struct.unpack_from("<II", raw, off)
        off += 8
        chunk = raw[off : off + clen]
        off += clen
        if ctype == CHUNK_JSON:
            gltf = json.loads(chunk.decode("utf-8"))
        elif ctype == CHUNK_BIN:
            bin_bytes = chunk
    if gltf is None:
        raise ValueError(f"Missing JSON chunk in {p}")

    # Extract embedded image bytes
    image_bytes: List[Optional[bytes]] = []
    bvs = gltf.get("bufferViews") or []
    for img in gltf.get("images") or []:
        if "bufferView" in img:
            bv = bvs[int(img["bufferView"])]
            bo = int(bv.get("byteOffset", 0))
            bl = int(bv["byteLength"])
            image_bytes.append(bin_bytes[bo : bo + bl])
        else:
            image_bytes.append(None)

    textures = gltf.get("textures") or []
    materials_raw = gltf.get("materials") or []
    materials: List[MaterialData] = []
    for m_idx, mat in enumerate(materials_raw):
        pbr = mat.get("pbrMetallicRoughness") or {}
        bcf = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
        alb_bytes = None
        if "baseColorTexture" in pbr:
            ti = int(pbr["baseColorTexture"]["index"])
            si = int(textures[ti]["source"])
            if 0 <= si < len(image_bytes):
                alb_bytes = image_bytes[si]
        nrm_bytes = None
        nrm_scale = 1.0
        if "normalTexture" in mat:
            nt = mat["normalTexture"]
            ti = int(nt["index"])
            si = int(textures[ti]["source"])
            if 0 <= si < len(image_bytes):
                nrm_bytes = image_bytes[si]
            nrm_scale = float(nt.get("scale", 1.0))
        materials.append(
            MaterialData(
                name=str(mat.get("name") or f"material_{m_idx}"),
                base_color_factor=tuple(float(x) for x in bcf[:4]),  # type: ignore[arg-type]
                metallic_factor=float(pbr.get("metallicFactor", 0.0)),
                roughness_factor=float(pbr.get("roughnessFactor", 0.65)),
                normal_scale=nrm_scale,
                double_sided=bool(mat.get("doubleSided", False)),
                alpha_mode=str(mat.get("alphaMode", "OPAQUE")),
                albedo_png=alb_bytes,
                normal_png=nrm_bytes,
            )
        )

    # Walk scene graph to collect (node_name, mesh_idx, world_matrix, has_skin)
    nodes = gltf.get("nodes") or []
    meshes = gltf.get("meshes") or []
    mesh_instances: List[Tuple[str, int, np.ndarray, bool]] = []

    if nodes:
        scenes = gltf.get("scenes") or []
        scene_idx = int(gltf.get("scene", 0))
        root_nodes = scenes[scene_idx].get("nodes", []) if scene_idx < len(scenes) else list(range(len(nodes)))

        def visit(nidx: int, parent_m: np.ndarray) -> None:
            nd = nodes[nidx]
            wm = parent_m @ _node_local_matrix(nd)
            if "mesh" in nd:
                mi = int(nd["mesh"])
                mname = str(nd.get("name") or meshes[mi].get("name") or f"part_{len(mesh_instances)}")
                has_skin = "skin" in nd
                mesh_instances.append((mname, mi, wm, has_skin))
            for ch in nd.get("children") or []:
                visit(int(ch), wm)

        for rn in root_nodes:
            visit(int(rn), np.eye(4, dtype=np.float64))
    else:
        for mi, m in enumerate(meshes):
            mesh_instances.append((str(m.get("name") or f"part_{mi}"), mi, np.eye(4, dtype=np.float64), False))

    parts: List[MeshPart] = []
    for node_name, mesh_idx, wm, has_skin in mesh_instances:
        mesh_obj = meshes[mesh_idx]
        prims = mesh_obj.get("primitives") or []
        # For skinned meshes, keep bind-space vertices untouched (per glTF 2.0 spec)
        eff_wm = np.eye(4, dtype=np.float64) if has_skin else wm
        is_identity = bool(np.allclose(eff_wm, np.eye(4), atol=1e-7))
        rot3 = eff_wm[:3, :3]
        inv_t = np.linalg.inv(rot3).T if not is_identity else np.eye(3)

        for p_idx, prim in enumerate(prims):
            attrs = prim["attributes"]
            V = _read_accessor(gltf, bin_bytes, int(attrs["POSITION"])).astype(np.float32)
            if "indices" in prim:
                F = _read_accessor(gltf, bin_bytes, int(prim["indices"])).astype(np.int32).reshape(-1, 3)
            else:
                F = np.arange(len(V), dtype=np.int32).reshape(-1, 3)
            N = (
                _read_accessor(gltf, bin_bytes, int(attrs["NORMAL"])).astype(np.float32)
                if "NORMAL" in attrs
                else None
            )
            UV = (
                _read_accessor(gltf, bin_bytes, int(attrs["TEXCOORD_0"])).astype(np.float32)
                if "TEXCOORD_0" in attrs
                else None
            )
            TAN = (
                _read_accessor(gltf, bin_bytes, int(attrs["TANGENT"])).astype(np.float32)
                if "TANGENT" in attrs
                else None
            )
            COL = None
            if "COLOR_0" in attrs:
                c = _read_accessor(gltf, bin_bytes, int(attrs["COLOR_0"])).astype(np.float32)
                if c.max(initial=0.0) > 1.5:
                    c = c / 255.0
                COL = c[:, :3] if c.ndim == 2 and c.shape[1] >= 3 else c
            JOINTS = (
                _read_accessor(gltf, bin_bytes, int(attrs["JOINTS_0"])).astype(np.uint16).reshape(-1, 4)
                if "JOINTS_0" in attrs
                else None
            )
            WEIGHTS = (
                _read_accessor(gltf, bin_bytes, int(attrs["WEIGHTS_0"])).astype(np.float32).reshape(-1, 4)
                if "WEIGHTS_0" in attrs
                else None
            )

            if not is_identity:
                Vh = np.hstack([V.astype(np.float64), np.ones((len(V), 1), dtype=np.float64)])
                V = (Vh @ eff_wm.T)[:, :3].astype(np.float32)
                if N is not None:
                    Nt = N.astype(np.float64) @ inv_t.T
                    Nt /= np.maximum(np.linalg.norm(Nt, axis=1, keepdims=True), 1e-12)
                    N = Nt.astype(np.float32)
                if TAN is not None:
                    Tt = TAN[:, :3].astype(np.float64) @ rot3.T
                    Tt /= np.maximum(np.linalg.norm(Tt, axis=1, keepdims=True), 1e-12)
                    TAN = np.column_stack([Tt.astype(np.float32), TAN[:, 3]])

            mat = (
                materials[int(prim["material"])].clone()
                if "material" in prim and int(prim["material"]) < len(materials)
                else MaterialData(name=f"{node_name}_mat")
            )
            pname = node_name if len(prims) == 1 else f"{node_name}_{p_idx}"
            parts.append(
                MeshPart(
                    name=pname,
                    V=V,
                    F=F,
                    N=N,
                    UV=UV,
                    TAN=TAN,
                    COL=COL,
                    JOINTS=JOINTS,
                    WEIGHTS=WEIGHTS,
                    material=mat,
                )
            )

    # Parse skin[0] skeleton if present
    skeleton: Optional[SkeletonData] = None
    node_to_joint: Dict[int, int] = {}
    skins = gltf.get("skins") or []
    if skins and nodes:
        skin0 = skins[0]
        joint_nodes: List[int] = [int(i) for i in (skin0.get("joints") or [])]
        if joint_nodes:
            node_to_joint = {nidx: j for j, nidx in enumerate(joint_nodes)}
            parent_node_map: Dict[int, int] = {}
            for p_idx_n, nd in enumerate(nodes):
                for ch in nd.get("children") or []:
                    parent_node_map[int(ch)] = p_idx_n

            # Compute world bind matrices for every joint node via cached recursion
            world_cache: Dict[int, np.ndarray] = {}

            def _node_world(nidx: int) -> np.ndarray:
                if nidx in world_cache:
                    return world_cache[nidx]
                local_m = _node_local_matrix(nodes[nidx])
                pn = parent_node_map.get(nidx, -1)
                wm_n = (_node_world(pn) @ local_m) if pn >= 0 else local_m
                world_cache[nidx] = wm_n
                return wm_n

            joint_worlds = [_node_world(nidx) for nidx in joint_nodes]

            if "inverseBindMatrices" in skin0:
                raw_ibm = _read_accessor(gltf, bin_bytes, int(skin0["inverseBindMatrices"])).astype(np.float32)
                # glTF MAT4 is column-major -> transpose each 4x4 into row-major math convention
                ibm = np.transpose(raw_ibm.reshape(len(joint_nodes), 4, 4), (0, 2, 1)).copy()
            else:
                ibm = np.stack([np.linalg.inv(w).astype(np.float32) for w in joint_worlds], axis=0)

            # Build children list in joint-index space for default tail inference
            joint_children: List[List[int]] = [[] for _ in range(len(joint_nodes))]
            joint_parents: List[int] = []
            for j, nidx in enumerate(joint_nodes):
                pn = parent_node_map.get(nidx, -1)
                pj = node_to_joint.get(pn, -1)
                joint_parents.append(pj)
                if pj >= 0:
                    joint_children[pj].append(j)

            joint_defs: List[JointDef] = []
            for j, nidx in enumerate(joint_nodes):
                nd = nodes[nidx]
                if "translation" in nd:
                    tr = tuple(float(x) for x in nd["translation"][:3])
                elif "matrix" in nd:
                    lm = _node_local_matrix(nd)
                    tr = (float(lm[0, 3]), float(lm[1, 3]), float(lm[2, 3]))
                else:
                    tr = (0.0, 0.0, 0.0)

                if "rotation" in nd:
                    rot = tuple(float(x) for x in nd["rotation"][:4])
                elif "matrix" in nd:
                    lm = _node_local_matrix(nd)
                    rot = _mat3_to_quat_xyzw(lm[:3, :3])
                else:
                    rot = (0.0, 0.0, 0.0, 1.0)

                wh = tuple(float(x) for x in joint_worlds[j][:3, 3])
                extras = nd.get("extras") or {}
                if isinstance(extras, dict) and "b2m_tail" in extras and len(extras["b2m_tail"]) >= 3:
                    wt = tuple(float(x) for x in extras["b2m_tail"][:3])
                elif joint_children[j]:
                    c_heads = np.mean([joint_worlds[cj][:3, 3] for cj in joint_children[j]], axis=0)
                    if float(np.linalg.norm(c_heads - joint_worlds[j][:3, 3])) > 1e-4:
                        wt = (float(c_heads[0]), float(c_heads[1]), float(c_heads[2]))
                    else:
                        wt = (wh[0], wh[1] + 0.1, wh[2])
                else:
                    wt = (wh[0], wh[1] + 0.1, wh[2])

                radius = float(extras.get("b2m_radius", 0.05)) if isinstance(extras, dict) else 0.05
                group_id = int(extras.get("b2m_group", 0)) if isinstance(extras, dict) else 0

                joint_defs.append(
                    JointDef(
                        name=str(nd.get("name") or f"joint_{j}"),
                        parent=joint_parents[j],
                        translation=tr,  # type: ignore[arg-type]
                        rotation=rot,    # type: ignore[arg-type]
                        world_head=wh,   # type: ignore[arg-type]
                        world_tail=wt,   # type: ignore[arg-type]
                        radius=radius,
                        group_id=group_id,
                    )
                )

            skeleton = SkeletonData(
                name=str(skin0.get("name") or "Skeleton"),
                joints=joint_defs,
                inverse_bind_matrices=ibm,
            )

    # Parse animations targeting skeleton joints if present
    animations: List[AnimationClip] = []
    if (gltf.get("animations") or []) and skeleton is not None:
        for a_idx, anim in enumerate(gltf.get("animations") or []):
            samplers_raw = anim.get("samplers") or []
            tracks: List[AnimationTrack] = []
            for ch in anim.get("channels") or []:
                tgt = ch.get("target") or {}
                if "node" not in tgt or "path" not in tgt:
                    continue
                nidx = int(tgt["node"])
                if nidx not in node_to_joint:
                    continue
                smp = samplers_raw[int(ch["sampler"])]
                times = _read_accessor(gltf, bin_bytes, int(smp["input"])).astype(np.float32).reshape(-1)
                values = _read_accessor(gltf, bin_bytes, int(smp["output"])).astype(np.float32)
                tracks.append(
                    AnimationTrack(
                        joint_index=node_to_joint[nidx],
                        path=str(tgt["path"]),
                        times=times,
                        values=values,
                    )
                )
            if tracks:
                animations.append(
                    AnimationClip(
                        name=str(anim.get("name") or f"anim_{a_idx}"),
                        tracks=tracks,
                    )
                )

    return SceneModel(parts=parts, source_path=p, skeleton=skeleton, animations=animations)


def load_obj(path: Path | str) -> SceneModel:
    """Load a Wavefront .obj file (triangulating n-gons and splitting by `o` groups)."""
    p = Path(path)
    pos_list: List[List[float]] = []
    uv_list: List[List[float]] = []
    nrm_list: List[List[float]] = []
    groups: List[Tuple[str, List[Tuple[int, int, int]]]] = []
    cur_name = p.stem
    cur_faces: List[Tuple[int, int, int]] = []
    # Map (vi, ti, ni) -> local vertex index per group
    group_maps: List[Dict[Tuple[int, int, int], int]] = []
    cur_map: Dict[Tuple[int, int, int], int] = {}

    def flush() -> None:
        nonlocal cur_faces, cur_map
        if cur_faces:
            groups.append((cur_name, cur_faces))
            group_maps.append(cur_map)
            cur_faces = []
            cur_map = {}

    for raw_line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("v "):
            toks = line.split()
            pos_list.append([float(toks[1]), float(toks[2]), float(toks[3])])
        elif line.startswith("vt "):
            toks = line.split()
            uv_list.append([float(toks[1]), 1.0 - float(toks[2])])
        elif line.startswith("vn "):
            toks = line.split()
            nrm_list.append([float(toks[1]), float(toks[2]), float(toks[3])])
        elif line.startswith("o ") or line.startswith("g "):
            flush()
            cur_name = line.split(None, 1)[1].strip() or p.stem
        elif line.startswith("f "):
            toks = line.split()[1:]
            idx_list: List[int] = []
            for tok in toks:
                segs = tok.split("/")
                vi = int(segs[0]) - 1 if segs[0] else -1
                if vi < 0:
                    vi = len(pos_list) + vi + 1
                ti = int(segs[1]) - 1 if len(segs) > 1 and segs[1] else -1
                ni = int(segs[2]) - 1 if len(segs) > 2 and segs[2] else -1
                key = (vi, ti, ni)
                if key not in cur_map:
                    cur_map[key] = len(cur_map)
                idx_list.append(cur_map[key])
            for k in range(1, len(idx_list) - 1):
                cur_faces.append((idx_list[0], idx_list[k], idx_list[k + 1]))
    flush()

    pos_arr = np.array(pos_list, dtype=np.float32) if pos_list else np.zeros((0, 3), dtype=np.float32)
    uv_arr = np.array(uv_list, dtype=np.float32) if uv_list else None
    nrm_arr = np.array(nrm_list, dtype=np.float32) if nrm_list else None

    parts: List[MeshPart] = []
    for (gname, faces), vmap in zip(groups, group_maps):
        nv = len(vmap)
        V = np.zeros((nv, 3), dtype=np.float32)
        has_uv = uv_arr is not None and any(k[1] >= 0 for k in vmap)
        has_n = nrm_arr is not None and any(k[2] >= 0 for k in vmap)
        UV = np.zeros((nv, 2), dtype=np.float32) if has_uv else None
        N = np.zeros((nv, 3), dtype=np.float32) if has_n else None
        for (vi, ti, ni), li in vmap.items():
            V[li] = pos_arr[vi]
            if UV is not None and ti >= 0 and uv_arr is not None:
                UV[li] = uv_arr[ti]
            if N is not None and ni >= 0 and nrm_arr is not None:
                N[li] = nrm_arr[ni]
        part = MeshPart(name=gname, V=V, F=np.array(faces, dtype=np.int32), N=N, UV=UV)
        if part.N is None:
            recompute_normals_and_tangents(part)
        parts.append(part)

    return SceneModel(parts=parts, source_path=p)


def load_mesh(path: Path | str) -> SceneModel:
    """Load either a .glb or .obj 3D mesh into a SceneModel."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Mesh file not found: {p}")
    ext = p.suffix.lower()
    if ext == ".glb":
        return load_glb(p)
    if ext == ".obj":
        return load_obj(p)
    raise ValueError(f"Unsupported mesh format '{ext}' (expected .glb or .obj): {p}")


def _pad4(buf: bytearray, pad_byte: int = 0) -> None:
    rem = len(buf) % 4
    if rem:
        buf.extend(bytes([pad_byte]) * (4 - rem))


def save_glb(scene: SceneModel, out_path: Path | str) -> Dict[str, Any]:
    """Write a SceneModel to a spec-compliant glTF 2.0 .glb using an atomic write."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    bin_buf = bytearray()
    buffer_views: List[Dict[str, Any]] = []
    accessors: List[Dict[str, Any]] = []
    images: List[Dict[str, Any]] = []
    textures: List[Dict[str, Any]] = []
    materials: List[Dict[str, Any]] = []
    meshes: List[Dict[str, Any]] = []
    nodes: List[Dict[str, Any]] = []

    samplers: List[Dict[str, Any]] = [
        {"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}
    ]

    def append_bytes(data: bytes, target: Optional[int] = None) -> int:
        _pad4(bin_buf, 0)
        offset = len(bin_buf)
        bin_buf.extend(data)
        bv: Dict[str, Any] = {"buffer": 0, "byteOffset": offset, "byteLength": len(data)}
        if target is not None:
            bv["target"] = target
        bv_idx = len(buffer_views)
        buffer_views.append(bv)
        return bv_idx

    def append_accessor(
        arr: np.ndarray,
        comp_type: int,
        acc_type: str,
        target: Optional[int] = None,
        include_minmax: bool = False,
    ) -> int:
        c_arr = np.ascontiguousarray(arr)
        bv_idx = append_bytes(c_arr.tobytes(), target=target)
        acc: Dict[str, Any] = {
            "bufferView": bv_idx,
            "componentType": comp_type,
            "count": int(c_arr.shape[0]),
            "type": acc_type,
        }
        if include_minmax and len(c_arr) > 0:
            if c_arr.ndim == 1:
                acc["min"] = [float(c_arr.min())]
                acc["max"] = [float(c_arr.max())]
            else:
                acc["min"] = [float(x) for x in c_arr.min(axis=0)]
                acc["max"] = [float(x) for x in c_arr.max(axis=0)]
        acc_idx = len(accessors)
        accessors.append(acc)
        return acc_idx

    def add_image_tex(png_bytes: bytes) -> int:
        bv_idx = append_bytes(png_bytes, target=None)
        mime = "image/jpeg" if png_bytes[:2] == b"\xff\xd8" else "image/png"
        img_idx = len(images)
        images.append({"bufferView": bv_idx, "mimeType": mime})
        tex_idx = len(textures)
        textures.append({"sampler": 0, "source": img_idx})
        return tex_idx

    total_verts = 0
    total_tris = 0
    part_has_skin: List[bool] = []

    for p_idx, part in enumerate(scene.parts):
        V = np.ascontiguousarray(part.V, dtype=np.float32)
        F = np.ascontiguousarray(part.F, dtype=np.uint32).reshape(-1)
        total_verts += len(V)
        total_tris += len(F) // 3

        attrs: Dict[str, int] = {}
        attrs["POSITION"] = append_accessor(V, 5126, "VEC3", 34962, include_minmax=True)

        if part.N is not None and len(part.N) == len(V):
            N = np.ascontiguousarray(part.N, dtype=np.float32)
            attrs["NORMAL"] = append_accessor(N, 5126, "VEC3", 34962)

        if part.UV is not None and len(part.UV) == len(V):
            UV = np.ascontiguousarray(part.UV, dtype=np.float32)
            attrs["TEXCOORD_0"] = append_accessor(UV, 5126, "VEC2", 34962)

        if part.TAN is not None and len(part.TAN) == len(V):
            TAN = np.ascontiguousarray(part.TAN, dtype=np.float32)
            attrs["TANGENT"] = append_accessor(TAN, 5126, "VEC4", 34962)

        if part.COL is not None and len(part.COL) == len(V):
            col = np.ascontiguousarray(part.COL[:, :3], dtype=np.float32)
            attrs["COLOR_0"] = append_accessor(col, 5126, "VEC3", 34962)

        has_skin_attrs = (
            part.JOINTS is not None
            and part.WEIGHTS is not None
            and len(part.JOINTS) == len(V)
            and len(part.WEIGHTS) == len(V)
        )
        if has_skin_attrs:
            assert part.JOINTS is not None and part.WEIGHTS is not None
            J_arr = np.ascontiguousarray(part.JOINTS, dtype=np.uint16).reshape(len(V), 4)
            W_arr = np.ascontiguousarray(part.WEIGHTS, dtype=np.float32).reshape(len(V), 4)
            attrs["JOINTS_0"] = append_accessor(J_arr, 5123, "VEC4", 34962)
            attrs["WEIGHTS_0"] = append_accessor(W_arr, 5126, "VEC4", 34962)
        part_has_skin.append(has_skin_attrs)

        idx_acc = append_accessor(F, 5125, "SCALAR", 34963)

        mat = part.material
        pbr: Dict[str, Any] = {
            "baseColorFactor": [float(x) for x in mat.base_color_factor[:4]],
            "metallicFactor": float(mat.metallic_factor),
            "roughnessFactor": float(mat.roughness_factor),
        }
        if mat.albedo_png is not None:
            pbr["baseColorTexture"] = {"index": add_image_tex(mat.albedo_png)}
        mat_dict: Dict[str, Any] = {
            "name": mat.name or f"{part.name}_mat",
            "pbrMetallicRoughness": pbr,
            "doubleSided": bool(mat.double_sided),
        }
        if mat.alpha_mode and mat.alpha_mode != "OPAQUE":
            mat_dict["alphaMode"] = mat.alpha_mode
        if mat.normal_png is not None:
            nt: Dict[str, Any] = {"index": add_image_tex(mat.normal_png)}
            if abs(mat.normal_scale - 1.0) > 1e-5:
                nt["scale"] = float(mat.normal_scale)
            mat_dict["normalTexture"] = nt
        mat_idx = len(materials)
        materials.append(mat_dict)

        meshes.append(
            {
                "name": part.name or f"part_{p_idx}",
                "primitives": [{"attributes": attrs, "indices": idx_acc, "material": mat_idx}],
            }
        )
        nodes.append({"name": part.name or f"part_{p_idx}", "mesh": p_idx})

    scene_root_nodes: List[int] = list(range(len(nodes)))
    skins_out: List[Dict[str, Any]] = []
    animations_out: List[Dict[str, Any]] = []

    if scene.skeleton is not None and len(scene.skeleton.joints) > 0:
        skel = scene.skeleton
        n_joints = len(skel.joints)
        base_joint_node = len(nodes)
        joint_node_indices = [base_joint_node + j for j in range(n_joints)]

        children_map: List[List[int]] = [[] for _ in range(n_joints)]
        root_joint_nodes: List[int] = []
        for j, jd in enumerate(skel.joints):
            if 0 <= jd.parent < n_joints:
                children_map[jd.parent].append(joint_node_indices[j])
            else:
                root_joint_nodes.append(joint_node_indices[j])

        for j, jd in enumerate(skel.joints):
            j_node: Dict[str, Any] = {
                "name": jd.name or f"joint_{j}",
                "translation": [float(x) for x in jd.translation[:3]],
                "rotation": [float(x) for x in jd.rotation[:4]],
                "extras": {
                    "b2m_tail": [float(x) for x in jd.world_tail[:3]],
                    "b2m_radius": float(jd.radius),
                    "b2m_group": int(jd.group_id),
                },
            }
            if children_map[j]:
                j_node["children"] = children_map[j]
            nodes.append(j_node)

        for p_idx, skinned in enumerate(part_has_skin):
            if skinned:
                nodes[p_idx]["skin"] = 0

        scene_root_nodes.extend(root_joint_nodes)

        # Transpose (J, 4, 4) row-major -> glTF column-major MAT4; NO bufferView.target per spec
        ibm_row = np.asarray(skel.inverse_bind_matrices, dtype=np.float32).reshape(n_joints, 4, 4)
        ibm_col = np.ascontiguousarray(np.transpose(ibm_row, (0, 2, 1)), dtype=np.float32)
        ibm_acc = append_accessor(ibm_col, 5126, "MAT4", target=None, include_minmax=False)

        skin_obj: Dict[str, Any] = {
            "name": skel.name or "Skeleton",
            "joints": joint_node_indices,
            "inverseBindMatrices": ibm_acc,
        }
        if root_joint_nodes:
            skin_obj["skeleton"] = root_joint_nodes[0]
        skins_out.append(skin_obj)

        for a_idx, clip in enumerate(scene.animations or []):
            anim_samplers: List[Dict[str, Any]] = []
            anim_channels: List[Dict[str, Any]] = []
            for track in clip.tracks:
                if not (0 <= track.joint_index < n_joints):
                    continue
                times = np.ascontiguousarray(track.times, dtype=np.float32).reshape(-1)
                if len(times) == 0:
                    continue
                in_acc = append_accessor(times, 5126, "SCALAR", target=None, include_minmax=True)
                if track.path == "rotation":
                    vals = np.ascontiguousarray(track.values, dtype=np.float32).reshape(len(times), 4)
                    out_acc = append_accessor(vals, 5126, "VEC4", target=None, include_minmax=False)
                elif track.path in ("translation", "scale"):
                    vals = np.ascontiguousarray(track.values, dtype=np.float32).reshape(len(times), 3)
                    out_acc = append_accessor(vals, 5126, "VEC3", target=None, include_minmax=False)
                else:
                    vals = np.ascontiguousarray(track.values, dtype=np.float32).reshape(len(times), -1)
                    acc_t = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4"}.get(vals.shape[1], "SCALAR")
                    out_acc = append_accessor(vals, 5126, acc_t, target=None, include_minmax=False)
                smp_idx = len(anim_samplers)
                anim_samplers.append(
                    {
                        "input": in_acc,
                        "interpolation": "LINEAR",
                        "output": out_acc,
                    }
                )
                anim_channels.append(
                    {
                        "sampler": smp_idx,
                        "target": {
                            "node": joint_node_indices[track.joint_index],
                            "path": track.path,
                        },
                    }
                )
            if anim_channels:
                animations_out.append(
                    {
                        "name": clip.name or f"anim_{a_idx}",
                        "samplers": anim_samplers,
                        "channels": anim_channels,
                    }
                )

    _pad4(bin_buf, 0)
    gltf_doc: Dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "banana2mesh-toolkit"},
        "scene": 0,
        "scenes": [{"name": "Scene", "nodes": scene_root_nodes}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_buf)}],
    }
    if images:
        gltf_doc["samplers"] = samplers
        gltf_doc["images"] = images
        gltf_doc["textures"] = textures
    if skins_out:
        gltf_doc["skins"] = skins_out
    if animations_out:
        gltf_doc["animations"] = animations_out

    json_bytes = bytearray(json.dumps(gltf_doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    _pad4(json_bytes, 0x20)

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    header = struct.pack("<III", GLB_MAGIC, GLB_VERSION, total_len)
    j_hdr = struct.pack("<II", len(json_bytes), CHUNK_JSON)
    b_hdr = struct.pack("<II", len(bin_buf), CHUNK_BIN)

    fd, tmp_name = tempfile.mkstemp(prefix=".b2m_tmp_", suffix=".glb", dir=str(out.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(header)
            f.write(j_hdr)
            f.write(json_bytes)
            f.write(b_hdr)
            f.write(bin_buf)
        os.replace(tmp_name, out)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    res: Dict[str, Any] = {
        "path": str(out),
        "parts": len(scene.parts),
        "vertices": int(total_verts),
        "triangles": int(total_tris),
        "size_kb": round(out.stat().st_size / 1024.0, 2),
    }
    if skins_out and scene.skeleton is not None:
        res["joints"] = len(scene.skeleton.joints)
    if animations_out:
        res["animations"] = len(animations_out)
    return res


def save_obj(scene: SceneModel, out_path: Path | str) -> Dict[str, Any]:
    """Export SceneModel to Wavefront .obj (+ .mtl and texture PNGs if present)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mtl_path = out.with_suffix(".mtl")

    mtl_lines: List[str] = ["# Generated by banana2mesh mesh toolkit\n"]
    obj_lines: List[str] = [f"# Generated by banana2mesh mesh toolkit\nmtllib {mtl_path.name}\n"]

    v_off = 1
    vt_off = 1
    vn_off = 1
    total_v = 0
    total_f = 0

    for idx, part in enumerate(scene.parts):
        safe_name = (part.name or f"part_{idx}").replace(" ", "_")
        mat_name = f"mat_{safe_name}"
        mat = part.material
        r, g, b = mat.base_color_factor[:3]
        mtl_lines.append(f"\nnewmtl {mat_name}\nKd {r:.4f} {g:.4f} {b:.4f}\nNs 64.0\n")
        if mat.albedo_png is not None:
            alb_file = out.parent / f"{out.stem}_{safe_name}_albedo.png"
            alb_file.write_bytes(mat.albedo_png)
            mtl_lines.append(f"map_Kd {alb_file.name}\n")
        if mat.normal_png is not None:
            nrm_file = out.parent / f"{out.stem}_{safe_name}_normal.png"
            nrm_file.write_bytes(mat.normal_png)
            mtl_lines.append(f"map_Bump {nrm_file.name}\n")

        obj_lines.append(f"\no {safe_name}\nusemtl {mat_name}\n")
        V = part.V
        N = part.N
        UV = part.UV
        F = part.F
        total_v += len(V)
        total_f += len(F)

        for x, y, z in V:
            obj_lines.append(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        has_uv = UV is not None and len(UV) == len(V)
        has_n = N is not None and len(N) == len(V)
        if has_uv and UV is not None:
            for u, v in UV:
                obj_lines.append(f"vt {u:.6f} {1.0 - v:.6f}\n")
        if has_n and N is not None:
            for nx, ny, nz in N:
                obj_lines.append(f"vn {nx:.6f} {ny:.6f} {nz:.6f}\n")

        for a, b_i, c in F:
            ia, ib, ic = int(a), int(b_i), int(c)
            if has_uv and has_n:
                obj_lines.append(
                    f"f {ia+v_off}/{ia+vt_off}/{ia+vn_off} "
                    f"{ib+v_off}/{ib+vt_off}/{ib+vn_off} "
                    f"{ic+v_off}/{ic+vt_off}/{ic+vn_off}\n"
                )
            elif has_uv:
                obj_lines.append(f"f {ia+v_off}/{ia+vt_off} {ib+v_off}/{ib+vt_off} {ic+v_off}/{ic+vt_off}\n")
            elif has_n:
                obj_lines.append(f"f {ia+v_off}//{ia+vn_off} {ib+v_off}//{ib+vn_off} {ic+v_off}//{ic+vn_off}\n")
            else:
                obj_lines.append(f"f {ia+v_off} {ib+v_off} {ic+v_off}\n")

        v_off += len(V)
        if has_uv:
            vt_off += len(V)
        if has_n:
            vn_off += len(V)

    mtl_path.write_text("".join(mtl_lines), encoding="utf-8")
    out.write_text("".join(obj_lines), encoding="utf-8")
    return {
        "path": str(out),
        "mtl": str(mtl_path),
        "parts": len(scene.parts),
        "vertices": int(total_v),
        "triangles": int(total_f),
        "size_kb": round(out.stat().st_size / 1024.0, 2),
    }


def save_mesh(scene: SceneModel, out_path: Path | str) -> Dict[str, Any]:
    """Save SceneModel to .glb or .obj based on file extension."""
    out = Path(out_path)
    ext = out.suffix.lower()
    if ext == ".glb":
        return save_glb(scene, out)
    if ext == ".obj":
        return save_obj(scene, out)
    raise ValueError(f"Unsupported output extension '{ext}' (expected .glb or .obj): {out}")
