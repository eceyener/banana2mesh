"""Universal 3D spatial region selectors and UV-seam-safe canonical vertex grouping."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class RegionSpec:
    """Composable 3D selection mask (all specified predicates are intersected)."""

    part: Optional[str] = None
    box: Optional[Tuple[float, float, float, float, float, float]] = None  # xmin,ymin,zmin,xmax,ymax,zmax
    sphere: Optional[Tuple[float, float, float, float]] = None             # cx,cy,cz,radius
    y_range: Optional[Tuple[float, float]] = None                          # ymin,ymax
    plane: Optional[Tuple[float, float, float, float]] = None              # nx,ny,nz,d -> dot(n,p)+d <= 0
    falloff: float = 0.0
    invert: bool = False

    def has_spatial_filter(self) -> bool:
        return any(x is not None for x in (self.box, self.sphere, self.y_range, self.plane))


def parse_floats(text: Optional[str], expected: int, label: str) -> Optional[Tuple[float, ...]]:
    if text is None or not str(text).strip():
        return None
    parts = [s.strip() for s in str(text).split(",")]
    if len(parts) != expected:
        raise ValueError(f"{label} expects {expected} comma-separated numbers, got '{text}'")
    return tuple(float(s) for s in parts)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-8), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def select_vertex_weights(V: np.ndarray, spec: RegionSpec) -> np.ndarray:
    """Return per-vertex selection weight in [0, 1] for vertices V (N, 3)."""
    n = len(V)
    if n == 0:
        return np.zeros(0, dtype=np.float32)

    if not spec.has_spatial_filter():
        w = np.ones(n, dtype=np.float32)
        return (1.0 - w) if spec.invert else w

    # Compute signed distance to the intersection of spatial primitives (<=0 inside, >0 outside)
    sd = np.full(n, -1e9, dtype=np.float32)

    if spec.box is not None:
        x0, y0, z0, x1, y1, z1 = spec.box
        lo = np.array([min(x0, x1), min(y0, y1), min(z0, z1)], dtype=np.float32)
        hi = np.array([max(x0, x1), max(y0, y1), max(z0, z1)], dtype=np.float32)
        center = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        q = np.abs(V - center) - half
        out_d = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        in_d = np.minimum(np.max(q, axis=1), 0.0)
        sd = np.maximum(sd, (out_d + in_d).astype(np.float32))

    if spec.sphere is not None:
        cx, cy, cz, r = spec.sphere
        c = np.array([cx, cy, cz], dtype=np.float32)
        d = np.linalg.norm(V - c, axis=1) - float(abs(r))
        sd = np.maximum(sd, d.astype(np.float32))

    if spec.y_range is not None:
        y0, y1 = min(spec.y_range[0], spec.y_range[1]), max(spec.y_range[0], spec.y_range[1])
        d = np.maximum(y0 - V[:, 1], V[:, 1] - y1)
        sd = np.maximum(sd, d.astype(np.float32))

    if spec.plane is not None:
        nx, ny, nz, d_val = spec.plane
        nvec = np.array([nx, ny, nz], dtype=np.float32)
        nlen = float(np.linalg.norm(nvec))
        if nlen < 1e-8:
            raise ValueError("Plane normal vector cannot be zero.")
        nvec /= nlen
        d = (V @ nvec) + float(d_val) / nlen
        sd = np.maximum(sd, d.astype(np.float32))

    if spec.falloff > 1e-6:
        # 1.0 strictly inside (sd <= 0), smoothly fading to 0.0 at sd == falloff
        w = 1.0 - _smoothstep(0.0, float(spec.falloff), sd)
    else:
        w = (sd <= 0.0).astype(np.float32)

    return (1.0 - w).astype(np.float32) if spec.invert else w


def canonical_position_groups(V: np.ndarray, eps: float = 1e-6) -> Tuple[np.ndarray, np.ndarray, int]:
    """Group coincident 3D vertices (e.g. split UV-chart seam copies) into canonical position IDs.

    Returns:
        canon_id: (N,) int32 mapping each vertex to its canonical group [0..n_canon-1]
        counts:   (n_canon,) int32 number of vertices sharing each canonical position
        n_canon:  number of unique 3D positions
    """
    nv = len(V)
    if nv == 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), 0
    scale = 1.0 / max(float(eps), 1e-9)
    q = np.rint(V.astype(np.float64) * scale).astype(np.int64)
    # Lexicographic sort via structured view for O(N log N) exact hashing with zero collisions
    q_contig = np.ascontiguousarray(q)
    dt = np.dtype([("x", np.int64), ("y", np.int64), ("z", np.int64)])
    view = q_contig.view(dt).reshape(-1)
    _, inv, counts = np.unique(view, return_inverse=True, return_counts=True)
    return inv.astype(np.int32), counts.astype(np.int32), int(len(counts))
