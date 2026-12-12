// Mesh refinement, frame-explicit space deformations (twist, taper, bend, surface_wrap), and procedural
// surface displacement (Simplex/Perlin FBM noise, Worley cellular stone/scales, architectural flutes, hammer tooling).
#pragma once
#include <cstdint>
#include <string>

#include "b2m/cad/mesh.hpp"

namespace b2m::cad {

// Subdivides edges longer than `max_edge` by longest-edge bisection across shared welded edges, preserving
// closed manifold topology (`is_closed_solid`).
Mesh refine(const Mesh& m, double max_edge);

// Rotates vertices around `axis.y` (origin `axis.o`) by angle `rate_rad_per_m * local_y`.
Mesh twist(const Mesh& m, const Frame& axis, double rate_rad_per_m);

// Scales local XZ cross-section perpendicular to `axis.y` linearly from `scale_start` at `y = s_min` to
// `scale_end` at `y = s_max`.
Mesh taper(const Mesh& m, const Frame& axis, double s_min, double s_max, double scale_start, double scale_end);

// Bends the mesh along `axis.y` in the `axis.y - axis.x` plane with curvature `k` (1/radius, 1/m) over `[s_min, s_max]`.
Mesh bend(const Mesh& m, const Frame& axis, double curvature, double s_min, double s_max);

enum class DisplacePattern { noise, worley, flutes, tooling };

// Displaces vertices along their smoothed welded vertex normals by `depth * pattern(p / scale)`, recomputing
// post-displacement normals and tangents while preserving watertight topology.
Mesh displace(const Mesh& m, DisplacePattern pattern, double depth, double scale, int octaves = 3,
              uint32_t seed = 42);

// Wraps a flat XY relief mesh onto a cylinder of `radius` around `axis.y`.
Mesh cylindrical_wrap(const Mesh& m, const Frame& axis, double radius);

}  // namespace b2m::cad
