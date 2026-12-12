// Surfaces built from curves and sections.
#pragma once
#include <functional>
#include <string>
#include <vector>

#include "b2m/cad/curve.hpp"
#include "b2m/cad/mesh.hpp"
#include "b2m/cad/profile.hpp"

namespace b2m::cad {

enum class Cap { none, flat, point };

// Sweeps section(s) along the curve, s in [0, 1] by arc length. A section point (x, y) is placed at
// P + N x + B y. All sections must have the same vertex count. Cap::point closes an end with a single
// apex on the curve. UVs: (arc length along the curve, arc length around the section), in metres.
Mesh loft(const Curve& c, const CurveFrames& frames, const std::function<Profile(double)>& section, Cap start,
          Cap end, const std::string& name, const std::string& material);

// Solid of revolution about +Y from an open (radius, height) polyline; zero radius closes the axis.
Mesh revolve(const std::vector<Vec2>& rh, int segments, const std::string& name, const std::string& material);

// Sweep along a closed loop (first point not repeated). Rotation-minimizing frames are transported around
// the loop and their holonomy (the leftover rotation at the seam) is spread evenly, so the surface closes
// without a twist. Welded; faces outwards.
Mesh loft_closed(const Curve& loop, Vec3 up, const std::function<Profile(double)>& section, const std::string& name,
                 const std::string& material);

// Revolves a closed (radius, height) profile (first point not repeated) about +Y: (r, h) at angle u goes to
// (r cos u, h * axial(u), r sin u). Welded torus-like solid; faces outwards for either profile winding.
Mesh revolve_closed(const std::vector<Vec2>& rh, int segments, const std::string& name, const std::string& material,
                    const std::function<double(double)>& axial = nullptr);

// Connects closed rings of equal size with quads, optionally capping the first and last ring with a fan
// from its centroid (the ring must be star-shaped about it). Faces outwards when the result is closed.
Mesh ring_stack(const std::vector<std::vector<Vec3>>& rings, bool cap_first, bool cap_last, const std::string& name,
                const std::string& material);

// Round tube along a polyline: smoothed by Chaikin corner cutting (ends kept), resampled evenly, radius(s)
// for s in [0, 1] along it; flat cap at the start, `end` at the end.
Mesh tube(const std::vector<Vec3>& points, const std::function<double(double)>& radius, Vec3 up, Cap end,
          const std::string& name, const std::string& material, int sides = 16, int samples = 48, int smooth = 3);

// Prism from a simple polygon in the XY plane (any orientation), z in [-depth/2, depth/2].
Mesh extrude(const std::vector<Vec2>& polygon, double depth, const std::string& name, const std::string& material);

// Ear clipping of a simple polygon; triangles are counter-clockwise.
std::vector<Tri> triangulate(const std::vector<Vec2>& polygon);

}  // namespace b2m::cad
