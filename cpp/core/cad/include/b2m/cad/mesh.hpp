// Triangle meshes with metre-scale UVs and tangents.
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "b2m/cad/vec.hpp"

namespace b2m::cad {

using Tri = std::array<uint32_t, 3>;

struct Mesh {
  std::string name;
  std::string material;
  std::string back;  // back-face material; empty = same as material
  std::vector<Vec3> V, N, T;
  std::vector<Vec2> UV;
  std::vector<Tri> F;  // counter-clockwise seen from outside
};

struct Bounds {
  Vec3 lo{1e300, 1e300, 1e300}, hi{-1e300, -1e300, -1e300};
};

void compute_normals(Mesh& m);   // area-weighted smooth normals
void compute_tangents(Mesh& m);  // from UV derivatives, orthogonal to N
void finish(Mesh& m);            // fills missing UV (zeros), N and T

// Splits vertices whose incident faces disagree by more than `angle` (radians), so hard edges such
// as a blade's cutting edge get crisp normals while curved surfaces stay smooth. Recomputes T.
void crease(Mesh& m, double angle);

Mesh merged(const std::vector<Mesh>& parts, const std::string& name, const std::string& material);
Mesh transformed(const Mesh& m, const Frame& f);
Mesh mirrored_x(const Mesh& m);  // x -> -x with winding flipped, so the result stays outward-facing
// Loop subdivision of a closed manifold triangle mesh (`levels` times; each splits every triangle in four and
// smooths towards the limit surface). UVs are dropped; normals and tangents are recomputed.
Mesh loop_subdivided(const Mesh& m, int levels);

Bounds bounds(const Mesh& m);
double signed_volume(const Mesh& m);     // > 0 for a closed, outward-oriented mesh
bool is_closed_manifold(const Mesh& m);  // every edge shared by exactly two faces in opposite directions

}  // namespace b2m::cad
