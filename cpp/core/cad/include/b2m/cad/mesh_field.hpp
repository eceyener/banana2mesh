// Signed distance to a closed triangle mesh: the field of an imported body (or any closed surface), so it can
// stand wherever an analytic SDF does (garments cut from the form, sockets on the surface, fur roots).
#pragma once
#include <array>
#include <vector>

#include "b2m/cad/mesh.hpp"

namespace b2m::cad {

class MeshField {
 public:
  // `m` must be closed, manifold and outward-oriented (counter-clockwise seen from outside).
  explicit MeshField(const Mesh& m);

  // Signed Euclidean distance, negative inside. Exact (closest triangle through a BVH, sign from the
  // angle-weighted pseudonormal of the closest feature, Baerentzen and Aanaes 2005), except where
  // accelerate() has cached the far field.
  double operator()(Vec3 p) const;
  Vec3 closest(Vec3 p) const;  // closest point on the surface

  // Caches the field on a grid of spacing h over [lo, hi]. Queries in the grid whose trilinear value lies
  // farther than 2 h from the surface return that value (sign exact, magnitude within about h); nearer ones
  // stay exact.
  void accelerate(Vec3 lo, Vec3 hi, double h);

  const Mesh& mesh() const { return mesh_; }

 private:
  struct Node {
    Vec3 lo, hi;
    uint32_t first, count;  // leaf: triangles [first, first + count); inner: count = 0, children first and right
    uint32_t right;
  };
  struct Hit {
    double d2 = 1e300;
    uint32_t tri = 0;
    int feature = 0;  // 0..2 vertex, 3..5 edge (v0v1, v1v2, v2v0), 6 face
    Vec3 point;
  };
  Mesh mesh_;
  std::vector<uint32_t> order_;  // triangle ids in BVH order
  std::vector<Node> nodes_;
  std::vector<Vec3> vertex_n_, face_n_;
  std::vector<std::array<Vec3, 3>> edge_n_;  // per triangle, edges v0v1, v1v2, v2v0
  // far-field cache
  Vec3 grid_lo_{};
  double grid_h_ = 0;
  int nx_ = 0, ny_ = 0, nz_ = 0;
  std::vector<float> grid_;

  uint32_t build(uint32_t first, uint32_t count, int depth);
  Hit nearest(Vec3 p) const;
  double exact(Vec3 p) const;
};

}  // namespace b2m::cad
