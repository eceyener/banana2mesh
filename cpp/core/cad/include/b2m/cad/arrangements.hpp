// Fast Winding Number (Barill et al. 2018) and BVH-accelerated local exact arrangement booleans.
//
// Solves the O(N^2) tree-depth bottleneck of global BSP trees on curved high-resolution meshes (spheres,
// cylinders, organic limbs, multi-cutter arrays) by combining:
//   1. A bounding volume hierarchy (BVH) with multipole solid-angle approximations for O(log N) generalized
//      winding number queries: w(p) = (1 / 4*pi) * sum_f Omega_f(p).
//   2. BVH overlap pruning so only triangles inside the active intersection zone enter exact clipping.
#pragma once
#include <vector>

#include "b2m/cad/csg.hpp"
#include "b2m/cad/mesh.hpp"

namespace b2m::cad {

// BVH-accelerated generalized winding number evaluator (Barill et al. 2018).
class FastWindingNumber {
 public:
  FastWindingNumber() = default;
  explicit FastWindingNumber(const Mesh& m);

  // Generalized winding number w(p): ~1.0 strictly inside a closed outward-oriented solid, ~0.0 outside.
  double operator()(Vec3 p, double beta = 2.0) const;
  bool inside(Vec3 p, double threshold = 0.5) const { return (*this)(p) > threshold; }

  // Dual-BVH surface intersection test: returns true if any triangle of `this` intersects or touches `other`.
  bool surfaces_intersect(const FastWindingNumber& other, double eps = 1e-7) const;

 private:
  struct TriData {
    Vec3 a, b, c;
    Vec3 centroid;
    Vec3 area_normal;  // 0.5 * (b - a) x (c - a)
    double max_radius = 0.0;
    Bounds box;
  };

  struct BvhNode {
    Bounds box;
    Vec3 center{0, 0, 0};
    double radius = 0.0;
    Vec3 P{0, 0, 0};       // Dipole vector: sum of area_normal
    double Q[3][3]{};      // Quadrupole tensor: sum of (centroid - center) (x) area_normal
    int left = -1;
    int right = -1;
    uint32_t start = 0;
    uint32_t count = 0;
  };

  int build_node(uint32_t start, uint32_t count);
  double eval_node(int node_idx, Vec3 p, double beta) const;
  bool nodes_intersect(int idx_a, const FastWindingNumber& other, int idx_b, double eps) const;
  static bool tri_tri_overlap(const TriData& t1, const TriData& t2, double eps);
  static double exact_solid_angle(Vec3 a, Vec3 b, Vec3 c, Vec3 p);

  std::vector<TriData> tris_;
  std::vector<BvhNode> nodes_;
};

// BVH-pruned arrangement boolean using FastWindingNumber for non-intersecting shell/triangle classification
// and local exact clipping around active intersection seams.
CsgResult boolean_arrangements(BoolOp op, const std::vector<Mesh>& operands);

}  // namespace b2m::cad
