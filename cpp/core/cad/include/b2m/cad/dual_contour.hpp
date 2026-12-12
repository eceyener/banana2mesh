// Dual Contouring with Quadratic Error Function (QEF) minimization (Ju et al. 2002).
//
// Extracts a closed, watertight triangle mesh from an implicit signed distance field (SDF) or boolean
// combination of closed meshes while preserving sharp edges and corners via Hermite normal constraints:
//   v* = argmin_x sum_e (n_e^T (x - p_e))^2 + lambda ||x - p_bar||^2.
#pragma once
#include <string>
#include <vector>

#include "b2m/cad/csg.hpp"
#include "b2m/cad/mesh.hpp"
#include "b2m/cad/sdf.hpp"

namespace b2m::cad {

// Solve 3D Quadratic Error Function for a dual cell given Hermite crossing points `pts` and unit normals `norms`,
// clamped to the cell bounding box `[cell_lo, cell_hi]`.
Vec3 solve_qef(const std::vector<Vec3>& pts, const std::vector<Vec3>& norms, Vec3 cell_lo, Vec3 cell_hi,
               double reg = 1e-3);

// Extract a closed manifold triangle mesh from `sdf` over `[lo, hi]` at grid spacing `h` using QEF Dual Contouring.
Mesh dual_contour_sdf(const Sdf& sdf, Vec3 lo, Vec3 hi, double h, const std::string& name,
                      const std::string& material);

// Volumetric CSG boolean using MeshField + QEF Dual Contouring.
CsgResult boolean_dual_contour(BoolOp op, const std::vector<Mesh>& operands, double resolution = 0.0);

}  // namespace b2m::cad
