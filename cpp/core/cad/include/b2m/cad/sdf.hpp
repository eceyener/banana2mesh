// Signed distance fields, dihedral-angle-aware CAD fillets, and isosurface meshing.
#pragma once
#include <cstdint>
#include <functional>
#include <string>

#include "b2m/cad/mesh.hpp"

namespace b2m::cad {

using Sdf = std::function<double(const Vec3&)>;

enum class FilletKind : uint8_t {
  PolySmin = 0,     // Cubic polynomial smooth minimum/maximum (C^2)
  RollingBall = 1,  // Dihedral-angle-aware G^1/G^2 rolling-ball wedge fillet (zero inflation on tangent planes)
  Chamfer = 2,      // 45-degree CAD chamfer bevel
  C2Quintic = 3,    // Quintic C^2 smooth minimum/maximum
};

double smin(double a, double b, double k);        // quadratic polynomial smooth minimum, blend width k
double smax(double a, double b, double k);
double smin_cubic(double a, double b, double r);  // cubic polynomial smooth minimum (C^2), radius r

// Dihedral-angle-aware rolling-ball wedge fillet between two SDFs whose unit normals satisfy
// cos_dihedral = dot(n_a, n_b). Smoothly closes with zero inflation as surfaces become tangent (cos_dihedral -> 1).
double round_intersection(double a, double b, double rho, double n = 2.0, double cos_dihedral = 0.0);
double round_union(double a, double b, double rho, double n = 2.0, double cos_dihedral = 0.0);

// Evaluates blended boolean SDF operators with the chosen FilletKind and dihedral cosine dot(n_a, n_b).
double eval_sdf_union(FilletKind kind, double a, double b, double radius, double cos_dihedral = 0.0);
double eval_sdf_intersection(FilletKind kind, double a, double b, double radius, double cos_dihedral = 0.0);
double eval_sdf_difference(FilletKind kind, double a, double b, double radius, double cos_dihedral = 0.0);

double sd_sphere(Vec3 p, Vec3 c, double r);
double sd_ellipsoid(Vec3 p, Vec3 c, Vec3 r);                         // first-order bound (Quilez)
double sd_round_cone(Vec3 p, Vec3 a, Vec3 b, double r1, double r2);  // exact
Vec3 sdf_gradient(const Sdf& f, Vec3 p, double eps = 2e-4);

// Samples f on a grid of spacing h over [lo, hi] (in parallel), extracts the zero set with surface
// nets, projects vertices onto it with Newton steps and orients faces along the gradient.
Mesh mesh_sdf(const Sdf& f, Vec3 lo, Vec3 hi, double h, const std::string& name, const std::string& material,
              int newton_steps = 3);

}  // namespace b2m::cad
