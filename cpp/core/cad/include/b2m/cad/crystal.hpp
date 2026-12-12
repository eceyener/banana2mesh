// Crystallographic Wulff polyhedron generator across the 32 point groups.
//
// Given lattice parameters (a, b, c, alpha, beta, gamma), a Hermann-Mauguin point group symbol (e.g. "m3m",
// "6/mmm", "32", "4/mmm", "mmm", "2/m", "-1"), and a list of crystal forms {h, k, l, distance}, expands each
// form into its full symmetry orbit of half-spaces n_i . x <= d_i and constructs the exact closed convex
// polyhedron (Wulff shape) with crisp per-face normals.
#pragma once
#include <string>
#include <vector>

#include "b2m/cad/mesh.hpp"

namespace b2m::cad {

struct LatticeParams {
  double a = 1.0, b = 1.0, c = 1.0;
  double alpha = 1.5707963267948966;  // 90 deg in radians
  double beta = 1.5707963267948966;
  double gamma = 1.5707963267948966;
};

struct CrystalForm {
  int h = 1, k = 0, l = 0;
  double distance = 0.01;  // perpendicular distance from origin to face (metres)
};

// Generates a closed convex polyhedral Mesh by intersecting half-spaces generated from the point group
// and Miller-index forms.
Mesh crystal_mesh(const std::string& point_group, const LatticeParams& lattice,
                  const std::vector<CrystalForm>& forms, const std::string& name = "crystal",
                  const std::string& material = "quartz");

}  // namespace b2m::cad
