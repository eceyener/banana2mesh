// Closed 2-D cross-sections (counter-clockwise) for lofts and sweeps.
#pragma once
#include <vector>

#include "b2m/cad/vec.hpp"

namespace b2m::cad {

struct Profile {
  std::vector<Vec2> P;
  std::vector<bool> sharp;  // per vertex: a crease runs along this vertex when swept
};

Profile circle(double radius, int n);
Profile ellipse(double rx, double ry, int n);

// Blade cross-sections. x spans the width (edges at x = +-width/2), y the thickness. Sections of one
// vertex count share a parameterization, so they can be blended along a blade with lerp.
struct BladeSection {
  enum class Kind { lenticular, diamond, hollow } kind = Kind::lenticular;
  double width = 0.04, thickness = 0.006;
  double fuller_width = 0, fuller_depth = 0;  // groove on both faces, centred; 0 = none
};
Profile blade_section(const BladeSection& s, int n);  // n even, >= 8

Profile lerp(const Profile& a, const Profile& b, double t);  // same vertex count
double signed_area(const Profile& p);

}  // namespace b2m::cad
