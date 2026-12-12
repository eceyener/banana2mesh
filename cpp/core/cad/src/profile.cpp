#include "b2m/cad/profile.hpp"

#include <algorithm>
#include <stdexcept>

namespace b2m::cad {

static constexpr double kPi = 3.14159265358979323846;

Profile circle(double radius, int n) { return ellipse(radius, radius, n); }

Profile ellipse(double rx, double ry, int n) {
  if (n < 3) throw std::invalid_argument("ellipse needs at least 3 points");
  Profile p;
  for (int j = 0; j < n; ++j) {
    double t = 2 * kPi * j / n;
    p.P.push_back({rx * std::cos(t), ry * std::sin(t)});
  }
  p.sharp.assign(n, false);
  return p;
}

// Half-thickness of the section at x (|x| <= width/2).
static double half_thickness(const BladeSection& s, double x) {
  const double hw = 0.5 * s.width, ht = 0.5 * s.thickness, u = std::min(std::fabs(x) / hw, 1.0);
  double h = 0;
  switch (s.kind) {
    case BladeSection::Kind::lenticular: {
      // Circular arc through the edges (+-hw, 0) and the spine (0, ht).
      double R = (hw * hw + ht * ht) / s.thickness;
      h = std::sqrt(std::max(R * R - x * x, 0.0)) - (R - ht);
      break;
    }
    case BladeSection::Kind::diamond: h = ht * (1 - u); break;
    case BladeSection::Kind::hollow: h = ht * (1 - u) * (1 - u); break;
  }
  if (s.fuller_width > 0 && std::fabs(x) < 0.5 * s.fuller_width) {
    double g = 0.5 * (1 + std::cos(2 * kPi * x / s.fuller_width));  // smooth groove, 1 at the centre
    h -= s.fuller_depth * g;
  }
  return std::max(h, 0.0);
}

Profile blade_section(const BladeSection& s, int n) {
  if (n < 8 || n % 2) throw std::invalid_argument("blade section needs an even vertex count >= 8");
  const bool ridge = s.kind != BladeSection::Kind::lenticular;
  if (ridge && n % 4) throw std::invalid_argument("diamond and hollow sections need a vertex count divisible by 4");
  if (s.width <= 0 || s.thickness <= 0) throw std::invalid_argument("blade section needs positive width and thickness");
  const int k = n / 2;
  Profile p;
  for (int j = 0; j < n; ++j) {
    // Cosine spacing concentrates vertices at the edges, where curvature is highest.
    double x = (2 * j == k || 2 * j == 3 * k) ? 0.0 : 0.5 * s.width * std::cos(kPi * j / k);
    double h = (j == 0 || j == k) ? 0.0 : half_thickness(s, x);
    p.P.push_back({x, j <= k ? h : -h});
    bool edge = j == 0 || j == k;
    bool spine = ridge && (2 * j == k || 2 * j == 3 * k);
    p.sharp.push_back(edge || spine);
  }
  return p;
}

Profile lerp(const Profile& a, const Profile& b, double t) {
  if (a.P.size() != b.P.size()) throw std::invalid_argument("lerp needs profiles with equal vertex counts");
  Profile r;
  for (size_t i = 0; i < a.P.size(); ++i) {
    r.P.push_back(a.P[i] * (1 - t) + b.P[i] * t);
    r.sharp.push_back((i < a.sharp.size() && a.sharp[i]) || (i < b.sharp.size() && b.sharp[i]));
  }
  return r;
}

double signed_area(const Profile& p) {
  double a = 0;
  for (size_t i = 0; i < p.P.size(); ++i) a += cross(p.P[i], p.P[(i + 1) % p.P.size()]);
  return 0.5 * a;
}

}  // namespace b2m::cad
