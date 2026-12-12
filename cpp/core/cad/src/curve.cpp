#include "b2m/cad/curve.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace b2m::cad {

Curve line(Vec3 a, Vec3 b, int n) {
  if (n < 2) throw std::invalid_argument("line needs at least 2 points");
  Curve c;
  for (int i = 0; i < n; ++i) c.P.push_back(lerp(a, b, double(i) / (n - 1)));
  return c;
}

Curve cubic_bezier(Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3, int n) {
  if (n < 2) throw std::invalid_argument("bezier needs at least 2 points");
  Curve c;
  for (int i = 0; i < n; ++i) {
    double t = double(i) / (n - 1), s = 1 - t;
    c.P.push_back(p0 * (s * s * s) + p1 * (3 * s * s * t) + p2 * (3 * s * t * t) + p3 * (t * t * t));
  }
  return c;
}

namespace {

// Rodrigues rotation of v about the unit axis a by angle t.
Vec3 rotate(Vec3 v, Vec3 a, double t) {
  double c = std::cos(t), s = std::sin(t);
  return v * c + cross(a, v) * s + a * (dot(a, v) * (1 - c));
}

double rate(const std::function<double(double)>& f, double s) { return f ? f(s) : 0.0; }

}  // namespace

Curve grow_curve(Vec3 origin, Vec3 tangent, Vec3 normal, double len, int n, const Growth& g) {
  if (n < 2 || !(len > 0)) throw std::invalid_argument("grow_curve needs a positive length and at least 2 points");
  Vec3 T = normalize(tangent), r = normal - T * dot(normal, T);
  if (length(r) <= 1e-12 * length(normal)) throw std::invalid_argument("grow_curve: normal is parallel to the tangent");
  Vec3 N = normalize(r);
  const double h = len / (n - 1);
  Curve c;
  c.P.push_back(origin);
  Vec3 p = origin;
  for (int i = 0; i + 1 < n; ++i) {
    double s = (i + 0.5) / (n - 1);
    Vec3 B = cross(T, N);
    // Angular velocity of the frame: k1 turns T towards N, k2 towards B, twist turns N towards B.
    Vec3 w = T * rate(g.twist, s) + B * rate(g.k1, s) - N * rate(g.k2, s);
    double wl = length(w), th = wl * h;
    if (th < 1e-12) {
      p += T * h;
    } else {
      // Exact for a constant rate: integral over the step of T rotating about a.
      Vec3 a = w / wl, par = a * dot(a, T);
      p += par * h + (T - par) * (std::sin(th) / wl) + cross(a, T) * ((1 - std::cos(th)) / wl);
      T = normalize(rotate(T, a, th));
      N = rotate(N, a, th);
      N = normalize(N - T * dot(N, T));
    }
    c.P.push_back(p);
  }
  return c;
}

double arc_length(const Curve& c) {
  double L = 0;
  for (size_t i = 1; i < c.P.size(); ++i) L += length(c.P[i] - c.P[i - 1]);
  return L;
}

std::vector<double> arc_params(const Curve& c) {
  std::vector<double> s(c.P.size(), 0.0);
  for (size_t i = 1; i < c.P.size(); ++i) s[i] = s[i - 1] + length(c.P[i] - c.P[i - 1]);
  double L = s.empty() ? 0 : s.back();
  for (size_t i = 0; i < s.size(); ++i) s[i] = L > 0 ? s[i] / L : (s.size() > 1 ? double(i) / (s.size() - 1) : 0);
  if (!s.empty()) s.back() = 1.0;
  return s;
}

Curve resample(const Curve& c, int n) {
  if (n < 2 || c.P.size() < 2) throw std::invalid_argument("resample needs at least 2 points");
  std::vector<double> s = arc_params(c);
  Curve r;
  size_t seg = 1;
  for (int i = 0; i < n; ++i) {
    double t = double(i) / (n - 1);
    while (seg + 1 < s.size() && s[seg] < t) ++seg;
    double w = s[seg] > s[seg - 1] ? (t - s[seg - 1]) / (s[seg] - s[seg - 1]) : 0;
    r.P.push_back(lerp(c.P[seg - 1], c.P[seg], std::clamp(w, 0.0, 1.0)));
  }
  return r;
}

CurveFrames transport_frames(const Curve& c, Vec3 up) {
  const size_t n = c.P.size();
  if (n < 2) throw std::invalid_argument("frames need at least 2 points");
  CurveFrames f;
  f.T.resize(n), f.N.resize(n), f.B.resize(n);
  for (size_t i = 0; i < n; ++i) {
    Vec3 d = i == 0 ? c.P[1] - c.P[0] : i == n - 1 ? c.P[n - 1] - c.P[n - 2] : c.P[i + 1] - c.P[i - 1];
    f.T[i] = normalize(d, i ? f.T[i - 1] : Vec3{0, 1, 0});
  }
  Vec3 r = up - f.T[0] * dot(up, f.T[0]);
  if (length(r) < 1e-12) {
    Vec3 a = std::fabs(f.T[0].x) < 0.9 ? Vec3{1, 0, 0} : Vec3{0, 0, 1};
    r = a - f.T[0] * dot(a, f.T[0]);
  }
  f.N[0] = normalize(r);
  for (size_t i = 0; i + 1 < n; ++i) {
    // Reflect across the bisector plane of the chord, then across the plane mapping the reflected
    // tangent onto the next tangent.
    Vec3 v1 = c.P[i + 1] - c.P[i];
    double c1 = dot(v1, v1);
    Vec3 rL = f.N[i], tL = f.T[i];
    if (c1 > 1e-30) {
      rL = f.N[i] - v1 * (2 / c1 * dot(v1, f.N[i]));
      tL = f.T[i] - v1 * (2 / c1 * dot(v1, f.T[i]));
    }
    Vec3 v2 = f.T[i + 1] - tL;
    double c2 = dot(v2, v2);
    Vec3 next = c2 > 1e-30 ? rL - v2 * (2 / c2 * dot(v2, rL)) : rL;
    next = next - f.T[i + 1] * dot(next, f.T[i + 1]);  // remove rounding drift
    f.N[i + 1] = normalize(next, f.N[i]);
  }
  for (size_t i = 0; i < n; ++i) f.B[i] = cross(f.T[i], f.N[i]);
  return f;
}

}  // namespace b2m::cad
