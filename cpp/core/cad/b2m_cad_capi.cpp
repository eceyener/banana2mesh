// Banana2Mesh CAD & CSG C++20 Kernel — C11 ABI Implementation
#include "b2m_cad_capi.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "b2m/cad/arrangements.hpp"
#include "b2m/cad/crystal.hpp"
#include "b2m/cad/csg.hpp"
#include "b2m/cad/curve.hpp"
#include "b2m/cad/dual_contour.hpp"
#include "b2m/cad/lettering.hpp"
#include "b2m/cad/mesh.hpp"
#include "b2m/cad/mesh_field.hpp"
#include "b2m/cad/profile.hpp"
#include "b2m/cad/relief.hpp"
#include "b2m/cad/sdf.hpp"
#include "b2m/cad/sweep.hpp"
#include "b2m/cad/vec.hpp"

struct b2m_cad_mesh {
  b2m::cad::Mesh mesh;
};

namespace {

using namespace b2m::cad;

constexpr double kPi = 3.14159265358979323846;

thread_local std::string g_last_error;

void clear_error() { g_last_error.clear(); }

void set_error(const std::string& msg) { g_last_error = msg; }

b2m_cad_mesh* wrap_mesh(Mesh m) {
  finish(m);
  auto* h = new b2m_cad_mesh{std::move(m)};
  return h;
}

template <class Fn>
b2m_cad_mesh* catch_mesh(Fn&& fn) {
  clear_error();
  try {
    return fn();
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  } catch (...) {
    set_error("unknown C++ exception in b2m_cad");
    return nullptr;
  }
}

template <class Fn>
int catch_status(Fn&& fn) {
  clear_error();
  try {
    fn();
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -1;
  } catch (...) {
    set_error("unknown C++ exception in b2m_cad");
    return -1;
  }
}

// Builds a closed outward-oriented sharp box centered at origin with dimensions (sx, sy, sz).
Mesh make_sharp_box(double sx, double sy, double sz) {
  const double hx = 0.5 * sx, hy = 0.5 * sy, hz = 0.5 * sz;
  Mesh m;
  m.name = "box";
  m.material = "default";

  struct FaceDef {
    Vec3 n;
    Vec3 v[4];
    Vec2 uv[4];
  };
  const FaceDef faces[6] = {
      // +Z
      {{0, 0, 1}, {{-hx, -hy, hz}, {hx, -hy, hz}, {hx, hy, hz}, {-hx, hy, hz}}, {{0, 0}, {sx, 0}, {sx, sy}, {0, sy}}},
      // -Z
      {{0, 0, -1}, {{hx, -hy, -hz}, {-hx, -hy, -hz}, {-hx, hy, -hz}, {hx, hy, -hz}}, {{0, 0}, {sx, 0}, {sx, sy}, {0, sy}}},
      // +X
      {{1, 0, 0}, {{hx, -hy, hz}, {hx, -hy, -hz}, {hx, hy, -hz}, {hx, hy, hz}}, {{0, 0}, {sz, 0}, {sz, sy}, {0, sy}}},
      // -X
      {{-1, 0, 0}, {{-hx, -hy, -hz}, {-hx, -hy, hz}, {-hx, hy, hz}, {-hx, hy, -hz}}, {{0, 0}, {sz, 0}, {sz, sy}, {0, sy}}},
      // +Y
      {{0, 1, 0}, {{-hx, hy, hz}, {hx, hy, hz}, {hx, hy, -hz}, {-hx, hy, -hz}}, {{0, 0}, {sx, 0}, {sx, sz}, {0, sz}}},
      // -Y
      {{0, -1, 0}, {{-hx, -hy, -hz}, {hx, -hy, -hz}, {hx, -hy, hz}, {-hx, -hy, hz}}, {{0, 0}, {sx, 0}, {sx, sz}, {0, sz}}},
  };

  for (const auto& f : faces) {
    uint32_t base = uint32_t(m.V.size());
    for (int i = 0; i < 4; ++i) {
      m.V.push_back(f.v[i]);
      m.N.push_back(f.n);
      m.UV.push_back(f.uv[i]);
    }
    m.F.push_back({base, base + 1, base + 2});
    m.F.push_back({base, base + 2, base + 3});
  }
  compute_tangents(m);
  return m;
}

// Builds a watertight 2-manifold rounded/beveled box of exact dimensions (sx, sy, sz) and corner/edge radius r.
Mesh make_beveled_box(double sx, double sy, double sz, double bevel) {
  const double min_dim = std::min({sx, sy, sz});
  const double r = std::clamp(bevel, 1e-6, 0.495 * min_dim);
  const double hx = 0.5 * sx - r;
  const double hy = 0.5 * sy - r;
  const double hz = 0.5 * sz - r;

  constexpr int N = 3;  // 3 arc segments per quarter-bevel -> smooth, compact, exact
  constexpr int S = 2 * N + 1;  // grid intervals per axis; indices 0..S

  auto axis_core = [&](int k, double h) -> double { return (k <= N) ? -h : h; };
  auto axis_dir = [&](int k) -> double {
    if (k <= N) return -double(N - k) / double(N);
    return double(k - (N + 1)) / double(N);
  };

  // Map boundary lattice points (i, j, k) -> unique vertex index
  std::map<std::array<int, 3>, uint32_t> vmap;
  Mesh m;
  m.name = "box";
  m.material = "default";

  auto get_vert = [&](int i, int j, int k) -> uint32_t {
    std::array<int, 3> key{i, j, k};
    auto [it, inserted] = vmap.emplace(key, uint32_t(m.V.size()));
    if (inserted) {
      Vec3 core{axis_core(i, hx), axis_core(j, hy), axis_core(k, hz)};
      Vec3 dir = normalize(Vec3{axis_dir(i), axis_dir(j), axis_dir(k)}, {0, 1, 0});
      Vec3 pos = core + dir * r;
      m.V.push_back(pos);
      m.N.push_back(dir);
      // Simple box-projected UV
      double ax = std::fabs(dir.x), ay = std::fabs(dir.y), az = std::fabs(dir.z);
      if (az >= ax && az >= ay) m.UV.push_back({pos.x + 0.5 * sx, pos.y + 0.5 * sy});
      else if (ax >= ay && ax >= az) m.UV.push_back({pos.z + 0.5 * sz, pos.y + 0.5 * sy});
      else m.UV.push_back({pos.x + 0.5 * sx, pos.z + 0.5 * sz});
    }
    return it->second;
  };

  auto emit_quad = [&](uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {
    m.F.push_back({v0, v1, v2});
    m.F.push_back({v0, v2, v3});
  };

  // Emit all 6 faces of the boundary lattice [0..S]^3 with outward CCW winding
  for (int u = 0; u < S; ++u) {
    for (int v = 0; v < S; ++v) {
      // +Z (k = S): u=i, v=j
      emit_quad(get_vert(u, v, S), get_vert(u + 1, v, S), get_vert(u + 1, v + 1, S), get_vert(u, v + 1, S));
      // -Z (k = 0): reverse winding
      emit_quad(get_vert(u + 1, v, 0), get_vert(u, v, 0), get_vert(u, v + 1, 0), get_vert(u + 1, v + 1, 0));
      // +X (i = S): u=k (decreasing), v=j
      emit_quad(get_vert(S, v, u + 1), get_vert(S, v, u), get_vert(S, v + 1, u), get_vert(S, v + 1, u + 1));
      // -X (i = 0)
      emit_quad(get_vert(0, v, u), get_vert(0, v, u + 1), get_vert(0, v + 1, u + 1), get_vert(0, v + 1, u));
      // +Y (j = S): u=i, v=k (decreasing)
      emit_quad(get_vert(u, S, v + 1), get_vert(u + 1, S, v + 1), get_vert(u + 1, S, v), get_vert(u, S, v));
      // -Y (j = 0)
      emit_quad(get_vert(u, 0, v), get_vert(u + 1, 0, v), get_vert(u + 1, 0, v + 1), get_vert(u, 0, v + 1));
    }
  }
  compute_tangents(m);
  return m;
}

double poly_signed_area(const std::vector<Vec2>& pts) {
  double a = 0.0;
  for (size_t i = 0; i < pts.size(); ++i) a += cross(pts[i], pts[(i + 1) % pts.size()]);
  return 0.5 * a;
}

// Computes an inward miter-offset polygon of a CCW simple polygon. Returns false if degenerate/inverted.
bool inset_polygon_ccw(const std::vector<Vec2>& poly, double dist, std::vector<Vec2>& out) {
  const size_t n = poly.size();
  if (n < 3 || dist <= 0.0) return false;
  out.resize(n);
  for (size_t i = 0; i < n; ++i) {
    Vec2 p_prev = poly[(i + n - 1) % n];
    Vec2 p_curr = poly[i];
    Vec2 p_next = poly[(i + 1) % n];
    Vec2 e0 = p_curr - p_prev;
    Vec2 e1 = p_next - p_curr;
    double l0 = length(e0), l1 = length(e1);
    if (l0 < 1e-12 || l1 < 1e-12) return false;
    e0 = e0 * (1.0 / l0);
    e1 = e1 * (1.0 / l1);
    // Inward left-hand unit normals for CCW polygon
    Vec2 n0{-e0.y, e0.x};
    Vec2 n1{-e1.y, e1.x};
    Vec2 bis = n0 + n1;
    double bl = length(bis);
    if (bl < 1e-6) {
      out[i] = p_curr + n0 * dist;
    } else {
      bis = bis * (1.0 / bl);
      double denom = bis.x * n0.x + bis.y * n0.y;
      double miter = dist / std::max(denom, 0.35);
      out[i] = p_curr + bis * miter;
    }
  }
  // Verify positive area and consistent edge directions (no edge flip)
  if (poly_signed_area(out) <= 1e-10) return false;
  for (size_t i = 0; i < n; ++i) {
    Vec2 old_e = poly[(i + 1) % n] - poly[i];
    Vec2 new_e = out[(i + 1) % n] - out[i];
    if (old_e.x * new_e.x + old_e.y * new_e.y <= 0.0) return false;
  }
  // Verify ear-clipping succeeds cleanly
  try {
    auto tris = triangulate(out);
    if (tris.size() != n - 2) return false;
  } catch (...) {
    return false;
  }
  return true;
}

Mesh make_beveled_extrude(const std::vector<Vec2>& raw_poly, double height, double bevel) {
  std::vector<Vec2> poly = raw_poly;
  if (poly_signed_area(poly) < 0.0) std::reverse(poly.begin(), poly.end());

  if (bevel <= 1e-7) {
    Mesh m = extrude(poly, height, "extrude", "default");
    crease(m, 45.0 * kPi / 180.0);
    return m;
  }

  double b = std::min(bevel, 0.45 * height);
  std::vector<Vec2> inset;
  bool ok = false;
  for (int attempt = 0; attempt < 6; ++attempt) {
    if (inset_polygon_ccw(poly, b, inset)) {
      ok = true;
      break;
    }
    b *= 0.5;
  }
  if (!ok) {
    Mesh m = extrude(poly, height, "extrude", "default");
    crease(m, 45.0 * kPi / 180.0);
    return m;
  }

  const size_t n = poly.size();
  const double hz = 0.5 * height;
  const double z_levels[4] = {-hz, -hz + b, hz - b, hz};
  const std::vector<Vec2>* rings[4] = {&inset, &poly, &poly, &inset};

  Mesh m;
  m.name = "extrude";
  m.material = "default";

  // Emit 4 rings of vertices
  for (int r = 0; r < 4; ++r) {
    double u = 0.0;
    for (size_t j = 0; j < n; ++j) {
      if (j > 0) u += length((*rings[r])[j] - (*rings[r])[j - 1]);
      const Vec2& q = (*rings[r])[j];
      m.V.push_back({q.x, q.y, z_levels[r]});
      m.UV.push_back({u, z_levels[r] + hz});
    }
  }
  auto vid = [n](int r, size_t j) { return uint32_t(size_t(r) * n + (j % n)); };

  // Side walls (CCW outward when viewed from outside)
  for (int r = 0; r < 3; ++r) {
    for (size_t j = 0; j < n; ++j) {
      uint32_t a = vid(r, j), b_i = vid(r, j + 1), c = vid(r + 1, j + 1), d = vid(r + 1, j);
      m.F.push_back({a, b_i, c});
      m.F.push_back({a, c, d});
    }
  }
  // Bottom cap (z = -hz, outward normal -Z -> reverse CCW)
  auto cap_tris = triangulate(inset);
  for (const Tri& t : cap_tris) {
    m.F.push_back({vid(0, t[0]), vid(0, t[2]), vid(0, t[1])});
  }
  // Top cap (z = +hz, outward normal +Z -> keep CCW)
  for (const Tri& t : cap_tris) {
    m.F.push_back({vid(3, t[0]), vid(3, t[1]), vid(3, t[2])});
  }
  finish(m);
  if (signed_volume(m) < 0.0) {
    for (Tri& t : m.F) std::swap(t[1], t[2]);
    finish(m);
  }
  crease(m, 35.0 * kPi / 180.0);
  return m;
}

// Partial revolution about +Y over arc_deg in (0, 360) with closed meridional caps.
Mesh make_partial_revolve(const std::vector<Vec2>& raw_rh, int segs, double arc_deg) {
  // Build a closed 2D cross-section polygon in (r, y) plane
  std::vector<Vec2> poly = raw_rh;
  // Remove consecutive duplicates
  std::vector<Vec2> clean;
  for (const Vec2& p : poly) {
    if (clean.empty() || length(p - clean.back()) > 1e-9) clean.push_back(p);
  }
  if (clean.size() >= 2 && length(clean.front() - clean.back()) <= 1e-9) clean.pop_back();
  // If open profile does not close back to axis, add axis closure if needed
  if (clean.size() == 2) {
    double r0 = std::max(clean[0].x, 0.0), r1 = std::max(clean[1].x, 0.0);
    std::vector<Vec2> closed_p;
    if (r0 > 1e-7) closed_p.push_back({0.0, clean[0].y});
    closed_p.push_back(clean[0]);
    closed_p.push_back(clean[1]);
    if (r1 > 1e-7) closed_p.push_back({0.0, clean[1].y});
    clean = std::move(closed_p);
  }
  if (clean.size() < 3) throw std::invalid_argument("revolve_poly: partial revolve needs at least 3 profile points");
  if (poly_signed_area(clean) < 0.0) std::reverse(clean.begin(), clean.end());

  const size_t np = clean.size();
  const int steps = std::max(2, segs);
  const double arc_rad = arc_deg * (kPi / 180.0);

  Mesh m;
  m.name = "revolve";
  m.material = "default";

  // Emit (steps + 1) meridional stations along angle u in [0, arc_rad]
  // Convention matching sweep.cpp revolve: (r*cos(u), y, -r*sin(u)) or (r*cos(u), y, r*sin(u)).
  // Check outward orientation via signed_volume at the end.
  std::vector<std::vector<uint32_t>> station(size_t(steps + 1), std::vector<uint32_t>(np));
  std::vector<int> axis_vid(np, -1);

  for (int s = 0; s <= steps; ++s) {
    double u = arc_rad * double(s) / double(steps);
    double cu = std::cos(u), su = std::sin(u);
    for (size_t j = 0; j < np; ++j) {
      double r = std::max(clean[j].x, 0.0);
      double y = clean[j].y;
      if (r <= 1e-9) {
        if (axis_vid[j] < 0) {
          axis_vid[j] = int(m.V.size());
          m.V.push_back({0.0, y, 0.0});
          m.UV.push_back({0.0, y});
        }
        station[size_t(s)][j] = uint32_t(axis_vid[j]);
      } else {
        station[size_t(s)][j] = uint32_t(m.V.size());
        m.V.push_back({r * cu, y, r * su});
        m.UV.push_back({u * r, y});
      }
    }
  }

  // Swept lateral quads
  for (int s = 0; s < steps; ++s) {
    for (size_t j = 0; j < np; ++j) {
      size_t jn = (j + 1) % np;
      uint32_t a = station[size_t(s)][j];
      uint32_t b = station[size_t(s)][jn];
      uint32_t c = station[size_t(s + 1)][jn];
      uint32_t d = station[size_t(s + 1)][j];
      if (a != b && b != c && a != c) m.F.push_back({a, c, b});
      if (a != c && c != d && a != d) m.F.push_back({a, d, c});
    }
  }

  // Meridional start cap (s = 0) and end cap (s = steps)
  auto cap = triangulate(clean);
  for (const Tri& t : cap) {
    m.F.push_back({station[0][t[0]], station[0][t[1]], station[0][t[2]]});
    m.F.push_back({station[size_t(steps)][t[0]], station[size_t(steps)][t[2]], station[size_t(steps)][t[1]]});
  }

  finish(m);
  if (signed_volume(m) < 0.0) {
    for (Tri& t : m.F) std::swap(t[1], t[2]);
    finish(m);
  }
  crease(m, 40.0 * kPi / 180.0);
  return m;
}

// Deterministic convex crystal from seeded half-space planes.
Mesh make_faceted_crystal(double radius, int seed, int n_planes) {
  if (n_planes <= 0) {
    // Classic crystallographic Wulff shapes by seed
    struct Preset {
      const char* pg;
      LatticeParams lat;
      std::vector<CrystalForm> forms;
    };
    const double d = radius;
    const int choice = std::abs(seed) % 5;
    if (choice == 0) {
      // Hexagonal quartz prism + rhombohedron
      LatticeParams lat{1.0, 1.0, 1.1, kPi / 2.0, kPi / 2.0, 2.0 * kPi / 3.0};
      return crystal_mesh("6/mmm", lat, {{1, 0, 0, d * 0.72}, {1, 0, 1, d * 0.92}, {0, 0, 1, d * 1.15}}, "crystal",
                          "default");
    } else if (choice == 1) {
      // Cubic-octahedral garnet / diamond cut
      LatticeParams lat;
      return crystal_mesh("m3m", lat, {{1, 0, 0, d}, {1, 1, 1, d * 0.88}, {1, 1, 0, d * 0.95}}, "crystal", "default");
    } else if (choice == 2) {
      // Trigonal calcite / tourmaline
      LatticeParams lat{1.0, 1.0, 1.35, kPi / 2.0, kPi / 2.0, 2.0 * kPi / 3.0};
      return crystal_mesh("-3m", lat, {{1, 0, 0, d * 0.78}, {1, 0, 1, d * 0.92}, {0, 1, 2, d * 0.98}}, "crystal",
                          "default");
    } else if (choice == 3) {
      // Tetragonal zircon bipyramid
      LatticeParams lat{1.0, 1.0, 1.4, kPi / 2.0, kPi / 2.0, kPi / 2.0};
      return crystal_mesh("4/mmm", lat, {{1, 0, 0, d * 0.75}, {1, 1, 0, d * 0.82}, {1, 0, 1, d * 0.95}}, "crystal",
                          "default");
    } else {
      // Orthorhombic topaz
      LatticeParams lat{0.9, 1.0, 1.25, kPi / 2.0, kPi / 2.0, kPi / 2.0};
      return crystal_mesh("mmm", lat, {{1, 0, 0, d * 0.85}, {0, 1, 0, d * 0.9}, {1, 1, 1, d * 0.88}, {0, 0, 1, d}},
                          "crystal", "default");
    }
  }

  // Generate `n_planes` (>= 4) Fibonacci-sphere + seeded-jittered half-spaces and clip a bounding cube.
  const int np = std::max(4, n_planes);
  auto rng_u32 = [](uint32_t& st) -> uint32_t {
    st ^= st << 13;
    st ^= st >> 17;
    st ^= st << 5;
    return st;
  };
  auto rng_01 = [&](uint32_t& st) -> double { return double(rng_u32(st) & 0x00FFFFFFU) / double(0x01000000U); };
  uint32_t st = uint32_t(seed) * 2654435761U + 0x9E3779B9U;
  if (st == 0) st = 0x12345678U;

  struct HalfSpace {
    Vec3 n;
    double d;
  };
  std::vector<HalfSpace> planes;
  planes.reserve(size_t(np));
  const double golden = kPi * (3.0 - std::sqrt(5.0));
  const double phase = rng_01(st) * 2.0 * kPi;

  for (int i = 0; i < np; ++i) {
    double y = 1.0 - (2.0 * (double(i) + 0.5)) / double(np);
    double rr = std::sqrt(std::max(0.0, 1.0 - y * y));
    double theta = golden * double(i) + phase;
    Vec3 base_n{std::cos(theta) * rr, y, std::sin(theta) * rr};
    Vec3 jitter{(rng_01(st) - 0.5) * 0.25, (rng_01(st) - 0.5) * 0.25, (rng_01(st) - 0.5) * 0.25};
    Vec3 n = normalize(base_n + jitter, base_n);
    double dist = radius * (0.85 + 0.30 * rng_01(st));
    planes.push_back({n, dist});
  }

  // Clip bounding cube [-M, M]^3 against all half-spaces n . x <= d
  const double M = radius * 10.0;
  struct PolyFace {
    Vec3 n;
    std::vector<Vec3> verts;
  };
  std::vector<PolyFace> poly_faces = {
      {{-1, 0, 0}, {{-M, -M, -M}, {-M, -M, M}, {-M, M, M}, {-M, M, -M}}},
      {{1, 0, 0}, {{M, -M, -M}, {M, M, -M}, {M, M, M}, {M, -M, M}}},
      {{0, -1, 0}, {{-M, -M, -M}, {M, -M, -M}, {M, -M, M}, {-M, -M, M}}},
      {{0, 1, 0}, {{-M, M, -M}, {-M, M, M}, {M, M, M}, {M, M, -M}}},
      {{0, 0, -1}, {{-M, -M, -M}, {-M, M, -M}, {M, M, -M}, {M, -M, -M}}},
      {{0, 0, 1}, {{-M, -M, M}, {M, -M, M}, {M, M, M}, {-M, M, M}}},
  };
  constexpr double kEps = 1e-9;

  for (const HalfSpace& hp : planes) {
    std::vector<PolyFace> next_faces;
    std::vector<Vec3> cap_pts;
    for (const PolyFace& pf : poly_faces) {
      const size_t nv = pf.verts.size();
      if (nv < 3) continue;
      std::vector<double> sd(nv);
      bool any_in = false, any_out = false;
      for (size_t i = 0; i < nv; ++i) {
        sd[i] = dot(hp.n, pf.verts[i]) - hp.d;
        if (sd[i] < -kEps) any_in = true;
        if (sd[i] > kEps) any_out = true;
      }
      if (!any_in) continue;
      if (!any_out) {
        next_faces.push_back(pf);
        for (size_t i = 0; i < nv; ++i)
          if (std::fabs(sd[i]) <= kEps) cap_pts.push_back(pf.verts[i]);
        continue;
      }
      PolyFace clipped;
      clipped.n = pf.n;
      for (size_t i = 0; i < nv; ++i) {
        size_t j = (i + 1) % nv;
        Vec3 a = pf.verts[i], b = pf.verts[j];
        double da = sd[i], db = sd[j];
        if (da <= kEps) {
          clipped.verts.push_back(a);
          if (std::fabs(da) <= kEps) cap_pts.push_back(a);
        }
        if ((da < -kEps && db > kEps) || (da > kEps && db < -kEps)) {
          double t = da / (da - db);
          Vec3 p = a + (b - a) * t;
          clipped.verts.push_back(p);
          cap_pts.push_back(p);
        }
      }
      std::vector<Vec3> clean;
      for (const Vec3& v : clipped.verts) {
        if (clean.empty() || length(v - clean.back()) > 1e-8) clean.push_back(v);
      }
      if (clean.size() >= 2 && length(clean.front() - clean.back()) <= 1e-8) clean.pop_back();
      if (clean.size() >= 3) {
        clipped.verts = std::move(clean);
        next_faces.push_back(std::move(clipped));
      }
    }
    std::vector<Vec3> unique_cap;
    for (const Vec3& p : cap_pts) {
      bool found = false;
      for (const Vec3& q : unique_cap) {
        if (length(p - q) <= 1e-7) {
          found = true;
          break;
        }
      }
      if (!found) unique_cap.push_back(p);
    }
    if (unique_cap.size() >= 3) {
      Vec3 center{0, 0, 0};
      for (const Vec3& p : unique_cap) center += p;
      center = center / double(unique_cap.size());
      Vec3 ref = std::fabs(hp.n.y) < 0.9 ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
      Vec3 u_ax = normalize(cross(ref, hp.n), {1, 0, 0});
      Vec3 v_ax = cross(hp.n, u_ax);
      std::sort(unique_cap.begin(), unique_cap.end(), [&](const Vec3& a, const Vec3& b) {
        return std::atan2(dot(a - center, v_ax), dot(a - center, u_ax)) <
               std::atan2(dot(b - center, v_ax), dot(b - center, u_ax));
      });
      next_faces.push_back({hp.n, std::move(unique_cap)});
    }
    poly_faces = std::move(next_faces);
  }

  std::vector<Vec3> pool;
  auto canonical_pos = [&](Vec3 p) -> Vec3 {
    for (const Vec3& q : pool)
      if (length(p - q) <= 1e-7) return q;
    pool.push_back(p);
    return p;
  };

  Mesh out;
  out.name = "crystal";
  out.material = "default";
  for (const PolyFace& pf : poly_faces) {
    if (pf.verts.size() < 3) continue;
    Vec3 fn = normalize(pf.n, {0, 1, 0});
    Vec3 ref = std::fabs(fn.y) < 0.9 ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
    Vec3 u_ax = normalize(cross(ref, fn), {1, 0, 0});
    Vec3 v_ax = cross(fn, u_ax);
    uint32_t base = uint32_t(out.V.size());
    for (const Vec3& raw_v : pf.verts) {
      Vec3 v = canonical_pos(raw_v);
      out.V.push_back(v);
      out.N.push_back(fn);
      out.UV.push_back({dot(v, u_ax), dot(v, v_ax)});
    }
    for (size_t i = 1; i + 1 < pf.verts.size(); ++i) {
      out.F.push_back({base, base + uint32_t(i), base + uint32_t(i + 1)});
    }
  }
  compute_tangents(out);
  return out;
}

Frame make_axis_frame(const Mesh& m, int axis) {
  Bounds b = bounds(m);
  Vec3 center = (b.lo + b.hi) * 0.5;
  Frame f;
  f.o = center;
  if (axis == 0) {
    // Primary deformation axis (f.y) = +X
    f.y = {1, 0, 0};
    f.z = {0, 0, 1};
    f.x = cross(f.y, f.z);  // (0, -1, 0) -> right-handed (x X y = z)
  } else if (axis == 2) {
    // Primary deformation axis (f.y) = +Z
    f.y = {0, 0, 1};
    f.x = {1, 0, 0};
    f.z = cross(f.x, f.y);  // (0, -1, 0)
  } else {
    // Primary deformation axis (f.y) = +Y
    f.x = {1, 0, 0};
    f.y = {0, 1, 0};
    f.z = {0, 0, 1};
  }
  return f;
}

}  // namespace

extern "C" {

B2M_API const char* b2m_cad_last_error(void) { return g_last_error.c_str(); }

B2M_API void b2m_cad_free_buf(void* ptr) { std::free(ptr); }

B2M_API void b2m_cad_mesh_free(b2m_cad_mesh* m) { delete m; }

B2M_API b2m_cad_mesh* b2m_cad_mesh_clone(const b2m_cad_mesh* m) {
  return catch_mesh([&]() -> b2m_cad_mesh* {
    if (!m) throw std::invalid_argument("b2m_cad_mesh_clone: null mesh handle");
    return new b2m_cad_mesh{m->mesh};
  });
}

B2M_API b2m_cad_mesh* b2m_cad_mesh_from_buffers(
    const float* pos3,
    size_t n_verts,
    const uint32_t* tri3,
    size_t n_tris,
    const float* uv2_opt) {
  return catch_mesh([&]() -> b2m_cad_mesh* {
    if (n_verts > 0 && !pos3) throw std::invalid_argument("b2m_cad_mesh_from_buffers: null pos3");
    if (n_tris > 0 && !tri3) throw std::invalid_argument("b2m_cad_mesh_from_buffers: null tri3");
    Mesh m;
    m.name = "mesh";
    m.material = "default";
    m.V.resize(n_verts);
    for (size_t i = 0; i < n_verts; ++i) {
      m.V[i] = {double(pos3[3 * i + 0]), double(pos3[3 * i + 1]), double(pos3[3 * i + 2])};
    }
    if (uv2_opt) {
      m.UV.resize(n_verts);
      for (size_t i = 0; i < n_verts; ++i) {
        m.UV[i] = {double(uv2_opt[2 * i + 0]), double(uv2_opt[2 * i + 1])};
      }
    }
    m.F.resize(n_tris);
    for (size_t i = 0; i < n_tris; ++i) {
      uint32_t a = tri3[3 * i + 0], b = tri3[3 * i + 1], c = tri3[3 * i + 2];
      if (a >= n_verts || b >= n_verts || c >= n_verts) {
        throw std::out_of_range("b2m_cad_mesh_from_buffers: triangle index out of range");
      }
      m.F[i] = {a, b, c};
    }
    return wrap_mesh(std::move(m));
  });
}

B2M_API int b2m_cad_mesh_get_buffers(
    const b2m_cad_mesh* m,
    float** pos3,
    float** nrm3,
    float** uv2,
    size_t* n_verts,
    uint32_t** tri3,
    size_t* n_tris) {
  return catch_status([&] {
    if (!m) throw std::invalid_argument("b2m_cad_mesh_get_buffers: null mesh handle");
    const Mesh& mesh = m->mesh;
    const size_t nv = mesh.V.size();
    const size_t nf = mesh.F.size();

    if (n_verts) *n_verts = nv;
    if (n_tris) *n_tris = nf;

    float* p_buf = nullptr;
    float* n_buf = nullptr;
    float* u_buf = nullptr;
    uint32_t* f_buf = nullptr;

    auto cleanup = [&] {
      std::free(p_buf);
      std::free(n_buf);
      std::free(u_buf);
      std::free(f_buf);
    };

    try {
      if (pos3) {
        p_buf = static_cast<float*>(std::malloc(std::max<size_t>(1, nv * 3) * sizeof(float)));
        if (!p_buf) throw std::bad_alloc();
        for (size_t i = 0; i < nv; ++i) {
          p_buf[3 * i + 0] = float(mesh.V[i].x);
          p_buf[3 * i + 1] = float(mesh.V[i].y);
          p_buf[3 * i + 2] = float(mesh.V[i].z);
        }
      }
      if (nrm3) {
        n_buf = static_cast<float*>(std::malloc(std::max<size_t>(1, nv * 3) * sizeof(float)));
        if (!n_buf) throw std::bad_alloc();
        const bool has_n = (mesh.N.size() == nv);
        for (size_t i = 0; i < nv; ++i) {
          Vec3 nn = has_n ? mesh.N[i] : Vec3{0, 1, 0};
          n_buf[3 * i + 0] = float(nn.x);
          n_buf[3 * i + 1] = float(nn.y);
          n_buf[3 * i + 2] = float(nn.z);
        }
      }
      if (uv2) {
        u_buf = static_cast<float*>(std::malloc(std::max<size_t>(1, nv * 2) * sizeof(float)));
        if (!u_buf) throw std::bad_alloc();
        const bool has_uv = (mesh.UV.size() == nv);
        for (size_t i = 0; i < nv; ++i) {
          Vec2 uv = has_uv ? mesh.UV[i] : Vec2{0, 0};
          u_buf[2 * i + 0] = float(uv.x);
          u_buf[2 * i + 1] = float(uv.y);
        }
      }
      if (tri3) {
        f_buf = static_cast<uint32_t*>(std::malloc(std::max<size_t>(1, nf * 3) * sizeof(uint32_t)));
        if (!f_buf) throw std::bad_alloc();
        for (size_t i = 0; i < nf; ++i) {
          f_buf[3 * i + 0] = mesh.F[i][0];
          f_buf[3 * i + 1] = mesh.F[i][1];
          f_buf[3 * i + 2] = mesh.F[i][2];
        }
      }
    } catch (...) {
      cleanup();
      throw;
    }

    if (pos3) *pos3 = p_buf;
    if (nrm3) *nrm3 = n_buf;
    if (uv2) *uv2 = u_buf;
    if (tri3) *tri3 = f_buf;
  });
}

B2M_API int b2m_cad_mesh_stats(
    const b2m_cad_mesh* m,
    int* is_closed,
    int* defect_edges_out,
    float* signed_volume_out) {
  return catch_status([&] {
    if (!m) throw std::invalid_argument("b2m_cad_mesh_stats: null mesh handle");
    if (is_closed) *is_closed = is_closed_solid(m->mesh) ? 1 : 0;
    if (defect_edges_out) *defect_edges_out = int(defect_edges(m->mesh).size());
    if (signed_volume_out) *signed_volume_out = float(signed_volume(m->mesh));
  });
}

B2M_API b2m_cad_mesh* b2m_cad_box(float sx, float sy, float sz, float bevel) {
  return catch_mesh([&]() -> b2m_cad_mesh* {
    if (!(sx > 0.0f && sy > 0.0f && sz > 0.0f)) {
      throw std::invalid_argument("b2m_cad_box: dimensions must be positive");
    }
    Mesh m = (bevel > 1e-6f) ? make_beveled_box(sx, sy, sz, bevel) : make_sharp_box(sx, sy, sz);
    return wrap_mesh(std::move(m));
  });
}

B2M_API b2m_cad_mesh* b2m_cad_sphere(float radius, int segs, int rings) {
  return catch_mesh([&]() -> b2m_cad_mesh* {
    if (!(radius > 0.0f)) throw std::invalid_argument("b2m_cad_sphere: radius must be positive");
    const int s = std::max(6, segs);
    const int r = std::max(4, rings);
    std::vector<Vec2> rh;
    rh.reserve(size_t(r + 1));
    for (int i = 0; i <= r; ++i) {
      double phi = -0.5 * kPi + kPi * double(i) / double(r);
      double rad = (i == 0 || i == r) ? 0.0 : double(radius) * std::cos(phi);
      double y = double(radius) * std::sin(phi);
      rh.push_back({rad, y});
    }
    Mesh m = revolve(rh, s, "sphere", "default");
    return wrap_mesh(std::move(m));
  });
}

B2M_API b2m_cad_mesh* b2m_cad_cylinder(float r_bot, float r_top, float height, int segs) {
  return catch_mesh([&]() -> b2m_cad_mesh* {
    if (!(height > 0.0f)) throw std::invalid_argument("b2m_cad_cylinder: height must be positive");
    if (r_bot < 0.0f || r_top < 0.0f || (r_bot <= 0.0f && r_top <= 0.0f)) {
      throw std::invalid_argument("b2m_cad_cylinder: radii must be non-negative and not both zero");
    }
    const int s = std::max(3, segs);
    const double hy = 0.5 * double(height);
    std::vector<Vec2> rh;
    if (r_bot > 1e-7f) {
      rh.push_back({0.0, -hy});
      rh.push_back({double(r_bot), -hy});
    } else {
      rh.push_back({0.0, -hy});
    }
    if (r_top > 1e-7f) {
      rh.push_back({double(r_top), hy});
      rh.push_back({0.0, hy});
    } else {
      rh.push_back({0.0, hy});
    }
    Mesh m = revolve(rh, s, "cylinder", "default");
    crease(m, 45.0 * kPi / 180.0);
    return wrap_mesh(std::move(m));
  });
}

B2M_API b2m_cad_mesh* b2m_cad_capsule(float radius, float height, int segs, int rings) {
  return catch_mesh([&]() -> b2m_cad_mesh* {
    if (!(radius > 0.0f)) throw std::invalid_argument("b2m_cad_capsule: radius must be positive");
    const int s = std::max(6, segs);
    const int half_r = std::max(2, rings / 2);
    const double R = double(radius);
    const double shaft = std::max(0.0, double(height) - 2.0 * R);
    const double half_shaft = 0.5 * shaft;

    std::vector<Vec2> rh;
    // Bottom hemisphere: phi from -pi/2 to 0
    for (int i = 0; i <= half_r; ++i) {
      double phi = -0.5 * kPi + 0.5 * kPi * double(i) / double(half_r);
      double rad = (i == 0) ? 0.0 : R * std::cos(phi);
      double y = -half_shaft + R * std::sin(phi);
      rh.push_back({rad, y});
    }
    // Top hemisphere: phi from 0 to +pi/2 (skip duplicate equator if shaft == 0)
    int start_top = (shaft <= 1e-7) ? 1 : 0;
    for (int i = start_top; i <= half_r; ++i) {
      double phi = 0.5 * kPi * double(i) / double(half_r);
      double rad = (i == half_r) ? 0.0 : R * std::cos(phi);
      double y = half_shaft + R * std::sin(phi);
      rh.push_back({rad, y});
    }
    Mesh m = revolve(rh, s, "capsule", "default");
    return wrap_mesh(std::move(m));
  });
}

B2M_API b2m_cad_mesh* b2m_cad_torus(float major_r, float minor_r, int major_segs, int minor_segs) {
  return catch_mesh([&]() -> b2m_cad_mesh* {
    if (!(major_r > 0.0f && minor_r > 0.0f && minor_r < major_r)) {
      throw std::invalid_argument("b2m_cad_torus: require major_r > minor_r > 0");
    }
    const int maj = std::max(6, major_segs);
    const int min_s = std::max(4, minor_segs);
    std::vector<Vec2> rh;
    rh.reserve(size_t(min_s));
    for (int i = 0; i < min_s; ++i) {
      double a = 2.0 * kPi * double(i) / double(min_s);
      rh.push_back({double(major_r) + double(minor_r) * std::cos(a), double(minor_r) * std::sin(a)});
    }
    Mesh m = revolve_closed(rh, maj, "torus", "default");
    return wrap_mesh(std::move(m));
  });
}

B2M_API b2m_cad_mesh* b2m_cad_extrude_poly(
    const float* xy2,
    size_t n_pts,
    float height,
    float bevel) {
  return catch_mesh([&]() -> b2m_cad_mesh* {
    if (!xy2 || n_pts < 3) throw std::invalid_argument("b2m_cad_extrude_poly: need at least 3 polygon points");
    if (!(height > 0.0f)) throw std::invalid_argument("b2m_cad_extrude_poly: height must be positive");
    std::vector<Vec2> poly(n_pts);
    for (size_t i = 0; i < n_pts; ++i) poly[i] = {double(xy2[2 * i + 0]), double(xy2[2 * i + 1])};
    Mesh m = make_beveled_extrude(poly, double(height), double(bevel));
    return wrap_mesh(std::move(m));
  });
}

B2M_API b2m_cad_mesh* b2m_cad_revolve_poly(
    const float* rz2,
    size_t n_pts,
    int segs,
    float arc_deg) {
  return catch_mesh([&]() -> b2m_cad_mesh* {
    if (!rz2 || n_pts < 2) throw std::invalid_argument("b2m_cad_revolve_poly: need at least 2 points");
    const int s = std::max(3, segs);
    std::vector<Vec2> rh(n_pts);
    for (size_t i = 0; i < n_pts; ++i) rh[i] = {double(rz2[2 * i + 0]), double(rz2[2 * i + 1])};

    if (arc_deg > 1e-3f && arc_deg < 360.0f - 1e-3f) {
      Mesh m = make_partial_revolve(rh, s, double(arc_deg));
      return wrap_mesh(std::move(m));
    }

    // Full 360-degree revolution
    const bool starts_axis = rh.front().x <= 1e-7;
    const bool ends_axis = rh.back().x <= 1e-7;
    const bool closed_loop = (!starts_axis && !ends_axis && n_pts >= 3 &&
                              (length(rh.front() - rh.back()) < 1e-6 || std::fabs(poly_signed_area(rh)) > 1e-9));

    Mesh m;
    if (closed_loop) {
      if (length(rh.front() - rh.back()) < 1e-6) rh.pop_back();
      m = revolve_closed(rh, s, "revolve", "default");
    } else {
      std::vector<Vec2> open_rh;
      if (!starts_axis) open_rh.push_back({0.0, rh.front().y});
      open_rh.insert(open_rh.end(), rh.begin(), rh.end());
      if (!ends_axis) open_rh.push_back({0.0, rh.back().y});
      m = revolve(open_rh, s, "revolve", "default");
    }
    if (signed_volume(m) < 0.0) {
      for (Tri& t : m.F) std::swap(t[1], t[2]);
      finish(m);
    }
    crease(m, 45.0 * kPi / 180.0);
    return wrap_mesh(std::move(m));
  });
}

B2M_API b2m_cad_mesh* b2m_cad_sweep_profile(
    const float* path_xyz3,
    size_t n_path,
    const float* prof_xy2,
    size_t n_prof,
    const float* scales_opt,
    int closed_path,
    int cap_ends) {
  return catch_mesh([&]() -> b2m_cad_mesh* {
    if (!path_xyz3 || n_path < 2) throw std::invalid_argument("b2m_cad_sweep_profile: need >= 2 path points");
    if (!prof_xy2 || n_prof < 3) throw std::invalid_argument("b2m_cad_sweep_profile: need >= 3 profile points");

    Curve curve;
    curve.P.resize(n_path);
    for (size_t i = 0; i < n_path; ++i) {
      curve.P[i] = {double(path_xyz3[3 * i + 0]), double(path_xyz3[3 * i + 1]), double(path_xyz3[3 * i + 2])};
    }

    Profile base_prof;
    base_prof.P.resize(n_prof);
    for (size_t i = 0; i < n_prof; ++i) {
      base_prof.P[i] = {double(prof_xy2[2 * i + 0]), double(prof_xy2[2 * i + 1])};
    }
    if (signed_area(base_prof) < 0.0) {
      std::reverse(base_prof.P.begin(), base_prof.P.end());
    }
    base_prof.sharp.assign(n_prof, false);

    // Build scale evaluator over arc-length parameter s in [0, 1]
    std::vector<double> arc_s = arc_params(curve);
    std::vector<double> scales(n_path, 1.0);
    if (scales_opt) {
      for (size_t i = 0; i < n_path; ++i) scales[i] = double(scales_opt[i]);
    }
    auto eval_scale = [&](double s) -> double {
      if (!scales_opt) return 1.0;
      if (s <= arc_s.front()) return scales.front();
      if (s >= arc_s.back()) return scales.back();
      auto it = std::upper_bound(arc_s.begin(), arc_s.end(), s);
      size_t hi = size_t(it - arc_s.begin());
      size_t lo = hi > 0 ? hi - 1 : 0;
      double span = arc_s[hi] - arc_s[lo];
      double t = (span > 1e-12) ? (s - arc_s[lo]) / span : 0.0;
      return scales[lo] + (scales[hi] - scales[lo]) * t;
    };

    auto section_fn = [&](double s) -> Profile {
      double sc = std::max(eval_scale(s), 1e-4);
      Profile p = base_prof;
      for (Vec2& q : p.P) q = q * sc;
      return p;
    };

    // Pick a stable reference up vector non-collinear with initial tangent
    Vec3 t0 = normalize(curve.P[1] - curve.P[0], {0, 1, 0});
    Vec3 up = (std::fabs(t0.y) < 0.9) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};

    Mesh m;
    if (closed_path) {
      if (n_path >= 3 && length(curve.P.front() - curve.P.back()) < 1e-7) {
        curve.P.pop_back();
      }
      if (curve.P.size() < 3) throw std::invalid_argument("b2m_cad_sweep_profile: closed path needs >= 3 unique points");
      m = loft_closed(curve, up, section_fn, "sweep", "default");
    } else {
      CurveFrames frames = transport_frames(curve, up);
      Cap c_start = Cap::none, c_end = Cap::none;
      if (cap_ends) {
        c_start = (scales_opt && scales.front() <= 1e-4 && n_path >= 3) ? Cap::point : Cap::flat;
        c_end = (scales_opt && scales.back() <= 1e-4 && n_path >= 3) ? Cap::point : Cap::flat;
      }
      m = loft(curve, frames, section_fn, c_start, c_end, "sweep", "default");
    }
    if (cap_ends || closed_path) {
      if (signed_volume(m) < 0.0) {
        for (Tri& t : m.F) std::swap(t[1], t[2]);
        finish(m);
      }
    }
    crease(m, 45.0 * kPi / 180.0);
    return wrap_mesh(std::move(m));
  });
}

B2M_API b2m_cad_mesh* b2m_cad_crystal(float radius, int seed, int n_planes) {
  return catch_mesh([&]() -> b2m_cad_mesh* {
    if (!(radius > 0.0f)) throw std::invalid_argument("b2m_cad_crystal: radius must be positive");
    Mesh m = make_faceted_crystal(double(radius), seed, n_planes);
    return wrap_mesh(std::move(m));
  });
}

B2M_API b2m_cad_mesh* b2m_cad_text(
    const char* text,
    float height,
    float depth,
    float stroke_width) {
  return catch_mesh([&]() -> b2m_cad_mesh* {
    if (!text || text[0] == '\0') throw std::invalid_argument("b2m_cad_text: empty text");
    if (!(height > 0.0f)) throw std::invalid_argument("b2m_cad_text: height must be positive");
    if (!(depth > 0.0f)) throw std::invalid_argument("b2m_cad_text: depth must be positive");
    TextStyle style;
    style.size = double(height);
    style.depth = double(depth);
    if (stroke_width > 0.0f) {
      style.stroke = std::clamp(double(stroke_width) / double(height), 0.02, 0.35);
    } else {
      style.stroke = 0.11;
    }
    style.profile = LetterProfile::square;
    style.align = TextAlign::center;
    Mesh m = text_mesh(std::string(text), style, "text", "default");
    return wrap_mesh(std::move(m));
  });
}

B2M_API b2m_cad_mesh* b2m_cad_transform(
    const b2m_cad_mesh* m,
    float tx, float ty, float tz,
    float rx_deg, float ry_deg, float rz_deg,
    float sx, float sy, float sz) {
  return catch_mesh([&]() -> b2m_cad_mesh* {
    if (!m) throw std::invalid_argument("b2m_cad_transform: null mesh handle");
    if (std::fabs(sx) < 1e-9f || std::fabs(sy) < 1e-9f || std::fabs(sz) < 1e-9f) {
      throw std::invalid_argument("b2m_cad_transform: scale components must be non-zero");
    }
    Mesh out = m->mesh;
    const Vec3 sc{double(sx), double(sy), double(sz)};
    const Vec3 inv_sc{1.0 / sc.x, 1.0 / sc.y, 1.0 / sc.z};

    // Build rotation R = Rz * Ry * Rx
    Frame fx = Frame::rotation({1, 0, 0}, double(rx_deg) * (kPi / 180.0));
    Frame fy = Frame::rotation({0, 1, 0}, double(ry_deg) * (kPi / 180.0));
    Frame fz = Frame::rotation({0, 0, 1}, double(rz_deg) * (kPi / 180.0));
    Frame rot = fz * (fy * fx);
    rot.o = {double(tx), double(ty), double(tz)};

    for (Vec3& v : out.V) {
      v = rot.point({v.x * sc.x, v.y * sc.y, v.z * sc.z});
    }
    const bool negative_det = (sc.x * sc.y * sc.z) < 0.0;
    if (negative_det) {
      for (Tri& t : out.F) std::swap(t[1], t[2]);
    }
    for (Vec3& n : out.N) {
      Vec3 sn{n.x * inv_sc.x, n.y * inv_sc.y, n.z * inv_sc.z};
      if (negative_det) sn = -sn;
      n = normalize(rot.dir(sn), {0, 1, 0});
    }
    compute_tangents(out);
    return wrap_mesh(std::move(out));
  });
}

B2M_API b2m_cad_mesh* b2m_cad_merge(const b2m_cad_mesh* const* meshes, size_t count) {
  return catch_mesh([&]() -> b2m_cad_mesh* {
    if (count == 0 || !meshes) throw std::invalid_argument("b2m_cad_merge: empty mesh list");
    std::vector<Mesh> parts;
    parts.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      if (!meshes[i]) throw std::invalid_argument("b2m_cad_merge: null element in meshes array");
      parts.push_back(meshes[i]->mesh);
    }
    Mesh m = merged(parts, "merged", "default");
    return wrap_mesh(std::move(m));
  });
}

B2M_API b2m_cad_mesh* b2m_cad_mirror(const b2m_cad_mesh* m, int axis, int merge_original) {
  return catch_mesh([&]() -> b2m_cad_mesh* {
    if (!m) throw std::invalid_argument("b2m_cad_mirror: null mesh handle");
    Mesh mir = m->mesh;
    for (Vec3& v : mir.V) {
      if (axis == 0) v.x = -v.x;
      else if (axis == 1) v.y = -v.y;
      else v.z = -v.z;
    }
    for (Vec3& n : mir.N) {
      if (axis == 0) n.x = -n.x;
      else if (axis == 1) n.y = -n.y;
      else n.z = -n.z;
    }
    for (Tri& t : mir.F) std::swap(t[1], t[2]);
    compute_tangents(mir);

    if (merge_original) {
      std::vector<Mesh> both;
      both.push_back(m->mesh);
      both.push_back(std::move(mir));
      return wrap_mesh(merged(both, "mirrored", "default"));
    }
    return wrap_mesh(std::move(mir));
  });
}

B2M_API b2m_cad_mesh* b2m_cad_polar_array(
    const b2m_cad_mesh* m,
    int count,
    int axis,
    float radius_offset) {
  return catch_mesh([&]() -> b2m_cad_mesh* {
    if (!m) throw std::invalid_argument("b2m_cad_polar_array: null mesh handle");
    if (count < 1) throw std::invalid_argument("b2m_cad_polar_array: count must be >= 1");

    Vec3 rot_axis = (axis == 0) ? Vec3{1, 0, 0} : (axis == 2 ? Vec3{0, 0, 1} : Vec3{0, 1, 0});
    Vec3 radial_dir = (axis == 0) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};

    std::vector<Mesh> parts;
    parts.reserve(size_t(count));
    for (int i = 0; i < count; ++i) {
      double angle = 2.0 * kPi * double(i) / double(count);
      Frame shift = Frame::translation(radial_dir * double(radius_offset));
      Frame rot = Frame::rotation(rot_axis, angle);
      parts.push_back(transformed(m->mesh, rot * shift));
    }
    return wrap_mesh(merged(parts, "polar_array", "default"));
  });
}

B2M_API b2m_cad_mesh* b2m_cad_boolean(
    const b2m_cad_mesh* a,
    const b2m_cad_mesh* b,
    int op,
    int method,
    int resolution,
    float blend_radius,
    int fillet_kind) {
  return catch_mesh([&]() -> b2m_cad_mesh* {
    if (!a || !b) throw std::invalid_argument("b2m_cad_boolean: null operand");
    BoolOp bop = BoolOp::unite;
    if (op == B2M_CAD_BOOL_DIFFERENCE) bop = BoolOp::subtract;
    else if (op == B2M_CAD_BOOL_INTERSECTION) bop = BoolOp::intersect;
    else if (op != B2M_CAD_BOOL_UNION) throw std::invalid_argument("b2m_cad_boolean: invalid op");

    BoolMethod bm = BoolMethod::Auto;
    switch (method) {
      case B2M_CAD_METHOD_AUTO: bm = BoolMethod::Auto; break;
      case B2M_CAD_METHOD_EXACT_BSP: bm = BoolMethod::ExactBsp; break;
      case B2M_CAD_METHOD_ARRANGEMENTS: bm = BoolMethod::Arrangements; break;
      case B2M_CAD_METHOD_DUAL_CONTOUR: bm = BoolMethod::DualContour; break;
      case B2M_CAD_METHOD_SDF_BLEND: bm = BoolMethod::SdfBlend; break;
      default: throw std::invalid_argument("b2m_cad_boolean: invalid method");
    }

    FilletKind fk = FilletKind::RollingBall;
    switch (fillet_kind) {
      case B2M_CAD_FILLET_POLY_SMIN: fk = FilletKind::PolySmin; break;
      case B2M_CAD_FILLET_ROLLING_BALL: fk = FilletKind::RollingBall; break;
      case B2M_CAD_FILLET_CHAMFER: fk = FilletKind::Chamfer; break;
      case B2M_CAD_FILLET_C2_QUINTIC: fk = FilletKind::C2Quintic; break;
      default: fk = FilletKind::RollingBall; break;
    }

    // Convert integer voxel resolution to world-space grid spacing h
    double h = 0.0;
    if (resolution > 0) {
      int res = std::clamp(resolution, 8, 256);
      Bounds ba = bounds(a->mesh), bb = bounds(b->mesh);
      Vec3 lo{std::min(ba.lo.x, bb.lo.x), std::min(ba.lo.y, bb.lo.y), std::min(ba.lo.z, bb.lo.z)};
      Vec3 hi{std::max(ba.hi.x, bb.hi.x), std::max(ba.hi.y, bb.hi.y), std::max(ba.hi.z, bb.hi.z)};
      Vec3 span = hi - lo;
      double max_dim = std::max({span.x, span.y, span.z, 1e-4});
      h = max_dim / double(res);
    }

    CsgResult res = boolean(bop, {a->mesh, b->mesh}, bm, h, double(std::max(0.0f, blend_radius)), fk);
    return wrap_mesh(std::move(res.mesh));
  });
}

B2M_API b2m_cad_mesh* b2m_cad_deform(const b2m_cad_mesh* m, int kind, float amount, int axis) {
  return catch_mesh([&]() -> b2m_cad_mesh* {
    if (!m) throw std::invalid_argument("b2m_cad_deform: null mesh handle");
    if (m->mesh.V.empty()) return wrap_mesh(m->mesh);

    Frame f = make_axis_frame(m->mesh, axis);
    double s_min = 1e300, s_max = -1e300;
    for (const Vec3& v : m->mesh.V) {
      double s = dot(v - f.o, f.y);
      s_min = std::min(s_min, s);
      s_max = std::max(s_max, s);
    }
    const double extent = std::max(s_max - s_min, 1e-6);

    Mesh out;
    if (kind == B2M_CAD_DEFORM_TWIST) {
      double rate = (double(amount) * (kPi / 180.0)) / extent;
      out = twist(m->mesh, f, rate);
    } else if (kind == B2M_CAD_DEFORM_TAPER) {
      out = taper(m->mesh, f, s_min, s_max, 1.0, double(amount));
    } else if (kind == B2M_CAD_DEFORM_BEND) {
      double curvature = (double(amount) * (kPi / 180.0)) / extent;
      out = bend(m->mesh, f, curvature, s_min, s_max);
    } else {
      throw std::invalid_argument("b2m_cad_deform: invalid deform kind");
    }
    return wrap_mesh(std::move(out));
  });
}

B2M_API b2m_cad_mesh* b2m_cad_displace(
    const b2m_cad_mesh* m,
    int kind,
    float amplitude,
    float freq,
    int seed) {
  return catch_mesh([&]() -> b2m_cad_mesh* {
    if (!m) throw std::invalid_argument("b2m_cad_displace: null mesh handle");
    DisplacePattern pat = DisplacePattern::noise;
    switch (kind) {
      case B2M_CAD_DISPLACE_NOISE: pat = DisplacePattern::noise; break;
      case B2M_CAD_DISPLACE_WORLEY: pat = DisplacePattern::worley; break;
      case B2M_CAD_DISPLACE_FLUTES: pat = DisplacePattern::flutes; break;
      case B2M_CAD_DISPLACE_TOOLING: pat = DisplacePattern::tooling; break;
      default: throw std::invalid_argument("b2m_cad_displace: invalid displace kind");
    }
    double scale = 1.0 / std::max(double(freq), 1e-6);
    Mesh out = displace(m->mesh, pat, double(amplitude), scale, 3, uint32_t(seed));
    return wrap_mesh(std::move(out));
  });
}

B2M_API b2m_cad_mesh* b2m_cad_refine(const b2m_cad_mesh* m, float max_edge_len) {
  return catch_mesh([&]() -> b2m_cad_mesh* {
    if (!m) throw std::invalid_argument("b2m_cad_refine: null mesh handle");
    if (!(max_edge_len > 0.0f)) throw std::invalid_argument("b2m_cad_refine: max_edge_len must be positive");
    Mesh out = refine(m->mesh, double(max_edge_len));
    return wrap_mesh(std::move(out));
  });
}

B2M_API b2m_cad_mesh* b2m_cad_remesh_dual_contour(
    const b2m_cad_mesh* m,
    int resolution,
    float offset) {
  return catch_mesh([&]() -> b2m_cad_mesh* {
    if (!m) throw std::invalid_argument("b2m_cad_remesh_dual_contour: null mesh handle");
    if (m->mesh.F.empty()) return wrap_mesh(m->mesh);

    Mesh w = welded(m->mesh);
    MeshField mf(w);
    Bounds b = bounds(w);
    Vec3 span = b.hi - b.lo;
    double max_dim = std::max({span.x, span.y, span.z, 1e-4});
    int res = (resolution > 0) ? std::clamp(resolution, 8, 256) : 48;
    double h = max_dim / double(res);
    double off = double(offset);
    double pad = std::fabs(off) + 2.5 * h;
    Vec3 margin{pad + 0.37191 * h, pad + 0.41837 * h, pad + 0.29173 * h};
    Vec3 lo = b.lo - margin;
    Vec3 hi = b.hi + margin;

    Sdf f = [&](const Vec3& p) -> double { return mf(p) - off; };
    Mesh out = dual_contour_sdf(f, lo, hi, h, m->mesh.name, m->mesh.material);
    return wrap_mesh(std::move(out));
  });
}

}  // extern "C"
