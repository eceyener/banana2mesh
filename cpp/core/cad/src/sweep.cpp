#include "b2m/cad/sweep.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace b2m::cad {

static constexpr double kPi = 3.14159265358979323846;

static double polygon_area(const std::vector<Vec2>& p) {
  double a = 0;
  for (size_t i = 0; i < p.size(); ++i) a += cross(p[i], p[(i + 1) % p.size()]);
  return 0.5 * a;
}

std::vector<Tri> triangulate(const std::vector<Vec2>& polygon) {
  const size_t n = polygon.size();
  if (n < 3) throw std::invalid_argument("triangulate needs at least 3 vertices");
  std::vector<uint32_t> ids(n);
  for (size_t i = 0; i < n; ++i) ids[i] = uint32_t(polygon_area(polygon) > 0 ? i : n - 1 - i);  // walk CCW
  std::vector<Tri> out;
  auto inside = [&](Vec2 q, Vec2 a, Vec2 b, Vec2 c) {
    return cross(b - a, q - a) >= 0 && cross(c - b, q - b) >= 0 && cross(a - c, q - c) >= 0;
  };
  size_t guard = 0;
  while (ids.size() > 3 && guard++ < 10 * n * n) {
    bool clipped = false;
    for (double min_cross : {1e-18, -1e-12}) {
      for (size_t i = 0; i < ids.size(); ++i) {
        uint32_t a = ids[(i + ids.size() - 1) % ids.size()], b = ids[i], c = ids[(i + 1) % ids.size()];
        Vec2 A = polygon[a], B = polygon[b], C = polygon[c];
        double cr = cross(B - A, C - B);
        if (cr <= min_cross) continue;
        if (cr <= 1e-18 && ((B.x - A.x) * (C.x - B.x) + (B.y - A.y) * (C.y - B.y)) < 0) continue;  // reject 180-degree spikes
        bool ear = true;
        if (cr > 1e-18) {
          for (uint32_t q : ids)
            if (q != a && q != b && q != c && inside(polygon[q], A, B, C)) {
              ear = false;
              break;
            }
        }
        if (!ear) continue;
        out.push_back({a, b, c});
        ids.erase(ids.begin() + std::ptrdiff_t(i));
        clipped = true;
        break;
      }
      if (clipped) break;
    }
    if (!clipped) throw std::runtime_error("triangulate: polygon is not simple");
  }
  out.push_back({ids[0], ids[1], ids[2]});
  return out;
}

Mesh loft(const Curve& c, const CurveFrames& frames, const std::function<Profile(double)>& section, Cap start,
          Cap end, const std::string& name, const std::string& material) {
  const size_t n = c.P.size();
  const size_t i0 = start == Cap::point ? 1 : 0, i1 = end == Cap::point ? n - 2 : n - 1;
  if (n < 2 || i1 < i0) throw std::invalid_argument("loft needs more curve points for its caps");
  std::vector<double> s = arc_params(c);
  const double L = arc_length(c);
  Mesh m;
  m.name = name, m.material = material;
  size_t ring = 0;
  std::vector<Vec2> first_section, last_section;
  for (size_t i = i0; i <= i1; ++i) {
    Profile p = section(s[i]);
    if (i == i0) ring = p.P.size();
    if (p.P.size() != ring || ring < 3) throw std::invalid_argument("loft sections need one vertex count >= 3");
    double v = 0;
    for (size_t j = 0; j < ring; ++j) {
      if (j) v += length(p.P[j] - p.P[j - 1]);
      m.V.push_back(c.P[i] + frames.N[i] * p.P[j].x + frames.B[i] * p.P[j].y);
      m.UV.push_back({s[i] * L, v});
    }
    if (i == i0) first_section = p.P;
    if (i == i1) last_section = p.P;
  }
  const size_t rings = i1 - i0 + 1;
  auto id = [&](size_t r, size_t j) { return uint32_t(r * ring + j % ring); };
  for (size_t r = 0; r + 1 < rings; ++r)
    for (size_t j = 0; j < ring; ++j) {
      m.F.push_back({id(r, j), id(r, j + 1), id(r + 1, j + 1)});
      m.F.push_back({id(r, j), id(r + 1, j + 1), id(r + 1, j)});
    }
  auto centroid = [](const std::vector<Vec2>& p) {
    Vec2 c{};
    for (Vec2 q : p) c = c + q;
    return c * (1.0 / double(p.size()));
  };
  if (start == Cap::flat)
    for (Tri t : triangulate(first_section)) m.F.push_back({id(0, t[0]), id(0, t[2]), id(0, t[1])});
  if (end == Cap::flat)
    for (Tri t : triangulate(last_section)) m.F.push_back({id(rings - 1, t[0]), id(rings - 1, t[1]), id(rings - 1, t[2])});
  if (start == Cap::point) {
    Vec2 q = centroid(section(0.0).P);
    uint32_t apex = uint32_t(m.V.size());
    m.V.push_back(c.P[0] + frames.N[0] * q.x + frames.B[0] * q.y);
    m.UV.push_back({0, 0});
    for (size_t j = 0; j < ring; ++j) m.F.push_back({apex, id(0, j + 1), id(0, j)});
  }
  if (end == Cap::point) {
    Vec2 q = centroid(section(1.0).P);
    uint32_t apex = uint32_t(m.V.size());
    m.V.push_back(c.P[n - 1] + frames.N[n - 1] * q.x + frames.B[n - 1] * q.y);
    m.UV.push_back({L, 0});
    for (size_t j = 0; j < ring; ++j) m.F.push_back({id(rings - 1, j), id(rings - 1, j + 1), apex});
  }
  finish(m);
  return m;
}

Mesh revolve(const std::vector<Vec2>& rh, int segments, const std::string& name, const std::string& material) {
  if (rh.size() < 2 || segments < 3) throw std::invalid_argument("revolve needs 2 profile points and 3 segments");
  Mesh m;
  m.name = name, m.material = material;
  std::vector<std::vector<uint32_t>> rows;  // per profile point: one axis vertex or a ring
  double along = 0, mean_r = 0;
  for (Vec2 p : rh) mean_r += p.x / double(rh.size());
  for (size_t i = 0; i < rh.size(); ++i) {
    if (i) along += length(rh[i] - rh[i - 1]);
    std::vector<uint32_t> row;
    if (rh[i].x <= 1e-12) {
      row.push_back(uint32_t(m.V.size()));
      m.V.push_back({0, rh[i].y, 0});
      m.UV.push_back({0, along});
    } else {
      for (int j = 0; j < segments; ++j) {
        double a = 2 * kPi * j / segments;
        row.push_back(uint32_t(m.V.size()));
        m.V.push_back({rh[i].x * std::sin(a), rh[i].y, rh[i].x * std::cos(a)});
        m.UV.push_back({a * mean_r, along});
      }
    }
    rows.push_back(std::move(row));
  }
  for (size_t i = 0; i + 1 < rows.size(); ++i) {
    const auto &a = rows[i], &b = rows[i + 1];
    for (int j = 0; j < segments; ++j) {
      int k = (j + 1) % segments;
      if (a.size() == 1 && b.size() == 1) break;
      if (a.size() == 1) m.F.push_back({a[0], b[j], b[k]});
      else if (b.size() == 1) m.F.push_back({a[j], b[0], a[k]});
      else {
        m.F.push_back({a[j], b[j], b[k]});
        m.F.push_back({a[j], b[k], a[k]});
      }
    }
  }
  if (signed_volume(m) < 0)
    for (Tri& t : m.F) std::swap(t[1], t[2]);
  finish(m);
  return m;
}

Mesh extrude(const std::vector<Vec2>& polygon, double depth, const std::string& name, const std::string& material) {
  std::vector<Vec2> p = polygon;
  if (polygon_area(p) < 0) std::reverse(p.begin(), p.end());
  const uint32_t k = uint32_t(p.size());
  Mesh m;
  m.name = name, m.material = material;
  for (double z : {0.5 * depth, -0.5 * depth})
    for (Vec2 q : p) {
      m.V.push_back({q.x, q.y, z});
      m.UV.push_back({q.x, q.y});
    }
  for (Tri t : triangulate(p)) {
    m.F.push_back(t);                                // top, facing +z
    m.F.push_back({t[0] + k, t[2] + k, t[1] + k});  // bottom, facing -z
  }
  for (uint32_t j = 0; j < k; ++j) {
    uint32_t j1 = (j + 1) % k;
    m.F.push_back({j + k, j1 + k, j1});
    m.F.push_back({j + k, j1, j});
  }
  finish(m);
  return m;
}

}  // namespace b2m::cad

namespace b2m::cad {
namespace {

// Flips a closed mesh whose faces point inwards; recomputes normals and tangents.
void outward(Mesh& m) {
  if (signed_volume(m) >= 0) return;
  for (Tri& t : m.F) std::swap(t[1], t[2]);
  compute_normals(m);
  compute_tangents(m);
}

// Rotates v about the unit axis a by angle t.
Vec3 turn(Vec3 v, Vec3 a, double t) {
  double c = std::cos(t), s = std::sin(t);
  return v * c + cross(a, v) * s + a * (dot(a, v) * (1 - c));
}

}  // namespace

Mesh loft_closed(const Curve& loop, Vec3 up, const std::function<Profile(double)>& section, const std::string& name,
                 const std::string& material) {
  const size_t n = loop.P.size();
  if (n < 3) throw std::invalid_argument("loft_closed needs at least 3 loop points");
  const auto& P = loop.P;
  std::vector<Vec3> T(n), N(n);
  for (size_t i = 0; i < n; ++i) T[i] = normalize(P[(i + 1) % n] - P[(i + n - 1) % n]);
  Vec3 r = up - T[0] * dot(up, T[0]);
  if (length(r) < 1e-12) {
    Vec3 a = std::fabs(T[0].x) < 0.9 ? Vec3{1, 0, 0} : Vec3{0, 0, 1};
    r = a - T[0] * dot(a, T[0]);
  }
  N[0] = normalize(r);
  Vec3 end{};
  for (size_t i = 0; i < n; ++i) {  // double reflection, all the way round to measure the holonomy
    size_t j = (i + 1) % n;
    Vec3 v1 = P[j] - P[i], rL = N[i], tL = T[i];
    double c1 = dot(v1, v1);
    if (c1 > 1e-30) rL = N[i] - v1 * (2 / c1 * dot(v1, N[i])), tL = T[i] - v1 * (2 / c1 * dot(v1, T[i]));
    Vec3 v2 = T[j] - tL;
    double c2 = dot(v2, v2);
    Vec3 next = c2 > 1e-30 ? rL - v2 * (2 / c2 * dot(v2, rL)) : rL;
    next = normalize(next - T[j] * dot(next, T[j]));
    if (j == 0) end = next;
    else N[j] = next;
  }
  const Vec3 B0 = cross(T[0], N[0]);
  const double hol = std::atan2(dot(end, B0), dot(end, N[0]));
  for (size_t i = 1; i < n; ++i) N[i] = turn(N[i], T[i], -hol * double(i) / double(n));

  std::vector<double> s(n + 1, 0.0);
  for (size_t i = 1; i <= n; ++i) s[i] = s[i - 1] + length(P[i % n] - P[i - 1]);
  const double L = s[n];
  Mesh m;
  m.name = name, m.material = material;
  size_t ring = 0;
  for (size_t i = 0; i < n; ++i) {
    Profile p = section(s[i] / L);
    if (i == 0) ring = p.P.size();
    if (p.P.size() != ring || ring < 3) throw std::invalid_argument("loft_closed sections need one vertex count >= 3");
    Vec3 B = cross(T[i], N[i]);
    double v = 0;
    for (size_t k = 0; k < ring; ++k) {
      if (k) v += length(p.P[k] - p.P[k - 1]);
      m.V.push_back(P[i] + N[i] * p.P[k].x + B * p.P[k].y);
      m.UV.push_back({s[i], v});
    }
  }
  auto id = [&](size_t i, size_t k) { return uint32_t((i % n) * ring + k % ring); };
  for (size_t i = 0; i < n; ++i)
    for (size_t k = 0; k < ring; ++k) {
      m.F.push_back({id(i, k), id(i, k + 1), id(i + 1, k + 1)});
      m.F.push_back({id(i, k), id(i + 1, k + 1), id(i + 1, k)});
    }
  finish(m);
  outward(m);
  return m;
}

Mesh revolve_closed(const std::vector<Vec2>& rh, int segments, const std::string& name, const std::string& material,
                    const std::function<double(double)>& axial) {
  const size_t m = rh.size();
  if (m < 3 || segments < 3) throw std::invalid_argument("revolve_closed needs 3 profile points and 3 segments");
  Mesh out;
  out.name = name, out.material = material;
  for (int k = 0; k < segments; ++k) {
    double u = 2 * kPi * k / segments, a = axial ? axial(u) : 1.0;
    double v = 0;
    for (size_t i = 0; i < m; ++i) {
      if (i) v += length(rh[i] - rh[i - 1]);
      out.V.push_back({rh[i].x * std::cos(u), rh[i].y * a, rh[i].x * std::sin(u)});
      out.UV.push_back({u * rh[0].x, v});
    }
  }
  auto id = [&](int k, size_t i) { return uint32_t(size_t(k % segments) * m + i % m); };
  for (int k = 0; k < segments; ++k)
    for (size_t i = 0; i < m; ++i) {
      out.F.push_back({id(k, i), id(k, i + 1), id(k + 1, i + 1)});
      out.F.push_back({id(k, i), id(k + 1, i + 1), id(k + 1, i)});
    }
  finish(out);
  outward(out);
  return out;
}

Mesh ring_stack(const std::vector<std::vector<Vec3>>& rings, bool cap_first, bool cap_last, const std::string& name,
                const std::string& material) {
  if (rings.size() < 2) throw std::invalid_argument("ring_stack needs at least two rings");
  const size_t k = rings[0].size();
  for (const auto& r : rings)
    if (r.size() != k || k < 3) throw std::invalid_argument("ring_stack rings need one size >= 3");
  Mesh m;
  m.name = name, m.material = material;
  for (const auto& r : rings) m.V.insert(m.V.end(), r.begin(), r.end());
  auto id = [&](size_t i, size_t j) { return uint32_t(i * k + j % k); };
  for (size_t i = 0; i + 1 < rings.size(); ++i)
    for (size_t j = 0; j < k; ++j) {
      m.F.push_back({id(i, j), id(i, j + 1), id(i + 1, j + 1)});
      m.F.push_back({id(i, j), id(i + 1, j + 1), id(i + 1, j)});
    }
  // Caps: a fan from the ring's centroid (robust to collinear points; rings must be star-shaped about it).
  auto cap = [&](size_t i, bool flip) {
    Vec3 c{};
    for (Vec3 p : rings[i]) c += p;
    const uint32_t centre = uint32_t(m.V.size());
    m.V.push_back(c / double(k));
    for (size_t j = 0; j < k; ++j) {
      Tri f{centre, id(i, j + 1), id(i, j)};
      if (flip) std::swap(f[1], f[2]);
      m.F.push_back(f);
    }
  };
  // Each cap runs its ring's edges opposite to the adjacent quads, so the surface is consistently oriented.
  if (cap_first) cap(0, false);
  if (cap_last) cap(rings.size() - 1, true);
  m.UV.assign(m.V.size(), {0, 0});
  finish(m);
  if (cap_first && cap_last) outward(m);
  return m;
}

Mesh tube(const std::vector<Vec3>& points, const std::function<double(double)>& radius, Vec3 up, Cap end,
          const std::string& name, const std::string& material, int sides, int samples, int smooth) {
  if (points.size() < 2) throw std::invalid_argument("tube needs at least 2 points");
  std::vector<Vec3> p = points;
  for (int it = 0; it < smooth && p.size() > 2; ++it) {
    std::vector<Vec3> q{p.front()};
    for (size_t i = 0; i + 1 < p.size(); ++i) q.push_back(lerp(p[i], p[i + 1], .25)), q.push_back(lerp(p[i], p[i + 1], .75));
    q.push_back(p.back());
    p = std::move(q);
  }
  Curve c = resample(Curve{p}, samples);
  Mesh m = loft(c, transport_frames(c, up), [&](double s) { return circle(radius(s), sides); }, Cap::flat, end, name, material);
  outward(m);
  return m;
}

}  // namespace b2m::cad
