#include "b2m/cad/relief.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "b2m/cad/csg.hpp"

namespace b2m::cad {

namespace {

using PosKey = std::array<int64_t, 3>;

struct PosKeyHash {
  size_t operator()(const PosKey& k) const {
    uint64_t h = 1469598103934665603ULL;
    for (int64_t x : k) h = (h ^ uint64_t(x)) * 1099511628211ULL;
    return size_t(h);
  }
};

PosKey pos_key(Vec3 p) {
  return {std::llround(p.x / kWeldTolerance), std::llround(p.y / kWeldTolerance), std::llround(p.z / kWeldTolerance)};
}

Vec3 to_local(const Frame& f, Vec3 p) {
  Vec3 d = p - f.o;
  return {dot(d, f.x), dot(d, f.y), dot(d, f.z)};
}

Vec3 to_world(const Frame& f, Vec3 lp) {
  return f.o + f.x * lp.x + f.y * lp.y + f.z * lp.z;
}

void recompute_smooth_or_face_normals(Mesh& m) {
  // Recompute area-weighted normals per vertex (preserving hard seams where vertices are unshared).
  m.N.assign(m.V.size(), Vec3{0, 0, 0});
  for (const Tri& t : m.F) {
    Vec3 fn = cross(m.V[t[1]] - m.V[t[0]], m.V[t[2]] - m.V[t[0]]);
    m.N[t[0]] += fn;
    m.N[t[1]] += fn;
    m.N[t[2]] += fn;
  }
  for (Vec3& n : m.N) n = normalize(n, {0, 1, 0});
  compute_tangents(m);
}

uint32_t hash_u32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  x ^= x >> 16;
  return x;
}

uint32_t cell_hash(int ix, int iy, int iz, uint32_t seed) {
  uint32_t h = seed;
  h ^= hash_u32(uint32_t(ix) * 73856093U);
  h ^= hash_u32(uint32_t(iy) * 19349663U);
  h ^= hash_u32(uint32_t(iz) * 83492791U);
  return hash_u32(h);
}

double rand01(uint32_t h) { return double(h & 0x00FFFFFFU) / double(0x01000000U); }

double smoothstep(double t) { return t * t * (3.0 - 2.0 * t); }

double value_noise3(Vec3 p, uint32_t seed) {
  int ix = int(std::floor(p.x)), iy = int(std::floor(p.y)), iz = int(std::floor(p.z));
  double fx = smoothstep(p.x - ix), fy = smoothstep(p.y - iy), fz = smoothstep(p.z - iz);
  double c[2][2][2];
  for (int dx = 0; dx < 2; ++dx)
    for (int dy = 0; dy < 2; ++dy)
      for (int dz = 0; dz < 2; ++dz)
        c[dx][dy][dz] = 2.0 * rand01(cell_hash(ix + dx, iy + dy, iz + dz, seed)) - 1.0;
  double x00 = c[0][0][0] * (1 - fx) + c[1][0][0] * fx;
  double x10 = c[0][1][0] * (1 - fx) + c[1][1][0] * fx;
  double x01 = c[0][0][1] * (1 - fx) + c[1][0][1] * fx;
  double x11 = c[0][1][1] * (1 - fx) + c[1][1][1] * fx;
  double y0 = x00 * (1 - fy) + x10 * fy;
  double y1 = x01 * (1 - fy) + x11 * fy;
  return y0 * (1 - fz) + y1 * fz;
}

double fbm_noise3(Vec3 p, int octaves, uint32_t seed) {
  double sum = 0.0, amp = 1.0, norm = 0.0, freq = 1.0;
  for (int o = 0; o < std::max(1, octaves); ++o) {
    sum += amp * value_noise3(p * freq, seed + uint32_t(o * 101));
    norm += amp;
    amp *= 0.5;
    freq *= 2.02;
  }
  return sum / norm;
}

double worley_noise3(Vec3 p, uint32_t seed) {
  int ix = int(std::floor(p.x)), iy = int(std::floor(p.y)), iz = int(std::floor(p.z));
  double d1 = 1e30, d2 = 1e30;
  for (int dx = -1; dx <= 1; ++dx)
    for (int dy = -1; dy <= 1; ++dy)
      for (int dz = -1; dz <= 1; ++dz) {
        uint32_t h = cell_hash(ix + dx, iy + dy, iz + dz, seed);
        Vec3 feat{double(ix + dx) + rand01(h), double(iy + dy) + rand01(hash_u32(h + 1)),
                  double(iz + dz) + rand01(hash_u32(h + 2))};
        double d = length(p - feat);
        if (d < d1) {
          d2 = d1;
          d1 = d;
        } else if (d < d2) {
          d2 = d;
        }
      }
  return std::clamp(d2 - d1, 0.0, 1.0) * 2.0 - 1.0;
}

}  // namespace

Mesh refine(const Mesh& m, double max_edge) {
  if (!(max_edge > 0.0)) throw std::invalid_argument("refine: max_edge must be positive");
  Mesh cur = m;
  if (cur.N.size() != cur.V.size()) cur.N.assign(cur.V.size(), {0, 1, 0});
  if (cur.UV.size() != cur.V.size()) cur.UV.assign(cur.V.size(), {0, 0});

  const double max_e2 = max_edge * max_edge;
  for (int pass = 0; pass < 16; ++pass) {
    // Map each vertex to its welded position ID so shared geometric edges are split identically on both sides.
    std::unordered_map<PosKey, uint32_t, PosKeyHash> pos_id;
    std::vector<uint32_t> v_to_pos(cur.V.size());
    std::vector<Vec3> welded_pos;
    for (size_t i = 0; i < cur.V.size(); ++i) {
      auto [it, fresh] = pos_id.emplace(pos_key(cur.V[i]), uint32_t(welded_pos.size()));
      if (fresh) welded_pos.push_back(cur.V[i]);
      v_to_pos[i] = it->second;
    }

    // Find all welded edges longer than max_edge.
    std::map<std::pair<uint32_t, uint32_t>, Vec3> long_edges;
    for (const Tri& f : cur.F) {
      for (int k = 0; k < 3; ++k) {
        uint32_t pa = v_to_pos[f[k]], pb = v_to_pos[f[(k + 1) % 3]];
        if (pa == pb) continue;
        auto key = std::minmax(pa, pb);
        if (length2(welded_pos[key.second] - welded_pos[key.first]) > max_e2) {
          long_edges[key] = (welded_pos[key.first] + welded_pos[key.second]) * 0.5;
        }
      }
    }
    if (long_edges.empty()) break;

    Mesh next;
    next.name = cur.name;
    next.material = cur.material;
    next.back = cur.back;
    next.V = cur.V;
    next.N = cur.N;
    next.UV = cur.UV;

    std::map<std::pair<uint32_t, uint32_t>, uint32_t> edge_mid_vert;
    auto midpoint_vertex = [&](uint32_t va, uint32_t vb) -> uint32_t {
      auto vkey = std::minmax(va, vb);
      auto it = edge_mid_vert.find(vkey);
      if (it != edge_mid_vert.end()) return it->second;
      auto pkey = std::minmax(v_to_pos[va], v_to_pos[vb]);
      Vec3 mp = long_edges.at(pkey);
      uint32_t idx = uint32_t(next.V.size());
      next.V.push_back(mp);
      next.N.push_back(normalize((cur.N[va] + cur.N[vb]) * 0.5, {0, 1, 0}));
      next.UV.push_back((cur.UV[va] + cur.UV[vb]) * 0.5);
      edge_mid_vert[vkey] = idx;
      return idx;
    };

    for (const Tri& f : cur.F) {
      bool s[3];
      int count = 0;
      for (int k = 0; k < 3; ++k) {
        auto pkey = std::minmax(v_to_pos[f[k]], v_to_pos[f[(k + 1) % 3]]);
        s[k] = long_edges.count(pkey) > 0;
        if (s[k]) ++count;
      }
      if (count == 0) {
        next.F.push_back(f);
      } else if (count == 1) {
        int k = s[0] ? 0 : (s[1] ? 1 : 2);
        uint32_t v0 = f[k], v1 = f[(k + 1) % 3], v2 = f[(k + 2) % 3];
        uint32_t m01 = midpoint_vertex(v0, v1);
        next.F.push_back({v0, m01, v2});
        next.F.push_back({m01, v1, v2});
      } else if (count == 2) {
        // Unsplit edge is k_unsplit; rotate so edges 0 and 1 are split.
        int ku = !s[0] ? 0 : (!s[1] ? 1 : 2);
        uint32_t v0 = f[(ku + 1) % 3], v1 = f[(ku + 2) % 3], v2 = f[ku];
        uint32_t m01 = midpoint_vertex(v0, v1);
        uint32_t m12 = midpoint_vertex(v1, v2);
        next.F.push_back({m01, v1, m12});
        next.F.push_back({v0, m01, m12});
        next.F.push_back({v0, m12, v2});
      } else {
        uint32_t m01 = midpoint_vertex(f[0], f[1]);
        uint32_t m12 = midpoint_vertex(f[1], f[2]);
        uint32_t m20 = midpoint_vertex(f[2], f[0]);
        next.F.push_back({f[0], m01, m20});
        next.F.push_back({m01, f[1], m12});
        next.F.push_back({m20, m12, f[2]});
        next.F.push_back({m01, m12, m20});
      }
    }
    cur = std::move(next);
  }
  compute_tangents(cur);
  return cur;
}

Mesh twist(const Mesh& m, const Frame& axis, double rate_rad_per_m) {
  Mesh out = m;
  for (Vec3& v : out.V) {
    Vec3 lp = to_local(axis, v);
    double ang = rate_rad_per_m * lp.y;
    double c = std::cos(ang), s = std::sin(ang);
    Vec3 twisted{lp.x * c - lp.z * s, lp.y, lp.x * s + lp.z * c};
    v = to_world(axis, twisted);
  }
  recompute_smooth_or_face_normals(out);
  return out;
}

Mesh taper(const Mesh& m, const Frame& axis, double s_min, double s_max, double scale_start, double scale_end) {
  Mesh out = m;
  double span = s_max - s_min;
  for (Vec3& v : out.V) {
    Vec3 lp = to_local(axis, v);
    double t = (std::fabs(span) > 1e-12) ? std::clamp((lp.y - s_min) / span, 0.0, 1.0) : 0.0;
    double sc = scale_start + (scale_end - scale_start) * t;
    v = to_world(axis, {lp.x * sc, lp.y, lp.z * sc});
  }
  recompute_smooth_or_face_normals(out);
  return out;
}

Mesh bend(const Mesh& m, const Frame& axis, double curvature, double s_min, double s_max) {
  if (std::fabs(curvature) < 1e-9) return m;
  Mesh out = m;
  double R = 1.0 / curvature;
  for (Vec3& v : out.V) {
    Vec3 lp = to_local(axis, v);
    double y_clamped = std::clamp(lp.y, s_min, s_max);
    double y_extra = lp.y - y_clamped;
    double theta = (y_clamped - s_min) * curvature;
    double r = R - lp.x;
    double bx = R - r * std::cos(theta) - y_extra * std::sin(theta);
    double by = s_min + r * std::sin(theta) + y_extra * std::cos(theta);
    v = to_world(axis, {bx, by, lp.z});
  }
  recompute_smooth_or_face_normals(out);
  return out;
}

Mesh displace(const Mesh& m, DisplacePattern pattern, double depth, double scale, int octaves, uint32_t seed) {
  if (std::fabs(depth) < 1e-12) return m;
  double inv_scale = 1.0 / std::max(scale, 1e-6);
  Mesh out = m;

  // Compute welded vertex normals so displacement never cracks UV or hard-edge seams!
  std::unordered_map<PosKey, Vec3, PosKeyHash> welded_n;
  for (const Tri& f : m.F) {
    Vec3 fn = cross(m.V[f[1]] - m.V[f[0]], m.V[f[2]] - m.V[f[0]]);
    for (int k = 0; k < 3; ++k) welded_n[pos_key(m.V[f[k]])] += fn;
  }
  for (auto& [k, n] : welded_n) n = normalize(n, {0, 1, 0});

  for (size_t i = 0; i < out.V.size(); ++i) {
    Vec3 p = m.V[i];
    Vec3 sp = p * inv_scale;
    double val = 0.0;
    switch (pattern) {
      case DisplacePattern::noise:
        val = fbm_noise3(sp, octaves, seed);
        break;
      case DisplacePattern::worley:
        val = worley_noise3(sp, seed);
        break;
      case DisplacePattern::flutes: {
        double angle = std::atan2(p.z, p.x);
        double freq = std::max(4.0, std::round(2.0 * 3.14159265358979323846 * std::hypot(p.x, p.z) * inv_scale));
        val = -std::abs(std::cos(0.5 * freq * angle));
        break;
      }
      case DisplacePattern::tooling: {
        double w = worley_noise3(sp * 1.7, seed);
        val = -std::abs(w);
        break;
      }
    }
    Vec3 n = welded_n[pos_key(p)];
    out.V[i] = p + n * (depth * val);
  }
  recompute_smooth_or_face_normals(out);
  return out;
}

Mesh cylindrical_wrap(const Mesh& m, const Frame& axis, double radius) {
  if (std::fabs(radius) < 1e-9) return m;
  Mesh out = m;
  for (Vec3& v : out.V) {
    Vec3 lp = to_local(axis, v);
    double theta = lp.x / radius;
    double r = radius + lp.z;
    Vec3 wp{r * std::sin(theta), lp.y, r * std::cos(theta)};
    v = to_world(axis, wp);
  }
  recompute_smooth_or_face_normals(out);
  return out;
}

}  // namespace b2m::cad
