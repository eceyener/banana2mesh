#include "b2m/cad/mesh.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <utility>

namespace b2m::cad {

void compute_normals(Mesh& m) {
  m.N.assign(m.V.size(), Vec3{});
  for (const Tri& t : m.F) {
    Vec3 fn = cross(m.V[t[1]] - m.V[t[0]], m.V[t[2]] - m.V[t[0]]);  // length = 2 * area
    for (uint32_t i : t) m.N[i] += fn;
  }
  for (Vec3& n : m.N) n = normalize(n, {0, 1, 0});
}

void compute_tangents(Mesh& m) {
  m.T.assign(m.V.size(), Vec3{});
  for (const Tri& t : m.F) {
    Vec3 e1 = m.V[t[1]] - m.V[t[0]], e2 = m.V[t[2]] - m.V[t[0]];
    Vec2 d1 = m.UV[t[1]] - m.UV[t[0]], d2 = m.UV[t[2]] - m.UV[t[0]];
    double det = d1.x * d2.y - d2.x * d1.y;
    if (std::fabs(det) < 1e-20) continue;
    Vec3 tan = (e1 * d2.y - e2 * d1.y) / det;
    for (uint32_t i : t) m.T[i] += tan;
  }
  for (size_t i = 0; i < m.V.size(); ++i) {
    Vec3 n = m.N[i], t = m.T[i] - m.N[i] * dot(m.T[i], m.N[i]);
    if (length(t) < 1e-12) {  // no usable UV gradient: any tangent perpendicular to the normal
      Vec3 a = std::fabs(n.x) < 0.9 ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
      t = cross(n, a);
    }
    m.T[i] = normalize(t, {1, 0, 0});
  }
}

void finish(Mesh& m) {
  if (m.UV.size() != m.V.size()) m.UV.assign(m.V.size(), Vec2{});
  if (m.N.size() != m.V.size()) compute_normals(m);
  if (m.T.size() != m.V.size()) compute_tangents(m);
}

void crease(Mesh& m, double angle) {
  finish(m);
  const double cos_limit = std::cos(angle);
  std::vector<Vec3> fn(m.F.size()), fa(m.F.size());  // unit and area-weighted face normals
  std::vector<std::vector<uint32_t>> incident(m.V.size());
  for (size_t f = 0; f < m.F.size(); ++f) {
    const Tri& t = m.F[f];
    fa[f] = cross(m.V[t[1]] - m.V[t[0]], m.V[t[2]] - m.V[t[0]]);
    fn[f] = normalize(fa[f]);
    for (uint32_t i : t) incident[i].push_back(uint32_t(f));
  }
  Mesh out;
  out.name = m.name, out.material = m.material, out.back = m.back;
  std::vector<Tri> F = m.F;
  for (size_t v = 0; v < m.V.size(); ++v) {
    std::vector<std::pair<Vec3, uint32_t>> groups;  // corner normal -> new vertex
    for (uint32_t f : incident[v]) {
      Vec3 n{};
      for (uint32_t g : incident[v])
        if (dot(fn[f], fn[g]) >= cos_limit) n += fa[g];
      n = normalize(n, fn[f]);
      uint32_t id = UINT32_MAX;
      for (auto& [gn, gid] : groups)
        if (length(gn - n) < 1e-9) id = gid;
      if (id == UINT32_MAX) {
        id = uint32_t(out.V.size());
        out.V.push_back(m.V[v]);
        out.UV.push_back(m.UV[v]);
        out.N.push_back(n);
        groups.push_back({n, id});
      }
      for (int c = 0; c < 3; ++c)  // match against the original faces: new ids may equal old ones
        if (m.F[f][c] == v) F[f][c] = id;
    }
  }
  out.F = std::move(F);
  compute_tangents(out);
  m = std::move(out);
}

Mesh merged(const std::vector<Mesh>& parts, const std::string& name, const std::string& material) {
  Mesh out;
  out.name = name, out.material = material;
  for (Mesh p : parts) {
    finish(p);
    uint32_t off = uint32_t(out.V.size());
    out.V.insert(out.V.end(), p.V.begin(), p.V.end());
    out.N.insert(out.N.end(), p.N.begin(), p.N.end());
    out.T.insert(out.T.end(), p.T.begin(), p.T.end());
    out.UV.insert(out.UV.end(), p.UV.begin(), p.UV.end());
    for (Tri t : p.F) out.F.push_back({t[0] + off, t[1] + off, t[2] + off});
  }
  return out;
}

Mesh transformed(const Mesh& m, const Frame& f) {
  Mesh r = m;
  finish(r);
  for (Vec3& v : r.V) v = f.point(v);
  for (Vec3& n : r.N) n = f.dir(n);
  for (Vec3& t : r.T) t = f.dir(t);
  return r;
}

Mesh mirrored_x(const Mesh& m) {
  Mesh r = m;
  finish(r);
  for (Vec3& v : r.V) v.x = -v.x;
  for (Vec3& n : r.N) n.x = -n.x;
  for (Vec3& t : r.T) t.x = -t.x;
  for (Tri& t : r.F) std::swap(t[1], t[2]);
  return r;
}

Bounds bounds(const Mesh& m) {
  Bounds b;
  for (Vec3 v : m.V) {
    b.lo = {std::min(b.lo.x, v.x), std::min(b.lo.y, v.y), std::min(b.lo.z, v.z)};
    b.hi = {std::max(b.hi.x, v.x), std::max(b.hi.y, v.y), std::max(b.hi.z, v.z)};
  }
  return b;
}

double signed_volume(const Mesh& m) {
  double v = 0;
  for (const Tri& t : m.F) v += dot(m.V[t[0]], cross(m.V[t[1]], m.V[t[2]]));
  return v / 6;
}

bool is_closed_manifold(const Mesh& m) {
  if (m.F.empty()) return false;
  std::map<std::pair<uint32_t, uint32_t>, int> directed;
  for (const Tri& t : m.F)
    for (int k = 0; k < 3; ++k) {
      uint32_t a = t[k], b = t[(k + 1) % 3];
      if (a == b) return false;
      if (++directed[{a, b}] > 1) return false;
    }
  for (const auto& [e, n] : directed)
    if (!directed.count({e.second, e.first})) return false;
  return true;
}

Mesh loop_subdivided(const Mesh& m, int levels) {
  Mesh out = m;
  out.N.clear(), out.T.clear(), out.UV.clear();
  for (int level = 0; level < levels; ++level) {
    const size_t nv = out.V.size();
    std::map<std::pair<uint32_t, uint32_t>, std::array<uint32_t, 2>> opposite;  // edge -> its two opposite vertices
    std::vector<std::vector<uint32_t>> ring(nv);
    for (const Tri& t : out.F)
      for (int k = 0; k < 3; ++k) {
        uint32_t a = t[k], b = t[(k + 1) % 3], c = t[(k + 2) % 3];
        auto key = std::minmax(a, b);
        auto it = opposite.find({key.first, key.second});
        if (it == opposite.end()) {
          opposite[{key.first, key.second}] = {c, c};
          ring[a].push_back(b), ring[b].push_back(a);
        } else {
          it->second[1] = c;
        }
      }
    std::vector<Vec3> V(nv);
    for (size_t i = 0; i < nv; ++i) {  // even vertices: (1 - n beta) v + beta sum(ring), Warren's beta
      const double n = double(ring[i].size()), beta = n > 3 ? 3 / (8 * n) : 3.0 / 16;
      Vec3 sum{0, 0, 0};
      for (uint32_t j : ring[i]) sum += out.V[j];
      V[i] = out.V[i] * (1 - n * beta) + sum * beta;
    }
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> odd;
    for (const auto& [e, o] : opposite) {  // odd vertices: 3/8 (a + b) + 1/8 (c + d)
      odd[e] = uint32_t(V.size());
      V.push_back((out.V[e.first] + out.V[e.second]) * .375 + (out.V[o[0]] + out.V[o[1]]) * .125);
    }
    std::vector<Tri> F;
    F.reserve(out.F.size() * 4);
    for (const Tri& t : out.F) {
      uint32_t e[3];
      for (int k = 0; k < 3; ++k) {
        auto key = std::minmax(t[k], t[(k + 1) % 3]);
        e[k] = odd[{key.first, key.second}];
      }
      F.push_back({t[0], e[0], e[2]}), F.push_back({t[1], e[1], e[0]}), F.push_back({t[2], e[2], e[1]}), F.push_back({e[0], e[1], e[2]});
    }
    out.V = std::move(V), out.F = std::move(F);
  }
  finish(out);
  return out;
}

}  // namespace b2m::cad
