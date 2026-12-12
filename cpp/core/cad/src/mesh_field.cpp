#include "b2m/cad/mesh_field.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <thread>
#include <utility>

namespace b2m::cad {
namespace {

constexpr int kLeaf = 4;

template <class F>
void parallel_for(size_t n, F body) {
  unsigned workers = std::max(1u, std::thread::hardware_concurrency());
  std::vector<std::thread> pool;
  for (unsigned w = 0; w < workers; ++w)
    pool.emplace_back([&, w] {
      for (size_t i = w; i < n; i += workers) body(i);
    });
  for (auto& t : pool) t.join();
}

double box_d2(Vec3 p, Vec3 lo, Vec3 hi) {
  double dx = std::max({lo.x - p.x, 0.0, p.x - hi.x}), dy = std::max({lo.y - p.y, 0.0, p.y - hi.y}),
         dz = std::max({lo.z - p.z, 0.0, p.z - hi.z});
  return dx * dx + dy * dy + dz * dz;
}

// Closest point on triangle abc (Ericson, Real-Time Collision Detection 5.1.5) and the feature it lies on:
// 0..2 vertex a, b, c; 3 edge ab, 4 edge bc, 5 edge ca; 6 interior.
Vec3 closest_on_triangle(Vec3 p, Vec3 a, Vec3 b, Vec3 c, int& feature) {
  Vec3 ab = b - a, ac = c - a, ap = p - a;
  double d1 = dot(ab, ap), d2 = dot(ac, ap);
  if (d1 <= 0 && d2 <= 0) return feature = 0, a;
  Vec3 bp = p - b;
  double d3 = dot(ab, bp), d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3) return feature = 1, b;
  double vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) return feature = 3, a + ab * (d1 / (d1 - d3));
  Vec3 cp = p - c;
  double d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6) return feature = 2, c;
  double vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) return feature = 5, a + ac * (d2 / (d2 - d6));
  double va = d3 * d6 - d5 * d4;
  if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) return feature = 4, b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
  double denom = 1 / (va + vb + vc);
  feature = 6;
  return a + ab * (vb * denom) + ac * (vc * denom);
}

}  // namespace

MeshField::MeshField(const Mesh& m) : mesh_(m) {
  const size_t nt = mesh_.F.size(), nv = mesh_.V.size();
  if (nt == 0) throw std::invalid_argument("MeshField: empty mesh");
  face_n_.resize(nt);
  vertex_n_.assign(nv, {0, 0, 0});
  edge_n_.resize(nt);
  std::map<std::pair<uint32_t, uint32_t>, Vec3> edges;
  for (size_t t = 0; t < nt; ++t) {
    const Tri& f = mesh_.F[t];
    Vec3 a = mesh_.V[f[0]], b = mesh_.V[f[1]], c = mesh_.V[f[2]];
    Vec3 n = normalize(cross(b - a, c - a), {0, 0, 0});
    face_n_[t] = n;
    const Vec3 v[3] = {a, b, c};
    for (int k = 0; k < 3; ++k) {  // angle-weighted vertex pseudonormals
      Vec3 e1 = normalize(v[(k + 1) % 3] - v[k], {0, 0, 0}), e2 = normalize(v[(k + 2) % 3] - v[k], {0, 0, 0});
      vertex_n_[f[k]] += n * std::acos(std::clamp(dot(e1, e2), -1.0, 1.0));
      auto key = std::minmax(f[k], f[(k + 1) % 3]);
      edges[{key.first, key.second}] += n;
    }
  }
  for (size_t t = 0; t < nt; ++t)
    for (int k = 0; k < 3; ++k) {
      auto key = std::minmax(mesh_.F[t][k], mesh_.F[t][(k + 1) % 3]);
      edge_n_[t][k] = edges[{key.first, key.second}];
    }
  order_.resize(nt);
  for (uint32_t t = 0; t < nt; ++t) order_[t] = t;
  nodes_.reserve(2 * nt / kLeaf + 2);
  build(0, uint32_t(nt), 0);
}

uint32_t MeshField::build(uint32_t first, uint32_t count, int depth) {
  const uint32_t id = uint32_t(nodes_.size());
  nodes_.push_back({});
  Vec3 lo{1e300, 1e300, 1e300}, hi{-1e300, -1e300, -1e300}, clo = lo, chi = hi;
  auto centroid = [&](uint32_t t) {
    const Tri& f = mesh_.F[t];
    return (mesh_.V[f[0]] + mesh_.V[f[1]] + mesh_.V[f[2]]) / 3.0;
  };
  for (uint32_t i = first; i < first + count; ++i) {
    for (uint32_t v : mesh_.F[order_[i]]) {
      Vec3 q = mesh_.V[v];
      lo = {std::min(lo.x, q.x), std::min(lo.y, q.y), std::min(lo.z, q.z)};
      hi = {std::max(hi.x, q.x), std::max(hi.y, q.y), std::max(hi.z, q.z)};
    }
    Vec3 c = centroid(order_[i]);
    clo = {std::min(clo.x, c.x), std::min(clo.y, c.y), std::min(clo.z, c.z)};
    chi = {std::max(chi.x, c.x), std::max(chi.y, c.y), std::max(chi.z, c.z)};
  }
  if (count <= kLeaf || depth > 60) {
    nodes_[id] = {lo, hi, first, count, 0};
    return id;
  }
  Vec3 ext = chi - clo;
  int axis = ext.x > ext.y ? (ext.x > ext.z ? 0 : 2) : (ext.y > ext.z ? 1 : 2);
  auto key = [&](uint32_t t) {
    Vec3 c = centroid(t);
    return axis == 0 ? c.x : axis == 1 ? c.y : c.z;
  };
  uint32_t half = count / 2;
  std::nth_element(order_.begin() + first, order_.begin() + first + half, order_.begin() + first + count,
                   [&](uint32_t a, uint32_t b) { return key(a) < key(b); });
  uint32_t left = build(first, half, depth + 1);
  uint32_t right = build(first + half, count - half, depth + 1);
  nodes_[id] = {lo, hi, left, 0, right};
  return id;
}

MeshField::Hit MeshField::nearest(Vec3 p) const {
  Hit best;
  uint32_t stack[128];
  int top = 0;
  stack[top++] = 0;
  while (top) {
    const Node& n = nodes_[stack[--top]];
    if (box_d2(p, n.lo, n.hi) >= best.d2) continue;
    if (n.count) {
      for (uint32_t i = n.first; i < n.first + n.count; ++i) {
        const uint32_t t = order_[i];
        const Tri& f = mesh_.F[t];
        int feature;
        Vec3 q = closest_on_triangle(p, mesh_.V[f[0]], mesh_.V[f[1]], mesh_.V[f[2]], feature);
        double d2 = length2(p - q);
        if (d2 < best.d2) best = {d2, t, feature, q};
      }
      continue;
    }
    uint32_t a = n.first, b = n.right;
    double da = box_d2(p, nodes_[a].lo, nodes_[a].hi), db = box_d2(p, nodes_[b].lo, nodes_[b].hi);
    if (da > db) std::swap(a, b), std::swap(da, db);
    if (db < best.d2) stack[top++] = b;  // far child below, near child on top
    if (da < best.d2) stack[top++] = a;
  }
  return best;
}

double MeshField::exact(Vec3 p) const {
  Hit h = nearest(p);
  const Tri& f = mesh_.F[h.tri];
  Vec3 n = h.feature < 3 ? vertex_n_[f[h.feature]] : h.feature < 6 ? edge_n_[h.tri][h.feature - 3] : face_n_[h.tri];
  double d = std::sqrt(h.d2);
  return dot(p - h.point, n) < 0 ? -d : d;
}

Vec3 MeshField::closest(Vec3 p) const { return nearest(p).point; }

double MeshField::operator()(Vec3 p) const {
  if (grid_h_ > 0) {
    double fx = (p.x - grid_lo_.x) / grid_h_, fy = (p.y - grid_lo_.y) / grid_h_, fz = (p.z - grid_lo_.z) / grid_h_;
    if (fx >= 0 && fy >= 0 && fz >= 0 && fx < nx_ - 1 && fy < ny_ - 1 && fz < nz_ - 1) {
      int i = int(fx), j = int(fy), k = int(fz);
      double u = fx - i, v = fy - j, w = fz - k;
      auto at = [&](int a, int b, int c) { return double(grid_[(size_t(a) * ny_ + b) * nz_ + c]); };
      double c00 = at(i, j, k) * (1 - u) + at(i + 1, j, k) * u, c10 = at(i, j + 1, k) * (1 - u) + at(i + 1, j + 1, k) * u;
      double c01 = at(i, j, k + 1) * (1 - u) + at(i + 1, j, k + 1) * u,
             c11 = at(i, j + 1, k + 1) * (1 - u) + at(i + 1, j + 1, k + 1) * u;
      double value = (c00 * (1 - v) + c10 * v) * (1 - w) + (c01 * (1 - v) + c11 * v) * w;
      if (std::fabs(value) > 2 * grid_h_) return value;
    }
  }
  return exact(p);
}

void MeshField::accelerate(Vec3 lo, Vec3 hi, double h) {
  if (!(h > 0)) throw std::invalid_argument("MeshField::accelerate: spacing must be positive");
  grid_h_ = 0;  // build with exact queries
  const int nx = int(std::ceil((hi.x - lo.x) / h)) + 1, ny = int(std::ceil((hi.y - lo.y) / h)) + 1,
            nz = int(std::ceil((hi.z - lo.z) / h)) + 1;
  std::vector<float> grid(size_t(nx) * ny * nz);
  parallel_for(size_t(nx), [&](size_t i) {
    for (int j = 0; j < ny; ++j)
      for (int k = 0; k < nz; ++k) grid[(i * ny + j) * nz + k] = float(exact(lo + Vec3{double(i), double(j), double(k)} * h));
  });
  grid_ = std::move(grid);
  grid_lo_ = lo, nx_ = nx, ny_ = ny, nz_ = nz, grid_h_ = h;
}

}  // namespace b2m::cad
