#include "b2m/cad/sdf.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <thread>
#include <vector>

namespace b2m::cad {

double smin(double a, double b, double k) {
  if (k <= 1e-9) return std::min(a, b);
  double h = std::max(k - std::fabs(a - b), 0.0) / k;
  return std::min(a, b) - h * h * k * 0.25;
}

double smax(double a, double b, double k) { return -smin(-a, -b, k); }

double smin_cubic(double a, double b, double r) {
  const double m = std::min(a, b);
  if (r <= 1e-9) return m;
  const double h = std::max(r - std::fabs(a - b), 0.0) / r;
  return m - (h * h * h) * r * (1.0 / 6.0);
}

double round_intersection(double a, double b, double rho, double n, double cos_dihedral) {
  const double plain = std::max(a, b);
  if (rho <= 0.0 || cos_dihedral >= 1.0 - 1e-6) {
    return plain;
  }
  const double c = std::clamp(cos_dihedral, -0.995, 1.0 - 1e-6);
  const double s2 = std::max(0.0, 1.0 - c * c);
  const double s = std::sqrt(s2);
  if (s < 1e-5) {
    return plain;
  }

  const double a0 = a + rho;
  const double b0 = b + rho;
  const double alpha = (a0 - c * b0) / s2;
  const double beta = (b0 - c * a0) / s2;
  if (alpha <= 0.0 || beta <= 0.0) {
    return plain;
  }

  const double e = std::sqrt(std::max(0.0, alpha * alpha + beta * beta + 2.0 * c * alpha * beta));
  const double d_circ = std::max(plain, e - rho);
  const double n_eff = std::max(2.0, n);
  if (std::fabs(n_eff - 2.0) < 1e-6) {
    return d_circ;
  }

  const double m_max = std::max(alpha, beta);
  const double m_min = std::min(alpha, beta);
  const double t0 = std::clamp(m_min / std::max(1e-18, m_max), 0.0, 1.0);
  const double denom = std::sqrt(1.0 + t0 * t0) - 1.0;
  const double w_lame = (denom > 1e-12)
                            ? std::clamp((std::pow(1.0 + std::pow(t0, n_eff), 1.0 / n_eff) - 1.0) / denom, 0.0, 1.0)
                            : 1.0;
  return plain + w_lame * (d_circ - plain);
}

double round_union(double a, double b, double rho, double n, double cos_dihedral) {
  return -round_intersection(-a, -b, rho, n, cos_dihedral);
}

double eval_sdf_union(FilletKind kind, double a, double b, double radius, double cos_dihedral) {
  const double m = std::min(a, b);
  if (radius <= 1e-9) return m;
  switch (kind) {
    case FilletKind::PolySmin:
      return smin_cubic(a, b, radius);
    case FilletKind::RollingBall:
      return round_union(a, b, radius, 2.0, cos_dihedral);
    case FilletKind::Chamfer:
      return std::min({a, b, (a + b - radius) * 0.7071067811865475});
    case FilletKind::C2Quintic: {
      const double h = std::max(radius - std::fabs(a - b), 0.0) / radius;
      return m - radius * 0.125 * (h * h * h) * (1.0 - 0.5 * h + 0.1 * h * h);
    }
  }
  return m;
}

double eval_sdf_intersection(FilletKind kind, double a, double b, double radius, double cos_dihedral) {
  // Active outward normals of A cap B are n_a and n_b, so dot(n_a, n_b) = cos_dihedral.
  return -eval_sdf_union(kind, -a, -b, radius, cos_dihedral);
}

double eval_sdf_difference(FilletKind kind, double a, double b, double radius, double cos_dihedral) {
  // A \ B = max(a, -b). The outward normal of the inverted cutter -b is -n_b,
  // so the dihedral cosine between the two active surfaces is dot(n_a, -n_b) = -cos_dihedral.
  return -eval_sdf_union(kind, -a, b, radius, -cos_dihedral);
}

double sd_sphere(Vec3 p, Vec3 c, double r) { return length(p - c) - r; }

double sd_ellipsoid(Vec3 p, Vec3 c, Vec3 r) {
  Vec3 q = p - c;
  Vec3 q0{q.x / r.x, q.y / r.y, q.z / r.z}, q1{q0.x / r.x, q0.y / r.y, q0.z / r.z};
  double k0 = length(q0), k1 = length(q1);
  return k0 * (k0 - 1) / std::max(k1, 1e-9);
}

double sd_round_cone(Vec3 p, Vec3 a, Vec3 b, double r1, double r2) {
  Vec3 ba = b - a;
  double l2 = dot(ba, ba), rr = r1 - r2, a2 = l2 - rr * rr, il2 = 1 / l2;
  Vec3 pa = p - a;
  double y = dot(pa, ba), z = y - l2;
  Vec3 w = pa * l2 - ba * y;
  double x2 = dot(w, w), y2 = y * y * l2, z2 = z * z * l2;
  double k = (rr > 0 ? 1 : rr < 0 ? -1 : 0) * rr * rr * x2;
  double sz = z > 0 ? 1 : z < 0 ? -1 : 0, sy = y > 0 ? 1 : y < 0 ? -1 : 0;
  if (sz * a2 * z2 > k) return std::sqrt(x2 + z2) * il2 - r2;
  if (sy * a2 * y2 < k) return std::sqrt(x2 + y2) * il2 - r1;
  return (std::sqrt(std::max(x2 * a2 * il2, 0.0)) + y * rr) * il2 - r1;
}

Vec3 sdf_gradient(const Sdf& f, Vec3 p, double eps) {
  return Vec3{f(p + Vec3{eps, 0, 0}) - f(p - Vec3{eps, 0, 0}), f(p + Vec3{0, eps, 0}) - f(p - Vec3{0, eps, 0}),
              f(p + Vec3{0, 0, eps}) - f(p - Vec3{0, 0, eps})} /
         (2 * eps);
}

// Runs body(i) for i in [0, n) on all hardware threads.
template <class F>
static void parallel_for(size_t n, F body) {
  unsigned workers = std::max(1u, std::thread::hardware_concurrency());
  std::atomic<size_t> next{0};
  std::vector<std::thread> pool;
  for (unsigned w = 0; w < workers; ++w)
    pool.emplace_back([&] {
      for (size_t i; (i = next.fetch_add(1)) < n;) body(i);
    });
  for (auto& t : pool) t.join();
}

Mesh mesh_sdf(const Sdf& f, Vec3 lo, Vec3 hi, double h, const std::string& name, const std::string& material,
              int newton_steps) {
  const int nx = int((hi.x - lo.x) / h) + 2, ny = int((hi.y - lo.y) / h) + 2, nz = int((hi.z - lo.z) / h) + 2;
  if (nx < 2 || ny < 2 || nz < 2 || h <= 0) throw std::invalid_argument("mesh_sdf: empty grid");
  auto at = [&](int i, int j, int k) { return (size_t(i) * ny + j) * nz + k; };
  std::vector<float> field(size_t(nx) * ny * nz);
  parallel_for(size_t(nx), [&](size_t i) {
    for (int j = 0; j < ny; ++j)
      for (int k = 0; k < nz; ++k) field[at(int(i), j, k)] = float(f(lo + Vec3{double(i), double(j), double(k)} * h));
  });

  // One vertex per cell with a sign change, at the mean of its edge crossings.
  static const int kCorner[8][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}, {0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1}};
  static const int kEdge[12][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3}, {4, 6}, {5, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
  auto cell = [&](int i, int j, int k) { return (size_t(i) * (ny - 1) + j) * (nz - 1) + k; };
  std::vector<int32_t> cell_id(size_t(nx - 1) * (ny - 1) * (nz - 1), -1);
  Mesh m;
  m.name = name, m.material = material;
  for (int i = 0; i < nx - 1; ++i)
    for (int j = 0; j < ny - 1; ++j)
      for (int k = 0; k < nz - 1; ++k) {
        float v[8];
        int inside = 0;
        for (int c = 0; c < 8; ++c) inside += (v[c] = field[at(i + kCorner[c][0], j + kCorner[c][1], k + kCorner[c][2])]) < 0;
        if (inside == 0 || inside == 8) continue;
        Vec3 acc{};
        int cnt = 0;
        for (auto& e : kEdge) {
          float f0 = v[e[0]], f1 = v[e[1]];
          if ((f0 < 0) == (f1 < 0)) continue;
          double t = f0 / (f0 - f1);
          const int *a = kCorner[e[0]], *b = kCorner[e[1]];
          acc += Vec3{a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])};
          ++cnt;
        }
        cell_id[cell(i, j, k)] = int32_t(m.V.size());
        m.V.push_back(lo + (Vec3{double(i), double(j), double(k)} + acc / cnt) * h);
      }

  // One quad per grid edge with a sign change, joining the four cells around it.
  int n[3] = {nx, ny, nz};
  for (int axis = 0; axis < 3; ++axis) {
    int u = (axis + 1) % 3, w = (axis + 2) % 3;
    if (u > w) std::swap(u, w);
    int q[3];
    for (q[0] = 0; q[0] < nx; ++q[0])
      for (q[1] = 0; q[1] < ny; ++q[1])
        for (q[2] = 0; q[2] < nz; ++q[2]) {
          if (q[axis] >= n[axis] - 1 || q[u] < 1 || q[w] < 1 || q[u] >= n[u] - 1 || q[w] >= n[w] - 1) continue;
          int r[3] = {q[0], q[1], q[2]};
          r[axis] += 1;
          bool in0 = field[at(q[0], q[1], q[2])] < 0, in1 = field[at(r[0], r[1], r[2])] < 0;
          if (in0 == in1) continue;
          auto cid = [&](int du, int dw) {
            int c[3] = {q[0], q[1], q[2]};
            c[u] -= du, c[w] -= dw;
            return cell_id[cell(c[0], c[1], c[2])];
          };
          int32_t c00 = cid(1, 1), c10 = cid(0, 1), c11 = cid(0, 0), c01 = cid(1, 0);
          if (c00 < 0 || c10 < 0 || c11 < 0 || c01 < 0) continue;
          if (in0) {
            m.F.push_back({uint32_t(c00), uint32_t(c10), uint32_t(c11)});
            m.F.push_back({uint32_t(c00), uint32_t(c11), uint32_t(c01)});
          } else {
            m.F.push_back({uint32_t(c00), uint32_t(c11), uint32_t(c10)});
            m.F.push_back({uint32_t(c00), uint32_t(c01), uint32_t(c11)});
          }
        }
  }

  // Newton projection onto the zero set; normals from the gradient.
  m.N.resize(m.V.size());
  parallel_for(m.V.size(), [&](size_t i) {
    Vec3 p = m.V[i];
    for (int s = 0; s < newton_steps; ++s) {
      Vec3 g = sdf_gradient(f, p);
      p -= g * (f(p) / std::max(dot(g, g), 1e-12));
    }
    m.V[i] = p;
    m.N[i] = normalize(sdf_gradient(f, p));
  });
  // Faces must agree with the gradient normals.
  for (Tri& t : m.F) {
    Vec3 fn = cross(m.V[t[1]] - m.V[t[0]], m.V[t[2]] - m.V[t[0]]);
    if (dot(fn, m.N[t[0]] + m.N[t[1]] + m.N[t[2]]) < 0) std::swap(t[1], t[2]);
  }
  m.UV.resize(m.V.size());
  for (size_t i = 0; i < m.V.size(); ++i) m.UV[i] = {std::atan2(m.V[i].x, m.V[i].z) * 0.15, m.V[i].y};
  compute_tangents(m);
  return m;
}

}  // namespace b2m::cad
