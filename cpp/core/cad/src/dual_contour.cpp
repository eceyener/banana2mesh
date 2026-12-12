#include "b2m/cad/dual_contour.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <thread>

#include "b2m/cad/mesh_field.hpp"

namespace b2m::cad {

Vec3 solve_qef(const std::vector<Vec3>& pts, const std::vector<Vec3>& norms, Vec3 cell_lo, Vec3 cell_hi,
               double reg) {
  if (pts.empty()) return (cell_lo + cell_hi) * 0.5;
  Vec3 mass_pt{0, 0, 0};
  for (const Vec3& p : pts) mass_pt += p;
  mass_pt = mass_pt / double(pts.size());

  // Build regularized 3x3 normal equation matrix A = sum n_e n_e^T + reg * I
  // and right-hand side b = sum n_e (n_e . (p_e - mass_pt)).
  double A[3][3] = {{reg, 0, 0}, {0, reg, 0}, {0, 0, reg}};
  double b[3] = {0, 0, 0};

  for (size_t i = 0; i < pts.size(); ++i) {
    Vec3 n = norms[i];
    Vec3 dp = pts[i] - mass_pt;
    double rhs = dot(n, dp);
    double na[3] = {n.x, n.y, n.z};
    for (int r = 0; r < 3; ++r) {
      b[r] += na[r] * rhs;
      for (int c = 0; c < 3; ++c) A[r][c] += na[r] * na[c];
    }
  }

  // Solve 3x3 linear system A * delta = b by Cramer's rule (symmetric positive-definite due to reg > 0).
  auto det3 = [](const double m[3][3]) {
    return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
           m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
           m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
  };

  double detA = det3(A);
  Vec3 sol = mass_pt;
  if (std::fabs(detA) > 1e-18) {
    double dx[3]{};
    for (int col = 0; col < 3; ++col) {
      double M[3][3];
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) M[r][c] = (c == col) ? b[r] : A[r][c];
      dx[col] = det3(M) / detA;
    }
    sol = mass_pt + Vec3{dx[0], dx[1], dx[2]};
  }

  // Clamp strictly inside cell bounds so adjacent cells never collide onto a shared cell wall and weld together.
  Vec3 pad = (cell_hi - cell_lo) * 0.05;
  Vec3 lo_in = cell_lo + pad, hi_in = cell_hi - pad;
  sol.x = std::clamp(sol.x, lo_in.x, hi_in.x);
  sol.y = std::clamp(sol.y, lo_in.y, hi_in.y);
  sol.z = std::clamp(sol.z, lo_in.z, hi_in.z);
  return sol;
}

Mesh dual_contour_sdf(const Sdf& sdf, Vec3 lo, Vec3 hi, double h, const std::string& name,
                      const std::string& material) {
  if (!(h > 0)) throw std::invalid_argument("dual_contour_sdf: h must be positive");
  const int nx = std::max(2, int(std::ceil((hi.x - lo.x) / h)) + 1);
  const int ny = std::max(2, int(std::ceil((hi.y - lo.y) / h)) + 1);
  const int nz = std::max(2, int(std::ceil((hi.z - lo.z) / h)) + 1);

  auto idx = [nx, ny](int x, int y, int z) -> size_t {
    return (size_t(z) * size_t(ny) + size_t(y)) * size_t(nx) + size_t(x);
  };
  auto grid_pos = [lo, h](int x, int y, int z) -> Vec3 {
    return {lo.x + x * h, lo.y + y * h, lo.z + z * h};
  };

  std::vector<double> val(size_t(nx) * size_t(ny) * size_t(nz));
  {
    unsigned workers = std::max(1u, std::thread::hardware_concurrency());
    std::atomic<int> next_z{0};
    std::vector<std::thread> pool;
    pool.reserve(workers);
    for (unsigned w = 0; w < workers; ++w) {
      pool.emplace_back([&] {
        for (int z; (z = next_z.fetch_add(1)) < nz;) {
          for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x) val[idx(x, y, z)] = sdf(grid_pos(x, y, z));
        }
      });
    }
    for (auto& t : pool) t.join();
  }

  // 1. Ensure outer grid boundary is strictly outside (> 0) so the surface never opens at the bounding box.
  for (int z = 0; z < nz; ++z)
    for (int y = 0; y < ny; ++y)
      for (int x = 0; x < nx; ++x)
        if (x == 0 || x == nx - 1 || y == 0 || y == ny - 1 || z == 0 || z == nz - 1)
          if (val[idx(x, y, z)] < 1e-6) val[idx(x, y, z)] = 1e-6;

  // 2. Eliminate 2D face saddles (-, +, -, +) across XY, YZ, and ZX faces so every grid face has at most
  // one (- -> +) and one (+ -> -) transition, guaranteeing a closed 2-manifold dual mesh.
  auto fix_face = [&](size_t a, size_t b, size_t c, size_t d) -> bool {
    bool sa = val[a] < 0.0, sb = val[b] < 0.0, sc = val[c] < 0.0, sd = val[d] < 0.0;
    if (sa == sc && sb == sd && sa != sb) {
      if (sa) {
        val[a] = 1e-6;
        val[c] = 1e-6;
      } else {
        val[b] = 1e-6;
        val[d] = 1e-6;
      }
      return true;
    }
    return false;
  };
  bool changed = true;
  while (changed) {
    changed = false;
    for (int z = 0; z < nz; ++z)
      for (int y = 0; y < ny - 1; ++y)
        for (int x = 0; x < nx - 1; ++x)
          changed |= fix_face(idx(x, y, z), idx(x + 1, y, z), idx(x + 1, y + 1, z), idx(x, y + 1, z));
    for (int z = 0; z < nz - 1; ++z)
      for (int y = 0; y < ny; ++y)
        for (int x = 0; x < nx - 1; ++x)
          changed |= fix_face(idx(x, y, z), idx(x + 1, y, z), idx(x + 1, y, z + 1), idx(x, y, z + 1));
    for (int z = 0; z < nz - 1; ++z)
      for (int y = 0; y < ny - 1; ++y)
        for (int x = 0; x < nx; ++x)
          changed |= fix_face(idx(x, y, z), idx(x, y + 1, z), idx(x, y + 1, z + 1), idx(x, y, z + 1));
  }

  auto grad = [&](Vec3 p) -> Vec3 {
    const double eps = 0.25 * h;
    double gx = sdf({p.x + eps, p.y, p.z}) - sdf({p.x - eps, p.y, p.z});
    double gy = sdf({p.x, p.y + eps, p.z}) - sdf({p.x, p.y - eps, p.z});
    double gz = sdf({p.x, p.y, p.z + eps}) - sdf({p.x, p.y, p.z - eps});
    return normalize(Vec3{gx, gy, gz}, {0, 1, 0});
  };

  auto crossing = [&](Vec3 a, double va, Vec3 b, double vb) -> Vec3 {
    double t = (va == vb) ? 0.5 : std::clamp(va / (va - vb), 0.0, 1.0);
    Vec3 mid = a + (b - a) * t;
    if ((sdf(a) < 0.0) != (sdf(b) < 0.0)) {
      Vec3 lo_p = a, hi_p = b;
      double flo = va, fhi = vb;
      for (int iter = 0; iter < 6; ++iter) {
        double fm = sdf(mid);
        if ((flo < 0) == (fm < 0)) {
          lo_p = mid;
          flo = fm;
        } else {
          hi_p = mid;
          fhi = fm;
        }
        double s = (flo == fhi) ? 0.5 : std::clamp(flo / (flo - fhi), 0.0, 1.0);
        mid = lo_p + (hi_p - lo_p) * s;
      }
    }
    return mid;
  };

  const int cx_n = nx - 1, cy_n = ny - 1, cz_n = nz - 1;
  auto c_idx = [cx_n, cy_n](int x, int y, int z) -> size_t {
    return (size_t(z) * size_t(cy_n) + size_t(y)) * size_t(cx_n) + size_t(x);
  };

  static const int kCorner[8][3] = {
      {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0},
      {0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1}};
  static const int kEdges[12][2] = {
      {0, 1}, {2, 3}, {4, 5}, {6, 7},
      {0, 2}, {1, 3}, {4, 6}, {5, 7},
      {0, 4}, {1, 5}, {2, 6}, {3, 7}};

  Mesh out;
  out.name = name;
  out.material = material;
  std::vector<uint32_t> cell_vert(size_t(cx_n) * size_t(cy_n) * size_t(cz_n), UINT32_MAX);

  std::vector<Vec3> e_pts, e_norms;
  for (int z = 0; z < cz_n; ++z) {
    for (int y = 0; y < cy_n; ++y) {
      for (int x = 0; x < cx_n; ++x) {
        double cv[8];
        int mask = 0;
        for (int c = 0; c < 8; ++c) {
          cv[c] = val[idx(x + kCorner[c][0], y + kCorner[c][1], z + kCorner[c][2])];
          if (cv[c] < 0.0) mask |= (1 << c);
        }
        if (mask == 0 || mask == 255) continue;

        e_pts.clear();
        e_norms.clear();
        for (const auto& e : kEdges) {
          if (((mask >> e[0]) & 1) != ((mask >> e[1]) & 1)) {
            Vec3 pa = grid_pos(x + kCorner[e[0]][0], y + kCorner[e[0]][1], z + kCorner[e[0]][2]);
            Vec3 pb = grid_pos(x + kCorner[e[1]][0], y + kCorner[e[1]][1], z + kCorner[e[1]][2]);
            Vec3 p_cross = crossing(pa, cv[e[0]], pb, cv[e[1]]);
            e_pts.push_back(p_cross);
            e_norms.push_back(grad(p_cross));
          }
        }
        Vec3 cell_lo = grid_pos(x, y, z);
        Vec3 cell_hi = grid_pos(x + 1, y + 1, z + 1);
        Vec3 v = solve_qef(e_pts, e_norms, cell_lo, cell_hi);
        uint32_t vi = uint32_t(out.V.size());
        cell_vert[c_idx(x, y, z)] = vi;
        out.V.push_back(v);
        out.N.push_back(grad(v));
        out.UV.push_back({v.x, v.y});
      }
    }
  }

  auto emit_quad = [&](uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3, bool flip) {
    if (flip) {
      out.F.push_back({v0, v2, v1});
      out.F.push_back({v0, v3, v2});
    } else {
      out.F.push_back({v0, v1, v2});
      out.F.push_back({v0, v2, v3});
    }
  };

  // X-aligned interior edges: (x, y, z) -> (x + 1, y, z), shared by 4 cells in YZ.
  for (int z = 1; z < cz_n; ++z)
    for (int y = 1; y < cy_n; ++y)
      for (int x = 0; x < cx_n; ++x) {
        bool s0 = val[idx(x, y, z)] < 0.0, s1 = val[idx(x + 1, y, z)] < 0.0;
        if (s0 == s1) continue;
        uint32_t v0 = cell_vert[c_idx(x, y - 1, z - 1)];
        uint32_t v1 = cell_vert[c_idx(x, y, z - 1)];
        uint32_t v2 = cell_vert[c_idx(x, y, z)];
        uint32_t v3 = cell_vert[c_idx(x, y - 1, z)];
        if (v0 != UINT32_MAX && v1 != UINT32_MAX && v2 != UINT32_MAX && v3 != UINT32_MAX)
          emit_quad(v0, v1, v2, v3, !s0);
      }

  // Y-aligned interior edges: (x, y, z) -> (x, y + 1, z), shared by 4 cells in ZX.
  for (int z = 1; z < cz_n; ++z)
    for (int y = 0; y < cy_n; ++y)
      for (int x = 1; x < cx_n; ++x) {
        bool s0 = val[idx(x, y, z)] < 0.0, s1 = val[idx(x, y + 1, z)] < 0.0;
        if (s0 == s1) continue;
        uint32_t v0 = cell_vert[c_idx(x - 1, y, z - 1)];
        uint32_t v1 = cell_vert[c_idx(x - 1, y, z)];
        uint32_t v2 = cell_vert[c_idx(x, y, z)];
        uint32_t v3 = cell_vert[c_idx(x, y, z - 1)];
        if (v0 != UINT32_MAX && v1 != UINT32_MAX && v2 != UINT32_MAX && v3 != UINT32_MAX)
          emit_quad(v0, v1, v2, v3, !s0);
      }

  // Z-aligned interior edges: (x, y, z) -> (x, y, z + 1), shared by 4 cells in XY.
  for (int z = 0; z < cz_n; ++z)
    for (int y = 1; y < cy_n; ++y)
      for (int x = 1; x < cx_n; ++x) {
        bool s0 = val[idx(x, y, z)] < 0.0, s1 = val[idx(x, y, z + 1)] < 0.0;
        if (s0 == s1) continue;
        uint32_t v0 = cell_vert[c_idx(x - 1, y - 1, z)];
        uint32_t v1 = cell_vert[c_idx(x, y - 1, z)];
        uint32_t v2 = cell_vert[c_idx(x, y, z)];
        uint32_t v3 = cell_vert[c_idx(x - 1, y, z)];
        if (v0 != UINT32_MAX && v1 != UINT32_MAX && v2 != UINT32_MAX && v3 != UINT32_MAX)
          emit_quad(v0, v1, v2, v3, !s0);
      }

  compute_tangents(out);
  return out;
}

CsgResult boolean_dual_contour(BoolOp op, const std::vector<Mesh>& operands, double resolution) {
  if (operands.empty()) return {};
  Bounds all;
  std::vector<MeshField> fields;
  fields.reserve(operands.size());
  for (const Mesh& m : operands) {
    if (m.F.empty()) continue;
    Bounds b = bounds(m);
    all.lo = {std::min(all.lo.x, b.lo.x), std::min(all.lo.y, b.lo.y), std::min(all.lo.z, b.lo.z)};
    all.hi = {std::max(all.hi.x, b.hi.x), std::max(all.hi.y, b.hi.y), std::max(all.hi.z, b.hi.z)};
    fields.emplace_back(welded(m));
  }
  if (fields.empty()) return {};

  Vec3 span = all.hi - all.lo;
  double max_dim = std::max({span.x, span.y, span.z, 1e-4});
  double h = (resolution > 0.0) ? resolution : (max_dim / 48.0);
  Vec3 margin{2.37191 * h, 2.41837 * h, 2.29173 * h};
  Vec3 lo = all.lo - margin, hi = all.hi + margin;

  Sdf combined_sdf = [&](const Vec3& p) -> double {
    double d = fields[0](p);
    for (size_t i = 1; i < fields.size(); ++i) {
      double di = fields[i](p);
      switch (op) {
        case BoolOp::unite: d = std::min(d, di); break;
        case BoolOp::subtract: d = std::max(d, -di); break;
        case BoolOp::intersect: d = std::max(d, di); break;
      }
    }
    return d;
  };

  CsgResult r;
  r.mesh = dual_contour_sdf(combined_sdf, lo, hi, h, operands[0].name, operands[0].material);
  r.source.resize(r.mesh.F.size(), 0);
  for (size_t f = 0; f < r.mesh.F.size(); ++f) {
    const Tri& t = r.mesh.F[f];
    Vec3 c = (r.mesh.V[t[0]] + r.mesh.V[t[1]] + r.mesh.V[t[2]]) / 3.0;
    int best_src = 0;
    double best_d = 1e30;
    for (size_t i = 0; i < fields.size(); ++i) {
      double ad = std::fabs(fields[i](c));
      if (ad < best_d) {
        best_d = ad;
        best_src = int(i);
      }
    }
    r.source[f] = best_src;
  }
  return r;
}

}  // namespace b2m::cad
