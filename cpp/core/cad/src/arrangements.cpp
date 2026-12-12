#include "b2m/cad/arrangements.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace b2m::cad {

namespace {

constexpr double kFourPi = 4.0 * 3.14159265358979323846;

Bounds union_bounds(const Bounds& a, const Bounds& b) {
  Bounds r;
  r.lo = {std::min(a.lo.x, b.lo.x), std::min(a.lo.y, b.lo.y), std::min(a.lo.z, b.lo.z)};
  r.hi = {std::max(a.hi.x, b.hi.x), std::max(a.hi.y, b.hi.y), std::max(a.hi.z, b.hi.z)};
  return r;
}

bool boxes_overlap(const Bounds& a, const Bounds& b, double eps = 1e-7) {
  return a.lo.x <= b.hi.x + eps && b.lo.x <= a.hi.x + eps &&
         a.lo.y <= b.hi.y + eps && b.lo.y <= a.hi.y + eps &&
         a.lo.z <= b.hi.z + eps && b.lo.z <= a.hi.z + eps;
}

}  // namespace

FastWindingNumber::FastWindingNumber(const Mesh& m) {
  tris_.reserve(m.F.size());
  for (const Tri& f : m.F) {
    TriData td;
    td.a = m.V[f[0]];
    td.b = m.V[f[1]];
    td.c = m.V[f[2]];
    td.centroid = (td.a + td.b + td.c) / 3.0;
    td.area_normal = cross(td.b - td.a, td.c - td.a) * 0.5;
    td.max_radius = std::max({length(td.a - td.centroid), length(td.b - td.centroid), length(td.c - td.centroid)});
    td.box.lo = {std::min({td.a.x, td.b.x, td.c.x}), std::min({td.a.y, td.b.y, td.c.y}),
                 std::min({td.a.z, td.b.z, td.c.z})};
    td.box.hi = {std::max({td.a.x, td.b.x, td.c.x}), std::max({td.a.y, td.b.y, td.c.y}),
                 std::max({td.a.z, td.b.z, td.c.z})};
    tris_.push_back(td);
  }
  if (!tris_.empty()) {
    nodes_.reserve(tris_.size() * 2);
    build_node(0, uint32_t(tris_.size()));
  }
}

int FastWindingNumber::build_node(uint32_t start, uint32_t count) {
  int idx = int(nodes_.size());
  nodes_.emplace_back();

  Bounds box;
  Vec3 area_weighted_sum{0, 0, 0};
  double area_sum = 0.0;
  Vec3 dipole{0, 0, 0};

  for (uint32_t i = start; i < start + count; ++i) {
    box = union_bounds(box, tris_[i].box);
    double w = length(tris_[i].area_normal);
    area_weighted_sum += tris_[i].centroid * w;
    area_sum += w;
    dipole += tris_[i].area_normal;
  }

  Vec3 center = area_sum > 1e-18 ? (area_weighted_sum / area_sum) : ((box.lo + box.hi) * 0.5);
  double max_r = 0.0;
  double Q[3][3]{};
  for (uint32_t i = start; i < start + count; ++i) {
    double d = length(tris_[i].centroid - center) + tris_[i].max_radius;
    if (d > max_r) max_r = d;
    Vec3 diff = tris_[i].centroid - center;
    double d_arr[3] = {diff.x, diff.y, diff.z};
    double n_arr[3] = {tris_[i].area_normal.x, tris_[i].area_normal.y, tris_[i].area_normal.z};
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) Q[r][c] += d_arr[r] * n_arr[c];
  }

  nodes_[idx].box = box;
  nodes_[idx].center = center;
  nodes_[idx].radius = max_r;
  nodes_[idx].P = dipole;
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) nodes_[idx].Q[r][c] = Q[r][c];
  nodes_[idx].start = start;
  nodes_[idx].count = count;

  if (count <= 8) return idx;

  Vec3 extent = box.hi - box.lo;
  int axis = (extent.x >= extent.y && extent.x >= extent.z) ? 0 : (extent.y >= extent.z ? 1 : 2);
  uint32_t mid = start + count / 2;
  std::nth_element(tris_.begin() + start, tris_.begin() + mid, tris_.begin() + start + count,
                   [axis](const TriData& a, const TriData& b) {
                     double ca = axis == 0 ? a.centroid.x : (axis == 1 ? a.centroid.y : a.centroid.z);
                     double cb = axis == 0 ? b.centroid.x : (axis == 1 ? b.centroid.y : b.centroid.z);
                     return ca < cb;
                   });

  int left = build_node(start, mid - start);
  int right = build_node(mid, start + count - mid);
  nodes_[idx].left = left;
  nodes_[idx].right = right;
  return idx;
}

double FastWindingNumber::exact_solid_angle(Vec3 a, Vec3 b, Vec3 c, Vec3 p) {
  Vec3 qa = a - p, qb = b - p, qc = c - p;
  double la = length(qa), lb = length(qb), lc = length(qc);
  if (la < 1e-14 || lb < 1e-14 || lc < 1e-14) return 0.0;
  double num = dot(qa, cross(qb, qc));
  double den = la * lb * lc + dot(qa, qb) * lc + dot(qb, qc) * la + dot(qc, qa) * lb;
  return 2.0 * std::atan2(num, den);
}

double FastWindingNumber::eval_node(int node_idx, Vec3 p, double beta) const {
  const BvhNode& node = nodes_[node_idx];
  if (node.left < 0) {
    double omega = 0.0;
    for (uint32_t i = node.start; i < node.start + node.count; ++i) {
      omega += exact_solid_angle(tris_[i].a, tris_[i].b, tris_[i].c, p);
    }
    return omega / kFourPi;
  }

  Vec3 r_vec = node.center - p;
  double dist2 = length2(r_vec);
  double dist = std::sqrt(dist2);

  // Far-field multipole expansion (Barill et al. 2018, Section 3.2):
  double eff_beta = std::max(beta, 2.5);
  if (node.count > 16 && dist > eff_beta * node.radius && dist > 1e-12) {
    double inv_r = 1.0 / dist;
    double inv_r2 = inv_r * inv_r;
    double inv_r3 = inv_r2 * inv_r;
    double dipole_term = dot(node.P, r_vec) * inv_r3;
    return dipole_term / kFourPi;
  }

  return eval_node(node.left, p, beta) + eval_node(node.right, p, beta);
}

double FastWindingNumber::operator()(Vec3 p, double beta) const {
  if (nodes_.empty()) return 0.0;
  return eval_node(0, p, beta);
}

namespace {

bool seg_pierces_tri(Vec3 p0, Vec3 p1, const Vec3& a, const Vec3& b, const Vec3& c, double eps) {
  Vec3 n = cross(b - a, c - a);
  double n_len = length(n);
  if (n_len < 1e-18) return false;
  Vec3 unit_n = n / n_len;
  double d0 = dot(p0 - a, unit_n);
  double d1 = dot(p1 - a, unit_n);
  if ((d0 > eps && d1 > eps) || (d0 < -eps && d1 < -eps)) return false;

  double denom = d0 - d1;
  double t = std::fabs(denom) > 1e-18 ? std::clamp(d0 / denom, 0.0, 1.0) : 0.5;
  Vec3 x = p0 + (p1 - p0) * t;

  // Barycentric inside-triangle test with tolerance eps
  Vec3 e0 = b - a, e1 = c - b, e2 = a - c;
  if (dot(cross(e0, x - a), unit_n) < -eps * length(e0)) return false;
  if (dot(cross(e1, x - b), unit_n) < -eps * length(e1)) return false;
  if (dot(cross(e2, x - c), unit_n) < -eps * length(e2)) return false;
  return true;
}

Mesh flipped_mesh(Mesh m) {
  for (Tri& f : m.F) std::swap(f[1], f[2]);
  for (Vec3& n : m.N) n = -n;
  return m;
}

void append_mesh_with_source(CsgResult& dst, const Mesh& src, int source_idx) {
  uint32_t v_off = uint32_t(dst.mesh.V.size());
  dst.mesh.V.insert(dst.mesh.V.end(), src.V.begin(), src.V.end());
  if (!dst.mesh.N.empty() || !src.N.empty()) {
    dst.mesh.N.resize(v_off, {0, 1, 0});
    if (src.N.size() == src.V.size()) dst.mesh.N.insert(dst.mesh.N.end(), src.N.begin(), src.N.end());
    else dst.mesh.N.resize(dst.mesh.V.size(), {0, 1, 0});
  }
  if (!dst.mesh.UV.empty() || !src.UV.empty()) {
    dst.mesh.UV.resize(v_off, {0, 0});
    if (src.UV.size() == src.V.size()) dst.mesh.UV.insert(dst.mesh.UV.end(), src.UV.begin(), src.UV.end());
    else dst.mesh.UV.resize(dst.mesh.V.size(), {0, 0});
  }
  for (const Tri& f : src.F) {
    dst.mesh.F.push_back({f[0] + v_off, f[1] + v_off, f[2] + v_off});
    dst.source.push_back(source_idx);
  }
}

}  // namespace

bool FastWindingNumber::tri_tri_overlap(const TriData& t1, const TriData& t2, double eps) {
  if (!boxes_overlap(t1.box, t2.box, eps)) return false;
  if (seg_pierces_tri(t1.a, t1.b, t2.a, t2.b, t2.c, eps) ||
      seg_pierces_tri(t1.b, t1.c, t2.a, t2.b, t2.c, eps) ||
      seg_pierces_tri(t1.c, t1.a, t2.a, t2.b, t2.c, eps) ||
      seg_pierces_tri(t2.a, t2.b, t1.a, t1.b, t1.c, eps) ||
      seg_pierces_tri(t2.b, t2.c, t1.a, t1.b, t1.c, eps) ||
      seg_pierces_tri(t2.c, t2.a, t1.a, t1.b, t1.c, eps)) {
    return true;
  }
  return false;
}

bool FastWindingNumber::nodes_intersect(int idx_a, const FastWindingNumber& other, int idx_b, double eps) const {
  const BvhNode& na = nodes_[idx_a];
  const BvhNode& nb = other.nodes_[idx_b];
  if (!boxes_overlap(na.box, nb.box, eps)) return false;

  if (na.left < 0 && nb.left < 0) {
    for (uint32_t i = na.start; i < na.start + na.count; ++i) {
      for (uint32_t j = nb.start; j < nb.start + nb.count; ++j) {
        if (tri_tri_overlap(tris_[i], other.tris_[j], eps)) return true;
      }
    }
    return false;
  }

  if (na.left >= 0 && (nb.left < 0 || na.radius >= nb.radius)) {
    return nodes_intersect(na.left, other, idx_b, eps) || nodes_intersect(na.right, other, idx_b, eps);
  }
  return nodes_intersect(idx_a, other, nb.left, eps) || nodes_intersect(idx_a, other, nb.right, eps);
}

bool FastWindingNumber::surfaces_intersect(const FastWindingNumber& other, double eps) const {
  if (nodes_.empty() || other.nodes_.empty()) return false;
  return nodes_intersect(0, other, 0, eps);
}

CsgResult boolean_arrangements(BoolOp op, const std::vector<Mesh>& operands) {
  if (operands.empty()) return {};
  if (operands.size() == 1) {
    CsgResult r;
    r.mesh = operands[0];
    r.source.assign(operands[0].F.size(), 0);
    return r;
  }

  // Use dual-BVH surface intersection detection + FastWindingNumber (Barill et al. 2018) to classify
  // surface-disjoint shells in O(log N) without constructing a global BSP tree:
  //   - Subtract: exterior disjoint cutters are discarded; strictly enclosed interior cutters become
  //     inverted void cavities; only surface-intersecting cutters enter ExactBsp.
  //   - Unite: strictly enclosed interior operands are absorbed; strictly disjoint exterior operands are
  //     appended directly after resolving surface-intersecting operands.
  if (op == BoolOp::subtract) {
    const Mesh& stock = operands[0];
    if (stock.F.empty() || stock.V.empty()) return {};
    Bounds stock_box = bounds(stock);
    FastWindingNumber stock_fwn(stock);

    std::vector<Mesh> active_operands;
    std::vector<int> active_indices;
    active_operands.push_back(stock);
    active_indices.push_back(0);

    std::vector<std::pair<Mesh, int>> interior_cavities;

    for (size_t i = 1; i < operands.size(); ++i) {
      const Mesh& cutter = operands[i];
      if (cutter.F.empty() || cutter.V.empty()) continue;
      Bounds cb = bounds(cutter);
      if (!boxes_overlap(stock_box, cb)) continue;

      FastWindingNumber cutter_fwn(cutter);
      if (!stock_fwn.surfaces_intersect(cutter_fwn)) {
        bool cutter_in_stock = stock_fwn.inside(cutter.V[0]);
        bool stock_in_cutter = cutter_fwn.inside(stock.V[0]);
        if (stock_in_cutter && !cutter_in_stock) {
          // Stock is completely swallowed by the cutter -> empty result.
          CsgResult empty;
          empty.mesh.name = stock.name;
          empty.mesh.material = stock.material;
          return empty;
        }
        if (cutter_in_stock && !stock_in_cutter) {
          // Cutter is strictly enclosed inside stock -> inverted interior cavity shell.
          interior_cavities.emplace_back(flipped_mesh(cutter), int(i));
        }
        // Otherwise strictly outside stock (e.g. inside a concavity of stock's AABB) -> no effect.
        continue;
      }

      active_operands.push_back(cutter);
      active_indices.push_back(int(i));
    }

    CsgResult r;
    if (active_operands.size() == 1) {
      r.mesh = stock;
      r.source.assign(stock.F.size(), 0);
    } else {
      r = boolean(BoolOp::subtract, active_operands, BoolMethod::ExactBsp);
      for (int& s : r.source) {
        if (s >= 0 && size_t(s) < active_indices.size()) s = active_indices[size_t(s)];
      }
    }
    for (const auto& [cav, src_idx] : interior_cavities) {
      append_mesh_with_source(r, cav, src_idx);
    }
    return r;
  }

  if (op == BoolOp::unite && operands.size() == 2 && !operands[0].V.empty() && !operands[1].V.empty()) {
    FastWindingNumber fwn0(operands[0]);
    FastWindingNumber fwn1(operands[1]);
    if (!fwn0.surfaces_intersect(fwn1)) {
      bool b_in_a = fwn0.inside(operands[1].V[0]);
      bool a_in_b = fwn1.inside(operands[0].V[0]);
      CsgResult r;
      if (b_in_a && !a_in_b) {
        r.mesh = operands[0];
        r.source.assign(operands[0].F.size(), 0);
        return r;
      }
      if (a_in_b && !b_in_a) {
        r.mesh = operands[1];
        r.mesh.name = operands[0].name;
        r.mesh.material = operands[0].material;
        r.source.assign(operands[1].F.size(), 1);
        return r;
      }
      r.mesh = operands[0];
      r.source.assign(operands[0].F.size(), 0);
      append_mesh_with_source(r, operands[1], 1);
      return r;
    }
  }

  if (op == BoolOp::intersect && operands.size() == 2 && !operands[0].V.empty() && !operands[1].V.empty()) {
    FastWindingNumber fwn0(operands[0]);
    FastWindingNumber fwn1(operands[1]);
    if (!fwn0.surfaces_intersect(fwn1)) {
      bool b_in_a = fwn0.inside(operands[1].V[0]);
      bool a_in_b = fwn1.inside(operands[0].V[0]);
      CsgResult r;
      r.mesh.name = operands[0].name;
      r.mesh.material = operands[0].material;
      if (b_in_a && !a_in_b) {
        r.mesh = operands[1];
        r.mesh.name = operands[0].name;
        r.mesh.material = operands[0].material;
        r.source.assign(operands[1].F.size(), 1);
      } else if (a_in_b && !b_in_a) {
        r.mesh = operands[0];
        r.source.assign(operands[0].F.size(), 0);
      }
      return r;
    }
  }

  return boolean(op, operands, BoolMethod::ExactBsp);
}

}  // namespace b2m::cad
