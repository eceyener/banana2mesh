#include "b2m/cad/crystal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace b2m::cad {

namespace {

constexpr double kPi = 3.14159265358979323846;

struct Mat3 {
  double m[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
};

Vec3 mul(const Mat3& M, Vec3 v) {
  return {M.m[0][0] * v.x + M.m[0][1] * v.y + M.m[0][2] * v.z,
          M.m[1][0] * v.x + M.m[1][1] * v.y + M.m[1][2] * v.z,
          M.m[2][0] * v.x + M.m[2][1] * v.y + M.m[2][2] * v.z};
}

Mat3 mul(const Mat3& A, const Mat3& B) {
  Mat3 C{};
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) {
      double s = 0;
      for (int k = 0; k < 3; ++k) s += A.m[r][k] * B.m[k][c];
      C.m[r][c] = s;
    }
  return C;
}

bool same_mat(const Mat3& A, const Mat3& B) {
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      if (std::fabs(A.m[r][c] - B.m[r][c]) > 1e-6) return false;
  return true;
}

Mat3 rot_z(double deg) {
  double a = deg * (kPi / 180.0);
  double c = std::cos(a), s = std::sin(a);
  return {{{c, -s, 0}, {s, c, 0}, {0, 0, 1}}};
}

Mat3 rot_x(double deg) {
  double a = deg * (kPi / 180.0);
  double c = std::cos(a), s = std::sin(a);
  return {{{1, 0, 0}, {0, c, -s}, {0, s, c}}};
}

Mat3 rot_y(double deg) {
  double a = deg * (kPi / 180.0);
  double c = std::cos(a), s = std::sin(a);
  return {{{c, 0, s}, {0, 1, 0}, {-s, 0, c}}};
}

// Diagonal 3-fold rotation (x->y->z->x).
Mat3 rot_diag3() { return {{{0, 0, 1}, {1, 0, 0}, {0, 1, 0}}}; }

Mat3 inversion() { return {{{-1, 0, 0}, {0, -1, 0}, {0, 0, -1}}}; }
Mat3 mirror_x() { return {{{-1, 0, 0}, {0, 1, 0}, {0, 0, 1}}}; }
Mat3 mirror_y() { return {{{1, 0, 0}, {0, -1, 0}, {0, 0, 1}}}; }
Mat3 mirror_z() { return {{{1, 0, 0}, {0, 1, 0}, {0, 0, -1}}}; }

// Generates the group closure from a set of 3x3 orthogonal generator matrices.
std::vector<Mat3> generate_group(const std::vector<Mat3>& gens) {
  std::vector<Mat3> group{Mat3{}};
  for (size_t i = 0; i < group.size() && group.size() <= 96; ++i) {
    for (const Mat3& g : gens) {
      Mat3 prod = mul(group[i], g);
      bool exists = false;
      for (const Mat3& ex : group) {
        if (same_mat(ex, prod)) {
          exists = true;
          break;
        }
      }
      if (!exists) group.push_back(prod);
    }
  }
  return group;
}

std::vector<Mat3> point_group_matrices(const std::string& pg) {
  if (pg == "1") return generate_group({});
  if (pg == "-1") return generate_group({inversion()});
  if (pg == "2") return generate_group({rot_y(180)});
  if (pg == "m") return generate_group({mirror_y()});
  if (pg == "2/m") return generate_group({rot_y(180), mirror_y()});
  if (pg == "222") return generate_group({rot_z(180), rot_x(180)});
  if (pg == "mm2") return generate_group({rot_z(180), mirror_x()});
  if (pg == "mmm") return generate_group({mirror_x(), mirror_y(), mirror_z()});
  if (pg == "4") return generate_group({rot_z(90)});
  if (pg == "-4") return generate_group({mul(rot_z(90), inversion())});
  if (pg == "4/m") return generate_group({rot_z(90), mirror_z()});
  if (pg == "422") return generate_group({rot_z(90), rot_x(180)});
  if (pg == "4mm") return generate_group({rot_z(90), mirror_x()});
  if (pg == "-42m") return generate_group({mul(rot_z(90), inversion()), rot_x(180)});
  if (pg == "4/mmm") return generate_group({rot_z(90), rot_x(180), mirror_z()});
  if (pg == "3") return generate_group({rot_z(120)});
  if (pg == "-3") return generate_group({rot_z(120), inversion()});
  if (pg == "32") return generate_group({rot_z(120), rot_x(180)});
  if (pg == "3m") return generate_group({rot_z(120), mirror_x()});
  if (pg == "-3m") return generate_group({rot_z(120), rot_x(180), inversion()});
  if (pg == "6") return generate_group({rot_z(60)});
  if (pg == "-6") return generate_group({rot_z(120), mirror_z()});
  if (pg == "6/m") return generate_group({rot_z(60), mirror_z()});
  if (pg == "622") return generate_group({rot_z(60), rot_x(180)});
  if (pg == "6mm") return generate_group({rot_z(60), mirror_x()});
  if (pg == "-6m2") return generate_group({rot_z(120), mirror_z(), mirror_x()});
  if (pg == "6/mmm") return generate_group({rot_z(60), rot_x(180), mirror_z()});
  if (pg == "23") return generate_group({rot_z(180), rot_x(180), rot_diag3()});
  if (pg == "m-3" || pg == "m3") return generate_group({rot_z(180), rot_x(180), rot_diag3(), inversion()});
  if (pg == "432") return generate_group({rot_z(90), rot_x(90), rot_diag3()});
  if (pg == "-43m") return generate_group({mul(rot_z(90), inversion()), rot_diag3()});
  if (pg == "m-3m" || pg == "m3m") return generate_group({rot_z(90), rot_x(90), rot_diag3(), inversion()});
  throw std::invalid_argument("crystal_mesh: unknown crystallographic point group '" + pg + "'");
}

struct HalfSpace {
  Vec3 n;
  double d;
};

}  // namespace

Mesh crystal_mesh(const std::string& point_group, const LatticeParams& lat,
                  const std::vector<CrystalForm>& forms, const std::string& name,
                  const std::string& material) {
  if (forms.empty()) throw std::invalid_argument("crystal_mesh: forms list cannot be empty");
  auto sym_ops = point_group_matrices(point_group);

  // Build direct lattice basis vectors in Cartesian coordinates (Y is the principal crystal c-axis in Y-up coordinates).
  // Wait: in crystallography c is Z; we map crystal (x_c, y_c, z_c) -> Y-up (x, z_c, -y_c) so the principal
  // c-axis stands upright along +Y!
  double ca = std::cos(lat.alpha), cb = std::cos(lat.beta), cg = std::cos(lat.gamma);
  double sg = std::sin(lat.gamma);
  Vec3 a_vec{lat.a, 0.0, 0.0};
  Vec3 b_vec{lat.b * cg, lat.b * sg, 0.0};
  double cz_x = lat.c * cb;
  double cz_y = lat.c * (ca - cb * cg) / std::max(sg, 1e-9);
  double cz_z = std::sqrt(std::max(1e-12, lat.c * lat.c - cz_x * cz_x - cz_y * cz_y));
  Vec3 c_vec{cz_x, cz_y, cz_z};

  double vol = dot(a_vec, cross(b_vec, c_vec));
  if (std::fabs(vol) < 1e-15) throw std::invalid_argument("crystal_mesh: degenerate lattice parameters");
  Vec3 a_rec = cross(b_vec, c_vec) / vol;
  Vec3 b_rec = cross(c_vec, a_vec) / vol;
  Vec3 c_rec = cross(a_vec, b_vec) / vol;

  std::vector<HalfSpace> planes;
  for (const CrystalForm& f : forms) {
    if (f.h == 0 && f.k == 0 && f.l == 0) continue;
    if (!(f.distance > 0.0)) throw std::invalid_argument("crystal_mesh: form distance must be positive");
    Vec3 g = a_rec * double(f.h) + b_rec * double(f.k) + c_rec * double(f.l);
    Vec3 n0 = normalize(g, {0, 0, 1});
    for (const Mat3& R : sym_ops) {
      Vec3 nr = normalize(mul(R, n0), {0, 0, 1});
      // Map crystallographic Z-up (nr.x, nr.y, nr.z) to Y-up (nr.x, nr.z, nr.y).
      Vec3 n_yup = normalize(Vec3{nr.x, nr.z, nr.y}, {0, 1, 0});
      bool dup = false;
      for (HalfSpace& hp : planes) {
        if (dot(hp.n, n_yup) > 1.0 - 1e-6) {
          hp.d = std::min(hp.d, f.distance);
          dup = true;
          break;
        }
      }
      if (!dup) planes.push_back({n_yup, f.distance});
    }
  }

  // Start with a bounding cube [-M, M]^3 large enough to enclose all half-spaces, and iteratively clip its convex
  // faces against each HalfSpace (n . x <= d).
  double max_d = 0.01;
  for (const auto& hp : planes) max_d = std::max(max_d, hp.d);
  double M = max_d * 10.0;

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
      if (!any_in) continue;  // entire face clipped away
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
      // Deduplicate consecutive near-identical vertices.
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

    // Construct the new cap face on hp if >= 3 unique intersection points lie on hp.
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
        double aa = std::atan2(dot(a - center, v_ax), dot(a - center, u_ax));
        double ab = std::atan2(dot(b - center, v_ax), dot(b - center, u_ax));
        return aa < ab;
      });
      next_faces.push_back({hp.n, std::move(unique_cap)});
    }
    poly_faces = std::move(next_faces);
  }

  // Canonicalize vertices to a welded position pool so identical edge endpoints across adjacent polygon faces
  // share exact coordinates (`is_closed_solid`), while emitting crisp per-face normals.
  std::vector<Vec3> pool;
  auto canonical_pos = [&](Vec3 p) -> Vec3 {
    for (const Vec3& q : pool) {
      if (length(p - q) <= 1e-7) return q;
    }
    pool.push_back(p);
    return p;
  };

  Mesh out;
  out.name = name;
  out.material = material;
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

}  // namespace b2m::cad
