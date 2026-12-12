#include "b2m/cad/exact.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace b2m::cad::exact {

namespace {

// Fixed-width two's complement integer, 12 little-endian 32-bit limbs = 384 bits. All arithmetic is modulo 2^384,
// so a result is exact whenever its true magnitude is below 2^383. Bounds relied on (|a|,|b|,|c| < 2^42,
// |d| < 2^62): det3 of normals < 2^129, Cramer numerators < 2^150, det4 < 2^193, same_point cross products
// N1*D2 < 2^280. Everything stays far below 2^383, so nothing overflows.
constexpr int kLimbs = 12;

struct Big {
  uint32_t w[kLimbs] = {};
};

Big big_from(int64_t v) {
  Big r;
  uint64_t u = static_cast<uint64_t>(v);
  r.w[0] = static_cast<uint32_t>(u);
  r.w[1] = static_cast<uint32_t>(u >> 32);
  uint32_t ext = v < 0 ? 0xFFFFFFFFu : 0u;
  for (int i = 2; i < kLimbs; ++i) r.w[i] = ext;
  return r;
}

bool is_neg(const Big& a) { return (a.w[kLimbs - 1] >> 31) != 0; }

Big operator+(const Big& a, const Big& b) {
  Big r;
  uint64_t carry = 0;
  for (int i = 0; i < kLimbs; ++i) {
    uint64_t s = static_cast<uint64_t>(a.w[i]) + b.w[i] + carry;
    r.w[i] = static_cast<uint32_t>(s);
    carry = s >> 32;
  }
  return r;
}

Big operator-(const Big& a, const Big& b) {
  Big r;
  uint64_t borrow = 0;
  for (int i = 0; i < kLimbs; ++i) {
    uint64_t d = static_cast<uint64_t>(a.w[i]) - b.w[i] - borrow;
    r.w[i] = static_cast<uint32_t>(d);
    borrow = (d >> 32) & 1;  // an underflow leaves the upper 32 bits all ones
  }
  return r;
}

Big operator-(const Big& a) { return Big{} - a; }

// Truncated product: the low 384 bits are the same for signed and unsigned operands, so two's complement works.
Big operator*(const Big& a, const Big& b) {
  Big r;
  for (int i = 0; i < kLimbs; ++i) {
    uint64_t carry = 0;
    uint64_t ai = a.w[i];
    for (int j = 0; i + j < kLimbs; ++j) {
      uint64_t cur = static_cast<uint64_t>(r.w[i + j]) + ai * b.w[j] + carry;  // <= 2^64 - 1
      r.w[i + j] = static_cast<uint32_t>(cur);
      carry = cur >> 32;
    }
  }
  return r;
}

int big_sign(const Big& a) {
  if (is_neg(a)) return -1;
  for (int i = 0; i < kLimbs; ++i)
    if (a.w[i] != 0) return 1;
  return 0;
}

// Top 64 significant bits, then scaled: relative error below 2^-52 (one rounding of a 64-bit value).
double big_to_double(Big v) {
  bool neg = is_neg(v);
  if (neg) v = -v;
  int top_limb = kLimbs - 1;
  while (top_limb >= 0 && v.w[top_limb] == 0) --top_limb;
  if (top_limb < 0) return 0.0;
  int len = top_limb * 32 + 32;
  for (uint32_t t = v.w[top_limb]; (t & 0x80000000u) == 0; t <<= 1) --len;
  int shift = std::max(0, len - 64);
  uint64_t top = 0;
  for (int b = len - 1; b >= shift; --b) top = (top << 1) | ((v.w[b >> 5] >> (b & 31)) & 1u);
  double r = std::ldexp(static_cast<double>(top), shift);
  return neg ? -r : r;
}

// Determinants share the expansion shape: 3x3 by the rule of Sarrus, 4x4 by Laplace over the 2x2 minors of the
// first two rows against the complementary minors of the last two.
Big det3_big(const Big m[3][3]) {
  return m[0][0] * m[1][1] * m[2][2] + m[0][1] * m[1][2] * m[2][0] + m[0][2] * m[1][0] * m[2][1] -
         m[0][2] * m[1][1] * m[2][0] - m[0][0] * m[1][2] * m[2][1] - m[0][1] * m[1][0] * m[2][2];
}

// Column pairs of the six 2x2 minors; the complement of pair k is pair 5 - k. Laplace signs for rows 1,2.
constexpr int kCi[6] = {0, 0, 0, 1, 1, 2};
constexpr int kCj[6] = {1, 2, 3, 2, 3, 3};
constexpr int kSg[6] = {1, -1, 1, 1, -1, 1};

Big det4_big(const Big m[4][4]) {
  Big r;
  for (int k = 0; k < 6; ++k) {
    int c = 5 - k;
    Big top = m[0][kCi[k]] * m[1][kCj[k]] - m[0][kCj[k]] * m[1][kCi[k]];
    Big bot = m[2][kCi[c]] * m[3][kCj[c]] - m[2][kCj[c]] * m[3][kCi[c]];
    Big t = top * bot;
    r = kSg[k] > 0 ? r + t : r - t;
  }
  return r;
}

// Double evaluation with the "permanent": the same expansion with every term taken in absolute value.
double det3_dbl(const double m[3][3], double& perm) {
  double t[6] = {m[0][0] * m[1][1] * m[2][2], m[0][1] * m[1][2] * m[2][0], m[0][2] * m[1][0] * m[2][1],
                 m[0][2] * m[1][1] * m[2][0], m[0][0] * m[1][2] * m[2][1], m[0][1] * m[1][0] * m[2][2]};
  perm = 0;
  for (double x : t) perm += std::fabs(x);
  return t[0] + t[1] + t[2] - t[3] - t[4] - t[5];
}

double det4_dbl(const double m[4][4], double& perm) {
  double det = 0;
  perm = 0;
  for (int k = 0; k < 6; ++k) {
    int c = 5 - k;
    double x1 = m[0][kCi[k]] * m[1][kCj[k]], x2 = m[0][kCj[k]] * m[1][kCi[k]];
    double y1 = m[2][kCi[c]] * m[3][kCj[c]], y2 = m[2][kCj[c]] * m[3][kCi[c]];
    det += kSg[k] * ((x1 - x2) * (y1 - y2));
    perm += (std::fabs(x1) + std::fabs(x2)) * (std::fabs(y1) + std::fabs(y2));
  }
  return det;
}

// Safe relative margin of the filter; the true forward error is below ~30 * 2^-53 of the permanent.
constexpr double kFilter = 1e-12;

struct Sg {
  int s;
  bool exact;
};

int dsign(double x) { return x > 0 ? 1 : (x < 0 ? -1 : 0); }

Sg det3_sign(const Plane& p, const Plane& q, const Plane& r) {
  double m[3][3] = {{double(p.a), double(p.b), double(p.c)},
                    {double(q.a), double(q.b), double(q.c)},
                    {double(r.a), double(r.b), double(r.c)}};
  double perm;
  double det = det3_dbl(m, perm);
  if (perm == 0.0) return {0, false};  // every term is exactly zero
  if (std::fabs(det) > kFilter * perm) return {dsign(det), false};
  Big b[3][3];
  const Plane* rows[3] = {&p, &q, &r};
  for (int i = 0; i < 3; ++i) {
    b[i][0] = big_from(rows[i]->a);
    b[i][1] = big_from(rows[i]->b);
    b[i][2] = big_from(rows[i]->c);
  }
  return {big_sign(det3_big(b)), true};
}

Sg det4_sign(const Plane& p, const Plane& q, const Plane& r, const Plane& h) {
  const Plane* rows[4] = {&p, &q, &r, &h};
  double m[4][4];
  for (int i = 0; i < 4; ++i) {
    m[i][0] = double(rows[i]->a);
    m[i][1] = double(rows[i]->b);
    m[i][2] = double(rows[i]->c);
    m[i][3] = double(rows[i]->d);
  }
  double perm;
  double det = det4_dbl(m, perm);
  if (perm == 0.0) return {0, false};
  if (std::fabs(det) > kFilter * perm) return {dsign(det), false};
  Big b[4][4];
  for (int i = 0; i < 4; ++i) {
    b[i][0] = big_from(rows[i]->a);
    b[i][1] = big_from(rows[i]->b);
    b[i][2] = big_from(rows[i]->c);
    b[i][3] = big_from(rows[i]->d);
  }
  return {big_sign(det4_big(b)), true};
}

// Cramer's rule for [n_p; n_q; n_r] x = -(d_p, d_q, d_r): exact numerators and denominator.
void cramer(const Plane& p, const Plane& q, const Plane& r, Big num[3], Big& den) {
  const Plane* rows[3] = {&p, &q, &r};
  Big m[3][3];
  Big e[3];
  for (int i = 0; i < 3; ++i) {
    m[i][0] = big_from(rows[i]->a);
    m[i][1] = big_from(rows[i]->b);
    m[i][2] = big_from(rows[i]->c);
    e[i] = -big_from(rows[i]->d);
  }
  den = det3_big(m);
  for (int col = 0; col < 3; ++col) {
    Big t[3][3];
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) t[i][j] = (j == col) ? e[i] : m[i][j];
    num[col] = det3_big(t);
  }
}

thread_local Stats g_stats;

void count(bool exact) {
  if (exact)
    ++g_stats.exact;
  else
    ++g_stats.filtered;
}

}  // namespace

int sign_dot(const Plane& p, const Plane& q) {
  // Each product reaches 2^84, so the sum needs more than 64 bits.
  Big s = big_from(p.a) * big_from(q.a) + big_from(p.b) * big_from(q.b) + big_from(p.c) * big_from(q.c);
  return big_sign(s);
}

int sign_normals(const Plane& p, const Plane& q, const Plane& r) {
  Sg s = det3_sign(p, q, r);
  count(s.exact);
  return s.s;
}

int side(const Plane& p, const Plane& q, const Plane& r, const Plane& h) {
  Sg d4 = det4_sign(p, q, r, h);
  Sg d3 = det3_sign(p, q, r);
  count(d4.exact || d3.exact);
  return d4.s * d3.s;
}

Vec3 point(const Plane& p, const Plane& q, const Plane& r) {
  Big num[3], den;
  cramer(p, q, r, num, den);
  double d = big_to_double(den);
  return {big_to_double(num[0]) / d, big_to_double(num[1]) / d, big_to_double(num[2]) / d};
}

bool same_point(const Plane& p1, const Plane& q1, const Plane& r1, const Plane& p2, const Plane& q2,
                const Plane& r2) {
  Big n1[3], d1, n2[3], d2;
  cramer(p1, q1, r1, n1, d1);
  cramer(p2, q2, r2, n2, d2);
  for (int i = 0; i < 3; ++i)
    if (big_sign(n1[i] * d2 - n2[i] * d1) != 0) return false;  // N1/D1 == N2/D2 for any signs of D
  return true;
}

Stats stats() { return g_stats; }
void reset_stats() { g_stats = Stats{}; }

}  // namespace b2m::cad::exact
