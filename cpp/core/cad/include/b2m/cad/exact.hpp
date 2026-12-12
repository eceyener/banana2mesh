// Exact predicates on integer planes, for the plane-based BSP booleans (csg.cpp).
//
// Booleans quantize their operands to an integer grid and describe every polygon by planes: a supporting plane and
// one plane per edge, so a vertex is never stored, only implied as the meeting point of three planes. Every
// decision is the exact sign of a determinant, filtered in double and settled with fixed-width integers when the
// filter cannot tell; clipping therefore never creates cracks (Bernstein and Fussell 2009, "Fast, exact, linear
// booleans"; Campen and Kobbelt 2010).
#pragma once
#include <cstdint>

#include "b2m/cad/vec.hpp"

namespace b2m::cad::exact {

// The plane a x + b y + c z + d = 0, integer coefficients. Bounds every caller keeps (planes through points of a
// grid with |coordinates| <= 2^19): |a|, |b|, |c| < 2^42 and |d| < 2^62. The positive side is where
// a x + b y + c z + d > 0; the normal is (a, b, c).
struct Plane {
  int64_t a = 0, b = 0, c = 0, d = 0;
};

inline Plane negated(const Plane& p) { return {-p.a, -p.b, -p.c, -p.d}; }

// Exact sign (-1, 0, +1) of the dot product of the normals of p and q.
int sign_dot(const Plane& p, const Plane& q);

// Exact sign of det [n_p; n_q; n_r], the 3x3 matrix of the normals as rows. Zero iff the three planes do not meet
// in a single point.
int sign_normals(const Plane& p, const Plane& q, const Plane& r);

// Side of the point where p, q and r meet relative to h: the exact sign of a x + b y + c z + d of h at that point.
// Precondition: sign_normals(p, q, r) != 0.
int side(const Plane& p, const Plane& q, const Plane& r, const Plane& h);

// The point where p, q and r meet; each coordinate is the exact rational rounded to double (a few ulps).
// Precondition: sign_normals(p, q, r) != 0.
Vec3 point(const Plane& p, const Plane& q, const Plane& r);

// True iff the meeting point of (p1, q1, r1) equals that of (p2, q2, r2) exactly.
// Precondition: both triples meet in a single point.
bool same_point(const Plane& p1, const Plane& q1, const Plane& r1, const Plane& p2, const Plane& q2, const Plane& r2);

// How many side() and sign_normals() calls the double filter settled and how many needed exact arithmetic, for
// this thread since the last reset (tests and tracing).
struct Stats {
  uint64_t filtered = 0, exact = 0;
};
Stats stats();
void reset_stats();

}  // namespace b2m::cad::exact
