// Polylines and rotation-minimizing frames.
#pragma once
#include <functional>
#include <vector>

#include "b2m/cad/vec.hpp"

namespace b2m::cad {

struct Curve {
  std::vector<Vec3> P;
};

Curve line(Vec3 a, Vec3 b, int n);
Curve cubic_bezier(Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3, int n);
double arc_length(const Curve& c);
std::vector<double> arc_params(const Curve& c);  // cumulative arc length normalized to [0, 1]
Curve resample(const Curve& c, int n);             // n points evenly spaced in arc length

struct CurveFrames {
  std::vector<Vec3> T, N, B;  // tangent, normal, binormal; B = T x N
};

// Rates for grow_curve, functions of s in [0, 1], per metre.
struct Growth {
  std::function<double(double)> k1;     // T turns towards N
  std::function<double(double)> k2;     // T turns towards B
  std::function<double(double)> twist;  // the frame rotates about T (N towards B)
};

// Grows a curve of `length` from `origin` by integrating a moving frame (T, N, B = T x N); T starts as
// `tangent`, N as `normal` made orthogonal to it. Rates are sampled at each step's midpoint and integrated
// exactly for that step, so constant rates give exact circles and helices. Returns n points.
// k1 alone bends in a plane, k1 with twist makes a helix (curvature k1, torsion twist).
Curve grow_curve(Vec3 origin, Vec3 tangent, Vec3 normal, double length, int n, const Growth& g);

// Rotation-minimizing frames by the double reflection method (Wang, Juttler, Zheng, Liu 2008).
// The first normal is `up` made orthogonal to the first tangent.
CurveFrames transport_frames(const Curve& c, Vec3 up);

}  // namespace b2m::cad
