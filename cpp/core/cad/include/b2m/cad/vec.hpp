// Vectors and rigid frames. Metres, right-handed, +Y up, +Z front.
#pragma once
#include <cmath>

namespace b2m::cad {

struct Vec2 {
  double x = 0, y = 0;
};
struct Vec3 {
  double x = 0, y = 0, z = 0;
};

inline Vec2 operator+(Vec2 a, Vec2 b) { return {a.x + b.x, a.y + b.y}; }
inline Vec2 operator-(Vec2 a, Vec2 b) { return {a.x - b.x, a.y - b.y}; }
inline Vec2 operator*(Vec2 a, double s) { return {a.x * s, a.y * s}; }
inline Vec2 operator*(double s, Vec2 a) { return a * s; }
inline double cross(Vec2 a, Vec2 b) { return a.x * b.y - a.y * b.x; }
inline double length(Vec2 a) { return std::sqrt(a.x * a.x + a.y * a.y); }

inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator-(Vec3 a) { return {-a.x, -a.y, -a.z}; }
inline Vec3 operator*(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline Vec3 operator*(double s, Vec3 a) { return a * s; }
inline Vec3 operator/(Vec3 a, double s) { return a * (1.0 / s); }
inline Vec3 operator*(Vec3 a, Vec3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }  // component-wise
inline Vec3& operator+=(Vec3& a, Vec3 b) { return a = a + b; }
inline Vec3& operator-=(Vec3& a, Vec3 b) { return a = a - b; }
inline Vec3& operator*=(Vec3& a, double s) { return a = a * s; }
inline double dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline double length2(Vec3 a) { return dot(a, a); }
inline double length(Vec3 a) { return std::sqrt(dot(a, a)); }
// Unit vector, or `fallback` for a (near) zero vector.
inline Vec3 normalize(Vec3 a, Vec3 fallback = {0, 0, 1}) {
  double l = length(a);
  return l > 1e-300 ? a / l : fallback;
}
inline Vec3 lerp(Vec3 a, Vec3 b, double t) { return a + (b - a) * t; }

// Rigid frame: origin and a right-handed orthonormal basis. As a transform it maps local to world.
struct Frame {
  Vec3 o{}, x{1, 0, 0}, y{0, 1, 0}, z{0, 0, 1};

  // Local +Y along `forward`, local +Z along `up` made orthogonal to it (Gram-Schmidt).
  static Frame from_forward_up(Vec3 origin, Vec3 forward, Vec3 up);

  static Frame translation(Vec3 t) {
    Frame f;
    f.o = t;
    return f;
  }

  static Frame rotation(Vec3 axis, double angle_rad) {
    Vec3 k = normalize(axis, {0, 1, 0});
    double c = std::cos(angle_rad), s = std::sin(angle_rad), omc = 1.0 - c;
    auto rot = [&](Vec3 v) -> Vec3 { return v * c + cross(k, v) * s + k * (dot(k, v) * omc); };
    Frame f;
    f.x = rot({1, 0, 0});
    f.y = rot({0, 1, 0});
    f.z = rot({0, 0, 1});
    return f;
  }

  static Frame from_Origin_Z_Y(Vec3 origin, Vec3 z_dir, Vec3 y_hint) {
    Frame f;
    f.o = origin;
    f.z = normalize(z_dir, {0, 0, 1});
    Vec3 yh = y_hint - f.z * dot(y_hint, f.z);
    if (length2(yh) < 1e-12) {
      yh = (std::fabs(f.z.y) < 0.9) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
      yh = yh - f.z * dot(yh, f.z);
    }
    f.y = normalize(yh, {0, 1, 0});
    f.x = normalize(cross(f.y, f.z), {1, 0, 0});
    return f;
  }

  Vec3 point(Vec3 p) const { return o + x * p.x + y * p.y + z * p.z; }
  Vec3 dir(Vec3 d) const { return x * d.x + y * d.y + z * d.z; }
  Vec3 to_local(Vec3 p) const {
    Vec3 q = p - o;
    return {dot(q, x), dot(q, y), dot(q, z)};
  }
  Frame inverse() const;
};

// (a * b).point(p) == a.point(b.point(p))
Frame operator*(const Frame& a, const Frame& b);

}  // namespace b2m::cad
