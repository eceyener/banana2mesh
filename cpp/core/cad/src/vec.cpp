#include "b2m/cad/vec.hpp"

namespace b2m::cad {

Frame Frame::from_forward_up(Vec3 origin, Vec3 forward, Vec3 up) {
  Frame f;
  f.o = origin;
  f.y = normalize(forward, {0, 1, 0});
  Vec3 z = up - f.y * dot(up, f.y);
  if (length(z) < 1e-12) {  // up parallel to forward: any perpendicular will do
    Vec3 a = std::fabs(f.y.x) < 0.9 ? Vec3{1, 0, 0} : Vec3{0, 0, 1};
    z = a - f.y * dot(a, f.y);
  }
  f.z = normalize(z);
  f.x = cross(f.y, f.z);
  return f;
}

Frame Frame::inverse() const {
  Frame r;
  r.x = {x.x, y.x, z.x};
  r.y = {x.y, y.y, z.y};
  r.z = {x.z, y.z, z.z};
  r.o = -r.dir(o);
  return r;
}

Frame operator*(const Frame& a, const Frame& b) {
  Frame r;
  r.o = a.point(b.o);
  r.x = a.dir(b.x);
  r.y = a.dir(b.y);
  r.z = a.dir(b.z);
  return r;
}

}  // namespace b2m::cad
