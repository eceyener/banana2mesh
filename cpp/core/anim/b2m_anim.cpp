// ============================================================================
// Banana2Mesh Skeletal Animation, IK, SQUAD & Motion Processing Engine (C++20)
// Zero external dependencies. Double-precision internal math. MIT License.
// ============================================================================
#include "b2m_anim.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace b2m::anim {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kRadToDeg = 180.0 / kPi;
constexpr double kDegToRad = kPi / 180.0;

// ----------------------------------------------------------------------------
// Double-Precision 3D Vector, Quaternion (x, y, z, w) & Rigid Transform Math
// ----------------------------------------------------------------------------

struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

inline Vec3 operator+(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator-(const Vec3& a) { return {-a.x, -a.y, -a.z}; }
inline Vec3 operator*(const Vec3& a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline Vec3 operator*(double s, const Vec3& a) { return {a.x * s, a.y * s, a.z * s}; }

inline double dot(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

inline double lengthSq(const Vec3& a) { return dot(a, a); }
inline double length(const Vec3& a) { return std::sqrt(lengthSq(a)); }

inline Vec3 safeUnit(const Vec3& v, const Vec3& fallback = {0.0, 1.0, 0.0}) {
    const double l2 = lengthSq(v);
    if (l2 > 1e-20 && std::isfinite(l2)) {
        const double inv = 1.0 / std::sqrt(l2);
        return {v.x * inv, v.y * inv, v.z * inv};
    }
    const double f2 = lengthSq(fallback);
    if (f2 > 1e-20) {
        const double inv = 1.0 / std::sqrt(f2);
        return {fallback.x * inv, fallback.y * inv, fallback.z * inv};
    }
    return {0.0, 1.0, 0.0};
}

inline Vec3 lerpVec3(const Vec3& a, const Vec3& b, double t) {
    return {
        a.x + (b.x - a.x) * t,
        a.y + (b.y - a.y) * t,
        a.z + (b.z - a.z) * t
    };
}

inline Vec3 loadVec3(const float* p) {
    return {static_cast<double>(p[0]), static_cast<double>(p[1]), static_cast<double>(p[2])};
}

inline void storeVec3(float* dst, const Vec3& v) {
    dst[0] = static_cast<float>(v.x);
    dst[1] = static_cast<float>(v.y);
    dst[2] = static_cast<float>(v.z);
}

// Unit quaternion in glTF 2.0 (x, y, z, w) convention.
struct Quat {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double w = 1.0;
};

inline Quat operator+(const Quat& a, const Quat& b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
}
inline Quat operator-(const Quat& a) {
    return {-a.x, -a.y, -a.z, -a.w};
}
inline Quat operator*(const Quat& a, double s) {
    return {a.x * s, a.y * s, a.z * s, a.w * s};
}

inline double quatDot(const Quat& a, const Quat& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

inline Quat quatNormalize(const Quat& q) {
    const double l2 = quatDot(q, q);
    if (l2 > 1e-24 && std::isfinite(l2)) {
        const double inv = 1.0 / std::sqrt(l2);
        return {q.x * inv, q.y * inv, q.z * inv, q.w * inv};
    }
    return {0.0, 0.0, 0.0, 1.0};
}

inline Quat quatConj(const Quat& q) {
    return {-q.x, -q.y, -q.z, q.w};
}

inline Quat quatMul(const Quat& a, const Quat& b) {
    return {
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    };
}

inline Quat loadQuat(const float* p) {
    return quatNormalize({
        static_cast<double>(p[0]),
        static_cast<double>(p[1]),
        static_cast<double>(p[2]),
        static_cast<double>(p[3])
    });
}

inline void storeQuat(float* dst, const Quat& q) {
    dst[0] = static_cast<float>(q.x);
    dst[1] = static_cast<float>(q.y);
    dst[2] = static_cast<float>(q.z);
    dst[3] = static_cast<float>(q.w);
}

// Shortest-arc quaternion logarithm: returns half-angle tangent vector (theta * axis),
// where theta in [0, pi/2] and exp(log(q)) = +/-q.
inline Vec3 quatLog(const Quat& q_in) {
    Quat q = quatNormalize(q_in);
    if (q.w < 0.0) {
        q = -q;
    }
    const double sin_t = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z);
    if (sin_t < 1e-10) {
        return {q.x, q.y, q.z};
    }
    const double theta = std::atan2(sin_t, std::clamp(q.w, -1.0, 1.0));
    const double scale = theta / sin_t;
    return {q.x * scale, q.y * scale, q.z * scale};
}

// Quaternion exponential map from half-angle tangent vector (theta * axis) to unit quaternion.
inline Quat quatExp(const Vec3& v) {
    const double theta = length(v);
    if (theta < 1e-8) {
        const double t2 = theta * theta;
        const double s = 1.0 - t2 / 6.0;
        const double c = 1.0 - 0.5 * t2;
        return quatNormalize({v.x * s, v.y * s, v.z * s, c});
    }
    const double s = std::sin(theta) / theta;
    const double c = std::cos(theta);
    return quatNormalize({v.x * s, v.y * s, v.z * s, c});
}

inline Quat quatFromAxisAngle(const Vec3& axis, double angle_rad) {
    const double half = 0.5 * angle_rad;
    const Vec3 u = safeUnit(axis, {0.0, 1.0, 0.0});
    const double s = std::sin(half);
    const double c = std::cos(half);
    return quatNormalize({u.x * s, u.y * s, u.z * s, c});
}

inline Quat quatFromTwoVectors(const Vec3& from_in, const Vec3& to_in) {
    const Vec3 u = safeUnit(from_in, {0.0, 0.0, 1.0});
    const Vec3 v = safeUnit(to_in, {0.0, 0.0, 1.0});
    const double d = std::clamp(dot(u, v), -1.0, 1.0);
    if (d >= 1.0 - 1e-10) {
        return {0.0, 0.0, 0.0, 1.0};
    }
    if (d <= -1.0 + 1e-7) {
        const Vec3 ref = (std::abs(u.x) < 0.9) ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
        const Vec3 axis = safeUnit(cross(ref, u), {0.0, 1.0, 0.0});
        return {axis.x, axis.y, axis.z, 0.0};
    }
    const Vec3 c = cross(u, v);
    const double w = 1.0 + d;
    return quatNormalize({c.x, c.y, c.z, w});
}

// Shortest-arc SLERP between unit quaternions.
inline Quat quatSlerp(const Quat& a_in, const Quat& b_in, double t) {
    const Quat a = quatNormalize(a_in);
    Quat b = quatNormalize(b_in);
    double d = quatDot(a, b);
    if (d < 0.0) {
        b = -b;
        d = -d;
    }
    const double u = std::clamp(t, 0.0, 1.0);
    if (d > 0.999995) {
        return quatNormalize({
            a.x + (b.x - a.x) * u,
            a.y + (b.y - a.y) * u,
            a.z + (b.z - a.z) * u,
            a.w + (b.w - a.w) * u
        });
    }
    const double theta0 = std::acos(std::clamp(d, -1.0, 1.0));
    const double inv_sin0 = 1.0 / std::sin(theta0);
    const double s0 = std::sin((1.0 - u) * theta0) * inv_sin0;
    const double s1 = std::sin(u * theta0) * inv_sin0;
    return quatNormalize({
        s0 * a.x + s1 * b.x,
        s0 * a.y + s1 * b.y,
        s0 * a.z + s1 * b.z,
        s0 * a.w + s1 * b.w
    });
}

inline double quatAngleDeg(const Quat& a_in, const Quat& b_in) {
    const Quat a = quatNormalize(a_in);
    const Quat b = quatNormalize(b_in);
    const double d = std::clamp(std::abs(quatDot(a, b)), 0.0, 1.0);
    return 2.0 * std::acos(d) * kRadToDeg;
}

// Row-major 3x3 matrix
struct Mat3 {
    std::array<double, 9> m{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};

    double& operator()(int r, int c) { return m[static_cast<size_t>(r * 3 + c)]; }
    double operator()(int r, int c) const { return m[static_cast<size_t>(r * 3 + c)]; }
};

inline Mat3 mat3Identity() { return Mat3{}; }

inline Mat3 mat3FromColumns(const Vec3& c0, const Vec3& c1, const Vec3& c2) {
    Mat3 M;
    M.m = {
        c0.x, c1.x, c2.x,
        c0.y, c1.y, c2.y,
        c0.z, c1.z, c2.z
    };
    return M;
}

inline Mat3 mat3Transpose(const Mat3& A) {
    Mat3 T;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            T(r, c) = A(c, r);
        }
    }
    return T;
}

inline Mat3 mat3Mul(const Mat3& A, const Mat3& B) {
    Mat3 C;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            C(r, c) = A(r, 0) * B(0, c) + A(r, 1) * B(1, c) + A(r, 2) * B(2, c);
        }
    }
    return C;
}

inline Vec3 mat3MulVec(const Mat3& A, const Vec3& v) {
    return {
        A(0, 0) * v.x + A(0, 1) * v.y + A(0, 2) * v.z,
        A(1, 0) * v.x + A(1, 1) * v.y + A(1, 2) * v.z,
        A(2, 0) * v.x + A(2, 1) * v.y + A(2, 2) * v.z
    };
}

inline Vec3 mat3MulTransposeVec(const Mat3& A, const Vec3& v) {
    return {
        A(0, 0) * v.x + A(1, 0) * v.y + A(2, 0) * v.z,
        A(0, 1) * v.x + A(1, 1) * v.y + A(2, 1) * v.z,
        A(0, 2) * v.x + A(1, 2) * v.y + A(2, 2) * v.z
    };
}

inline Mat3 quatToMat3(const Quat& q_in) {
    const Quat q = quatNormalize(q_in);
    const double x = q.x, y = q.y, z = q.z, w = q.w;
    Mat3 M;
    M(0, 0) = 1.0 - 2.0 * (y * y + z * z);
    M(0, 1) = 2.0 * (x * y - z * w);
    M(0, 2) = 2.0 * (x * z + y * w);
    M(1, 0) = 2.0 * (x * y + z * w);
    M(1, 1) = 1.0 - 2.0 * (x * x + z * z);
    M(1, 2) = 2.0 * (y * z - x * w);
    M(2, 0) = 2.0 * (x * z - y * w);
    M(2, 1) = 2.0 * (y * z + x * w);
    M(2, 2) = 1.0 - 2.0 * (x * x + y * y);
    return M;
}

// Shepperd's method for numerically stable 3x3 rotation matrix -> unit (x, y, z, w) quaternion.
inline Quat mat3ToQuat(const Mat3& M) {
    const double m00 = M(0, 0), m01 = M(0, 1), m02 = M(0, 2);
    const double m10 = M(1, 0), m11 = M(1, 1), m12 = M(1, 2);
    const double m20 = M(2, 0), m21 = M(2, 1), m22 = M(2, 2);

    const double tr = m00 + m11 + m22;
    Quat q;
    if (tr > 0.0) {
        const double s = 2.0 * std::sqrt(std::max(tr + 1.0, 1e-16));
        q.w = 0.25 * s;
        q.x = (m21 - m12) / s;
        q.y = (m02 - m20) / s;
        q.z = (m10 - m01) / s;
    } else if (m00 >= m11 && m00 >= m22) {
        const double s = 2.0 * std::sqrt(std::max(1.0 + m00 - m11 - m22, 1e-16));
        q.w = (m21 - m12) / s;
        q.x = 0.25 * s;
        q.y = (m01 + m10) / s;
        q.z = (m02 + m20) / s;
    } else if (m11 >= m22) {
        const double s = 2.0 * std::sqrt(std::max(1.0 + m11 - m00 - m22, 1e-16));
        q.w = (m02 - m20) / s;
        q.x = (m01 + m10) / s;
        q.y = 0.25 * s;
        q.z = (m12 + m21) / s;
    } else {
        const double s = 2.0 * std::sqrt(std::max(1.0 + m22 - m00 - m11, 1e-16));
        q.w = (m10 - m01) / s;
        q.x = (m02 + m20) / s;
        q.y = (m12 + m21) / s;
        q.z = 0.25 * s;
    }
    return quatNormalize(q);
}

struct Transform {
    Mat3 R = mat3Identity();
    Vec3 t{0.0, 0.0, 0.0};
};

inline Transform composeTransform(const Transform& parent, const Transform& local) {
    return {
        mat3Mul(parent.R, local.R),
        parent.t + mat3MulVec(parent.R, local.t)
    };
}

inline void writeRowMajorMat4(float* dst, const Transform& xf) {
    dst[0]  = static_cast<float>(xf.R(0, 0));
    dst[1]  = static_cast<float>(xf.R(0, 1));
    dst[2]  = static_cast<float>(xf.R(0, 2));
    dst[3]  = static_cast<float>(xf.t.x);
    dst[4]  = static_cast<float>(xf.R(1, 0));
    dst[5]  = static_cast<float>(xf.R(1, 1));
    dst[6]  = static_cast<float>(xf.R(1, 2));
    dst[7]  = static_cast<float>(xf.t.y);
    dst[8]  = static_cast<float>(xf.R(2, 0));
    dst[9]  = static_cast<float>(xf.R(2, 1));
    dst[10] = static_cast<float>(xf.R(2, 2));
    dst[11] = static_cast<float>(xf.t.z);
    dst[12] = 0.0f;
    dst[13] = 0.0f;
    dst[14] = 0.0f;
    dst[15] = 1.0f;
}

inline void writeSkinMat4(float* dst, const Transform& world, const float* ibm) {
    double w[16] = {
        world.R(0, 0), world.R(0, 1), world.R(0, 2), world.t.x,
        world.R(1, 0), world.R(1, 1), world.R(1, 2), world.t.y,
        world.R(2, 0), world.R(2, 1), world.R(2, 2), world.t.z,
        0.0,           0.0,           0.0,           1.0
    };
    double b[16];
    for (int i = 0; i < 16; ++i) {
        b[i] = static_cast<double>(ibm[i]);
    }
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            const double val =
                w[r * 4 + 0] * b[0 * 4 + c] +
                w[r * 4 + 1] * b[1 * 4 + c] +
                w[r * 4 + 2] * b[2 * 4 + c] +
                w[r * 4 + 3] * b[3 * 4 + c];
            dst[r * 4 + c] = static_cast<float>(val);
        }
    }
}

// ----------------------------------------------------------------------------
// Skeleton Topology & Single-Frame FK Helper
// ----------------------------------------------------------------------------

int32_t findPrimaryRoot(const int32_t* parents, int32_t n_joints) {
    if (n_joints <= 0) return 0;
    if (parents[0] < 0) return 0;
    for (int32_t j = 0; j < n_joints; ++j) {
        if (parents[j] < 0) return j;
    }
    return 0;
}

std::vector<int32_t> buildTopoOrder(const int32_t* parents, int32_t n_joints) {
    std::vector<int32_t> order;
    order.reserve(static_cast<size_t>(n_joints));
    bool already_ordered = true;
    for (int32_t j = 0; j < n_joints; ++j) {
        const int32_t p = parents[j];
        if (p >= n_joints) {
            throw std::runtime_error("Skeleton parent index out of range");
        }
        if (p >= j) {
            already_ordered = false;
        }
    }
    if (already_ordered) {
        for (int32_t j = 0; j < n_joints; ++j) {
            order.push_back(j);
        }
        return order;
    }

    // General DAG topological sort (Kahn's algorithm)
    std::vector<std::vector<int32_t>> children(static_cast<size_t>(n_joints));
    std::vector<int32_t> indeg(static_cast<size_t>(n_joints), 0);
    for (int32_t j = 0; j < n_joints; ++j) {
        const int32_t p = parents[j];
        if (p >= 0) {
            children[static_cast<size_t>(p)].push_back(j);
            indeg[static_cast<size_t>(j)] = 1;
        }
    }
    for (int32_t j = 0; j < n_joints; ++j) {
        if (indeg[static_cast<size_t>(j)] == 0) {
            order.push_back(j);
        }
    }
    for (size_t head = 0; head < order.size(); ++head) {
        const int32_t u = order[head];
        for (int32_t ch : children[static_cast<size_t>(u)]) {
            if (--indeg[static_cast<size_t>(ch)] == 0) {
                order.push_back(ch);
            }
        }
    }
    if (static_cast<int32_t>(order.size()) != n_joints) {
        throw std::runtime_error("Cycle detected in skeleton parent hierarchy");
    }
    return order;
}

void evalFkSingle(
    const int32_t* parents,
    const std::vector<int32_t>& topo,
    int32_t root_idx,
    const float* rest_trans,
    int32_t n_joints,
    const float* local_rot,
    const float* root_trans,
    std::vector<Transform>& world) {
    world.resize(static_cast<size_t>(n_joints));
    for (int32_t j : topo) {
        const Vec3 t_loc = (root_trans && j == root_idx)
            ? loadVec3(root_trans)
            : loadVec3(rest_trans + static_cast<size_t>(j) * 3);
        const Quat q_loc = loadQuat(local_rot + static_cast<size_t>(j) * 4);
        const Transform local{quatToMat3(q_loc), t_loc};
        const int32_t p = parents[j];
        if (p >= 0 && p < n_joints) {
            world[static_cast<size_t>(j)] = composeTransform(world[static_cast<size_t>(p)], local);
        } else {
            world[static_cast<size_t>(j)] = local;
        }
    }
}

inline double smoothstep(double edge0, double edge1, double x) {
    const double denom = edge1 - edge0;
    if (std::abs(denom) < 1e-12) {
        return (x >= edge1) ? 1.0 : 0.0;
    }
    const double t = std::clamp((x - edge0) / denom, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

inline double smootherstep01(double t_in) {
    const double t = std::clamp(t_in, 0.0, 1.0);
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0);
}

inline double evalEasing(double u_in, int32_t mode) {
    const double u = std::clamp(u_in, 0.0, 1.0);
    switch (mode) {
        case 0: // linear
            return u;
        case 1: // smooth (cubic smoothstep)
            return u * u * (3.0 - 2.0 * u);
        case 2: // quintic (C^2 smootherstep)
            return smootherstep01(u);
        case 3: // ease_in (u^3)
            return u * u * u;
        case 4: { // ease_out (1 - (1 - u)^3)
            const double inv = 1.0 - u;
            return 1.0 - inv * inv * inv;
        }
        case 5: { // ease_strike: smooth fast-strike S-curve with zero infinite-acceleration cusps
            const double w = u * (2.0 - u); // C^inf monotone warp biased early
            return w * w * (3.0 - 2.0 * w); // zero velocity at u=0 and u=1, peak snap at u~0.26
        }
        case 6: // hold (step)
            return (u >= 1.0) ? 1.0 : 0.0;
        default:
            return u * u * (3.0 - 2.0 * u);
    }
}

// Compute Fritsch-Carlson monotone PCHIP slopes for a 1D series y[0..n-1] at times t[0..n-1].
void computePchipSlopes(
    const std::vector<double>& t,
    const std::vector<double>& y,
    bool periodic_closed,
    std::vector<double>& m) {
    const int32_t n = static_cast<int32_t>(y.size());
    m.assign(static_cast<size_t>(n), 0.0);
    if (n < 2) return;

    std::vector<double> h(static_cast<size_t>(n - 1), 0.0);
    std::vector<double> d(static_cast<size_t>(n - 1), 0.0);
    for (int32_t k = 0; k < n - 1; ++k) {
        h[static_cast<size_t>(k)] = t[static_cast<size_t>(k + 1)] - t[static_cast<size_t>(k)];
        if (h[static_cast<size_t>(k)] > 1e-12) {
            d[static_cast<size_t>(k)] =
                (y[static_cast<size_t>(k + 1)] - y[static_cast<size_t>(k)]) / h[static_cast<size_t>(k)];
        } else {
            d[static_cast<size_t>(k)] = 0.0;
        }
    }

    if (n == 2) {
        m[0] = d[0];
        m[1] = d[0];
        return;
    }

    auto harmonicSlope = [](double h_prev, double h_next, double d_prev, double d_next) -> double {
        if (d_prev * d_next <= 0.0 || std::abs(d_prev) < 1e-15 || std::abs(d_next) < 1e-15) {
            return 0.0;
        }
        const double w1 = 2.0 * h_next + h_prev;
        const double w2 = h_next + 2.0 * h_prev;
        return (w1 + w2) / (w1 / d_prev + w2 / d_next);
    };

    for (int32_t k = 1; k < n - 1; ++k) {
        m[static_cast<size_t>(k)] = harmonicSlope(
            h[static_cast<size_t>(k - 1)],
            h[static_cast<size_t>(k)],
            d[static_cast<size_t>(k - 1)],
            d[static_cast<size_t>(k)]);
    }

    if (periodic_closed) {
        const double m_seam = harmonicSlope(
            h[static_cast<size_t>(n - 2)],
            h[0],
            d[static_cast<size_t>(n - 2)],
            d[0]);
        m[0] = m_seam;
        m[static_cast<size_t>(n - 1)] = m_seam;
    } else {
        auto endSlope = [](double h0, double h1, double d0, double d1) -> double {
            const double denom = h0 + h1;
            if (denom < 1e-12) return d0;
            double s = ((2.0 * h0 + h1) * d0 - h0 * d1) / denom;
            if (s * d0 <= 0.0) {
                s = 0.0;
            } else if ((d0 * d1 <= 0.0) && (std::abs(s) > 3.0 * std::abs(d0))) {
                s = 3.0 * d0;
            }
            return s;
        };
        m[0] = endSlope(h[0], h[1], d[0], d[1]);
        m[static_cast<size_t>(n - 1)] = endSlope(
            h[static_cast<size_t>(n - 2)],
            h[static_cast<size_t>(n - 3)],
            d[static_cast<size_t>(n - 2)],
            d[static_cast<size_t>(n - 3)]);
    }
}

inline double evalHermite(double y0, double y1, double m0, double m1, double h, double u) {
    const double u2 = u * u;
    const double u3 = u2 * u;
    const double h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    const double h10 = u3 - 2.0 * u2 + u;
    const double h01 = -2.0 * u3 + 3.0 * u2;
    const double h11 = u3 - u2;
    return h00 * y0 + h10 * h * m0 + h01 * y1 + h11 * h * m1;
}

inline double positiveMod(double x, double period) {
    double r = std::fmod(x, period);
    if (r < 0.0) r += period;
    return r;
}

// Align all frames of a clip (n_frames x n_joints x 4) per joint for continuous hemisphere sign.
void alignClipHemispheres(float* rots, int32_t n_frames, int32_t n_joints) {
    if (!rots || n_frames < 2 || n_joints <= 0) return;
    for (int32_t j = 0; j < n_joints; ++j) {
        Quat prev = loadQuat(rots + static_cast<size_t>(j) * 4);
        storeQuat(rots + static_cast<size_t>(j) * 4, prev);
        for (int32_t f = 1; f < n_frames; ++f) {
            float* ptr = rots + (static_cast<size_t>(f) * static_cast<size_t>(n_joints) + static_cast<size_t>(j)) * 4;
            Quat cur = loadQuat(ptr);
            if (quatDot(prev, cur) < 0.0) {
                cur = -cur;
            }
            storeQuat(ptr, cur);
            prev = cur;
        }
    }
}

} // namespace

// ============================================================================
// 1. Batch Forward Kinematics
// ============================================================================
void evalFkBatch(
    const int32_t* parents,
    const float*   rest_trans,
    const float*   inv_bind_mats,
    int32_t        n_joints,
    const float*   frame_local_rot,
    const float*   frame_root_trans,
    int32_t        n_frames,
    float*         out_world_mats,
    float*         out_skin_mats) {
    const std::vector<int32_t> topo = buildTopoOrder(parents, n_joints);
    const int32_t root_idx = findPrimaryRoot(parents, n_joints);
    std::vector<Transform> world(static_cast<size_t>(n_joints));

    const size_t stride_rot = static_cast<size_t>(n_joints) * 4;
    const size_t stride_mat = static_cast<size_t>(n_joints) * 16;

    for (int32_t f = 0; f < n_frames; ++f) {
        const float* f_rot = frame_local_rot + static_cast<size_t>(f) * stride_rot;
        const float* f_root = frame_root_trans ? (frame_root_trans + static_cast<size_t>(f) * 3) : nullptr;
        evalFkSingle(parents, topo, root_idx, rest_trans, n_joints, f_rot, f_root, world);

        if (out_world_mats) {
            float* dst_w = out_world_mats + static_cast<size_t>(f) * stride_mat;
            for (int32_t j = 0; j < n_joints; ++j) {
                writeRowMajorMat4(dst_w + static_cast<size_t>(j) * 16, world[static_cast<size_t>(j)]);
            }
        }
        if (out_skin_mats) {
            float* dst_s = out_skin_mats + static_cast<size_t>(f) * stride_mat;
            for (int32_t j = 0; j < n_joints; ++j) {
                writeSkinMat4(
                    dst_s + static_cast<size_t>(j) * 16,
                    world[static_cast<size_t>(j)],
                    inv_bind_mats + static_cast<size_t>(j) * 16);
            }
        }
    }
}

// ============================================================================
// 2. Keyframe Sampling (SLERP + Easing + Shoemake SQUAD + PCHIP)
// ============================================================================
void sampleKeyframes(
    const float*   kf_times,
    const float*   kf_rots,
    const float*   kf_root_trans,
    const int32_t* kf_easings,
    int32_t        n_keys,
    int32_t        n_joints,
    const float*   out_times,
    int32_t        n_out,
    int32_t        loop,
    float*         out_rots,
    float*         out_root_trans) {
    const size_t nk = static_cast<size_t>(n_keys);
    const size_t nj = static_cast<size_t>(n_joints);

    // Load and hemisphere-align keyframe quaternions per joint
    std::vector<Quat> q_keys(nk * nj);
    for (int32_t j = 0; j < n_joints; ++j) {
        Quat prev = loadQuat(kf_rots + static_cast<size_t>(j) * 4);
        q_keys[static_cast<size_t>(j)] = prev;
        for (int32_t k = 1; k < n_keys; ++k) {
            Quat cur = loadQuat(kf_rots + (static_cast<size_t>(k) * nj + static_cast<size_t>(j)) * 4);
            if (quatDot(prev, cur) < 0.0) {
                cur = -cur;
            }
            q_keys[static_cast<size_t>(k) * nj + static_cast<size_t>(j)] = cur;
            prev = cur;
        }
    }

    const bool do_root = (kf_root_trans != nullptr && out_root_trans != nullptr);
    std::vector<Vec3> r_keys;
    if (do_root) {
        r_keys.resize(nk);
        for (int32_t k = 0; k < n_keys; ++k) {
            r_keys[static_cast<size_t>(k)] = loadVec3(kf_root_trans + static_cast<size_t>(k) * 3);
        }
    }

    if (n_keys == 1) {
        for (int32_t f = 0; f < n_out; ++f) {
            for (int32_t j = 0; j < n_joints; ++j) {
                storeQuat(
                    out_rots + (static_cast<size_t>(f) * nj + static_cast<size_t>(j)) * 4,
                    q_keys[static_cast<size_t>(j)]);
            }
            if (do_root) {
                storeVec3(out_root_trans + static_cast<size_t>(f) * 3, r_keys[0]);
            }
        }
        return;
    }

    std::vector<double> t_keys(nk);
    for (int32_t k = 0; k < n_keys; ++k) {
        t_keys[static_cast<size_t>(k)] = static_cast<double>(kf_times[k]);
        if (k > 0 && t_keys[static_cast<size_t>(k)] < t_keys[static_cast<size_t>(k - 1)] - 1e-6) {
            throw std::runtime_error("b2m_anim_sample_keyframes: kf_times must be non-decreasing");
        }
    }

    bool any_squad = false;
    if (kf_easings) {
        for (int32_t k = 0; k < n_keys; ++k) {
            if (kf_easings[k] == 7) {
                any_squad = true;
                break;
            }
        }
    }

    // Precompute Shoemake SQUAD inner tangents s_i and Fritsch-Carlson PCHIP slopes if needed
    std::vector<Quat> s_keys;
    std::array<std::vector<double>, 3> pchip_slopes;
    if (any_squad) {
        s_keys.resize(nk * nj);
        for (int32_t j = 0; j < n_joints; ++j) {
            const Quat& q_first = q_keys[static_cast<size_t>(j)];
            const Quat& q_last = q_keys[(nk - 1) * nj + static_cast<size_t>(j)];
            const bool closed_loop = (loop != 0 && n_keys >= 3 && std::abs(quatDot(q_first, q_last)) > 0.99);

            for (int32_t k = 0; k < n_keys; ++k) {
                int32_t k_prev = k - 1;
                int32_t k_next = k + 1;
                if (k == 0) {
                    if (loop != 0 && n_keys >= 3) {
                        k_prev = closed_loop ? (n_keys - 2) : (n_keys - 1);
                    } else {
                        k_prev = 0;
                    }
                }
                if (k == n_keys - 1) {
                    if (loop != 0 && n_keys >= 3) {
                        k_next = closed_loop ? 1 : 0;
                    } else {
                        k_next = n_keys - 1;
                    }
                }
                const Quat& qi = q_keys[static_cast<size_t>(k) * nj + static_cast<size_t>(j)];
                const Quat& q_prev = q_keys[static_cast<size_t>(k_prev) * nj + static_cast<size_t>(j)];
                const Quat& q_next = q_keys[static_cast<size_t>(k_next) * nj + static_cast<size_t>(j)];
                const Quat qi_inv = quatConj(qi);
                // Shortest-arc half-angle tangents in T_{qi} SO(3)
                const Vec3 log_next = quatLog(quatMul(qi_inv, q_next));
                const Vec3 log_prev = quatLog(quatMul(qi_inv, q_prev));
                // Monotone/clamped SQUAD: incoming velocity v_in = -log_prev, outgoing v_out = log_next.
                // At reversal extrema (dot(v_in, v_out) <= 0), damp tangent to zero to prevent
                // Shoemake overshoot and >180 deg antipodal inner-chord flips on large-angle swings.
                const Vec3 v_in = -log_prev;
                const Vec3 v_out = log_next;
                const double len_in = length(v_in);
                const double len_out = length(v_out);
                Vec3 tan_vec{0.0, 0.0, 0.0};
                if (len_in > 1e-8 && len_out > 1e-8) {
                    const double cos_turn = dot(v_in, v_out) / (len_in * len_out);
                    if (cos_turn > 0.0) {
                        // Smooth monotone pass-through: standard Shoemake inner tangent scaled by alignment
                        tan_vec = (log_next + log_prev) * (-0.25 * cos_turn);
                        const double max_tan = std::min(0.28, 0.35 * std::min(len_in, len_out));
                        const double tlen = length(tan_vec);
                        if (tlen > max_tan && tlen > 1e-10) {
                            tan_vec = tan_vec * (max_tan / tlen);
                        }
                    }
                }
                Quat si = quatNormalize(quatMul(qi, quatExp(tan_vec)));
                if (quatDot(qi, si) < 0.0) {
                    si = -si;
                }
                s_keys[static_cast<size_t>(k) * nj + static_cast<size_t>(j)] = si;
            }
        }

        if (do_root) {
            const bool root_closed = (loop != 0 && n_keys >= 3 && length(r_keys[nk - 1] - r_keys[0]) < 1e-2);
            std::vector<double> comp(nk);
            for (int c = 0; c < 3; ++c) {
                for (int32_t k = 0; k < n_keys; ++k) {
                    const Vec3& r = r_keys[static_cast<size_t>(k)];
                    comp[static_cast<size_t>(k)] = (c == 0) ? r.x : ((c == 1) ? r.y : r.z);
                }
                computePchipSlopes(t_keys, comp, root_closed, pchip_slopes[static_cast<size_t>(c)]);
            }
        }
    }

    const double t_start = t_keys.front();
    const double t_end = t_keys.back();
    const double dur = t_end - t_start;

    for (int32_t f = 0; f < n_out; ++f) {
        double t = static_cast<double>(out_times[f]);
        if (loop != 0 && dur > 1e-12) {
            if (t < t_start - 1e-9 || t > t_end + 1e-9) {
                t = t_start + positiveMod(t - t_start, dur);
            } else {
                t = std::clamp(t, t_start, t_end);
            }
        } else {
            t = std::clamp(t, t_start, t_end);
        }

        // Binary search for segment [i0, i1]
        auto it = std::upper_bound(t_keys.begin(), t_keys.end(), t);
        int32_t i0 = static_cast<int32_t>(it - t_keys.begin()) - 1;
        i0 = std::clamp(i0, 0, n_keys - 2);
        const int32_t i1 = i0 + 1;

        const double h = t_keys[static_cast<size_t>(i1)] - t_keys[static_cast<size_t>(i0)];
        const double u = (h > 1e-12) ? std::clamp((t - t_keys[static_cast<size_t>(i0)]) / h, 0.0, 1.0) : 0.0;
        const int32_t mode = kf_easings ? kf_easings[i0] : 0;

        if (mode == 7) {
            const double squad_blend = 2.0 * u * (1.0 - u);
            for (int32_t j = 0; j < n_joints; ++j) {
                const size_t idx0 = static_cast<size_t>(i0) * nj + static_cast<size_t>(j);
                const size_t idx1 = static_cast<size_t>(i1) * nj + static_cast<size_t>(j);
                const Quat sl_q = quatSlerp(q_keys[idx0], q_keys[idx1], u);
                const Quat sl_s = quatSlerp(s_keys[idx0], s_keys[idx1], u);
                const Quat q_out = quatSlerp(sl_q, sl_s, squad_blend);
                storeQuat(out_rots + (static_cast<size_t>(f) * nj + static_cast<size_t>(j)) * 4, q_out);
            }
            if (do_root) {
                const Vec3& r0 = r_keys[static_cast<size_t>(i0)];
                const Vec3& r1 = r_keys[static_cast<size_t>(i1)];
                const Vec3 r_out{
                    evalHermite(r0.x, r1.x, pchip_slopes[0][static_cast<size_t>(i0)], pchip_slopes[0][static_cast<size_t>(i1)], h, u),
                    evalHermite(r0.y, r1.y, pchip_slopes[1][static_cast<size_t>(i0)], pchip_slopes[1][static_cast<size_t>(i1)], h, u),
                    evalHermite(r0.z, r1.z, pchip_slopes[2][static_cast<size_t>(i0)], pchip_slopes[2][static_cast<size_t>(i1)], h, u)
                };
                storeVec3(out_root_trans + static_cast<size_t>(f) * 3, r_out);
            }
        } else {
            const double e = evalEasing(u, mode);
            for (int32_t j = 0; j < n_joints; ++j) {
                const size_t idx0 = static_cast<size_t>(i0) * nj + static_cast<size_t>(j);
                const size_t idx1 = static_cast<size_t>(i1) * nj + static_cast<size_t>(j);
                const Quat q_out = quatSlerp(q_keys[idx0], q_keys[idx1], e);
                storeQuat(out_rots + (static_cast<size_t>(f) * nj + static_cast<size_t>(j)) * 4, q_out);
            }
            if (do_root) {
                const Vec3 r_out = lerpVec3(r_keys[static_cast<size_t>(i0)], r_keys[static_cast<size_t>(i1)], e);
                storeVec3(out_root_trans + static_cast<size_t>(f) * 3, r_out);
            }
        }
    }

    alignClipHemispheres(out_rots, n_out, n_joints);
}

// ============================================================================
// 3. Analytic Law-of-Cosines 2-Bone IK (Zero Bone-Length Drift, Overhead-Safe)
// ============================================================================
void solve2BoneIk(
    const int32_t* parents,
    const float*   rest_trans,
    const float*   rest_rot,
    int32_t        n_joints,
    int32_t        idx_upper,
    int32_t        idx_mid,
    int32_t        idx_end,
    const float*   target_end_world,
    const float*   pole_hint_world,
    int32_t        adaptive_mode,
    int32_t        chest_idx,
    float          ik_weight,
    float*         in_out_local_rot,
    const float*   root_trans) {
    const double w_ik = std::clamp(static_cast<double>(ik_weight), 0.0, 1.0);
    if (w_ik <= 1e-7) return;

    const std::vector<int32_t> topo = buildTopoOrder(parents, n_joints);
    const int32_t root_idx = findPrimaryRoot(parents, n_joints);

    // Current posed FK
    std::vector<Transform> W(static_cast<size_t>(n_joints));
    evalFkSingle(parents, topo, root_idx, rest_trans, n_joints, in_out_local_rot, root_trans, W);

    // Exact rest bone lengths from rest_trans (guarantees Delta L == 0)
    const Vec3 v1_bind = loadVec3(rest_trans + static_cast<size_t>(idx_mid) * 3);
    const Vec3 v2_bind = loadVec3(rest_trans + static_cast<size_t>(idx_end) * 3);
    const double L1 = length(v1_bind);
    const double L2 = length(v2_bind);
    if (L1 < 1e-6 || L2 < 1e-6) {
        return;
    }
    const Vec3 u1_bind = v1_bind * (1.0 / L1);
    const Vec3 u2_bind = v2_bind * (1.0 / L2);

    // Bind-pose world rotations (identity when rest_rot == NULL)
    Mat3 R_bind_upper = mat3Identity();
    Mat3 R_bind_mid = mat3Identity();
    if (rest_rot) {
        std::vector<Transform> W_bind(static_cast<size_t>(n_joints));
        evalFkSingle(parents, topo, root_idx, rest_trans, n_joints, rest_rot, nullptr, W_bind);
        R_bind_upper = W_bind[static_cast<size_t>(idx_upper)].R;
        R_bind_mid = W_bind[static_cast<size_t>(idx_mid)].R;
    }

    // Bind-pose hinge reference frame for upper and mid bones
    const bool is_arm = (adaptive_mode == 1 || adaptive_mode == 2);
    const Vec3 pole_ref_world_bind = is_arm ? Vec3{0.0, 0.0, -1.0} : Vec3{0.0, 0.0, 1.0};

    auto makeBindFrame = [](const Vec3& u_b, const Vec3& pole_ref_local) -> Mat3 {
        Vec3 p = pole_ref_local - u_b * dot(pole_ref_local, u_b);
        if (lengthSq(p) < 1e-10) {
            const Vec3 alt = (std::abs(u_b.z) < 0.9) ? Vec3{0.0, 0.0, 1.0} : Vec3{1.0, 0.0, 0.0};
            p = alt - u_b * dot(alt, u_b);
        }
        p = safeUnit(p, {0.0, 0.0, 1.0});
        const Vec3 n = safeUnit(cross(u_b, p), {1.0, 0.0, 0.0});
        return mat3FromColumns(u_b, p, n);
    };

    const Mat3 F1_bind = makeBindFrame(u1_bind, mat3MulTransposeVec(R_bind_upper, pole_ref_world_bind));
    const Mat3 F2_bind = makeBindFrame(u2_bind, mat3MulTransposeVec(R_bind_mid, pole_ref_world_bind));

    const int32_t p_upper = parents[idx_upper];
    const Mat3 R_parent_w = (p_upper >= 0 && p_upper < n_joints) ? W[static_cast<size_t>(p_upper)].R : mat3Identity();
    const Vec3 S = W[static_cast<size_t>(idx_upper)].t;
    const Vec3 T_in = loadVec3(target_end_world);

    const Vec3 vec_st = T_in - S;
    const double d_raw = length(vec_st);
    const Vec3 u_sw = (d_raw > 1e-8) ? (vec_st * (1.0 / d_raw)) : mat3MulVec(R_bind_upper, u1_bind);

    const double eps_min = std::min(0.005, 0.05 * std::min(L1, L2));
    const double eps_max = std::min(1e-4, 0.001 * (L1 + L2));
    const double d_min = std::abs(L1 - L2) + eps_min;
    const double d_max = std::max(d_min + 1e-6, L1 + L2 - eps_max);
    const double d = std::clamp(d_raw, d_min, d_max);
    const Vec3 T_w = S + u_sw * d;

    // Determine world pole direction
    const Mat3 R_chest = (chest_idx >= 0 && chest_idx < n_joints)
        ? W[static_cast<size_t>(chest_idx)].R
        : R_parent_w;

    Vec3 pole_world;
    if (pole_hint_world) {
        pole_world = safeUnit(loadVec3(pole_hint_world), pole_ref_world_bind);
    } else if (is_arm) {
        const double s = (adaptive_mode == 1) ? 1.0 : -1.0;
        const Vec3 p_low{0.65 * s, -0.55, -0.52};
        const Vec3 p_high{0.78 * s, -0.42, 0.46};
        const Vec3 u_c = mat3MulTransposeVec(R_chest, u_sw);
        const double t_el = std::clamp((u_c.y - 0.05) / 0.65, 0.0, 1.0);
        const double w_el = smootherstep01(t_el);
        const Vec3 pole_c = lerpVec3(p_low, p_high, w_el);
        pole_world = safeUnit(mat3MulVec(R_chest, pole_c), p_low);

        // Smooth C^2 near-collinearity guard so overhead arms never flip
        const double col_abs = std::abs(dot(pole_world, u_sw));
        if (col_abs > 0.72) {
            const double t_col = std::clamp((col_abs - 0.72) / 0.24, 0.0, 1.0);
            const double w_col = smootherstep01(t_col);
            const Vec3 alt_c{s, -0.35, 0.0};
            const Vec3 alt_w = safeUnit(mat3MulVec(R_chest, alt_c), {s, 0.0, 0.0});
            pole_world = safeUnit(lerpVec3(pole_world, alt_w, w_col), p_low);
        }
    } else {
        // Default forward knee pole (0, 0, 1) rotated by pelvis yaw
        const Mat3& R_pelvis = W[static_cast<size_t>(root_idx)].R;
        const Vec3 fwd_raw{R_pelvis(0, 2), 0.0, R_pelvis(2, 2)};
        pole_world = safeUnit(fwd_raw, {0.0, 0.0, 1.0});
    }

    // Project pole orthogonal to u_sw with safe fallback
    Vec3 pole_p = pole_world - u_sw * dot(pole_world, u_sw);
    if (lengthSq(pole_p) < 1e-10) {
        const Vec3 alt = mat3MulVec(R_chest, pole_ref_world_bind);
        pole_p = alt - u_sw * dot(alt, u_sw);
    }
    if (lengthSq(pole_p) < 1e-10) {
        const Vec3 ref = (std::abs(u_sw.y) < 0.9) ? Vec3{0.0, 1.0, 0.0} : Vec3{1.0, 0.0, 0.0};
        pole_p = cross(ref, u_sw);
    }
    const Vec3 pole_perp = safeUnit(pole_p, pole_ref_world_bind);

    // Exact Law of Cosines
    const double cos_a = std::clamp((L1 * L1 + d * d - L2 * L2) / (2.0 * L1 * d), -1.0, 1.0);
    const double sin_a = std::sqrt(std::max(0.0, 1.0 - cos_a * cos_a));
    const Vec3 E = S + u_sw * (L1 * cos_a) + pole_perp * (L1 * sin_a);

    const Vec3 u1_posed = safeUnit(E - S, u_sw);
    const Vec3 u2_posed = safeUnit(T_w - E, u_sw);

    // Shared exact hinge normal keeps elbow/knee flexion planar (zero axial twist)
    const Vec3 hinge_n = safeUnit(cross(u_sw, pole_perp), {1.0, 0.0, 0.0});
    const Vec3 p1_posed = safeUnit(cross(hinge_n, u1_posed), pole_perp);
    const Vec3 p2_posed = safeUnit(cross(hinge_n, u2_posed), pole_perp);

    const Mat3 F1_posed = mat3FromColumns(u1_posed, p1_posed, hinge_n);
    const Mat3 F2_posed = mat3FromColumns(u2_posed, p2_posed, hinge_n);

    const Mat3 R_upper_w = mat3Mul(F1_posed, mat3Transpose(F1_bind));
    const Mat3 R_mid_w = mat3Mul(F2_posed, mat3Transpose(F2_bind));

    const Quat q_parent_w = mat3ToQuat(R_parent_w);
    const Quat q_upper_w = mat3ToQuat(R_upper_w);
    const Quat q_mid_w = mat3ToQuat(R_mid_w);

    // Absolute local rotations
    const Quat q_upper_sol = quatNormalize(quatMul(quatConj(q_parent_w), q_upper_w));
    const Quat q_mid_sol = quatNormalize(quatMul(quatConj(q_upper_w), q_mid_w));

    const Quat q_upper_in = loadQuat(in_out_local_rot + static_cast<size_t>(idx_upper) * 4);
    const Quat q_mid_in = loadQuat(in_out_local_rot + static_cast<size_t>(idx_mid) * 4);

    Quat q_upper_out = (w_ik < 1.0 - 1e-7) ? quatSlerp(q_upper_in, q_upper_sol, w_ik) : q_upper_sol;
    Quat q_mid_out = (w_ik < 1.0 - 1e-7) ? quatSlerp(q_mid_in, q_mid_sol, w_ik) : q_mid_sol;

    if (quatDot(q_upper_in, q_upper_out) < 0.0) q_upper_out = -q_upper_out;
    if (quatDot(q_mid_in, q_mid_out) < 0.0) q_mid_out = -q_mid_out;

    storeQuat(in_out_local_rot + static_cast<size_t>(idx_upper) * 4, q_upper_out);
    storeQuat(in_out_local_rot + static_cast<size_t>(idx_mid) * 4, q_mid_out);
}

// ============================================================================
// 4. Multi-Joint Sequential Look-At Solver
// ============================================================================
void solveLookAt(
    const int32_t* parents,
    const float*   rest_trans,
    int32_t        n_joints,
    const int32_t* chain_indices,
    const float*   chain_weights,
    int32_t        chain_len,
    const float*   target_world,
    const float*   forward_axis_local,
    float          max_angle_deg,
    float          global_weight,
    float*         in_out_local_rot,
    const float*   root_trans) {
    const double g_w = std::clamp(static_cast<double>(global_weight), 0.0, 1.0);
    if (g_w <= 1e-7 || chain_len <= 0) return;

    const std::vector<int32_t> topo = buildTopoOrder(parents, n_joints);
    const int32_t root_idx = findPrimaryRoot(parents, n_joints);
    const Vec3 target = loadVec3(target_world);
    const Vec3 fwd_local = forward_axis_local
        ? safeUnit(loadVec3(forward_axis_local), {0.0, 0.0, 1.0})
        : Vec3{0.0, 0.0, 1.0};
    const double max_rad = (max_angle_deg > 0.0f) ? (static_cast<double>(max_angle_deg) * kDegToRad) : kPi;
    const double default_w = 1.0 / static_cast<double>(chain_len);

    std::vector<Transform> W(static_cast<size_t>(n_joints));

    for (int32_t k = 0; k < chain_len; ++k) {
        const int32_t j = chain_indices[k];
        if (j < 0 || j >= n_joints) {
            throw std::runtime_error("b2m_anim_solve_look_at: chain joint index out of range");
        }
        const double j_w = chain_weights ? std::clamp(static_cast<double>(chain_weights[k]), 0.0, 1.0) : default_w;
        const double w_eff = std::clamp(j_w * g_w, 0.0, 1.0);
        if (w_eff <= 1e-7) continue;

        evalFkSingle(parents, topo, root_idx, rest_trans, n_joints, in_out_local_rot, root_trans, W);

        const Vec3 to_target = target - W[static_cast<size_t>(j)].t;
        if (lengthSq(to_target) < 1e-12) continue;
        const Vec3 d_target = safeUnit(to_target, {0.0, 0.0, 1.0});
        const Vec3 d_curr = safeUnit(mat3MulVec(W[static_cast<size_t>(j)].R, fwd_local), {0.0, 0.0, 1.0});

        const Quat q_delta_w = quatFromTwoVectors(d_curr, d_target);
        const Vec3 log_v = quatLog(q_delta_w);
        const double half_angle = length(log_v);
        const double angle = 2.0 * half_angle;
        if (angle < 1e-9) continue;

        const double clamped_angle = std::min(angle * w_eff, max_rad);
        const Vec3 axis = log_v * (1.0 / half_angle);
        const Quat q_step_w = quatFromAxisAngle(axis, clamped_angle);

        const Quat q_curr_w = mat3ToQuat(W[static_cast<size_t>(j)].R);
        const Quat q_new_w = quatNormalize(quatMul(q_step_w, q_curr_w));

        const int32_t p = parents[j];
        const Quat q_parent_w = (p >= 0 && p < n_joints) ? mat3ToQuat(W[static_cast<size_t>(p)].R) : Quat{0.0, 0.0, 0.0, 1.0};
        const Quat q_in = loadQuat(in_out_local_rot + static_cast<size_t>(j) * 4);
        Quat q_out = quatNormalize(quatMul(quatConj(q_parent_w), q_new_w));
        if (quatDot(q_in, q_out) < 0.0) {
            q_out = -q_out;
        }
        storeQuat(in_out_local_rot + static_cast<size_t>(j) * 4, q_out);
    }
}

// ============================================================================
// 5. Layered Clip Blending
// ============================================================================
void blendClips(
    const float* rots_a,
    const float* root_a,
    const float* rots_b,
    const float* root_b,
    int32_t      n_frames,
    int32_t      n_joints,
    const float* joint_mask,
    const float* frame_weights,
    float        global_weight,
    float*       out_rots,
    float*       out_root) {
    const double gw = std::clamp(static_cast<double>(global_weight), 0.0, 1.0);
    const size_t nj = static_cast<size_t>(n_joints);
    const bool do_root = (out_root != nullptr && root_a != nullptr && root_b != nullptr);
    const double root_mask = joint_mask ? std::clamp(static_cast<double>(joint_mask[0]), 0.0, 1.0) : 1.0;

    for (int32_t f = 0; f < n_frames; ++f) {
        const double fw = frame_weights ? std::clamp(static_cast<double>(frame_weights[f]), 0.0, 1.0) : 1.0;
        for (int32_t j = 0; j < n_joints; ++j) {
            const double jm = joint_mask ? std::clamp(static_cast<double>(joint_mask[j]), 0.0, 1.0) : 1.0;
            const double w = std::clamp(gw * fw * jm, 0.0, 1.0);
            const size_t off = (static_cast<size_t>(f) * nj + static_cast<size_t>(j)) * 4;
            const Quat qa = loadQuat(rots_a + off);
            const Quat qb = loadQuat(rots_b + off);
            const Quat q_out = quatSlerp(qa, qb, w);
            storeQuat(out_rots + off, q_out);
        }
        if (do_root) {
            const double w_r = std::clamp(gw * fw * root_mask, 0.0, 1.0);
            const size_t roff = static_cast<size_t>(f) * 3;
            storeVec3(out_root + roff, lerpVec3(loadVec3(root_a + roff), loadVec3(root_b + roff), w_r));
        }
    }

    alignClipHemispheres(out_rots, n_frames, n_joints);
}

// ============================================================================
// 6. Additive Clip Layering
// ============================================================================
void additiveClip(
    const float* base_rots,
    const float* base_root,
    const float* add_rots,
    const float* add_root,
    const float* ref_rots,
    const float* ref_root,
    int32_t      n_frames,
    int32_t      n_joints,
    const float* joint_mask,
    float        weight,
    float*       out_rots,
    float*       out_root) {
    const double w_global = static_cast<double>(weight);
    const size_t nj = static_cast<size_t>(n_joints);

    std::vector<Quat> q_ref_inv(nj);
    for (int32_t j = 0; j < n_joints; ++j) {
        const Quat qr = ref_rots ? loadQuat(ref_rots + static_cast<size_t>(j) * 4) : Quat{0.0, 0.0, 0.0, 1.0};
        q_ref_inv[static_cast<size_t>(j)] = quatConj(qr);
    }

    const bool do_root = (out_root != nullptr && base_root != nullptr && add_root != nullptr);
    const Vec3 r_ref = ref_root ? loadVec3(ref_root) : Vec3{0.0, 0.0, 0.0};
    const double root_mask = joint_mask ? std::clamp(static_cast<double>(joint_mask[0]), 0.0, 1.0) : 1.0;

    for (int32_t f = 0; f < n_frames; ++f) {
        for (int32_t j = 0; j < n_joints; ++j) {
            const double jm = joint_mask ? std::clamp(static_cast<double>(joint_mask[j]), 0.0, 1.0) : 1.0;
            const double w = w_global * jm;
            const size_t off = (static_cast<size_t>(f) * nj + static_cast<size_t>(j)) * 4;
            const Quat qb = loadQuat(base_rots + off);
            if (std::abs(w) <= 1e-8) {
                storeQuat(out_rots + off, qb);
                continue;
            }
            const Quat qa = loadQuat(add_rots + off);
            const Quat q_delta = quatNormalize(quatMul(q_ref_inv[static_cast<size_t>(j)], qa));
            const Quat q_scaled = quatExp(quatLog(q_delta) * w);
            const Quat q_out = quatNormalize(quatMul(qb, q_scaled));
            storeQuat(out_rots + off, q_out);
        }
        if (do_root) {
            const size_t roff = static_cast<size_t>(f) * 3;
            const Vec3 rb = loadVec3(base_root + roff);
            const Vec3 ra = loadVec3(add_root + roff);
            const Vec3 r_out = rb + (ra - r_ref) * (w_global * root_mask);
            storeVec3(out_root + roff, r_out);
        }
    }

    alignClipHemispheres(out_rots, n_frames, n_joints);
}

// ============================================================================
// 7. YZ-Plane Mirroring (Rest-Delta Aware, In-Place Safe)
// ============================================================================
void mirrorClip(
    const float*   in_rots,
    const float*   in_root,
    const float*   rest_rot,
    const int32_t* mirror_map,
    int32_t        n_frames,
    int32_t        n_joints,
    float*         out_rots,
    float*         out_root) {
    const size_t nj = static_cast<size_t>(n_joints);

    std::vector<int32_t> src_map(nj);
    for (int32_t dst = 0; dst < n_joints; ++dst) {
        const int32_t src = mirror_map ? mirror_map[dst] : dst;
        if (src < 0 || src >= n_joints) {
            throw std::runtime_error("b2m_anim_mirror_clip: mirror_map index out of range");
        }
        src_map[static_cast<size_t>(dst)] = src;
    }

    std::vector<Quat> q_rest(nj, Quat{0.0, 0.0, 0.0, 1.0});
    if (rest_rot) {
        for (int32_t j = 0; j < n_joints; ++j) {
            q_rest[static_cast<size_t>(j)] = loadQuat(rest_rot + static_cast<size_t>(j) * 4);
        }
    }

    // Frame buffer makes in-place (out_rots == in_rots) completely safe
    std::vector<Quat> frame_in(nj);
    const bool do_root = (in_root != nullptr && out_root != nullptr);

    for (int32_t f = 0; f < n_frames; ++f) {
        const size_t f_off = static_cast<size_t>(f) * nj * 4;
        for (int32_t j = 0; j < n_joints; ++j) {
            frame_in[static_cast<size_t>(j)] = loadQuat(in_rots + f_off + static_cast<size_t>(j) * 4);
        }
        for (int32_t dst = 0; dst < n_joints; ++dst) {
            const int32_t src = src_map[static_cast<size_t>(dst)];
            const Quat q_delta_src = quatNormalize(
                quatMul(quatConj(q_rest[static_cast<size_t>(src)]), frame_in[static_cast<size_t>(src)]));
            // YZ-plane reflection of rotation pseudovector: (x, -y, -z, w)
            const Quat q_delta_mir{q_delta_src.x, -q_delta_src.y, -q_delta_src.z, q_delta_src.w};
            const Quat q_out = quatNormalize(quatMul(q_rest[static_cast<size_t>(dst)], q_delta_mir));
            storeQuat(out_rots + f_off + static_cast<size_t>(dst) * 4, q_out);
        }
        if (do_root) {
            const size_t roff = static_cast<size_t>(f) * 3;
            const Vec3 r = loadVec3(in_root + roff);
            storeVec3(out_root + roff, {-r.x, r.y, r.z});
        }
    }

    alignClipHemispheres(out_rots, n_frames, n_joints);
}

// ============================================================================
// 8. Zero-Phase Symmetric Binomial Filter
// ============================================================================
void smoothClip(
    float*  in_out_rots,
    float*  in_out_root,
    int32_t n_frames,
    int32_t n_joints,
    int32_t passes,
    float   strength,
    int32_t loop) {
    if (n_frames < 3 || passes <= 0 || strength <= 0.0f) {
        alignClipHemispheres(in_out_rots, n_frames, n_joints);
        return;
    }

    const double w_side = 0.25 * std::clamp(static_cast<double>(strength), 0.0, 1.0);
    const double w_center = 1.0 - 2.0 * w_side;
    const size_t nf = static_cast<size_t>(n_frames);
    const size_t nj = static_cast<size_t>(n_joints);

    alignClipHemispheres(in_out_rots, n_frames, n_joints);

    std::vector<Quat> buf(nf);
    std::vector<Quat> tmp(nf);
    const int32_t m_uniq = n_frames - 1;

    for (int32_t j = 0; j < n_joints; ++j) {
        for (int32_t f = 0; f < n_frames; ++f) {
            buf[static_cast<size_t>(f)] = loadQuat(in_out_rots + (static_cast<size_t>(f) * nj + static_cast<size_t>(j)) * 4);
        }

        for (int32_t p = 0; p < passes; ++p) {
            if (loop != 0) {
                for (int32_t f = 0; f < m_uniq; ++f) {
                    const int32_t fp = (f + m_uniq - 1) % m_uniq;
                    const int32_t fn = (f + 1) % m_uniq;
                    Quat qp = buf[static_cast<size_t>(fp)];
                    const Quat qc = buf[static_cast<size_t>(f)];
                    Quat qn = buf[static_cast<size_t>(fn)];
                    if (quatDot(qp, qc) < 0.0) qp = -qp;
                    if (quatDot(qn, qc) < 0.0) qn = -qn;
                    tmp[static_cast<size_t>(f)] = quatNormalize(qp * w_side + qc * w_center + qn * w_side);
                }
                tmp[static_cast<size_t>(n_frames - 1)] = tmp[0];
            } else {
                tmp[0] = buf[0];
                tmp[static_cast<size_t>(n_frames - 1)] = buf[static_cast<size_t>(n_frames - 1)];
                for (int32_t f = 1; f < n_frames - 1; ++f) {
                    Quat qp = buf[static_cast<size_t>(f - 1)];
                    const Quat qc = buf[static_cast<size_t>(f)];
                    Quat qn = buf[static_cast<size_t>(f + 1)];
                    if (quatDot(qp, qc) < 0.0) qp = -qp;
                    if (quatDot(qn, qc) < 0.0) qn = -qn;
                    tmp[static_cast<size_t>(f)] = quatNormalize(qp * w_side + qc * w_center + qn * w_side);
                }
            }
            buf.swap(tmp);
        }

        // Write back with continuous hemisphere alignment
        Quat prev = buf[0];
        storeQuat(in_out_rots + static_cast<size_t>(j) * 4, prev);
        for (int32_t f = 1; f < n_frames; ++f) {
            Quat cur = buf[static_cast<size_t>(f)];
            if (quatDot(prev, cur) < 0.0) cur = -cur;
            storeQuat(in_out_rots + (static_cast<size_t>(f) * nj + static_cast<size_t>(j)) * 4, cur);
            prev = cur;
        }
    }

    if (in_out_root) {
        std::vector<Vec3> rbuf(nf);
        std::vector<Vec3> rtmp(nf);
        for (int32_t f = 0; f < n_frames; ++f) {
            rbuf[static_cast<size_t>(f)] = loadVec3(in_out_root + static_cast<size_t>(f) * 3);
        }
        for (int32_t p = 0; p < passes; ++p) {
            if (loop != 0) {
                for (int32_t f = 0; f < m_uniq; ++f) {
                    const int32_t fp = (f + m_uniq - 1) % m_uniq;
                    const int32_t fn = (f + 1) % m_uniq;
                    rtmp[static_cast<size_t>(f)] =
                        rbuf[static_cast<size_t>(fp)] * w_side +
                        rbuf[static_cast<size_t>(f)] * w_center +
                        rbuf[static_cast<size_t>(fn)] * w_side;
                }
                rtmp[static_cast<size_t>(n_frames - 1)] = rtmp[0];
            } else {
                rtmp[0] = rbuf[0];
                rtmp[static_cast<size_t>(n_frames - 1)] = rbuf[static_cast<size_t>(n_frames - 1)];
                for (int32_t f = 1; f < n_frames - 1; ++f) {
                    rtmp[static_cast<size_t>(f)] =
                        rbuf[static_cast<size_t>(f - 1)] * w_side +
                        rbuf[static_cast<size_t>(f)] * w_center +
                        rbuf[static_cast<size_t>(f + 1)] * w_side;
                }
            }
            rbuf.swap(rtmp);
        }
        for (int32_t f = 0; f < n_frames; ++f) {
            storeVec3(in_out_root + static_cast<size_t>(f) * 3, rbuf[static_cast<size_t>(f)]);
        }
    }
}

// ============================================================================
// 9. 2nd-Order Damped Angular Spring Follow on SO(3) (4x Substeps)
// ============================================================================
void springFollow(
    float*       in_out_rots,
    int32_t      n_frames,
    int32_t      n_joints,
    const float* joint_mask,
    float        freq_hz,
    float        damping_ratio,
    float        dt_s,
    int32_t      loop) {
    if (n_frames < 2 || n_joints <= 0) return;

    const double omega = 2.0 * kPi * std::max(static_cast<double>(freq_hz), 0.05);
    const double zeta = std::clamp(static_cast<double>(damping_ratio), 0.05, 4.0);
    const double dt = std::max(static_cast<double>(dt_s), 1e-5);
    constexpr int kSubsteps = 4;
    const double h = dt / static_cast<double>(kSubsteps);
    const double omega2 = omega * omega;
    const double denom = 1.0 + 2.0 * zeta * omega * h + omega2 * h * h;

    const size_t nf = static_cast<size_t>(n_frames);
    const size_t nj = static_cast<size_t>(n_joints);

    auto stepSpring = [&](Quat& q, Vec3& v, const Quat& q_prev_tgt, const Quat& q_cur_tgt) {
        for (int s = 0; s < kSubsteps; ++s) {
            const double alpha = static_cast<double>(s + 1) / static_cast<double>(kSubsteps);
            const Quat q_tgt = quatSlerp(q_prev_tgt, q_cur_tgt, alpha);
            // Tangent-space rotation error (full axis-angle vector in parent frame)
            const Vec3 err = quatLog(quatMul(q_tgt, quatConj(q))) * 2.0;
            // Unconditionally stable implicit 2nd-order damped oscillator update
            v = (v + err * (h * omega2)) * (1.0 / denom);
            q = quatNormalize(quatMul(quatExp(v * (0.5 * h)), q));
        }
    };

    std::vector<Quat> orig(nf);
    std::vector<Quat> sim(nf);

    const int32_t m_uniq = n_frames - 1;
    const double dur = dt * static_cast<double>(m_uniq);
    const int warmup_cycles = (loop != 0)
        ? std::clamp(static_cast<int>(std::ceil(1.5 / std::max(zeta * std::max(static_cast<double>(freq_hz), 0.05) * dur, 0.1))), 1, 4)
        : 0;

    for (int32_t j = 0; j < n_joints; ++j) {
        const double w = joint_mask ? std::clamp(static_cast<double>(joint_mask[j]), 0.0, 1.0) : 1.0;
        if (w <= 1e-6) continue;

        for (int32_t f = 0; f < n_frames; ++f) {
            orig[static_cast<size_t>(f)] = loadQuat(in_out_rots + (static_cast<size_t>(f) * nj + static_cast<size_t>(j)) * 4);
        }

        Quat q = orig[0];
        Vec3 v{0.0, 0.0, 0.0};

        if (loop != 0 && m_uniq >= 1) {
            // Warm-up full cycle(s) to reach steady-state periodic limit cycle
            for (int cyc = 0; cyc < warmup_cycles; ++cyc) {
                for (int32_t f = 1; f <= m_uniq; ++f) {
                    const int32_t fp = (f - 1) % m_uniq;
                    const int32_t fc = f % m_uniq;
                    stepSpring(q, v, orig[static_cast<size_t>(fp)], orig[static_cast<size_t>(fc)]);
                }
            }
            sim[0] = q;
            for (int32_t f = 1; f <= m_uniq; ++f) {
                const int32_t fp = (f - 1) % m_uniq;
                const int32_t fc = f % m_uniq;
                stepSpring(q, v, orig[static_cast<size_t>(fp)], orig[static_cast<size_t>(fc)]);
                sim[static_cast<size_t>(f)] = q;
            }
            // Distribute any tiny residual warm-up seam error linearly across the cycle for exact C^0 closure
            const Vec3 seam_err = quatLog(quatMul(sim[0], quatConj(sim[static_cast<size_t>(m_uniq)])));
            if (lengthSq(seam_err) > 1e-16) {
                for (int32_t f = 1; f <= m_uniq; ++f) {
                    const double frac = static_cast<double>(f) / static_cast<double>(m_uniq);
                    sim[static_cast<size_t>(f)] = quatNormalize(
                        quatMul(quatExp(seam_err * frac), sim[static_cast<size_t>(f)]));
                }
            }
            sim[static_cast<size_t>(m_uniq)] = sim[0];
        } else {
            sim[0] = q;
            for (int32_t f = 1; f < n_frames; ++f) {
                stepSpring(q, v, orig[static_cast<size_t>(f - 1)], orig[static_cast<size_t>(f)]);
                sim[static_cast<size_t>(f)] = q;
            }
        }

        Quat prev = (w < 1.0 - 1e-6) ? quatSlerp(orig[0], sim[0], w) : sim[0];
        storeQuat(in_out_rots + static_cast<size_t>(j) * 4, prev);
        for (int32_t f = 1; f < n_frames; ++f) {
            Quat cur = (w < 1.0 - 1e-6) ? quatSlerp(orig[static_cast<size_t>(f)], sim[static_cast<size_t>(f)], w) : sim[static_cast<size_t>(f)];
            if (quatDot(prev, cur) < 0.0) cur = -cur;
            storeQuat(in_out_rots + (static_cast<size_t>(f) * nj + static_cast<size_t>(j)) * 4, cur);
            prev = cur;
        }
    }
}

// ============================================================================
// 10. Foot Grounding & Smooth Stance-Foot Locking
// ============================================================================
void groundFeet(
    const int32_t* parents,
    const float*   rest_trans,
    const float*   rest_rot,
    int32_t        n_joints,
    int32_t        thigh_l, int32_t shin_l, int32_t foot_l,
    int32_t        thigh_r, int32_t shin_r, int32_t foot_r,
    float          floor_y,
    float          lock_height_thresh_m,
    float          lock_speed_thresh_m_s,
    float          dt_s,
    int32_t        n_frames,
    float*         in_out_rots,
    float*         in_out_root) {
    const std::vector<int32_t> topo = buildTopoOrder(parents, n_joints);
    const int32_t root_idx = findPrimaryRoot(parents, n_joints);
    const size_t nf = static_cast<size_t>(n_frames);
    const size_t nj = static_cast<size_t>(n_joints);
    const double fy = static_cast<double>(floor_y);
    const double dt = std::max(static_cast<double>(dt_s), 1e-5);

    struct Leg {
        int32_t thigh;
        int32_t shin;
        int32_t foot;
        bool active;
        std::vector<Vec3> pos;
        std::vector<double> w_lock;
    };

    auto validLeg = [&](int32_t t, int32_t s, int32_t f) {
        return t >= 0 && t < n_joints && s >= 0 && s < n_joints && f >= 0 && f < n_joints
            && t != s && s != f && t != f;
    };

    std::array<Leg, 2> legs{{
        {thigh_l, shin_l, foot_l, validLeg(thigh_l, shin_l, foot_l), {}, {}},
        {thigh_r, shin_r, foot_r, validLeg(thigh_r, shin_r, foot_r), {}, {}}
    }};

    if (!legs[0].active && !legs[1].active) {
        return;
    }

    for (auto& leg : legs) {
        if (leg.active) {
            leg.pos.resize(nf);
            leg.w_lock.assign(nf, 0.0);
        }
    }

    std::vector<Transform> W(nj);
    auto sampleFootPositions = [&]() {
        for (int32_t f = 0; f < n_frames; ++f) {
            const float* f_rot = in_out_rots + static_cast<size_t>(f) * nj * 4;
            const float* f_root = in_out_root ? (in_out_root + static_cast<size_t>(f) * 3) : nullptr;
            evalFkSingle(parents, topo, root_idx, rest_trans, n_joints, f_rot, f_root, W);
            for (auto& leg : legs) {
                if (leg.active) {
                    leg.pos[static_cast<size_t>(f)] = W[static_cast<size_t>(leg.foot)].t;
                }
            }
        }
    };

    // Pass 1: Initial FK foot positions
    sampleFootPositions();

    // Pass 2: Smooth upper-envelope root lift so no foot ever dips below floor_y
    if (in_out_root) {
        std::vector<double> lift(nf, 0.0);
        bool any_pen = false;
        for (int32_t f = 0; f < n_frames; ++f) {
            double min_y = std::numeric_limits<double>::infinity();
            for (const auto& leg : legs) {
                if (leg.active) {
                    min_y = std::min(min_y, leg.pos[static_cast<size_t>(f)].y);
                }
            }
            if (min_y < fy) {
                lift[static_cast<size_t>(f)] = fy - min_y;
                any_pen = true;
            }
        }
        if (any_pen) {
            // Smooth onset/release via 1-pass upper envelope (never reduces positive clearance!)
            if (n_frames >= 3) {
                std::vector<double> env = lift;
                for (int32_t f = 1; f < n_frames - 1; ++f) {
                    const double avg = 0.25 * lift[static_cast<size_t>(f - 1)]
                                     + 0.50 * lift[static_cast<size_t>(f)]
                                     + 0.25 * lift[static_cast<size_t>(f + 1)];
                    env[static_cast<size_t>(f)] = std::max(lift[static_cast<size_t>(f)], avg);
                }
                lift.swap(env);
            }
            for (int32_t f = 0; f < n_frames; ++f) {
                if (lift[static_cast<size_t>(f)] > 0.0) {
                    in_out_root[static_cast<size_t>(f) * 3 + 1] =
                        static_cast<float>(static_cast<double>(in_out_root[static_cast<size_t>(f) * 3 + 1]) + lift[static_cast<size_t>(f)]);
                }
            }
            sampleFootPositions();
        }
    }

    // Pass 3: Smooth low-speed stance foot locking & floor clamping via 2-bone leg IK
    const double h_thresh = static_cast<double>(lock_height_thresh_m);
    const double v_thresh = static_cast<double>(lock_speed_thresh_m_s);

    for (auto& leg : legs) {
        if (!leg.active) continue;

        if (h_thresh > 1e-6 && v_thresh > 1e-6 && n_frames >= 2) {
            for (int32_t f = 0; f < n_frames; ++f) {
                Vec3 vel{0.0, 0.0, 0.0};
                if (f == 0) {
                    vel = (leg.pos[1] - leg.pos[0]) * (1.0 / dt);
                } else if (f == n_frames - 1) {
                    vel = (leg.pos[nf - 1] - leg.pos[nf - 2]) * (1.0 / dt);
                } else {
                    vel = (leg.pos[static_cast<size_t>(f + 1)] - leg.pos[static_cast<size_t>(f - 1)]) * (0.5 / dt);
                }
                const double speed = length(vel);
                const double height = std::max(0.0, leg.pos[static_cast<size_t>(f)].y - fy);
                const double wh = 1.0 - smoothstep(0.35 * h_thresh, h_thresh, height);
                const double ws = 1.0 - smoothstep(0.35 * v_thresh, v_thresh, speed);
                leg.w_lock[static_cast<size_t>(f)] = wh * ws;
            }
            // 2-pass binomial smoothing on lock weight for zero pops
            if (n_frames >= 3) {
                std::vector<double> wtmp(nf);
                for (int pass = 0; pass < 2; ++pass) {
                    wtmp[0] = leg.w_lock[0];
                    wtmp[nf - 1] = leg.w_lock[nf - 1];
                    for (int32_t f = 1; f < n_frames - 1; ++f) {
                        wtmp[static_cast<size_t>(f)] =
                            0.25 * leg.w_lock[static_cast<size_t>(f - 1)] +
                            0.50 * leg.w_lock[static_cast<size_t>(f)] +
                            0.25 * leg.w_lock[static_cast<size_t>(f + 1)];
                    }
                    leg.w_lock.swap(wtmp);
                }
            }
        }

        // Compute anchor target per contiguous stance segment and solve 2-bone IK
        std::vector<Vec3> targets = leg.pos;
        std::vector<double> ik_weights(nf, 0.0);

        int32_t f = 0;
        while (f < n_frames) {
            if (leg.w_lock[static_cast<size_t>(f)] > 1e-3) {
                const int32_t seg_start = f;
                double w_sum = 0.0;
                Vec3 anchor{0.0, 0.0, 0.0};
                while (f < n_frames && leg.w_lock[static_cast<size_t>(f)] > 1e-3) {
                    const double ww = leg.w_lock[static_cast<size_t>(f)] * leg.w_lock[static_cast<size_t>(f)];
                    anchor = anchor + leg.pos[static_cast<size_t>(f)] * ww;
                    w_sum += ww;
                    ++f;
                }
                const int32_t seg_end = f;
                if (w_sum > 1e-12) {
                    anchor = anchor * (1.0 / w_sum);
                    anchor.y = std::max(fy, anchor.y);
                    for (int32_t k = seg_start; k < seg_end; ++k) {
                        targets[static_cast<size_t>(k)] = anchor;
                        ik_weights[static_cast<size_t>(k)] = leg.w_lock[static_cast<size_t>(k)];
                    }
                }
            } else {
                ++f;
            }
        }

        // Also clamp any remaining foot penetration (e.g. when in_out_root == NULL)
        for (int32_t k = 0; k < n_frames; ++k) {
            if (leg.pos[static_cast<size_t>(k)].y < fy) {
                const double w_l = ik_weights[static_cast<size_t>(k)];
                Vec3 clamped = lerpVec3(leg.pos[static_cast<size_t>(k)], targets[static_cast<size_t>(k)], w_l);
                clamped.y = fy;
                targets[static_cast<size_t>(k)] = clamped;
                ik_weights[static_cast<size_t>(k)] = 1.0;
            }
        }

        for (int32_t k = 0; k < n_frames; ++k) {
            const double wk = ik_weights[static_cast<size_t>(k)];
            if (wk <= 1e-4) continue;
            float tgt[3] = {
                static_cast<float>(targets[static_cast<size_t>(k)].x),
                static_cast<float>(targets[static_cast<size_t>(k)].y),
                static_cast<float>(targets[static_cast<size_t>(k)].z)
            };
            float* f_rot = in_out_rots + static_cast<size_t>(k) * nj * 4;
            const float* f_root = in_out_root ? (in_out_root + static_cast<size_t>(k) * 3) : nullptr;
            solve2BoneIk(
                parents,
                rest_trans,
                rest_rot,
                n_joints,
                leg.thigh,
                leg.shin,
                leg.foot,
                tgt,
                nullptr,
                0,
                -1,
                static_cast<float>(wk),
                f_rot,
                f_root);
        }
    }

    // Pass 4: Final zero-penetration guard if root is mutable
    if (in_out_root) {
        sampleFootPositions();
        for (int32_t f = 0; f < n_frames; ++f) {
            double min_y = std::numeric_limits<double>::infinity();
            for (const auto& leg : legs) {
                if (leg.active) {
                    min_y = std::min(min_y, leg.pos[static_cast<size_t>(f)].y);
                }
            }
            if (min_y < fy) {
                const double delta = fy - min_y;
                in_out_root[static_cast<size_t>(f) * 3 + 1] =
                    static_cast<float>(static_cast<double>(in_out_root[static_cast<size_t>(f) * 3 + 1]) + delta);
            }
        }
    }

    alignClipHemispheres(in_out_rots, n_frames, n_joints);
}

// ============================================================================
// 11. Animation Quality Metrics
// ============================================================================
void clipMetrics(
    const int32_t*  parents,
    const float*    rest_trans,
    int32_t         n_joints,
    int32_t         foot_l,
    int32_t         foot_r,
    float           floor_y,
    const float*    rots,
    const float*    root_trans,
    const float*    times,
    int32_t         n_frames,
    B2mAnimMetrics* out_metrics) {
    out_metrics->max_joint_delta_deg = 0.0f;
    out_metrics->max_joint_vel_deg_s = 0.0f;
    out_metrics->max_pelvis_step_mm = 0.0f;
    out_metrics->max_pelvis_vel_m_s = 0.0f;
    out_metrics->loop_seam_rot_deg = 0.0f;
    out_metrics->loop_seam_pos_mm = 0.0f;
    out_metrics->max_floor_pen_mm = 0.0f;
    out_metrics->worst_joint_index = -1;
    out_metrics->worst_frame_index = -1;

    const size_t nj = static_cast<size_t>(n_joints);

    double max_j_deg = 0.0;
    double max_j_vel = 0.0;
    double max_p_mm = 0.0;
    double max_p_vel = 0.0;
    int32_t worst_j = (n_frames >= 2) ? 0 : -1;
    int32_t worst_f = (n_frames >= 2) ? 1 : -1;

    for (int32_t f = 1; f < n_frames; ++f) {
        double dt = 1.0 / 24.0;
        if (times) {
            dt = static_cast<double>(times[f]) - static_cast<double>(times[f - 1]);
            if (dt < 1e-6) dt = 1e-6;
        }
        for (int32_t j = 0; j < n_joints; ++j) {
            const Quat q0 = loadQuat(rots + (static_cast<size_t>(f - 1) * nj + static_cast<size_t>(j)) * 4);
            const Quat q1 = loadQuat(rots + (static_cast<size_t>(f) * nj + static_cast<size_t>(j)) * 4);
            const double deg = quatAngleDeg(q0, q1);
            const double vel = deg / dt;
            if (deg > max_j_deg) {
                max_j_deg = deg;
                worst_j = j;
                worst_f = f;
            }
            if (vel > max_j_vel) {
                max_j_vel = vel;
            }
        }
        if (root_trans) {
            const Vec3 r0 = loadVec3(root_trans + static_cast<size_t>(f - 1) * 3);
            const Vec3 r1 = loadVec3(root_trans + static_cast<size_t>(f) * 3);
            const double step_m = length(r1 - r0);
            const double step_mm = step_m * 1000.0;
            const double vel_m_s = step_m / dt;
            if (step_mm > max_p_mm) max_p_mm = step_mm;
            if (vel_m_s > max_p_vel) max_p_vel = vel_m_s;
        }
    }

    double seam_rot = 0.0;
    double seam_pos_mm = 0.0;
    if (n_frames >= 2) {
        for (int32_t j = 0; j < n_joints; ++j) {
            const Quat q0 = loadQuat(rots + static_cast<size_t>(j) * 4);
            const Quat qe = loadQuat(rots + (static_cast<size_t>(n_frames - 1) * nj + static_cast<size_t>(j)) * 4);
            seam_rot = std::max(seam_rot, quatAngleDeg(q0, qe));
        }
        if (root_trans) {
            const Vec3 r0 = loadVec3(root_trans);
            const Vec3 re = loadVec3(root_trans + static_cast<size_t>(n_frames - 1) * 3);
            seam_pos_mm = length(re - r0) * 1000.0;
        }
    }

    double max_pen_mm = 0.0;
    const bool has_fl = (foot_l >= 0 && foot_l < n_joints);
    const bool has_fr = (foot_r >= 0 && foot_r < n_joints);
    if ((has_fl || has_fr) && parents && rest_trans) {
        const std::vector<int32_t> topo = buildTopoOrder(parents, n_joints);
        const int32_t root_idx = findPrimaryRoot(parents, n_joints);
        const double fy = static_cast<double>(floor_y);
        std::vector<Transform> W(nj);
        for (int32_t f = 0; f < n_frames; ++f) {
            const float* f_rot = rots + static_cast<size_t>(f) * nj * 4;
            const float* f_root = root_trans ? (root_trans + static_cast<size_t>(f) * 3) : nullptr;
            evalFkSingle(parents, topo, root_idx, rest_trans, n_joints, f_rot, f_root, W);
            if (has_fl) {
                const double pen = (fy - W[static_cast<size_t>(foot_l)].t.y) * 1000.0;
                if (pen > max_pen_mm) max_pen_mm = pen;
            }
            if (has_fr) {
                const double pen = (fy - W[static_cast<size_t>(foot_r)].t.y) * 1000.0;
                if (pen > max_pen_mm) max_pen_mm = pen;
            }
        }
    }

    out_metrics->max_joint_delta_deg = static_cast<float>(max_j_deg);
    out_metrics->max_joint_vel_deg_s = static_cast<float>(max_j_vel);
    out_metrics->max_pelvis_step_mm = static_cast<float>(max_p_mm);
    out_metrics->max_pelvis_vel_m_s = static_cast<float>(max_p_vel);
    out_metrics->loop_seam_rot_deg = static_cast<float>(seam_rot);
    out_metrics->loop_seam_pos_mm = static_cast<float>(seam_pos_mm);
    out_metrics->max_floor_pen_mm = static_cast<float>(max_pen_mm);
    out_metrics->worst_joint_index = worst_j;
    out_metrics->worst_frame_index = worst_f;
}

} // namespace b2m::anim
