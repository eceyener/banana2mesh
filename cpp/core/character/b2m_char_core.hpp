// ============================================================================
// Banana2Mesh C++20 Parametric Character & Garment AutoFit Core
// Zero-dependency ISO C++20 (pure STL). MIT License.
// ============================================================================
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace b2m::char_core {

inline constexpr float PI = 3.14159265358979323846f;
inline constexpr float TAU = 2.0f * PI;

struct Vec2 {
  float x = 0.0f;
  float y = 0.0f;
};

struct Vec3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;

  Vec3() = default;
  Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}

  Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
  Vec3 operator/(float s) const { return {x / s, y / s, z / s}; }
  Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
  Vec3& operator-=(const Vec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
  Vec3& operator*=(float s) { x *= s; y *= s; z *= s; return *this; }
};

inline float dot(const Vec3& a, const Vec3& b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3 cross(const Vec3& a, const Vec3& b) {
  return {
      a.y * b.z - a.z * b.y,
      a.z * b.x - a.x * b.z,
      a.x * b.y - a.y * b.x,
  };
}

inline float lenSq(const Vec3& v) { return dot(v, v); }
inline float len(const Vec3& v) { return std::sqrt(std::max(0.0f, lenSq(v))); }

inline Vec3 normalize(const Vec3& v) {
  float l = len(v);
  return (l > 1e-8f) ? (v / l) : Vec3{0.0f, 1.0f, 0.0f};
}

inline float clampf(float x, float a, float b) {
  return x < a ? a : (x > b ? b : x);
}

inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }
inline Vec3 lerp3(const Vec3& a, const Vec3& b, float t) { return a + (b - a) * t; }

inline float smoothstep(float e0, float e1, float x) {
  float denom = e1 - e0;
  if (std::abs(denom) < 1e-8f) return x < e0 ? 0.0f : 1.0f;
  float t = clampf((x - e0) / denom, 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

inline float gauss(float x, float sigma) {
  float u = x / sigma;
  return std::exp(-0.5f * u * u);
}

// Rotate point by Euler angles (rx, ry, rz) in standard YXZ order
inline Vec3 rotYXZ(const Vec3& p, float rx, float ry, float rz) {
  float cz = std::cos(rz), sz = std::sin(rz);
  Vec3 a{p.x * cz - p.y * sz, p.x * sz + p.y * cz, p.z};
  float cx = std::cos(rx), sx = std::sin(rx);
  Vec3 b{a.x, a.y * cx - a.z * sx, a.y * sx + a.z * cx};
  float cy = std::cos(ry), sy = std::sin(ry);
  return {b.x * cy + b.z * sy, b.y, -b.x * sy + b.z * cy};
}

// ============================================================================
// Core Mesh Container with Smooth Normals, Taubin Smoothing & Gauss Winding
// ============================================================================
struct Mesh {
  std::vector<Vec3> pos;
  std::vector<Vec3> norm;
  std::vector<Vec2> uv;
  std::vector<uint32_t> idx;

  void clear() {
    pos.clear();
    norm.clear();
    uv.clear();
    idx.clear();
  }

  uint32_t addVert(const Vec3& p, const Vec2& t = {0.0f, 0.0f}) {
    uint32_t id = static_cast<uint32_t>(pos.size());
    pos.push_back(p);
    norm.push_back({0.0f, 1.0f, 0.0f});
    uv.push_back(t);
    return id;
  }

  void addTri(uint32_t a, uint32_t b, uint32_t c) {
    idx.push_back(a);
    idx.push_back(b);
    idx.push_back(c);
  }

  void addQuad(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    addTri(a, b, c);
    addTri(a, c, d);
  }

  void append(const Mesh& other);
  double signedVolume() const;
  void ensureOutwardWinding();
  void computeSmoothNormals(bool weldSeams = true);
  void computeFlatNormals();
  void taubinSmooth(
      int iterations,
      float lambda = 0.34f,
      float mu = -0.35f,
      const std::vector<float>* pinWeight = nullptr);
  void translate(const Vec3& d);
  void mirrorX();
  void transform(
      float tx, float ty, float tz,
      float rx, float ry, float rz,
      float sx, float sy, float sz);
};

// ============================================================================
// Parametric Character Body Specification (9 Anatomical Sliders)
// ============================================================================
struct BodyParams {
  int32_t gender = 0;            // 0 = Female, 1 = Male
  float height = 1.86f;          // Target height in meters (~1.86 F, ~1.94 M)
  float shoulder_width = 0.195f; // Half-shoulder span (~0.195 F, ~0.245 M)
  float bust_size = 1.02f;       // Bust fullness (0.0 .. 1.55)
  float bust_lift = 0.08f;       // Vertical lift balance (-0.15 .. 0.25)
  float waist_ratio = 0.96f;     // Waist slimness (0.75 .. 1.25)
  float hip_ratio = 1.04f;       // Hip fullness (0.80 .. 1.25)
  float chin_sharpness = 1.02f;  // V-line chin sharpness (0.50 .. 1.35)
  float leg_length_ratio = 1.0f; // Leg proportion multiplier (0.65 .. 1.35)
};

// ============================================================================
// Auto-Fit Solver Telemetry
// ============================================================================
struct AutoFitStats {
  int32_t vertices_processed = 0;
  int32_t penetrations_resolved = 0;
  float min_clearance_mm = 0.0f;
  float avg_clearance_mm = 0.0f;
};

// ============================================================================
// Joint Hierarchy & Attachment Rig Profile
// ============================================================================
struct RigProfile {
  int32_t gender = 0;
  float pelvisY = 0.945f;
  float neckY = 0.522f;
  float shoulderX = 0.134f;
  float shoulderY = 0.442f;
  float upperArmLen = 0.275f;
  float forearmLen = 0.245f;
  float hipX = 0.078f;
  float thighLen = 0.440f;
  float calfLen = 0.400f;
  float footHeight = 0.105f;
  float capeAnchorY = 0.478f;
  float capeAnchorZ = -0.105f;
  float wingAnchorX = 0.042f;
  float wingAnchorY = 0.415f;
  float wingAnchorZ = -0.115f;
  float height = 1.86f;
  float baseHeight = 1.86f;
  float heightScale = 1.0f;
  float shoulderWidth = 0.195f;
  float bustScale = 1.02f;
  float bustLift = 0.08f;
  float waistRatio = 0.96f;
  float hipRatio = 1.04f;
  float chinSharpness = 1.02f;
  float legLengthRatio = 1.0f;
};

// ============================================================================
// Spatial Hash Grid & Garment Auto-Fit Solver
// ============================================================================
Vec3 closestPointOnTriangle(
    const Vec3& p,
    const Vec3& a,
    const Vec3& b,
    const Vec3& c,
    float& uOut,
    float& vOut);

AutoFitStats autoFitGarmentToBody(
    Mesh& garment,
    const Mesh& body,
    float minClearance,
    float maxSnapDist,
    float stiffness,
    int smoothPasses,
    bool allowBustBridge);

// Standalone smooth ellipsoid normal transfer helper (stylized face shading)
std::vector<Vec3> computeTransferredEllipsoidNormals(
    const std::vector<Vec3>& positions,
    const Vec3& center,
    const Vec3& radii,
    float blend);

// ============================================================================
// Anatomical Body, Hair, Wardrobe & Wing Builders
// ============================================================================
Mesh buildHead(const BodyParams& bp);
Mesh buildTorso(const BodyParams& bp);
Mesh buildUpperArm(const BodyParams& bp, int side = 1);
Mesh buildForearm(const BodyParams& bp);
Mesh buildThigh(const BodyParams& bp, int side = 1);
Mesh buildCalfAndBoot(const BodyParams& bp);
Mesh buildBareCalfAndFoot(const BodyParams& bp, int side);
Mesh buildHand(const BodyParams& bp, int side, int pose);

// 8 sculpted layered hairstyles (styleId 0..7)
Mesh buildHair(const BodyParams& bp, int styleId);

// 6 dual-layer couture/armor garment sets (setId 0..5) + athletic wear
Mesh buildOutfitFabric(const BodyParams& bp, const Mesh& torsoBody, int setId, AutoFitStats* outStats = nullptr);
Mesh buildOutfitMetal(const BodyParams& bp, const Mesh& torsoBody, int setId);
Mesh buildCape(const BodyParams& bp, int styleId);
Mesh buildCapeClasp(const BodyParams& bp, int styleId);
Mesh buildCrown(const BodyParams& bp, int styleId);
Mesh buildArmGauntlet(const BodyParams& bp, int setId);

// Athletic showcase wear (auto-fitted to torso & thighs)
Mesh buildAthleticShortsPelvis(const BodyParams& bp, const Mesh& torsoBody);
Mesh buildAthleticShortsThigh(const BodyParams& bp, const Mesh& thighBody, int side);
Mesh buildAthleticTop(const BodyParams& bp, const Mesh& torsoBody);

// 5 articulated wing presets (wingStyle 0..4; returns Left +X wing)
Mesh buildWing(int wingStyle);

// Unified part dispatcher (used by C-ABI b2m_char_build_part)
Mesh buildNamedPart(
    const BodyParams& bp,
    const std::string& partName,
    int styleIdx,
    int poseFlag);

// Rig profile & JSON metadata builders
RigProfile computeRigProfile(const BodyParams& bp);
std::string rigProfileToJson(const BodyParams& bp);
std::string presetsToJson();

} // namespace b2m::char_core
