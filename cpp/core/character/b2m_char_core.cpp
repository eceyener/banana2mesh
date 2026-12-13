// ============================================================================
// Banana2Mesh C++20 Parametric Character & Garment AutoFit Core
// Zero-dependency ISO C++20 implementation (pure STL). MIT License.
// ============================================================================
#include "b2m_char_core.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace b2m::char_core {

// ============================================================================
// Mesh Method Implementations
// ============================================================================
void Mesh::append(const Mesh& other) {
  uint32_t base = static_cast<uint32_t>(pos.size());
  pos.insert(pos.end(), other.pos.begin(), other.pos.end());
  norm.insert(norm.end(), other.norm.begin(), other.norm.end());
  uv.insert(uv.end(), other.uv.begin(), other.uv.end());
  idx.reserve(idx.size() + other.idx.size());
  for (uint32_t i : other.idx) idx.push_back(base + i);
}

double Mesh::signedVolume() const {
  double vol = 0.0;
  for (size_t i = 0; i + 2 < idx.size(); i += 3) {
    const Vec3& a = pos[idx[i]];
    const Vec3& b = pos[idx[i + 1]];
    const Vec3& c = pos[idx[i + 2]];
    vol += static_cast<double>(dot(a, cross(b, c))) / 6.0;
  }
  return vol;
}

void Mesh::ensureOutwardWinding() {
  if (signedVolume() < -1e-9) {
    for (size_t i = 0; i + 2 < idx.size(); i += 3) {
      std::swap(idx[i + 1], idx[i + 2]);
    }
  }
}

void Mesh::computeSmoothNormals(bool weldSeams) {
  norm.assign(pos.size(), {0.0f, 0.0f, 0.0f});
  for (size_t i = 0; i + 2 < idx.size(); i += 3) {
    uint32_t i0 = idx[i], i1 = idx[i + 1], i2 = idx[i + 2];
    if (i0 >= pos.size() || i1 >= pos.size() || i2 >= pos.size()) continue;
    Vec3 fn = cross(pos[i1] - pos[i0], pos[i2] - pos[i0]);
    norm[i0] += fn;
    norm[i1] += fn;
    norm[i2] += fn;
  }
  if (weldSeams && !pos.empty()) {
    struct KeyHash {
      size_t operator()(const std::array<int, 3>& k) const noexcept {
        return (size_t(k[0]) * 73856093u) ^ (size_t(k[1]) * 19349663u) ^ (size_t(k[2]) * 83492791u);
      }
    };
    std::unordered_map<std::array<int, 3>, Vec3, KeyHash> acc;
    acc.reserve(pos.size());
    auto keyOf = [](const Vec3& p) -> std::array<int, 3> {
      return {
          int(std::round(p.x * 2000.0f)),
          int(std::round(p.y * 2000.0f)),
          int(std::round(p.z * 2000.0f)),
      };
    };
    for (size_t i = 0; i < pos.size(); ++i) acc[keyOf(pos[i])] += norm[i];
    for (size_t i = 0; i < pos.size(); ++i) norm[i] = normalize(acc[keyOf(pos[i])]);
  } else {
    for (auto& n : norm) n = normalize(n);
  }
}

void Mesh::computeFlatNormals() {
  std::vector<Vec3> npos, nnorm;
  std::vector<Vec2> nuv;
  std::vector<uint32_t> nidx;
  npos.reserve(idx.size());
  nnorm.reserve(idx.size());
  nuv.reserve(idx.size());
  nidx.reserve(idx.size());
  for (size_t i = 0; i + 2 < idx.size(); i += 3) {
    const Vec3& a = pos[idx[i]];
    const Vec3& b = pos[idx[i + 1]];
    const Vec3& c = pos[idx[i + 2]];
    Vec3 fn = normalize(cross(b - a, c - a));
    uint32_t base = static_cast<uint32_t>(npos.size());
    npos.push_back(a); npos.push_back(b); npos.push_back(c);
    nnorm.push_back(fn); nnorm.push_back(fn); nnorm.push_back(fn);
    nuv.push_back(uv[idx[i]]); nuv.push_back(uv[idx[i + 1]]); nuv.push_back(uv[idx[i + 2]]);
    nidx.push_back(base); nidx.push_back(base + 1); nidx.push_back(base + 2);
  }
  pos = std::move(npos);
  norm = std::move(nnorm);
  uv = std::move(nuv);
  idx = std::move(nidx);
}

void Mesh::taubinSmooth(int iterations, float lambda, float mu, const std::vector<float>* pinWeight) {
  const size_t N = pos.size();
  if (N == 0 || iterations <= 0) return;
  std::vector<std::vector<uint32_t>> adj(N);
  struct KeyHash {
    size_t operator()(const std::array<int, 3>& k) const noexcept {
      return (size_t(k[0]) * 73856093u) ^ (size_t(k[1]) * 19349663u) ^ (size_t(k[2]) * 83492791u);
    }
  };
  std::unordered_map<std::array<int, 3>, uint32_t, KeyHash> canon;
  canon.reserve(N);
  std::vector<uint32_t> rep(N);
  auto keyOf = [](const Vec3& p) -> std::array<int, 3> {
    return {
        int(std::round(p.x * 2000.0f)),
        int(std::round(p.y * 2000.0f)),
        int(std::round(p.z * 2000.0f)),
    };
  };
  for (uint32_t i = 0; i < N; ++i) {
    auto k = keyOf(pos[i]);
    auto it = canon.find(k);
    if (it == canon.end()) {
      canon[k] = i;
      rep[i] = i;
    } else {
      rep[i] = it->second;
    }
  }
  for (size_t i = 0; i + 2 < idx.size(); i += 3) {
    uint32_t t[3] = {rep[idx[i]], rep[idx[i + 1]], rep[idx[i + 2]]};
    for (int e = 0; e < 3; ++e) {
      uint32_t u = t[e], v = t[(e + 1) % 3];
      if (u != v) {
        adj[u].push_back(v);
        adj[v].push_back(u);
      }
    }
  }
  for (auto& nb : adj) {
    std::sort(nb.begin(), nb.end());
    nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
  }

  std::vector<Vec3> tmp(N);
  auto step = [&](float w) {
    for (size_t i = 0; i < N; ++i) {
      uint32_t r = rep[i];
      if (adj[r].empty()) {
        tmp[i] = pos[r];
        continue;
      }
      float mobility = pinWeight ? (1.0f - clampf((*pinWeight)[i], 0.0f, 1.0f)) : 1.0f;
      Vec3 avg{0.0f, 0.0f, 0.0f};
      for (uint32_t nb : adj[r]) avg += pos[nb];
      avg *= (1.0f / static_cast<float>(adj[r].size()));
      tmp[i] = pos[r] + (avg - pos[r]) * (w * mobility);
    }
    for (size_t i = 0; i < N; ++i) pos[i] = tmp[rep[i]];
  };
  for (int it = 0; it < iterations; ++it) {
    step(lambda);
    step(mu);
  }
}

void Mesh::translate(const Vec3& d) {
  for (auto& p : pos) p += d;
}

void Mesh::mirrorX() {
  for (auto& p : pos) p.x = -p.x;
  for (auto& n : norm) n.x = -n.x;
  for (size_t i = 0; i + 2 < idx.size(); i += 3) {
    std::swap(idx[i + 1], idx[i + 2]);
  }
}

void Mesh::transform(
    float tx, float ty, float tz,
    float rx, float ry, float rz,
    float sx, float sy, float sz) {
  for (auto& p : pos) {
    Vec3 q{p.x * sx, p.y * sy, p.z * sz};
    p = rotYXZ(q, rx, ry, rz) + Vec3{tx, ty, tz};
  }
  computeSmoothNormals(true);
}

// Helper: Build closed smooth lofted tube along ring cross-sections
static void addLoftRings(
    Mesh& m,
    const std::vector<std::vector<Vec3>>& rings,
    const std::vector<std::vector<Vec2>>& ringUvs,
    bool capBottom,
    bool capTop) {
  if (rings.size() < 2) return;
  const size_t nRings = rings.size();
  const size_t nCols = rings[0].size(); // includes wrap column (last == first)
  uint32_t base = static_cast<uint32_t>(m.pos.size());

  for (size_t r = 0; r < nRings; ++r) {
    for (size_t c = 0; c < nCols; ++c) {
      m.addVert(rings[r][c], ringUvs[r][c]);
    }
  }
  for (size_t r = 0; r + 1 < nRings; ++r) {
    for (size_t c = 0; c + 1 < nCols; ++c) {
      uint32_t a = base + uint32_t(r * nCols + c);
      uint32_t b = a + 1;
      uint32_t d = base + uint32_t((r + 1) * nCols + c);
      uint32_t e = d + 1;
      // Check outward winding later; standard counter-clockwise when angle increases around +Y
      m.addTri(a, d, b);
      m.addTri(b, d, e);
    }
  }
  if (capBottom) {
    Vec3 ctr{0, 0, 0};
    for (size_t c = 0; c + 1 < nCols; ++c) ctr += rings[0][c];
    ctr *= (1.0f / float(nCols - 1));
    uint32_t ci = m.addVert(ctr, ringUvs[0][0]);
    for (size_t c = 0; c + 1 < nCols; ++c) {
      m.addTri(ci, base + uint32_t(c), base + uint32_t(c + 1));
    }
  }
  if (capTop) {
    Vec3 ctr{0, 0, 0};
    size_t last = nRings - 1;
    for (size_t c = 0; c + 1 < nCols; ++c) ctr += rings[last][c];
    ctr *= (1.0f / float(nCols - 1));
    uint32_t ci = m.addVert(ctr, ringUvs[last][0]);
    uint32_t rowBase = base + uint32_t(last * nCols);
    for (size_t c = 0; c + 1 < nCols; ++c) {
      m.addTri(ci, rowBase + uint32_t(c + 1), rowBase + uint32_t(c));
    }
  }
}

// Helper: Sculpted Curved Tapered Tube along a 3D spine (used for fingers, hair locks, limbs, filigree)
static void addSplineTube(
    Mesh& m,
    const std::vector<Vec3>& centers,
    const std::vector<Vec2>& radii, // rx (local right), rz (local forward)
    const std::vector<Vec3>& refDirs,
    int radialSegs,
    bool capStart,
    bool capEnd,
    Vec2 uvConst = {0.05f, 0.05f},
    bool useLengthUv = false,
    float almondSharp = 0.0f) {
  const size_t n = centers.size();
  if (n < 2) return;
  std::vector<std::vector<Vec3>> rings(n);
  std::vector<std::vector<Vec2>> uvs(n);

  for (size_t i = 0; i < n; ++i) {
    Vec3 tang;
    if (i == 0) tang = normalize(centers[1] - centers[0]);
    else if (i == n - 1) tang = normalize(centers[n - 1] - centers[n - 2]);
    else tang = normalize(centers[i + 1] - centers[i - 1]);

    Vec3 ref = (i < refDirs.size()) ? refDirs[i] : Vec3{0, 0, 1};
    Vec3 right = cross(ref, tang);
    if (lenSq(right) < 1e-6f) right = cross(Vec3{1, 0, 0}, tang);
    right = normalize(right);
    Vec3 fwd = normalize(cross(tang, right));

    float vCoord = useLengthUv ? float(i) / float(n - 1) : uvConst.y;
    rings[i].resize(radialSegs + 1);
    uvs[i].resize(radialSegs + 1);
    for (int j = 0; j <= radialSegs; ++j) {
      float u = float(j) / float(radialSegs);
      float a = u * TAU;
      float ca = std::cos(a), sa = std::sin(a);
      // Optional crisp almond / diamond ridge (great for anime hair locks!)
      float sharpMod = 1.0f;
      if (almondSharp > 0.0f) {
        sharpMod = 1.0f - almondSharp * 0.28f * std::pow(std::abs(sa), 1.4f);
      }
      Vec3 p = centers[i] + right * (ca * radii[i].x * sharpMod) + fwd * (sa * radii[i].y);
      rings[i][j] = p;
      uvs[i][j] = useLengthUv ? Vec2{u, vCoord} : uvConst;
    }
  }
  Mesh sub;
  addLoftRings(sub, rings, uvs, capStart, capEnd);
  sub.ensureOutwardWinding();
  m.append(sub);
}

// ============================================================================
// 1. SCULPTED ANIME HEAD (V-Line Chin, Cheek Sweep, Dainty Nose, Lips, Ears, Neck)
//    Origin (0, 0, 0) is at NECK BASE pivot (joins smoothly onto upper torso)
// ============================================================================
// Smooth 2-line contour with initial angle alpha1 (rad), angle ratio eta = alpha2 / alpha1,
// normalized corner breakpoint tCorner in (0, 1), and hyperbolic smoothing term eps > 0.
// Satisfies F(0) == 0, F'(t) -> tan(alpha1) for t << tCorner (Line 1: Temple -> Jaw-Neck Corner),
// and F'(t) -> tan(eta * alpha1) for t >> tCorner (Line 2: Jaw-Neck Corner -> Chin Tip).
static inline float twoLineSmoothAngle(float t, float alpha1, float eta, float tCorner, float eps) {
  const float m1 = std::tan(alpha1);
  const float m2 = std::tan(clampf(eta * alpha1, 0.05f, 1.44f));
  auto softK = [eps](float u) -> float {
    return 0.5f * (u + std::sqrt(u * u + eps * eps));
  };
  const float cornerBlend = softK(t - tCorner) - softK(-tCorner);
  return m1 * t + (m2 - m1) * cornerBlend;
}

Mesh buildHead(const BodyParams& bp) {
  const bool fem = (bp.gender == 0);
  const float chinSharp = clampf(bp.chin_sharpness, 0.5f, 1.35f);

  // ---- EXACT CANONICAL ANIME HEAD METRICS (W/H = 0.71, D/H = 0.88, Graceful Neck!) ----
  const float yChin = fem ? 0.064f : 0.068f;   // Exact chin tip above neck-base pivot (0,0,0)
  const float H     = fem ? 0.236f : 0.248f;   // Total Chin-to-Crown height
  const float Wx    = fem ? 0.084f : 0.088f;   // Max half-width at temple/parietal (W/H = 0.712 F, 0.710 M)
  const float Z0    = fem ? 0.094f : 0.098f;   // Vertical facial reference plane (forehead/glabella)
  const float Zback = fem ? 0.112f : 0.118f;   // Occiput rear cranium radius
  const float scale = H / 0.236f;

  // Anatomical neck anchor (flares cleanly onto evalTorsoSurface collar rx=0.043 F / 0.054 M at y=0!)
  const float rNeckTopX = fem ? 0.0365f : 0.0465f;
  const float rNeckTopZ = fem ? 0.0390f : 0.0485f;
  const float zNeckTopC = fem ? -0.020f : -0.021f;

  // ---- EXACT 2-LINE + ANGLE RATIO (eta) + HYPERBOLIC SMOOTHING (eps) JAW PARAMETERS ----
  // Line 1: Temple (Y = Y_temple) -> Gonial Jaw Corner (Y = Y_gon, right at mouth level below ear!)
  // Line 2: Gonial Jaw Corner (Y = Y_gon) -> Chin Pad (Y = 0.0, softly rounded C2 chin arc!)
  // Refined for stylized high-resolution character close-up rendering
  const float Y_temple = 0.54f;
  const float Y_gon    = fem ? 0.198f : 0.184f;
  const float tGon     = (Y_temple - Y_gon) / Y_temple; // 0.633 (F), 0.659 (M)
  const float alpha1   = fem ? 0.192f : 0.146f;         // Sleeker anime cheek descent (F) / chiseled plane (M)
  const float etaFront = (fem ? 4.62f : 5.65f) * (0.90f + 0.10f * chinSharp); // Crisp modern V-line mandible
  const float epsFront = (fem ? 0.152f : 0.098f) / (0.88f + 0.12f * chinSharp);
  const float jawDropSpan = Y_temple * H;

  // True 3D anatomical azimuth of the Gonial Corner (directly beneath the earlobe, z ~ -0.005m!)
  const float thetaGon = 1.62f;

  Mesh head;
  const int nHead = 60;
  const int nNeck = 22;
  const int nTotal = nHead + nNeck;
  const int nLon = 64;
  std::vector<std::vector<Vec3>> rings(nTotal + 1);
  std::vector<std::vector<Vec2>> uvs(nTotal + 1);

  for (int iy = 0; iy <= nHead; ++iy) {
    float v = float(iy) / float(nHead);
    float Ybase = std::cos(lerpf(0.016f, PI * 0.5f, v));
    float wRim  = smoothstep(0.54f, 1.00f, v);

    rings[iy].resize(nLon + 1);
    uvs[iy].resize(nLon + 1);

    for (int ix = 0; ix <= nLon; ++ix) {
      float uFrac = float(ix) / float(nLon);
      float theta = (uFrac - 0.5f) * TAU; // 0 = FRONT (+Z), +/-PI/2 = sides, +/-PI = BACK (-Z)
      float st = std::sin(theta);
      float ct = std::cos(theta);
      float absT = std::abs(theta);

      // ---- A. EXACT 3D MANDIBULAR RIM HEIGHT Y_rim(theta) ----
      // Gently rounded chin pad near theta=0 -> straight ~24 deg diagonal jawline to Gonial Corner -> nape!
      float zFracRaw = clampf((1.0f - ct) / (1.0f - std::cos(thetaGon)), 0.0f, 1.0f);
      float zFracToGon = std::pow(zFracRaw, 1.14f); // Clean delicate chin bottom without V-beak
      float napeLift = smoothstep(thetaGon, PI, absT) * 0.028f;
      float Yrim = Y_gon * zFracToGon + napeLift;

      // Monotonic exact normalized height Y in [Yrim, 1.0] (100% level across crown & eyes!)
      float Y = Ybase + (1.0f - Ybase) * (Yrim * wRim);
      float yWorld = yChin + Y * H;

      // ---- B. EXACT LATERAL HALF-WIDTH Rx(Y): CROWN ELLIPSE + 2-LINE ANGLE-RATIO MANDIBLE ----
      float Rx = 0.0f;
      if (Y >= Y_temple) {
        float s = clampf((Y - Y_temple) / (1.0f - Y_temple), 0.0f, 1.0f);
        float dome = std::sqrt(std::max(0.0f, 1.0f - s * s));
        Rx = Wx * dome * (1.0f + 0.038f * s * (1.0f - s * s));
      } else {
        float t = clampf((Y_temple - Y) / Y_temple, 0.0f, 1.0f);
        float tEff = 0.5f * (t + std::sqrt(t * t + 0.052f * 0.052f)) - 0.026f;
        float inward = jawDropSpan * twoLineSmoothAngle(std::max(0.0f, tEff), alpha1, etaFront, tGon, epsFront);
        // Smooth C2 chin-pad minimum (delicate porcelain chin F / sharp hunter chin M)
        float rChinMin = fem ? 0.0138f : 0.0205f;
        float diff = (Wx - inward) - rChinMin;
        float epsChin = fem ? 0.0110f : 0.0105f;
        Rx = rChinMin + 0.5f * (diff + std::sqrt(diff * diff + epsChin * epsChin));
      }
      Rx *= (1.0f - 0.024f * gauss(Y - 0.60f, 0.09f) * gauss(absT - 1.18f, 0.34f));

      // ---- C. EXACT FRONT-BACK DEPTH Rz(Y) - E-LINE VERTICAL FACE + SEAMLESS NAPE ----
      float RzFront = 0.0f;
      if (Y >= 0.56f) {
        float s = clampf((Y - 0.56f) / 0.44f, 0.0f, 1.0f);
        RzFront = Z0 * std::sqrt(std::max(0.0f, 1.0f - s * s));
      } else {
        float tFace = (0.56f - Y) / 0.56f;
        float chinBottomCurl = smoothstep(0.044f, 0.000f, Y) * 0.0052f;
        RzFront = Z0 - 0.0040f * tFace - chinBottomCurl;
      }

      float RzBack = 0.0f;
      const float RzNape = -zNeckTopC + rNeckTopZ + 0.003f;
      if (Y >= 0.56f) {
        float s = clampf((Y - 0.56f) / 0.44f, 0.0f, 1.0f);
        RzBack = Zback * std::sqrt(std::max(0.0f, 1.0f - s * s));
      } else {
        float uBack = smoothstep(0.56f, Y_gon + 0.025f, Y);
        RzBack = lerpf(Zback, RzNape, std::pow(uBack, 1.38f));
      }

      float frontMix = smoothstep(-0.18f, 0.22f, ct);
      float Rz = lerpf(RzBack, RzFront, frontMix);
      float facePlanar = smoothstep(0.68f, 0.42f, Y) * smoothstep(0.00f, 0.12f, Y);
      float sSign = (st >= 0.0f) ? 1.0f : -1.0f;
      float cSign = (ct >= 0.0f) ? 1.0f : -1.0f;
      float stShape = lerpf(st, sSign * std::pow(std::abs(st), 0.94f), facePlanar * 0.55f);
      float ctShape = lerpf(ct, cSign * std::pow(std::abs(ct), 0.89f), facePlanar * frontMix * 0.65f);

      float x = stShape * Rx;
      float z = ctShape * Rz;

      // Smooth mastoid skull-base tuck behind ear (|theta| > 1.52) -> ZERO under-ear shelf!
      float mastoidMask = smoothstep(0.42f, Yrim, Y) * smoothstep(1.52f, 2.08f, absT);
      x = lerpf(x, st * (rNeckTopX + 0.003f), mastoidMask * 0.88f);
      z = lerpf(z, zNeckTopC + ct * (rNeckTopZ + 0.003f), mastoidMask * 0.65f);

      // ---- D. EXACT ANALYTICAL 3D FACIAL FEATURES (Aligned 1:1 with UV Atlas!) ----
      // Canonical anime vertical thirds:
      // Female: eye=0.412, nose=0.268, mouth=0.146 | Male: eye=0.432, nose=0.278, mouth=0.154
      float frontMask = smoothstep(0.06f, 0.72f, ct);
      float eyeYNorm  = fem ? 0.412f : 0.432f;
      float noseYNorm = fem ? 0.268f : 0.278f;
      float mouthYNorm = fem ? 0.146f : 0.154f;

      // 1. Subtle Brow Ridge & Crisp Nasion Saddle right at eye level
      float browRidge = gauss(Y - (eyeYNorm + (fem ? 0.092f : 0.072f)), 0.038f) * gauss(theta, 0.72f) * frontMask;
      float nasionDip = gauss(Y - (eyeYNorm + 0.014f), 0.038f) * gauss(theta, 0.165f) * frontMask;
      z += (fem ? 0.0018f : 0.0044f) * browRidge;
      z -= (fem ? 0.0048f : 0.0054f) * nasionDip;

      // 2. Orbital Eye Sockets (centered EXACTLY on the 2D painted eyes!)
      for (float es : {-1.0f, 1.0f}) {
        float dtEye = theta - es * (fem ? 0.415f : 0.405f);
        float orbit = gauss(Y - eyeYNorm, 0.058f) * gauss(dtEye, 0.245f);
        float upperLid = gauss(Y - (eyeYNorm + 0.042f), 0.019f) * gauss(dtEye, 0.225f);
        z -= (fem ? 0.0046f : 0.0070f) * orbit * frontMask;
        z += (fem ? 0.0020f : 0.0030f) * upperLid * frontMask;
      }
      float zygoma = gauss(Y - (eyeYNorm - 0.070f), 0.066f) * gauss(absT - 0.67f, 0.27f);
      float subMalar = gauss(Y - (eyeYNorm - 0.146f), 0.055f) * gauss(absT - 0.84f, 0.27f);
      z += ((fem ? 0.0038f : 0.0025f) * zygoma - (fem ? 0.0017f : 0.0024f) * subMalar) * frontMask;

      // 3. Refined Petite 3D Anime Nose (Soft Dainty Female Tip / Crisp Straight Male Tip!)
      float noseBridge = gauss(theta, fem ? 0.054f : 0.064f)
                       * smoothstep(eyeYNorm + 0.014f, eyeYNorm - 0.048f, Y)
                       * smoothstep(noseYNorm - 0.032f, noseYNorm + 0.022f, Y);
      float noseDorsum = gauss(theta, fem ? 0.052f : 0.062f) * gauss(Y - lerpf(noseYNorm, eyeYNorm, 0.44f), 0.050f);
      float noseTip    = gauss(theta, fem ? 0.062f : 0.072f) * gauss(Y - noseYNorm, 0.034f);
      float noseAlae   = (gauss(theta - 0.076f, 0.026f) + gauss(theta + 0.076f, 0.026f)) * gauss(Y - (noseYNorm - 0.022f), 0.016f);
      float subnasale  = gauss(theta, 0.115f) * gauss(Y - (noseYNorm - 0.044f), 0.021f);
      float philtrum   = gauss(theta, 0.044f) * gauss(Y - (mouthYNorm + 0.052f), 0.021f);
      z += ((fem ? 0.0056f : 0.0090f) * noseBridge
          + (fem ? 0.0013f : 0.0018f) * noseDorsum
          + (fem ? 0.0108f : 0.0142f) * noseTip
          + (fem ? 0.0012f : 0.0020f) * noseAlae
          - 0.0018f * subnasale
          - 0.0010f * philtrum) * frontMask;
      yWorld += (fem ? 0.0020f : 0.0005f) * noseTip * frontMask;

      // 4. Sculptural Ricketts E-Line 3D Anime Lips & Soft Chin Pogonion!
      float mouthEnv = gauss(theta, fem ? 0.225f : 0.255f) * frontMask;
      float cupid = 0.80f + 0.24f * (gauss(theta - 0.060f, 0.046f) + gauss(theta + 0.060f, 0.046f));
      float upperLip   = gauss(Y - (mouthYNorm + 0.024f), 0.018f) * mouthEnv * cupid;
      float lipLine    = gauss(Y - mouthYNorm, 0.0092f) * mouthEnv;
      float lowerLip   = gauss(Y - (mouthYNorm - 0.025f), 0.020f) * gauss(theta, fem ? 0.175f : 0.215f) * frontMask;
      float mentolab   = gauss(Y - (mouthYNorm - 0.062f), 0.023f) * gauss(theta, 0.23f) * frontMask;
      float chinPog    = gauss(Y - 0.042f, 0.035f) * gauss(theta, fem ? 0.34f : 0.40f) * frontMask;
      z += ((fem ? 0.0054f : 0.0038f) * upperLip
          - (fem ? 0.0025f : 0.0022f) * lipLine
          + (fem ? 0.0046f : 0.0033f) * lowerLip
          - (fem ? 0.0030f : 0.0035f) * mentolab
          + (fem ? 0.0022f : 0.0046f) * chinPog);

      rings[iy][ix] = {x, yWorld, z};

      // ---- E. EXACT LINEAR-Y FRONTAL FACE UV MAPPING (1:1 Mathematical Alignment with Atlas!) ----
      if (ct > 0.08f && Y < 0.88f) {
        float xNorm = lerpf(x / Wx, theta / 1.28f, 0.38f);
        float fu = 0.5f + xNorm * 0.44f;
        float fv = 0.08f + 0.88f * Y;
        float edgeBlend = smoothstep(0.08f, 0.30f, ct);
        fu = lerpf(0.01f, clampf(fu, 0.05f, 0.95f), edgeBlend);
        fv = lerpf(0.02f, clampf(fv, 0.04f, 0.96f), edgeBlend);
        uvs[iy][ix] = {fu, fv};
      } else {
        uvs[iy][ix] = {0.01f, 0.02f};
      }
    }
  }

  // ---- F. UNIFIED 2-LINE + SMOOTHING-TERM CERVICOMENTAL JAW-TO-NECK JUNCTION ----
  {
    const float uCorner = 0.32f;
    for (int k = 1; k <= nNeck; ++k) {
      int iy = nHead + k;
      float u = float(k) / float(nNeck);
      rings[iy].resize(nLon + 1);
      uvs[iy].resize(nLon + 1);

      float tShaft = clampf((u - uCorner) / (1.0f - uCorner), 0.0f, 1.0f);
      float midWaist = 1.0f - 0.044f * std::sin(tShaft * PI);

      for (int ix = 0; ix <= nLon; ++ix) {
        float uFrac = float(ix) / float(nLon);
        float theta = (uFrac - 0.5f) * TAU;
        float st = std::sin(theta);
        float ct = std::cos(theta);
        float absT = std::abs(theta);

        const Vec3 p0 = rings[nHead][ix];

        float epsNeck = lerpf(0.140f, fem ? 0.084f : 0.070f, smoothstep(0.0f, 0.78f, ct));
        auto softNeckK = [epsNeck](float w) -> float {
          return 0.5f * (w + std::sqrt(w * w + epsNeck * epsNeck));
        };
        float k0 = softNeckK(-uCorner);

        float yHyoidFront = yChin + (fem ? 0.010f : 0.011f);
        float yHyoidSide  = yChin + Y_gon * H - (fem ? 0.017f : 0.018f);
        float y1 = lerpf(yHyoidSide, yHyoidFront, smoothstep(-0.20f, 0.82f, ct));
        Vec3 p1{st * rNeckTopX, y1, zNeckTopC + ct * rNeckTopZ};

        // Collar Base Ring P2(theta) flaring smoothly into clavicles & trapezius shoulder slope!
        float trapFlare = (fem ? 0.0048f : 0.0065f) * std::pow(std::abs(st), 1.4f);
        float rx2 = (fem ? 0.052f : 0.064f) + trapFlare;
        float rz2 = fem ? 0.047f : 0.058f;
        float zCenter2 = -0.010f;
        Vec3 p2{st * rx2, -0.048f, zCenter2 + ct * rz2};

        Vec3 v1 = (p1 - p0) * (1.0f / uCorner);
        Vec3 v2 = (p2 - p1) * (1.0f / (1.0f - uCorner));
        float kBlend = softNeckK(u - uCorner) - k0;
        Vec3 pos = p0 + v1 * u + (v2 - v1) * kBlend;

        float scm = gauss(absT - lerpf(1.05f, 0.35f, tShaft), 0.28f) * std::sin(tShaft * PI);
        float clavBaseFlare = smoothstep(0.68f, 1.0f, tShaft);
        float sternalHollow = clavBaseFlare * gauss(theta, 0.28f) * smoothstep(0.25f, 0.90f, ct);
        float radialScale = midWaist * (1.0f + (fem ? 0.030f : 0.056f) * scm);
        float shaftMask = smoothstep(uCorner * 0.85f, uCorner + 0.18f, u);
        float zAxis = lerpf(zNeckTopC, zCenter2, tShaft);
        pos.x = lerpf(pos.x, pos.x * radialScale, shaftMask);
        pos.z = lerpf(pos.z, zAxis + (pos.z - zAxis) * radialScale, shaftMask) - (fem ? 0.0024f : 0.0032f) * sternalHollow;

        rings[iy][ix] = pos;

        // Crisp iconic Anime V-Shaped Jaw-on-Neck Cast Shadow AO (reaches cleanly below front chin!)
        float frontVReach = lerpf(0.34f, 0.78f, smoothstep(-0.25f, 0.92f, ct));
        float jawShadowAO = smoothstep(frontVReach, 0.08f, u) * smoothstep(-0.55f, 0.32f, ct);
        uvs[iy][ix] = {0.01f, 0.06f + 0.88f * jawShadowAO};
      }
    }
  }

  addLoftRings(head, rings, uvs, true, true);
  head.ensureOutwardWinding();
  head.taubinSmooth(1, 0.12f, -0.13f);
  const size_t headAndNeckVertCount = head.pos.size();

  // ---- G. DELICATE TUCKED ANIME EARS (Sculpted Helix Rim, Concha Hollow & Dainty Tapered Lobe!) ----
  for (int side : {-1, 1}) {
    Mesh ear;
    const int eLat = 14, eLon = 16;
    std::vector<std::vector<Vec3>> erings(eLat + 1);
    std::vector<std::vector<Vec2>> euvs(eLat + 1);
    for (int iy = 0; iy <= eLat; ++iy) {
      float p = float(iy) / float(eLat) * PI;
      float sp = std::sin(p), cp = std::cos(p);
      // Graceful tapered lower anime earlobe + softly rounded upper helix
      float lobeTaper = (cp < -0.25f) ? lerpf(1.0f, 0.70f, smoothstep(-0.25f, -0.95f, cp)) : 1.0f;
      erings[iy].resize(eLon + 1);
      euvs[iy].resize(eLon + 1);
      for (int ix = 0; ix <= eLon; ++ix) {
        float a = float(ix) / float(eLon) * TAU;
        float ca = std::cos(a), sa = std::sin(a);
        float ex = ca * sp * 0.0068f * lobeTaper;
        float ey = cp * 0.0230f * scale;
        float ez = sa * sp * 0.0138f * scale * lobeTaper;
        // Subtle front concha depression + crisp outer helix rim contour
        float concha = smoothstep(0.05f, 0.85f, sa) * gauss(cp - 0.05f, 0.48f);
        float helixRim = gauss(sa - 0.88f, 0.24f) * smoothstep(-0.35f, 0.55f, cp);
        ex -= side * 0.0034f * concha;
        ex += side * 0.0014f * helixRim;
        ez *= (1.0f + 0.18f * cp);
        Vec3 pt = rotYXZ({ex, ey, ez}, 0.07f, -side * 0.24f, side * (fem ? 0.18f : 0.15f));
        pt += Vec3{side * (Wx * 0.822f), yChin + 0.34f * H, -0.008f * scale};
        erings[iy][ix] = pt;
        euvs[iy][ix] = {0.01f, 0.02f};
      }
    }
    addLoftRings(ear, erings, euvs, true, true);
    ear.ensureOutwardWinding();
    head.append(ear);
  }

  head.computeSmoothNormals(true);

  // ---- H. STYLIZED TRANSFERRED SMOOTH-ELLIPSOID FACE NORMALS ----
  // Eliminates plastic dark shading smudges on nose bridge sides & lip crease in Front/3/4 views
  // while preserving 100% real 3D silhouette and crisp geometric jaw/neck/ear shading!
  const float faceCenterY = yChin + 0.44f * H;
  for (size_t i = 0; i < headAndNeckVertCount; ++i) {
    const Vec3& p = head.pos[i];
    if (head.uv[i].x > 0.06f && p.z > 0.015f) {
      float Yn = clampf((p.y - yChin) / H, 0.0f, 1.0f);
      // Smoothly cover forehead/eyes/nose/cheeks/lips, fading cleanly to 0 at jaw rim (Yn < 0.06)
      float maskY = smoothstep(0.055f, 0.15f, Yn) * smoothstep(0.85f, 0.68f, Yn);
      float maskZ = smoothstep(0.015f, 0.052f, p.z);
      float blend = maskY * maskZ * 0.85f;
      Vec3 nEllip = normalize(Vec3{p.x / (Wx * 1.08f), (p.y - faceCenterY) / (H * 0.62f), (p.z + 0.010f) / (Z0 * 1.05f)});
      head.norm[i] = normalize(lerp3(head.norm[i], nEllip, blend));
    }
  }

  return head;
}

// ============================================================================
// 2. FINE-ART C^2 ANATOMICAL TORSO (Suprasternal Notch -> Clavicles -> Teardrop Bust ->
//    Costal Ribcage -> Oblique Waist -> Navel -> Iliac Hips -> Spine Furrow & Glutes!)
// ============================================================================
struct TorsoProfile {
  float y;
  float rx;
  float rzFront;
  float rzBack;
  float zCenter;
};

static Vec3 evalTorsoSurface(const BodyParams& bp, float v, float theta) {
  const bool fem = (bp.gender == 0);
  const float wR = clampf(bp.waist_ratio, 0.75f, 1.25f);
  const float hR = clampf(bp.hip_ratio, 0.80f, 1.25f);
  const float bSz = clampf(bp.bust_size, 0.0f, 1.55f);
  const float bLift = clampf(bp.bust_lift, -0.15f, 0.25f);
  const float shW = bp.shoulder_width;

  const float yMin = -0.108f;
  const float yMax = fem ? 0.556f : 0.578f;
  float y = lerpf(yMin, yMax, v);

  // 12 anatomically exact stations relative to hip-joint origin y = 0.0 (v ~ 0.163)!
  // Station 0 (v=0.00, y=-0.108): sleek narrow pubic arch (ZERO flat horizontal groin shelf!)
  // Station 2 (v=0.20, y=+0.025): widest hip / iliac trochanter peak enveloping upper thighs seamlessly!
  // Station 8-9 (v=0.81..0.88): smooth trapezius-to-acromion shoulder shelf for G1 deltoid blend!
  // Station 11 (v=1.00): tucked cleanly inside head neck shaft so ZERO horizontal collar ring ever shows!
  static const float femV[]  = {0.00f, 0.09f, 0.20f, 0.30f, 0.39f, 0.48f, 0.58f, 0.70f, 0.81f, 0.88f, 0.94f, 1.00f};
  static const float femRx[] = {0.036f,0.144f,0.155f,0.136f,0.107f,0.103f,0.121f,0.134f,0.145f,0.118f,0.068f,0.036f};
  static const float femZf[] = {0.038f,0.086f,0.095f,0.091f,0.083f,0.080f,0.086f,0.091f,0.083f,0.069f,0.051f,0.036f};
  static const float femZb[] = {0.040f,0.109f,0.120f,0.106f,0.085f,0.081f,0.091f,0.103f,0.094f,0.079f,0.058f,0.038f};
  static const float femZc[] = {0.000f,-0.005f,-0.004f,0.003f,0.011f,0.013f,0.007f,-0.001f,-0.007f,-0.008f,-0.009f,-0.010f};

  // Lean athletic heroic male V-taper: broad shoulders, sculpted chest, tapered athletic waist, lean hips!
  static const float malV[]  = {0.00f, 0.09f, 0.20f, 0.30f, 0.40f, 0.49f, 0.60f, 0.73f, 0.83f, 0.89f, 0.95f, 1.00f};
  static const float malRx[] = {0.038f,0.145f,0.159f,0.145f,0.132f,0.134f,0.158f,0.186f,0.201f,0.172f,0.088f,0.046f};
  static const float malZf[] = {0.040f,0.090f,0.097f,0.095f,0.094f,0.096f,0.107f,0.120f,0.106f,0.087f,0.063f,0.046f};
  static const float malZb[] = {0.042f,0.107f,0.113f,0.104f,0.093f,0.095f,0.107f,0.122f,0.110f,0.092f,0.069f,0.049f};
  static const float malZc[] = {0.000f,-0.003f,-0.002f,0.003f,0.008f,0.009f,0.005f,0.001f,-0.004f,-0.006f,-0.008f,-0.009f};

  const float* vs  = fem ? femV  : malV;
  const float* rxs = fem ? femRx : malRx;
  const float* zfs = fem ? femZf : malZf;
  const float* zbs = fem ? femZb : malZb;
  const float* zcs = fem ? femZc : malZc;
  constexpr int K = 12;

  int seg = 0;
  while (seg < K - 2 && v > vs[seg + 1]) ++seg;
  float t = clampf((v - vs[seg]) / std::max(1e-5f, vs[seg + 1] - vs[seg]), 0.0f, 1.0f);
  float s = t * t * (3.0f - 2.0f * t);

  auto interp = [&](const float* arr) {
    float p0 = arr[std::max(0, seg - 1)];
    float p1 = arr[seg];
    float p2 = arr[seg + 1];
    float p3 = arr[std::min(K - 1, seg + 2)];
    float t2 = t * t, t3 = t2 * t;
    float cr = 0.5f * ((2.0f * p1) + (-p0 + p2) * t + (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3) * t2 + (-p0 + 3.0f * p1 - 3.0f * p2 + p3) * t3);
    return lerpf(lerpf(p1, p2, s), cr, 0.68f);
  };

  float rx = interp(rxs);
  float zf = interp(zfs);
  float zb = interp(zbs);
  float zc = interp(zcs);

  // Smooth parametric waist / hip / shoulder sliders
  float waistBell = gauss(v - 0.45f, 0.13f);
  float hipBell   = gauss(v - 0.19f, 0.14f);
  float shBell    = gauss(v - 0.82f, 0.11f);
  rx *= (1.0f + (wR - 1.0f) * waistBell);
  rx *= (1.0f + (hR - 1.0f) * hipBell);
  zf *= (1.0f + (wR - 1.0f) * 0.55f * waistBell + (hR - 1.0f) * 0.35f * hipBell);
  zb *= (1.0f + (wR - 1.0f) * 0.55f * waistBell + (hR - 1.0f) * 0.65f * hipBell);
  float shScale = shW / (fem ? 0.195f : 0.245f);
  rx *= (1.0f + (shScale - 1.0f) * shBell);

  float st = std::sin(theta);
  float ct = std::cos(theta);
  float absT = std::abs(theta);
  float sideSign = (st >= 0.0f) ? 1.0f : -1.0f;

  float rz = (ct >= 0.0f) ? zf : zb;
  float sqMod = 1.0f + (fem ? 0.044f : 0.056f) * std::pow(std::sin(2.0f * theta), 2.0f);
  float x = st * rx * sqMod;
  float z = zc + ct * rz * sqMod;

  // ---- FINE-ART ANATOMICAL SURFACE SCULPTURE (FRONT, SIDE & BACK!) ----
  float frontMask = smoothstep(-0.05f, 0.55f, ct);
  float backMask  = smoothstep(-0.18f, -0.85f, ct);

  // 1. Suprasternal Throat Hollow, Sweeping Clavicles, Trapezius Transition & Deltopectoral Groove
  float throatNotch = gauss(v - 0.908f, 0.024f) * gauss(theta, 0.21f) * frontMask;
  z -= (fem ? 0.0086f : 0.0102f) * throatNotch;

  // S-curved collarbone ridge sweeping cleanly from sternum out to acromion shoulder tip!
  float vClav = (fem ? 0.878f : 0.880f) + 0.022f * std::pow(std::abs(st), 1.15f);
  float clavLatMask = smoothstep(0.12f, 0.62f, ct) * smoothstep(0.12f, 0.42f, std::abs(st)) * smoothstep(0.98f, 0.72f, std::abs(st));
  float clavRidge = gauss(v - vClav, 0.019f) * clavLatMask;
  float supraClav = gauss(v - (vClav + 0.030f), 0.020f) * clavLatMask;
  float infraClav = gauss(v - (vClav - 0.030f), 0.022f) * clavLatMask;
  z += (fem ? 0.0074f : 0.0094f) * clavRidge;
  z -= (fem ? 0.0032f : 0.0044f) * supraClav;
  z -= (fem ? 0.0022f : 0.0036f) * infraClav;

  // Deltopectoral groove separating outer chest from anterior shoulder deltoid cap
  float deltoPec = gauss(v - (fem ? 0.832f : 0.818f), 0.036f) * gauss(absT - 0.96f, 0.22f) * frontMask;
  z -= (fem ? 0.0028f : 0.0054f) * deltoPec;

  // Smooth neck-to-shoulder trapezius transition (sleek graceful slope F / clean athletic slope M)
  float trapUpper = gauss(v - 0.915f, 0.044f) * gauss(absT - 1.88f, 0.48f);
  y += (fem ? 0.0028f : 0.0068f) * trapUpper * smoothstep(0.35f, 0.85f, std::abs(st));
  z -= (fem ? 0.0034f : 0.0072f) * gauss(v - 0.900f, 0.046f) * gauss(absT - 2.08f, 0.44f) * backMask;

  // 2. Sculpted Abdomen, Waist-to-Hip Sweep & Delicate Navel Dimple!
  float navel = gauss(v - 0.355f, 0.022f) * gauss(theta, 0.080f) * frontMask;
  z -= (fem ? 0.0056f : 0.0066f) * navel;

  float lineaAlba = gauss(theta, fem ? 0.095f : 0.085f)
                  * smoothstep(0.24f, 0.37f, v) * smoothstep(0.60f, 0.48f, v) * frontMask;
  z -= (fem ? 0.0038f : 0.0076f) * lineaAlba;

  // External oblique flank contour & gentle costal ribcage arch
  float oblique = gauss(absT - (fem ? 0.85f : 0.82f), 0.28f) * gauss(v - (fem ? 0.34f : 0.38f), 0.105f);
  x += sideSign * (fem ? 0.0038f : 0.0074f) * oblique;
  float iliacSweep = gauss(v - 0.268f, 0.062f) * gauss(absT - 0.68f, 0.25f) * frontMask;
  z += (fem ? 0.0032f : 0.0054f) * iliacSweep;

  float ribArch = gauss(v - 0.545f, 0.038f) * (gauss(theta - 0.36f, 0.22f) + gauss(theta + 0.36f, 0.22f)) * frontMask;
  z += (fem ? 0.0034f : 0.0046f) * ribArch;

  // 3. Back Anatomy: Smooth Spinal Furrow, Erector Spinae, Scapular Wings, Latissimus V-Taper & Glutes!
  float spineGroove = gauss(absT - PI, fem ? 0.21f : 0.19f) * smoothstep(0.21f, 0.36f, v) * smoothstep(0.93f, 0.76f, v);
  z += (fem ? 0.0128f : 0.0175f) * spineGroove;

  float paraspinal = gauss(absT - 2.74f, 0.24f) * smoothstep(0.26f, 0.42f, v) * smoothstep(0.76f, 0.55f, v);
  z -= (fem ? 0.0054f : 0.0098f) * paraspinal * backMask;

  float venusDimple = gauss(absT - 2.76f, 0.115f) * gauss(v - 0.275f, 0.025f) * backMask;
  z += (fem ? 0.0046f : 0.0030f) * venusDimple;

  float scapula = gauss(absT - 2.38f, 0.31f) * gauss(v - 0.775f, 0.088f);
  z -= (fem ? 0.0076f : 0.0145f) * scapula * backMask;

  if (!fem) {
    // Athletic Latissimus Dorsi V-sweep + subtle posterior shoulder/teres fullness
    float latTaper = gauss(v - 0.695f, 0.105f) * gauss(absT - 1.78f, 0.34f);
    x += sideSign * 0.0086f * latTaper;
    z -= 0.0068f * latTaper * smoothstep(0.10f, -0.75f, ct);
    // Mid-back infraspinatus/rhomboid harmonic relief around medial scapular border
    float scapEdge = gauss(absT - 2.78f, 0.16f) * gauss(v - 0.76f, 0.075f) * backMask;
    z += 0.0032f * scapEdge;
  }

  // Smooth continuous anatomical glutes flowing naturally into upper thighs (ZERO sharp rear shelf!)
  float gluteH = gauss(v - 0.165f, 0.130f) * smoothstep(0.01f, 0.12f, v);
  float gluteLobe = gauss(absT - 2.54f, 0.48f) * gluteH;
  float gluteMid = gauss(absT - PI, 0.20f) * gluteH;
  z -= (fem ? 0.0155f : 0.0102f) * gluteLobe;
  z += (fem ? 0.0108f : 0.0078f) * gluteMid;

  // ---- 4. GRACEFUL TEARDROP FEMALE BUST vs TASTEFUL LEAN ATHLETIC MALE PECTORALS & 6-PACK ABS ----
  if (fem && bSz > 0.01f) {
    const float vApex = 0.675f + bLift * 0.04f;
    const float dv = v - vApex;
    // Soft rounded teardrop (super-Gaussian dome eliminates any conical tip in Side profile!)
    float sigY = (dv >= 0.0f) ? 0.132f : 0.078f;
    float gY = std::exp(-0.5f * (dv / sigY) * (dv / sigY));
    float vertEnv = std::pow(gY, 0.76f);
    float lowerRound = gauss(dv + 0.032f, 0.046f) * 0.28f;

    float lobeL = std::pow(gauss(theta - 0.44f, 0.37f), 0.84f);
    float lobeR = std::pow(gauss(theta + 0.44f, 0.37f), 0.84f);
    float bilateral = std::max(lobeL, lobeR) + 0.22f * std::min(lobeL, lobeR);
    // Natural graceful sternum valley between left & right lobes
    float sternumValley = 1.0f - 0.56f * gauss(theta, 0.17f);
    float bustGate = smoothstep(-0.08f, 0.34f, ct);

    float bustField = (vertEnv + lowerRound) * bilateral * sternumValley * bustGate;
    float roundedField = bustField / (1.0f + 0.22f * bustField);
    float projZ = 0.068f * bSz * roundedField;
    float projX = 0.014f * bSz * (lobeL - lobeR) * (vertEnv + lowerRound * 0.65f);
    // Clean delicate inframammary underbust fold
    float underTuck = gauss(v - (vApex - 0.118f), 0.034f) * smoothstep(0.15f, 0.85f, ct) * 0.0100f * bSz;

    z += projZ - underTuck;
    x += projX;
  } else if (!fem) {
    // A. Sculpted Lean Athletic Pectoralis Major (C2 smooth upper fullness, shallow sternum cleft, subtle lower crease)
    // Lower edge curves gracefully upward toward the lateral armpit/deltoid junction
    float vPecLow = 0.622f + 0.024f * smoothstep(0.45f, 0.96f, absT);
    float pecVert = smoothstep(vPecLow - 0.030f, vPecLow + 0.052f, v)
                  * smoothstep(0.865f, 0.768f, v);
    // Broad athletic flat-curved plate profile (never conical!)
    float pecPlump = std::pow(clampf(pecVert, 0.0f, 1.0f), 0.78f);
    float pecL = std::pow(gauss(theta - 0.43f, 0.38f), 0.84f);
    float pecR = std::pow(gauss(theta + 0.43f, 0.38f), 0.84f);
    float pecBilateral = std::max(pecL, pecR) + 0.18f * std::min(pecL, pecR);
    float sternumCleft = 1.0f - 0.54f * gauss(theta, 0.115f);
    float pecGate = smoothstep(-0.04f, 0.42f, ct);

    float pecField = pecPlump * pecBilateral * sternumCleft * pecGate;
    float pecRound = pecField / (1.0f + 0.20f * pecField);
    z += 0.0245f * pecRound;
    // Subtle lower pectoral crease & shallow mid-sternum indentation
    float pecCrease = gauss(v - (vPecLow - 0.016f), 0.022f)
                    * smoothstep(0.10f, 0.78f, ct)
                    * smoothstep(1.02f, 0.58f, absT);
    float sternumDip = gauss(theta, 0.095f) * smoothstep(0.61f, 0.70f, v) * smoothstep(0.85f, 0.75f, v) * frontMask;
    z -= 0.0068f * pecCrease + 0.0046f * sternumDip;

    // B. Tasteful Lean 6-Pack Rectus Abdominis + Tendinous Grooves + Linea Semilunaris + Oblique V-Line!
    float abLat = (gauss(theta - 0.175f, 0.115f) + gauss(theta + 0.175f, 0.115f))
                * (1.0f - 0.48f * gauss(theta, 0.068f)) * frontMask;
    // 3 upper/mid rectus belly pairs + sleek tapered lower rectus below navel
    float abRow1 = gauss(v - 0.545f, 0.028f) * 0.90f; // Upper pair (under costal arch)
    float abRow2 = gauss(v - 0.468f, 0.030f) * 1.00f; // Mid pair
    float abRow3 = gauss(v - 0.392f, 0.029f) * 0.92f; // Lower-mid pair (above navel)
    float abLower = gauss(v - 0.305f, 0.044f) * (gauss(theta - 0.135f, 0.115f) + gauss(theta + 0.135f, 0.115f)) * 0.68f * frontMask;
    z += 0.0062f * abLat * (abRow1 + abRow2 + abRow3) + 0.0044f * abLower;

    // Smooth C2 horizontal tendinous inscriptions between rectus bellies
    float tendMask = gauss(theta, 0.31f) * frontMask;
    float tend1 = gauss(v - 0.506f, 0.013f);
    float tend2 = gauss(v - 0.430f, 0.013f);
    float tend3 = gauss(v - 0.356f, 0.014f);
    z -= 0.0028f * tendMask * (tend1 + tend2 + 0.85f * tend3);

    // Linea semilunaris (gentle vertical boundary separating 6-pack from obliques)
    float semilun = gauss(absT - 0.385f, 0.085f) * smoothstep(0.27f, 0.38f, v) * smoothstep(0.59f, 0.49f, v) * frontMask;
    z -= 0.0038f * semilun;

    // Subtle athletic external oblique fullness + refined Adonis V-line into iliac crest
    float obFront = gauss(absT - 0.62f, 0.19f) * gauss(v - 0.39f, 0.095f) * smoothstep(0.05f, 0.72f, ct);
    z += 0.0038f * obFront;
    float adonisV = gauss(v - (0.215f + 0.115f * smoothstep(0.18f, 0.74f, absT)), 0.022f)
                  * smoothstep(0.18f, 0.38f, absT) * smoothstep(0.84f, 0.56f, absT) * frontMask;
    z -= 0.0028f * adonisV;

    // Subtle lateral serratus / intercostal plane transition beneath outer pectoralis
    float serratus = gauss(absT - 1.06f, 0.24f) * gauss(v - 0.585f, 0.068f)
                   * (0.72f + 0.28f * std::cos((v - 0.585f) * 85.0f));
    x += sideSign * 0.0026f * serratus;
  }

  return {x, y, z};
}

Mesh buildTorso(const BodyParams& bp) {
  const int nV = 66;
  const int nT = 64;
  std::vector<std::vector<Vec3>> rings(nV + 1);
  std::vector<std::vector<Vec2>> uvs(nV + 1);

  for (int iv = 0; iv <= nV; ++iv) {
    float v = float(iv) / float(nV);
    rings[iv].resize(nT + 1);
    uvs[iv].resize(nT + 1);
    for (int it = 0; it <= nT; ++it) {
      float u = float(it) / float(nT);
      float theta = (u - 0.5f) * TAU;
      rings[iv][it] = evalTorsoSurface(bp, v, theta);
      uvs[iv][it] = {u, v};
    }
  }
  Mesh torso;
  addLoftRings(torso, rings, uvs, true, true);
  torso.ensureOutwardWinding();
  torso.taubinSmooth(1, 0.18f, -0.19f); // Crisp silky C2 anatomical relief with smooth cel normals!
  torso.computeSmoothNormals(true);
  return torso;
}

// ============================================================================
// 3. SEAMLESS ANATOMICAL LIMBS, UNIFIED L-LOFT COUTURE BOOTS & CHIRAL 5-TOE FEET
//    All limbs hang along -Y from their proximal joint origin (0, 0, 0)!
// ============================================================================
Mesh buildUpperArm(const BodyParams& bp, int side) {
  const bool fem = (bp.gender == 0);
  const float sgn = (side < 0) ? -1.0f : 1.0f; // -1 = Right (-X), +1 = Left (+X)
  const float L = fem ? 0.275f : 0.295f;
  const float yTop = fem ? 0.044f : 0.056f;
  const float yBot = -(L + 0.024f);
  const float tElb = (yTop + L) / (yTop - yBot); // Exact parameter where y == -L!

  const float rDeltoidX = fem ? 0.0415f : 0.0605f;
  const float rDeltoidZ = fem ? 0.0435f : 0.0630f;
  const float rMid      = fem ? 0.0362f : 0.0530f;
  // Exact match to buildForearm() proximal elbow cross-section at y == 0!
  const float rElbowX   = fem ? 0.0325f : 0.0448f;
  const float rElbowZ   = fem ? 0.0345f : 0.0472f;

  const int nV = 34, nT = 30;
  std::vector<std::vector<Vec3>> rings(nV + 1);
  std::vector<std::vector<Vec2>> uvs(nV + 1);
  for (int iv = 0; iv <= nV; ++iv) {
    float t = float(iv) / float(nV);
    float y = lerpf(yTop, yBot, t);
    float tArm = clampf(t / tElb, 0.0f, 1.0f); // 0 at yTop -> 1 at elbow joint y=-L

    // Smooth hemispherical deltoid dome melting tangentially into trapezius & clavicle!
    float capTop = (t < 0.22f) ? std::max(0.18f, std::sin(std::pow(t / 0.22f, 0.78f) * PI * 0.5f)) : 1.0f;
    // Hidden distal joint cap below elbow (y < -L) tucks smoothly inside forearm!
    float capBot = (t > tElb) ? lerpf(1.0f, 0.62f, smoothstep(tElb, 1.0f, t)) : 1.0f;

    // Medial-superior anatomical sweep: deltoid origin nests deeply INSIDE torso acromion
    // so neck -> trapezius -> acromion -> deltoid forms ONE unbroken convex silhouette!
    float shNest = std::pow(1.0f - smoothstep(0.0f, 0.36f, t), 1.40f);
    float cx = -sgn * (fem ? 0.017f : 0.026f) * shNest;
    float cz = (fem ? -0.002f : -0.003f) * shNest;

    float deltoid = gauss(tArm - 0.20f, 0.145f) * smoothstep(0.88f, 0.50f, tArm);
    float deltIns = gauss(tArm - 0.39f, 0.078f) * smoothstep(0.85f, 0.55f, tArm);
    float elbowFade = smoothstep(0.98f, 0.76f, tArm); // Guarantees exact (rElbowX, rElbowZ) at y=-L!
    float bicep   = gauss(tArm - 0.56f, 0.175f) * elbowFade;
    float tricep  = gauss(tArm - 0.46f, 0.165f) * elbowFade;

    float baseRX = lerpf(rMid, rElbowX, std::pow(tArm, 0.92f)) + (rDeltoidX - rMid) * deltoid;
    float baseRZ = lerpf(rMid, rElbowZ, std::pow(tArm, 0.92f)) + (rDeltoidZ - rMid) * deltoid;
    float rx = baseRX * (1.0f + (fem ? 0.015f : 0.078f) * bicep - (fem ? 0.016f : 0.044f) * deltIns) * capTop * capBot;
    float rz = baseRZ * (1.0f + (fem ? 0.036f : 0.120f) * bicep) * capTop * capBot;

    rings[iv].resize(nT + 1);
    uvs[iv].resize(nT + 1);
    for (int it = 0; it <= nT; ++it) {
      float u = float(it) / float(nT);
      float a = u * TAU;
      float sa = std::sin(a), ca = std::cos(a);
      float xLat = sa * sgn; // +1 = outer lateral deltoid, -1 = inner medial axilla!
      float isLat = smoothstep(-0.15f, 0.85f, xLat);
      float isMed = smoothstep(-0.15f, 0.85f, -xLat);

      // Asymmetric anatomical deltoid cap: fuller rounded outer lateral contour, smoothly tucked medial torso blend!
      float deltOuter = (fem ? 0.0018f : 0.0052f) * deltoid * isLat * capTop;
      float medAxillaTuck = (fem ? 0.0032f : 0.0052f) * isMed * gauss(tArm - 0.30f, 0.15f) * elbowFade;
      // Medial anterior/posterior shoulder tuck so deltoid merges flush into pecs & back (zero boxy step!)
      float medDepthBlend = 1.0f - (fem ? 0.14f : 0.16f) * isMed * shNest;
      float deltFrontBack = (fem ? 0.0008f : 0.0030f) * deltoid * std::abs(ca) * (0.45f + 0.55f * isLat) * capTop;
      // Subtle lateral brachialis furrow separating anterior biceps from posterior triceps
      float latGroove = (fem ? 0.0005f : 0.0026f) * gauss(tArm - 0.56f, 0.15f) * gauss(ca, 0.32f) * isLat * elbowFade;
      // Anterior biceps belly + posterior triceps horseshoe sweep
      float antBoost = (ca > 0.0f)
        ? ((fem ? 0.024f : 0.105f) * bicep * std::pow(ca, 0.85f))
        : ((fem ? 0.032f : 0.115f) * tricep * std::pow(-ca, 0.85f));
      float triHorseshoe = (!fem && ca < -0.15f)
        ? (0.0028f * gauss(tArm - 0.44f, 0.125f) * gauss(std::abs(sa) - 0.55f, 0.28f) * (-ca) * elbowFade)
        : 0.0f;

      float px = cx + sa * (rx + deltOuter - latGroove - medAxillaTuck);
      float pz = cz + ca * (rz * medDepthBlend * (1.0f + antBoost) + deltFrontBack) - triHorseshoe;
      rings[iv][it] = {px, y, pz};
      uvs[iv][it] = {u, t};
    }
  }
  Mesh m;
  addLoftRings(m, rings, uvs, true, true);
  m.ensureOutwardWinding();
  m.taubinSmooth(1, 0.18f, -0.19f);
  m.computeSmoothNormals(true);

  // Silky shoulder-cap & elbow-crease normal alignment so BOTH shoulder & elbow transitions melt seamlessly!
  const Vec3 shCenter{-sgn * (fem ? 0.017f : 0.025f), fem ? -0.008f : -0.010f, 0.0f};
  for (size_t i = 0; i < m.pos.size(); ++i) {
    const Vec3& p = m.pos[i];
    if (p.y > -0.025f) {
      float w = smoothstep(-0.025f, 0.026f, p.y) * 0.60f;
      Vec3 nEl = normalize(Vec3{
        (p.x - shCenter.x) / (fem ? 0.052f : 0.076f),
        (p.y - shCenter.y) / (fem ? 0.054f : 0.072f),
        (p.z - shCenter.z) / (fem ? 0.049f : 0.070f)
      });
      m.norm[i] = normalize(lerp3(m.norm[i], nEl, w));
    } else if (p.y < -(L - 0.026f)) {
      float wElb = smoothstep(-(L - 0.026f), -L, p.y) * 0.85f;
      Vec3 nCyl = normalize(Vec3{p.x / rElbowX, 0.0f, p.z / rElbowZ});
      m.norm[i] = normalize(lerp3(m.norm[i], nCyl, wElb));
    }
  }
  return m;
}

Mesh buildForearm(const BodyParams& bp) {
  const bool fem = (bp.gender == 0);
  const float L = fem ? 0.245f : 0.265f;
  const float yTop = 0.024f;
  const float yBot = -(L + 0.016f);
  const float tElb = yTop / (yTop - yBot); // Exact parameter where y == 0.0!

  // Exact match to buildUpperArm() distal elbow cross-section (0.2% inner flush -> ZERO sleeve step!)
  const float rElbowX = (fem ? 0.0325f : 0.0448f) * 0.998f;
  const float rElbowZ = (fem ? 0.0345f : 0.0472f) * 0.998f;
  const float rBrachAdd = fem ? 0.0034f : 0.0074f;
  const float rWristX = fem ? 0.0190f : 0.0235f; // Exact seamless match into Hand Wrist!
  const float rWristZ = fem ? 0.0265f : 0.0320f;

  const int nV = 28, nT = 28;
  std::vector<std::vector<Vec3>> rings(nV + 1);
  std::vector<std::vector<Vec2>> uvs(nV + 1);
  for (int iv = 0; iv <= nV; ++iv) {
    float t = float(iv) / float(nV);
    float y = lerpf(yTop, yBot, t);
    float tFore = clampf((t - tElb) / (1.0f - tElb), 0.0f, 1.0f); // 0 at elbow y=0 -> 1 at wrist end

    // Hidden proximal cap above elbow (y > 0) smoothly tucks inside upper arm!
    float capTop = (t < tElb) ? lerpf(0.60f, 1.0f, smoothstep(0.0f, tElb, t)) : 1.0f;
    float capBot = (t > 0.94f) ? std::max(0.75f, std::cos(((t - 0.94f) / 0.06f) * PI * 0.35f)) : 1.0f;

    // Gate brachioradialis fullness strictly BELOW the elbow crease so ZERO outward step occurs at y=0!
    float belowElbow = smoothstep(0.0f, 0.18f, tFore);
    float brach = gauss(tFore - 0.22f, 0.155f) * belowElbow;
    float flexExt = gauss(tFore - 0.34f, 0.17f) * belowElbow;
    float distalSlim = 1.0f - (fem ? 0.032f : 0.030f) * gauss(tFore - 0.74f, 0.135f);
    float wristBone = gauss(tFore - 0.89f, 0.058f);

    float rx = (lerpf(rElbowX, rWristX, std::pow(tFore, 0.92f)) + rBrachAdd * (fem ? 0.85f : 0.96f) * brach) * distalSlim * capTop * capBot;
    float rz = (lerpf(rElbowZ, rWristZ, std::pow(tFore, 0.95f)) + rBrachAdd * (fem ? 1.05f : 1.18f) * brach) * distalSlim * capTop * capBot;

    rings[iv].resize(nT + 1);
    uvs[iv].resize(nT + 1);
    for (int it = 0; it <= nT; ++it) {
      float u = float(it) / float(nT);
      float a = u * TAU;
      float sa = std::sin(a), ca = std::cos(a);
      float styloid = (ca < -0.45f) ? ((fem ? 0.0018f : 0.0028f) * wristBone * (-ca)) : 0.0f;
      float brachCrest = (ca > 0.20f) ? ((fem ? 0.0014f : 0.0036f) * brach * std::pow(ca, 0.9f)) : 0.0f;
      float extTaper = (!fem && ca < -0.15f) ? (0.0022f * flexExt * (-ca)) : 0.0f;
      rings[iv][it] = {sa * rx, y, ca * rz - styloid - extTaper + brachCrest};
      uvs[iv][it] = {u, t};
    }
  }
  Mesh m;
  addLoftRings(m, rings, uvs, true, true);
  m.ensureOutwardWinding();
  m.taubinSmooth(1, 0.12f, -0.13f);
  m.computeSmoothNormals(true);
  // Match cylindrical radial normal right at elbow crease (y near 0) -> ZERO horizontal elbow line!
  for (size_t i = 0; i < m.pos.size(); ++i) {
    const Vec3& p = m.pos[i];
    if (p.y > -0.026f) {
      float wElb = smoothstep(-0.026f, 0.002f, p.y) * 0.85f;
      Vec3 nCyl = normalize(Vec3{p.x / rElbowX, 0.0f, p.z / rElbowZ});
      m.norm[i] = normalize(lerp3(m.norm[i], nCyl, wElb));
    }
  }
  return m;
}

Mesh buildThigh(const BodyParams& bp, int side) {
  const bool fem = (bp.gender == 0);
  const float sgn = (side < 0) ? -1.0f : 1.0f; // -1 = Right (-X), +1 = Left (+X)
  const float legRatio = clampf(bp.leg_length_ratio > 0.0f ? bp.leg_length_ratio : 1.0f, 0.65f, 1.35f);
  const float L = (fem ? 0.440f : 0.465f) * legRatio;
  // Deep pelvic anchor (yTop=+0.068) stays hidden inside pelvis for gap-free kicks & dashes!
  const float yTop = 0.068f;
  const float yBot = -(L + 0.024f);
  const float tHip0 = yTop / (yTop - yBot);        // Exact parameter where y == 0.0!
  const float tKnee = (yTop + L) / (yTop - yBot);  // Exact parameter where y == -L!

  // Chiral asymmetric hip widths matching torso hip envelope to within 1mm:
  //   Fem: hipX=0.078 + rLatHip=0.084*1.02 = 0.1636 vs torso femRx=0.155*1.05 = 0.1627 (unbroken hourglass S-curve!)
  //   Mal: hipX=0.084 + rLatHip=0.0755 = 0.1595 vs torso malRx=0.159 (ZERO protruding hip cap!)
  const float hipScale = lerpf(1.0f, bp.hip_ratio, 0.42f);
  const float rLatHip   = (fem ? 0.0840f : 0.0755f) * hipScale;
  const float rMedHip   = (fem ? 0.0685f : 0.0720f) * hipScale;
  const float rFrontHip = (fem ? 0.0760f : 0.0800f) * hipScale;
  const float rBackHip  = (fem ? 0.0860f : 0.0855f) * hipScale;

  // Exact match to buildBareCalfAndFoot() proximal knee cross-section at y == 0!
  const float rKneeX = fem ? 0.0480f : 0.0565f;
  const float rKneeF = fem ? 0.0510f : 0.0595f;
  const float rKneeB = fem ? 0.0485f : 0.0560f;
  const float zKneeOff = 0.002f;

  const int nV = 40, nT = 36;
  std::vector<std::vector<Vec3>> rings(nV + 1);
  std::vector<std::vector<Vec2>> uvs(nV + 1);
  for (int iv = 0; iv <= nV; ++iv) {
    float t = float(iv) / float(nV);
    float y = lerpf(yTop, yBot, t);
    float tLeg = clampf((t - tHip0) / (tKnee - tHip0), 0.0f, 1.0f); // 0 at y=0 -> 1 at knee y=-L

    // Distal hidden cap below knee (y < -L) tucks cleanly inside upper calf!
    float capBot = (t > tKnee) ? lerpf(1.0f, 0.64f, smoothstep(tKnee, 1.0f, t)) : 1.0f;

    float kneeFade = smoothstep(0.99f, 0.80f, tLeg);
    float belowHip = smoothstep(0.02f, 0.24f, tLeg);
    float upperSweep = gauss(tLeg - 0.16f, 0.20f) * belowHip * kneeFade;
    float quadFull   = gauss(tLeg - 0.42f, 0.21f) * belowHip * kneeFade;
    float supraKnee  = 1.0f - (fem ? 0.024f : 0.022f) * gauss(tLeg - 0.84f, 0.075f) * kneeFade;

    float baseLat   = lerpf(rLatHip,   rKneeX, std::pow(tLeg, 0.88f)) * (1.0f + (fem ? 0.042f : 0.040f) * upperSweep) * supraKnee * capBot;
    float baseMed   = lerpf(rMedHip,   rKneeX, std::pow(tLeg, 0.88f)) * (1.0f + (fem ? 0.032f : 0.036f) * upperSweep) * supraKnee * capBot;
    float baseFront = lerpf(rFrontHip, rKneeF, std::pow(tLeg, 0.88f)) * (1.0f + (fem ? 0.056f : 0.070f) * quadFull) * capBot;
    float baseBack  = lerpf(rBackHip,  rKneeB, std::pow(tLeg, 0.88f)) * (1.0f + (fem ? 0.040f : 0.054f) * quadFull) * capBot;

    float zOff = lerpf(0.0f, zKneeOff, tLeg) + 0.008f * std::sin(tLeg * PI) * kneeFade * belowHip;

    rings[iv].resize(nT + 1);
    uvs[iv].resize(nT + 1);
    for (int it = 0; it <= nT; ++it) {
      float u = float(it) / float(nT);
      float a = u * TAU;
      float sa = std::sin(a), ca = std::cos(a);
      float xLat = sa * sgn; // +1 = outer lateral hip, -1 = inner medial thigh!
      float wLat = smoothstep(-0.35f, 0.35f, xLat);
      float wFront = smoothstep(-0.30f, 0.30f, ca);
      float frontMask = smoothstep(0.10f, 0.85f, ca);
      float backMask  = smoothstep(-0.10f, -0.85f, ca);

      float rx = lerpf(baseMed, baseLat, wLat);
      float rz = lerpf(baseBack, baseFront, wFront);

      // ANATOMICAL PELVIC EMERGENCE ENVELOPE (Inguinal diagonal front + Trochanter lateral + Gluteal back):
      // Strictly tucks upper thigh INSIDE the torso above the natural groin/glute/hip lines -> ZERO Barbie cut!
      float isLat = smoothstep(-0.10f, 0.90f, xLat);
      float isMed = smoothstep(-0.10f, 0.90f, -xLat);
      float yEmerge = 0.012f * isLat - 0.074f * isMed - 0.022f * frontMask * (1.0f - isLat) - 0.052f * backMask * (1.0f - isLat);
      float uTuck = clampf((y - yEmerge) / std::max(0.015f, yTop - yEmerge), 0.0f, 1.0f);
      float tuckSq = uTuck * uTuck;
      float tuckScale = lerpf(1.0f, 0.56f, tuckSq);
      // Smoothly pull top core medially inside pelvis so lateral trochanter never overhangs hip!
      float xPelvisShift = -sgn * (fem ? 0.018f : 0.024f) * tuckSq;
      // Extra gentle top closure dome near yTop so mesh stays strictly closed & positive volume
      float capTop = (t < 0.07f) ? std::max(0.24f, std::sin((t / 0.07f) * PI * 0.5f)) : 1.0f;

      // Sculpted athletic quadriceps (rectus femoris + vastus medialis/lateralis teardrop) & hamstrings
      float rectus  = (fem ? 0.0044f : 0.0102f) * quadFull * gauss(sa, 0.45f) * frontMask;
      float vastus  = (fem ? 0.0020f : 0.0062f) * gauss(tLeg - 0.72f, 0.11f) * gauss(std::abs(sa) - 0.58f, 0.27f) * smoothstep(-0.05f, 0.75f, ca) * kneeFade;
      float quadGroove = (!fem) ? (0.0024f * gauss(tLeg - 0.54f, 0.17f) * gauss(std::abs(sa) - 0.40f, 0.13f) * frontMask * belowHip * kneeFade) : 0.0f;
      float itBand  = (!fem) ? (0.0024f * gauss(tLeg - 0.46f, 0.19f) * isLat * gauss(ca, 0.45f) * belowHip * kneeFade) : 0.0f;
      // Subtle sculpted patella just above knee crease, tapering smoothly to exact rKneeF at y == -L!
      float patella = (fem ? 0.0042f : 0.0058f) * gauss(tLeg - 0.905f, 0.048f) * smoothstep(0.45f, 0.96f, ca) * smoothstep(0.99f, 0.93f, tLeg);
      // Posterior popliteal fossa (+Z moves INWARD behind knee!) & smooth athletic hamstrings (-Z outward!)
      float popFossa = (fem ? 0.0034f : 0.0044f) * gauss(tLeg - 0.92f, 0.052f) * backMask * smoothstep(0.99f, 0.94f, tLeg);
      float hamstr   = (fem ? 0.0046f : 0.0080f) * gauss(tLeg - 0.40f, 0.20f) * backMask * belowHip * kneeFade;

      float px = xPelvisShift + sa * ((rx + vastus * 0.52f - itBand) * tuckScale * capTop);
      float pz = (zOff + ca * rz + rectus + vastus * 0.82f - quadGroove + patella + popFossa - hamstr) * tuckScale * capTop;
      rings[iv][it] = {px, y, pz};
      uvs[iv][it] = {u, t};
    }
  }
  Mesh m;
  addLoftRings(m, rings, uvs, true, true);
  m.ensureOutwardWinding();
  m.taubinSmooth(1, 0.15f, -0.16f);
  m.computeSmoothNormals(true);

  // Softly blend proximal hip normals & distal knee crease normals so BOTH transitions are seamless!
  for (size_t i = 0; i < m.pos.size(); ++i) {
    const Vec3& p = m.pos[i];
    if (p.y > -0.045f) {
      float w = smoothstep(-0.045f, 0.015f, p.y) * 0.48f;
      Vec3 nHip = normalize(Vec3{p.x + sgn * (fem ? 0.078f : 0.084f), p.y * 0.16f, p.z});
      m.norm[i] = normalize(lerp3(m.norm[i], nHip, w));
    } else if (p.y < -(L - 0.032f)) {
      float wK = smoothstep(-(L - 0.032f), -L, p.y) * 0.88f;
      Vec3 nCyl = normalize(Vec3{p.x / rKneeX, 0.0f, (p.z - zKneeOff) / rKneeF});
      m.norm[i] = normalize(lerp3(m.norm[i], nCyl, wK));
    }
  }
  return m;
}

// ---- A. UNIFIED CONTINUOUS L-LOFT HAUTE COUTURE HEELED COMBAT BOOT (Crisp High-Fashion Cuff, ZERO Hem Stain!) ----
Mesh buildCalfAndBoot(const BodyParams& bp) {
  const bool fem = (bp.gender == 0);
  const float sc = fem ? 1.0f : 1.11f;
  const float legRatio = clampf(bp.leg_length_ratio > 0.0f ? bp.leg_length_ratio : 1.0f, 0.65f, 1.35f);
  const float L = (fem ? 0.400f : 0.420f) * legRatio;
  const float soleY = -(L + (fem ? 0.105f : 0.110f));

  const float rKnee  = fem ? 0.0490f : 0.0575f;
  const float rCalf  = fem ? 0.0570f : 0.0670f;
  const float rAnkleX = fem ? 0.0320f : 0.0390f;
  const float rAnkleF = fem ? 0.0325f : 0.0395f;
  const float rAnkleB = fem ? 0.0365f : 0.0435f;

  const int nLeg = 22, nBend = 11, nFoot = 16;
  const int totalRings = nLeg + nBend + nFoot;
  const int nT = 28;
  const float R_arc = 0.052f * sc;
  const float yArc  = soleY + 0.089f * sc;
  const float zArc  = R_arc;

  std::vector<std::vector<Vec3>> rings(totalRings + 1);
  std::vector<std::vector<Vec2>> uvs(totalRings + 1);

  for (int ir = 0; ir <= totalRings; ++ir) {
    rings[ir].resize(nT + 1);
    uvs[ir].resize(nT + 1);

    float beta = 0.0f;
    Vec3 center{0, 0, 0};
    float rx = rAnkleX, rFront = rAnkleF, rBack = rAnkleB;
    float archLift = 0.0f;
    float toeSpring = 0.0f;
    float uvV = 0.0f;
    float legT = 0.0f;
    bool inLeg = false;
    bool inFoot = false;
    bool inBend = false;

    if (ir <= nLeg) {
      inLeg = true;
      legT = float(ir) / float(nLeg);
      float y = lerpf(0.026f, yArc, legT);
      float capTop = (legT < 0.05f) ? std::max(0.70f, std::sin((legT / 0.05f) * PI * 0.5f)) : 1.0f;
      float gastro = gauss(legT - 0.33f, 0.175f);
      // Crisp high-fashion over-the-knee boot cuff bevel + recessed seam groove + ankle strap collar!
      float cuffRidge = 0.0052f * gauss(legT - 0.105f, 0.030f) - 0.0018f * gauss(legT - 0.175f, 0.024f);
      float ankleBand = 0.0024f * gauss(legT - 0.875f, 0.030f);
      float cuffMod = cuffRidge + ankleBand;
      rx     = (lerpf(rKnee, rAnkleX, std::pow(legT, 1.02f)) + (rCalf - rKnee) * 0.90f * gastro + cuffMod) * capTop;
      rFront = (lerpf(rKnee, rAnkleF, std::pow(legT, 1.02f)) + (rCalf - rKnee) * 0.55f * gastro + cuffMod) * capTop;
      rBack  = (lerpf(rKnee, rAnkleB, std::pow(legT, 1.02f)) + (rCalf - rKnee) * (fem ? 1.46f : 1.56f) * gastro + cuffMod) * capTop;
      center = {0, y, -0.009f * gastro * (1.0f - smoothstep(0.65f, 1.0f, legT))};
      uvV = legT * 1.1f;
    } else if (ir <= nLeg + nBend) {
      inBend = true;
      float fb = float(ir - nLeg) / float(nBend);
      beta = fb * (PI * 0.5f);
      center = {0.0f, yArc - R_arc * std::sin(beta), zArc - R_arc * std::cos(beta)};
      float heelPeak = gauss(fb - 0.48f, 0.22f);
      rx = lerpf(rAnkleX, 0.0365f * sc, fb);
      rFront = lerpf(rAnkleF, 0.0290f * sc, fb);
      // Smooth couture arch begins gently right after heel block (fb > 0.68) -> zero instep crease!
      archLift = (fem ? 0.016f : 0.008f) * sc * smoothstep(0.68f, 1.0f, fb);
      rBack = lerpf(rAnkleB, 0.0370f * sc - archLift, fb) + (fem ? 0.035f : 0.033f) * sc * heelPeak;
      uvV = 1.1f + fb * 0.35f;
    } else {
      inFoot = true;
      float ff = float(ir - nLeg - nBend) / float(nFoot);
      float zTip = (fem ? 0.158f : 0.180f) * sc;
      float z = lerpf(zArc, zTip, ff);
      // Continues smoothly from fb=1.0 archLift -> drops cleanly onto grounded forefoot sole!
      archLift  = (fem ? 0.016f : 0.008f) * sc * smoothstep(0.42f, 0.0f, ff);
      toeSpring = 0.0090f * sc * smoothstep(0.74f, 1.0f, ff);

      float dome = 1.0f;
      if (ff > 0.72f) {
        float uCap = (ff - 0.72f) / 0.28f;
        dome = std::max(0.09f, std::sqrt(std::max(0.0f, 1.0f - uCap * uCap * 0.985f)));
      }
      // Matches rx = 0.0365 at ff=0 continuously, tapering to sleek high-fashion almond combat toe!
      float ballFlare = lerpf(0.0365f, 0.0435f, smoothstep(0.0f, 0.46f, ff)) * sc;
      rx = ballFlare * dome;

      float yBot = soleY + archLift + toeSpring;
      // Matches top = soleY + 0.066f * sc at ff=0 continuously!
      float yTop = soleY + lerpf(0.066f * sc, 0.032f * sc, std::pow(ff, 0.68f)) * (0.35f + 0.65f * dome) + toeSpring;
      float halfH = std::max(0.003f, (yTop - yBot) * 0.5f);
      center = {0.0f, (yTop + yBot) * 0.5f, z};
      beta = PI * 0.5f;
      rFront = halfH;
      rBack  = halfH;
      uvV = 1.45f + ff * 0.40f; // Safely < 2.68 -> ZERO skirt hem gold stain on boot toes!
    }

    Vec3 F{0.0f, std::sin(beta), std::cos(beta)};
    for (int it = 0; it <= nT; ++it) {
      float u = float(it) / float(nT);
      float a = u * TAU;
      float sa = std::sin(a), ca = std::cos(a);
      float wFront = smoothstep(-0.25f, 0.25f, ca);
      float rVert = lerpf(rBack, rFront, wFront);

      float px = sa * rx;
      float yKneePeak = 0.0f;
      if (inLeg) {
        // High-fashion sculpted V-peak anterior boot cuff contour at knee!
        float frontV = smoothstep(0.20f, 0.96f, ca);
        yKneePeak = (fem ? 0.016f : 0.013f) * gauss(legT - 0.095f, 0.060f) * frontV;
        rVert += 0.0022f * gauss(legT - 0.105f, 0.032f) * frontV;
      }
      // Crisp grounded sole welt bevel on bottom of forefoot!
      if (inFoot && ca < -0.35f) {
        px *= 0.93f;
      }
      Vec3 pt = center + Vec3{px, yKneePeak, 0.0f} + F * (ca * rVert);

      // Ground heel & forefoot cleanly onto soleY (prevents sinking below floor while shaping crisp heel block!)
      if (inBend || inFoot) {
        float floorLimit = soleY + archLift + toeSpring;
        if (pt.y < floorLimit) pt.y = lerpf(pt.y, floorLimit, 0.92f);
        pt.y = std::max(soleY, pt.y);
      }
      rings[ir][it] = pt;
      uvs[ir][it] = {u, uvV};
    }
  }

  Mesh m;
  addLoftRings(m, rings, uvs, true, true);
  m.ensureOutwardWinding();
  m.taubinSmooth(1, 0.18f, -0.19f);
  m.computeSmoothNormals(true);
  return m;
}

// ---- B. UNIFIED CONTINUOUS L-LOFT CHIRAL BARE CALF + ARCHED FOOT + 5 SCULPTED TOES! ----
//    ZERO ankle seam & ZERO knee ring! Single continuous watertight manifold from knee -> calf -> Achilles ->
//    ankle malleoli -> rounded calcaneus heel -> medial arch -> domed instep -> angled metatarsals!
//    side: -1 = Right Foot (-X side, medial big-toe side = +X)
//          +1 = Left  Foot (+X side, medial big-toe side = -X)
Mesh buildBareCalfAndFoot(const BodyParams& bp, int side) {
  const bool fem = (bp.gender == 0);
  const float sc = fem ? 1.0f : 1.11f;
  const float medial = -float(side); // +X for Right foot, -X for Left foot!
  const float legRatio = clampf(bp.leg_length_ratio > 0.0f ? bp.leg_length_ratio : 1.0f, 0.65f, 1.35f);
  const float L = (fem ? 0.400f : 0.420f) * legRatio;
  const float soleY = -(L + (fem ? 0.105f : 0.110f));

  // Exact match to buildThigh() distal knee cross-section at y == 0 (0.4% inner flush -> ZERO knee step!)
  const float rKneeX = (fem ? 0.0480f : 0.0565f) * 0.996f;
  const float rKneeF = (fem ? 0.0510f : 0.0595f) * 0.996f;
  const float rKneeB = (fem ? 0.0485f : 0.0560f) * 0.996f;
  const float zKneeOff = 0.002f;
  const float rCalf  = fem ? 0.0560f : 0.0665f;
  const float rAnkleX = fem ? 0.0282f : 0.0342f;
  const float rAnkleF = fem ? 0.0302f : 0.0368f;
  const float rAnkleB = fem ? 0.0352f : 0.0418f;

  const int nLeg = 28, nBend = 12, nFoot = 14;
  const int totalRings = nLeg + nBend + nFoot;
  const int nT = 30;
  const float R_arc = 0.054f * sc;
  const float yArc  = soleY + 0.090f * sc;
  const float zArc  = R_arc; // beta=0 -> center z == 0!
  const float yLegTop = 0.024f;
  const float legTKnee = yLegTop / (yLegTop - yArc); // Exact parameter where y == 0.0!

  std::vector<std::vector<Vec3>> rings(totalRings + 1);
  std::vector<std::vector<Vec2>> uvs(totalRings + 1);

  for (int ir = 0; ir <= totalRings; ++ir) {
    rings[ir].resize(nT + 1);
    uvs[ir].resize(nT + 1);

    float beta = 0.0f;
    Vec3 center{0, 0, 0};
    float rx = rAnkleX, rFront = rAnkleF, rBack = rAnkleB;
    float legT = 1.0f, bendF = 0.0f, footF = 0.0f;
    float legBelow = 1.0f;
    bool inLeg = (ir <= nLeg);
    bool inBend = (ir > nLeg && ir <= nLeg + nBend);
    bool inFoot = (ir > nLeg + nBend);

    if (inLeg) {
      legT = float(ir) / float(nLeg);
      float y = lerpf(yLegTop, yArc, legT);
      float tShin = clampf((legT - legTKnee) / (1.0f - legTKnee), 0.0f, 1.0f); // 0 at knee y=0 -> 1 at ankle
      // Hidden proximal cap above knee (y > 0) smoothly tucks inside lower thigh!
      float capTop = (legT < legTKnee) ? lerpf(0.60f, 1.0f, smoothstep(0.0f, legTKnee, legT)) : 1.0f;
      // Gate calf swell strictly BELOW knee joint y=0 so thigh-to-calf transition has ZERO doll-joint ring!
      legBelow = smoothstep(0.0f, 0.18f, tShin);
      float gastroMed = gauss(tShin - 0.34f, 0.165f) * legBelow;
      float gastroLat = gauss(tShin - 0.26f, 0.155f) * legBelow;
      float gastroMid = 0.5f * (gastroMed + gastroLat);

      rx     = (lerpf(rKneeX, rAnkleX, std::pow(tShin, 1.02f)) + (rCalf - rKneeX) * (fem ? 0.84f : 0.94f) * gastroMid) * capTop;
      rFront = (lerpf(rKneeF, rAnkleF, std::pow(tShin, 1.02f)) + (rCalf - rKneeF) * (fem ? 0.44f : 0.50f) * gastroMid) * capTop;
      rBack  = (lerpf(rKneeB, rAnkleB, std::pow(tShin, 1.02f)) + (rCalf - rKneeB) * (fem ? 1.40f : 1.54f) * gastroMid) * capTop;
      float zC = lerpf(zKneeOff, 0.0f, smoothstep(0.0f, 0.30f, tShin)) - 0.010f * gastroMid * (1.0f - smoothstep(0.65f, 1.0f, tShin));
      center = {0.0f, y, zC};
    } else if (inBend) {
      bendF = float(ir - nLeg) / float(nBend);
      beta = bendF * (PI * 0.5f);
      center = {0.0f, yArc - R_arc * std::sin(beta), zArc - R_arc * std::cos(beta)};
      float heelPeak = gauss(bendF - 0.52f, 0.26f);
      rx     = lerpf(rAnkleX, 0.0325f * sc, bendF) + 0.0020f * sc * gauss(bendF - 0.45f, 0.22f);
      rFront = lerpf(rAnkleF, 0.0290f * sc, bendF); // Strictly < R_arc (0.054) -> silky smooth anterior ankle crease!
      // Natural rounded calcaneus heel sitting softly right on soleY!
      rBack  = lerpf(rAnkleB, 0.0360f * sc, bendF) + 0.038f * sc * heelPeak;
    } else {
      footF = float(ir - nLeg - nBend) / float(nFoot); // 0 = midfoot instep (zArc) -> 1 = metatarsal toe-root ridge
      float zMeta = 0.114f * sc;
      float z = lerpf(zArc, zMeta, footF);
      // Graceful slim midfoot waist -> fuller forefoot ball -> softly rounded distal metatarsal edge!
      float xShift = -medial * 0.0036f * sc * gauss(footF - 0.12f, 0.30f);
      float wMid = lerpf(0.0325f * sc, 0.0418f * sc, smoothstep(0.0f, 0.72f, footF));
      float endRound = (footF > 0.88f) ? std::max(0.62f, std::cos(((footF - 0.88f) / 0.12f) * PI * 0.36f)) : 1.0f;
      rx = wMid * endRound;

      float yTop = soleY + lerpf(0.064f * sc, 0.0205f * sc, std::pow(footF, 0.70f));
      if (footF > 0.90f) yTop = lerpf(yTop, soleY + 0.0155f * sc, (footF - 0.90f) / 0.10f);
      float halfH = std::max(0.006f, (yTop - soleY) * 0.5f);
      center = {xShift, soleY + halfH, z};
      beta = PI * 0.5f;
      rFront = halfH;
      rBack  = halfH;
    }

    Vec3 F{0.0f, std::sin(beta), std::cos(beta)};
    for (int it = 0; it <= nT; ++it) {
      float u = float(it) / float(nT);
      float a = u * TAU;
      float sa = std::sin(a), ca = std::cos(a);
      float xMed = sa * medial; // +1 = medial (inner big-toe side), -1 = lateral (outer pinky side)
      float wFront = smoothstep(-0.25f, 0.25f, ca);
      float rVert = lerpf(rBack, rFront, wFront);

      float dx = sa * rx;
      float dF = ca * rVert;
      float dzExtra = 0.0f;

      if (inLeg) {
        // Asymmetric twin-head gastrocnemius + tibialis anterior + shin crest + Achilles tendon + twin ankle malleoli!
        float isMed = smoothstep(0.12f, 0.88f, xMed);
        float isLat = smoothstep(0.12f, 0.88f, -xMed);
        float isBack = smoothstep(-0.10f, -0.82f, ca);
        float gastroMed = gauss(legT - 0.36f, 0.155f) * legBelow;
        float gastroLat = gauss(legT - 0.275f, 0.145f) * legBelow;
        dx += medial * ((fem ? 0.0040f : 0.0065f) * gastroMed * isMed - (fem ? 0.0032f : 0.0054f) * gastroLat * isLat);
        // Sculpted posterior twin-head gastrocnemius definition & gentle inter-head valley on male athletic calf
        if (!fem) {
          float postMedHead = gauss(legT - 0.36f, 0.14f) * gauss(xMed - 0.45f, 0.32f) * isBack * legBelow;
          float postLatHead = gauss(legT - 0.28f, 0.13f) * gauss(xMed + 0.48f, 0.32f) * isBack * legBelow;
          float headCleft   = gauss(legT - 0.33f, 0.13f) * gauss(sa, 0.20f) * smoothstep(-0.55f, -0.96f, ca) * legBelow;
          float soleusFlare = gauss(legT - 0.56f, 0.13f) * smoothstep(0.35f, 0.90f, std::abs(sa)) * smoothstep(0.20f, -0.55f, ca) * legBelow;
          float tibAnt      = gauss(legT - 0.34f, 0.18f) * isLat * smoothstep(0.15f, 0.85f, ca) * legBelow;
          dF -= 0.0046f * postMedHead + 0.0038f * postLatHead;
          dF += 0.0024f * headCleft;
          dx += (sa >= 0 ? 1.0f : -1.0f) * 0.0022f * soleusFlare;
          dF += 0.0024f * tibAnt;
        }
        // Tibial shin line
        dF += (fem ? 0.0028f : 0.0036f) * smoothstep(0.45f, 0.98f, ca) * smoothstep(0.15f, 0.72f, legT) * smoothstep(0.98f, 0.80f, legT);
        // Achilles ridge + retro-malleolar hollows
        float achZ = smoothstep(0.54f, 0.96f, legT);
        dF -= (fem ? 0.0040f : 0.0052f) * smoothstep(-0.45f, -0.98f, ca) * achZ;
        dx -= (sa >= 0 ? 1.0f : -1.0f) * (fem ? 0.0034f : 0.0042f) * gauss(std::abs(sa) - 0.65f, 0.24f) * smoothstep(0.0f, -0.75f, ca) * achZ;
        // Twin Ankle Malleoli (medial slightly higher than lateral!)
        float medMal = 0.0042f * gauss(legT - 0.92f, 0.055f) * smoothstep(0.55f, 0.96f, xMed) * gauss(ca - 0.04f, 0.45f);
        float latMal = 0.0038f * gauss(legT - 0.97f, 0.055f) * smoothstep(0.55f, 0.96f, -xMed) * gauss(ca + 0.12f, 0.45f);
        dx += medial * (medMal - latMal);
      } else if (inBend) {
        // Lateral malleolus soft finish on outer ankle + subtle medial instep fullness
        float latMal = 0.0028f * gauss(bendF - 0.08f, 0.10f) * smoothstep(0.55f, 0.96f, -xMed) * gauss(ca + 0.10f, 0.45f);
        dx -= medial * latMal;
      } else if (inFoot) {
        // Asymmetric diagonal metatarsal line: medial big-toe root extends forward, lateral pinky steps back!
        dzExtra = (0.0115f * xMed - 0.0085f * smoothstep(0.10f, -1.0f, xMed)) * sc * smoothstep(0.15f, 1.0f, footF);
        // Medial dorsal instep gracefully higher than outer lateral border!
        if (ca > 0.0f) {
          dF += 0.0048f * sc * xMed * ca * smoothstep(0.0f, 0.72f, footF);
        } else {
          // Slight natural plantar narrowing beneath dorsal border
          dx *= lerpf(1.0f, 0.88f, smoothstep(-0.25f, -0.95f, ca));
        }
      }

      Vec3 pt = center + Vec3{dx, 0.0f, dzExtra} + F * dF;

      // Ground heel & ball of foot smoothly onto soleY while carving high sculpted medial plantar arch!
      if (inBend || inFoot) {
        float archPos = inFoot ? footF : (-0.35f + bendF * 0.35f);
        float medialArch = (fem ? 0.0165f : 0.0130f) * sc
                         * gauss(archPos - 0.14f, 0.28f)
                         * smoothstep(-0.20f, 0.85f, xMed);
        float floorLimit = soleY + medialArch;
        if (pt.y < floorLimit) {
          pt.y = lerpf(pt.y, floorLimit, 0.90f);
        }
        pt.y = std::max(soleY, pt.y);
      }

      rings[ir][it] = pt;
      uvs[ir][it] = {0.03f, 0.03f};
    }
  }

  Mesh m;
  addLoftRings(m, rings, uvs, true, true);
  m.ensureOutwardWinding();
  m.taubinSmooth(1, 0.22f, -0.23f); // Silky smooth continuous ankle-instep-heel flow!

  // 2. FIVE INDIVIDUAL SCULPTED ANATOMICAL TOES (Smoothly Rounded Tips, Natural Cascade!)
  struct ToeSpec {
    float xMedPos;
    float zRoot;
    float length;
    float rW;
    float rH;
    float splayM;
  };
  const ToeSpec toes[5] = {
    { +0.0246f, +0.106f, 0.051f, 0.0114f, 0.0094f, +0.0008f }, // 1. Hallux (Big Toe)
    { +0.0074f, +0.109f, 0.048f, 0.0073f, 0.0070f, +0.0003f }, // 2. 2nd Toe
    { -0.0072f, +0.103f, 0.042f, 0.0068f, 0.0066f, -0.0005f }, // 3. 3rd Toe
    { -0.0198f, +0.094f, 0.036f, 0.0063f, 0.0061f, -0.0010f }, // 4. 4th Toe
    { -0.0306f, +0.083f, 0.029f, 0.0057f, 0.0056f, +0.0022f }  // 5. 5th (Pinky) Toe
  };

  for (int ti = 0; ti < 5; ++ti) {
    const ToeSpec& ts = toes[ti];
    const int nU = 14, nR = 14;
    std::vector<std::vector<Vec3>> trings(nU + 1);
    std::vector<std::vector<Vec2>> tuvs(nU + 1);
    for (int iu = 0; iu <= nU; ++iu) {
      float u = float(iu) / float(nU);
      float z = (ts.zRoot - 0.010f + u * ts.length) * sc;
      float xCenter = medial * (ts.xMedPos + ts.splayM * u * u) * sc;

      // Softly rounded elliptical fingertip/toetip dome (NEVER pinched!)
      float joint = 1.0f - 0.09f * gauss(u - 0.44f, 0.18f) + 0.07f * gauss(u - 0.76f, 0.15f);
      float tipDome = 1.0f;
      if (u > 0.78f) {
        float ut = (u - 0.78f) / 0.22f;
        tipDome = std::max(0.16f, std::sqrt(std::max(0.0f, 1.0f - ut * ut * 0.97f)));
      }
      float rw = ts.rW * sc * lerpf(1.06f, 0.86f, u) * joint * tipDome;
      float rh = ts.rH * sc * lerpf(1.08f, 0.84f, u) * joint * tipDome;

      float archY = 0.0020f * sc * std::sin(u * PI) * (1.0f - 0.48f * smoothstep(0.58f, 0.95f, u));
      float yCenter = soleY + rh * 0.94f + archY + 0.0014f * sc * smoothstep(0.86f, 1.0f, u);

      trings[iu].resize(nR + 1);
      tuvs[iu].resize(nR + 1);
      for (int jr = 0; jr <= nR; ++jr) {
        float a = (float(jr) / float(nR)) * TAU;
        float ca = std::cos(a), sa = std::sin(a);
        float nailFlat = (sa > 0.42f && u > 0.62f && u < 0.92f) ? 0.88f : 1.0f;
        float dy = (sa < 0.0f) ? (-std::pow(-sa, 0.72f) * rh * 0.92f) : (sa * rh * nailFlat);
        float py = std::max(soleY, yCenter + dy);
        trings[iu][jr] = {xCenter + ca * rw, py, z};
        tuvs[iu][jr] = {0.03f, 0.03f};
      }
    }
    Mesh toe;
    addLoftRings(toe, trings, tuvs, true, true);
    toe.ensureOutwardWinding();
    m.append(toe);
  }

  m.computeSmoothNormals(true);
  // Match cylindrical radial normal right at knee crease (y near 0) -> ZERO horizontal knee line!
  for (size_t i = 0; i < m.pos.size(); ++i) {
    const Vec3& p = m.pos[i];
    if (p.y > -0.032f) {
      float wK = smoothstep(-0.032f, 0.002f, p.y) * 0.88f;
      Vec3 nCyl = normalize(Vec3{p.x / rKneeX, 0.0f, (p.z - zKneeOff) / rKneeF});
      m.norm[i] = normalize(lerp3(m.norm[i], nCyl, wK));
    }
  }
  return m;
}

// ============================================================================
// 4. FINE-ART SEAMLESS ARTICULATED 5-FINGER ANIME HANDS (v1.3 SCULPTED!)
//    - Seamless oval wrist + ulnar styloid + sculpted MCP knuckle domes + concave palm + palmar crease
//    - Fuller distal metacarpal arch enveloping finger roots (zero peg-in-socket crease at 90° flexion!)
//    - Interdigital web saddles (Index-Middle-Ring-Pinky) + sculpted Thumb-Index purlicue web
//    - 25x20 high-res 3-phalanx fingers with distinct PIP/DIP knuckles, fleshy pads & raised fingernail plates
// ============================================================================
Mesh buildHand(const BodyParams& bp, int side, int pose) {
  const bool fem = (bp.gender == 0);
  const float sc = fem ? 1.0f : 1.12f;
  const float inward = -float(side); // +X for Right hand, -X for Left hand

  Mesh hand;

  // ---- A. SEAMLESS SCULPTED METACARPAL PALM (Envelops Knuckle Roots Cleanly!) ----
  const float palmLen = 0.077f * sc;
  const float wristRx = fem ? 0.0185f : 0.0230f;
  const float wristRz = fem ? 0.0260f : 0.0315f;
  const float palmThick = 0.0144f * sc;
  const float palmHalfW = 0.0392f * sc;

  const float mcpZ[4] = { +0.0285f, +0.0098f, -0.0092f, -0.0280f };

  const int nP = 24, nR = 36;
  std::vector<std::vector<Vec3>> prings(nP + 1);
  std::vector<std::vector<Vec2>> puvs(nP + 1);
  for (int iy = 0; iy <= nP; ++iy) {
    float t = float(iy) / float(nP);
    // Smooth wrist overlap (+0.015) down cleanly past knuckle arch (-palmLen - 0.004)
    float y = lerpf(0.015f, -palmLen - 0.004f * sc, t);
    float wristCap = (t < 0.06f) ? lerpf(0.88f, 1.0f, t / 0.06f) : 1.0f;
    // Stay fuller through MCP knuckle zone (t=0.88) so finger roots stay buried inside knuckle domes,
    // then close gracefully into a rounded distal saddle!
    float distalSlim = (t > 0.78f) ? lerpf(1.0f, 0.68f, smoothstep(0.78f, 0.96f, t)) : 1.0f;
    float tipRound = (t > 0.93f) ? lerpf(1.0f, 0.52f, smoothstep(0.93f, 1.0f, t)) : 1.0f;
    float rx = lerpf(wristRx, palmThick, smoothstep(0.0f, 0.52f, t)) * wristCap * distalSlim * tipRound;
    float rz = lerpf(wristRz, palmHalfW, smoothstep(0.0f, 0.64f, t)) * wristCap *
               (t > 0.88f ? lerpf(1.0f, 0.84f, smoothstep(0.88f, 1.0f, t)) : 1.0f);
    float cupX = inward * (0.0054f * sc * t * t);

    prings[iy].resize(nR + 1);
    puvs[iy].resize(nR + 1);
    for (int ix = 0; ix <= nR; ++ix) {
      float u = float(ix) / float(nR);
      float a = u * TAU;
      float ca = std::cos(a); // +1 anterior (+Z thumb/index), -1 posterior (-Z pinky)
      float sa = std::sin(a); // sa * inward > 0 = PALM, < 0 = DORSUM

      float px = sa * rx + cupX;
      float pz = ca * rz;

      float isPalm   = smoothstep(-0.10f, 0.80f, sa * inward);
      float isDorsal = smoothstep(-0.10f, 0.80f, -sa * inward);
      float isThumbSide = smoothstep(-0.08f, 0.88f, ca);
      float isPinkySide = smoothstep(-0.08f, 0.88f, -ca);

      // Concave Palmar Hollow + Sculpted Palmar Flexion Crease + Lush Thenar & Hypothenar Pads
      float palmHollow = gauss(t - 0.52f, 0.22f) * gauss(ca, 0.44f) * isPalm;
      px -= inward * (0.0046f * sc * palmHollow);

      // Subtle anatomical heart/head palmar flexion crease across distal palm
      float creaseLine = gauss((t - 0.72f) + 0.08f * ca, 0.042f) * isPalm * (1.0f - 0.35f * ca * ca);
      px -= inward * (0.0014f * sc * creaseLine);

      float thenar = gauss(t - 0.40f, 0.24f) * isPalm * isThumbSide;
      px += inward * (0.0108f * sc * thenar);
      pz += 0.0062f * sc * thenar;

      float hypothenar = gauss(t - 0.48f, 0.25f) * isPalm * isPinkySide;
      px += inward * (0.0058f * sc * hypothenar);

      float distalPad = gauss(t - 0.83f, 0.11f) * isPalm * (1.0f - 0.22f * ca * ca);
      px += inward * (0.0038f * sc * distalPad);

      // Subtle dorsal ulnar styloid bump at outer wrist edge
      float styloid = gauss(t - 0.10f, 0.08f) * isDorsal * isPinkySide;
      px -= inward * (0.0020f * sc * styloid);

      // Sculpted Dorsal MCP Knuckle Domes + Graceful Metacarpal Tendons!
      float knuckleBand = gauss(t - 0.87f, 0.105f) * isDorsal;
      float tendonBand  = smoothstep(0.16f, 0.50f, t) * smoothstep(0.92f, 0.68f, t) * isDorsal;
      float knBump = 0.0f, tendBump = 0.0f;
      for (int k = 0; k < 4; ++k) {
        float dz = pz - mcpZ[k] * sc;
        knBump   += gauss(dz, 0.0076f * sc);
        tendBump += gauss(dz, 0.0042f * sc);
      }
      px -= inward * (0.0044f * sc * knuckleBand * knBump + (fem ? 0.0013f : 0.0020f) * sc * tendonBand * tendBump);

      // Transverse Palmar Arch + Curved Natural Knuckle Line!
      px += inward * (0.0046f * sc * ca * ca * smoothstep(0.35f, 1.0f, t));
      float knuckleArch = (0.0032f - 0.0084f * std::pow(ca - 0.18f, 2.0f)) * sc * smoothstep(0.38f, 1.0f, t);

      prings[iy][ix] = {px, y + knuckleArch, pz};
      puvs[iy][ix] = {0.03f, 0.03f};
    }
  }
  Mesh palmMesh;
  addLoftRings(palmMesh, prings, puvs, true, true);
  palmMesh.ensureOutwardWinding();
  palmMesh.taubinSmooth(1, 0.24f, -0.25f);
  hand.append(palmMesh);

  // Helper: High-Res Sculpted 3-Phalanx Finger (Smooth Spherical MCP Root + PIP/DIP Knuckles + Raised Nail Plate!)
  auto addSculptedPhalanx = [&](
      const std::vector<Vec3>& spine,
      const Vec3& palmDirInit,
      float rBase,
      float pipU,
      float dipU,
      bool isThumb) {
    const int nS = static_cast<int>(spine.size());
    const int nRad = 20;
    std::vector<std::vector<Vec3>> frings(nS);
    std::vector<std::vector<Vec2>> fuvs(nS);

    Vec3 palmDir = palmDirInit;
    for (int i = 0; i < nS; ++i) {
      float u = float(i) / float(nS - 1);
      Vec3 T = (i == 0) ? normalize(spine[1] - spine[0])
             : (i == nS - 1) ? normalize(spine[nS - 1] - spine[nS - 2])
                             : normalize(spine[i + 1] - spine[i - 1]);
      palmDir = palmDir - T * dot(palmDir, T);
      if (dot(palmDir, palmDir) < 1e-8f) palmDir = {inward, 0.0f, 0.0f};
      palmDir = normalize(palmDir);
      Vec3 lat = normalize(cross(T, palmDir));

      // Rounded spherical MCP root cap (tapers smoothly inside palm dome -> ZERO poking lip on 90° bend!)
      float rootDome = 1.0f;
      if (u < 0.09f) {
        float ur = (0.09f - u) / 0.09f;
        rootDome = std::max(0.45f, std::sqrt(std::max(0.0f, 1.0f - ur * ur * 0.72f)));
      }
      float rootFlare = (isThumb ? 0.28f : 0.08f) * smoothstep(0.28f, 0.06f, u) * smoothstep(0.0f, 0.08f, u);
      float baseTaper = lerpf(isThumb ? 1.06f : 1.00f, isThumb ? 0.76f : 0.68f, std::pow(u, 0.88f)) + rootFlare;
      float pipJoint = gauss(u - pipU, 0.058f);
      float dipJoint = (dipU > 0.0f) ? gauss(u - dipU, 0.050f) : 0.0f;

      // Soft hemispherical rounded fingertip dome
      float tipDome = 1.0f;
      if (u > 0.86f) {
        float ut = (u - 0.86f) / 0.14f;
        tipDome = std::max(0.14f, std::sqrt(std::max(0.0f, 1.0f - ut * ut * 0.98f)));
      }

      float rLat = rBase * baseTaper * rootDome * (1.0f + 0.085f * pipJoint + 0.058f * dipJoint) * tipDome;
      float rDor = rBase * baseTaper * rootDome * 0.88f * (1.0f + 0.060f * pipJoint + 0.044f * dipJoint) * tipDome;

      float padMid1 = gauss(u - pipU * 0.50f, 0.11f);
      float padMid2 = (dipU > 0.0f) ? gauss(u - (pipU + dipU) * 0.50f, 0.095f) : 0.0f;
      float tipPad  = gauss(u - 0.85f, 0.082f);
      float crease  = pipJoint + 0.82f * dipJoint;

      frings[i].resize(nRad + 1);
      fuvs[i].resize(nRad + 1);
      for (int jr = 0; jr <= nRad; ++jr) {
        float a = (float(jr) / float(nRad)) * TAU;
        float ca = std::cos(a);
        float sa = std::sin(a); // +1 = PALMAR pad, -1 = DORSAL knuckle/nail!

        float lOff = ca * rLat;
        float pOff = sa * rDor;

        if (sa > 0.0f) {
          float pMask = std::pow(sa, 1.3f);
          pOff += rBase * pMask * (0.10f * padMid1 + 0.09f * padMid2 + 0.14f * tipPad - 0.095f * crease);
        } else {
          float dMask = std::pow(-sa, 1.3f);
          // Distinct anatomical dorsal PIP/DIP knuckle ridges
          pOff -= rBase * dMask * (0.11f * pipJoint + 0.072f * dipJoint);
          // Sculpted fingernail bed + subtle cuticle groove + gently raised smooth oval nail plate!
          if (u > 0.77f && u < 0.965f && (-sa) > 0.25f) {
            float nailSide = smoothstep(0.32f, 0.62f, -sa) * (1.0f - smoothstep(0.72f, 0.92f, std::abs(ca)));
            float cuticleGroove = gauss(u - 0.805f, 0.016f) * nailSide;
            float nailPlate = smoothstep(0.805f, 0.845f, u) * smoothstep(0.965f, 0.925f, u) * nailSide;
            // Flatten nail bed slightly, indent cuticle fold, then raise smooth fingernail plate
            pOff = pOff * lerpf(1.0f, 0.88f, nailPlate) - rBase * (0.042f * nailPlate - 0.032f * cuticleGroove);
          }
        }

        frings[i][jr] = spine[i] + lat * lOff + palmDir * pOff;
        fuvs[i][jr] = {0.03f, 0.03f};
      }
    }
    Mesh fm;
    addLoftRings(fm, frings, fuvs, true, true);
    fm.ensureOutwardWinding();
    hand.append(fm);
  };

  // ---- B. FOUR ARTICULATED 3-PHALANX ANIME FINGERS (Seated Inside Sculpted Knuckle Domes!) ----
  struct FingerSpec {
    float zBase;
    float yOff;
    float xOff;
    float totalLen;
    float baseRadius;
    float splayZ;
    float c1, c2, c3;
  };

  const FingerSpec fingersRelaxed[4] = {
    { +0.0285f, +0.0020f, 0.0044f, 0.084f, 0.0079f, +0.048f, 0.20f, 0.26f, 0.15f }, // Index
    { +0.0098f, -0.0020f, 0.0032f, 0.092f, 0.0082f, +0.006f, 0.32f, 0.38f, 0.20f }, // Middle
    { -0.0092f,  0.0005f, 0.0036f, 0.085f, 0.0077f, -0.015f, 0.42f, 0.48f, 0.24f }, // Ring
    { -0.0280f, +0.0068f, 0.0052f, 0.068f, 0.0066f, -0.070f, 0.34f, 0.38f, 0.20f }  // Pinky
  };
  const FingerSpec fingersGrip[4] = {
    { +0.0285f, +0.0020f, 0.0044f, 0.084f, 0.0081f, +0.018f, 1.06f, 1.18f, 0.72f },
    { +0.0098f, -0.0020f, 0.0032f, 0.092f, 0.0085f,  0.000f, 1.14f, 1.24f, 0.78f },
    { -0.0092f,  0.0005f, 0.0036f, 0.085f, 0.0079f, -0.014f, 1.18f, 1.26f, 0.80f },
    { -0.0280f, +0.0068f, 0.0052f, 0.068f, 0.0069f, -0.032f, 1.22f, 1.28f, 0.82f }
  };
  const FingerSpec* fset = (pose == 1) ? fingersGrip : fingersRelaxed;

  Vec3 fingerRoots[4];
  for (int fi = 0; fi < 4; ++fi) {
    const FingerSpec& f = fset[fi];
    const float L1 = f.totalLen * sc * 0.46f;
    const float L2 = f.totalLen * sc * 0.31f;
    const float L3 = f.totalLen * sc * 0.23f;

    // Root starts 16mm INSIDE the fuller knuckle arch so ball-and-socket flexion stays 100% seamless!
    Vec3 p0{inward * f.xOff * sc, -palmLen + 0.016f * sc + f.yOff * sc, f.zBase * sc};
    fingerRoots[fi] = p0;
    auto dirOf = [&](float pitchInward) -> Vec3 {
      return normalize({inward * std::sin(pitchInward), -std::cos(pitchInward), f.splayZ});
    };
    Vec3 j1 = p0 + dirOf(f.c1) * L1;
    Vec3 j2 = j1 + dirOf(f.c1 + f.c2) * L2;
    Vec3 j3 = j2 + dirOf(f.c1 + f.c2 + f.c3) * L3;

    std::vector<Vec3> spine;
    const int sub = 24;
    for (int k = 0; k <= sub; ++k) {
      float u = float(k) / float(sub);
      Vec3 pt = (u < 0.46f) ? lerp3(p0, j1, u / 0.46f)
              : (u < 0.77f) ? lerp3(j1, j2, (u - 0.46f) / 0.31f)
                            : lerp3(j2, j3, (u - 0.77f) / 0.23f);
      spine.push_back(pt);
    }
    for (size_t k = 1; k + 1 < spine.size(); ++k) {
      spine[k] = spine[k] * 0.62f + (spine[k - 1] + spine[k + 1]) * 0.19f;
    }
    addSculptedPhalanx(spine, {inward, 0.0f, 0.0f}, f.baseRadius * sc, 0.46f, 0.77f, false);
  }

  // ---- B2. ANATOMICAL INTERDIGITAL WEB SADDLES (Smooth Skin Bridges Between Finger Roots) ----
  for (int wi = 0; wi < 3; ++wi) {
    Vec3 rA = fingerRoots[wi];
    Vec3 rB = fingerRoots[wi + 1];
    Vec3 mid = (rA + rB) * 0.5f;
    const float halfGapZ = std::abs(rA.z - rB.z) * 0.56f;
    const int nW = 8, nWR = 14;
    std::vector<std::vector<Vec3>> wrings(nW + 1);
    std::vector<std::vector<Vec2>> wuvs(nW + 1);
    for (int iw = 0; iw <= nW; ++iw) {
      float tw = float(iw) / float(nW); // 0 = inside palm, 1 = sloped palmar web edge
      float wy = mid.y - lerpf(0.002f, 0.017f, tw) * sc;
      // Natural palmar slant: dorsal web sits higher, palmar edge extends slightly lower
      float slantX = inward * lerpf(0.0f, 0.0032f, tw) * sc;
      float rxW = lerpf(0.0072f, 0.0026f, smoothstep(0.0f, 1.0f, tw)) * sc;
      float rzW = halfGapZ * lerpf(1.05f, 0.72f, tw);
      wrings[iw].resize(nWR + 1);
      wuvs[iw].resize(nWR + 1);
      for (int jr = 0; jr <= nWR; ++jr) {
        float a = (float(jr) / float(nWR)) * TAU;
        float px = mid.x + slantX + std::sin(a) * rxW;
        float pz = mid.z + std::cos(a) * rzW;
        // Concave distal saddle arch between adjacent finger shafts
        float archY = 0.0032f * sc * tw * (1.0f - std::cos(a) * std::cos(a));
        wrings[iw][jr] = {px, wy + archY, pz};
        wuvs[iw][jr] = {0.03f, 0.03f};
      }
    }
    Mesh web;
    addLoftRings(web, wrings, wuvs, true, true);
    web.ensureOutwardWinding();
    hand.append(web);
  }

  // ---- C. SEAMLESS ROTATED OPPOSABLE THUMB + PURLICUE WEB (Anchored Deep Inside Thenar Pad!) ----
  {
    const float tL1 = 0.038f * sc;
    const float tL2 = 0.029f * sc;
    const float tL3 = 0.024f * sc;
    const float tr0 = 0.0096f * sc;

    Vec3 tp0{inward * 0.006f * sc, -0.022f * sc, +0.020f * sc};
    Vec3 td1, td2, td3;
    Vec3 thumbPalmDir;
    if (pose == 0) {
      td1 = normalize({inward * 0.36f, -0.74f, +0.57f});
      td2 = normalize({inward * 0.44f, -0.83f, +0.34f});
      td3 = normalize({inward * 0.32f, -0.91f, +0.26f});
      thumbPalmDir = normalize({inward * 0.62f, -0.10f, -0.78f});
    } else {
      td1 = normalize({inward * 0.56f, -0.58f, +0.58f});
      td2 = normalize({inward * 0.90f, -0.34f, +0.26f});
      td3 = normalize({inward * 0.88f, -0.20f, -0.42f});
      thumbPalmDir = normalize({inward * 0.42f, -0.28f, -0.86f});
    }
    Vec3 tj1 = tp0 + td1 * tL1;
    Vec3 tj2 = tj1 + td2 * tL2;
    Vec3 tj3 = tj2 + td3 * tL3;

    std::vector<Vec3> spine;
    const int sub = 22;
    for (int k = 0; k <= sub; ++k) {
      float u = float(k) / float(sub);
      Vec3 pt = (u < 0.42f) ? lerp3(tp0, tj1, u / 0.42f)
              : (u < 0.74f) ? lerp3(tj1, tj2, (u - 0.42f) / 0.32f)
                            : lerp3(tj2, tj3, (u - 0.74f) / 0.26f);
      spine.push_back(pt);
    }
    for (size_t k = 1; k + 1 < spine.size(); ++k) {
      spine[k] = spine[k] * 0.62f + (spine[k - 1] + spine[k + 1]) * 0.19f;
    }
    addSculptedPhalanx(spine, thumbPalmDir, tr0, 0.42f, 0.74f, true);

    // Sculpted Thumb-Index Purlicue Web (fuses thenar/thumb MCP smoothly into radial palm edge)
    Vec3 webBase = lerp3(tp0, tj1, 0.35f);
    Vec3 webEdge = lerp3(tj1, fingerRoots[0], 0.48f) + Vec3{inward * 0.002f * sc, 0.008f * sc, 0.0f};
    const int nPW = 9, nPR = 14;
    std::vector<std::vector<Vec3>> pwrings(nPW + 1);
    std::vector<std::vector<Vec2>> pwuvs(nPW + 1);
    for (int ip = 0; ip <= nPW; ++ip) {
      float tw = float(ip) / float(nPW);
      Vec3 c = lerp3(webBase, webEdge, tw);
      // Slight concave curve along purlicue fold
      c.y += 0.0045f * sc * std::sin(tw * PI);
      float rxP = lerpf(0.0095f, 0.0038f, smoothstep(0.0f, 1.0f, tw)) * sc;
      float rzP = lerpf(0.0110f, 0.0052f, smoothstep(0.0f, 1.0f, tw)) * sc;
      pwrings[ip].resize(nPR + 1);
      pwuvs[ip].resize(nPR + 1);
      for (int jr = 0; jr <= nPR; ++jr) {
        float a = (float(jr) / float(nPR)) * TAU;
        pwrings[ip][jr] = {c.x + std::sin(a) * rxP, c.y + std::cos(a) * (rzP * 0.55f), c.z + std::cos(a) * rzP};
        pwuvs[ip][jr] = {0.03f, 0.03f};
      }
    }
    Mesh purlicue;
    addLoftRings(purlicue, pwrings, pwuvs, true, true);
    purlicue.ensureOutwardWinding();
    hand.append(purlicue);
  }

  hand.computeSmoothNormals(true);
  return hand;
}

// ============================================================================
// 5. LAYERED 3D SCULPTED ANIME HAIRSTYLES (8 Signature Styles!)
//    0 = valkyrie        (Long flowing layered anime locks)
//    1 = ponytail        (High heroic swept ponytail + sculpted gather cuff)
//    2 = shadow          (Sharp stylized dark-fantasy short/mid cut)
//    3 = sovereign       (Mid-length noble curtain-parted waves)
//    4 = hime_waves      (Royal princess silky hime bangs, waves & twin ribbons)
//    5 = monarch_mane    (Regal emperor swept mane + upper crest)
//    6 = braided_long    (crown braided halo + 3D woven back plait)
//    7 = wolf_cut        (layered feathered wolf-cut with dynamic crown & nape flicks)
//    Origin (0, 0, 0) = SAME as buildHead (neck base pivot!)
// ============================================================================
Mesh buildHair(const BodyParams& bp, int styleId) {
  const bool fem = (bp.gender == 0);
  // Exact 1:1 shared coordinate basis with buildHead!
  const float yChin = fem ? 0.064f : 0.068f;
  const float H     = fem ? 0.236f : 0.248f;
  const float Wx    = fem ? 0.084f : 0.088f;
  const float Z0    = fem ? 0.094f : 0.098f;
  const float Zback = fem ? 0.112f : 0.118f;
  const float sc    = H / 0.236f;
  const float cy    = yChin + 0.52f * H;

  const float hRx = Wx + (styleId == 4 ? 0.0110f : (styleId == 6 ? 0.0096f : (styleId == 7 ? 0.0095f : 0.0088f))) * sc;
  const float hZf = Z0 + (styleId == 4 ? 0.0102f : (styleId == 7 ? 0.0095f : 0.0088f)) * sc;
  const float hZb = Zback + (styleId == 4 ? 0.0145f : (styleId == 7 ? 0.0125f : 0.0115f)) * sc;

  Mesh hair;

  // Smooth anatomical skull-clearance helper so bangs & cheek sidelocks NEVER clip forehead/brows/cheeks!
  auto pushOutsideFace = [&](Vec3& p, float minMargin) {
    float Y = (p.y - yChin) / H;
    if (Y < -0.15f || Y > 1.03f) return;
    // Compute conservative head envelope at height Y
    float rxHead = Wx;
    float rzFrontHead = Z0 + 0.0042f * sc; // Includes brow ridge margin
    float rzBackHead  = Zback;
    if (Y >= 0.54f) {
      float s = clampf((Y - 0.54f) / 0.46f, 0.0f, 1.0f);
      float dome = std::sqrt(std::max(0.0f, 1.0f - s * s));
      rxHead = Wx * dome * 1.03f;
      rzFrontHead = (Z0 + 0.003f * sc) * dome * 1.03f;
      rzBackHead  = Zback * dome * 1.03f;
    } else if (Y >= 0.0f) {
      float t = clampf((0.54f - Y) / 0.54f, 0.0f, 1.0f);
      rxHead = lerpf(Wx, fem ? 0.024f : 0.030f, std::pow(t, 1.18f));
      rzFrontHead = (Z0 + 0.0045f * sc) - 0.004f * t;
      rzBackHead  = lerpf(Zback, 0.068f * sc, std::pow(t, 1.35f));
    } else {
      // Neck envelope below chin
      rxHead = (fem ? 0.044f : 0.056f);
      rzFrontHead = (fem ? 0.046f : 0.058f);
      rzBackHead  = (fem ? 0.066f : 0.076f);
    }
    rxHead = std::max(rxHead, 0.020f * sc) + minMargin;
    float rzHead = (p.z >= 0.0f ? rzFrontHead : rzBackHead) + minMargin;
    float ex = p.x / rxHead;
    float ez = p.z / rzHead;
    float rEll = std::hypot(ex, ez);
    if (rEll > 1e-4f && rEll < 1.0f) {
      float push = 1.0f / rEll;
      p.x *= push;
      p.z *= push;
    }
  };

  // ---- A. SCULPTED ANIME HAIRLINE CRANIAL VOLUME CAP (Natural Crown Parting + Zero Bald Gaps!) ----
  {
    const int nLat = 20, nLon = 36;
    const float crownTop = (styleId == 4) ? 1.074f
                         : (styleId == 5) ? 1.062f
                         : (styleId == 6) ? 1.060f
                         : (styleId == 7) ? 1.064f
                         : (styleId == 1) ? 1.044f
                         : 1.052f;
    const float partTheta = (styleId == 4 || styleId == 1) ? 0.0f
                          : (styleId == 5) ? -0.58f
                          : (styleId == 6) ? -0.14f
                          : (styleId == 7) ? -0.34f
                          : (styleId == 3) ? -0.26f
                          : -0.20f;
    std::vector<std::vector<Vec3>> rings(nLat + 1);
    std::vector<std::vector<Vec2>> uvs(nLat + 1);
    for (int iy = 0; iy <= nLat; ++iy) {
      float v = float(iy) / float(nLat);
      rings[iy].resize(nLon + 1);
      uvs[iy].resize(nLon + 1);
      for (int ix = 0; ix <= nLon; ++ix) {
        float u = float(ix) / float(nLon);
        float th = (u - 0.5f) * TAU; // 0 = FRONT (+Z), +/-PI/2 = temples, +/-PI = back
        float ct = std::cos(th), st = std::sin(th);
        float absT = std::abs(th);

        // Anatomical anime hairline rim (seamless over temples & nape!)
        float yRimFront = (styleId == 1) ? 0.65f : 0.625f;
        float yRimSide  = 0.415f;
        float yRimBack  = (styleId == 1) ? 0.24f : 0.205f;
        float yRim = lerpf(yRimFront, yRimSide, smoothstep(0.42f, 1.18f, absT));
        yRim = lerpf(yRim, yRimBack, smoothstep(1.42f, 2.22f, absT));

        float yNorm = lerpf(crownTop, yRim, 1.0f - std::cos(v * PI * 0.5f));
        // Subtle natural crown parting dimple near top-front (gives organic volume lift beside the part!)
        float dPart = th - partTheta;
        float partDip = (styleId == 1) ? 0.0f
          : (0.0030f * sc * gauss(dPart, 0.24f) * smoothstep(0.55f, 0.08f, v) * smoothstep(0.02f, 0.14f, v));
        float partLoft = (styleId == 1) ? 0.0f
          : (0.0024f * sc * (gauss(dPart - 0.42f, 0.34f) + gauss(dPart + 0.42f, 0.34f)) * smoothstep(0.65f, 0.12f, v));
        float yWorld = yChin + yNorm * H - partDip + partLoft;

        float radScale = 1.0f;
        if (yNorm > 0.54f) {
          float s = clampf((yNorm - 0.54f) / (crownTop - 0.54f), 0.0f, 1.0f);
          radScale = std::sqrt(std::max(0.0f, 1.0f - s * s));
          float domeLift = (styleId == 4) ? 0.090f
                         : (styleId == 5 || styleId == 7) ? 0.070f
                         : (styleId == 6) ? 0.064f
                         : 0.052f;
          radScale *= (1.0f + domeLift * s * (1.0f - s * s));
        } else {
          float d = clampf((0.54f - yNorm) / 0.35f, 0.0f, 1.0f);
          radScale = 1.0f - 0.14f * d;
        }
        float frontMix = smoothstep(-0.20f, 0.25f, ct);
        float rz = lerpf(hZb, hZf, frontMix);
        if (yNorm < 0.54f && ct < 0.0f) {
          float ub = clampf((0.54f - yNorm) / 0.34f, 0.0f, 1.0f);
          rz = lerpf(rz, 0.072f * sc, ub * ub * smoothstep(0.0f, -0.75f, ct));
        }
        float rimTuck = 1.0f - 0.050f * smoothstep(0.84f, 1.00f, v);
        rings[iy][ix] = {
          st * hRx * radScale * rimTuck,
          yWorld,
          ct * rz * radScale * rimTuck
        };
        uvs[iy][ix] = {u, v};
      }
    }
    Mesh cap;
    addLoftRings(cap, rings, uvs, false, true);
    cap.ensureOutwardWinding();
    hair.append(cap);
  }

  // ---- HELPER: SCULPTED CUPPED ANIME HAIR RIBBON (Silky Convex Outer Face, Feathered Edges, Razor Tapered Tips!) ----
  auto addRibbon = [&](
      const std::vector<Vec3>& ctrl,
      float wBase,
      float thickBase,
      float wTip = 0.0005f,
      float taperStart = 0.48f,
      int segsPerSpan = 4,
      float cupDepth = 0.14f,
      float ridgeAmt = 0.22f,
      float tipPow = 1.28f,
      int radSegs = 6,
      bool clampFace = false,
      float faceMargin = 0.0045f) {
    if (ctrl.size() < 2) return;
    std::vector<Vec3> pts;
    pts.reserve((ctrl.size() - 1) * segsPerSpan + 1);
    for (size_t i = 0; i + 1 < ctrl.size(); ++i) {
      Vec3 p0 = ctrl[i == 0 ? 0 : i - 1];
      Vec3 p1 = ctrl[i];
      Vec3 p2 = ctrl[i + 1];
      Vec3 p3 = ctrl[std::min(ctrl.size() - 1, i + 2)];
      for (int s = 0; s < segsPerSpan; ++s) {
        float t = float(s) / float(segsPerSpan);
        float t2 = t * t, t3 = t2 * t;
        Vec3 p = (p1 * 2.0f + (p2 - p0) * t + (p0 * 2.0f - p1 * 5.0f + p2 * 4.0f - p3) * t2 + (p1 * 3.0f - p0 - p2 * 3.0f + p3) * t3) * 0.5f;
        pts.push_back(p);
      }
    }
    pts.push_back(ctrl.back());

    const size_t n = pts.size();
    if (clampFace) {
      for (size_t i = 0; i < n; ++i) {
        float u = float(i) / float(n - 1);
        if (u > 0.16f) {
          float wPush = smoothstep(0.16f, 0.34f, u);
          Vec3 orig = pts[i];
          Vec3 safe = orig;
          pushOutsideFace(safe, faceMargin * sc);
          pts[i] = lerp3(orig, safe, wPush);
        }
      }
    }

    std::vector<std::vector<Vec3>> rings(n);
    std::vector<std::vector<Vec2>> uvs(n);
    for (size_t i = 0; i < n; ++i) {
      float u = float(i) / float(n - 1);
      Vec3 tang;
      if (i == 0) tang = normalize(pts[1] - pts[0]);
      else if (i == n - 1) tang = normalize(pts[n - 1] - pts[n - 2]);
      else tang = normalize(pts[i + 1] - pts[i - 1]);

      float crownBlend = smoothstep(yChin + 0.72f * H, yChin + 0.98f * H, pts[i].y);
      Vec3 ref = normalize(Vec3{pts[i].x, (pts[i].y - cy) * lerpf(0.16f, 0.72f, crownBlend), pts[i].z});
      Vec3 right = cross(ref, tang);
      if (lenSq(right) < 1e-6f) right = cross(Vec3{1, 0, 0}, tang);
      right = normalize(right);
      Vec3 fwd = normalize(cross(tang, right));
      // Guarantee fwd points outward from skull axis so outer convex face faces the camera!
      if (dot(fwd, ref) < 0.0f) {
        fwd = fwd * -1.0f;
        right = right * -1.0f;
      }

      float rootGrow = 0.56f + 0.44f * smoothstep(0.0f, 0.20f, u);
      float tipFade = (u <= taperStart) ? 1.0f : std::pow(clampf((1.0f - u) / std::max(1e-4f, 1.0f - taperStart), 0.0f, 1.0f), tipPow);
      float thickFalloff = lerpf(1.0f, 0.72f, u);
      float w = std::max(wTip, wBase * rootGrow * tipFade);
      float th = std::max(wTip * 0.42f, thickBase * rootGrow * tipFade * thickFalloff);

      rings[i].resize(radSegs + 1);
      uvs[i].resize(radSegs + 1);
      for (int j = 0; j <= radSegs; ++j) {
        float uu = float(j) / float(radSegs);
        float a = uu * TAU;
        float ca = std::cos(a);
        float sa = std::sin(a);
        float cup = -cupDepth * w * (ca * ca);
        float offFwd = 0.0f;
        if (sa >= 0.0f) {
          // Smooth silky convex outer hair surface with subtle anime central highlight plane!
          offFwd = th * (0.86f * std::pow(sa, 0.74f) + ridgeAmt * 0.26f * std::pow(sa, 2.0f)) + cup;
        } else {
          // Thin cupped underside hugging skull/neighboring layers cleanly
          offFwd = -th * (0.30f * std::pow(-sa, 0.85f)) + cup;
        }
        rings[i][j] = pts[i] + right * (ca * w) + fwd * offFwd;
        uvs[i][j] = {uu, u};
      }
    }
    Mesh sub;
    addLoftRings(sub, rings, uvs, true, true);
    sub.ensureOutwardWinding();
    hair.append(sub);
  };

  // Helper: Sculpted round/elliptical braided rope segment or ornamental band
  auto addBraidSegment = [&](const std::vector<Vec3>& ctrl, float rxBase, float rzBase, float tipScale, int radSegs = 6, int segsPerSpan = 3) {
    if (ctrl.size() < 2) return;
    std::vector<Vec3> pts;
    for (size_t i = 0; i + 1 < ctrl.size(); ++i) {
      Vec3 p0 = ctrl[i == 0 ? 0 : i - 1];
      Vec3 p1 = ctrl[i];
      Vec3 p2 = ctrl[i + 1];
      Vec3 p3 = ctrl[std::min(ctrl.size() - 1, i + 2)];
      for (int s = 0; s < segsPerSpan; ++s) {
        float t = float(s) / float(segsPerSpan);
        float t2 = t * t, t3 = t2 * t;
        Vec3 p = (p1 * 2.0f + (p2 - p0) * t + (p0 * 2.0f - p1 * 5.0f + p2 * 4.0f - p3) * t2 + (p1 * 3.0f - p0 - p2 * 3.0f + p3) * t3) * 0.5f;
        pts.push_back(p);
      }
    }
    pts.push_back(ctrl.back());
    std::vector<Vec2> rads(pts.size());
    std::vector<Vec3> refs(pts.size());
    for (size_t i = 0; i < pts.size(); ++i) {
      float u = float(i) / float(pts.size() - 1);
      float swell = lerpf(tipScale, 1.0f, std::sin(u * PI));
      rads[i] = {rxBase * swell, rzBase * swell};
      refs[i] = {0.0f, 0.0f, -1.0f};
    }
    addSplineTube(hair, pts, rads, refs, radSegs, true, true, {0.5f, 0.5f}, true, 0.20f);
  };

  // ---- B. LUSH COHESIVE CUPPED ANIME BANGS (Brow-Framing Tapered Tips, Crystal Eye Clearance, ZERO Forehead Clip!) ----
  // Reference heights: Female eyes=0.412, brows=0.502 | Male eyes=0.432, brows=0.492
  if (styleId == 4) {
    // STYLE 4 (HIME_WAVES): Luminous unified silky-feathered royal hime fringe kissing brow line cleanly!
    const float crownY = yChin + 1.036f * H;
    struct HimeBang { float ang; float tipY; float sweepX; float w; float zLift; float wTip; };
    const HimeBang himeBangs[11] = {
      { -1.10f, 0.345f, -0.004f, 0.036f, 0.006f, 0.0022f },
      { -0.86f, 0.430f, -0.005f, 0.035f, 0.008f, 0.0045f },
      { -0.62f, 0.464f, -0.004f, 0.034f, 0.010f, 0.0060f },
      { -0.40f, 0.474f, -0.003f, 0.033f, 0.011f, 0.0066f },
      { -0.19f, 0.478f, -0.002f, 0.032f, 0.012f, 0.0062f },
      {  0.00f, 0.458f, +0.002f, 0.024f, 0.013f, 0.0014f }, // Delicate feathered royal center wisp
      { +0.19f, 0.478f, +0.002f, 0.032f, 0.012f, 0.0062f },
      { +0.40f, 0.474f, +0.003f, 0.033f, 0.011f, 0.0066f },
      { +0.62f, 0.464f, +0.004f, 0.034f, 0.010f, 0.0060f },
      { +0.86f, 0.430f, +0.005f, 0.035f, 0.008f, 0.0045f },
      { +1.10f, 0.345f, +0.004f, 0.036f, 0.006f, 0.0022f }
    };
    for (int i = 0; i < 11; ++i) {
      const auto& b = himeBangs[i];
      float sa = std::sin(b.ang), ca = std::cos(b.ang);
      float yTip = yChin + b.tipY * H;
      float yMid = lerpf(yChin + 0.78f * H, yTip, 0.52f);
      Vec3 p0{sa * 0.014f * sc, crownY, ca * 0.010f * sc};
      Vec3 p1{sa * (hRx * 0.91f), yChin + 0.88f * H, ca * (hZf * 0.98f) + b.zLift * 0.60f * sc};
      Vec3 p2{sa * (hRx * 1.01f) + b.sweepX * 0.5f * sc, yMid, ca * (hZf * 1.03f) + b.zLift * sc};
      Vec3 p3{sa * (hRx * 0.98f) + b.sweepX * sc, yTip, ca * (hZf * 0.99f) + b.zLift * 0.65f * sc};
      addRibbon({p0, p1, p2, p3}, b.w * sc, 0.0028f * sc, b.wTip * sc, 0.76f, 4, 0.12f, 0.08f, 1.10f, 6, true, 0.0048f);
    }
  } else if (styleId == 5) {
    // STYLE 5 (MONARCH_MANE): Regal asymmetrical forehead sweep with bold brow-framing razor tips!
    const float crownY = yChin + 1.030f * H;
    struct SweepBang { float ang0; float ang1; float tipY; float w; float zLift; };
    const SweepBang monarchBangs[11] = {
      { -1.14f, -1.24f, 0.25f, 0.036f, 0.005f },
      { -0.92f, -1.04f, 0.35f, 0.036f, 0.008f },
      { -0.70f, -0.82f, 0.44f, 0.033f, 0.010f }, // Deep off-center royal parting edge
      { -0.50f, -0.24f, 0.47f, 0.035f, 0.014f }, // Sweeps cleanly across left brow!
      { -0.36f, -0.02f, 0.43f, 0.028f, 0.017f }, // Iconic center-bridge diagonal sweep!
      { -0.22f, +0.18f, 0.46f, 0.033f, 0.016f },
      { -0.04f, +0.44f, 0.47f, 0.036f, 0.015f }, // Clears right eye cleanly!
      { +0.20f, +0.68f, 0.44f, 0.037f, 0.012f },
      { +0.46f, +0.90f, 0.36f, 0.037f, 0.009f },
      { +0.76f, +1.08f, 0.28f, 0.036f, 0.007f },
      { +0.98f, +1.22f, 0.22f, 0.035f, 0.005f }
    };
    for (int i = 0; i < 11; ++i) {
      const auto& b = monarchBangs[i];
      float aMid = lerpf(b.ang0, b.ang1, 0.56f);
      float yTip = yChin + b.tipY * H;
      float yMid = lerpf(yChin + 0.80f * H, yTip, 0.50f);
      Vec3 p0{std::sin(b.ang0) * 0.016f * sc, crownY, std::cos(b.ang0) * 0.012f * sc};
      Vec3 p1{std::sin(lerpf(b.ang0, aMid, 0.45f)) * (hRx * 0.91f), yChin + 0.89f * H, std::cos(lerpf(b.ang0, aMid, 0.45f)) * (hZf * 0.98f) + b.zLift * 0.65f * sc};
      Vec3 p2{std::sin(aMid) * (hRx * 1.02f), yMid, std::cos(aMid) * (hZf * 1.03f) + b.zLift * sc};
      Vec3 p3{std::sin(b.ang1) * (hRx * 0.99f), yTip, std::cos(b.ang1) * (hZf * 1.00f) + b.zLift * 0.55f * sc};
      addRibbon({p0, p1, p2, p3}, b.w * sc, 0.0036f * sc, 0.0006f, 0.58f, 4, 0.14f, 0.20f, 1.22f, 6, true, 0.0050f);
    }
  } else if (styleId == 6) {
    // STYLE 6 (CELESTIAL_BRAID): Lush graceful celestial parted bangs framing brows & outer eyes cleanly!
    const float crownY = yChin + 1.032f * H;
    struct SweepBang { float ang0; float ang1; float tipY; float w; float zLift; };
    const SweepBang celBangs[11] = {
      { -1.08f, -1.18f, 0.28f, 0.035f, 0.005f },
      { -0.84f, -0.98f, 0.36f, 0.035f, 0.007f },
      { -0.58f, -0.76f, 0.44f, 0.034f, 0.010f },
      { -0.34f, -0.52f, 0.475f,0.033f, 0.012f }, // Graceful left parted curtain arc
      { -0.18f, -0.30f, 0.490f,0.028f, 0.013f }, // Soft part inner curve (L)
      { -0.09f, +0.02f, 0.425f,0.018f, 0.014f }, // Delicate center bridge tendril between eyes
      { -0.05f, +0.20f, 0.485f,0.030f, 0.013f }, // Graceful right parted curtain arc
      { +0.16f, +0.44f, 0.470f,0.034f, 0.012f },
      { +0.42f, +0.68f, 0.435f,0.035f, 0.010f },
      { +0.72f, +0.94f, 0.355f,0.035f, 0.008f },
      { +1.00f, +1.16f, 0.275f,0.035f, 0.005f }
    };
    for (int i = 0; i < 11; ++i) {
      const auto& b = celBangs[i];
      float aMid = lerpf(b.ang0, b.ang1, 0.52f);
      float yTip = yChin + b.tipY * H;
      float yMid = lerpf(yChin + 0.78f * H, yTip, 0.52f);
      Vec3 p0{std::sin(b.ang0) * 0.015f * sc, crownY, std::cos(b.ang0) * 0.012f * sc};
      Vec3 p1{std::sin(lerpf(b.ang0, aMid, 0.42f)) * (hRx * 0.91f), yChin + 0.87f * H, std::cos(lerpf(b.ang0, aMid, 0.42f)) * (hZf * 0.98f) + b.zLift * 0.6f * sc};
      Vec3 p2{std::sin(aMid) * (hRx * 1.01f), yMid, std::cos(aMid) * (hZf * 1.03f) + b.zLift * sc};
      Vec3 p3{std::sin(b.ang1) * (hRx * 0.98f), yTip, std::cos(b.ang1) * (hZf * 1.00f) + b.zLift * 0.55f * sc};
      addRibbon({p0, p1, p2, p3}, b.w * sc, 0.0033f * sc, 0.0006f, 0.60f, 4, 0.14f, 0.14f, 1.20f, 6, true, 0.0048f);
    }
  } else if (styleId == 7) {
    // STYLE 7 (WOLF_SPIKED): Iconic stylized layered asymmetric swept wolf-cut bangs (cohesive root -> sharp tips!)
    const float crownY = yChin + 1.034f * H;
    struct WolfBang { float ang0; float ang1; float tipY; float w; float zLift; float flareZ; };
    const WolfBang wolfBangs[11] = {
      { -1.14f, -1.24f, 0.24f, 0.035f, 0.006f, 0.003f },
      { -0.90f, -1.04f, 0.33f, 0.035f, 0.009f, 0.005f },
      { -0.66f, -0.78f, 0.43f, 0.033f, 0.012f, 0.006f }, // Sharp left temple lock
      { -0.46f, -0.56f, 0.465f,0.031f, 0.014f, 0.007f }, // Energetic parted fringe (L)
      { -0.34f, -0.14f, 0.460f,0.033f, 0.016f, 0.008f }, // Diagonal sharp protagonist sweep!
      { -0.19f, +0.06f, 0.405f,0.022f, 0.018f, 0.009f }, // Iconic center-bridge blade wisp clearing eyes!
      { -0.06f, +0.26f, 0.468f,0.034f, 0.016f, 0.008f }, // Sweeps boldly across right brow!
      { +0.16f, +0.50f, 0.460f,0.035f, 0.014f, 0.007f },
      { +0.44f, +0.76f, 0.415f,0.036f, 0.011f, 0.006f },
      { +0.72f, +0.98f, 0.320f,0.035f, 0.009f, 0.005f },
      { +0.96f, +1.18f, 0.230f,0.034f, 0.006f, 0.003f }
    };
    for (int i = 0; i < 11; ++i) {
      const auto& b = wolfBangs[i];
      float aMid = lerpf(b.ang0, b.ang1, 0.52f);
      float yTip = yChin + b.tipY * H;
      float yMid = lerpf(yChin + 0.79f * H, yTip, 0.50f);
      Vec3 p0{std::sin(b.ang0) * 0.016f * sc, crownY, std::cos(b.ang0) * 0.012f * sc};
      Vec3 p1{std::sin(lerpf(b.ang0, aMid, 0.45f)) * (hRx * 0.93f), yChin + 0.89f * H, std::cos(lerpf(b.ang0, aMid, 0.45f)) * (hZf * 1.00f) + b.zLift * 0.7f * sc};
      Vec3 p2{std::sin(aMid) * (hRx * 1.03f), yMid, std::cos(aMid) * (hZf * 1.04f) + b.zLift * sc};
      Vec3 p3{std::sin(b.ang1) * (hRx * 1.00f), yTip, std::cos(b.ang1) * (hZf * 1.01f) + (b.zLift * 0.6f + b.flareZ) * sc};
      addRibbon({p0, p1, p2, p3}, b.w * sc, 0.0038f * sc, 0.0005f, 0.56f, 4, 0.14f, 0.26f, 1.24f, 6, true, 0.0052f);
    }
  } else {
    // STYLES 0, 1, 2, 3: Lush 11-strand silky layered bangs framing brows cleanly with razor-tapered V-tips!
    const float crownY = yChin + 1.020f * H;
    const bool isMaleCut = (styleId == 2 || !fem);
    const bool isCurtain = (styleId == 3);
    struct BangDef { float ang; float tipY; float sweepX; float w; float zLift; };
    const BangDef femBangs[11] = {
      { -1.12f, 0.28f, -0.008f, 0.036f, 0.005f },
      { -0.88f, 0.36f, -0.012f, 0.035f, 0.007f },
      { -0.64f, 0.44f, -0.015f, 0.034f, 0.009f },
      { -0.42f, 0.47f, -0.014f, 0.033f, 0.010f },
      { -0.20f, 0.485f,-0.010f, 0.031f, 0.011f },
      {  0.02f, 0.420f,+0.006f, 0.020f, 0.012f }, // Delicate wispy center bridge lock between eyes!
      { +0.22f, 0.480f,+0.011f, 0.031f, 0.011f },
      { +0.44f, 0.465f,+0.014f, 0.033f, 0.010f },
      { +0.66f, 0.435f,+0.015f, 0.034f, 0.009f },
      { +0.90f, 0.355f,+0.012f, 0.035f, 0.007f },
      { +1.12f, 0.275f,+0.008f, 0.036f, 0.005f }
    };
    const BangDef malBangs[11] = {
      { -1.12f, 0.26f, -0.007f, 0.037f, 0.005f },
      { -0.88f, 0.35f, -0.011f, 0.036f, 0.007f },
      { -0.64f, 0.43f, -0.013f, 0.035f, 0.009f },
      { -0.40f, 0.465f,-0.010f, 0.034f, 0.011f },
      { -0.18f, 0.475f,-0.006f, 0.031f, 0.012f },
      {  0.03f, 0.415f,+0.009f, 0.023f, 0.013f }, // Signature Stylized off-center sweeping bang!
      { +0.24f, 0.470f,+0.011f, 0.032f, 0.012f },
      { +0.46f, 0.460f,+0.013f, 0.034f, 0.010f },
      { +0.68f, 0.425f,+0.014f, 0.035f, 0.009f },
      { +0.90f, 0.345f,+0.011f, 0.036f, 0.007f },
      { +1.12f, 0.255f,+0.007f, 0.037f, 0.005f }
    };
    const BangDef* bangs = isMaleCut ? malBangs : femBangs;
    for (int i = 0; i < 11; ++i) {
      const auto& b = bangs[i];
      float sa = std::sin(b.ang), ca = std::cos(b.ang);
      float curtainSweep = isCurtain ? (b.sweepX * 1.45f) : b.sweepX;
      float tipAdj = isCurtain ? (0.026f * gauss(b.ang, 0.36f)) : 0.0f;
      float yTip = yChin + (b.tipY + tipAdj) * H;
      float yMid = lerpf(yChin + 0.78f * H, yTip, 0.52f);
      Vec3 p0{sa * 0.015f * sc, crownY, ca * 0.011f * sc};
      Vec3 p1{sa * (hRx * 0.90f), yChin + 0.86f * H, ca * (hZf * 0.97f) + b.zLift * 0.55f * sc};
      Vec3 p2{sa * (hRx * 1.00f) + curtainSweep * 0.45f * sc, yMid, ca * (hZf * 1.02f) + b.zLift * sc};
      Vec3 p3{sa * (hRx * 0.97f) + curtainSweep * sc, yTip, ca * (hZf * 0.99f) + b.zLift * 0.50f * sc};
      addRibbon({p0, p1, p2, p3}, b.w * sc, 0.0033f * sc, 0.0006f, 0.60f, 4, 0.14f, isMaleCut ? 0.22f : 0.14f, 1.22f, 6, true, 0.0048f);
    }
  }

  // ---- C. LAYERED WISPY CHEEK & JAW-FRAMING SIDELOCKS (Zero Cheek Clipping!) ----
  for (int side : {-1, 1}) {
    if (styleId == 2) {
      // STYLE 2 (SHADOW): 3-layer sharp stylized temple & jaw-hugging blade locks
      for (int layer = 0; layer < 3; ++layer) {
        float zOff = (layer == 0) ? 0.028f : (layer == 1 ? 0.006f : -0.020f);
        float tipY = (layer == 0) ? (yChin + 0.16f * H) : (layer == 1 ? (yChin + 0.04f * H) : (yChin - 0.03f * sc));
        float wL = (layer == 0) ? 0.024f : (layer == 1 ? 0.030f : 0.036f);
        Vec3 p0{side * 0.018f * sc, yChin + 1.01f * H, 0.006f * sc};
        Vec3 p1{side * (hRx * 1.01f), yChin + 0.72f * H, zOff * sc};
        Vec3 p2{side * (Wx * (1.07f + 0.04f * layer)), yChin + 0.38f * H, (zOff + (layer == 0 ? 0.008f : -0.004f)) * sc};
        Vec3 p3{side * (Wx * (0.94f + 0.09f * layer)), tipY, (zOff + (layer == 0 ? 0.010f : -0.010f)) * sc};
        addRibbon({p0, p1, p2, p3}, wL * sc, 0.0040f * sc, 0.0006f, 0.56f, 4, 0.14f, 0.24f, 1.24f, 6, true, 0.0055f);
      }
    } else if (styleId == 4) {
      // STYLE 4 (HIME_WAVES): Sleek blunt-feathered Hime cheek lock + lush collarbone wave + tucked royal side ribbons!
      {
        Vec3 p0{side * 0.020f * sc, yChin + 1.03f * H, 0.012f * sc};
        Vec3 p1{side * (hRx * 1.01f), yChin + 0.74f * H, 0.032f * sc};
        Vec3 p2{side * (Wx * 1.10f), yChin + 0.42f * H, 0.038f * sc};
        Vec3 p3{side * (Wx * 1.02f), yChin + 0.16f * H, 0.035f * sc};
        Vec3 p4{side * (Wx * 0.90f), yChin + 0.01f * H, 0.029f * sc};
        addRibbon({p0, p1, p2, p3, p4}, 0.029f * sc, 0.0042f * sc, 0.011f * sc, 0.84f, 4, 0.15f, 0.10f, 1.12f, 6, true, 0.0055f);
      }
      {
        Vec3 p0{side * 0.022f * sc, yChin + 1.03f * H, -0.006f * sc};
        Vec3 p1{side * (hRx * 1.04f), yChin + 0.70f * H, -0.008f * sc};
        Vec3 p2{side * (Wx * 1.16f), yChin + 0.34f * H, 0.004f * sc};
        Vec3 p3{side * (Wx * 1.08f), yChin - 0.01f * sc, -0.010f * sc};
        Vec3 p4{side * (Wx * 1.24f), yChin - 0.11f * sc, 0.006f * sc};
        Vec3 p5{side * (Wx * 1.12f), yChin - 0.21f * sc, -0.012f * sc};
        addRibbon({p0, p1, p2, p3, p4, p5}, 0.036f * sc, 0.0054f * sc, 0.0007f, 0.66f, 4, 0.15f, 0.14f, 1.22f, 6, true, 0.0055f);
      }
      // Sculpted Princess Side Silk Ribbon Bows neatly tucked behind temple hairline (ZERO protruding ear horns!)
      {
        Vec3 pinC{side * (hRx * 0.99f), yChin + 0.60f * H, -0.022f * sc};
        for (float bDir : {-1.0f, 1.0f}) {
          Vec3 b0 = pinC;
          Vec3 b1 = pinC + Vec3{side * 0.006f * sc, bDir * 0.012f * sc, -0.018f * sc};
          Vec3 b2 = pinC + Vec3{side * 0.007f * sc, bDir * 0.016f * sc, -0.038f * sc};
          Vec3 b3 = pinC + Vec3{side * 0.002f * sc, bDir * 0.005f * sc, -0.024f * sc};
          addSplineTube(hair, {b0, b1, b2, b3},
                        {{0.004f*sc, 0.0035f*sc}, {0.010f*sc, 0.0035f*sc}, {0.009f*sc, 0.003f*sc}, {0.004f*sc, 0.0028f*sc}},
                        {{float(side),0,0},{float(side),0,0},{float(side),0,0},{float(side),0,0}}, 6, true, true, {0.5f,0.5f}, true, 0.50f);
        }
        for (int tr = 0; tr < 2; ++tr) {
          float zT = (tr == 0) ? -0.010f : -0.026f;
          float dropR = (tr == 0) ? 0.092f : 0.114f;
          Vec3 r0 = pinC;
          Vec3 r1 = pinC + Vec3{side * 0.010f * sc, -dropR * 0.48f * sc, zT * sc};
          Vec3 r2 = pinC + Vec3{side * (0.016f + tr * 0.006f) * sc, -dropR * sc, (zT - 0.018f) * sc};
          addSplineTube(hair, {r0, r1, r2},
                        {{0.005f*sc, 0.0028f*sc}, {0.008f*sc, 0.0026f*sc}, {0.0018f*sc, 0.0014f*sc}},
                        {{float(side),0,0},{float(side),0,0},{float(side),0,0}}, 6, true, true, {0.5f,0.5f}, true, 0.60f);
        }
      }
    } else if (styleId == 5) {
      // STYLE 5 (MONARCH_MANE): Sharp layered temple locks + cohesive backward-swept winglet lock!
      {
        Vec3 p0{side * 0.020f * sc, yChin + 1.02f * H, 0.010f * sc};
        Vec3 p1{side * (hRx * 1.01f), yChin + 0.72f * H, 0.028f * sc};
        Vec3 p2{side * (Wx * 1.09f), yChin + 0.38f * H, 0.034f * sc};
        Vec3 p3{side * (Wx * 0.94f), yChin + 0.08f * H, 0.026f * sc};
        addRibbon({p0, p1, p2, p3}, 0.029f * sc, 0.0042f * sc, 0.0006f, 0.56f, 4, 0.14f, 0.22f, 1.24f, 6, true, 0.0055f);
      }
      {
        Vec3 p0{side * 0.024f * sc, yChin + 1.02f * H, -0.008f * sc};
        Vec3 p1{side * (hRx * 1.05f), yChin + 0.72f * H, -0.012f * sc};
        Vec3 p2{side * (Wx * 1.16f), yChin + 0.36f * H, -0.022f * sc};
        Vec3 p3{side * (Wx * 1.24f), yChin - 0.04f * sc, -0.042f * sc};
        addRibbon({p0, p1, p2, p3}, 0.038f * sc, 0.0054f * sc, 0.0007f, 0.60f, 4, 0.14f, 0.20f, 1.22f, 6, true, 0.0055f);
      }
      {
        Vec3 p0{side * 0.028f * sc, yChin + 0.97f * H, 0.014f * sc};
        Vec3 p1{side * (hRx * 1.06f), yChin + 0.76f * H, -0.014f * sc};
        Vec3 p2{side * (hRx * 1.16f), yChin + 0.56f * H, -0.068f * sc};
        Vec3 p3{side * (hRx * 1.22f), yChin + 0.34f * H, -0.114f * sc};
        addRibbon({p0, p1, p2, p3}, 0.036f * sc, 0.0052f * sc, 0.0007f, 0.56f, 4, 0.14f, 0.22f, 1.24f, 6, false);
      }
    } else if (styleId == 6) {
      // STYLE 6 (CELESTIAL_BRAID): Soft fuller cheek-framing sidelocks + graceful jaw wave + ear-to-plait sweep!
      {
        Vec3 p0{side * 0.018f * sc, yChin + 1.02f * H, 0.016f * sc};
        Vec3 p1{side * (hRx * 0.99f), yChin + 0.72f * H, 0.034f * sc};
        Vec3 p2{side * (Wx * 1.09f), yChin + 0.38f * H, 0.038f * sc};
        Vec3 p3{side * (Wx * 0.96f), yChin + 0.11f * H, 0.032f * sc};
        Vec3 p4{side * (Wx * 0.80f), yChin - 0.025f * sc, 0.022f * sc};
        addRibbon({p0, p1, p2, p3, p4}, 0.028f * sc, 0.0042f * sc, 0.0006f, 0.65f, 4, 0.15f, 0.12f, 1.18f, 6, true, 0.0055f);
      }
      {
        Vec3 p0{side * 0.022f * sc, yChin + 1.02f * H, 0.000f * sc};
        Vec3 p1{side * (hRx * 1.03f), yChin + 0.68f * H, 0.012f * sc};
        Vec3 p2{side * (Wx * 1.14f), yChin + 0.32f * H, 0.016f * sc};
        Vec3 p3{side * (Wx * 1.03f), yChin + 0.03f * H, 0.012f * sc};
        Vec3 p4{side * (Wx * 1.04f), yChin - 0.095f * sc, 0.002f * sc};
        addRibbon({p0, p1, p2, p3, p4}, 0.034f * sc, 0.0050f * sc, 0.0007f, 0.68f, 4, 0.15f, 0.12f, 1.18f, 6, true, 0.0055f);
      }
      // Sleek temple-to-nape swept strand gathering gracefully into the lower-occiput plait root
      {
        Vec3 p0{side * (hRx * 0.96f), yChin + 0.66f * H, 0.016f * sc};
        Vec3 p1{side * (hRx * 1.04f), yChin + 0.46f * H, -0.028f * sc};
        Vec3 p2{side * (hRx * 0.76f), yChin + 0.32f * H, -hZb * 0.82f};
        Vec3 p3{side * 0.010f * sc, yChin + 0.28f * H, -hZb * 0.86f};
        addRibbon({p0, p1, p2, p3}, 0.032f * sc, 0.0050f * sc, 0.009f * sc, 0.82f, 4, 0.14f, 0.12f, 1.08f, 6, false);
      }
    } else if (styleId == 7) {
      // STYLE 7 (WOLF_SPIKED): 3-tier iconic stylized sharp temple + ear-feather + flared wolf-cut jaw flick!
      {
        Vec3 p0{side * 0.018f * sc, yChin + 1.02f * H, 0.014f * sc};
        Vec3 p1{side * (hRx * 1.01f), yChin + 0.72f * H, 0.032f * sc};
        Vec3 p2{side * (Wx * 1.09f), yChin + 0.39f * H, 0.038f * sc};
        Vec3 p3{side * (Wx * 0.92f), yChin + 0.11f * H, 0.032f * sc};
        addRibbon({p0, p1, p2, p3}, 0.026f * sc, 0.0042f * sc, 0.0005f, 0.54f, 4, 0.14f, 0.26f, 1.26f, 6, true, 0.0055f);
      }
      {
        Vec3 p0{side * 0.024f * sc, yChin + 1.01f * H, -0.002f * sc};
        Vec3 p1{side * (hRx * 1.05f), yChin + 0.70f * H, 0.004f * sc};
        Vec3 p2{side * (Wx * 1.16f), yChin + 0.34f * H, -0.008f * sc};
        Vec3 p3{side * (Wx * 1.24f), yChin + 0.03f * H, -0.024f * sc};
        addRibbon({p0, p1, p2, p3}, 0.034f * sc, 0.0052f * sc, 0.0006f, 0.56f, 4, 0.14f, 0.24f, 1.24f, 6, true, 0.0055f);
      }
      {
        Vec3 p0{side * 0.026f * sc, yChin + 0.98f * H, -0.018f * sc};
        Vec3 p1{side * (hRx * 1.06f), yChin + 0.62f * H, -0.028f * sc};
        Vec3 p2{side * (Wx * 1.15f), yChin + 0.22f * H, -0.028f * sc};
        Vec3 p3{side * (Wx * 1.30f), yChin - 0.055f * sc, -0.010f * sc};
        addRibbon({p0, p1, p2, p3}, 0.038f * sc, 0.0056f * sc, 0.0006f, 0.58f, 4, 0.14f, 0.24f, 1.24f, 6, true, 0.0055f);
      }
    } else {
      // STYLES 0, 1, 3: 3-layer wispy face-framing sidelocks (cheek wisp -> jaw C-curve -> temple drape!)
      const float sideDrop = (styleId == 0) ? 0.115f : (styleId == 1 ? 0.072f : 0.088f);
      {
        Vec3 p0{side * 0.018f * sc, yChin + 1.01f * H, 0.014f * sc};
        Vec3 p1{side * (hRx * 0.99f), yChin + 0.72f * H, 0.032f * sc};
        Vec3 p2{side * (Wx * 1.08f), yChin + 0.38f * H, 0.036f * sc};
        Vec3 p3{side * (Wx * 0.95f), yChin + 0.10f * H, 0.032f * sc};
        Vec3 p4{side * (Wx * 0.84f), yChin - 0.025f * sc, 0.022f * sc};
        addRibbon({p0, p1, p2, p3, p4}, 0.022f * sc, 0.0036f * sc, 0.0005f, 0.58f, 4, 0.15f, 0.14f, 1.24f, 6, true, 0.0055f);
      }
      {
        Vec3 p0{side * 0.022f * sc, yChin + 1.01f * H, 0.004f * sc};
        Vec3 p1{side * (hRx * 1.02f), yChin + 0.70f * H, 0.012f * sc};
        Vec3 p2{side * (Wx * 1.11f), yChin + 0.36f * H, 0.016f * sc};
        Vec3 p3{side * (Wx * 1.02f), yChin + 0.05f * H, 0.014f * sc};
        Vec3 p4{side * (Wx * 0.96f), yChin - sideDrop * sc, 0.004f * sc};
        addRibbon({p0, p1, p2, p3, p4}, 0.030f * sc, 0.0044f * sc, 0.0006f, 0.62f, 4, 0.15f, 0.14f, 1.22f, 6, true, 0.0055f);
      }
      {
        Vec3 p0{side * 0.024f * sc, yChin + 1.01f * H, -0.010f * sc};
        Vec3 p1{side * (hRx * 1.04f), yChin + 0.68f * H, -0.016f * sc};
        Vec3 p2{side * (Wx * 1.14f), yChin + 0.34f * H, -0.022f * sc};
        Vec3 p3{side * (Wx * 1.08f), yChin + 0.04f * H, -0.026f * sc};
        Vec3 p4{side * (Wx * 1.05f), yChin - sideDrop * 0.84f * sc, -0.032f * sc};
        addRibbon({p0, p1, p2, p3, p4}, 0.036f * sc, 0.0052f * sc, 0.0007f, 0.64f, 4, 0.14f, 0.14f, 1.20f, 6, true, 0.0055f);
      }
    }
  }

  // ---- D. VOLUMETRIC LAYERED BACK HAIR SHEETS, BRAIDS & SILHOUETTES (Zero Gaps, Zero Neck/Back Clipping!) ----
  if (styleId == 0) {
    // STYLE 0: LONG_FLOWING - Dual-Tier Lush Flowing Layered Long Hair
    const int nLocks = 13;
    for (int i = 0; i < nLocks; ++i) {
      float f = (float(i) / float(nLocks - 1)) * 2.0f - 1.0f;
      float ang = PI + f * 1.48f;
      float sa = std::sin(ang), ca = std::cos(ang);
      float length = lerpf(0.49f, 0.28f, std::abs(f) * 0.85f) * sc;
      float wave = std::sin(f * 3.8f) * 0.018f * sc;
      float outFlare = 1.07f + 0.14f * (1.0f - std::abs(f));
      float depthStep = ((i % 2) == 0 ? -0.008f : 0.004f) * sc;

      Vec3 p0{sa * 0.024f * sc, yChin + 1.025f * H, ca * 0.024f * sc};
      Vec3 p1{sa * (hRx * 1.03f), yChin + 0.72f * H, ca * (hZb * 1.035f)};
      Vec3 p2{sa * (hRx * 1.08f) + wave, yChin + 0.24f * H, ca * (hZb * 1.08f) - 0.018f * sc + depthStep};
      Vec3 p3{sa * (hRx * (1.16f * outFlare)) - wave * 0.65f, yChin - length * 0.48f, ca * (hZb * 1.17f) - 0.042f * sc + depthStep};
      Vec3 p4{sa * (hRx * (1.20f * outFlare)) + wave, yChin - length, ca * (hZb * 1.24f) - 0.056f * sc + depthStep};
      addRibbon({p0, p1, p2, p3, p4}, 0.054f * sc, 0.0090f * sc, 0.0008f, 0.66f, 4, 0.16f, 0.15f, 1.22f, 6, false);
    }
    const int nOuter = 9;
    for (int i = 0; i < nOuter; ++i) {
      float f = (float(i) / float(nOuter - 1)) * 2.0f - 1.0f;
      float ang = PI + f * 1.24f;
      float sa = std::sin(ang), ca = std::cos(ang);
      float length = lerpf(0.38f, 0.22f, std::abs(f)) * sc;
      float wSign = ((i % 2) == 0) ? 1.0f : -1.0f;
      Vec3 p0{sa * 0.028f * sc, yChin + 1.025f * H, ca * 0.026f * sc};
      Vec3 p1{sa * (hRx * 1.08f), yChin + 0.68f * H, ca * (hZb * 1.10f)};
      Vec3 p2{sa * (hRx * 1.16f) + wSign * 0.018f * sc, yChin + 0.16f * H, ca * (hZb * 1.16f) - 0.028f * sc};
      Vec3 p3{sa * (hRx * 1.25f) - wSign * 0.016f * sc, yChin - length * 0.55f, ca * (hZb * 1.24f) - 0.052f * sc};
      Vec3 p4{sa * (hRx * 1.29f) + wSign * 0.014f * sc, yChin - length, ca * (hZb * 1.29f) - 0.064f * sc};
      addRibbon({p0, p1, p2, p3, p4}, 0.036f * sc, 0.0068f * sc, 0.0007f, 0.60f, 4, 0.15f, 0.19f, 1.26f, 6, false);
    }
  } else if (styleId == 1) {
    // STYLE 1: WARRIOR HIGH SWEPT PONYTAIL (Snug Skull Gather + Sleek Satin Tie Band + Lush Silky 2-Tier Plume!)
    const Vec3 tiePos{0.0f, yChin + 0.76f * H, -hZb * 0.98f};
    for (int i = 0; i < 9; ++i) {
      float f = (float(i) / 8.0f) * 2.0f - 1.0f;
      float ang = PI + f * 1.26f;
      Vec3 p0{std::sin(ang) * (hRx * 0.82f), yChin + 0.26f * H, std::cos(ang) * (hZb * 0.76f)};
      Vec3 p1{std::sin(ang) * (hRx * 0.95f), yChin + 0.56f * H, std::cos(ang) * (hZb * 0.97f)};
      Vec3 p2{std::sin(ang) * 0.014f * sc, tiePos.y - 0.004f * sc, tiePos.z + 0.004f * sc};
      addRibbon({p0, p1, p2}, 0.035f * sc, 0.0050f * sc, 0.009f * sc, 0.82f, 3, 0.14f, 0.12f, 1.05f, 6, false);
    }
    // Sleek satin hairband wrap encircling the ponytail root snugly
    {
      const int nBand = 18;
      std::vector<Vec3> bPts;
      std::vector<Vec2> bRads;
      std::vector<Vec3> bRefs;
      const Vec3 bCenter = tiePos + Vec3{0.0f, 0.004f * sc, -0.012f * sc};
      for (int k = 0; k <= nBand; ++k) {
        float a = (float(k) / float(nBand)) * TAU;
        float ca = std::cos(a), sa = std::sin(a);
        Vec3 pt = bCenter + Vec3{ca * 0.024f * sc, sa * 0.022f * sc, sa * 0.009f * sc};
        bPts.push_back(pt);
        bRads.push_back({0.0052f * sc, 0.0046f * sc});
        bRefs.push_back({0.0f, 0.4f, -0.9f});
      }
      addSplineTube(hair, bPts, bRads, bRefs, 8, false, false, {0.5f, 0.5f}, true, 0.10f);
    }
    // Inner lush opaque cascading ponytail plume (11 wide overlapping ribbons!)
    for (int i = 0; i < 11; ++i) {
      float f = (float(i) / 10.0f) * 2.0f - 1.0f;
      float archH = (0.052f - 0.016f * std::abs(f)) * sc;
      float len = lerpf(0.52f, 0.36f, std::abs(f)) * sc;
      float spreadX = f * 0.104f * sc;
      float depthTier = ((i % 2) == 0 ? 0.014f : -0.008f) * sc;
      Vec3 p0 = tiePos + Vec3{f * 0.012f * sc, 0.0f, -0.006f * sc};
      Vec3 p1{spreadX * 0.36f, tiePos.y + archH, tiePos.z - 0.066f * sc + depthTier * 0.4f};
      Vec3 p2{spreadX * 0.80f, tiePos.y - len * 0.30f, tiePos.z - 0.132f * sc + depthTier};
      Vec3 p3{spreadX * 0.98f, tiePos.y - len * 0.68f, tiePos.z - 0.124f * sc + depthTier};
      Vec3 p4{spreadX * 0.84f, tiePos.y - len, tiePos.z - 0.148f * sc + depthTier * 0.5f};
      addRibbon({p0, p1, p2, p3, p4}, 0.047f * sc, 0.0092f * sc, 0.0008f, 0.64f, 4, 0.16f, 0.19f, 1.20f, 6, false);
    }
    // Outer lively wispy silhouette tail strands (8 flowing ribbons for kinetic TPS silhouette!)
    for (int i = 0; i < 8; ++i) {
      float f = (float(i) / 7.0f) * 2.0f - 1.0f;
      float archH = (0.064f - 0.016f * std::abs(f)) * sc;
      float len = lerpf(0.41f, 0.28f, std::abs(f)) * sc;
      float spreadX = f * 0.122f * sc;
      Vec3 p0 = tiePos + Vec3{f * 0.010f * sc, 0.005f * sc, -0.010f * sc};
      Vec3 p1{spreadX * 0.44f, tiePos.y + archH, tiePos.z - 0.080f * sc};
      Vec3 p2{spreadX * 0.90f, tiePos.y - len * 0.42f, tiePos.z - 0.152f * sc};
      Vec3 p3{spreadX * 1.05f, tiePos.y - len, tiePos.z - 0.172f * sc};
      addRibbon({p0, p1, p2, p3}, 0.032f * sc, 0.0064f * sc, 0.0006f, 0.58f, 4, 0.14f, 0.24f, 1.26f, 6, false);
    }
  } else if (styleId == 2) {
    // STYLE 2: SHORT_SPIKY - Crisp Cohesive Layered Short/Mid Cut with Nape Feathering
    const int nLocks = 13;
    for (int i = 0; i < nLocks; ++i) {
      float f = (float(i) / float(nLocks - 1)) * 2.0f - 1.0f;
      float ang = PI + f * 1.46f;
      float sa = std::sin(ang), ca = std::cos(ang);
      float layerVar = ((i % 3) == 0 ? 1.0f : ((i % 3) == 1 ? 0.80f : 0.92f));
      float yEnd = yChin + (0.006f - 0.052f * layerVar * (1.0f - 0.38f * std::abs(f))) * sc;
      Vec3 p0{sa * 0.024f * sc, yChin + 1.025f * H, ca * 0.024f * sc};
      Vec3 p1{sa * (hRx * 1.05f), yChin + 0.74f * H, ca * (hZb * 1.05f)};
      Vec3 p2{sa * (hRx * 1.02f), yChin + 0.36f * H, ca * (hZb * 0.98f) - 0.008f * sc};
      Vec3 p3{sa * (hRx * (0.85f + 0.15f * layerVar)), yEnd, ca * (hZb * 0.89f) - 0.020f * layerVar * sc};
      addRibbon({p0, p1, p2, p3}, 0.050f * sc, 0.0080f * sc, 0.0008f, 0.62f, 4, 0.15f, 0.24f, 1.24f, 6, false);
    }
    // Cohesive tousled upper-occiput layered lift (hugs exact cranial dome curve seamlessly, catches TPS angel-ring!)
    for (int i = 0; i < 8; ++i) {
      float f = (float(i) / 7.0f) * 2.0f - 1.0f;
      float ang = PI + f * 1.22f;
      bool lowFeather = ((i % 2) == 1);
      auto domePt = [&](float s, float dr) -> Vec3 {
        float yN = 0.54f + (1.056f - 0.54f) * s;
        float rs = std::sqrt(std::max(0.0f, 1.0f - s * s)) * (1.0f + 0.058f * s * (1.0f - s * s));
        return { std::sin(ang) * (hRx * rs + dr), yChin + yN * H + dr * s, std::cos(ang) * (hZb * rs + dr) };
      };
      Vec3 p0 = domePt(0.96f, -0.002f * sc);
      Vec3 p1 = domePt(0.74f,  0.005f * sc);
      Vec3 p2 = domePt(lowFeather ? 0.44f : 0.38f,  0.012f * sc);
      Vec3 p3 = domePt(lowFeather ? 0.14f : 0.04f,  (lowFeather ? 0.020f : 0.024f) * sc);
      addRibbon({p0, p1, p2, p3}, 0.039f * sc, 0.0062f * sc, 0.0007f, 0.56f, 3, 0.14f, 0.24f, 1.24f, 6, false);
    }
    // Staggered tapered outer nape silhouette wisps framing high trenchcoat/tactical collars cleanly!
    for (int i = 0; i < 5; ++i) {
      float f = (float(i) / 4.0f) * 2.0f - 1.0f;
      float ang = PI + f * 1.10f;
      float sa = std::sin(ang), ca = std::cos(ang);
      float flickX = (std::abs(f) < 0.05f ? 0.003f : (f > 0.0f ? 0.012f : -0.012f)) * sc;
      float drop = lerpf(0.068f, 0.036f, std::abs(f)) * sc;
      Vec3 p0{sa * (hRx * 0.94f), yChin + 0.48f * H, ca * (hZb * 0.96f)};
      Vec3 p1{sa * (hRx * 1.04f) + flickX * 0.4f, yChin + 0.18f * H, ca * (hZb * 1.04f) - 0.016f * sc};
      Vec3 p2{sa * (hRx * 1.12f) + flickX, yChin - drop, ca * (hZb * 1.10f) - 0.034f * sc};
      addRibbon({p0, p1, p2}, 0.032f * sc, 0.0052f * sc, 0.0006f, 0.54f, 3, 0.14f, 0.26f, 1.24f, 6, false);
    }
  } else if (styleId == 3) {
    // STYLE 3: SIDE_SWEEP - Layered Mid-Length Curtain-Parted Swept Waves
    const int nLocks = 13;
    for (int i = 0; i < nLocks; ++i) {
      float f = (float(i) / float(nLocks - 1)) * 2.0f - 1.0f;
      float ang = PI + f * 1.44f;
      float sa = std::sin(ang), ca = std::cos(ang);
      float drop = lerpf(0.195f, 0.110f, std::abs(f)) * sc;
      float wv = std::sin(f * 3.4f) * 0.014f * sc;
      Vec3 p0{sa * 0.024f * sc, yChin + 1.025f * H, ca * 0.024f * sc};
      Vec3 p1{sa * (hRx * 1.04f), yChin + 0.72f * H, ca * (hZb * 1.04f)};
      Vec3 p2{sa * (hRx * 1.10f) + wv, yChin + 0.26f * H, ca * (hZb * 1.08f) - 0.016f * sc};
      Vec3 p3{sa * (hRx * 1.06f) - wv * 0.5f, yChin - drop, ca * (hZb * 1.11f) - 0.034f * sc};
      addRibbon({p0, p1, p2, p3}, 0.052f * sc, 0.0082f * sc, 0.0008f, 0.64f, 4, 0.16f, 0.17f, 1.22f, 6, false);
    }
    for (int i = 0; i < 8; ++i) {
      float f = (float(i) / 7.0f) * 2.0f - 1.0f;
      float ang = PI + f * 1.22f;
      float sa = std::sin(ang), ca = std::cos(ang);
      float drop = lerpf(0.155f, 0.090f, std::abs(f)) * sc;
      Vec3 p0{sa * 0.028f * sc, yChin + 1.015f * H, ca * 0.026f * sc};
      Vec3 p1{sa * (hRx * 1.09f), yChin + 0.66f * H, ca * (hZb * 1.11f)};
      Vec3 p2{sa * (hRx * 1.19f), yChin + 0.18f * H, ca * (hZb * 1.17f) - 0.024f * sc};
      Vec3 p3{sa * (hRx * 1.15f), yChin - drop, ca * (hZb * 1.20f) - 0.042f * sc};
      addRibbon({p0, p1, p2, p3}, 0.038f * sc, 0.0066f * sc, 0.0007f, 0.58f, 4, 0.15f, 0.19f, 1.24f, 6, false);
    }
  } else if (styleId == 4) {
    // STYLE 4: CASCADING_WAVES - Dual-Tier Cascading Waves with Side Silk Ribbons
    const int nLocks = 13;
    for (int i = 0; i < nLocks; ++i) {
      float f = (float(i) / float(nLocks - 1)) * 2.0f - 1.0f;
      float ang = PI + f * 1.46f;
      float sa = std::sin(ang), ca = std::cos(ang);
      float length = lerpf(0.56f, 0.35f, std::abs(f) * 0.80f) * sc;
      float wSign = ((i % 2) == 0) ? 1.0f : -1.0f;
      float waveX = wSign * 0.022f * sc;
      float flare = 1.09f + 0.18f * (1.0f - std::abs(f));
      float depthStep = ((i % 2) == 0 ? -0.008f : 0.004f) * sc;

      Vec3 p0{sa * 0.025f * sc, yChin + 1.045f * H, ca * 0.025f * sc};
      Vec3 p1{sa * (hRx * 1.04f), yChin + 0.72f * H, ca * (hZb * 1.045f)};
      Vec3 p2{sa * (hRx * 1.11f) + waveX, yChin + 0.20f * H, ca * (hZb * 1.10f) - 0.020f * sc + depthStep};
      Vec3 p3{sa * (hRx * (1.18f * flare)) - waveX * 1.15f, yChin - length * 0.36f, ca * (hZb * 1.20f) - 0.046f * sc + depthStep};
      Vec3 p4{sa * (hRx * (1.26f * flare)) + waveX * 1.25f, yChin - length * 0.72f, ca * (hZb * 1.16f) - 0.032f * sc + depthStep};
      Vec3 p5{sa * (hRx * (1.22f * flare)) - waveX * 0.65f, yChin - length, ca * (hZb * 1.26f) - 0.060f * sc + depthStep};
      addRibbon({p0, p1, p2, p3, p4, p5}, 0.052f * sc, 0.0090f * sc, 0.0008f, 0.68f, 4, 0.16f, 0.15f, 1.22f, 6, false);
    }
    const int nOuter = 9;
    for (int i = 0; i < nOuter; ++i) {
      float f = (float(i) / float(nOuter - 1)) * 2.0f - 1.0f;
      float ang = PI + f * 1.24f;
      float sa = std::sin(ang), ca = std::cos(ang);
      float length = lerpf(0.45f, 0.29f, std::abs(f)) * sc;
      float wSign = ((i % 2) == 0) ? -1.0f : 1.0f;
      Vec3 p0{sa * 0.030f * sc, yChin + 1.035f * H, ca * 0.028f * sc};
      Vec3 p1{sa * (hRx * 1.09f), yChin + 0.68f * H, ca * (hZb * 1.12f)};
      Vec3 p2{sa * (hRx * 1.20f) + wSign * 0.026f * sc, yChin + 0.14f * H, ca * (hZb * 1.22f) - 0.032f * sc};
      Vec3 p3{sa * (hRx * 1.30f) - wSign * 0.028f * sc, yChin - length * 0.55f, ca * (hZb * 1.30f) - 0.058f * sc};
      Vec3 p4{sa * (hRx * 1.34f) + wSign * 0.022f * sc, yChin - length, ca * (hZb * 1.27f) - 0.050f * sc};
      addRibbon({p0, p1, p2, p3, p4}, 0.042f * sc, 0.0078f * sc, 0.0007f, 0.62f, 4, 0.15f, 0.16f, 1.24f, 6, false);
    }
  } else if (styleId == 5) {
    // STYLE 5: SWEPT_MANE - Skull-Hugging Upper Crest + Full Layered Mid-Back Mane
    const int nCrest = 7;
    for (int i = 0; i < nCrest; ++i) {
      float f = (float(i) / float(nCrest - 1)) * 2.0f - 1.0f;
      float ang = PI + f * 1.18f + 0.08f; // Subtle regal asymmetrical sweep
      auto domePt = [&](float s, float dr) -> Vec3 {
        float yN = 0.54f + (1.062f - 0.54f) * s;
        float rs = std::sqrt(std::max(0.0f, 1.0f - s * s)) * (1.0f + 0.072f * s * (1.0f - s * s));
        return { std::sin(ang) * (hRx * rs + dr), yChin + yN * H + dr * s, std::cos(ang) * (hZb * rs + dr) };
      };
      Vec3 p0 = domePt(0.96f, -0.002f * sc);
      Vec3 p1 = domePt(0.76f,  0.005f * sc);
      Vec3 p2 = domePt(0.42f,  0.013f * sc);
      Vec3 p3 = domePt(0.06f,  0.026f * sc);
      addRibbon({p0, p1, p2, p3}, 0.044f * sc, 0.0070f * sc, 0.0007f, 0.58f, 4, 0.15f, 0.23f, 1.24f, 6, false);
    }
    const int nLocks = 13;
    for (int i = 0; i < nLocks; ++i) {
      float f = (float(i) / float(nLocks - 1)) * 2.0f - 1.0f;
      float ang = PI + f * 1.46f;
      float sa = std::sin(ang), ca = std::cos(ang);
      float tier = ((i % 3) == 0 ? 1.0f : ((i % 3) == 1 ? 0.80f : 0.92f));
      float length = lerpf(0.38f, 0.19f, std::abs(f) * 0.85f) * tier * sc;
      float tipKick = ((i % 2) == 0 ? 1.0f : -1.0f) * 0.020f * sc;

      Vec3 p0{sa * 0.024f * sc, yChin + 1.035f * H, ca * 0.024f * sc};
      Vec3 p1{sa * (hRx * 1.04f), yChin + 0.74f * H, ca * (hZb * 1.04f)};
      Vec3 p2{sa * (hRx * 1.10f), yChin + 0.28f * H, ca * (hZb * 1.08f) - 0.018f * sc};
      Vec3 p3{sa * (hRx * 1.18f) + tipKick * 0.5f, yChin - length * 0.52f, ca * (hZb * 1.18f) - 0.040f * sc};
      Vec3 p4{sa * (hRx * 1.26f) + tipKick, yChin - length, ca * (hZb * 1.26f) - 0.062f * sc};
      addRibbon({p0, p1, p2, p3, p4}, 0.052f * sc, 0.0086f * sc, 0.0008f, 0.64f, 4, 0.15f, 0.22f, 1.22f, 6, false);
    }
    const int nMane = 9;
    for (int i = 0; i < nMane; ++i) {
      float f = (float(i) / float(nMane - 1)) * 2.0f - 1.0f;
      float ang = PI + f * 1.30f;
      float sa = std::sin(ang), ca = std::cos(ang);
      float drop = lerpf(0.24f, 0.13f, std::abs(f)) * sc;
      Vec3 p0{sa * 0.030f * sc, yChin + 1.025f * H, ca * 0.024f * sc};
      Vec3 p1{sa * (hRx * 1.09f), yChin + 0.68f * H, ca * (hZb * 1.11f) - 0.015f * sc};
      Vec3 p2{sa * (hRx * 1.22f), yChin + 0.18f * H, ca * (hZb * 1.22f) - 0.048f * sc};
      Vec3 p3{sa * (hRx * 1.35f), yChin - drop, ca * (hZb * 1.31f) - 0.082f * sc};
      addRibbon({p0, p1, p2, p3}, 0.042f * sc, 0.0074f * sc, 0.0007f, 0.58f, 4, 0.14f, 0.25f, 1.24f, 6, false);
    }
  } else if (styleId == 6) {
    // STYLE 6: BRAIDED_LONG - Sculpted Braided Crown Halo + 3D 18-Link Back Plait + Flowing Tail
    // 1. Intertwined 2-strand braided crown headband halo wrapping seamlessly around upper cranium into lower-occiput gather!
    for (int strand = 0; strand < 2; ++strand) {
      const float phase = strand * PI;
      const int nSteps = 28;
      std::vector<Vec3> cPts;
      std::vector<Vec2> cRads;
      std::vector<Vec3> cRefs;
      cPts.reserve(nSteps + 1);
      cRads.reserve(nSteps + 1);
      cRefs.reserve(nSteps + 1);
      for (int k = 0; k <= nSteps; ++k) {
        float t = float(k) / float(nSteps);
        float th = (t - 0.5f) * TAU;
        float st = std::sin(th), ct = std::cos(th);
        float absT = std::abs(th);
        float yNorm = lerpf(0.840f, 0.300f, smoothstep(0.0f, PI, absT));
        float radShell = 1.0f;
        if (yNorm > 0.54f) {
          float s = clampf((yNorm - 0.54f) / (1.060f - 0.54f), 0.0f, 1.0f);
          radShell = std::sqrt(std::max(0.05f, 1.0f - s * s)) * (1.0f + 0.064f * s * (1.0f - s * s));
        } else {
          float d = clampf((0.54f - yNorm) / 0.35f, 0.0f, 1.0f);
          radShell = 1.0f - 0.14f * d;
        }
        float frontMix = smoothstep(-0.20f, 0.25f, ct);
        float rz = lerpf(hZb, hZf, frontMix);
        float twistA = t * TAU * 8.0f + phase;
        float hOffY = std::sin(twistA) * 0.0046f * sc;
        float hOffR = std::cos(twistA) * 0.0036f * sc + 0.0046f * sc;
        Vec3 pt{
          st * (hRx * radShell + hOffR),
          yChin + yNorm * H + hOffY,
          ct * (rz * radShell + hOffR)
        };
        cPts.push_back(pt);
        cRads.push_back({0.0088f * sc, 0.0076f * sc});
        cRefs.push_back(normalize(Vec3{st, 0.35f, ct}));
      }
      addSplineTube(hair, cPts, cRads, cRefs, 6, true, true, {0.5f, 0.5f}, true, 0.16f);
    }

    // 2. Smooth swept-back cranial gather locks converging cleanly into the tucked lower-occiput plait root!
    const Vec3 braidRoot{0.0f, yChin + 0.28f * H, -hZb * 0.84f};
    for (int i = 0; i < 9; ++i) {
      float f = (float(i) / 8.0f) * 2.0f - 1.0f;
      float ang = PI + f * 1.32f;
      float sa = std::sin(ang), ca = std::cos(ang);
      Vec3 p0{sa * 0.024f * sc, yChin + 1.02f * H, ca * 0.024f * sc};
      Vec3 p1{sa * (hRx * 1.02f), yChin + 0.68f * H, ca * (hZb * 1.02f)};
      Vec3 p2{sa * (hRx * 0.60f), yChin + 0.40f * H, ca * (hZb * 0.93f)};
      Vec3 p3 = braidRoot + Vec3{f * 0.014f * sc, 0.006f * sc, 0.006f * sc};
      addRibbon({p0, p1, p2, p3}, 0.042f * sc, 0.0068f * sc, 0.013f * sc, 0.80f, 3, 0.15f, 0.12f, 1.06f, 6, false);
    }

    // 3. True 3D Sculpted Plump Tightly-Woven 18-Link Braided Back Plait (Full Volume in Back AND Side Profile!)
    const float yPlaitTop = braidRoot.y + 0.016f * sc;
    const float yPlaitBot = yChin - 0.295f * sc;
    auto evalPlaitSpine = [&](float t) -> Vec3 {
      float y = lerpf(yPlaitTop, yPlaitBot, t);
      // Smooth organic nape-to-back drape clearing shoulder blades cleanly without shelf or gap!
      float z = lerpf(braidRoot.z, -0.152f * sc, smoothstep(0.0f, 0.78f, t))
              - 0.011f * sc * std::sin(t * PI);
      return {0.0f, y, z};
    };
    // Plump oval inner braided spine core (full depth in Z for lush side silhouette!)
    {
      std::vector<Vec3> corePts;
      std::vector<Vec2> coreRads;
      std::vector<Vec3> coreRefs;
      for (int k = 0; k <= 14; ++k) {
        float t = float(k) / 14.0f;
        corePts.push_back(evalPlaitSpine(t));
        float rC = lerpf(0.0265f, 0.016f, t) * sc;
        coreRads.push_back({rC * 1.26f, rC * 1.14f});
        coreRefs.push_back({0.0f, 0.0f, -1.0f});
      }
      addSplineTube(hair, corePts, coreRads, coreRefs, 8, true, true, {0.5f, 0.5f}, true, 0.08f);
    }
    // 18 tightly pitched, plump 3D interlocking left/right chevron braid lobes!
    const int nLinks = 18;
    for (int k = 0; k < nLinks; ++k) {
      float t0 = float(k) / float(nLinks);
      float t1 = float(k + 1) / float(nLinks);
      float tMid = 0.5f * (t0 + t1);
      float sgn = ((k % 2) == 0) ? -1.0f : 1.0f;
      float widthT = lerpf(0.039f, 0.024f, tMid) * sc;
      float thickT = lerpf(0.0205f, 0.0132f, tMid) * sc;

      Vec3 cTop = evalPlaitSpine(std::max(0.0f, t0 - 0.028f));
      Vec3 cMid = evalPlaitSpine(tMid);
      Vec3 cBot = evalPlaitSpine(std::min(1.0f, t1 + 0.036f));

      Vec3 p0 = cTop + Vec3{sgn * widthT * 0.36f,  0.005f * sc,  0.006f * sc};
      Vec3 p1{sgn * widthT * 0.84f, lerpf(cTop.y, cMid.y, 0.44f), cMid.z - thickT * 0.72f};
      Vec3 p2{sgn * widthT * 0.22f, lerpf(cMid.y, cBot.y, 0.56f), cMid.z - thickT * 0.92f};
      Vec3 p3 = cBot + Vec3{-sgn * widthT * 0.30f, -0.004f * sc,  0.005f * sc};
      addBraidSegment({p0, p1, p2, p3}, thickT * 1.02f, thickT * 0.96f, 0.64f, 6, 3);
    }

    // 4. Sculpted Satin Braid Clasp Ring & Neatly Draped Twin Ribbon Streamers at bottom of plait!
    const Vec3 tieEnd = evalPlaitSpine(1.0f);
    {
      const int nRing = 16;
      std::vector<Vec3> rPts;
      std::vector<Vec2> rRads;
      std::vector<Vec3> rRefs;
      for (int k = 0; k <= nRing; ++k) {
        float a = (float(k) / float(nRing)) * TAU;
        rPts.push_back(tieEnd + Vec3{std::cos(a) * 0.021f * sc, 0.0f, std::sin(a) * 0.019f * sc});
        rRads.push_back({0.0056f * sc, 0.0052f * sc});
        rRefs.push_back({0.0f, 1.0f, 0.0f});
      }
      addSplineTube(hair, rPts, rRads, rRefs, 8, false, false, {0.5f, 0.5f}, true, 0.12f);
      for (int rs : {-1, 1}) {
        Vec3 s0 = tieEnd + Vec3{rs * 0.011f * sc, -0.002f * sc, -0.012f * sc};
        Vec3 s1 = tieEnd + Vec3{rs * 0.034f * sc, -0.064f * sc, -0.018f * sc};
        Vec3 s2 = tieEnd + Vec3{rs * 0.046f * sc, -0.130f * sc, -0.022f * sc};
        addRibbon({s0, s1, s2}, 0.0088f * sc, 0.0025f * sc, 0.0012f * sc, 0.70f, 3, 0.10f, 0.10f, 1.15f, 6, false);
      }
    }

    // 5. Lush Layered Tapered Celestial Flowing Tail fanning gracefully beneath the braid tie!
    for (int i = 0; i < 9; ++i) {
      float f = (float(i) / 8.0f) * 2.0f - 1.0f;
      float len = lerpf(0.195f, 0.130f, std::abs(f)) * sc;
      float spreadX = f * 0.060f * sc;
      float zBias = ((i % 2) == 0 ? -0.010f : 0.004f) * sc;
      Vec3 p0 = tieEnd + Vec3{f * 0.009f * sc, 0.004f * sc, 0.0f};
      Vec3 p1 = tieEnd + Vec3{spreadX * 0.54f, -len * 0.34f, -0.014f * sc + zBias};
      Vec3 p2 = tieEnd + Vec3{spreadX * 0.96f, -len * 0.72f, -0.010f * sc + zBias};
      Vec3 p3 = tieEnd + Vec3{spreadX * 0.80f, -len, -0.018f * sc + zBias};
      addRibbon({p0, p1, p2, p3}, 0.030f * sc, 0.0064f * sc, 0.0006f, 0.56f, 4, 0.15f, 0.18f, 1.24f, 6, false);
    }
  } else {
    // STYLE 7: WOLF_CUT - Cohesive Layered Feathered Wolf-Cut
    // 1. Skull-Hugging Layered Crown Feather Lift (hugs exact cranial dome with subtle energetic tips - ZERO floating loops!)
    const int nTop = 9;
    for (int i = 0; i < nTop; ++i) {
      float f = (float(i) / float(nTop - 1)) * 2.0f - 1.0f;
      float ang = PI + f * 1.26f + 0.05f;
      bool shortFeather = ((i % 2) == 1);
      auto domePt = [&](float s, float dr) -> Vec3 {
        float yN = 0.54f + (1.064f - 0.54f) * s;
        float rs = std::sqrt(std::max(0.0f, 1.0f - s * s)) * (1.0f + 0.072f * s * (1.0f - s * s));
        return { std::sin(ang) * (hRx * rs + dr), yChin + yN * H + dr * s, std::cos(ang) * (hZb * rs + dr) };
      };
      Vec3 p0 = domePt(0.96f, -0.002f * sc);
      Vec3 p1 = domePt(0.76f,  0.005f * sc);
      Vec3 p2 = domePt(shortFeather ? 0.52f : 0.40f, 0.013f * sc);
      Vec3 p3 = domePt(shortFeather ? 0.28f : 0.08f, (shortFeather ? 0.023f : 0.030f) * sc);
      addRibbon({p0, p1, p2, p3}, 0.039f * sc, 0.0064f * sc, 0.0006f, 0.54f, 4, 0.14f, 0.25f, 1.24f, 6, false);
    }
    // 2. Tier 1: Broad Opaque Layered Mid-Nape Wolf Curtain (Full Center Nape Anchor, ZERO sky gaps!)
    const int nLocks = 13;
    for (int i = 0; i < nLocks; ++i) {
      float f = (float(i) / float(nLocks - 1)) * 2.0f - 1.0f;
      float ang = PI + f * 1.46f;
      float sa = std::sin(ang), ca = std::cos(ang);
      // Center lock (i=6) forms a crisp long protagonist nape apex; flanking layers step symmetrically!
      int dCenter = std::abs(i - 6);
      float tier = (dCenter == 0) ? 1.06f : ((dCenter % 2) == 1 ? 0.86f : 0.96f);
      float drop = lerpf(0.172f, 0.074f, std::abs(f) * 0.85f) * tier * sc;
      float kickX = (f == 0.0f ? 0.004f : ((f > 0.0f ? 1.0f : -1.0f) * 0.014f)) * sc;

      Vec3 p0{sa * 0.024f * sc, yChin + 1.035f * H, ca * 0.024f * sc};
      Vec3 p1{sa * (hRx * 1.05f), yChin + 0.74f * H, ca * (hZb * 1.05f)};
      Vec3 p2{sa * (hRx * 1.08f), yChin + 0.30f * H, ca * (hZb * 1.06f) - 0.014f * sc};
      Vec3 p3{sa * (hRx * 1.17f) + kickX, yChin - drop, ca * (hZb * 1.15f) - 0.040f * sc};
      addRibbon({p0, p1, p2, p3}, 0.056f * sc, 0.0082f * sc, 0.0007f, 0.68f, 4, 0.15f, 0.23f, 1.18f, 6, false);
    }
    // 3. Tier 2: Sculpted Wide-Base Feathered Spiky Mid-Back & Nape Wolf-Cut Silhouette Flicks (11 dynamic locks!)
    const int nSpikes = 11;
    for (int i = 0; i < nSpikes; ++i) {
      float f = (float(i) / float(nSpikes - 1)) * 2.0f - 1.0f;
      float ang = PI + f * 1.38f;
      float sa = std::sin(ang), ca = std::cos(ang);
      bool upperRow = ((i % 2) == 1);
      float drop = (upperRow ? lerpf(0.056f, 0.014f, std::abs(f)) : lerpf(0.205f, 0.110f, std::abs(f))) * sc;
      float flareR = upperRow ? 1.26f : 1.30f;
      float latFlick = (std::abs(f) < 0.05f ? 0.0f : (f > 0.0f ? 1.0f : -1.0f)) * (upperRow ? 0.022f : 0.018f) * sc;
      Vec3 p0{sa * 0.026f * sc, yChin + 1.025f * H, ca * 0.024f * sc};
      Vec3 p1{sa * (hRx * 1.08f), yChin + 0.68f * H, ca * (hZb * 1.10f) - 0.009f * sc};
      Vec3 p2{sa * (hRx * 1.18f) + latFlick * 0.4f, yChin + (upperRow ? 0.30f : 0.18f) * H, ca * (hZb * 1.18f) - 0.036f * sc};
      Vec3 p3{sa * (hRx * flareR) + latFlick, yChin - drop, ca * (hZb * 1.25f) - (upperRow ? 0.056f : 0.072f) * sc};
      addRibbon({p0, p1, p2, p3}, 0.044f * sc, 0.0068f * sc, 0.0006f, 0.60f, 4, 0.14f, 0.27f, 1.22f, 6, false);
    }
  }

  hair.computeSmoothNormals(true);
  return hair;
}

// ============================================================================
// 6. C++20 SPATIAL HASH GRID AUTO-FIT SOLVER (Zero-Penetration Cloth & Armor Fit)
//    Fits ANY garment mesh cleanly onto ANY target body mesh with:
//    - 5.5cm Spatial Hash Grid + Exact Point-to-Triangle Signed Distance Projection
//    - Stiffness-weighted Taubin Drapery Relaxation (optional sternum bust-bridging)
//    - 2-Pass Strict Final Zero-Penetration Enforcement + Clearance Telemetry
// ============================================================================
Vec3 closestPointOnTriangle(
    const Vec3& p,
    const Vec3& a,
    const Vec3& b,
    const Vec3& c,
    float& uOut,
    float& vOut) {
  Vec3 ab = b - a, ac = c - a, ap = p - a;
  float d1 = dot(ab, ap), d2 = dot(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) { uOut = 0.0f; vOut = 0.0f; return a; }

  Vec3 bp = p - b;
  float d3 = dot(ab, bp), d4 = dot(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) { uOut = 1.0f; vOut = 0.0f; return b; }

  float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    float v = d1 / (d1 - d3);
    uOut = v; vOut = 0.0f; return a + ab * v;
  }

  Vec3 cp = p - c;
  float d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) { uOut = 0.0f; vOut = 1.0f; return c; }

  float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
    float w = d2 / (d2 - d6);
    uOut = 0.0f; vOut = w; return a + ac * w;
  }

  float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
    uOut = 1.0f - w; vOut = w; return b + (c - b) * w;
  }

  float denom = 1.0f / (va + vb + vc);
  float v = vb * denom;
  float w = vc * denom;
  uOut = v; vOut = w;
  return a + ab * v + ac * w;
}

class SpatialBodyGrid {
  struct CellKey {
    int x, y, z;
    bool operator==(const CellKey& o) const noexcept { return x == o.x && y == o.y && z == o.z; }
  };
  struct KeyHash {
    size_t operator()(const CellKey& k) const noexcept {
      return (size_t(k.x) * 73856093u) ^ (size_t(k.y) * 19349663u) ^ (size_t(k.z) * 83492791u);
    }
  };
  const Mesh& body_;
  float cell_;
  std::unordered_map<CellKey, std::vector<uint32_t>, KeyHash> grid_;

  CellKey cellOf(const Vec3& p) const {
    return {
        int(std::floor(p.x / cell_)),
        int(std::floor(p.y / cell_)),
        int(std::floor(p.z / cell_)),
    };
  }

public:
  explicit SpatialBodyGrid(const Mesh& body, float cellSize = 0.055f)
      : body_(body), cell_(std::max(1e-3f, cellSize)) {
    for (uint32_t ti = 0; ti + 2 < body_.idx.size(); ti += 3) {
      uint32_t i0 = body_.idx[ti], i1 = body_.idx[ti + 1], i2 = body_.idx[ti + 2];
      if (i0 >= body_.pos.size() || i1 >= body_.pos.size() || i2 >= body_.pos.size()) continue;
      const Vec3& a = body_.pos[i0];
      const Vec3& b = body_.pos[i1];
      const Vec3& c = body_.pos[i2];
      Vec3 mn{std::min({a.x, b.x, c.x}), std::min({a.y, b.y, c.y}), std::min({a.z, b.z, c.z})};
      Vec3 mx{std::max({a.x, b.x, c.x}), std::max({a.y, b.y, c.y}), std::max({a.z, b.z, c.z})};
      CellKey c0 = cellOf(mn), c1 = cellOf(mx);
      for (int x = c0.x; x <= c1.x; ++x)
        for (int y = c0.y; y <= c1.y; ++y)
          for (int z = c0.z; z <= c1.z; ++z)
            grid_[{x, y, z}].push_back(ti);
    }
  }

  bool queryClosest(const Vec3& p, float maxSearchRad, Vec3& outPt, Vec3& outNorm, float& outSignedDist) const {
    CellKey ctr = cellOf(p);
    int r = std::max(1, int(std::ceil(maxSearchRad / cell_)));
    float bestD2 = maxSearchRad * maxSearchRad;
    bool found = false;
    Vec3 bestPt{0.0f, 0.0f, 0.0f};
    Vec3 bestN{0.0f, 1.0f, 0.0f};

    for (int dx = -r; dx <= r; ++dx) {
      for (int dy = -r; dy <= r; ++dy) {
        for (int dz = -r; dz <= r; ++dz) {
          auto it = grid_.find({ctr.x + dx, ctr.y + dy, ctr.z + dz});
          if (it == grid_.end()) continue;
          for (uint32_t ti : it->second) {
            uint32_t i0 = body_.idx[ti], i1 = body_.idx[ti + 1], i2 = body_.idx[ti + 2];
            float u = 0.0f, v = 0.0f;
            Vec3 q = closestPointOnTriangle(p, body_.pos[i0], body_.pos[i1], body_.pos[i2], u, v);
            float d2 = lenSq(p - q);
            if (d2 < bestD2) {
              bestD2 = d2;
              bestPt = q;
              float w = 1.0f - u - v;
              bestN = normalize(body_.norm[i0] * w + body_.norm[i1] * u + body_.norm[i2] * v);
              found = true;
            }
          }
        }
      }
    }
    if (!found) return false;
    outPt = bestPt;
    outNorm = bestN;
    outSignedDist = dot(p - bestPt, bestN);
    return true;
  }
};

AutoFitStats autoFitGarmentToBody(
    Mesh& garment,
    const Mesh& body,
    float minClearance,
    float maxSnapDist,
    float stiffness,
    int smoothPasses,
    bool allowBustBridge) {
  AutoFitStats stats{static_cast<int32_t>(garment.pos.size()), 0, 0.0f, 0.0f};
  if (garment.pos.empty() || body.pos.empty() || body.idx.size() < 3) return stats;

  const float effMinClear = std::max(0.0f, minClearance);
  const float effSnap = std::max(maxSnapDist, effMinClear * 3.5f + 0.055f);
  SpatialBodyGrid grid(body, 0.055f);

  // Step 1: Surface collision resolution & parametric clearance wrapping
  for (size_t i = 0; i < garment.pos.size(); ++i) {
    Vec3 cp, cn;
    float sd = 0.0f;
    if (grid.queryClosest(garment.pos[i], effSnap, cp, cn, sd)) {
      if (sd < effMinClear) {
        garment.pos[i] = cp + cn * effMinClear;
        stats.penetrations_resolved++;
      }
    }
  }

  // Step 2: Stiffness-weighted Taubin drapery relaxation (softens bust-bridge & seams)
  if (smoothPasses > 0 && stiffness < 0.99f) {
    float relaxLam = (1.0f - clampf(stiffness, 0.0f, 0.98f)) * (allowBustBridge ? 0.38f : 0.24f);
    garment.taubinSmooth(smoothPasses, relaxLam, -relaxLam * 0.92f);
  }

  // Step 3: Strict final zero-penetration enforcement with concave-wedge bisector resolution
  // Handles both convex surfaces (1-step exact projection) and concave creases like armpits,
  // underbust, or thigh-pelvis junctions where two body surfaces meet within 2 * effMinClear.
  const float targetEps = effMinClear + 0.0003f; // 0.3 mm margin absorbs adjacent triangle curvature
  for (size_t i = 0; i < garment.pos.size(); ++i) {
    Vec3 cp, cn;
    float sd = 0.0f;
    if (!grid.queryClosest(garment.pos[i], effSnap, cp, cn, sd)) continue;
    if (sd >= effMinClear) continue;

    // Fast path: single exact closest-surface projection
    Vec3 pCand = cp + cn * targetEps;
    stats.penetrations_resolved++;

    Vec3 cp2, cn2;
    float sd2 = 0.0f;
    if (!grid.queryClosest(pCand, effSnap, cp2, cn2, sd2) || sd2 >= effMinClear) {
      garment.pos[i] = pCand;
      continue;
    }

    // Concave V-wedge path: march along the accumulated outward cone bisector until BOTH walls clear
    Vec3 dirSum = cn;
    Vec3 cur = pCand;
    for (int sub = 0; sub < 10; ++sub) {
      if (!grid.queryClosest(cur, effSnap, cp2, cn2, sd2)) break;
      if (sd2 >= effMinClear) break;
      dirSum += cn2;
      float dLen = len(dirSum);
      Vec3 pushDir = (dLen > 1e-4f) ? (dirSum / dLen) : cn2;
      float align = std::max(0.25f, dot(pushDir, cn2));
      float stepDist = (targetEps - sd2) / align;
      stepDist = std::min(stepDist, effMinClear * 3.0f + 0.025f);
      cur += pushDir * stepDist;
      stats.penetrations_resolved++;
    }
    garment.pos[i] = cur;
  }

  double clearSum = 0.0;
  int clearCount = 0;
  float minC = 999.0f;
  for (size_t i = 0; i < garment.pos.size(); ++i) {
    Vec3 cp, cn;
    float sd = 0.0f;
    if (grid.queryClosest(garment.pos[i], effSnap, cp, cn, sd)) {
      clearSum += sd;
      clearCount++;
      if (sd < minC) minC = sd;
    }
  }
  if (clearCount == 0) {
    const float wideSnap = std::max(0.45f, effSnap * 3.0f);
    for (size_t i = 0; i < garment.pos.size(); ++i) {
      Vec3 cp, cn;
      float sd = 0.0f;
      if (grid.queryClosest(garment.pos[i], wideSnap, cp, cn, sd)) {
        clearSum += sd;
        clearCount++;
        if (sd < minC) minC = sd;
      }
    }
  }

  stats.min_clearance_mm = (clearCount > 0) ? (minC * 1000.0f) : (effSnap * 1000.0f);
  stats.avg_clearance_mm = (clearCount > 0) ? float((clearSum / clearCount) * 1000.0) : (effSnap * 1000.0f);
  garment.computeSmoothNormals(true);
  return stats;
}

std::vector<Vec3> computeTransferredEllipsoidNormals(
    const std::vector<Vec3>& positions,
    const Vec3& center,
    const Vec3& radii,
    float blend) {
  std::vector<Vec3> out(positions.size(), Vec3{0.0f, 1.0f, 0.0f});
  const float rx2 = std::max(1e-6f, radii.x * radii.x);
  const float ry2 = std::max(1e-6f, radii.y * radii.y);
  const float rz2 = std::max(1e-6f, radii.z * radii.z);
  const float b = clampf(blend, 0.0f, 1.0f);

  for (size_t i = 0; i < positions.size(); ++i) {
    Vec3 d = positions[i] - center;
    Vec3 nSphere = normalize(d);
    Vec3 nEllip = normalize(Vec3{d.x / rx2, d.y / ry2, d.z / rz2});
    out[i] = normalize(lerp3(nSphere, nEllip, b));
  }
  return out;
}

// ============================================================================
// 7. DUAL-LAYER PARAMETRIC GARMENTS (TAILORED FABRIC + METALLIC ACCENTS)
//    Generated parametrically from BodyParams and strictly passed through
//    the C++20 SpatialBodyGrid AutoFit solver against the exact target Torso mesh!
//    setId: 0 = coat_set,      1 = valkyrie_armor,
//           2 = tunic_set,     3 = scholar_robe,
//           4 = dragon_armor,  5 = gothic_dress
// ============================================================================
static AutoFitStats mergeAutoFitStats(const AutoFitStats& a, const AutoFitStats& b) {
  AutoFitStats out{};
  out.vertices_processed = a.vertices_processed + b.vertices_processed;
  out.penetrations_resolved = a.penetrations_resolved + b.penetrations_resolved;
  if (a.vertices_processed > 0 && b.vertices_processed > 0) {
    out.min_clearance_mm = std::min(a.min_clearance_mm, b.min_clearance_mm);
    out.avg_clearance_mm = (a.avg_clearance_mm * float(a.vertices_processed)
                          + b.avg_clearance_mm * float(b.vertices_processed))
                          / float(out.vertices_processed);
  } else if (a.vertices_processed > 0) {
    out.min_clearance_mm = a.min_clearance_mm;
    out.avg_clearance_mm = a.avg_clearance_mm;
  } else {
    out.min_clearance_mm = b.min_clearance_mm;
    out.avg_clearance_mm = b.avg_clearance_mm;
  }
  return out;
}

Mesh buildOutfitFabric(const BodyParams& bp, const Mesh& torsoBody, int setId, AutoFitStats* outStats) {
  const bool fem = (bp.gender == 0);
  Mesh fabric;

  if (setId == 4) {
    // ---- SET 4: DRAGON_ARMOR (High-Collared Imperial War-Tunic + Sculpted Waist Sash + Pleated War-Tassets & Swallowtail Hem!) ----
    AutoFitStats totalSt{0, 0, 999.0f, 0.0f};
    {
      // 1. High-collared regal dragon war-tunic with wrapped silken waist sash
      const int nV = 24, nT = 38;
      const float vStart = 0.27f;
      const float vEnd   = 0.98f;
      std::vector<std::vector<Vec3>> rings(nV + 1);
      std::vector<std::vector<Vec2>> uvs(nV + 1);
      for (int iv = 0; iv <= nV; ++iv) {
        float f = float(iv) / float(nV);
        float v = lerpf(vStart, vEnd, f);
        rings[iv].resize(nT + 1);
        uvs[iv].resize(nT + 1);
        for (int it = 0; it <= nT; ++it) {
          float u = float(it) / float(nT);
          float theta = (u - 0.5f) * TAU;
          float ct = std::cos(theta);
          Vec3 bPt = evalTorsoSurface(bp, v, theta);
          Vec3 rad = normalize(Vec3{bPt.x, 0.0f, bPt.z});
          float ease = 0.015f;
          // Dramatic flared standing dragon mandarin collar behind neck & sides!
          float collarMask = smoothstep(0.80f, 1.0f, f);
          float collarFlare = 0.028f * collarMask * smoothstep(0.55f, -0.45f, ct);
          float collarRise  = 0.022f * collarMask * smoothstep(0.40f, -0.60f, ct);
          // Crisp proud imperial V-notch in front throat
          float frontV = gauss(theta, 0.34f) * smoothstep(0.76f, 1.0f, f);
          float yAdj = collarRise - (fem ? 0.050f : 0.042f) * frontV;
          // Sculpted wrapped imperial dragon waist sash (diagonal fabric fold ripples around v=0.33..0.46)
          float sashEnv = gauss(v - 0.395f, 0.052f);
          float sashFolds = 1.0f + 0.16f * std::sin(theta * 3.0f + v * 22.0f);
          float sashExtra = 0.010f * sashEnv * sashFolds;
          if (fem && v > 0.56f && v < 0.76f) {
            float stern = gauss(theta, 0.22f) * gauss(v - 0.66f, 0.08f);
            ease += 0.011f * bp.bust_size * stern;
          }
          float totalOff = ease + collarFlare + sashExtra;
          rings[iv][it] = {bPt.x + rad.x * totalOff, bPt.y + yAdj, bPt.z + rad.z * totalOff};
          uvs[iv][it] = {u * 3.0f, f * 2.5f};
        }
      }
      Mesh bodice;
      addLoftRings(bodice, rings, uvs, false, false);
      bodice.ensureOutwardWinding();
      totalSt = autoFitGarmentToBody(bodice, torsoBody, 0.013f, 0.095f, 0.36f, 4, true);
      fabric.append(bodice);
    }
    {
      // 2. Flared Multi-Panel Pleated War-Tassets & Dramatic Long Swallowtail Split Back Hem
      const int nV = 18, nT = 48;
      const float skirtLen = fem ? 0.54f : 0.58f;
      const float flareAmt = fem ? 0.148f : 0.118f;
      std::vector<std::vector<Vec3>> outerR(nV + 1);
      std::vector<std::vector<Vec2>> uvs(nV + 1);
      for (int iv = 0; iv <= nV; ++iv) {
        float f = float(iv) / float(nV);
        float yBase = lerpf(0.145f, 0.145f - skirtLen, f);
        float vRef = clampf(lerpf(0.39f, 0.08f, std::min(1.0f, f * 1.45f)), 0.04f, 0.40f);
        outerR[iv].resize(nT + 1);
        uvs[iv].resize(nT + 1);
        for (int it = 0; it <= nT; ++it) {
          float u = float(it) / float(nT);
          float theta = (u - 0.5f) * TAU;
          float ct = std::cos(theta), st = std::sin(theta);
          float absT = std::abs(theta);
          Vec3 bPt = evalTorsoSurface(bp, vRef, theta);
          float radXZ = std::hypot(bPt.x, bPt.z);

          // Crisp war-tasset box pleats + secondary lamellar ripples
          float pleatWave = std::sin(theta * 12.0f) * (0.015f * std::pow(f, 1.10f))
                          + std::cos(theta * 24.0f) * (0.0045f * f * f);
          // Slight outward hip-panel flare over sides
          float tassetFlare = 0.022f * gauss(absT - 1.45f, 0.48f) * std::pow(f, 0.95f);
          float rFinal = radXZ + 0.020f + flareAmt * std::pow(f, 1.22f) + tassetFlare + pleatWave;

          // Heroic front battle slit + side war-tasset panel notches + dramatic forked swallowtail split back hem!
          float frontSlit = smoothstep(0.32f, 0.96f, ct) * (fem ? 0.22f : 0.26f) * f;
          float sidePanelNotch = gauss(absT - 0.88f, 0.18f) * 0.09f * f
                               + gauss(absT - 2.02f, 0.18f) * 0.10f * f;
          float swallowNotch = gauss(absT - PI, 0.22f) * 0.20f * f; // Deep center back split!
          float twinTailPeak = gauss(absT - 2.60f, 0.28f) * 0.14f * f; // Twin long dragon swallowtails!
          float y = yBase + frontSlit + sidePanelNotch + swallowNotch - twinTailPeak;

          outerR[iv][it] = {st * rFinal, y, bPt.z * 0.12f + ct * rFinal};
          uvs[iv][it] = {u * 4.0f, f * 3.0f};
        }
      }
      Mesh tassets;
      addLoftRings(tassets, outerR, uvs, false, false);
      tassets.ensureOutwardWinding();
      AutoFitStats stT = autoFitGarmentToBody(tassets, torsoBody, 0.014f, 0.095f, 0.99f, 0, false);
      totalSt = mergeAutoFitStats(totalSt, stT);
      fabric.append(tassets);
    }
    if (outStats) *outStats = totalSt;
    fabric.computeSmoothNormals(true);
    return fabric;
  }

  if (setId == 5) {
    // ---- SET 5: GOTHIC_DRESS (High-Gothic Aristocrat Long-Coat / Corseted Cathedral Gown + Scalloped Split Front & Flowing Train!) ----
    AutoFitStats totalSt{0, 0, 999.0f, 0.0f};
    {
      // 1. High Gothic Collar + Tailored Corseted Cathedral Bodice
      const int nV = 24, nT = 38;
      const float vStart = 0.26f;
      const float vEnd   = 0.97f;
      std::vector<std::vector<Vec3>> rings(nV + 1);
      std::vector<std::vector<Vec2>> uvs(nV + 1);
      for (int iv = 0; iv <= nV; ++iv) {
        float f = float(iv) / float(nV);
        float v = lerpf(vStart, vEnd, f);
        rings[iv].resize(nT + 1);
        uvs[iv].resize(nT + 1);
        for (int it = 0; it <= nT; ++it) {
          float u = float(it) / float(nT);
          float theta = (u - 0.5f) * TAU;
          float ct = std::cos(theta);
          Vec3 bPt = evalTorsoSurface(bp, v, theta);
          Vec3 rad = normalize(Vec3{bPt.x, 0.0f, bPt.z});
          float ease = 0.013f;
          // Dramatic winged gothic aristocrat high-standing collar behind nape & temples!
          float collarMask = smoothstep(0.80f, 1.0f, f);
          float collarFlare = 0.032f * collarMask * smoothstep(0.48f, -0.52f, ct);
          float collarPeak  = 0.030f * collarMask * gauss(std::abs(theta) - 2.15f, 0.58f);
          // Crisp back-silhouette waist princess-seam cinch (TPS back view!)
          float backDart = gauss(std::abs(theta) - 2.68f, 0.24f) * gauss(v - 0.52f, 0.14f) * smoothstep(0.0f, -0.65f, ct);
          // Refined gothic sweetheart / aristocrat lapel V-cut in front chest
          float frontV = gauss(theta, 0.44f) * smoothstep(0.74f, 1.0f, f);
          float yAdj = collarPeak - (fem ? 0.068f : 0.050f) * frontV;
          // Subtle corset seaming elegance over waist & bust bridge
          if (fem && v > 0.56f && v < 0.76f) {
            float stern = gauss(theta, 0.22f) * gauss(v - 0.66f, 0.08f);
            ease += 0.011f * bp.bust_size * stern;
          }
          float totalOff = ease + collarFlare + 0.0028f * backDart;
          rings[iv][it] = {bPt.x + rad.x * totalOff, bPt.y + yAdj, bPt.z + rad.z * totalOff};
          uvs[iv][it] = {u * 3.0f, f * 2.5f};
        }
      }
      Mesh bodice;
      addLoftRings(bodice, rings, uvs, false, false);
      bodice.ensureOutwardWinding();
      totalSt = autoFitGarmentToBody(bodice, torsoBody, 0.012f, 0.095f, 0.34f, 4, true);
      fabric.append(bodice);
    }
    {
      // 2. Inner Pleated Cathedral Under-Skirt Tier (Graceful Scalloped Gothic Hem)
      const int nV = 12, nT = 36;
      const float innerLen = fem ? 0.42f : 0.36f;
      const float innerFlare = fem ? 0.135f : 0.088f;
      std::vector<std::vector<Vec3>> inR(nV + 1);
      std::vector<std::vector<Vec2>> uvs(nV + 1);
      for (int iv = 0; iv <= nV; ++iv) {
        float f = float(iv) / float(nV);
        float yBase = lerpf(0.132f, 0.132f - innerLen, f);
        float vRef = clampf(lerpf(0.38f, 0.08f, std::min(1.0f, f * 1.45f)), 0.04f, 0.40f);
        inR[iv].resize(nT + 1);
        uvs[iv].resize(nT + 1);
        for (int it = 0; it <= nT; ++it) {
          float u = float(it) / float(nT);
          float theta = (u - 0.5f) * TAU;
          float ct = std::cos(theta), st = std::sin(theta);
          Vec3 bPt = evalTorsoSurface(bp, vRef, theta);
          float radXZ = std::hypot(bPt.x, bPt.z);
          float pleat = std::sin(theta * 14.0f) * (0.011f * std::pow(f, 1.15f));
          float rFinal = radXZ + 0.016f + innerFlare * std::pow(f, 1.25f) + pleat;
          float frontLift = smoothstep(0.35f, 0.98f, ct) * (fem ? 0.08f : 0.18f) * f;
          float scallop = -0.020f * std::abs(std::sin(theta * 6.0f)) * f;
          inR[iv][it] = {st * rFinal, yBase + frontLift + scallop, bPt.z * 0.12f + ct * rFinal};
          uvs[iv][it] = {u * 4.0f, f * 2.60f};
        }
      }
      Mesh underSkirt;
      addLoftRings(underSkirt, inR, uvs, false, false);
      underSkirt.ensureOutwardWinding();
      AutoFitStats stIn = autoFitGarmentToBody(underSkirt, torsoBody, 0.014f, 0.095f, 0.99f, 0, false);
      totalSt = mergeAutoFitStats(totalSt, stIn);
      fabric.append(underSkirt);
    }
    {
      // 3. Outer Majestic Flared Cathedral Overskirt / Aristocrat Coattails (Scalloped Split Front + Flowing Back Train!)
      const int nV = 18, nT = 48;
      const float coatLen = fem ? 0.56f : 0.60f;
      const float flareAmt = fem ? 0.195f : 0.140f;
      std::vector<std::vector<Vec3>> outerR(nV + 1);
      std::vector<std::vector<Vec2>> uvs(nV + 1);
      for (int iv = 0; iv <= nV; ++iv) {
        float f = float(iv) / float(nV);
        float yBase = lerpf(0.140f, 0.140f - coatLen, f);
        float vRef = clampf(lerpf(0.39f, 0.08f, std::min(1.0f, f * 1.45f)), 0.04f, 0.40f);
        outerR[iv].resize(nT + 1);
        uvs[iv].resize(nT + 1);
        for (int it = 0; it <= nT; ++it) {
          float u = float(it) / float(nT);
          float theta = (u - 0.5f) * TAU;
          float ct = std::cos(theta), st = std::sin(theta);
          Vec3 bPt = evalTorsoSurface(bp, vRef, theta);
          float radXZ = std::hypot(bPt.x, bPt.z);

          float organPleats = std::sin(theta * 10.0f) * (0.019f * std::pow(f, 1.15f))
                            + std::cos(theta * 20.0f + 0.5f) * (0.0055f * f * f);
          float rFinal = radXZ + 0.028f + flareAmt * std::pow(f, 1.20f) + organPleats;

          // Dramatic wide scalloped gothic split front revealing under-tier/legs + majestic flowing cathedral back train!
          float frontSplit = smoothstep(0.16f, 0.96f, ct) * (fem ? 0.34f : 0.36f) * f;
          float backTrain  = smoothstep(-0.20f, -0.96f, ct) * 0.15f * f;
          float gothicScallops = -0.032f * std::abs(std::sin(theta * 5.0f)) * f;
          float y = yBase + frontSplit - backTrain + gothicScallops;

          outerR[iv][it] = {st * rFinal, y, bPt.z * 0.12f + ct * rFinal};
          uvs[iv][it] = {u * 4.0f, f * 3.0f};
        }
      }
      Mesh coatTail;
      addLoftRings(coatTail, outerR, uvs, false, false);
      coatTail.ensureOutwardWinding();
      AutoFitStats stOut = autoFitGarmentToBody(coatTail, torsoBody, 0.016f, 0.095f, 0.99f, 0, false);
      totalSt = mergeAutoFitStats(totalSt, stOut);
      fabric.append(coatTail);
    }
    if (outStats) *outStats = totalSt;
    fabric.computeSmoothNormals(true);
    return fabric;
  }

  // ---- EXISTING SETS 0..3: TAILORED UPPER BODICE / COAT / TUNIC ----
  {
    const int nV = 22, nT = 36;
    const float vStart = (setId == 3) ? 0.26f : 0.30f; // Waist-hip join
    const float vEnd   = (setId == 1 && fem) ? 0.87f : 0.95f; // High noble collar or elegant neckline
    std::vector<std::vector<Vec3>> rings(nV + 1);
    std::vector<std::vector<Vec2>> uvs(nV + 1);

    for (int iv = 0; iv <= nV; ++iv) {
      float f = float(iv) / float(nV);
      float v = lerpf(vStart, vEnd, f);
      rings[iv].resize(nT + 1);
      uvs[iv].resize(nT + 1);
      for (int it = 0; it <= nT; ++it) {
        float u = float(it) / float(nT);
        float theta = (u - 0.5f) * TAU;
        float ct = std::cos(theta);
        Vec3 bPt = evalTorsoSurface(bp, v, theta);
        Vec3 rad = normalize(Vec3{bPt.x, 0.0f, bPt.z});
        float ease = (setId == 0 ? 0.014f : (setId == 2 ? 0.015f : 0.013f));
        float collarMask = smoothstep(0.83f, 1.0f, f);
        float collarFlare = (setId == 0 || setId == 2) ? (0.021f * collarMask * smoothstep(0.42f, -0.55f, ct)) : 0.0f;
        float collarRise = (setId == 0) ? (0.016f * collarMask * smoothstep(0.35f, -0.55f, ct)) : 0.0f;
        // Structured upper-back tailored storm-flap / shoulder yoke relief for back-view polish
        float backYoke = (setId == 0) ? (0.0034f * gauss(v - 0.78f, 0.075f) * smoothstep(-0.15f, -0.78f, ct)) : 0.0f;
        float yAdj = collarRise;
        if (fem && (setId == 1 || setId == 3) && f > 0.78f) {
          float frontV = gauss(theta, 0.42f) * smoothstep(0.78f, 1.0f, f);
          yAdj = -0.052f * frontV;
        } else if (setId == 0 && f > 0.78f) {
          float frontNotch = gauss(theta, 0.30f) * smoothstep(0.78f, 1.0f, f);
          yAdj -= (fem ? 0.036f : 0.028f) * frontNotch;
        }
        if (fem && v > 0.56f && v < 0.76f) {
          float stern = gauss(theta, 0.22f) * gauss(v - 0.66f, 0.08f);
          ease += 0.011f * bp.bust_size * stern;
        }
        rings[iv][it] = {bPt.x + rad.x * (ease + collarFlare + backYoke), bPt.y + yAdj, bPt.z + rad.z * (ease + collarFlare + backYoke)};
        uvs[iv][it] = {u * 3.0f, f * 2.5f};
      }
    }
    Mesh bodice;
    addLoftRings(bodice, rings, uvs, false, false);
    bodice.ensureOutwardWinding();
    AutoFitStats st = autoFitGarmentToBody(bodice, torsoBody, 0.012f, 0.095f, 0.35f, 4, true);
    if (outStats) *outStats = st;
    fabric.append(bodice);
  }

  // ---- B. FLOWING PLEATED BATTLE-SKIRT / SOVEREIGN SPLIT COAT-TAILS (Double-Sided Shader Luxury Drapery!) ----
  {
    const int nV = 16, nT = 44;
    const float skirtLen = fem
      ? (setId == 3 ? 0.54f : (setId == 1 ? 0.48f : 0.45f))
      : (setId == 0 ? 0.55f : 0.46f);
    const int pleats = (setId == 1) ? 14 : (setId == 3 ? 12 : 10);
    const float flareAmt = fem
      ? (setId == 1 ? 0.145f : (setId == 3 ? 0.165f : 0.128f))
      : 0.102f;

    std::vector<std::vector<Vec3>> outerR(nV + 1);
    std::vector<std::vector<Vec2>> uvs(nV + 1);

    for (int iv = 0; iv <= nV; ++iv) {
      float f = float(iv) / float(nV);
      float yBase = lerpf(0.135f, 0.135f - skirtLen, f);
      float vRef = clampf(lerpf(0.39f, 0.08f, std::min(1.0f, f * 1.45f)), 0.04f, 0.40f);
      outerR[iv].resize(nT + 1);
      uvs[iv].resize(nT + 1);

      for (int it = 0; it <= nT; ++it) {
        float u = float(it) / float(nT);
        float theta = (u - 0.5f) * TAU;
        float ct = std::cos(theta), st = std::sin(theta);
        Vec3 bPt = evalTorsoSurface(bp, vRef, theta);
        float radXZ = std::hypot(bPt.x, bPt.z);
        Vec3 dir{st, 0.0f, ct};

        float pleatWave = std::sin(theta * float(pleats)) * (0.015f * std::pow(f, 1.15f))
                        + std::cos(theta * float(pleats * 2) + 0.7f) * (0.0045f * f * f);
        float rFinal = radXZ + 0.017f + flareAmt * std::pow(f, 1.25f) + pleatWave;

        float frontSlitLift = 0.0f;
        if (!fem || setId == 0 || setId == 2) {
          frontSlitLift = smoothstep(0.35f, 0.96f, ct) * (fem ? 0.14f : 0.22f) * f;
        } else if (setId == 1) {
          frontSlitLift = gauss(std::abs(theta) - 1.35f, 0.30f) * 0.11f * f;
        }
        float backVentNotch = (setId == 0) ? (gauss(std::abs(theta) - PI, 0.18f) * 0.085f * f) : 0.0f;
        float backTrainDrop = smoothstep(-0.25f, -0.95f, ct) * (setId == 3 ? 0.11f : (setId == 0 ? 0.095f : 0.075f)) * f;
        float y = yBase + frontSlitLift + backVentNotch - backTrainDrop;

        outerR[iv][it] = {dir.x * rFinal, y, bPt.z * 0.12f + dir.z * rFinal};
        uvs[iv][it] = {u * 4.0f, f * 3.0f};
      }
    }
    Mesh skirtOut;
    addLoftRings(skirtOut, outerR, uvs, false, false);
    skirtOut.ensureOutwardWinding();
    fabric.append(skirtOut);
  }

  fabric.computeSmoothNormals(true);
  return fabric;
}

// Forged Metal Couture Armor Trims, Gorget, Engraved Belt Buckle & Filigree Chestplate!
Mesh buildOutfitMetal(const BodyParams& bp, const Mesh& torsoBody, int setId) {
  const bool fem = (bp.gender == 0);
  const float sc = fem ? 1.0f : 1.12f;
  Mesh metal;

  if (setId == 4) {
    // ---- SET 4: DRAGON_ARMOR - Lamellar Imperial Chestplate + High Collar Trim + Dragon-Emblem Belt + Horned Dragon Pauldrons! ----
    // 1. Layered Lamellar Imperial Chest Armor Plates
    {
      const int nV = 16, nT = 32;
      const float v0 = 0.47f, v1 = 0.90f;
      std::vector<std::vector<Vec3>> rings(nV + 1);
      std::vector<std::vector<Vec2>> uvs(nV + 1);
      for (int iv = 0; iv <= nV; ++iv) {
        float f = float(iv) / float(nV);
        float v = lerpf(v0, v1, f);
        rings[iv].resize(nT + 1);
        uvs[iv].resize(nT + 1);
        for (int it = 0; it <= nT; ++it) {
          float u = float(it) / float(nT);
          float theta = (u - 0.5f) * TAU;
          Vec3 bPt = evalTorsoSurface(bp, v, theta);
          Vec3 rad = normalize(Vec3{bPt.x, 0.0f, bPt.z});
          float lamellar = 0.0046f * std::sin(f * PI * 6.0f); // Layered overlapping dragon-scale plates!
          float rimBevel = 0.0060f * (gauss(f, 0.08f) + gauss(f - 1.0f, 0.08f));
          float dragonKeel = 0.0095f * gauss(theta, 0.14f) * smoothstep(0.10f, 0.90f, f);
          float off = 0.025f + lamellar + rimBevel + dragonKeel;
          float chev = -0.052f * gauss(theta, 0.50f) * (1.0f - f);
          rings[iv][it] = {bPt.x + rad.x * off, bPt.y + chev, bPt.z + rad.z * off};
          uvs[iv][it] = {u * 2.5f, f * 2.0f};
        }
      }
      Mesh plate;
      addLoftRings(plate, rings, uvs, false, false);
      plate.ensureOutwardWinding();
      autoFitGarmentToBody(plate, torsoBody, 0.025f, 0.10f, 0.72f, 2, true);
      metal.append(plate);
    }
    // 2. High Collar Metallic Trim (Gleaming gilded border hugging the flared dragon collar!)
    {
      const int nSeg = 32;
      std::vector<Vec3> cPts;
      std::vector<Vec2> cRads;
      std::vector<Vec3> cRefs;
      for (int i = 0; i <= nSeg; ++i) {
        float u = float(i) / float(nSeg);
        float theta = (u - 0.5f) * TAU;
        float ct = std::cos(theta);
        Vec3 bPt = evalTorsoSurface(bp, 0.975f, theta);
        Vec3 rad = normalize(Vec3{bPt.x, 0.0f, bPt.z});
        float collarFlare = 0.032f * smoothstep(0.55f, -0.45f, ct);
        float collarRise  = 0.024f * smoothstep(0.40f, -0.60f, ct) - (fem ? 0.048f : 0.040f) * gauss(theta, 0.34f);
        float wingTip = 0.012f * gauss(std::abs(theta) - 1.55f, 0.35f);
        cPts.push_back({bPt.x + rad.x * (0.018f + collarFlare), bPt.y + collarRise + wingTip, bPt.z + rad.z * (0.018f + collarFlare)});
        cRads.push_back({0.0075f * sc, 0.0055f * sc});
        cRefs.push_back({0, 1, 0});
      }
      addSplineTube(metal, cPts, cRads, cRefs, 6, false, false, {0.5f, 0.5f}, true);
    }
    // 3. Engraved Dragon-Emblem Waist Buckle + Imperial Belt + Twin Curled Dragon Whiskers
    {
      const int nV = 6, nT = 32;
      std::vector<std::vector<Vec3>> rings(nV + 1);
      std::vector<std::vector<Vec2>> uvs(nV + 1);
      for (int iv = 0; iv <= nV; ++iv) {
        float f = float(iv) / float(nV);
        float v = lerpf(0.35f, 0.44f, f);
        float bevel = 0.006f * std::sin(f * PI);
        rings[iv].resize(nT + 1);
        uvs[iv].resize(nT + 1);
        for (int it = 0; it <= nT; ++it) {
          float u = float(it) / float(nT);
          float theta = (u - 0.5f) * TAU;
          Vec3 bPt = evalTorsoSurface(bp, v, theta);
          Vec3 rad = normalize(Vec3{bPt.x, 0.0f, bPt.z});
          float emblem = 0.019f * gauss(theta, 0.24f) * std::sin(f * PI);
          float dipY = -0.036f * gauss(theta, 0.32f);
          float off = 0.029f + bevel + emblem;
          rings[iv][it] = {bPt.x + rad.x * off, bPt.y + dipY, bPt.z + rad.z * off};
          uvs[iv][it] = {u * 3.0f, f};
        }
      }
      Mesh belt;
      addLoftRings(belt, rings, uvs, true, true);
      belt.ensureOutwardWinding();
      metal.append(belt);

      // Twin sculpted dragon-horn emblem flourishes flanking center waist buckle
      Vec3 bCenter = evalTorsoSurface(bp, 0.395f, 0.0f);
      float bz = bCenter.z + 0.044f;
      float by = bCenter.y - 0.018f;
      for (int side : {-1, 1}) {
        Vec3 h0{side * 0.014f * sc, by, bz};
        Vec3 h1{side * 0.044f * sc, by + 0.018f * sc, bz - 0.006f};
        Vec3 h2{side * 0.068f * sc, by + 0.046f * sc, bz - 0.022f};
        addSplineTube(metal, {h0, h1, h2}, {{0.0085f*sc, 0.006f*sc}, {0.0065f*sc, 0.005f*sc}, {0.0018f*sc, 0.0018f*sc}},
                      {{0,0,1},{0,0,1},{0,0,1}}, 6, true, true);
      }
    }
    // 4. Sculpted Tiered Horned-Dragon Pauldrons Curving Dramatically Outward!
    for (int side : {-1, 1}) {
      const float shX = side * (bp.shoulder_width - 0.010f);
      const float shY = fem ? 0.458f : 0.480f;
      const float pScale = fem ? 0.88f : 1.08f;
      for (int l = 0; l < 3; ++l) {
        float lf = float(l);
        const int nA = 12, nB = 8;
        std::vector<std::vector<Vec3>> prings(nB + 1);
        std::vector<std::vector<Vec2>> puvs(nB + 1);
        for (int ib = 0; ib <= nB; ++ib) {
          float tb = float(ib) / float(nB);
          prings[ib].resize(nA + 1);
          puvs[ib].resize(nA + 1);
          for (int ia = 0; ia <= nA; ++ia) {
            float ta = float(ia) / float(nA);
            float ang = (ta - 0.5f) * PI * 1.24f;
            float archR = (0.080f + lf * 0.016f) * pScale;
            float spanX = tb * (0.115f + lf * 0.022f) * pScale;
            float dragonFlare = (0.046f + lf * 0.008f) * std::pow(tb, 1.8f) * (1.0f - std::abs(ta - 0.5f) * 1.3f);
            float dropY = -0.044f * tb * tb - lf * 0.024f * pScale + dragonFlare;
            float px = shX + side * (spanX - 0.020f * pScale);
            float py = shY + std::cos(ang) * archR * 0.45f + dropY + 0.026f * pScale;
            float pz = std::sin(ang) * archR * (1.0f + 0.16f * tb);
            prings[ib][ia] = {px, py, pz};
            puvs[ib][ia] = {ta, tb};
          }
        }
        Mesh lame;
        addLoftRings(lame, prings, puvs, false, false);
        metal.append(lame);
      }
      // Twin dramatic upturned curved dragon-horn spikes erupting from pauldron crest!
      for (int hi = 0; hi < 2; ++hi) {
        float zOff = (hi == 0) ? 0.014f : -0.022f;
        float hLen = (hi == 0) ? 1.0f : 0.78f;
        Vec3 d0{shX + side * 0.042f * pScale, shY + 0.056f * pScale, zOff * pScale};
        Vec3 d1{shX + side * (0.105f * hLen) * pScale, shY + (0.095f * hLen) * pScale, (zOff - 0.018f) * pScale};
        Vec3 d2{shX + side * (0.155f * hLen) * pScale, shY + (0.155f * hLen) * pScale, (zOff - 0.048f) * pScale};
        Vec3 d3{shX + side * (0.140f * hLen) * pScale, shY + (0.205f * hLen) * pScale, (zOff - 0.068f) * pScale};
        addSplineTube(metal, {d0, d1, d2, d3},
                      {{0.016f*pScale, 0.014f*pScale}, {0.012f*pScale, 0.010f*pScale}, {0.007f*pScale, 0.006f*pScale}, {0.0018f*pScale, 0.0018f*pScale}},
                      {{0,0,1},{0,0,1},{0,0,1},{0,0,1}}, 7, true, true);
      }
    }
    metal.computeSmoothNormals(true);
    return metal;
  }

  if (setId == 5) {
    // ---- SET 5: GOTHIC_DRESS - Cathedral Filigree Sternum Cross + Winged Collarbone/Shoulder Filigree + Corset Filigree Belt & Hip Accents! ----
    // 1. Delicate Cathedral Collarbone Filigree Gorget Arch
    {
      const int nV = 8, nT = 32;
      const float v0 = 0.76f, v1 = 0.89f;
      std::vector<std::vector<Vec3>> rings(nV + 1);
      std::vector<std::vector<Vec2>> uvs(nV + 1);
      for (int iv = 0; iv <= nV; ++iv) {
        float f = float(iv) / float(nV);
        float v = lerpf(v0, v1, f);
        rings[iv].resize(nT + 1);
        uvs[iv].resize(nT + 1);
        for (int it = 0; it <= nT; ++it) {
          float u = float(it) / float(nT);
          float theta = (u - 0.5f) * TAU;
          Vec3 bPt = evalTorsoSurface(bp, v, theta);
          Vec3 rad = normalize(Vec3{bPt.x, 0.0f, bPt.z});
          float filigreeWave = 0.0038f * std::abs(std::sin(theta * 8.0f)) * std::sin(f * PI);
          float rimBevel = 0.0052f * (gauss(f, 0.12f) + gauss(f - 1.0f, 0.12f));
          float off = 0.022f + rimBevel + filigreeWave;
          float frontDrop = -0.056f * gauss(theta, 0.42f) * (1.0f - f * 0.55f);
          rings[iv][it] = {bPt.x + rad.x * off, bPt.y + frontDrop, bPt.z + rad.z * off};
          uvs[iv][it] = {u * 3.0f, f};
        }
      }
      Mesh gorget;
      addLoftRings(gorget, rings, uvs, false, false);
      gorget.ensureOutwardWinding();
      autoFitGarmentToBody(gorget, torsoBody, 0.023f, 0.10f, 0.72f, 2, true);
      metal.append(gorget);
    }
    // 2. Intricate Cathedral Filigree Sternum Cross-Brooch (Frames the glowing sternum crystal cleanly!)
    {
      const float cx = 0.0f;
      const float cy = fem ? 0.435f : 0.445f;
      const float cz = fem ? 0.130f : 0.145f;
      // Vertical gothic lance bar
      addSplineTube(metal,
                    {{cx, cy + 0.068f * sc, cz - 0.008f}, {cx, cy, cz + 0.006f}, {cx, cy - 0.095f * sc, cz + 0.004f}},
                    {{0.003f*sc, 0.003f*sc}, {0.011f*sc, 0.006f*sc}, {0.0025f*sc, 0.0025f*sc}},
                    {{0,0,1},{0,0,1},{0,0,1}}, 6, true, true);
      // Horizontal fleur-de-lis crossbar
      addSplineTube(metal,
                    {{-0.058f * sc, cy + 0.006f * sc, cz - 0.004f}, {cx, cy, cz + 0.007f}, {+0.058f * sc, cy + 0.006f * sc, cz - 0.004f}},
                    {{0.003f*sc, 0.003f*sc}, {0.010f*sc, 0.006f*sc}, {0.003f*sc, 0.003f*sc}},
                    {{0,0,1},{0,0,1},{0,0,1}}, 6, true, true);
      // 4 Radiant diagonal cathedral filigree rays around sternum cross center
      for (float sx : {-1.0f, 1.0f}) {
        for (float sy : {-1.0f, 1.0f}) {
          Vec3 r0{cx, cy, cz + 0.004f};
          Vec3 r1{sx * 0.036f * sc, cy + sy * 0.036f * sc, cz - 0.002f};
          addSplineTube(metal, {r0, r1}, {{0.0045f*sc, 0.0035f*sc}, {0.0015f*sc, 0.0015f*sc}},
                        {{0,0,1},{0,0,1}}, 5, true, true);
        }
      }
    }
    // 3. Winged Archangel Collarbone / Shoulder Filigree Mantle Guards!
    for (int side : {-1, 1}) {
      const float shX = side * (bp.shoulder_width - 0.010f);
      const float shY = fem ? 0.458f : 0.480f;
      const float pScale = fem ? 0.88f : 1.06f;
      // Sleek gilded archangel shoulder filigree epaulet rim
      std::vector<Vec3> archPts;
      std::vector<Vec2> archRads;
      std::vector<Vec3> archRefs;
      for (int k = 0; k <= 8; ++k) {
        float u = float(k) / 8.0f;
        float a = (u - 0.5f) * PI * 1.15f;
        archPts.push_back({shX + side * (0.012f + 0.032f * std::cos(a)) * pScale,
                           shY + 0.048f * pScale * std::cos(a * 0.7f),
                           std::sin(a) * 0.082f * pScale});
        archRads.push_back({0.0085f * pScale, 0.0055f * pScale});
        archRefs.push_back({float(side), 0.3f, 0.0f});
      }
      addSplineTube(metal, archPts, archRads, archRefs, 6, true, true);

      // 3 Layered Sculpted Feathered Archangel Shoulder Filigree Wing-Plumes!
      for (int f = 0; f < 3; ++f) {
        float ff = float(f);
        Vec3 w0{shX + side * 0.008f * pScale, shY + (0.046f - ff * 0.014f) * pScale, (0.022f - ff * 0.022f) * pScale};
        Vec3 w1{shX + side * (0.072f + ff * 0.016f) * pScale, shY + (0.068f - ff * 0.022f) * pScale, (-0.010f - ff * 0.026f) * pScale};
        Vec3 w2{shX + side * (0.128f + ff * 0.018f) * pScale, shY + (0.088f - ff * 0.034f) * pScale, (-0.068f - ff * 0.026f) * pScale};
        addSplineTube(metal, {w0, w1, w2},
                      {{0.014f*pScale, 0.0045f*pScale}, {0.017f*pScale, 0.0045f*pScale}, {0.002f*pScale, 0.0018f*pScale}},
                      {{0,1,0},{0,1,0},{0,1,0}}, 6, true, true, {0.5f, 0.5f}, true, 0.85f);
      }
    }
    // 4. Sculpted Waist Corset Filigree Belt + Vertical Corset Stays + Ornamental Hip Filigree Arches!
    {
      const int nV = 6, nT = 32;
      std::vector<std::vector<Vec3>> rings(nV + 1);
      std::vector<std::vector<Vec2>> uvs(nV + 1);
      for (int iv = 0; iv <= nV; ++iv) {
        float f = float(iv) / float(nV);
        float v = lerpf(0.34f, 0.44f, f);
        float bevel = 0.0055f * std::sin(f * PI);
        rings[iv].resize(nT + 1);
        uvs[iv].resize(nT + 1);
        for (int it = 0; it <= nT; ++it) {
          float u = float(it) / float(nT);
          float theta = (u - 0.5f) * TAU;
          Vec3 bPt = evalTorsoSurface(bp, v, theta);
          Vec3 rad = normalize(Vec3{bPt.x, 0.0f, bPt.z});
          float buckle = 0.014f * gauss(theta, 0.18f) * std::sin(f * PI);
          float gothicV = -0.044f * gauss(theta, 0.34f) + 0.014f * gauss(std::abs(theta) - 1.55f, 0.35f);
          float off = 0.026f + bevel + buckle;
          rings[iv][it] = {bPt.x + rad.x * off, bPt.y + gothicV, bPt.z + rad.z * off};
          uvs[iv][it] = {u * 3.0f, f};
        }
      }
      Mesh belt;
      addLoftRings(belt, rings, uvs, true, true);
      belt.ensureOutwardWinding();
      metal.append(belt);

      // 5 Vertical gothic corset filigree ribs ascending cleanly along front bodice
      const float stayAngs[5] = {-0.62f, -0.32f, 0.0f, +0.32f, +0.62f};
      for (int k = 0; k < 5; ++k) {
        std::vector<Vec3> sPts;
        std::vector<Vec2> sRads;
        std::vector<Vec3> sRefs;
        for (int j = 0; j <= 5; ++j) {
          float fj = float(j) / 5.0f;
          float v = lerpf(0.36f, 0.57f, fj);
          Vec3 bpPt = evalTorsoSurface(bp, v, stayAngs[k]);
          Vec3 rad = normalize(Vec3{bpPt.x, 0.0f, bpPt.z});
          sPts.push_back({bpPt.x + rad.x * 0.028f, bpPt.y, bpPt.z + rad.z * 0.028f});
          float w = lerpf(0.0052f, 0.0022f, fj) * sc;
          sRads.push_back({w, w * 0.65f});
          sRefs.push_back(rad);
        }
        addSplineTube(metal, sPts, sRads, sRefs, 5, true, true);
      }

      // Twin ornamental hanging gothic lancet hip filigree frames over outer hips!
      for (int side : {-1, 1}) {
        float thBase = side * 1.52f;
        Vec3 topHip = evalTorsoSurface(bp, 0.36f, thBase);
        Vec3 h0{topHip.x + side * 0.030f, topHip.y, topHip.z};
        Vec3 h1{topHip.x + side * 0.072f, topHip.y - 0.110f, topHip.z + 0.024f};
        Vec3 h2{topHip.x + side * 0.095f, topHip.y - 0.235f, topHip.z};
        Vec3 h3{topHip.x + side * 0.072f, topHip.y - 0.110f, topHip.z - 0.024f};
        addSplineTube(metal, {h0, h1, h2}, {{0.007f*sc, 0.004f*sc}, {0.006f*sc, 0.004f*sc}, {0.002f*sc, 0.002f*sc}},
                      {{float(side),0,0},{float(side),0,0},{float(side),0,0}}, 5, true, true);
        addSplineTube(metal, {h0, h3, h2}, {{0.007f*sc, 0.004f*sc}, {0.006f*sc, 0.004f*sc}, {0.002f*sc, 0.002f*sc}},
                      {{float(side),0,0},{float(side),0,0},{float(side),0,0}}, 5, true, true);
      }
    }
    metal.computeSmoothNormals(true);
    return metal;
  }

  // ---- EXISTING SETS 0..3: SCULPTED METALLIC CORSET / CUIRASS BREASTPLATE TRIM (Auto-fitted over Fabric!) ----
  {
    const int nV = 12, nT = 30;
    const float v0 = (setId == 1 || setId == 2) ? 0.50f : 0.78f;
    const float v1 = 0.90f;
    std::vector<std::vector<Vec3>> rings(nV + 1);
    std::vector<std::vector<Vec2>> uvs(nV + 1);
    for (int iv = 0; iv <= nV; ++iv) {
      float f = float(iv) / float(nV);
      float v = lerpf(v0, v1, f);
      rings[iv].resize(nT + 1);
      uvs[iv].resize(nT + 1);
      for (int it = 0; it <= nT; ++it) {
        float u = float(it) / float(nT);
        float theta = (u - 0.5f) * TAU;
        Vec3 bPt = evalTorsoSurface(bp, v, theta);
        Vec3 rad = normalize(Vec3{bPt.x, 0.0f, bPt.z});
        float rimBevel = 0.0055f * (gauss(f, 0.09f) + gauss(f - 1.0f, 0.09f));
        float ridge = 0.005f * gauss(theta, 0.10f) * smoothstep(0.15f, 0.85f, f);
        float off = 0.023f + rimBevel + ridge;
        float chev = -0.042f * gauss(theta, 0.52f) * (1.0f - f);
        rings[iv][it] = {bPt.x + rad.x * off, bPt.y + chev, bPt.z + rad.z * off};
        uvs[iv][it] = {u * 2.0f, f};
      }
    }
    Mesh plate;
    addLoftRings(plate, rings, uvs, false, false);
    plate.ensureOutwardWinding();
    autoFitGarmentToBody(plate, torsoBody, 0.024f, 0.10f, 0.72f, 2, true);
    metal.append(plate);
  }

  // ---- B. ENGRAVED SOVEREIGN WAIST BELT + ORNATE DIAMOND BUCKLE ----
  {
    const int nV = 5, nT = 30;
    std::vector<std::vector<Vec3>> rings(nV + 1);
    std::vector<std::vector<Vec2>> uvs(nV + 1);
    for (int iv = 0; iv <= nV; ++iv) {
      float f = float(iv) / float(nV);
      float v = lerpf(0.36f, 0.43f, f);
      float bevel = 0.005f * std::sin(f * PI);
      rings[iv].resize(nT + 1);
      uvs[iv].resize(nT + 1);
      for (int it = 0; it <= nT; ++it) {
        float u = float(it) / float(nT);
        float theta = (u - 0.5f) * TAU;
        Vec3 bPt = evalTorsoSurface(bp, v, theta);
        Vec3 rad = normalize(Vec3{bPt.x, 0.0f, bPt.z});
        float clasp = 0.012f * gauss(theta, 0.20f) * std::sin(f * PI);
        float dipY = -0.026f * gauss(theta, 0.34f);
        rings[iv][it] = {bPt.x + rad.x * (0.026f + bevel + clasp), bPt.y + dipY, bPt.z + rad.z * (0.026f + bevel + clasp)};
        uvs[iv][it] = {u * 3.0f, f};
      }
    }
    Mesh belt;
    addLoftRings(belt, rings, uvs, true, true);
    belt.ensureOutwardWinding();
    metal.append(belt);
  }

  // ---- C. SCULPTED LAYERED SHOULDER PAULDRONS (Snugly Seated on Deltoid Socket!) ----
  for (int side : {-1, 1}) {
    const float shX = side * (bp.shoulder_width - 0.012f);
    const float shY = fem ? 0.456f : 0.478f;
    const float pScale = fem ? 0.84f : 1.05f;
    const int nLames = (setId == 1 || setId == 2) ? 3 : 2;

    for (int l = 0; l < nLames; ++l) {
      float lf = float(l);
      const int nA = 10, nB = 7;
      std::vector<std::vector<Vec3>> prings(nB + 1);
      std::vector<std::vector<Vec2>> puvs(nB + 1);
      for (int ib = 0; ib <= nB; ++ib) {
        float tb = float(ib) / float(nB);
        prings[ib].resize(nA + 1);
        puvs[ib].resize(nA + 1);
        for (int ia = 0; ia <= nA; ++ia) {
          float ta = float(ia) / float(nA);
          float ang = (ta - 0.5f) * PI * 1.18f;
          float archR = (0.076f + lf * 0.014f) * pScale;
          float spanX = tb * (0.094f + lf * 0.018f) * pScale;
          float wingLift = (setId == 1 ? 0.032f : 0.014f) * tb * tb * (1.0f - std::abs(ta - 0.5f) * 1.4f);
          float dropY = -0.048f * tb * tb - lf * 0.022f * pScale + wingLift;
          float px = shX + side * (spanX - 0.022f * pScale);
          float py = shY + std::cos(ang) * archR * 0.44f + dropY + 0.022f * pScale;
          float pz = std::sin(ang) * archR * (1.0f + 0.14f * tb);
          prings[ib][ia] = {px, py, pz};
          puvs[ib][ia] = {ta, tb};
        }
      }
      Mesh lame;
      addLoftRings(lame, prings, puvs, false, false);
      metal.append(lame);
    }
  }

  metal.computeSmoothNormals(true);
  return metal;
}

// High-Craft Sculpted Couture Velvet/Silk Cape Mantles (6 Distinct Silhouettes + Shoulder Collar Yoke)
// UV contract for GPU cloth-wave & dual-side embroidery shader (matType 15):
//   u in [0, 1] across panel width (0 and 1 = trimmed outer edges with gilded border!)
//   v in [0, 3] from pinned shoulder collar (0.0) to flowing lower hem (3.0)
Mesh buildCape(const BodyParams& bp, int styleId) {
  const bool fem = (bp.gender == 0);
  const float shW = bp.shoulder_width;
  const float yOff = fem ? 0.0f : 0.022f;
  Mesh cape;

  // Helper: build a smooth sculpted draped cape panel from parameterized width/offset/hem curves
  auto buildPanel = [&](int nV, int nU,
                        float uMin, float uMax,
                        float panelLen,
                        float sideBias,
                        bool isSplitWing,
                        int wingSide) {
    std::vector<std::vector<Vec3>> outR(nV + 1);
    std::vector<std::vector<Vec2>> uvs(nV + 1);

    for (int iv = 0; iv <= nV; ++iv) {
      float v = float(iv) / float(nV); // 0 = shoulder collar, 1 = bottom hem
      outR[iv].resize(nU + 1);
      uvs[iv].resize(nU + 1);

      // Smooth shoulder-to-back draping curve (wraps gently over upper trapezius at v<0.14, then cascades behind)
      float collarArch = gauss(v - 0.055f, 0.075f) * 0.036f;
      float shoulderWrap = std::exp(-v * 9.5f);

      for (int iu = 0; iu <= nU; ++iu) {
        float uLocal = float(iu) / float(nU);       // 0..1 within this panel (for gilded border trim!)
        float uGlob  = lerpf(uMin, uMax, uLocal);   // 0..1 across full shoulder span
        // Sweep +X -> -X so (d - a) x (b - a) = (0,-1,0) x (-1,0,0) = (0,0,-1) -> outer back face is gl_FrontFacing!
        float s      = 1.0f - uGlob * 2.0f;         // +1..-1 symmetric across spine
        float sLocal = 1.0f - uLocal * 2.0f;        // +1..-1 within panel

        float x = 0.0f, y = 0.0f, z = 0.0f;
        float hemMod = 0.0f;

        if (styleId == 0) {
          // ---- STYLE 0: SOVEREIGN IMPERIAL SPLIT-TAIL CLOAK ----
          float topHalfW = shW * 1.04f;
          float botHalfW = shW * (fem ? 2.18f : 2.05f);
          float halfW = lerpf(topHalfW, botHalfW, std::pow(v, 0.78f));
          halfW *= (1.0f - 0.05f * gauss(v - 0.25f, 0.16f));
          x = s * halfW;

          float foldGrow = std::pow(v, 1.10f);
          float primaryPleats = std::cos(s * PI * 4.0f) * (0.036f * foldGrow);
          float centerBoxPleat = -0.022f * gauss(s, 0.18f) * foldGrow;
          float fineRipples = std::sin(s * PI * 9.0f) * (0.011f * v * v);
          float wrapZ = -std::cos(s * PI * 0.48f) * (0.048f + 0.056f * (1.0f - v * 0.7f))
                        + shoulderWrap * (0.082f * std::pow(std::abs(s), 1.35f));
          float sweepBack = -0.016f - v * 0.26f - 0.075f * v * v;
          z = sweepBack + wrapZ + primaryPleats + centerBoxPleat + fineRipples;

          float centerNotch = -0.15f * gauss(s, 0.24f);
          float lancePeaks  =  0.11f * (gauss(std::abs(s) - 0.56f, 0.24f));
          float outerTaper  = -0.07f * std::pow(std::abs(s), 2.4f);
          hemMod = centerNotch + lancePeaks + outerTaper;

          float collarRise = (1.0f - std::abs(s) * 0.65f) * (0.036f * std::exp(-v * 14.0f));
          y = collarRise + collarArch - v * (panelLen + hemMod) + yOff;

        } else if (styleId == 1) {
          // ---- STYLE 1: VALKYRIE TWIN-WINGED SERAPH MANTLE ----
          float ws = float(wingSide); // -1 or +1
          float uOut = (wingSide > 0) ? (1.0f - uLocal) : uLocal;
          float spineGap = lerpf(0.014f, shW * 0.52f, std::pow(v, 0.85f));
          float wingSpan = lerpf(shW * 0.96f, shW * 1.48f, std::pow(v, 0.72f));
          float innerX = ws * spineGap;
          float outerX = ws * (spineGap + wingSpan);
          float flareCurve = std::sin(v * PI * 0.85f) * 0.065f * ws * uOut;
          x = lerpf(innerX, outerX, uOut) + flareCurve;

          float featherFlutes = std::sin(uOut * PI * 5.0f) * (0.022f * std::pow(v, 0.95f))
                              + std::cos(uOut * PI * 2.0f) * (0.024f * v);
          float wingArchZ = -0.024f - v * 0.24f - 0.085f * v * v
                          - (1.0f - uOut) * 0.042f * (1.0f - v * 0.5f)
                          + shoulderWrap * (0.085f * uOut * uOut);
          z = wingArchZ + featherFlutes;

          float pinionSweep = 0.16f * std::pow(uOut, 1.25f) - 0.08f * (1.0f - uOut);
          float featherNotches = 0.038f * std::abs(std::sin(uOut * PI * 4.0f));
          hemMod = pinionSweep + featherNotches;

          float collarRise = 0.030f * std::exp(-v * 13.0f) * (1.0f - uOut * 0.4f);
          y = collarRise + collarArch - v * (panelLen + hemMod) + yOff;

        } else if (styleId == 2) {
          // ---- STYLE 2: CRIMSON ASYMMETRIC GOTHIC COUNTESS SHAWL ----
          float topHalfW = shW * 1.06f;
          float botHalfW = shW * 1.98f;
          float halfW = lerpf(topHalfW, botHalfW, std::pow(v, 0.80f));
          float asymShift = 0.15f * std::pow(v, 0.90f) + 0.035f;
          x = s * halfW + asymShift;

          float diagPhase = (s * 3.8f - v * 1.6f) * PI;
          float folds = std::sin(diagPhase) * (0.030f * std::pow(v, 1.05f))
                      + std::cos(s * PI * 6.5f) * (0.012f * v * v);
          float wrapZ = -std::cos(s * PI * 0.46f) * (0.052f + 0.052f * (1.0f - v * 0.65f))
                        + shoulderWrap * (0.090f * std::pow(std::abs(s), 1.25f));
          z = -0.020f - v * 0.25f - 0.065f * v * v + wrapZ + folds;

          float diagHem = 0.24f * s;
          float roseScallops = -0.042f * std::abs(std::sin((s + 1.0f) * PI * 3.0f));
          hemMod = diagHem + roseScallops;

          float highCollar = (0.058f + 0.018f * std::max(0.0f, s)) * std::exp(-v * 12.0f) * (1.0f - 0.45f * s * s);
          y = highCollar + collarArch - v * (panelLen + hemMod) + yOff;

        } else if (styleId == 3) {
          // ---- STYLE 3: ASTRAL CELESTIAL TWIN-RIBBON STARLIGHT CLOAK ----
          if (!isSplitWing) {
            float halfW = lerpf(shW * 1.08f, shW * 1.68f, std::pow(v, 0.72f));
            x = s * halfW;
            float folds = std::sin(s * PI * 5.0f) * (0.018f * v);
            float wrapZ = -std::cos(s * PI * 0.48f) * (0.055f + 0.045f * (1.0f - v))
                          + shoulderWrap * (0.088f * std::pow(std::abs(s), 1.25f));
            z = -0.016f - v * 0.14f + wrapZ + folds;
            float crescentDip = 0.065f * std::cos(s * PI * 1.0f) - 0.045f * std::abs(s);
            y = 0.028f * std::exp(-v * 12.0f) + collarArch - v * (panelLen + crescentDip) + yOff;
          } else {
            float ws = float(wingSide);
            float centerX = ws * (shW * 0.62f + 0.14f * std::pow(v, 0.90f) + 0.045f * std::sin(v * PI * 1.5f));
            float ribHalfW = lerpf(shW * 0.42f, shW * 0.66f, std::pow(v, 0.65f))
                           * (1.0f - 0.32f * smoothstep(0.72f, 1.0f, v));
            x = centerX + sLocal * ribHalfW;
            float ribbonRipple = std::cos(sLocal * PI * 1.5f) * (0.022f * v)
                               + std::sin(v * PI * 2.2f) * (0.036f * v);
            z = -0.052f - v * 0.28f - 0.080f * v * v + ribbonRipple;
            float tipPoint = 0.11f * (1.0f - std::abs(sLocal));
            y = -0.04f - v * (panelLen + tipPoint) + yOff;
          }
        } else if (styleId == 4) {
          // ---- STYLE 4: DRAGON_ARMOR JAGGED DRAGON-WING-RIBBED SOVEREIGN MANTLE ----
          // Broad royal dragon-wing mantle with 5 prominent raised radial ribs & jagged scalloped bat-wing hem!
          float topHalfW = shW * 1.12f;
          float botHalfW = shW * (fem ? 2.42f : 2.28f);
          float halfW = lerpf(topHalfW, botHalfW, std::pow(v, 0.76f));
          x = s * halfW;

          // 5 radial raised dragon-wing membrane ribs at s = {-1.0, -0.5, 0.0, +0.5, +1.0}
          float ribWave = std::pow(std::abs(std::cos(s * PI * 2.0f)), 2.2f);
          float ribRidge = -0.042f * ribWave * std::pow(v, 0.85f); // Rib projects proudly backward (-Z)!
          float memBillow = +0.024f * (1.0f - ribWave) * std::pow(v, 1.10f);
          float wrapZ = -std::cos(s * PI * 0.46f) * (0.046f + 0.054f * (1.0f - v * 0.65f))
                        + shoulderWrap * (0.088f * std::pow(std::abs(s), 1.30f));
          z = -0.020f - v * 0.27f - 0.085f * v * v + wrapZ + ribRidge + memBillow;

          // Dramatic jagged dragon-wing concave scallops between the 5 sharp rib points!
          float jaggedPoints = 0.17f * ribWave - 0.08f * (1.0f - ribWave);
          float centerSovereignPeak = 0.08f * gauss(s, 0.26f);
          hemMod = jaggedPoints + centerSovereignPeak;

          float highDragonCollar = (0.068f + 0.020f * std::abs(s)) * std::exp(-v * 11.0f) * (1.0f - 0.35f * s * s);
          y = highDragonCollar + collarArch - v * (panelLen + hemMod) + yOff;

        } else {
          // ---- STYLE 5: GOTHIC_DRESS MAJESTIC SPLIT TWIN-TAIL CELESTIAL CATHEDRAL MANTLE ----
          if (!isSplitWing) {
            // Pointed gothic cathedral upper shoulder yoke with trefoil central point
            float halfW = lerpf(shW * 1.10f, shW * 1.66f, std::pow(v, 0.76f));
            x = s * halfW;
            float flutes = std::cos(s * PI * 6.0f) * (0.016f * v);
            float wrapZ = -std::cos(s * PI * 0.48f) * (0.052f + 0.044f * (1.0f - v))
                          + shoulderWrap * (0.088f * std::pow(std::abs(s), 1.25f));
            z = -0.016f - v * 0.13f + wrapZ + flutes;
            float trefoilHem = 0.095f * gauss(s, 0.26f) + 0.045f * gauss(std::abs(s) - 0.72f, 0.22f);
            y = 0.042f * std::exp(-v * 12.0f) + collarArch - v * (panelLen + trefoilHem) + yOff;
          } else {
            // Majestic split twin-tail organ-pleated celestial cathedral long panels!
            float ws = float(wingSide);
            float uOut = (wingSide > 0) ? (1.0f - uLocal) : uLocal; // 0 = inner cathedral slit, 1 = outer flowing wing edge
            float spineGap = lerpf(0.018f, shW * 0.44f, std::pow(v, 0.90f));
            float tailSpan = lerpf(shW * 0.92f, shW * 1.56f, std::pow(v, 0.74f))
                           * (1.0f - 0.24f * smoothstep(0.76f, 1.0f, v));
            float innerX = ws * spineGap;
            float outerX = ws * (spineGap + tailSpan);
            float graceSweep = std::sin(v * PI * 1.1f) * 0.055f * ws * uOut;
            x = lerpf(innerX, outerX, uOut) + graceSweep;

            float organPleats = std::sin(uOut * PI * 4.0f) * (0.026f * std::pow(v, 1.0f))
                              + std::cos(uOut * PI * 8.0f) * (0.008f * v * v);
            z = -0.032f - v * 0.26f - 0.090f * v * v
              - (1.0f - uOut) * 0.036f * (1.0f - v * 0.45f)
              + shoulderWrap * (0.082f * uOut * uOut) + organPleats;

            // Pointed gothic cathedral stained-glass lancet tail tip + delicate outer scallops!
            float lancetTip = 0.18f * gauss(uOut - 0.52f, 0.34f);
            float edgeScallop = -0.034f * std::abs(std::sin(uOut * PI * 3.0f));
            hemMod = lancetTip + edgeScallop;
            y = 0.026f * std::exp(-v * 12.0f) + collarArch - v * (panelLen + hemMod) + yOff;
          }
        }

        outR[iv][iu] = {x + sideBias, y, z};
        // Exact UV layout: u in [0, 1] across panel (enables crisp border trim!), v in [0, 3] top-to-hem
        uvs[iv][iu]  = {uLocal, v * 3.0f};
      }
    }

    Mesh part;
    addLoftRings(part, outR, uvs, false, false);
    cape.append(part);
  };

  if (styleId == 0) {
    buildPanel(28, 36, 0.0f, 1.0f, 1.12f, 0.0f, false, 0);
  } else if (styleId == 1) {
    buildPanel(26, 22, 0.0f, 1.0f, 1.08f, 0.0f, true, -1);
    buildPanel(26, 22, 0.0f, 1.0f, 1.08f, 0.0f, true, +1);
    const int nYV = 10, nYU = 24;
    std::vector<std::vector<Vec3>> yR(nYV + 1);
    std::vector<std::vector<Vec2>> yUV(nYV + 1);
    for (int iv = 0; iv <= nYV; ++iv) {
      float v = float(iv) / float(nYV);
      yR[iv].resize(nYU + 1);
      yUV[iv].resize(nYU + 1);
      float shWrap = std::exp(-v * 8.0f);
      for (int iu = 0; iu <= nYU; ++iu) {
        float u = float(iu) / float(nYU);
        float s = 1.0f - u * 2.0f;
        float halfW = lerpf(shW * 1.06f, shW * 1.48f, std::pow(v, 0.78f));
        float x = s * halfW;
        float z = -0.012f - v * 0.095f - std::cos(s * PI * 0.48f) * (0.048f + 0.042f * (1.0f - v))
                + shWrap * (0.085f * std::pow(std::abs(s), 1.3f));
        float dip = 0.075f * (1.0f - std::abs(s));
        float y = 0.032f * std::exp(-v * 12.0f) - v * (0.28f + dip) + yOff;
        yR[iv][iu] = {x, y, z};
        yUV[iv][iu] = {u, v * 3.0f};
      }
    }
    Mesh yoke;
    addLoftRings(yoke, yR, yUV, false, false);
    cape.append(yoke);
  } else if (styleId == 2) {
    buildPanel(28, 36, 0.0f, 1.0f, 1.04f, 0.0f, false, 0);
  } else if (styleId == 3) {
    buildPanel(14, 28, 0.0f, 1.0f, 0.36f, 0.0f, false, 0);
    buildPanel(26, 18, 0.0f, 1.0f, 1.18f, 0.0f, true, -1);
    buildPanel(26, 18, 0.0f, 1.0f, 1.18f, 0.0f, true, +1);
  } else if (styleId == 4) {
    // Dragon Armor jagged dragon-wing-ribbed sovereign mantle!
    buildPanel(28, 40, 0.0f, 1.0f, 1.16f, 0.0f, false, 0);
  } else {
    // Gothic Dress trefoil cathedral yoke + majestic split twin-tail long panels!
    buildPanel(12, 28, 0.0f, 1.0f, 0.34f, 0.0f, false, 0);
    buildPanel(28, 22, 0.0f, 1.0f, 1.18f, 0.0f, true, -1);
    buildPanel(28, 22, 0.0f, 1.0f, 1.18f, 0.0f, true, +1);
  }

  cape.computeSmoothNormals(true);
  return cape;
}

// Forged Metal Cape Hardware: Twin Ornate Shoulder Brooches, Collar Bridges & Draped Catenary Clasp Chain!
Mesh buildCapeClasp(const BodyParams& bp, int styleId) {
  const bool fem = (bp.gender == 0);
  const float shW = bp.shoulder_width;
  const float claspX = shW * (fem ? 0.68f : 0.64f);
  const float claspY = fem ? 0.478f : 0.502f;
  const float claspZ = fem ? 0.096f : 0.116f;
  const float backY  = fem ? 0.486f : 0.508f;
  const float backZ  = fem ? -0.106f : -0.120f;
  const float sc     = fem ? 1.0f : 1.12f;

  Mesh m;

  // 1. Twin Sculpted Shoulder Brooch Medallions + Over-Shoulder Mantle Straps
  for (int side : {-1, 1}) {
    float sx = float(side) * claspX;
    const int nR = (styleId == 4 || styleId == 5) ? 12 : 10;
    std::vector<std::vector<Vec3>> bRings(3);
    std::vector<std::vector<Vec2>> bUVs(3);
    const float bScale = (styleId == 4) ? 1.24f : 1.0f;
    const float rads[3] = {0.004f * sc * bScale, 0.026f * sc * bScale, 0.020f * sc * bScale};
    const float zOff[3] = {0.015f * sc, 0.009f * sc, 0.001f * sc};
    for (int ir = 0; ir < 3; ++ir) {
      bRings[ir].resize(nR + 1);
      bUVs[ir].resize(nR + 1);
      for (int ia = 0; ia <= nR; ++ia) {
        float u = float(ia) / float(nR);
        float a = u * TAU;
        float star = (styleId == 0) ? (1.0f + 0.18f * std::cos(a * 4.0f))
                   : (styleId == 1) ? (1.0f + 0.24f * std::cos(a * 2.0f))
                   : (styleId == 2) ? (1.0f + 0.20f * std::cos(a * 6.0f))
                   : (styleId == 3) ? (1.0f + 0.16f * std::cos(a * 5.0f))
                   : (styleId == 4) ? (1.0f + 0.26f * std::cos(a * 6.0f))
                                    : (1.0f + 0.22f * std::cos(a * 8.0f));
        float r = rads[ir] * star;
        bRings[ir][ia] = {sx + std::cos(a) * r, claspY + std::sin(a) * r * 1.12f, claspZ + zOff[ir]};
        bUVs[ir][ia]   = {u, float(ir) * 0.5f};
      }
    }
    Mesh brooch;
    addLoftRings(brooch, bRings, bUVs, true, false);
    m.append(brooch);

    // Sculpted Over-Shoulder Filigree Mantle Strap arcing cleanly from front brooch over trapezius to cape back!
    const float stW = (styleId == 4) ? 1.25f : 1.0f;
    std::vector<Vec3> strapPts = {
      {sx, claspY + 0.006f, claspZ + 0.002f},
      {sx * 1.08f, claspY + 0.044f, 0.030f},
      {sx * 1.12f, backY + 0.032f, -0.048f},
      {sx * 1.05f, backY + 0.006f, backZ - 0.008f}
    };
    std::vector<Vec2> strapRads = {
      {0.011f * sc * stW, 0.005f * sc * stW},
      {0.013f * sc * stW, 0.005f * sc * stW},
      {0.013f * sc * stW, 0.005f * sc * stW},
      {0.011f * sc * stW, 0.005f * sc * stW}
    };
    std::vector<Vec3> strapRefs(4, {0, 1, 0});
    addSplineTube(m, strapPts, strapRads, strapRefs, 6, true, true);

    // Style-specific Brooch Wings / Dragon Horns / Seraph Finials
    if (styleId == 1) {
      Vec3 w0{sx, claspY + 0.005f, claspZ + 0.006f};
      Vec3 w1{sx + side * 0.038f * sc, claspY + 0.028f * sc, claspZ - 0.010f};
      Vec3 w2{sx + side * 0.068f * sc, claspY + 0.056f * sc, claspZ - 0.036f};
      addSplineTube(m, {w0, w1, w2}, {{0.008f*sc, 0.004f*sc}, {0.010f*sc, 0.004f*sc}, {0.002f*sc, 0.002f*sc}},
                    {{0,0,1},{0,0,1},{0,0,1}}, 6, true, true);
    } else if (styleId == 4) {
      // Heavy sculpted twin dragon-horn brooch claws curving proudly up from each shoulder clasp!
      for (float dirY : {1.0f, -0.65f}) {
        Vec3 h0{sx, claspY + 0.004f * dirY, claspZ + 0.009f};
        Vec3 h1{sx + side * 0.036f * sc, claspY + 0.026f * dirY * sc, claspZ + 0.002f};
        Vec3 h2{sx + side * 0.064f * sc, claspY + 0.052f * dirY * sc, claspZ - 0.022f};
        addSplineTube(m, {h0, h1, h2}, {{0.0085f*sc, 0.0055f*sc}, {0.0065f*sc, 0.0045f*sc}, {0.0018f*sc, 0.0018f*sc}},
                      {{0,0,1},{0,0,1},{0,0,1}}, 6, true, true);
      }
    } else if (styleId == 5) {
      // Delicate 3-feather archangel mini-wings fanning gracefully from each Seraph shoulder clasp!
      for (int f = 0; f < 3; ++f) {
        float ff = float(f);
        Vec3 w0{sx, claspY + (0.006f - ff * 0.007f) * sc, claspZ + 0.008f};
        Vec3 w1{sx + side * (0.036f + ff * 0.008f) * sc, claspY + (0.030f - ff * 0.012f) * sc, claspZ - (0.008f + ff * 0.006f) * sc};
        Vec3 w2{sx + side * (0.068f + ff * 0.010f) * sc, claspY + (0.056f - ff * 0.018f) * sc, claspZ - (0.034f + ff * 0.010f) * sc};
        addSplineTube(m, {w0, w1, w2}, {{0.007f*sc, 0.0032f*sc}, {0.009f*sc, 0.0032f*sc}, {0.0016f*sc, 0.0014f*sc}},
                      {{0,0,1},{0,0,1},{0,0,1}}, 6, true, true, {0.5f,0.5f}, true, 0.8f);
      }
    }
  }

  // 2. Graceful Draped Catenary Clasp Chain across Upper Collarbone
  const int nChain = 14;
  std::vector<Vec3> chPts;
  std::vector<Vec2> chRads;
  std::vector<Vec3> chRefs;
  const float chainSag = (styleId == 2 || styleId == 4) ? 0.038f : 0.028f;
  const float chainZ   = fem ? 0.132f : 0.152f;
  const float linkMult = (styleId == 4) ? 1.32f : 1.0f;
  for (int i = 0; i <= nChain; ++i) {
    float u = float(i) / float(nChain);
    float s = u * 2.0f - 1.0f;
    float sag = (1.0f - s * s) * chainSag;
    float px = s * claspX;
    float py = claspY - sag;
    float pz = lerpf(claspZ + 0.006f, chainZ, 1.0f - s * s);
    float link = 0.0046f * sc * linkMult * (1.0f + 0.24f * std::sin(u * PI * 12.0f));
    chPts.push_back({px, py, pz});
    chRads.push_back({link, link});
    chRefs.push_back({0, 1, 0});
  }
  addSplineTube(m, chPts, chRads, chRefs, 6, true, true);

  // Secondary lower twin chain for Sovereign, Astral, Dragon Armor & Gothic Dress luxury tiers!
  if (styleId == 0 || styleId == 3 || styleId == 4 || styleId == 5) {
    std::vector<Vec3> ch2Pts;
    std::vector<Vec2> ch2Rads;
    std::vector<Vec3> ch2Refs;
    const float sag2 = chainSag + ((styleId == 4) ? 0.028f : 0.022f);
    for (int i = 0; i <= nChain; ++i) {
      float u = float(i) / float(nChain);
      float s = u * 2.0f - 1.0f;
      float sag = (1.0f - s * s) * sag2;
      ch2Pts.push_back({s * claspX, claspY - sag, lerpf(claspZ + 0.005f, chainZ + 0.008f, 1.0f - s * s)});
      ch2Rads.push_back({0.0036f * sc * linkMult, 0.0036f * sc * linkMult});
      ch2Refs.push_back({0, 1, 0});
    }
    addSplineTube(m, ch2Pts, ch2Rads, ch2Refs, 5, true, true);

    if (styleId == 4) {
      // Sculpted central dragon-fang drop hanging from lower imperial chain
      float py = claspY - sag2;
      addSplineTube(m, {{0, py + 0.004f, chainZ + 0.009f}, {0, py - 0.030f * sc, chainZ + 0.011f}},
                    {{0.009f*sc, 0.006f*sc}, {0.0018f*sc, 0.0018f*sc}}, {{0,0,1},{0,0,1}}, 6, true, true);
    } else if (styleId == 5) {
      // Tiny gothic cathedral cross pendant at center of lower rosary chain
      float py = claspY - sag2;
      float pz = chainZ + 0.010f;
      addSplineTube(m, {{0, py + 0.005f, pz}, {0, py - 0.026f * sc, pz}},
                    {{0.0035f*sc, 0.003f*sc}, {0.0016f*sc, 0.0016f*sc}}, {{0,0,1},{0,0,1}}, 5, true, true);
      addSplineTube(m, {{-0.012f * sc, py - 0.007f * sc, pz}, {+0.012f * sc, py - 0.007f * sc, pz}},
                    {{0.0022f*sc, 0.0022f*sc}, {0.0022f*sc, 0.0022f*sc}}, {{0,0,1},{0,0,1}}, 5, true, true);
    }
  }

  m.computeSmoothNormals(true);
  return m;
}

// Ornate Forged Metal Headgear (6 Styles: Sovereign, Valkyrie, Crimson, Astral, Dragon Armor Horns, Seraphic Halo & Wing-Ears!)
Mesh buildCrown(const BodyParams& bp, int styleId) {
  const bool fem = (bp.gender == 0);
  const float sc = fem ? 1.0f : 1.05f;
  const float yChin = fem ? 0.062f : 0.066f;
  const float H = fem ? 0.236f : 0.248f;
  const float cy = yChin + 0.49f * H;
  const float rad = (fem ? 0.104f : 0.109f);

  Mesh crown;
  // Base sculpted filigree headband ring
  const int nSeg = 32;
  std::vector<Vec3> bandPts;
  std::vector<Vec2> bandRads;
  std::vector<Vec3> bandRefs;
  const float bandScale = (styleId == 5) ? 0.72f : 1.0f;
  for (int i = 0; i <= nSeg; ++i) {
    float u = float(i) / float(nSeg);
    float a = u * TAU;
    float aWrap = std::fmod(a + PI, TAU) - PI;
    float browDip = (styleId == 4 ? -0.028f : -0.018f) * gauss(aWrap, 0.48f);
    bandPts.push_back({std::sin(a) * rad, cy + 0.095f * sc + browDip * 0.35f, std::cos(a) * rad * 1.08f});
    bandRads.push_back({0.009f * sc * bandScale, 0.006f * sc * bandScale});
    bandRefs.push_back({0, 1, 0});
  }
  addSplineTube(crown, bandPts, bandRads, bandRefs, 8, false, false, {0.5f, 0.5f}, true);

  if (styleId == 0) {
    // SOVEREIGN DIADEM: 5 sharp royal Gothic spires rising at the front brow
    const float angs[5] = {-0.62f, -0.32f, 0.0f, 0.32f, 0.62f};
    const float hs[5]   = {0.048f, 0.068f, 0.098f, 0.068f, 0.048f};
    for (int k = 0; k < 5; ++k) {
      float a = angs[k], h = hs[k] * sc;
      Vec3 p0{std::sin(a) * rad, cy + 0.095f * sc, std::cos(a) * rad * 1.08f};
      Vec3 p1{std::sin(a) * rad * 1.06f, cy + 0.095f * sc + h * 0.55f, std::cos(a) * rad * 1.15f};
      Vec3 p2{std::sin(a) * rad * 1.10f, cy + 0.095f * sc + h, std::cos(a) * rad * 1.19f};
      addSplineTube(crown, {p0, p1, p2}, {{0.011f*sc, 0.007f*sc}, {0.008f*sc, 0.005f*sc}, {0.002f*sc, 0.002f*sc}},
                    {{0,0,1},{0,0,1},{0,0,1}}, 6, true, true);
    }
  } else if (styleId == 1) {
    // VALKYRIE WINGED LAUREL CIRCLET: Twin sweeping golden temple wings!
    for (int side : {-1, 1}) {
      for (int f = 0; f < 3; ++f) {
        float ff = float(f);
        Vec3 p0{side * rad * 0.98f, cy + (0.080f + ff * 0.012f) * sc, 0.025f * sc};
        Vec3 p1{side * (rad + 0.055f + ff * 0.015f) * sc, cy + (0.115f + ff * 0.024f) * sc, (-0.035f - ff * 0.018f) * sc};
        Vec3 p2{side * (rad + 0.115f + ff * 0.022f) * sc, cy + (0.165f + ff * 0.032f) * sc, (-0.115f - ff * 0.024f) * sc};
        addSplineTube(crown, {p0, p1, p2}, {{0.014f*sc, 0.005f*sc}, {0.016f*sc, 0.005f*sc}, {0.002f*sc, 0.002f*sc}},
                      {{0,1,0},{0,1,0},{0,1,0}}, 6, true, true, {0.5f,0.5f}, true, 0.8f);
      }
    }
  } else if (styleId == 2) {
    // CRIMSON GOTHIC HORNED CIRCLET: Twin sweeping dark-steel sovereign horns!
    for (int side : {-1, 1}) {
      Vec3 p0{side * rad * 0.72f, cy + 0.105f * sc, 0.055f * sc};
      Vec3 p1{side * (rad + 0.055f) * sc, cy + 0.155f * sc, 0.035f * sc};
      Vec3 p2{side * (rad + 0.088f) * sc, cy + 0.225f * sc, -0.025f * sc};
      Vec3 p3{side * (rad + 0.062f) * sc, cy + 0.285f * sc, -0.065f * sc};
      addSplineTube(crown, {p0, p1, p2, p3},
                    {{0.018f*sc, 0.016f*sc}, {0.014f*sc, 0.013f*sc}, {0.009f*sc, 0.008f*sc}, {0.002f*sc, 0.002f*sc}},
                    {{0,0,1},{0,0,1},{0,0,1},{0,0,1}}, 8, true, true);
    }
  } else if (styleId == 3) {
    // ASTRAL CRESCENT MOON TIARA: Delicate crescent moon floating cleanly above brow!
    std::vector<Vec3> mPts;
    std::vector<Vec2> mRads;
    std::vector<Vec3> mRefs;
    const int ms = 14;
    for (int i = 0; i <= ms; ++i) {
      float u = float(i) / float(ms);
      float a = lerpf(-2.15f, 2.15f, u);
      float r = 0.048f * sc;
      float thick = 0.011f * sc * std::sin(u * PI);
      mPts.push_back({std::sin(a) * r, cy + 0.165f * sc - std::cos(a) * r, rad * 1.12f});
      mRads.push_back({std::max(0.002f, thick), std::max(0.002f, thick * 0.65f)});
      mRefs.push_back({0, 0, 1});
    }
    addSplineTube(crown, mPts, mRads, mRefs, 8, true, true);
  } else if (styleId == 4) {
    // ---- STYLE 4: IMPERIAL TWIN-HORNED DRAGON DIADEM ----
    // 1. Sharp central diamond crest + flanking dragon-flame brow tines
    {
      Vec3 c0{0.0f, cy + 0.072f * sc, rad * 1.10f};
      Vec3 c1{0.0f, cy + 0.128f * sc, rad * 1.17f};
      Vec3 c2{0.0f, cy + 0.195f * sc, rad * 1.19f};
      addSplineTube(crown, {c0, c1, c2},
                    {{0.005f*sc, 0.005f*sc}, {0.019f*sc, 0.009f*sc}, {0.002f*sc, 0.002f*sc}},
                    {{0,0,1},{0,0,1},{0,0,1}}, 6, true, true, {0.5f, 0.5f}, true, 0.85f);
      for (int side : {-1, 1}) {
        Vec3 t0{side * 0.036f * sc, cy + 0.092f * sc, rad * 1.05f};
        Vec3 t1{side * 0.056f * sc, cy + 0.140f * sc, rad * 1.10f};
        Vec3 t2{side * 0.068f * sc, cy + 0.172f * sc, rad * 1.06f};
        addSplineTube(crown, {t0, t1, t2},
                      {{0.009f*sc, 0.006f*sc}, {0.007f*sc, 0.005f*sc}, {0.0018f*sc, 0.0018f*sc}},
                      {{0,0,1},{0,0,1},{0,0,1}}, 6, true, true);
      }
    }
    // 2. Dramatic Twin Swept Curved Dragon Horns rising backward & upward from both temples!
    for (int side : {-1, 1}) {
      const int nH = 12;
      std::vector<Vec3> hPts;
      std::vector<Vec2> hRads;
      std::vector<Vec3> hRefs;
      for (int i = 0; i <= nH; ++i) {
        float t = float(i) / float(nH);
        float px = side * (rad * 0.84f + 0.072f * std::sin(t * PI * 0.72f) + 0.065f * t) * sc;
        float py = cy + (0.096f + 0.125f * std::pow(t, 1.18f) + 0.088f * std::pow(t, 2.2f)) * sc;
        float pz = (0.048f - 0.155f * t - 0.095f * t * t + 0.032f * std::sin(t * PI)) * sc;
        // Subtle segmented dragon-horn annular ridges along shaft!
        float ridge = 1.0f + 0.085f * std::sin(t * PI * 10.0f) * (1.0f - t);
        float rMain = lerpf(0.0195f, 0.0022f, std::pow(t, 0.88f)) * sc * ridge;
        hPts.push_back({px, py, pz});
        hRads.push_back({rMain, rMain * 0.86f});
        hRefs.push_back({0, 1, 0});
      }
      addSplineTube(crown, hPts, hRads, hRefs, 8, true, true);
    }
  } else {
    // ---- STYLE 5: ARCHANGEL SERAPHIC HALO & WING-EAR DIADEM ----
    // 1. Delicate central gothic spire on forehead circlet
    addSplineTube(crown,
                  {{0, cy + 0.084f * sc, rad * 1.09f}, {0, cy + 0.132f * sc, rad * 1.14f}},
                  {{0.009f*sc, 0.005f*sc}, {0.0018f*sc, 0.0018f*sc}},
                  {{0,0,1},{0,0,1}}, 6, true, true);

    // 2. Delicate Feathered Mini-Wing Ear Ornaments Framing Both Temples!
    for (int side : {-1, 1}) {
      for (int f = 0; f < 4; ++f) {
        float ff = float(f);
        float len = (0.115f - ff * 0.015f) * sc;
        Vec3 w0{side * (rad * 1.02f), cy + (0.062f + ff * 0.014f) * sc, (0.016f - ff * 0.006f) * sc};
        Vec3 w1{side * (rad + 0.038f + ff * 0.008f) * sc, cy + (0.084f + ff * 0.022f) * sc, (-0.032f - ff * 0.012f) * sc};
        Vec3 w2{side * (rad + 0.068f + ff * 0.010f) * sc, cy + (0.116f + ff * 0.028f + len * 0.20f) * sc, (-0.086f - ff * 0.018f) * sc};
        addSplineTube(crown, {w0, w1, w2},
                      {{0.011f*sc, 0.0038f*sc}, {0.013f*sc, 0.0036f*sc}, {0.0016f*sc, 0.0014f*sc}},
                      {{0,1,0},{0,1,0},{0,1,0}}, 6, true, true, {0.5f,0.5f}, true, 0.85f);
      }
    }

    // 3. Radiant Sculpted Multi-Ray Floating Seraphic Halo hovering cleanly behind & above ALL hairstyles!
    // Center clears crown cap (1.072*H), monarch crest (1.125*H), and high ponytail peak cleanly!
    const Vec3 hCenter{0.0f, yChin + 1.63f * H, -0.128f * sc};
    const float tilt = 0.38f; // ~22 deg backward celestial tilt
    const float ct = std::cos(tilt), st = std::sin(tilt);
    auto haloPt = [&](float ang, float r) -> Vec3 {
      float lx = std::sin(ang) * r;
      float ly = std::cos(ang) * r;
      return {hCenter.x + lx, hCenter.y + ly * ct, hCenter.z - ly * st};
    };
    const Vec3 hNormal{0.0f, st, ct};

    // Dual concentric sculpted cathedral halo rings
    const float ringRads[2] = {0.114f * sc, 0.086f * sc};
    const float ringThick[2] = {0.0072f * sc, 0.0046f * sc};
    for (int ri = 0; ri < 2; ++ri) {
      std::vector<Vec3> rPts;
      std::vector<Vec2> rRads;
      std::vector<Vec3> rRefs;
      const int nH = 36;
      for (int i = 0; i <= nH; ++i) {
        float a = (float(i) / float(nH)) * TAU;
        rPts.push_back(haloPt(a, ringRads[ri]));
        rRads.push_back({ringThick[ri], ringThick[ri] * 0.65f});
        rRefs.push_back(hNormal);
      }
      addSplineTube(crown, rPts, rRads, rRefs, 6, false, false, {0.5f, 0.5f}, true);
    }
    // 11 Alternating Long & Short Radiant Sunburst Gothic Rays across the upper 260 deg arc (ZERO rays poke down into skull!)
    const int nRays = 11;
    for (int k = 0; k < nRays; ++k) {
      float f = (float(k) / float(nRays - 1)) * 2.0f - 1.0f; // -1..+1
      float a = f * 2.26f; // -130 deg .. +130 deg (centered at top a=0!)
      bool isMajor = ((k % 2) == 0) || (k == nRays / 2);
      float rayLen = (k == nRays / 2 ? 0.098f : (isMajor ? 0.078f : 0.050f)) * sc;
      float rBase = isMajor ? 0.086f * sc : 0.112f * sc;
      Vec3 p0 = haloPt(a, rBase);
      Vec3 p1 = haloPt(a, 0.114f * sc + rayLen * 0.42f);
      Vec3 p2 = haloPt(a, 0.114f * sc + rayLen);
      float w = (isMajor ? 0.0075f : 0.0048f) * sc;
      addSplineTube(crown, {p0, p1, p2},
                    {{w * 0.7f, w * 0.45f}, {w, w * 0.55f}, {0.0014f * sc, 0.0014f * sc}},
                    {hNormal, hNormal, hNormal}, 5, true, true, {0.5f, 0.5f}, true, 0.85f);
    }
  }

  crown.computeSmoothNormals(true);
  return crown;
}

// Sleeve / Forearm Gauntlet Cuff (Fits cleanly over Forearm without hiding sculpted hands!)
Mesh buildArmGauntlet(const BodyParams& bp, int setId) {
  const bool fem = (bp.gender == 0);
  const float sc = fem ? 1.0f : 1.12f;
  const float L = fem ? 0.245f : 0.265f;
  const float rTop = (fem ? 0.044f : 0.056f);
  const float rBot = (fem ? 0.027f : 0.033f);
  const int nV = (setId >= 4) ? 14 : 12;
  const int nT = (setId >= 4) ? 20 : 18;
  std::vector<std::vector<Vec3>> rings(nV + 1);
  std::vector<std::vector<Vec2>> uvs(nV + 1);
  for (int iv = 0; iv <= nV; ++iv) {
    float f = float(iv) / float(nV);
    float y = lerpf(-0.045f, -(L - 0.012f), f); // Stops cleanly right at wrist joint!
    float flare = 0.0f;
    if (setId == 4) {
      // Dragon Armor stepped lamellar scale ridges + proud flared elbow guard!
      flare = 0.011f * gauss(f, 0.18f) + 0.0045f * std::sin(f * PI * 5.0f) + 0.006f * gauss(f - 1.0f, 0.14f);
    } else if (setId == 5) {
      // Gothic Dress laced royal filigree cuff with flared gothic top & bottom lace rims!
      flare = 0.0095f * gauss(f, 0.16f) + 0.0075f * gauss(f - 1.0f, 0.15f);
    } else {
      flare = (setId == 1 || setId == 3) ? (0.009f * gauss(f, 0.22f)) : (0.006f * gauss(f - 1.0f, 0.18f));
    }
    float rx = lerpf(rTop, rBot, f) + flare;
    float rz = lerpf(rTop, rBot * 1.18f, f) + flare;
    rings[iv].resize(nT + 1);
    uvs[iv].resize(nT + 1);
    for (int it = 0; it <= nT; ++it) {
      float u = float(it) / float(nT);
      float a = u * TAU;
      float sa = std::sin(a), ca = std::cos(a);
      float ridge = 0.0f;
      if (setId == 4) {
        ridge = 0.0055f * smoothstep(0.45f, 0.98f, -ca); // Dorsal dragon keel along outer forearm
      } else if (setId == 5) {
        ridge = 0.0026f * std::abs(std::sin(a * 4.0f + f * PI * 3.0f)); // Delicate laced filigree relief
      }
      rings[iv][it] = {sa * rx, y, ca * (rz + ridge)};
      uvs[iv][it] = {u * 2.0f, f};
    }
  }
  Mesh m;
  addLoftRings(m, rings, uvs, true, true);
  m.ensureOutwardWinding();

  if (setId == 4) {
    // 3 Sculpted swept-back metallic dragon-fin spikes along outer ulna crest!
    for (int k = 0; k < 3; ++k) {
      float fk = float(k) / 2.0f;
      float yBase = lerpf(-0.072f, -(L - 0.056f), fk);
      float rBase = lerpf(rTop, rBot * 1.18f, lerpf(0.15f, 0.78f, fk)) + 0.006f;
      float spLen = lerpf(0.044f, 0.028f, fk) * sc;
      Vec3 s0{0.0f, yBase, -rBase};
      Vec3 s1{0.0f, yBase + spLen * 0.55f, -(rBase + spLen * 0.65f)};
      Vec3 s2{0.0f, yBase + spLen * 1.15f, -(rBase + spLen)};
      addSplineTube(m, {s0, s1, s2},
                    {{0.0075f*sc, 0.009f*sc}, {0.005f*sc, 0.0065f*sc}, {0.0015f*sc, 0.0015f*sc}},
                    {{1,0,0},{1,0,0},{1,0,0}}, 6, true, true, {0.5f, 0.5f}, true, 0.85f);
    }
  } else if (setId == 5) {
    // Twin delicate winged wrist filigree fins flaring gracefully upward along outer forearm!
    for (float sSign : {-1.0f, 1.0f}) {
      float yWrist = -(L - 0.040f);
      Vec3 w0{sSign * rBot * 0.95f, yWrist, -rBot * 0.55f};
      Vec3 w1{sSign * (rBot + 0.024f * sc), yWrist + 0.036f * sc, -(rBot + 0.026f * sc)};
      Vec3 w2{sSign * (rBot + 0.036f * sc), yWrist + 0.078f * sc, -(rBot + 0.048f * sc)};
      addSplineTube(m, {w0, w1, w2},
                    {{0.007f*sc, 0.003f*sc}, {0.009f*sc, 0.003f*sc}, {0.0015f*sc, 0.0014f*sc}},
                    {{sSign,0,0},{sSign,0,0},{sSign,0,0}}, 6, true, true, {0.5f, 0.5f}, true, 0.85f);
    }
  }

  m.computeSmoothNormals(true);
  return m;
}

// ============================================================================
// 8. ARTICULATED 3D WING PRESETS (5 Shared Unisex Left +X Meshes)
//    Origin (0, 0, 0) = Left upper-back shoulder-blade wing socket!
//    Sweeps outward along +X (1.18m..1.42m), back along -Z (-0.06..-0.42m),
//    arching Y in [-0.74m .. +0.76m]. 100% closed volumetric solids with
//    strictly outward normals!
//    CRITICAL UV CONTRACT (matType == 16 Wing Energy Shader):
//      u in [0.0, 1.0]: wing root (0.0) -> outer feather/blade/crystal tips (1.0)
//      v in [0.0, 1.0]: edge (0.0) -> central quill/spine/vein (0.5) -> edge (1.0)
// ============================================================================

// Helper: Sample smooth Catmull-Rom spline from control points
static std::vector<Vec3> sampleWingSpline(const std::vector<Vec3>& ctrl, int totalSamples) {
  std::vector<Vec3> out;
  if (ctrl.size() < 2) return ctrl;
  out.reserve(totalSamples);
  const int spans = static_cast<int>(ctrl.size()) - 1;
  for (int i = 0; i < totalSamples; ++i) {
    float g = (float(i) / float(totalSamples - 1)) * float(spans);
    int seg = std::min(spans - 1, std::max(0, int(std::floor(g))));
    float t = g - float(seg);
    Vec3 p0 = ctrl[std::max(0, seg - 1)];
    Vec3 p1 = ctrl[seg];
    Vec3 p2 = ctrl[seg + 1];
    Vec3 p3 = ctrl[std::min(spans, seg + 2)];
    float t2 = t * t, t3 = t2 * t;
    Vec3 p = (p1 * 2.0f + (p2 - p0) * t
            + (p0 * 2.0f - p1 * 5.0f + p2 * 4.0f - p3) * t2
            + (p1 * 3.0f - p0 - p2 * 3.0f + p3) * t3) * 0.5f;
    out.push_back(p);
  }
  return out;
}

// Helper: Closed 3D Volumetric Feather / Plume / Bone / Energy Arc with exact Wing UVs!
// Uses parallel-transported frame so vane stays gracefully aligned in wing plane without twist.
static void addWingTube(
    Mesh& wing,
    const std::vector<Vec3>& pts,
    const std::vector<Vec2>& radii, // {halfWidth (vane), halfThick (normal)}
    const Vec3& initNormal,         // Approximate wing-sheet normal (~{0,0,1})
    int radialSegs,
    float uStart,
    float uEnd,
    float ridgeSharp = 0.0f,        // >0 sculpts aerodynamic lenticular/diamond cross-section
    bool flatShaded = false) {
  const size_t n = pts.size();
  if (n < 2) return;
  std::vector<std::vector<Vec3>> rings(n);
  std::vector<std::vector<Vec2>> uvs(n);

  Vec3 prevNorm = normalize(initNormal);
  for (size_t i = 0; i < n; ++i) {
    float t = float(i) / float(n - 1);
    Vec3 tang = (i == 0) ? normalize(pts[1] - pts[0])
              : (i == n - 1) ? normalize(pts[n - 1] - pts[n - 2])
                             : normalize(pts[i + 1] - pts[i - 1]);
    // Parallel-transport wing-sheet normal perpendicular to spine tangent
    Vec3 nrm = prevNorm - tang * dot(prevNorm, tang);
    if (lenSq(nrm) < 1e-6f) nrm = cross(tang, Vec3{0, 1, 0});
    if (lenSq(nrm) < 1e-6f) nrm = cross(tang, Vec3{1, 0, 0});
    nrm = normalize(nrm);
    prevNorm = nrm;
    Vec3 vane = normalize(cross(nrm, tang));

    float uCoord = clampf(lerpf(uStart, uEnd, t), 0.0f, 1.0f);
    rings[i].resize(radialSegs + 1);
    uvs[i].resize(radialSegs + 1);
    for (int j = 0; j <= radialSegs; ++j) {
      float frac = float(j) / float(radialSegs);
      float a = frac * TAU;
      float ca = std::cos(a), sa = std::sin(a);
      float sSign = (sa >= 0.0f) ? 1.0f : -1.0f;
      // Aerodynamic lenticular/diamond cross-section: crisp beveled edges + central quill ridge
      float saShape = (ridgeSharp > 0.0f) ? (sSign * std::pow(std::abs(sa), 1.0f + 0.55f * ridgeSharp)) : sa;
      float quillBoost = 1.0f + ridgeSharp * 0.25f * std::pow(std::abs(sa), 2.0f);
      Vec3 p = pts[i] + vane * (ca * radii[i].x) + nrm * (saShape * radii[i].y * quillBoost);
      rings[i][j] = p;
      // v = 0.0 at leading edge, 0.5 along front/back central quill ridge, 1.0 at trailing edge!
      float vCoord = clampf(0.5f - 0.5f * ca, 0.0f, 1.0f);
      uvs[i][j] = {uCoord, vCoord};
    }
  }
  Mesh sub;
  addLoftRings(sub, rings, uvs, true, true);
  sub.ensureOutwardWinding();
  if (flatShaded) sub.computeFlatNormals();
  else sub.computeSmoothNormals(true);
  wing.append(sub);
}

// Helper: Sculpted 3D Volumetric Feather or Phoenix Flame-Plume along curved control points
static void addWingFeather(
    Mesh& wing,
    const std::vector<Vec3>& ctrl,
    int nSamples,
    float widthBase,
    float widthPeak,
    float peakT,
    float thickBase,
    float uStart,
    float uEnd,
    const Vec3& sheetNormal,
    bool flameEyeFlare = false,
    int radialSegs = 6) {
  std::vector<Vec3> pts = sampleWingSpline(ctrl, nSamples);
  std::vector<Vec2> rads(nSamples);
  for (int i = 0; i < nSamples; ++i) {
    float t = float(i) / float(nSamples - 1);
    float wEnv = 0.0f;
    if (t <= peakT) {
      float s = smoothstep(0.0f, peakT, t);
      wEnv = lerpf(widthBase, widthPeak, s);
    } else {
      float s = clampf((t - peakT) / std::max(0.05f, 1.0f - peakT), 0.0f, 1.0f);
      wEnv = widthPeak * std::pow(1.0f - s, 1.18f);
    }
    if (flameEyeFlare) {
      // Iconic phoenix solar-eye flare near tip before sharp whip-flame point!
      wEnv += widthPeak * 0.42f * gauss(t - 0.78f, 0.095f) * smoothstep(1.0f, 0.88f, t);
    }
    float w = std::max(0.0020f, wEnv);
    float th = std::max(0.0014f, thickBase * lerpf(1.0f, 0.22f, std::pow(t, 0.85f)));
    rads[i] = {w, th};
  }
  addWingTube(wing, pts, rads, sheetNormal, radialSegs, uStart, uEnd, 0.82f, false);
}

// Helper: Closed Razor-Pointed Faceted Solid (Sharp Root Apex -> Interior Rings -> Sharp Tip Apex)
// Used for diamond-cut crystals & double-edged celestial rune-blades with ZERO blunt tip caps!
static void addPointedFacetedLoft(
    Mesh& wing,
    const Vec3& pStart,
    const std::vector<Vec3>& ringCenters,
    const std::vector<Vec2>& ringRadii,
    const std::vector<float>& ringUs,
    const Vec3& pEnd,
    int nSides,
    float uStart,
    float uEnd,
    const Vec3& initNormal) {
  const size_t mRings = ringCenters.size();
  if (mRings == 0 || nSides < 3) return;

  Mesh sub;
  const uint32_t vStart = sub.addVert(pStart, {clampf(uStart, 0.0f, 1.0f), 0.5f});

  Vec3 prevNorm = normalize(initNormal);
  for (size_t r = 0; r < mRings; ++r) {
    Vec3 prevP = (r == 0) ? pStart : ringCenters[r - 1];
    Vec3 nextP = (r + 1 == mRings) ? pEnd : ringCenters[r + 1];
    Vec3 tang = normalize(nextP - prevP);
    Vec3 nrm = prevNorm - tang * dot(prevNorm, tang);
    if (lenSq(nrm) < 1e-6f) nrm = cross(tang, Vec3{0, 1, 0});
    if (lenSq(nrm) < 1e-6f) nrm = cross(tang, Vec3{1, 0, 0});
    nrm = normalize(nrm);
    prevNorm = nrm;
    Vec3 vane = normalize(cross(nrm, tang));

    float uCoord = clampf(ringUs[r], 0.0f, 1.0f);
    for (int j = 0; j < nSides; ++j) {
      float a = (float(j) / float(nSides)) * TAU;
      float ca = std::cos(a), sa = std::sin(a);
      Vec3 p = ringCenters[r] + vane * (ca * ringRadii[r].x) + nrm * (sa * ringRadii[r].y);
      float vCoord = clampf(0.5f - 0.5f * ca, 0.0f, 1.0f);
      sub.addVert(p, {uCoord, vCoord});
    }
  }
  const uint32_t vEnd = sub.addVert(pEnd, {clampf(uEnd, 0.0f, 1.0f), 0.5f});

  auto ringV = [&](size_t r, int j) -> uint32_t {
    return 1u + uint32_t(r * size_t(nSides)) + uint32_t(j % nSides);
  };

  // Start apex fan -> Ring 0
  for (int j = 0; j < nSides; ++j) {
    sub.addTri(vStart, ringV(0, j + 1), ringV(0, j));
  }
  // Interior facet bands
  for (size_t r = 0; r + 1 < mRings; ++r) {
    for (int j = 0; j < nSides; ++j) {
      uint32_t a = ringV(r, j), b = ringV(r, j + 1);
      uint32_t d = ringV(r + 1, j), e = ringV(r + 1, j + 1);
      sub.addTri(a, b, d);
      sub.addTri(b, e, d);
    }
  }
  // Last ring -> End apex fan
  for (int j = 0; j < nSides; ++j) {
    sub.addTri(vEnd, ringV(mRings - 1, j), ringV(mRings - 1, j + 1));
  }

  sub.ensureOutwardWinding();
  sub.computeFlatNormals();
  wing.append(sub);
}

// Helper: Closed 3D Faceted Diamond-Cut Crystal Shard or Floating Satellite Prism
static void addWingCrystalShard(
    Mesh& wing,
    const Vec3& pRoot,
    const Vec3& pMid,
    const Vec3& pTip,
    float halfW,
    float halfT,
    int nSides,
    float uStart,
    float uEnd,
    const Vec3& sheetNormal,
    bool doubleGirdle = true) {
  if (doubleGirdle) {
    Vec3 p1 = lerp3(pRoot, pMid, 0.55f);
    Vec3 p2 = lerp3(pMid, pTip, 0.24f);
    addPointedFacetedLoft(
        wing, pRoot,
        {p1, p2},
        {{halfW * 0.88f, halfT * 0.90f}, {halfW * 1.00f, halfT * 1.00f}},
        {lerpf(uStart, uEnd, 0.26f), lerpf(uStart, uEnd, 0.54f)},
        pTip, nSides, uStart, uEnd, sheetNormal);
  } else {
    addPointedFacetedLoft(
        wing, pRoot,
        {pMid},
        {{halfW, halfT}},
        {lerpf(uStart, uEnd, 0.48f)},
        pTip, nSides, uStart, uEnd, sheetNormal);
  }
}

// Helper: Closed 3D Volumetric Double-Sided Scalloped Bat-Leather Membrane Panel (Strictly Watertight!)
static void addWingMembranePanel(
    Mesh& wing,
    const std::vector<Vec3>& ribA,
    const std::vector<Vec3>& ribB,
    int nU,
    int nV,
    float scallopDepth,
    float billowZ,
    float halfThickBase,
    float uStart,
    float uEnd) {
  auto sampleRib = [](const std::vector<Vec3>& rib, float t) -> Vec3 {
    float g = clampf(t, 0.0f, 1.0f) * float(rib.size() - 1);
    int i0 = std::min(int(rib.size()) - 2, std::max(0, int(std::floor(g))));
    return lerp3(rib[i0], rib[i0 + 1], g - float(i0));
  };

  const int rows = nU + 1;
  const int cols = nV + 1;
  std::vector<Vec3> mid(rows * cols);
  std::vector<Vec2> uvGrid(rows * cols);

  for (int iu = 0; iu <= nU; ++iu) {
    float uf = float(iu) / float(nU); // 0 = wing root/arm -> 1 = scalloped trailing edge
    for (int iv = 0; iv <= nV; ++iv) {
      float vf = float(iv) / float(nV); // 0 = ribA -> 1 = ribB
      float archSin = std::sin(vf * PI);
      // Gothic concave trailing-edge scallop recedes cleanly inward near middle of span
      float effU = uf * (1.0f - scallopDepth * archSin * std::pow(uf, 1.35f));
      Vec3 aPt = sampleRib(ribA, effU);
      Vec3 bPt = sampleRib(ribB, effU);
      Vec3 p = lerp3(aPt, bPt, vf);
      // Natural aerodynamic membrane billow backward along -Z
      p.z -= billowZ * archSin * std::sin(uf * PI * 0.85f);
      mid[iu * cols + iv] = p;
      uvGrid[iu * cols + iv] = {clampf(lerpf(uStart, uEnd, effU), 0.0f, 1.0f), vf};
    }
  }

  // Compute smooth surface normals for symmetric +/- thickness extrusion
  std::vector<Vec3> nrms(rows * cols, {0, 0, 1});
  for (int iu = 0; iu <= nU; ++iu) {
    for (int iv = 0; iv <= nV; ++iv) {
      Vec3 du = mid[std::min(nU, iu + 1) * cols + iv] - mid[std::max(0, iu - 1) * cols + iv];
      Vec3 dv = mid[iu * cols + std::min(nV, iv + 1)] - mid[iu * cols + std::max(0, iv - 1)];
      Vec3 n = cross(du, dv);
      if (lenSq(n) < 1e-10f) n = {0, 0, 1};
      nrms[iu * cols + iv] = normalize(n);
    }
  }

  Mesh sub;
  const uint32_t frontBase = 0;
  const uint32_t backBase = static_cast<uint32_t>(rows * cols);
  for (int iu = 0; iu <= nU; ++iu) {
    float uf = float(iu) / float(nU);
    for (int iv = 0; iv <= nV; ++iv) {
      float vf = float(iv) / float(nV);
      float edgeThick = 1.0f + 0.35f * std::pow(std::abs(vf * 2.0f - 1.0f), 2.0f);
      float rimTaper = lerpf(1.0f, 0.42f, std::pow(uf, 2.0f));
      float hT = std::max(0.0022f, halfThickBase * edgeThick * rimTaper);
      sub.addVert(mid[iu * cols + iv] + nrms[iu * cols + iv] * hT, uvGrid[iu * cols + iv]);
    }
  }
  for (int iu = 0; iu <= nU; ++iu) {
    float uf = float(iu) / float(nU);
    for (int iv = 0; iv <= nV; ++iv) {
      float vf = float(iv) / float(nV);
      float edgeThick = 1.0f + 0.35f * std::pow(std::abs(vf * 2.0f - 1.0f), 2.0f);
      float rimTaper = lerpf(1.0f, 0.42f, std::pow(uf, 2.0f));
      float hT = std::max(0.0022f, halfThickBase * edgeThick * rimTaper);
      sub.addVert(mid[iu * cols + iv] - nrms[iu * cols + iv] * hT, uvGrid[iu * cols + iv]);
    }
  }

  auto fId = [&](int iu, int iv) { return frontBase + uint32_t(iu * cols + iv); };
  auto bId = [&](int iu, int iv) { return backBase  + uint32_t(iu * cols + iv); };

  for (int iu = 0; iu < nU; ++iu) {
    for (int iv = 0; iv < nV; ++iv) {
      sub.addQuad(fId(iu, iv), fId(iu + 1, iv), fId(iu + 1, iv + 1), fId(iu, iv + 1));
      sub.addQuad(bId(iu, iv), bId(iu, iv + 1), bId(iu + 1, iv + 1), bId(iu + 1, iv));
    }
  }
  for (int iu = 0; iu < nU; ++iu) {
    sub.addQuad(fId(iu + 1, 0), fId(iu, 0), bId(iu, 0), bId(iu + 1, 0));
    sub.addQuad(fId(iu, nV), fId(iu + 1, nV), bId(iu + 1, nV), bId(iu, nV));
  }
  for (int iv = 0; iv < nV; ++iv) {
    sub.addQuad(fId(0, iv), fId(0, iv + 1), bId(0, iv + 1), bId(0, iv));
    sub.addQuad(fId(nU, iv + 1), fId(nU, iv), bId(nU, iv), bId(nU, iv + 1));
  }

  sub.ensureOutwardWinding();
  sub.computeSmoothNormals(false);
  wing.append(sub);
}

Mesh buildWing(int wingStyle) {
  Mesh wing;
  const Vec3 wingSheetNrm = normalize(Vec3{0.22f, 0.04f, 0.97f}); // Angled gracefully back into -Z

  if (wingStyle == 0) {
    // =========================================================================
    // WING 0: feathered_angel - Multi-Tiered Feathered Wing
    // =========================================================================
    std::vector<Vec3> archCtrl = {
      {0.00f,  0.00f, -0.02f},
      {0.24f, +0.34f, -0.10f},
      {0.58f, +0.58f, -0.18f},
      {0.96f, +0.56f, -0.26f},
      {1.22f, +0.36f, -0.34f}
    };
    std::vector<Vec3> archPts = sampleWingSpline(archCtrl, 11);
    {
      std::vector<Vec2> archRads(11);
      for (int i = 0; i < 11; ++i) {
        float t = float(i) / 10.0f;
        float w = lerpf(0.044f, 0.011f, std::pow(t, 0.82f));
        float th = lerpf(0.032f, 0.009f, std::pow(t, 0.82f));
        archRads[i] = {w, th};
      }
      addWingTube(wing, archPts, archRads, wingSheetNrm, 6, 0.0f, 0.42f, 0.25f, false);
    }

    // Ornate upper golden wing-filigree arch along leading shoulder peak
    {
      std::vector<Vec3> filCtrl = {
        {0.03f, +0.07f, -0.01f},
        {0.24f, +0.44f, -0.09f},
        {0.58f, +0.66f, -0.17f},
        {0.92f, +0.62f, -0.24f}
      };
      std::vector<Vec3> filPts = sampleWingSpline(filCtrl, 9);
      std::vector<Vec2> filRads(9);
      for (int i = 0; i < 9; ++i) {
        float t = float(i) / 8.0f;
        float s = std::sin(t * PI);
        filRads[i] = {0.014f + 0.014f * s, 0.011f + 0.007f * s};
      }
      addWingTube(wing, filPts, filRads, wingSheetNrm, 6, 0.04f, 0.36f, 0.55f, false);
    }

    auto evalArch = [&](float t) -> Vec3 {
      float g = clampf(t, 0.0f, 1.0f) * float(archPts.size() - 1);
      int i0 = std::min(int(archPts.size()) - 2, std::max(0, int(std::floor(g))));
      return lerp3(archPts[i0], archPts[i0 + 1], g - float(i0));
    };

    // TIER 1: 9 Long Sweeping Outer Primary Flight Feathers
    struct PrimarySpec { float archT; Vec3 tip; float width; float zArc; };
    const PrimarySpec primaries[9] = {
      { 0.96f, {1.38f, +0.62f, -0.40f}, 0.058f, -0.025f },
      { 0.90f, {1.40f, +0.42f, -0.41f}, 0.064f, -0.028f },
      { 0.82f, {1.36f, +0.20f, -0.40f}, 0.066f, -0.026f },
      { 0.74f, {1.28f, -0.02f, -0.38f}, 0.066f, -0.024f },
      { 0.66f, {1.17f, -0.22f, -0.36f}, 0.065f, -0.022f },
      { 0.58f, {1.03f, -0.38f, -0.33f}, 0.062f, -0.018f },
      { 0.50f, {0.88f, -0.52f, -0.30f}, 0.060f, -0.016f },
      { 0.42f, {0.72f, -0.62f, -0.27f}, 0.058f, -0.014f },
      { 0.34f, {0.55f, -0.68f, -0.24f}, 0.055f, -0.012f },
    };
    for (int i = 0; i < 9; ++i) {
      const auto& ps = primaries[i];
      Vec3 root = evalArch(ps.archT);
      Vec3 mid1 = lerp3(root, ps.tip, 0.42f) + Vec3{0.02f, 0.055f * (1.0f - float(i) * 0.08f), ps.zArc};
      Vec3 mid2 = lerp3(root, ps.tip, 0.78f) + Vec3{0.01f, 0.028f, ps.zArc * 0.6f};
      float u0 = lerpf(0.20f, 0.42f, ps.archT);
      addWingFeather(wing, {root, mid1, mid2, ps.tip}, 6, 0.022f, ps.width, 0.56f, 0.016f, u0, 1.0f, wingSheetNrm);
    }

    // TIER 2: 8 Lush Mid Secondary Feathers
    const PrimarySpec secondaries[8] = {
      { 0.78f, {1.12f, +0.26f, -0.32f}, 0.060f, +0.016f },
      { 0.68f, {1.02f, +0.04f, -0.30f}, 0.062f, +0.018f },
      { 0.58f, {0.89f, -0.16f, -0.28f}, 0.062f, +0.018f },
      { 0.48f, {0.75f, -0.34f, -0.25f}, 0.060f, +0.018f },
      { 0.38f, {0.60f, -0.49f, -0.23f}, 0.058f, +0.016f },
      { 0.28f, {0.44f, -0.60f, -0.20f}, 0.056f, +0.015f },
      { 0.19f, {0.29f, -0.67f, -0.17f}, 0.052f, +0.014f },
      { 0.10f, {0.14f, -0.62f, -0.14f}, 0.048f, +0.012f },
    };
    for (int i = 0; i < 8; ++i) {
      const auto& sc = secondaries[i];
      Vec3 root = evalArch(sc.archT) + Vec3{0.0f, -0.012f, 0.016f};
      Vec3 mid  = lerp3(root, sc.tip, 0.52f) + Vec3{0.015f, 0.024f, sc.zArc};
      float u0 = lerpf(0.08f, 0.32f, sc.archT);
      addWingFeather(wing, {root, mid, sc.tip}, 6, 0.020f, sc.width, 0.54f, 0.015f, u0, 0.84f, wingSheetNrm);
    }

    // TIER 3: 7 Overlapping Upper Covert Plumes
    for (int i = 0; i < 7; ++i) {
      float f = float(i) / 6.0f;
      float archT = lerpf(0.08f, 0.72f, f);
      Vec3 root = evalArch(archT) + Vec3{0.0f, -0.005f, 0.028f};
      Vec3 tip = root + Vec3{lerpf(0.10f, 0.34f, f), lerpf(-0.34f, -0.16f, f), -0.075f - 0.025f * f};
      Vec3 mid = lerp3(root, tip, 0.50f) + Vec3{0.02f, 0.022f, 0.020f};
      addWingFeather(wing, {root, mid, tip}, 5, 0.018f, 0.052f, 0.52f, 0.014f, lerpf(0.04f, 0.24f, f), lerpf(0.45f, 0.62f, f), wingSheetNrm);
    }
    return wing;

  } else if (wingStyle == 1) {
    // =========================================================================
    // WING 1: demon_bat - Bat-Membrane Ribbed Wing
    // =========================================================================
    const Vec3 pSocket{0.00f,  0.00f, -0.02f};
    const Vec3 pElbow {0.26f, -0.05f, -0.13f};
    const Vec3 pWrist {0.62f, +0.58f, -0.22f};

    // 1. Segmented Muscular Armored Wing-Arm (Socket -> Elbow -> Soaring Wrist Knuckle!)
    std::vector<Vec3> armPts = sampleWingSpline({pSocket, {0.14f, -0.07f, -0.09f}, pElbow, {0.42f, +0.26f, -0.18f}, pWrist}, 11);
    {
      std::vector<Vec2> armRads(11);
      for (int i = 0; i < 11; ++i) {
        float t = float(i) / 10.0f;
        float jointBulge = 1.0f + 0.28f * gauss(t - 0.44f, 0.08f) + 0.34f * gauss(t - 0.96f, 0.08f);
        float segRing = 1.0f + 0.09f * std::sin(t * PI * 8.0f);
        float r = lerpf(0.042f, 0.032f, t) * jointBulge * segRing;
        armRads[i] = {r, r * 0.88f};
      }
      addWingTube(wing, armPts, armRads, wingSheetNrm, 7, 0.0f, 0.36f, 0.30f, false);
    }

    // 2. Curved Upper Wing-Claw Spike + Secondary Forearm Ridge Spikes + Elbow Barb!
    {
      std::vector<Vec3> clawPts = sampleWingSpline({
        pWrist,
        pWrist + Vec3{0.08f, +0.11f, +0.02f},
        pWrist + Vec3{0.14f, +0.19f, +0.05f}
      }, 7);
      std::vector<Vec2> cRads(7);
      for (int i = 0; i < 7; ++i) {
        float t = float(i) / 6.0f;
        float r = lerpf(0.024f, 0.0022f, std::pow(t, 0.85f));
        cRads[i] = {r, r * 0.82f};
      }
      addWingTube(wing, clawPts, cRads, wingSheetNrm, 6, 0.34f, 0.62f, 0.65f, false);

      // Two demonic dorsal bone-crest spines jutting off the ascending forearm
      for (int k = 0; k < 2; ++k) {
        Vec3 sBase = lerp3(pElbow, pWrist, k == 0 ? 0.42f : 0.72f);
        Vec3 sMid  = sBase + Vec3{-0.035f, +0.075f, +0.015f};
        Vec3 sTip  = sBase + Vec3{-0.055f, +0.145f, +0.028f};
        addWingTube(wing, {sBase, sMid, sTip}, {{0.014f, 0.011f}, {0.008f, 0.007f}, {0.002f, 0.002f}},
                    wingSheetNrm, 6, 0.18f + 0.08f * float(k), 0.40f + 0.08f * float(k), 0.65f, false);
      }

      // Secondary lower elbow barb
      std::vector<Vec3> barbPts = sampleWingSpline({
        pElbow,
        pElbow + Vec3{0.04f, -0.09f, -0.03f},
        pElbow + Vec3{0.02f, -0.17f, -0.05f}
      }, 5);
      std::vector<Vec2> bRads(5);
      for (int i = 0; i < 5; ++i) {
        float r = lerpf(0.017f, 0.0020f, float(i) / 4.0f);
        bRads[i] = {r, r * 0.85f};
      }
      addWingTube(wing, barbPts, bRads, wingSheetNrm, 6, 0.14f, 0.34f, 0.60f, false);
    }

    // 3. 4 Radiating Tapered Curved Finger-Bones + Inner Flank Rib
    std::vector<Vec3> rib1 = sampleWingSpline({pWrist, {0.96f, +0.72f, -0.30f}, {1.24f, +0.68f, -0.36f}, {1.40f, +0.52f, -0.41f}}, 8);
    std::vector<Vec3> rib2 = sampleWingSpline({pWrist, {0.98f, +0.44f, -0.31f}, {1.22f, +0.26f, -0.37f}, {1.34f, +0.06f, -0.41f}}, 8);
    std::vector<Vec3> rib3 = sampleWingSpline({pWrist, {0.86f, +0.20f, -0.28f}, {1.00f, -0.12f, -0.33f}, {1.08f, -0.42f, -0.36f}}, 8);
    std::vector<Vec3> rib4 = sampleWingSpline({pWrist, {0.66f, +0.12f, -0.24f}, {0.68f, -0.30f, -0.27f}, {0.66f, -0.70f, -0.30f}}, 8);
    std::vector<Vec3> rib5 = sampleWingSpline({pElbow, {0.22f, -0.26f, -0.16f}, {0.16f, -0.46f, -0.18f}, {0.10f, -0.60f, -0.19f}}, 8);

    auto buildFingerBone = [&](const std::vector<Vec3>& rib, float r0, float u0, float u1) {
      std::vector<Vec2> rads(rib.size());
      for (size_t i = 0; i < rib.size(); ++i) {
        float t = float(i) / float(rib.size() - 1);
        float knuckle = 1.0f + 0.22f * gauss(t - 0.38f, 0.08f);
        float r = lerpf(r0, 0.0028f, std::pow(t, 0.85f)) * knuckle;
        rads[i] = {r, r * 0.90f};
      }
      addWingTube(wing, rib, rads, wingSheetNrm, 6, u0, u1, 0.35f, false);
    };
    buildFingerBone(rib1, 0.026f, 0.34f, 1.00f);
    buildFingerBone(rib2, 0.022f, 0.34f, 0.98f);
    buildFingerBone(rib3, 0.020f, 0.34f, 0.94f);
    buildFingerBone(rib4, 0.019f, 0.34f, 0.90f);
    buildFingerBone(rib5, 0.016f, 0.14f, 0.65f);

    // 4. Five Thick Volumetric Double-Sided Scalloped Bat-Leather Membrane Panels (4 finger spans + inner shoulder patagium!)
    addWingMembranePanel(wing, rib1, rib2, 6, 6, 0.24f, 0.040f, 0.0065f, 0.34f, 0.96f);
    addWingMembranePanel(wing, rib2, rib3, 6, 6, 0.28f, 0.044f, 0.0065f, 0.34f, 0.94f);
    addWingMembranePanel(wing, rib3, rib4, 6, 6, 0.30f, 0.042f, 0.0065f, 0.32f, 0.90f);
    addWingMembranePanel(wing, rib4, rib5, 6, 6, 0.34f, 0.036f, 0.0065f, 0.16f, 0.80f);
    // Inner shoulder patagium web stretched cleanly across socket-elbow-wrist arch
    std::vector<Vec3> patA = sampleWingSpline({pElbow, lerp3(pElbow, pSocket, 0.5f), pSocket}, 6);
    std::vector<Vec3> patB = sampleWingSpline({pElbow, lerp3(pElbow, pWrist, 0.5f), pWrist}, 6);
    addWingMembranePanel(wing, patA, patB, 5, 5, 0.20f, 0.024f, 0.0060f, 0.04f, 0.34f);
    return wing;

  } else if (wingStyle == 2) {
    // =========================================================================
    // WING 2: crystal_prism - Faceted Diamond Prism Crystal Wing
    // =========================================================================
    // 1. Sleek Royal Curved Crystal Anchor Crest radiating from socket (0,0,0)
    {
      std::vector<Vec3> upperArc = sampleWingSpline({
        {0.00f,  0.00f, -0.02f},
        {0.16f, +0.24f, -0.08f},
        {0.42f, +0.43f, -0.15f},
        {0.66f, +0.47f, -0.21f}
      }, 8);
      std::vector<Vec2> uRads(8);
      for (int i = 0; i < 8; ++i) {
        float t = float(i) / 7.0f;
        uRads[i] = {lerpf(0.034f, 0.008f, t), lerpf(0.024f, 0.006f, t)};
      }
      addWingTube(wing, upperArc, uRads, wingSheetNrm, 6, 0.0f, 0.34f, 0.40f, false);

      std::vector<Vec3> lowerArc = sampleWingSpline({
        {0.00f,  0.00f, -0.02f},
        {0.18f, -0.14f, -0.09f},
        {0.34f, -0.34f, -0.15f}
      }, 6);
      std::vector<Vec2> lRads(6);
      for (int i = 0; i < 6; ++i) {
        float t = float(i) / 5.0f;
        lRads[i] = {lerpf(0.028f, 0.006f, t), lerpf(0.020f, 0.005f, t)};
      }
      addWingTube(wing, lowerArc, lRads, wingSheetNrm, 6, 0.0f, 0.28f, 0.40f, false);

      // Faceted royal anchor diamond crystal right at wing root
      addWingCrystalShard(wing, {-0.02f, -0.04f, -0.02f}, {0.10f, +0.04f, -0.05f}, {0.26f, +0.12f, -0.09f},
                          0.052f, 0.032f, 6, 0.0f, 0.24f, wingSheetNrm, true);
    }

    // 2. 12 Razor-Pointed Faceted Diamond-Cut 3D Crystal Shards arranged in a sweeping radial crystal arch!
    struct CrystalSpec { Vec3 root; Vec3 tip; float w; float th; float u0; float u1; int sides; };
    const CrystalSpec shards[12] = {
      // Upper soaring prism fan (5 tall hexagonal diamond blades)
      { {0.24f, +0.34f, -0.11f}, {0.68f, +0.74f, -0.24f}, 0.054f, 0.030f, 0.22f, 0.96f, 6 },
      { {0.40f, +0.43f, -0.15f}, {1.00f, +0.70f, -0.31f}, 0.064f, 0.034f, 0.28f, 1.00f, 6 },
      { {0.50f, +0.44f, -0.17f}, {1.26f, +0.52f, -0.36f}, 0.070f, 0.036f, 0.30f, 1.00f, 6 },
      { {0.48f, +0.32f, -0.17f}, {1.30f, +0.24f, -0.37f}, 0.068f, 0.035f, 0.28f, 1.00f, 6 },
      { {0.42f, +0.18f, -0.16f}, {1.20f, -0.02f, -0.35f}, 0.062f, 0.032f, 0.24f, 0.98f, 6 },
      // Mid sweeping prism crystal fan (4 faceted blades)
      { {0.34f, +0.05f, -0.14f}, {1.06f, -0.25f, -0.31f}, 0.056f, 0.030f, 0.20f, 0.94f, 6 },
      { {0.28f, -0.06f, -0.13f}, {0.88f, -0.45f, -0.27f}, 0.052f, 0.028f, 0.18f, 0.90f, 6 },
      { {0.22f, -0.16f, -0.11f}, {0.68f, -0.59f, -0.23f}, 0.048f, 0.026f, 0.16f, 0.86f, 6 },
      { {0.17f, -0.22f, -0.10f}, {0.46f, -0.66f, -0.19f}, 0.044f, 0.024f, 0.14f, 0.84f, 6 },
      // Lower cascading glacial crystal stalactites + inner layered crystal cluster (3 shards)
      { {0.12f, -0.18f, -0.08f}, {0.24f, -0.60f, -0.16f}, 0.040f, 0.022f, 0.12f, 0.78f, 6 },
      { {0.16f, +0.16f, -0.06f}, {0.66f, +0.34f, -0.18f}, 0.044f, 0.024f, 0.12f, 0.62f, 6 },
      { {0.18f, -0.02f, -0.06f}, {0.62f, -0.12f, -0.17f}, 0.042f, 0.022f, 0.12f, 0.58f, 6 },
    };
    for (int i = 0; i < 12; ++i) {
      const auto& cs = shards[i];
      Vec3 mid = lerp3(cs.root, cs.tip, 0.42f) + Vec3{0.0f, 0.022f, 0.012f * ((i % 2) ? 1.0f : -1.0f)};
      addWingCrystalShard(wing, cs.root, mid, cs.tip, cs.w, cs.th, cs.sides, cs.u0, cs.u1, wingSheetNrm, true);
    }

    // 3. 6 Floating Satellite Diamond Gem Prisms hovering majestically around the outer crystal halo!
    struct SatGem { Vec3 center; Vec3 dir; float len; float w; };
    const SatGem sats[6] = {
      { {0.86f, +0.72f, -0.28f}, {0.72f, +0.64f, -0.24f}, 0.15f, 0.026f },
      { {1.18f, +0.62f, -0.35f}, {0.88f, +0.42f, -0.22f}, 0.16f, 0.028f },
      { {1.34f, +0.36f, -0.39f}, {0.95f, +0.16f, -0.24f}, 0.16f, 0.026f },
      { {1.28f, +0.05f, -0.37f}, {0.94f, -0.22f, -0.24f}, 0.15f, 0.024f },
      { {1.08f, -0.34f, -0.32f}, {0.82f, -0.52f, -0.22f}, 0.15f, 0.023f },
      { {0.68f, -0.64f, -0.24f}, {0.62f, -0.76f, -0.18f}, 0.14f, 0.022f },
    };
    for (int i = 0; i < 6; ++i) {
      Vec3 d = normalize(sats[i].dir);
      Vec3 p0 = sats[i].center - d * (sats[i].len * 0.45f);
      Vec3 p1 = sats[i].center + d * (sats[i].len * 0.55f);
      addWingCrystalShard(wing, p0, sats[i].center, p1, sats[i].w, sats[i].w * 0.72f, 6, 0.80f, 1.0f, wingSheetNrm, false);
    }
    return wing;

  } else if (wingStyle == 3) {
    // =========================================================================
    // WING 3: phoenix_flame - Layered Flame-Plume Wing
    // =========================================================================
    std::vector<Vec3> solarCtrl = {
      {0.00f,  0.00f, -0.02f},
      {0.26f, +0.36f, -0.10f},
      {0.62f, +0.60f, -0.19f},
      {0.94f, +0.58f, -0.27f},
      {1.22f, +0.46f, -0.35f}
    };
    std::vector<Vec3> solarPts = sampleWingSpline(solarCtrl, 11);
    {
      std::vector<Vec2> sRads(11);
      for (int i = 0; i < 11; ++i) {
        float t = float(i) / 10.0f;
        float r = lerpf(0.042f, 0.008f, std::pow(t, 0.78f));
        sRads[i] = {r, r * 0.78f};
      }
      addWingTube(wing, solarPts, sRads, wingSheetNrm, 6, 0.0f, 0.46f, 0.45f, false);
    }

    auto evalSolar = [&](float t) -> Vec3 {
      float g = clampf(t, 0.0f, 1.0f) * float(solarPts.size() - 1);
      int i0 = std::min(int(solarPts.size()) - 2, std::max(0, int(std::floor(g))));
      return lerp3(solarPts[i0], solarPts[i0 + 1], g - float(i0));
    };

    // 8 Upper Blazing Crown Flame-Tongue Ribbons surging upward & outward in helical S-waves!
    struct FlameSpec { float archT; Vec3 tip; float w; float waveAmp; float zLift; };
    const FlameSpec crownFlames[8] = {
      { 0.30f, {0.58f, +0.74f, -0.22f}, 0.048f, +0.060f, +0.024f },
      { 0.48f, {0.90f, +0.76f, -0.29f}, 0.056f, -0.068f, -0.015f },
      { 0.66f, {1.20f, +0.72f, -0.35f}, 0.062f, +0.072f, +0.020f },
      { 0.84f, {1.38f, +0.56f, -0.40f}, 0.066f, -0.070f, -0.022f },
      { 0.96f, {1.40f, +0.34f, -0.41f}, 0.064f, +0.066f, +0.018f },
      { 0.80f, {1.28f, +0.10f, -0.38f}, 0.060f, -0.062f, -0.020f },
      { 0.66f, {1.14f, -0.14f, -0.35f}, 0.058f, +0.058f, +0.016f },
      { 0.52f, {0.96f, -0.34f, -0.31f}, 0.054f, -0.054f, -0.015f },
    };
    for (int i = 0; i < 8; ++i) {
      const auto& fs = crownFlames[i];
      Vec3 root = evalSolar(fs.archT);
      Vec3 m1 = lerp3(root, fs.tip, 0.36f) + Vec3{0.02f, fs.waveAmp, fs.zLift};
      Vec3 m2 = lerp3(root, fs.tip, 0.72f) + Vec3{0.03f, -fs.waveAmp * 0.75f, -fs.zLift * 0.6f};
      float u0 = lerpf(0.16f, 0.42f, fs.archT);
      addWingFeather(wing, {root, m1, m2, fs.tip}, 7, 0.024f, fs.w, 0.44f, 0.015f, u0, 1.0f, wingSheetNrm, false, 6);
    }

    // 7 Mid Sweeping Radiant Flame-Plumes overlapping across the blazing wing core
    for (int i = 0; i < 7; ++i) {
      float f = float(i) / 6.0f;
      float archT = lerpf(0.12f, 0.74f, f);
      Vec3 root = evalSolar(archT) + Vec3{0.0f, -0.014f, 0.018f};
      Vec3 tip = {lerpf(0.38f, 1.12f, f), lerpf(-0.34f, +0.18f, f), lerpf(-0.18f, -0.34f, f)};
      float sgn = ((i % 2) == 0) ? 1.0f : -1.0f;
      Vec3 m1 = lerp3(root, tip, 0.45f) + Vec3{0.02f, 0.052f * sgn, 0.022f};
      addWingFeather(wing, {root, m1, tip}, 6, 0.020f, 0.054f, 0.48f, 0.014f, lerpf(0.08f, 0.32f, f), lerpf(0.68f, 0.88f, f), wingSheetNrm, false, 6);
    }

    // 6 Lower Cascading Curled Fiery Tail-Plumes with flared solar phoenix-eye tips!
    const FlameSpec tailPlumes[6] = {
      { 0.44f, {0.82f, -0.56f, -0.28f}, 0.048f, +0.068f, +0.022f },
      { 0.36f, {0.66f, -0.68f, -0.25f}, 0.046f, -0.072f, -0.018f },
      { 0.28f, {0.48f, -0.74f, -0.22f}, 0.044f, +0.070f, +0.020f },
      { 0.20f, {0.32f, -0.72f, -0.19f}, 0.042f, -0.064f, -0.016f },
      { 0.13f, {0.18f, -0.64f, -0.16f}, 0.038f, +0.055f, +0.018f },
      { 0.07f, {0.08f, -0.50f, -0.13f}, 0.034f, -0.046f, -0.014f },
    };
    for (int i = 0; i < 6; ++i) {
      const auto& tp = tailPlumes[i];
      Vec3 root = evalSolar(tp.archT) + Vec3{0.0f, -0.018f, 0.010f};
      Vec3 m1 = lerp3(root, tp.tip, 0.34f) + Vec3{tp.waveAmp, 0.02f, tp.zLift};
      Vec3 m2 = lerp3(root, tp.tip, 0.70f) + Vec3{-tp.waveAmp * 0.85f, -0.02f, -tp.zLift * 0.6f};
      addWingFeather(wing, {root, m1, m2, tp.tip}, 8, 0.018f, tp.w, 0.42f, 0.013f, lerpf(0.06f, 0.24f, tp.archT), 1.0f, wingSheetNrm, true, 6);
    }
    return wing;

  } else {
    // =========================================================================
    // WING 4: ethereal_energy - Ethereal Sword-Pinion Wing
    // =========================================================================
    // 1. Floating Arcane-Angelic Dual Inner Energy Ring Arc + Socket Struts + 3 Faceted Keystone Gems
    {
      std::vector<Vec3> outerArc = sampleWingSpline({
        {0.06f, -0.38f, -0.07f},
        {0.34f, -0.16f, -0.13f},
        {0.42f, +0.12f, -0.16f},
        {0.32f, +0.38f, -0.15f},
        {0.10f, +0.52f, -0.10f}
      }, 14);
      std::vector<Vec2> oRads(14);
      for (int i = 0; i < 14; ++i) {
        float t = float(i) / 13.0f;
        float s = std::sin(t * PI);
        oRads[i] = {0.014f + 0.016f * s, 0.010f + 0.010f * s};
      }
      addWingTube(wing, outerArc, oRads, wingSheetNrm, 6, 0.06f, 0.34f, 0.55f, false);

      std::vector<Vec3> innerArc = sampleWingSpline({
        {0.02f, -0.26f, -0.05f},
        {0.22f, -0.08f, -0.10f},
        {0.28f, +0.12f, -0.12f},
        {0.20f, +0.30f, -0.11f},
        {0.04f, +0.40f, -0.07f}
      }, 12);
      std::vector<Vec2> iRads(12);
      for (int i = 0; i < 12; ++i) {
        float s = std::sin((float(i) / 11.0f) * PI);
        iRads[i] = {0.008f + 0.009f * s, 0.007f + 0.006f * s};
      }
      addWingTube(wing, innerArc, iRads, wingSheetNrm, 6, 0.02f, 0.24f, 0.45f, false);

      addWingTube(wing, {{0.00f, 0.00f, -0.02f}, {0.18f, +0.10f, -0.08f}, {0.40f, +0.18f, -0.15f}},
                  {{0.022f, 0.016f}, {0.016f, 0.012f}, {0.012f, 0.010f}}, wingSheetNrm, 6, 0.0f, 0.28f, 0.35f, false);
      addWingTube(wing, {{0.00f, 0.00f, -0.02f}, {0.16f, -0.10f, -0.08f}, {0.34f, -0.18f, -0.13f}},
                  {{0.018f, 0.014f}, {0.014f, 0.011f}, {0.010f, 0.008f}}, wingSheetNrm, 6, 0.0f, 0.26f, 0.35f, false);

      const Vec3 nodeCenters[3] = {
        {0.28f, +0.40f, -0.14f},
        {0.42f, +0.12f, -0.16f},
        {0.28f, -0.22f, -0.12f}
      };
      for (int k = 0; k < 3; ++k) {
        Vec3 c = nodeCenters[k];
        addWingCrystalShard(wing, c + Vec3{-0.04f, -0.04f, 0.01f}, c, c + Vec3{+0.06f, +0.05f, -0.01f},
                            0.028f, 0.020f, 6, 0.16f, 0.36f, wingSheetNrm, false);
      }
    }

    // 2. 7 Distinct Razor-Pointed Celestial Rune-Blades / Feather-Swords fanned in divine blade-wing formation!
    struct BladeSpec { Vec3 hilt; Vec3 tip; float width; float thick; float guardW; };
    const BladeSpec blades[7] = {
      { {0.34f, +0.44f, -0.16f}, {0.96f, +0.76f, -0.29f}, 0.046f, 0.016f, 0.070f }, // 0. Soaring Crown Sword
      { {0.46f, +0.34f, -0.19f}, {1.40f, +0.54f, -0.39f}, 0.058f, 0.019f, 0.084f }, // 1. Grand Sovereign Pinion
      { {0.50f, +0.16f, -0.20f}, {1.38f, +0.20f, -0.40f}, 0.056f, 0.019f, 0.080f }, // 2. Upper Astral Lance
      { {0.48f, -0.02f, -0.19f}, {1.26f, -0.10f, -0.37f}, 0.052f, 0.018f, 0.076f }, // 3. Central Rune Greatsword
      { {0.42f, -0.18f, -0.17f}, {1.06f, -0.36f, -0.33f}, 0.048f, 0.017f, 0.070f }, // 4. Lower Saber Pinion
      { {0.32f, -0.32f, -0.15f}, {0.82f, -0.58f, -0.27f}, 0.044f, 0.016f, 0.064f }, // 5. Lower Guard Pinion
      { {0.18f, -0.40f, -0.11f}, {0.52f, -0.74f, -0.21f}, 0.040f, 0.015f, 0.058f }, // 6. Inner Cascading Dagger
    };

    for (int i = 0; i < 7; ++i) {
      const auto& bs = blades[i];
      Vec3 dir = normalize(bs.tip - bs.hilt);
      Vec3 nrm = wingSheetNrm - dir * dot(wingSheetNrm, dir);
      nrm = normalize(nrm);
      Vec3 side = normalize(cross(nrm, dir));
      float L = len(bs.tip - bs.hilt);

      // A. Sculpted double-edged faceted celestial sword blade (razor pommel -> ricasso -> fuller -> taper -> razor spear tip!)
      addPointedFacetedLoft(
          wing,
          bs.hilt - dir * (L * 0.10f),
          {
            bs.hilt + dir * (L * 0.07f),
            bs.hilt + dir * (L * 0.44f) + side * 0.014f,
            bs.hilt + dir * (L * 0.78f) + side * 0.008f
          },
          {
            {bs.width * 0.74f, bs.thick * 0.96f},
            {bs.width * 1.00f, bs.thick * 1.00f},
            {bs.width * 0.64f, bs.thick * 0.72f}
          },
          {0.34f, 0.62f, 0.86f},
          bs.tip,
          4, 0.24f, 1.00f, wingSheetNrm);

      // B. Sculpted Mecha-Arcane Swept Winged Crossguard framing each sword hilt!
      Vec3 gCenter = bs.hilt + dir * (L * 0.045f);
      Vec3 gL = gCenter - side * bs.guardW + dir * (L * 0.075f);
      Vec3 gR = gCenter + side * bs.guardW + dir * (L * 0.075f);
      addPointedFacetedLoft(
          wing,
          gL,
          {gCenter - side * (bs.guardW * 0.22f), gCenter + side * (bs.guardW * 0.22f)},
          {{0.022f, bs.thick * 1.35f}, {0.022f, bs.thick * 1.35f}},
          {0.26f, 0.34f},
          gR,
          4, 0.22f, 0.38f, wingSheetNrm);
    }
    return wing;
  }
}

// ============================================================================
// 9. SCULPTED AUTO-FITTED ATHLETIC WEAR SET
//    Sleek dark-fantasy martial-arts sparring shorts (Male & Female) +
//    tasteful fitted athletic training crop-top (Female), auto-fitted with
//    ZERO skin penetration while keeping shoulders, abs, obliques & legs clear!
// ============================================================================
Mesh buildAthleticShortsPelvis(const BodyParams& bp, const Mesh& torsoBody) {
  const bool fem = (bp.gender == 0);
  const float vMin = 0.002f;
  const float vMax = fem ? 0.280f : 0.302f; // Low-rise athletic waist: exposes full 6-pack abs & navel!
  const int nV = 22, nT = 56;
  std::vector<std::vector<Vec3>> rings(nV + 1);
  std::vector<std::vector<Vec2>> uvs(nV + 1);

  for (int iv = 0; iv <= nV; ++iv) {
    float f = float(iv) / float(nV); // 0 = pubic arch bottom -> 1 = top waistband
    float v = lerpf(vMin, vMax, f);
    // Crisp flat tailored 3D elastic waistband at top 14% (zero puffy bulk!)
    float bandMask = smoothstep(0.84f, 0.92f, f);
    float extraClear = lerpf(0.0062f, 0.0070f, f) + 0.0018f * bandMask;

    rings[iv].resize(nT + 1);
    uvs[iv].resize(nT + 1);
    for (int it = 0; it <= nT; ++it) {
      float u = float(it) / float(nT);
      float theta = (u - 0.5f) * TAU;
      float ct = std::cos(theta);
      float frontDip = (fem ? 0.011f : 0.014f) * smoothstep(0.20f, 0.95f, ct) * smoothstep(0.45f, 1.0f, f);
      Vec3 bPt = evalTorsoSurface(bp, std::max(0.001f, v - frontDip), theta);
      Vec3 rad = normalize(Vec3{bPt.x, (f < 0.08f ? -0.35f : 0.0f), bPt.z});
      float clasp = 0.0018f * bandMask * gauss(theta, 0.13f) * smoothstep(0.55f, 0.95f, ct);
      rings[iv][it] = bPt + rad * (extraClear + clasp);
      // Clean matte twill weave (uvV < 1.5), with crisp woven gold-thread pinstripe on top waistband rim (2.84)!
      float uvV = (f >= 0.89f && f <= 0.97f) ? 2.84f : (0.18f + f * 1.15f);
      uvs[iv][it] = {u * 2.5f, uvV};
    }
  }

  Mesh m;
  addLoftRings(m, rings, uvs, true, false);
  // Subtle inward top waistband tuck rim so top edge has crisp 3D thickness
  {
    std::vector<std::vector<Vec3>> rim(2);
    std::vector<std::vector<Vec2>> rimUv(2);
    rim[0] = rings[nV];
    rim[1].resize(nT + 1);
    rimUv[0].resize(nT + 1);
    rimUv[1].resize(nT + 1);
    for (int it = 0; it <= nT; ++it) {
      float u = float(it) / float(nT);
      Vec3 pOut = rings[nV][it];
      Vec3 rad = normalize(Vec3{pOut.x, 0.0f, pOut.z});
      rim[1][it] = pOut - rad * 0.0055f - Vec3{0.0f, 0.0015f, 0.0f};
      rimUv[0][it] = {u * 2.5f, 0.85f};
      rimUv[1][it] = {u * 2.5f, 0.80f};
    }
    addLoftRings(m, rim, rimUv, false, false);
  }
  m.ensureOutwardWinding();
  autoFitGarmentToBody(m, torsoBody, 0.0058f, 0.085f, 0.25f, 2, false);
  m.computeSmoothNormals(true);
  for (size_t i = 0; i < m.pos.size(); ++i) {
    if (m.uv[i].y > 2.65f) {
      m.pos[i] += m.norm[i] * 0.0014f;
    }
  }
  m.computeSmoothNormals(true);
  return m;
}

Mesh buildAthleticShortsThigh(const BodyParams& bp, const Mesh& thighBody, int side) {
  const bool fem = (bp.gender == 0);
  const float sgn = (side < 0) ? -1.0f : 1.0f;
  const float legRatio = clampf(bp.leg_length_ratio > 0.0f ? bp.leg_length_ratio : 1.0f, 0.65f, 1.35f);
  const float L = (fem ? 0.440f : 0.465f) * legRatio;
  // Top anchor sits inside pelvic shorts (+0.044); bottom hem reaches sporty mid-thigh (-0.218 M / -0.155 F)!
  const float yTop = 0.044f;
  const float yBotBase = fem ? -0.155f : -0.218f;

  const float hipScale = lerpf(1.0f, bp.hip_ratio, 0.42f);
  const float rLatHip   = (fem ? 0.0840f : 0.0755f) * hipScale;
  const float rMedHip   = (fem ? 0.0685f : 0.0720f) * hipScale;
  const float rFrontHip = (fem ? 0.0760f : 0.0800f) * hipScale;
  const float rBackHip  = (fem ? 0.0860f : 0.0855f) * hipScale;
  const float rKneeX = fem ? 0.0480f : 0.0565f;
  const float rKneeF = fem ? 0.0510f : 0.0595f;
  const float rKneeB = fem ? 0.0485f : 0.0560f;

  const int nV = 22, nT = 36;
  std::vector<std::vector<Vec3>> rings(nV + 1);
  std::vector<std::vector<Vec2>> uvs(nV + 1);

  for (int iv = 0; iv <= nV; ++iv) {
    float f = float(iv) / float(nV); // 0 = upper hip overlap -> 1 = lower mid-thigh hem
    rings[iv].resize(nT + 1);
    uvs[iv].resize(nT + 1);
    for (int it = 0; it <= nT; ++it) {
      float u = float(it) / float(nT);
      float a = u * TAU;
      float sa = std::sin(a), ca = std::cos(a);
      float xLat = sa * sgn;
      float wLat = smoothstep(-0.35f, 0.35f, xLat);
      float wFront = smoothstep(-0.30f, 0.30f, ca);

      // Subtle athletic martial-arts outer side-vent lift along lateral seam (xLat > 0.65)!
      float sideVentLift = (fem ? 0.011f : 0.015f) * smoothstep(0.62f, 0.98f, xLat) * smoothstep(0.55f, 1.0f, f);
      float y = lerpf(yTop, yBotBase + sideVentLift, f);
      float tLeg = clampf(-y / L, 0.0f, 1.0f);

      float rxBase = lerpf(lerpf(rMedHip, rLatHip, wLat), rKneeX, std::pow(tLeg, 0.88f));
      float rzBase = lerpf(lerpf(rBackHip, rFrontHip, wFront), lerpf(rKneeB, rKneeF, wFront), std::pow(tLeg, 0.88f));

      // Sleek tailored athletic shorts drape (+5mm top inside pelvis -> +8.5mm F / +11.5mm M hem)
      float hemFlare = smoothstep(0.18f, 1.0f, f);
      float clear = lerpf(0.0050f, fem ? 0.0085f : 0.0115f, hemFlare);
      float cuffRidge = 0.0020f * smoothstep(0.86f, 0.96f, f);
      float medClamp = (xLat < -0.2f && y > -0.09f) ? (0.0040f * smoothstep(-0.2f, -0.95f, xLat) * smoothstep(-0.09f, 0.02f, y)) : 0.0f;
      float topTuck = (y > 0.005f) ? lerpf(1.0f, 0.72f, smoothstep(0.005f, yTop, y)) : 1.0f;
      float xShift = -sgn * 0.016f * smoothstep(0.005f, yTop, y);

      float px = xShift + sa * ((rxBase + clear + cuffRidge - medClamp) * topTuck);
      float pz = ca * ((rzBase + clear + cuffRidge) * topTuck);
      rings[iv][it] = {px, y, pz};
      // Sleek woven gold pinstripe right at the bottom hem cuff!
      float uvV = (f >= 0.88f && f <= 0.96f) ? 2.84f : (0.20f + f * 1.15f);
      uvs[iv][it] = {u * 2.0f, uvV};
    }
  }

  Mesh m;
  addLoftRings(m, rings, uvs, false, false);
  // Crisp folded bottom hem thickness rim!
  {
    std::vector<std::vector<Vec3>> rim(2);
    std::vector<std::vector<Vec2>> rimUv(2);
    rim[0] = rings[nV];
    rim[1].resize(nT + 1);
    rimUv[0].resize(nT + 1);
    rimUv[1].resize(nT + 1);
    for (int it = 0; it <= nT; ++it) {
      float u = float(it) / float(nT);
      Vec3 pOut = rings[nV][it];
      Vec3 rad = normalize(Vec3{pOut.x, 0.0f, pOut.z});
      rim[1][it] = pOut - rad * 0.0055f + Vec3{0.0f, 0.0025f, 0.0f};
      rimUv[0][it] = {u * 2.0f, 0.90f};
      rimUv[1][it] = {u * 2.0f, 0.85f};
    }
    addLoftRings(m, rim, rimUv, false, false);
  }
  m.ensureOutwardWinding();
  // Strictly resolve against exact chiral thigh mesh -> ZERO thigh skin clipping!
  autoFitGarmentToBody(m, thighBody, 0.0055f, 0.085f, 0.36f, 2, false);
  m.computeSmoothNormals(true);
  return m;
}

Mesh buildAthleticTop(const BodyParams& bp, const Mesh& torsoBody) {
  // Minimalist fitted athletic sports crop-top (female)
  // Leaves neck, clavicles, shoulders, arms, midriff & hourglass waist 100% visible!
  const int nV = 22, nT = 56;
  const float vBotBase = 0.555f;
  const float vTopBase = 0.785f;
  std::vector<std::vector<Vec3>> rings(nV + 1);
  std::vector<std::vector<Vec2>> uvs(nV + 1);

  for (int iv = 0; iv <= nV; ++iv) {
    float f = float(iv) / float(nV); // 0 = underbust athletic band -> 1 = upper neckline
    float bandRidge = 0.0020f * smoothstep(0.16f, 0.04f, f);
    rings[iv].resize(nT + 1);
    uvs[iv].resize(nT + 1);
    for (int it = 0; it <= nT; ++it) {
      float u = float(it) / float(nT);
      float theta = (u - 0.5f) * TAU;
      float ct = std::cos(theta);
      float frontMask = smoothstep(-0.15f, 0.85f, ct);
      float backMask  = smoothstep(-0.15f, -0.85f, ct);
      // Graceful subtle sweetheart dip in center front & sporty racerback scoop in rear!
      float frontScoop = -0.024f * gauss(theta, 0.26f) * frontMask;
      float backScoop  = -0.022f * backMask;
      float vTop = vTopBase + frontScoop + backScoop;
      float vBot = vBotBase - 0.010f * frontMask;
      float v = lerpf(vBot, vTop, f);

      Vec3 bPt = evalTorsoSurface(bp, v, theta);
      Vec3 rad = normalize(Vec3{bPt.x, 0.0f, bPt.z});
      rings[iv][it] = bPt + rad * (0.0068f + bandRidge);
      // Gold pinstripe along sleek underbust band (f in 0.03..0.11)
      float uvV = (f >= 0.03f && f <= 0.11f) ? 2.84f : (0.20f + f * 1.10f);
      uvs[iv][it] = {u * 2.5f, uvV};
    }
  }

  Mesh top;
  addLoftRings(top, rings, uvs, false, false);
  top.ensureOutwardWinding();
  autoFitGarmentToBody(top, torsoBody, 0.0065f, 0.095f, 0.28f, 3, true);

  // Twin slender sculpted athletic straps hugging the inner clavicle FLUSH via exact surface normal!
  // Path runs straight front-to-back over inner clavicle (vPeak = 0.922, x ~ +/-0.082) -> ZERO floating loop!
  for (int side : {-1, 1}) {
    const int nS = 24;
    const float wHalf = 0.0095f;
    std::vector<Vec3> centerPts(nS + 1);
    std::vector<Vec3> surfNorms(nS + 1);
    for (int i = 0; i <= nS; ++i) {
      float t = float(i) / float(nS); // 0 = front top edge -> 0.5 = inner trapezius crest -> 1 = back top edge
      // Smoothly map theta across top of shoulder near inner clavicle without swinging out laterally!
      float sT = t * t * (3.0f - 2.0f * t);
      float th = side * lerpf(0.42f, 2.66f, sT);
      float arch = std::max(0.0f, std::sin(t * PI));
      float vPos = clampf(0.768f + 0.156f * std::pow(arch, 0.80f), 0.75f, 0.932f);
      Vec3 cPt = evalTorsoSurface(bp, vPos, th);
      // Exact outward torso surface normal via central finite differences!
      Vec3 dV = evalTorsoSurface(bp, std::min(0.99f, vPos + 0.006f), th) - evalTorsoSurface(bp, std::max(0.01f, vPos - 0.006f), th);
      Vec3 dT = evalTorsoSurface(bp, vPos, th + 0.02f) - evalTorsoSurface(bp, vPos, th - 0.02f);
      Vec3 nSurf = cross(dT, dV);
      // Ensure outward pointing (dot with radial/up > 0)
      Vec3 refOut = normalize(Vec3{cPt.x, 0.45f * arch, cPt.z});
      if (dot(nSurf, refOut) < 0.0f) nSurf = nSurf * -1.0f;
      nSurf = normalize(nSurf);
      centerPts[i] = cPt;
      surfNorms[i] = nSurf;
    }

    std::vector<std::vector<Vec3>> sRings(nS + 1);
    std::vector<std::vector<Vec2>> sUvs(nS + 1);
    for (int i = 0; i <= nS; ++i) {
      float t = float(i) / float(nS);
      Vec3 tang = normalize(centerPts[std::min(nS, i + 1)] - centerPts[std::max(0, i - 1)]);
      Vec3 nOut = surfNorms[i];
      Vec3 sideW = normalize(cross(tang, nOut));
      Vec3 base = centerPts[i] + nOut * 0.0042f;
      Vec3 thick = nOut * 0.0032f;

      sRings[i].resize(5);
      sUvs[i].resize(5);
      sRings[i][0] = base - sideW * wHalf;
      sRings[i][1] = base + sideW * wHalf;
      sRings[i][2] = base + sideW * wHalf + thick;
      sRings[i][3] = base - sideW * wHalf + thick;
      sRings[i][4] = sRings[i][0];
      for (int k = 0; k < 5; ++k) sUvs[i][k] = {float(k) * 0.25f, 0.25f + t * 0.9f};
    }
    Mesh strap;
    addLoftRings(strap, sRings, sUvs, false, false);
    strap.ensureOutwardWinding();
    autoFitGarmentToBody(strap, torsoBody, 0.0040f, 0.060f, 0.85f, 1, false);
    top.append(strap);
  }
  top.computeSmoothNormals(true);
  return top;
}

// ============================================================================
// 10. RIG PROFILE, PART DISPATCHER & METADATA JSON SERIALIZERS
// ============================================================================
RigProfile computeRigProfile(const BodyParams& bp) {
  const bool fem = (bp.gender == 0);
  const float legRatio = clampf(bp.leg_length_ratio > 0.0f ? bp.leg_length_ratio : 1.0f, 0.65f, 1.35f);
  const float baseH = fem ? 1.86f : 1.94f;
  const float targetH = clampf(bp.height > 0.1f ? bp.height : baseH, 0.80f, 2.60f);

  RigProfile r{};
  r.gender = fem ? 0 : 1;
  r.thighLen = (fem ? 0.440f : 0.465f) * legRatio;
  r.calfLen = (fem ? 0.400f : 0.420f) * legRatio;
  r.footHeight = fem ? 0.105f : 0.110f;
  r.pelvisY = r.thighLen + r.calfLen + r.footHeight;
  r.neckY = fem ? 0.522f : 0.544f;

  const float baseShW = fem ? 0.195f : 0.245f;
  const float shW = (bp.shoulder_width > 0.05f) ? bp.shoulder_width : baseShW;
  const float shScale = clampf(shW / baseShW, 0.75f, 1.30f);
  r.shoulderX = (fem ? 0.134f : 0.184f) * lerpf(1.0f, shScale, 0.65f);
  r.shoulderY = fem ? 0.442f : 0.462f;
  r.upperArmLen = fem ? 0.275f : 0.295f;
  r.forearmLen = fem ? 0.245f : 0.265f;
  r.hipX = fem ? 0.078f : 0.084f;
  r.capeAnchorY = fem ? 0.478f : 0.500f;
  r.capeAnchorZ = fem ? -0.105f : -0.118f;
  r.wingAnchorX = fem ? 0.042f : 0.050f;
  r.wingAnchorY = fem ? 0.410f : 0.432f;
  r.wingAnchorZ = fem ? -0.112f : -0.126f;

  r.height = targetH;
  r.baseHeight = baseH;
  r.heightScale = targetH / baseH;
  r.shoulderWidth = shW;
  r.bustScale = clampf(bp.bust_size, 0.0f, 1.55f);
  r.bustLift = clampf(bp.bust_lift, -0.15f, 0.25f);
  r.waistRatio = clampf(bp.waist_ratio > 0.1f ? bp.waist_ratio : 1.0f, 0.75f, 1.25f);
  r.hipRatio = clampf(bp.hip_ratio > 0.1f ? bp.hip_ratio : 1.0f, 0.80f, 1.25f);
  r.chinSharpness = clampf(bp.chin_sharpness > 0.1f ? bp.chin_sharpness : 1.0f, 0.50f, 1.35f);
  r.legLengthRatio = legRatio;
  return r;
}

std::string rigProfileToJson(const BodyParams& bp) {
  RigProfile r = computeRigProfile(bp);
  std::ostringstream os;
  os << std::fixed << std::setprecision(5);
  os << "{"
     << "\"gender\":" << r.gender << ","
     << "\"pelvisY\":" << r.pelvisY << ","
     << "\"neckY\":" << r.neckY << ","
     << "\"shoulderX\":" << r.shoulderX << ","
     << "\"shoulderY\":" << r.shoulderY << ","
     << "\"upperArmLen\":" << r.upperArmLen << ","
     << "\"forearmLen\":" << r.forearmLen << ","
     << "\"hipX\":" << r.hipX << ","
     << "\"thighLen\":" << r.thighLen << ","
     << "\"calfLen\":" << r.calfLen << ","
     << "\"footHeight\":" << r.footHeight << ","
     << "\"capeAnchorY\":" << r.capeAnchorY << ","
     << "\"capeAnchorZ\":" << r.capeAnchorZ << ","
     << "\"wingAnchorX\":" << r.wingAnchorX << ","
     << "\"wingAnchorY\":" << r.wingAnchorY << ","
     << "\"wingAnchorZ\":" << r.wingAnchorZ << ","
     << "\"height\":" << r.height << ","
     << "\"baseHeight\":" << r.baseHeight << ","
     << "\"heightScale\":" << r.heightScale << ","
     << "\"shoulderWidth\":" << r.shoulderWidth << ","
     << "\"bustScale\":" << r.bustScale << ","
     << "\"bustLift\":" << r.bustLift << ","
     << "\"waistRatio\":" << r.waistRatio << ","
     << "\"hipRatio\":" << r.hipRatio << ","
     << "\"chinSharpness\":" << r.chinSharpness << ","
     << "\"legLengthRatio\":" << r.legLengthRatio
     << "}";
  return os.str();
}

std::string presetsToJson() {
  return R"({
  "hair_styles": [
    {"id": 0, "name": "long_flowing", "description": "Dual-tier layered flowing long hair"},
    {"id": 1, "name": "high_ponytail", "description": "High swept ponytail with sculpted gather cuff"},
    {"id": 2, "name": "short_spiky", "description": "Layered short/mid angular cut with nape feathering"},
    {"id": 3, "name": "side_sweep", "description": "Mid-length curtain-parted swept waves"},
    {"id": 4, "name": "cascading_waves", "description": "Dual-tier cascading princess waves with side ribbons"},
    {"id": 5, "name": "swept_mane", "description": "Swept layered warrior mane with upper crest"},
    {"id": 6, "name": "braided_long", "description": "Braided crown halo with 3D woven back plait and tail"},
    {"id": 7, "name": "wolf_cut", "description": "Layered feathered wolf-cut with crown lift and nape flicks"}
  ],
  "outfit_sets": [
    {"id": 0, "name": "coat_set", "description": "Tailored split-tail coat, filigree plate, cloak, clasp, crown, and gauntlets"},
    {"id": 1, "name": "valkyrie_armor", "description": "Armored bodice, burnished plate, twin-winged mantle, tiara, and gauntlets"},
    {"id": 2, "name": "tunic_set", "description": "Brocade war-tunic, forged trim, asymmetric shawl cape, crown, and gauntlets"},
    {"id": 3, "name": "scholar_robe", "description": "Flowing robe bodice, silver filigree, twin-ribbon cloak, circlet, and gauntlets"},
    {"id": 4, "name": "dragon_armor", "description": "High-collared war-tunic, pleated tassets, lamellar chestplate, horned pauldrons, cloak, and gauntlets"},
    {"id": 5, "name": "gothic_dress", "description": "Corseted bodice, dual-tier scalloped cathedral overskirt, filigree gorget, yoke cape, halo crown, and cuffs"},
    {"id": 6, "name": "athletic_set", "description": "Auto-fitted pelvic and thigh athletic shorts with optional female athletic crop-top"}
  ],
  "wing_styles": [
    {"id": 0, "name": "feathered_angel", "description": "Multi-tiered feathered angel wing"},
    {"id": 1, "name": "demon_bat", "description": "Ribbed bat-membrane demon/dragon wing"},
    {"id": 2, "name": "crystal_prism", "description": "Faceted diamond prism crystal wing"},
    {"id": 3, "name": "phoenix_flame", "description": "Blazing layered flame-plume wing"},
    {"id": 4, "name": "ethereal_energy", "description": "Ethereal arcane sword-pinion wing"}
  ],
  "body_parts": [
    "head", "torso",
    "upper_arm_l", "upper_arm_r",
    "forearm_l", "forearm_r",
    "thigh_l", "thigh_r",
    "calf_boot_l", "calf_boot_r",
    "calf_bare_l", "calf_bare_r",
    "hand_l", "hand_r"
  ],
  "garment_parts": [
    "hair",
    "outfit_fabric", "outfit_metal",
    "cape", "cape_clasp", "crown",
    "gauntlet_l", "gauntlet_r",
    "athletic_shorts_pelvis", "athletic_shorts_thigh_l", "athletic_shorts_thigh_r", "athletic_top",
    "wing_l", "wing_r", "wings"
  ]
})";
}

Mesh buildNamedPart(
    const BodyParams& bp,
    const std::string& partName,
    int styleIdx,
    int poseFlag) {
  if (partName == "head") return buildHead(bp);
  if (partName == "torso") return buildTorso(bp);

  if (partName == "upper_arm_l" || partName == "upper_arm") return buildUpperArm(bp, +1);
  if (partName == "upper_arm_r") return buildUpperArm(bp, -1);

  if (partName == "forearm_l" || partName == "forearm_r" || partName == "forearm") return buildForearm(bp);

  if (partName == "thigh_l" || partName == "thigh") return buildThigh(bp, +1);
  if (partName == "thigh_r") return buildThigh(bp, -1);

  if (partName == "calf_boot" || partName == "calf_boot_l" || partName == "calf_boot_r") return buildCalfAndBoot(bp);
  if (partName == "calf_bare_l" || partName == "calf_bare") return buildBareCalfAndFoot(bp, +1);
  if (partName == "calf_bare_r") return buildBareCalfAndFoot(bp, -1);

  if (partName == "hand_l") return buildHand(bp, +1, poseFlag);
  if (partName == "hand_r") return buildHand(bp, -1, poseFlag);

  if (partName == "hair") {
    int s = std::clamp(styleIdx, 0, 7);
    return buildHair(bp, s);
  }

  if (partName == "outfit_fabric") {
    Mesh torso = buildTorso(bp);
    if (styleIdx == 6) {
      Mesh comb = buildAthleticShortsPelvis(bp, torso);
      if (bp.gender == 0) comb.append(buildAthleticTop(bp, torso));
      return comb;
    }
    int s = std::clamp(styleIdx, 0, 5);
    return buildOutfitFabric(bp, torso, s, nullptr);
  }

  if (partName == "outfit_metal") {
    if (styleIdx == 6) return Mesh{};
    Mesh torso = buildTorso(bp);
    int s = std::clamp(styleIdx, 0, 5);
    return buildOutfitMetal(bp, torso, s);
  }

  if (partName == "cape") {
    int s = std::clamp(styleIdx, 0, 5);
    return buildCape(bp, s);
  }
  if (partName == "cape_clasp") {
    int s = std::clamp(styleIdx, 0, 5);
    return buildCapeClasp(bp, s);
  }
  if (partName == "crown") {
    int s = std::clamp(styleIdx, 0, 5);
    return buildCrown(bp, s);
  }
  if (partName == "gauntlet" || partName == "gauntlet_l" || partName == "gauntlet_r") {
    int s = std::clamp(styleIdx, 0, 5);
    return buildArmGauntlet(bp, s);
  }

  if (partName == "athletic_shorts_pelvis") {
    Mesh torso = buildTorso(bp);
    return buildAthleticShortsPelvis(bp, torso);
  }
  if (partName == "athletic_shorts_thigh_l") {
    Mesh thigh = buildThigh(bp, +1);
    return buildAthleticShortsThigh(bp, thigh, +1);
  }
  if (partName == "athletic_shorts_thigh_r") {
    Mesh thigh = buildThigh(bp, -1);
    return buildAthleticShortsThigh(bp, thigh, -1);
  }
  if (partName == "athletic_top") {
    Mesh torso = buildTorso(bp);
    return buildAthleticTop(bp, torso);
  }

  if (partName == "wing_l" || partName == "wing") {
    int s = std::clamp(styleIdx, 0, 4);
    return buildWing(s);
  }
  if (partName == "wing_r") {
    int s = std::clamp(styleIdx, 0, 4);
    Mesh w = buildWing(s);
    w.mirrorX();
    return w;
  }
  if (partName == "wings") {
    int s = std::clamp(styleIdx, 0, 4);
    RigProfile r = computeRigProfile(bp);
    Mesh wl = buildWing(s);
    wl.translate({r.wingAnchorX, 0.0f, 0.0f});
    Mesh wr = buildWing(s);
    wr.mirrorX();
    wr.translate({-r.wingAnchorX, 0.0f, 0.0f});
    wl.append(wr);
    return wl;
  }

  throw std::invalid_argument("Unknown character part_name: '" + partName + "'");
}

} // namespace b2m::char_core
