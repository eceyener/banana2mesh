// banana2mesh.cpp — Deterministic C++20 2D-to-3D Asset Reconstructor
// Reconstructs a watertight, textured, normal-refined 3D mesh (.obj + .glb)
// directly from orthographic multi-view Albedo (RGBA) + optional Normal + Depth sheets.
//
// Zero neural 3D models. Pure geometry:
//   1. Exact 2D Euclidean Signed Distance Transform (Felzenszwalb-Huttenlocher) per view
//   2. Visual Hull SDF + Visual-Hull-Calibrated Multi-View Depth Carving (OpenMP)
//   3. Watertight Surface Nets Isosurface Extraction + Taubin Shrinkage-Free Smoothing
//   4. Occlusion-Aware Multi-View Albedo Projection, World-Space Normal Fusion & Micro-Relief
//   5. Binary glTF 2.0 (.glb) + Wavefront (.obj) Export

#define STB_IMAGE_IMPLEMENTATION
#include "third_party/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "third_party/stb_image_write.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

struct Vec3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
    Vec3() = default;
    Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
};

static inline float dot(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

static inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

static inline float length(const Vec3& a) {
    return std::sqrt(dot(a, a));
}

static inline Vec3 normalize(const Vec3& a) {
    float l = length(a);
    return (l > 1e-8f) ? (a * (1.0f / l)) : Vec3(0.0f, 1.0f, 0.0f);
}

static inline float smoothstep(float e0, float e1, float x) {
    float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Inigo Quilez C1 polynomial smooth-max (preserves Eikonal unit slope and eliminates SDF kinks/pinches)
static inline float smax(float a, float b, float k) {
    if (k <= 1e-7f) return std::max(a, b);
    float h = std::max(k - std::abs(a - b), 0.0f) / k;
    return std::max(a, b) + h * h * k * 0.25f;
}

static std::string toLower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

static std::vector<std::string> splitCsvLower(const std::string& csv) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= csv.size()) {
        size_t comma = csv.find(',', start);
        size_t end = (comma == std::string::npos) ? csv.size() : comma;
        while (start < end && std::isspace(static_cast<unsigned char>(csv[start]))) ++start;
        while (end > start && std::isspace(static_cast<unsigned char>(csv[end - 1]))) --end;
        if (end > start) {
            out.push_back(toLower(csv.substr(start, end - start)));
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

static bool isNonePath(const std::string& s) {
    return s.empty() || toLower(s) == "none";
}

static std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
                    out += buf;
                } else {
                    out.push_back(c);
                }
        }
    }
    return out;
}

struct ImageRGBA {
    int w = 0, h = 0;
    std::vector<uint8_t> data; // w * h * 4

    bool load(const std::string& path) {
        int ch = 0;
        uint8_t* ptr = stbi_load(path.c_str(), &w, &h, &ch, 4);
        if (!ptr) {
            std::cerr << "Failed to load image: " << path << "\n";
            return false;
        }
        data.assign(ptr, ptr + static_cast<size_t>(w) * h * 4);
        stbi_image_free(ptr);
        return true;
    }

    ImageRGBA crop(int x0, int y0, int cw, int ch) const {
        ImageRGBA out;
        out.w = cw;
        out.h = ch;
        out.data.resize(static_cast<size_t>(cw) * ch * 4);
        for (int y = 0; y < ch; ++y) {
            const uint8_t* src = &data[(static_cast<size_t>(y0 + y) * w + x0) * 4];
            uint8_t* dst = &out.data[static_cast<size_t>(y) * cw * 4];
            std::memcpy(dst, src, static_cast<size_t>(cw) * 4);
        }
        return out;
    }

    Vec3 sampleRGBBilinear(float u, float v) const {
        u = std::clamp(u, 0.0f, static_cast<float>(w - 1));
        v = std::clamp(v, 0.0f, static_cast<float>(h - 1));
        int x0 = static_cast<int>(std::floor(u));
        int y0 = static_cast<int>(std::floor(v));
        int x1 = std::min(x0 + 1, w - 1);
        int y1 = std::min(y0 + 1, h - 1);
        float fx = u - x0;
        float fy = v - y0;
        auto get = [&](int x, int y) -> Vec3 {
            size_t idx = (static_cast<size_t>(y) * w + x) * 4;
            return {data[idx] / 255.0f, data[idx + 1] / 255.0f, data[idx + 2] / 255.0f};
        };
        Vec3 c00 = get(x0, y0), c10 = get(x1, y0), c01 = get(x0, y1), c11 = get(x1, y1);
        Vec3 c0 = c00 * (1.0f - fx) + c10 * fx;
        Vec3 c1 = c01 * (1.0f - fx) + c11 * fx;
        return c0 * (1.0f - fy) + c1 * fy;
    }
};

// 1D Squared Euclidean Distance Transform (Felzenszwalb & Huttenlocher 2012)
static void edt1d(const std::vector<float>& f, std::vector<float>& d, int n) {
    std::vector<int> v(n);
    std::vector<float> z(n + 1);
    int k = 0;
    v[0] = 0;
    z[0] = -std::numeric_limits<float>::infinity();
    z[1] = std::numeric_limits<float>::infinity();
    for (int q = 1; q < n; ++q) {
        float s;
        while (true) {
            int r = v[k];
            s = ((f[q] + float(q * q)) - (f[r] + float(r * r))) / (2.0f * float(q - r));
            if (s <= z[k]) {
                --k;
            } else {
                break;
            }
        }
        ++k;
        v[k] = q;
        z[k] = s;
        z[k + 1] = std::numeric_limits<float>::infinity();
    }
    k = 0;
    for (int q = 0; q < n; ++q) {
        while (z[k + 1] < float(q)) ++k;
        float diff = float(q - v[k]);
        d[q] = diff * diff + f[v[k]];
    }
}

static std::vector<float> compute2DEDT(const std::vector<uint8_t>& mask, int w, int h, uint8_t targetVal) {
    const float INF = 1e12f;
    std::vector<float> grid(static_cast<size_t>(w) * h);
    for (size_t i = 0; i < grid.size(); ++i) {
        grid[i] = (mask[i] == targetVal) ? 0.0f : INF;
    }
    std::vector<float> f(std::max(w, h)), d(std::max(w, h));
    // Columns
    for (int x = 0; x < w; ++x) {
        for (int y = 0; y < h; ++y) f[y] = grid[static_cast<size_t>(y) * w + x];
        edt1d(f, d, h);
        for (int y = 0; y < h; ++y) grid[static_cast<size_t>(y) * w + x] = d[y];
    }
    // Rows
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) f[x] = grid[static_cast<size_t>(y) * w + x];
        edt1d(f, d, w);
        for (int x = 0; x < w; ++x) grid[static_cast<size_t>(y) * w + x] = std::sqrt(d[x]);
    }
    return grid;
}

static void computeAlphaBBox(const ImageRGBA& img, int& x0, int& y0, int& x1, int& y1) {
    int w = img.w, h = img.h;
    x0 = w; y0 = h; x1 = 0; y1 = 0;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            uint8_t a = img.data[(static_cast<size_t>(y) * w + x) * 4 + 3];
            if (a > 128) {
                x0 = std::min(x0, x); y0 = std::min(y0, y);
                x1 = std::max(x1, x); y1 = std::max(y1, y);
            }
        }
    }
    if (x1 < x0 || y1 < y0) {
        x0 = 0; y0 = 0; x1 = std::max(0, w - 1); y1 = std::max(0, h - 1);
    }
}

struct OrthoView {
    std::string name;
    bool skipped = false;
    ImageRGBA albedo;
    ImageRGBA normalImg;
    ImageRGBA depthImg;
    std::vector<uint8_t> mask;     // 1 = inside, 0 = outside
    std::vector<float> sdfPx;      // negative inside, positive outside (in pixels)
    std::vector<float> depth01;         // [0,1] raw/stretched depth (1=near, 0=far)
    std::vector<float> depthMax01;      // wide local-max dilated depth (rad=2..3) for texture gate & one-sided edge safety
    std::vector<float> depthCarveMax01; // tight local-max dilated depth (rad=1) for two-sided inter-finger canyons
    std::vector<float> depthCanyon01;   // two-sided depth valley depth: min(leftPeak, rightPeak) - dTight (>0 ONLY between two ridges!)

    // Bounding box in quadrant pixel coords
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    float cx = 0.0f, cy = 0.0f;
    // Per-view orthographic zoom factor relative to global pxPerWorld (1.0 = native 1:1; >1.32 = zoomed closeup view)
    float viewScale = 1.0f;
    // Sub-pixel 2D seam alignment offsets applied strictly during texture/normal sampling
    float texOffU = 0.0f, texOffV = 0.0f;

    // Right-handed orthographic camera basis in world space:
    //   right:  +u (image right)
    //   up:     -v (image up)
    //   toward: direction toward camera (higher depth = larger dot(p, toward))
    Vec3 right, up, toward;

    // Affine + monotone PAVA isotonic depth calibration: world_z = evalDepthZ(depth01)
    static constexpr int DEPTH_LUT_N = 33;
    float depthLUT[DEPTH_LUT_N] = {};
    bool hasDepthLUT = false;
    float depthScale = 0.0f;
    float depthBias = 0.0f;
    bool hasDepth = false;
    bool hasNormal = false;

    // Rasterized mesh Z-buffer for visibility during texture/normal projection
    std::vector<float> meshZBuf;

    void buildMaskAndSDF() {
        int w = albedo.w, h = albedo.h;
        mask.assign(static_cast<size_t>(w) * h, 0);
        x0 = w; y0 = h; x1 = 0; y1 = 0;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                uint8_t a = albedo.data[(static_cast<size_t>(y) * w + x) * 4 + 3];
                if (a > 128) {
                    mask[static_cast<size_t>(y) * w + x] = 1;
                    x0 = std::min(x0, x); y0 = std::min(y0, y);
                    x1 = std::max(x1, x); y1 = std::max(y1, y);
                }
            }
        }
        if (x1 < x0 || y1 < y0) {
            x0 = 0; y0 = 0; x1 = w - 1; y1 = h - 1;
        }
        cx = 0.5f * (x0 + x1);
        cy = 0.5f * (y0 + y1);

        auto distToInside = compute2DEDT(mask, w, h, 1);
        auto distToOutside = compute2DEDT(mask, w, h, 0);
        sdfPx.resize(static_cast<size_t>(w) * h);
        for (size_t i = 0; i < sdfPx.size(); ++i) {
            sdfPx[i] = mask[i] ? -distToOutside[i] : distToInside[i];
        }

        // Edge-bleed foreground RGB outward across the anti-aliased rim and transparent background
        // (alpha/mask/sdfPx remain untouched) so bilinear filtering and fallback crown projection
        // never sample transparent black (0,0,0) seams.
        {
            const int maxBleed = 24;
            // Scale rim inset with tile resolution (3px at 1K -> 5.2px at 4K) so dark 2D anime ink outlines
            // and warm rim AO halos along chin, inner legs, fingers, and shoulders are cleanly replaced by interior color.
            const float rimInset = std::clamp(float(std::max(w, h)) / 380.0f, 3.0f, 4.4f);
            const int nearRad = static_cast<int>(std::ceil(rimInset)) + 1;
            std::vector<int16_t> dist(static_cast<size_t>(w) * h, -1);
            std::vector<int> q;
            q.reserve(static_cast<size_t>(w) * h / 4);
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    size_t idx = static_cast<size_t>(y) * w + x;
                    if (mask[idx] && sdfPx[idx] <= -rimInset) {
                        dist[idx] = 0;
                        q.push_back(static_cast<int>(idx));
                    }
                }
            }
            // Keep thin foreground features (e.g. sword tips, hair strands, fingertips) as seeds if no interior pixel is nearby
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    size_t idx = static_cast<size_t>(y) * w + x;
                    if (!mask[idx] || dist[idx] == 0) continue;
                    bool nearInterior = false;
                    for (int dy = -nearRad; dy <= nearRad && !nearInterior; ++dy) {
                        int ny = y + dy;
                        if (ny < 0 || ny >= h) continue;
                        for (int dx = -nearRad; dx <= nearRad; ++dx) {
                            int nx = x + dx;
                            if (nx < 0 || nx >= w) continue;
                            if (dist[static_cast<size_t>(ny) * w + nx] == 0) {
                                nearInterior = true;
                                break;
                            }
                        }
                    }
                    if (!nearInterior) {
                        dist[idx] = 0;
                        q.push_back(static_cast<int>(idx));
                    }
                }
            }
            const int dx4[4] = {-1, 1, 0, 0};
            const int dy4[4] = {0, 0, -1, 1};
            for (size_t head = 0; head < q.size(); ++head) {
                int cur = q[head];
                int16_t d = dist[cur];
                if (d >= maxBleed) continue;
                int cxp = cur % w;
                int cyp = cur / w;
                uint8_t cr = albedo.data[static_cast<size_t>(cur) * 4 + 0];
                uint8_t cg = albedo.data[static_cast<size_t>(cur) * 4 + 1];
                uint8_t cb = albedo.data[static_cast<size_t>(cur) * 4 + 2];
                for (int k = 0; k < 4; ++k) {
                    int nx = cxp + dx4[k];
                    int ny = cyp + dy4[k];
                    if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                    size_t nidx = static_cast<size_t>(ny) * w + nx;
                    if (dist[nidx] >= 0) continue;
                    dist[nidx] = static_cast<int16_t>(d + 1);
                    albedo.data[nidx * 4 + 0] = cr;
                    albedo.data[nidx * 4 + 1] = cg;
                    albedo.data[nidx * 4 + 2] = cb;
                    q.push_back(static_cast<int>(nidx));
                }
            }
        }

        hasNormal = (normalImg.w > 0 && normalImg.h > 0);

        if (depthImg.w > 0 && depthImg.h > 0) {
            hasDepth = true;
            depth01.resize(static_cast<size_t>(depthImg.w) * depthImg.h);
            for (size_t i = 0; i < depth01.size(); ++i) {
                float r = depthImg.data[i * 4 + 0];
                float g = depthImg.data[i * 4 + 1];
                float b = depthImg.data[i * 4 + 2];
                depth01[i] = (r + g + b) / (3.0f * 255.0f);
            }
        }
    }

    inline float effectivePxPerWorld(float pxPerWorld) const {
        return pxPerWorld * viewScale;
    }

    inline void project(const Vec3& p, float pxPerWorld, float& u, float& v, float& z) const {
        const float s = pxPerWorld * viewScale;
        u = cx + dot(p, right) * s;
        v = cy - dot(p, up) * s;
        z = dot(p, toward);
    }

    float sampleSDFPx(float u, float v) const {
        int w = albedo.w, h = albedo.h;
        if (u < 0.0f || u >= float(w - 1) || v < 0.0f || v >= float(h - 1)) {
            float dx = std::max({0.0f, -u, u - float(w - 1)});
            float dy = std::max({0.0f, -v, v - float(h - 1)});
            return std::sqrt(dx * dx + dy * dy) + 1.0f;
        }
        int ix = static_cast<int>(u);
        int iy = static_cast<int>(v);
        float fx = u - ix, fy = v - iy;
        size_t i00 = static_cast<size_t>(iy) * w + ix;
        float s0 = sdfPx[i00] * (1.0f - fx) + sdfPx[i00 + 1] * fx;
        float s1 = sdfPx[i00 + w] * (1.0f - fx) + sdfPx[i00 + w + 1] * fx;
        return s0 * (1.0f - fy) + s1 * fy;
    }

    void bilateralFilterDepth(int radius = 4, float sigmaRange = 0.075f) {
        if (!hasDepth || depth01.empty()) return;
        int w = depthImg.w, h = depthImg.h;
        std::vector<float> tmp(static_cast<size_t>(w) * h, 0.0f);
        std::vector<float> out(static_cast<size_t>(w) * h, 0.0f);
        const float inv2Sr2 = 0.5f / std::max(1e-5f, sigmaRange * sigmaRange);
        const float inv2Ss2 = 0.5f / std::max(1.0f, float(radius * radius) * 0.35f);

        // Separable edge-preserving bilateral filter removes 8-bit quantization stairsteps without blurring occlusion jumps
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                float c = depth01[static_cast<size_t>(y) * w + x];
                if (c <= 1e-4f) { tmp[static_cast<size_t>(y) * w + x] = 0.0f; continue; }
                float acc = 0.0f, wSum = 0.0f;
                int x0 = std::max(0, x - radius), x1 = std::min(w - 1, x + radius);
                for (int xx = x0; xx <= x1; ++xx) {
                    float v = depth01[static_cast<size_t>(y) * w + xx];
                    if (v <= 1e-4f) continue;
                    float ds = float(xx - x);
                    float dr = v - c;
                    float wt = std::exp(-ds * ds * inv2Ss2 - dr * dr * inv2Sr2);
                    acc += v * wt;
                    wSum += wt;
                }
                tmp[static_cast<size_t>(y) * w + x] = (wSum > 1e-6f) ? (acc / wSum) : c;
            }
        }
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                float c = tmp[static_cast<size_t>(y) * w + x];
                if (c <= 1e-4f) { out[static_cast<size_t>(y) * w + x] = 0.0f; continue; }
                float acc = 0.0f, wSum = 0.0f;
                int y0 = std::max(0, y - radius), y1 = std::min(h - 1, y + radius);
                for (int yy = y0; yy <= y1; ++yy) {
                    float v = tmp[static_cast<size_t>(yy) * w + x];
                    if (v <= 1e-4f) continue;
                    float ds = float(yy - y);
                    float dr = v - c;
                    float wt = std::exp(-ds * ds * inv2Ss2 - dr * dr * inv2Sr2);
                    acc += v * wt;
                    wSum += wt;
                }
                out[static_cast<size_t>(y) * w + x] = (wSum > 1e-6f) ? (acc / wSum) : c;
            }
        }
        depth01.swap(out);
    }

    static void buildDilatedMax(const std::vector<float>& src, int w, int h, int radius, std::vector<float>& dst) {
        std::vector<float> tmp(static_cast<size_t>(w) * h, 0.0f);
        dst.assign(static_cast<size_t>(w) * h, 0.0f);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                float mx = 0.0f;
                int x0 = std::max(0, x - radius), x1 = std::min(w - 1, x + radius);
                for (int xx = x0; xx <= x1; ++xx) {
                    mx = std::max(mx, src[static_cast<size_t>(y) * w + xx]);
                }
                tmp[static_cast<size_t>(y) * w + x] = mx;
            }
        }
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                float mx = 0.0f;
                int y0 = std::max(0, y - radius), y1 = std::min(h - 1, y + radius);
                for (int yy = y0; yy <= y1; ++yy) {
                    mx = std::max(mx, tmp[static_cast<size_t>(yy) * w + x]);
                }
                dst[static_cast<size_t>(y) * w + x] = mx;
            }
        }
    }

    void buildDepthMax(int radius = 3, int carveRadius = 1) {
        if (!hasDepth || depth01.empty()) return;
        int w = depthImg.w, h = depthImg.h;
        buildDilatedMax(depth01, w, h, radius, depthMax01);
        buildDilatedMax(depth01, w, h, carveRadius, depthCarveMax01);

        // Two-Sided Canyon Invariant: compute valley depth = max(valleyX, valleyY) where
        // valleyX = min(max_{k in [2..10]} d(x-k,y), max_{k in [2..10]} d(x+k,y)) - depthCarveMax01(x,y).
        // Provably 0 on all one-sided silhouette/limb cliffs (biceps, chest, shins, forehead),
        // and strongly positive (~0.20-0.30) ONLY inside narrow two-sided canyons (inter-finger gaps)!
        depthCanyon01.assign(static_cast<size_t>(w) * h, 0.0f);
        const int rLo = 2, rHi = 10;
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static)
        #endif
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                size_t idx = static_cast<size_t>(y) * w + x;
                float dT = depthCarveMax01[idx];
                float lMax = 0.0f, rMax = 0.0f;
                for (int k = rLo; k <= rHi; ++k) {
                    if (x - k >= 0) lMax = std::max(lMax, depth01[static_cast<size_t>(y) * w + (x - k)]);
                    if (x + k < w)  rMax = std::max(rMax, depth01[static_cast<size_t>(y) * w + (x + k)]);
                }
                float vx = std::min(lMax, rMax) - dT;
                float uMax = 0.0f, dMax = 0.0f;
                for (int k = rLo; k <= rHi; ++k) {
                    if (y - k >= 0) uMax = std::max(uMax, depth01[static_cast<size_t>(y - k) * w + x]);
                    if (y + k < h)  dMax = std::max(dMax, depth01[static_cast<size_t>(y + k) * w + x]);
                }
                float vy = std::min(uMax, dMax) - dT;
                depthCanyon01[idx] = std::max(0.0f, std::max(vx, vy));
            }
        }
    }

    float sampleDepthField01(const std::vector<float>& field, float u, float v) const {
        if (field.empty()) return sampleDepth01(u, v);
        int w = depthImg.w, h = depthImg.h;
        if (w != albedo.w || h != albedo.h) {
            u = u * (float(w - 1) / std::max(1.0f, float(albedo.w - 1)));
            v = v * (float(h - 1) / std::max(1.0f, float(albedo.h - 1)));
        }
        u = std::clamp(u, 0.0f, float(w - 1));
        v = std::clamp(v, 0.0f, float(h - 1));
        int ix = static_cast<int>(u);
        int iy = static_cast<int>(v);
        int ix1 = std::min(ix + 1, w - 1);
        int iy1 = std::min(iy + 1, h - 1);
        float fx = u - ix, fy = v - iy;
        float d00 = field[static_cast<size_t>(iy) * w + ix];
        float d10 = field[static_cast<size_t>(iy) * w + ix1];
        float d01 = field[static_cast<size_t>(iy1) * w + ix];
        float d11 = field[static_cast<size_t>(iy1) * w + ix1];
        return (d00 * (1.0f - fx) + d10 * fx) * (1.0f - fy) + (d01 * (1.0f - fx) + d11 * fx) * fy;
    }

    float sampleDepthMax01(float u, float v) const {
        return sampleDepthField01(depthMax01, u, v);
    }

    float sampleDepthCarveMax01(float u, float v) const {
        return sampleDepthField01(depthCarveMax01, u, v);
    }

    float sampleDepthCanyon01(float u, float v) const {
        return depthCanyon01.empty() ? 0.0f : sampleDepthField01(depthCanyon01, u, v);
    }

    float sampleDepth01(float u, float v) const {
        int w = depthImg.w, h = depthImg.h;
        if (w != albedo.w || h != albedo.h) {
            u = u * (float(w - 1) / std::max(1.0f, float(albedo.w - 1)));
            v = v * (float(h - 1) / std::max(1.0f, float(albedo.h - 1)));
        }
        u = std::clamp(u, 0.0f, float(w - 1));
        v = std::clamp(v, 0.0f, float(h - 1));
        int ix = static_cast<int>(u);
        int iy = static_cast<int>(v);
        int ix1 = std::min(ix + 1, w - 1);
        int iy1 = std::min(iy + 1, h - 1);
        float fx = u - ix, fy = v - iy;
        float d00 = depth01[static_cast<size_t>(iy) * w + ix];
        float d10 = depth01[static_cast<size_t>(iy) * w + ix1];
        float d01 = depth01[static_cast<size_t>(iy1) * w + ix];
        float d11 = depth01[static_cast<size_t>(iy1) * w + ix1];
        return (d00 * (1.0f - fx) + d10 * fx) * (1.0f - fy) + (d01 * (1.0f - fx) + d11 * fx) * fy;
    }

    Vec3 sampleWorldNormal(float u, float v) const {
        if (normalImg.w != albedo.w || normalImg.h != albedo.h) {
            u = u * (float(normalImg.w - 1) / std::max(1.0f, float(albedo.w - 1)));
            v = v * (float(normalImg.h - 1) / std::max(1.0f, float(albedo.h - 1)));
        }
        Vec3 rgb = normalImg.sampleRGBBilinear(u, v);
        // OpenGL camera-space normal: (+u right, +v_up up, +w toward camera)
        Vec3 nc(rgb.x * 2.0f - 1.0f, rgb.y * 2.0f - 1.0f, std::max(0.05f, rgb.z * 2.0f - 1.0f));
        nc = normalize(nc);
        return normalize(right * nc.x + up * nc.y + toward * nc.z);
    }

    float evalDepthZ(float d01) const {
        if (hasDepthLUT) {
            float t = std::clamp(d01, 0.0f, 1.0f) * float(DEPTH_LUT_N - 1);
            int i0 = std::min(static_cast<int>(t), DEPTH_LUT_N - 2);
            float f = t - float(i0);
            return depthLUT[i0] * (1.0f - f) + depthLUT[i0 + 1] * f;
        }
        return depthScale * d01 + depthBias;
    }

    // Scale-invariant, saturation-aware two-sided depth-layer visibility gate in [0, 1].
    // Uses dilated-max depth on the back-side check so dark 2D outlines of occluding foreground limbs
    // (e.g. five-finger outlines over the hip or forearm over waist) never bleed onto the surface behind,
    // while exempting thin forward protrusions clamped near the P95 depth ceiling (d01 -> 1.0).
    float evalDepthLayerGate(float u, float v, float z) const {
        if (depthScale <= 0.0f) return 1.0f;
        float d01 = sampleDepth01(u, v);
        float zPred = evalDepthZ(d01);
        float zPredBack = evalDepthZ(sampleDepthMax01(u, v));
        float tol = hasDepthLUT
            ? std::clamp(0.18f * depthScale, 0.058f, 0.22f)
            : std::max(0.095f, 0.30f * depthScale);
        float effGap = 0.0f;
        // Only apply dilated-max back-side rejection across genuine *interior* occlusion cliffs
        // (e.g. fingers over hip, forearm over waist where d2d <= -7px), never at an object's own outer silhouette rim!
        float backRef = (sampleSDFPx(u, v) <= -7.0f && zPredBack - zPred > 0.065f) ? zPredBack : zPred;
        if (z < backRef) {
            effGap = backRef - z;
        }
        if (z > zPred) {
            float clampEx = 1.0f - smoothstep(0.92f, 0.985f, d01);
            effGap = std::max(effGap, (z - zPred) * clampEx);
        }
        if (effGap >= tol) return 0.0f;
        return smoothstep(tol, tol * 0.42f, effGap);
    }
};

struct Vec2 {
    float x = 0.0f, y = 0.0f;
};

struct Vec4 {
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 1.0f;
};

struct Mesh {
    std::vector<Vec3> pos;
    std::vector<Vec3> nrm;
    std::vector<Vec3> col;
    std::vector<Vec2> uv;
    std::vector<Vec4> tan;
    std::vector<uint32_t> idx; // 3 per triangle
};

struct BakedAtlas {
    int size = 0;
    std::vector<uint8_t> albedoPng;
    std::vector<uint8_t> normalPng;
    bool valid() const { return size > 0 && !albedoPng.empty(); }
};

static std::vector<std::vector<uint32_t>> buildVertexAdjacency(const Mesh& m) {
    size_t nv = m.pos.size();
    std::vector<std::vector<uint32_t>> adj(nv);
    for (size_t t = 0; t + 2 < m.idx.size(); t += 3) {
        uint32_t a = m.idx[t], b = m.idx[t + 1], c = m.idx[t + 2];
        adj[a].push_back(b); adj[a].push_back(c);
        adj[b].push_back(a); adj[b].push_back(c);
        adj[c].push_back(a); adj[c].push_back(b);
    }
    for (auto& nbrs : adj) {
        std::sort(nbrs.begin(), nbrs.end());
        nbrs.erase(std::unique(nbrs.begin(), nbrs.end()), nbrs.end());
    }
    return adj;
}

static void computeVertexNormals(Mesh& m) {
    m.nrm.assign(m.pos.size(), Vec3(0, 0, 0));
    for (size_t t = 0; t + 2 < m.idx.size(); t += 3) {
        uint32_t i0 = m.idx[t], i1 = m.idx[t + 1], i2 = m.idx[t + 2];
        Vec3 fn = cross(m.pos[i1] - m.pos[i0], m.pos[i2] - m.pos[i0]);
        m.nrm[i0] += fn;
        m.nrm[i1] += fn;
        m.nrm[i2] += fn;
    }
    for (auto& n : m.nrm) n = normalize(n);
}

// Edge-preserving Bilateral Taubin Fairing:
// Smooths voxel staircasing across coplanar/smooth regions while preserving sharp creases
// (blade edges, visor beaks, octagonal base rims) via normal-similarity bilateral weights.
static void bilateralTaubinSmooth(Mesh& m, int iterations, float lambda = 0.45f, float mu = -0.47f, float sigmaN = 0.38f) {
    if (iterations <= 0 || m.pos.empty()) return;
    size_t nv = m.pos.size();
    auto adj = buildVertexAdjacency(m);
    std::vector<Vec3> tmp(nv);
    const float invSig2 = 1.0f / std::max(1e-5f, sigmaN * sigmaN);

    auto step = [&](float factor, const std::vector<Vec3>& nrms) {
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static)
        #endif
        for (int64_t i = 0; i < static_cast<int64_t>(nv); ++i) {
            size_t idx = static_cast<size_t>(i);
            const auto& nbrs = adj[idx];
            if (nbrs.empty()) {
                tmp[idx] = m.pos[idx];
                continue;
            }
            const Vec3& pi = m.pos[idx];
            const Vec3& ni = nrms[idx];
            Vec3 weightedSum(0, 0, 0);
            float wSum = 0.0f;
            float minDot = 1.0f;
            for (uint32_t j : nbrs) {
                float d = std::max(0.0f, dot(ni, nrms[j]));
                if (d < minDot) minDot = d;
                // Bilateral normal weight: -> 1 on smooth surfaces, -> 0 across sharp creases
                float w = std::exp(-(1.0f - d) * invSig2);
                weightedSum += m.pos[j] * w;
                wSum += w;
            }
            if (wSum <= 1e-6f) {
                tmp[idx] = pi;
                continue;
            }
            Vec3 disp = (weightedSum * (1.0f / wSum) - pi) * factor;
            // Only lock genuine hard-surface creases (dihedral > ~63 deg, minDot < 0.45)
            // so 15-35 deg voxel/depth stairsteps on organic anatomy smooth cleanly
            if (minDot < 0.45f) {
                float creaseKeep = std::clamp((0.45f - minDot) / 0.35f, 0.0f, 1.0f);
                Vec3 nComp = ni * dot(disp, ni);
                disp = disp - nComp * (0.75f * creaseKeep);
            }
            tmp[idx] = pi + disp;
        }
        m.pos.swap(tmp);
    };

    for (int it = 0; it < iterations; ++it) {
        computeVertexNormals(m);
        std::vector<Vec3> nrms = m.nrm;
        step(lambda, nrms);
        step(mu, nrms);
    }
}

// Frequency-Decomposed, Edge-Aware Screened-Poisson Micro-Relief:
// 1. Computes tangential normal deviation dN = fusedN - geoN.
// 2. Separates low-frequency global tilt bias from high-frequency micro-detail (dN_high = dN - beta * L_bilat(dN)).
// 3. Integrates dN_high with bilateral edge weights (preserving sharp creases in normal map) into a
//    local height field and displaces safely along geoN bounded by local edge length.
static void applyFrequencyMicroRelief(
    Mesh& m,
    const std::vector<Vec3>& geoN,
    const std::vector<Vec3>& fusedN,
    float maxRelief,
    float sigmaEdge = 0.35f
) {
    if (maxRelief <= 1e-7f || m.pos.empty()) return;
    size_t nv = m.pos.size();
    auto adj = buildVertexAdjacency(m);
    const float invSig2 = 1.0f / std::max(1e-5f, sigmaEdge * sigmaEdge);

    std::vector<Vec3> deltaN(nv);
    std::vector<float> avgEdgeLen(nv, 0.0f);

    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (int64_t i = 0; i < static_cast<int64_t>(nv); ++i) {
        size_t idx = static_cast<size_t>(i);
        Vec3 d = fusedN[idx] - geoN[idx];
        d = d - geoN[idx] * dot(d, geoN[idx]); // tangent-plane projection
        deltaN[idx] = d;

        const auto& nbrs = adj[idx];
        if (!nbrs.empty()) {
            float sumL = 0.0f;
            for (uint32_t j : nbrs) sumL += length(m.pos[j] - m.pos[idx]);
            avgEdgeLen[idx] = sumL / float(nbrs.size());
        }
    }

    // Spectral low-pass pass (4 bilateral graph-smoothing iterations) to isolate low-freq tilt bias
    std::vector<Vec3> lowN = deltaN;
    std::vector<Vec3> lowNext(nv);
    for (int lp = 0; lp < 4; ++lp) {
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static)
        #endif
        for (int64_t i = 0; i < static_cast<int64_t>(nv); ++i) {
            size_t idx = static_cast<size_t>(i);
            const auto& nbrs = adj[idx];
            if (nbrs.empty()) { lowNext[idx] = lowN[idx]; continue; }
            Vec3 acc = lowN[idx];
            float wSum = 1.0f;
            const Vec3& fni = fusedN[idx];
            for (uint32_t j : nbrs) {
                float align = std::max(0.0f, dot(fni, fusedN[j]));
                float w = std::exp(-(1.0f - align) * invSig2);
                acc += lowN[j] * w;
                wSum += w;
            }
            lowNext[idx] = acc * (1.0f / wSum);
        }
        lowN.swap(lowNext);
    }

    // High-pass micro-detail frequency band (suppresses low-freq drift while keeping crisp grooves/rivets/bevels)
    std::vector<Vec3> highN(nv);
    const float betaLow = 0.65f;
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (int64_t i = 0; i < static_cast<int64_t>(nv); ++i) {
        size_t idx = static_cast<size_t>(i);
        highN[idx] = deltaN[idx] - lowN[idx] * betaLow;
    }

    // 8 edge-aware bilateral Screened-Poisson Jacobi iterations (lambda_s = 0.20)
    std::vector<float> h(nv, 0.0f);
    std::vector<float> hNext(nv, 0.0f);
    const float screenLambda = 0.20f;

    for (int iter = 0; iter < 8; ++iter) {
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static)
        #endif
        for (int64_t i = 0; i < static_cast<int64_t>(nv); ++i) {
            size_t idx = static_cast<size_t>(i);
            const auto& nbrs = adj[idx];
            if (nbrs.empty()) { hNext[idx] = 0.0f; continue; }
            float acc = 0.0f;
            float wSum = 0.0f;
            const Vec3& pi = m.pos[idx];
            const Vec3& hni = highN[idx];
            const Vec3& fni = fusedN[idx];
            for (uint32_t j : nbrs) {
                float align = std::max(0.0f, dot(fni, fusedN[j]));
                float w = std::exp(-(1.0f - align) * invSig2);
                Vec3 e = m.pos[j] - pi;
                Vec3 dnAvg = (hni + highN[j]) * 0.5f;
                acc += w * (h[j] + dot(dnAvg, e));
                wSum += w;
            }
            if (wSum > 1e-6f) {
                hNext[idx] = acc / (wSum + screenLambda * wSum);
            } else {
                hNext[idx] = 0.0f;
            }
        }
        h.swap(hNext);
    }

    // Displace safely along geometric normal (bounded by both maxRelief and 0.32 * avgEdgeLen)
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (int64_t i = 0; i < static_cast<int64_t>(nv); ++i) {
        size_t idx = static_cast<size_t>(i);
        float safeLimit = std::min(maxRelief, 0.32f * avgEdgeLen[idx]);
        if (safeLimit > 1e-7f) {
            float disp = std::tanh(h[idx] / maxRelief) * maxRelief;
            disp = std::clamp(disp, -safeLimit, safeLimit);
            m.pos[idx] += geoN[idx] * disp;
        }
    }
}

static void rasterizeViewZBuffer(OrthoView& view, const Mesh& mesh, float pxPerWorld);

    // Tight-BBox Cubic Isotropic Voxel Grid Specification (exact cubic voxels dx=dy=dz=h over tight object AABB)
    struct VoxelGridSpec {
        int nx = 0, ny = 0, nz = 0;
        Vec3 origin = {-1.0f, -1.0f, -1.0f};
        float h = 0.01f;
        float invH = 100.0f;

        size_t total() const { return static_cast<size_t>(nx) * ny * nz; }
        size_t idx(int x, int y, int z) const { return (static_cast<size_t>(z) * ny + y) * nx + x; }
        float coordX(int i) const { return origin.x + float(i) * h; }
        float coordY(int i) const { return origin.y + float(i) * h; }
        float coordZ(int i) const { return origin.z + float(i) * h; }
        bool contains(const Vec3& p) const {
            return p.x >= origin.x && p.x <= origin.x + float(nx - 1) * h &&
                   p.y >= origin.y && p.y <= origin.y + float(ny - 1) * h &&
                   p.z >= origin.z && p.z <= origin.z + float(nz - 1) * h;
        }
    };

    // Optional Base-Constrained 3D Alignment & Non-Penetration Renormalization (for modular hair/outfit over base)
    static float sampleGrid3D(const std::vector<float>& grid, const VoxelGridSpec& gs, const Vec3& p) {
        float fx = std::clamp((p.x - gs.origin.x) * gs.invH, 0.0f, float(gs.nx - 1.001f));
        float fy = std::clamp((p.y - gs.origin.y) * gs.invH, 0.0f, float(gs.ny - 1.001f));
        float fz = std::clamp((p.z - gs.origin.z) * gs.invH, 0.0f, float(gs.nz - 1.001f));
        int x0 = int(fx), y0 = int(fy), z0 = int(fz);
        int x1 = std::min(x0 + 1, gs.nx - 1), y1 = std::min(y0 + 1, gs.ny - 1), z1 = std::min(z0 + 1, gs.nz - 1);
        float tx = fx - x0, ty = fy - y0, tz = fz - z0;
        auto at = [&](int x, int y, int z) -> float { return grid[gs.idx(x, y, z)]; };
        float c00 = at(x0,y0,z0)*(1-tx) + at(x1,y0,z0)*tx;
        float c10 = at(x0,y1,z0)*(1-tx) + at(x1,y1,z0)*tx;
        float c01 = at(x0,y0,z1)*(1-tx) + at(x1,y0,z1)*tx;
        float c11 = at(x0,y1,z1)*(1-tx) + at(x1,y1,z1)*tx;
        float c0 = c00*(1-ty) + c10*ty;
        float c1 = c01*(1-ty) + c11*ty;
        return c0*(1-tz) + c1*tz;
    }

    static Vec3 gradGrid3D(const std::vector<float>& grid, const VoxelGridSpec& gs, const Vec3& p) {
        float h = gs.h;
        float gx = sampleGrid3D(grid, gs, {p.x + h, p.y, p.z}) - sampleGrid3D(grid, gs, {p.x - h, p.y, p.z});
        float gy = sampleGrid3D(grid, gs, {p.x, p.y + h, p.z}) - sampleGrid3D(grid, gs, {p.x, p.y - h, p.z});
        float gz = sampleGrid3D(grid, gs, {p.x, p.y, p.z + h}) - sampleGrid3D(grid, gs, {p.x, p.y, p.z - h});
        return normalize(Vec3(gx, gy, gz));
    }

    static void renormalizeAgainstBaseSDF(
        Mesh& m,
        const std::vector<float>& baseSdf,
        const VoxelGridSpec& gs,
        float minClearance,
        bool allowGlobalShift,
        std::ostream& log
    ) {
        if (baseSdf.empty() || m.pos.empty()) return;
        computeVertexNormals(m);
        const size_t nv = m.pos.size();

        // 1) Optional global sub-pixel contact recentering (balances asymmetric +Z/-Z or +X/-X registration drift)
        if (allowGlobalShift) {
            double sx = 0.0, sy = 0.0, sz = 0.0;
            size_t cnt = 0;
            for (size_t i = 0; i < nv; ++i) {
                float d = sampleGrid3D(baseSdf, gs, m.pos[i]);
                if (d > -0.014f && d < minClearance) {
                    Vec3 g = gradGrid3D(baseSdf, gs, m.pos[i]);
                    if (dot(m.nrm[i], g) > 0.25f) {
                        float push = minClearance - d;
                        sx += g.x * push; sy += g.y * push; sz += g.z * push;
                        ++cnt;
                    }
                }
            }
            if (cnt >= 40) {
                Vec3 shift(float(sx / double(cnt)) * 0.5f, float(sy / double(cnt)) * 0.25f, float(sz / double(cnt)) * 0.5f);
                float sl = length(shift);
                if (sl > 0.014f) shift = shift * (0.014f / sl);
                if (sl > 1e-4f) {
                    for (auto& p : m.pos) p += shift;
                    log << "  Base renormalization shift: (" << shift.x << ", " << shift.y << ", " << shift.z
                        << ") from " << cnt << " contact verts\n";
                }
            }
        }

        // 2) Local exterior non-penetration clearance push-out (only genuine thin-surface poke-through, never deep interior caps)
        std::vector<uint8_t> touched(nv, 0);
        size_t pushed = 0;
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static) reduction(+:pushed)
        #endif
        for (int64_t i = 0; i < static_cast<int64_t>(nv); ++i) {
            size_t idx = static_cast<size_t>(i);
            float d = sampleGrid3D(baseSdf, gs, m.pos[idx]);
            if (d > -0.014f && d < minClearance) {
                Vec3 g = gradGrid3D(baseSdf, gs, m.pos[idx]);
                if (dot(m.nrm[idx], g) > 0.25f) {
                    float push = std::min(minClearance - d, 0.018f);
                    m.pos[idx] += g * push;
                    touched[idx] = 1;
                    ++pushed;
                }
            }
        }

        // Smooth transition on pushed vertices + 1-ring so the contact shell stays silky smooth
        if (pushed > 0) {
            auto adj = buildVertexAdjacency(m);
            std::vector<uint8_t> smoothMask = touched;
            for (size_t i = 0; i < nv; ++i) {
                if (!touched[i]) continue;
                for (uint32_t nb : adj[i]) smoothMask[nb] = 1;
            }
            std::vector<Vec3> tmp = m.pos;
            for (int it = 0; it < 2; ++it) {
                #ifdef _OPENMP
                #pragma omp parallel for schedule(static)
                #endif
                for (int64_t i = 0; i < static_cast<int64_t>(nv); ++i) {
                    size_t idx = static_cast<size_t>(i);
                    if (!smoothMask[idx] || adj[idx].empty()) { tmp[idx] = m.pos[idx]; continue; }
                    Vec3 avg(0, 0, 0);
                    for (uint32_t nb : adj[idx]) avg += m.pos[nb];
                    avg = avg * (1.0f / float(adj[idx].size()));
                    Vec3 cand = m.pos[idx] * 0.55f + avg * 0.45f;
                    // Re-enforce clearance after smoothing
                    float d = sampleGrid3D(baseSdf, gs, cand);
                    if (touched[idx] && d > -0.014f && d < minClearance) {
                        cand += gradGrid3D(baseSdf, gs, cand) * (minClearance - d);
                    }
                    tmp[idx] = cand;
                }
                m.pos.swap(tmp);
            }
            computeVertexNormals(m);
            log << "  Base clearance renormalization: resolved " << pushed << " poke-through verts (minClear=" << minClearance << ")\n";
        }
    }

    // Step 4.2: IRLS Huber Damped Gauss-Newton Inverse Projection Refinement
    // Minimizes sub-pixel 2D silhouette (EDT) error + cross-view photometric MVS consistency + bilateral Laplacian
    static Vec3 solveSPD3x3(const float A[6], const Vec3& b) {
        // Symmetric 3x3: A = [a00, a01, a02, a11, a12, a22]
        double a00 = A[0], a01 = A[1], a02 = A[2];
        double a11 = A[3], a12 = A[4], a22 = A[5];
        double c00 = a11 * a22 - a12 * a12;
        double c01 = a02 * a12 - a01 * a22;
        double c02 = a01 * a12 - a02 * a11;
        double det = a00 * c00 + a01 * c01 + a02 * c02;
        if (det <= 1e-12 || !std::isfinite(det)) return {0.0f, 0.0f, 0.0f};
        double inv = 1.0 / det;
        double c11 = a00 * a22 - a02 * a02;
        double c12 = a01 * a02 - a00 * a12;
        double c22 = a00 * a11 - a01 * a01;
        return {
            static_cast<float>((c00 * b.x + c01 * b.y + c02 * b.z) * inv),
            static_cast<float>((c01 * b.x + c11 * b.y + c12 * b.z) * inv),
            static_cast<float>((c02 * b.x + c12 * b.y + c22 * b.z) * inv)
        };
    }

    static void refineMeshInverseLeastSquares(
        Mesh& m,
        std::vector<OrthoView>& views,
        float pxPerWorld,
        float sdfOffset,
        int iters,
        std::ostream& log,
        const char* tag = "Inverse LS"
    ) {
        if (iters <= 0 || m.pos.empty() || pxPerWorld <= 1.0f) return;
        const size_t nv = m.pos.size();
        const int numViews = static_cast<int>(views.size());
        const float worldPerPx = 1.0f / pxPerWorld;
        const float targetSdfPx = -sdfOffset * pxPerWorld; // sdf + offset = 0 => sdf = -offset
        const float zEps = 0.045f;

        // Build vertex adjacency once for this topology
        std::vector<std::vector<uint32_t>> adj(nv);
        for (size_t t = 0; t + 2 < m.idx.size(); t += 3) {
            uint32_t a = m.idx[t], b = m.idx[t + 1], c = m.idx[t + 2];
            adj[a].push_back(b); adj[a].push_back(c);
            adj[b].push_back(a); adj[b].push_back(c);
            adj[c].push_back(a); adj[c].push_back(b);
        }
        std::vector<float> avgEdgeLen(nv, worldPerPx * 2.0f);
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static)
        #endif
        for (int64_t i = 0; i < static_cast<int64_t>(nv); ++i) {
            auto& nbrs = adj[static_cast<size_t>(i)];
            std::sort(nbrs.begin(), nbrs.end());
            nbrs.erase(std::unique(nbrs.begin(), nbrs.end()), nbrs.end());
            if (!nbrs.empty()) {
                float s = 0.0f;
                for (uint32_t j : nbrs) s += length(m.pos[j] - m.pos[static_cast<size_t>(i)]);
                avgEdgeLen[static_cast<size_t>(i)] = std::max(1e-5f, s / float(nbrs.size()));
            }
        }

        const std::vector<Vec3> basePos = m.pos;
        std::vector<Vec3> nextPos(nv);
        const float lambdaSil = 0.85f;
        const float lambdaMvs = 0.16f;
        const float lambdaLap = 0.50f;
        const float lmMu      = 0.55f;
        const float huberSil  = 1.2f;   // pixels
        const float huberMvs  = 0.12f;  // RGB L2

        float lastMeanSilPx = 0.0f;
        size_t lastSilCount = 0;
        size_t lastMvsCount = 0;

        for (int it = 0; it < iters; ++it) {
            computeVertexNormals(m);
            for (int v = 0; v < numViews; ++v) {
                if (views[v].skipped) continue;
                rasterizeViewZBuffer(views[v], m, pxPerWorld);
            }

            double silErrSum = 0.0;
            size_t silCnt = 0;
            size_t mvsCnt = 0;

            #ifdef _OPENMP
            #pragma omp parallel for schedule(dynamic) reduction(+:silErrSum,silCnt,mvsCnt)
            #endif
            for (int64_t i = 0; i < static_cast<int64_t>(nv); ++i) {
                const size_t idx = static_cast<size_t>(i);
                const Vec3& p = m.pos[idx];
                const Vec3& ng = m.nrm[idx];

                float A[6] = {lmMu, 0.0f, 0.0f, lmMu, 0.0f, lmMu};
                Vec3 b(0.0f, 0.0f, 0.0f);

                // Collect visible interior views for cross-view photometric MVS
                int visViews[6];
                float visU[6], visV[6], visCos[6];
                Vec3 visRGB[6];
                int nVis = 0;

                for (int v = 0; v < numViews; ++v) {
                    if (views[v].skipped) continue;
                    const OrthoView& vw = views[v];
                    int qw = vw.albedo.w, qh = vw.albedo.h;
                    float u, vv, z;
                    vw.project(p, pxPerWorld, u, vv, z);
                    if (u < 1.5f || u >= float(qw - 2) || vv < 1.5f || vv >= float(qh - 2)) continue;

                    int ix = std::clamp(int(std::round(u)), 0, qw - 1);
                    int iy = std::clamp(int(std::round(vv)), 0, qh - 1);
                    float zBuf = vw.meshZBuf[static_cast<size_t>(iy) * qw + ix];
                    if (z < zBuf - zEps) continue;

                    float cosA = dot(ng, vw.toward);
                    float absCos = std::abs(cosA);
                    float d2d = vw.sampleSDFPx(u, vv);

                    // 1) Sub-pixel Silhouette Contour Residual (strictly grazing vertices near target contour)
                    const float vwScale = vw.effectivePxPerWorld(pxPerWorld);
                    const float vwTargetSdfPx = -sdfOffset * vwScale;
                    if (absCos < 0.28f) {
                        float rPx = d2d - vwTargetSdfPx;
                        if (std::abs(rPx) < 3.0f) {
                            float gu = vw.sampleSDFPx(u + 0.5f, vv) - vw.sampleSDFPx(u - 0.5f, vv);
                            float gv = vw.sampleSDFPx(u, vv + 0.5f) - vw.sampleSDFPx(u, vv - 0.5f);
                            float gLen = std::sqrt(gu * gu + gv * gv);
                            if (gLen > 0.25f) {
                                // Gradient in world-space units (normalized so 1px residual -> vwWorldPerPx step)
                                Vec3 gDir = (vw.right * gu - vw.up * gv) * (1.0f / gLen);
                                float rWorld = rPx / vwScale;
                                float wGraz = smoothstep(0.28f, 0.05f, absCos);
                                float wHub = (std::abs(rPx) <= huberSil) ? 1.0f : (huberSil / std::abs(rPx));
                                float w = lambdaSil * wGraz * wHub;

                                // Normal-equation contribution in dimensionless world scale
                                A[0] += w * gDir.x * gDir.x;
                                A[1] += w * gDir.x * gDir.y;
                                A[2] += w * gDir.x * gDir.z;
                                A[3] += w * gDir.y * gDir.y;
                                A[4] += w * gDir.y * gDir.z;
                                A[5] += w * gDir.z * gDir.z;
                                b    += gDir * (-w * rWorld);

                                silErrSum += std::abs(rPx);
                                ++silCnt;
                            }
                        }
                    }

                    // 2) Record deep interior front-facing views for cross-view MVS (away from 2D rim outlines)
                    if (cosA > 0.28f && d2d < (vwTargetSdfPx - 6.0f) && nVis < 6) {
                        visViews[nVis] = v;
                        visU[nVis] = u;
                        visV[nVis] = vv;
                        visCos[nVis] = cosA;
                        visRGB[nVis] = vw.albedo.sampleRGBBilinear(u, vv);
                        ++nVis;
                    }
                }

                // Cross-view photometric MVS term (projected strictly onto surface normal ng to avoid tangential skew)
                if (nVis >= 2) {
                    float hMvs = 0.0f;
                    float gMvs = 0.0f;
                    for (int a = 0; a < nVis; ++a) {
                        const OrthoView& va = views[visViews[a]];
                        const float vaScale = va.effectivePxPerWorld(pxPerWorld);
                        Vec3 dIadu = va.albedo.sampleRGBBilinear(visU[a] + 0.5f, visV[a])
                                   - va.albedo.sampleRGBBilinear(visU[a] - 0.5f, visV[a]);
                        Vec3 dIadv = va.albedo.sampleRGBBilinear(visU[a], visV[a] + 0.5f)
                                   - va.albedo.sampleRGBBilinear(visU[a], visV[a] - 0.5f);
                        float dUa_dn = dot(va.right, ng) * vaScale;
                        float dVa_dn = -dot(va.up, ng) * vaScale;
                        Vec3 dIa_dn = dIadu * dUa_dn + dIadv * dVa_dn;

                        for (int k = a + 1; k < nVis; ++k) {
                            const OrthoView& vk = views[visViews[k]];
                            const float vkScale = vk.effectivePxPerWorld(pxPerWorld);
                            Vec3 dIkdu = vk.albedo.sampleRGBBilinear(visU[k] + 0.5f, visV[k])
                                       - vk.albedo.sampleRGBBilinear(visU[k] - 0.5f, visV[k]);
                            Vec3 dIkdv = vk.albedo.sampleRGBBilinear(visU[k], visV[k] + 0.5f)
                                       - vk.albedo.sampleRGBBilinear(visU[k], visV[k] - 0.5f);
                            float dUk_dn = dot(vk.right, ng) * vkScale;
                            float dVk_dn = -dot(vk.up, ng) * vkScale;
                            Vec3 dIk_dn = dIkdu * dUk_dn + dIkdv * dVk_dn;

                            Vec3 rCol = visRGB[a] - visRGB[k];
                            float rNorm = length(rCol);
                            Vec3 jN = dIa_dn - dIk_dn; // d(I_a - I_k) / d(alpha)
                            float j2 = dot(jN, jN);
                            if (j2 < 1e-4f) continue;

                            float wPair = std::sqrt(visCos[a] * visCos[k]);
                            float wHub = (rNorm <= huberMvs) ? 1.0f : (huberMvs / rNorm);
                            // Normalize Jacobian scale by max view pxPerWorld^2 so step stays in world units
                            float invMaxScale = 1.0f / std::max(vaScale, vkScale);
                            float w = lambdaMvs * wPair * wHub * (invMaxScale * invMaxScale);
                            hMvs += w * j2;
                            gMvs -= w * dot(jN, rCol);
                            ++mvsCnt;
                        }
                    }
                    if (hMvs > 1e-8f) {
                        A[0] += hMvs * ng.x * ng.x;
                        A[1] += hMvs * ng.x * ng.y;
                        A[2] += hMvs * ng.x * ng.z;
                        A[3] += hMvs * ng.y * ng.y;
                        A[4] += hMvs * ng.y * ng.z;
                        A[5] += hMvs * ng.z * ng.z;
                        b    += ng * gMvs;
                    }
                }

                // 3) Isotropic Uniform Laplacian Smoothness Regularizer (prevents row-wise horizontal striping)
                const auto& nbrs = adj[idx];
                if (!nbrs.empty()) {
                    Vec3 avgP(0.0f, 0.0f, 0.0f);
                    for (uint32_t j : nbrs) avgP += m.pos[j];
                    Vec3 lapDir = avgP * (1.0f / float(nbrs.size())) - p;
                    A[0] += lambdaLap;
                    A[3] += lambdaLap;
                    A[5] += lambdaLap;
                    b    += lapDir * lambdaLap;
                }

                Vec3 dp = solveSPD3x3(A, b);
                float maxStep = 0.28f * avgEdgeLen[idx];
                float dpLen = length(dp);
                if (dpLen > maxStep && dpLen > 1e-8f) {
                    dp = dp * (maxStep / dpLen);
                }

                Vec3 cand = p + dp;
                // Hard safety envelope relative to Step-4 base mesh (prevents runaway spikes on 2D drift)
                Vec3 totalDisp = cand - basePos[idx];
                float maxTotal = std::min(3.5f * worldPerPx, 1.15f * avgEdgeLen[idx]);
                float totLen = length(totalDisp);
                if (totLen > maxTotal && totLen > 1e-8f) {
                    cand = basePos[idx] + totalDisp * (maxTotal / totLen);
                }
                nextPos[idx] = cand;
            }

            m.pos.swap(nextPos);
            lastMeanSilPx = (silCnt > 0) ? float(silErrSum / double(silCnt)) : 0.0f;
            lastSilCount = silCnt;
            lastMvsCount = mvsCnt;
        }

        computeVertexNormals(m);
        log << "  " << tag << " (" << iters << " iters): silVerts=" << lastSilCount
            << " (meanErr=" << lastMeanSilPx << "px), mvsPairs=" << lastMvsCount << "\n";
    }

    // Step 4.5: Watertight Conformal Red-Green Adaptive Subdivision on High-Gradient Detail (Eyes, Face, Hands, Gloves)
    static void adaptiveSubdivideHighGradient(
        Mesh& m,
        std::vector<OrthoView>& views,
        float pxPerWorld,
        int passes,
        bool leanUvMode,
        std::ostream& log
    ) {
        if (passes <= 0 || m.pos.empty() || pxPerWorld <= 1.0f) return;
        const size_t baseVerts = m.pos.size();
        const size_t maxVertBudget = leanUvMode
            ? std::min<size_t>(160000, static_cast<size_t>(baseVerts * 1.40))
            : std::min<size_t>(180000, static_cast<size_t>(baseVerts * 2.6));
        const float triggerThresh = leanUvMode ? 0.22f : 0.15f;
        const int numViews = static_cast<int>(views.size());
        const float minEdgeWorld = (leanUvMode ? 1.50f : 1.15f) / pxPerWorld;
        const float zEps = 0.045f;

        for (int pass = 0; pass < passes; ++pass) {
            if (m.pos.size() >= maxVertBudget) break;
            computeVertexNormals(m);
            for (int v = 0; v < numViews; ++v) {
                if (views[v].skipped) continue;
                rasterizeViewZBuffer(views[v], m, pxPerWorld);
            }

            // Collect unique edges
            std::unordered_map<uint64_t, int32_t> edgeMid;
            edgeMid.reserve(m.idx.size());
            std::vector<std::pair<uint32_t, uint32_t>> edges;
            edges.reserve(m.idx.size() / 2);

            auto edgeKey = [](uint32_t a, uint32_t b) -> uint64_t {
                uint32_t lo = std::min(a, b), hi = std::max(a, b);
                return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
            };
            for (size_t t = 0; t + 2 < m.idx.size(); t += 3) {
                uint32_t tri[3] = {m.idx[t], m.idx[t + 1], m.idx[t + 2]};
                for (int e = 0; e < 3; ++e) {
                    uint32_t a = tri[e], b = tri[(e + 1) % 3];
                    uint64_t k = edgeKey(a, b);
                    if (edgeMid.emplace(k, -1).second) {
                        edges.emplace_back(std::min(a, b), std::max(a, b));
                    }
                }
            }

            // Score every edge in parallel using multi-view RGB contrast + gradient + normal curvature
            std::vector<float> edgeScore(edges.size(), 0.0f);
            #ifdef _OPENMP
            #pragma omp parallel for schedule(dynamic)
            #endif
            for (int64_t e = 0; e < static_cast<int64_t>(edges.size()); ++e) {
                uint32_t a = edges[static_cast<size_t>(e)].first;
                uint32_t b = edges[static_cast<size_t>(e)].second;
                const Vec3& pa = m.pos[a];
                const Vec3& pb = m.pos[b];
                float elen = length(pb - pa);
                if (elen <= minEdgeWorld) continue;

                Vec3 pm = (pa + pb) * 0.5f;
                Vec3 nm = normalize(m.nrm[a] + m.nrm[b]);
                float curv = std::max(0.0f, 1.0f - dot(m.nrm[a], m.nrm[b]));

                float bestColorScore = 0.0f;
                for (int v = 0; v < numViews; ++v) {
                    if (views[v].skipped) continue;
                    const OrthoView& vw = views[v];
                    float cosA = dot(nm, vw.toward);
                    if (cosA <= 0.18f) continue;

                    float um, vm, zm;
                    vw.project(pm, pxPerWorld, um, vm, zm);
                    int qw = vw.albedo.w, qh = vw.albedo.h;
                    if (um < 2.0f || um >= float(qw - 3) || vm < 2.0f || vm >= float(qh - 3)) continue;

                    int ix = std::clamp(int(std::round(um)), 0, qw - 1);
                    int iy = std::clamp(int(std::round(vm)), 0, qh - 1);
                    if (zm < vw.meshZBuf[static_cast<size_t>(iy) * qw + ix] - zEps) continue;
                    if (vw.sampleSDFPx(um, vm) > 1.5f) continue;

                    float ua, va, za, ub, vb, zb;
                    vw.project(pa, pxPerWorld, ua, va, za);
                    vw.project(pb, pxPerWorld, ub, vb, zb);

                    Vec3 ca = vw.albedo.sampleRGBBilinear(ua, va);
                    Vec3 cb = vw.albedo.sampleRGBBilinear(ub, vb);
                    Vec3 cm = vw.albedo.sampleRGBBilinear(um, vm);
                    Vec3 gx = vw.albedo.sampleRGBBilinear(um + 1.0f, vm) - vw.albedo.sampleRGBBilinear(um - 1.0f, vm);
                    Vec3 gy = vw.albedo.sampleRGBBilinear(um, vm + 1.0f) - vw.albedo.sampleRGBBilinear(um, vm - 1.0f);

                    float endDiff = length(ca - cb);
                    float midDev  = length(cm - (ca + cb) * 0.5f);
                    float gradMag = std::sqrt(dot(gx, gx) + dot(gy, gy)) * 0.5f;
                    float nrmGrad = 0.0f;
                    if (vw.hasNormal) {
                        Vec3 na = vw.sampleWorldNormal(ua, va);
                        Vec3 nb = vw.sampleWorldNormal(ub, vb);
                        nrmGrad = std::max(0.0f, 1.0f - dot(na, nb)) * 1.35f;
                    }
                    float sc = (endDiff + 1.25f * midDev + 0.90f * gradMag + nrmGrad) * cosA;
                    if (sc > bestColorScore) bestColorScore = sc;
                }

                // Trigger on strong texture/eye/finger-crease/normal contrast OR sharp geometric curvature
                float totalScore = bestColorScore + 0.70f * curv;
                if (totalScore > triggerThresh) {
                    edgeScore[static_cast<size_t>(e)] = totalScore;
                }
            }

            // Pick top-scoring candidate edges up to budget
            std::vector<size_t> cand;
            cand.reserve(edges.size() / 4);
            for (size_t e = 0; e < edges.size(); ++e) {
                if (edgeScore[e] > 0.0f) cand.push_back(e);
            }
            if (cand.empty()) break;

            size_t room = maxVertBudget - m.pos.size();
            if (cand.size() > room) {
                std::nth_element(cand.begin(), cand.begin() + static_cast<ptrdiff_t>(room), cand.end(),
                                 [&](size_t i, size_t j) { return edgeScore[i] > edgeScore[j]; });
                cand.resize(room);
            }

            // Allocate Phong-tessellated smooth midpoints for selected edges
            const float phongAlpha = 0.55f;
            for (size_t e : cand) {
                uint32_t a = edges[e].first, b = edges[e].second;
                const Vec3& pa = m.pos[a];
                const Vec3& pb = m.pos[b];
                const Vec3& na = m.nrm[a];
                const Vec3& nb = m.nrm[b];
                Vec3 q = (pa + pb) * 0.5f;
                Vec3 shift = (na * dot(pb - pa, na) + nb * dot(pa - pb, nb)) * (0.25f * phongAlpha);
                // Clamp Phong shift to avoid folds near razor creases
                float elen = length(pb - pa);
                float slen = length(shift);
                if (slen > 0.18f * elen && slen > 1e-8f) shift = shift * (0.18f * elen / slen);
                uint32_t midIdx = static_cast<uint32_t>(m.pos.size());
                m.pos.push_back(q - shift);
                edgeMid[edgeKey(a, b)] = static_cast<int32_t>(midIdx);
            }

            // Conformal Red-Green triangle emission (provably watertight, zero T-junctions)
            std::vector<uint32_t> newIdx;
            newIdx.reserve(m.idx.size() + cand.size() * 6);
            auto emitTri = [&](uint32_t i0, uint32_t i1, uint32_t i2) {
                newIdx.push_back(i0); newIdx.push_back(i1); newIdx.push_back(i2);
            };
            for (size_t t = 0; t + 2 < m.idx.size(); t += 3) {
                uint32_t v[3] = {m.idx[t], m.idx[t + 1], m.idx[t + 2]};
                int32_t mid[3] = {
                    edgeMid[edgeKey(v[0], v[1])],
                    edgeMid[edgeKey(v[1], v[2])],
                    edgeMid[edgeKey(v[2], v[0])]
                };
                int nSplit = (mid[0] >= 0) + (mid[1] >= 0) + (mid[2] >= 0);
                if (nSplit == 0) {
                    emitTri(v[0], v[1], v[2]);
                } else if (nSplit == 3) {
                    uint32_t m0 = static_cast<uint32_t>(mid[0]);
                    uint32_t m1 = static_cast<uint32_t>(mid[1]);
                    uint32_t m2 = static_cast<uint32_t>(mid[2]);
                    emitTri(v[0], m0, m2);
                    emitTri(m0, v[1], m1);
                    emitTri(m2, m1, v[2]);
                    emitTri(m0, m1, m2);
                } else if (nSplit == 1) {
                    int k = (mid[0] >= 0) ? 0 : ((mid[1] >= 0) ? 1 : 2);
                    uint32_t a = v[k], b = v[(k + 1) % 3], c = v[(k + 2) % 3];
                    uint32_t mAB = static_cast<uint32_t>(mid[k]);
                    emitTri(a, mAB, c);
                    emitTri(mAB, b, c);
                } else { // nSplit == 2
                    // Rotate so unsplit edge is (b, c), split edges are (a, b) and (c, a)
                    int uEdge = (mid[0] < 0) ? 0 : ((mid[1] < 0) ? 1 : 2);
                    int aIdx = (uEdge + 2) % 3;
                    uint32_t a = v[aIdx], b = v[(aIdx + 1) % 3], c = v[(aIdx + 2) % 3];
                    uint32_t mAB = static_cast<uint32_t>(mid[aIdx]);
                    uint32_t mCA = static_cast<uint32_t>(mid[(aIdx + 2) % 3]);
                    emitTri(a, mAB, mCA);
                    Vec3 d1 = m.pos[mAB] - m.pos[c];
                    Vec3 d2 = m.pos[b] - m.pos[mCA];
                    if (dot(d1, d1) <= dot(d2, d2)) {
                        emitTri(mAB, b, c);
                        emitTri(mAB, c, mCA);
                    } else {
                        emitTri(mAB, b, mCA);
                        emitTri(b, c, mCA);
                    }
                }
            }
            m.idx.swap(newIdx);
            log << "  Adaptive Red-Green subdiv pass " << (pass + 1) << ": +" << cand.size()
                << " verts -> " << m.pos.size() << " verts, " << (m.idx.size() / 3) << " tris\n";
        }
        computeVertexNormals(m);
    }

// Rasterize mesh triangles into each view's orthographic Z-buffer for occlusion testing
static void rasterizeViewZBuffer(OrthoView& view, const Mesh& mesh, float pxPerWorld) {
    int w = view.albedo.w, h = view.albedo.h;
    view.meshZBuf.assign(static_cast<size_t>(w) * h, -1e9f);
    for (size_t t = 0; t + 2 < mesh.idx.size(); t += 3) {
        float u[3], v[3], z[3];
        for (int k = 0; k < 3; ++k) {
            view.project(mesh.pos[mesh.idx[t + k]], pxPerWorld, u[k], v[k], z[k]);
        }
        int minX = std::max(0, static_cast<int>(std::floor(std::min({u[0], u[1], u[2]}))));
        int maxX = std::min(w - 1, static_cast<int>(std::ceil(std::max({u[0], u[1], u[2]}))));
        int minY = std::max(0, static_cast<int>(std::floor(std::min({v[0], v[1], v[2]}))));
        int maxY = std::min(h - 1, static_cast<int>(std::ceil(std::max({v[0], v[1], v[2]}))));
        float denom = (v[1] - v[2]) * (u[0] - u[2]) + (u[2] - u[1]) * (v[0] - v[2]);
        if (std::abs(denom) < 1e-6f) continue;
        float invDenom = 1.0f / denom;
        for (int py = minY; py <= maxY; ++py) {
            for (int px = minX; px <= maxX; ++px) {
                float fx = px + 0.5f, fy = py + 0.5f;
                float w0 = ((v[1] - v[2]) * (fx - u[2]) + (u[2] - u[1]) * (fy - v[2])) * invDenom;
                float w1 = ((v[2] - v[0]) * (fx - u[2]) + (u[0] - u[2]) * (fy - v[2])) * invDenom;
                float w2 = 1.0f - w0 - w1;
                if (w0 >= -1e-4f && w1 >= -1e-4f && w2 >= -1e-4f) {
                    float pz = w0 * z[0] + w1 * z[1] + w2 * z[2];
                    size_t idx = static_cast<size_t>(py) * w + px;
                    if (pz > view.meshZBuf[idx]) view.meshZBuf[idx] = pz;
                }
            }
        }
    }
}

static bool writeOBJ(const std::string& path, const Mesh& m) {
    std::ofstream out(path);
    if (!out) return false;
    out << "# Generated by banana2mesh (C++20 Deterministic 2D-to-3D)\n";
    out << "# Vertices: " << m.pos.size() << ", Triangles: " << m.idx.size() / 3 << "\n";
    for (size_t i = 0; i < m.pos.size(); ++i) {
        out << "v " << m.pos[i].x << " " << m.pos[i].y << " " << m.pos[i].z
            << " " << m.col[i].x << " " << m.col[i].y << " " << m.col[i].z << "\n";
    }
    for (size_t i = 0; i < m.nrm.size(); ++i) {
        out << "vn " << m.nrm[i].x << " " << m.nrm[i].y << " " << m.nrm[i].z << "\n";
    }
    for (size_t t = 0; t + 2 < m.idx.size(); t += 3) {
        uint32_t a = m.idx[t] + 1, b = m.idx[t + 1] + 1, c = m.idx[t + 2] + 1;
        out << "f " << a << "//" << a << " " << b << "//" << b << " " << c << "//" << c << "\n";
    }
    return true;
}

static void untangleMicroFolds(Mesh& m, int passes, std::ostream& log) {
    if (passes <= 0 || m.pos.empty()) return;
    auto adj = buildVertexAdjacency(m);
    size_t nv = m.pos.size();
    std::vector<Vec3> nextPos(nv);
    size_t totalFixed = 0;

    for (int p = 0; p < passes; ++p) {
        computeVertexNormals(m);
        size_t fixedThis = 0;
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static) reduction(+:fixedThis)
        #endif
        for (int64_t i = 0; i < static_cast<int64_t>(nv); ++i) {
            size_t idx = static_cast<size_t>(i);
            const auto& nbrs = adj[idx];
            if (nbrs.size() < 3) { nextPos[idx] = m.pos[idx]; continue; }
            Vec3 nAvg(0, 0, 0), pAvg(0, 0, 0);
            for (uint32_t j : nbrs) {
                nAvg += m.nrm[j];
                pAvg += m.pos[j];
            }
            float nLen = length(nAvg);
            if (nLen > 1e-6f) {
                nAvg = nAvg * (1.0f / nLen);
                if (dot(m.nrm[idx], nAvg) < 0.35f) {
                    Vec3 centroid = pAvg * (1.0f / float(nbrs.size()));
                    nextPos[idx] = m.pos[idx] * 0.35f + centroid * 0.65f;
                    ++fixedThis;
                    continue;
                }
            }
            nextPos[idx] = m.pos[idx];
        }
        m.pos.swap(nextPos);
        totalFixed += fixedThis;
        if (fixedThis == 0) break;
    }
    if (totalFixed > 0) {
        computeVertexNormals(m);
        log << "  Micro-fold untangler: relaxed " << totalFixed << " pinched micro-vertices\n";
    }
}

// Closed-Loop Iterative Normal-Tangent + Silhouette Mesh Alignment (Nehab / Screened-Poisson Deformation)
// Iteratively re-projects the mesh into all active input cameras, re-samples target world normals from normal.png,
// and solves the 3x3 block-Jacobi normal-tangent system min sum (n*_ij . (v_j - v_i))^2 + silhouette + tangential fairing.
// Rounds 4-view boxy limbs/skull/cheeks into true 3D anatomy matching input normal.png without shrinkage!
static void alignMeshToInputNormalsIterative(
    Mesh& m,
    std::vector<OrthoView>& views,
    float pxPerWorld,
    float sdfOffset,
    int outerIters,
    bool isLayeredPart,
    std::ostream& log
) {
    if (outerIters <= 0 || m.pos.empty() || pxPerWorld <= 1.0f) return;
    const size_t nv = m.pos.size();
    const int numViews = static_cast<int>(views.size());
    const float worldPerPx = 1.0f / pxPerWorld;
    const float targetSdfPx = -sdfOffset * pxPerWorld;
    const float zEps = 0.045f;

    auto adj = buildVertexAdjacency(m);
    const std::vector<Vec3> anchorPos = m.pos;
    std::vector<Vec3> targetN(nv);
    std::vector<float> confN(nv, 0.0f);
    std::vector<Vec3> nextPos(nv);

    // Precompute average edge length per vertex for safe displacement clamping
    std::vector<float> avgEdgeLen(nv, worldPerPx * 2.0f);
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (int64_t i = 0; i < static_cast<int64_t>(nv); ++i) {
        size_t idx = static_cast<size_t>(i);
        const auto& nbrs = adj[idx];
        if (!nbrs.empty()) {
            float s = 0.0f;
            for (uint32_t j : nbrs) s += length(m.pos[j] - m.pos[idx]);
            avgEdgeLen[idx] = std::max(1e-5f, s / float(nbrs.size()));
        }
    }

    const float lambdaNrm = 2.40f;
    const float lambdaTan = 0.30f; // tangential-only smoothing (zero normal shrinkage!)
    const float lambdaAnc = 0.14f; // gentle anchor to initial mesh
    const float lambdaSil = 1.10f; // keeps contour locked to 2D silhouettes while rounding 45-deg corners
    const float maxTotalDisp = isLayeredPart ? 0.018f : 0.032f;
    const float omega = 0.65f;
    const int innerJacobi = 8;

    float errBeforeDeg = 0.0f;
    float errAfterDeg = 0.0f;

    auto sampleTargetsAndError = [&](float& outMeanDeg) {
        computeVertexNormals(m);
        for (int v = 0; v < numViews; ++v) {
            if (views[v].skipped) continue;
            rasterizeViewZBuffer(views[v], m, pxPerWorld);
        }

        double degSum = 0.0;
        size_t degCnt = 0;

        #ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic) reduction(+:degSum,degCnt)
        #endif
        for (int64_t i = 0; i < static_cast<int64_t>(nv); ++i) {
            size_t idx = static_cast<size_t>(i);
            const Vec3& p = m.pos[idx];
            const Vec3& ng = m.nrm[idx];
            Vec3 nAcc(0, 0, 0);
            float wSum = 0.0f;

            struct AlignHit {
                int v;
                float cosA;
                float rimW;
                float depthGate;
                float canon;
                Vec3 wn;
                bool hasN;
            };
            AlignHit hits[6];
            int nHits = 0;

            for (int v = 0; v < numViews && nHits < 6; ++v) {
                if (views[v].skipped || !views[v].hasNormal) continue;
                float cosA = dot(ng, views[v].toward);
                if (cosA <= 0.08f) continue;
                float u, vv, z;
                views[v].project(p, pxPerWorld, u, vv, z);
                int qw = views[v].albedo.w, qh = views[v].albedo.h;
                if (u < 1.5f || u >= float(qw - 2) || vv < 1.5f || vv >= float(qh - 2)) continue;
                int ix = std::clamp(int(std::round(u)), 0, qw - 1);
                int iy = std::clamp(int(std::round(vv)), 0, qh - 1);
                if (z < views[v].meshZBuf[static_cast<size_t>(iy) * qw + ix] - zEps) continue;
                float d2d = views[v].sampleSDFPx(u, vv);
                if (d2d > 0.5f) continue;

                float depthGate = views[v].evalDepthLayerGate(u, vv, z);
                if (depthGate <= 1e-4f) continue;
                float rimW = smoothstep(0.0f, -4.0f, d2d);
                float canon = (views[v].name == "Front" || views[v].name == "Back") ? 1.18f : 1.0f;
                Vec3 wn = views[v].sampleWorldNormal(u, vv);
                hits[nHits++] = {v, cosA, rimW, depthGate, canon, wn, dot(wn, ng) > 0.15f};
            }

            // Visible-Owner Normal Gate: only defer normal ownership to another view k that is
            // ACTUALLY visible (unoccluded) at point p — prevents guillotining the sole visible view
            // along curved self-occluded limbs (e.g. inner shins where side views are blocked by the other leg)!
            for (int h = 0; h < nHits; ++h) {
                if (!hits[h].hasN) continue;
                const int v = hits[h].v;
                const Vec3& wn = hits[h].wn;
                float cosSelf = std::max(0.0f, dot(wn, views[v].toward));
                float maxOther = cosSelf;
                for (int k = 0; k < nHits; ++k) {
                    maxOther = std::max(maxOther, dot(wn, views[hits[k].v].toward));
                }
                float ownRatio = cosSelf / std::max(maxOther, 1e-4f);
                float misproj = std::max(0.0f, hits[h].cosA - cosSelf);
                float ownGate = 1.0f;
                if (ownRatio < 0.95f && misproj > 0.14f) {
                    float pOwn = smoothstep(0.95f, 0.78f, ownRatio);
                    float pMis = smoothstep(0.14f, 0.30f, misproj);
                    ownGate = 1.0f - 0.99f * (pOwn * pMis);
                }
                float w = std::pow(hits[h].cosA, 2.5f) * (0.10f + 0.90f * hits[h].rimW) * hits[h].depthGate * hits[h].canon * ownGate;
                nAcc += wn * w;
                wSum += w;
            }

            if (wSum > 1e-5f) {
                Vec3 tn = normalize(nAcc * (1.0f / wSum));
                // Reject extreme >65-deg normal outliers (noisy edge pixels)
                float d = std::clamp(dot(ng, tn), -1.0f, 1.0f);
                if (d > 0.42f) {
                    targetN[idx] = tn;
                    confN[idx] = std::min(1.0f, wSum);
                    degSum += std::acos(d) * (180.0 / 3.14159265358979323846);
                    ++degCnt;
                } else {
                    targetN[idx] = ng;
                    confN[idx] = 0.0f;
                }
            } else {
                targetN[idx] = ng;
                confN[idx] = 0.0f;
            }
        }
        outMeanDeg = (degCnt > 0) ? float(degSum / double(degCnt)) : 0.0f;

        // Smoothly diffuse target normals across self-occluded regions (4 harmonic passes) so seams stay C1
        std::vector<Vec3> tnTmp = targetN;
        for (int s = 0; s < 4; ++s) {
            #ifdef _OPENMP
            #pragma omp parallel for schedule(static)
            #endif
            for (int64_t i = 0; i < static_cast<int64_t>(nv); ++i) {
                size_t idx = static_cast<size_t>(i);
                if (confN[idx] > 0.2f || adj[idx].empty()) { tnTmp[idx] = targetN[idx]; continue; }
                Vec3 acc = targetN[idx] * 0.5f;
                for (uint32_t nb : adj[idx]) acc += targetN[nb];
                tnTmp[idx] = normalize(acc);
            }
            targetN.swap(tnTmp);
        }
    };

    for (int outer = 0; outer < outerIters; ++outer) {
        float curErr = 0.0f;
        sampleTargetsAndError(curErr);
        if (outer == 0) errBeforeDeg = curErr;

        // Pre-identify silhouette lock constraints once per outer iteration
        std::vector<Vec3> silDir(nv, Vec3(0, 0, 0));
        std::vector<float> silRhs(nv, 0.0f);
        std::vector<float> silW(nv, 0.0f);

        #ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic)
        #endif
        for (int64_t i = 0; i < static_cast<int64_t>(nv); ++i) {
            size_t idx = static_cast<size_t>(i);
            const Vec3& p = m.pos[idx];
            const Vec3& ng = m.nrm[idx];
            for (int v = 0; v < numViews; ++v) {
                if (views[v].skipped) continue;
                float absCos = std::abs(dot(ng, views[v].toward));
                if (absCos >= 0.26f) continue;
                float u, vv, z;
                views[v].project(p, pxPerWorld, u, vv, z);
                int qw = views[v].albedo.w, qh = views[v].albedo.h;
                if (u < 1.5f || u >= float(qw - 2) || vv < 1.5f || vv >= float(qh - 2)) continue;
                int ix = std::clamp(int(std::round(u)), 0, qw - 1);
                int iy = std::clamp(int(std::round(vv)), 0, qh - 1);
                if (z < views[v].meshZBuf[static_cast<size_t>(iy) * qw + ix] - zEps) continue;
                const float vwScale = views[v].effectivePxPerWorld(pxPerWorld);
                float rPx = views[v].sampleSDFPx(u, vv) - (-sdfOffset * vwScale);
                if (std::abs(rPx) >= 3.0f) continue;
                float gu = views[v].sampleSDFPx(u + 0.5f, vv) - views[v].sampleSDFPx(u - 0.5f, vv);
                float gv = views[v].sampleSDFPx(u, vv + 0.5f) - views[v].sampleSDFPx(u, vv - 0.5f);
                float gLen = std::sqrt(gu * gu + gv * gv);
                if (gLen > 0.25f) {
                    Vec3 g = (views[v].right * gu - views[v].up * gv) * (1.0f / gLen);
                    float w = lambdaSil * smoothstep(0.26f, 0.05f, absCos);
                    if (w > silW[idx]) {
                        silDir[idx] = g;
                        silRhs[idx] = dot(g, p) - rPx / vwScale;
                        silW[idx] = w;
                    }
                }
            }
        }

        // Inner damped 3x3 block-Jacobi iterations integrating edge-tangent orthogonality
        for (int it = 0; it < innerJacobi; ++it) {
            #ifdef _OPENMP
            #pragma omp parallel for schedule(static)
            #endif
            for (int64_t i = 0; i < static_cast<int64_t>(nv); ++i) {
                size_t idx = static_cast<size_t>(i);
                const auto& nbrs = adj[idx];
                if (nbrs.empty()) { nextPos[idx] = m.pos[idx]; continue; }

                const Vec3& pi = m.pos[idx];
                const Vec3& ni = targetN[idx];
                float ci = 0.25f + 0.75f * confN[idx];

                float A[6] = {lambdaAnc, 0.0f, 0.0f, lambdaAnc, 0.0f, lambdaAnc};
                Vec3 rhs = anchorPos[idx] * lambdaAnc;

                // 1) Normal-tangent orthogonality: sum w_ij (n*_ij . (v_i - v_j))^2
                Vec3 avgNbr(0, 0, 0);
                for (uint32_t j : nbrs) {
                    const Vec3& pj = m.pos[j];
                    avgNbr += pj;
                    Vec3 nij = normalize(ni + targetN[j]);
                    float wij = lambdaNrm * ci * (0.25f + 0.75f * confN[j]) / float(nbrs.size());
                    A[0] += wij * nij.x * nij.x;
                    A[1] += wij * nij.x * nij.y;
                    A[2] += wij * nij.x * nij.z;
                    A[3] += wij * nij.y * nij.y;
                    A[4] += wij * nij.y * nij.z;
                    A[5] += wij * nij.z * nij.z;
                    rhs  += nij * (wij * dot(nij, pj));
                }
                avgNbr = avgNbr * (1.0f / float(nbrs.size()));

                // 2) Tangential-only uniformity regularization: P_tan = I - n*n^T (ZERO normal shrinkage!)
                float pt00 = 1.0f - ni.x * ni.x;
                float pt01 = -ni.x * ni.y;
                float pt02 = -ni.x * ni.z;
                float pt11 = 1.0f - ni.y * ni.y;
                float pt12 = -ni.y * ni.z;
                float pt22 = 1.0f - ni.z * ni.z;
                A[0] += lambdaTan * pt00;
                A[1] += lambdaTan * pt01;
                A[2] += lambdaTan * pt02;
                A[3] += lambdaTan * pt11;
                A[4] += lambdaTan * pt12;
                A[5] += lambdaTan * pt22;
                Vec3 pTanAvg = avgNbr - ni * dot(ni, avgNbr);
                rhs += pTanAvg * lambdaTan;

                // 3) Silhouette lock constraint
                if (silW[idx] > 1e-5f) {
                    const Vec3& g = silDir[idx];
                    float w = silW[idx];
                    A[0] += w * g.x * g.x;
                    A[1] += w * g.x * g.y;
                    A[2] += w * g.x * g.z;
                    A[3] += w * g.y * g.y;
                    A[4] += w * g.y * g.z;
                    A[5] += w * g.z * g.z;
                    rhs  += g * (w * silRhs[idx]);
                }

                Vec3 solved = solveSPD3x3(A, rhs);
                Vec3 cand = pi * (1.0f - omega) + solved * omega;

                // Clamp per-step and cumulative displacement for guaranteed stability & manifold safety
                Vec3 step = cand - pi;
                float sl = length(step);
                float maxStep = 0.25f * avgEdgeLen[idx];
                if (sl > maxStep && sl > 1e-8f) cand = pi + step * (maxStep / sl);

                Vec3 tot = cand - anchorPos[idx];
                float tl = length(tot);
                if (tl > maxTotalDisp && tl > 1e-8f) cand = anchorPos[idx] + tot * (maxTotalDisp / tl);

                nextPos[idx] = cand;
            }
            m.pos.swap(nextPos);
        }
    }

    sampleTargetsAndError(errAfterDeg);
    log << "  Closed-loop normal-tangent alignment (" << outerIters << "x" << innerJacobi
        << " iters): mean normal error " << errBeforeDeg << " deg -> " << errAfterDeg << " deg\n";
}

// Per-View Sub-Pixel 2D Albedo Seam Alignment:
// Finds optimal tiny (du, dv) in [-3, +3] px on Right/Left/Back views minimizing cross-view RGB mismatch
// against Front on 45-deg overlap zones, eliminating 1-3px double-edge texture ghosting before UV baking!
static void alignViewTextureOffsets(
    const Mesh& m,
    std::vector<OrthoView>& views,
    float pxPerWorld,
    std::ostream& log
) {
    const int numViews = static_cast<int>(views.size());
    if (numViews < 2 || m.pos.empty()) return;
    int refView = -1;
    for (int v = 0; v < numViews; ++v) {
        if (!views[v].skipped) { refView = v; break; }
    }
    if (refView < 0) return;

    const float zEps = 0.045f;
    std::vector<uint8_t> aligned(numViews, 0);
    aligned[refView] = 1;

    struct OverlapSample {
        float u, v;
        Vec3 refCol;
    };

    for (int sweep = 0; sweep < 2; ++sweep) {
        for (int v = 0; v < numViews; ++v) {
            if (views[v].skipped || aligned[v]) continue;
            std::vector<OverlapSample> samples;
            samples.reserve(1024);

            for (size_t i = 0; i < m.pos.size(); i += 2) {
                const Vec3& p = m.pos[i];
                const Vec3& ng = m.nrm[i];
                if (dot(ng, views[v].toward) <= 0.25f) continue;

                float uvx, uvy, zv;
                views[v].project(p, pxPerWorld, uvx, uvy, zv);
                int qw = views[v].albedo.w, qh = views[v].albedo.h;
                if (uvx < 6.0f || uvx >= float(qw - 7) || uvy < 6.0f || uvy >= float(qh - 7)) continue;
                int ix = std::clamp(int(std::round(uvx)), 0, qw - 1);
                int iy = std::clamp(int(std::round(uvy)), 0, qh - 1);
                if (zv < views[v].meshZBuf[static_cast<size_t>(iy) * qw + ix] - zEps) continue;
                if (views[v].sampleSDFPx(uvx, uvy) > -5.0f) continue;
                if (views[v].evalDepthLayerGate(uvx, uvy, zv) <= 0.25f) continue;

                for (int r = 0; r < numViews; ++r) {
                    if (!aligned[r] || views[r].skipped) continue;
                    if (dot(ng, views[r].toward) <= 0.25f) continue;
                    float urx, ury, zr;
                    views[r].project(p, pxPerWorld, urx, ury, zr);
                    int rqw = views[r].albedo.w, rqh = views[r].albedo.h;
                    if (urx < 6.0f || urx >= float(rqw - 7) || ury < 6.0f || ury >= float(rqh - 7)) continue;
                    int rix = std::clamp(int(std::round(urx)), 0, rqw - 1);
                    int riy = std::clamp(int(std::round(ury)), 0, rqh - 1);
                    if (zr < views[r].meshZBuf[static_cast<size_t>(riy) * rqw + rix] - zEps) continue;
                    if (views[r].sampleSDFPx(urx, ury) > -5.0f) continue;
                    if (views[r].evalDepthLayerGate(urx, ury, zr) <= 0.25f) continue;
                    Vec3 cR = views[r].albedo.sampleRGBBilinear(urx + views[r].texOffU, ury + views[r].texOffV);
                    samples.push_back({uvx, uvy, cR});
                    break;
                }
                if (samples.size() >= 1500) break;
            }

            if (samples.size() < 80) continue;

            auto evalLoss = [&](float du, float dv) -> double {
                double err = 0.0;
                for (const auto& s : samples) {
                    Vec3 cV = views[v].albedo.sampleRGBBilinear(s.u + du, s.v + dv);
                    float d = length(cV - s.refCol);
                    err += (d <= 0.18f) ? double(d * d) : double(0.18f * (2.0f * d - 0.18f)); // Huber loss
                }
                // Mild zero-shift prior so flat regions never drift
                return err / double(samples.size()) + 1e-4 * double(du * du + dv * dv);
            };

            float bestDu = 0.0f, bestDv = 0.0f;
            double baseLoss = evalLoss(0.0f, 0.0f);
            double bestLoss = baseLoss;

            // Coarse 0.75px search in [-3.0, +3.0] px
            for (float dv = -3.0f; dv <= 3.01f; dv += 0.75f) {
                for (float du = -3.0f; du <= 3.01f; du += 0.75f) {
                    double l = evalLoss(du, dv);
                    if (l < bestLoss) { bestLoss = l; bestDu = du; bestDv = dv; }
                }
            }
            // Fine 0.25px polish around coarse optimum
            float cDu = bestDu, cDv = bestDv;
            for (float dv = cDv - 0.75f; dv <= cDv + 0.76f; dv += 0.25f) {
                for (float du = cDu - 0.75f; du <= cDu + 0.76f; du += 0.25f) {
                    if (std::abs(du) > 3.25f || std::abs(dv) > 3.25f) continue;
                    double l = evalLoss(du, dv);
                    if (l < bestLoss) { bestLoss = l; bestDu = du; bestDv = dv; }
                }
            }

            views[v].texOffU = bestDu;
            views[v].texOffV = bestDv;
            aligned[v] = 1;
            log << "  Albedo seam aligned (" << views[v].name << "): shift=("
                << bestDu << "px, " << bestDv << "px), loss " << baseLoss << " -> " << bestLoss
                << " (n=" << samples.size() << ")\n";
        }
    }
}

// Harmonize per-view studio exposure/brightness against View 0 (Front) across overlapping 45-deg surfaces
// Eliminates subtle vertical skin/cloth brightness seams between Front and Right/Left views.
static void harmonizeViewExposure(
    const Mesh& m,
    std::vector<OrthoView>& views,
    float pxPerWorld,
    std::ostream& log
) {
    const int numViews = static_cast<int>(views.size());
    if (numViews < 2 || m.pos.empty()) return;
    int refView = -1;
    for (int v = 0; v < numViews; ++v) {
        if (!views[v].skipped) { refView = v; break; }
    }
    if (refView < 0) return;

    const float zEps = 0.045f;
    std::vector<uint8_t> calibrated(numViews, 0);
    std::vector<Vec3> gain(numViews, Vec3(1.0f, 1.0f, 1.0f));
    calibrated[refView] = 1;

    // 2 sweeps cover Front -> Right/Left -> Back
    for (int sweep = 0; sweep < 2; ++sweep) {
        for (int v = 0; v < numViews; ++v) {
            if (views[v].skipped || calibrated[v]) continue;
            double sumRef[3] = {0, 0, 0}, sumV[3] = {0, 0, 0};
            size_t count = 0;

            for (size_t i = 0; i < m.pos.size(); i += 2) {
                const Vec3& p = m.pos[i];
                const Vec3& ng = m.nrm[i];
                float cosV = dot(ng, views[v].toward);
                if (cosV <= 0.25f) continue;

                float uvx, uvy, zv;
                views[v].project(p, pxPerWorld, uvx, uvy, zv);
                int qw = views[v].albedo.w, qh = views[v].albedo.h;
                if (uvx < 4.0f || uvx >= float(qw - 5) || uvy < 4.0f || uvy >= float(qh - 5)) continue;
                int ix = std::clamp(int(std::round(uvx)), 0, qw - 1);
                int iy = std::clamp(int(std::round(uvy)), 0, qh - 1);
                if (zv < views[v].meshZBuf[static_cast<size_t>(iy) * qw + ix] - zEps) continue;
                if (views[v].sampleSDFPx(uvx, uvy) > -4.0f) continue;
                if (views[v].evalDepthLayerGate(uvx, uvy, zv) <= 0.25f) continue;

                // Look for an already-calibrated view that also cleanly sees vertex i
                for (int r = 0; r < numViews; ++r) {
                    if (!calibrated[r] || views[r].skipped) continue;
                    float cosR = dot(ng, views[r].toward);
                    if (cosR <= 0.25f) continue;
                    float urx, ury, zr;
                    views[r].project(p, pxPerWorld, urx, ury, zr);
                    int rqw = views[r].albedo.w, rqh = views[r].albedo.h;
                    if (urx < 4.0f || urx >= float(rqw - 5) || ury < 4.0f || ury >= float(rqh - 5)) continue;
                    int rix = std::clamp(int(std::round(urx)), 0, rqw - 1);
                    int riy = std::clamp(int(std::round(ury)), 0, rqh - 1);
                    if (zr < views[r].meshZBuf[static_cast<size_t>(riy) * rqw + rix] - zEps) continue;
                    if (views[r].sampleSDFPx(urx, ury) > -4.0f) continue;
                    if (views[r].evalDepthLayerGate(urx, ury, zr) <= 0.25f) continue;

                    Vec3 cV = views[v].albedo.sampleRGBBilinear(uvx, uvy);
                    Vec3 cR = views[r].albedo.sampleRGBBilinear(urx, ury);
                    cR = {cR.x * gain[r].x, cR.y * gain[r].y, cR.z * gain[r].z};
                    if (length(cV - cR) < 0.22f) {
                        sumV[0] += cV.x; sumV[1] += cV.y; sumV[2] += cV.z;
                        sumRef[0] += cR.x; sumRef[1] += cR.y; sumRef[2] += cR.z;
                        ++count;
                        break;
                    }
                }
            }

            if (count >= 120) {
                float gx = (sumV[0] > 1e-3) ? std::clamp(float(sumRef[0] / sumV[0]), 0.86f, 1.16f) : 1.0f;
                float gy = (sumV[1] > 1e-3) ? std::clamp(float(sumRef[1] / sumV[1]), 0.86f, 1.16f) : 1.0f;
                float gz = (sumV[2] > 1e-3) ? std::clamp(float(sumRef[2] / sumV[2]), 0.86f, 1.16f) : 1.0f;
                // Blend 75% toward matched exposure to preserve subtle natural shading
                gain[v] = {1.0f + 0.75f * (gx - 1.0f), 1.0f + 0.75f * (gy - 1.0f), 1.0f + 0.75f * (gz - 1.0f)};
                calibrated[v] = 1;
                auto& d = views[v].albedo.data;
                for (size_t k = 0; k < d.size(); k += 4) {
                    d[k + 0] = static_cast<uint8_t>(std::clamp(int(std::round(d[k + 0] * gain[v].x)), 0, 255));
                    d[k + 1] = static_cast<uint8_t>(std::clamp(int(std::round(d[k + 1] * gain[v].y)), 0, 255));
                    d[k + 2] = static_cast<uint8_t>(std::clamp(int(std::round(d[k + 2] * gain[v].z)), 0, 255));
                }
                log << "  Exposure harmonized (" << views[v].name << "): gain=("
                    << gain[v].x << "," << gain[v].y << "," << gain[v].z << ") n=" << count << "\n";
            }
        }
    }
}

static void pngWriteCallback(void* ctx, void* data, int size) {
    auto* out = static_cast<std::vector<uint8_t>*>(ctx);
    const auto* bytes = static_cast<const uint8_t*>(data);
    out->insert(out->end(), bytes, bytes + size);
}

static void computeVertexTangents(Mesh& m) {
    size_t nv = m.pos.size();
    std::vector<Vec3> tan1(nv, Vec3(0, 0, 0));
    std::vector<Vec3> tan2(nv, Vec3(0, 0, 0));
    for (size_t t = 0; t + 2 < m.idx.size(); t += 3) {
        uint32_t i0 = m.idx[t], i1 = m.idx[t + 1], i2 = m.idx[t + 2];
        const Vec3& p0 = m.pos[i0]; const Vec3& p1 = m.pos[i1]; const Vec3& p2 = m.pos[i2];
        const Vec2& w0 = m.uv[i0];  const Vec2& w1 = m.uv[i1];  const Vec2& w2 = m.uv[i2];
        Vec3 e1 = p1 - p0, e2 = p2 - p0;
        float x1 = w1.x - w0.x, x2 = w2.x - w0.x;
        float y1 = w1.y - w0.y, y2 = w2.y - w0.y;
        float denom = x1 * y2 - x2 * y1;
        if (std::abs(denom) < 1e-10f) continue;
        float r = 1.0f / denom;
        Vec3 sdir = (e1 * y2 - e2 * y1) * r;
        Vec3 tdir = (e2 * x1 - e1 * x2) * r;
        tan1[i0] += sdir; tan1[i1] += sdir; tan1[i2] += sdir;
        tan2[i0] += tdir; tan2[i1] += tdir; tan2[i2] += tdir;
    }
    m.tan.resize(nv);
    for (size_t i = 0; i < nv; ++i) {
        const Vec3& n = m.nrm[i];
        Vec3 t = tan1[i] - n * dot(n, tan1[i]);
        float tl = length(t);
        if (tl < 1e-6f) {
            Vec3 ref = (std::abs(n.y) < 0.9f) ? Vec3(0, 1, 0) : Vec3(1, 0, 0);
            t = normalize(cross(ref, n));
            m.tan[i] = {t.x, t.y, t.z, 1.0f};
        } else {
            t = t * (1.0f / tl);
            float w = (dot(cross(n, t), tan2[i]) < 0.0f) ? -1.0f : 1.0f;
            m.tan[i] = {t.x, t.y, t.z, w};
        }
    }
}

// Bake seam-free 2K/3K glTF 2.0 UV Texture Atlas (baseColorTexture) + Tangent-Space Normal Map (normalTexture)
static BakedAtlas bakeUVAtlasAndTextures(
    Mesh& mesh,
    const std::vector<OrthoView>& views,
    float pxPerWorld,
    bool useNormal,
    int texSize,
    std::ostream& log
) {
    BakedAtlas out;
    if (texSize < 256 || mesh.pos.empty() || mesh.idx.empty()) return out;

    const int numViews = static_cast<int>(views.size());
    const size_t nTris = mesh.idx.size() / 3;
    const float zEps = 0.032f;

    // 1) Assign each triangle to its cleanest non-occluded orthographic view chart (-1 = occluded/grazing)
    std::vector<int> triChart(nTris, -1);
    std::vector<int> activeList;
    for (int v = 0; v < numViews; ++v) {
        if (!views[v].skipped) activeList.push_back(v);
    }
    if (activeList.empty()) return out;

    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic)
    #endif
    for (int64_t t = 0; t < static_cast<int64_t>(nTris); ++t) {
        uint32_t i0 = mesh.idx[t * 3 + 0];
        uint32_t i1 = mesh.idx[t * 3 + 1];
        uint32_t i2 = mesh.idx[t * 3 + 2];
        const Vec3& p0 = mesh.pos[i0];
        const Vec3& p1 = mesh.pos[i1];
        const Vec3& p2 = mesh.pos[i2];
        Vec3 fn = normalize(cross(p1 - p0, p2 - p0));
        Vec3 pc = (p0 + p1 + p2) * (1.0f / 3.0f);

        int bestV = -1;
        float bestScore = 0.10f;
        for (int v : activeList) {
            const OrthoView& vw = views[v];
            float cosF = dot(fn, vw.toward);
            if (cosF <= 0.10f) continue;

            int qw = vw.albedo.w, qh = vw.albedo.h;
            auto pointOk = [&](const Vec3& pt) -> bool {
                float u, vv, z;
                vw.project(pt, pxPerWorld, u, vv, z);
                if (u < 1.0f || u >= float(qw - 2) || vv < 1.0f || vv >= float(qh - 2)) return false;
                int ix = std::clamp(int(std::round(u)), 0, qw - 1);
                int iy = std::clamp(int(std::round(vv)), 0, qh - 1);
                if (z < vw.meshZBuf[static_cast<size_t>(iy) * qw + ix] - zEps) return false;
                if (vw.sampleSDFPx(u, vv) > 2.0f) return false;
                if (vw.evalDepthLayerGate(u, vv, z) <= 0.05f) return false;
                return true;
            };
            if (!pointOk(pc)) continue;
            int vOk = int(pointOk(p0)) + int(pointOk(p1)) + int(pointOk(p2));
            if (vOk < 2) continue;

            float bonus = (vw.name == "Front" || vw.name == "Back") ? 0.03f : 0.0f;
            if (cosF + bonus > bestScore) {
                bestScore = cosF + bonus;
                bestV = v;
            }
        }
        triChart[t] = bestV;
    }

    // 1.5) 3 passes of triangle-edge-adjacency majority-vote smoothing to erase 1-triangle sawtooth
    // chart zippers along bracer/glove ridges, knuckles, inner legs, and cheek seams!
    {
        std::unordered_map<uint64_t, uint32_t> edgeOwner;
        edgeOwner.reserve(nTris * 3);
        std::vector<int32_t> triNbr(nTris * 3, -1);
        auto eKey = [](uint32_t a, uint32_t b) -> uint64_t {
            uint32_t lo = std::min(a, b), hi = std::max(a, b);
            return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
        };
        for (size_t t = 0; t < nTris; ++t) {
            uint32_t v[3] = {mesh.idx[t * 3 + 0], mesh.idx[t * 3 + 1], mesh.idx[t * 3 + 2]};
            for (int e = 0; e < 3; ++e) {
                uint64_t k = eKey(v[e], v[(e + 1) % 3]);
                auto it = edgeOwner.find(k);
                if (it == edgeOwner.end()) {
                    edgeOwner.emplace(k, static_cast<uint32_t>(t * 3 + e));
                } else {
                    uint32_t other = it->second;
                    size_t ot = other / 3;
                    int oe = static_cast<int>(other % 3);
                    triNbr[t * 3 + e] = static_cast<int32_t>(ot);
                    triNbr[ot * 3 + oe] = static_cast<int32_t>(t);
                }
            }
        }
        std::vector<int> nextChart = triChart;
        for (int pass = 0; pass < 3; ++pass) {
            #ifdef _OPENMP
            #pragma omp parallel for schedule(static)
            #endif
            for (int64_t t = 0; t < static_cast<int64_t>(nTris); ++t) {
                int c0 = (triNbr[t * 3 + 0] >= 0) ? triChart[triNbr[t * 3 + 0]] : -2;
                int c1 = (triNbr[t * 3 + 1] >= 0) ? triChart[triNbr[t * 3 + 1]] : -2;
                int c2 = (triNbr[t * 3 + 2] >= 0) ? triChart[triNbr[t * 3 + 2]] : -2;
                int maj = -2;
                if (c0 >= -1 && (c0 == c1 || c0 == c2)) maj = c0;
                else if (c1 >= -1 && c1 == c2) maj = c1;
                if (maj == -2 || maj == triChart[t]) { nextChart[t] = triChart[t]; continue; }
                if (maj < 0) {
                    // Only demote to unmapped strip if all 3 neighbors are unmapped
                    nextChart[t] = (c0 == -1 && c1 == -1 && c2 == -1) ? -1 : triChart[t];
                    continue;
                }
                // Verify triangle centroid & normal are reasonably visible in majority chart maj
                const OrthoView& vw = views[maj];
                const Vec3& p0 = mesh.pos[mesh.idx[t * 3 + 0]];
                const Vec3& p1 = mesh.pos[mesh.idx[t * 3 + 1]];
                const Vec3& p2 = mesh.pos[mesh.idx[t * 3 + 2]];
                Vec3 fn = normalize(cross(p1 - p0, p2 - p0));
                if (dot(fn, vw.toward) <= 0.07f) { nextChart[t] = triChart[t]; continue; }
                Vec3 pc = (p0 + p1 + p2) * (1.0f / 3.0f);
                float u, vv, z;
                vw.project(pc, pxPerWorld, u, vv, z);
                int qw = vw.albedo.w, qh = vw.albedo.h;
                if (u < 1.0f || u >= float(qw - 2) || vv < 1.0f || vv >= float(qh - 2)) { nextChart[t] = triChart[t]; continue; }
                int ix = std::clamp(int(std::round(u)), 0, qw - 1);
                int iy = std::clamp(int(std::round(vv)), 0, qh - 1);
                if (z < vw.meshZBuf[static_cast<size_t>(iy) * qw + ix] - zEps * 1.35f) { nextChart[t] = triChart[t]; continue; }
                if (vw.sampleSDFPx(u, vv) > 2.5f) { nextChart[t] = triChart[t]; continue; }
                if (vw.evalDepthLayerGate(u, vv, z) <= 0.05f) { nextChart[t] = triChart[t]; continue; }
                nextChart[t] = maj;
            }
            triChart.swap(nextChart);
        }
    }

    // 2) Compute tight per-view UV bounding boxes for assigned triangles
    std::vector<float> uMin(numViews, 1e9f), uMax(numViews, -1e9f), vMin(numViews, 1e9f), vMax(numViews, -1e9f);
    std::vector<size_t> chartTriCount(numViews, 0);
    size_t unmappedTris = 0;
    for (size_t t = 0; t < nTris; ++t) {
        int c = triChart[t];
        if (c < 0) { ++unmappedTris; continue; }
        ++chartTriCount[c];
        for (int k = 0; k < 3; ++k) {
            float u, vv, z;
            views[c].project(mesh.pos[mesh.idx[t * 3 + k]], pxPerWorld, u, vv, z);
            uMin[c] = std::min(uMin[c], u); uMax[c] = std::max(uMax[c], u);
            vMin[c] = std::min(vMin[c], vv); vMax[c] = std::max(vMax[c], vv);
        }
    }

    // Collect views that actually received triangles
    std::vector<int> usedViews;
    for (int v : activeList) {
        if (chartTriCount[v] > 0) usedViews.push_back(v);
    }

    // Atlas layout: top band = 2x2 (if <=4 active views) or 3x2 (if 5-6 active views); bottom band = packed strip for occluded tris
    const int W = texSize;
    const int H = texSize;
    const int stripH = (unmappedTris > 0) ? std::max(256, H / 4) : 0;
    const int mainH = H - stripH;
    const int gridCols = (usedViews.size() <= 4) ? 2 : 3;
    const int gridRows = (usedViews.size() <= 2) ? 1 : 2;
    const float tileW = float(W) / float(gridCols);
    const float tileH = float(mainH) / float(gridRows);
    const float padPx = 8.0f;

    struct ChartXform {
        float ox = 0, oy = 0, scale = 1.0f, u0 = 0, v0 = 0;
    };
    std::vector<ChartXform> xform(numViews);
    for (size_t idx = 0; idx < usedViews.size(); ++idx) {
        int v = usedViews[idx];
        int gx = static_cast<int>(idx) % gridCols;
        int gy = static_cast<int>(idx) / gridCols;
        float rx0 = gx * tileW + padPx;
        float ry0 = gy * tileH + padPx;
        float rw = std::max(16.0f, tileW - 2.0f * padPx);
        float rh = std::max(16.0f, tileH - 2.0f * padPx);
        float spanU = std::max(1.0f, uMax[v] - uMin[v]);
        float spanV = std::max(1.0f, vMax[v] - vMin[v]);
        float sc = std::min(rw / spanU, rh / spanV);
        float ox = rx0 + 0.5f * (rw - spanU * sc);
        float oy = ry0 + 0.5f * (rh - spanV * sc);
        xform[v] = {ox, oy, sc, uMin[v], vMin[v]};
    }

    // 3) Split mesh cleanly at UV chart seams (standard glTF 2.0) and assign UVs
    Mesh uvMesh;
    uvMesh.pos.reserve(mesh.pos.size() + mesh.pos.size() / 5 + unmappedTris * 3);
    uvMesh.nrm.reserve(uvMesh.pos.capacity());
    uvMesh.col.reserve(uvMesh.pos.capacity());
    uvMesh.uv.reserve(uvMesh.pos.capacity());
    uvMesh.idx.reserve(mesh.idx.size());

    std::unordered_map<uint64_t, uint32_t> seamMap;
    seamMap.reserve(mesh.pos.size() * 2);

    // Bottom packed strip cell sizing for unmapped (occluded/grazing) triangles
    int cellPx = 8;
    int stripCols = std::max(1, (W - 8) / cellPx);
    if (unmappedTris > 0 && stripH > 8) {
        double areaPerTri = double(W - 8) * double(stripH - 8) / double(unmappedTris);
        cellPx = std::clamp(int(std::floor(std::sqrt(areaPerTri * 2.0))), 3, 16);
        stripCols = std::max(1, (W - 8) / cellPx);
        int stripRows = std::max(1, (stripH - 8) / cellPx);
        while (size_t(stripCols) * size_t(stripRows) * 2 < unmappedTris && cellPx > 2) {
            --cellPx;
            stripCols = std::max(1, (W - 8) / cellPx);
            stripRows = std::max(1, (stripH - 8) / cellPx);
        }
    }
    size_t packedSlot = 0;
    const float invW = 1.0f / float(W);
    const float invH = 1.0f / float(H);

    for (size_t t = 0; t < nTris; ++t) {
        int c = triChart[t];
        uint32_t orig[3] = {mesh.idx[t * 3 + 0], mesh.idx[t * 3 + 1], mesh.idx[t * 3 + 2]};
        if (c >= 0) {
            const ChartXform& xf = xform[c];
            for (int k = 0; k < 3; ++k) {
                uint32_t ov = orig[k];
                uint64_t key = (static_cast<uint64_t>(ov) << 8) | static_cast<uint64_t>(c);
                auto it = seamMap.find(key);
                if (it != seamMap.end()) {
                    uvMesh.idx.push_back(it->second);
                } else {
                    float u, vv, z;
                    views[c].project(mesh.pos[ov], pxPerWorld, u, vv, z);
                    float au = (xf.ox + (u - xf.u0) * xf.scale) * invW;
                    float av = (xf.oy + (vv - xf.v0) * xf.scale) * invH;
                    uint32_t nvIdx = static_cast<uint32_t>(uvMesh.pos.size());
                    uvMesh.pos.push_back(mesh.pos[ov]);
                    uvMesh.nrm.push_back(mesh.nrm[ov]);
                    uvMesh.col.push_back(mesh.col[ov]);
                    uvMesh.uv.push_back({std::clamp(au, 0.0f, 1.0f), std::clamp(av, 0.0f, 1.0f)});
                    seamMap.emplace(key, nvIdx);
                    uvMesh.idx.push_back(nvIdx);
                }
            }
        } else {
            // Pack occluded/grazing triangle into a dedicated right-triangle half-cell in the bottom strip
            size_t cellIdx = packedSlot / 2;
            bool upper = (packedSlot % 2) == 0;
            ++packedSlot;
            int cx = static_cast<int>(cellIdx % static_cast<size_t>(stripCols));
            int cy = static_cast<int>(cellIdx / static_cast<size_t>(stripCols));
            float x0 = 4.0f + cx * float(cellPx);
            float y0 = float(mainH) + 4.0f + cy * float(cellPx);
            if (y0 + float(cellPx) > float(H - 2)) {
                y0 = float(H - 2 - cellPx);
                x0 = 4.0f + float((packedSlot * 7) % std::max(1, W - 8 - cellPx));
            }
            float pad = (cellPx >= 5) ? 0.85f : 0.35f;
            float ax, ay, bx, by, gx, gy;
            if (upper) {
                ax = x0 + pad; ay = y0 + pad;
                bx = x0 + float(cellPx) - pad; by = y0 + pad;
                gx = x0 + pad; gy = y0 + float(cellPx) - pad;
            } else {
                ax = x0 + float(cellPx) - pad; ay = y0 + float(cellPx) - pad;
                bx = x0 + pad; by = y0 + float(cellPx) - pad;
                gx = x0 + float(cellPx) - pad; gy = y0 + pad;
            }
            Vec2 uvs[3] = {
                {std::clamp(ax * invW, 0.0f, 1.0f), std::clamp(ay * invH, 0.0f, 1.0f)},
                {std::clamp(bx * invW, 0.0f, 1.0f), std::clamp(by * invH, 0.0f, 1.0f)},
                {std::clamp(gx * invW, 0.0f, 1.0f), std::clamp(gy * invH, 0.0f, 1.0f)}
            };
            for (int k = 0; k < 3; ++k) {
                uint32_t ov = orig[k];
                uint32_t nvIdx = static_cast<uint32_t>(uvMesh.pos.size());
                uvMesh.pos.push_back(mesh.pos[ov]);
                uvMesh.nrm.push_back(mesh.nrm[ov]);
                uvMesh.col.push_back(mesh.col[ov]);
                uvMesh.uv.push_back(uvs[k]);
                uvMesh.idx.push_back(nvIdx);
            }
        }
    }

    // Compute exact MikkTSpace-compatible glTF 2.0 tangents on the UV-split mesh
    computeVertexTangents(uvMesh);

    // 4) Rasterize every triangle into W x H Albedo + Tangent-Space Normal Map (multi-view blended per texel!)
    std::vector<uint8_t> albRGB(static_cast<size_t>(W) * H * 3, 128);
    std::vector<uint8_t> nrmRGB(static_cast<size_t>(W) * H * 3, 0);
    for (size_t i = 0; i < static_cast<size_t>(W) * H; ++i) {
        nrmRGB[i * 3 + 0] = 128;
        nrmRGB[i * 3 + 1] = 128;
        nrmRGB[i * 3 + 2] = 255;
    }
    std::vector<uint8_t> covered(static_cast<size_t>(W) * H, 0);

    const float zVisEps = 0.045f;
    const size_t nUvTris = uvMesh.idx.size() / 3;

    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 128)
    #endif
    for (int64_t t = 0; t < static_cast<int64_t>(nUvTris); ++t) {
        uint32_t i0 = uvMesh.idx[t * 3 + 0];
        uint32_t i1 = uvMesh.idx[t * 3 + 1];
        uint32_t i2 = uvMesh.idx[t * 3 + 2];

        float u0 = uvMesh.uv[i0].x * float(W), v0 = uvMesh.uv[i0].y * float(H);
        float u1 = uvMesh.uv[i1].x * float(W), v1 = uvMesh.uv[i1].y * float(H);
        float u2 = uvMesh.uv[i2].x * float(W), v2 = uvMesh.uv[i2].y * float(H);

        int minX = std::max(0, static_cast<int>(std::floor(std::min({u0, u1, u2}))));
        int maxX = std::min(W - 1, static_cast<int>(std::ceil(std::max({u0, u1, u2}))));
        int minY = std::max(0, static_cast<int>(std::floor(std::min({v0, v1, v2}))));
        int maxY = std::min(H - 1, static_cast<int>(std::ceil(std::max({v0, v1, v2}))));

        float denom = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2);
        if (std::abs(denom) < 1e-6f) continue;
        float invDenom = 1.0f / denom;

        const Vec3& p0 = uvMesh.pos[i0]; const Vec3& p1 = uvMesh.pos[i1]; const Vec3& p2 = uvMesh.pos[i2];
        const Vec3& n0 = uvMesh.nrm[i0]; const Vec3& n1 = uvMesh.nrm[i1]; const Vec3& n2 = uvMesh.nrm[i2];
        const Vec3& c0 = uvMesh.col[i0]; const Vec3& c1 = uvMesh.col[i1]; const Vec3& c2 = uvMesh.col[i2];
        const Vec4& t0 = uvMesh.tan[i0]; const Vec4& t1 = uvMesh.tan[i1]; const Vec4& t2 = uvMesh.tan[i2];

        for (int py = minY; py <= maxY; ++py) {
            for (int px = minX; px <= maxX; ++px) {
                float fx = px + 0.5f, fy = py + 0.5f;
                float w0 = ((v1 - v2) * (fx - u2) + (u2 - u1) * (fy - v2)) * invDenom;
                float w1 = ((v2 - v0) * (fx - u2) + (u0 - u2) * (fy - v2)) * invDenom;
                float w2 = 1.0f - w0 - w1;
                if (w0 < -0.02f || w1 < -0.02f || w2 < -0.02f) continue;

                // Clamp slight edge-padding barycentrics inside triangle
                float cw0 = std::max(0.0f, w0), cw1 = std::max(0.0f, w1), cw2 = std::max(0.0f, w2);
                float csum = cw0 + cw1 + cw2;
                if (csum > 1e-6f) { cw0 /= csum; cw1 /= csum; cw2 /= csum; }

                Vec3 p  = p0 * cw0 + p1 * cw1 + p2 * cw2;
                Vec3 ng = normalize(n0 * cw0 + n1 * cw1 + n2 * cw2);

                Vec3 colAcc(0, 0, 0);
                float colW = 0.0f;
                Vec3 nrmAcc = ng * 0.25f;
                float nrmW = 0.25f;

                if (triChart[t] >= 0) {
                    struct TexSample {
                        int v;
                        Vec3 col;
                        Vec3 wn;
                        float cosA;
                        float baseW;
                        float baseWN;
                        float wC;
                        float wN;
                        bool hasN;
                    };
                    TexSample samples[6];
                    int nSamples = 0;
                    int bestS = 0;
                    float bestW = -1.0f;

                    for (int v : activeList) {
                        if (nSamples >= 6) break;
                        const OrthoView& vw = views[v];
                        float cosA = dot(ng, vw.toward);
                        if (cosA <= 0.06f) continue;
                        float pu, pv, pz;
                        vw.project(p, pxPerWorld, pu, pv, pz);
                        int qw = vw.albedo.w, qh = vw.albedo.h;
                        if (pu < 0.0f || pu >= float(qw - 1) || pv < 0.0f || pv >= float(qh - 1)) continue;
                        int ix = std::clamp(int(std::round(pu)), 0, qw - 1);
                        int iy = std::clamp(int(std::round(pv)), 0, qh - 1);
                        if (pz < vw.meshZBuf[static_cast<size_t>(iy) * qw + ix] - zVisEps) continue;
                        float d2d = vw.sampleSDFPx(pu, pv);
                        if (d2d > 0.5f) continue;

                        float rimW = smoothstep(0.0f, -5.0f, d2d);
                        float rimFactor = 0.05f + 0.95f * rimW;
                        float depthGate = vw.evalDepthLayerGate(pu, pv, pz);
                        if (depthGate <= 1e-4f) continue;

                        // Anti-Ink-Outline Interior Cliff Gate: on steep interior depth drops (e.g. dark 2D ink
                        // contours bordering fingers over thighs), suppress grazing albedo contamination so clean
                        // interior finger skin/glove color diffuses smoothly onto inner finger walls!
                        float cliffGate = 1.0f;
                        if (vw.hasDepth && d2d <= -6.0f && cosA < 0.72f) {
                            float dW = vw.sampleDepthMax01(pu, pv);
                            float d0 = vw.sampleDepth01(pu, pv);
                            float drop = dW - d0;
                            if (drop > 0.07f) {
                                float pDrop = smoothstep(0.07f, 0.16f, drop);
                                float pGraz = smoothstep(0.72f, 0.22f, cosA);
                                cliffGate = 1.0f - 0.96f * (pDrop * pGraz);
                            }
                        }
                        if (cliffGate < 0.10f) continue;

                        float canon = (vw.name == "Front" || vw.name == "Back") ? 1.18f : 1.0f;
                        bool hasN = false;
                        Vec3 wnSample(0, 0, 0);
                        if (useNormal && vw.hasNormal) {
                            Vec3 wn = vw.sampleWorldNormal(pu + vw.texOffU, pv + vw.texOffV);
                            if (dot(wn, ng) > 0.0f) {
                                hasN = true;
                                wnSample = wn;
                            }
                        }
                        Vec3 cSample = vw.albedo.sampleRGBBilinear(pu + vw.texOffU, pv + vw.texOffV);
                        float baseW  = std::pow(cosA, 3.0f) * rimFactor * depthGate * cliffGate * canon;
                        float baseWN = std::pow(cosA, 2.5f) * rimFactor * depthGate * cliffGate * canon;
                        samples[nSamples++] = {v, cSample, wnSample, cosA, baseW, baseWN, baseW, baseWN, hasN};
                    }

                    // Visible-Owner Normal Gate: only suppress misprojected view samples when the
                    // perpendicular owner view is ALSO visible (unoccluded) at this 3D surface point!
                    for (int k = 0; k < nSamples; ++k) {
                        float ownGate = 1.0f;
                        if (samples[k].hasN && nSamples > 1) {
                            const Vec3& wn = samples[k].wn;
                            float cosSelf = std::max(0.0f, dot(wn, views[samples[k].v].toward));
                            float maxOther = cosSelf;
                            for (int j = 0; j < nSamples; ++j) {
                                maxOther = std::max(maxOther, dot(wn, views[samples[j].v].toward));
                            }
                            float ownRatio = cosSelf / std::max(maxOther, 1e-4f);
                            float misproj = std::max(0.0f, samples[k].cosA - cosSelf);
                            if (ownRatio < 0.96f && misproj > 0.10f) {
                                float pOwn = smoothstep(0.96f, 0.86f, ownRatio);
                                float pMis = smoothstep(0.10f, 0.24f, misproj);
                                ownGate = 1.0f - 0.995f * (pOwn * pMis);
                            }
                        }
                        samples[k].wC = samples[k].baseW * ownGate;
                        samples[k].wN = samples[k].baseWN * ownGate;
                        if (samples[k].wC > bestW) { bestW = samples[k].wC; bestS = k; }
                    }

                    // Bilateral photometric-agreement fusion: smooth seamless blend where views agree,
                    // while suppressing grazing misaligned decals (e.g. side-profile eye/strap doubling)
                    if (nSamples > 0) {
                        const Vec3& cDom = samples[bestS].col;
                        constexpr float inv2SigmaC2 = 1.0f / (2.0f * 0.14f * 0.14f);
                        for (int k = 0; k < nSamples; ++k) {
                            float agree = 1.0f;
                            if (k != bestS) {
                                Vec3 dc = samples[k].col - cDom;
                                agree = std::exp(-dot(dc, dc) * inv2SigmaC2);
                            }
                            float wcEff = samples[k].wC * agree;
                            colAcc += samples[k].col * wcEff;
                            colW += wcEff;
                            if (samples[k].hasN) {
                                float wnEff = samples[k].wN * (0.25f + 0.75f * agree);
                                nrmAcc += samples[k].wn * wnEff;
                                nrmW += wnEff;
                            }
                        }
                    }
                }

                Vec3 finalCol = (colW > 1e-6f) ? (colAcc * (1.0f / colW)) : (c0 * cw0 + c1 * cw1 + c2 * cw2);
                size_t pidx = static_cast<size_t>(py) * W + px;
                albRGB[pidx * 3 + 0] = static_cast<uint8_t>(std::clamp(int(std::round(finalCol.x * 255.0f)), 0, 255));
                albRGB[pidx * 3 + 1] = static_cast<uint8_t>(std::clamp(int(std::round(finalCol.y * 255.0f)), 0, 255));
                albRGB[pidx * 3 + 2] = static_cast<uint8_t>(std::clamp(int(std::round(finalCol.z * 255.0f)), 0, 255));

                if (useNormal) {
                    Vec3 worldN = normalize(nrmAcc * (1.0f / std::max(nrmW, 1e-6f)));
                    Vec3 tg = {t0.x * cw0 + t1.x * cw1 + t2.x * cw2,
                               t0.y * cw0 + t1.y * cw1 + t2.y * cw2,
                               t0.z * cw0 + t1.z * cw1 + t2.z * cw2};
                    tg = tg - ng * dot(ng, tg);
                    float tgl = length(tg);
                    if (tgl > 1e-6f) {
                        tg = tg * (1.0f / tgl);
                        float tw = (t0.w * cw0 + t1.w * cw1 + t2.w * cw2) >= 0.0f ? 1.0f : -1.0f;
                        Vec3 bg = cross(ng, tg) * tw;
                        Vec3 tn = normalize(Vec3(dot(worldN, tg), dot(worldN, bg), std::max(0.10f, dot(worldN, ng))));
                        nrmRGB[pidx * 3 + 0] = static_cast<uint8_t>(std::clamp(int(std::round((tn.x * 0.5f + 0.5f) * 255.0f)), 0, 255));
                        nrmRGB[pidx * 3 + 1] = static_cast<uint8_t>(std::clamp(int(std::round((tn.y * 0.5f + 0.5f) * 255.0f)), 0, 255));
                        nrmRGB[pidx * 3 + 2] = static_cast<uint8_t>(std::clamp(int(std::round((tn.z * 0.5f + 0.5f) * 255.0f)), 0, 255));
                    }
                }
                covered[pidx] = 1;
            }
        }
    }

    // 5) 6-pixel BFS gutter edge-dilation on both baked atlases so mipmaps & bilinear filtering never bleed black seams
    {
        std::vector<int8_t> dist(static_cast<size_t>(W) * H, -1);
        std::vector<int> q;
        q.reserve(static_cast<size_t>(W) * H / 2);
        for (size_t i = 0; i < covered.size(); ++i) {
            if (covered[i]) { dist[i] = 0; q.push_back(static_cast<int>(i)); }
        }
        const int dx4[4] = {-1, 1, 0, 0};
        const int dy4[4] = {0, 0, -1, 1};
        for (size_t head = 0; head < q.size(); ++head) {
            int cur = q[head];
            int8_t d = dist[cur];
            if (d >= 6) continue;
            int cx = cur % W, cy = cur / W;
            for (int k = 0; k < 4; ++k) {
                int nx = cx + dx4[k], ny = cy + dy4[k];
                if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
                size_t ni = static_cast<size_t>(ny) * W + nx;
                if (dist[ni] >= 0) continue;
                dist[ni] = static_cast<int8_t>(d + 1);
                albRGB[ni * 3 + 0] = albRGB[cur * 3 + 0];
                albRGB[ni * 3 + 1] = albRGB[cur * 3 + 1];
                albRGB[ni * 3 + 2] = albRGB[cur * 3 + 2];
                if (useNormal) {
                    nrmRGB[ni * 3 + 0] = nrmRGB[cur * 3 + 0];
                    nrmRGB[ni * 3 + 1] = nrmRGB[cur * 3 + 1];
                    nrmRGB[ni * 3 + 2] = nrmRGB[cur * 3 + 2];
                }
                q.push_back(static_cast<int>(ni));
            }
        }
    }

    // 6) Encode PNGs directly to memory (zero temp files)
    out.size = W;
    stbi_write_png_compression_level = 6;
    stbi_write_png_to_func(pngWriteCallback, &out.albedoPng, W, H, 3, albRGB.data(), W * 3);
    if (useNormal) {
        stbi_write_png_to_func(pngWriteCallback, &out.normalPng, W, H, 3, nrmRGB.data(), W * 3);
    }

    log << "  UV Atlas baked (" << W << "x" << H << "): " << usedViews.size() << " view charts, "
        << unmappedTris << "/" << nTris << " occluded/grazing tris packed, "
        << "albedoPNG=" << (out.albedoPng.size() / 1024) << "KB";
    if (!out.normalPng.empty()) log << ", normalPNG=" << (out.normalPng.size() / 1024) << "KB";
    log << ", seamVerts=" << uvMesh.pos.size() << "\n";

    mesh = std::move(uvMesh);
    return out;
}

static bool writeGLB(const std::string& path, const Mesh& m, const BakedAtlas* atlas = nullptr) {
    size_t nv = m.pos.size();
    size_t ni = m.idx.size();
    if (nv == 0 || ni == 0) return false;

    const bool hasTex = (atlas != nullptr && atlas->valid() && m.uv.size() == nv);
    const bool hasNormalTex = (hasTex && !atlas->normalPng.empty() && m.tan.size() == nv);

    Vec3 pmin(1e9f, 1e9f, 1e9f), pmax(-1e9f, -1e9f, -1e9f);
    for (const auto& p : m.pos) {
        pmin.x = std::min(pmin.x, p.x); pmin.y = std::min(pmin.y, p.y); pmin.z = std::min(pmin.z, p.z);
        pmax.x = std::max(pmax.x, p.x); pmax.y = std::max(pmax.y, p.y); pmax.z = std::max(pmax.z, p.z);
    }

    std::vector<uint8_t> bin;
    auto appendAligned = [&](const void* src, size_t nbytes) -> size_t {
        while (bin.size() % 4 != 0) bin.push_back(0);
        size_t off = bin.size();
        const auto* ptr = static_cast<const uint8_t*>(src);
        bin.insert(bin.end(), ptr, ptr + nbytes);
        while (bin.size() % 4 != 0) bin.push_back(0);
        return off;
    };

    size_t posBytes = nv * 3 * sizeof(float);
    size_t nrmBytes = nv * 3 * sizeof(float);
    size_t idxBytes = ni * sizeof(uint32_t);
    size_t posOff = appendAligned(m.pos.data(), posBytes);
    size_t nrmOff = appendAligned(m.nrm.data(), nrmBytes);

    std::ostringstream js;
    if (hasTex) {
        size_t uvBytes = nv * 2 * sizeof(float);
        size_t uvOff = appendAligned(m.uv.data(), uvBytes);
        size_t tanBytes = hasNormalTex ? (nv * 4 * sizeof(float)) : 0;
        size_t tanOff = hasNormalTex ? appendAligned(m.tan.data(), tanBytes) : 0;
        size_t idxOff = appendAligned(m.idx.data(), idxBytes);
        size_t albPngOff = appendAligned(atlas->albedoPng.data(), atlas->albedoPng.size());
        size_t nrmPngOff = hasNormalTex ? appendAligned(atlas->normalPng.data(), atlas->normalPng.size()) : 0;
        size_t binLen = bin.size();

        int bvIdx = 0;
        int bvPos = bvIdx++, bvNrm = bvIdx++, bvUv = bvIdx++;
        int bvTan = hasNormalTex ? bvIdx++ : -1;
        int bvInd = bvIdx++;
        int bvAlbImg = bvIdx++;
        int bvNrmImg = hasNormalTex ? bvIdx++ : -1;

        int accIdx = 0;
        int accPos = accIdx++, accNrm = accIdx++, accUv = accIdx++;
        int accTan = hasNormalTex ? accIdx++ : -1;
        int accInd = accIdx++;

        js << "{"
           << "\"asset\":{\"version\":\"2.0\",\"generator\":\"banana2mesh\"},"
           << "\"scene\":0,\"scenes\":[{\"nodes\":[0]}],"
           << "\"nodes\":[{\"mesh\":0,\"name\":\"banana2mesh_asset\"}],"
           << "\"samplers\":[{\"magFilter\":9729,\"minFilter\":9987,\"wrapS\":33071,\"wrapT\":33071}],"
           << "\"images\":["
           << "{\"bufferView\":" << bvAlbImg << ",\"mimeType\":\"image/png\"}";
        if (hasNormalTex) {
            js << ",{\"bufferView\":" << bvNrmImg << ",\"mimeType\":\"image/png\"}";
        }
        js << "],\"textures\":[{\"sampler\":0,\"source\":0}";
        if (hasNormalTex) {
            js << ",{\"sampler\":0,\"source\":1}";
        }
        js << "],\"materials\":[{\"name\":\"mat_default\",\"pbrMetallicRoughness\":{"
           << "\"baseColorTexture\":{\"index\":0},\"metallicFactor\":0.08,\"roughnessFactor\":0.55}";
        if (hasNormalTex) {
            js << ",\"normalTexture\":{\"index\":1,\"scale\":1.0}";
        }
        js << "}],\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":" << accPos
           << ",\"NORMAL\":" << accNrm << ",\"TEXCOORD_0\":" << accUv;
        if (hasNormalTex) js << ",\"TANGENT\":" << accTan;
        js << "},\"indices\":" << accInd << ",\"material\":0}]}],"
           << "\"buffers\":[{\"byteLength\":" << binLen << "}],"
           << "\"bufferViews\":["
           << "{\"buffer\":0,\"byteOffset\":" << posOff << ",\"byteLength\":" << posBytes << ",\"target\":34962},"
           << "{\"buffer\":0,\"byteOffset\":" << nrmOff << ",\"byteLength\":" << nrmBytes << ",\"target\":34962},"
           << "{\"buffer\":0,\"byteOffset\":" << uvOff << ",\"byteLength\":" << uvBytes << ",\"target\":34962},";
        if (hasNormalTex) {
            js << "{\"buffer\":0,\"byteOffset\":" << tanOff << ",\"byteLength\":" << tanBytes << ",\"target\":34962},";
        }
        js << "{\"buffer\":0,\"byteOffset\":" << idxOff << ",\"byteLength\":" << idxBytes << ",\"target\":34963},"
           << "{\"buffer\":0,\"byteOffset\":" << albPngOff << ",\"byteLength\":" << atlas->albedoPng.size() << "}";
        if (hasNormalTex) {
            js << ",{\"buffer\":0,\"byteOffset\":" << nrmPngOff << ",\"byteLength\":" << atlas->normalPng.size() << "}";
        }
        js << "],\"accessors\":["
           << "{\"bufferView\":" << bvPos << ",\"componentType\":5126,\"count\":" << nv << ",\"type\":\"VEC3\",\"min\":["
           << pmin.x << "," << pmin.y << "," << pmin.z << "],\"max\":[" << pmax.x << "," << pmax.y << "," << pmax.z << "]},"
           << "{\"bufferView\":" << bvNrm << ",\"componentType\":5126,\"count\":" << nv << ",\"type\":\"VEC3\"},"
           << "{\"bufferView\":" << bvUv << ",\"componentType\":5126,\"count\":" << nv << ",\"type\":\"VEC2\"},";
        if (hasNormalTex) {
            js << "{\"bufferView\":" << bvTan << ",\"componentType\":5126,\"count\":" << nv << ",\"type\":\"VEC4\"},";
        }
        js << "{\"bufferView\":" << bvInd << ",\"componentType\":5125,\"count\":" << ni << ",\"type\":\"SCALAR\"}"
           << "]}";
    } else {
        size_t colBytes = nv * 3 * sizeof(float);
        std::vector<Vec3> linCol(nv);
        auto srgbToLin = [](float c) -> float {
            return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.2f);
        };
        for (size_t i = 0; i < nv; ++i) {
            linCol[i] = {srgbToLin(m.col[i].x), srgbToLin(m.col[i].y), srgbToLin(m.col[i].z)};
        }
        size_t colOff = appendAligned(linCol.data(), colBytes);
        size_t idxOff = appendAligned(m.idx.data(), idxBytes);
        size_t binLen = bin.size();

        js << "{"
           << "\"asset\":{\"version\":\"2.0\",\"generator\":\"banana2mesh\"},"
           << "\"scene\":0,\"scenes\":[{\"nodes\":[0]}],"
           << "\"nodes\":[{\"mesh\":0,\"name\":\"banana2mesh_asset\"}],"
           << "\"materials\":[{\"name\":\"mat_default\",\"pbrMetallicRoughness\":{\"metallicFactor\":0.15,\"roughnessFactor\":0.55}}],"
           << "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1,\"COLOR_0\":2},\"indices\":3,\"material\":0}]}],"
           << "\"buffers\":[{\"byteLength\":" << binLen << "}],"
           << "\"bufferViews\":["
           << "{\"buffer\":0,\"byteOffset\":" << posOff << ",\"byteLength\":" << posBytes << ",\"target\":34962},"
           << "{\"buffer\":0,\"byteOffset\":" << nrmOff << ",\"byteLength\":" << nrmBytes << ",\"target\":34962},"
           << "{\"buffer\":0,\"byteOffset\":" << colOff << ",\"byteLength\":" << colBytes << ",\"target\":34962},"
           << "{\"buffer\":0,\"byteOffset\":" << idxOff << ",\"byteLength\":" << idxBytes << ",\"target\":34963}"
           << "],"
           << "\"accessors\":["
           << "{\"bufferView\":0,\"componentType\":5126,\"count\":" << nv << ",\"type\":\"VEC3\",\"min\":["
           << pmin.x << "," << pmin.y << "," << pmin.z << "],\"max\":[" << pmax.x << "," << pmax.y << "," << pmax.z << "]},"
           << "{\"bufferView\":1,\"componentType\":5126,\"count\":" << nv << ",\"type\":\"VEC3\"},"
           << "{\"bufferView\":2,\"componentType\":5126,\"count\":" << nv << ",\"type\":\"VEC3\"},"
           << "{\"bufferView\":3,\"componentType\":5125,\"count\":" << ni << ",\"type\":\"SCALAR\"}"
           << "]}";
    }

    std::string jsonStr = js.str();
    while (jsonStr.size() % 4 != 0) jsonStr.push_back(' ');

    uint32_t totalLen = static_cast<uint32_t>(12 + 8 + jsonStr.size() + 8 + bin.size());
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;

    auto writeU32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
    writeU32(0x46546C67); // "glTF"
    writeU32(2);          // version 2
    writeU32(totalLen);
    writeU32(static_cast<uint32_t>(jsonStr.size()));
    writeU32(0x4E4F534A); // "JSON"
    out.write(jsonStr.data(), jsonStr.size());
    writeU32(static_cast<uint32_t>(bin.size()));
    writeU32(0x004E4942); // "BIN\0"
    out.write(reinterpret_cast<const char*>(bin.data()), bin.size());
    return true;
}

static void keepSignificantComponents(Mesh& m, std::ostream& log, size_t minVerts = 200) {
    size_t nv = m.pos.size();
    if (nv == 0 || m.idx.empty()) return;
    std::vector<std::vector<uint32_t>> adj(nv);
    for (size_t t = 0; t + 2 < m.idx.size(); t += 3) {
        uint32_t a = m.idx[t], b = m.idx[t + 1], c = m.idx[t + 2];
        adj[a].push_back(b); adj[a].push_back(c);
        adj[b].push_back(a); adj[b].push_back(c);
        adj[c].push_back(a); adj[c].push_back(b);
    }
    std::vector<int32_t> comp(nv, -1);
    std::vector<size_t> compSizes;
    std::vector<uint32_t> q;
    size_t bestCount = 0;
    int32_t bestComp = 0;
    int32_t curComp = 0;
    for (size_t i = 0; i < nv; ++i) {
        if (comp[i] != -1) continue;
        q.clear();
        q.push_back(static_cast<uint32_t>(i));
        comp[i] = curComp;
        for (size_t head = 0; head < q.size(); ++head) {
            for (uint32_t nb : adj[q[head]]) {
                if (comp[nb] == -1) {
                    comp[nb] = curComp;
                    q.push_back(nb);
                }
            }
        }
        compSizes.push_back(q.size());
        if (q.size() > bestCount) {
            bestCount = q.size();
            bestComp = curComp;
        }
        ++curComp;
    }
    if (curComp <= 1) return;

    // Keep largest component + genuine disjoint sub-parts (boots, bracers, twin pigtails) while pruning specks
    size_t threshold = std::max(minVerts, bestCount / 80);
    std::vector<uint8_t> keepComp(static_cast<size_t>(curComp), 0);
    int keptCount = 0;
    for (int32_t c = 0; c < curComp; ++c) {
        if (c == bestComp || compSizes[static_cast<size_t>(c)] >= threshold) {
            keepComp[static_cast<size_t>(c)] = 1;
            ++keptCount;
        }
    }
    if (keptCount == curComp) return;

    std::vector<int32_t> remap(nv, -1);
    std::vector<Vec3> newPos;
    newPos.reserve(nv);
    for (size_t i = 0; i < nv; ++i) {
        if (keepComp[static_cast<size_t>(comp[i])]) {
            remap[i] = static_cast<int32_t>(newPos.size());
            newPos.push_back(m.pos[i]);
        }
    }
    std::vector<uint32_t> newIdx;
    newIdx.reserve(m.idx.size());
    for (size_t t = 0; t + 2 < m.idx.size(); t += 3) {
        int32_t a = remap[m.idx[t]], b = remap[m.idx[t + 1]], c = remap[m.idx[t + 2]];
        if (a >= 0 && b >= 0 && c >= 0) {
            newIdx.push_back(a); newIdx.push_back(b); newIdx.push_back(c);
        }
    }
    log << "Component cleanup: kept " << keptCount << "/" << curComp << " components ("
        << newPos.size() << "/" << nv << " verts)\n";
    m.pos.swap(newPos);
    m.idx.swap(newIdx);
}

static void blurSDF3D(std::vector<float>& sdf, int nx, int ny, int nz, int passes = 1, float sideW = 0.20f) {
    if (passes <= 0) return;
    const float centerW = 1.0f - 2.0f * sideW;
    std::vector<float> tmp(sdf.size());
    auto id = [&](int x, int y, int z) -> size_t {
        return (static_cast<size_t>(z) * ny + y) * nx + x;
    };
    for (int p = 0; p < passes; ++p) {
        // Separable binomial kernel: smooths voxel terraces without eroding thin tips or finger gaps
        // X pass
        #ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic)
        #endif
        for (int z = 0; z < nz; ++z) {
            for (int y = 0; y < ny; ++y) {
                for (int x = 0; x < nx; ++x) {
                    float a = sdf[id(std::max(0, x - 1), y, z)];
                    float b = sdf[id(x, y, z)];
                    float c = sdf[id(std::min(nx - 1, x + 1), y, z)];
                    tmp[id(x, y, z)] = sideW * a + centerW * b + sideW * c;
                }
            }
        }
        // Y pass
        #ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic)
        #endif
        for (int z = 0; z < nz; ++z) {
            for (int y = 0; y < ny; ++y) {
                for (int x = 0; x < nx; ++x) {
                    float a = tmp[id(x, std::max(0, y - 1), z)];
                    float b = tmp[id(x, y, z)];
                    float c = tmp[id(x, std::min(ny - 1, y + 1), z)];
                    sdf[id(x, y, z)] = sideW * a + centerW * b + sideW * c;
                }
            }
        }
        // Z pass
        #ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic)
        #endif
        for (int z = 0; z < nz; ++z) {
            for (int y = 0; y < ny; ++y) {
                for (int x = 0; x < nx; ++x) {
                    float a = sdf[id(x, y, std::max(0, z - 1))];
                    float b = sdf[id(x, y, z)];
                    float c = sdf[id(x, y, std::min(nz - 1, z + 1))];
                    tmp[id(x, y, z)] = sideW * a + centerW * b + sideW * c;
                }
            }
        }
        sdf.swap(tmp);
    }
}

struct Config {
    std::string albedoPath;
    std::string normalPath;
    std::string depthPath;
    std::string calibRefPath;
    std::string skipViewsCsv;
    std::string outPrefix = "output/asset";
    int grid = 224;
    float depthCarveWeight = 0.35f;
    std::string layout = "auto";
    int sdfBlurPasses = 2;
    int smoothIters = 6;
    float relief = 0.005f;
    float sdfOffset = 0.0f;
    int refineIters = 4;
    int normalAlignIters = 3; // Closed-loop iterative normal-tangent alignment outer passes (0 disables)
    int adaptiveSubdiv = -1; // -1 = auto (0 with UV baking, 2 for vertex-color mode)
    int texSize = -1;        // -1 = auto (2048 for <=2K, 3072 for 4K/8K; 0 disables UV texture baking)
    bool noObj = false;
    bool jsonMode = false;
};

static void printUsage(std::ostream& os) {
    os << "Usage:\n"
       << "  banana2mesh --albedo <path> [options]\n\n"
       << "Options:\n"
       << "  --albedo <path>              Orthographic RGBA albedo sheet (required)\n"
       << "  --normal <path|none>         Orthographic camera-space normal sheet (optional)\n"
       << "  --depth <path|none>          Orthographic depth sheet (optional)\n"
       << "  --calib-ref <path|none>      Reference RGBA albedo sheet for shared world calibration\n"
       << "  --skip-views <csv>           Comma-separated view names to exclude (e.g. bottom or top,bottom)\n"
       << "  --out <prefix>               Output file prefix (default: output/asset)\n"
       << "  --grid <int>                 Voxel SDF resolution N (default: 224)\n"
       << "  --depth-carve <float>        Depth carving weight (default: 0.35)\n"
       << "  --layout <auto|4view|6view>  Sheet layout (default: auto)\n"
       << "  --sdf-blur <int>             3D Gaussian SDF blur passes (default: 1)\n"
       << "  --smooth <int>               Taubin smoothing iterations (default: 4)\n"
       << "  --relief <float>             Normal-guided micro-relief amplitude (default: 0.005; 0 disables)\n"
       << "  --refine-iters <int>         Gauss-Newton silhouette+MVS refinement iterations (default: 4; 0 disables)\n"
       << "  --normal-align-iters <int>   Closed-loop normal-tangent alignment passes (default: 3; 0 disables)\n"
       << "  --adaptive-subdiv <int>      Adaptive high-gradient Red-Green subdivision passes (default: auto)\n"
       << "  --tex-size <int>             Baked UV albedo+normal atlas size (default: auto 2048/3072; 0 = vertex colors)\n"
       << "  --no-obj                     Skip writing .obj (write .glb only)\n"
       << "  --json                       Print single JSON summary to stdout (logs to stderr)\n"
       << "  -h, --help                   Show this help message\n\n"
       << "Positional fallback:\n"
       << "  banana2mesh <albedo.png> <normal.png|none> <depth.png|none> [out_prefix] [grid] [depth_carve] [layout]\n";
}

static bool parseArgs(int argc, char** argv, Config& cfg, bool& showHelp) {
    showHelp = false;
    if (argc < 2) {
        printUsage(std::cerr);
        return false;
    }

    std::string firstArg = argv[1];
    if (firstArg == "-h" || firstArg == "--help") {
        showHelp = true;
        return true;
    }

    // Positional fallback if first argument does not start with '-'
    if (!firstArg.empty() && firstArg[0] != '-') {
        cfg.albedoPath = argv[1];
        if (argc >= 3) cfg.normalPath = argv[2];
        if (argc >= 4) cfg.depthPath  = argv[3];
        if (argc >= 5) cfg.outPrefix  = argv[4];
        if (argc >= 6) cfg.grid       = std::stoi(argv[5]);
        if (argc >= 7) cfg.depthCarveWeight = std::stof(argv[6]);
        if (argc >= 8) cfg.layout     = argv[7];
    } else {
        auto needVal = [&](int& i, const std::string& flag) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                return nullptr;
            }
            return argv[++i];
        };

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "-h" || arg == "--help") {
                showHelp = true;
                return true;
            } else if (arg == "--albedo") {
                const char* v = needVal(i, arg);
                if (!v) return false;
                cfg.albedoPath = v;
            } else if (arg == "--normal") {
                const char* v = needVal(i, arg);
                if (!v) return false;
                cfg.normalPath = v;
            } else if (arg == "--depth") {
                const char* v = needVal(i, arg);
                if (!v) return false;
                cfg.depthPath = v;
            } else if (arg == "--calib-ref") {
                const char* v = needVal(i, arg);
                if (!v) return false;
                cfg.calibRefPath = v;
            } else if (arg == "--skip-views") {
                const char* v = needVal(i, arg);
                if (!v) return false;
                cfg.skipViewsCsv = v;
            } else if (arg == "--out") {
                const char* v = needVal(i, arg);
                if (!v) return false;
                cfg.outPrefix = v;
            } else if (arg == "--grid") {
                const char* v = needVal(i, arg);
                if (!v) return false;
                cfg.grid = std::stoi(v);
            } else if (arg == "--depth-carve") {
                const char* v = needVal(i, arg);
                if (!v) return false;
                cfg.depthCarveWeight = std::stof(v);
            } else if (arg == "--layout") {
                const char* v = needVal(i, arg);
                if (!v) return false;
                cfg.layout = v;
            } else if (arg == "--sdf-blur") {
                const char* v = needVal(i, arg);
                if (!v) return false;
                cfg.sdfBlurPasses = std::stoi(v);
            } else if (arg == "--smooth") {
                const char* v = needVal(i, arg);
                if (!v) return false;
                cfg.smoothIters = std::stoi(v);
            } else if (arg == "--relief") {
                const char* v = needVal(i, arg);
                if (!v) return false;
                cfg.relief = std::stof(v);
            } else if (arg == "--sdf-offset") {
                const char* v = needVal(i, arg);
                if (!v) return false;
                cfg.sdfOffset = std::stof(v);
            } else if (arg == "--refine-iters") {
                const char* v = needVal(i, arg);
                if (!v) return false;
                cfg.refineIters = std::stoi(v);
            } else if (arg == "--normal-align-iters") {
                const char* v = needVal(i, arg);
                if (!v) return false;
                cfg.normalAlignIters = std::stoi(v);
            } else if (arg == "--adaptive-subdiv") {
                const char* v = needVal(i, arg);
                if (!v) return false;
                cfg.adaptiveSubdiv = std::stoi(v);
            } else if (arg == "--tex-size") {
                const char* v = needVal(i, arg);
                if (!v) return false;
                cfg.texSize = std::stoi(v);
            } else if (arg == "--no-obj") {
                cfg.noObj = true;
            } else if (arg == "--json") {
                cfg.jsonMode = true;
            } else {
                std::cerr << "Unknown argument: " << arg << "\n";
                return false;
            }
        }
    }

    if (cfg.albedoPath.empty()) {
        std::cerr << "Error: --albedo <path> is required.\n";
        return false;
    }
    if (cfg.grid < 16) {
        std::cerr << "Error: --grid must be >= 16.\n";
        return false;
    }
    if (cfg.layout != "auto" && cfg.layout != "4view" && cfg.layout != "6view") {
        std::cerr << "Error: --layout must be auto, 4view, or 6view.\n";
        return false;
    }
    cfg.sdfBlurPasses = std::max(0, cfg.sdfBlurPasses);
    cfg.smoothIters = std::max(0, cfg.smoothIters);
    cfg.relief = std::max(0.0f, cfg.relief);
    return true;
}

int main(int argc, char** argv) {
    auto tStart = std::chrono::steady_clock::now();

    Config cfg;
    bool showHelp = false;
    try {
        if (!parseArgs(argc, argv, cfg, showHelp)) {
            return 1;
        }
    } catch (const std::exception& e) {
        std::cerr << "Argument parse error: " << e.what() << "\n";
        return 1;
    }
    if (showHelp) {
        printUsage(std::cout);
        return 0;
    }

    std::ostream& log = cfg.jsonMode ? std::cerr : std::cout;

    const bool useNormal   = !isNonePath(cfg.normalPath);
    const bool useDepth    = !isNonePath(cfg.depthPath);
    const bool useCalibRef = !isNonePath(cfg.calibRefPath);

    ImageRGBA albSheet, nrmSheet, depSheet, calibRefSheet;
    if (!albSheet.load(cfg.albedoPath)) return 1;
    if (useNormal && !nrmSheet.load(cfg.normalPath)) return 1;
    if (useDepth && !depSheet.load(cfg.depthPath)) return 1;
    if (useCalibRef && !calibRefSheet.load(cfg.calibRefPath)) return 1;

    bool is6View = (cfg.layout == "6view") ||
                   (cfg.layout == "auto" && albSheet.w > int(albSheet.h * 1.25f));
    int cols = is6View ? 3 : 2;
    int rows = 2;
    int numViews = is6View ? 6 : 4;
    int qw = albSheet.w / cols, qh = albSheet.h / rows;
    int nqw = useNormal ? (nrmSheet.w / cols) : 0;
    int nqh = useNormal ? (nrmSheet.h / rows) : 0;
    int dqw = useDepth  ? (depSheet.w / cols) : 0;
    int dqh = useDepth  ? (depSheet.h / rows) : 0;

    log << "Loaded " << cols << "x" << rows << " (" << numViews << "-view) albedo ("
        << albSheet.w << "x" << albSheet.h << "), tile=" << qw << "x" << qh
        << " [normal=" << (useNormal ? "on" : "off")
        << ", depth=" << (useDepth ? "on" : "off") << "]\n";

    struct ViewSpec { const char* name; int qx, qy; Vec3 right, up, toward; };
    const ViewSpec specs4[4] = {
        {"Front", 0, 0, { 1, 0, 0}, {0, 1,  0}, { 0, 0,  1}},
        {"Right", 1, 0, { 0, 0,-1}, {0, 1,  0}, { 1, 0,  0}},
        {"Back",  0, 1, {-1, 0, 0}, {0, 1,  0}, { 0, 0, -1}},
        {"Top",   1, 1, { 1, 0, 0}, {0, 0, -1}, { 0, 1,  0}},
    };
    const ViewSpec specs6[6] = {
        {"Front",  0, 0, { 1, 0, 0}, {0, 1,  0}, { 0, 0,  1}},
        {"Right",  1, 0, { 0, 0,-1}, {0, 1,  0}, { 1, 0,  0}},
        {"Back",   2, 0, {-1, 0, 0}, {0, 1,  0}, { 0, 0, -1}},
        {"Left",   0, 1, { 0, 0, 1}, {0, 1,  0}, {-1, 0,  0}},
        {"Top",    1, 1, { 1, 0, 0}, {0, 0, -1}, { 0, 1,  0}},
        {"Bottom", 2, 1, { 1, 0, 0}, {0, 0,  1}, { 0,-1,  0}},
    };
    const ViewSpec* specs = is6View ? specs6 : specs4;

    std::vector<std::string> skipList = splitCsvLower(cfg.skipViewsCsv);
    std::vector<bool> skipMatched(skipList.size(), false);

    std::vector<OrthoView> views(numViews);
    int activeViews = 0;
    for (int i = 0; i < numViews; ++i) {
        views[i].name = specs[i].name;
        views[i].right = specs[i].right;
        views[i].up = specs[i].up;
        views[i].toward = specs[i].toward;
        std::string lowerName = toLower(views[i].name);
        for (size_t s = 0; s < skipList.size(); ++s) {
            if (skipList[s] == lowerName) {
                views[i].skipped = true;
                skipMatched[s] = true;
            }
        }
        if (!views[i].skipped) ++activeViews;

        if (!views[i].skipped || (!useCalibRef && i < 2)) {
            views[i].albedo = albSheet.crop(specs[i].qx * qw, specs[i].qy * qh, qw, qh);
            if (useNormal && !views[i].skipped) {
                views[i].normalImg = nrmSheet.crop(specs[i].qx * nqw, specs[i].qy * nqh, nqw, nqh);
            }
            if (useDepth && !views[i].skipped) {
                views[i].depthImg = depSheet.crop(specs[i].qx * dqw, specs[i].qy * dqh, dqw, dqh);
            }
            views[i].buildMaskAndSDF();
        }

        if (views[i].skipped) {
            log << "  View " << views[i].name << ": [SKIPPED]\n";
        } else {
            log << "  View " << views[i].name << ": bbox=(" << views[i].x0 << "," << views[i].y0
                << ")-(" << views[i].x1 << "," << views[i].y1 << ") size="
                << (views[i].x1 - views[i].x0 + 1) << "x" << (views[i].y1 - views[i].y0 + 1) << "\n";
        }
    }
    for (size_t s = 0; s < skipList.size(); ++s) {
        if (!skipMatched[s]) {
            log << "  Note: --skip-views entry '" << skipList[s] << "' did not match any view in this layout.\n";
        }
    }
    // Automatic orthographic Z-consistency & zoomed Top/Bottom registration guard:
    // - If Top/Bottom matches horizontal extents at 1:1 (ratio in [0.72, 1.32]), keep native scale=1.
    // - If Top/Bottom is an isotropic zoomed-in orthographic closeup (e.g. a 4x zoomed katana tsuba,
    //   unrotated OR 90-deg rotated where both X and Z scale uniformly by k in (1.32, 6.5] with <=22%
    //   aspect drift), automatically register its per-view viewScale (and 90-deg right-handed basis)
    //   so its full 4K silhouette, albedo, and normal relief map 1:1 onto the 3D cross-section!
    // - Otherwise (e.g. tilted perspective Top view of a standing character where X~1.0x and Z~2.2x),
    //   auto-skip it so it never slices the face/body.
    if (is6View && !useCalibRef) {
        int frontW = 0, frontCnt = 0;
        int sideW = 0, sideCnt = 0;
        for (int i = 0; i < numViews; ++i) {
            if (views[i].skipped) continue;
            if (views[i].name == "Front" || views[i].name == "Back") {
                frontW += (views[i].x1 - views[i].x0 + 1);
                ++frontCnt;
            } else if (views[i].name == "Right" || views[i].name == "Left") {
                sideW += (views[i].x1 - views[i].x0 + 1);
                ++sideCnt;
            }
        }
        if (sideCnt > 0 && sideW > 0) {
            float avgSideZ = float(sideW) / float(sideCnt);
            float avgFrontX = (frontCnt > 0 && frontW > 0) ? (float(frontW) / float(frontCnt)) : 0.0f;
            for (int i = 0; i < numViews; ++i) {
                if (!views[i].skipped && (views[i].name == "Top" || views[i].name == "Bottom")) {
                    float tbW = float(views[i].x1 - views[i].x0 + 1);
                    float tbH = float(views[i].y1 - views[i].y0 + 1);
                    float ratio = tbH / avgSideZ;
                    if (ratio > 1.32f || ratio < 0.72f) {
                        bool registered = false;
                        if (avgFrontX > 1.0f) {
                            float rx = tbW / avgFrontX;
                            float rz = tbH / avgSideZ;
                            float unrotIso = std::max(rx, rz) / std::max(1e-4f, std::min(rx, rz));
                            float unrotZoom = 0.5f * (rx + rz);
                            bool okUnrot = (rx > 1.32f && rz > 1.32f && unrotIso <= 1.22f && unrotZoom <= 6.5f);

                            float rx90 = tbH / avgFrontX;
                            float rz90 = tbW / avgSideZ;
                            float rotIso = std::max(rx90, rz90) / std::max(1e-4f, std::min(rx90, rz90));
                            float rotZoom = 0.5f * (rx90 + rz90);
                            bool okRot = (rx90 > 1.32f && rz90 > 1.32f && rotIso <= 1.22f && rotZoom <= 6.5f);

                            if (okRot && (!okUnrot || rotIso < unrotIso - 0.04f)) {
                                views[i].viewScale = rotZoom;
                                if (views[i].name == "Top") {
                                    views[i].right = {0.0f, 0.0f, 1.0f};
                                    views[i].up    = {1.0f, 0.0f, 0.0f};
                                } else {
                                    views[i].right = {0.0f, 0.0f, -1.0f};
                                    views[i].up    = {1.0f, 0.0f, 0.0f};
                                }
                                registered = true;
                                log << "  Auto-registered zoomed+90deg-rotated " << views[i].name
                                    << ": viewScale=" << rotZoom << " (rx90=" << rx90 << ", rz90=" << rz90
                                    << ", iso=" << rotIso << ")\n";
                            } else if (okUnrot) {
                                views[i].viewScale = unrotZoom;
                                registered = true;
                                log << "  Auto-registered zoomed " << views[i].name
                                    << ": viewScale=" << unrotZoom << " (rx=" << rx << ", rz=" << rz
                                    << ", iso=" << unrotIso << ")\n";
                            }
                        }
                        if (!registered) {
                            views[i].skipped = true;
                            --activeViews;
                            log << "  Auto-skipped " << views[i].name
                                << ": perspective Z-extent mismatch vs side views ("
                                << int(tbH) << "px vs " << int(avgSideZ) << "px, ratio=" << ratio << ")\n";
                        }
                    }
                }
            }
        }
    }

    if (activeViews == 0) {
        std::cerr << "Error: all views were skipped via --skip-views.\n";
        return 1;
    }

    int N = cfg.grid;
    float maxExtentPx = 1.0f;
    std::vector<OrthoView> baseViews;
    std::vector<float> baseSdf;
    std::vector<std::vector<float>> baseFrontZ;
    int baseZScale = 2; // 1/2-res front Z-buffer for ultra-fast base occlusion testing
    if (useCalibRef) {
        int rqw = calibRefSheet.w / cols;
        int rqh = calibRefSheet.h / rows;
        if (rqw <= 0 || rqh <= 0) {
            std::cerr << "Error: invalid --calib-ref dimensions ("
                      << calibRefSheet.w << "x" << calibRefSheet.h << ").\n";
            return 1;
        }
        float sx = (rqw == qw) ? 1.0f : (float(qw) / float(rqw));
        float sy = (rqh == qh) ? 1.0f : (float(qh) / float(rqh));
        std::vector<float> refW(numViews, 1.0f), refH(numViews, 1.0f);
        baseViews.resize(numViews);
        log << "Shared world calibration from --calib-ref (" << calibRefSheet.w << "x" << calibRefSheet.h
            << ", tile=" << rqw << "x" << rqh << "):\n";
        for (int i = 0; i < numViews; ++i) {
            ImageRGBA refTile = calibRefSheet.crop(specs[i].qx * rqw, specs[i].qy * rqh, rqw, rqh);
            int rx0 = 0, ry0 = 0, rx1 = 0, ry1 = 0;
            computeAlphaBBox(refTile, rx0, ry0, rx1, ry1);
            views[i].cx = 0.5f * float(rx0 + rx1) * sx;
            views[i].cy = 0.5f * float(ry0 + ry1) * sy;
            refW[i] = float(rx1 - rx0 + 1) * sx;
            refH[i] = float(ry1 - ry0 + 1) * sy;

            baseViews[i].name = views[i].name;
            baseViews[i].right = views[i].right;
            baseViews[i].up = views[i].up;
            baseViews[i].toward = views[i].toward;
            baseViews[i].skipped = views[i].skipped;
            if (!views[i].skipped) {
                baseViews[i].albedo = std::move(refTile);
                baseViews[i].buildMaskAndSDF();
            }
            log << "  Ref " << views[i].name << ": bbox=(" << rx0 << "," << ry0
                << ")-(" << rx1 << "," << ry1 << ") -> cx=" << views[i].cx
                << ", cy=" << views[i].cy << "\n";
        }
        if (is6View) {
            float sideW = 0.0f;
            int sideCnt = 0;
            for (int i = 0; i < numViews; ++i) {
                if (!views[i].skipped && (views[i].name == "Right" || views[i].name == "Left")) {
                    sideW += refW[i];
                    ++sideCnt;
                }
            }
            if (sideCnt > 0 && sideW > 0.0f) {
                float avgSideZ = sideW / float(sideCnt);
                for (int i = 0; i < numViews; ++i) {
                    if (!views[i].skipped && (views[i].name == "Top" || views[i].name == "Bottom")) {
                        float ratio = refH[i] / avgSideZ;
                        if (ratio > 1.32f || ratio < 0.72f) {
                            views[i].skipped = true;
                            baseViews[i].skipped = true;
                            --activeViews;
                            log << "  Auto-skipped " << views[i].name
                                << ": calib-ref perspective Z-extent mismatch vs side views ("
                                << int(refH[i]) << "px vs " << int(avgSideZ) << "px, ratio=" << ratio << ")\n";
                        }
                    }
                }
            }
        }
        maxExtentPx = std::max({refW[0], refH[0], refW[1]});
    } else {
        maxExtentPx = static_cast<float>(std::max({
            views[0].x1 - views[0].x0 + 1,
            views[0].y1 - views[0].y0 + 1,
            views[1].x1 - views[1].x0 + 1
        }));
    }
    float pxPerWorld = maxExtentPx / 1.80f; // fits cleanly inside [-0.90, 0.90]^3
    float worldPerPx = 1.0f / pxPerWorld;

    // Build Tight-BBox Cubic Isotropic Voxel Grid (dx = dy = dz = gs.h):
    // Eliminates ~85-92% wasted air voxels on slender characters so the SAME voxel budget (N^3)
    // yields ~1.75x finer isotropic resolution (~504^3-equiv at grid=288 -> 3.3px/voxel), resolving
    // individual 13px fingers and 5-8px inter-finger canyons cleanly above the Nyquist limit!
    VoxelGridSpec gs;
    {
        Vec3 bMin(1e9f, 1e9f, 1e9f), bMax(-1e9f, -1e9f, -1e9f);
        auto accumViewBBox = [&](const std::vector<OrthoView>& vlist, float invScale) {
            for (const auto& vw : vlist) {
                if (vw.skipped) continue;
                const float vwInvScale = invScale / vw.viewScale;
                float u0 = (float(vw.x0) - vw.cx) * vwInvScale;
                float u1 = (float(vw.x1) - vw.cx) * vwInvScale;
                float v0 = (vw.cy - float(vw.y1)) * vwInvScale;
                float v1 = (vw.cy - float(vw.y0)) * vwInvScale;
                // Expand each world axis measured by this orthographic camera's right/up basis
                auto expandAxis = [&](const Vec3& axis, float lo, float hi) {
                    if (std::abs(axis.x) > 0.5f) {
                        float a = axis.x * lo, b = axis.x * hi;
                        bMin.x = std::min(bMin.x, std::min(a, b));
                        bMax.x = std::max(bMax.x, std::max(a, b));
                    } else if (std::abs(axis.y) > 0.5f) {
                        float a = axis.y * lo, b = axis.y * hi;
                        bMin.y = std::min(bMin.y, std::min(a, b));
                        bMax.y = std::max(bMax.y, std::max(a, b));
                    } else if (std::abs(axis.z) > 0.5f) {
                        float a = axis.z * lo, b = axis.z * hi;
                        bMin.z = std::min(bMin.z, std::min(a, b));
                        bMax.z = std::max(bMax.z, std::max(a, b));
                    }
                };
                expandAxis(vw.right, u0, u1);
                expandAxis(vw.up, v0, v1);
            }
        };
        accumViewBBox(views, worldPerPx);
        if (useCalibRef) {
            int rqw = calibRefSheet.w / cols;
            float rScaleU = float(rqw) / float(qw);
            accumViewBBox(baseViews, 1.0f / (pxPerWorld * rScaleU));
        }
        if (bMin.x > bMax.x) { bMin.x = -0.95f; bMax.x = 0.95f; }
        if (bMin.y > bMax.y) { bMin.y = -0.95f; bMax.y = 0.95f; }
        if (bMin.z > bMax.z) { bMin.z = -0.95f; bMax.z = 0.95f; }
        const float pad = 0.08f;
        bMin.x = std::max(-1.0f, bMin.x - pad); bMax.x = std::min(1.0f, bMax.x + pad);
        bMin.y = std::max(-1.0f, bMin.y - pad); bMax.y = std::min(1.0f, bMax.y + pad);
        bMin.z = std::max(-1.0f, bMin.z - pad); bMax.z = std::min(1.0f, bMax.z + pad);

        double vol = std::max(1e-4, double(bMax.x - bMin.x) * double(bMax.y - bMin.y) * double(bMax.z - bMin.z));
        double budget = double(N) * double(N) * double(N);
        float hTight = static_cast<float>(std::cbrt(vol / budget));
        int maxEquivN = std::min(432, std::max(N, static_cast<int>(std::round(float(N) * 1.45f))));
        float hMin = 2.0f / float(maxEquivN - 1);
        float hMax = 2.0f / float(N - 1);
        gs.h = std::clamp(hTight, hMin, hMax);
        gs.invH = 1.0f / gs.h;
        gs.origin = bMin;
        gs.nx = std::max(16, static_cast<int>(std::ceil((bMax.x - bMin.x) * gs.invH)) + 1);
        gs.ny = std::max(16, static_cast<int>(std::ceil((bMax.y - bMin.y) * gs.invH)) + 1);
        gs.nz = std::max(16, static_cast<int>(std::ceil((bMax.z - bMin.z) * gs.invH)) + 1);
    }

    log << "World calibration: pxPerWorld=" << pxPerWorld
        << ", tightGrid=" << gs.nx << "x" << gs.ny << "x" << gs.nz
        << " (" << (gs.total() / 1000000.0) << "M vox, equiv=" << int(std::round(2.0f / gs.h))
        << "^3, px/vox=" << (gs.h * pxPerWorld) << "), activeViews=" << activeViews << "/" << numViews << "\n";

    // Step 1: Evaluate Visual Hull SDF on tight-bbox isotropic grid
    std::vector<float> sdf(gs.total(), 1.0f);

    // If --calib-ref is active (modular hair/outfit), build the exact 3D base mannequin SDF & per-view front Z-buffers
    // so chroma-masked body parts (e.g. face in Front view) NEVER carve holes through rear hair, braids, or capes behind them!
    float refPxPerWorld = pxPerWorld;
    float refScaleU = 1.0f, refScaleV = 1.0f;
    if (useCalibRef) {
        int rqw = calibRefSheet.w / cols;
        int rqh = calibRefSheet.h / rows;
        refScaleU = float(rqw) / float(qw);
        refScaleV = float(rqh) / float(qh);
        refPxPerWorld = pxPerWorld * refScaleU;
        float refWorldPerPx = 1.0f / refPxPerWorld;

        baseSdf.assign(gs.total(), 1.0f);
        #ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic)
        #endif
        for (int iz = 0; iz < gs.nz; ++iz) {
            float wz = gs.coordZ(iz);
            for (int iy = 0; iy < gs.ny; ++iy) {
                float wy = gs.coordY(iy);
                for (int ix = 0; ix < gs.nx; ++ix) {
                    Vec3 p(gs.coordX(ix), wy, wz);
                    float maxB = -1e9f;
                    for (int v = 0; v < numViews; ++v) {
                        if (baseViews[v].skipped) continue;
                        float u, vv, z;
                        baseViews[v].project(p, refPxPerWorld, u, vv, z);
                        float dW = baseViews[v].sampleSDFPx(u, vv) * refWorldPerPx;
                        if (dW > maxB) maxB = dW;
                    }
                    baseSdf[gs.idx(ix, iy, iz)] = maxB;
                }
            }
        }
        blurSDF3D(baseSdf, gs.nx, gs.ny, gs.nz, 1);

        // Compute per-view front Z-buffer of baseSdf (half-res for speed)
        baseFrontZ.resize(numViews);
        int zw = std::max(1, rqw / baseZScale);
        int zh = std::max(1, rqh / baseZScale);
        for (int v = 0; v < numViews; ++v) {
            if (baseViews[v].skipped) continue;
            baseFrontZ[v].assign(static_cast<size_t>(zw) * zh, -2.0f);
            #ifdef _OPENMP
            #pragma omp parallel for schedule(dynamic)
            #endif
            for (int py = 0; py < zh; ++py) {
                float fy = (py + 0.5f) * float(baseZScale);
                for (int px = 0; px < zw; ++px) {
                    float fx = (px + 0.5f) * float(baseZScale);
                    if (baseViews[v].sampleSDFPx(fx, fy) > 2.0f) continue;
                    float wu = (fx - baseViews[v].cx) * refWorldPerPx;
                    float wv = (baseViews[v].cy - fy) * refWorldPerPx;
                    Vec3 basePt = baseViews[v].right * wu + baseViews[v].up * wv;
                    for (float t = 0.95f; t >= -0.95f; t -= 0.010f) {
                        Vec3 p = basePt + baseViews[v].toward * t;
                        if (!gs.contains(p)) continue;
                        int ix = std::clamp(int((p.x - gs.origin.x) * gs.invH), 0, gs.nx - 1);
                        int iy = std::clamp(int((p.y - gs.origin.y) * gs.invH), 0, gs.ny - 1);
                        int iz = std::clamp(int((p.z - gs.origin.z) * gs.invH), 0, gs.nz - 1);
                        if (baseSdf[gs.idx(ix, iy, iz)] <= 0.0f) {
                            baseFrontZ[v][static_cast<size_t>(py) * zw + px] = t;
                            break;
                        }
                    }
                }
            }
        }
        log << "  Built 3D base occlusion hull (" << gs.nx << "x" << gs.ny << "x" << gs.nz << ") & front Z-buffers for chroma-key occlusion protection\n";
    }

    auto sampleBaseFrontZ = [&](int v, float uRef, float vRef) -> float {
        int rqw = baseViews[v].albedo.w, rqh = baseViews[v].albedo.h;
        int zw = std::max(1, rqw / baseZScale);
        int zh = std::max(1, rqh / baseZScale);
        int ix = std::clamp(int(uRef / float(baseZScale)), 0, zw - 1);
        int iy = std::clamp(int(vRef / float(baseZScale)), 0, zh - 1);
        return baseFrontZ[v][static_cast<size_t>(iy) * zw + ix];
    };

    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic)
    #endif
    for (int iz = 0; iz < gs.nz; ++iz) {
        float wz = gs.coordZ(iz);
        for (int iy = 0; iy < gs.ny; ++iy) {
            float wy = gs.coordY(iy);
            for (int ix = 0; ix < gs.nx; ++ix) {
                float wx = gs.coordX(ix);
                Vec3 p(wx, wy, wz);
                float maxSdf = -1e9f;
                float maxUnprotectedSdf = -1e9f;
                int partSeen = 0;
                int seenX = 0, seenZ = 0;
                int usedViews = 0;
                int skippedOcc = 0;
                for (int v = 0; v < numViews; ++v) {
                    if (views[v].skipped) continue;
                    float u, vv, z;
                    views[v].project(p, pxPerWorld, u, vv, z);
                    float dPartPx = views[v].sampleSDFPx(u, vv);
                    float dWorld = dPartPx / views[v].effectivePxPerWorld(pxPerWorld);
                    if (dWorld > maxUnprotectedSdf) maxUnprotectedSdf = dWorld;
                    if (dPartPx <= 0.0f) {
                        ++partSeen;
                        if (std::abs(views[v].toward.x) > 0.5f) ++seenX;
                        else if (std::abs(views[v].toward.z) > 0.5f) ++seenZ;
                    }

                    if (useCalibRef && dPartPx > 0.0f) {
                        // Check if this transparent pixel is actually occluded by the opaque base mannequin in front of p
                        float uRef = u * refScaleU, vRef = vv * refScaleV;
                        if (baseViews[v].sampleSDFPx(uRef, vRef) <= 1.5f) {
                            float zBase = sampleBaseFrontZ(v, uRef, vRef);
                            if (zBase > -1.5f && z < zBase - 0.055f) {
                                // View v sees the opaque base mannequin far in front of p (e.g. face in front of rear hair/braids)
                                // -> do not carve rear layers, while still cleanly opening the front face surface!
                                ++skippedOcc;
                                continue;
                            }
                        }
                    }

                    if (dWorld > maxSdf) maxSdf = dWorld;
                    ++usedViews;
                }
                if (useCalibRef) {
                    // Guard 1: if NO view actually sees the part here (e.g. inside bare bald head/legs of outfit), it is empty!
                    if (partSeen == 0 || usedViews == 0) {
                        maxSdf = std::max(maxSdf, 0.05f);
                    } else if (skippedOcc > 0 && (seenX == 0 || seenZ == 0)) {
                        // Guard 2 (Orthogonal-Axis Visibility Invariant): if an entire orthogonal axis (X or Z) was
                        // skipped by base-arm/body occlusion with ZERO views on that axis seeing the part, any voxel
                        // floating outside the base body is a guaranteed occlusion-shadow ghost (e.g. phantom second braid).
                        if (baseSdf[gs.idx(ix, iy, iz)] > 0.022f) {
                            maxSdf = std::max(maxSdf, maxUnprotectedSdf);
                        }
                    }
                }
                sdf[gs.idx(ix, iy, iz)] = maxSdf;
            }
        }
    }

    // Step 2: 2-Pass Coupled Monotone PAVA Isotonic Depth Calibration & Smooth C1 Eikonal Carving
    // Pass 1 calibrates nonlinear monotone LUTs on the raw Visual Hull and carves primary extrusions
    // (bust-on-arm lobes, forearm-on-waist extrusions, boxy corners); Pass 2 re-calibrates each view's
    // PAVA LUT directly against the carved surface so side views (Right/Left) are free of phantom
    // Visual Hull bias, then evaluates the final clean SDF from hullSdf.
    if (useDepth && cfg.depthCarveWeight > 0.0f) {
        auto pctInPlace = [](std::vector<float>& a, float p) -> float {
            size_t k = static_cast<size_t>(std::clamp(p, 0.0f, 1.0f) * float(a.size() - 1));
            std::nth_element(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(k), a.end());
            return a[k];
        };

        auto fitMonotoneDepthLUT = [&](const std::vector<float>& dSamples, const std::vector<float>& zSamples,
                                       float binQuantile, OrthoView& vw) -> bool {
            if (dSamples.size() < 400) return false;
            constexpr int K = 24;
            std::vector<std::vector<float>> bins(K);
            for (size_t i = 0; i < dSamples.size(); ++i) {
                int b = std::clamp(static_cast<int>(dSamples[i] * float(K)), 0, K - 1);
                bins[b].push_back(zSamples[i]);
            }
            float y[K];
            float w[K];
            bool ok[K];
            int validCount = 0;
            for (int b = 0; b < K; ++b) {
                if (bins[b].size() >= 10) {
                    y[b] = pctInPlace(bins[b], binQuantile);
                    w[b] = static_cast<float>(bins[b].size());
                    ok[b] = true;
                    ++validCount;
                } else {
                    y[b] = 0.0f; w[b] = 1.0f; ok[b] = false;
                }
            }
            if (validCount < 3) return false;

            // Interpolate empty interior bins & extrapolate edge bins conservatively
            int firstOk = -1, lastOk = -1;
            for (int b = 0; b < K; ++b) {
                if (ok[b]) { if (firstOk < 0) firstOk = b; lastOk = b; }
            }
            for (int b = firstOk + 1; b < lastOk; ++b) {
                if (ok[b]) continue;
                int l = b - 1; while (l > firstOk && !ok[l]) --l;
                int r = b + 1; while (r < lastOk && !ok[r]) ++r;
                float t = float(b - l) / float(std::max(1, r - l));
                y[b] = y[l] * (1.0f - t) + y[r] * t;
            }
            float lowSlope = 0.0f, highSlope = 0.0f;
            if (lastOk > firstOk) {
                int n1 = firstOk + 1; while (n1 < lastOk && !ok[n1]) ++n1;
                lowSlope = std::clamp((y[n1] - y[firstOk]) / float(n1 - firstOk), 0.0f, 0.15f);
                int p1 = lastOk - 1; while (p1 > firstOk && !ok[p1]) --p1;
                highSlope = std::clamp((y[lastOk] - y[p1]) / float(lastOk - p1), 0.0f, 0.15f);
            }
            for (int b = firstOk - 1; b >= 0; --b) y[b] = y[b + 1] - lowSlope;
            for (int b = lastOk + 1; b < K; ++b) y[b] = y[b - 1] + highSlope;

            // Weighted Pool Adjacent Violators Algorithm (PAVA) -> exact monotone non-decreasing regression
            struct Block { float val; float wt; int cnt; };
            std::vector<Block> blk;
            blk.reserve(K);
            for (int b = 0; b < K; ++b) blk.push_back({y[b], w[b], 1});
            for (size_t i = 0; i + 1 < blk.size(); ) {
                if (blk[i].val > blk[i + 1].val) {
                    float ws = blk[i].wt + blk[i + 1].wt;
                    blk[i].val = (blk[i].val * blk[i].wt + blk[i + 1].val * blk[i + 1].wt) / std::max(ws, 1e-6f);
                    blk[i].wt = ws;
                    blk[i].cnt += blk[i + 1].cnt;
                    blk.erase(blk.begin() + static_cast<std::ptrdiff_t>(i + 1));
                    if (i > 0) --i;
                } else {
                    ++i;
                }
            }
            int pos = 0;
            for (const auto& bl : blk) {
                for (int c = 0; c < bl.cnt && pos < K; ++c) y[pos++] = bl.val;
            }
            // Gentle [0.2, 0.6, 0.2] interior smoothing + monotone clamp to remove PAVA step corners
            float ys[K];
            ys[0] = y[0]; ys[K - 1] = y[K - 1];
            for (int b = 1; b < K - 1; ++b) ys[b] = 0.20f * y[b - 1] + 0.60f * y[b] + 0.20f * y[b + 1];
            for (int b = 1; b < K; ++b) ys[b] = std::max(ys[b], ys[b - 1]);

            float span = ys[K - 1] - ys[0];
            if (span <= 0.05f || span > 2.4f) return false;

            // Resample bin centers (b + 0.5) / K onto uniform LUT grid d01 in [0, 1]
            // On --calib-ref modular shells (e.g. hair/outfit), cap upward Visual Hull extrusion bias
            // against the unclipped (P15, P99.5) affine line so rear braids carve cleanly WITHOUT
            // clipping extended A-pose hands/thumbs (top 5% depth) flat!
            float affScale = 0.0f, affBias = 0.0f;
            bool hasAffCap = false;
            if (useCalibRef) {
                std::vector<float> ds = dSamples, zs = zSamples;
                float dLo = pctInPlace(ds, 0.15f), dHi = pctInPlace(ds, 0.995f);
                float zLo = pctInPlace(zs, 0.15f), zHi = pctInPlace(zs, 0.995f);
                if (dHi - dLo > 0.08f) {
                    float sc = (zHi - zLo) / (dHi - dLo);
                    if (sc > 0.05f && sc <= 2.4f) {
                        affScale = sc;
                        affBias = zHi - sc * dHi;
                        hasAffCap = true;
                    }
                }
            }
            for (int i = 0; i < OrthoView::DEPTH_LUT_N; ++i) {
                float d = float(i) / float(OrthoView::DEPTH_LUT_N - 1);
                float bf = d * float(K) - 0.5f;
                float zv = 0.0f;
                if (bf <= 0.0f) {
                    float s0 = std::max(0.0f, ys[1] - ys[0]);
                    zv = ys[0] + bf * s0;
                } else if (bf >= float(K - 1)) {
                    float s1 = std::max(0.0f, ys[K - 1] - ys[K - 2]);
                    zv = ys[K - 1] + (bf - float(K - 1)) * s1;
                } else {
                    int b0 = static_cast<int>(bf);
                    float f = bf - float(b0);
                    zv = ys[b0] * (1.0f - f) + ys[b0 + 1] * f;
                }
                if (hasAffCap) {
                    zv = std::min(zv, affScale * d + affBias);
                }
                vw.depthLUT[i] = zv;
            }
            for (int i = 1; i < OrthoView::DEPTH_LUT_N; ++i) {
                vw.depthLUT[i] = std::max(vw.depthLUT[i], vw.depthLUT[i - 1]);
            }
            vw.hasDepthLUT = true;
            vw.depthScale = std::max(0.05f, vw.depthLUT[OrthoView::DEPTH_LUT_N - 1] - vw.depthLUT[0]);
            vw.depthBias  = vw.depthLUT[0];
            return true;
        };

        // Pre-stretch foreground depth [P5, P95] -> [0, 1], bilateral-filter, and build dilated depthMax once
        for (int v = 0; v < numViews; ++v) {
            if (views[v].skipped || !views[v].hasDepth) continue;
            int dw = views[v].depthImg.w, dh = views[v].depthImg.h;
            int aw = views[v].albedo.w,   ah = views[v].albedo.h;
            std::vector<float> fgDepths;
            fgDepths.reserve(static_cast<size_t>(dw) * dh / 4);
            for (int dy = 0; dy < dh; ++dy) {
                int ay = (dh == ah) ? dy : std::clamp(int(std::round(float(dy) * float(ah - 1) / std::max(1.0f, float(dh - 1)))), 0, ah - 1);
                for (int dx = 0; dx < dw; ++dx) {
                    int ax = (dw == aw) ? dx : std::clamp(int(std::round(float(dx) * float(aw - 1) / std::max(1.0f, float(dw - 1)))), 0, aw - 1);
                    if (views[v].mask[static_cast<size_t>(ay) * aw + ax]) {
                        fgDepths.push_back(views[v].depth01[static_cast<size_t>(dy) * dw + dx]);
                    }
                }
            }
            if (!fgDepths.empty()) {
                // Full-range [P5, P99.8] stretch excludes dark 2px anti-aliased silhouette edge pixels
                // while preserving the top 5% foreground depth gradient (extended A-pose forearm -> wrist ->
                // inward thumb -> outer fingertips in side views, and nose/chest relief in front view)!
                float dP5  = pctInPlace(fgDepths, 0.05f);
                float dP95 = pctInPlace(fgDepths, 0.998f);
                float range = dP95 - dP5;
                if (range > 0.03f) {
                    float invRange = 1.0f / range;
                    for (float& d : views[v].depth01) {
                        d = std::clamp((d - dP5) * invRange, 0.0f, 1.0f);
                    }
                    log << "  Depth stretched (" << views[v].name << "): fg ["
                        << dP5 << ", " << dP95 << "] -> [0, 1]\n";
                }
            }
            // Per-view edge-preserving bilateral filter: smooth 8-bit cheek/face depth quantization on Front/Back
            // (rad=6, sigma=0.11) while keeping side-view inter-finger cliffs & thumb slope crisp (rad=4, sigma=0.072)!
            bool isFrontBack = (views[v].name == "Front" || views[v].name == "Back");
            if (isFrontBack) {
                views[v].bilateralFilterDepth(6, 0.11f);
            } else {
                views[v].bilateralFilterDepth(4, 0.072f);
            }
            int maxRad = isFrontBack ? 2 : 3;
            views[v].buildDepthMax(maxRad, 1);
        }

        const float tol = 0.028f;
        const float freeSpaceTol = useCalibRef ? 0.042f : 0.055f;
        const float offsetMargin = std::max(0.0f, -cfg.sdfOffset);
        const float depthCarveWeight = cfg.depthCarveWeight;
        const float voxelSize = gs.h;
        const float smaxK = std::max(2.0f * voxelSize, 0.0135f);
        const float smaxKTight = 1.35f * voxelSize;
        const float gentleCap = std::max(0.01f, 0.10f * depthCarveWeight);
        const float freeScale = (depthCarveWeight > 0.02f) ? 0.92f : 0.0f;

        std::vector<float> hullSdf = sdf;

        auto calibrateAllViewsFromSDF = [&](const std::vector<float>& refSdf, float binQ, int passNum) {
            const bool allowPava = (activeViews <= 4);
            for (int v = 0; v < numViews; ++v) {
                if (views[v].skipped || !views[v].hasDepth || views[v].viewScale > 1.32f) continue;
                const float vwWorldPerPx = 1.0f / views[v].effectivePxPerWorld(pxPerWorld);
                std::vector<float> dSamples, zSamples;
                int stepPx = 4;
                for (int py = views[v].y0 + 4; py <= views[v].y1 - 4; py += stepPx) {
                    for (int px = views[v].x0 + 4; px <= views[v].x1 - 4; px += stepPx) {
                        if (views[v].sdfPx[static_cast<size_t>(py) * qw + px] > -6.0f) continue;
                        float wu = (float(px) - views[v].cx) * vwWorldPerPx;
                        float wv = (views[v].cy - float(py)) * vwWorldPerPx;
                        Vec3 base = views[v].right * wu + views[v].up * wv;
                        for (float t = 0.95f; t >= -0.95f; t -= 0.008f) {
                            Vec3 p = base + views[v].toward * t;
                            if (!gs.contains(p)) continue;
                            int ix = std::clamp(int((p.x - gs.origin.x) * gs.invH), 0, gs.nx - 1);
                            int iy = std::clamp(int((p.y - gs.origin.y) * gs.invH), 0, gs.ny - 1);
                            int iz = std::clamp(int((p.z - gs.origin.z) * gs.invH), 0, gs.nz - 1);
                            if (refSdf[gs.idx(ix, iy, iz)] <= 0.0f) {
                                dSamples.push_back(views[v].sampleDepth01(float(px), float(py)));
                                zSamples.push_back(t);
                                break;
                            }
                        }
                    }
                }
                if (allowPava && fitMonotoneDepthLUT(dSamples, zSamples, binQ, views[v])) {
                    if (passNum == 2) {
                        log << "  Depth PAVA calibrated (" << views[v].name << "): range=["
                            << views[v].evalDepthZ(0.0f) << ", " << views[v].evalDepthZ(1.0f)
                            << "], mid=" << views[v].evalDepthZ(0.5f) << " (n=" << dSamples.size() << ")\n";
                    }
                } else if (passNum == 1) {
                    // Affine (P15, P95) calibration for 6-view hulls (where Top+Bottom already resolve silhouette depth)
                    // or sparse-sample fallback
                    if (dSamples.size() >= 400) {
                        std::vector<float> ds = dSamples, zs = zSamples;
                        float dLo = pctInPlace(ds, 0.15f), dHi = pctInPlace(ds, 0.95f);
                        float zLo = pctInPlace(zs, 0.15f), zHi = pctInPlace(zs, 0.95f);
                        if (dHi - dLo > 0.08f) {
                            float scale = (zHi - zLo) / (dHi - dLo);
                            if (scale > 0.05f && scale <= 2.4f) {
                                views[v].hasDepthLUT = false;
                                views[v].depthScale = scale;
                                views[v].depthBias  = zHi - scale * dHi;
                                log << "  Depth calibrated (" << views[v].name << "): scale="
                                    << views[v].depthScale << ", bias=" << views[v].depthBias
                                    << " (n=" << dSamples.size() << ")\n";
                            }
                        }
                    }
                }
            }
        };

        auto carveFromHull = [&](std::vector<float>& dstSdf) {
            #ifdef _OPENMP
            #pragma omp parallel for schedule(dynamic)
            #endif
            for (int iz = 0; iz < gs.nz; ++iz) {
                float wz = gs.coordZ(iz);
                for (int iy = 0; iy < gs.ny; ++iy) {
                    float wy = gs.coordY(iy);
                    for (int ix = 0; ix < gs.nx; ++ix) {
                        size_t id = gs.idx(ix, iy, iz);
                        float s = hullSdf[id];
                        if (s > 0.08f) { dstSdf[id] = s; continue; }
                        Vec3 p(gs.coordX(ix), wy, wz);
                        for (int v = 0; v < numViews; ++v) {
                            if (views[v].skipped || views[v].depthScale <= 0.0f) continue;
                            float u, vv, z;
                            views[v].project(p, pxPerWorld, u, vv, z);
                            float d2d = views[v].sampleSDFPx(u, vv);
                            if (d2d > 0.5f) continue;
                            float d01 = views[v].sampleDepth01(u, vv);
                            float gx = views[v].sampleDepth01(u + 3.0f, vv) - views[v].sampleDepth01(u - 3.0f, vv);
                            float gy = views[v].sampleDepth01(u, vv + 3.0f) - views[v].sampleDepth01(u, vv - 3.0f);
                            float grad = std::sqrt(gx * gx + gy * gy);
                            float gradW = 1.0f - smoothstep(0.05f, 0.16f, grad);
                            float rimW = smoothstep(0.5f, -4.0f, d2d);
                            float w = gradW * rimW;
                            // Use view's global calibrated depthScale (never collapse to 0 on flat PAVA plateaus)
                            // so thin curved shells (like helmet cheek plates) never get over-carved.
                            float viewTol = std::clamp(0.08f * views[v].depthScale, 0.010f, tol);
                            float viewFreeTol = std::clamp(
                                (useCalibRef ? 0.13f : 0.15f) * views[v].depthScale,
                                0.018f,
                                freeSpaceTol
                            );
                            if (w > 1e-4f) {
                                float zPred = views[v].evalDepthZ(d01);
                                float deltaZ = z - (zPred + viewTol);
                                if (deltaZ > 0.0f) {
                                    float boundedShift = gentleCap * std::tanh((deltaZ * depthCarveWeight) / gentleCap) * w;
                                    float sPlane = s + boundedShift * 2.0f;
                                    if (deltaZ < sPlane) sPlane = deltaZ;
                                    s = smax(s, sPlane, smaxK);
                                }
                            }
                            if (freeScale > 1e-3f) {
                                // Dual-Layer Free-Space Carving:
                                // 1) Wide-radius (rad=2..3) free-space carving stays full-strength to cleanly remove
                                //    broad phantom Visual Hull lobes (shoulder/bust/forearm) without leaving ledges.
                                // 2) Tight-radius (rad=1) Eikonal-bounded canyon carving activates ONLY inside genuine
                                //    deep interior layer cliffs (dWide - dTight > 0.14, e.g. 5-8px inter-finger canyons
                                //    over thigh/skirt), bounded to ~2.5 voxels so fingers stay plump and rounded!
                                float dWide = views[v].sampleDepthMax01(u, vv);
                                float freeGapWide = z - (views[v].evalDepthZ(dWide) + viewFreeTol);
                                if (freeGapWide > 0.0f) {
                                    float freePlaneWide = (freeGapWide + offsetMargin) * freeScale;
                                    s = smax(s, freePlaneWide, smaxK);
                                }
                                if (d2d <= -6.0f) {
                                    // Two-Sided Canyon Invariant: fires ONLY inside narrow canyons flanked on BOTH sides
                                    // by higher depth ridges (e.g. 5-8px inter-finger gaps over thigh/skirt), NEVER on
                                    // one-sided limb edges (bicep, chest, shin, forehead)!
                                    float canyon = views[v].sampleDepthCanyon01(u, vv);
                                    float cliffBlend = smoothstep(0.10f, 0.18f, canyon);
                                    if (cliffBlend > 1e-3f) {
                                        float dTight = views[v].sampleDepthCarveMax01(u, vv);
                                        float freeGapTight = z - (views[v].evalDepthZ(dTight) + viewFreeTol);
                                        if (freeGapTight > 0.0f) {
                                            float freePlaneTight = std::min(
                                                (freeGapTight + offsetMargin) * freeScale,
                                                2.5f * voxelSize + offsetMargin
                                            ) * cliffBlend;
                                            s = smax(s, freePlaneTight, smaxKTight);
                                        }
                                    }
                                }
                            }
                        }
                        dstSdf[id] = s;
                    }
                }
            }
        };

        // Pass 1: initial robust P40 PAVA fit (<=4-view) or affine (6-view) on Visual Hull + primary carve
        calibrateAllViewsFromSDF(hullSdf, 0.40f, 1);
        carveFromHull(sdf);
        if (activeViews <= 4) {
            // Pass 2: unbiased P50 PAVA re-fit on the carved SDF -> final clean carve from hullSdf
            calibrateAllViewsFromSDF(sdf, 0.50f, 2);
            carveFromHull(sdf);
        }
    }

    // Separable 3D Gaussian smoothing on SDF: scale pass count gently when tight-bbox increases resolution
    // so world-space smoothness stays porcelain-clean on forehead/biceps/shins while keeping 5-finger canyons crisp!
    float resBoost = (2.0f / float(N - 1)) / gs.h;
    if (resBoost >= 1.30f && cfg.sdfBlurPasses == 1) {
        blurSDF3D(sdf, gs.nx, gs.ny, gs.nz, 2, 0.15f);
    } else {
        blurSDF3D(sdf, gs.nx, gs.ny, gs.nz, cfg.sdfBlurPasses, 0.20f);
    }

    // Optional SDF shell offset (negative = inflate slightly outward for layered outfit/hair clearance)
    if (std::abs(cfg.sdfOffset) > 1e-6f) {
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static)
        #endif
        for (int64_t i = 0; i < static_cast<int64_t>(sdf.size()); ++i) {
            sdf[static_cast<size_t>(i)] += cfg.sdfOffset;
        }
    }

    // Step 3: Watertight Surface Nets Extraction on tight-bbox isotropic grid
    Mesh mesh;
    int Cx = gs.nx - 1, Cy = gs.ny - 1, Cz = gs.nz - 1;
    std::vector<int32_t> cellVert(static_cast<size_t>(Cx) * Cy * Cz, -1);
    auto cellIdx = [&](int x, int y, int z) -> size_t {
        return (static_cast<size_t>(z) * Cy + y) * Cx + x;
    };

    static const int cornerOff[8][3] = {
        {0,0,0},{1,0,0},{0,1,0},{1,1,0},{0,0,1},{1,0,1},{0,1,1},{1,1,1}
    };
    static const int edges[12][2] = {
        {0,1},{2,3},{4,5},{6,7},
        {0,2},{1,3},{4,6},{5,7},
        {0,4},{1,5},{2,6},{3,7}
    };

    for (int cz = 0; cz < Cz; ++cz) {
        for (int cy = 0; cy < Cy; ++cy) {
            for (int cx = 0; cx < Cx; ++cx) {
                float val[8];
                int negCount = 0;
                for (int c = 0; c < 8; ++c) {
                    val[c] = sdf[gs.idx(cx + cornerOff[c][0], cy + cornerOff[c][1], cz + cornerOff[c][2])];
                    if (val[c] < 0.0f) ++negCount;
                }
                if (negCount == 0 || negCount == 8) continue;

                Vec3 sum(0, 0, 0);
                int crossCnt = 0;
                for (int e = 0; e < 12; ++e) {
                    int a = edges[e][0], b = edges[e][1];
                    if ((val[a] < 0.0f) == (val[b] < 0.0f)) continue;
                    float t = val[a] / (val[a] - val[b]);
                    Vec3 pa(gs.coordX(cx + cornerOff[a][0]), gs.coordY(cy + cornerOff[a][1]), gs.coordZ(cz + cornerOff[a][2]));
                    Vec3 pb(gs.coordX(cx + cornerOff[b][0]), gs.coordY(cy + cornerOff[b][1]), gs.coordZ(cz + cornerOff[b][2]));
                    sum += pa + (pb - pa) * t;
                    ++crossCnt;
                }
                if (crossCnt > 0) {
                    cellVert[cellIdx(cx, cy, cz)] = static_cast<int32_t>(mesh.pos.size());
                    mesh.pos.push_back(sum * (1.0f / float(crossCnt)));
                }
            }
        }
    }

    auto emitQuad = [&](int32_t a, int32_t b, int32_t c, int32_t d, bool flip) {
        if (a < 0 || b < 0 || c < 0 || d < 0) return;
        if (!flip) {
            mesh.idx.push_back(a); mesh.idx.push_back(b); mesh.idx.push_back(c);
            mesh.idx.push_back(a); mesh.idx.push_back(c); mesh.idx.push_back(d);
        } else {
            mesh.idx.push_back(a); mesh.idx.push_back(d); mesh.idx.push_back(c);
            mesh.idx.push_back(a); mesh.idx.push_back(c); mesh.idx.push_back(b);
        }
    };

    // Emit quads across sign-changing interior grid edges with provably outward CCW winding
    for (int z = 1; z < gs.nz - 1; ++z) {
        for (int y = 1; y < gs.ny - 1; ++y) {
            for (int x = 1; x < gs.nx - 1; ++x) {
                bool s0 = sdf[gs.idx(x, y, z)] < 0.0f;
                // X-edge: (x,y,z) -> (x+1,y,z)
                if (x < Cx) {
                    bool sx = sdf[gs.idx(x + 1, y, z)] < 0.0f;
                    if (s0 != sx) {
                        emitQuad(cellVert[cellIdx(x, y - 1, z - 1)],
                                 cellVert[cellIdx(x, y,     z - 1)],
                                 cellVert[cellIdx(x, y,     z    )],
                                 cellVert[cellIdx(x, y - 1, z    )], !s0);
                    }
                }
                // Y-edge: (x,y,z) -> (x,y+1,z)
                if (y < Cy) {
                    bool sy = sdf[gs.idx(x, y + 1, z)] < 0.0f;
                    if (s0 != sy) {
                        emitQuad(cellVert[cellIdx(x - 1, y, z - 1)],
                                 cellVert[cellIdx(x - 1, y, z    )],
                                 cellVert[cellIdx(x,     y, z    )],
                                 cellVert[cellIdx(x,     y, z - 1)], !s0);
                    }
                }
                // Z-edge: (x,y,z) -> (x,y,z+1)
                if (z < Cz) {
                    bool sz = sdf[gs.idx(x, y, z + 1)] < 0.0f;
                    if (s0 != sz) {
                        emitQuad(cellVert[cellIdx(x - 1, y - 1, z)],
                                 cellVert[cellIdx(x,     y - 1, z)],
                                 cellVert[cellIdx(x,     y,     z)],
                                 cellVert[cellIdx(x - 1, y,     z)], !s0);
                    }
                }
            }
        }
    }

    log << "Surface Nets extracted: " << mesh.pos.size() << " vertices, " << mesh.idx.size() / 3 << " triangles\n";

    // Step 3.5: Prune floating micro-specks while preserving disjoint multi-part components (boots, bracers, twin pigtails)
    keepSignificantComponents(mesh, log, 200);

    // Step 4: Edge-Preserving Bilateral Taubin Fairing (softer sigmaN=0.55 removes voxel terraces while keeping 90-deg edges crisp)
    bilateralTaubinSmooth(mesh, cfg.smoothIters, 0.45f, -0.47f, 0.55f);
    computeVertexNormals(mesh);

    // Step 4.1: Base-Constrained 3D Alignment & Clearance Renormalization (tailors outfit/hair cleanly onto base)
    if (useCalibRef && !baseSdf.empty()) {
        renormalizeAgainstBaseSDF(mesh, baseSdf, gs, 0.0055f, true, log);
    }

    // Step 4.2: IRLS Huber Damped Gauss-Newton Inverse Projection (Silhouette EDT + Cross-View MVS)
    if (cfg.refineIters > 0) {
        refineMeshInverseLeastSquares(mesh, views, pxPerWorld, cfg.sdfOffset, cfg.refineIters, log, "Inverse LS coarse");
    }

    // Resolve auto texture atlas size and adaptive subdivision count:
    // With baked 2K/3K UV textures + tangent-space normal maps, Surface Nets + Gauss-Newton + normal-tangent alignment
    // yields lower normal error, fewer micro-folds, and cleaner UV charts with subdiv=0;
    // adaptive subdivision activates automatically in vertex-color mode (--tex-size 0) or when explicitly requested.
    const int resolvedTexSize = (cfg.texSize >= 0) ? cfg.texSize : ((qw >= 1100 || qh >= 1100) ? 3072 : 2048);
    const int resolvedSubdiv  = (cfg.adaptiveSubdiv >= 0) ? cfg.adaptiveSubdiv : ((resolvedTexSize > 0) ? 0 : 2);

    // Step 4.5: Watertight Adaptive Red-Green Subdivision on High-Gradient Detail (Face/Eyes/Hands/Gloves)
    size_t preSubdivVerts = mesh.pos.size();
    if (resolvedSubdiv > 0) {
        adaptiveSubdivideHighGradient(mesh, views, pxPerWorld, resolvedSubdiv, resolvedTexSize > 0, log);
    }

    // Step 4.7: Fine-Level Inverse Projection Polish, Closed-Loop Normal-Tangent Alignment, Base Clearance Re-Lock & Micro-Fold Untangling
    if (cfg.refineIters > 0 && mesh.pos.size() > preSubdivVerts) {
        refineMeshInverseLeastSquares(mesh, views, pxPerWorld, cfg.sdfOffset, 2, log, "Inverse LS fine");
    }
    if (useNormal && cfg.normalAlignIters > 0) {
        alignMeshToInputNormalsIterative(mesh, views, pxPerWorld, cfg.sdfOffset, cfg.normalAlignIters, useCalibRef, log);
    }
    if (useCalibRef && !baseSdf.empty()) {
        renormalizeAgainstBaseSDF(mesh, baseSdf, gs, 0.0050f, false, log);
    }
    untangleMicroFolds(mesh, 2, log);

    // Step 5: Occlusion-Aware Multi-View Exposure Harmonization, Sub-Pixel Seam Alignment, Albedo Projection & Normal Fusion
    for (int v = 0; v < numViews; ++v) {
        if (views[v].skipped) continue;
        rasterizeViewZBuffer(views[v], mesh, pxPerWorld);
    }
    harmonizeViewExposure(mesh, views, pxPerWorld, log);
    alignViewTextureOffsets(mesh, views, pxPerWorld, log);

    size_t nv = mesh.pos.size();
    mesh.col.resize(nv, Vec3(0.5f, 0.5f, 0.5f));
    std::vector<uint8_t> hasValidCol(nv, 0);
    std::vector<uint8_t> isCleanSeed(nv, 0);
    std::vector<Vec3> fusedNormals(nv);

    const float zEps = 0.045f; // visibility tolerance in world units

    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic)
    #endif
    for (int64_t i = 0; i < static_cast<int64_t>(nv); ++i) {
        size_t idx = static_cast<size_t>(i);
        const Vec3& p = mesh.pos[idx];
        const Vec3& ng = mesh.nrm[idx];

        Vec3 colAcc(0, 0, 0);
        float colW = 0.0f;
        Vec3 nrmAcc = ng * 0.35f; // geometric anchor
        float nrmW = 0.35f;

        struct VtxSample {
            int v;
            Vec3 col;
            Vec3 wn;
            float cosA;
            float baseW;
            float baseWN;
            float wC;
            float wN;
            bool hasN;
        };
        VtxSample vSamples[6];
        int nVS = 0;
        int bestVS = 0;
        float bestVW = -1.0f;
        bool hasDirectHit = false;

        for (int v = 0; v < numViews; ++v) {
            if (views[v].skipped || nVS >= 6) continue;
            float cosA = dot(ng, views[v].toward);
            if (cosA <= 0.05f) continue;

            float u, vv, z;
            views[v].project(p, pxPerWorld, u, vv, z);
            int ix = std::clamp(int(std::round(u)), 0, qw - 1);
            int iy = std::clamp(int(std::round(vv)), 0, qh - 1);

            // Check visibility against rasterized mesh Z-buffer
            float zBuf = views[v].meshZBuf[static_cast<size_t>(iy) * qw + ix];
            if (z < zBuf - zEps) continue;

            // Check inside silhouette and apply rim-inset anti-seam weighting
            float d2d = views[v].sampleSDFPx(u, vv);
            if (d2d > 0.5f) continue;

            float rimW = smoothstep(0.0f, -5.0f, d2d);
            float rimFactor = 0.05f + 0.95f * rimW;

            float depthGate = views[v].evalDepthLayerGate(u, vv, z);
            if (depthGate <= 1e-4f) continue;

            float cliffGate = 1.0f;
            if (views[v].hasDepth && d2d <= -6.0f && cosA < 0.72f) {
                float dW = views[v].sampleDepthMax01(u, vv);
                float d0 = views[v].sampleDepth01(u, vv);
                float drop = dW - d0;
                if (drop > 0.07f) {
                    float pDrop = smoothstep(0.07f, 0.16f, drop);
                    float pGraz = smoothstep(0.72f, 0.22f, cosA);
                    cliffGate = 1.0f - 0.96f * (pDrop * pGraz);
                }
            }
            if (cliffGate < 0.10f) continue;

            float canon = (views[v].name == "Front" || views[v].name == "Back") ? 1.18f : 1.0f;
            bool hasN = false;
            Vec3 wnSample(0, 0, 0);
            if (useNormal && views[v].hasNormal) {
                Vec3 wn = views[v].sampleWorldNormal(u + views[v].texOffU, vv + views[v].texOffV);
                if (dot(wn, ng) > 0.0f) {
                    hasN = true;
                    wnSample = wn;
                }
            }
            Vec3 cSample = views[v].albedo.sampleRGBBilinear(u + views[v].texOffU, vv + views[v].texOffV);
            if (d2d <= -5.5f && cosA > 0.22f && depthGate > 0.5f && cliffGate > 0.6f) {
                isCleanSeed[idx] = 1;
            }
            // Grazing silhouette rim hits (cosA <= 0.30 && d2d > -5.5px, e.g. inner thighs/shins/crown)
            // and steep interior depth-cliff grazing walls (between fingers) are left for clean interior-seeded
            // harmonic diffusion instead of baking dark 2D ink contour streaks!
            if (((cosA > 0.30f && depthGate > 0.35f) || (d2d <= -5.5f && cosA > 0.16f && depthGate > 0.35f)) && cliffGate > 0.5f) {
                hasDirectHit = true;
            }
            float baseW  = std::pow(cosA, 4.0f) * rimFactor * depthGate * cliffGate * canon;
            float baseWN = std::pow(cosA, 3.0f) * rimFactor * depthGate * cliffGate * canon;
            vSamples[nVS++] = {v, cSample, wnSample, cosA, baseW, baseWN, baseW, baseWN, hasN};
        }

        // Visible-Owner Normal Gate across actually visible views at vertex p
        for (int k = 0; k < nVS; ++k) {
            float ownGate = 1.0f;
            if (vSamples[k].hasN && nVS > 1) {
                const Vec3& wn = vSamples[k].wn;
                float cosSelf = std::max(0.0f, dot(wn, views[vSamples[k].v].toward));
                float maxOther = cosSelf;
                for (int j = 0; j < nVS; ++j) {
                    maxOther = std::max(maxOther, dot(wn, views[vSamples[j].v].toward));
                }
                float ownRatio = cosSelf / std::max(maxOther, 1e-4f);
                float misproj = std::max(0.0f, vSamples[k].cosA - cosSelf);
                if (ownRatio < 0.96f && misproj > 0.10f) {
                    float pOwn = smoothstep(0.96f, 0.86f, ownRatio);
                    float pMis = smoothstep(0.10f, 0.24f, misproj);
                    ownGate = 1.0f - 0.995f * (pOwn * pMis);
                }
            }
            vSamples[k].wC = vSamples[k].baseW * ownGate;
            vSamples[k].wN = vSamples[k].baseWN * ownGate;
            if (vSamples[k].wC > bestVW) { bestVW = vSamples[k].wC; bestVS = k; }
        }

        if (nVS > 0) {
            const Vec3& cDom = vSamples[bestVS].col;
            constexpr float inv2SigmaC2 = 1.0f / (2.0f * 0.14f * 0.14f);
            for (int k = 0; k < nVS; ++k) {
                float agree = 1.0f;
                if (k != bestVS) {
                    Vec3 dc = vSamples[k].col - cDom;
                    agree = std::exp(-dot(dc, dc) * inv2SigmaC2);
                }
                float wcEff = vSamples[k].wC * agree;
                colAcc += vSamples[k].col * wcEff;
                colW += wcEff;
                if (vSamples[k].hasN) {
                    float wnEff = vSamples[k].wN * (0.25f + 0.75f * agree);
                    nrmAcc += vSamples[k].wn * wnEff;
                    nrmW += wnEff;
                }
            }
        }

        if (colW > 1e-6f && hasDirectHit) {
            mesh.col[idx] = colAcc * (1.0f / colW);
            hasValidCol[idx] = 1;
        }

        if (useNormal) {
            fusedNormals[idx] = normalize(nrmAcc * (1.0f / std::max(nrmW, 1e-6f)));
        } else {
            fusedNormals[idx] = ng;
        }
    }

    // Harmonic Mesh-Graph Inpainting for truly occluded vertices (colW == 0, e.g. thigh behind hand):
    // Preserves every directly sampled vertex (never blurs thin crests/blades) while preferentially seeding
    // occluded regions from strictly-interior vertices (away from dark/warm rim halos).
    {
        size_t occludedCount = 0;
        for (size_t i = 0; i < nv; ++i) {
            if (!hasValidCol[i]) ++occludedCount;
        }
        if (occludedCount > 0 && occludedCount < nv) {
            std::vector<std::vector<uint32_t>> adj(nv);
            for (size_t t = 0; t + 2 < mesh.idx.size(); t += 3) {
                uint32_t a = mesh.idx[t], b = mesh.idx[t + 1], c = mesh.idx[t + 2];
                adj[a].push_back(b); adj[a].push_back(c);
                adj[b].push_back(a); adj[b].push_back(c);
                adj[c].push_back(a); adj[c].push_back(b);
            }
            std::vector<uint8_t> filled = hasValidCol;
            std::vector<uint32_t> frontier;
            frontier.reserve(occludedCount);
            for (size_t i = 0; i < nv; ++i) {
                if (filled[i]) continue;
                for (uint32_t nb : adj[i]) {
                    if (filled[nb]) {
                        frontier.push_back(static_cast<uint32_t>(i));
                        break;
                    }
                }
            }
            std::vector<uint8_t> inFrontier(nv, 0);
            for (uint32_t u : frontier) inFrontier[u] = 1;
            std::vector<uint32_t> nextFrontier;
            while (!frontier.empty()) {
                nextFrontier.clear();
                for (uint32_t u : frontier) {
                    Vec3 acc(0, 0, 0);
                    float wSum = 0.0f;
                    for (uint32_t nb : adj[u]) {
                        if (filled[nb]) {
                            float w = isCleanSeed[nb] ? 10.0f : (hasValidCol[nb] ? 0.15f : 1.0f);
                            acc += mesh.col[nb] * w;
                            wSum += w;
                        }
                    }
                    if (wSum > 1e-6f) {
                        mesh.col[u] = acc * (1.0f / wSum);
                    }
                }
                for (uint32_t u : frontier) filled[u] = 1;
                for (uint32_t u : frontier) {
                    for (uint32_t nb : adj[u]) {
                        if (!filled[nb] && !inFrontier[nb]) {
                            inFrontier[nb] = 1;
                            nextFrontier.push_back(nb);
                        }
                    }
                }
                frontier.swap(nextFrontier);
            }
            // 12 harmonic (Laplacian) relaxation iterations on occluded vertices only for seamless smooth gradients
            std::vector<Vec3> colTmp = mesh.col;
            for (int it = 0; it < 12; ++it) {
                #ifdef _OPENMP
                #pragma omp parallel for schedule(static)
                #endif
                for (int64_t i = 0; i < static_cast<int64_t>(nv); ++i) {
                    size_t idx = static_cast<size_t>(i);
                    if (hasValidCol[idx]) { colTmp[idx] = mesh.col[idx]; continue; }
                    const auto& nbrs = adj[idx];
                    if (nbrs.empty()) { colTmp[idx] = mesh.col[idx]; continue; }
                    Vec3 acc(0, 0, 0);
                    for (uint32_t nb : nbrs) acc += mesh.col[nb];
                    colTmp[idx] = acc * (1.0f / float(nbrs.size()));
                }
                mesh.col.swap(colTmp);
            }
            // Also harmonically smooth normals on occluded inner walls (e.g. inner thighs/shins)
            // to eliminate boxy voxel-row lighting stripes on unmapped strip triangles!
            std::vector<Vec3> nrmTmp = mesh.nrm;
            for (int it = 0; it < 6; ++it) {
                #ifdef _OPENMP
                #pragma omp parallel for schedule(static)
                #endif
                for (int64_t i = 0; i < static_cast<int64_t>(nv); ++i) {
                    size_t idx = static_cast<size_t>(i);
                    if (hasValidCol[idx]) { nrmTmp[idx] = mesh.nrm[idx]; continue; }
                    const auto& nbrs = adj[idx];
                    if (nbrs.empty()) { nrmTmp[idx] = mesh.nrm[idx]; continue; }
                    Vec3 acc = mesh.nrm[idx];
                    for (uint32_t nb : nbrs) acc += mesh.nrm[nb];
                    nrmTmp[idx] = normalize(acc);
                }
                mesh.nrm.swap(nrmTmp);
            }
            // Fallback only for completely isolated disconnected components with 0 visible vertices
            for (size_t i = 0; i < nv; ++i) {
                if (filled[i]) continue;
                float bestDot = -2.0f;
                int bestV = -1;
                for (int v = 0; v < numViews; ++v) {
                    if (views[v].skipped) continue;
                    float d = dot(mesh.nrm[i], views[v].toward);
                    if (d > bestDot) { bestDot = d; bestV = v; }
                }
                if (bestV >= 0) {
                    float u, vv, z;
                    views[bestV].project(mesh.pos[i], pxPerWorld, u, vv, z);
                    mesh.col[i] = views[bestV].albedo.sampleRGBBilinear(u, vv);
                }
            }
            log << "  Occluded texture inpainting: filled " << occludedCount << " self-occluded vertices via harmonic diffusion\n";
        }
    }

    // Step 5.5: Frequency-Decomposed Micro-Relief (fallback when closed-loop normal alignment is disabled)
    if (useNormal && cfg.relief > 0.0f && cfg.normalAlignIters <= 0) {
        applyFrequencyMicroRelief(mesh, mesh.nrm, fusedNormals, cfg.relief, 0.35f);
        untangleMicroFolds(mesh, 2, log);
        computeVertexNormals(mesh);
        if (resolvedTexSize > 0) {
            for (int v = 0; v < numViews; ++v) {
                if (views[v].skipped) continue;
                rasterizeViewZBuffer(views[v], mesh, pxPerWorld);
            }
        }
    }

    // Step 5.8: Optional Native glTF 2.0 UV Texture Atlas + Tangent-Space Normal Map Baking
    BakedAtlas bakedAtlas;
    if (resolvedTexSize > 0) {
        // Keep pure geometric normals on the mesh vertices when baking tangent-space normal maps
        // (micro-normals live in normalTexture so lighting isn't double-applied!)
        bakedAtlas = bakeUVAtlasAndTextures(mesh, views, pxPerWorld, useNormal, resolvedTexSize, log);
    } else if (useNormal && cfg.relief > 0.0f) {
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static)
        #endif
        for (int64_t i = 0; i < static_cast<int64_t>(nv); ++i) {
            size_t idx = static_cast<size_t>(i);
            mesh.nrm[idx] = normalize(mesh.nrm[idx] * 0.25f + fusedNormals[idx] * 0.75f);
        }
    } else {
        mesh.nrm.swap(fusedNormals);
    }

    // Ensure output parent directory exists
    std::filesystem::path outPath(cfg.outPrefix);
    if (outPath.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(outPath.parent_path(), ec);
    }

    std::string objPath = cfg.outPrefix + ".obj";
    std::string glbPath = cfg.outPrefix + ".glb";

    if (!cfg.noObj) {
        if (!writeOBJ(objPath, mesh)) {
            std::cerr << "Failed to write OBJ: " << objPath << "\n";
            return 1;
        }
        log << "Wrote OBJ: " << objPath << "\n";
    }
    if (!writeGLB(glbPath, mesh, bakedAtlas.valid() ? &bakedAtlas : nullptr)) {
        std::cerr << "Failed to write GLB: " << glbPath << "\n";
        return 1;
    }
    log << "Wrote GLB: " << glbPath << "\n";

    auto tEnd = std::chrono::steady_clock::now();
    int64_t elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(tEnd - tStart).count();

    if (cfg.jsonMode) {
        std::cout << "{"
                  << "\"vertices\":" << mesh.pos.size() << ","
                  << "\"triangles\":" << (mesh.idx.size() / 3) << ","
                  << "\"views\":" << activeViews << ","
                  << "\"total_views\":" << numViews << ","
                  << "\"grid\":" << N << ","
                  << "\"elapsed_ms\":" << elapsedMs << ","
                  << "\"glb\":\"" << jsonEscape(glbPath) << "\","
                  << "\"obj\":";
        if (cfg.noObj) {
            std::cout << "null";
        } else {
            std::cout << "\"" << jsonEscape(objPath) << "\"";
        }
        std::cout << "}\n";
    } else {
        log << "Done in " << elapsedMs << " ms.\n";
    }

    return 0;
}
