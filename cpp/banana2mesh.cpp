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
    std::vector<float> depth01;    // [0,1] raw/stretched depth (1=near, 0=far)
    std::vector<float> depthMax01; // local-max dilated depth for conservative free-space occlusion carving

    // Bounding box in quadrant pixel coords
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    float cx = 0.0f, cy = 0.0f;

    // Right-handed orthographic camera basis in world space:
    //   right:  +u (image right)
    //   up:     -v (image up)
    //   toward: direction toward camera (higher depth = larger dot(p, toward))
    Vec3 right, up, toward;

    // Affine depth calibration: world_z = depthScale * depth01 + depthBias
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
            std::vector<int16_t> dist(static_cast<size_t>(w) * h, -1);
            std::vector<int> q;
            q.reserve(static_cast<size_t>(w) * h / 4);
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    size_t idx = static_cast<size_t>(y) * w + x;
                    if (mask[idx] && sdfPx[idx] <= -3.5f) {
                        dist[idx] = 0;
                        q.push_back(static_cast<int>(idx));
                    }
                }
            }
            // Keep thin foreground features (e.g. sword tips, hair strands) as seeds if no interior pixel is nearby
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    size_t idx = static_cast<size_t>(y) * w + x;
                    if (!mask[idx] || dist[idx] == 0) continue;
                    bool nearInterior = false;
                    for (int dy = -4; dy <= 4 && !nearInterior; ++dy) {
                        int ny = y + dy;
                        if (ny < 0 || ny >= h) continue;
                        for (int dx = -4; dx <= 4; ++dx) {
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

    inline void project(const Vec3& p, float pxPerWorld, float& u, float& v, float& z) const {
        u = cx + dot(p, right) * pxPerWorld;
        v = cy - dot(p, up) * pxPerWorld;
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

    void buildDepthMax(int radius = 3) {
        if (!hasDepth || depth01.empty()) return;
        int w = depthImg.w, h = depthImg.h;
        std::vector<float> tmp(static_cast<size_t>(w) * h, 0.0f);
        depthMax01.assign(static_cast<size_t>(w) * h, 0.0f);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                float mx = 0.0f;
                int x0 = std::max(0, x - radius), x1 = std::min(w - 1, x + radius);
                for (int xx = x0; xx <= x1; ++xx) {
                    mx = std::max(mx, depth01[static_cast<size_t>(y) * w + xx]);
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
                depthMax01[static_cast<size_t>(y) * w + x] = mx;
            }
        }
    }

    float sampleDepthMax01(float u, float v) const {
        if (depthMax01.empty()) return sampleDepth01(u, v);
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
        float d00 = depthMax01[static_cast<size_t>(iy) * w + ix];
        float d10 = depthMax01[static_cast<size_t>(iy) * w + ix1];
        float d01 = depthMax01[static_cast<size_t>(iy1) * w + ix];
        float d11 = depthMax01[static_cast<size_t>(iy1) * w + ix1];
        return (d00 * (1.0f - fx) + d10 * fx) * (1.0f - fy) + (d01 * (1.0f - fx) + d11 * fx) * fy;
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
};

struct Mesh {
    std::vector<Vec3> pos;
    std::vector<Vec3> nrm;
    std::vector<Vec3> col;
    std::vector<uint32_t> idx; // 3 per triangle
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
            // On sharp crease vertices (dihedral > ~44 deg), damp displacement along normal
            // so razor edges and bevel tips do not round off or shrink
            if (minDot < 0.72f) {
                float creaseKeep = std::clamp((0.72f - minDot) / 0.40f, 0.0f, 1.0f);
                Vec3 nComp = ni * dot(disp, ni);
                disp = disp - nComp * (0.85f * creaseKeep);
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
        const float lambdaSil = 1.15f;
        const float lambdaMvs = 0.45f;
        const float lambdaLap = 0.32f;
        const float lmMu      = 0.45f;
        const float huberSil  = 1.5f;   // pixels
        const float huberMvs  = 0.14f;  // RGB L2
        const float invSig2   = 1.0f / (0.35f * 0.35f);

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

                    // 1) Sub-pixel Silhouette Contour Residual (grazing vertices near target contour)
                    if (absCos < 0.44f) {
                        float rPx = d2d - targetSdfPx;
                        if (std::abs(rPx) < 5.5f) {
                            float gu = vw.sampleSDFPx(u + 0.5f, vv) - vw.sampleSDFPx(u - 0.5f, vv);
                            float gv = vw.sampleSDFPx(u, vv + 0.5f) - vw.sampleSDFPx(u, vv - 0.5f);
                            float gLen = std::sqrt(gu * gu + gv * gv);
                            if (gLen > 0.25f) {
                                // Gradient in world-space units (normalized so 1px residual -> worldPerPx step)
                                Vec3 gDir = (vw.right * gu - vw.up * gv) * (1.0f / gLen);
                                float rWorld = rPx * worldPerPx;
                                float wGraz = smoothstep(0.44f, 0.08f, absCos);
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

                    // 2) Record strictly interior front-facing views for cross-view MVS consistency
                    if (cosA > 0.22f && d2d < (targetSdfPx - 3.5f) && nVis < 6) {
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
                        Vec3 dIadu = va.albedo.sampleRGBBilinear(visU[a] + 0.5f, visV[a])
                                   - va.albedo.sampleRGBBilinear(visU[a] - 0.5f, visV[a]);
                        Vec3 dIadv = va.albedo.sampleRGBBilinear(visU[a], visV[a] + 0.5f)
                                   - va.albedo.sampleRGBBilinear(visU[a], visV[a] - 0.5f);
                        float dUa_dn = dot(va.right, ng) * pxPerWorld;
                        float dVa_dn = -dot(va.up, ng) * pxPerWorld;
                        Vec3 dIa_dn = dIadu * dUa_dn + dIadv * dVa_dn;

                        for (int k = a + 1; k < nVis; ++k) {
                            const OrthoView& vk = views[visViews[k]];
                            Vec3 dIkdu = vk.albedo.sampleRGBBilinear(visU[k] + 0.5f, visV[k])
                                       - vk.albedo.sampleRGBBilinear(visU[k] - 0.5f, visV[k]);
                            Vec3 dIkdv = vk.albedo.sampleRGBBilinear(visU[k], visV[k] + 0.5f)
                                       - vk.albedo.sampleRGBBilinear(visU[k], visV[k] - 0.5f);
                            float dUk_dn = dot(vk.right, ng) * pxPerWorld;
                            float dVk_dn = -dot(vk.up, ng) * pxPerWorld;
                            Vec3 dIk_dn = dIkdu * dUk_dn + dIkdv * dVk_dn;

                            Vec3 rCol = visRGB[a] - visRGB[k];
                            float rNorm = length(rCol);
                            Vec3 jN = dIa_dn - dIk_dn; // d(I_a - I_k) / d(alpha)
                            float j2 = dot(jN, jN);
                            if (j2 < 1e-4f) continue;

                            float wPair = std::sqrt(visCos[a] * visCos[k]);
                            float wHub = (rNorm <= huberMvs) ? 1.0f : (huberMvs / rNorm);
                            // Normalize Jacobian scale by pxPerWorld^2 so step stays in world units
                            float w = lambdaMvs * wPair * wHub * (worldPerPx * worldPerPx);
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

                // 3) Edge-Preserving Bilateral Laplacian Smoothness Regularizer
                const auto& nbrs = adj[idx];
                if (!nbrs.empty()) {
                    Vec3 avgP(0.0f, 0.0f, 0.0f);
                    float wSum = 0.0f;
                    for (uint32_t j : nbrs) {
                        float align = std::max(0.0f, dot(ng, m.nrm[j]));
                        float w = std::exp(-(1.0f - align) * invSig2);
                        avgP += m.pos[j] * w;
                        wSum += w;
                    }
                    if (wSum > 1e-6f) {
                        Vec3 lapDir = avgP * (1.0f / wSum) - p;
                        A[0] += lambdaLap;
                        A[3] += lambdaLap;
                        A[5] += lambdaLap;
                        b    += lapDir * lambdaLap;
                    }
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

    // Step 4.5: Watertight Conformal Red-Green Adaptive Subdivision on High-Gradient Regions (Eyes, Face, Gloves, Laces)
    static void adaptiveSubdivideHighGradient(
        Mesh& m,
        std::vector<OrthoView>& views,
        float pxPerWorld,
        int passes,
        std::ostream& log
    ) {
        if (passes <= 0 || m.pos.empty() || pxPerWorld <= 1.0f) return;
        const size_t baseVerts = m.pos.size();
        const size_t maxVertBudget = std::min<size_t>(180000, static_cast<size_t>(baseVerts * 2.6));
        const int numViews = static_cast<int>(views.size());
        const float minEdgeWorld = 1.15f / pxPerWorld; // stop splitting once edge ~1.15 image pixels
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
                    float sc = (endDiff + 1.25f * midDev + 0.90f * gradMag) * cosA;
                    if (sc > bestColorScore) bestColorScore = sc;
                }

                // Trigger on strong texture/eye/buckle contrast OR sharp geometric curvature
                float totalScore = bestColorScore + 0.65f * curv;
                if (totalScore > 0.15f) {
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

static bool writeGLB(const std::string& path, const Mesh& m) {
    size_t nv = m.pos.size();
    size_t ni = m.idx.size();
    if (nv == 0 || ni == 0) return false;

    Vec3 pmin(1e9f, 1e9f, 1e9f), pmax(-1e9f, -1e9f, -1e9f);
    for (const auto& p : m.pos) {
        pmin.x = std::min(pmin.x, p.x); pmin.y = std::min(pmin.y, p.y); pmin.z = std::min(pmin.z, p.z);
        pmax.x = std::max(pmax.x, p.x); pmax.y = std::max(pmax.y, p.y); pmax.z = std::max(pmax.z, p.z);
    }

    // Build binary buffer: POS (vec3f) | NRM (vec3f) | COL (vec3f linear) | IDX (uint32)
    size_t posBytes = nv * 3 * sizeof(float);
    size_t nrmBytes = nv * 3 * sizeof(float);
    size_t colBytes = nv * 3 * sizeof(float);
    size_t idxBytes = ni * sizeof(uint32_t);

    size_t posOff = 0;
    size_t nrmOff = posOff + posBytes;
    size_t colOff = nrmOff + nrmBytes;
    size_t idxOff = colOff + colBytes;
    size_t binLen = idxOff + idxBytes;
    size_t binPad = (4 - (binLen % 4)) % 4;
    std::vector<uint8_t> bin(binLen + binPad, 0);

    std::memcpy(bin.data() + posOff, m.pos.data(), posBytes);
    std::memcpy(bin.data() + nrmOff, m.nrm.data(), nrmBytes);
    // glTF COLOR_0 expects linear RGB (convert sRGB -> linear)
    std::vector<Vec3> linCol(nv);
    auto srgbToLin = [](float c) -> float {
        return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.2f);
    };
    for (size_t i = 0; i < nv; ++i) {
        linCol[i] = {srgbToLin(m.col[i].x), srgbToLin(m.col[i].y), srgbToLin(m.col[i].z)};
    }
    std::memcpy(bin.data() + colOff, linCol.data(), colBytes);
    std::memcpy(bin.data() + idxOff, m.idx.data(), idxBytes);

    std::ostringstream js;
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

static void blurSDF3D(std::vector<float>& sdf, int N, int passes = 1) {
    if (passes <= 0) return;
    std::vector<float> tmp(sdf.size());
    auto id = [&](int x, int y, int z) -> size_t {
        return (static_cast<size_t>(z) * N + y) * N + x;
    };
    for (int p = 0; p < passes; ++p) {
        // Gentle [0.20, 0.60, 0.20] separable binomial kernel: smooths slivers/staircasing without eroding thin tips
        // X pass
        #ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic)
        #endif
        for (int z = 0; z < N; ++z) {
            for (int y = 0; y < N; ++y) {
                for (int x = 0; x < N; ++x) {
                    float a = sdf[id(std::max(0, x - 1), y, z)];
                    float b = sdf[id(x, y, z)];
                    float c = sdf[id(std::min(N - 1, x + 1), y, z)];
                    tmp[id(x, y, z)] = 0.20f * a + 0.60f * b + 0.20f * c;
                }
            }
        }
        // Y pass
        #ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic)
        #endif
        for (int z = 0; z < N; ++z) {
            for (int y = 0; y < N; ++y) {
                for (int x = 0; x < N; ++x) {
                    float a = tmp[id(x, std::max(0, y - 1), z)];
                    float b = tmp[id(x, y, z)];
                    float c = tmp[id(x, std::min(N - 1, y + 1), z)];
                    sdf[id(x, y, z)] = 0.20f * a + 0.60f * b + 0.20f * c;
                }
            }
        }
        // Z pass
        #ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic)
        #endif
        for (int z = 0; z < N; ++z) {
            for (int y = 0; y < N; ++y) {
                for (int x = 0; x < N; ++x) {
                    float a = sdf[id(x, y, std::max(0, z - 1))];
                    float b = sdf[id(x, y, z)];
                    float c = sdf[id(x, y, std::min(N - 1, z + 1))];
                    tmp[id(x, y, z)] = 0.20f * a + 0.60f * b + 0.20f * c;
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
    int sdfBlurPasses = 1;
    int smoothIters = 4;
    float relief = 0.005f;
    float sdfOffset = 0.0f;
    int refineIters = 4;
    int adaptiveSubdiv = 2;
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
       << "  --adaptive-subdiv <int>      Adaptive high-gradient Red-Green subdivision passes (default: 2; 0 disables)\n"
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
            } else if (arg == "--adaptive-subdiv") {
                const char* v = needVal(i, arg);
                if (!v) return false;
                cfg.adaptiveSubdiv = std::stoi(v);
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
    // Automatic orthographic Z-consistency guard:
    // If Top or Bottom view's Z-extent deviates >32% from side views' Z-extent (e.g. model drew Top-Down
    // with a tilted 45-deg perspective camera on a standing character), auto-skip it so it never slices the face/body.
    if (is6View && !useCalibRef) {
        int sideW = 0, sideCnt = 0;
        for (int i = 0; i < numViews; ++i) {
            if (!views[i].skipped && (views[i].name == "Right" || views[i].name == "Left")) {
                sideW += (views[i].x1 - views[i].x0 + 1);
                ++sideCnt;
            }
        }
        if (sideCnt > 0 && sideW > 0) {
            float avgSideZ = float(sideW) / float(sideCnt);
            for (int i = 0; i < numViews; ++i) {
                if (!views[i].skipped && (views[i].name == "Top" || views[i].name == "Bottom")) {
                    float tbZ = float(views[i].y1 - views[i].y0 + 1);
                    float ratio = tbZ / avgSideZ;
                    if (ratio > 1.32f || ratio < 0.72f) {
                        views[i].skipped = true;
                        --activeViews;
                        log << "  Auto-skipped " << views[i].name
                            << ": perspective Z-extent mismatch vs side views ("
                            << int(tbZ) << "px vs " << int(avgSideZ) << "px, ratio=" << ratio << ")\n";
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
    log << "World calibration: pxPerWorld=" << pxPerWorld << ", grid=" << N << "^3"
        << ", activeViews=" << activeViews << "/" << numViews << "\n";

    // Step 1: Evaluate Visual Hull SDF on N^3 grid in [-1, 1]^3
    std::vector<float> sdf(static_cast<size_t>(N) * N * N, 1.0f);
    auto gridCoord = [&](int i) -> float { return -1.0f + 2.0f * (float(i) / float(N - 1)); };
    auto idx3 = [&](int x, int y, int z) -> size_t {
        return (static_cast<size_t>(z) * N + y) * N + x;
    };

    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic)
    #endif
    for (int iz = 0; iz < N; ++iz) {
        float wz = gridCoord(iz);
        for (int iy = 0; iy < N; ++iy) {
            float wy = gridCoord(iy);
            for (int ix = 0; ix < N; ++ix) {
                float wx = gridCoord(ix);
                Vec3 p(wx, wy, wz);
                float maxSdf = -1e9f;
                for (int v = 0; v < numViews; ++v) {
                    if (views[v].skipped) continue;
                    float u, vv, z;
                    views[v].project(p, pxPerWorld, u, vv, z);
                    float dWorld = views[v].sampleSDFPx(u, vv) * worldPerPx;
                    if (dWorld > maxSdf) maxSdf = dWorld;
                }
                sdf[idx3(ix, iy, iz)] = maxSdf;
            }
        }
    }

    // Step 2: Calibrate each view's affine depth map against the Visual Hull front surface
    if (useDepth && cfg.depthCarveWeight > 0.0f) {
        auto pctInPlace = [](std::vector<float>& a, float p) -> float {
            size_t k = static_cast<size_t>(std::clamp(p, 0.0f, 1.0f) * float(a.size() - 1));
            std::nth_element(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(k), a.end());
            return a[k];
        };

        for (int v = 0; v < numViews; ++v) {
            if (views[v].skipped || !views[v].hasDepth) continue;

            // Stretch/normalize foreground depth contrast to [0, 1] via 5th-95th percentiles
            // so low-contrast depth maps (e.g. Front/Back on slender characters) calibrate reliably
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
                float dP5  = pctInPlace(fgDepths, 0.05f);
                float dP95 = pctInPlace(fgDepths, 0.95f);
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

            // Collect (depth01, hull_front_z) samples on interior pixels
            std::vector<float> dSamples, zSamples;
            int stepPx = 4;
            for (int py = views[v].y0 + 4; py <= views[v].y1 - 4; py += stepPx) {
                for (int px = views[v].x0 + 4; px <= views[v].x1 - 4; px += stepPx) {
                    if (views[v].sdfPx[static_cast<size_t>(py) * qw + px] > -6.0f) continue; // away from rim
                    // Raymarch along -toward from +0.95 to -0.95 to find Visual Hull front hit
                    float wu = (float(px) - views[v].cx) * worldPerPx;
                    float wv = (views[v].cy - float(py)) * worldPerPx;
                    Vec3 base = views[v].right * wu + views[v].up * wv;
                    for (float t = 0.95f; t >= -0.95f; t -= 0.01f) {
                        Vec3 p = base + views[v].toward * t;
                        int ix = std::clamp(int((p.x + 1.0f) * 0.5f * (N - 1)), 0, N - 1);
                        int iy = std::clamp(int((p.y + 1.0f) * 0.5f * (N - 1)), 0, N - 1);
                        int iz = std::clamp(int((p.z + 1.0f) * 0.5f * (N - 1)), 0, N - 1);
                        if (sdf[idx3(ix, iy, iz)] <= 0.0f) {
                            dSamples.push_back(views[v].sampleDepth01(float(px), float(py)));
                            zSamples.push_back(t);
                            break;
                        }
                    }
                }
            }
            if (dSamples.size() >= 400) {
                float dLo = pctInPlace(dSamples, 0.15f), dHi = pctInPlace(dSamples, 0.95f);
                float zLo = pctInPlace(zSamples, 0.15f), zHi = pctInPlace(zSamples, 0.95f);
                if (dHi - dLo > 0.08f) {
                    float scale = (zHi - zLo) / (dHi - dLo);
                    if (scale > 0.05f && scale <= 2.4f) {
                        views[v].depthScale = scale;
                        views[v].depthBias  = zHi - scale * dHi;
                        views[v].buildDepthMax(4);
                        log << "  Depth calibrated (" << views[v].name << "): scale="
                            << views[v].depthScale << ", bias=" << views[v].depthBias
                            << " (n=" << dSamples.size() << ")\n";
                    } else {
                        log << "  Depth skipped (" << views[v].name << "): unstable scale=" << scale << "\n";
                    }
                } else {
                    log << "  Depth skipped (" << views[v].name << "): low contrast dHi-dLo=" << (dHi - dLo) << "\n";
                }
            } else {
                log << "  Depth skipped (" << views[v].name << "): too few samples (n=" << dSamples.size() << ")\n";
            }
        }

        // 1) Gradient-gated gentle depth carving (surface curvature)
        // 2) Conservative dilated-max free-space occlusion carving (cuts ghost limb/gauntlet/spout extrusions
        //    in front of background torso/skirt/thigh without ever nicking foreground silhouettes!)
        const float tol = 0.025f;
        const float freeSpaceTol = 0.045f;
        const float offsetMargin = std::max(0.0f, -cfg.sdfOffset);
        const float depthCarveWeight = cfg.depthCarveWeight;

        #ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic)
        #endif
        for (int iz = 0; iz < N; ++iz) {
            float wz = gridCoord(iz);
            for (int iy = 0; iy < N; ++iy) {
                float wy = gridCoord(iy);
                for (int ix = 0; ix < N; ++ix) {
                    size_t id = idx3(ix, iy, iz);
                    if (sdf[id] > 0.08f) continue;
                    Vec3 p(gridCoord(ix), wy, wz);
                    float s = sdf[id];
                    for (int v = 0; v < numViews; ++v) {
                        if (views[v].skipped || views[v].depthScale <= 0.0f) continue;
                        float u, vv, z;
                        views[v].project(p, pxPerWorld, u, vv, z);
                        float d2d = views[v].sampleSDFPx(u, vv);
                        if (d2d > 0.5f) continue;
                        float d01 = views[v].sampleDepth01(u, vv);
                        // Gentle surface-curvature carving (gradient-gated to avoid 1-2px edge noise)
                        float gx = views[v].sampleDepth01(u + 3.0f, vv) - views[v].sampleDepth01(u - 3.0f, vv);
                        float gy = views[v].sampleDepth01(u, vv + 3.0f) - views[v].sampleDepth01(u, vv - 3.0f);
                        float grad = std::sqrt(gx * gx + gy * gy);
                        float gradW = 1.0f - smoothstep(0.05f, 0.16f, grad);
                        float rimW = smoothstep(0.5f, -3.5f, d2d);
                        float w = gradW * rimW;
                        if (w > 1e-4f) {
                            float zPred = views[v].depthScale * d01 + views[v].depthBias;
                            float excess = (z - (zPred + tol)) * depthCarveWeight * w;
                            if (excess > s) s = excess;
                        }
                        // Conservative free-space occlusion carving using 3px-dilated local max depth
                        // If a voxel is significantly closer to camera v than ANY surface within 3px of (u,vv),
                        // it is guaranteed empty space (e.g. ghost gauntlet/hand extrusion in front of skirt/thigh).
                        float dMax = views[v].sampleDepthMax01(u, vv);
                        float zPredMax = views[v].depthScale * dMax + views[v].depthBias;
                        float freeGap = z - (zPredMax + freeSpaceTol);
                        if (freeGap > 0.0f) {
                            float freeExcess = freeGap * 0.95f + offsetMargin;
                            if (freeExcess > s) s = freeExcess;
                        }
                    }
                    sdf[id] = s;
                }
            }
        }
    }

    // Separable 3D Gaussian smoothing on SDF to eliminate micro-slivers
    blurSDF3D(sdf, N, cfg.sdfBlurPasses);

    // Optional SDF shell offset (negative = inflate slightly outward for layered outfit/hair clearance)
    if (std::abs(cfg.sdfOffset) > 1e-6f) {
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static)
        #endif
        for (int64_t i = 0; i < static_cast<int64_t>(sdf.size()); ++i) {
            sdf[static_cast<size_t>(i)] += cfg.sdfOffset;
        }
    }

    // Step 3: Watertight Surface Nets Extraction
    Mesh mesh;
    int C = N - 1;
    std::vector<int32_t> cellVert(static_cast<size_t>(C) * C * C, -1);
    auto cellIdx = [&](int x, int y, int z) -> size_t {
        return (static_cast<size_t>(z) * C + y) * C + x;
    };

    static const int cornerOff[8][3] = {
        {0,0,0},{1,0,0},{0,1,0},{1,1,0},{0,0,1},{1,0,1},{0,1,1},{1,1,1}
    };
    static const int edges[12][2] = {
        {0,1},{2,3},{4,5},{6,7},
        {0,2},{1,3},{4,6},{5,7},
        {0,4},{1,5},{2,6},{3,7}
    };

    for (int cz = 0; cz < C; ++cz) {
        for (int cy = 0; cy < C; ++cy) {
            for (int cx = 0; cx < C; ++cx) {
                float val[8];
                int negCount = 0;
                for (int c = 0; c < 8; ++c) {
                    val[c] = sdf[idx3(cx + cornerOff[c][0], cy + cornerOff[c][1], cz + cornerOff[c][2])];
                    if (val[c] < 0.0f) ++negCount;
                }
                if (negCount == 0 || negCount == 8) continue;

                Vec3 sum(0, 0, 0);
                int crossCnt = 0;
                for (int e = 0; e < 12; ++e) {
                    int a = edges[e][0], b = edges[e][1];
                    if ((val[a] < 0.0f) == (val[b] < 0.0f)) continue;
                    float t = val[a] / (val[a] - val[b]);
                    Vec3 pa(gridCoord(cx + cornerOff[a][0]), gridCoord(cy + cornerOff[a][1]), gridCoord(cz + cornerOff[a][2]));
                    Vec3 pb(gridCoord(cx + cornerOff[b][0]), gridCoord(cy + cornerOff[b][1]), gridCoord(cz + cornerOff[b][2]));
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
    for (int z = 1; z < N - 1; ++z) {
        for (int y = 1; y < N - 1; ++y) {
            for (int x = 1; x < N - 1; ++x) {
                bool s0 = sdf[idx3(x, y, z)] < 0.0f;
                // X-edge: (x,y,z) -> (x+1,y,z)
                if (x < C) {
                    bool sx = sdf[idx3(x + 1, y, z)] < 0.0f;
                    if (s0 != sx) {
                        emitQuad(cellVert[cellIdx(x, y - 1, z - 1)],
                                 cellVert[cellIdx(x, y,     z - 1)],
                                 cellVert[cellIdx(x, y,     z    )],
                                 cellVert[cellIdx(x, y - 1, z    )], !s0);
                    }
                }
                // Y-edge: (x,y,z) -> (x,y+1,z)
                if (y < C) {
                    bool sy = sdf[idx3(x, y + 1, z)] < 0.0f;
                    if (s0 != sy) {
                        emitQuad(cellVert[cellIdx(x - 1, y, z - 1)],
                                 cellVert[cellIdx(x - 1, y, z    )],
                                 cellVert[cellIdx(x,     y, z    )],
                                 cellVert[cellIdx(x,     y, z - 1)], !s0);
                    }
                }
                // Z-edge: (x,y,z) -> (x,y,z+1)
                if (z < C) {
                    bool sz = sdf[idx3(x, y, z + 1)] < 0.0f;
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

    // Step 4: Edge-Preserving Bilateral Taubin Fairing
    bilateralTaubinSmooth(mesh, cfg.smoothIters, 0.45f, -0.47f, 0.38f);
    computeVertexNormals(mesh);

    // Step 4.2: IRLS Huber Damped Gauss-Newton Inverse Projection (Silhouette EDT + Cross-View MVS)
    if (cfg.refineIters > 0) {
        refineMeshInverseLeastSquares(mesh, views, pxPerWorld, cfg.sdfOffset, cfg.refineIters, log, "Inverse LS coarse");
    }

    // Step 4.5: Watertight Adaptive Red-Green Subdivision on High-Gradient Detail (Face/Eyes/Gloves/Laces)
    size_t preSubdivVerts = mesh.pos.size();
    if (cfg.adaptiveSubdiv > 0) {
        adaptiveSubdivideHighGradient(mesh, views, pxPerWorld, cfg.adaptiveSubdiv, log);
    }

    // Step 4.7: Fine-Level Inverse Projection Polish on Newly Subdivided Edges
    if (cfg.refineIters > 0 && mesh.pos.size() > preSubdivVerts) {
        refineMeshInverseLeastSquares(mesh, views, pxPerWorld, cfg.sdfOffset, 2, log, "Inverse LS fine");
    }

    // Step 5: Occlusion-Aware Multi-View Albedo Projection & Optional Normal Map Fusion
    for (int v = 0; v < numViews; ++v) {
        if (views[v].skipped) continue;
        rasterizeViewZBuffer(views[v], mesh, pxPerWorld);
    }

    size_t nv = mesh.pos.size();
    mesh.col.resize(nv, Vec3(0.5f, 0.5f, 0.5f));
    std::vector<uint8_t> hasValidCol(nv, 0);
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

        for (int v = 0; v < numViews; ++v) {
            if (views[v].skipped) continue;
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

            // Strict depth-layer consistency gate: if the vertex sits closer to camera v than what
            // view v's depth map sees at (u,vv) (e.g. foreground gauntlet overlapping background waist potion),
            // reject view v completely so background textures never bleed onto foreground limbs!
            float depthGate = 1.0f;
            if (views[v].depthScale > 0.0f) {
                float zPred = views[v].depthScale * views[v].sampleDepth01(u, vv) + views[v].depthBias;
                float frontGap = z - zPred;
                if (frontGap > 0.055f) continue;
                depthGate = smoothstep(0.055f, 0.022f, frontGap) * smoothstep(0.16f, 0.06f, std::abs(frontGap));
                if (depthGate <= 1e-4f) continue;
            }

            float wC = std::pow(cosA, 4.0f) * rimFactor * depthGate;
            colAcc += views[v].albedo.sampleRGBBilinear(u, vv) * wC;
            colW += wC;

            if (useNormal && views[v].hasNormal) {
                float wN = std::pow(cosA, 3.0f) * rimFactor * depthGate;
                Vec3 wn = views[v].sampleWorldNormal(u, vv);
                if (dot(wn, ng) > 0.0f) {
                    nrmAcc += wn * wN;
                    nrmW += wN;
                }
            }
        }

        if (colW > 1e-6f) {
            mesh.col[idx] = colAcc * (1.0f / colW);
            hasValidCol[idx] = 1;
        }

        if (useNormal) {
            fusedNormals[idx] = normalize(nrmAcc * (1.0f / std::max(nrmW, 1e-6f)));
        } else {
            fusedNormals[idx] = ng;
        }
    }

    // Harmonic Mesh-Graph Inpainting for self-occluded vertices (e.g. thigh behind hand, skirt behind gauntlet):
    // NEVER project an occluding foreground limb's texture onto the occluded body surface behind it!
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
            // BFS wave initialization from valid boundary so every occluded region gets clean nearest-surface seed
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
                    int cnt = 0;
                    for (uint32_t nb : adj[u]) {
                        if (filled[nb]) {
                            acc += mesh.col[nb];
                            ++cnt;
                        }
                    }
                    if (cnt > 0) {
                        mesh.col[u] = acc * (1.0f / float(cnt));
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

    // Step 5.5: Frequency-Decomposed Edge-Aware Micro-Relief & Post-Relief Normal Re-Fusion
    if (useNormal && cfg.relief > 0.0f) {
        applyFrequencyMicroRelief(mesh, mesh.nrm, fusedNormals, cfg.relief, 0.35f);
        computeVertexNormals(mesh);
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
    if (!writeGLB(glbPath, mesh)) {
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
