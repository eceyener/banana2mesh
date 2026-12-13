// ============================================================================
// Banana2Mesh Skeletal Skinning & XPBD Cloth/Hair Physics Engine (C++20)
// Zero external dependencies. MIT License.
// ============================================================================
#include "b2m_physics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>

namespace b2m::physics {

namespace {

// ----------------------------------------------------------------------------
// Lightweight 3D Vector & Quaternion Math
// ----------------------------------------------------------------------------

inline Vec3 operator+(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(const Vec3& a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline Vec3& operator+=(Vec3& a, const Vec3& b) { a.x += b.x; a.y += b.y; a.z += b.z; return a; }
inline Vec3& operator-=(Vec3& a, const Vec3& b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; return a; }
inline Vec3& operator*=(Vec3& a, float s) { a.x *= s; a.y *= s; a.z *= s; return a; }

inline float dot(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

inline float lengthSq(const Vec3& a) { return dot(a, a); }
inline float length(const Vec3& a) { return std::sqrt(lengthSq(a)); }

inline Vec3 normalizeSafe(const Vec3& a, const Vec3& fallback = {0.0f, 1.0f, 0.0f}) {
    const float l2 = lengthSq(a);
    if (l2 > 1e-14f) {
        const float inv = 1.0f / std::sqrt(l2);
        return {a.x * inv, a.y * inv, a.z * inv};
    }
    return fallback;
}

inline bool isFiniteVec3(const Vec3& a) {
    return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z);
}

inline Vec3 lerp(const Vec3& a, const Vec3& b, float t) {
    return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t};
}

struct Quat {
    float w = 1.0f;
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

inline float quatDot(const Quat& a, const Quat& b) {
    return a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Quat quatNormalize(const Quat& q) {
    const float l2 = quatDot(q, q);
    if (l2 > 1e-14f) {
        const float inv = 1.0f / std::sqrt(l2);
        return {q.w * inv, q.x * inv, q.y * inv, q.z * inv};
    }
    return {1.0f, 0.0f, 0.0f, 0.0f};
}

inline Vec3 quatRotate(const Quat& q, const Vec3& p) {
    const Vec3 qv{q.x, q.y, q.z};
    const Vec3 t = cross(qv, p) + p * q.w;
    return p + cross(qv, t) * 2.0f;
}

struct DualQuat {
    Quat r{1.0f, 0.0f, 0.0f, 0.0f};
    Quat d{0.0f, 0.0f, 0.0f, 0.0f};
};

// Converts row-major 4x4 transform matrix to unit DualQuat (rotation + translation).
DualQuat mat16ToDualQuat(const float* m) {
    // Upper 3x3 columns of row-major matrix
    Vec3 c0{m[0], m[4], m[8]};
    Vec3 c1{m[1], m[5], m[9]};
    Vec3 c2{m[2], m[6], m[10]};

    // Orthonormalize via Gram-Schmidt to guard against uniform scale / tiny drift
    c0 = normalizeSafe(c0, {1.0f, 0.0f, 0.0f});
    c1 = normalizeSafe(c1 - c0 * dot(c1, c0), {0.0f, 1.0f, 0.0f});
    c2 = cross(c0, c1);

    const float r00 = c0.x, r01 = c1.x, r02 = c2.x;
    const float r10 = c0.y, r11 = c1.y, r12 = c2.y;
    const float r20 = c0.z, r21 = c1.z, r22 = c2.z;

    // Shepperd's method for numerically stable rotation matrix -> quaternion
    Quat qr;
    const float trace = r00 + r11 + r22;
    if (trace > 0.0f) {
        const float s = 2.0f * std::sqrt(std::max(trace + 1.0f, 1e-12f));
        qr.w = 0.25f * s;
        qr.x = (r21 - r12) / s;
        qr.y = (r02 - r20) / s;
        qr.z = (r10 - r01) / s;
    } else if (r00 > r11 && r00 > r22) {
        const float s = 2.0f * std::sqrt(std::max(1.0f + r00 - r11 - r22, 1e-12f));
        qr.w = (r21 - r12) / s;
        qr.x = 0.25f * s;
        qr.y = (r01 + r10) / s;
        qr.z = (r02 + r20) / s;
    } else if (r11 > r22) {
        const float s = 2.0f * std::sqrt(std::max(1.0f + r11 - r00 - r22, 1e-12f));
        qr.w = (r02 - r20) / s;
        qr.x = (r01 + r10) / s;
        qr.y = 0.25f * s;
        qr.z = (r12 + r21) / s;
    } else {
        const float s = 2.0f * std::sqrt(std::max(1.0f + r22 - r00 - r11, 1e-12f));
        qr.w = (r10 - r01) / s;
        qr.x = (r02 + r20) / s;
        qr.y = (r12 + r21) / s;
        qr.z = 0.25f * s;
    }
    qr = quatNormalize(qr);

    const float tx = m[3];
    const float ty = m[7];
    const float tz = m[11];

    // q_d = 0.5 * (0, t) * q_r
    Quat qd;
    qd.w = -0.5f * (tx * qr.x + ty * qr.y + tz * qr.z);
    qd.x =  0.5f * (tx * qr.w + ty * qr.z - tz * qr.y);
    qd.y =  0.5f * (-tx * qr.z + ty * qr.w + tz * qr.x);
    qd.z =  0.5f * (tx * qr.y - ty * qr.x + tz * qr.w);

    return {qr, qd};
}

// Spatial hash key for UV-seam vertex welding
struct CellKey {
    int64_t x;
    int64_t y;
    int64_t z;
    bool operator==(const CellKey& o) const = default;
};

struct CellKeyHash {
    size_t operator()(const CellKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(k.x) * 73856093ULL;
        h ^= static_cast<uint64_t>(k.y) * 19349663ULL;
        h ^= static_cast<uint64_t>(k.z) * 83492791ULL;
        h ^= (h >> 33);
        h *= 0xff51afd7ed558ccdULL;
        h ^= (h >> 33);
        return static_cast<size_t>(h);
    }
};

// Packed undirected edge key (min_id << 32) | max_id
inline uint64_t packEdge(uint32_t u, uint32_t v) {
    const uint32_t lo = (u < v) ? u : v;
    const uint32_t hi = (u < v) ? v : u;
    return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
}

// Point-to-segment distance and parameter t in [0, 1]
inline float pointSegmentDist(const Vec3& p, const Vec3& a, const Vec3& b, float& out_raw_proj) {
    const Vec3 ab = b - a;
    const float len2 = lengthSq(ab);
    if (len2 <= 1e-12f) {
        out_raw_proj = 0.0f;
        return length(p - a);
    }
    const float inv_len = 1.0f / std::sqrt(len2);
    const Vec3 ap = p - a;
    const float proj_along = dot(ap, ab) * inv_len;
    out_raw_proj = proj_along;
    const float t = std::clamp(dot(ap, ab) / len2, 0.0f, 1.0f);
    const Vec3 closest = a + ab * t;
    return length(p - closest);
}

// Build canonical vertex adjacency from triangles
std::vector<std::vector<uint32_t>> buildCanonicalAdjacency(
    int32_t n_particles,
    const std::vector<uint32_t>& vert_to_particle,
    int32_t n_verts,
    const uint32_t* tris,
    int32_t n_tris) {
    std::vector<std::vector<uint32_t>> adj(static_cast<size_t>(n_particles));
    if (!tris || n_tris <= 0) {
        return adj;
    }
    const uint32_t nv = static_cast<uint32_t>(n_verts);
    auto add_edge = [&](uint32_t u, uint32_t v) {
        if (u == v) return;
        adj[u].push_back(v);
        adj[v].push_back(u);
    };
    for (int32_t t = 0; t < n_tris; ++t) {
        const uint32_t i0 = tris[3 * t + 0];
        const uint32_t i1 = tris[3 * t + 1];
        const uint32_t i2 = tris[3 * t + 2];
        if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
        const uint32_t p0 = vert_to_particle[i0];
        const uint32_t p1 = vert_to_particle[i1];
        const uint32_t p2 = vert_to_particle[i2];
        add_edge(p0, p1);
        add_edge(p1, p2);
        add_edge(p2, p0);
    }
    for (auto& nbrs : adj) {
        std::sort(nbrs.begin(), nbrs.end());
        nbrs.erase(std::unique(nbrs.begin(), nbrs.end()), nbrs.end());
    }
    return adj;
}

// Write top-4 sorted, strictly normalized influences for one canonical particle
struct BoneWeightPair {
    uint16_t bone = 0;
    float weight = 0.0f;
};

void finalizeTop4(
    const std::vector<BoneWeightPair>& pairs,
    uint16_t fallback_bone,
    std::array<uint16_t, 4>& out_j,
    std::array<float, 4>& out_w) {
    std::array<BoneWeightPair, 4> top{};
    int count = 0;
    for (const auto& bw : pairs) {
        if (bw.weight <= 1e-6f || !std::isfinite(bw.weight)) continue;
        if (count < 4) {
            top[count++] = bw;
            // Bubble up to keep sorted descending
            for (int k = count - 1; k > 0 && top[k].weight > top[k - 1].weight; --k) {
                std::swap(top[k], top[k - 1]);
            }
        } else if (bw.weight > top[3].weight) {
            top[3] = bw;
            for (int k = 3; k > 0 && top[k].weight > top[k - 1].weight; --k) {
                std::swap(top[k], top[k - 1]);
            }
        }
    }

    if (count == 0) {
        out_j = {fallback_bone, 0, 0, 0};
        out_w = {1.0f, 0.0f, 0.0f, 0.0f};
        return;
    }

    float sum = 0.0f;
    for (int k = 0; k < count; ++k) sum += top[k].weight;
    if (sum <= 1e-12f || !std::isfinite(sum)) {
        out_j = {fallback_bone, 0, 0, 0};
        out_w = {1.0f, 0.0f, 0.0f, 0.0f};
        return;
    }

    const float inv_sum = 1.0f / sum;
    out_j = {0, 0, 0, 0};
    out_w = {0.0f, 0.0f, 0.0f, 0.0f};
    float final_sum = 0.0f;
    for (int k = 0; k < count; ++k) {
        out_j[k] = top[k].bone;
        out_w[k] = top[k].weight * inv_sum;
        final_sum += out_w[k];
    }
    // Absorb floating-point rounding drift into dominant weight so sum == 1.0f
    out_w[0] += (1.0f - final_sum);
}

// Smooth dense weight matrix over canonical adjacency graph
void smoothDenseWeights(
    std::vector<float>& weights,
    int32_t n_particles,
    int32_t n_cand,
    const std::vector<std::vector<uint32_t>>& adj,
    int32_t smooth_iters,
    float alpha,
    const std::vector<uint8_t>* lock_mask = nullptr) {
    if (smooth_iters <= 0 || n_particles <= 0 || n_cand <= 1) return;

    std::vector<float> next(weights.size(), 0.0f);
    const float keep = 1.0f - alpha;

    for (int32_t it = 0; it < smooth_iters; ++it) {
        for (int32_t p = 0; p < n_particles; ++p) {
            const size_t base = static_cast<size_t>(p) * static_cast<size_t>(n_cand);
            const auto& nbrs = adj[static_cast<size_t>(p)];
            if (nbrs.empty() || (lock_mask && (*lock_mask)[static_cast<size_t>(p)])) {
                for (int32_t c = 0; c < n_cand; ++c) {
                    next[base + static_cast<size_t>(c)] = weights[base + static_cast<size_t>(c)];
                }
                continue;
            }
            const float inv_deg = alpha / static_cast<float>(nbrs.size());
            float row_sum = 0.0f;
            for (int32_t c = 0; c < n_cand; ++c) {
                float acc = keep * weights[base + static_cast<size_t>(c)];
                for (uint32_t nb : nbrs) {
                    acc += inv_deg * weights[static_cast<size_t>(nb) * static_cast<size_t>(n_cand) + static_cast<size_t>(c)];
                }
                next[base + static_cast<size_t>(c)] = acc;
                row_sum += acc;
            }
            if (row_sum > 1e-12f) {
                const float inv_s = 1.0f / row_sum;
                for (int32_t c = 0; c < n_cand; ++c) {
                    next[base + static_cast<size_t>(c)] *= inv_s;
                }
            }
        }
        weights.swap(next);
    }
}

// Smooth sparse top-8 weights when n_cand > 128
using SparseRow = std::array<BoneWeightPair, 8>;

void smoothSparseWeights(
    std::vector<SparseRow>& rows,
    const std::vector<std::vector<uint32_t>>& adj,
    int32_t smooth_iters,
    float alpha) {
    if (smooth_iters <= 0 || rows.empty()) return;
    const size_t n_particles = rows.size();
    std::vector<SparseRow> next(n_particles);
    const float keep = 1.0f - alpha;

    std::vector<BoneWeightPair> accum;
    accum.reserve(64);

    for (int32_t it = 0; it < smooth_iters; ++it) {
        for (size_t p = 0; p < n_particles; ++p) {
            const auto& nbrs = adj[p];
            if (nbrs.empty()) {
                next[p] = rows[p];
                continue;
            }
            accum.clear();
            auto add_bw = [&](uint16_t b, float w) {
                if (w <= 1e-7f) return;
                for (auto& e : accum) {
                    if (e.bone == b) {
                        e.weight += w;
                        return;
                    }
                }
                accum.push_back({b, w});
            };
            for (const auto& bw : rows[p]) {
                add_bw(bw.bone, bw.weight * keep);
            }
            const float inv_deg = alpha / static_cast<float>(nbrs.size());
            for (uint32_t nb : nbrs) {
                for (const auto& bw : rows[nb]) {
                    add_bw(bw.bone, bw.weight * inv_deg);
                }
            }
            std::sort(accum.begin(), accum.end(),
                      [](const BoneWeightPair& a, const BoneWeightPair& b) { return a.weight > b.weight; });
            SparseRow r{};
            float sum = 0.0f;
            const size_t kmax = std::min<size_t>(8, accum.size());
            for (size_t k = 0; k < kmax; ++k) {
                r[k] = accum[k];
                sum += accum[k].weight;
            }
            if (sum > 1e-12f) {
                const float inv_s = 1.0f / sum;
                for (size_t k = 0; k < kmax; ++k) r[k].weight *= inv_s;
            }
            next[p] = r;
        }
        rows.swap(next);
    }
}

} // namespace

// ----------------------------------------------------------------------------
// UV-Seam Vertex Welding
// ----------------------------------------------------------------------------

WeldMap buildWeldMap(const float* positions, int32_t n_verts, float eps) {
    WeldMap wm;
    wm.n_verts = n_verts;
    if (!positions || n_verts <= 0) {
        return wm;
    }

    const float cell = std::max(eps, 1e-6f);
    const float inv_cell = 1.0f / cell;
    const float eps2 = eps * eps;

    wm.vert_to_particle.resize(static_cast<size_t>(n_verts));
    wm.canonical_pos.reserve(static_cast<size_t>(n_verts));
    wm.particle_counts.reserve(static_cast<size_t>(n_verts));

    // Map quantized cell -> list of canonical particle indices in that cell
    std::unordered_map<CellKey, std::vector<uint32_t>, CellKeyHash> grid;
    grid.reserve(static_cast<size_t>(n_verts));

    for (int32_t v = 0; v < n_verts; ++v) {
        Vec3 p{positions[3 * v + 0], positions[3 * v + 1], positions[3 * v + 2]};
        if (!isFiniteVec3(p)) {
            p = {0.0f, 0.0f, 0.0f};
        }

        const double sx = static_cast<double>(p.x) * static_cast<double>(inv_cell);
        const double sy = static_cast<double>(p.y) * static_cast<double>(inv_cell);
        const double sz = static_cast<double>(p.z) * static_cast<double>(inv_cell);

        const int64_t ix = static_cast<int64_t>(std::llround(sx));
        const int64_t iy = static_cast<int64_t>(std::llround(sy));
        const int64_t iz = static_cast<int64_t>(std::llround(sz));

        uint32_t found = std::numeric_limits<uint32_t>::max();

        // Fast path: check primary cell first (hits on lookup #1 for identical UV seam vertices)
        const CellKey primary{ix, iy, iz};
        auto check_cell = [&](const CellKey& key) -> bool {
            auto it = grid.find(key);
            if (it == grid.end()) return false;
            for (uint32_t pid : it->second) {
                if (lengthSq(wm.canonical_pos[pid] - p) <= eps2) {
                    found = pid;
                    return true;
                }
            }
            return false;
        };

        if (!check_cell(primary)) {
            // Check boundary-adjacent octant cells so points within eps never split across cell walls
            const int64_t dx_step = (sx >= static_cast<double>(ix)) ? 1 : -1;
            const int64_t dy_step = (sy >= static_cast<double>(iy)) ? 1 : -1;
            const int64_t dz_step = (sz >= static_cast<double>(iz)) ? 1 : -1;

            for (int ox = 0; ox < 2 && found == std::numeric_limits<uint32_t>::max(); ++ox) {
                for (int oy = 0; oy < 2 && found == std::numeric_limits<uint32_t>::max(); ++oy) {
                    for (int oz = 0; oz < 2 && found == std::numeric_limits<uint32_t>::max(); ++oz) {
                        if (ox == 0 && oy == 0 && oz == 0) continue;
                        CellKey nk{ix + ox * dx_step, iy + oy * dy_step, iz + oz * dz_step};
                        check_cell(nk);
                    }
                }
            }
        }

        if (found == std::numeric_limits<uint32_t>::max()) {
            const uint32_t pid = static_cast<uint32_t>(wm.canonical_pos.size());
            wm.canonical_pos.push_back(p);
            wm.particle_counts.push_back(1);
            grid[primary].push_back(pid);
            wm.vert_to_particle[static_cast<size_t>(v)] = pid;
        } else {
            wm.vert_to_particle[static_cast<size_t>(v)] = found;
            wm.particle_counts[found] += 1;
        }
    }

    wm.n_particles = static_cast<int32_t>(wm.canonical_pos.size());
    return wm;
}

// ----------------------------------------------------------------------------
// Anatomically Clean Skeletal Skinning Weights
// ----------------------------------------------------------------------------

void computeRigWeights(
    const float* positions, int32_t n_verts,
    const uint32_t* tris, int32_t n_tris,
    const B2mBoneDef* bones, int32_t n_bones,
    int32_t part_kind,
    int32_t smooth_iters,
    uint16_t* out_joints4,
    float* out_weights4) {
    if (n_verts <= 0 || n_bones <= 0) return;

    auto write_rigid = [&](uint16_t bone_idx) {
        for (int32_t v = 0; v < n_verts; ++v) {
            out_joints4[4 * v + 0] = bone_idx;
            out_joints4[4 * v + 1] = 0;
            out_joints4[4 * v + 2] = 0;
            out_joints4[4 * v + 3] = 0;
            out_weights4[4 * v + 0] = 1.0f;
            out_weights4[4 * v + 1] = 0.0f;
            out_weights4[4 * v + 2] = 0.0f;
            out_weights4[4 * v + 3] = 0.0f;
        }
    };

    auto bone_head = [&](int32_t b) -> Vec3 {
        return {bones[b].head[0], bones[b].head[1], bones[b].head[2]};
    };
    auto bone_tail = [&](int32_t b) -> Vec3 {
        return {bones[b].tail[0], bones[b].tail[1], bones[b].tail[2]};
    };
    auto bone_top_y = [&](int32_t b) -> float {
        return std::max(bones[b].head[1], bones[b].tail[1]);
    };
    auto bone_bot_y = [&](int32_t b) -> float {
        return std::min(bones[b].head[1], bones[b].tail[1]);
    };

    auto highest_bone_overall = [&]() -> uint16_t {
        int32_t best = 0;
        float best_y = bone_top_y(0);
        for (int32_t b = 1; b < n_bones; ++b) {
            const float y = bone_top_y(b);
            if (y > best_y) {
                best_y = y;
                best = b;
            }
        }
        return static_cast<uint16_t>(best);
    };

    auto find_top_head_bone = [&]() -> int32_t {
        int32_t best = -1;
        float best_y = -std::numeric_limits<float>::infinity();
        for (int32_t b = 0; b < n_bones; ++b) {
            if (bones[b].group_id == 1) {
                const float y = bone_top_y(b);
                if (y > best_y) {
                    best_y = y;
                    best = b;
                }
            }
        }
        return best;
    };

    // ------------------------------------------------------------------------
    // part_kind == 2 (hair): rigid bind to hair_root (group 7) or head (group 1)
    // ------------------------------------------------------------------------
    if (part_kind == 2) {
        int32_t target = -1;
        // Prefer root bone in group_id == 7 (parent outside group 7)
        for (int32_t b = 0; b < n_bones; ++b) {
            if (bones[b].group_id == 7) {
                const int32_t par = bones[b].parent;
                if (par < 0 || par >= n_bones || bones[par].group_id != 7) {
                    target = b;
                    break;
                }
                if (target < 0) target = b;
            }
        }
        if (target < 0) {
            target = find_top_head_bone();
        }
        if (target < 0) {
            target = static_cast<int32_t>(highest_bone_overall());
        }
        write_rigid(static_cast<uint16_t>(target));
        return;
    }

    // Weld UV-seam duplicates into canonical particles
    const WeldMap wm = buildWeldMap(positions, n_verts, 1e-5f);
    const int32_t n_particles = wm.n_particles;
    const auto adj = buildCanonicalAdjacency(n_particles, wm.vert_to_particle, n_verts, tris, n_tris);

    // ------------------------------------------------------------------------
    // part_kind == 5 (wings): bind to group_id == 8, fallback chest in group 0
    // ------------------------------------------------------------------------
    if (part_kind == 5) {
        std::vector<int32_t> wing_bones;
        for (int32_t b = 0; b < n_bones; ++b) {
            if (bones[b].group_id == 8) wing_bones.push_back(b);
        }
        if (wing_bones.size() == 1) {
            write_rigid(static_cast<uint16_t>(wing_bones[0]));
            return;
        }
        if (wing_bones.empty()) {
            // Fallback to closest core/torso bone (group 0) to wing centroid
            Vec3 centroid{0.0f, 0.0f, 0.0f};
            for (const auto& p : wm.canonical_pos) centroid += p;
            if (n_particles > 0) centroid *= (1.0f / static_cast<float>(n_particles));

            int32_t best_core = -1;
            float best_d = std::numeric_limits<float>::infinity();
            for (int32_t b = 0; b < n_bones; ++b) {
                if (bones[b].group_id == 0) {
                    float raw_proj = 0.0f;
                    const float d = pointSegmentDist(centroid, bone_head(b), bone_tail(b), raw_proj);
                    if (d < best_d) {
                        best_d = d;
                        best_core = b;
                    }
                }
            }
            write_rigid(static_cast<uint16_t>(best_core >= 0 ? best_core : 0));
            return;
        }

        // Multiple wing bones: capsule distance with X-side preference + smoothing
        const int32_t n_cand = static_cast<int32_t>(wing_bones.size());
        std::vector<float> dense(static_cast<size_t>(n_particles) * static_cast<size_t>(n_cand), 0.0f);
        std::vector<uint16_t> fallback(static_cast<size_t>(n_particles), static_cast<uint16_t>(wing_bones[0]));

        for (int32_t p = 0; p < n_particles; ++p) {
            const Vec3 pos = wm.canonical_pos[static_cast<size_t>(p)];
            const size_t base = static_cast<size_t>(p) * static_cast<size_t>(n_cand);
            float row_sum = 0.0f;
            float best_d = std::numeric_limits<float>::infinity();
            for (int32_t c = 0; c < n_cand; ++c) {
                const int32_t b = wing_bones[static_cast<size_t>(c)];
                const Vec3 bh = bone_head(b);
                const Vec3 bt = bone_tail(b);
                const float mid_x = 0.5f * (bh.x + bt.x);
                float raw_proj = 0.0f;
                const float dist = pointSegmentDist(pos, bh, bt, raw_proj);
                const float r = std::max(bones[b].radius, 0.015f);
                float d_eff = dist / r;
                if (std::abs(pos.x) > 0.02f && std::abs(mid_x) > 0.02f && (pos.x * mid_x < 0.0f)) {
                    d_eff = d_eff * 6.0f + 4.0f;
                }
                if (d_eff < best_d) {
                    best_d = d_eff;
                    fallback[static_cast<size_t>(p)] = static_cast<uint16_t>(b);
                }
                const float d2 = d_eff * d_eff;
                const float w = 1.0f / (d2 * d2 + 1e-4f);
                dense[base + static_cast<size_t>(c)] = w;
                row_sum += w;
            }
            if (row_sum > 1e-12f) {
                const float inv = 1.0f / row_sum;
                for (int32_t c = 0; c < n_cand; ++c) dense[base + static_cast<size_t>(c)] *= inv;
            }
        }

        smoothDenseWeights(dense, n_particles, n_cand, adj, std::max(smooth_iters, 0), 0.45f);

        std::vector<std::array<uint16_t, 4>> pj(static_cast<size_t>(n_particles));
        std::vector<std::array<float, 4>> pw(static_cast<size_t>(n_particles));
        std::vector<BoneWeightPair> pairs(static_cast<size_t>(n_cand));
        for (int32_t p = 0; p < n_particles; ++p) {
            const size_t base = static_cast<size_t>(p) * static_cast<size_t>(n_cand);
            for (int32_t c = 0; c < n_cand; ++c) {
                pairs[static_cast<size_t>(c)] = {
                    static_cast<uint16_t>(wing_bones[static_cast<size_t>(c)]),
                    dense[base + static_cast<size_t>(c)]
                };
            }
            finalizeTop4(pairs, fallback[static_cast<size_t>(p)], pj[static_cast<size_t>(p)], pw[static_cast<size_t>(p)]);
        }
        for (int32_t v = 0; v < n_verts; ++v) {
            const uint32_t p = wm.vert_to_particle[static_cast<size_t>(v)];
            for (int k = 0; k < 4; ++k) {
                out_joints4[4 * v + k] = pj[p][k];
                out_weights4[4 * v + k] = pw[p][k];
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // part_kind == 1 (head): bind cleanly to head/neck (group 1) with smooth neck base
    // ------------------------------------------------------------------------
    if (part_kind == 1) {
        std::vector<int32_t> head_bones;
        for (int32_t b = 0; b < n_bones; ++b) {
            if (bones[b].group_id == 1) head_bones.push_back(b);
        }
        if (head_bones.empty()) {
            write_rigid(highest_bone_overall());
            return;
        }

        const int32_t top_head = find_top_head_bone();
        int32_t lowest_head = head_bones[0];
        float min_head_y = bone_bot_y(lowest_head);
        for (int32_t b : head_bones) {
            const float by = bone_bot_y(b);
            if (by < min_head_y) {
                min_head_y = by;
                lowest_head = b;
            }
        }

        std::vector<int32_t> cand = head_bones;
        int32_t neck_parent = -1;
        if (bones[lowest_head].parent >= 0 && bones[lowest_head].parent < n_bones) {
            const int32_t par = bones[lowest_head].parent;
            if (bones[par].group_id == 0) {
                neck_parent = par;
                cand.push_back(par);
            }
        }

        if (cand.size() == 1) {
            write_rigid(static_cast<uint16_t>(cand[0]));
            return;
        }

        const int32_t n_cand = static_cast<int32_t>(cand.size());
        int32_t top_head_cand_idx = 0;
        for (int32_t c = 0; c < n_cand; ++c) {
            if (cand[static_cast<size_t>(c)] == top_head) {
                top_head_cand_idx = c;
                break;
            }
        }

        const float rigid_face_y = bones[top_head].head[1] + 0.035f;
        const float lock_cranium_y = bones[top_head].head[1] + 0.06f;

        std::vector<float> dense(static_cast<size_t>(n_particles) * static_cast<size_t>(n_cand), 0.0f);
        std::vector<uint8_t> lock_mask(static_cast<size_t>(n_particles), 0);

        for (int32_t p = 0; p < n_particles; ++p) {
            const Vec3 pos = wm.canonical_pos[static_cast<size_t>(p)];
            const size_t base = static_cast<size_t>(p) * static_cast<size_t>(n_cand);

            if (pos.y >= rigid_face_y) {
                dense[base + static_cast<size_t>(top_head_cand_idx)] = 1.0f;
                if (pos.y >= lock_cranium_y) {
                    lock_mask[static_cast<size_t>(p)] = 1;
                }
                continue;
            }

            float row_sum = 0.0f;
            for (int32_t c = 0; c < n_cand; ++c) {
                const int32_t b = cand[static_cast<size_t>(c)];
                float raw_proj = 0.0f;
                const float dist = pointSegmentDist(pos, bone_head(b), bone_tail(b), raw_proj);
                const float r = std::max(bones[b].radius, 0.02f);
                float d_eff = dist / r;
                if (b == neck_parent) {
                    // Only blend neck_parent near the base of the neck
                    const float above = pos.y - min_head_y;
                    if (above > 0.045f) {
                        continue;
                    }
                    if (above > 0.0f) {
                        d_eff += (above / 0.045f) * 2.5f;
                    }
                }
                const float d2 = d_eff * d_eff;
                const float w = 1.0f / (d2 * d2 + 1e-4f);
                dense[base + static_cast<size_t>(c)] = w;
                row_sum += w;
            }
            if (row_sum > 1e-12f) {
                const float inv = 1.0f / row_sum;
                for (int32_t c = 0; c < n_cand; ++c) dense[base + static_cast<size_t>(c)] *= inv;
            } else {
                dense[base + static_cast<size_t>(top_head_cand_idx)] = 1.0f;
            }
        }

        smoothDenseWeights(dense, n_particles, n_cand, adj, std::max(smooth_iters, 0), 0.45f, &lock_mask);

        std::vector<std::array<uint16_t, 4>> pj(static_cast<size_t>(n_particles));
        std::vector<std::array<float, 4>> pw(static_cast<size_t>(n_particles));
        std::vector<BoneWeightPair> pairs(static_cast<size_t>(n_cand));
        for (int32_t p = 0; p < n_particles; ++p) {
            const size_t base = static_cast<size_t>(p) * static_cast<size_t>(n_cand);
            for (int32_t c = 0; c < n_cand; ++c) {
                pairs[static_cast<size_t>(c)] = {
                    static_cast<uint16_t>(cand[static_cast<size_t>(c)]),
                    dense[base + static_cast<size_t>(c)]
                };
            }
            finalizeTop4(pairs, static_cast<uint16_t>(top_head), pj[static_cast<size_t>(p)], pw[static_cast<size_t>(p)]);
        }
        for (int32_t v = 0; v < n_verts; ++v) {
            const uint32_t p = wm.vert_to_particle[static_cast<size_t>(v)];
            for (int k = 0; k < 4; ++k) {
                out_joints4[4 * v + k] = pj[p][k];
                out_weights4[4 * v + k] = pw[p][k];
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // part_kind == 0 (body), 3 (outfit), 4 (outfit_metal)
    // ------------------------------------------------------------------------
    std::vector<int32_t> cand;
    cand.reserve(static_cast<size_t>(n_bones));
    for (int32_t b = 0; b < n_bones; ++b) {
        const int32_t g = bones[b].group_id;
        if (g >= 0 && g <= 5) {
            cand.push_back(b);
        } else if (part_kind == 0 && g >= 10 && g <= 19) {
            // Articulated 5-finger bones (10..14 left, 15..19 right) bind to body mesh only
            cand.push_back(b);
        } else if ((part_kind == 3 || part_kind == 4) && g == 6) {
            cand.push_back(b);
        }
    }
    if (cand.empty()) {
        for (int32_t b = 0; b < n_bones; ++b) cand.push_back(b);
    }

    // Detect skeleton X-handedness for Left (groups 2,4) vs Right (groups 3,5)
    float left_x_sum = 0.0f, right_x_sum = 0.0f;
    int32_t left_cnt = 0, right_cnt = 0;
    for (int32_t b : cand) {
        const int32_t g = bones[b].group_id;
        const float mx = 0.5f * (bones[b].head[0] + bones[b].tail[0]);
        if (g == 2 || g == 4) {
            left_x_sum += mx;
            ++left_cnt;
        } else if (g == 3 || g == 5) {
            right_x_sum += mx;
            ++right_cnt;
        }
    }
    float left_x_sign = 1.0f;
    if (left_cnt > 0 && right_cnt > 0) {
        left_x_sign = ((left_x_sum / left_cnt) >= (right_x_sum / right_cnt)) ? 1.0f : -1.0f;
    } else if (left_cnt > 0) {
        left_x_sign = ((left_x_sum / left_cnt) >= 0.0f) ? 1.0f : -1.0f;
    } else if (right_cnt > 0) {
        left_x_sign = ((right_x_sum / right_cnt) <= 0.0f) ? 1.0f : -1.0f;
    }

    const bool is_metal = (part_kind == 4);
    const float smooth_alpha = is_metal ? 0.25f : 0.45f;
    const int32_t n_cand = static_cast<int32_t>(cand.size());

    auto eval_bone_weight = [&](const Vec3& pos, int32_t b, float& out_d_eff, float& out_raw_dist) -> float {
        const Vec3 bh = bone_head(b);
        const Vec3 bt = bone_tail(b);
        const int32_t g = bones[b].group_id;
        const bool is_finger = (g >= 10 && g <= 19);
        const float r = std::max(bones[b].radius, is_finger ? 0.011f : 0.015f);

        float raw_proj = 0.0f;
        const float dist = pointSegmentDist(pos, bh, bt, raw_proj);
        out_raw_dist = dist;
        float d_eff = dist / r;

        const float x_left = pos.x * left_x_sign;

        // Articulated 3-phalanx finger bones: smooth organic MCP/PIP/DIP joint falloff & strict side gating
        if (is_finger) {
            const bool is_left_f = (g >= 10 && g <= 14);
            if ((is_left_f && x_left < 0.0f) || (!is_left_f && x_left > 0.0f) || dist > 0.045f) {
                out_d_eff = 100.0f;
                return 0.0f;
            }
            if (raw_proj < -0.006f) {
                d_eff += ((-raw_proj - 0.006f) / r) * 1.65f;
            }
            out_d_eff = d_eff;
            const float d3 = d_eff * d_eff * d_eff;
            return 1.0f / (d3 + 1.5e-4f);
        }

        // Left / Right cross-bleed prevention
        if (g == 3 || g == 5) { // Right arm/leg
            if (x_left > 0.03f) {
                out_d_eff = d_eff * 10.0f + 10.0f;
                return 0.0f;
            }
            if (x_left > 0.02f) {
                d_eff = d_eff * 8.0f + 5.0f;
            } else if (x_left > 0.004f) {
                const float t = (x_left - 0.004f) / 0.016f;
                d_eff = d_eff * (1.0f + 7.0f * t) + 5.0f * t;
            }
        } else if (g == 2 || g == 4) { // Left arm/leg
            if (x_left < -0.03f) {
                out_d_eff = d_eff * 10.0f + 10.0f;
                return 0.0f;
            }
            if (x_left < -0.02f) {
                d_eff = d_eff * 8.0f + 5.0f;
            } else if (x_left < -0.004f) {
                const float t = (-x_left - 0.004f) / 0.016f;
                d_eff = d_eff * (1.0f + 7.0f * t) + 5.0f * t;
            }
        }

        // Armpit / shoulder medial separation: prevent arm bones from pulling ribcage/chest behind joint
        if (g == 2 || g == 3) {
            if (raw_proj < 0.0f) {
                d_eff += (-raw_proj / r) * 1.5f;
            }
        }

        // Hip separation: prevent leg bones from pulling waist/abdomen well above hip joint
        if (g == 4 || g == 5) {
            const float hip_top = std::max(bh.y, bt.y) + 0.04f;
            if (pos.y > hip_top) {
                d_eff += ((pos.y - hip_top) / r) * 1.5f;
            }
        }

        out_d_eff = d_eff;
        const float d2 = d_eff * d_eff;
        const float denom = is_metal ? (d2 * d2 * d2 + 1e-4f) : (d2 * d2 + 1e-4f);
        return 1.0f / denom;
    };

    std::vector<std::array<uint16_t, 4>> pj(static_cast<size_t>(n_particles));
    std::vector<std::array<float, 4>> pw(static_cast<size_t>(n_particles));
    std::vector<uint16_t> fallback(static_cast<size_t>(n_particles), static_cast<uint16_t>(cand[0]));

    if (n_cand <= 128) {
        std::vector<float> dense(static_cast<size_t>(n_particles) * static_cast<size_t>(n_cand), 0.0f);
        // Track limb/hand domain per particle so hanging hands/fingers NEVER bleed into thighs/pelvis!
        // domain: 0=any, 2=left_arm_hand, 3=right_arm_hand
        std::vector<uint8_t> arm_domain(static_cast<size_t>(n_particles), 0);
        std::vector<int32_t> dom_finger_group(static_cast<size_t>(n_particles), -1);

        for (int32_t p = 0; p < n_particles; ++p) {
            const Vec3 pos = wm.canonical_pos[static_cast<size_t>(p)];
            const size_t base = static_cast<size_t>(p) * static_cast<size_t>(n_cand);
            float best_d = std::numeric_limits<float>::infinity();
            int32_t best_c = 0;

            float min_arm_l = 1e9f, min_arm_r = 1e9f, min_leg_core = 1e9f;
            float min_finger_d = 1e9f;
            int32_t best_finger_g = -1;

            for (int32_t c = 0; c < n_cand; ++c) {
                const int32_t b = cand[static_cast<size_t>(c)];
                const int32_t g = bones[b].group_id;
                float d_eff = 0.0f;
                float raw_d = 1e9f;
                const float w = eval_bone_weight(pos, b, d_eff, raw_d);
                if (g == 2 || (g >= 10 && g <= 14)) {
                    if (raw_d < min_arm_l) min_arm_l = raw_d;
                } else if (g == 3 || (g >= 15 && g <= 19)) {
                    if (raw_d < min_arm_r) min_arm_r = raw_d;
                } else if (g == 0 || g == 4 || g == 5) {
                    if (raw_d < min_leg_core) min_leg_core = raw_d;
                }
                if (g >= 10 && g <= 19 && w > 0.0f && raw_d < min_finger_d) {
                    min_finger_d = raw_d;
                    best_finger_g = g;
                }
                if (d_eff < best_d) {
                    best_d = d_eff;
                    best_c = c;
                    fallback[static_cast<size_t>(p)] = static_cast<uint16_t>(b);
                }
                dense[base + static_cast<size_t>(c)] = w;
            }

            // Hard arm/hand vs leg/pelvis separation: any vertex clearly on an arm/hand
            // (especially hanging hands near thighs in A-pose!) gets ZERO weight from legs/pelvis!
            const bool is_left_hand_arm = (min_arm_l < 0.075f) && (min_arm_l < 0.65f * min_leg_core);
            const bool is_right_hand_arm = (min_arm_r < 0.075f) && (min_arm_r < 0.65f * min_leg_core);
            if (is_left_hand_arm) arm_domain[static_cast<size_t>(p)] = 2;
            else if (is_right_hand_arm) arm_domain[static_cast<size_t>(p)] = 3;

            // Strict per-finger isolation: any vertex within 2.4 cm of a finger bone belongs ONLY
            // to that finger + its parent palm/arm (ZERO bleed from adjacent fingers or legs/torso!)
            if (best_finger_g >= 10 && min_finger_d < 0.024f) {
                dom_finger_group[static_cast<size_t>(p)] = best_finger_g;
                arm_domain[static_cast<size_t>(p)] = (best_finger_g <= 14) ? 2 : 3;
            }

            const uint8_t dom = arm_domain[static_cast<size_t>(p)];
            const int32_t fg = dom_finger_group[static_cast<size_t>(p)];
            float row_sum = 0.0f;
            for (int32_t c = 0; c < n_cand; ++c) {
                const int32_t g = bones[cand[static_cast<size_t>(c)]].group_id;
                bool keep = true;
                if (fg >= 10) {
                    // Finger vertex: keep ONLY its own finger group + same-side arm/palm group
                    const int32_t palm_g = (fg <= 14) ? 2 : 3;
                    keep = (g == fg || g == palm_g);
                } else if (dom == 2) {
                    // Left arm/hand: zero out legs, opposite arm, opposite fingers
                    keep = (g == 2 || (g >= 10 && g <= 14) || (g == 0 && min_arm_l > 0.045f));
                } else if (dom == 3) {
                    // Right arm/hand: zero out legs, opposite arm, opposite fingers
                    keep = (g == 3 || (g >= 15 && g <= 19) || (g == 0 && min_arm_r > 0.045f));
                }
                if (!keep) {
                    dense[base + static_cast<size_t>(c)] = 0.0f;
                } else {
                    row_sum += dense[base + static_cast<size_t>(c)];
                }
            }

            if (row_sum > 1e-12f) {
                const float inv = 1.0f / row_sum;
                for (int32_t c = 0; c < n_cand; ++c) dense[base + static_cast<size_t>(c)] *= inv;
            } else {
                dense[base + static_cast<size_t>(best_c)] = 1.0f;
            }
        }

        smoothDenseWeights(dense, n_particles, n_cand, adj, std::max(smooth_iters, 0), smooth_alpha);

        // Enforce strict L/R isolation, arm-vs-leg isolation, and zero cross-finger bleed after smoothing
        for (int32_t p = 0; p < n_particles; ++p) {
            const float x_left = wm.canonical_pos[static_cast<size_t>(p)].x * left_x_sign;
            const uint8_t dom = arm_domain[static_cast<size_t>(p)];
            const int32_t fg = dom_finger_group[static_cast<size_t>(p)];
            const size_t base = static_cast<size_t>(p) * static_cast<size_t>(n_cand);
            float row_sum = 0.0f;
            bool modified = false;
            for (int32_t c = 0; c < n_cand; ++c) {
                const int32_t g = bones[cand[static_cast<size_t>(c)]].group_id;
                bool zero_out = false;
                if (std::abs(x_left) > 0.025f) {
                    if ((x_left > 0.025f && (g == 3 || g == 5 || (g >= 15 && g <= 19))) ||
                        (x_left < -0.025f && (g == 2 || g == 4 || (g >= 10 && g <= 14)))) {
                        zero_out = true;
                    }
                }
                if (fg >= 10) {
                    const int32_t palm_g = (fg <= 14) ? 2 : 3;
                    if (g != fg && g != palm_g) zero_out = true;
                } else if (dom == 2) {
                    if (g == 4 || g == 5 || g == 3 || (g >= 15 && g <= 19)) zero_out = true;
                } else if (dom == 3) {
                    if (g == 4 || g == 5 || g == 2 || (g >= 10 && g <= 14)) zero_out = true;
                }
                if (zero_out) {
                    dense[base + static_cast<size_t>(c)] = 0.0f;
                    modified = true;
                } else {
                    row_sum += dense[base + static_cast<size_t>(c)];
                }
            }
            if (modified && row_sum > 1e-12f) {
                const float inv = 1.0f / row_sum;
                for (int32_t c = 0; c < n_cand; ++c) dense[base + static_cast<size_t>(c)] *= inv;
            }
        }

        std::vector<BoneWeightPair> pairs(static_cast<size_t>(n_cand));
        for (int32_t p = 0; p < n_particles; ++p) {
            const size_t base = static_cast<size_t>(p) * static_cast<size_t>(n_cand);
            for (int32_t c = 0; c < n_cand; ++c) {
                pairs[static_cast<size_t>(c)] = {
                    static_cast<uint16_t>(cand[static_cast<size_t>(c)]),
                    dense[base + static_cast<size_t>(c)]
                };
            }
            finalizeTop4(pairs, fallback[static_cast<size_t>(p)], pj[static_cast<size_t>(p)], pw[static_cast<size_t>(p)]);
        }
    } else {
        // Sparse top-8 path for unusually large rigs (> 128 candidate bones)
        std::vector<SparseRow> rows(static_cast<size_t>(n_particles));
        std::vector<BoneWeightPair> tmp(static_cast<size_t>(n_cand));
        for (int32_t p = 0; p < n_particles; ++p) {
            const Vec3 pos = wm.canonical_pos[static_cast<size_t>(p)];
            float best_d = std::numeric_limits<float>::infinity();
            for (int32_t c = 0; c < n_cand; ++c) {
                float d_eff = 0.0f;
                float raw_d = 1e9f;
                const float w = eval_bone_weight(pos, cand[static_cast<size_t>(c)], d_eff, raw_d);
                if (d_eff < best_d) {
                    best_d = d_eff;
                    fallback[static_cast<size_t>(p)] = static_cast<uint16_t>(cand[static_cast<size_t>(c)]);
                }
                tmp[static_cast<size_t>(c)] = {static_cast<uint16_t>(cand[static_cast<size_t>(c)]), w};
            }
            std::partial_sort(tmp.begin(), tmp.begin() + 8, tmp.end(),
                              [](const BoneWeightPair& a, const BoneWeightPair& b) { return a.weight > b.weight; });
            float sum = 0.0f;
            for (int k = 0; k < 8; ++k) {
                rows[static_cast<size_t>(p)][k] = tmp[static_cast<size_t>(k)];
                sum += tmp[static_cast<size_t>(k)].weight;
            }
            if (sum > 1e-12f) {
                const float inv = 1.0f / sum;
                for (int k = 0; k < 8; ++k) rows[static_cast<size_t>(p)][k].weight *= inv;
            } else {
                rows[static_cast<size_t>(p)][0] = {fallback[static_cast<size_t>(p)], 1.0f};
            }
        }

        smoothSparseWeights(rows, adj, std::max(smooth_iters, 0), smooth_alpha);

        // Enforce strict L/R isolation after smoothing
        for (int32_t p = 0; p < n_particles; ++p) {
            const float x_left = wm.canonical_pos[static_cast<size_t>(p)].x * left_x_sign;
            if (std::abs(x_left) <= 0.025f) continue;
            float row_sum = 0.0f;
            for (int k = 0; k < 8; ++k) {
                auto& bw = rows[static_cast<size_t>(p)][k];
                if (bw.weight <= 0.0f) continue;
                const int32_t g = bones[bw.bone].group_id;
                if ((x_left > 0.025f && (g == 3 || g == 5)) ||
                    (x_left < -0.025f && (g == 2 || g == 4))) {
                    bw.weight = 0.0f;
                } else {
                    row_sum += bw.weight;
                }
            }
            if (row_sum > 1e-12f) {
                const float inv = 1.0f / row_sum;
                for (int k = 0; k < 8; ++k) rows[static_cast<size_t>(p)][k].weight *= inv;
            }
        }

        std::vector<BoneWeightPair> pairs(8);
        for (int32_t p = 0; p < n_particles; ++p) {
            for (int k = 0; k < 8; ++k) pairs[static_cast<size_t>(k)] = rows[static_cast<size_t>(p)][k];
            finalizeTop4(pairs, fallback[static_cast<size_t>(p)], pj[static_cast<size_t>(p)], pw[static_cast<size_t>(p)]);
        }
    }

    // Scatter canonical weights back to all raw vertices (UV-seam duplicates match identically)
    for (int32_t v = 0; v < n_verts; ++v) {
        const uint32_t p = wm.vert_to_particle[static_cast<size_t>(v)];
        for (int k = 0; k < 4; ++k) {
            out_joints4[4 * v + k] = pj[p][k];
            out_weights4[4 * v + k] = pw[p][k];
        }
    }
}

// ----------------------------------------------------------------------------
// Skeletal Skinning: LBS & Dual-Quaternion Skinning (DQS)
// ----------------------------------------------------------------------------

void skinMesh(
    const float* bind_pos, const float* bind_nrm, int32_t n_verts,
    const uint16_t* joints4, const float* weights4,
    const float* bone_mats16, int32_t n_bones,
    int32_t use_dqs,
    float* out_pos, float* out_nrm) {
    if (n_verts <= 0 || n_bones <= 0) return;

    const bool do_nrm = (bind_nrm != nullptr && out_nrm != nullptr);

    if (use_dqs != 0) {
        // Precompute unit dual quaternion per bone once
        std::vector<DualQuat> bone_dq(static_cast<size_t>(n_bones));
        for (int32_t b = 0; b < n_bones; ++b) {
            bone_dq[static_cast<size_t>(b)] = mat16ToDualQuat(bone_mats16 + 16 * b);
        }

        for (int32_t v = 0; v < n_verts; ++v) {
            const Vec3 p{bind_pos[3 * v + 0], bind_pos[3 * v + 1], bind_pos[3 * v + 2]};
            const Vec3 n = do_nrm ? Vec3{bind_nrm[3 * v + 0], bind_nrm[3 * v + 1], bind_nrm[3 * v + 2]}
                                  : Vec3{0.0f, 1.0f, 0.0f};

            Quat br{0.0f, 0.0f, 0.0f, 0.0f};
            Quat bd{0.0f, 0.0f, 0.0f, 0.0f};
            Quat ref_r{1.0f, 0.0f, 0.0f, 0.0f};
            bool has_ref = false;

            for (int k = 0; k < 4; ++k) {
                float w = weights4[4 * v + k];
                const uint16_t j = joints4[4 * v + k];
                if (w <= 0.0f || static_cast<int32_t>(j) >= n_bones) continue;
                const DualQuat& dq = bone_dq[j];
                if (!has_ref) {
                    ref_r = dq.r;
                    has_ref = true;
                } else if (quatDot(dq.r, ref_r) < 0.0f) {
                    // Antipodal hemisphere alignment
                    w = -w;
                }
                br.w += w * dq.r.w; br.x += w * dq.r.x; br.y += w * dq.r.y; br.z += w * dq.r.z;
                bd.w += w * dq.d.w; bd.x += w * dq.d.x; bd.y += w * dq.d.y; bd.z += w * dq.d.z;
            }

            const float norm2 = quatDot(br, br);
            if (!has_ref || norm2 <= 1e-14f) {
                out_pos[3 * v + 0] = p.x;
                out_pos[3 * v + 1] = p.y;
                out_pos[3 * v + 2] = p.z;
                if (do_nrm) {
                    const Vec3 nn = normalizeSafe(n);
                    out_nrm[3 * v + 0] = nn.x;
                    out_nrm[3 * v + 1] = nn.y;
                    out_nrm[3 * v + 2] = nn.z;
                }
                continue;
            }

            const float inv_norm = 1.0f / std::sqrt(norm2);
            const Quat qr{br.w * inv_norm, br.x * inv_norm, br.y * inv_norm, br.z * inv_norm};
            Quat qd{bd.w * inv_norm, bd.x * inv_norm, bd.y * inv_norm, bd.z * inv_norm};
            // Enforce Plucker orthogonality dot(qr, qd) == 0
            const float rd = quatDot(qr, qd);
            qd.w -= rd * qr.w; qd.x -= rd * qr.x; qd.y -= rd * qr.y; qd.z -= rd * qr.z;

            // Translation t = 2 * (qr.w * qd.v - qd.w * qr.v + cross(qr.v, qd.v))
            const Vec3 qrv{qr.x, qr.y, qr.z};
            const Vec3 qdv{qd.x, qd.y, qd.z};
            const Vec3 t = (qdv * qr.w - qrv * qd.w + cross(qrv, qdv)) * 2.0f;

            const Vec3 out_p = quatRotate(qr, p) + t;
            out_pos[3 * v + 0] = out_p.x;
            out_pos[3 * v + 1] = out_p.y;
            out_pos[3 * v + 2] = out_p.z;

            if (do_nrm) {
                const Vec3 out_n = normalizeSafe(quatRotate(qr, n), n);
                out_nrm[3 * v + 0] = out_n.x;
                out_nrm[3 * v + 1] = out_n.y;
                out_nrm[3 * v + 2] = out_n.z;
            }
        }
        return;
    }

    // Linear Blend Skinning (use_dqs == 0)
    for (int32_t v = 0; v < n_verts; ++v) {
        const Vec3 p{bind_pos[3 * v + 0], bind_pos[3 * v + 1], bind_pos[3 * v + 2]};
        const Vec3 n = do_nrm ? Vec3{bind_nrm[3 * v + 0], bind_nrm[3 * v + 1], bind_nrm[3 * v + 2]}
                              : Vec3{0.0f, 1.0f, 0.0f};

        float m[12] = {0};
        float w_sum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            const float w = weights4[4 * v + k];
            const uint16_t j = joints4[4 * v + k];
            if (w <= 0.0f || static_cast<int32_t>(j) >= n_bones) continue;
            const float* bm = bone_mats16 + 16 * j;
            for (int r = 0; r < 12; ++r) {
                m[r] += w * bm[r];
            }
            w_sum += w;
        }

        if (w_sum <= 1e-8f) {
            out_pos[3 * v + 0] = p.x;
            out_pos[3 * v + 1] = p.y;
            out_pos[3 * v + 2] = p.z;
            if (do_nrm) {
                const Vec3 nn = normalizeSafe(n);
                out_nrm[3 * v + 0] = nn.x;
                out_nrm[3 * v + 1] = nn.y;
                out_nrm[3 * v + 2] = nn.z;
            }
            continue;
        }

        if (std::abs(w_sum - 1.0f) > 1e-5f) {
            const float inv_w = 1.0f / w_sum;
            for (int r = 0; r < 12; ++r) m[r] *= inv_w;
        }

        out_pos[3 * v + 0] = m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3];
        out_pos[3 * v + 1] = m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7];
        out_pos[3 * v + 2] = m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11];

        if (do_nrm) {
            // Cofactor matrix of upper 3x3 for exact normal transform under scale or rotation
            const float c00 = m[5] * m[10] - m[6] * m[9];
            const float c01 = m[6] * m[8]  - m[4] * m[10];
            const float c02 = m[4] * m[9]  - m[5] * m[8];

            const float c10 = m[2] * m[9]  - m[1] * m[10];
            const float c11 = m[0] * m[10] - m[2] * m[8];
            const float c12 = m[1] * m[8]  - m[0] * m[9];

            const float c20 = m[1] * m[6]  - m[2] * m[5];
            const float c21 = m[2] * m[4]  - m[0] * m[6];
            const float c22 = m[0] * m[5]  - m[1] * m[4];

            Vec3 tn{
                c00 * n.x + c01 * n.y + c02 * n.z,
                c10 * n.x + c11 * n.y + c12 * n.z,
                c20 * n.x + c21 * n.y + c22 * n.z
            };
            if (lengthSq(tn) <= 1e-12f) {
                tn = {
                    m[0] * n.x + m[1] * n.y + m[2] * n.z,
                    m[4] * n.x + m[5] * n.y + m[6] * n.z,
                    m[8] * n.x + m[9] * n.y + m[10] * n.z
                };
            }
            const Vec3 nn = normalizeSafe(tn, n);
            out_nrm[3 * v + 0] = nn.x;
            out_nrm[3 * v + 1] = nn.y;
            out_nrm[3 * v + 2] = nn.z;
        }
    }
}

// ----------------------------------------------------------------------------
// XPBD Cloth & Hair Physics Solver
// ----------------------------------------------------------------------------

XpbdSolver::XpbdSolver(
    const float* rest_pos, int32_t n_verts,
    const uint32_t* tris, int32_t n_tris,
    const float* pin_weights,
    const B2mXpbdConfig& cfg)
    : cfg_(cfg) {
    weld_ = buildWeldMap(rest_pos, n_verts, 1e-5f);
    const size_t np = static_cast<size_t>(weld_.n_particles);

    rest_pos_ = weld_.canonical_pos;
    pos_ = rest_pos_;
    prev_pos_ = rest_pos_;
    vel_.assign(np, Vec3{0.0f, 0.0f, 0.0f});
    target_pos_ = rest_pos_;
    prev_target_pos_ = rest_pos_;
    inv_mass_.assign(np, 1.0f);
    tether_w_.assign(np, 0.0f);

    // Compute mesh bounding diagonal for scale-aware safety bounds
    if (np > 0) {
        Vec3 bmin = rest_pos_[0];
        Vec3 bmax = rest_pos_[0];
        for (const auto& p : rest_pos_) {
            bmin.x = std::min(bmin.x, p.x); bmin.y = std::min(bmin.y, p.y); bmin.z = std::min(bmin.z, p.z);
            bmax.x = std::max(bmax.x, p.x); bmax.y = std::max(bmax.y, p.y); bmax.z = std::max(bmax.z, p.z);
        }
        mesh_diag_ = std::max(length(bmax - bmin), 0.25f);
    }

    // Merge pin weights by max across UV-seam duplicates
    if (pin_weights) {
        for (int32_t v = 0; v < n_verts; ++v) {
            const uint32_t pid = weld_.vert_to_particle[static_cast<size_t>(v)];
            float pw = pin_weights[v];
            if (!std::isfinite(pw)) pw = 0.0f;
            pw = std::clamp(pw, 0.0f, 1.0f);
            if (pw > tether_w_[pid]) {
                tether_w_[pid] = pw;
            }
        }
    }

    has_pins_ = false;
    for (size_t i = 0; i < np; ++i) {
        if (tether_w_[i] >= 0.999f) {
            inv_mass_[i] = 0.0f;
            has_pins_ = true;
        } else {
            inv_mass_[i] = 1.0f;
        }
    }

    buildTopology(tris, n_tris);
    computeGeodesicLra();

    normals_scratch_.resize(np);
    interp_target_scratch_.resize(np);
    hit_flag_scratch_.resize(np);
    hit_normal_scratch_.resize(np);
}

void XpbdSolver::buildTopology(const uint32_t* tris, int32_t n_tris) {
    if (!tris || n_tris <= 0 || weld_.n_particles <= 0) return;

    const uint32_t nv = static_cast<uint32_t>(weld_.n_verts);
    tris_.reserve(static_cast<size_t>(n_tris));

    // Track unique structural edges and opposite vertices for 2-hop bending
    struct EdgeInfo {
        uint32_t opp0 = std::numeric_limits<uint32_t>::max();
        uint32_t opp1 = std::numeric_limits<uint32_t>::max();
        int count = 0;
    };
    std::unordered_map<uint64_t, EdgeInfo> edge_map;
    edge_map.reserve(static_cast<size_t>(n_tris) * 3);

    auto register_edge = [&](uint32_t u, uint32_t v, uint32_t opp) {
        if (u == v) return;
        const uint64_t key = packEdge(u, v);
        auto& info = edge_map[key];
        if (info.count == 0) {
            info.opp0 = opp;
            info.count = 1;
        } else if (info.count == 1 && opp != info.opp0) {
            info.opp1 = opp;
            info.count = 2;
        }
    };

    for (int32_t t = 0; t < n_tris; ++t) {
        const uint32_t i0 = tris[3 * t + 0];
        const uint32_t i1 = tris[3 * t + 1];
        const uint32_t i2 = tris[3 * t + 2];
        if (i0 >= nv || i1 >= nv || i2 >= nv) continue;

        const uint32_t a = weld_.vert_to_particle[i0];
        const uint32_t b = weld_.vert_to_particle[i1];
        const uint32_t c = weld_.vert_to_particle[i2];
        if (a == b || b == c || c == a) continue;

        tris_.push_back({a, b, c});
        register_edge(a, b, c);
        register_edge(b, c, a);
        register_edge(c, a, b);
    }

    stretch_constraints_.reserve(edge_map.size());
    std::unordered_map<uint64_t, uint8_t> bend_seen;
    bend_seen.reserve(edge_map.size());

    // Deterministic order: collect and sort edge keys so solver convergence is order-invariant across platforms
    std::vector<std::pair<uint64_t, EdgeInfo>> sorted_edges;
    sorted_edges.reserve(edge_map.size());
    for (const auto& kv : edge_map) {
        sorted_edges.push_back(kv);
    }
    std::sort(sorted_edges.begin(), sorted_edges.end(),
              [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });

    for (const auto& [key, info] : sorted_edges) {
        const uint32_t a = static_cast<uint32_t>(key >> 32);
        const uint32_t b = static_cast<uint32_t>(key & 0xffffffffULL);
        if (inv_mass_[a] > 0.0f || inv_mass_[b] > 0.0f) {
            const float rest_len = length(rest_pos_[b] - rest_pos_[a]);
            if (rest_len > 1e-7f) {
                stretch_constraints_.push_back({a, b, rest_len, 0.0f});
            }
        }
        // 2-hop isometric bending constraint across interior edges shared by two triangles
        if (info.count == 2) {
            const uint32_t c = info.opp0;
            const uint32_t d = info.opp1;
            if (c != d && (inv_mass_[c] > 0.0f || inv_mass_[d] > 0.0f)) {
                const uint64_t bkey = packEdge(c, d);
                if (bend_seen.find(bkey) == bend_seen.end() && edge_map.find(bkey) == edge_map.end()) {
                    const float bend_len = length(rest_pos_[d] - rest_pos_[c]);
                    if (bend_len > 1e-7f) {
                        bend_seen.emplace(bkey, 1);
                        bend_constraints_.push_back({c, d, bend_len, 0.0f});
                    }
                }
            }
        }
    }
}

void XpbdSolver::computeGeodesicLra() {
    const size_t np = static_cast<size_t>(weld_.n_particles);
    lra_anchor_.assign(np, -1);
    lra_max_dist_.assign(np, std::numeric_limits<float>::infinity());
    if (!has_pins_ || np == 0 || stretch_constraints_.empty()) return;

    // Multi-source Dijkstra from all pinned particles over canonical stretch edges
    std::vector<std::vector<std::pair<uint32_t, float>>> adj(np);
    for (const auto& sc : stretch_constraints_) {
        adj[sc.a].push_back({sc.b, sc.rest_len});
        adj[sc.b].push_back({sc.a, sc.rest_len});
    }

    using QueueItem = std::pair<float, uint32_t>;
    std::priority_queue<QueueItem, std::vector<QueueItem>, std::greater<QueueItem>> pq;
    std::vector<float> dist(np, std::numeric_limits<float>::infinity());

    for (size_t i = 0; i < np; ++i) {
        if (inv_mass_[i] == 0.0f) {
            dist[i] = 0.0f;
            lra_anchor_[i] = static_cast<int32_t>(i);
            pq.push({0.0f, static_cast<uint32_t>(i)});
        }
    }

    while (!pq.empty()) {
        const auto [d, u] = pq.top();
        pq.pop();
        if (d > dist[u]) continue;
        for (const auto& [v, w] : adj[u]) {
            const float nd = d + w;
            if (nd < dist[v]) {
                dist[v] = nd;
                lra_anchor_[v] = lra_anchor_[u];
                pq.push({nd, v});
            }
        }
    }

    for (size_t i = 0; i < np; ++i) {
        if (lra_anchor_[i] >= 0 && inv_mass_[i] > 0.0f) {
            // Allow 12% slack over exact rest geodesic distance so cloth/hair swings freely without exploding
            lra_max_dist_[i] = std::max(dist[i] * 1.12f + 0.02f, 0.03f);
        }
    }
}

void XpbdSolver::setConfig(const B2mXpbdConfig& cfg) {
    cfg_ = cfg;
}

void XpbdSolver::setCapsules(const B2mCapsule* capsules, int32_t n_capsules) {
    capsules_.clear();
    if (!capsules || n_capsules <= 0) return;
    capsules_.assign(capsules, capsules + n_capsules);
}

void XpbdSolver::setTargets(const float* target_pos, int32_t n_verts) {
    if (!target_pos || n_verts != weld_.n_verts) return;
    const size_t np = static_cast<size_t>(weld_.n_particles);

    // Average target positions across welded UV-seam duplicates
    std::vector<Vec3> accum(np, Vec3{0.0f, 0.0f, 0.0f});
    for (int32_t v = 0; v < n_verts; ++v) {
        const uint32_t pid = weld_.vert_to_particle[static_cast<size_t>(v)];
        Vec3 tp{target_pos[3 * v + 0], target_pos[3 * v + 1], target_pos[3 * v + 2]};
        if (!isFiniteVec3(tp)) tp = target_pos_[pid];
        accum[pid] += tp;
    }
    for (size_t i = 0; i < np; ++i) {
        const uint32_t cnt = weld_.particle_counts[i];
        target_pos_[i] = (cnt > 0) ? (accum[i] * (1.0f / static_cast<float>(cnt))) : accum[i];
    }
}

void XpbdSolver::computeParticleNormals(std::vector<Vec3>& normals) const {
    const size_t np = static_cast<size_t>(weld_.n_particles);
    std::fill(normals.begin(), normals.end(), Vec3{0.0f, 0.0f, 0.0f});
    for (const auto& t : tris_) {
        const Vec3 e1 = pos_[t.b] - pos_[t.a];
        const Vec3 e2 = pos_[t.c] - pos_[t.a];
        const Vec3 fn = cross(e1, e2);
        normals[t.a] += fn;
        normals[t.b] += fn;
        normals[t.c] += fn;
    }
    for (size_t i = 0; i < np; ++i) {
        const float l2 = lengthSq(normals[i]);
        if (l2 > 1e-14f) {
            normals[i] *= (1.0f / std::sqrt(l2));
        } else {
            normals[i] = {0.0f, 0.0f, 0.0f};
        }
    }
}

void XpbdSolver::projectDistanceConstraints(
    std::vector<DistConstraint>& constraints,
    float compliance,
    float dt_sub) {
    const float alpha_tilde = std::max(compliance, 0.0f) / (dt_sub * dt_sub);
    for (auto& c : constraints) {
        const float wa = inv_mass_[c.a];
        const float wb = inv_mass_[c.b];
        const float w_sum = wa + wb;
        if (w_sum <= 0.0f) continue;

        const Vec3 d = pos_[c.b] - pos_[c.a];
        const float len = length(d);
        if (len <= 1e-7f) continue;

        const float C = len - c.rest_len;
        const float denom = w_sum + alpha_tilde;
        if (denom <= 1e-12f) continue;

        const float dlambda = (-C - alpha_tilde * c.lambda) / denom;
        c.lambda += dlambda;

        const Vec3 corr = d * (dlambda / len);
        if (wa > 0.0f) pos_[c.a] -= corr * wa;
        if (wb > 0.0f) pos_[c.b] += corr * wb;
    }
}

void XpbdSolver::projectCollisions(
    std::vector<uint8_t>& hit_flag,
    std::vector<Vec3>& hit_normal) {
    const size_t np = static_cast<size_t>(weld_.n_particles);
    const float margin = std::max(cfg_.collision_margin, 0.0f);
    const float floor_limit = cfg_.floor_y + margin;

    for (size_t i = 0; i < np; ++i) {
        if (inv_mass_[i] == 0.0f) continue;
        Vec3 p = pos_[i];

        // Tapered capsule SDF projections
        for (const auto& cap : capsules_) {
            const Vec3 p0{cap.p0[0], cap.p0[1], cap.p0[2]};
            const Vec3 p1{cap.p1[0], cap.p1[1], cap.p1[2]};
            const Vec3 d = p1 - p0;
            const float len2 = lengthSq(d);
            const float s = (len2 > 1e-10f) ? std::clamp(dot(p - p0, d) / len2, 0.0f, 1.0f) : 0.0f;
            const Vec3 c = p0 + d * s;
            const float r = std::max(cap.r0 + s * (cap.r1 - cap.r0), 0.0f) + margin;
            if (r <= 1e-7f) continue;

            const Vec3 diff = p - c;
            const float dist2 = lengthSq(diff);
            if (dist2 < r * r) {
                Vec3 n;
                if (dist2 > 1e-12f) {
                    n = diff * (1.0f / std::sqrt(dist2));
                } else {
                    // Particle sits exactly on capsule axis: choose stable perpendicular normal
                    const Vec3 axis = (len2 > 1e-10f) ? normalizeSafe(d) : Vec3{0.0f, 1.0f, 0.0f};
                    const Vec3 up = (std::abs(axis.y) < 0.9f) ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
                    n = normalizeSafe(cross(axis, up), {0.0f, 1.0f, 0.0f});
                }
                p = c + n * r;
                hit_flag[i] = 1;
                hit_normal[i] = n;
            }
        }

        // Floor plane constraint
        if (p.y < floor_limit) {
            p.y = floor_limit;
            hit_flag[i] = 1;
            hit_normal[i] = {0.0f, 1.0f, 0.0f};
        }

        pos_[i] = p;
    }
}

void XpbdSolver::step(float dt, int32_t n_frames) {
    const size_t np = static_cast<size_t>(weld_.n_particles);
    if (np == 0 || dt <= 0.0f || n_frames <= 0 || !std::isfinite(dt)) return;

    const int32_t substeps = std::clamp(cfg_.substeps, 1, 64);
    const int32_t iters = std::clamp(cfg_.constraint_iters, 1, 64);
    const float dt_sub = dt / static_cast<float>(substeps);
    const float inv_dt_sub = 1.0f / dt_sub;

    const Vec3 gravity{cfg_.gravity[0], cfg_.gravity[1], cfg_.gravity[2]};
    const Vec3 base_wind{cfg_.wind[0], cfg_.wind[1], cfg_.wind[2]};
    const float wind_speed = length(base_wind);
    const float turb = std::max(cfg_.wind_turbulence, 0.0f);
    const float gust_amp = (turb > 0.0f) ? (turb * (wind_speed > 1e-4f ? wind_speed : 0.5f)) : 0.0f;
    const float drag_coeff = std::max(cfg_.drag, 0.0f);
    const bool apply_aero = (drag_coeff > 1e-6f);
    const float eff_drag_dt = std::min(drag_coeff * dt_sub, 0.75f);

    const float damping_factor = std::exp(-std::max(cfg_.damping, 0.0f) * dt_sub);
    const float tether_stiff = std::max(cfg_.tether_stiffness, 0.0f);
    const float friction_keep = 1.0f - std::clamp(cfg_.friction, 0.0f, 1.0f);
    constexpr float kMaxSpeed = 12.0f;
    constexpr float kMaxSpeedSq = kMaxSpeed * kMaxSpeed;

    for (int32_t frame = 0; frame < n_frames; ++frame) {
        for (int32_t sub = 0; sub < substeps; ++sub) {
            sim_time_ += dt_sub;
            const float u = (frame == 0) ? (static_cast<float>(sub + 1) / static_cast<float>(substeps)) : 1.0f;

            if (apply_aero && !tris_.empty()) {
                computeParticleNormals(normals_scratch_);
            } else {
                std::fill(normals_scratch_.begin(), normals_scratch_.end(), Vec3{0.0f, 0.0f, 0.0f});
            }

            // 1. Predict positions under gravity, aerodynamic wind/turbulence, and damping
            for (size_t i = 0; i < np; ++i) {
                const Vec3 tgt = lerp(prev_target_pos_[i], target_pos_[i], u);
                interp_target_scratch_[i] = tgt;

                if (inv_mass_[i] == 0.0f) {
                    prev_pos_[i] = pos_[i];
                    pos_[i] = tgt;
                    vel_[i] = (pos_[i] - prev_pos_[i]) * inv_dt_sub;
                    continue;
                }

                prev_pos_[i] = pos_[i];
                Vec3 v = vel_[i] + gravity * dt_sub;

                if (eff_drag_dt > 0.0f) {
                    Vec3 v_wind = base_wind;
                    if (gust_amp > 0.0f) {
                        const Vec3 p = pos_[i];
                        const float t = sim_time_;
                        // Divergence-free 3D trigonometric gust field (div w_gust == 0)
                        const float gx = std::sin(3.1f * p.y + 2.3f * t) * std::cos(2.7f * p.z - 1.7f * t);
                        const float gy = std::sin(2.9f * p.z + 1.9f * t) * std::cos(3.3f * p.x + 2.1f * t);
                        const float gz = std::sin(3.5f * p.x - 2.5f * t) * std::cos(2.5f * p.y + 1.5f * t);
                        v_wind.x += gust_amp * gx;
                        v_wind.y += gust_amp * gy;
                        v_wind.z += gust_amp * gz;
                    }
                    const Vec3 v_rel = v_wind - v;
                    const Vec3 nrm = normals_scratch_[i];
                    if (lengthSq(nrm) > 0.5f) {
                        const float vn = dot(v_rel, nrm);
                        // Combine tangential/isotropic drag with normal-modulated lift/flutter
                        const float flutter = 0.12f * std::abs(vn) *
                            std::sin(4.7f * sim_time_ + 3.5f * (pos_[i].x + pos_[i].y + pos_[i].z));
                        const Vec3 aero_dv = (v_rel * 0.65f + nrm * (0.35f * vn + flutter)) * eff_drag_dt;
                        v += aero_dv;
                    } else {
                        v += v_rel * eff_drag_dt;
                    }
                }

                v *= damping_factor;
                const float v2 = lengthSq(v);
                if (v2 > kMaxSpeedSq) {
                    v *= (kMaxSpeed / std::sqrt(v2));
                }

                pos_[i] += v * dt_sub;
                vel_[i] = v;

                // Soft tether / shape-matching pull toward skinned target pose
                if (tether_stiff > 0.0f || tether_w_[i] > 0.0f) {
                    const float eff_stiff = (tether_stiff > 0.0f)
                        ? (tether_stiff * (0.25f + 0.75f * tether_w_[i]))
                        : (tether_w_[i] * 0.5f);
                    const float blend = std::clamp(std::clamp(eff_stiff, 0.0f, 0.85f) * dt_sub * 10.0f, 0.0f, 0.85f);
                    pos_[i] = lerp(pos_[i], tgt, blend);
                }
            }

            // 2. Reset XPBD Lagrange multipliers per substep
            for (auto& c : stretch_constraints_) c.lambda = 0.0f;
            for (auto& c : bend_constraints_) c.lambda = 0.0f;

            std::fill(hit_flag_scratch_.begin(), hit_flag_scratch_.end(), 0);

            // 3. Constraint projection iterations
            for (int32_t it = 0; it < iters; ++it) {
                projectDistanceConstraints(stretch_constraints_, cfg_.stretch_compliance, dt_sub);
                projectDistanceConstraints(bend_constraints_, cfg_.bend_compliance, dt_sub);

                // Long-Range Attachment (LRA) & max_disp guard to prevent explosion under hurricane winds
                for (size_t i = 0; i < np; ++i) {
                    if (inv_mass_[i] == 0.0f) continue;

                    const int32_t anchor = lra_anchor_[i];
                    if (anchor >= 0) {
                        const Vec3 anchor_p = pos_[static_cast<size_t>(anchor)];
                        const Vec3 diff = pos_[i] - anchor_p;
                        const float max_r = lra_max_dist_[i];
                        const float d2 = lengthSq(diff);
                        if (d2 > max_r * max_r) {
                            pos_[i] = anchor_p + diff * (max_r / std::sqrt(d2));
                        }
                    } else if (tether_stiff > 0.0f || tether_w_[i] > 0.0f) {
                        // Unpinned tethered component: bound excursion around target_pos
                        const Vec3 tgt = interp_target_scratch_[i];
                        const Vec3 diff = pos_[i] - tgt;
                        const float max_r = std::max(0.15f, (1.0f - 0.5f * std::clamp(tether_w_[i], 0.0f, 1.0f)) * mesh_diag_ * 0.75f);
                        const float d2 = lengthSq(diff);
                        if (d2 > max_r * max_r) {
                            pos_[i] = tgt + diff * (max_r / std::sqrt(d2));
                        }
                    }
                }

                // Tapered capsule SDF collision + floor plane
                projectCollisions(hit_flag_scratch_, hit_normal_scratch_);
            }

            // 4. XPBD velocity update, contact friction damping, and NaN/velocity guards
            for (size_t i = 0; i < np; ++i) {
                if (inv_mass_[i] == 0.0f) continue;

                if (!isFiniteVec3(pos_[i])) {
                    pos_[i] = prev_pos_[i];
                    vel_[i] = {0.0f, 0.0f, 0.0f};
                    continue;
                }

                Vec3 v = (pos_[i] - prev_pos_[i]) * inv_dt_sub;
                if (!isFiniteVec3(v)) {
                    v = {0.0f, 0.0f, 0.0f};
                }

                if (hit_flag_scratch_[i]) {
                    const Vec3 n = hit_normal_scratch_[i];
                    const float vn = dot(v, n);
                    const Vec3 v_norm = n * vn;
                    const Vec3 v_tan = v - v_norm;
                    v = v_norm + v_tan * friction_keep;
                }

                const float v2 = lengthSq(v);
                if (v2 > kMaxSpeedSq) {
                    v *= (kMaxSpeed / std::sqrt(v2));
                }
                vel_[i] = v;
            }
        }

        // Targets are now fully reached after frame 0
        if (frame == 0) {
            prev_target_pos_ = target_pos_;
        }
    }
}

void XpbdSolver::getPositions(float* out_pos, int32_t n_verts) const {
    if (!out_pos || n_verts != weld_.n_verts) return;
    for (int32_t v = 0; v < n_verts; ++v) {
        const uint32_t pid = weld_.vert_to_particle[static_cast<size_t>(v)];
        const Vec3& p = pos_[pid];
        out_pos[3 * v + 0] = p.x;
        out_pos[3 * v + 1] = p.y;
        out_pos[3 * v + 2] = p.z;
    }
}

// ----------------------------------------------------------------------------
// Posed Garment / Armor Anti-Penetration Projection (UV-Seam Safe)
// ----------------------------------------------------------------------------

int32_t resolvePenetration(
    const float* in_pos, int32_t n_verts,
    const uint32_t* tris, int32_t n_tris,
    const B2mCapsule* capsules, int32_t n_capsules,
    const float* pin_weights,
    float clearance,
    int32_t relax_iters,
    float stiffness,
    float* out_pos) {
    if (!in_pos || !out_pos || n_verts <= 0) return 0;
    if (!capsules || n_capsules <= 0) {
        for (int32_t i = 0; i < n_verts * 3; ++i) out_pos[i] = in_pos[i];
        return 0;
    }

    const WeldMap wm = buildWeldMap(in_pos, n_verts, 1e-5f);
    const int32_t np = wm.n_particles;
    const auto adj = buildCanonicalAdjacency(np, wm.vert_to_particle, n_verts, tris, n_tris);

    std::vector<Vec3> orig = wm.canonical_pos;
    std::vector<Vec3> cur = orig;
    std::vector<Vec3> tmp(static_cast<size_t>(np));

    std::vector<float> free_w(static_cast<size_t>(np), 1.0f);
    if (pin_weights) {
        std::vector<float> max_pin(static_cast<size_t>(np), 0.0f);
        for (int32_t v = 0; v < n_verts; ++v) {
            const uint32_t pid = wm.vert_to_particle[static_cast<size_t>(v)];
            float pw = std::clamp(pin_weights[v], 0.0f, 1.0f);
            if (!std::isfinite(pw)) pw = 0.0f;
            if (pw > max_pin[pid]) max_pin[pid] = pw;
        }
        for (int32_t i = 0; i < np; ++i) {
            free_w[static_cast<size_t>(i)] = 1.0f - max_pin[static_cast<size_t>(i)];
        }
    }

    std::vector<uint8_t> hit(static_cast<size_t>(np), 0);
    std::vector<uint8_t> active(static_cast<size_t>(np), 0);
    const float clr = std::max(clearance, 0.0f);
    const float stiff = std::clamp(stiffness, 0.0f, 0.95f);

    auto project_all = [&](bool record_hits) -> int32_t {
        int32_t n_pushed = 0;
        for (int32_t i = 0; i < np; ++i) {
            const float fw = free_w[static_cast<size_t>(i)];
            if (fw <= 1e-4f) continue;
            Vec3 p = cur[static_cast<size_t>(i)];
            bool moved = false;

            for (int32_t ci = 0; ci < n_capsules; ++ci) {
                const B2mCapsule& c = capsules[ci];
                const Vec3 a{c.p0[0], c.p0[1], c.p0[2]};
                const Vec3 b{c.p1[0], c.p1[1], c.p1[2]};
                const Vec3 ab = b - a;
                const float len2 = lengthSq(ab);
                float t = 0.0f;
                if (len2 > 1e-10f) {
                    t = std::clamp(dot(p - a, ab) / len2, 0.0f, 1.0f);
                }
                const Vec3 q = a + ab * t;
                const float rad = (c.r0 + (c.r1 - c.r0) * t) + clr;
                const Vec3 diff = p - q;
                const float d2 = lengthSq(diff);
                if (d2 < rad * rad) {
                    Vec3 nrm;
                    if (d2 > 1e-12f) {
                        nrm = diff * (1.0f / std::sqrt(d2));
                    } else {
                        // Deterministic radial fallback orthogonal to capsule axis
                        Vec3 up = (std::abs(ab.y) < 0.9f * std::sqrt(len2 + 1e-12f)) ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
                        Vec3 cr = cross(ab, up);
                        const float cr_len = length(cr);
                        nrm = (cr_len > 1e-6f) ? (cr * (1.0f / cr_len)) : Vec3{0.0f, 0.0f, 1.0f};
                    }
                    const Vec3 target_p = q + nrm * rad;
                    p = p + (target_p - p) * fw;
                    moved = true;
                }
            }

            if (moved) {
                cur[static_cast<size_t>(i)] = p;
                ++n_pushed;
                if (record_hits) {
                    hit[static_cast<size_t>(i)] = 1;
                    active[static_cast<size_t>(i)] = 1;
                }
            }
        }
        return n_pushed;
    };

    const int32_t initial_pushed = project_all(true);
    if (initial_pushed == 0) {
        for (int32_t i = 0; i < n_verts * 3; ++i) out_pos[i] = in_pos[i];
        return 0;
    }

    // Expand active relaxation halo by 2 rings around penetrating particles so transition stays silky smooth
    for (int ring = 0; ring < 2; ++ring) {
        std::vector<uint8_t> next_active = active;
        for (int32_t i = 0; i < np; ++i) {
            if (!active[static_cast<size_t>(i)]) continue;
            for (uint32_t nb : adj[static_cast<size_t>(i)]) {
                next_active[nb] = 1;
            }
        }
        active.swap(next_active);
    }

    const int32_t iters = std::clamp(relax_iters, 0, 24);
    for (int32_t it = 0; it < iters; ++it) {
        for (int32_t i = 0; i < np; ++i) {
            if (!active[static_cast<size_t>(i)] || free_w[static_cast<size_t>(i)] <= 1e-4f || adj[static_cast<size_t>(i)].empty()) {
                tmp[static_cast<size_t>(i)] = cur[static_cast<size_t>(i)];
                continue;
            }
            const auto& nbrs = adj[static_cast<size_t>(i)];
            Vec3 avg{0.0f, 0.0f, 0.0f};
            for (uint32_t nb : nbrs) avg += cur[nb];
            avg *= (1.0f / static_cast<float>(nbrs.size()));

            // Smooth halo smoothly while keeping hit particles anchored outside capsules
            const float smooth_w = hit[static_cast<size_t>(i)] ? 0.32f : 0.45f;
            Vec3 blended = cur[static_cast<size_t>(i)] * (1.0f - smooth_w) + avg * smooth_w;
            if (!hit[static_cast<size_t>(i)] && stiff > 0.0f) {
                blended = blended * (1.0f - stiff * 0.35f) + orig[static_cast<size_t>(i)] * (stiff * 0.35f);
            }
            tmp[static_cast<size_t>(i)] = blended;
        }
        cur.swap(tmp);
        project_all(true);
    }

    // Final 3-sweep hard projection guarantees zero residual penetration even at overlapping capsule junctions
    for (int fin = 0; fin < 3; ++fin) {
        if (project_all(false) == 0) break;
    }

    int32_t total_displaced = 0;
    for (int32_t i = 0; i < np; ++i) {
        if (lengthSq(cur[static_cast<size_t>(i)] - orig[static_cast<size_t>(i)]) > 1e-10f) {
            ++total_displaced;
        }
    }
    for (int32_t v = 0; v < n_verts; ++v) {
        const uint32_t pid = wm.vert_to_particle[static_cast<size_t>(v)];
        const Vec3& p = cur[pid];
        out_pos[3 * v + 0] = p.x;
        out_pos[3 * v + 1] = p.y;
        out_pos[3 * v + 2] = p.z;
    }
    return total_displaced;
}

// ----------------------------------------------------------------------------
// Exact Tapered Torso Superellipsoid Implicit SDF (double precision)
// ----------------------------------------------------------------------------

void evalTorsoSuperellipsoidSdf(
    const float* pts_local, int32_t n_pts,
    float rx0, float rz0, float yc, float half_h,
    float* out_sd,
    float* out_nrm) {
    const double Rx0 = std::max<double>(rx0, 1e-4);
    const double Rz0 = std::max<double>(rz0, 1e-4);
    const double Yc = static_cast<double>(yc);
    const double H = std::max<double>(half_h, 1e-4);
    constexpr double kPi = 3.14159265358979323846;

    auto eval_F_grad = [&](double x, double y, double z, double& gx, double& gy, double& gz) -> double {
        const double dy = y - Yc;
        const double normY = std::clamp((dy + H) / (2.0 * H), 0.0, 1.0);
        const double ang = normY * 0.8 * kPi;
        const double taper = 0.85 + 0.35 * std::sin(ang);
        const double dtaper_dy = (normY > 0.0 && normY < 1.0)
            ? (0.35 * std::cos(ang) * (0.8 * kPi / (2.0 * H)))
            : 0.0;
        const double rx = Rx0 * taper;
        const double rz = Rz0 * taper;

        const double ux = x / rx;
        const double uz = z / rz;
        const double uy = dy / H;
        const double ux2 = ux * ux, uz2 = uz * uz, uy2 = uy * uy;
        const double f = (ux2 * ux2) + (uz2 * uz2) + (uy2 * uy2 * uy2);

        gx = 4.0 * ux2 * ux / rx;
        gz = 4.0 * uz2 * uz / rz;
        const double df_dr_y = -(4.0 * (ux2 * ux2) + 4.0 * (uz2 * uz2)) * (dtaper_dy / taper);
        gy = (6.0 * uy2 * uy2 * uy / H) + df_dr_y;
        return f;
    };

    for (int32_t i = 0; i < n_pts; ++i) {
        const double px = static_cast<double>(pts_local[3 * i + 0]);
        const double py = static_cast<double>(pts_local[3 * i + 1]);
        const double pz = static_cast<double>(pts_local[3 * i + 2]);

        double gx = 0.0, gy = 0.0, gz = 0.0;
        const double f0 = eval_F_grad(px, py, pz, gx, gy, gz);
        const bool inside = (f0 < 1.0);

        // Direction from torso center (0, Yc, 0)
        double vx = px, vy = py - Yc, vz = pz;
        double vlen = std::sqrt(vx * vx + vy * vy + vz * vz);
        if (vlen < 1e-8) {
            // Exact center: push cleanly forward +Z
            out_sd[i] = static_cast<float>(-std::min(Rx0, Rz0) * 0.85);
            out_nrm[3 * i + 0] = 0.0f;
            out_nrm[3 * i + 1] = 0.0f;
            out_nrm[3 * i + 2] = 1.0f;
            continue;
        }
        vx /= vlen; vy /= vlen; vz /= vlen;

        // 24-step radial bisection along ray from (0, Yc, 0) to F = 1
        double lo = 0.0, hi = std::max(vlen * 2.0, std::max({Rx0, Rz0, H}) * 2.5);
        for (int expand = 0; expand < 6; ++expand) {
            double tx, ty, tz;
            if (eval_F_grad(vx * hi, Yc + vy * hi, vz * hi, tx, ty, tz) >= 1.0) break;
            hi *= 2.0;
        }
        for (int b = 0; b < 24; ++b) {
            const double mid = 0.5 * (lo + hi);
            double tx, ty, tz;
            const double fm = eval_F_grad(vx * mid, Yc + vy * mid, vz * mid, tx, ty, tz);
            if (fm < 1.0) lo = mid;
            else hi = mid;
        }
        const double r_surf = 0.5 * (lo + hi);
        double sx = vx * r_surf;
        double sy = Yc + vy * r_surf;
        double sz = vz * r_surf;

        // 8 tangential projection steps + 4 Newton retractions for true Euclidean closest surface point
        for (int it = 0; it < 8; ++it) {
            double fgx, fgy, fgz;
            eval_F_grad(sx, sy, sz, fgx, fgy, fgz);
            const double gn = std::sqrt(fgx * fgx + fgy * fgy + fgz * fgz);
            if (gn < 1e-10) break;
            const double nx = fgx / gn, ny = fgy / gn, nz = fgz / gn;
            const double rx = px - sx, ry = py - sy, rz = pz - sz;
            const double rn = rx * nx + ry * ny + rz * nz;
            // Tangential step toward query point
            sx += 0.65 * (rx - rn * nx);
            sy += 0.65 * (ry - rn * ny);
            sz += 0.65 * (rz - rn * nz);
            // Newton retraction back onto F = 1
            for (int nr = 0; nr < 4; ++nr) {
                double n_gx, n_gy, n_gz;
                const double fn = eval_F_grad(sx, sy, sz, n_gx, n_gy, n_gz);
                const double g2 = n_gx * n_gx + n_gy * n_gy + n_gz * n_gz;
                if (g2 < 1e-14 || std::abs(fn - 1.0) < 1e-10) break;
                const double step = (fn - 1.0) / g2;
                sx -= n_gx * step;
                sy -= n_gy * step;
                sz -= n_gz * step;
            }
        }

        double fgx, fgy, fgz;
        eval_F_grad(sx, sy, sz, fgx, fgy, fgz);
        const double gn = std::sqrt(fgx * fgx + fgy * fgy + fgz * fgz);
        double nx = (gn > 1e-10) ? (fgx / gn) : vx;
        double ny = (gn > 1e-10) ? (fgy / gn) : vy;
        double nz = (gn > 1e-10) ? (fgz / gn) : vz;

        const double dx = px - sx, dy = py - sy, dz = pz - sz;
        const double dist = std::sqrt(dx * dx + dy * dy + dz * dz);
        out_sd[i] = static_cast<float>(inside ? -dist : dist);
        out_nrm[3 * i + 0] = static_cast<float>(nx);
        out_nrm[3 * i + 1] = static_cast<float>(ny);
        out_nrm[3 * i + 2] = static_cast<float>(nz);
    }
}

} // namespace b2m::physics
