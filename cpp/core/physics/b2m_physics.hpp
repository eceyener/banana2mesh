// ============================================================================
// Banana2Mesh Skeletal Skinning & XPBD Cloth/Hair Physics Engine (C++20)
// Zero external dependencies. MIT License.
// ============================================================================
#pragma once

#include "b2m_physics_capi.h"

#include <cstdint>
#include <vector>

namespace b2m::physics {

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

struct WeldMap {
    int32_t n_verts = 0;
    int32_t n_particles = 0;
    std::vector<uint32_t> vert_to_particle; // size n_verts
    std::vector<Vec3> canonical_pos;        // size n_particles
    std::vector<uint32_t> particle_counts;  // how many raw verts welded to each particle
};

// Welds vertices within eps (default 1e-5 m) into canonical particle indices,
// preventing UV-seam tearing during weight smoothing and XPBD simulation.
WeldMap buildWeldMap(const float* positions, int32_t n_verts, float eps = 1e-5f);

// Computes anatomically clean 4-influence skinning weights per vertex.
void computeRigWeights(
    const float* positions, int32_t n_verts,
    const uint32_t* tris, int32_t n_tris,
    const B2mBoneDef* bones, int32_t n_bones,
    int32_t part_kind,
    int32_t smooth_iters,
    uint16_t* out_joints4,
    float* out_weights4);

// Evaluates Linear Blend Skinning (use_dqs == 0) or Dual-Quaternion Skinning (use_dqs != 0).
void skinMesh(
    const float* bind_pos, const float* bind_nrm, int32_t n_verts,
    const uint16_t* joints4, const float* weights4,
    const float* bone_mats16, int32_t n_bones,
    int32_t use_dqs,
    float* out_pos, float* out_nrm);

// Pushes posed garment/armor vertices cleanly outside tapered collision capsules with UV-seam welding
// and local tangential Laplacian relaxation. Returns number of displaced canonical particles.
int32_t resolvePenetration(
    const float* in_pos, int32_t n_verts,
    const uint32_t* tris, int32_t n_tris,
    const B2mCapsule* capsules, int32_t n_capsules,
    const float* pin_weights,
    float clearance,
    int32_t relax_iters,
    float stiffness,
    float* out_pos);

// Evaluates exact tapered torso superellipsoid implicit SDF via radial bisection + Newton retraction.
void evalTorsoSuperellipsoidSdf(
    const float* pts_local, int32_t n_pts,
    float rx0, float rz0, float yc, float half_h,
    float* out_sd,
    float* out_nrm);

struct DistConstraint {
    uint32_t a = 0;
    uint32_t b = 0;
    float rest_len = 0.0f;
    float lambda = 0.0f;
};

struct Tri3 {
    uint32_t a = 0;
    uint32_t b = 0;
    uint32_t c = 0;
};

class XpbdSolver {
public:
    XpbdSolver(
        const float* rest_pos, int32_t n_verts,
        const uint32_t* tris, int32_t n_tris,
        const float* pin_weights,
        const B2mXpbdConfig& cfg);

    void setConfig(const B2mXpbdConfig& cfg);
    void setCapsules(const B2mCapsule* capsules, int32_t n_capsules);
    void setTargets(const float* target_pos, int32_t n_verts);
    void step(float dt, int32_t n_frames);
    void getPositions(float* out_pos, int32_t n_verts) const;

    int32_t numVerts() const { return weld_.n_verts; }
    int32_t numParticles() const { return weld_.n_particles; }

private:
    void buildTopology(const uint32_t* tris, int32_t n_tris);
    void computeGeodesicLra();
    void computeParticleNormals(std::vector<Vec3>& normals) const;
    void projectDistanceConstraints(
        std::vector<DistConstraint>& constraints,
        float compliance,
        float dt_sub);
    void projectCollisions(
        std::vector<uint8_t>& hit_flag,
        std::vector<Vec3>& hit_normal);

    WeldMap weld_;
    B2mXpbdConfig cfg_{};

    std::vector<Vec3> rest_pos_;
    std::vector<Vec3> pos_;
    std::vector<Vec3> prev_pos_;
    std::vector<Vec3> vel_;
    std::vector<Vec3> target_pos_;
    std::vector<Vec3> prev_target_pos_;
    std::vector<float> inv_mass_;
    std::vector<float> tether_w_;

    // Long-range attachment (geodesic anchor) to nearest pinned particle
    std::vector<int32_t> lra_anchor_;
    std::vector<float> lra_max_dist_;
    bool has_pins_ = false;
    float mesh_diag_ = 1.0f;

    std::vector<Tri3> tris_;
    std::vector<DistConstraint> stretch_constraints_;
    std::vector<DistConstraint> bend_constraints_;
    std::vector<B2mCapsule> capsules_;

    // Scratch buffers reused across substeps to avoid per-step heap allocations
    std::vector<Vec3> normals_scratch_;
    std::vector<Vec3> interp_target_scratch_;
    std::vector<uint8_t> hit_flag_scratch_;
    std::vector<Vec3> hit_normal_scratch_;

    float sim_time_ = 0.0f;
};

} // namespace b2m::physics
