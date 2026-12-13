// ============================================================================
// Banana2Mesh Skeletal Skinning & XPBD Cloth/Hair Physics Engine — C11 ABI
// Exception-safe boundary around b2m::physics. MIT License.
// ============================================================================
#include "b2m_physics_capi.h"
#include "b2m_physics.hpp"

#include <exception>
#include <new>
#include <string>

namespace {

thread_local std::string g_phys_last_error;

void set_error(const std::string& msg) {
    g_phys_last_error = msg;
}

void clear_error() {
    g_phys_last_error.clear();
}

} // namespace

extern "C" {

B2M_API const char* b2m_phys_last_error(void) {
    return g_phys_last_error.c_str();
}

B2M_API int32_t b2m_rig_compute_weights(
    const float* positions, int32_t n_verts,
    const uint32_t* tris, int32_t n_tris,
    const B2mBoneDef* bones, int32_t n_bones,
    int32_t part_kind,
    int32_t smooth_iters,
    uint16_t* out_joints4,
    float* out_weights4) {
    clear_error();
    if (!positions || !bones || !out_joints4 || !out_weights4) {
        set_error("b2m_rig_compute_weights: required pointer is NULL");
        return -1;
    }
    if (n_verts <= 0) {
        set_error("b2m_rig_compute_weights: n_verts must be > 0");
        return -1;
    }
    if (n_bones <= 0 || n_bones > 65535) {
        set_error("b2m_rig_compute_weights: n_bones must be in [1, 65535]");
        return -1;
    }
    if (n_tris < 0 || (n_tris > 0 && !tris)) {
        set_error("b2m_rig_compute_weights: invalid tris buffer");
        return -1;
    }
    try {
        b2m::physics::computeRigWeights(
            positions, n_verts, tris, n_tris, bones, n_bones,
            part_kind, smooth_iters, out_joints4, out_weights4);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -2;
    } catch (...) {
        set_error("Unknown exception in b2m_rig_compute_weights");
        return -3;
    }
}

B2M_API int32_t b2m_rig_skin_mesh(
    const float* bind_pos, const float* bind_nrm, int32_t n_verts,
    const uint16_t* joints4, const float* weights4,
    const float* bone_mats16, int32_t n_bones,
    int32_t use_dqs,
    float* out_pos, float* out_nrm) {
    clear_error();
    if (!bind_pos || !joints4 || !weights4 || !bone_mats16 || !out_pos) {
        set_error("b2m_rig_skin_mesh: required pointer is NULL");
        return -1;
    }
    if (n_verts <= 0) {
        set_error("b2m_rig_skin_mesh: n_verts must be > 0");
        return -1;
    }
    if (n_bones <= 0) {
        set_error("b2m_rig_skin_mesh: n_bones must be > 0");
        return -1;
    }
    try {
        b2m::physics::skinMesh(
            bind_pos, bind_nrm, n_verts,
            joints4, weights4, bone_mats16, n_bones,
            use_dqs, out_pos, out_nrm);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -2;
    } catch (...) {
        set_error("Unknown exception in b2m_rig_skin_mesh");
        return -3;
    }
}

B2M_API B2mXpbdHandle b2m_xpbd_create(
    const float* rest_pos, int32_t n_verts,
    const uint32_t* tris, int32_t n_tris,
    const float* pin_weights,
    const B2mXpbdConfig* cfg) {
    clear_error();
    if (!rest_pos || !cfg) {
        set_error("b2m_xpbd_create: rest_pos or cfg is NULL");
        return nullptr;
    }
    if (n_verts <= 0) {
        set_error("b2m_xpbd_create: n_verts must be > 0");
        return nullptr;
    }
    if (n_tris < 0 || (n_tris > 0 && !tris)) {
        set_error("b2m_xpbd_create: invalid tris buffer");
        return nullptr;
    }
    try {
        auto* solver = new b2m::physics::XpbdSolver(
            rest_pos, n_verts, tris, n_tris, pin_weights, *cfg);
        return static_cast<B2mXpbdHandle>(solver);
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    } catch (...) {
        set_error("Unknown exception in b2m_xpbd_create");
        return nullptr;
    }
}

B2M_API void b2m_xpbd_destroy(B2mXpbdHandle h) {
    if (!h) return;
    delete static_cast<b2m::physics::XpbdSolver*>(h);
}

B2M_API int32_t b2m_xpbd_set_config(B2mXpbdHandle h, const B2mXpbdConfig* cfg) {
    clear_error();
    if (!h || !cfg) {
        set_error("b2m_xpbd_set_config: handle or cfg is NULL");
        return -1;
    }
    try {
        static_cast<b2m::physics::XpbdSolver*>(h)->setConfig(*cfg);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -2;
    } catch (...) {
        set_error("Unknown exception in b2m_xpbd_set_config");
        return -3;
    }
}

B2M_API int32_t b2m_xpbd_set_capsules(B2mXpbdHandle h, const B2mCapsule* capsules, int32_t n_capsules) {
    clear_error();
    if (!h) {
        set_error("b2m_xpbd_set_capsules: handle is NULL");
        return -1;
    }
    if (n_capsules < 0 || (n_capsules > 0 && !capsules)) {
        set_error("b2m_xpbd_set_capsules: invalid capsules buffer");
        return -1;
    }
    try {
        static_cast<b2m::physics::XpbdSolver*>(h)->setCapsules(capsules, n_capsules);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -2;
    } catch (...) {
        set_error("Unknown exception in b2m_xpbd_set_capsules");
        return -3;
    }
}

B2M_API int32_t b2m_xpbd_set_targets(B2mXpbdHandle h, const float* target_pos, int32_t n_verts) {
    clear_error();
    if (!h || !target_pos) {
        set_error("b2m_xpbd_set_targets: handle or target_pos is NULL");
        return -1;
    }
    auto* solver = static_cast<b2m::physics::XpbdSolver*>(h);
    if (n_verts != solver->numVerts()) {
        set_error("b2m_xpbd_set_targets: n_verts does not match solver vertex count");
        return -1;
    }
    try {
        solver->setTargets(target_pos, n_verts);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -2;
    } catch (...) {
        set_error("Unknown exception in b2m_xpbd_set_targets");
        return -3;
    }
}

B2M_API int32_t b2m_xpbd_step(B2mXpbdHandle h, float dt, int32_t n_frames) {
    clear_error();
    if (!h) {
        set_error("b2m_xpbd_step: handle is NULL");
        return -1;
    }
    if (dt <= 0.0f || n_frames <= 0) {
        set_error("b2m_xpbd_step: dt and n_frames must be > 0");
        return -1;
    }
    try {
        static_cast<b2m::physics::XpbdSolver*>(h)->step(dt, n_frames);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -2;
    } catch (...) {
        set_error("Unknown exception in b2m_xpbd_step");
        return -3;
    }
}

B2M_API int32_t b2m_xpbd_get_positions(B2mXpbdHandle h, float* out_pos, int32_t n_verts) {
    clear_error();
    if (!h || !out_pos) {
        set_error("b2m_xpbd_get_positions: handle or out_pos is NULL");
        return -1;
    }
    auto* solver = static_cast<b2m::physics::XpbdSolver*>(h);
    if (n_verts != solver->numVerts()) {
        set_error("b2m_xpbd_get_positions: n_verts does not match solver vertex count");
        return -1;
    }
    try {
        solver->getPositions(out_pos, n_verts);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -2;
    } catch (...) {
        set_error("Unknown exception in b2m_xpbd_get_positions");
        return -3;
    }
}

B2M_API int32_t b2m_phys_resolve_penetration(
    const float* in_pos, int32_t n_verts,
    const uint32_t* tris, int32_t n_tris,
    const B2mCapsule* capsules, int32_t n_capsules,
    const float* pin_weights,
    float clearance,
    int32_t relax_iters,
    float stiffness,
    float* out_pos) {
    clear_error();
    if (!in_pos || !out_pos) {
        set_error("b2m_phys_resolve_penetration: in_pos or out_pos is NULL");
        return -1;
    }
    if (n_verts <= 0) {
        set_error("b2m_phys_resolve_penetration: n_verts must be > 0");
        return -1;
    }
    if (n_tris < 0 || (n_tris > 0 && !tris)) {
        set_error("b2m_phys_resolve_penetration: invalid tris buffer");
        return -1;
    }
    if (n_capsules < 0 || (n_capsules > 0 && !capsules)) {
        set_error("b2m_phys_resolve_penetration: invalid capsules buffer");
        return -1;
    }
    try {
        return b2m::physics::resolvePenetration(
            in_pos, n_verts, tris, n_tris, capsules, n_capsules,
            pin_weights, clearance, relax_iters, stiffness, out_pos);
    } catch (const std::exception& e) {
        set_error(e.what());
        return -2;
    } catch (...) {
        set_error("Unknown exception in b2m_phys_resolve_penetration");
        return -3;
    }
}

B2M_API int32_t b2m_anim_eval_torso_sdf(
    const float* pts_local, int32_t n_pts,
    float rx0, float rz0, float yc, float half_h,
    float* out_sd,
    float* out_nrm) {
    clear_error();
    if (!pts_local || !out_sd || !out_nrm) {
        set_error("b2m_anim_eval_torso_sdf: NULL pointer argument");
        return -1;
    }
    if (n_pts <= 0 || rx0 <= 1e-4f || rz0 <= 1e-4f || half_h <= 1e-4f) {
        set_error("b2m_anim_eval_torso_sdf: invalid dimensions or n_pts");
        return -1;
    }
    try {
        b2m::physics::evalTorsoSuperellipsoidSdf(
            pts_local, n_pts, rx0, rz0, yc, half_h, out_sd, out_nrm);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -2;
    } catch (...) {
        set_error("Unknown exception in b2m_anim_eval_torso_sdf");
        return -3;
    }
}

} // extern "C"
