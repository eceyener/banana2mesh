/* ============================================================================
 * Banana2Mesh Skeletal Skinning & XPBD Cloth/Hair Physics Engine — C11 ABI
 * Clean zero-dependency C interface for ctypes / FFI integration.
 * MIT License.
 * ============================================================================ */
#ifndef B2M_PHYSICS_CAPI_H
#define B2M_PHYSICS_CAPI_H

#include <stddef.h>
#include <stdint.h>

#ifndef B2M_API
#  if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(B2M_BUILD)
#      define B2M_API __declspec(dllexport)
#    else
#      define B2M_API __declspec(dllimport)
#    endif
#  else
#    if defined(B2M_BUILD)
#      define B2M_API __attribute__((visibility("default")))
#    else
#      define B2M_API
#    endif
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct B2mBoneDef {
    float head[3];
    float tail[3];
    float radius;
    int32_t parent;
    int32_t group_id; /* 0=core/torso, 1=head, 2=arm_l, 3=arm_r, 4=leg_l, 5=leg_r, 6=cape, 7=hair, 8=wings */
} B2mBoneDef;

typedef struct B2mCapsule {
    float p0[3];
    float p1[3];
    float r0;
    float r1;
} B2mCapsule;

typedef struct B2mXpbdConfig {
    float gravity[3];
    float wind[3];
    float wind_turbulence;
    float drag;
    float damping;
    float stretch_compliance;
    float bend_compliance;
    float tether_stiffness;
    float collision_margin;
    float friction;
    float floor_y;
    int32_t substeps;
    int32_t constraint_iters;
} B2mXpbdConfig;

typedef void* B2mXpbdHandle;

/* Returns thread-local UTF-8 error message from the last failed call, or "" if none. */
B2M_API const char* b2m_phys_last_error(void);

/* Computes anatomically clean 4-influence skinning weights with UV-seam welding.
 * part_kind: 0=body, 1=head, 2=hair, 3=outfit, 4=outfit_metal, 5=wings.
 * Returns 0 on success, non-zero on error. */
B2M_API int32_t b2m_rig_compute_weights(
    const float* positions, int32_t n_verts,
    const uint32_t* tris, int32_t n_tris,
    const B2mBoneDef* bones, int32_t n_bones,
    int32_t part_kind,
    int32_t smooth_iters,
    uint16_t* out_joints4,
    float* out_weights4
);

/* Evaluates skeletal mesh skinning using Dual-Quaternion Skinning (use_dqs=1)
 * or Linear Blend Skinning (use_dqs=0). bone_mats16 holds n_bones row-major 4x4
 * skin matrices (world_pose * inv_bind). Returns 0 on success. */
B2M_API int32_t b2m_rig_skin_mesh(
    const float* bind_pos, const float* bind_nrm, int32_t n_verts,
    const uint16_t* joints4, const float* weights4,
    const float* bone_mats16, int32_t n_bones,
    int32_t use_dqs,
    float* out_pos, float* out_nrm
);

/* Creates an XPBD cloth/hair solver with internal UV-seam welding (eps=1e-5 m).
 * pin_weights may be NULL (treated as all 0.0). Returns NULL on error. */
B2M_API B2mXpbdHandle b2m_xpbd_create(
    const float* rest_pos, int32_t n_verts,
    const uint32_t* tris, int32_t n_tris,
    const float* pin_weights,
    const B2mXpbdConfig* cfg
);

/* Destroys an XPBD solver handle. Safe on NULL. */
B2M_API void b2m_xpbd_destroy(B2mXpbdHandle h);

/* Updates solver configuration parameters. Returns 0 on success. */
B2M_API int32_t b2m_xpbd_set_config(B2mXpbdHandle h, const B2mXpbdConfig* cfg);

/* Updates tapered capsule collision primitives. Returns 0 on success. */
B2M_API int32_t b2m_xpbd_set_capsules(B2mXpbdHandle h, const B2mCapsule* capsules, int32_t n_capsules);

/* Updates target/skinned rest positions for pinned & tethered vertices. Returns 0 on success. */
B2M_API int32_t b2m_xpbd_set_targets(B2mXpbdHandle h, const float* target_pos, int32_t n_verts);

/* Advances the XPBD solver by n_frames steps of duration dt seconds. Returns 0 on success. */
B2M_API int32_t b2m_xpbd_step(B2mXpbdHandle h, float dt, int32_t n_frames);

/* Scatters canonical particle positions back to all n_verts output vertices. Returns 0 on success. */
B2M_API int32_t b2m_xpbd_get_positions(B2mXpbdHandle h, float* out_pos, int32_t n_verts);

/* Pushes penetrating posed garment/armor vertices cleanly outside tapered body/limb/weapon capsules
 * with UV-seam canonical welding and local tangential Laplacian relaxation (zero UV tearing).
 * pin_weights may be NULL (treated as 0.0). Returns count of displaced particles (>= 0) or negative on error. */
B2M_API int32_t b2m_phys_resolve_penetration(
    const float* in_pos, int32_t n_verts,
    const uint32_t* tris, int32_t n_tris,
    const B2mCapsule* capsules, int32_t n_capsules,
    const float* pin_weights,
    float clearance,
    int32_t relax_iters,
    float stiffness,
    float* out_pos
);

/* Evaluates exact tapered torso superellipsoid implicit SDF in pelvis-local space:
 *   F(x,y,z) = (x / rx(y))^4 + (z / rz(y))^4 + ((y - yc) / h)^6 = 1
 * via 24-step radial bisection + Newton surface retraction.
 * Writes signed distances (out_sd[n_pts]) and outward unit normals (out_nrm[3*n_pts]). */
B2M_API int32_t b2m_anim_eval_torso_sdf(
    const float* pts_local, int32_t n_pts,
    float rx0, float rz0, float yc, float half_h,
    float* out_sd,
    float* out_nrm
);

#ifdef __cplusplus
}
#endif

#endif /* B2M_PHYSICS_CAPI_H */
