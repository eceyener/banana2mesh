/* ============================================================================
 * Banana2Mesh Skeletal Animation, IK, SQUAD & Motion Processing Engine — C11 ABI
 * Clean zero-dependency C interface for ctypes / FFI integration.
 * Right-handed +Y up, +Z front, +X character left.
 * Unit quaternions stored as (x, y, z, w) in float[4] (glTF 2.0 convention).
 * Row-major 4x4 matrices in float[16] (translation at [3, 7, 11], row 3 = [0,0,0,1]).
 * MIT License.
 * ============================================================================ */
#ifndef B2M_ANIM_CAPI_H
#define B2M_ANIM_CAPI_H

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

typedef struct B2mAnimMetrics {
    float max_joint_delta_deg;
    float max_joint_vel_deg_s;
    float max_pelvis_step_mm;
    float max_pelvis_vel_m_s;
    float loop_seam_rot_deg;
    float loop_seam_pos_mm;
    float max_floor_pen_mm;
    int32_t worst_joint_index;
    int32_t worst_frame_index;
} B2mAnimMetrics;

/* Easing modes for b2m_anim_sample_keyframes:
 *   0 = linear
 *   1 = smooth (cubic smoothstep)
 *   2 = quintic (C^2 smootherstep)
 *   3 = ease_in (u^3)
 *   4 = ease_out (1 - (1 - u)^3)
 *   5 = ease_strike (smooth fast-strike S-curve with zero infinite-acceleration cusps)
 *   6 = hold (step)
 *   7 = squad (C^1 Shoemake SQUAD on SO(3) + Fritsch-Carlson monotone PCHIP on vec3)
 */

/* Returns thread-local UTF-8 error message from the last failed call, or "" if none. */
B2M_API const char* b2m_anim_last_error(void);

/* Batch forward kinematics for n_frames poses.
 * frame_local_rot stores ABSOLUTE local joint rotations q_abs = q_rest * q_delta (n_frames * n_joints * 4).
 * frame_root_trans is optional (nullable); when non-NULL, provides absolute root translation (n_frames * 3).
 * out_world_mats and/or out_skin_mats (n_frames * n_joints * 16, row-major) may be individually NULL,
 * though at least one must be non-NULL; inv_bind_mats is required when out_skin_mats is non-NULL.
 * Returns 0 on success, negative on error. */
B2M_API int32_t b2m_anim_eval_fk_batch(
    const int32_t* parents,
    const float*   rest_trans,
    const float*   inv_bind_mats,
    int32_t        n_joints,
    const float*   frame_local_rot,
    const float*   frame_root_trans,
    int32_t        n_frames,
    float*         out_world_mats,
    float*         out_skin_mats
);

/* Samples keyframe rotations (n_keys * n_joints * 4) and optional root translations (n_keys * 3)
 * at arbitrary output timestamps out_times[n_out] with per-segment easing modes (nullable -> linear).
 * Always hemisphere-aligns output frames per joint. Returns 0 on success. */
B2M_API int32_t b2m_anim_sample_keyframes(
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
    float*         out_root_trans
);

/* Exact analytic Law-of-Cosines 2-bone IK solver preserving exact rest bone lengths.
 * adaptive_mode: 0 = default forward knee pole (0,0,1) rotated by pelvis yaw when pole_hint_world == NULL;
 *                1 = left arm chest-relative elevation-adaptive C^2 quintic pole;
 *                2 = right arm chest-relative elevation-adaptive C^2 quintic pole.
 * Updates in_out_local_rot[idx_upper] and in_out_local_rot[idx_mid] in place with smooth ik_weight SLERP.
 * Returns 0 on success. */
B2M_API int32_t b2m_anim_solve_2bone_ik(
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
    const float*   root_trans
);

/* Sequential multi-joint Look-At solver (e.g. spine -> chest -> neck -> head).
 * Rotates each joint in chain_indices[0..chain_len-1] toward target_world around shortest arc,
 * clamped to max_angle_deg per joint and weighted by chain_weights[i] * global_weight.
 * Returns 0 on success. */
B2M_API int32_t b2m_anim_solve_look_at(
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
    const float*   root_trans
);

/* Blends clip A into clip B via shortest-arc quaternion SLERP and linear root interpolation
 * with optional per-joint mask [n_joints] and per-frame weights [n_frames] scaled by global_weight.
 * Returns 0 on success. */
B2M_API int32_t b2m_anim_blend_clips(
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
    float*       out_root
);

/* Layers an additive clip (add - ref) on top of base with optional joint_mask [n_joints] and scalar weight.
 * ref_rots [n_joints * 4] and ref_root [3] represent the single reference pose (nullable -> identity / zero).
 * Returns 0 on success. */
B2M_API int32_t b2m_anim_additive_clip(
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
    float*       out_root
);

/* Mirrors an animation clip across the YZ plane (X -> -X).
 * Extracts delta relative to rest_rot, reflects (x, -y, -z, w), re-composes with destination rest_rot,
 * and negates root_trans X. Safe for in-place (out == in). Returns 0 on success. */
B2M_API int32_t b2m_anim_mirror_clip(
    const float*   in_rots,
    const float*   in_root,
    const float*   rest_rot,
    const int32_t* mirror_map,
    int32_t        n_frames,
    int32_t        n_joints,
    float*         out_rots,
    float*         out_root
);

/* Zero-phase symmetric binomial filter on hemisphere-aligned quaternions and optional root translations.
 * Periodic wrap with m_uniq = n_frames - 1 when loop != 0. Returns 0 on success. */
B2M_API int32_t b2m_anim_smooth_clip(
    float*  in_out_rots,
    float*  in_out_root,
    int32_t n_frames,
    int32_t n_joints,
    int32_t passes,
    float   strength,
    int32_t loop
);

/* 2nd-order damped angular spring follow on SO(3) (log/exp tangent-space angular velocity, 4x substeps).
 * When loop != 0, runs periodic warm-up before recording so frame 0 and frame n_frames - 1 match seamlessly.
 * Returns 0 on success. */
B2M_API int32_t b2m_anim_spring_follow(
    float*       in_out_rots,
    int32_t      n_frames,
    int32_t      n_joints,
    const float* joint_mask,
    float        freq_hz,
    float        damping_ratio,
    float        dt_s,
    int32_t      loop
);

/* Grounds feet to >= floor_y (eliminating floor penetration) and smoothly locks low-speed stance feet
 * via analytic 2-bone leg IK with smooth weight ramps. Returns 0 on success. */
B2M_API int32_t b2m_anim_ground_feet(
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
    float*         in_out_root
);

/* Evaluates quality metrics for an animation clip: peak joint angular delta/velocity, peak pelvis step/velocity,
 * loop seam rotation/position error, and maximum foot floor penetration. Returns 0 on success. */
B2M_API int32_t b2m_anim_clip_metrics(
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
    B2mAnimMetrics* out_metrics
);

#ifdef __cplusplus
}
#endif

#endif /* B2M_ANIM_CAPI_H */
