// ============================================================================
// Banana2Mesh Skeletal Animation, IK, SQUAD & Motion Processing Engine (C++20)
// Zero external dependencies. MIT License.
// ============================================================================
#pragma once

#include "b2m_anim_capi.h"

#include <cstdint>

namespace b2m::anim {

void evalFkBatch(
    const int32_t* parents,
    const float*   rest_trans,
    const float*   inv_bind_mats,
    int32_t        n_joints,
    const float*   frame_local_rot,
    const float*   frame_root_trans,
    int32_t        n_frames,
    float*         out_world_mats,
    float*         out_skin_mats);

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
    float*         out_root_trans);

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
    const float*   root_trans);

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
    const float*   root_trans);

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
    float*       out_root);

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
    float*       out_root);

void mirrorClip(
    const float*   in_rots,
    const float*   in_root,
    const float*   rest_rot,
    const int32_t* mirror_map,
    int32_t        n_frames,
    int32_t        n_joints,
    float*         out_rots,
    float*         out_root);

void smoothClip(
    float*  in_out_rots,
    float*  in_out_root,
    int32_t n_frames,
    int32_t n_joints,
    int32_t passes,
    float   strength,
    int32_t loop);

void springFollow(
    float*       in_out_rots,
    int32_t      n_frames,
    int32_t      n_joints,
    const float* joint_mask,
    float        freq_hz,
    float        damping_ratio,
    float        dt_s,
    int32_t      loop);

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
    float*         in_out_root);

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
    B2mAnimMetrics* out_metrics);

} // namespace b2m::anim
