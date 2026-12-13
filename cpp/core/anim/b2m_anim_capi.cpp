// ============================================================================
// Banana2Mesh Skeletal Animation, IK, SQUAD & Motion Processing Engine — C11 ABI
// Exception-safe boundary around b2m::anim. MIT License.
// ============================================================================
#include "b2m_anim_capi.h"
#include "b2m_anim.hpp"

#include <exception>
#include <string>

namespace {

thread_local std::string g_anim_last_error;

void set_error(const std::string& msg) {
    g_anim_last_error = msg;
}

void clear_error() {
    g_anim_last_error.clear();
}

} // namespace

extern "C" {

B2M_API const char* b2m_anim_last_error(void) {
    return g_anim_last_error.c_str();
}

B2M_API int32_t b2m_anim_eval_fk_batch(
    const int32_t* parents,
    const float*   rest_trans,
    const float*   inv_bind_mats,
    int32_t        n_joints,
    const float*   frame_local_rot,
    const float*   frame_root_trans,
    int32_t        n_frames,
    float*         out_world_mats,
    float*         out_skin_mats) {
    clear_error();
    if (!parents || !rest_trans || !frame_local_rot) {
        set_error("b2m_anim_eval_fk_batch: required pointer is NULL");
        return -1;
    }
    if (!out_world_mats && !out_skin_mats) {
        set_error("b2m_anim_eval_fk_batch: both out_world_mats and out_skin_mats are NULL");
        return -1;
    }
    if (out_skin_mats && !inv_bind_mats) {
        set_error("b2m_anim_eval_fk_batch: inv_bind_mats is NULL when out_skin_mats is requested");
        return -1;
    }
    if (n_joints <= 0 || n_frames <= 0) {
        set_error("b2m_anim_eval_fk_batch: n_joints and n_frames must be > 0");
        return -1;
    }
    try {
        b2m::anim::evalFkBatch(
            parents, rest_trans, inv_bind_mats, n_joints,
            frame_local_rot, frame_root_trans, n_frames,
            out_world_mats, out_skin_mats);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -2;
    } catch (...) {
        set_error("Unknown exception in b2m_anim_eval_fk_batch");
        return -3;
    }
}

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
    float*         out_root_trans) {
    clear_error();
    if (!kf_times || !kf_rots || !out_times || !out_rots) {
        set_error("b2m_anim_sample_keyframes: required pointer is NULL");
        return -1;
    }
    if (n_keys <= 0 || n_joints <= 0 || n_out <= 0) {
        set_error("b2m_anim_sample_keyframes: n_keys, n_joints, and n_out must be > 0");
        return -1;
    }
    try {
        b2m::anim::sampleKeyframes(
            kf_times, kf_rots, kf_root_trans, kf_easings,
            n_keys, n_joints, out_times, n_out, loop,
            out_rots, out_root_trans);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -2;
    } catch (...) {
        set_error("Unknown exception in b2m_anim_sample_keyframes");
        return -3;
    }
}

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
    const float*   root_trans) {
    clear_error();
    if (!parents || !rest_trans || !target_end_world || !in_out_local_rot) {
        set_error("b2m_anim_solve_2bone_ik: required pointer is NULL");
        return -1;
    }
    if (n_joints <= 0) {
        set_error("b2m_anim_solve_2bone_ik: n_joints must be > 0");
        return -1;
    }
    if (idx_upper < 0 || idx_upper >= n_joints ||
        idx_mid < 0 || idx_mid >= n_joints ||
        idx_end < 0 || idx_end >= n_joints ||
        idx_upper == idx_mid || idx_mid == idx_end || idx_upper == idx_end) {
        set_error("b2m_anim_solve_2bone_ik: invalid joint indices");
        return -1;
    }
    try {
        b2m::anim::solve2BoneIk(
            parents, rest_trans, rest_rot, n_joints,
            idx_upper, idx_mid, idx_end,
            target_end_world, pole_hint_world,
            adaptive_mode, chest_idx, ik_weight,
            in_out_local_rot, root_trans);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -2;
    } catch (...) {
        set_error("Unknown exception in b2m_anim_solve_2bone_ik");
        return -3;
    }
}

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
    const float*   root_trans) {
    clear_error();
    if (!parents || !rest_trans || !chain_indices || !target_world || !in_out_local_rot) {
        set_error("b2m_anim_solve_look_at: required pointer is NULL");
        return -1;
    }
    if (n_joints <= 0 || chain_len <= 0) {
        set_error("b2m_anim_solve_look_at: n_joints and chain_len must be > 0");
        return -1;
    }
    try {
        b2m::anim::solveLookAt(
            parents, rest_trans, n_joints,
            chain_indices, chain_weights, chain_len,
            target_world, forward_axis_local,
            max_angle_deg, global_weight,
            in_out_local_rot, root_trans);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -2;
    } catch (...) {
        set_error("Unknown exception in b2m_anim_solve_look_at");
        return -3;
    }
}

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
    float*       out_root) {
    clear_error();
    if (!rots_a || !rots_b || !out_rots) {
        set_error("b2m_anim_blend_clips: required pointer is NULL");
        return -1;
    }
    if (n_frames <= 0 || n_joints <= 0) {
        set_error("b2m_anim_blend_clips: n_frames and n_joints must be > 0");
        return -1;
    }
    try {
        b2m::anim::blendClips(
            rots_a, root_a, rots_b, root_b,
            n_frames, n_joints, joint_mask, frame_weights,
            global_weight, out_rots, out_root);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -2;
    } catch (...) {
        set_error("Unknown exception in b2m_anim_blend_clips");
        return -3;
    }
}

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
    float*       out_root) {
    clear_error();
    if (!base_rots || !add_rots || !out_rots) {
        set_error("b2m_anim_additive_clip: required pointer is NULL");
        return -1;
    }
    if (n_frames <= 0 || n_joints <= 0) {
        set_error("b2m_anim_additive_clip: n_frames and n_joints must be > 0");
        return -1;
    }
    try {
        b2m::anim::additiveClip(
            base_rots, base_root, add_rots, add_root,
            ref_rots, ref_root, n_frames, n_joints,
            joint_mask, weight, out_rots, out_root);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -2;
    } catch (...) {
        set_error("Unknown exception in b2m_anim_additive_clip");
        return -3;
    }
}

B2M_API int32_t b2m_anim_mirror_clip(
    const float*   in_rots,
    const float*   in_root,
    const float*   rest_rot,
    const int32_t* mirror_map,
    int32_t        n_frames,
    int32_t        n_joints,
    float*         out_rots,
    float*         out_root) {
    clear_error();
    if (!in_rots || !out_rots) {
        set_error("b2m_anim_mirror_clip: required pointer is NULL");
        return -1;
    }
    if (n_frames <= 0 || n_joints <= 0) {
        set_error("b2m_anim_mirror_clip: n_frames and n_joints must be > 0");
        return -1;
    }
    try {
        b2m::anim::mirrorClip(
            in_rots, in_root, rest_rot, mirror_map,
            n_frames, n_joints, out_rots, out_root);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -2;
    } catch (...) {
        set_error("Unknown exception in b2m_anim_mirror_clip");
        return -3;
    }
}

B2M_API int32_t b2m_anim_smooth_clip(
    float*  in_out_rots,
    float*  in_out_root,
    int32_t n_frames,
    int32_t n_joints,
    int32_t passes,
    float   strength,
    int32_t loop) {
    clear_error();
    if (!in_out_rots) {
        set_error("b2m_anim_smooth_clip: in_out_rots is NULL");
        return -1;
    }
    if (n_frames <= 0 || n_joints <= 0) {
        set_error("b2m_anim_smooth_clip: n_frames and n_joints must be > 0");
        return -1;
    }
    try {
        b2m::anim::smoothClip(
            in_out_rots, in_out_root, n_frames, n_joints,
            passes, strength, loop);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -2;
    } catch (...) {
        set_error("Unknown exception in b2m_anim_smooth_clip");
        return -3;
    }
}

B2M_API int32_t b2m_anim_spring_follow(
    float*       in_out_rots,
    int32_t      n_frames,
    int32_t      n_joints,
    const float* joint_mask,
    float        freq_hz,
    float        damping_ratio,
    float        dt_s,
    int32_t      loop) {
    clear_error();
    if (!in_out_rots) {
        set_error("b2m_anim_spring_follow: in_out_rots is NULL");
        return -1;
    }
    if (n_frames <= 0 || n_joints <= 0 || dt_s <= 0.0f) {
        set_error("b2m_anim_spring_follow: n_frames, n_joints, and dt_s must be > 0");
        return -1;
    }
    try {
        b2m::anim::springFollow(
            in_out_rots, n_frames, n_joints, joint_mask,
            freq_hz, damping_ratio, dt_s, loop);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -2;
    } catch (...) {
        set_error("Unknown exception in b2m_anim_spring_follow");
        return -3;
    }
}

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
    float*         in_out_root) {
    clear_error();
    if (!parents || !rest_trans || !in_out_rots) {
        set_error("b2m_anim_ground_feet: required pointer is NULL");
        return -1;
    }
    if (n_joints <= 0 || n_frames <= 0 || dt_s <= 0.0f) {
        set_error("b2m_anim_ground_feet: n_joints, n_frames, and dt_s must be > 0");
        return -1;
    }
    try {
        b2m::anim::groundFeet(
            parents, rest_trans, rest_rot, n_joints,
            thigh_l, shin_l, foot_l,
            thigh_r, shin_r, foot_r,
            floor_y, lock_height_thresh_m, lock_speed_thresh_m_s,
            dt_s, n_frames, in_out_rots, in_out_root);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -2;
    } catch (...) {
        set_error("Unknown exception in b2m_anim_ground_feet");
        return -3;
    }
}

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
    B2mAnimMetrics* out_metrics) {
    clear_error();
    if (!rots || !out_metrics) {
        set_error("b2m_anim_clip_metrics: rots or out_metrics is NULL");
        return -1;
    }
    if (n_joints <= 0 || n_frames <= 0) {
        set_error("b2m_anim_clip_metrics: n_joints and n_frames must be > 0");
        return -1;
    }
    try {
        b2m::anim::clipMetrics(
            parents, rest_trans, n_joints,
            foot_l, foot_r, floor_y,
            rots, root_trans, times, n_frames, out_metrics);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -2;
    } catch (...) {
        set_error("Unknown exception in b2m_anim_clip_metrics");
        return -3;
    }
}

} // extern "C"
