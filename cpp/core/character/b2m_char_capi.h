/* ============================================================================
 * Banana2Mesh Parametric Character & Garment AutoFit C11 ABI
 * Clean zero-dependency C interface for ctypes / FFI integration.
 * MIT License.
 * ============================================================================ */
#ifndef B2M_CHAR_CAPI_H
#define B2M_CHAR_CAPI_H

#include <stddef.h>
#include <stdint.h>

#ifndef B2M_API
#  if defined(_WIN32) || defined(__CYGWIN__)
#    ifdef B2M_BUILD
#      define B2M_API __declspec(dllexport)
#    else
#      define B2M_API __declspec(dllimport)
#    endif
#  else
#    define B2M_API __attribute__((visibility("default")))
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct b2m_body_params {
  int32_t gender;          /* 0 = female, 1 = male */
  float height;            /* target height in meters (~1.86 F, ~1.94 M) */
  float shoulder_width;    /* half-shoulder span (~0.195 F, ~0.245 M) */
  float bust_size;         /* bust fullness (0.0 .. 1.55) */
  float bust_lift;         /* vertical lift balance (-0.15 .. 0.25) */
  float waist_ratio;       /* waist slimness (0.75 .. 1.25) */
  float hip_ratio;         /* hip fullness (0.80 .. 1.25) */
  float chin_sharpness;    /* V-line chin sharpness (0.50 .. 1.35) */
  float leg_length_ratio;  /* leg proportion factor (0.65 .. 1.35) */
} b2m_body_params;

/* Returns thread-local last error string (empty string if no error). */
B2M_API const char* b2m_char_last_error(void);

/* Frees any buffer allocated by b2m_char_* functions. Safe on NULL. */
B2M_API void b2m_char_free_buf(void* ptr);

/* Returns JSON listing all hair styles, outfit sets, wing styles, and part names.
 * Caller must free *out_json with b2m_char_free_buf. Returns 0 on success. */
B2M_API int32_t b2m_char_presets_json(char** out_json);

/* Returns exact anatomical rig profile JSON matching params.
 * Caller must free *out_json with b2m_char_free_buf. Returns 0 on success. */
B2M_API int32_t b2m_char_rig_profile_json(
    const b2m_body_params* params,
    char** out_json);

/* Builds a single anatomical, hair, garment, accessory, or wing mesh part.
 * Output arrays are malloc-allocated; free each non-NULL pointer with b2m_char_free_buf.
 * Returns 0 on success, non-zero on error (check b2m_char_last_error()). */
B2M_API int32_t b2m_char_build_part(
    const b2m_body_params* params,
    const char* part_name,
    int32_t style_idx,
    int32_t pose_flag,
    float** pos3,
    float** nrm3,
    float** uv2,
    size_t* n_verts,
    uint32_t** tri3,
    size_t* n_tris);

/* Auto-fits ANY garment triangle mesh over ANY target body triangle mesh using
 * a 5.5cm spatial hash grid, closest-point-on-triangle projection, stiffness-weighted
 * Taubin drapery relaxation, and strict final zero-penetration enforcement.
 * min_clearance_mm: desired stand-off clearance in millimeters (e.g., 12.0f).
 * relax_iters: Taubin drapery relaxation passes (e.g., 4..12).
 * stiffness: 0.0 (flowing silk) .. 1.0 (rigid armor).
 * bust_bridge: non-zero enables soft sternum bridging across female bust.
 * Caller frees *out_pos3 and *out_nrm3 via b2m_char_free_buf. Returns 0 on success. */
B2M_API int32_t b2m_char_autofit_garment(
    const float* garment_pos3,
    size_t g_verts,
    const uint32_t* garment_tri3,
    size_t g_tris,
    const float* body_pos3,
    size_t b_verts,
    const uint32_t* body_tri3,
    size_t b_tris,
    float min_clearance_mm,
    int32_t relax_iters,
    float stiffness,
    int32_t bust_bridge,
    float** out_pos3,
    float** out_nrm3,
    float* out_min_clearance_mm);

/* Computes smooth transferred ellipsoid normals for stylized anime face shading
 * on any head mesh. Caller frees *out_nrm3 via b2m_char_free_buf. Returns 0 on success. */
B2M_API int32_t b2m_char_transfer_face_normals(
    const float* pos3,
    size_t n_verts,
    float cx,
    float cy,
    float cz,
    float rx,
    float ry,
    float rz,
    float blend,
    float** out_nrm3);

#ifdef __cplusplus
}
#endif

#endif /* B2M_CHAR_CAPI_H */
