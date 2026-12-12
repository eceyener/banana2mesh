/* Banana2Mesh CAD & CSG C++20 Kernel — C11 ABI
 *
 * Pure C11 handle-based API for constructive solid geometry, parametric primitives,
 * Bishop RMF sweeps, 5-mode CSG booleans, dihedral-angle-aware SDF fillets,
 * space deformations, procedural displacement, and watertight QEF remeshing.
 */
#ifndef B2M_CAD_CAPI_H
#define B2M_CAD_CAPI_H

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

typedef struct b2m_cad_mesh b2m_cad_mesh;

/* Boolean operation codes */
enum {
  B2M_CAD_BOOL_UNION        = 0,
  B2M_CAD_BOOL_DIFFERENCE   = 1,
  B2M_CAD_BOOL_INTERSECTION = 2
};

/* Boolean engine method codes */
enum {
  B2M_CAD_METHOD_AUTO         = 0,
  B2M_CAD_METHOD_EXACT_BSP    = 1,
  B2M_CAD_METHOD_ARRANGEMENTS = 2,
  B2M_CAD_METHOD_DUAL_CONTOUR = 3,
  B2M_CAD_METHOD_SDF_BLEND    = 4
};

/* Dihedral SDF fillet kind codes */
enum {
  B2M_CAD_FILLET_POLY_SMIN    = 0,
  B2M_CAD_FILLET_ROLLING_BALL = 1,
  B2M_CAD_FILLET_CHAMFER      = 2,
  B2M_CAD_FILLET_C2_QUINTIC   = 3
};

/* Deformer kind codes */
enum {
  B2M_CAD_DEFORM_TWIST = 0,
  B2M_CAD_DEFORM_TAPER = 1,
  B2M_CAD_DEFORM_BEND  = 2
};

/* Procedural displacement pattern codes */
enum {
  B2M_CAD_DISPLACE_NOISE   = 0,
  B2M_CAD_DISPLACE_WORLEY  = 1,
  B2M_CAD_DISPLACE_FLUTES  = 2,
  B2M_CAD_DISPLACE_TOOLING = 3
};

/* ---------------- Memory & Error Handling ---------------- */

/* Returns thread-local UTF-8 error message from the last failed call, or "" if none. */
B2M_API const char* b2m_cad_last_error(void);

/* Frees a raw buffer allocated by b2m_cad_mesh_get_buffers(). Safe on NULL. */
B2M_API void b2m_cad_free_buf(void* ptr);

/* Frees an opaque CAD mesh handle. Safe on NULL. */
B2M_API void b2m_cad_mesh_free(b2m_cad_mesh* m);

/* Deep-copies a CAD mesh handle. Returns NULL on error. */
B2M_API b2m_cad_mesh* b2m_cad_mesh_clone(const b2m_cad_mesh* m);

/* ---------------- Raw Buffer Import / Export / Stats ---------------- */

B2M_API b2m_cad_mesh* b2m_cad_mesh_from_buffers(
    const float* pos3,
    size_t n_verts,
    const uint32_t* tri3,
    size_t n_tris,
    const float* uv2_opt);

/* Allocates output buffers with malloc; caller frees each non-NULL buffer via b2m_cad_free_buf().
 * Any output pointer may be NULL if that buffer is not requested. Returns 0 on success, -1 on error. */
B2M_API int b2m_cad_mesh_get_buffers(
    const b2m_cad_mesh* m,
    float** pos3,
    float** nrm3,
    float** uv2,
    size_t* n_verts,
    uint32_t** tri3,
    size_t* n_tris);

/* Computes manifoldness diagnostics and signed volume. Returns 0 on success, -1 on error. */
B2M_API int b2m_cad_mesh_stats(
    const b2m_cad_mesh* m,
    int* is_closed,
    int* defect_edges,
    float* signed_volume);

/* ---------------- Primitives & Constructive Solids ---------------- */

B2M_API b2m_cad_mesh* b2m_cad_box(float sx, float sy, float sz, float bevel);
B2M_API b2m_cad_mesh* b2m_cad_sphere(float radius, int segs, int rings);
B2M_API b2m_cad_mesh* b2m_cad_cylinder(float r_bot, float r_top, float height, int segs);
B2M_API b2m_cad_mesh* b2m_cad_capsule(float radius, float height, int segs, int rings);
B2M_API b2m_cad_mesh* b2m_cad_torus(float major_r, float minor_r, int major_segs, int minor_segs);

B2M_API b2m_cad_mesh* b2m_cad_extrude_poly(
    const float* xy2,
    size_t n_pts,
    float height,
    float bevel);

B2M_API b2m_cad_mesh* b2m_cad_revolve_poly(
    const float* rz2,
    size_t n_pts,
    int segs,
    float arc_deg);

B2M_API b2m_cad_mesh* b2m_cad_sweep_profile(
    const float* path_xyz3,
    size_t n_path,
    const float* prof_xy2,
    size_t n_prof,
    const float* scales_opt,
    int closed_path,
    int cap_ends);

B2M_API b2m_cad_mesh* b2m_cad_crystal(float radius, int seed, int n_planes);

B2M_API b2m_cad_mesh* b2m_cad_text(
    const char* text,
    float height,
    float depth,
    float stroke_width);

/* ---------------- Transforms & Arrays ---------------- */

B2M_API b2m_cad_mesh* b2m_cad_transform(
    const b2m_cad_mesh* m,
    float tx, float ty, float tz,
    float rx_deg, float ry_deg, float rz_deg,
    float sx, float sy, float sz);

B2M_API b2m_cad_mesh* b2m_cad_merge(const b2m_cad_mesh* const* meshes, size_t count);

B2M_API b2m_cad_mesh* b2m_cad_mirror(const b2m_cad_mesh* m, int axis, int merge_original);

B2M_API b2m_cad_mesh* b2m_cad_polar_array(
    const b2m_cad_mesh* m,
    int count,
    int axis,
    float radius_offset);

/* ---------------- 5-Mode CSG Boolean & Dihedral SDF Fillets ---------------- */

B2M_API b2m_cad_mesh* b2m_cad_boolean(
    const b2m_cad_mesh* a,
    const b2m_cad_mesh* b,
    int op,
    int method,
    int resolution,
    float blend_radius,
    int fillet_kind);

/* ---------------- Deformers & Surface Ops ---------------- */

/* kind: 0=twist (amount=total degrees), 1=taper (amount=end scale factor), 2=bend (amount=total degrees).
 * axis: 0=X, 1=Y, 2=Z. */
B2M_API b2m_cad_mesh* b2m_cad_deform(const b2m_cad_mesh* m, int kind, float amount, int axis);

/* kind: 0=noise, 1=worley, 2=flutes, 3=tooling. */
B2M_API b2m_cad_mesh* b2m_cad_displace(
    const b2m_cad_mesh* m,
    int kind,
    float amplitude,
    float freq,
    int seed);

B2M_API b2m_cad_mesh* b2m_cad_refine(const b2m_cad_mesh* m, float max_edge_len);

/* Watertight QEF Dual-Contouring remesh and shell offset (positive expands, negative erodes). */
B2M_API b2m_cad_mesh* b2m_cad_remesh_dual_contour(
    const b2m_cad_mesh* m,
    int resolution,
    float offset);

#ifdef __cplusplus
}
#endif

#endif /* B2M_CAD_CAPI_H */
