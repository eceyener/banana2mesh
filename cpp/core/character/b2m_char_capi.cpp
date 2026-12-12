// ============================================================================
// Banana2Mesh Parametric Character & Garment AutoFit C11 ABI Implementation
// Exception-safe boundary around b2m::char_core. MIT License.
// ============================================================================
#include "b2m_char_capi.h"
#include "b2m_char_core.hpp"

#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

namespace {

thread_local std::string g_last_error;

void set_error(const std::string& msg) {
  g_last_error = msg;
}

void clear_error() {
  g_last_error.clear();
}

b2m::char_core::BodyParams to_cpp_params(const b2m_body_params* p) {
  b2m::char_core::BodyParams bp{};
  if (!p) return bp;
  bp.gender = p->gender;
  bp.height = p->height;
  bp.shoulder_width = p->shoulder_width;
  bp.bust_size = p->bust_size;
  bp.bust_lift = p->bust_lift;
  bp.waist_ratio = p->waist_ratio;
  bp.hip_ratio = p->hip_ratio;
  bp.chin_sharpness = p->chin_sharpness;
  bp.leg_length_ratio = p->leg_length_ratio;
  return bp;
}

char* alloc_cstr(const std::string& s) {
  char* buf = static_cast<char*>(std::malloc(s.size() + 1));
  if (!buf) throw std::bad_alloc();
  std::memcpy(buf, s.data(), s.size());
  buf[s.size()] = '\0';
  return buf;
}

} // namespace

extern "C" {

B2M_API const char* b2m_char_last_error(void) {
  return g_last_error.c_str();
}

B2M_API void b2m_char_free_buf(void* ptr) {
  std::free(ptr);
}

B2M_API int32_t b2m_char_presets_json(char** out_json) {
  clear_error();
  if (!out_json) {
    set_error("b2m_char_presets_json: out_json pointer is NULL");
    return -1;
  }
  *out_json = nullptr;
  try {
    *out_json = alloc_cstr(b2m::char_core::presetsToJson());
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -2;
  } catch (...) {
    set_error("Unknown exception in b2m_char_presets_json");
    return -3;
  }
}

B2M_API int32_t b2m_char_rig_profile_json(
    const b2m_body_params* params,
    char** out_json) {
  clear_error();
  if (!out_json) {
    set_error("b2m_char_rig_profile_json: out_json pointer is NULL");
    return -1;
  }
  *out_json = nullptr;
  try {
    auto bp = to_cpp_params(params);
    *out_json = alloc_cstr(b2m::char_core::rigProfileToJson(bp));
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -2;
  } catch (...) {
    set_error("Unknown exception in b2m_char_rig_profile_json");
    return -3;
  }
}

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
    size_t* n_tris) {
  clear_error();
  if (!part_name || !pos3 || !nrm3 || !uv2 || !n_verts || !tri3 || !n_tris) {
    set_error("b2m_char_build_part: required output or part_name pointer is NULL");
    return -1;
  }
  *pos3 = nullptr;
  *nrm3 = nullptr;
  *uv2 = nullptr;
  *n_verts = 0;
  *tri3 = nullptr;
  *n_tris = 0;

  try {
    auto bp = to_cpp_params(params);
    b2m::char_core::Mesh mesh = b2m::char_core::buildNamedPart(bp, std::string(part_name), style_idx, pose_flag);
    const size_t nv = mesh.pos.size();
    const size_t ni = mesh.idx.size();
    const size_t nt = ni / 3;

    float* p_buf = nullptr;
    float* n_buf = nullptr;
    float* u_buf = nullptr;
    uint32_t* t_buf = nullptr;

    if (nv > 0) {
      p_buf = static_cast<float*>(std::malloc(nv * 3 * sizeof(float)));
      n_buf = static_cast<float*>(std::malloc(nv * 3 * sizeof(float)));
      u_buf = static_cast<float*>(std::malloc(nv * 2 * sizeof(float)));
      if (!p_buf || !n_buf || !u_buf) {
        std::free(p_buf);
        std::free(n_buf);
        std::free(u_buf);
        throw std::bad_alloc();
      }
      for (size_t i = 0; i < nv; ++i) {
        p_buf[i * 3 + 0] = mesh.pos[i].x;
        p_buf[i * 3 + 1] = mesh.pos[i].y;
        p_buf[i * 3 + 2] = mesh.pos[i].z;
        n_buf[i * 3 + 0] = (i < mesh.norm.size()) ? mesh.norm[i].x : 0.0f;
        n_buf[i * 3 + 1] = (i < mesh.norm.size()) ? mesh.norm[i].y : 1.0f;
        n_buf[i * 3 + 2] = (i < mesh.norm.size()) ? mesh.norm[i].z : 0.0f;
        u_buf[i * 2 + 0] = (i < mesh.uv.size()) ? mesh.uv[i].x : 0.0f;
        u_buf[i * 2 + 1] = (i < mesh.uv.size()) ? mesh.uv[i].y : 0.0f;
      }
    }

    if (nt > 0) {
      t_buf = static_cast<uint32_t*>(std::malloc(nt * 3 * sizeof(uint32_t)));
      if (!t_buf) {
        std::free(p_buf);
        std::free(n_buf);
        std::free(u_buf);
        throw std::bad_alloc();
      }
      std::memcpy(t_buf, mesh.idx.data(), nt * 3 * sizeof(uint32_t));
    }

    *pos3 = p_buf;
    *nrm3 = n_buf;
    *uv2 = u_buf;
    *n_verts = nv;
    *tri3 = t_buf;
    *n_tris = nt;
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -2;
  } catch (...) {
    set_error("Unknown exception in b2m_char_build_part");
    return -3;
  }
}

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
    float* out_min_clearance_mm) {
  clear_error();
  if (!garment_pos3 || !body_pos3 || !body_tri3 || !out_pos3 || !out_nrm3) {
    set_error("b2m_char_autofit_garment: required input or output pointer is NULL");
    return -1;
  }
  if (g_verts == 0 || b_verts == 0 || b_tris == 0) {
    set_error("b2m_char_autofit_garment: garment or body mesh is empty");
    return -1;
  }
  *out_pos3 = nullptr;
  *out_nrm3 = nullptr;
  if (out_min_clearance_mm) *out_min_clearance_mm = 0.0f;

  try {
    b2m::char_core::Mesh garment;
    garment.pos.resize(g_verts);
    garment.norm.resize(g_verts, {0.0f, 1.0f, 0.0f});
    garment.uv.resize(g_verts, {0.0f, 0.0f});
    for (size_t i = 0; i < g_verts; ++i) {
      garment.pos[i] = {garment_pos3[i * 3 + 0], garment_pos3[i * 3 + 1], garment_pos3[i * 3 + 2]};
    }
    if (garment_tri3 && g_tris > 0) {
      garment.idx.reserve(g_tris * 3);
      for (size_t i = 0; i < g_tris * 3; ++i) {
        if (garment_tri3[i] >= g_verts) {
          set_error("b2m_char_autofit_garment: garment triangle index out of range");
          return -1;
        }
        garment.idx.push_back(garment_tri3[i]);
      }
    }

    b2m::char_core::Mesh body;
    body.pos.resize(b_verts);
    body.norm.resize(b_verts, {0.0f, 1.0f, 0.0f});
    body.uv.resize(b_verts, {0.0f, 0.0f});
    for (size_t i = 0; i < b_verts; ++i) {
      body.pos[i] = {body_pos3[i * 3 + 0], body_pos3[i * 3 + 1], body_pos3[i * 3 + 2]};
    }
    body.idx.reserve(b_tris * 3);
    for (size_t i = 0; i < b_tris * 3; ++i) {
      if (body_tri3[i] >= b_verts) {
        set_error("b2m_char_autofit_garment: body triangle index out of range");
        return -1;
      }
      body.idx.push_back(body_tri3[i]);
    }
    body.computeSmoothNormals(true);

    const float min_clear_m = std::max(0.0f, min_clearance_mm) * 0.001f;
    const float max_snap_m = std::max(0.11f, min_clear_m * 4.0f + 0.055f);
    b2m::char_core::AutoFitStats st = b2m::char_core::autoFitGarmentToBody(
        garment,
        body,
        min_clear_m,
        max_snap_m,
        stiffness,
        relax_iters,
        bust_bridge != 0);

    float* p_buf = static_cast<float*>(std::malloc(g_verts * 3 * sizeof(float)));
    float* n_buf = static_cast<float*>(std::malloc(g_verts * 3 * sizeof(float)));
    if (!p_buf || !n_buf) {
      std::free(p_buf);
      std::free(n_buf);
      throw std::bad_alloc();
    }
    for (size_t i = 0; i < g_verts; ++i) {
      p_buf[i * 3 + 0] = garment.pos[i].x;
      p_buf[i * 3 + 1] = garment.pos[i].y;
      p_buf[i * 3 + 2] = garment.pos[i].z;
      n_buf[i * 3 + 0] = garment.norm[i].x;
      n_buf[i * 3 + 1] = garment.norm[i].y;
      n_buf[i * 3 + 2] = garment.norm[i].z;
    }

    *out_pos3 = p_buf;
    *out_nrm3 = n_buf;
    if (out_min_clearance_mm) *out_min_clearance_mm = st.min_clearance_mm;
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -2;
  } catch (...) {
    set_error("Unknown exception in b2m_char_autofit_garment");
    return -3;
  }
}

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
    float** out_nrm3) {
  clear_error();
  if (!pos3 || !out_nrm3) {
    set_error("b2m_char_transfer_face_normals: pos3 or out_nrm3 pointer is NULL");
    return -1;
  }
  *out_nrm3 = nullptr;
  if (n_verts == 0) return 0;

  try {
    std::vector<b2m::char_core::Vec3> pts(n_verts);
    for (size_t i = 0; i < n_verts; ++i) {
      pts[i] = {pos3[i * 3 + 0], pos3[i * 3 + 1], pos3[i * 3 + 2]};
    }
    auto norms = b2m::char_core::computeTransferredEllipsoidNormals(
        pts,
        {cx, cy, cz},
        {rx, ry, rz},
        blend);

    float* n_buf = static_cast<float*>(std::malloc(n_verts * 3 * sizeof(float)));
    if (!n_buf) throw std::bad_alloc();
    for (size_t i = 0; i < n_verts; ++i) {
      n_buf[i * 3 + 0] = norms[i].x;
      n_buf[i * 3 + 1] = norms[i].y;
      n_buf[i * 3 + 2] = norms[i].z;
    }
    *out_nrm3 = n_buf;
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -2;
  } catch (...) {
    set_error("Unknown exception in b2m_char_transfer_face_normals");
    return -3;
  }
}

} // extern "C"
