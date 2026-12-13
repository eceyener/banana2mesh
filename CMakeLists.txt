cmake_minimum_required(VERSION 3.16)
project(banana2mesh LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 1) Standalone Surface Nets + UV Atlas reconstructor CLI
add_executable(banana2mesh
    cpp/banana2mesh.cpp
)
target_include_directories(banana2mesh PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp/third_party
)
if(MSVC)
    target_compile_options(banana2mesh PRIVATE /O2 /W3)
else()
    target_compile_options(banana2mesh PRIVATE -O3 -Wall -Wextra)
endif()
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(banana2mesh PRIVATE OpenMP::OpenMP_CXX)
endif()
set_target_properties(banana2mesh PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

# 2) Unified zero-dep C++20 Native Core shared library (CAD/CSG + Parametric Character/AutoFit + Skeletal Skinning/XPBD Physics)
file(GLOB B2M_CAD_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/cpp/core/cad/src/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/cpp/core/cad/b2m_cad_capi.cpp"
)
file(GLOB B2M_CHAR_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/cpp/core/character/b2m_char_core.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/cpp/core/character/b2m_char_capi.cpp"
)
file(GLOB B2M_PHYS_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/cpp/core/physics/b2m_physics.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/cpp/core/physics/b2m_physics_capi.cpp"
)
add_library(banana2mesh_core SHARED
    ${B2M_CAD_SOURCES}
    ${B2M_CHAR_SOURCES}
    ${B2M_PHYS_SOURCES}
)
target_compile_definitions(banana2mesh_core PRIVATE B2M_BUILD)
target_include_directories(banana2mesh_core PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp/core/cad/include
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp/core/cad
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp/core/character
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp/core/physics
)
if(MSVC)
    target_compile_options(banana2mesh_core PRIVATE /O2 /W3)
else()
    target_compile_options(banana2mesh_core PRIVATE -O2 -Wall -Wextra)
endif()
set_target_properties(banana2mesh_core PROPERTIES
    PREFIX "${CMAKE_SHARED_LIBRARY_PREFIX}"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
if(WIN32)
    set_target_properties(banana2mesh_core PROPERTIES PREFIX "")
endif()
