cmake_minimum_required(VERSION 3.16)
project(banana2mesh LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(banana2mesh
    cpp/banana2mesh.cpp
)

target_include_directories(banana2mesh PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp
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
