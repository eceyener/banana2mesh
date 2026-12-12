// Exact booleans of closed triangle meshes (BSP trees) and the solid bookkeeping around them.
//
// Hard-surface work (engraving, enamel cells, piercings, cut gems) needs crisp edges, so booleans are polygon
// clipping with BSP trees (csg.js's algorithm by Evan Wallace, MIT licence below), made exact: each boolean puts its
// operands on an integer grid (2^20 steps across their common box) and keeps every polygon as planes, so clipping
// decides by exact determinant signs (exact.hpp) and never opens cracks. Only the final coordinates are rounded.
// Smooth (filleted) joins go through signed distance fields instead (sdf.hpp, MeshField).
//
// csg.js: Copyright (c) 2011 Evan Wallace (http://madebyevan.com/), under the MIT license.
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
// documentation files (the "Software"), to deal in the Software without restriction, including without
// limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the
// Software, and to permit persons to whom the Software is furnished to do so, subject to the following
// conditions: The above copyright notice and this permission notice shall be included in all copies or
// substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.
#pragma once
#include <array>
#include <vector>

#include "b2m/cad/mesh.hpp"
#include "b2m/cad/sdf.hpp"

namespace b2m::cad {

// Positions closer than this are the same vertex for welding and connectivity, metres.
constexpr double kWeldTolerance = 1e-10;

// Copy of `m` whose vertices are merged by position only (UV seams and hard edges joined); attributes of the
// first vertex at each position are kept. Index-based checks (is_closed_manifold, MeshField) then see the shape.
Mesh welded(const Mesh& m);

// True if `m`, welded by position, is a closed manifold: every edge shared by exactly two faces in opposite
// directions. Meshes with UV seams or crease splits pass if their geometry is closed.
bool is_closed_solid(const Mesh& m);

// Edges of `m`, welded by position, that break closedness: a directed edge used more than once, or without its
// opposite. Empty for a closed solid; for diagnostics and audits.
std::vector<std::array<Vec3, 2>> defect_edges(const Mesh& m);

// Splits a mesh into its connected shells (connectivity through welded positions), in order of first face.
// Each shell keeps the mesh's name and material.
std::vector<Mesh> shells(const Mesh& m);

enum class BoolOp { unite, subtract, intersect };

// Multi-method CSG selector:
// - Auto: chooses Arrangements (BVH + Fast Winding Number + local exact clipping) or ExactBsp automatically
// - ExactBsp: plane-based exact 384-bit BSP polygon clipping
// - Arrangements: BVH spatial culling + Barill et al. 2018 Fast Winding Number + local exact clipping
// - DualContour: Hermite QEF Dual Contouring over MeshField signed distance fields
// - SdfBlend: smooth fillet union/difference/intersection via smin + surface nets
enum class BoolMethod { Auto, ExactBsp, Arrangements, DualContour, SdfBlend };

// Faces of a boolean result, each with the index of the operand it came from.
struct CsgResult {
  Mesh mesh;                // positions, normals and UVs interpolated from the operands; tangents recomputed
  std::vector<int> source;  // per face of `mesh`
};

// Applies `op` left to right: ((s0 op s1) op s2) ...; a subtraction removes the union of s1, s2, ... in one cut.
// Operands are closed, outward-oriented solids; a mesh holding several shells should be passed as its shells() so
// overlapping shells stay separate solids. Cut walls of a subtraction come from the cutter, flipped; normals and UVs
// are interpolated from the input triangle each face came from. T-junctions left by clipping are repaired, so
// closed inputs give a closed result. Detail finer than the grid (a step of 2^-19 to 2^-18 of the box) is
// lost: inputs are snapped to it, and output edges shorter than four steps are collapsed, keeping a manifold.
// Deterministic for identical inputs.
CsgResult boolean(BoolOp op, const std::vector<Mesh>& operands, BoolMethod method = BoolMethod::Auto,
                  double resolution = 0.0, double blend_radius = 0.0,
                  FilletKind fillet = FilletKind::RollingBall);

}  // namespace b2m::cad
