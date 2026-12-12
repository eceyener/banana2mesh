// Inscriptions: a monoline stroke font of Roman capitals swept into solid letters.
//
// Letters are laid out in a plane (reading along +X, baseline y = 0, relief along +Z) and then carried onto their
// surface by a map: flat, bent along a circular baseline (arc), or wrapped around a cylinder about +Y (wrap; a ring's
// band, with the inner face for negative radii). Every stroke is its own closed solid, so a text works as raised
// lettering and, with incised profiles, as cutters for geo.difference.
#pragma once
#include <string>
#include <vector>

#include "b2m/cad/mesh.hpp"

namespace b2m::cad {

enum class LetterProfile { round, square, v };
enum class TextAlign { left, center, right };

struct TextStyle {
  double size = 0.01;      // cap height, metres
  double depth = 0.0005;   // relief height, or cut depth when incised, metres
  double stroke = 0.11;    // stroke width, fraction of size
  double tracking = 0.12;  // extra space between letters, fraction of size
  LetterProfile profile = LetterProfile::round;
  bool incised = false;    // cutter: reaches a quarter depth above the surface and `depth` below it
  TextAlign align = TextAlign::center;
  double arc = 0;          // != 0: baseline bent over a circle of this radius below it (< 0: above, a smile)
  double wrap = 0;         // != 0: wrapped around a cylinder about +Y of radius |wrap|; > 0 outer face, < 0 inner
};

// Characters the font has (UTF-8, space separated); lowercase letters are set in capitals.
std::string text_characters();

// Width of the laid-out text in metres (before arc or wrap). Throws std::invalid_argument naming missing characters.
double text_width(const std::string& text, const TextStyle& style);

// The solid letters as one mesh of closed, outward-facing shells (one per pen stroke); hard edges creased, UVs are
// the planar layout coordinates in metres. Throws std::invalid_argument for missing characters or bad sizes.
Mesh text_mesh(const std::string& text, const TextStyle& style, const std::string& name, const std::string& material);

}  // namespace b2m::cad
