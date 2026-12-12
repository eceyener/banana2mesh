// Stroke font, layout and stroke sweeping for inscriptions.
#include "b2m/cad/lettering.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <stdexcept>

namespace b2m::cad {
namespace {

constexpr double kPi = 3.14159265358979323846;

using Stroke = std::vector<Vec2>;

double dot2(Vec2 a, Vec2 b) { return a.x * b.x + a.y * b.y; }
Vec2 unit2(Vec2 a) {
  double l = length(a);
  return l > 1e-300 ? a * (1 / l) : Vec2{0, 0};
}
Vec2 perp(Vec2 d) { return {-d.y, d.x}; }

struct Glyph {
  double width = 0.6;  // advance without the stroke, em
  std::vector<Stroke> strokes;
};

// Polylines and elliptical arcs in em units: cap height 1, baseline 0.
struct G {
  Glyph g;
  explicit G(double w) { g.width = w; }
  G& line(std::initializer_list<Vec2> pts) {
    g.strokes.emplace_back(pts);
    return *this;
  }
  G& to(double x, double y) {  // continue the last stroke
    g.strokes.back().push_back({x, y});
    return *this;
  }
  // Arc from a0 to a1 degrees (a1 < a0 runs clockwise); `cont` continues the last stroke.
  G& arc(double cx, double cy, double rx, double ry, double a0, double a1, bool cont = false) {
    int n = std::max(4, int(std::ceil(std::fabs(a1 - a0) / 9)));
    Stroke s;
    for (int i = 0; i <= n; ++i) {
      double a = (a0 + (a1 - a0) * i / n) * kPi / 180;
      s.push_back({cx + rx * std::cos(a), cy + ry * std::sin(a)});
    }
    if (cont && !g.strokes.empty()) {
      Stroke& last = g.strokes.back();
      size_t start = length(last.back() - s.front()) < 1e-3 ? 1 : 0;
      last.insert(last.end(), s.begin() + start, s.end());
    } else {
      g.strokes.push_back(s);
    }
    return *this;
  }
  G& dot(double x, double y) { return line({{x, y - 0.012}, {x, y + 0.012}}); }
  G& add(const Glyph& base) {
    g.strokes.insert(g.strokes.end(), base.strokes.begin(), base.strokes.end());
    return *this;
  }
  operator Glyph() const { return g; }
};

const std::map<char32_t, Glyph>& font() {
  static const std::map<char32_t, Glyph> f = [] {
    std::map<char32_t, Glyph> m;
    m[U'A'] = G(0.86).line({{0, 0}, {0.43, 1}, {0.86, 0}}).line({{0.16, 0.36}, {0.70, 0.36}});
    m[U'B'] = G(0.66).line({{0, 0}, {0, 1}})
                  .line({{0, 1}, {0.38, 1}}).arc(0.38, 0.76, 0.24, 0.24, 90, -90, true).to(0, 0.52)
                  .line({{0, 0.52}, {0.40, 0.52}}).arc(0.40, 0.26, 0.26, 0.26, 90, -90, true).to(0, 0);
    m[U'C'] = G(0.86).arc(0.5, 0.5, 0.48, 0.5, 40, 320);
    m[U'D'] = G(0.8).line({{0, 0}, {0, 1}}).line({{0, 1}, {0.3, 1}}).arc(0.3, 0.5, 0.5, 0.5, 90, -90, true).to(0, 0);
    m[U'E'] = G(0.6).line({{0.6, 1}, {0, 1}, {0, 0}, {0.6, 0}}).line({{0, 0.52}, {0.48, 0.52}});
    m[U'F'] = G(0.58).line({{0.58, 1}, {0, 1}, {0, 0}}).line({{0, 0.52}, {0.46, 0.52}});
    m[U'G'] = G(0.85).arc(0.46, 0.5, 0.44, 0.5, 40, 330).to(0.841, 0.46).to(0.55, 0.46);
    m[U'H'] = G(0.76).line({{0, 0}, {0, 1}}).line({{0.76, 0}, {0.76, 1}}).line({{0, 0.52}, {0.76, 0.52}});
    m[U'I'] = G(0.0).line({{0, 0}, {0, 1}});
    m[U'J'] = G(0.5).line({{0.5, 1}, {0.5, 0.26}}).arc(0.25, 0.26, 0.25, 0.26, 0, -180, true);
    m[U'K'] = G(0.72).line({{0, 0}, {0, 1}}).line({{0.7, 1}, {0, 0.36}}).line({{0.22, 0.56}, {0.72, 0}});
    m[U'L'] = G(0.56).line({{0, 1}, {0, 0}, {0.56, 0}});
    m[U'M'] = G(0.96).line({{0, 0}, {0.06, 1}, {0.48, 0.08}, {0.9, 1}, {0.96, 0}});
    m[U'N'] = G(0.76).line({{0, 0}, {0, 1}, {0.76, 0}, {0.76, 1}});
    m[U'O'] = G(0.96).arc(0.48, 0.5, 0.48, 0.5, 90, 450);
    m[U'P'] = G(0.64).line({{0, 0}, {0, 1}, {0.38, 1}}).arc(0.38, 0.74, 0.26, 0.26, 90, -90, true).to(0, 0.48);
    m[U'Q'] = G(0.96).add(m[U'O']).line({{0.55, 0.22}, {0.98, -0.14}});
    m[U'R'] = G(0.7).add(m[U'P']).line({{0.38, 0.48}, {0.7, 0}});
    m[U'S'] = G(0.62).arc(0.31, 0.75, 0.29, 0.25, 15, 270).arc(0.31, 0.25, 0.31, 0.25, 90, -165, true);
    m[U'T'] = G(0.76).line({{0, 1}, {0.76, 1}}).line({{0.38, 1}, {0.38, 0}});
    m[U'U'] = G(0.76).line({{0, 1}, {0, 0.32}}).arc(0.38, 0.32, 0.38, 0.32, 180, 360, true).to(0.76, 1);
    m[U'V'] = G(0.84).line({{0, 1}, {0.42, 0}, {0.84, 1}});
    m[U'W'] = G(1.16).line({{0, 1}, {0.27, 0}, {0.58, 0.85}, {0.89, 0}, {1.16, 1}});
    m[U'X'] = G(0.78).line({{0, 1}, {0.78, 0}}).line({{0, 0}, {0.78, 1}});
    m[U'Y'] = G(0.78).line({{0, 1}, {0.39, 0.5}, {0.78, 1}}).line({{0.39, 0.5}, {0.39, 0}});
    m[U'Z'] = G(0.7).line({{0, 1}, {0.7, 1}, {0, 0}, {0.7, 0}});

    m[U'0'] = G(0.62).arc(0.31, 0.5, 0.31, 0.5, 90, 450);
    m[U'1'] = G(0.26).line({{0, 0.78}, {0.26, 1}, {0.26, 0}});
    m[U'2'] = G(0.62).arc(0.3, 0.7, 0.29, 0.29, 155, -25).to(0, 0).to(0.62, 0);
    m[U'3'] = G(0.62).arc(0.3, 0.76, 0.27, 0.24, 155, -90).arc(0.3, 0.25, 0.31, 0.27, 90, -155, true);
    m[U'4'] = G(0.66).line({{0.48, 0}, {0.48, 1}, {0, 0.3}, {0.66, 0.3}});
    m[U'5'] = G(0.62).line({{0.56, 1}, {0.08, 1}, {0.04, 0.56}}).arc(0.3, 0.31, 0.3, 0.31, 125, -155, true);
    m[U'6'] = G(0.62).arc(0.32, 0.3, 0.3, 0.3, 0, 360).arc(0.6, 0.3, 0.58, 0.68, 180, 105);
    m[U'7'] = G(0.62).line({{0, 1}, {0.62, 1}, {0.22, 0}});
    m[U'8'] = G(0.62).arc(0.31, 0.76, 0.25, 0.24, -90, 270).arc(0.31, 0.27, 0.31, 0.27, 90, 450);
    m[U'9'] = G(0.62).arc(0.3, 0.7, 0.3, 0.3, 0, 360).arc(0.02, 0.7, 0.58, 0.68, 0, -75);

    m[U'.'] = G(0.0).dot(0, 0.03);
    m[U','] = G(0.06).line({{0.06, 0.06}, {0, -0.14}});
    m[U'·'] = G(0.0).dot(0, 0.46);  // interpunct, the word divider of Roman inscriptions
    m[U':'] = G(0.0).dot(0, 0.03).dot(0, 0.6);
    m[U';'] = G(0.06).dot(0.06, 0.6).line({{0.06, 0.06}, {0, -0.14}});
    m[U'-'] = G(0.36).line({{0, 0.45}, {0.36, 0.45}});
    m[U'!'] = G(0.0).line({{0, 1}, {0, 0.3}}).dot(0, 0.03);
    m[U'?'] = G(0.56).arc(0.28, 0.74, 0.28, 0.26, 160, -60).to(0.28, 0.3).dot(0.28, 0.03);
    m[U'\''] = G(0.0).line({{0, 1}, {0, 0.78}});
    m[U'"'] = G(0.16).line({{0, 1}, {0, 0.78}}).line({{0.16, 1}, {0.16, 0.78}});
    m[U'/'] = G(0.5).line({{0, -0.05}, {0.5, 1.05}});
    m[U'('] = G(0.18).arc(0.35, 0.5, 0.35, 0.6, 120, 240);
    m[U')'] = G(0.18).arc(-0.17, 0.5, 0.35, 0.6, 60, -60);
    m[U'+'] = G(0.5).line({{0, 0.45}, {0.5, 0.45}}).line({{0.25, 0.2}, {0.25, 0.7}});
    m[U'='] = G(0.5).line({{0, 0.33}, {0.5, 0.33}}).line({{0, 0.57}, {0.5, 0.57}});
    m[U'†'] = G(0.5).line({{0.25, -0.1}, {0.25, 1.05}}).line({{0, 0.72}, {0.5, 0.72}});  // dagger, cross

    // Turkish capitals
    m[U'Ç'] = G(0.86).add(m[U'C']).line({{0.5, -0.01}, {0.52, -0.09}, {0.44, -0.2}});  // C cedilla
    m[U'Ğ'] = G(0.85).add(m[U'G']).arc(0.45, 1.28, 0.17, 0.12, 180, 360);             // G breve
    m[U'İ'] = G(0.0).add(m[U'I']).dot(0, 1.2);                                         // dotted I
    m[U'Ö'] = G(0.96).add(m[U'O']).dot(0.3, 1.18).dot(0.66, 1.18);                     // O diaeresis
    m[U'Ş'] = G(0.62).add(m[U'S']).line({{0.31, -0.01}, {0.33, -0.09}, {0.25, -0.2}});  // S cedilla
    m[U'Ü'] = G(0.76).add(m[U'U']).dot(0.22, 1.18).dot(0.54, 1.18);                    // U diaeresis
    return m;
  }();
  return f;
}

std::vector<char32_t> decode_utf8(const std::string& s) {
  std::vector<char32_t> out;
  for (size_t i = 0; i < s.size();) {
    unsigned char c = (unsigned char)s[i];
    char32_t cp;
    int n;
    if (c < 0x80) cp = c, n = 1;
    else if ((c >> 5) == 0x6) cp = c & 0x1F, n = 2;
    else if ((c >> 4) == 0xE) cp = c & 0x0F, n = 3;
    else if ((c >> 3) == 0x1E) cp = c & 0x07, n = 4;
    else {
      ++i;
      continue;
    }
    for (int k = 1; k < n && i + k < s.size(); ++k) cp = (cp << 6) | ((unsigned char)s[i + k] & 0x3F);
    out.push_back(cp);
    i += n;
  }
  return out;
}

std::string encode_utf8(char32_t c) {
  std::string s;
  if (c < 0x80) {
    s += char(c);
  } else if (c < 0x800) {
    s += char(0xC0 | (c >> 6)), s += char(0x80 | (c & 0x3F));
  } else if (c < 0x10000) {
    s += char(0xE0 | (c >> 12)), s += char(0x80 | ((c >> 6) & 0x3F)), s += char(0x80 | (c & 0x3F));
  } else {
    s += char(0xF0 | (c >> 18)), s += char(0x80 | ((c >> 12) & 0x3F)), s += char(0x80 | ((c >> 6) & 0x3F));
    s += char(0x80 | (c & 0x3F));
  }
  return s;
}

// Lowercase is set in capitals (language-neutral: i becomes I; write the dotted capital for Turkish i).
char32_t capital(char32_t c) {
  if (c >= U'a' && c <= U'z') return c - U'a' + U'A';
  switch (c) {
    case U'ç': return U'Ç';
    case U'ğ': return U'Ğ';
    case U'ı': return U'I';
    case U'ö': return U'Ö';
    case U'ş': return U'Ş';
    case U'ü': return U'Ü';
    default: return c;
  }
}

// Strokes laid out in em units (x along the line from 0, cap height 1) and the advance width.
std::vector<Stroke> layout_em(const std::string& text, const TextStyle& st, double& width_em) {
  const auto& f = font();
  const double stroke = std::max(0.01, st.stroke);
  std::vector<Stroke> strokes;
  double x = 0;
  std::string missing;
  for (char32_t raw : decode_utf8(text)) {
    char32_t c = capital(raw);
    if (c == U' ') {
      x += 0.45 + st.tracking;
      continue;
    }
    auto it = f.find(c);
    if (it == f.end()) {
      missing += (missing.empty() ? "'" : ", '") + encode_utf8(raw) + "'";
      continue;
    }
    for (const Stroke& s : it->second.strokes) {
      Stroke moved;
      for (Vec2 q : s) moved.push_back({q.x + x + stroke / 2, q.y});
      strokes.push_back(moved);
    }
    x += it->second.width + stroke + st.tracking;
  }
  if (!missing.empty()) throw std::invalid_argument("the lettering font has no " + missing + "; it has: " + text_characters());
  width_em = std::max(0.0, x - st.tracking);
  return strokes;
}

// Cross-section as (lateral offset in stroke widths, height in depths), convex.
std::vector<Vec2> profile_shape(LetterProfile p, bool incised) {
  std::vector<Vec2> s;
  const double above = 0.25;  // cutters reach above the surface so the cut is clean
  if (!incised) {
    switch (p) {
      case LetterProfile::square: s = {{-0.5, -0.05}, {0.5, -0.05}, {0.5, 1}, {-0.5, 1}}; break;
      case LetterProfile::v: s = {{-0.5, -0.05}, {0.5, -0.05}, {0, 1}}; break;
      case LetterProfile::round:
        s = {{-0.5, -0.05}, {0.5, -0.05}};
        for (int k = 1; k <= 6; ++k) s.push_back({0.5 * std::cos(kPi * k / 6), std::sin(kPi * k / 6)});
        break;
    }
  } else {
    switch (p) {
      case LetterProfile::square: s = {{-0.5, -1}, {0.5, -1}, {0.5, above}, {-0.5, above}}; break;
      case LetterProfile::v: s = {{0, -1}, {0.5 * (1 + above), above}, {-0.5 * (1 + above), above}}; break;
      case LetterProfile::round:
        for (int k = 0; k <= 6; ++k) s.push_back({0.5 * std::cos(kPi + kPi * k / 6), std::sin(kPi + kPi * k / 6)});
        s.push_back({0.5, above}), s.push_back({-0.5, above});
        break;
    }
  }
  return s;
}

using Map = std::function<Vec3(Vec3)>;  // planar layout (x, y, height) -> world

// Sweeps the section along a planar polyline (mitred joints) into one closed solid appended to `m`.
void sweep_stroke(Mesh& m, Stroke pts, double width, double depth, const std::vector<Vec2>& prof, const Map& map) {
  Stroke clean;
  for (Vec2 p : pts)
    if (clean.empty() || length(p - clean.back()) > width * 0.02) clean.push_back(p);
  if (clean.size() < 2) clean = {pts.front() - Vec2{0, width * 0.3}, pts.front() + Vec2{0, width * 0.3}};  // a dot
  const bool closed = clean.size() > 3 && length(clean.front() - clean.back()) < width * 0.25;
  if (closed) clean.pop_back();
  const size_t n = clean.size(), k = prof.size();
  auto dir = [&](size_t i, size_t j) { return unit2(clean[j] - clean[i]); };
  if (!closed) {
    // Stretch open ends so strokes that meet overlap instead of leaving a gap. Starts and ends stretch by different
    // amounts: two strokes running back to back along one line (the bar of B) would otherwise put their caps on the
    // very same vertices, and welding would fuse two solids into one non-manifold shell.
    Vec2 d0 = dir(0, 1), d1 = dir(n - 2, n - 1);
    clean.front() = clean.front() - d0 * (width * 0.25);
    clean.back() = clean.back() + d1 * (width * 0.3);
  }
  Mesh s;
  for (size_t i = 0; i < n; ++i) {
    Vec2 din, dout;
    if (closed) din = dir((i + n - 1) % n, i), dout = dir(i, (i + 1) % n);
    else din = i > 0 ? dir(i - 1, i) : dir(0, 1), dout = i + 1 < n ? dir(i, i + 1) : dir(n - 2, n - 1);
    Vec2 t = unit2(din + dout);
    if (length(t) < 1e-6) t = dout;
    Vec2 nrm = perp(t);
    double miter = 1 / std::max(0.4, dot2(nrm, perp(dout)));
    for (Vec2 q : prof) {
      Vec2 xy = clean[i] + nrm * (q.x * width * miter);
      s.V.push_back(map({xy.x, xy.y, q.y * depth}));
      s.UV.push_back(xy);
    }
  }
  auto at = [&](size_t i, size_t e) { return uint32_t(i * k + e); };
  const size_t segs = closed ? n : n - 1;
  for (size_t i = 0; i < segs; ++i) {
    size_t j = (i + 1) % n;
    for (size_t e = 0; e < k; ++e) {
      size_t f = (e + 1) % k;
      s.F.push_back({at(i, e), at(i, f), at(j, f)}), s.F.push_back({at(i, e), at(j, f), at(j, e)});
    }
  }
  if (!closed) {  // caps traverse the section against the side walls, so every edge pairs up
    for (size_t e = 1; e + 1 < k; ++e) s.F.push_back({at(0, 0), at(0, e + 1), at(0, e)});
    for (size_t e = 1; e + 1 < k; ++e) s.F.push_back({at(n - 1, 0), at(n - 1, e), at(n - 1, e + 1)});
  }
  if (signed_volume(s) < 0)
    for (Tri& f : s.F) std::swap(f[1], f[2]);
  const uint32_t base = uint32_t(m.V.size());
  m.V.insert(m.V.end(), s.V.begin(), s.V.end());
  m.UV.insert(m.UV.end(), s.UV.begin(), s.UV.end());
  for (const Tri& f : s.F) m.F.push_back({f[0] + base, f[1] + base, f[2] + base});
}

}  // namespace

std::string text_characters() {
  std::string s = "space";
  for (const auto& kv : font()) s += " " + encode_utf8(kv.first);
  return s + " (lowercase is set in capitals)";
}

double text_width(const std::string& text, const TextStyle& style) {
  double w = 0;
  layout_em(text, style, w);
  return w * style.size;
}

Mesh text_mesh(const std::string& text, const TextStyle& st, const std::string& name, const std::string& material) {
  if (!(st.size > 0) || !(st.depth > 0) || !(st.stroke > 0)) throw std::invalid_argument("text size, depth and stroke must be positive");
  if (st.arc != 0 && st.wrap != 0) throw std::invalid_argument("text: give arc or wrap, not both");
  double width_em = 0;
  std::vector<Stroke> strokes = layout_em(text, st, width_em);
  const double size = st.size, width = std::max(0.01, st.stroke) * size;
  const double shift = st.align == TextAlign::left ? 0 : st.align == TextAlign::right ? -width_em : -width_em / 2;
  if (st.wrap != 0 && width_em * size >= 2 * kPi * std::fabs(st.wrap) * 0.98)
    throw std::invalid_argument("text: the line is longer than the circumference it wraps around");

  Map map = [](Vec3 p) { return p; };
  if (st.arc != 0) {
    const double r = st.arc;
    map = [r](Vec3 p) {
      double th = p.x / r, d = r + p.y;
      return Vec3{d * std::sin(th), -r + d * std::cos(th), p.z};
    };
  } else if (st.wrap > 0) {
    const double r = st.wrap;  // read from outside: +x runs towards +X at the front (+Z)
    map = [r](Vec3 p) {
      double th = p.x / r, rr = r + p.z;
      return Vec3{rr * std::sin(th), p.y, rr * std::cos(th)};
    };
  } else if (st.wrap < 0) {
    const double r = -st.wrap;  // read from the axis: the surface faces inwards, +x runs towards -X at +Z
    map = [r](Vec3 p) {
      double th = -p.x / r, rr = r - p.z;
      return Vec3{rr * std::sin(th), p.y, rr * std::cos(th)};
    };
  }
  const bool bent = st.arc != 0 || st.wrap != 0;

  Mesh m;
  m.name = name, m.material = material;
  const std::vector<Vec2> prof = profile_shape(st.profile, st.incised);
  for (const Stroke& s : strokes) {
    Stroke local;
    for (size_t i = 0; i < s.size(); ++i) {
      Vec2 q{(s[i].x + shift) * size, s[i].y * size};
      if (bent && i > 0) {  // long straight runs are resampled so they follow the bend
        Vec2 a{(s[i - 1].x + shift) * size, s[i - 1].y * size};
        int extra = int(length(q - a) / (size * 0.08));
        for (int e = 1; e <= extra; ++e) local.push_back(a + (q - a) * (double(e) / (extra + 1)));
      }
      local.push_back(q);
    }
    // The pen lifts at turns sharper than 60 degrees (the apex of A, V, M; the corners of E and 5): a mitred
    // sweep round such a corner folds the solid through itself, while overlapping strokes stay clean.
    std::vector<Stroke> pieces(1);
    for (size_t i = 0; i < local.size(); ++i) {
      pieces.back().push_back(local[i]);
      if (i > 0 && i + 1 < local.size()) {
        Vec2 din = unit2(local[i] - local[i - 1]), dout = unit2(local[i + 1] - local[i]);
        if (length(din) > 0.5 && length(dout) > 0.5 && dot2(din, dout) < 0.5) pieces.push_back({local[i]});
      }
    }
    for (const Stroke& piece : pieces) sweep_stroke(m, piece, width, st.depth, prof, map);
  }
  crease(m, 35 * kPi / 180);
  return m;
}

}  // namespace b2m::cad
