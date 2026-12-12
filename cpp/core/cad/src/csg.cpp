// Exact plane-based BSP booleans (csg.js's tree algorithm, Evan Wallace, MIT, licence text in csg.hpp; polygons
// as planes after Bernstein and Fussell 2009), welding and shells.
#define _CRT_SECURE_NO_WARNINGS  // std::getenv, read-only
#include "b2m/cad/csg.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "b2m/cad/arrangements.hpp"
#include "b2m/cad/dual_contour.hpp"
#include "b2m/cad/exact.hpp"
#include "b2m/cad/mesh_field.hpp"
#include "b2m/cad/sdf.hpp"

namespace b2m::cad {
namespace {

using exact::Plane;

// ---------------------------------------------------------------- guard and trace

// BSP clipping can fragment badly on unlucky inputs (O(n^2) pieces in the worst case). One boolean may create at
// most kBudgetPerPolygon pieces per input polygon plus kBudgetBase; past that it stops with an error instead of
// exhausting memory (each piece costs a few hundred bytes).
constexpr size_t kBudgetPerPolygon = 64, kBudgetBase = 200000;

struct Guard {
  size_t created = 0, limit = 0, input = 0;
};
thread_local Guard* g_guard = nullptr;

// Installs a budget for the current thread's boolean; nested scopes restore the outer one.
struct GuardScope {
  Guard g;
  Guard* prev;
  explicit GuardScope(size_t input) : prev(g_guard) {
    g.input = input, g.limit = kBudgetPerPolygon * input + kBudgetBase;
    g_guard = &g;
  }
  ~GuardScope() { g_guard = prev; }
  GuardScope(const GuardScope&) = delete;
};

void spend(size_t pieces, const char* stage) {
  if (!g_guard || (g_guard->created += pieces) <= g_guard->limit) return;
  throw std::runtime_error("boolean: " + std::string(stage) + " created more than " + std::to_string(g_guard->limit) +
                           " polygon pieces from " + std::to_string(g_guard->input) +
                           " input faces; the operands fragment too much (try coarser or simpler cutters)");
}

// B2M_CAD_CSG_TRACE=1 prints every stage with sizes and times to stderr.
bool tracing() {
  static const bool on = [] {
    const char* v = std::getenv("B2M_CAD_CSG_TRACE");
    return v && *v && *v != '0';
  }();
  return on;
}

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

template <class... A>
void trace(const char* fmt, A... args) {
  if (!tracing()) return;
  std::fputs("[csg] ", stderr);
  std::fprintf(stderr, fmt, args...);
  std::fputc('\n', stderr);
}

// ---------------------------------------------------------------- welding

using Key = std::array<int64_t, 3>;

struct KeyHash {
  size_t operator()(const Key& k) const {
    uint64_t h = 1469598103934665603ULL;
    for (int64_t x : k) h = (h ^ uint64_t(x)) * 1099511628211ULL;
    return size_t(h);
  }
};

Key weld_key(Vec3 p) {
  return {std::llround(p.x / kWeldTolerance), std::llround(p.y / kWeldTolerance), std::llround(p.z / kWeldTolerance)};
}

// Index of each vertex's welded position (first vertex at a position wins).
std::vector<uint32_t> weld_map(const Mesh& m, std::vector<uint32_t>* first = nullptr) {
  std::unordered_map<Key, uint32_t, KeyHash> index;
  std::vector<uint32_t> map(m.V.size());
  for (size_t i = 0; i < m.V.size(); ++i) {
    auto [it, fresh] = index.emplace(weld_key(m.V[i]), uint32_t(index.size()));
    if (fresh && first) first->push_back(uint32_t(i));
    map[i] = it->second;
  }
  return map;
}

// ---------------------------------------------------------------- quantization

// Coordinates of one boolean, mapped onto integers with |q| <= 2^19 over the operands' common box: the bound under
// which every plane keeps the coefficient limits of exact.hpp. The step is a power of two between half_extent / 2^19
// and twice that (about 20 to 40 nm on a ring, 2 to 4 um on a 2 m shield), and the centre lies on the grid, so
// dyadic coordinates such as 0.5 or 0.125 stay exact.
constexpr double kGridHalf = 524287;  // 2^19 - 1

struct Grid {
  Vec3 center;
  double scale = 1;  // grid units per metre
  double half = 0;   // half extent of the box, metres
};

using IP = std::array<int64_t, 3>;

IP quantize(const Grid& g, Vec3 p) {
  Vec3 q = (p - g.center) * g.scale;
  return {std::llround(q.x), std::llround(q.y), std::llround(q.z)};
}

Vec3 dequantize(const Grid& g, Vec3 q) { return g.center + q / g.scale; }

IP sub(const IP& a, const IP& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
IP cross(const IP& a, const IP& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
int64_t dot(const IP& a, const IP& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

Plane plane(const IP& n, const IP& p) { return {n[0], n[1], n[2], -dot(n, p)}; }

// ---------------------------------------------------------------- plane-based polygons

// Convex polygon on its supporting plane s, bounded by edge planes (inside on their negative side); vertex k is
// where s, e[k - 1] and e[k] meet, so edge k runs along e[k] from vertex k to vertex k + 1. Pieces remember the
// input triangle they came from (attributes are interpolated from it at the end) and a box that holds them.
struct EPoly {
  Plane s;
  std::vector<Plane> e;
  int src = 0;        // operand
  uint32_t face = 0;  // face of that operand
  bool flipped = false;
  Bounds box;  // grid units; conservative (inherited from the input triangle)
};

void flip(EPoly& p) {
  p.s = exact::negated(p.s);
  std::reverse(p.e.begin(), p.e.end());
  p.flipped = !p.flipped;
}

enum { kCoplanar = 0, kFront = 1, kBack = 2, kSpanning = 3 };

Bounds box_union(Bounds a, const Bounds& b) {
  a.lo = {std::min(a.lo.x, b.lo.x), std::min(a.lo.y, b.lo.y), std::min(a.lo.z, b.lo.z)};
  a.hi = {std::max(a.hi.x, b.hi.x), std::max(a.hi.y, b.hi.y), std::max(a.hi.z, b.hi.z)};
  return a;
}

Bounds box_intersection(Bounds a, const Bounds& b) {
  a.lo = {std::max(a.lo.x, b.lo.x), std::max(a.lo.y, b.lo.y), std::max(a.lo.z, b.lo.z)};
  a.hi = {std::min(a.hi.x, b.hi.x), std::min(a.hi.y, b.hi.y), std::min(a.hi.z, b.hi.z)};
  return a;
}

bool overlap(const Bounds& a, const Bounds& b, double margin) {
  return a.lo.x <= b.hi.x + margin && b.lo.x <= a.hi.x + margin && a.lo.y <= b.hi.y + margin && b.lo.y <= a.hi.y + margin &&
         a.lo.z <= b.hi.z + margin && b.lo.z <= a.hi.z + margin;
}

// ---------------------------------------------------------------- double filters

// Bound on the relative error of the double evaluations below (sums of a few products of int64 entries, the larger
// of which round on conversion): the true bound is near 1e-15. Whatever these filters cannot settle goes to exact.
constexpr double kGamma = 1e-13;

double det3(const double m[3][3], double& perm) {
  const double t[6] = {m[0][0] * m[1][1] * m[2][2], m[0][1] * m[1][2] * m[2][0], m[0][2] * m[1][0] * m[2][1],
                       m[0][2] * m[1][1] * m[2][0], m[0][0] * m[1][2] * m[2][1], m[0][1] * m[1][0] * m[2][2]};
  perm = 0;
  for (double x : t) perm += std::fabs(x);
  return t[0] + t[1] + t[2] - t[3] - t[4] - t[5];
}

// The meeting point of three planes in double, with a radius that surely holds the exact point (grid units); `ok`
// is false when the planes are too close to parallel for a useful bound.
struct Approx {
  Vec3 p;
  double r = 0;
  bool ok = false;
};

Approx approx_point(const Plane& p, const Plane& q, const Plane& r) {
  const Plane* rows[3] = {&p, &q, &r};
  double a[3][3], e[3];
  for (int i = 0; i < 3; ++i)
    a[i][0] = double(rows[i]->a), a[i][1] = double(rows[i]->b), a[i][2] = double(rows[i]->c), e[i] = -double(rows[i]->d);
  double perm_d;
  const double d = det3(a, perm_d), err_d = kGamma * perm_d;
  Approx out;
  if (!(std::fabs(d) > 2 * err_d)) return out;
  double x[3], err = 0;
  for (int col = 0; col < 3; ++col) {
    double t[3][3], perm_n;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) t[i][j] = j == col ? e[i] : a[i][j];
    x[col] = det3(t, perm_n) / d;
    err = std::max(err, (kGamma * perm_n + std::fabs(x[col]) * err_d) / (std::fabs(d) - err_d) + std::fabs(x[col]) * 1e-15);
  }
  out.p = {x[0], x[1], x[2]}, out.r = err + 1e-9, out.ok = true;
  return out;
}

// Sign of h over a whole box when it is certain (+1 all positive, -1 all negative), else 0.
int box_side(const Bounds& box, const Plane& h) {
  const double n[3] = {double(h.a), double(h.b), double(h.c)}, lo[3] = {box.lo.x, box.lo.y, box.lo.z},
               hi[3] = {box.hi.x, box.hi.y, box.hi.z};
  double fmin = double(h.d), fmax = fmin, mag = std::fabs(fmin);
  for (int i = 0; i < 3; ++i) {
    fmin += n[i] >= 0 ? n[i] * lo[i] : n[i] * hi[i];
    fmax += n[i] >= 0 ? n[i] * hi[i] : n[i] * lo[i];
    mag += std::fabs(n[i]) * std::max(std::fabs(lo[i]), std::fabs(hi[i]));
  }
  const double err = kGamma * mag;
  return fmin > err ? 1 : fmax < -err ? -1 : 0;
}

// Side of an approximate point, when the radius and rounding leave no doubt, else 0.
int approx_side(const Approx& a, const Plane& h) {
  const double n[3] = {double(h.a), double(h.b), double(h.c)};
  const double f = n[0] * a.p.x + n[1] * a.p.y + n[2] * a.p.z + double(h.d);
  const double err = kGamma * (std::fabs(n[0] * a.p.x) + std::fabs(n[1] * a.p.y) + std::fabs(n[2] * a.p.z) + std::fabs(double(h.d))) +
                     (std::fabs(n[0]) + std::fabs(n[1]) + std::fabs(n[2])) * a.r;
  return f > err ? 1 : f < -err ? -1 : 0;
}

// A box around a polygon from its approximate vertices, within the box it was cut from.
Bounds tight_box(const Plane& s, const std::vector<Plane>& e, const Bounds& parent) {
  Bounds b;
  const size_t n = e.size();
  for (size_t k = 0; k < n; ++k) {
    Approx a = approx_point(s, e[(k + n - 1) % n], e[k]);
    if (!a.ok) return parent;
    b.lo = {std::min(b.lo.x, a.p.x - a.r), std::min(b.lo.y, a.p.y - a.r), std::min(b.lo.z, a.p.z - a.r)};
    b.hi = {std::max(b.hi.x, a.p.x + a.r), std::max(b.hi.y, a.p.y + a.r), std::max(b.hi.z, a.p.z + a.r)};
  }
  return box_intersection(b, parent);
}

// Splits `poly` by h: coplanar pieces go to cf or cb by facing, the others to f and b. Exact: the sides of the
// implicit vertices are signs of determinants, and pieces are new lists of planes, never new coordinates.
void split(const Plane& h, EPoly&& poly, std::vector<EPoly>& cf, std::vector<EPoly>& cb, std::vector<EPoly>& f,
           std::vector<EPoly>& b) {
  // Most polygons lie wholly on one side: their box tells without looking at a vertex.
  if (int bs = box_side(poly.box, h)) {
    (bs > 0 ? f : b).push_back(std::move(poly));
    return;
  }
  const size_t n = poly.e.size();
  thread_local std::vector<int> sd;
  sd.resize(n);
  int type = 0;
  for (size_t k = 0; k < n; ++k) {
    sd[k] = exact::side(poly.s, poly.e[(k + n - 1) % n], poly.e[k], h);
    type |= sd[k] > 0 ? kFront : sd[k] < 0 ? kBack : kCoplanar;
  }
  switch (type) {
    case kCoplanar: (exact::sign_dot(h, poly.s) > 0 ? cf : cb).push_back(std::move(poly)); return;
    case kFront: f.push_back(std::move(poly)); return;
    case kBack: b.push_back(std::move(poly)); return;
    default: break;
  }
  // Edge k runs from vertex k to vertex k + 1. On a convex polygon the boundary enters a side once (an edge from a
  // vertex not on that side to one on it) and leaves it once; the piece is the run of edges from entering to
  // leaving, closed by h itself (oriented so the piece lies on its negative side).
  auto piece = [&](int sign, const Plane& closing) {
    size_t k = 0;
    while (!(sd[k] * sign <= 0 && sd[(k + 1) % n] * sign > 0)) ++k;  // exists: the polygon spans h
    EPoly q;
    q.s = poly.s, q.src = poly.src, q.face = poly.face, q.flipped = poly.flipped, q.box = poly.box;
    for (size_t i = 0; i < n; ++i, k = (k + 1) % n) {
      q.e.push_back(poly.e[k]);
      if (sd[(k + 1) % n] * sign <= 0) break;  // the leaving edge
    }
    q.e.push_back(closing);
    q.box = tight_box(q.s, q.e, poly.box);
    return q;
  };
  spend(2, "clipping");
  f.push_back(piece(+1, exact::negated(h)));
  b.push_back(piece(-1, h));
}

// How a polygon lies relative to h, without splitting it.
int classify(const Plane& h, const EPoly& poly) {
  if (int bs = box_side(poly.box, h)) return bs > 0 ? kFront : kBack;
  const size_t n = poly.e.size();
  int type = 0;
  for (size_t k = 0; k < n && type != kSpanning; ++k) {
    int s = exact::side(poly.s, poly.e[(k + n - 1) % n], poly.e[k], h);
    type |= s > 0 ? kFront : s < 0 ? kBack : kCoplanar;
  }
  return type;
}

struct Node {
  bool has = false;
  Plane h;
  Bounds sub;  // holds every polygon in this subtree
  uint32_t dfs_begin = 0, dfs_end = 0;
  std::vector<EPoly> polys;
  std::unique_ptr<Node> front, back;

  Node() = default;
  Node(const Node&) = delete;
  // A convex solid with k faces gives a tree of depth k: free it without recursion.
  ~Node() {
    std::vector<std::unique_ptr<Node>> st;
    if (front) st.push_back(std::move(front));
    if (back) st.push_back(std::move(back));
    while (!st.empty()) {
      std::unique_ptr<Node> x = std::move(st.back());
      st.pop_back();
      if (x->front) st.push_back(std::move(x->front));
      if (x->back) st.push_back(std::move(x->back));
    }
  }
};

// A BSP tree of a closed solid, with the box of that solid and a flat DFS bounding-box index for O(1)/bucketed
// subtree overlap queries.
struct Tree {
  Node root;
  Bounds box;
  std::vector<Bounds> dfs_boxes;
  std::vector<Bounds> bucket_boxes;
  bool inverted = false;
};

// Index of the splitting polygon for a new node: of a few candidates, the one that splits the fewest polygons of a
// sample (then the most even), which keeps trees of non-convex solids small. Deterministic.
size_t choose_splitter(const std::vector<EPoly>& list) {
  const size_t n = list.size();
  if (n <= 8) return 0;
  const size_t candidates[3] = {0, n / 3, 2 * n / 3};
  const size_t samples = std::min<size_t>(n, 16), stride = n / samples;
  size_t best = 0;
  long best_score = -1;
  for (size_t c : candidates) {
    long spanning = 0, front = 0, back = 0;
    for (size_t s = 0; s < samples; ++s) {
      int t = classify(list[c].s, list[s * stride]);
      spanning += t == kSpanning, front += t == kFront, back += t == kBack;
    }
    long score = spanning * 4 + std::labs(front - back);
    if (best_score < 0 || score < best_score) best = c, best_score = score;
  }
  return best;
}

// Sorts `list` by h in place: pieces behind h stay in `list`, the others go to f (front), cf and cb (coplanar, by
// facing). On a convex solid nearly every polygon lies behind every other's plane, so the long chain of nodes costs a
// cheap box test per polygon and level, and no moves.
void partition(const Plane& h, std::vector<EPoly>& list, std::vector<EPoly>& cf, std::vector<EPoly>& cb, std::vector<EPoly>& f) {
  std::vector<EPoly> extra;  // back pieces of split polygons
  size_t w = 0;
  for (size_t i = 0; i < list.size(); ++i) {
    if (box_side(list[i].box, h) < 0) {
      if (w != i) list[w] = std::move(list[i]);
      ++w;
      continue;
    }
    split(h, std::move(list[i]), cf, cb, f, extra);
  }
  list.resize(w);
  std::move(extra.begin(), extra.end(), std::back_inserter(list));
}

void index_tree(Tree& t) {
  t.dfs_boxes.clear();
  t.bucket_boxes.clear();
  if (!t.root.has) return;

  // Iterative post-order traversal to populate dfs_begin, dfs_end, and sub in O(N) time.
  struct FrameItem {
    Node* node;
    bool children_pushed;
  };
  std::vector<FrameItem> st;
  st.push_back({&t.root, false});
  while (!st.empty()) {
    FrameItem& top = st.back();
    Node* n = top.node;
    if (!top.children_pushed) {
      top.children_pushed = true;
      n->dfs_begin = uint32_t(t.dfs_boxes.size());
      for (const EPoly& p : n->polys) t.dfs_boxes.push_back(p.box);
      if (n->back) st.push_back({n->back.get(), false});
      if (n->front) st.push_back({n->front.get(), false});
    } else {
      n->dfs_end = uint32_t(t.dfs_boxes.size());
      Bounds b;
      for (const EPoly& p : n->polys) b = box_union(b, p.box);
      if (n->front) b = box_union(b, n->front->sub);
      if (n->back) b = box_union(b, n->back->sub);
      n->sub = b;
      st.pop_back();
    }
  }
  t.box = t.root.sub;
  const size_t n_buckets = (t.dfs_boxes.size() + 15) >> 4;
  t.bucket_boxes.resize(n_buckets);
  for (size_t i = 0; i < t.dfs_boxes.size(); ++i) {
    t.bucket_boxes[i >> 4] = box_union(t.bucket_boxes[i >> 4], t.dfs_boxes[i]);
  }
}

bool overlaps_subtree(const Tree& tree, const Node* node, const Bounds& box) {
  if (!overlap(box, node->sub, 1)) return false;
  const uint32_t begin = node->dfs_begin, end = node->dfs_end;
  if (end <= begin) return false;
  if (end - begin <= 16) {
    for (uint32_t i = begin; i < end; ++i)
      if (overlap(box, tree.dfs_boxes[i], 1)) return true;
    return false;
  }
  const uint32_t b_first = begin >> 4, b_last = (end - 1) >> 4;
  for (uint32_t b = b_first; b <= b_last; ++b) {
    if (!overlap(box, tree.bucket_boxes[b], 1)) continue;
    const uint32_t i0 = std::max(begin, b << 4);
    const uint32_t i1 = std::min(end, (b + 1) << 4);
    for (uint32_t i = i0; i < i1; ++i)
      if (overlap(box, tree.dfs_boxes[i], 1)) return true;
  }
  return false;
}

void build(Node* root, std::vector<EPoly> polys) {
  std::vector<std::pair<Node*, std::vector<EPoly>>> st;
  st.emplace_back(root, std::move(polys));
  while (!st.empty()) {
    Node* node = st.back().first;
    std::vector<EPoly> list = std::move(st.back().second);
    st.pop_back();
    if (list.empty()) continue;
    for (const EPoly& p : list) node->sub = box_union(node->sub, p.box);
    if (!node->has) {
      // The splitting polygon lies on its node's plane by definition: it is placed, not classified.
      std::swap(list[choose_splitter(list)], list.back());
      node->h = list.back().s, node->has = true;
      node->polys.push_back(std::move(list.back()));
      list.pop_back();
    }
    std::vector<EPoly> f;
    partition(node->h, list, node->polys, node->polys, f);
    if (!f.empty()) {
      if (!node->front) node->front = std::make_unique<Node>();
      st.emplace_back(node->front.get(), std::move(f));
    }
    if (!list.empty()) {
      if (!node->back) node->back = std::make_unique<Node>();
      st.emplace_back(node->back.get(), std::move(list));
    }
  }
}

void make_tree(Tree& t, std::vector<EPoly> polys) {
  for (const EPoly& p : polys) t.box = box_union(t.box, p.box);
  build(&t.root, std::move(polys));
}

// Walks one vertex of p down from `node` to a leaf: true for an empty front side (outside the solid). A vertex on a
// plane may go either way, since no surface passes there.
bool located_outside(const EPoly& p, const Node* node) {
  const size_t n = p.e.size();
  const Approx a = approx_point(p.s, p.e[n - 1], p.e[0]);
  for (;;) {
    int sd = a.ok ? approx_side(a, node->h) : 0;
    if (sd == 0) sd = exact::side(p.s, p.e[n - 1], p.e[0], node->h);
    const Node* next = sd >= 0 ? node->front.get() : node->back.get();
    if (!next) return sd >= 0;
    node = next;
  }
}

// The parts of `polys` outside the solid the tree bounds.
std::vector<EPoly> clip_polygons(const Tree& tree, std::vector<EPoly> polys) {
  std::vector<EPoly> out, in;
  for (EPoly& p : polys) {
    if (overlap(p.box, tree.box, 1)) in.push_back(std::move(p));
    else if (!tree.inverted) out.push_back(std::move(p));  // outside the solid's box: outside the solid
  }                                                         // (inverted: inside the complement, dropped)
  if (!tree.root.has) {
    for (EPoly& p : in) out.push_back(std::move(p));
    return out;
  }
  std::vector<std::pair<const Node*, std::vector<EPoly>>> st;
  st.emplace_back(&tree.root, std::move(in));
  while (!st.empty()) {
    const Node* node = st.back().first;
    std::vector<EPoly> list = std::move(st.back().second);
    st.pop_back();
    // Clear of every surface polygon below this node, a piece lies in one region of the cell, inside or outside
    // throughout, so one of its points decides for all of it, without splitting (planes reach far beyond the
    // polygons on them, and splitting by them is what makes long faces crumble).
    size_t w = 0;
    for (size_t i = 0; i < list.size(); ++i) {
      if (overlap(list[i].box, node->sub, 1)) {
        if (w != i) list[w] = std::move(list[i]);
        ++w;
      } else if (located_outside(list[i], node)) {
        out.push_back(std::move(list[i]));
      }
    }
    list.resize(w);
    if (list.empty()) continue;
    std::vector<EPoly> f, cb;
    partition(node->h, list, f, cb, f);  // coplanar pieces follow their facing; `list` keeps the back ones
    std::move(cb.begin(), cb.end(), std::back_inserter(list));
    if (node->front) st.emplace_back(node->front.get(), std::move(f));
    else for (EPoly& p : f) out.push_back(std::move(p));
    if (node->back) st.emplace_back(node->back.get(), std::move(list));
  }
  return out;
}

template <class Fn>
void each_node(Node* root, Fn&& fn) {
  std::vector<Node*> st{root};
  while (!st.empty()) {
    Node* n = st.back();
    st.pop_back();
    fn(n);
    if (n->front) st.push_back(n->front.get());
    if (n->back) st.push_back(n->back.get());
  }
}

void invert(Tree& t) {
  each_node(&t.root, [](Node* n) {
    for (EPoly& p : n->polys) flip(p);
    n->h = exact::negated(n->h);
    std::swap(n->front, n->back);
  });
  t.inverted = !t.inverted;
}

void clip_to(Tree& a, const Tree& b) {
  each_node(&a.root, [&](Node* n) { n->polys = clip_polygons(b, std::move(n->polys)); });
}

std::vector<EPoly> all_polygons(Tree& t) {
  std::vector<EPoly> out;
  each_node(&t.root, [&](Node* n) { std::move(n->polys.begin(), n->polys.end(), std::back_inserter(out)); });
  return out;
}

// One boolean of two closed solids (csg.js's sequence of clips and inversions on the trees).
// ---------------------------------------------------------------- merging

bool same_plane(const Plane& a, const Plane& b) { return a.a == b.a && a.b == b.b && a.c == b.c && a.d == b.d; }

struct PlaneHash {
  size_t operator()(const Plane& p) const {
    uint64_t h = 1469598103934665603ULL;
    for (int64_t x : {p.a, p.b, p.c, p.d}) h = (h ^ uint64_t(x)) * 1099511628211ULL;
    return size_t(h);
  }
};
struct PlaneEq {
  bool operator()(const Plane& a, const Plane& b) const { return same_plane(a, b); }
};

// Vertex k of p: where its support and edges k - 1 and k meet.
bool same_vertex(const EPoly& p, size_t i, const EPoly& q, size_t j) {
  const size_t n = p.e.size(), m = q.e.size();
  return exact::same_point(p.s, p.e[(i + n - 1) % n], p.e[i % n], q.s, q.e[(j + m - 1) % m], q.e[j % m]);
}

// p and q come from one input triangle and share all of edge i of p (q's edge j lies on the same plane, reversed).
// When their union is convex, returns it: p's edges after i round to i - 1, then q's after j round to j - 1, with an
// edge dropped where two meet in a straight line (their planes cross the support in the same line, so the vertex
// between them would not be a point).
bool merge_pair(const EPoly& p, size_t i, const EPoly& q, size_t j, EPoly& out) {
  if (!overlap(p.box, q.box, 1)) return false;
  const size_t n = p.e.size(), m = q.e.size();
  if (!same_vertex(p, i, q, j + 1) || !same_vertex(p, i + 1, q, j)) return false;  // the whole edge, both ends
  const Plane &p_in = p.e[(i + n - 1) % n], &p_out = p.e[(i + 1) % n], &q_in = q.e[(j + m - 1) % m], &q_out = q.e[(j + 1) % m];
  // Junction where p's edge i - 1 meets q's edge j + 1: q's next vertex must not lie outside p's edge (convex).
  const int s1 = exact::side(q.s, q.e[(j + 1) % m], q.e[(j + 2) % m], p_in);
  // Junction where q's edge j - 1 meets p's edge i + 1.
  const int s2 = exact::side(p.s, p.e[(i + 1) % n], p.e[(i + 2) % n], q_in);
  if (s1 > 0 || s2 > 0) return false;
  out.s = p.s, out.src = p.src, out.face = p.face, out.flipped = p.flipped, out.box = box_union(p.box, q.box);
  out.e.clear();
  // p's edges i + 1 .. i - 1; a straight junction keeps one of the two collinear edges (p's).
  for (size_t k = 1; k < n; ++k) out.e.push_back(p.e[(i + k) % n]);
  for (size_t k = 1; k < m; ++k) {
    if (k == 1 && s1 == 0) continue;      // q's edge j + 1 continues p's edge i - 1
    if (k == m - 1 && s2 == 0) continue;  // q's edge j - 1 continues into p's edge i + 1
    out.e.push_back(q.e[(j + k) % m]);
  }
  (void)p_out, (void)q_out;
  return out.e.size() >= 3;
}

// Clipping leaves each input triangle as many convex pieces; neighbours that came from the same triangle and share a
// whole edge are fused back while the union stays convex. Exact throughout, so no crack can open.
void merge_coplanar(std::vector<EPoly>& polys) {
  std::map<std::tuple<int, uint32_t, bool>, std::vector<size_t>> groups;
  for (size_t i = 0; i < polys.size(); ++i) groups[{polys[i].src, polys[i].face, polys[i].flipped}].push_back(i);
  std::vector<char> dead(polys.size(), 0);
  for (auto& [key, members] : groups) {
    if (members.size() < 2) continue;
    for (bool merged = true; merged;) {
      merged = false;
      std::unordered_map<Plane, std::vector<std::pair<size_t, size_t>>, PlaneHash, PlaneEq> by_edge;
      for (size_t idx : members)
        if (!dead[idx])
          for (size_t k = 0; k < polys[idx].e.size(); ++k) by_edge[polys[idx].e[k]].emplace_back(idx, k);
      for (size_t idx : members) {
        if (dead[idx]) continue;
        for (size_t k = 0; k < polys[idx].e.size() && !dead[idx]; ++k) {
          auto it = by_edge.find(exact::negated(polys[idx].e[k]));
          if (it == by_edge.end()) continue;
          for (auto [other, ok] : it->second) {
            if (other == idx || dead[other] || ok >= polys[other].e.size() || !same_plane(polys[other].e[ok], exact::negated(polys[idx].e[k])))
              continue;
            EPoly u;
            if (!merge_pair(polys[idx], k, polys[other], ok, u)) continue;
            polys[idx] = std::move(u), dead[other] = 1, merged = true;
            break;
          }
          if (merged) break;  // edge lists changed: rebuild the index
        }
        if (merged) break;
      }
    }
  }
  size_t w = 0;
  for (size_t i = 0; i < polys.size(); ++i)
    if (!dead[i]) {
      if (w != i) polys[w] = std::move(polys[i]);
      ++w;
    }
  polys.resize(w);
}

std::vector<EPoly> combine(BoolOp op, std::vector<EPoly> av, std::vector<EPoly> bv) {
  const auto t0 = Clock::now();
  Tree a, b;
  make_tree(a, std::move(av)), make_tree(b, std::move(bv));
  const double t_build = ms_since(t0);
  // csg.js ends by inserting b's polygons into a's tree and reading the tree back; only the polygons are needed, so
  // they are gathered directly (the insertion would split b's pieces again by a's planes for nothing).
  bool flip_all = false;
  switch (op) {
    case BoolOp::unite:
      clip_to(a, b), clip_to(b, a);
      invert(b), clip_to(b, a), invert(b);
      break;
    case BoolOp::subtract:
      invert(a);
      clip_to(a, b), clip_to(b, a);
      invert(b), clip_to(b, a), invert(b);
      flip_all = true;
      break;
    case BoolOp::intersect:
      invert(a);
      clip_to(b, a);
      invert(b);
      clip_to(a, b), clip_to(b, a);
      flip_all = true;
      break;
  }
  std::vector<EPoly> out = all_polygons(a), more = all_polygons(b);
  std::move(more.begin(), more.end(), std::back_inserter(out));
  if (flip_all)
    for (EPoly& p : out) flip(p);
  const size_t pieces = out.size();
  const auto t_merge = Clock::now();
  merge_coplanar(out);
  trace("    trees %.1f ms, clipping %.1f ms, merging %zu -> %zu pieces %.1f ms", t_build, ms_since(t0) - t_build, pieces, out.size(),
        ms_since(t_merge));
  return out;
}

// ---------------------------------------------------------------- input and output

// The operand's triangles as plane polygons on the grid. Edge planes contain an edge and the coordinate axis
// closest to the face normal, which keeps their coefficients small and never parallel to the face. Triangles that
// quantize to a line or a point carry no area and are skipped; the T-junction repair closes the needle they leave.
std::vector<EPoly> to_polys(const Grid& g, const Mesh& m, int src) {
  std::vector<EPoly> out;
  out.reserve(m.F.size());
  std::vector<IP> q(m.V.size());
  for (size_t i = 0; i < m.V.size(); ++i) q[i] = quantize(g, m.V[i]);
  for (uint32_t f = 0; f < m.F.size(); ++f) {
    const IP p[3] = {q[m.F[f][0]], q[m.F[f][1]], q[m.F[f][2]]};
    IP n = cross(sub(p[1], p[0]), sub(p[2], p[0]));
    if (n[0] == 0 && n[1] == 0 && n[2] == 0) continue;
    int axis = std::llabs(n[0]) >= std::llabs(n[1]) ? (std::llabs(n[0]) >= std::llabs(n[2]) ? 0 : 2) : (std::llabs(n[1]) >= std::llabs(n[2]) ? 1 : 2);
    IP unit{0, 0, 0};
    unit[axis] = 1;
    EPoly e;
    e.s = plane(n, p[0]), e.src = src, e.face = f;
    for (int k = 0; k < 3; ++k) {  // edge k from p[k] to p[k + 1]; the opposite corner must be inside (negative)
      const IP &a = p[k], &b = p[(k + 1) % 3], &c = p[(k + 2) % 3];
      IP en = cross(sub(b, a), unit);
      if (dot(en, sub(c, a)) > 0) en = {-en[0], -en[1], -en[2]};
      e.e.push_back(plane(en, a));
    }
    // Vertex k is where e[k - 1] and e[k] meet: rotate so vertex 0 is p[0] (edges 2 and 0).
    for (int k = 0; k < 3; ++k) {
      e.box.lo = {std::min(e.box.lo.x, double(p[k][0])), std::min(e.box.lo.y, double(p[k][1])), std::min(e.box.lo.z, double(p[k][2]))};
      e.box.hi = {std::max(e.box.hi.x, double(p[k][0])), std::max(e.box.hi.y, double(p[k][1])), std::max(e.box.hi.z, double(p[k][2]))};
    }
    out.push_back(std::move(e));
  }
  return out;
}

struct CV {
  Vec3 p, n;
  Vec2 uv;
};

CV lerp(const CV& a, const CV& b, double t) { return {a.p + (b.p - a.p) * t, a.n + (b.n - a.n) * t, a.uv + (b.uv - a.uv) * t}; }

struct WTri {
  std::array<uint32_t, 3> p;  // welded position indices
  std::array<CV, 3> v;
  int src;
};

// Vertices lying inside another triangle's edge (T-junctions: clipping splits one neighbour and not the other) are
// inserted into that edge, and the triangle is fanned from its centroid. Exact clipping puts such vertices exactly
// on the edge, so only rounding of the final coordinates is left for `tol` to absorb.
void repair_t_junctions(std::vector<Vec3>& pos, std::vector<WTri>& tris, double tol) {
  if (tris.empty()) return;
  double mean = 0;
  for (const WTri& t : tris) mean += length(pos[t.p[1]] - pos[t.p[0]]);
  const double cell = std::max(mean / double(tris.size()), tol * 16);
  auto cell_of = [&](double x) { return int64_t(std::floor(x / cell)); };
  // Each position is filed in every cell its tolerance box touches, so a walk along an edge's own cells finds it.
  std::unordered_map<Key, std::vector<uint32_t>, KeyHash> grid;
  const size_t original = pos.size();
  for (size_t i = 0; i < original; ++i) {
    Vec3 p = pos[i];
    for (int64_t x = cell_of(p.x - tol); x <= cell_of(p.x + tol); ++x)
      for (int64_t y = cell_of(p.y - tol); y <= cell_of(p.y + tol); ++y)
        for (int64_t z = cell_of(p.z - tol); z <= cell_of(p.z + tol); ++z) grid[{x, y, z}].push_back(uint32_t(i));
  }
  // Cells a segment passes through (Amanatides and Woo 1987).
  auto walk = [&](Vec3 a, Vec3 b, auto&& visit) {
    int64_t c[3] = {cell_of(a.x), cell_of(a.y), cell_of(a.z)}, e[3] = {cell_of(b.x), cell_of(b.y), cell_of(b.z)};
    double pa[3] = {a.x, a.y, a.z}, d[3] = {b.x - a.x, b.y - a.y, b.z - a.z}, tmax[3], tdelta[3];
    int step[3];
    for (int k = 0; k < 3; ++k) {
      step[k] = d[k] > 0 ? 1 : d[k] < 0 ? -1 : 0;
      if (step[k] == 0) {
        tmax[k] = tdelta[k] = 1e300;
        continue;
      }
      double boundary = double(c[k] + (step[k] > 0 ? 1 : 0)) * cell;
      tmax[k] = (boundary - pa[k]) / d[k], tdelta[k] = cell / std::fabs(d[k]);
    }
    for (int guard = 0; guard < 1 << 20; ++guard) {
      visit(Key{c[0], c[1], c[2]});
      if (c[0] == e[0] && c[1] == e[1] && c[2] == e[2]) return;
      int k = tmax[0] < tmax[1] ? (tmax[0] < tmax[2] ? 0 : 2) : (tmax[1] < tmax[2] ? 1 : 2);
      if (tmax[k] > 1) return;
      c[k] += step[k], tmax[k] += tdelta[k];
    }
  };

  std::vector<WTri> out;
  out.reserve(tris.size());
  std::vector<std::pair<double, uint32_t>> on;
  for (const WTri& t : tris) {
    std::vector<std::pair<uint32_t, CV>> ring;
    bool changed = false;
    for (int k = 0; k < 3; ++k) {
      uint32_t a = t.p[k], b = t.p[(k + 1) % 3];
      ring.emplace_back(a, t.v[k]);
      Vec3 pa = pos[a], d = pos[b] - pa;
      double l2 = dot(d, d);
      if (!(l2 > 0)) continue;
      on.clear();
      walk(pa, pos[b], [&](const Key& key) {
        auto it = grid.find(key);
        if (it == grid.end()) return;
        for (uint32_t i : it->second) {
          if (i == a || i == b) continue;
          Vec3 q = pos[i] - pa;
          double s = dot(q, d) / l2;
          if (s <= 0 || s >= 1) continue;
          if (length2(q - d * s) <= tol * tol) on.emplace_back(s, i);
        }
      });
      if (on.empty()) continue;
      std::sort(on.begin(), on.end());
      on.erase(std::unique(on.begin(), on.end(), [](auto& x, auto& y) { return x.second == y.second; }), on.end());
      changed = true;
      for (auto [s, i] : on) {
        CV v = lerp(t.v[k], t.v[(k + 1) % 3], s);
        v.p = pos[i];
        ring.emplace_back(i, v);
      }
    }
    if (!changed) {
      out.push_back(t);
      continue;
    }
    spend(ring.size(), "T-junction repair");
    CV c = lerp(lerp(t.v[0], t.v[1], 0.5), t.v[2], 1.0 / 3);
    uint32_t ci = uint32_t(pos.size());
    pos.push_back(c.p);
    for (size_t i = 0; i < ring.size(); ++i) {
      const auto& p = ring[i];
      const auto& q = ring[(i + 1) % ring.size()];
      out.push_back({{ci, p.first, q.first}, {c, p.second, q.second}, t.src});
    }
  }
  tris = std::move(out);
}

// A triangle and its exact reverse bound no volume (operands touching along a face leave such sheets). Both go,
// otherwise their edges would be shared by four faces.
void cancel_opposite_pairs(std::vector<WTri>& tris) {
  // Rotation of (a, b, c) starting at its smallest index; a reversed triangle is a rotation of (a, c, b).
  auto canonical = [](std::array<uint32_t, 3> p) {
    int k = p[0] < p[1] ? (p[0] < p[2] ? 0 : 2) : (p[1] < p[2] ? 1 : 2);
    return std::array<uint32_t, 3>{p[k], p[(k + 1) % 3], p[(k + 2) % 3]};
  };
  std::map<std::array<uint32_t, 3>, std::vector<size_t>> by_key;
  for (size_t i = 0; i < tris.size(); ++i) by_key[canonical(tris[i].p)].push_back(i);
  std::vector<char> drop(tris.size(), 0);
  size_t dropped = 0;
  for (auto& [key, faces] : by_key) {
    auto rev = by_key.find(canonical({key[0], key[2], key[1]}));
    if (rev == by_key.end() || rev->first == key) continue;
    auto& other = rev->second;
    for (size_t i = 0; i < faces.size() && i < other.size(); ++i)  // pair off one to one, in order
      if (!drop[faces[i]] && !drop[other[i]]) drop[faces[i]] = drop[other[i]] = 1, dropped += 2;
  }
  if (!dropped) return;
  std::vector<WTri> kept;
  kept.reserve(tris.size() - dropped);
  for (size_t i = 0; i < tris.size(); ++i)
    if (!drop[i]) kept.push_back(tris[i]);
  tris = std::move(kept);
  trace("cancelled %zu coincident opposite triangles", dropped);
}

// Normal and UV at p, interpolated in the input triangle the piece came from.
CV attributes(const Mesh& m, uint32_t f, Vec3 p, bool flipped) {
  const Tri& t = m.F[f];
  const Vec3 a = m.V[t[0]], b = m.V[t[1]], c = m.V[t[2]];
  const Vec3 e0 = b - a, e1 = c - a, d = p - a;
  const double d00 = dot(e0, e0), d01 = dot(e0, e1), d11 = dot(e1, e1), d20 = dot(d, e0), d21 = dot(d, e1);
  const double den = d00 * d11 - d01 * d01;
  double v = den != 0 ? (d11 * d20 - d01 * d21) / den : 0, w = den != 0 ? (d00 * d21 - d01 * d20) / den : 0, u = 1 - v - w;
  CV out;
  out.p = p;
  Vec3 fn = normalize(cross(e0, e1), {0, 1, 0});
  out.n = m.N.size() == m.V.size() ? m.N[t[0]] * u + m.N[t[1]] * v + m.N[t[2]] * w : fn;
  if (flipped) out.n = -out.n;
  out.uv = m.UV.size() == m.V.size() ? m.UV[t[0]] * u + m.UV[t[1]] * v + m.UV[t[2]] * w : Vec2{};
  return out;
}

// Collapses edges shorter than `len` on a closed manifold triangle soup (welded positions), keeping it a closed
// manifold: an edge goes only if exactly two faces share it and the two ends have no common neighbour besides those
// faces' third corners (the link condition). Shortest edges first; returns the number collapsed. Deterministic.
size_t collapse_short_edges(std::vector<Vec3>& pos, std::vector<WTri>& tris, double len) {
  size_t total = 0;
  std::vector<char> dead(tris.size(), 0);
  for (int pass = 0; pass < 32; ++pass) {
    std::vector<std::vector<uint32_t>> around(pos.size());  // vertex -> live faces
    for (uint32_t f = 0; f < tris.size(); ++f)
      if (!dead[f])
        for (uint32_t v : tris[f].p) around[v].push_back(f);
    std::vector<std::tuple<double, uint32_t, uint32_t>> edges;
    for (uint32_t f = 0; f < tris.size(); ++f) {
      if (dead[f]) continue;
      for (int k = 0; k < 3; ++k) {
        uint32_t a = tris[f].p[k], b = tris[f].p[(k + 1) % 3];
        if (a > b) continue;  // each undirected edge once (its other face has b -> a)
        double l = length(pos[b] - pos[a]);
        if (l < len) edges.emplace_back(l, a, b);
      }
    }
    if (edges.empty()) break;
    std::sort(edges.begin(), edges.end());
    std::vector<char> touched(pos.size(), 0);
    size_t done = 0;
    for (auto [l, a, b] : edges) {
      if (touched[a] || touched[b]) continue;  // adjacency is stale around earlier collapses until the next pass
      std::vector<uint32_t> shared, opposite;
      for (uint32_t f : around[a]) {
        if (dead[f]) continue;
        const auto& t = tris[f].p;
        if (t[0] == b || t[1] == b || t[2] == b) {
          shared.push_back(f);
          for (uint32_t v : t)
            if (v != a && v != b) opposite.push_back(v);
        }
      }
      if (shared.size() != 2 || opposite[0] == opposite[1]) continue;
      auto ring = [&](uint32_t v) {
        std::vector<uint32_t> r;
        for (uint32_t f : around[v])
          if (!dead[f])
            for (uint32_t w : tris[f].p)
              if (w != v) r.push_back(w);
        std::sort(r.begin(), r.end());
        r.erase(std::unique(r.begin(), r.end()), r.end());
        return r;
      };
      std::vector<uint32_t> ra = ring(a), rb = ring(b), common;
      std::set_intersection(ra.begin(), ra.end(), rb.begin(), rb.end(), std::back_inserter(common));
      std::sort(opposite.begin(), opposite.end());
      if (common != opposite) continue;  // link condition: collapsing would pinch the surface
      // a takes b's place (the midpoint); the two faces on the edge vanish.
      pos[a] = (pos[a] + pos[b]) / 2;
      for (uint32_t f : shared) dead[f] = 1;
      for (uint32_t f : around[b])
        if (!dead[f])
          for (int k = 0; k < 3; ++k)
            if (tris[f].p[k] == b) tris[f].p[k] = a, tris[f].v[k].p = pos[a];
      for (uint32_t f : around[a])
        if (!dead[f])
          for (int k = 0; k < 3; ++k)
            if (tris[f].p[k] == a) tris[f].v[k].p = pos[a];
      for (uint32_t v : ra) touched[v] = 1;
      for (uint32_t v : rb) touched[v] = 1;
      touched[a] = touched[b] = 1;
      ++done;
    }
    total += done;
    if (!done) break;
  }
  std::vector<WTri> kept;
  kept.reserve(tris.size());
  for (size_t f = 0; f < tris.size(); ++f)
    if (!dead[f]) kept.push_back(tris[f]);
  tris = std::move(kept);
  return total;
}

// Plane polygons -> points -> welded triangles -> repaired -> mesh with per-face sources.
CsgResult to_result(const Grid& g, const std::vector<EPoly>& polys, const std::vector<Mesh>& operands) {
  // Points are exact rationals rounded once, so one point reached through different planes differs only in the last
  // bits; positions within `tol` are one vertex. First come, first served: deterministic.
  const double tol = std::max(g.half, 1e-9) * 1e-12;
  std::vector<Vec3> pos;
  std::unordered_map<Key, std::vector<uint32_t>, KeyHash> grid;
  auto cell = [&](double x) { return int64_t(std::floor(x / tol)); };
  auto at = [&](Vec3 p) {
    const int64_t cx = cell(p.x), cy = cell(p.y), cz = cell(p.z);
    for (int64_t x = cx - 1; x <= cx + 1; ++x)
      for (int64_t y = cy - 1; y <= cy + 1; ++y)
        for (int64_t z = cz - 1; z <= cz + 1; ++z) {
          auto it = grid.find({x, y, z});
          if (it == grid.end()) continue;
          for (uint32_t i : it->second)
            if (length2(pos[i] - p) <= tol * tol) return i;
        }
    uint32_t i = uint32_t(pos.size());
    pos.push_back(p);
    grid[{cx, cy, cz}].push_back(i);
    return i;
  };
  std::vector<WTri> tris;
  std::vector<Vec3> pts;
  for (const EPoly& p : polys) {
    const size_t n = p.e.size();
    pts.clear();
    for (size_t k = 0; k < n; ++k) pts.push_back(dequantize(g, exact::point(p.s, p.e[(k + n - 1) % n], p.e[k])));
    const Mesh& m = operands[size_t(p.src)];
    for (size_t i = 1; i + 1 < n; ++i) {
      WTri t{{at(pts[0]), at(pts[i]), at(pts[i + 1])},
             {attributes(m, p.face, pts[0], p.flipped), attributes(m, p.face, pts[i], p.flipped),
              attributes(m, p.face, pts[i + 1], p.flipped)},
             p.src};
      if (t.p[0] == t.p[1] || t.p[1] == t.p[2] || t.p[0] == t.p[2]) continue;
      tris.push_back(t);
    }
  }
  const size_t before = tris.size();
  const auto t0 = Clock::now();
  repair_t_junctions(pos, tris, tol * 10);
  trace("repair: %zu -> %zu triangles, %.1f ms", before, tris.size(), ms_since(t0));
  cancel_opposite_pairs(tris);
  // Exact clipping keeps detail no grid can hold (points nanometres apart where planes meet at grazing angles). A
  // later boolean would snap such clusters together and tear the surface, so edges shorter than four grid steps
  // (closer than sqrt(3) steps can share a grid point, and the next boolean's box may be twice as large) are collapsed now, one at a time and only where the surface
  // stays a manifold.
  const size_t collapsed = collapse_short_edges(pos, tris, 4 / g.scale);
  if (collapsed) trace("collapsed %zu sub-grid edges", collapsed);

  CsgResult r;
  Mesh& m = r.mesh;
  // A vertex is shared where position, normal and UV all agree exactly.
  std::map<std::tuple<uint32_t, double, double, double, double, double>, uint32_t> shared;
  for (const WTri& t : tris) {
    Tri f;
    for (int k = 0; k < 3; ++k) {
      Vec3 n = normalize(t.v[k].n, {0, 1, 0});
      auto [it, fresh] = shared.emplace(std::make_tuple(t.p[k], n.x, n.y, n.z, t.v[k].uv.x, t.v[k].uv.y), uint32_t(m.V.size()));
      if (fresh) m.V.push_back(pos[t.p[k]]), m.N.push_back(n), m.UV.push_back(t.v[k].uv);
      f[k] = it->second;
    }
    m.F.push_back(f);
    r.source.push_back(t.src);
  }
  compute_tangents(m);
  return r;
}

}  // namespace

Mesh welded(const Mesh& m) {
  std::vector<uint32_t> first;
  std::vector<uint32_t> map = weld_map(m, &first);
  Mesh w;
  w.name = m.name, w.material = m.material, w.back = m.back;
  for (uint32_t i : first) {
    w.V.push_back(m.V[i]);
    if (i < m.N.size()) w.N.push_back(m.N[i]);
    if (i < m.T.size()) w.T.push_back(m.T[i]);
    if (i < m.UV.size()) w.UV.push_back(m.UV[i]);
  }
  if (w.N.size() != w.V.size()) w.N.clear();
  if (w.T.size() != w.V.size()) w.T.clear();
  if (w.UV.size() != w.V.size()) w.UV.clear();
  for (const Tri& t : m.F) {
    Tri f{map[t[0]], map[t[1]], map[t[2]]};
    if (f[0] != f[1] && f[1] != f[2] && f[0] != f[2]) w.F.push_back(f);
  }
  return w;
}

bool is_closed_solid(const Mesh& m) { return is_closed_manifold(welded(m)); }

std::vector<std::array<Vec3, 2>> defect_edges(const Mesh& m) {
  Mesh w = welded(m);
  std::map<std::pair<uint32_t, uint32_t>, int> directed;
  for (const Tri& t : w.F)
    for (int k = 0; k < 3; ++k) ++directed[{t[k], t[(k + 1) % 3]}];
  std::vector<std::array<Vec3, 2>> out;
  for (const auto& [e, n] : directed)
    if (n != 1 || !directed.count({e.second, e.first})) out.push_back({w.V[e.first], w.V[e.second]});
  return out;
}

std::vector<Mesh> shells(const Mesh& m) {
  std::vector<uint32_t> map = weld_map(m);
  std::vector<uint32_t> parent(m.V.size());
  std::iota(parent.begin(), parent.end(), 0u);
  std::vector<uint32_t> rep(m.V.size(), UINT32_MAX);  // a representative vertex per welded position
  for (size_t i = 0; i < m.V.size(); ++i)
    if (rep[map[i]] == UINT32_MAX) rep[map[i]] = uint32_t(i);
  auto find = [&](uint32_t x) {
    while (parent[x] != x) x = parent[x] = parent[parent[x]];
    return x;
  };
  auto unite = [&](uint32_t a, uint32_t b) {
    a = find(a), b = find(b);
    if (a != b) parent[std::max(a, b)] = std::min(a, b);
  };
  for (size_t i = 0; i < m.V.size(); ++i) unite(uint32_t(i), rep[map[i]]);
  for (const Tri& t : m.F) unite(t[0], t[1]), unite(t[1], t[2]);

  std::vector<Mesh> out;
  std::map<uint32_t, size_t> shell_of;              // root -> index in out
  std::vector<std::map<uint32_t, uint32_t>> remap;  // per shell: old vertex -> new
  for (const Tri& t : m.F) {
    uint32_t root = find(t[0]);
    auto [it, fresh] = shell_of.emplace(root, out.size());
    if (fresh) {
      out.emplace_back();
      out.back().name = m.name, out.back().material = m.material, out.back().back = m.back;
      remap.emplace_back();
    }
    Mesh& s = out[it->second];
    auto& rm = remap[it->second];
    Tri f;
    for (int k = 0; k < 3; ++k) {
      auto [jt, added] = rm.emplace(t[k], uint32_t(s.V.size()));
      if (added) {
        s.V.push_back(m.V[t[k]]);
        if (t[k] < m.N.size()) s.N.push_back(m.N[t[k]]);
        if (t[k] < m.T.size()) s.T.push_back(m.T[t[k]]);
        if (t[k] < m.UV.size()) s.UV.push_back(m.UV[t[k]]);
      }
      f[k] = jt->second;
    }
    s.F.push_back(f);
  }
  for (Mesh& s : out) {
    if (s.N.size() != s.V.size()) s.N.clear();
    if (s.T.size() != s.V.size()) s.T.clear();
    if (s.UV.size() != s.V.size()) s.UV.clear();
  }
  return out;
}

CsgResult boolean(BoolOp op, const std::vector<Mesh>& operands, BoolMethod method, double resolution,
                  double blend_radius, FilletKind fillet) {
  if (operands.empty()) return {};
  if (method == BoolMethod::Auto) {
    method = (blend_radius > 0.0) ? BoolMethod::SdfBlend : BoolMethod::Arrangements;
  }
  if (method == BoolMethod::DualContour) {
    return boolean_dual_contour(op, operands, resolution);
  }
  if (method == BoolMethod::SdfBlend) {
    Bounds all;
    std::vector<MeshField> fields;
    for (const Mesh& m : operands) {
      if (m.F.empty()) continue;
      all = box_union(all, bounds(m));
      fields.emplace_back(welded(m));
    }
    if (fields.empty()) return {};
    Vec3 span = all.hi - all.lo;
    double max_dim = std::max({span.x, span.y, span.z, 1e-4});
    double h = resolution > 0.0 ? resolution : max_dim / 48.0;
    double r = blend_radius > 0.0 ? blend_radius : 2.0 * h;
    Vec3 margin{r + 2.37191 * h, r + 2.41837 * h, r + 2.29173 * h};
    Vec3 lo = all.lo - margin;
    Vec3 hi = all.hi + margin;
    const double grad_eps = std::max(0.25 * h, 1e-5);
    auto field_normal = [&](const MeshField& mf, const Vec3& p) -> Vec3 {
      double gx = mf({p.x + grad_eps, p.y, p.z}) - mf({p.x - grad_eps, p.y, p.z});
      double gy = mf({p.x, p.y + grad_eps, p.z}) - mf({p.x, p.y - grad_eps, p.z});
      double gz = mf({p.x, p.y, p.z + grad_eps}) - mf({p.x, p.y, p.z - grad_eps});
      return normalize(Vec3{gx, gy, gz}, {0, 1, 0});
    };
    auto eval_pair = [&](double da, const Vec3& na, double db, const Vec3& nb, bool need_cos) -> double {
      double cos_dih = need_cos ? std::clamp(dot(na, nb), -1.0, 1.0) : 0.0;
      if (op == BoolOp::unite) return eval_sdf_union(fillet, da, db, r, cos_dih);
      if (op == BoolOp::subtract) return eval_sdf_difference(fillet, da, db, r, cos_dih);
      return eval_sdf_intersection(fillet, da, db, r, cos_dih);
    };
    const double near_band = 3.5 * r + 2.0 * h;
    Sdf f = [&](const Vec3& p) {
      double d = fields[0](p);
      Vec3 n_acc{0, 1, 0};
      bool have_n_acc = false;
      for (size_t i = 1; i < fields.size(); ++i) {
        double di = fields[i](p);
        bool in_band = (fillet == FilletKind::RollingBall) &&
                       (std::fabs(d) < near_band && std::fabs(di) < near_band);
        Vec3 ni{0, 1, 0};
        if (in_band) {
          if (!have_n_acc) {
            n_acc = field_normal(fields[0], p);
            have_n_acc = true;
          }
          ni = field_normal(fields[i], p);
        }
        double d_next = eval_pair(d, n_acc, di, ni, in_band);
        if (have_n_acc) {
          // Approximate blended normal for multi-operand chains
          if (op == BoolOp::subtract) {
            if (-di > d) n_acc = -ni;
          } else if (op == BoolOp::intersect) {
            if (di > d) n_acc = ni;
          } else {
            if (di < d) n_acc = ni;
          }
        }
        d = d_next;
      }
      return d;
    };
    CsgResult res;
    res.mesh = dual_contour_sdf(f, lo, hi, h, operands[0].name, operands[0].material);
    res.source.assign(res.mesh.F.size(), 0);
    return res;
  }
  if (method == BoolMethod::Arrangements) {
    return boolean_arrangements(op, operands);
  }

  size_t input = 0;
  Bounds all;
  for (const Mesh& m : operands) {
    input += m.F.size();
    if (!m.F.empty()) all = box_union(all, bounds(m));
  }
  GuardScope guard(input);
  const char* op_name = op == BoolOp::unite ? "union" : op == BoolOp::subtract ? "subtract" : "intersect";
  const auto t_all = Clock::now();
  exact::reset_stats();
  Grid g;
  if (input) {
    Vec3 c = (all.lo + all.hi) / 2, h = (all.hi - all.lo) / 2;
    g.half = std::max({h.x, h.y, h.z});
    // One step of slack for the centre's own rounding.
    g.scale = g.half > 0 ? std::exp2(std::floor(std::log2((kGridHalf - 1) / g.half))) : 1;
    g.center = {std::round(c.x * g.scale) / g.scale, std::round(c.y * g.scale) / g.scale, std::round(c.z * g.scale) / g.scale};
  }
  trace("%s: %zu operands, %zu faces, grid step %.3g m, budget %zu pieces", op_name, operands.size(), input, 1 / g.scale,
        guard.g.limit);

  std::vector<std::vector<EPoly>> polys;
  std::vector<Bounds> boxes;
  for (size_t i = 0; i < operands.size(); ++i) {
    polys.push_back(to_polys(g, operands[i], int(i)));
    Bounds b;
    for (const EPoly& p : polys.back()) b = box_union(b, p.box);
    boxes.push_back(b);
  }
  // Left to right.
  auto step = [&](BoolOp o, std::vector<EPoly> acc, Bounds& acc_box, std::vector<EPoly> other, const Bounds& other_box,
                  size_t i) {
    const auto t0 = Clock::now();
    if (other.empty()) return acc;
    if (acc.empty() || !overlap(acc_box, other_box, 1)) {
      // Disjoint boxes: a union is a plain merge, an intersection is empty, a subtraction changes nothing.
      trace("  #%zu: disjoint boxes", i);
      if (o == BoolOp::unite) {
        acc.insert(acc.end(), std::make_move_iterator(other.begin()), std::make_move_iterator(other.end()));
        acc_box = box_union(acc_box, other_box);
      } else if (o == BoolOp::intersect) {
        acc.clear(), acc_box = Bounds{};
      }
      return acc;
    }
    const size_t spent = guard.g.created;
    std::vector<EPoly> r = combine(o, std::move(acc), std::move(other));
    if (o == BoolOp::unite) acc_box = box_union(acc_box, other_box);
    trace("  #%zu: %zu polygons, %zu pieces, %.1f ms", i, r.size(), guard.g.created - spent, ms_since(t0));
    return r;
  };
  // Group operands[from..] into pairwise-disjoint connected bounding-box components, uniting overlapping solids
  // within each component in a balanced binary tree.
  auto unite_components = [&](size_t from) {
    const size_t k = operands.size() - from;
    std::vector<size_t> parent(k);
    std::iota(parent.begin(), parent.end(), size_t(0));
    auto find = [&](size_t x) {
      while (parent[x] != x) x = parent[x] = parent[parent[x]];
      return x;
    };
    for (size_t i = 0; i < k; ++i)
      for (size_t j = i + 1; j < k; ++j)
        if (overlap(boxes[from + i], boxes[from + j], 1)) parent[find(j)] = find(i);
    std::map<size_t, std::vector<size_t>> groups;  // root -> members, in operand order
    for (size_t i = 0; i < k; ++i) groups[find(i)].push_back(from + i);
    std::vector<std::pair<std::vector<EPoly>, Bounds>> comps;
    for (auto& [root, members] : groups) {
      std::vector<std::pair<std::vector<EPoly>, Bounds>> level;
      for (size_t m : members) level.emplace_back(std::move(polys[m]), boxes[m]);
      while (level.size() > 1) {
        std::vector<std::pair<std::vector<EPoly>, Bounds>> next;
        for (size_t i = 0; i + 1 < level.size(); i += 2) {
          Bounds b = level[i].second;
          std::vector<EPoly> u = step(BoolOp::unite, std::move(level[i].first), b, std::move(level[i + 1].first), level[i + 1].second, members.front());
          next.emplace_back(std::move(u), b);
        }
        if (level.size() % 2) next.push_back(std::move(level.back()));
        level = std::move(next);
      }
      comps.push_back(std::move(level[0]));
    }
    return comps;
  };
  std::vector<EPoly> acc;
  if (op == BoolOp::unite) {
    for (auto& [c_polys, c_box] : unite_components(0)) {
      std::move(c_polys.begin(), c_polys.end(), std::back_inserter(acc));
    }
  } else if (op == BoolOp::subtract) {
    acc = std::move(polys[0]);
    Bounds acc_box = boxes[0];
    if (operands.size() > 1 && !acc.empty()) {
      auto comps = unite_components(1);
      if (comps.size() == 1) {
        acc = step(BoolOp::subtract, std::move(acc), acc_box, std::move(comps[0].first), comps[0].second, 1);
      } else if (comps.size() > 1) {
        Tree a_inv;
        make_tree(a_inv, acc);
        invert(a_inv);
        for (EPoly& p : acc) flip(p);

        std::vector<EPoly> cut_walls;
        for (auto& [b_polys, b_box] : comps) {
          if (b_polys.empty() || !overlap(acc_box, b_box, 1)) continue;
          Tree b_tree;
          make_tree(b_tree, std::move(b_polys));

          std::vector<EPoly> touching, rest;
          for (EPoly& p : acc) {
            if (overlap(p.box, b_tree.box, 1)) touching.push_back(std::move(p));
            else rest.push_back(std::move(p));
          }
          touching = clip_polygons(b_tree, std::move(touching));
          merge_coplanar(touching);
          acc = std::move(rest);
          std::move(touching.begin(), touching.end(), std::back_inserter(acc));

          clip_to(b_tree, a_inv);
          invert(b_tree);
          clip_to(b_tree, a_inv);
          invert(b_tree);
          std::vector<EPoly> b_in_a = all_polygons(b_tree);
          std::move(b_in_a.begin(), b_in_a.end(), std::back_inserter(cut_walls));
        }
        std::move(cut_walls.begin(), cut_walls.end(), std::back_inserter(acc));
        for (EPoly& p : acc) flip(p);
        merge_coplanar(acc);
      }
    }
  } else {
    acc = std::move(polys[0]);
    Bounds acc_box = boxes[0];
    for (size_t i = 1; i < operands.size(); ++i) acc = step(op, std::move(acc), acc_box, std::move(polys[i]), boxes[i], i);
  }
  CsgResult r = to_result(g, acc, operands);
  const exact::Stats st = exact::stats();
  trace("%s: %zu faces out, %zu pieces in all, %llu filtered + %llu exact predicates, %.1f ms", op_name, r.mesh.F.size(),
        guard.g.created, (unsigned long long)st.filtered, (unsigned long long)st.exact, ms_since(t_all));
  return r;
}

}  // namespace b2m::cad
