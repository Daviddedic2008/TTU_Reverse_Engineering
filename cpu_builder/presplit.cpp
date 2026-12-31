#include "presplit.hpp"

#include <cmath>
#include <algorithm>
#include <queue>

namespace ttu {
namespace {

float axis(const vec3& v, int a) { return a == 0 ? v.x : a == 1 ? v.y : v.z; }

// Bounds of the part of triangle t inside box b (Sutherland-Hodgman against the 6 planes).
bool clipBounds(const Triangle& t, const Aabb& b, Aabb& out, float& shadow) {
    std::vector<vec3> poly(t.v, t.v + 3), next;
    for (int a = 0; a < 3; ++a)
        for (int side = 0; side < 2; ++side) {
            // Tolerance: boxes are often flat (axis-aligned walls), and a clipped corner can land
            // a rounding error outside one; without slack the piece collapses and leaves a gap.
            const float plane = axis(side ? b.hi : b.lo, a);
            const float eps = 1e-5f * (std::fabs(axis(b.lo, a)) + std::fabs(axis(b.hi, a)) + axis(b.hi, a) - axis(b.lo, a)) + 1e-30f;
            auto inside = [&](const vec3& p) { return side ? axis(p, a) <= plane + eps : axis(p, a) >= plane - eps; };
            next.clear();
            for (size_t i = 0; i < poly.size(); ++i) {
                const vec3 &p = poly[i], &q = poly[(i + 1) % poly.size()];
                if (inside(p)) next.push_back(p);
                if (inside(p) != inside(q)) {
                    const float s = (plane - axis(p, a)) / (axis(q, a) - axis(p, a));
                    next.push_back(p + (q - p) * s);
                }
            }
            poly.swap(next);
            if (poly.empty()) return false;
        }
    out = Aabb{};
    for (const vec3& p : poly) out.grow(p);
    vec3 n{0, 0, 0};  // fan of cross products: twice the piece's area vector
    for (size_t i = 1; i + 1 < poly.size(); ++i) n = n + cross(poly[i] - poly[0], poly[i + 1] - poly[0]);
    shadow = std::fabs(n.x) + std::fabs(n.y) + std::fabs(n.z);
    out.lo = vmax(out.lo, b.lo);  // clamp rounding error
    out.hi = vmin(out.hi, b.hi);
    return true;
}

// |c.x| + |c.y| + |c.z| for c = cross of two edges: twice the sum of the triangle's shadows on the
// three axis planes. Each shadow covers at most half the matching box face, so
// 2 * shadow <= box area, and fill = 2 * shadow / box area is in [0, 1] at any orientation.
float shadowSum(const Triangle& t) {
    const vec3 c = cross(t.v[1] - t.v[0], t.v[2] - t.v[0]);
    return std::fabs(c.x) + std::fabs(c.y) + std::fabs(c.z);
}

}  // namespace

std::vector<Triangle> presplitTriangles(const std::vector<Triangle>& input, float budget) {
    Aabb scene;
    for (const Triangle& t : input) scene.grow(bounds(t));
    std::vector<Triangle> refs(input);
    std::vector<float> shadow(refs.size());
    for (size_t i = 0; i < refs.size(); ++i) shadow[i] = shadowSum(refs[i]);
    // Only pieces that fill their box badly (fill < kMaxFill) and whose box is big next to a
    // typical triangle's (> kMinBoxScale * median) are worth splitting: small or tight ones
    // cost little as they are and would only add duplicates.
    constexpr float kMaxFill = 0.3f, kMinBoxScale = 4.0f, kMinShrink = 0.9f;
    std::vector<float> boxAreas(refs.size());
    for (size_t i = 0; i < refs.size(); ++i) boxAreas[i] = bounds(refs[i]).area();
    std::nth_element(boxAreas.begin(), boxAreas.begin() + boxAreas.size() / 2, boxAreas.end());
    const float minBox = kMinBoxScale * boxAreas[boxAreas.size() / 2];
    using Entry = std::pair<float, size_t>;
    std::priority_queue<Entry> heap;
    auto offer = [&](size_t i) {  // queue a piece if it qualifies; priority = wasted box area
        const float A = bounds(refs[i]).area();
        if (A <= minBox || A <= 0.0f) return;
        const float fill = 2.0f * shadow[i] / A;
        if (fill < kMaxFill) heap.push({A * (1.0f - fill), i});
    };
    for (size_t i = 0; i < refs.size(); ++i) offer(i);
    size_t extra = (size_t)(budget * input.size());
    while (extra > 0 && !heap.empty()) {
        const size_t i = heap.top().second;
        heap.pop();
        const Aabb box = bounds(refs[i]);
        const vec3 d = box.hi - box.lo;
        const int a = d.x >= d.y && d.x >= d.z ? 0 : d.y >= d.z ? 1 : 2;
        const float lo = axis(box.lo, a), hi = axis(box.hi, a), s0 = axis(scene.lo, a), ext = axis(scene.hi, a) - s0;
        float plane = NAN;
        for (int k = 1; k <= 24 && std::isnan(plane); ++k) {  // coarsest grid plane strictly inside
            const float cell = ext / float(1 << k);
            const float x = s0 + std::ceil((lo - s0) / cell) * cell;
            if (x > lo && x < hi) plane = x;
        }
        if (std::isnan(plane)) continue;
        Aabb left = box, right = box;
        (a == 0 ? left.hi.x : a == 1 ? left.hi.y : left.hi.z) = plane;
        (a == 0 ? right.lo.x : a == 1 ? right.lo.y : right.lo.z) = plane;
        Aabb lb, rb;
        float la = 0, ra = 0;  // shadow sums of the two halves
        const bool hasL = clipBounds(refs[i], left, lb, la), hasR = clipBounds(refs[i], right, rb, ra);
        if (!hasL || !hasR) {  // the triangle misses one side: just tighten the box
            Triangle& r = refs[i];
            r.clipped = true;
            const Aabb& t = hasL ? lb : rb;
            r.clipLo = t.lo; r.clipHi = t.hi;
            shadow[i] = hasL ? la : ra;
            offer(i);
            continue;
        }
        if (lb.area() + rb.area() > kMinShrink * box.area()) continue;  // split barely helps: stop here
        Triangle piece = refs[i];
        refs[i].clipped = piece.clipped = true;
        refs[i].clipLo = lb.lo; refs[i].clipHi = lb.hi;
        piece.clipLo = rb.lo; piece.clipHi = rb.hi;
        refs.push_back(piece);
        shadow[i] = la;
        shadow.push_back(ra);
        offer(i);
        offer(refs.size() - 1);
        --extra;
    }
    return refs;
}

}  // namespace ttu
