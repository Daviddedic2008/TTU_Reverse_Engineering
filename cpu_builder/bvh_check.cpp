#include "bvh_check.hpp"

#include <cmath>
#include <utility>

namespace ttu {

std::string validateBvh(const Bvh& bvh, const BuildOptions& options) {
    if (bvh.nodes.empty()) return bvh.tris.empty() ? "" : "no nodes but triangles";
    std::vector<int> triSeen(bvh.tris.size(), 0), nodeSeen(bvh.nodes.size(), 0);
    std::vector<uint32_t> stack = {0};
    while (!stack.empty()) {
        const uint32_t i = stack.back();
        stack.pop_back();
        if (i >= bvh.nodes.size()) return "child index out of range";
        if (nodeSeen[i]++) return "node " + std::to_string(i) + " reached twice";
        const BvhNode& n = bvh.nodes[i];
        Aabb box;
        box.lo = n.lo;
        box.hi = n.hi;
        if (n.isLeaf()) {
            if (!n.children.empty()) return "leaf with children";
            if (n.triCount > options.maxLeafSize && bvh.tris.size() > 1)
                return "leaf " + std::to_string(i) + " has " + std::to_string(n.triCount) + " triangles";
            for (uint32_t t = n.triStart; t < n.triStart + n.triCount; ++t) {
                if (t >= bvh.tris.size()) return "leaf range out of bounds";
                ++triSeen[t];
                if (!box.contains(bounds(bvh.tris[t]))) return "leaf box does not contain its triangle";
            }
        } else {
            if (n.children.size() < 2 || n.children.size() > options.maxChildren)
                return "node " + std::to_string(i) + " has " + std::to_string(n.children.size()) + " children";
            for (uint32_t c : n.children) {
                if (c >= bvh.nodes.size()) return "child index out of range";
                Aabb cb;
                cb.lo = bvh.nodes[c].lo;
                cb.hi = bvh.nodes[c].hi;
                if (!box.contains(cb)) return "child box outside its parent";
                stack.push_back(c);
            }
        }
    }
    for (size_t t = 0; t < triSeen.size(); ++t)
        if (triSeen[t] != 1) return "triangle " + std::to_string(t) + " is in " + std::to_string(triSeen[t]) + " leaves";
    for (size_t i = 0; i < nodeSeen.size(); ++i)
        if (!nodeSeen[i]) return "node " + std::to_string(i) + " unreachable";
    return "";
}

// Moller-Trumbore, both faces. Returns t > 0 or -1.
static float intersect(const Triangle& tri, vec3 o, vec3 d) {
    const vec3 e1 = tri.v[1] - tri.v[0], e2 = tri.v[2] - tri.v[0];
    const vec3 p = cross(d, e2);
    const float det = dot(e1, p);
    if (det == 0.0f) return -1;
    const float inv = 1.0f / det;
    const vec3 s = o - tri.v[0];
    const float u = dot(s, p) * inv;
    if (u < 0 || u > 1) return -1;
    const vec3 q = cross(s, e1);
    const float v = dot(d, q) * inv;
    if (v < 0 || u + v > 1) return -1;
    const float t = dot(e2, q) * inv;
    return t > 0 ? t : -1;
}

static bool hitsBox(vec3 lo, vec3 hi, vec3 o, vec3 invD, float tMax) {
    float t0 = 0, t1 = tMax;
    const float los[3] = {lo.x, lo.y, lo.z}, his[3] = {hi.x, hi.y, hi.z};
    const float os[3] = {o.x, o.y, o.z}, ids[3] = {invD.x, invD.y, invD.z};
    for (int a = 0; a < 3; ++a) {
        float tn = (los[a] - os[a]) * ids[a], tf = (his[a] - os[a]) * ids[a];
        if (tn > tf) std::swap(tn, tf);
        if (std::isnan(tn)) tn = -INFINITY;  // 0 * inf on a flat box face: treat the slab as open
        if (std::isnan(tf)) tf = INFINITY;
        t0 = std::max(t0, tn);
        t1 = std::min(t1, tf);
        if (t0 > t1) return false;
    }
    return true;
}

static void consider(const Triangle& tri, vec3 o, vec3 d, Hit& best) {
    const float t = intersect(tri, o, d);
    if (t > 0 && (!best.hit || t < best.t)) best = {true, t, tri.primId};
}

Hit traceBvh(const Bvh& bvh, vec3 o, vec3 d) {
    Hit best;
    if (bvh.nodes.empty()) return best;
    const vec3 invD = {1.0f / d.x, 1.0f / d.y, 1.0f / d.z};
    std::vector<uint32_t> stack = {0};
    while (!stack.empty()) {
        const BvhNode& n = bvh.nodes[stack.back()];
        stack.pop_back();
        if (!hitsBox(n.lo, n.hi, o, invD, best.hit ? best.t : INFINITY)) continue;
        if (n.isLeaf())
            for (uint32_t t = n.triStart; t < n.triStart + n.triCount; ++t) consider(bvh.tris[t], o, d, best);
        else
            for (uint32_t c : n.children) stack.push_back(c);
    }
    return best;
}

Hit traceBruteForce(const std::vector<Triangle>& tris, vec3 o, vec3 d) {
    Hit best;
    for (const Triangle& t : tris) consider(t, o, d, best);
    return best;
}

static void statsOf(const Bvh& bvh, uint32_t i, uint32_t depth, BvhStats& s, double& children, double& leafTris) {
    const BvhNode& n = bvh.nodes[i];
    s.maxDepth = std::max(s.maxDepth, depth);
    if (n.isLeaf()) {
        ++s.leaves;
        leafTris += n.triCount;
        return;
    }
    ++s.internalNodes;
    children += n.children.size();
    for (uint32_t c : n.children) statsOf(bvh, c, depth + 1, s, children, leafTris);
}

BvhStats bvhStats(const Bvh& bvh) {
    BvhStats s;
    if (bvh.nodes.empty()) return s;
    double children = 0, leafTris = 0;
    statsOf(bvh, 0, 0, s, children, leafTris);
    s.avgChildren = s.internalNodes ? children / s.internalNodes : 0;
    s.avgLeafSize = s.leaves ? leafTris / s.leaves : 0;
    return s;
}

}  // namespace ttu
