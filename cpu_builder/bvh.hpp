// The simple, format-independent BVH: what the builder produces and the BLAS encoder consumes.
#pragma once
#include <cstdint>
#include <vector>

#include "../rt_format/geometry.hpp"

namespace ttu {

struct BvhNode {
    vec3 lo, hi;                     // exact bounds of everything below this node
    std::vector<uint32_t> children;  // indices into Bvh::nodes (at most maxChildren); empty for a leaf
    uint32_t triStart = 0;           // leaf only: its triangles are Bvh::tris[triStart, triStart + triCount)
    uint32_t triCount = 0;

    bool isLeaf() const { return triCount > 0; }
};

struct Bvh {
    std::vector<BvhNode> nodes;      // nodes[0] is the root (a leaf if the whole input fits in one)
    std::vector<Triangle> tris;      // the input triangles, reordered so every leaf is one contiguous range
};

struct BuildOptions {
    uint32_t maxChildren = 12;       // children per node (12 = one complet)
    uint32_t maxLeafSize = 4;        // most triangles in one leaf
    float nodeCost = 1.0f;           // SAH cost of visiting one wide node (Optimal collapse)
    float triCost = 0.3f;            // SAH cost of testing one triangle (Optimal collapse)
    float splitBudget = 0.0f;        // presplitTriangles cap, as a fraction of n (0 = no pre-split)
};

// PLOC-CPU (ploc_build.cpp): PLOC binary tree, SAH-optimal collapse to 12-wide.
Bvh buildPLOC(const std::vector<Triangle>& input, const BuildOptions& options = {});

}  // namespace ttu
