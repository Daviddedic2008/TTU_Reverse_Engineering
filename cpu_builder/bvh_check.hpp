// Checking tools for the simple BVH: structural validation and a CPU ray trace to compare
// against brute force. Not used by the builder or the encoder.
#pragma once
#include <string>
#include <vector>

#include "bvh.hpp"

namespace ttu {

// Returns "" if the tree is consistent, otherwise a description of the first problem found:
// every triangle in exactly one leaf, every node reached once, child boxes inside their parent,
// leaf boxes containing their triangles, child and leaf counts within the options.
std::string validateBvh(const Bvh& bvh, const BuildOptions& options);

struct Hit {
    bool hit = false;
    float t = 0;
    uint32_t primId = 0;
};

// Closest hit along orig + t*dir, t > 0 (both faces count).
Hit traceBvh(const Bvh& bvh, vec3 orig, vec3 dir);
Hit traceBruteForce(const std::vector<Triangle>& tris, vec3 orig, vec3 dir);

// Tree shape for printing.
struct BvhStats {
    uint32_t internalNodes = 0, leaves = 0, maxDepth = 0;
    double avgChildren = 0, avgLeafSize = 0;
};
BvhStats bvhStats(const Bvh& bvh);

}  // namespace ttu
