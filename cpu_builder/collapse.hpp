// Last step of PLOC-CPU: collapse its binary tree into the wide BvhNode tree.
#pragma once
#include <cstdint>
#include <vector>

#include "binary_tree.hpp"
#include "bvh.hpp"

namespace ttu {

// Writes the wide tree into `out` (out[0] = root). Leaves always cover a contiguous sorted range
// of at most options.maxLeafSize triangles; children are ordered by sorted position.
//
// SAH-optimal: Ylitie, Karras, Laine 2017, "Efficient Incoherent Ray Traversal
//   on GPUs Through Compressed Wide BVHs". Dynamic programming over the binary tree finds, for every
//   subtree and every slot count 1..maxChildren, the cheapest way to represent it, under the SAH cost
//     area(node) * nodeCost            for every wide node
//     area(leaf) * triCost * count     for every leaf
void collapseToWide(const std::vector<BinaryNode>& binary, const std::vector<Aabb>& leafBoxes,
                    const BuildOptions& options, std::vector<BvhNode>& out);

}  // namespace ttu
