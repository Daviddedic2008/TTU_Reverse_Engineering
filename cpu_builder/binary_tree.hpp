// The binary tree PLOC-CPU builds before collapseToWide turns it into the 12-wide tree.
#pragma once
#include <cstdint>
#include <vector>

#include "../rt_format/geometry.hpp"

namespace ttu {

// n - 1 internal nodes over n sorted positions (leaf i = sorted position i); node 0 is the root.
// Every node covers a contiguous range [first, last] of sorted positions.
struct BinaryNode {
    uint32_t child[2];       // index of an internal node, or a leaf (sorted position)
    bool childIsLeaf[2];
    uint32_t first, last;    // sorted positions covered, inclusive
    Aabb box;
};

}  // namespace ttu
