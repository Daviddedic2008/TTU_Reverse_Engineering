// Encoder: turns the simple Bvh into the TTU BLAS format (complets + leaf blocks).
#pragma once
#include <cstdint>
#include <vector>

#include "../rt_format/blas.hpp"
#include "bvh.hpp"

namespace ttu {

struct EncodedBlas {
    std::vector<uint8_t> bytes;      // complets (root first, at offset 0), then the leaf blocks
    uint32_t numComplets = 0;
    uint32_t numBlocks = 0;
    uint32_t leafSectionOffset = 0;  // = numComplets * 128
};

// Layout rules it follows:
//  - complets in breadth-first order, so every complet's internal children are contiguous;
//  - one triangle stream: complets in that same order, each one's leaf children in slot order;
//  - the stream packed greedily into 128-byte blocks (a block may hold several leaves' triangles).
// If the whole Bvh is one leaf, the root complet gets that leaf as its only child.
// Throws std::runtime_error if a leaf spans more than 8 blocks (keep leaves small).
EncodedBlas encodeBVH(const Bvh& bvh);

}  // namespace ttu
