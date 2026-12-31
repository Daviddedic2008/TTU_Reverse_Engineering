// Morton codes and the sorted order of the triangles (PLOC-CPU clusters in this order).
#pragma once
#include <cstdint>
#include <vector>

#include "../rt_format/geometry.hpp"

namespace ttu {

// 63-bit Morton code (21 bits per axis, interleaved x y z) of a point in [0, 1]^3.
uint64_t morton63(float x, float y, float z);

struct MortonKey {
    uint64_t code;   // Morton code of the triangle's centroid
    uint32_t index;  // the triangle's position in the input
};

// One key per triangle, from its centroid normalized to the centroids' bounding box,
// sorted by (code, index). Equal codes are allowed; the index keeps the order total.
std::vector<MortonKey> sortedMortonKeys(const std::vector<Triangle>& tris);

}  // namespace ttu
