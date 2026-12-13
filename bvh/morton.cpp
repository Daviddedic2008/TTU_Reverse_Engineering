#include "morton.hpp"

#include <algorithm>

namespace ttu {

// Spreads the low 21 bits of x so there are two zero bits between each: ...b2 00 b1 00 b0.
static uint64_t expandBits21(uint64_t x) {
    x &= 0x1fffff;
    x = (x | x << 32) & 0x1f00000000ffffull;
    x = (x | x << 16) & 0x1f0000ff0000ffull;
    x = (x | x << 8) & 0x100f00f00f00f00full;
    x = (x | x << 4) & 0x10c30c30c30c30c3ull;
    x = (x | x << 2) & 0x1249249249249249ull;
    return x;
}

static uint64_t quantize21(float v) {
    const float scaled = v * 2097152.0f;  // 2^21
    return (uint64_t)std::min(std::max(scaled, 0.0f), 2097151.0f);
}

uint64_t morton63(float x, float y, float z) {
    return (expandBits21(quantize21(x)) << 2) | (expandBits21(quantize21(y)) << 1) | expandBits21(quantize21(z));
}

std::vector<MortonKey> sortedMortonKeys(const std::vector<Triangle>& tris) {
    // Normalize centroids to their own bounding box (not the triangles' box): full code
    // resolution goes to where the triangles actually are.
    Aabb cb;
    for (const Triangle& t : tris) cb.grow(centroid(t));
    const vec3 extent = cb.hi - cb.lo;
    const vec3 inv = {extent.x > 0 ? 1.0f / extent.x : 0.0f, extent.y > 0 ? 1.0f / extent.y : 0.0f,
                      extent.z > 0 ? 1.0f / extent.z : 0.0f};

    std::vector<MortonKey> keys(tris.size());
    for (uint32_t i = 0; i < tris.size(); ++i) {
        const vec3 c = centroid(tris[i]) - cb.lo;
        keys[i] = {morton63(c.x * inv.x, c.y * inv.y, c.z * inv.z), i};
    }
    std::sort(keys.begin(), keys.end(), [](const MortonKey& a, const MortonKey& b) {
        return a.code != b.code ? a.code < b.code : a.index < b.index;
    });
    return keys;
}

}  // namespace ttu
