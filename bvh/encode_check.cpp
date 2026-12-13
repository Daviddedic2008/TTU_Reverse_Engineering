#include "encode_check.hpp"

#include <cmath>
#include <cstring>
#include <map>
#include <utility>

namespace ttu {

using namespace layout;

static uint32_t getBits(const uint8_t* p, uint32_t bit, uint32_t n) {
    uint64_t v = 0;
    for (uint32_t i = 0; i < n; ++i) v |= uint64_t((p[(bit + i) / 8] >> ((bit + i) % 8)) & 1) << i;
    return uint32_t(v);
}
static float fromBits(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint32_t toBits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

std::vector<Triangle> decodeTriangleBlock(const TriangleBlock& b) {
    const TriangleBlockHeader& h = b.header;
    const uint32_t n = h.trianglesMinus1 + 1, w = h.primBitsMinus1 + 1;
    const uint32_t k[3] = {h.kxMinus1 + 1u, h.kyMinus1 + 1u, h.kzMinus1 + 1u};

    std::vector<uint32_t> idx = {0, 1, 2};
    uint32_t maxIndex = 2;
    for (uint32_t t = 1; t < n; ++t) {
        const uint32_t e = getBits(b.payload, kPayloadTriTop - kTriEntryBits * t, kTriEntryBits);
        for (uint32_t s : {kTriI0Shift, kTriI1Shift, kTriI2Shift}) {
            idx.push_back((e >> s) & 15);
            maxIndex = std::max(maxIndex, idx.back());
        }
    }

    const uint32_t anchor[3] = {toBits(b.vx), toBits(b.vy), toBits(b.vz)};
    std::vector<vec3> pool = {{b.vx, b.vy, b.vz}};
    uint32_t bit = 0;
    for (uint32_t v = 1; v <= maxIndex; ++v) {
        float c[3];
        for (int a = 0; a < 3; ++a) {
            const uint32_t mask = (k[a] == 32 ? 0xffffffffu : ((1u << k[a]) - 1)) << h.shift;
            c[a] = fromBits((anchor[a] & ~mask) | ((getBits(b.payload, bit, k[a]) << h.shift) & mask));
            bit += k[a];
        }
        pool.push_back({c[0], c[1], c[2]});
    }

    std::vector<Triangle> tris(n);
    const uint32_t primTop = kPayloadTriTop - kTriEntryBits * (n - 1);
    const uint32_t lowMask = w == 32 ? 0xffffffffu : ((1u << w) - 1);
    for (uint32_t t = 0; t < n; ++t) {
        for (int c = 0; c < 3; ++c) tris[t].v[c] = pool[idx[t * 3 + c]];
        const uint32_t base = b.triangle0PrimId & ((1u << primIdBits(b.primIdClass)) - 1);
        tris[t].primId = t == 0 ? base : ((base & ~lowMask) | getBits(b.payload, primTop - t * w, w));
    }
    return tris;
}

static float intersect(const Triangle& tri, vec3 o, vec3 d) {  // same as bvh_check.cpp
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

static bool hitsBox(const float lo[3], const float hi[3], vec3 o, vec3 invD, float tMax) {
    float t0 = 0, t1 = tMax;
    const float os[3] = {o.x, o.y, o.z}, ids[3] = {invD.x, invD.y, invD.z};
    for (int a = 0; a < 3; ++a) {
        float tn = (lo[a] - os[a]) * ids[a], tf = (hi[a] - os[a]) * ids[a];
        if (tn > tf) std::swap(tn, tf);
        if (std::isnan(tn)) tn = -INFINITY;
        if (std::isnan(tf)) tf = INFINITY;
        t0 = std::max(t0, tn);
        t1 = std::min(t1, tf);
        if (t0 > t1) return false;
    }
    return true;
}

Hit traceEncoded(const EncodedBlas& blas, vec3 o, vec3 d) {
    Hit best;
    if (blas.numComplets == 0) return best;
    const InternalNode* nodes = reinterpret_cast<const InternalNode*>(blas.bytes.data());
    const TriangleBlock* blocks = reinterpret_cast<const TriangleBlock*>(blas.bytes.data() + blas.leafSectionOffset);
    std::map<uint32_t, std::vector<Triangle>> decoded;  // block index -> its triangles
    auto blockTris = [&](uint32_t b) -> const std::vector<Triangle>& {
        auto it = decoded.find(b);
        if (it == decoded.end()) it = decoded.emplace(b, decodeTriangleBlock(blocks[b])).first;
        return it->second;
    };
    const vec3 invD = {1.0f / d.x, 1.0f / d.y, 1.0f / d.z};

    std::vector<uint32_t> stack = {0};
    while (!stack.empty()) {
        const uint32_t c = stack.back();
        stack.pop_back();
        const InternalNode& n = nodes[c];
        const float origin[3] = {n.cx, n.cy, n.cz};
        const uint8_t ex[3] = {n.ex, n.ey, n.ez};
        float step[3];
        for (int a = 0; a < 3; ++a) step[a] = ex[a] ? std::ldexp(1.0f, ex[a] - 135) : 0.0f;

        // Leaf runs start at the leaf window and chain through the end markers in slot order.
        uint32_t posBlock = (uint32_t)(((int64_t)c * 128 + (int32_t)n.leafWindowOffset - blas.leafSectionOffset) / 128);
        uint32_t posTri = n.firstTriangleInLeaf;
        uint32_t internalRank = 0;

        for (int s = 0; s < 12; ++s) {
            const ChildRecord& r = n.childRecords[s];
            const uint8_t q[6] = {r.xlo, r.xhi, r.ylo, r.yhi, r.zlo, r.zhi};
            if (q[0] > q[1] || q[2] > q[3] || q[4] > q[5]) continue;  // empty slot
            float lo[3], hi[3];
            for (int a = 0; a < 3; ++a) {
                lo[a] = origin[a] + q[2 * a] * step[a];
                hi[a] = origin[a] + (q[2 * a + 1] + 1) * step[a];
            }
            const bool leaf = r.endTriangleIdx != 0 || r.triangleBlocksCovered != 0;
            const bool hit = hitsBox(lo, hi, o, invD, best.hit ? best.t : INFINITY);

            if (!leaf) {
                const uint32_t child = c + (int32_t)n.childGroupOffset + internalRank++;
                if (hit) stack.push_back(child);
                continue;
            }
            const uint32_t endBlock = posBlock + r.triangleBlocksCovered, endTri = r.endTriangleIdx;
            while (posBlock != endBlock || posTri != endTri) {
                const std::vector<Triangle>& tris = blockTris(posBlock);
                if (posTri >= tris.size()) { ++posBlock; posTri = 0; continue; }
                if (hit) {
                    const float t = intersect(tris[posTri], o, d);
                    if (t > 0 && (!best.hit || t < best.t)) best = {true, t, tris[posTri].primId};
                }
                ++posTri;
            }
        }
    }
    return best;
}

}  // namespace ttu
