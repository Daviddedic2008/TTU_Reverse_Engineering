#pragma once
// Shared by every kernel of the QPLOC builder: constants, the binary node, the counter slots,
// small math. Included only by qploc_builder.cu (one translation unit).
#include <cfloat>
#include <cstdint>

#include "../../rt_format/blas.hpp"

namespace ttu::qploc {

using namespace ttu::layout;

constexpr uint32_t kInvalid = 0xffffffffu;
constexpr uint64_t kInvalid64 = ~0ull;
constexpr uint32_t kFull = 0xffffffffu;
constexpr uint32_t kThreshold = 16;  // merge threshold: half the warp (paper 3.2)
constexpr int kRadius = 8;           // nearest-neighbour search radius (paper 4; 16 measured no better)
// Triangles per wide-tree leaf: the main quality/build-time knob; override with -DQPLOC_MAX_LEAF=n.
// With leaves kept whole in a block (collapse.cuh), 10 beats 8 (rays -0.7%, build -2%, tree -6% on average) and 12 (too many no longer fit one block).
// Limit 12: a block always holds >= 2 triangles, so a 12-triangle leaf spans <= 7 blocks, the
// most a child record can encode (triangleBlocksCovered is 3 bits).
#ifndef QPLOC_MAX_LEAF
#define QPLOC_MAX_LEAF 10
#endif
constexpr uint32_t kMaxLeaf = QPLOC_MAX_LEAF;
static_assert(kMaxLeaf >= 1 && kMaxLeaf <= 12, "a leaf must fit one child record (see above)");
constexpr int kWide = 12;            // children per complet
constexpr int kMortonBits = 32;      // 10 per axis + 2 for the longest sides (mortonCode); equal codes keep index order (stable sort). 60 bits: build +13 to +35%
constexpr int kBlock = 128;
// The binary tree stage runs one warp per block: its warps share nothing, and a block's registers stay held until its
// slowest warp ends. Measured, this stage vs 128 threads: dragon -6.8%, Bistro -5.2%, Power Plant -1.7%
// (64 threads: -4.0 / -2.9 / +0.3%; 64 held to 18 blocks per SM: slower).
constexpr int kTreeBlock = 32;
// Work slots the collapse can use: each slot chain ends in its own complet with > kMaxLeaf triangles
// (internal children always have more), so at most n / (kMaxLeaf + 1) chains, plus the root's.
// FPLOC (ranges): a merge that must stay split (kSplitBit) can have as few as 2 triangles, so at most n / 2 chains.
__host__ __device__ constexpr uint32_t maxSlots(uint32_t n, bool ranges) { return n / (ranges ? 2 : kMaxLeaf + 1) + 1; }
constexpr uint32_t kLeafBit = 0x80000000u;
constexpr uint32_t kBlockUnit = 0xfffffffeu;  // info[] of a triangle block (a complet's: parent | slot << 28, root kInvalid)
constexpr int kMaxRange = 16;        // FPLOC: triangles in one leaf
constexpr uint32_t kSplitBit = 0x80000000u;  // FPLOC, in cnt: a merge that must not become one leaf (badJoin), or has one below it
constexpr float kJoinLimit = 1e-3f;  // FPLOC, badJoin: share of the scene's area. 1e-4: Power Plant rays -1 point, Dragon build +10; 1e-5: 39% more complets, slower rays

// Counter slots in counters_. cAlloc: 128-byte units handed out (complets
// and blocks, root complet = unit 0). The busy ones each have a 128-byte line of their own: one line takes 1.7 billion atomics/s on the RTX 4050.
enum { cBounds = 0, cNodes = 32, cAlloc = 64, cSlots = 96, cTicket = 160, cBlocks = 192, cOverflow = 224, cRanges,  // cRanges: FPLOC's leaves
       cStarts, cChunk, cRefitTicket, cRepack, cRepackTicket,  // refit
       cShards = 256 };
// QPLOC's busiest counters are split, one 128-byte line per kBlocksPerShard running collapse blocks from cShards on: one on the RTX 4050 (140 blocks), more on bigger cards.
// sDone: triangles in finished leaves; sBlocks: blocks written. Only the sum over the shards counts. They only grow, so a sum read while others still add is
// never too high, and sDone's sum reaches n only when every shard has its final value. (Node numbers from one range per SM: binary tree stage +7% to +33%.)
constexpr int kBlocksPerShard = 160;
enum { sDone = 0, sBlocks, sCount };
__host__ __device__ constexpr uint32_t shardAt(uint32_t s) { return cShards + 32 * s; }
__device__ __forceinline__ uint32_t myShard(uint32_t shards) {
    uint32_t sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    return sm % shards;
}

// Binary node, 32 bytes. Leaves are nodes 0..n-1 (node index = left = triangle ID, right =
// kInvalid); internal nodes are n.. in creation order.
struct Node {
    float lo[3], hi[3];
    uint32_t left, right;
};

// QPLOC's merges carry their triangle count in the top 5 bits of both child IDs (IDs need 27: n < 2^26): the exponent and the first 5 mantissa bits
// of the count as a float. Exact up to 63 (leaves need it up to kMaxLeaf), above that rounded to within 1.6%, for the order of the children only.
// (FPLOC: a separate array.)
constexpr uint32_t kIdMask = 0x07ffffffu, kCountBias = 127u << 5;
__device__ __forceinline__ uint32_t packCount(uint32_t c) { return ((__float_as_uint((float)c) + (1u << 17)) >> 18) - kCountBias; }
__device__ __forceinline__ uint32_t countOf(uint32_t left, uint32_t right) {
    return (uint32_t)__uint_as_float(((left >> 27 | right >> 27 << 5) + kCountBias) << 18);
}

__device__ __forceinline__ uint32_t orderedBits(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float fromOrdered(uint32_t u) {
    return __uint_as_float((u & 0x80000000u) ? (u & 0x7fffffffu) : ~u);
}
__device__ __forceinline__ float halfArea(const float lo[3], const float hi[3]) {
    const float dx = hi[0] - lo[0], dy = hi[1] - lo[1], dz = hi[2] - lo[2];
    return dx * dy + dy * dz + dz * dx;
}
// FPLOC's join rule: would one leaf of two groups make rays test much more? Work = half area x triangles; the joined box u and groups a (ta triangles), b (tb) against
// the two apart. The limit is a share of the scene's half area, so only the few worst joins are refused (large triangles next to small ones). Against no rule
// (Dragon / Bistro / Power Plant): build +4.3 / +2.6 / +2.0%, rays -0.1 / -6.0 / -0.6%.
__device__ __forceinline__ float sceneHalfArea(const uint32_t* counters) {  // (the box around the centroids)
    float lo[3], hi[3];
    for (int a = 0; a < 3; ++a) { lo[a] = fromOrdered(counters[cBounds + a]); hi[a] = fromOrdered(counters[cBounds + 3 + a]); }
    return halfArea(lo, hi);
}
__device__ __forceinline__ bool badJoin(float u, float a, uint32_t ta, float b, uint32_t tb, float scene) {
    return u * (ta + tb) - a * ta - b * tb > kJoinLimit * scene;
}
__device__ __forceinline__ uint32_t spread10(uint32_t v) {  // 10 bits -> every third of 30
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}
template <bool kCounts>  // the IDs carry a count (packCount)
__device__ __forceinline__ uint2 childrenOf(const Node* nodes, uint32_t v) {  // (left, right)
    const uint2 c = *reinterpret_cast<const uint2*>(reinterpret_cast<const char*>(nodes + v) + 24);
    return kCounts ? make_uint2(c.x & kIdMask, c.y & kIdMask) : c;
}
__device__ __forceinline__ void storeNode(Node* nodes, uint32_t i, const float lo[3], const float hi[3], uint32_t left) {
    float4* dst = reinterpret_cast<float4*>(nodes + i);
    dst[0] = make_float4(lo[0], lo[1], lo[2], hi[0]);
    dst[1] = make_float4(hi[1], hi[2], __uint_as_float(left), __uint_as_float(kInvalid));
}
__device__ __forceinline__ void triBox(const float* t, float lo[3], float hi[3]) {
    for (int a = 0; a < 3; ++a) {
        lo[a] = fminf(t[a], fminf(t[3 + a], t[6 + a]));
        hi[a] = fmaxf(t[a], fmaxf(t[3 + a], t[6 + a]));
    }
}
// Box of a triangle from its vertices: QPLOC's binary tree stores merges only. kIdx: indexed input (vix: 3 vertex indices per triangle).
template <bool kIdx>
__device__ __forceinline__ void leafBox(const float* __restrict__ v, const uint32_t* __restrict__ vix, uint32_t i, float lo[3], float hi[3]) {
    float t[9];
    if constexpr (kIdx) {
        uint32_t j[3];
        for (int k = 0; k < 3; ++k) j[k] = __ldg(vix + 3 * (size_t)i + k);
        for (int k = 0; k < 3; ++k) for (int a = 0; a < 3; ++a) t[3 * k + a] = __ldg(v + 3 * (size_t)j[k] + a);
    } else {
        for (int k = 0; k < 9; ++k) t[k] = __ldg(v + 9 * (size_t)i + k);
    }
    triBox(t, lo, hi);
}

// Stages the block's triangles (9 floats each) in shared memory with coalesced 16-byte loads and
// returns this thread's triangle (stride 9 words: conflict-free).
__device__ const float* stageTriangles(const float* __restrict__ v, uint32_t n, float* sh) {
    const uint32_t first = blockIdx.x * kBlock;
    const uint32_t nf = 9 * min((uint32_t)kBlock, n - first);
    const float* src = v + 9 * (size_t)first;
    uint32_t done = 0;
    if ((reinterpret_cast<uintptr_t>(src) & 15) == 0) {
        done = nf & ~3u;
        for (uint32_t i = threadIdx.x; i < done / 4; i += kBlock)
            reinterpret_cast<float4*>(sh)[i] = __ldg(reinterpret_cast<const float4*>(src) + i);
    }
    for (uint32_t i = done + threadIdx.x; i < nf; i += kBlock) sh[i] = __ldg(src + i);
    __syncthreads();
    return sh + 9 * threadIdx.x;
}

}  // namespace ttu::qploc
