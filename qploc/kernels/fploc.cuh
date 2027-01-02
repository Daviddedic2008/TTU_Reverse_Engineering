#pragma once
// FPLOC (fast PLOC): the leaves come straight from the Morton order, before any tree; the binary tree stage and the collapse then
// work on whole leaves (4 to 5 triangles on average), not on single triangles.
//
// The implicit LBVH's ranges grow inside each warp's 32 sorted triangles: a range and the neighbour with the nearer Morton code join if the result still fits one
// triangle block (16 triangles, 16 vertices, 864 payload bits) and rays would not test much more (badJoin, common.cuh). A refused pair ends both, and every finished range is a leaf (Node: left = its first sorted
// position, right = kInvalid; cnt = its triangles). A range keeps one of its vertices and the bits in which any other differs from it, so two ranges combine with OR
// and XOR. The leaves are numbered in Morton order by a look-back scan over the blocks (status: bits 31-30 = 1 count, 2 = running total).
// Plain triangles: vertices are compared by a 32-bit hash. Two that wrongly match can only make a leaf that needs a second block.
#include "binary_tree.cuh"
#include "collapse.cuh"

namespace ttu::qploc {

template <bool kIdx>
__global__ void __launch_bounds__(kBlock)
rangeKernel(const uint32_t* __restrict__ codes, const uint32_t* __restrict__ ids, Node* nodes, uint32_t* cnt, uint32_t* lists, uint32_t* itemCodes, uint32_t* status,
           uint32_t* counters, uint32_t n, const float* __restrict__ v, const uint32_t* __restrict__ vix) {
    __shared__ uint32_t sN[kBlock / 32 + 1];
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5, ltMask = (1u << lane) - 1, i = blockIdx.x * kBlock + threadIdx.x;
    const bool in = i < n;
    const float scene = sceneHalfArea(counters);
    float lo[3] = {}, hi[3] = {};
    uint32_t an[3] = {}, df[3] = {}, pd = 0, prim = 0, j[3] = {kInvalid - 1, kInvalid - 2, kInvalid - 3};
    uint64_t dl = kInvalid64, dr = kInvalid64;
    if (in) {
        prim = __ldg(ids + i);
        float q[9];
        if constexpr (kIdx) {
            for (int k = 0; k < 3; ++k) j[k] = __ldg(vix + 3 * (size_t)prim + k);
            for (int k = 0; k < 3; ++k) for (int a = 0; a < 3; ++a) q[3 * k + a] = __ldg(v + 3 * (size_t)j[k] + a);
        } else {
            for (int k = 0; k < 9; ++k) q[k] = __ldg(v + 9 * (size_t)prim + k);
            for (int k = 0; k < 3; ++k) {  // a hash of the position stands in for the vertex ID
                uint32_t h = __float_as_uint(q[3 * k]) * 0x9E3779B1u + __float_as_uint(q[3 * k + 1]) * 0x85EBCA77u + __float_as_uint(q[3 * k + 2]) * 0xC2B2AE3Du;
                h ^= h >> 15; j[k] = h * 0x2545F491u;
            }
        }
        triBox(q, lo, hi);
        for (int a = 0; a < 3; ++a) { an[a] = __float_as_uint(q[a]); df[a] = (__float_as_uint(q[3 + a]) ^ an[a]) | (__float_as_uint(q[6 + a]) ^ an[a]); }
        if (i) dl = delta(codes, i - 1);
        if (i + 1 < n) dr = delta(codes, i);
    }
    // Per corner: the last earlier triangle with the same vertex (its own for a repeat inside the triangle; -1: none in reach). A range starting at L has as many
    // distinct vertices as it has corners whose last use lies before L.
    int pv[3] = {-1, j[1] == j[0] ? (int)lane : -1, j[2] == j[0] || j[2] == j[1] ? (int)lane : -1};
#pragma unroll
    for (int d = 1; d < 16; ++d) {
        const uint32_t y0 = __shfl_up_sync(kFull, j[0], d), y1 = __shfl_up_sync(kFull, j[1], d), y2 = __shfl_up_sync(kFull, j[2], d);
        if ((int)lane >= d) for (int c = 0; c < 3; ++c) if (pv[c] < 0 && (j[c] == y0 || j[c] == y1 || j[c] == y2)) pv[c] = lane - d;
    }
    uint32_t head = lane, end = lane;  // my range's first lane; heads: its last lane
    bool isHead = in, open = in;
    while (true) {
        const bool right = open && dr < dl, left = open && !right;
        const uint32_t before = __shfl_sync(kFull, head, (lane - 1) & 31), mate = (right ? end + 1 : before) & 31;
        const uint32_t o = __shfl_sync(kFull, (uint32_t)right | (uint32_t)left << 1 | end << 2, mate);
        const bool pair = (right ? end < 31 && (o & 2) : left && lane > 0 && (o & 1));
        if (!__any_sync(kFull, pair)) break;
        const bool me = pair && right;  // the left range's head decides
        const uint32_t jEnd = o >> 2, myJ = __shfl_sync(kFull, pair ? (right ? lane : mate) : 64u, head);  // the joined range's first lane (64: no join)
        uint32_t bm[3], oa[3], od[3];
        for (int c = 0; c < 3; ++c) bm[c] = __ballot_sync(kFull, in && myJ < 64 && pv[c] < (int)myJ);
        float ol[3], oh[3];
        for (int x = 0; x < 3; ++x) { ol[x] = __shfl_sync(kFull, lo[x], mate); oh[x] = __shfl_sync(kFull, hi[x], mate); oa[x] = __shfl_sync(kFull, an[x], mate); od[x] = __shfl_sync(kFull, df[x], mate); }
        const uint32_t opd = __shfl_sync(kFull, pd, mate), op = __shfl_sync(kFull, prim, mate);
        const uint64_t odr = __shfl_sync(kFull, (unsigned long long)dr, mate);
        bool fits = false;
        if (me) {
            const uint32_t T = jEnd - lane + 1;
            if (T <= (uint32_t)kMaxRange) {
                const uint32_t mask = ((1u << T) - 1) << lane, np = __popc(bm[0] & mask) + __popc(bm[1] & mask) + __popc(bm[2] & mask);
                float ul[3], uh[3];
                uint32_t nd[3], shift, k3[3], w;
                for (int x = 0; x < 3; ++x) { ul[x] = fminf(lo[x], ol[x]); uh[x] = fmaxf(hi[x], oh[x]); nd[x] = df[x] | od[x] | (an[x] ^ oa[x]); }
                const uint32_t npd = pd | opd | (prim ^ op);
                widths(nd, npd, shift, k3, w);
                fits = np <= 16 && (np - 1) * (k3[0] + k3[1] + k3[2]) + 2 + (T - 1) * (kTriEntryBits + w) <= 864
                    && !badJoin(halfArea(ul, uh), halfArea(lo, hi), end - lane + 1, halfArea(ol, oh), jEnd - end, scene);
                if (fits) { for (int x = 0; x < 3; ++x) { lo[x] = ul[x]; hi[x] = uh[x]; df[x] = nd[x]; } pd = npd; end = jEnd; dr = odr; }
            }
        }
        const bool oFits = __shfl_sync(kFull, (int)fits, mate);
        if (pair && !(right ? fits : oFits)) open = false;
        else if (pair && !right) isHead = open = false;
        const uint32_t ok = __shfl_sync(kFull, (int)(right ? fits : oFits), head);
        if (myJ < 64 && ok) head = myJ;
    }
    // ---- number the leaves in order
    const uint32_t hm = __ballot_sync(kFull, isHead);
    if (lane == 0) sN[warp + 1] = __popc(hm);
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t c = 0, at = 0;
        for (int w = 1; w <= kBlock / 32; ++w) c += sN[w];
        volatile uint32_t* st = status;
        const uint32_t b = blockIdx.x;
        if (b) {
            st[b] = 1u << 30 | c;
            for (uint32_t p = b - 1;; --p) {
                uint32_t s;
                while (!((s = st[p]) >> 30)) {}
                at += s & 0x3fffffffu;
                if (s >> 31) break;
            }
        }
        st[b] = 2u << 30 | (at + c);
        if (b == gridDim.x - 1) { counters[cRanges] = at + c; counters[cNodes] = at + c; }
        sN[0] = at;
    }
    __syncthreads();
    if (isHead) {
        uint32_t k = sN[0] + __popc(hm & ltMask);
        for (uint32_t w = 1; w <= warp; ++w) k += sN[w];
        storeNode(nodes, k, lo, hi, i);
        cnt[k] = end - lane + 1; lists[k] = k; itemCodes[k] = __ldg(codes + i);
    }
}

}  // namespace ttu::qploc
