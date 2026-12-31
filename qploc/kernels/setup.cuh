#pragma once
// Stage 1, setup: counters, bounds (the only pass over the vertices), Morton keys.
#include "common.cuh"

namespace ttu::qploc {

__global__ void initKernel(uint32_t* counters, uint32_t n) {  // one block of 32 + shards threads
    if (threadIdx.x >= 32) for (uint32_t k = 0; k < sCount; ++k) counters[shardAt(threadIdx.x - 32) + k] = 0;
    if (threadIdx.x < 3) counters[cBounds + threadIdx.x] = kInvalid;      // min (ordered)
    else if (threadIdx.x < 6) counters[cBounds + threadIdx.x] = 0;        // max (ordered)
    if (threadIdx.x == 6) counters[cNodes] = n;
    if (threadIdx.x == 7) counters[cAlloc] = 1;  // the root complet
    if (threadIdx.x == 8) counters[cSlots] = 1;  // slot 0: the root
    if (threadIdx.x == 9) counters[cPrimsDone] = 0;
    if (threadIdx.x == 10) counters[cTicket] = 0;
    if (threadIdx.x == 11) counters[cBlocks] = 0;
    if (threadIdx.x == 13) counters[cStage] = 0;
    if (threadIdx.x == 12) counters[cOverflow] = 0;
}

// The only pass over the vertices: centroid bounds, and each triangle's leaf node and centroid
// written for the key pass (it then reads 12 bytes a triangle, not 36).
// kIdx: indexed input (ix: 3 vertex indices per triangle into v, 3 floats per vertex).
template <bool kIdx>
__global__ void __launch_bounds__(kBlock) boundsKernel(const float* __restrict__ v, uint32_t n, uint32_t* counters,
                                                       Node* nodes, float* cen, const uint32_t* __restrict__ ix) {
    __shared__ __align__(16) float sh[kIdx ? 1 : 9 * kBlock];
    __shared__ float sb[6][kBlock / 32];
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    float tl[9];
    const float* t = tl;
    if constexpr (kIdx) {
        if (i < n)
            for (int k = 0; k < 3; ++k) {
                const uint32_t j = __ldg(ix + 3 * (size_t)i + k);
                for (int a = 0; a < 3; ++a) tl[3 * k + a] = __ldg(v + 3 * (size_t)j + a);
            }
    } else {
        t = stageTriangles(v, n, sh);
    }
    float c[3] = {FLT_MAX, FLT_MAX, FLT_MAX}, C[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    if (i < n) {
        float lo[3], hi[3];
        triBox(t, lo, hi);
        for (int a = 0; a < 3; ++a) c[a] = C[a] = 0.5f * (lo[a] + hi[a]);
        if (nodes) storeNode(nodes, i, lo, hi, i);
        for (int a = 0; a < 3; ++a) cen[3 * (size_t)i + a] = c[a];
    }
    for (int a = 0; a < 3; ++a)
        for (int o = 16; o; o >>= 1) {
            c[a] = fminf(c[a], __shfl_xor_sync(kFull, c[a], o));
            C[a] = fmaxf(C[a], __shfl_xor_sync(kFull, C[a], o));
        }
    if ((threadIdx.x & 31) == 0) for (int a = 0; a < 3; ++a) { sb[a][threadIdx.x >> 5] = c[a]; sb[3 + a][threadIdx.x >> 5] = C[a]; }
    __syncthreads();
    if (threadIdx.x < 6) {  // one atomic per bound and block
        const uint32_t k = threadIdx.x;
        float b = sb[k][0];
        for (int w = 1; w < kBlock / 32; ++w) b = k < 3 ? fminf(b, sb[k][w]) : fmaxf(b, sb[k][w]);
        if (k < 3) atomicMin(&counters[cBounds + k], orderedBits(b)); else atomicMax(&counters[cBounds + k], orderedBits(b));
    }
}

// 32-bit Morton code of point c in the centroid bounds. The first 2 bits halve the longest side, twice (the second time whichever is longest
// then); the other 30 are 10 per axis inside that part, x highest of each triple. The sort's 4 passes of 8 bits take 32 as fast as 30.
__device__ __forceinline__ uint32_t mortonCode(const float c[3], const uint32_t* counters) {
    float u[3], side[3];
    for (int a = 0; a < 3; ++a) {
        const float lo = fromOrdered(counters[cBounds + a]);
        side[a] = fromOrdered(counters[cBounds + 3 + a]) - lo;
        u[a] = side[a] > 0 ? fminf(fmaxf((c[a] - lo) / side[a], 0.0f), 1.0f) : 0.5f;
    }
    uint32_t code = 0;
    for (int k = 0; k < 2; ++k) {
        const int a = side[0] >= side[1] ? (side[0] >= side[2] ? 0 : 2) : (side[1] >= side[2] ? 1 : 2);
        const bool up = u[a] >= 0.5f;
        code = code << 1 | (uint32_t)up;
        u[a] = 2 * u[a] - (up ? 1.0f : 0.0f);
        side[a] *= 0.5f;
    }
    code <<= 30;
    for (int a = 0; a < 3; ++a) code |= spread10((uint32_t)fminf(u[a] * 1024.0f, 1023.0f)) << (2 - a);
    return code;
}

// Morton code + index for the sort; also resets the binary tree's parent array and the work slots.
__global__ void __launch_bounds__(kBlock) keyKernel(const float* __restrict__ cen, uint32_t n, const uint32_t* counters,
                                                    uint32_t* codes, uint32_t* ids, uint32_t* parent, uint64_t* slots) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float c[3] = {cen[3 * (size_t)i], cen[3 * (size_t)i + 1], cen[3 * (size_t)i + 2]};
    codes[i] = mortonCode(c, counters);
    ids[i] = i;
    parent[i] = kInvalid;
    if (i < maxSlots(n)) slots[i] = kInvalid64;  // only the usable slots (setup -6 to -8%)
}

}  // namespace ttu::qploc
