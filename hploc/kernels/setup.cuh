#pragma once
// Stage 1, setup: counters, bounds (the only pass over the vertices), Morton keys.
#include "common.cuh"
#include "../passes/extended_morton.cuh"

namespace ttu::hploc {

__global__ void initKernel(uint32_t* counters, uint32_t n) {
    if (threadIdx.x < 3) counters[cBounds + threadIdx.x] = kInvalid;      // min (ordered)
    else if (threadIdx.x < 6) counters[cBounds + threadIdx.x] = 0;        // max (ordered)
    if (threadIdx.x == 6) counters[cNodes] = n;
    if (threadIdx.x == 7) counters[cRefs] = n;
    if (threadIdx.x == 8) counters[cAlloc] = 1;  // the root complet
    if (threadIdx.x == 9) counters[cSlots] = 1;  // slot 0: the root
    if (threadIdx.x == 10) counters[cPrimsDone] = 0;
    if (threadIdx.x == 11) counters[cTicket] = 0;
    if (threadIdx.x == 12) counters[cBlocks] = 0;
    if (threadIdx.x == 13) counters[cOverflow] = 0;
}

// The only pass over the vertices: centroid bounds, and each triangle's leaf node and centroid
// written for the key pass (it then reads 12 bytes a triangle, not 36).
// kIdx: indexed input (ix: 3 vertex indices per triangle into v, 3 floats per vertex).
template <bool kIdx>
__global__ void __launch_bounds__(kBlock) boundsKernel(const float* __restrict__ v, uint32_t n, uint32_t* counters,
                                                       Node* nodes, float* cen, const uint32_t* __restrict__ ix) {
    __shared__ __align__(16) float sh[kIdx ? 1 : 9 * kBlock];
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
        storeNode(nodes, i, lo, hi, i);
        for (int a = 0; a < 3; ++a) cen[3 * (size_t)i + a] = c[a];
    }
    for (int a = 0; a < 3; ++a)
        for (int o = 16; o; o >>= 1) {
            c[a] = fminf(c[a], __shfl_xor_sync(kFull, c[a], o));
            C[a] = fmaxf(C[a], __shfl_xor_sync(kFull, C[a], o));
        }
    if ((threadIdx.x & 31) == 0)
        for (int a = 0; a < 3; ++a) {
            atomicMin(&counters[cBounds + a], orderedBits(c[a]));
            atomicMax(&counters[cBounds + 3 + a], orderedBits(C[a]));
        }
}

// Split-triangle input (HplocRefs): leaf i is a piece with its own clipped box; centroid = box centre.
__global__ void __launch_bounds__(kBlock) refBoundsKernel(const float* __restrict__ boxes, uint32_t n, uint32_t* counters,
                                                          Node* nodes, float* cen) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    float c[3] = {FLT_MAX, FLT_MAX, FLT_MAX}, C[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    if (i < n) {
        float lo[3], hi[3];
        for (int a = 0; a < 3; ++a) { lo[a] = boxes[6 * (size_t)i + a]; hi[a] = boxes[6 * (size_t)i + 3 + a]; }
        for (int a = 0; a < 3; ++a) c[a] = C[a] = 0.5f * (lo[a] + hi[a]);
        storeNode(nodes, i, lo, hi, i);
        for (int a = 0; a < 3; ++a) cen[3 * (size_t)i + a] = c[a];
    }
    for (int a = 0; a < 3; ++a)
        for (int o = 16; o; o >>= 1) {
            c[a] = fminf(c[a], __shfl_xor_sync(kFull, c[a], o));
            C[a] = fmaxf(C[a], __shfl_xor_sync(kFull, C[a], o));
        }
    if ((threadIdx.x & 31) == 0)
        for (int a = 0; a < 3; ++a) {
            atomicMin(&counters[cBounds + a], orderedBits(c[a]));
            atomicMax(&counters[cBounds + 3 + a], orderedBits(C[a]));
        }
}
// Caller-supplied sort keys (HplocRefs::keys) in place of Morton codes.
__global__ void __launch_bounds__(kBlock) givenKeyKernel(const uint32_t* __restrict__ keys, uint32_t n, uint32_t* codes,
                                                         uint32_t* ids, uint32_t* parent, uint64_t* slots) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    codes[i] = keys[i];
    ids[i] = i;
    parent[i] = kInvalid;
    slots[i] = kInvalid64;
}

// 30-bit Morton code of point c in the centroid bounds: 10 bits per axis, x highest of each triple.
// kExtended: the extended code of passes/extended_morton.cuh instead.
template <bool kExtended>
__device__ __forceinline__ uint32_t mortonCode(const float c[3], const uint32_t* counters) {
    if constexpr (kExtended) {
        float p[3], e[3];
        for (int a = 0; a < 3; ++a) {
            const float lo = fromOrdered(counters[cBounds + a]), hi = fromOrdered(counters[cBounds + 3 + a]);
            e[a] = hi - lo;
            p[a] = hi > lo ? (c[a] - lo) / (hi - lo) : 0.5f;
        }
        return extendedMorton30(p, e);
    }
    uint32_t code = 0;
    for (int a = 0; a < 3; ++a) {
        const float lo = fromOrdered(counters[cBounds + a]), hi = fromOrdered(counters[cBounds + 3 + a]);
        const float u = hi > lo ? (c[a] - lo) / (hi - lo) : 0.5f;
        const uint32_t q = (uint32_t)fminf(fmaxf(u * 1024.0f, 0.0f), 1023.0f);
        code |= spread10(q) << (2 - a);
    }
    return code;
}

// Morton code + index for the sort; also resets the H-PLOC parent array and the work slots.
template <bool kExtended>
__global__ void __launch_bounds__(kBlock) keyKernel(const float* __restrict__ cen, uint32_t n, const uint32_t* counters,
                                                    uint32_t* codes, uint32_t* ids, uint32_t* parent, uint64_t* slots) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float c[3] = {cen[3 * (size_t)i], cen[3 * (size_t)i + 1], cen[3 * (size_t)i + 2]};
    codes[i] = mortonCode<kExtended>(c, counters);
    ids[i] = i;
    parent[i] = kInvalid;
    if (i < maxSlots(n)) slots[i] = kInvalid64;  // only the usable slots (setup -6 to -8%)
}

}  // namespace ttu::hploc
