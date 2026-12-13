#pragma once
// Pass: size bits (option sizeBitsPos >= 0), after Vinkler, Bittner & Havran 2017 (extended Morton
// codes). Three bits of triangle size class go into the sort key, so triangles of very different
// sizes sort apart: the big ones gather in their own Morton ranges and merge high up, instead of
// inflating the boxes of their small neighbours. Replaces the key kernel.
//
// Key (30 bits): the 27-bit Morton code (9 bits per axis), with the size class inserted after its
// top `pos` bits. Size class: 0 = a triangle as large as the scene, one class per factor 4 smaller
// (diagonal ratio), 7 = everything 4^7 and more below the scene.
#include "../kernels/setup.cuh"

namespace ttu::hploc {

constexpr int kSizeBits = 3;

__global__ void __launch_bounds__(kBlock) sizeKeyKernel(const float* __restrict__ cen, const Node* __restrict__ nodes, uint32_t n,
                                                        const uint32_t* counters, uint32_t* codes, uint32_t* ids,
                                                        uint32_t* parent, uint64_t* slots, int pos) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float c[3] = {cen[3 * (size_t)i], cen[3 * (size_t)i + 1], cen[3 * (size_t)i + 2]};
    const uint32_t spatial = mortonCode<false>(c, counters) >> 3;  // drop the lowest level: 9 bits per axis
    const Node nd = nodes[i];                                       // the leaf: the triangle's box
    float scene = 0.0f, tri = 0.0f;
    for (int a = 0; a < 3; ++a) {
        const float e = fromOrdered(counters[cBounds + 3 + a]) - fromOrdered(counters[cBounds + a]), d = nd.hi[a] - nd.lo[a];
        scene += e * e;
        tri += d * d;
    }
    // log4 of the diagonal ratio = log2 of the squared ratio / 4
    const float r = scene / fmaxf(tri, scene * 1e-30f);
    const uint32_t cls = (uint32_t)min(max((int)(0.25f * log2f(fmaxf(r, 1.0f))), 0), (1 << kSizeBits) - 1);
    const int low = 27 - pos;
    codes[i] = ((spatial >> low) << (low + kSizeBits)) | (cls << low) | (spatial & ((1u << low) - 1));
    ids[i] = i;
    parent[i] = kInvalid;
    slots[i] = kInvalid64;
}

}  // namespace ttu::hploc
