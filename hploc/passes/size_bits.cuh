#pragma once
// Pass: size bits (option sizeBitsPos >= 0), after Vinkler, Bittner & Havran 2017 (extended Morton
// codes). Three bits of triangle size class go into the sort key, so triangles of very different
// sizes sort apart: the big ones gather in their own Morton ranges and merge high up, instead of
// inflating the boxes of their small neighbours. Replaces the key kernel.
//
// Key (30 bits): the 27-bit Morton code (9 bits per axis), with the size class inserted after its
// top `pos` bits. Size class: 0 = a triangle as large as the scene, one class per factor 4 smaller
// (diagonal ratio), 7 = everything 4^7 and more below the scene.
// kBitWidth (option sizeBitsWidth): the class from the triangle's float bit width instead, the
// quantity that sizes the vertex fields of a leaf block (vertices are stored as the bits that
// differ from the block's anchor): w = highest differing bit + 1 over its 3 vertices and 3 axes;
// class 0 = w >= 26 (vertices differ in exponent bits), one class per 2 bits narrower.
#include "../kernels/setup.cuh"

namespace ttu::hploc {

constexpr int kSizeBits = 3;

template <bool kBitWidth>
__global__ void __launch_bounds__(kBlock) sizeKeyKernel(const float* __restrict__ cen, const Node* __restrict__ nodes, uint32_t n,
                                                        const uint32_t* counters, uint32_t* codes, uint32_t* ids,
                                                        uint32_t* parent, uint64_t* slots, int pos, const float* __restrict__ v) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float c[3] = {cen[3 * (size_t)i], cen[3 * (size_t)i + 1], cen[3 * (size_t)i + 2]};
    const uint32_t spatial = mortonCode<false>(c, counters) >> 3;  // drop the lowest level: 9 bits per axis
    uint32_t cls;
    if constexpr (kBitWidth) {
        const uint32_t* u = reinterpret_cast<const uint32_t*>(v) + 9 * (size_t)i;
        uint32_t d = 0;
        for (int a = 0; a < 3; ++a) d |= (__ldg(u + 3 + a) ^ __ldg(u + a)) | (__ldg(u + 6 + a) ^ __ldg(u + a));
        const int w = 32 - __clz(d);
        cls = (uint32_t)min(max((27 - w) / 2, 0), (1 << kSizeBits) - 1);
    } else {
        const Node nd = nodes[i];                                   // the leaf: the triangle's box
        float scene = 0.0f, tri = 0.0f;
        for (int a = 0; a < 3; ++a) {
            const float e = fromOrdered(counters[cBounds + 3 + a]) - fromOrdered(counters[cBounds + a]), d = nd.hi[a] - nd.lo[a];
            scene += e * e;
            tri += d * d;
        }
        // log4 of the diagonal ratio = log2 of the squared ratio / 4
        const float r = scene / fmaxf(tri, scene * 1e-30f);
        cls = (uint32_t)min(max((int)(0.25f * log2f(fmaxf(r, 1.0f))), 0), (1 << kSizeBits) - 1);
    }
    const int low = 27 - pos;
    codes[i] = ((spatial >> low) << (low + kSizeBits)) | (cls << low) | (spatial & ((1u << low) - 1));
    ids[i] = i;
    parent[i] = kInvalid;
    slots[i] = kInvalid64;
}

}  // namespace ttu::hploc
