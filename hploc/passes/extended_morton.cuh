#pragma once
// Pass: extended Morton codes (option extendedMorton). Replaces the plain 30-bit code in
// mortonCode<true> (kernels/setup.cuh); nothing else changes.
#include "../kernels/common.cuh"

namespace ttu::hploc {

// Extended Morton code (30 bits) after HIPRT's computeExtendedMortonCode (MIT, AMD 2024): the
// longer axes of a non-cubic scene get leading "prebits" so cells come out closer to cubes,
// instead of 10 bits on every axis. Bits interleave longest axis first.
__device__ __forceinline__ uint32_t expandBits2D(uint32_t v) {
    v &= 0x0000ffff;
    v = (v ^ (v << 8)) & 0x00ff00ff;
    v = (v ^ (v << 4)) & 0x0f0f0f0f;
    v = (v ^ (v << 2)) & 0x33333333;
    v = (v ^ (v << 1)) & 0x55555555;
    return v;
}
__device__ __forceinline__ uint32_t expandBits3D(uint32_t v) {
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}
__device__ uint32_t extendedMorton30(const float p[3], const float e[3]) {
    const int numMortonBits = 30;
    int sa[3], pre[3];  // start axes (longest first) and prebits, as HIPRT's startAxis/numPrebits
    auto lg = [](float a, float b) { return (int)log2f(a / b); };
    if (e[0] < e[1]) {
        if (e[0] < e[2]) {
            if (e[1] < e[2]) { sa[0] = 2; pre[0] = lg(e[2], e[1]); sa[1] = 1; pre[1] = lg(e[1], e[0]); sa[2] = 0; pre[2] = lg(e[2], e[0]); }
            else { sa[0] = 1; pre[0] = lg(e[1], e[2]); sa[1] = 2; pre[1] = lg(e[2], e[0]); sa[2] = 0; pre[2] = lg(e[1], e[0]); }
        } else { sa[0] = 1; pre[0] = lg(e[1], e[0]); sa[1] = 0; pre[1] = lg(e[0], e[2]); sa[2] = 2; pre[2] = lg(e[1], e[2]); }
    } else {
        if (e[1] < e[2]) {
            if (e[0] < e[2]) { sa[0] = 2; pre[0] = lg(e[2], e[0]); sa[1] = 0; pre[1] = lg(e[0], e[1]); sa[2] = 1; pre[2] = lg(e[2], e[1]); }
            else { sa[0] = 0; pre[0] = lg(e[0], e[2]); sa[1] = 2; pre[1] = lg(e[2], e[1]); sa[2] = 1; pre[2] = lg(e[0], e[1]); }
        } else { sa[0] = 0; pre[0] = lg(e[0], e[1]); sa[1] = 1; pre[1] = lg(e[1], e[2]); sa[2] = 2; pre[2] = lg(e[0], e[2]); }
    }
    int swap = pre[2] - (pre[0] + pre[1]);
    pre[0] = min(pre[0], numMortonBits);
    pre[1] = min(pre[1] * 2, numMortonBits - pre[0]) / 2;
    int preSum = pre[0] + pre[1] * 2;
    if (preSum != numMortonBits) preSum += swap; else swap = 0;
    int nb[3];
    nb[2] = e[sa[2]] != 0.0f ? max(0, (numMortonBits - preSum) / 3) : 0;
    if (swap > 0) {
        nb[0] = max(0, (numMortonBits - nb[2] - preSum) / 2 + pre[1] + pre[0] + 1);
        nb[1] = numMortonBits - nb[0] - nb[2];
    } else {
        nb[1] = max(0, (numMortonBits - nb[2] - preSum) / 2 + pre[1]);
        nb[0] = numMortonBits - nb[1] - nb[2];
    }
    uint32_t ac[3];
    for (int k = 0; k < 3; ++k)
        ac[k] = min((uint32_t)fmaxf(p[sa[k]] * (float)(1u << nb[k]), 0.0f), (1u << nb[k]) - 1);
    uint32_t code = 0, d0 = 0, d1 = 0;
    if (preSum > 0) {
        nb[0] -= pre[0];
        code = ac[0] & (((1u << pre[0]) - 1) << nb[0]);
        code >>= nb[0];
        code <<= pre[1] * 2;
        nb[0] -= pre[1];
        nb[1] -= pre[1];
        uint32_t t0 = (ac[0] & (((1u << pre[1]) - 1) << nb[0])) >> nb[0];
        uint32_t t1 = (ac[1] & (((1u << pre[1]) - 1) << nb[1])) >> nb[1];
        code |= expandBits2D(t0) * 2 + expandBits2D(t1);
        if (swap > 0) {
            code <<= 1;
            nb[0] -= 1;
            code |= (ac[0] & (1u << nb[0])) >> nb[0];
        }
        code <<= nb[0] + nb[1] + nb[2];
        ac[0] &= (1u << nb[0]) - 1;
        ac[1] &= (1u << nb[1]) - 1;
        if (swap > 0) { d0 = nb[1] - nb[0]; ac[0] <<= d0; d1 = nb[1] - nb[2]; ac[2] <<= d1; }
        else { d0 = nb[0] - nb[1]; ac[1] <<= d0; d1 = nb[0] - nb[2]; ac[2] <<= d1; }
    }
    if (nb[2] == 0) {
        code |= expandBits2D(ac[0]) * 2 + expandBits2D(ac[1]);
    } else {
        const uint32_t x = ac[0] ? expandBits3D(ac[0]) : 0, y = ac[1] ? expandBits3D(ac[1]) : 0, z = ac[2] ? expandBits3D(ac[2]) : 0;
        code |= (swap > 0 ? y * 4 + x * 2 + z : x * 4 + y * 2 + z) >> (d0 + d1);
    }
    return code;
}

}  // namespace ttu::hploc
