#pragma once
// EXPERIMENT (-DHPLOC_RESORT, env RS_EVERY): stage 3 as unrestricted PLOC. One cluster list for the whole scene, every cluster looks kR neighbours each
// way, all mutual pairs merge, and every RS_EVERY passes the list is sorted again by the Morton codes of the clusters' box centres.
#include "common.cuh"

namespace ttu::hploc {

__device__ __forceinline__ uint64_t spread21(uint64_t v) {
    v = (v | v << 32) & 0x1f00000000ffffull; v = (v | v << 16) & 0x1f0000ff0000ffull; v = (v | v << 8) & 0x100f00f00f00f00full;
    v = (v | v << 4) & 0x10c30c30c30c30c3ull; return (v | v << 2) & 0x1249249249249249ull;
}
__device__ __forceinline__ uint64_t rsKey(const Node& nd, const uint32_t* counters, uint32_t axisBits) {  // axisBits: 10 or 20 bits per axis
    uint64_t code = 0; const float R = (float)(1u << axisBits);
    for (int a = 0; a < 3; ++a) {
        const float lo = fromOrdered(counters[cBounds + a]), hi = fromOrdered(counters[cBounds + 3 + a]);
        const float u = hi > lo ? (0.5f * (nd.lo[a] + nd.hi[a]) - lo) / (hi - lo) : 0.5f;
        code |= spread21((uint64_t)fminf(fmaxf(u * R, 0.0f), R - 1.0f)) << (2 - a);
    }
    return code;
}
__global__ void rsKeyKernel(const Node* nodes, const uint32_t* __restrict__ cl, uint32_t m, const uint32_t* counters, uint32_t axisBits, uint64_t* keys) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    keys[i] = rsKey(nodes[cl[i]], counters, axisBits);
}
// Boxes in list order, so the search reads neighbours side by side.
__global__ void rsGatherKernel(const Node* nodes, const uint32_t* __restrict__ cl, uint32_t m, Node* box) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) box[i] = nodes[cl[i]];
}
// Approximate sort, fused with the gather: only inside windows of W list entries, by counting smaller keys. shift moves the windows (0 or W / 2), so entries can cross.
template <int W>
__global__ void __launch_bounds__(W) rsLocalKernel(const Node* nodes, uint32_t* cl, uint32_t m, const uint32_t* counters, uint32_t axisBits, uint32_t shift, Node* box) {
    __shared__ uint64_t key[W];
    const uint32_t t = threadIdx.x, p = blockIdx.x * W + t, first = blockIdx.x * W; const bool in = p >= shift && p - shift < m;
    uint32_t id = 0; Node nd; uint64_t mine = kInvalid64;
    if (in) { id = cl[p - shift]; nd = nodes[id]; mine = rsKey(nd, counters, axisBits); }
    key[t] = in ? mine : p < shift ? 0 : kInvalid64;
    __syncthreads();  // everyone has read its entry
    if (!in) return;
    uint32_t rank = 0;
    for (uint32_t k = 0; k < W; ++k) rank += key[k] < mine || (key[k] == mine && k < t);  // padding before the list has key 0 and lower lanes, so it stays first
    const uint32_t q = first + rank - shift; cl[q] = id; box[q] = nd;
}
// Cheapest partner; ties by i ^ j. That orders all pairs the same way from both ends, so the best pair of the list is always mutual and every pass merges something.
__global__ void rsSearchKernel(const Node* __restrict__ box, uint32_t m, int radius, uint32_t* nn) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    const Node a = box[i]; float best = FLT_MAX; uint32_t bj = i == 0 ? 1 : i - 1;
    for (int d = -radius; d <= radius; ++d) {
        const int64_t j = (int64_t)i + d;
        if (d == 0 || j < 0 || j >= (int64_t)m) continue;
        const Node b = box[j]; float lo[3], hi[3];
        for (int k = 0; k < 3; ++k) { lo[k] = fminf(a.lo[k], b.lo[k]); hi[k] = fmaxf(a.hi[k], b.hi[k]); }
        const float c = halfArea(lo, hi);
        if (c < best || (c == best && (i ^ (uint32_t)j) < (i ^ bj))) { best = c; bj = (uint32_t)j; }
    }
    nn[i] = bj;
}
__global__ void rsMergeKernel(Node* nodes, uint32_t* cnt, uint32_t n, const Node* __restrict__ box, const uint32_t* __restrict__ nn, uint32_t* cl, uint32_t m, uint32_t* counters, uint32_t* keep) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
    const bool in = i < m; const uint32_t j = in ? nn[i] : 0; const bool mutual = in && nn[j] == i, create = mutual && i < j;
    const uint32_t mask = __ballot_sync(kFull, create); uint32_t base = 0;
    if (lane == 0 && mask) base = atomicAdd(&counters[cNodes], __popc(mask));
    base = __shfl_sync(kFull, base, 0);
    if (create) {
        const uint32_t id = base + __popc(mask & ((1u << lane) - 1)), l = cl[i], r = cl[j]; Node nd; const Node a = box[i], b = box[j];
        for (int k = 0; k < 3; ++k) { nd.lo[k] = fminf(a.lo[k], b.lo[k]); nd.hi[k] = fmaxf(a.hi[k], b.hi[k]); }
        nd.left = l; nd.right = r; nodes[id] = nd; cnt[id] = (l < n ? 1 : cnt[l]) + (r < n ? 1 : cnt[r]);
        keep[i] = id;  // the new list entry; cl stays readable for the partners
    } else if (in) keep[i] = mutual ? kInvalid : cl[i];
}
__global__ void rsFlagKernel(const uint32_t* __restrict__ keep, uint32_t m, uint32_t* flag) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= m) flag[i] = i < m && keep[i] != kInvalid;
}
__global__ void rsCompactKernel(const uint32_t* __restrict__ keep, const uint32_t* __restrict__ pos, uint32_t m, uint32_t* cl) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m && keep[i] != kInvalid) cl[pos[i]] = keep[i];
}
__global__ void rsRootKernel(const uint32_t* cl, uint32_t* info, uint64_t* slots) { info[0] = kInvalid; slots[0] = (uint64_t)cl[0] << 32; }

}  // namespace ttu::hploc
