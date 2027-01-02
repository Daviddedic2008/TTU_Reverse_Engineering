#pragma once
// Stage 3 of QPLOC: the binary BVH in one kernel. The method is H-PLOC (Benthin, Meister et al., HPG 2024).
#include "common.cuh"

namespace ttu::qploc {

// Paper Algorithm 1 (outer loop) with Algorithm 2 (plocMerge) inlined. Each Morton range [L, R]
// keeps its cluster list at clusters[L ...]; a list longer than the range's first 16 slots
// never exists, because a range over 16 is always merged down to <= 16 (padded with kInvalid).
// Distance between neighbours i and i + 1, ordered by the code XOR, equal codes by position.
__device__ __forceinline__ uint64_t delta(const uint32_t* __restrict__ codes, uint32_t i) {
    return ((uint64_t)(codes[i] ^ codes[i + 1]) << 32) | (i ^ (i + 1));
}

enum LeafBoxes { kStoredBoxes, kFlatTris, kIndexedTris };  // the leaves' boxes: in nodes[0..n) (FPLOC: ranges of triangles, n = counters[cRanges]), or from the triangles' vertices
template <int kLeaves>
__global__ void __launch_bounds__(kTreeBlock, 1)  // (at 128 threads, capping registers for 10 / 12 blocks per SM measured 5-13% slower)
binaryTreeKernel(const uint32_t* __restrict__ codes, Node* nodes, uint32_t* cnt, uint32_t* clusters, uint32_t* parent,
            uint32_t* counters, uint64_t* slots, uint32_t* info, uint32_t nTris, const float* __restrict__ v, const uint32_t* __restrict__ vix) {
    const uint32_t n = kLeaves == kStoredBoxes ? counters[cRanges] : nTris;
    const float scene = kLeaves == kStoredBoxes ? sceneHalfArea(counters) : 0.0f;
    __shared__ uint32_t sIdx[kTreeBlock / 32][32], sCnt[kTreeBlock / 32][32];
    __shared__ float sBox[kTreeBlock / 32][6][32];
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const uint32_t ltMask = (1u << lane) - 1;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t L = i, R = i, split = 0;
    bool active = i < n;

    while (__ballot_sync(kFull, active)) {
        if (active) {  // one step up the implicit LBVH: the second thread to arrive continues
            uint32_t prev;
            if (L == 0 || (R != n - 1 && delta(codes, R) < delta(codes, L - 1))) {
                prev = atomicExch(&parent[R], L);
                if (prev != kInvalid) { split = R + 1; R = prev; }
            } else {
                prev = atomicExch(&parent[L - 1], R);
                if (prev != kInvalid) { split = L; L = prev; }
            }
            if (prev == kInvalid) active = false;
        }
        const uint32_t size = R - L + 1;
        const bool fin = active && size == n;
        uint32_t todo = __ballot_sync(kFull, (active && size > kThreshold) || fin);
        // Fences only around merges (this stage -1.4% Bistro, -4.3% Power Plant, +1.7% dragon vs a fence on each side of every climb step): the
        // release is the fence after each merge's writes, the acquire this one, before a merge reads another warp's lists.
        if (todo) __threadfence();
        while (todo) {  // the whole warp merges each lane's list in turn
            const int src = __ffs(todo) - 1;
            todo &= todo - 1;
            const uint32_t mL = __shfl_sync(kFull, L, src), mR = __shfl_sync(kFull, R, src), mS = __shfl_sync(kFull, split, src);
            const bool mFin = __shfl_sync(kFull, fin, src);
            const uint32_t nL = min(mS - mL, kThreshold), nR = min(mR + 1 - mS, kThreshold);

            uint32_t idx = kInvalid;
            if (lane < nL) idx = __ldcg(&clusters[mL + lane]);
            else if (lane < nL + nR) idx = __ldcg(&clusters[mS + lane - nL]);
            float lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
            uint32_t myCnt = 0;
            if (kLeaves != kStoredBoxes && idx < n) { leafBox<kLeaves == kIndexedTris>(v, vix, idx, lo, hi); myCnt = 1; }
            else if (idx != kInvalid) {  // L1-bypassing loads: other warps wrote these nodes
                const float4 a = __ldcg(reinterpret_cast<const float4*>(nodes + idx));
                const float4 b = __ldcg(reinterpret_cast<const float4*>(nodes + idx) + 1);
                lo[0] = a.x; lo[1] = a.y; lo[2] = a.z; hi[0] = a.w; hi[1] = b.x; hi[2] = b.y;
                myCnt = kLeaves == kStoredBoxes ? __ldcg(&cnt[idx]) : countOf(__float_as_uint(b.z), __float_as_uint(b.w));
            }
            auto compact = [&](bool keep) -> uint32_t {
                const uint32_t b = __ballot_sync(kFull, keep);
                if (keep) {
                    const uint32_t r = __popc(b & ltMask);
                    sIdx[warp][r] = idx; sCnt[warp][r] = myCnt;
                    for (int k = 0; k < 3; ++k) { sBox[warp][k][r] = lo[k]; sBox[warp][3 + k][r] = hi[k]; }
                }
                __syncwarp();
                const uint32_t m = __popc(b);
                if (lane < m) {
                    idx = sIdx[warp][lane]; myCnt = sCnt[warp][lane];
                    for (int k = 0; k < 3; ++k) { lo[k] = sBox[warp][k][lane]; hi[k] = sBox[warp][3 + k][lane]; }
                } else {
                    idx = kInvalid;
                }
                __syncwarp();
                return m;
            };
            uint32_t num = compact(idx != kInvalid);
            const uint32_t target = mFin ? 1 : kThreshold;

            while (num > target) {
                // Nearest neighbour within kRadius: each pair costed once, offered to both ends.
                uint64_t best = kInvalid64;
#pragma unroll
                for (int d = 1; d <= kRadius; ++d) {
                    float olo[3], ohi[3];
                    for (int k = 0; k < 3; ++k) {
                        olo[k] = __shfl_down_sync(kFull, lo[k], d);
                        ohi[k] = __shfl_down_sync(kFull, hi[k], d);
                    }
                    float a = FLT_MAX;
                    if (lane + d < num) {
                        float ulo[3], uhi[3];
                        for (int k = 0; k < 3; ++k) { ulo[k] = fminf(lo[k], olo[k]); uhi[k] = fmaxf(hi[k], ohi[k]); }
                        a = halfArea(ulo, uhi);
                        const uint64_t c = ((uint64_t)__float_as_uint(a) << 32) | (lane + d);
                        best = c < best ? c : best;
                    }
                    const float ab = __shfl_up_sync(kFull, a, d);
                    if (lane >= (uint32_t)d && lane < num) {
                        const uint64_t c = ((uint64_t)__float_as_uint(ab) << 32) | (lane - d);
                        best = c < best ? c : best;
                    }
                }
                uint32_t nn = (uint32_t)best & 31;
                const uint32_t nnOfNn = __shfl_sync(kFull, nn, nn);
                bool mutual = lane < num && nnOfNn == lane;
                bool create = mutual && lane < nn;
                if (__ballot_sync(kFull, create) == 0) {  // ties left no mutual pair: merge lanes 0 and 1
                    nn = lane == 0 ? 1 : lane == 1 ? 0 : nn;
                    mutual = lane < 2;
                    create = lane == 0;
                }
                float nlo[3], nhi[3];
                for (int k = 0; k < 3; ++k) { nlo[k] = __shfl_sync(kFull, lo[k], nn); nhi[k] = __shfl_sync(kFull, hi[k], nn); }
                const uint32_t nIdx = __shfl_sync(kFull, idx, nn), nCnt = __shfl_sync(kFull, myCnt, nn);
                const uint32_t cm = __ballot_sync(kFull, create);
                uint32_t base = 0;
                if (lane == 0) base = atomicAdd(&counters[cNodes], __popc(cm));  // one atomic per wave
                base = __shfl_sync(kFull, base, 0);
                if (create) {
                    const uint32_t id = base + __popc(cm & ltMask);
                    Node nd;
                    for (int k = 0; k < 3; ++k) { nd.lo[k] = fminf(lo[k], nlo[k]); nd.hi[k] = fmaxf(hi[k], nhi[k]); }
                    const uint32_t pk = kLeaves == kStoredBoxes ? 0 : packCount(myCnt + nCnt);
                    nd.left = idx | pk << 27;
                    nd.right = nIdx | pk >> 5 << 27;
                    {  // two 16-byte stores: the struct copy compiled to eight 4-byte ones (this stage -3%)
                        float4* dst = reinterpret_cast<float4*>(nodes + id);
                        dst[0] = make_float4(nd.lo[0], nd.lo[1], nd.lo[2], nd.hi[0]);
                        dst[1] = make_float4(nd.hi[1], nd.hi[2], __uint_as_float(nd.left), __uint_as_float(nd.right));
                    }
                    uint32_t sum = myCnt + nCnt;
                    if (kLeaves == kStoredBoxes) {  // FPLOC: small enough for one leaf, but a bad join: marked, and so is everything above it
                        const uint32_t ta = myCnt & ~kSplitBit, tb = nCnt & ~kSplitBit;
                        sum = (ta + tb) | ((myCnt | nCnt) & kSplitBit);
                        if (sum <= kMaxLeaf && badJoin(halfArea(nd.lo, nd.hi), halfArea(lo, hi), ta, halfArea(nlo, nhi), tb, scene)) sum |= kSplitBit;
                        cnt[id] = sum;
                    }
                    idx = id; myCnt = sum;
                    for (int k = 0; k < 3; ++k) { lo[k] = nd.lo[k]; hi[k] = nd.hi[k]; }
                }
                num = compact(lane < num && !(mutual && lane > nn));
            }
            // Store the list at the start of the range, padding the first 16 slots.
            const uint32_t span = min(mR - mL + 1, kThreshold);
            if (lane < num) clusters[mL + lane] = idx;
            else if (lane < span) clusters[mL + lane] = kInvalid;
            if (mFin && lane == 0) {  // the root: first work slot, complet 0
                info[0] = kInvalid;
                slots[0] = (uint64_t)idx << 32;
            }
            __threadfence();
        }
    }
}

}  // namespace ttu::qploc
