#pragma once
// EXPERIMENT (-DQPLOC_ABSORB, env ABSORB=tau,direct): wide nodes grown during the merge. When two clusters merge, one that already is a node (more than kMaxLeaf triangles)
// is dissolved into the new node if its half-area is at least tau x the new one's and the new node keeps at most 12 children. The tree stays binary in memory:
// kOpenBit on a child reference = "its children are mine"; cnt's top 4 bits = the node's real number of children. direct: complets are exactly these nodes;
// else the collapse goes on filling them by area + overlap.
#include "collapse.cuh"
#include "hploc.cuh"

namespace ttu::hploc {

constexpr uint32_t kOpenBit = 0x80000000u, kCntMask = (1u << 28) - 1;

__global__ void __launch_bounds__(kHplocBlock, 1)  // (at 128 threads, capping registers for 10 / 12 blocks per SM measured 5-13% slower)
absorbKernel(const uint32_t* __restrict__ codes, Node* nodes, uint32_t* cnt, uint32_t* clusters, uint32_t* parent,
            uint32_t* counters, uint64_t* slots, uint32_t* info, uint32_t n, float tau) {
    __shared__ uint32_t sIdx[kHplocBlock / 32][32], sCnt[kHplocBlock / 32][32];
    __shared__ float sBox[kHplocBlock / 32][6][32];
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
        // Fences only around merges (H-PLOC -1.4% Bistro, -4.3% Power Plant, +1.7% dragon vs a fence on each side of every climb step): the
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
            if (idx != kInvalid) {  // L1-bypassing loads: other warps wrote these nodes
                const float4 a = __ldcg(reinterpret_cast<const float4*>(nodes + idx));
                const float4 b = __ldcg(reinterpret_cast<const float4*>(nodes + idx) + 1);
                lo[0] = a.x; lo[1] = a.y; lo[2] = a.z; hi[0] = a.w; hi[1] = b.x; hi[2] = b.y;
                myCnt = idx < n ? 1 : __ldcg(&cnt[idx]);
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
                    // Children each side brings if dissolved into the new node (0: a leaf, stays whole). A side dissolves if the new box is not much larger than its own.
                    const uint32_t kl = myCnt >> 28, kr = nCnt >> 28, tris = (myCnt & kCntMask) + (nCnt & kCntMask);
                    const float al = halfArea(lo, hi), ar = halfArea(nlo, nhi), need = tau * halfArea(nd.lo, nd.hi);
                    bool fl = tris > kMaxLeaf && kl && al >= need, fr = tris > kMaxLeaf && kr && ar >= need;
                    if (fl && fr && kl + kr > (uint32_t)kWide) (al >= ar ? fr : fl) = false;  // no room for both: the larger one
                    if (fl && !fr && kl + 1 > (uint32_t)kWide) fl = false;
                    if (fr && !fl && kr + 1 > (uint32_t)kWide) fr = false;
                    const uint32_t both = tris > kMaxLeaf ? tris | ((fl ? kl : 1) + (fr ? kr : 1)) << 28 : tris;
                    nd.left = idx | (fl ? kOpenBit : 0);
                    nd.right = nIdx | (fr ? kOpenBit : 0);
                    {  // two 16-byte stores: the struct copy compiled to eight 4-byte ones (H-PLOC -3%)
                        float4* dst = reinterpret_cast<float4*>(nodes + id);
                        dst[0] = make_float4(nd.lo[0], nd.lo[1], nd.lo[2], nd.hi[0]);
                        dst[1] = make_float4(nd.hi[1], nd.hi[2], __uint_as_float(nd.left), __uint_as_float(nd.right));
                    }
                    cnt[id] = both;
                    idx = id; myCnt = both;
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

template <bool kIdx, bool kDirect>  // kIdx: indexed input (vix: 3 vertex indices per triangle)
// 7 blocks per SM (<= 72 registers, a small spill): more warps hide the scattered vertex and node loads;
// measured collapse -9% Bistro, -14% Power Plant, -13% dragon against the uncapped 91 registers (5 blocks).
__global__ void __launch_bounds__(kBlock, 7) absorbCollapseKernel(const Node* __restrict__ nodes, const uint32_t* __restrict__ cnt,
                                                     uint64_t* slots, uint32_t* info,
                                                     const float* __restrict__ v, uint32_t cls, uint32_t* counters,
                                                     uint32_t* out, uint32_t capUnits, uint32_t n,
                                                     float ovW,    // > 0: open by area + ovW x overlap with the other children
                                                     const uint32_t* __restrict__ vix) {  // kIdx: 3 vertex indices per triangle into v
    __shared__ uint32_t sPrim[kGroupsPerBlock][kMaxStream];
    __shared__ uint32_t sW[kGroupsPerBlock][32];
    __shared__ uint32_t sBlk[kGroupsPerBlock][kStage][32];
    const uint32_t lane = threadIdx.x & 31, gl = lane & 15, grp = threadIdx.x >> 4;
    uint32_t* P = sPrim[grp];
    uint32_t* SW = sW[grp];
    volatile uint64_t* vslots = slots;
    volatile uint32_t* vdone = counters + cPrimsDone;

    uint64_t item = kInvalid64;
    uint32_t ticket = 0, backoff = 32;
    bool hasTicket = false, finished = false;
    while (true) {
        // ---- get an item (all collectives at warp level: the two groups may be in different states)
        const bool want = !finished && item == kInvalid64;
        const bool needTicket = want && !hasTicket;
        uint32_t tk = 0;
        if (needTicket && gl == 0) tk = atomicAdd(&counters[cTicket], 1);
        tk = gShfl(tk, 0);
        if (needTicket) { ticket = tk; hasTicket = true; if (tk >= maxSlots(n)) finished = true; }  // no item reaches a slot past maxSlots
        const bool poll = want && !finished;
        unsigned long long e = kInvalid64;
        uint32_t d = 0;
        if (poll && gl == 0) {
            e = vslots[ticket];
            if (e == kInvalid64) { __threadfence(); d = *vdone; }  // slot read first: see the comment above
        }
        e = gShfl64(e, 0);
        d = gShfl(d, 0);
        if (poll) {
            if (e != kInvalid64) { item = e; hasTicket = false; }
            else if (d >= n) finished = true;
        }
        if (__all_sync(kFull, finished)) return;
        const bool active = item != kInvalid64;
        if (!__any_sync(kFull, active)) {
            __nanosleep(backoff);
            backoff = min(backoff * 2, 1024u);
            continue;
        }
        backoff = 32;
        const uint32_t bin = (uint32_t)(item >> 32), c = (uint32_t)item;
        uint32_t par = kInvalid, slot = 0;
        if (active) {
            const uint32_t inf = __ldcg(&info[c]);
            if (inf != kInvalid) { par = inf & 0x0fffffffu; slot = inf >> 28; }
        }

        // ---- the complet's children: lane s < numKids holds child s (| kLeafBit for a leaf)
        uint32_t kid = 0, numKids = 0;
        {  // greedy: open the largest-area internal child until there are 12
            // Children over kMaxLeaf triangles can be opened.
            float ar = -1.0f;  // area if the child can be opened, else -1
            const bool useOv = ovW > 0.0f;  // uniform: the overlap term's box loads and shuffles only when on
            float bl[3] = {0, 0, 0}, bh[3] = {-1, -1, -1};  // this lane's child box (overlap term)
            bool open = false;  // dissolved into this complet by the merge
            auto setKid = [&](uint32_t x) {
                open = x & kOpenBit; x &= ~kOpenBit;
                kid = x;
                ar = -1.0f;
                const Node& nd = nodes[x];
                if (useOv) for (int a = 0; a < 3; ++a) { bl[a] = nd.lo[a]; bh[a] = nd.hi[a]; }
                if (x >= n && cnt[x] > kMaxLeaf) ar = halfArea(nd.lo, nd.hi);
                else kid |= kLeafBit;
            };
            const uint2 lr0 = active ? childrenOf(nodes, bin) : make_uint2(0, 0);
            if (active && gl < 2) setKid(gl ? lr0.y : lr0.x);
            numKids = active ? 2 : 0;
            while (true) {  // all dissolved children at once: lane keeps the left child, the right one goes to a new lane
                const uint32_t om = gBallot(active && open);
                if (!__any_sync(kFull, om != 0)) break;
                const bool me = active && open;
                uint32_t left = 0;
                if (me) { const uint2 lr = childrenOf(nodes, kid & ~kLeafBit); left = lr.x; SW[numKids + __popc(om & ((1u << gl) - 1))] = lr.y; }
                __syncwarp();
                const uint32_t nk = numKids + __popc(om);
                const bool fresh = gl >= numKids && gl < nk;
                const uint32_t x = me ? left : fresh ? SW[gl] : 0;
                __syncwarp();
                if (me || fresh) setKid(x);
                numKids = nk;
            }
            for (int it = 2; it < kWide && !kDirect; ++it) {
                float m = ar;
                if (useOv) {  // score = area + w x sum over the other children of the overlap box's half area
                    float ov = 0.0f;
                    for (int j = 0; j < kWide; ++j) {  // numKids <= it: lanes past it hold no child (collapse -3%)
                        float ol[3], oh[3];
                        for (int a = 0; a < 3; ++a) { ol[a] = __shfl_sync(kFull, bl[a], j, kGroup); oh[a] = __shfl_sync(kFull, bh[a], j, kGroup); }
                        if (j == (int)gl || j >= (int)numKids) continue;
                        float e[3];
                        bool any = true;
                        for (int a = 0; a < 3; ++a) { e[a] = fminf(bh[a], oh[a]) - fmaxf(bl[a], ol[a]); any = any && e[a] >= 0.0f; }
                        if (any) ov += e[0] * e[1] + e[1] * e[2] + e[2] * e[0];
                    }
                    if (m >= 0.0f) m += ovW * ov;
                }
                uint32_t who = gl;
                for (int o = 8; o; o >>= 1) {
                    const float om = __shfl_xor_sync(kFull, m, o, kGroup);
                    const uint32_t ow = __shfl_xor_sync(kFull, who, o, kGroup);
                    if (om > m || (om == m && ow < who)) { m = om; who = ow; }
                }
                const bool go = active && m >= 0.0f && numKids < (uint32_t)kWide;
                if (!__any_sync(kFull, go)) break;
                uint32_t left = 0, right = 0;
                if (go && gl == who) {
                    const uint2 lr = childrenOf(nodes, kid);
                    right = lr.y;
                    left = lr.x;
                }
                right = gShfl(right, who);
                // both new children rated in one call: their node loads overlap (collapse -5%)
                if (go && (gl == who || gl == numKids)) setKid(gl == who ? left : right);
                if (go) ++numKids;
            }
        }

        // ---- hand the internal children on: complet indices, parent info, work slots
        const bool isInt = active && gl < numKids && !(kid & kLeafBit);
        const uint32_t intMask = gBallot(isInt);
        const uint32_t nInt = __popc(intMask);
        uint32_t base = 0, extra = 0;
        if (active && gl == 0 && nInt) {
            base = atomicAdd(&counters[cAlloc], nInt);
            if (nInt > 1) extra = atomicAdd(&counters[cSlots], nInt - 1);
        }
        base = gShfl(base, 0);
        extra = gShfl(extra, 0);
        const uint32_t firstInt = nInt ? base : kInvalid;
        unsigned long long mine = kInvalid64;
        if (isInt) {
            const uint32_t j = __popc(intMask & ((1u << gl) - 1)), cw = base + j;
            info[cw] = c | gl << 28;
            const unsigned long long entry = (unsigned long long)kid << 32 | cw;
            if (j == 0) {
                mine = entry;
            } else {
                __threadfence();
                atomicExch((unsigned long long*)&slots[extra + j - 1], entry);
            }
        }
        mine = gShfl64(mine, intMask ? __ffs(intMask) - 1 : 0);
        uint32_t lp = 0;  // leaf triangles placed by this complet
        const bool leafKid = active && gl < numKids && (kid & kLeafBit);
        const uint32_t kv = kid & ~kLeafBit;
        if (leafKid) lp = kv < n ? 1 : cnt[kv];
        for (int o = 8; o; o >>= 1) lp += __shfl_xor_sync(kFull, lp, o, kGroup);
        __threadfence();
        if (active && gl == 0 && lp) atomicAdd(&counters[cPrimsDone], lp);

        // ---- encode. Leaf triangles of my slot, in order (<= kMaxLeaf: a register stack and list).
        uint32_t p[kMaxLeaf] = {}, pc = 0;
        if (leafKid) {
            uint32_t st[kStack] = {kv};
            int sp = 1;
            while (sp) {
                const uint32_t x = st[0];
#pragma unroll
                for (int k = 0; k + 1 < kStack; ++k) st[k] = st[k + 1];
                --sp;
                if (x < n) {
#pragma unroll
                    for (int k = 0; k < (int)kMaxLeaf; ++k) if (pc == (uint32_t)k) p[k] = x;
                    ++pc;
                    continue;
                }
                const uint2 lr = childrenOf(nodes, x);
                // prefetch both children: the walk then waits about once per level, not once per node (collapse -2%)
                if (lr.x >= n) asm volatile("prefetch.global.L1 [%0];" ::"l"(nodes + lr.x));
                if (lr.y >= n) asm volatile("prefetch.global.L1 [%0];" ::"l"(nodes + lr.y));
#pragma unroll
                for (int k = kStack - 1; k >= 2; --k) st[k] = st[k - 2];
                st[1] = lr.y; st[0] = lr.x; sp += 2;  // push right, then left
            }
        }
        uint32_t incl = pc;
        for (int o = 1; o < kGroup; o <<= 1) {
            const uint32_t y = __shfl_up_sync(kFull, incl, o, kGroup);
            if (gl >= (uint32_t)o) incl += y;
        }
        const uint32_t off = incl - pc;            // my leaf's first stream position
        const uint32_t T = gShfl(incl, kGroup - 1);  // triangles in the stream
#pragma unroll
        for (int k = 0; k < (int)kMaxLeaf; ++k) if (pc > (uint32_t)k) P[off + k] = p[k];
        __syncwarp();
        for (int s = 0; s < kSlots; ++s) {  // warm L1 with my triangles; the packing loop loads them
            const uint32_t t = gl + kGroup * s;
            if (t < T) {
                const uint32_t e = P[t];
                if constexpr (kIdx) {  // load the indices now (L1 for the packing), prefetch their vertices
                    for (int c = 0; c < 3; ++c) {
                        const float* src = v + 3 * (size_t)__ldg(vix + 3 * (size_t)e + c);
                        asm volatile("prefetch.global.L1 [%0];" ::"l"(src));
                    }
                } else {
                    const float* src = v + 9 * (size_t)e;
                    asm volatile("prefetch.global.L1 [%0];" ::"l"(src));
                    asm volatile("prefetch.global.L1 [%0];" ::"l"(src + 8));
                }
            }
        }
        // Stream triangle t (uniform across the group): its 9 vertex words and its prim, loaded
        // when the packing reaches it (L1 hits, after the prefetch above). Holding the stream in
        // registers instead costs 9 per triangle (162 at leaf limit 8) and staging it in shared
        // memory 36 B per triangle per group (40 KB per block at 8): both cut occupancy, and
        // measured 13% / 40% slower builds than this.
        auto streamTri = [&](uint32_t t, bool live, uint32_t q[9]) -> uint32_t {
            const uint32_t e = live ? P[t] : 0u;
            if constexpr (kIdx) {
                for (int c = 0; c < 3; ++c) {
                    const float* src = v + 3 * (size_t)(live ? __ldg(vix + 3 * (size_t)e + c) : 0u);
                    for (int a = 0; a < 3; ++a) q[3 * c + a] = live ? __float_as_uint(__ldg(src + a)) : 0u;
                }
            } else {
                const float* src = v + 9 * (size_t)e;
                for (int k = 0; k < 9; ++k) q[k] = live ? __float_as_uint(__ldg(src + k)) : 0u;
            }
            return e;
        };
        const uint32_t Tmax = max(T, __shfl_xor_sync(kFull, T, 16));

        // Writes the group's current block (triangles bstart..bend of the stream) into buf, a
        // 32-word shared buffer. Called by the whole warp; only groups with `go` write.
        uint32_t ti[kSlots] = {};  // pool indices of my stream triangles in their block
        Packer pk = {};
        auto assemble = [&](bool go, uint32_t* buf, uint32_t bstart, uint32_t bend) {
            if (go) { buf[gl] = 0; buf[gl + 16] = 0; }
            __syncwarp();
            uint32_t shift = 0, k[3] = {1, 1, 1}, w = 1;
            if (go) {
                widths(pk.diff, pk.primDiff, shift, k, w);
                const uint32_t ksum = k[0] + k[1] + k[2];
                if (gl >= 1 && gl < pk.np) {  // my pool vertex
                    uint32_t bit = 96 + (gl - 1) * ksum;
                    for (int a = 0; a < 3; ++a) { orBitsShared(buf, bit, k[a], pk.pool[a] >> shift); bit += k[a]; }
                }
                const uint32_t primTop = kPayloadTriTop - kTriEntryBits * (pk.nt - 1);
#pragma unroll
                for (int s = 0; s < kSlots; ++s) {  // my stream triangle in this block (at most one)
                    const uint32_t pos = gl + kGroup * s;
                    if (pos > bstart && pos <= bend) {
                        const uint32_t tb = pos - bstart;
                        const uint32_t entry = (ti[s] & 15) << kTriI0Shift | ((ti[s] >> 4) & 15) << kTriI1Shift |
                                               ((ti[s] >> 8) & 15) << kTriI2Shift;
                        orBitsShared(buf, 96 + kPayloadTriTop - kTriEntryBits * tb, kTriEntryBits, entry);
                        orBitsShared(buf, 96 + primTop - tb * w, w, P[pos]);
                    }
                }
            }
            __syncwarp();
            if (go) {
                if (gl < 3) buf[gl] = gl == 0 ? pk.anchor[0] : gl == 1 ? pk.anchor[1] : pk.anchor[2];
                if (gl == 14) buf[30] = (pk.prim0 & ((1u << 29) - 1)) | cls << 29;
                if (gl == 15)
                    buf[31] = (k[0] - 1) | (k[1] - 1) << 5 | (k[2] - 1) << 10 | (w - 1) << 15 | (pk.nt - 1) << 20 |
                              shift << 24 | kLeafModeTriangles << 29;
            }
            __syncwarp();
        };

        // Greedy packing in stream order; each closed block is assembled into shared staging.
        Starts starts;
        starts.clear();
        uint32_t blk = 0, bstart = 0;
        bool overflow = false;  // more blocks than the staging holds: rebuilt below instead
#pragma unroll
        for (int s = 0; s < kSlots; ++s) {
            for (uint32_t j = 0; j < (uint32_t)kGroup; ++j) {
                const uint32_t t = kGroup * s + j;
                if (t >= Tmax) break;
                uint32_t q[9];
                const bool live = t < T;
                const uint32_t prim = streamTri(t, live, q);
                uint32_t np2, d[3];
                bool full;
                const uint32_t ix = pk.dedup(q, gl, np2, d, full);
                bool fits = live && t > 0 && pk.nt < 16 && !full;
                if (fits) {
                    const uint32_t pd = pk.primDiff | (prim ^ pk.prim0);
                    uint32_t shift, k[3], w;
                    widths(d, pd, shift, k, w);
                    fits = (np2 - 1) * (k[0] + k[1] + k[2]) + 2 + pk.nt * (kTriEntryBits + w) <= 864;
                    if (fits) {
                        pk.np = np2; pk.nt += 1; pk.primDiff = pd;
                        for (int a = 0; a < 3; ++a) pk.diff[a] = d[a];
                        if (gl == j) ti[s] = ix;
                    }
                }
                const bool closes = live && !fits && t > 0;  // the block before t is complete
                if (__any_sync(kFull, closes && blk < kStage)) {
                    assemble(closes && blk < kStage, sBlk[grp][blk < kStage ? blk : 0], bstart, t - 1);
                }
                if (closes) { overflow |= blk >= kStage; ++blk; }
                if (live && !fits) { starts.set(t); pk.start(q, prim, gl); bstart = t; }
            }
        }
        const bool last = T > 0;  // the final block
        if (__any_sync(kFull, last && blk < kStage)) assemble(last && blk < kStage, sBlk[grp][blk < kStage ? blk : 0], bstart, T - 1);
        if (last) { overflow |= blk >= kStage; ++blk; }

        // Claim this complet's blocks (from the shared allocator: right after whatever came last).
        const uint32_t numBlocks = starts.count();
        uint32_t first = 0;
        if (gl == 0 && numBlocks) {
            first = atomicAdd(&counters[cAlloc], numBlocks);
            atomicAdd(&counters[cBlocks], numBlocks);
        }
        first = gShfl(first, 0);
        uint32_t* blocksOut = out + (size_t)first * 32;
        const bool fitsOut = (uint64_t)first + numBlocks <= capUnits && c < capUnits;  // else: count only
        if (active && gl == 0 && !fitsOut) atomicExch(&counters[cOverflow], 1u);
        if (fitsOut) for (uint32_t b = gl; b < numBlocks; b += kGroup) info[first + b] = kBlockUnit;  // for refits
        if (!overflow && fitsOut) {
            for (uint32_t b2 = 0; b2 < numBlocks; ++b2) {
                blocksOut[b2 * 32 + gl] = sBlk[grp][b2][gl];
                blocksOut[b2 * 32 + gl + 16] = sBlk[grp][b2][gl + 16];
            }
        }
        __syncwarp();
        if (__any_sync(kFull, overflow && fitsOut)) {  // rare: replay the packing with the starts known
            uint32_t bs = 0, bi = 0;
            for (uint32_t t = 0; t < Tmax; ++t) {
                uint32_t q[9];
                const uint32_t sl = t >> 4, src = t & 15;
                const bool live = overflow && fitsOut && t < T;
                const uint32_t prim = streamTri(t, t < T, q);
                const bool isStart = live && starts.test(t);
                uint32_t np2, d[3];
                bool full;
                const uint32_t ix = pk.dedup(q, gl, np2, d, full);
                if (live && !isStart) {
                    pk.np = np2; pk.nt += 1; pk.primDiff |= prim ^ pk.prim0;
                    for (int a = 0; a < 3; ++a) pk.diff[a] = d[a];
                }
                if (isStart) { pk.start(q, prim, gl); bs = t; }
                if (gl == src) for (int s = 0; s < kSlots; ++s) if ((uint32_t)s == sl) ti[s] = ix;
                const bool close = live && (t + 1 == T || starts.test(t + 1));
                if (!__any_sync(kFull, close)) continue;
                assemble(close, SW, bs, t);
                if (close) {
                    blocksOut[bi * 32 + gl] = SW[gl];
                    blocksOut[bi * 32 + gl + 16] = SW[gl + 16];
                    ++bi;
                }
                __syncwarp();
            }
        }

        // The complet: lane s < 12 makes child record s.
        if (active) {
            const Node self = nodes[bin];
            uint8_t ex[3];
            float inv[3];
            for (int a = 0; a < 3; ++a) {
                ex[a] = chooseExponentD(self.lo[a], self.hi[a]);
                inv[a] = ex[a] ? ldexpf(1.0f, 135 - ex[a]) : 0.0f;  // 1 / step, a power of two
            }
            if (gl < kWide) {
                uint32_t r0 = 0, r1 = kEmptySlotZlo;
                if (gl < numKids) {
                    const Node ch = nodes[kv];
                    uint32_t q[6];
                    for (int a = 0; a < 3; ++a) {
                        if (!ex[a]) { q[2 * a] = 0; q[2 * a + 1] = 255; continue; }
                        // conservative: lo rounded down, hi up; the scale by 1/step is exact
                        const float ql = floorf(__fsub_rd(ch.lo[a], self.lo[a]) * inv[a]);
                        const float qh = ceilf(__fsub_ru(ch.hi[a], self.lo[a]) * inv[a]) - 1.0f;
                        const float l = fminf(fmaxf(ql, 0.0f), 255.0f);
                        q[2 * a] = (uint32_t)l;
                        q[2 * a + 1] = (uint32_t)fminf(fmaxf(qh, l), 255.0f);
                    }
                    uint32_t byte7 = 0;
                    if (leafKid) {  // run from where the previous leaf ended to (blocks advanced, end triangle)
                        const uint32_t f = off, lastT = off + pc - 1;
                        const uint32_t sb = starts.countTo(f) - 1, eb = starts.countTo(lastT) - 1;
                        const uint32_t ebStart = starts.lastTo(lastT);
                        const uint32_t ebEnd = starts.firstAfter(lastT, T);
                        uint32_t endBlock = eb, endTri = lastT - ebStart + 1;
                        if (endTri == ebEnd - ebStart) { ++endBlock; endTri = 0; }  // block end = triangle 0 of the next block
                        byte7 = (endBlock - sb) | endTri << 3;
                    }
                    r0 = q[0] | q[1] << 8 | q[2] << 16 | q[3] << 24;
                    r1 = q[4] | q[5] << 8 | (uint32_t)kChildUsed << 16 | byte7 << 24;
                }
                SW[8 + 2 * gl] = r0;
                SW[9 + 2 * gl] = r1;
            }
            if (gl == 0) {
                SW[0] = kCompletType | (uint32_t)ex[0] << 8 | (uint32_t)ex[1] << 16 | (uint32_t)ex[2] << 24;
                SW[1] = __float_as_uint(self.lo[0]); SW[2] = __float_as_uint(self.lo[1]); SW[3] = __float_as_uint(self.lo[2]);
                SW[4] = numBlocks ? (uint32_t)(((int64_t)first - c) * 128) : 0;  // leaf window
                SW[5] = (uint32_t)(par == kInvalid ? kRootSlot : slot) << 28;  // first triangle = 0: fresh block
                SW[6] = par == kInvalid ? 0 : (uint32_t)((int32_t)par - (int32_t)c);
                SW[7] = firstInt == kInvalid ? (uint32_t)kNoChildGroup : (uint32_t)((int32_t)firstInt - (int32_t)c);
            }
        }
        __syncwarp();
        if (active && fitsOut) {
            uint32_t* dst = out + (size_t)c * 32;
            dst[gl] = SW[gl];
            dst[gl + 16] = SW[gl + 16];
        }
        if (active) item = mine;  // the first internal child, if any: no slot round trip
        __syncwarp();
    }
}

}  // namespace ttu::hploc
