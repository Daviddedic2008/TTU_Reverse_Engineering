#pragma once
// Stage 4, collapse + encode: the binary BVH becomes complets and triangle blocks, in one kernel.
#include "common.cuh"
#include "../passes/sah_leaves.cuh"

namespace ttu::hploc {

// Blocks and complets are assembled as 32 little-endian words (the layout of blas.hpp):
//   block:   w0-2 anchor xyz, w3-29 payload (payload bit 0 = block bit 96), w30 prim0 | class << 29,
//            w31 header (kx-1 | ky-1 << 5 | kz-1 << 10 | w-1 << 15 | n-1 << 20 | shift << 24 | mode << 29)
//   complet: w0 type | ex << 8 | ey << 16 | ez << 24, w1-3 origin, w4 leaf window, w5 firstTri << 24 |
//            slot << 28, w6 parent offset, w7 child-group offset, w8-31 child records (2 words each)
//
// One 16-lane group per complet, two per warp. A complet's triangle stream (its leaves' triangles
// in slot order, <= kMaxStream) is a list of triangle IDs in shared memory, each triangle's
// vertices loaded from L1 as the packing reaches it; the block's vertex pool
// (<= 16) is one vertex per lane. Packing is greedy with the fit rule of buildTriangleBlock
// (bvh/blas.cpp); each closed block is assembled in shared memory, then one atomic claims the
// complet's run of blocks and the group copies them out with coalesced stores.
constexpr int kGroup = 16;
constexpr uint32_t kCQuant = 1, kCFill3 = 2, kCSortLeaf = 4;  // collapse flags (HplocOptions quantAware, fill3, sortLeaf)
constexpr int kGroupsPerBlock = kBlock / kGroup;
constexpr int kStage = 8;  // blocks per complet staged in shared memory (typical: 2)
constexpr int kSlots = (kMaxStream + kGroup - 1) / kGroup;  // stream positions per lane
constexpr int kStack = kMaxLeaf < 2 ? 2 : kMaxLeaf;          // leaf walk: pending subtrees

// Block starts in a complet's stream: one bit per position, in kWords 64-bit words.
constexpr int kWords = (kMaxStream + 63) / 64;
struct Starts {
    uint64_t w[kWords];
    __device__ void clear() {
#pragma unroll
        for (int i = 0; i < kWords; ++i) w[i] = 0;
    }
    __device__ uint64_t word(int i, uint32_t t, bool upTo) const {  // word i masked to positions <= t (or > t)
        const int b = (int)t - 64 * i;
        const uint64_t m = b < 0 ? 0 : b >= 63 ? ~0ull : (2ull << b) - 1;
        return w[i] & (upTo ? m : ~m);
    }
    __device__ void set(uint32_t t) {
#pragma unroll
        for (int i = 0; i < kWords; ++i) if ((t >> 6) == (uint32_t)i) w[i] |= 1ull << (t & 63);
    }
    __device__ bool test(uint32_t t) const {
        bool r = false;
#pragma unroll
        for (int i = 0; i < kWords; ++i) if ((t >> 6) == (uint32_t)i) r = (w[i] >> (t & 63)) & 1;
        return r;
    }
    __device__ uint32_t count() const {
        uint32_t c = 0;
#pragma unroll
        for (int i = 0; i < kWords; ++i) c += __popcll(w[i]);
        return c;
    }
    __device__ uint32_t countTo(uint32_t t) const {
        uint32_t c = 0;
#pragma unroll
        for (int i = 0; i < kWords; ++i) c += __popcll(word(i, t, true));
        return c;
    }
    __device__ uint32_t lastTo(uint32_t t) const {
        uint32_t r = 0;
#pragma unroll
        for (int i = 0; i < kWords; ++i) { const uint64_t x = word(i, t, true); if (x) r = 64 * i + 63 - __clzll(x); }
        return r;
    }
    __device__ uint32_t firstAfter(uint32_t t, uint32_t none) const {
        uint32_t r = none;
#pragma unroll
        for (int i = kWords - 1; i >= 0; --i) { const uint64_t x = word(i, t, false); if (x) r = 64 * i + __ffsll(x) - 1; }
        return r;
    }
};

__device__ __forceinline__ uint32_t gBallot(bool p) {
    return (__ballot_sync(kFull, p) >> (threadIdx.x & 16)) & 0xffffu;
}
__device__ __forceinline__ uint32_t gShfl(uint32_t v, int src) { return __shfl_sync(kFull, v, src, kGroup); }
__device__ __forceinline__ unsigned long long gShfl64(unsigned long long v, int src) {
    return __shfl_sync(kFull, v, src, kGroup);
}

__device__ __forceinline__ void orBitsShared(uint32_t* w, uint32_t bit, uint32_t nb, uint32_t value) {
    if (nb < 32) value &= (1u << nb) - 1;
    const uint32_t i = bit >> 5, sh = bit & 31;
    atomicOr(&w[i], value << sh);
    if (sh + nb > 32) atomicOr(&w[i + 1], value >> (32 - sh));
}

__device__ uint8_t chooseExponentD(float lo, float hi) {
    const float extent = hi - lo;
    if (!(extent > 0.0f)) return 0;
    int p = 0;
    const float m = frexpf(extent, &p);
    int e = (m == 0.5f ? p - 1 : p) + 127;
    if (e < 1) e = 1;
    while (e < 254 && lo + ldexpf(1.0f, e - 127) < hi) ++e;
    return (uint8_t)e;
}

// Block pool / bit-width state of one group (uniform across its lanes, except pool: lane p holds
// vertex p).
struct Packer {
    uint32_t pool[3];          // this lane's pool vertex
    uint32_t anchor[3];        // pool vertex 0
    uint32_t diff[3], primDiff, prim0, np, nt;

    __device__ void start(const uint32_t q[9], uint32_t prim, uint32_t gl) {
        for (int a = 0; a < 3; ++a) {
            if (gl < 3) pool[a] = gl == 0 ? q[a] : gl == 1 ? q[3 + a] : q[6 + a];
            anchor[a] = q[a];
            diff[a] = (q[3 + a] ^ q[a]) | (q[6 + a] ^ q[a]);
        }
        np = 3; nt = 1; prim0 = prim; primDiff = 0;
    }
    // Dedups the triangle's vertices against the pool, appending new ones (tentatively: a caller
    // that rejects the triangle restarts the pool). Returns the three pool indices (4 bits each)
    // and the new pool size / diff in np2 / d; overflow = a 17th vertex was needed.
    __device__ uint32_t dedup(const uint32_t q[9], uint32_t gl, uint32_t& np2, uint32_t d[3], bool& overflow) {
        np2 = np;
        for (int a = 0; a < 3; ++a) d[a] = diff[a];
        overflow = false;
        uint32_t ix = 0;
        for (int c = 0; c < 3; ++c) {
            const uint32_t m = gBallot(gl < np2 && pool[0] == q[3 * c] && pool[1] == q[3 * c + 1] && pool[2] == q[3 * c + 2]);
            uint32_t id;
            if (m) {
                id = __ffs(m) - 1;
            } else if (np2 == kGroup) {
                overflow = true;
                id = 0;
            } else {
                id = np2;
                if (gl == np2) for (int a = 0; a < 3; ++a) pool[a] = q[3 * c + a];
                for (int a = 0; a < 3; ++a) d[a] |= q[3 * c + a] ^ anchor[a];
                ++np2;
            }
            ix |= id << (4 * c);
        }
        return ix;
    }
};

__device__ __forceinline__ void widths(const uint32_t d[3], uint32_t pd, uint32_t& shift, uint32_t k[3], uint32_t& w) {
    const uint32_t all = d[0] | d[1] | d[2];
    shift = all ? __ffs(all) - 1 : 0;
    for (int a = 0; a < 3; ++a) k[a] = d[a] ? (31 - __clz(d[a])) - shift + 1 : 1;
    w = pd ? (31 - __clz(pd)) + 1 : 1;
}

// Persistent kernel: each 16-lane group takes work-slot tickets in order (paper 3.4) and polls
// its slot. An item is (binary node, complet index). The group picks the complet's children,
// gives each internal child a complet index (contiguous: the child group) and a work slot (the
// first child it keeps for itself), then encodes the complet and its leaf blocks. Slot s is only
// ever filled by an item whose own ticket is lower, so the lowest waiting ticket always gets its
// item: no deadlock, whatever the residency. A group that finds no item and sees every leaf
// reference placed knows none can arrive and stops.
constexpr uint32_t kSubPiece = 0x80000000u;  // refPrim flag: a subdivision piece, vertices in sv

template <bool kFill, bool kSahLeaves, bool kIdx = false>  // kIdx: indexed input (vix: 3 vertex indices per triangle)
// 7 blocks per SM (<= 72 registers, a small spill): more warps hide the scattered vertex and node loads;
// measured collapse -9% Bistro, -14% Power Plant, -13% dragon against the uncapped 91 registers (5 blocks).
__global__ void __launch_bounds__(kBlock, 7) collapseKernel(const Node* __restrict__ nodes, const uint32_t* __restrict__ cnt,
                                                     uint64_t* slots, uint32_t* info,
                                                     const float* __restrict__ v, uint32_t cls, uint32_t* counters,
                                                     uint32_t* out, uint32_t capUnits, const float* __restrict__ cost,
                                                     const uint32_t* __restrict__ refPrim,   // refPrim: leaf -> triangle (split pieces), or null
                                                     const float* __restrict__ sv,     // subdivision: piece vertices at the leaf index, ID in refPrim
                                                     const uint32_t* __restrict__ sdMask, uint32_t nTri,  //   bit i: leaf i < nTri is a piece; leaves >= nTri all are
                                                     float ovW,    // > 0: open by area + ovW x overlap with the other children
                                                     uint32_t cflags,    // kCQuant | kCFill3 | kCSortLeaf
                                                     float g3,   // > 0: open a 4th / 7th / 10th child only if its area > g3 x the complet's
                                                     const uint32_t* __restrict__ vix) {  // kIdx: 3 vertex indices per triangle into v
    __shared__ uint32_t sPrim[kGroupsPerBlock][kMaxStream];
    __shared__ uint32_t sW[kGroupsPerBlock][32];
    __shared__ uint32_t sBlk[kGroupsPerBlock][kStage][32];
    const uint32_t lane = threadIdx.x & 31, gl = lane & 15, grp = threadIdx.x >> 4;
    uint32_t* P = sPrim[grp];
    uint32_t* SW = sW[grp];
    const uint32_t n = __ldcg(&counters[cRefs]);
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
            // Children over kMaxLeaf triangles can be opened; pass SAH leaves adds small subtrees
            // whose split is cheaper. Pass fill slots (as HIPRT's collapse): once a group has
            // nothing left to open, it spends its free slots opening leaf subtrees, largest first.
            float ar = -1.0f;  // area if the child can be opened in this pass, else -1
            [[maybe_unused]] bool pass2 = false;
            [[maybe_unused]] uint32_t cap2 = kWide;  // pass 2 stops here (fill: 12; fill3: next multiple of 3)
            // Quantization-aware: rate children by the 8-bit box the RT core sees (on the complet's grid).
            const bool useQ = (cflags & kCQuant) && active;
            float qo[3] = {0, 0, 0}, qs[3] = {0, 0, 0}, qi[3] = {0, 0, 0};
            if (useQ) {
                const Node& sf = nodes[bin];
                for (int a = 0; a < 3; ++a) {
                    const uint8_t e = chooseExponentD(sf.lo[a], sf.hi[a]);
                    qo[a] = sf.lo[a];
                    qs[a] = e ? ldexpf(1.0f, e - 135) : 0.0f;
                    qi[a] = e ? ldexpf(1.0f, 135 - e) : 0.0f;
                }
            }
            auto qbox = [&](const Node& nb, float* lo, float* hi) {
                for (int a = 0; a < 3; ++a) {
                    lo[a] = nb.lo[a]; hi[a] = nb.hi[a];
                    if (useQ && qs[a] > 0.0f) {
                        lo[a] = qo[a] + qs[a] * fmaxf(floorf((nb.lo[a] - qo[a]) * qi[a]), 0.0f);
                        hi[a] = qo[a] + qs[a] * fminf(ceilf((nb.hi[a] - qo[a]) * qi[a]), 256.0f);
                    }
                }
            };
            const bool useOv = ovW > 0.0f;  // uniform: the overlap term's box loads and shuffles only when on
            float bl[3] = {0, 0, 0}, bh[3] = {-1, -1, -1};  // this lane's child box (overlap term)
            auto setKid = [&](uint32_t x) {
                kid = x;
                ar = -1.0f;
                if (useOv) qbox(nodes[x], bl, bh);
                bool open = x >= n && cnt[x] > kMaxLeaf;
                if constexpr (kFill || kSahLeaves)
                    open = open || (x >= n && (pass2 ? cnt[x] > 1 : kSahLeaves && prefersSplit(cost, x)));
                if (open) {
                    float lo[3], hi[3];
                    qbox(nodes[x], lo, hi);
                    ar = halfArea(lo, hi);
                } else {
                    kid |= kLeafBit;
                }
            };
            const uint2 lr0 = active ? childrenOf(nodes, bin) : make_uint2(0, 0);
            if (active && gl < 2) setKid(gl ? lr0.y : lr0.x);
            numKids = active ? 2 : 0;
            for (int it = 2; it < (kFill ? 2 * kWide : kWide); ++it) {  // fill: + one pass switch per group
                float m = ar;
                if (useOv) {  // score = area + w x sum over the other children of the overlap box's half area
                    float ov = 0.0f;
                    for (int j = 0; j < min(it, kWide); ++j) {  // numKids <= it: lanes past it hold no child (collapse -3%)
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
                bool go = active && m >= 0.0f;
                if (g3 > 0.0f) {  // uniform: every lane reaches the shuffle (numKids differs between the two groups)
                    const float wa = __shfl_sync(kFull, ar, who, kGroup);
                    if (go && !pass2 && numKids % 3 == 0)  // the next child starts a new group of 3 in the RT core
                        go = wa > g3 * halfArea(nodes[bin].lo, nodes[bin].hi);
                }
                if constexpr (kFill) {  // go and the switch are uniform per group; every lane must
                    go = go && numKids < (pass2 ? cap2 : (uint32_t)kWide);  // reach the group shuffles below
                    const uint32_t c2 = (cflags & kCFill3) ? min((numKids + 2) / 3 * 3, (uint32_t)kWide) : (uint32_t)kWide;
                    const bool toPass2 = active && !pass2 && !go && numKids < c2;
                    if (!__any_sync(kFull, go || toPass2)) break;
                    if (toPass2) {  // re-rate this group's children (all leaves now) for pass 2
                        pass2 = true;
                        cap2 = c2;
                        if (gl < numKids) setKid(kid & ~kLeafBit);
                    }
                } else {
                    if (!__any_sync(kFull, go)) break;
                }
                [[maybe_unused]] uint32_t left = 0;
                uint32_t right = 0;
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
            // Openable small subtrees left over (fill, SAH leaves) are leaves, not complets.
            if constexpr (kFill || kSahLeaves)
                if (active && gl < numKids && kid < kLeafBit && kid >= n && cnt[kid] <= kMaxLeaf) kid |= kLeafBit;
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
        if (cflags & kCSortLeaf) {  // largest triangle box first: the RT core tests a leaf in storage order
            float ka[kMaxLeaf];
#pragma unroll
            for (int k = 0; k < (int)kMaxLeaf; ++k) ka[k] = pc > (uint32_t)k ? halfArea(nodes[p[k]].lo, nodes[p[k]].hi) : -1.0f;
#pragma unroll
            for (int i = 0; i + 1 < (int)kMaxLeaf; ++i)
#pragma unroll
                for (int k = 0; k + 1 < (int)kMaxLeaf - i; ++k)
                    if (ka[k] < ka[k + 1]) {
                        const float t = ka[k]; ka[k] = ka[k + 1]; ka[k + 1] = t;
                        const uint32_t u = p[k]; p[k] = p[k + 1]; p[k + 1] = u;
                    }
        }
        // stream entry: the triangle ID, or under subdivision a piece's leaf index | kSubPiece
        // (vertices in sv at the leaf index, ID in refPrim)
        auto streamEntry = [&](uint32_t leaf) -> uint32_t {
            if (sv) return leaf >= nTri || (__ldg(sdMask + (leaf >> 5)) >> (leaf & 31) & 1) ? leaf | kSubPiece : leaf;
            return refPrim ? __ldg(refPrim + leaf) : leaf;
        };
        auto triSrc = [&](uint32_t e) -> const float* {
            return e & kSubPiece ? sv + 9 * (size_t)(e & ~kSubPiece) : v + 9 * (size_t)e;
        };
        auto primOf = [&](uint32_t e) -> uint32_t { return e & kSubPiece ? __ldg(refPrim + (e & ~kSubPiece)) & ~kSubPiece : e; };
        uint32_t incl = pc;
        for (int o = 1; o < kGroup; o <<= 1) {
            const uint32_t y = __shfl_up_sync(kFull, incl, o, kGroup);
            if (gl >= (uint32_t)o) incl += y;
        }
        const uint32_t off = incl - pc;            // my leaf's first stream position
        const uint32_t T = gShfl(incl, kGroup - 1);  // triangles in the stream
#pragma unroll
        for (int k = 0; k < (int)kMaxLeaf; ++k) if (pc > (uint32_t)k) P[off + k] = streamEntry(p[k]);
        __syncwarp();
        for (int s = 0; s < kSlots; ++s) {  // warm L1 with my triangles; the packing loop loads them
            const uint32_t t = gl + kGroup * s;
            if (t < T) {
                const uint32_t e = P[t];
                if (kIdx && !(e & kSubPiece)) {  // load the indices now (L1 for the packing), prefetch their vertices
                    for (int c = 0; c < 3; ++c) {
                        const float* src = v + 3 * (size_t)__ldg(vix + 3 * (size_t)e + c);
                        asm volatile("prefetch.global.L1 [%0];" ::"l"(src));
                    }
                } else {
                    const float* src = triSrc(e);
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
            if (kIdx && !(e & kSubPiece)) {
                for (int c = 0; c < 3; ++c) {
                    const float* src = v + 3 * (size_t)(live ? __ldg(vix + 3 * (size_t)e + c) : 0u);
                    for (int a = 0; a < 3; ++a) q[3 * c + a] = live ? __float_as_uint(__ldg(src + a)) : 0u;
                }
            } else {
                const float* src = triSrc(e);
                for (int k = 0; k < 9; ++k) q[k] = live ? __float_as_uint(__ldg(src + k)) : 0u;
            }
            return live ? primOf(e) : 0u;  // the ID stored in the block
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
                        orBitsShared(buf, 96 + primTop - tb * w, w, primOf(P[pos]));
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
