#pragma once
// Stage 4, collapse + encode: the binary BVH becomes complets and triangle blocks, in one kernel.
#include "common.cuh"

namespace ttu::qploc {

// Blocks and complets are assembled as 32 little-endian words (the layout of blas.hpp):
//   block:   w0-2 anchor xyz, w3-29 payload (payload bit 0 = block bit 96), w30 prim0 | class << 29,
//            w31 header (kx-1 | ky-1 << 5 | kz-1 << 10 | w-1 << 15 | n-1 << 20 | shift << 24 | mode << 29)
//   complet: w0 type | ex << 8 | ey << 16 | ez << 24, w1-3 origin, w4 leaf window, w5 firstTri << 24 |
//            slot << 28, w6 parent offset, w7 child-group offset, w8-31 child records (2 words each)
//
// One 16-lane group per complet, two per warp. A complet's triangle stream (its leaves' triangles
// in slot order, <= kMaxStream<kRanges>) is a list of triangle IDs in shared memory, each triangle's
// vertices loaded from L1 as the packing reaches it, one triangle
// per lane. Packing is greedy, but never cuts a leaf that fits one block, with the fit rule of buildTriangleBlock
// (rt_format/blas.cpp); each closed block is assembled in shared memory, then one atomic claims the
// complet's run of blocks and the group copies them out with coalesced stores.
constexpr int kGroup = 16;
constexpr int kGroupsPerBlock = kBlock / kGroup;
constexpr int kStage = 8;  // blocks per complet staged in shared memory (typical: 2)
template <bool kRanges> constexpr int kMaxStream = kWide * (kRanges ? kMaxRange : (int)kMaxLeaf);  // triangles in one complet's leaves
constexpr uint32_t kLeafStart = 1u << 31;  // in the triangle stream: the first triangle of a leaf
constexpr int kStack = kMaxLeaf < 2 ? 2 : kMaxLeaf;          // leaf walk: pending subtrees

// Block starts in a complet's stream: one bit per position, in kWords 64-bit words.
template <int kWords>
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

#ifndef PARPACK_HASH_BITS
#define PARPACK_HASH_BITS 16  // fewer: a test of the repeat after a wrong match
#endif
__device__ __forceinline__ uint32_t vertexHash(const uint32_t* p) {
    uint32_t h = p[0] * 0x9E3779B1u + p[1] * 0x85EBCA77u + p[2] * 0xC2B2AE3Du;
    h ^= h >> 15;
    return h * 0x2545F491u >> (32 - PARPACK_HASH_BITS);
}

// Packs triangles P[0..T) of a 16-lane group into blocks, in order, one block per find(). The window is the 16 triangles from the block's start bs; lane
// (t mod 16) keeps triangle t, so a new block only loads the triangles that the last one used up. Bit widths of every prefix of the window come from one parallel
// OR scan. Shared vertices: each triangle in turn announces its corners' keys (vertex ids, or 16-bit position hashes) and pool ids, and the later ones compare; it
// ends with the first triangle that does not fit. Hash matches are checked against the vertices; a wrong one repeats the block with whole positions. Same blocks
// as packing one triangle at a time (Packer: collapse -14% with vertex ids, -4% with hashes). Every call is for the whole warp; `on`: my group takes part.
template <bool kIdx>
struct WindowPacker {
    uint32_t t, q[9], id[3], prim, key01, key2, twin;  // my triangle; twin: equal corners (1-0, 2-0, 2-1)
    bool fresh, leaf0;  // leaf0: my triangle is the first of its leaf
    uint32_t anchor[3], prim0, ix, mineNew, nt, k[3], w, shift;  // the block found: nt triangles
    __device__ __forceinline__ void begin(uint32_t bs, uint32_t gl) {
        t = bs + ((gl - bs) & 15); prim = key01 = key2 = twin = 0; fresh = true; leaf0 = false;
        for (uint32_t& x : q) x = 0;
        for (uint32_t& x : id) x = 0;
    }
    __device__ __forceinline__ void find(bool on, uint32_t bs, uint32_t T, uint32_t gl, const uint32_t* P, const float* __restrict__ v, const uint32_t* __restrict__ vix) {
        const uint32_t rel = (gl - bs) & 15;
        const bool live = on && t < T;
        if (live && fresh) {
            prim = P[t] & ~kLeafStart; leaf0 = (P[t] & kLeafStart) != 0;
            if constexpr (kIdx) {
                for (int c = 0; c < 3; ++c) id[c] = __ldg(vix + 3 * (size_t)prim + c);
                for (int c = 0; c < 3; ++c) for (int x = 0; x < 3; ++x) q[3 * c + x] = __float_as_uint(__ldg(v + 3 * (size_t)id[c] + x));
            } else {
                for (int k = 0; k < 9; ++k) q[k] = __float_as_uint(__ldg(v + 9 * (size_t)prim + k));
                key01 = vertexHash(q) | vertexHash(q + 3) << 16; key2 = vertexHash(q + 6);
            }
            auto same = [&](int a, int b) { return kIdx ? id[a] == id[b] : q[3 * a] == q[3 * b] && q[3 * a + 1] == q[3 * b + 1] && q[3 * a + 2] == q[3 * b + 2]; };
            twin = (uint32_t)same(1, 0) | (uint32_t)same(2, 0) << 1 | (uint32_t)same(2, 1) << 2;
        }
        // widths of the block if it ended with my triangle
        uint32_t d[3], pd;
        for (int x = 0; x < 3; ++x) { anchor[x] = gShfl(q[x], bs & 15); d[x] = live ? (q[x] ^ anchor[x]) | (q[3 + x] ^ anchor[x]) | (q[6 + x] ^ anchor[x]) : 0; }
        prim0 = gShfl(prim, bs & 15);
        pd = live ? prim ^ prim0 : 0;
                for (int o = 1; o < kGroup; o <<= 1) {
            for (int x = 0; x < 3; ++x) { const uint32_t y = gShfl(d[x], (gl - o) & 15); if (rel >= (uint32_t)o) d[x] |= y; }
            const uint32_t y = gShfl(pd, (gl - o) & 15);
            if (rel >= (uint32_t)o) pd |= y;
        }
                        widths(d, pd, shift, k, w);
        const uint32_t ksum = k[0] + k[1] + k[2], triBits = 2 + rel * (kTriEntryBits + w);
        // shared vertices and the block's end
        if constexpr (kIdx)
            if (!__any_sync(kFull, live && (id[0] | id[1] | id[2]) >> kIdBits)) { findAtOnce(on, live, bs, gl, rel, ksum, triBits); return; }
        ix = 0; mineNew = 0; nt = 0;  // my corners' pool ids; which of them are new vertices; triangles in the block
        uint32_t hit[3];                       // per corner, its first match in an earlier triangle: pool id | triangle << 4 | corner << 8, or kInvalid
        const uint32_t tw = rel ? twin : 0;    // (a block's first triangle always stores three vertices)
        for (bool exact = false;; exact = true) {
            bool run = on;
            uint32_t np = 0;
            nt = 0;
            for (int c = 0; c < 3; ++c) hit[c] = kInvalid;
            for (uint32_t j = 0; j < (uint32_t)kGroup; ++j) {
                const int src = (bs + j) & 15;
                // the announcing triangle: key2 | pool ids << 16 | new vertices << 28 | fits << 30
                const bool n0 = hit[0] == kInvalid, n1 = hit[1] == kInvalid && !(tw & 1), n2 = hit[2] == kInvalid && !(tw & 6);
                const uint32_t i0 = n0 ? np : hit[0] & 15, i1 = n1 ? np + n0 : hit[1] != kInvalid ? hit[1] & 15 : i0;
                const uint32_t i2 = n2 ? np + n0 + n1 : hit[2] != kInvalid ? hit[2] & 15 : tw & 2 ? i0 : i1, add = (uint32_t)n0 + n1 + n2, all = np + add;
                const bool me = run && live && rel == j;
                if (me) { ix = (i0 & 15) | (i1 & 15) << 4 | (i2 & 15) << 8; mineNew = (uint32_t)n0 | (uint32_t)n1 << 1 | (uint32_t)n2 << 2; }
                uint32_t info = me ? key2 | ix << 16 | add << 28 | (uint32_t)(all <= (uint32_t)kGroup && (all - 1) * ksum + triBits <= 864) << 30 : 0;
                info = gShfl(info, src);
                run = run && (info >> 30 & 1);
                if (run) { np += info >> 28 & 3; nt = j + 1; }
                if (!__any_sync(kFull, run)) break;
                const bool open = run && live && rel > j;
                const uint32_t r0 = (info >> 16 & 15) | j << 4, r1 = (info >> 20 & 15) | j << 4 | 1 << 8, r2 = (info >> 24 & 15) | j << 4 | 2 << 8;
                auto take = [&](int c, bool e0, bool e1, bool e2) { if (open && hit[c] == kInvalid && (e0 || e1 || e2)) hit[c] = e0 ? r0 : e1 ? r1 : r2; };
                if constexpr (kIdx) {
                    const uint32_t y0 = gShfl(id[0], src), y1 = gShfl(id[1], src), y2 = gShfl(id[2], src);
                    for (int c = 0; c < 3; ++c) take(c, id[c] == y0, id[c] == y1, id[c] == y2);
                } else if (!exact) {
                    const uint32_t y01 = gShfl(key01, src), y0 = y01 & 0xffff, y1 = y01 >> 16, y2 = info & 0xffff, m0 = key01 & 0xffff, m1 = key01 >> 16;
                    take(0, m0 == y0, m0 == y1, m0 == y2); take(1, m1 == y0, m1 == y1, m1 == y2); take(2, key2 == y0, key2 == y1, key2 == y2);
                } else {
                    uint32_t eq = 0;  // bit 3 c + s: my corner c is its corner s
                    for (int s = 0; s < 3; ++s) {
                        uint32_t y[3];
                        for (int x = 0; x < 3; ++x) y[x] = gShfl(q[3 * s + x], src);
                        for (int c = 0; c < 3; ++c) eq |= (uint32_t)(q[3 * c] == y[0] && q[3 * c + 1] == y[1] && q[3 * c + 2] == y[2]) << (3 * c + s);
                    }
                    for (int c = 0; c < 3; ++c) take(c, eq >> (3 * c) & 1, eq >> (3 * c + 1) & 1, eq >> (3 * c + 2) & 1);
                }
            }
            if (kIdx || exact) break;
            bool wrong = false;
            if (on && rel < nt)
                for (int c = 0; c < 3; ++c)
                    if (hit[c] != kInvalid) {
                        const float* o = v + 9 * (size_t)(P[bs + (hit[c] >> 4 & 15)] & ~kLeafStart) + 3 * (hit[c] >> 8);
                        wrong |= ((q[3 * c] ^ __float_as_uint(__ldg(o))) | (q[3 * c + 1] ^ __float_as_uint(__ldg(o + 1))) | (q[3 * c + 2] ^ __float_as_uint(__ldg(o + 2)))) != 0;
                    }
            if (!__any_sync(kFull, wrong)) break;
        }
    }
    // Vertex ids, all 16 triangles at once: tab (32 shared words, set by the caller) keeps each id's first user, id << 6 | triangle << 2 | corner. Build -10 to -12%
    // against the turns in find(), same blocks. A window with an id of 2^26 or more takes the turns.
#ifndef QPLOC_ID_BITS
#define QPLOC_ID_BITS 26  // fewer: a test of that fallback
#endif
    static constexpr uint32_t kIdBits = QPLOC_ID_BITS, kTabBits = 5;  // (64 entries: 2 points slower)
    uint32_t* tab;
    __device__ __forceinline__ void findAtOnce(bool on, bool live, uint32_t bs, uint32_t gl, uint32_t rel, uint32_t ksum, uint32_t triBits) {
        constexpr uint32_t N = 1u << kTabBits;
        uint32_t todo = live ? 7 : 0, first[3] = {0, 0, 0};
        for (uint32_t round = 0; __any_sync(kFull, todo != 0); ++round) {  // two ids on one entry: the smaller wins, the other goes again with another hash
            for (uint32_t i = gl; i < N; i += kGroup) tab[i] = kInvalid;
            __syncwarp();
            auto at = [&](uint32_t x) { return round ? x * (0x9E3779B1u + 0x3C6EF372u * round) >> (32 - kTabBits) : x & (N - 1); };
            for (int c = 0; c < 3; ++c) if (todo >> c & 1) atomicMin(&tab[at(id[c])], id[c] << 6 | rel << 2 | c);
            __syncwarp();
            for (int c = 0; c < 3; ++c)
                if (todo >> c & 1) { const uint32_t e = tab[at(id[c])]; if (e >> 6 == id[c]) { first[c] = e & 63; todo &= ~(1u << c); } }
            __syncwarp();
        }
        const uint32_t turn = bs & 15, below = (1u << rel) - 1;
        auto inOrder = [&](bool b) { const uint32_t m = gBallot(b); return (m | m << 16) >> turn & 0xffffu; };  // bit = position in the window
        uint32_t np = 0, add = 0, own = 0;
        mineNew = 0;
        for (int c = 0; c < 3; ++c) { const bool nw = live && (!rel || first[c] == (rel << 2 | c)); np += __popc(inOrder(nw) & below); mineNew |= (uint32_t)nw << c; }
        for (int c = 0; c < 3; ++c) if (mineNew >> c & 1) own |= (np + add++ & 15) << (4 * c);
        ix = own;
        for (int c = 0; c < 3; ++c) { const uint32_t o = gShfl(own, (bs + (first[c] >> 2)) & 15); if (!(mineNew >> c & 1)) ix |= (o >> (4 * (first[c] & 3)) & 15) << (4 * c); }
        const uint32_t all = np + add;
        nt = __ffs(~inOrder(on && live && all <= (uint32_t)kGroup && (all - 1) * ksum + triBits <= 864)) - 1;
    }
    __device__ __forceinline__ void write(bool go, uint32_t* buf, uint32_t bs, uint32_t gl, uint32_t cls) {  // buf: 32 shared words
        const uint32_t rel = (gl - bs) & 15;
        const uint32_t head = gShfl((k[0] - 1) | (k[1] - 1) << 5 | (k[2] - 1) << 10 | (w - 1) << 15 | shift << 24, (bs + nt - 1) & 15);  // widths of the whole block
        if (go) { buf[gl] = 0; buf[gl + 16] = 0; }
        __syncwarp();
        if (go && rel < nt) {
            const uint32_t kx = (head & 31) + 1, ky = (head >> 5 & 31) + 1, kz = (head >> 10 & 31) + 1, bw = (head >> 15 & 31) + 1, sh = head >> 24 & 31;
            for (int c = 0; c < 3; ++c) {
                const uint32_t pid = ix >> (4 * c) & 15;
                if (!(mineNew >> c & 1) || !pid) continue;
                auto low = [&](uint32_t x, uint32_t b) { return b < 32 ? x & ((1u << b) - 1) : x; };
                const uint32_t zv = low(q[3 * c + 2] >> sh, kz), s = kx + ky;  // the vertex as 96 bits, then shifted into 4 words
                const uint64_t xy = low(q[3 * c] >> sh, kx) | (uint64_t)low(q[3 * c + 1] >> sh, ky) << kx, lo = s < 64 ? xy | (uint64_t)zv << s : xy;
                const uint32_t v0 = (uint32_t)lo, v1 = (uint32_t)(lo >> 32), v2 = s >= 64 ? zv : s > 32 ? zv >> (64 - s) : 0;
                const uint32_t bit = 96 + (pid - 1) * (s + kz), i = bit >> 5, r = bit & 31;
                const uint32_t o1 = __funnelshift_l(v0, v1, r), o2 = __funnelshift_l(v1, v2, r), o3 = __funnelshift_l(v2, 0, r);
                atomicOr(&buf[i], v0 << r);
                if (o1) atomicOr(&buf[i + 1], o1);
                if (o2) atomicOr(&buf[i + 2], o2);
                if (o3) atomicOr(&buf[i + 3], o3);
            }
            if (rel) {
                orBitsShared(buf, 96 + kPayloadTriTop - kTriEntryBits * rel, kTriEntryBits, (ix & 15) << kTriI0Shift | (ix >> 4 & 15) << kTriI1Shift | (ix >> 8 & 15) << kTriI2Shift);
                orBitsShared(buf, 96 + kPayloadTriTop - kTriEntryBits * (nt - 1) - rel * bw, bw, prim);
            }
        }
        __syncwarp();
        if (go) {
            if (gl < 3) buf[gl] = gl == 0 ? anchor[0] : gl == 1 ? anchor[1] : anchor[2];
            if (gl == 14) buf[30] = (prim0 & ((1u << 29) - 1)) | cls << 29;
            if (gl == 15) buf[31] = head | (nt - 1) << 20 | kLeafModeTriangles << 29;
        }
        __syncwarp();
    }
    __device__ __forceinline__ void next(uint32_t bs, uint32_t gl) {  // the block from bs is done
        fresh = ((gl - bs) & 15) < nt;
        if (fresh) t += kGroup;
    }
};

// Persistent kernel: each 16-lane group takes work-slot tickets in order (paper 3.4) and polls
// its slot. An item is (binary node, complet index). The group picks the complet's children,
// gives each internal child a complet index (contiguous: the child group) and a work slot (the
// first child it keeps for itself), then encodes the complet and its leaf blocks. Slot s is only
// ever filled by an item whose own ticket is lower, so the lowest waiting ticket always gets its
// item: no deadlock, whatever the residency. A group that finds no item and sees every leaf
// reference placed knows none can arrive and stops.
template <bool kIdx, bool kRanges>  // kIdx: indexed input (vix: 3 vertex indices per triangle); kRanges: the tree's leaves are ranges of `ids`, the sorted triangles (FPLOC)
// 7 blocks per SM (<= 72 registers, a small spill): more warps hide the scattered vertex and node loads;
// measured collapse -9% Bistro, -14% Power Plant, -13% dragon against the uncapped 91 registers (5 blocks).
__global__ void __launch_bounds__(kBlock, 7) collapseKernel(const Node* __restrict__ nodes, const uint32_t* __restrict__ cnt,
                                                     uint64_t* slots, uint32_t* info,
                                                     const float* __restrict__ v, uint32_t cls, uint32_t* counters,
                                                     uint32_t* out, uint32_t capUnits, uint32_t n,
                                                     float ovW,    // > 0: open by area + ovW x overlap with the other children
                                                     const uint32_t* __restrict__ vix,  // kIdx: 3 vertex indices per triangle into v
                                                     uint32_t shards, const uint32_t* __restrict__ ids) {
    constexpr int kSlots = (kMaxStream<kRanges> + kGroup - 1) / kGroup;  // stream positions per lane
    __shared__ uint32_t sPrim[kGroupsPerBlock][kMaxStream<kRanges>];
    __shared__ uint32_t sW[kGroupsPerBlock][32];
    __shared__ uint32_t sBlk[kGroupsPerBlock][kStage][32];
    const uint32_t lane = threadIdx.x & 31, gl = lane & 15, grp = threadIdx.x >> 4;
    uint32_t* P = sPrim[grp];
    uint32_t* SW = sW[grp];
    volatile uint64_t* vslots = slots;
    volatile uint32_t* vcount = counters;
    const uint32_t shard = shardAt(myShard(shards));

    uint64_t item = kInvalid64;
    uint32_t ticket = 0, backoff = 32;
    bool hasTicket = false, finished = false;
    while (true) {
        // ---- get an item (all collectives at warp level: the two groups may be in different states)
        const bool want = !finished && item == kInvalid64;
        const bool needTicket = want && !hasTicket;
        const uint32_t tm = __ballot_sync(kFull, needTicket && gl == 0);  // one atomic for both groups, here and below
        uint32_t tk = 0;
        if (lane == 0 && tm) tk = atomicAdd(&counters[cTicket], __popc(tm));
        tk = __shfl_sync(kFull, tk, 0) + ((lane & 16) && (tm & 1));
        if (needTicket) { ticket = tk; hasTicket = true; if (tk >= maxSlots(n, kRanges)) finished = true; }  // no item reaches a slot past maxSlots
        const bool poll = want && !finished;
        unsigned long long e = kInvalid64;
        uint32_t d = 0;
        if (poll && gl == 0) {
            e = vslots[ticket];
        }
        e = gShfl64(e, 0);
        if (__any_sync(kFull, poll && e == kInvalid64)) {
            __threadfence();  // slot read first: see the comment above
            if (poll) for (uint32_t s = gl; s < shards; s += kGroup) d += vcount[shardAt(s) + sDone];
            for (int o = 8; o; o >>= 1) d += __shfl_xor_sync(kFull, d, o, kGroup);
        }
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
        uint32_t kid = 0, numKids = 0, kc = 0;  // kc: triangles under the child
        {  // greedy: open the largest-area internal child until there are 12
            // Children over kMaxLeaf triangles can be opened (FPLOC: also the merges marked kSplitBit, but never a range).
            float ar = -1.0f;  // area if the child can be opened, else -1
            const bool useOv = ovW > 0.0f;  // uniform: the overlap term's box loads and shuffles only when on
            float bl[3] = {0, 0, 0}, bh[3] = {-1, -1, -1};  // this lane's child box (overlap term)
            auto setKid = [&](uint32_t x) {
                kid = x;
                ar = -1.0f;
                Node nd;
                if (!kRanges && x < n) leafBox<kIdx>(v, vix, x, nd.lo, nd.hi); else nd = nodes[x];
                if (useOv) for (int a = 0; a < 3; ++a) { bl[a] = nd.lo[a]; bh[a] = nd.hi[a]; }
                const uint32_t c = kRanges ? cnt[x] : 0;  // | kSplitBit: opened even if small
                kc = kRanges ? c & ~kSplitBit : x < n ? 1 : countOf(nd.left, nd.right);
                if ((kc > kMaxLeaf || (c & kSplitBit)) && (!kRanges || nd.right != kInvalid)) ar = halfArea(nd.lo, nd.hi);
                else kid |= kLeafBit;
            };
            const uint2 lr0 = active ? childrenOf<!kRanges>(nodes, bin) : make_uint2(0, 0);
            if (active && gl < 2) setKid(gl ? lr0.y : lr0.x);
            numKids = active ? 2 : 0;
            for (int it = 2; it < kWide; ++it) {
                float m = ar;
                if (useOv) {  // score = area + w x sum over the other children of the overlap box's half area
                    float ov = 0.0f;
                    for (int j = 0; j < it; ++j) {  // numKids <= it: lanes past it hold no child (collapse -3%)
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
                const bool go = active && m >= 0.0f;
                if (!__any_sync(kFull, go)) break;
                uint32_t left = 0, right = 0;
                if (go && gl == who) {
                    const uint2 lr = childrenOf<!kRanges>(nodes, kid);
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
        // Internal children by triangle count, fewest first. The RT core walks depth first and, when a ray starts inside several boxes, seems to take the lowest slot
        // first: a wrong turn then costs little, and a big subtree is met with a hit already found (Power Plant bounce rays -16%, other scenes unchanged).
        {
            const uint32_t key = isInt ? kc << 4 | gl : kInvalid;
            uint32_t rank = 0;
            for (int o = 1; o < kGroup; ++o) rank += __shfl_xor_sync(kFull, key, o, kGroup) < key;
            if (isInt) SW[rank] = kid;
            __syncwarp();
            if (isInt) kid = SW[__popc(intMask & ((1u << gl) - 1))];
            __syncwarp();
        }
        uint32_t base = 0, extra = 0;
        const uint32_t nOther = __shfl_xor_sync(kFull, nInt, 16), xInt = nInt ? nInt - 1 : 0, xOther = nOther ? nOther - 1 : 0;  // the warp's other group
        if (lane == 0 && nInt + nOther) {
            base = atomicAdd(&counters[cAlloc], nInt + nOther);
            if (xInt + xOther) extra = atomicAdd(&counters[cSlots], xInt + xOther);
        }
        base = __shfl_sync(kFull, base, 0) + (lane & 16 ? nOther : 0);
        extra = __shfl_sync(kFull, extra, 0) + (lane & 16 ? xOther : 0);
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
        if (leafKid) lp = kc;
        for (int o = 16; o; o >>= 1) lp += __shfl_xor_sync(kFull, lp, o);
        __threadfence();
        if (lane == 0 && lp) atomicAdd(&counters[shard + sDone], lp);

        // ---- encode. Leaf triangles of my slot, in order (<= kMaxLeaf: a register stack and list). kRanges: p holds first position | triangles - 1 << 26.
        uint32_t p[kMaxLeaf] = {}, pc = 0, np = 0;
        if (leafKid) {
            uint32_t st[kStack] = {kv};
            int sp = 1;
            while (sp) {
                const uint32_t x = st[0];
#pragma unroll
                for (int k = 0; k + 1 < kStack; ++k) st[k] = st[k + 1];
                --sp;
                if (!kRanges && x < n) {
#pragma unroll
                    for (int k = 0; k < (int)kMaxLeaf; ++k) if (pc == (uint32_t)k) p[k] = x;
                    ++pc;
                    continue;
                }
                const uint2 lr = childrenOf<!kRanges>(nodes, x);
                if (kRanges && lr.y == kInvalid) {
                    const uint32_t m = cnt[x];
#pragma unroll
                    for (int k = 0; k < (int)kMaxLeaf; ++k) if (np == (uint32_t)k) p[k] = lr.x | (m - 1) << 26;
                    ++np; pc += m;
                    continue;
                }
                // prefetch both children: the walk then waits about once per level, not once per node (collapse -2%)
                if (kRanges || lr.x >= n) asm volatile("prefetch.global.L1 [%0];" ::"l"(nodes + lr.x));
                if (kRanges || lr.y >= n) asm volatile("prefetch.global.L1 [%0];" ::"l"(nodes + lr.y));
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
        if constexpr (kRanges) {
#pragma unroll
            for (int k = 0, at = off; k < (int)kMaxLeaf; ++k)
                if (np > (uint32_t)k) for (uint32_t r = 0, m = (p[k] >> 26) + 1; r < m; ++r, ++at) P[at] = __ldg(ids + (p[k] & 0x3ffffffu) + r) | (at == (int)off ? kLeafStart : 0);
        } else {
#pragma unroll
            for (int k = 0; k < (int)kMaxLeaf; ++k) if (pc > (uint32_t)k) P[off + k] = p[k] | (k == 0 ? kLeafStart : 0);
        }
        __syncwarp();
        for (int s = 0; s < kSlots; ++s) {  // warm L1 with my triangles; the packing loop loads them
            const uint32_t t = gl + kGroup * s;
            if (t < T) {
                const uint32_t e = P[t] & ~kLeafStart;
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
        // Packing, a block at a time (WindowPacker).
        Starts<(kMaxStream<kRanges> + 63) / 64> starts;
        starts.clear();
        uint32_t tail = 0, numBlocks = 0, first = 0;
        bool overflow = false, fitsOut = false;  // overflow: more blocks than the staging holds; pass 1 packs those from `tail` on
        uint32_t* blocksOut = out;
        WindowPacker<kIdx> pk;
        pk.tab = SW;  // (written by the packing only after a find)
        for (int pass = 0; pass < 2; ++pass) {
            bool on = pass == 0 ? T > 0 : overflow && fitsOut;
            uint32_t bs = pass == 0 ? 0 : tail, blk = pass == 0 ? 0 : kStage;
            pk.begin(bs, gl);
            while (__any_sync(kFull, on)) {
                pk.find(on, bs, T, gl, P, v, vix);
                {  // Leaves stay whole: a block that would end inside a leaf ends before that leaf (unless it holds nothing else). A ray then reads one block per leaf,
                   // not about 1.4: rays -4% on average for 5 to 11% more blocks.
                    const uint32_t b = gBallot(on && pk.t < T && pk.leaf0), m = ((b | b << 16) >> (bs & 15)) & ((1u << pk.nt) - 1) & 0xfffeu;  // leaf starts in the block
                    if (on && m && bs + pk.nt < T && !(P[bs + pk.nt] & kLeafStart)) pk.nt = 31 - __clz(m);
                }
                // write the block
                const bool go = on && (pass == 1 || blk < (uint32_t)kStage);
                if (__any_sync(kFull, go)) {
                    uint32_t* buf = pass == 1 ? SW : sBlk[grp][blk < (uint32_t)kStage ? blk : 0];
                    pk.write(go, buf, bs, gl, cls);
                    if (go && pass == 1) { blocksOut[blk * 32 + gl] = SW[gl]; blocksOut[blk * 32 + gl + 16] = SW[gl + 16]; }
                    __syncwarp();
                }
                if (on) {
                    if (pass == 0) starts.set(bs);
                    pk.next(bs, gl);
                    bs += pk.nt; ++blk;
                    on = bs < T;
                    if (pass == 0 && on && blk == (uint32_t)kStage) { overflow = true; tail = bs; }
                }
            }
            if (pass == 1) break;
            // Claim this complet's blocks (from the shared allocator: right after whatever came last) and copy the staged ones.
            numBlocks = starts.count();
            const uint32_t bOther = __shfl_xor_sync(kFull, numBlocks, 16);
            if (lane == 0 && numBlocks + bOther) { first = atomicAdd(&counters[cAlloc], numBlocks + bOther); atomicAdd(&counters[shard + sBlocks], numBlocks + bOther); }
            first = __shfl_sync(kFull, first, 0) + (lane & 16 ? bOther : 0);
            blocksOut = out + (size_t)first * 32;
            fitsOut = (uint64_t)first + numBlocks <= capUnits && c < capUnits;  // else: count only
            if (active && gl == 0 && !fitsOut) atomicExch(&counters[cOverflow], 1u);
            if (fitsOut) {
                for (uint32_t b = gl; b < numBlocks; b += kGroup) info[first + b] = kBlockUnit;  // for refits
                for (uint32_t b2 = 0; b2 < min(numBlocks, (uint32_t)kStage); ++b2) { blocksOut[b2 * 32 + gl] = sBlk[grp][b2][gl]; blocksOut[b2 * 32 + gl + 16] = sBlk[grp][b2][gl + 16]; }
            }
            __syncwarp();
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
                    Node ch;
                    if (!kRanges && kv < n) leafBox<kIdx>(v, vix, kv, ch.lo, ch.hi); else ch = nodes[kv];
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

}  // namespace ttu::qploc
