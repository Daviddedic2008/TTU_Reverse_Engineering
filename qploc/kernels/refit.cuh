#pragma once
// Refit: new vertex positions, same triangles, same tree. Works on the finished complets and blocks of either builder (QPLOC, FPLOC).
//   prepareKernel  once per build: per complet its internal child count, and the list of complets without internal children
//   refitKernel    bottom-up, every complet once: re-encodes its blocks in place, then its child boxes from the full-precision ones
//   repackKernel   only complets with a block that no longer fits (more coordinate bits differ from the anchor, or vertices that
//                  shared a pool entry have separated): packs the same triangles, in the same order, into new blocks
// Repacked blocks go back where they were if there are no more of them than room, else to the end of the output, exactly as many as needed (the old place is
// lost). They must stay behind their complet: the RT core reads the leaf window's offset as unsigned.
// Any 3 triangles fit one block (8 x 96 vertex bits + 2 + 2 x 42 <= 864), so a complet of T triangles never needs more than
// ceil(T / 3) blocks: its third move claims that many, and is its last.
#include "collapse.cuh"

namespace ttu::qploc {

// Per output unit, in the binary nodes' memory (free after the build). Only complets' entries are used.
// Node::left = children arrived, Node::right = internal children | room for blocks << 8 (0: never moved, as many as it
// has) | times moved << 16.
constexpr int kMaxTris = kWide * 16;  // triangles in one complet's leaves: FPLOC, a full block per slot

__device__ __forceinline__ uint32_t gOr(uint32_t v) {
    for (int o = 8; o; o >>= 1) v |= __shfl_xor_sync(kFull, v, o, kGroup);
    return v;
}
__device__ __forceinline__ uint32_t getBits(const uint32_t* w, uint32_t bit, uint32_t nb) {  // nb < 32
    const uint32_t i = bit >> 5, sh = bit & 31;
    uint32_t v = w[i] >> sh;
    if (sh + nb > 32) v |= w[i + 1] << (32 - sh);
    return v & ((1u << nb) - 1);
}
template <bool kIdx>
__device__ __forceinline__ void loadTri(const float* __restrict__ v, const uint32_t* __restrict__ vix, uint32_t e, uint32_t q[9]) {
    for (int c = 0; c < 3; ++c) {
        const float* s = kIdx ? v + 3 * (size_t)__ldg(vix + 3 * (size_t)e + c) : v + 9 * (size_t)e + 3 * c;
        for (int a = 0; a < 3; ++a) q[3 * c + a] = __float_as_uint(__ldg(s + a));
    }
}

// One group writes a block (whole warp calls; only `go` groups write). Per lane: pool vertex gl, and triangle tb of the block
// (kInvalid: none) with its three pool indices ix and its primitive ID.
struct BlockInfo { uint32_t anchor[3], k[3], shift, np, nt, w, w30; };
__device__ void writeBlock(bool go, uint32_t* buf, uint32_t gl, const BlockInfo& b, const uint32_t vtx[3], uint32_t tb, uint32_t ix, uint32_t prim, uint32_t* dst) {
    if (go) { buf[gl] = 0; buf[gl + 16] = 0; }
    __syncwarp();
    if (go) {
        if (gl >= 1 && gl < b.np) {
            uint32_t bit = 96 + (gl - 1) * (b.k[0] + b.k[1] + b.k[2]);
            for (int a = 0; a < 3; ++a) { orBitsShared(buf, bit, b.k[a], vtx[a] >> b.shift); bit += b.k[a]; }
        }
        if (tb != kInvalid && tb > 0) {
            orBitsShared(buf, 96 + kPayloadTriTop - kTriEntryBits * tb, kTriEntryBits,
                         (ix & 15) << kTriI0Shift | ((ix >> 4) & 15) << kTriI1Shift | ((ix >> 8) & 15) << kTriI2Shift);
            orBitsShared(buf, 96 + kPayloadTriTop - kTriEntryBits * (b.nt - 1) - tb * b.w, b.w, prim);
        }
    }
    __syncwarp();
    if (go) {
        if (gl < 3) buf[gl] = gl == 0 ? b.anchor[0] : gl == 1 ? b.anchor[1] : b.anchor[2];
        if (gl == 14) buf[30] = b.w30;
        if (gl == 15)
            buf[31] = (b.k[0] - 1) | (b.k[1] - 1) << 5 | (b.k[2] - 1) << 10 | (b.w - 1) << 15 | (b.nt - 1) << 20 | b.shift << 24 | kLeafModeTriangles << 29;
    }
    __syncwarp();
    if (go) { dst[gl] = buf[gl]; dst[gl + 16] = buf[gl + 16]; }
    __syncwarp();
}

__global__ void refitInitKernel(uint32_t* counters, uint32_t full) {
    if (full) counters[cStarts] = counters[cChunk] = 0;
    counters[cRefitTicket] = counters[cRepack] = counters[cRepackTicket] = 0;
}

__global__ void __launch_bounds__(kBlock) prepareKernel(const uint32_t* __restrict__ out, uint32_t capUnits, const uint32_t* __restrict__ info,
                                                        Node* box, uint32_t* starts, uint32_t* counters) {
    if (counters[cOverflow]) return;
    const uint32_t units = min(counters[cAlloc], capUnits), lane = threadIdx.x & 31;
    while (true) {  // one warp takes 1024 units at a time: no host round trip for the unit count
        uint32_t b = lane == 0 ? atomicAdd(&counters[cChunk], 1024) : 0;
        b = __shfl_sync(kFull, b, 0);
        if (b >= units) return;
        for (uint32_t i = b + lane; i < b + 1024; i += 32) {
            bool start = false;
            if (i < units && info[i] != kBlockUnit) {
                uint32_t nInt = 0;
                for (int s = 0; s < kWide; ++s) { const uint32_t r = out[(size_t)i * 32 + 9 + 2 * s]; nInt += ((r >> 16) & 0xff) == kChildUsed && !(r >> 24); }
                box[i].left = 0; box[i].right = nInt;
                start = nInt == 0;
            }
            const uint32_t m = __ballot_sync(kFull, start);
            uint32_t at = lane == 0 && m ? atomicAdd(&counters[cStarts], __popc(m)) : 0;
            at = __shfl_sync(kFull, at, 0);
            if (start) starts[at + __popc(m & ((1u << lane) - 1))] = i;
        }
    }
}

// Leaf children of the complet in SW: byte 7 of a record = blocks advanced | end triangle << 3. Lane s: its leaf's end as
// 16 x block + triangle (0: not a leaf); returns the number of blocks.
__device__ __forceinline__ uint32_t leafEnds(bool leaf, uint32_t byte7, uint32_t gl, uint32_t& end) {
    uint32_t adv = leaf ? byte7 & 7 : 0;
    for (int o = 1; o < kGroup; o <<= 1) { const uint32_t y = __shfl_up_sync(kFull, adv, o, kGroup); if (gl >= (uint32_t)o) adv += y; }
    end = leaf ? adv * 16 + (byte7 >> 3) : 0;
    return gShfl(adv, kGroup - 1);
}

// Persistent, 16 lanes per complet. A group takes a complet without internal children and climbs: the last child to arrive at a
// parent goes on with it.
template <bool kIdx>
__global__ void __launch_bounds__(kBlock) refitKernel(uint32_t* out, Node* box, const uint32_t* __restrict__ starts, uint32_t* counters,
                                                      const float* __restrict__ v, const uint32_t* __restrict__ vix, uint32_t* fails) {
    __shared__ uint32_t sW[kGroupsPerBlock][32], sB[kGroupsPerBlock][32], sV[kGroupsPerBlock][16][3], sBox[kGroupsPerBlock][kWide][6], sEnd[kGroupsPerBlock][kGroup];
    const uint32_t gl = threadIdx.x & 15, grp = threadIdx.x >> 4;
    uint32_t *SW = sW[grp], *B = sB[grp], *E = sEnd[grp];
    auto V = sV[grp];
    auto X = sBox[grp];
    if (counters[cOverflow]) return;
    const uint32_t nStarts = counters[cStarts];
    uint32_t c = kInvalid;
    bool finished = false;
    while (true) {
        const bool want = c == kInvalid && !finished;
        uint32_t t = want && gl == 0 ? atomicAdd(&counters[cRefitTicket], 1) : 0;
        t = gShfl(t, 0);
        if (want) { if (t < nStarts) c = starts[t]; else finished = true; }
        if (__all_sync(kFull, finished)) return;
        const bool active = c != kInvalid;
        if (active) { SW[gl] = out[(size_t)c * 32 + gl]; SW[gl + 16] = out[(size_t)c * 32 + gl + 16]; }
        __syncwarp();
        // ---- children: internal boxes from their own refit, leaf boxes from the triangles below
        const uint32_t r1 = active && gl < kWide ? SW[9 + 2 * gl] : 0;
        const bool used = ((r1 >> 16) & 0xff) == kChildUsed, leaf = used && (r1 >> 24), isInt = used && !leaf;
        const uint32_t intMask = gBallot(isInt);
        float bl[3] = {FLT_MAX, FLT_MAX, FLT_MAX}, bh[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
        if (isInt) {
            const float4* s = reinterpret_cast<const float4*>(box + (uint32_t)(c + (int32_t)SW[7] + __popc(intMask & ((1u << gl) - 1))));
            const float4 a = __ldcg(s);  // L2: written during this launch, maybe by another SM
            const float2 b = __ldcg(reinterpret_cast<const float2*>(s + 1));
            bl[0] = a.x; bl[1] = a.y; bl[2] = a.z; bh[0] = a.w; bh[1] = b.x; bh[2] = b.y;
        }
        uint32_t end;
        const uint32_t nBlocks = leafEnds(leaf, r1 >> 24, gl, end);
        uint32_t* blocks = active ? out + ((int64_t)c + (int32_t)SW[4] / 128) * 32 : out;
        E[gl] = end;
        if (gl < kWide) for (int a = 0; a < 3; ++a) { X[gl][a] = 0xffffffffu; X[gl][3 + a] = 0; }
        __syncwarp();
        // ---- its blocks
        const uint32_t maxBlocks = max(nBlocks, __shfl_xor_sync(kFull, nBlocks, 16));
        bool fail = false;
        for (uint32_t b = 0; b < maxBlocks; ++b) {
            const bool go = active && b < nBlocks;
            uint32_t* blk = blocks + b * 32;
            if (go) {
                B[gl] = blk[gl]; B[gl + 16] = blk[gl + 16];
                if (gl < 2 && b + 1 < nBlocks) asm volatile("prefetch.global.L1 [%0];" ::"l"(blk + 32 + 16 * gl));
            }
            __syncwarp();
            BlockInfo bi = {};
            uint32_t ix = 0, prim = 0, q[9] = {}, tb = kInvalid, pool = 0;
            if (go) {
                const uint32_t h = B[31];
                bi.w30 = B[30]; bi.nt = ((h >> 20) & 15) + 1; bi.w = ((h >> 15) & 31) + 1;
                if (gl < bi.nt) {
                    tb = gl;
                    prim = bi.w30 & ((1u << 29) - 1);
                    ix = 0x210;
                    if (gl) {
                        ix = getBits(B, 96 + kPayloadTriTop - kTriEntryBits * gl, kTriEntryBits) >> kTriI0Shift;
                        prim = (prim & ~((1u << bi.w) - 1)) | getBits(B, 96 + kPayloadTriTop - kTriEntryBits * (bi.nt - 1) - gl * bi.w, bi.w);
                    }
                    loadTri<kIdx>(v, vix, prim, q);
                    uint32_t s = 0;
                    while (s + 1 < kWide && E[s] <= b * 16 + gl) ++s;  // the leaf child this triangle belongs to
                    for (int a = 0; a < 3; ++a) {
                        const float x = __uint_as_float(q[a]), y = __uint_as_float(q[3 + a]), z = __uint_as_float(q[6 + a]);
                        atomicMin(&X[s][a], orderedBits(fminf(x, fminf(y, z))));
                        atomicMax(&X[s][3 + a], orderedBits(fmaxf(x, fmaxf(y, z))));
                    }
                    for (int j = 0; j < 3; ++j) {
                        const uint32_t p = (ix >> (4 * j)) & 15;
                        for (int a = 0; a < 3; ++a) V[p][a] = q[3 * j + a];
                        pool |= 1u << p;
                    }
                }
            }
            __syncwarp();
            uint32_t d[3] = {}, vtx[3] = {}, bad = 0;
            if (go) {
                for (int a = 0; a < 3; ++a) { bi.anchor[a] = V[0][a]; vtx[a] = V[gl][a]; }
                if (tb != kInvalid)
                    for (int j = 0; j < 3; ++j)
                        for (int a = 0; a < 3; ++a) {
                            bad |= V[(ix >> (4 * j)) & 15][a] ^ q[3 * j + a];  // a shared vertex that no longer is
                            d[a] |= q[3 * j + a] ^ bi.anchor[a];
                        }
            }
            pool = gOr(pool | (bad ? 1u << 16 : 0u));
            for (int a = 0; a < 3; ++a) d[a] = gOr(d[a]);
            if (go) {
                uint32_t unused;
                widths(d, 0, bi.shift, bi.k, unused);
                bi.np = 32 - __clz(pool & 0xffff);
                fail |= (pool >> 16) || (bi.np - 1) * (bi.k[0] + bi.k[1] + bi.k[2]) + 2 + (bi.nt - 1) * (kTriEntryBits + bi.w) > 864;
            }
            const bool wr = go && !fail;
            if (__any_sync(kFull, wr)) writeBlock(wr, B, gl, bi, vtx, tb, ix, prim, blk);
        }
        if (leaf) for (int a = 0; a < 3; ++a) { bl[a] = fromOrdered(X[gl][a]); bh[a] = fromOrdered(X[gl][3 + a]); }
        // ---- the complet
        float lo[3], hi[3];
        for (int a = 0; a < 3; ++a) {
            lo[a] = bl[a]; hi[a] = bh[a];
            for (int o = 8; o; o >>= 1) { lo[a] = fminf(lo[a], __shfl_xor_sync(kFull, lo[a], o, kGroup)); hi[a] = fmaxf(hi[a], __shfl_xor_sync(kFull, hi[a], o, kGroup)); }
        }
        uint32_t next = kInvalid;
        if (active) {
            uint32_t* dst = out + (size_t)c * 32;
            uint8_t ex[3];
            uint32_t qz[6];
            for (int a = 0; a < 3; ++a) {
                ex[a] = chooseExponentD(lo[a], hi[a]);
                if (!ex[a]) { qz[2 * a] = 0; qz[2 * a + 1] = 255; continue; }
                const float inv = ldexpf(1.0f, 135 - ex[a]);
                const float l = fminf(fmaxf(floorf(__fsub_rd(bl[a], lo[a]) * inv), 0.0f), 255.0f);
                qz[2 * a] = (uint32_t)l;
                qz[2 * a + 1] = (uint32_t)fminf(fmaxf(ceilf(__fsub_ru(bh[a], lo[a]) * inv) - 1.0f, l), 255.0f);
            }
            if (used) {
                dst[8 + 2 * gl] = qz[0] | qz[1] << 8 | qz[2] << 16 | qz[3] << 24;
                dst[9 + 2 * gl] = qz[4] | qz[5] << 8 | (r1 & 0xffff0000u);
            }
            if (gl == 0) {
                *reinterpret_cast<uint4*>(dst) = make_uint4(kCompletType | (uint32_t)ex[0] << 8 | (uint32_t)ex[1] << 16 | (uint32_t)ex[2] << 24,
                                                            __float_as_uint(lo[0]), __float_as_uint(lo[1]), __float_as_uint(lo[2]));
                if (fail) fails[atomicAdd(&counters[cRepack], 1)] = c;
                float4* s = reinterpret_cast<float4*>(box + c);
                s[0] = make_float4(lo[0], lo[1], lo[2], hi[0]);
                *reinterpret_cast<float2*>(s + 1) = make_float2(hi[1], hi[2]);
                box[c].left = 0;  // all my children are in: ready for the next refit
                if (SW[6]) {
                    const uint32_t p = c + (int32_t)SW[6];
                    const uint32_t need = __ldcg(&box[p].right) & 0xff;
                    __threadfence();
                    if (atomicAdd(&box[p].left, 1) + 1 == need) next = p;
                    __threadfence();
                }
            }
        }
        next = gShfl(next, 0);
        if (active) c = next;
        __syncwarp();
    }
}

// Persistent, 16 lanes per complet of the fail list. The boxes are already right: only blocks, the leaf window and the leaves' ends change.
template <bool kIdx>
__global__ void __launch_bounds__(kBlock) repackKernel(uint32_t* out, uint32_t capUnits, Node* box, uint32_t* counters,
                                                       const float* __restrict__ v, const uint32_t* __restrict__ vix, const uint32_t* __restrict__ fails) {
    __shared__ uint32_t sP[kGroupsPerBlock][kMaxTris], sBase[kGroupsPerBlock][kMaxTris / 3 + 2], sB[kGroupsPerBlock][32], sBlk[kGroupsPerBlock][kStage][32];
    const uint32_t gl = threadIdx.x & 15, grp = threadIdx.x >> 4;
    uint32_t *P = sP[grp], *base = sBase[grp], *B = sB[grp];
    const uint32_t nFails = counters[cRepack];
    while (true) {
        uint32_t t = gl == 0 ? atomicAdd(&counters[cRepackTicket], 1) : 0;
        t = gShfl(t, 0);
        const bool active = t < nFails;
        if (!__any_sync(kFull, active)) return;
        const uint32_t c = active ? fails[t] : 0;
        uint32_t* dst = out + (size_t)c * 32;
        const uint32_t r1 = active && gl < kWide ? dst[9 + 2 * gl] : 0;
        const bool leaf = ((r1 >> 16) & 0xff) == kChildUsed && (r1 >> 24);
        uint32_t end;
        const uint32_t nBlocks = leafEnds(leaf, r1 >> 24, gl, end);
        uint32_t first = active ? c + (int32_t)dst[4] / 128 : 0;
        // ---- the triangle stream, and each leaf's end in it
        uint32_t T = 0;
        const uint32_t maxBlocks = max(nBlocks, __shfl_xor_sync(kFull, nBlocks, 16));
        for (uint32_t b = 0; b < maxBlocks; ++b) {
            if (b >= nBlocks) continue;
            const uint32_t* blk = out + (size_t)(first + b) * 32;
            const uint32_t h = blk[31], nt = ((h >> 20) & 15) + 1, w = ((h >> 15) & 31) + 1, p0 = blk[30] & ((1u << 29) - 1);
            if (gl < nt) P[T + gl] = gl ? (p0 & ~((1u << w) - 1)) | getBits(blk, 96 + kPayloadTriTop - kTriEntryBits * (nt - 1) - gl * w, w) : p0;
            if (gl == 0) base[b] = T;
            T += nt;
        }
        if (gl == 0) base[nBlocks] = T;
        __syncwarp();
        if (leaf) end = base[end >> 4] + (end & 15);
        const uint32_t cls = active ? out[(size_t)first * 32 + 30] >> 29 : 0;
        if (!active) T = 0;
        for (uint32_t i = gl; i < T; i += kGroup) {
            if constexpr (kIdx) {
                for (int k = 0; k < 3; ++k) asm volatile("prefetch.global.L1 [%0];" ::"l"(v + 3 * (size_t)__ldg(vix + 3 * (size_t)P[i] + k)));
            } else {
                asm volatile("prefetch.global.L1 [%0];" ::"l"(v + 9 * (size_t)P[i]));
                asm volatile("prefetch.global.L1 [%0];" ::"l"(v + 9 * (size_t)P[i] + 8));
            }
        }
        // ---- packing, as in the build: the first kStage blocks staged, so their number is known before they get a place; then the rest
        uint32_t nb = 0, tail = 0, mark = 0, at = first;  // mark: my leaf's end as 16 x block + triangle
        bool ok = active, more = false;
        WindowPacker<kIdx> pk;
        pk.tab = B;
        for (int pass = 0; pass < 2; ++pass) {
            bool on = pass == 0 ? T > 0 : more && ok;
            uint32_t bs = pass == 0 ? 0 : tail, blk = pass == 0 ? 0 : kStage;
            pk.begin(bs, gl);
            while (__any_sync(kFull, on)) {
                pk.find(on, bs, T, gl, P, v, vix);
                const bool go = on && (pass == 1 || blk < (uint32_t)kStage);
                if (__any_sync(kFull, go)) {
                    uint32_t* buf = pass == 1 ? B : sBlk[grp][blk < (uint32_t)kStage ? blk : 0];
                    pk.write(go, buf, bs, gl, cls);
                    if (go && pass == 1) { uint32_t* o = out + (size_t)(at + blk) * 32; o[gl] = B[gl]; o[gl + 16] = B[gl + 16]; }
                    __syncwarp();
                }
                if (on) {
                    const uint32_t be = bs + pk.nt;
                    if (pass == 0 && leaf && end > bs && end <= be) mark = end == be ? (blk + 1) * 16 : blk * 16 + end - bs;
                    pk.next(bs, gl);
                    bs = be; ++blk;
                    on = bs < T;
                    if (pass == 0 && on && blk == (uint32_t)kStage) { more = true; tail = bs; }
                    if (pass == 0) nb = blk;
                }
            }
            if (pass == 1) break;
            // ---- a place for them
            if (active && gl == 0) {
                const uint32_t R = box[c].right, had = R >> 8 & 0xff ? R >> 8 & 0xff : nBlocks;
                if (nb > had) {
                    const uint32_t moves = R >> 16, room = moves >= 2 ? (T + 2) / 3 : nb;
                    at = atomicAdd(&counters[cAlloc], room);
                    atomicAdd(&counters[cBlocks], room);
                    if ((uint64_t)at + room > capUnits) { atomicExch(&counters[cOverflow], 1u); at = kInvalid; }
                    else box[c].right = (R & 0xff) | room << 8 | (moves + 1) << 16;
                }
            }
            at = gShfl(at, 0);
            ok = active && at != kInvalid;
            if (ok) for (uint32_t b = 0; b < min(nb, (uint32_t)kStage); ++b) { uint32_t* o = out + (size_t)(at + b) * 32; o[gl] = sBlk[grp][b][gl]; o[gl + 16] = sBlk[grp][b][gl + 16]; }
            __syncwarp();
        }
        // ---- where each leaf now ends, relative to the leaf before it
        uint32_t prev = mark;
        for (int o = 1; o < kGroup; o <<= 1) { const uint32_t y = __shfl_up_sync(kFull, prev, o, kGroup); if (gl >= (uint32_t)o) prev = max(prev, y); }
        prev = __shfl_up_sync(kFull, prev, 1, kGroup);
        if (gl == 0) prev = 0;
        if (ok) {
            if (leaf) dst[9 + 2 * gl] = (r1 & 0x00ffffffu) | ((mark >> 4) - (prev >> 4) | (mark & 15) << 3) << 24;
            if (gl == 0) dst[4] = (uint32_t)(((int64_t)at - c) * 128);
        }
        __syncwarp();
    }
}

}  // namespace ttu::qploc
