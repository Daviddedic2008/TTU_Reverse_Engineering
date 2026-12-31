#pragma once
// FPLOC (fast PLOC): triangle blocks packed straight from the Morton order, before any tree; the binary tree stage and the collapse then
// work on whole blocks, far fewer items than triangles. The collapse gives a block's runs a child slot each where slots allow.
#include "collapse.cuh"

namespace ttu::qploc {

constexpr int kWin = 64;  // sorted triangles one 16-lane group packs on its own

// A block holds up to kMaxRuns runs of consecutive sorted triangles, each with its own box (runs[kMaxRuns x stage index + r]).
// Walking the sorted order, a new run starts when joining would cost more than kRunCost extra triangle tests per hit of the
// joined box (SAH). The block closes when the next triangle does not fit, when a fifth run would start, or when its box
// exceeds kBlockLoose x (sum of its runs' boxes). Measured on dragon, Bistro, Power Plant (ns/ray over camera, bounce and
// shadow rays): kRunCost 1 / 1.4 / 1.8 and kBlockLoose 1.25 .. 3; no block limit traces 7-60% slower.
// Leaf node: left = stage index | runs - 1 << 23 | saving << 25, saving / 127 = 1 - (triangle-weighted run area) / (block area).
constexpr float kRunCost = 1.4f, kBlockLoose = 2.0f;
constexpr float kSplitWeight = 3.0f;  // collapse: weight of a block's saving against an internal child's area
constexpr int kMaxRuns = 4;
constexpr uint32_t kStageBits = 23;
struct Run { float lo[3], hi[3]; uint32_t end, pad; };  // end: triangle index in the block, exclusive

// Greedy, one window per group. Blocks go to stage in arrival order; meta[window start + j] = window's block j: box, Morton code, stage index.
__global__ void __launch_bounds__(kBlock) packKernel(const uint32_t* __restrict__ ids, const uint32_t* __restrict__ codes,
                                                        const float* __restrict__ v, uint32_t n, uint32_t cls,
                                                        Node* meta, uint32_t* wcount, uint32_t* counters, uint32_t* stage, uint32_t capStage, Run* runs) {
    __shared__ uint32_t sBuf[kGroupsPerBlock][32];
    const uint32_t gl = threadIdx.x & 15, grp = threadIdx.x >> 4;
    const uint32_t w0 = blockIdx.x * kGroupsPerBlock + grp, b0 = w0 * kWin;
    const uint32_t T = b0 < n ? min((uint32_t)kWin, n - b0) : 0u;
    const uint32_t* P = ids + b0;
    uint32_t* buf = sBuf[grp];
    for (uint32_t t = gl; t < T; t += kGroup) {
        const float* src = v + 9 * (size_t)(__ldg(P + t));
        asm volatile("prefetch.global.L1 [%0];" ::"l"(src));
        asm volatile("prefetch.global.L1 [%0];" ::"l"(src + 8));
    }
    const uint32_t Tmax = max(T, __shfl_xor_sync(kFull, T, 16));
    Packer pk = {};
    uint32_t ti = 0, tpos = kInvalid;  // my triangle in the current block (at most one of 16 consecutive): pool indices, position
    uint32_t nb = 0, bstart = 0;
    float blo[3] = {}, bhi[3] = {}, bA = 0;
    float glo[3] = {}, ghi[3] = {}, gA = 0, sumA = 0, sumW = 0;  // open run's box; closed runs' area, area x triangles
    uint32_t cg = 0, gstart = 0;                                  // open run, its first triangle in the block
    Run mine = {};                                                // lane g keeps run g
    auto emit = [&](bool go) {
        if (go) { buf[gl] = 0; buf[gl + 16] = 0; }
        __syncwarp();
        uint32_t shift = 0, k[3] = {1, 1, 1}, w = 1, at = 0;
        if (go) {
            widths(pk.diff, pk.primDiff, shift, k, w);
            if (gl >= 1 && gl < pk.np) {
                uint32_t bit = 96 + (gl - 1) * (k[0] + k[1] + k[2]);
                for (int a = 0; a < 3; ++a) { orBitsShared(buf, bit, k[a], pk.pool[a] >> shift); bit += k[a]; }
            }
            if (tpos != kInvalid && tpos > bstart) {
                const uint32_t tb = tpos - bstart;
                orBitsShared(buf, 96 + kPayloadTriTop - kTriEntryBits * tb, kTriEntryBits,
                             (ti & 15) << kTriI0Shift | ((ti >> 4) & 15) << kTriI1Shift | ((ti >> 8) & 15) << kTriI2Shift);
                orBitsShared(buf, 96 + kPayloadTriTop - kTriEntryBits * (pk.nt - 1) - tb * w, w, __ldg(P + tpos));
            }
        }
        __syncwarp();
        if (go) {
            if (gl < 3) buf[gl] = gl == 0 ? pk.anchor[0] : gl == 1 ? pk.anchor[1] : pk.anchor[2];
            if (gl == 14) buf[30] = (pk.prim0 & ((1u << 29) - 1)) | cls << 29;
            if (gl == 15)
                buf[31] = (k[0] - 1) | (k[1] - 1) << 5 | (k[2] - 1) << 10 | (w - 1) << 15 | (pk.nt - 1) << 20 | shift << 24 | kLeafModeTriangles << 29;
            if (gl == 0) at = atomicAdd(&counters[cStage], 1);
        }
        __syncwarp();
        at = gShfl(at, 0);
        if (go) {
            if (at < capStage) { stage[(size_t)at * 32 + gl] = buf[gl]; stage[(size_t)at * 32 + gl + 16] = buf[gl + 16]; }
            if (gl <= cg && at < capStage) {
                float4* d = reinterpret_cast<float4*>(runs + (size_t)at * kMaxRuns + gl);
                d[0] = make_float4(mine.lo[0], mine.lo[1], mine.lo[2], mine.hi[0]);
                d[1] = make_float4(mine.hi[1], mine.hi[2], __uint_as_float(mine.end), 0.0f);
            }
            if (cg && bA > 0.0f) {
                const float s = 1.0f - (sumW + gA * (pk.nt - gstart)) / (bA * pk.nt);
                at |= cg << kStageBits | (uint32_t)(fminf(fmaxf(s, 0.0f), 1.0f) * 127.0f) << (kStageBits + 2);
            } else at |= cg << kStageBits;
            if (gl == 0) {
                float4* d = reinterpret_cast<float4*>(meta + b0 + nb);
                d[0] = make_float4(blo[0], blo[1], blo[2], bhi[0]);
                d[1] = make_float4(bhi[1], bhi[2], __uint_as_float(__ldg(codes + b0 + bstart)), __uint_as_float(at));
            }
            ++nb;
        }
        __syncwarp();
    };
    for (uint32_t t = 0; t < Tmax; ++t) {
        const bool live = t < T;
        const uint32_t e = live ? __ldg(P + t) : 0u;
        uint32_t q[9];
        for (int k = 0; k < 9; ++k) q[k] = live ? __float_as_uint(__ldg(v + 9 * (size_t)e + k)) : 0u;
        float lo[3], hi[3], jlo[3], jhi[3], rlo[3], rhi[3];
        for (int a = 0; a < 3; ++a) {
            const float x = __uint_as_float(q[a]), y = __uint_as_float(q[3 + a]), z = __uint_as_float(q[6 + a]);
            lo[a] = fminf(x, fminf(y, z)); hi[a] = fmaxf(x, fmaxf(y, z));
            jlo[a] = fminf(lo[a], blo[a]); jhi[a] = fmaxf(hi[a], bhi[a]);
            rlo[a] = fminf(lo[a], glo[a]); rhi[a] = fmaxf(hi[a], ghi[a]);
        }
        const float tA = halfArea(lo, hi), jA = halfArea(jlo, jhi), rA = halfArea(rlo, rhi);
        const uint32_t rn = pk.nt - gstart;
        const bool newRun = rA * (rn + 1) - gA * rn - tA > kRunCost * rA;
        uint32_t np2, d[3];
        bool full;
        const uint32_t ix = pk.dedup(q, gl, np2, d, full);
        bool fits = live && t > 0 && !(newRun && cg + 1 >= kMaxRuns) && pk.nt < 16 && !full && jA <= kBlockLoose * (sumA + (newRun ? gA + tA : rA));
        if (fits) {
            const uint32_t pd = pk.primDiff | (e ^ pk.prim0);
            uint32_t shift, k[3], w;
            widths(d, pd, shift, k, w);
            fits = (np2 - 1) * (k[0] + k[1] + k[2]) + 2 + pk.nt * (kTriEntryBits + w) <= 864;
            if (fits) {
                if (newRun) { sumA += gA; sumW += gA * (pk.nt - gstart); gstart = pk.nt; ++cg; }
                gA = newRun ? tA : rA;
                for (int a = 0; a < 3; ++a) { glo[a] = newRun ? lo[a] : rlo[a]; ghi[a] = newRun ? hi[a] : rhi[a]; }
                pk.np = np2; pk.nt += 1; pk.primDiff = pd; bA = jA;
                for (int a = 0; a < 3; ++a) { pk.diff[a] = d[a]; blo[a] = jlo[a]; bhi[a] = jhi[a]; }
                if (gl == (t & 15)) { ti = ix; tpos = t; }
            }
        }
        const bool closes = live && !fits && t > 0;
        if (__any_sync(kFull, closes)) emit(closes);
        if (live && !fits) {
            pk.start(q, e, gl); bstart = t; tpos = kInvalid; bA = gA = tA; sumA = sumW = 0; cg = gstart = 0;
            for (int a = 0; a < 3; ++a) { blo[a] = glo[a] = lo[a]; bhi[a] = ghi[a] = hi[a]; }
        }
        if (live && gl == cg) { for (int a = 0; a < 3; ++a) { mine.lo[a] = glo[a]; mine.hi[a] = ghi[a]; } mine.end = pk.nt; }
    }
    emit(T > 0);
    if (gl == 0 && T) wcount[w0] = nb;
}

// Blocks in Morton order: leaf node i = block box + stage index (left), its code and cluster entry.
__global__ void __launch_bounds__(kBlock) placeKernel(const Node* meta, uint32_t n, const uint32_t* __restrict__ wcount, const uint32_t* __restrict__ woff,
                                                      Node* nodes, uint32_t* codes, uint32_t* clusters) {
    const uint32_t i = blockIdx.x * kBlock + threadIdx.x;
    if (i >= n || i % kWin >= __ldg(wcount + i / kWin)) return;
    const uint32_t o = __ldg(woff + i / kWin) + i % kWin;
    const float4* s = reinterpret_cast<const float4*>(meta + i);
    const float4 a = s[0], b = s[1];
    float4* d = reinterpret_cast<float4*>(nodes + o);
    d[0] = a;
    d[1] = make_float4(b.x, b.y, b.w, __uint_as_float(kInvalid));
    codes[o] = __float_as_uint(b.z);
    clusters[o] = o;
}
__global__ void setNodesKernel(uint32_t* counters, uint32_t m) { counters[cNodes] = m; counters[cLists] = 0; }

// Internal children always hold >= 2 blocks: at most m / 2 slot chains, plus the root's.
__host__ __device__ constexpr uint32_t maxBlockSlots(uint32_t m) { return m / 2 + 1; }

// The collapse of collapse.cuh over m blocks: every block is a leaf, and is copied into its complet's run.
__global__ void __launch_bounds__(kBlock) blockCollapseKernel(const Node* __restrict__ nodes, uint64_t* slots, uint32_t* info, const uint32_t* __restrict__ stage,
                                                              uint32_t* counters, uint32_t* out, uint32_t capUnits, uint32_t n, float ovW,
                                                              const Run* __restrict__ runs) {
    __shared__ uint32_t sW[kGroupsPerBlock][32];
    const uint32_t gl = threadIdx.x & 15, grp = threadIdx.x >> 4;
    uint32_t* SW = sW[grp];
    volatile uint64_t* vslots = slots;
    volatile uint32_t* vdone = counters + cPrimsDone;
    uint64_t item = kInvalid64;
    uint32_t ticket = 0, backoff = 32;
    bool hasTicket = false, finished = false;
    while (true) {
        const bool want = !finished && item == kInvalid64, needTicket = want && !hasTicket;
        uint32_t tk = 0;
        if (needTicket && gl == 0) tk = atomicAdd(&counters[cTicket], 1);
        tk = gShfl(tk, 0);
        if (needTicket) { ticket = tk; hasTicket = true; if (tk >= maxBlockSlots(n)) finished = true; }
        const bool poll = want && !finished;
        unsigned long long e = kInvalid64;
        uint32_t d = 0;
        if (poll && gl == 0) {
            e = vslots[ticket];
            if (e == kInvalid64) { __threadfence(); d = *vdone; }
        }
        e = gShfl64(e, 0);
        d = gShfl(d, 0);
        if (poll) {
            if (e != kInvalid64) { item = e; hasTicket = false; }
            else if (d >= n) finished = true;
        }
        if (__all_sync(kFull, finished)) return;
        const bool active = item != kInvalid64;
        if (!__any_sync(kFull, active)) { __nanosleep(backoff); backoff = min(backoff * 2, 1024u); continue; }
        backoff = 32;
        const uint32_t bin = (uint32_t)(item >> 32), c = (uint32_t)item;
        uint32_t par = kInvalid, slot = 0;
        if (active) {
            const uint32_t inf = __ldcg(&info[c]);
            if (inf != kInvalid) { par = inf & 0x0fffffffu; slot = inf >> 28; }
        }
        // ---- children: open the internal child of largest area + overlap until there are 12
        uint32_t kid = 0, numKids = active ? 2 : 0, left = 0, right = 0, used = numKids, width = 1;  // width: slots this child takes
        float ar = -1.0f, bl[3] = {0, 0, 0}, bh[3] = {-1, -1, -1};
        auto setKid = [&](uint32_t x) {
            kid = x;
            const float4 a = __ldg(reinterpret_cast<const float4*>(nodes + x)), b = __ldg(reinterpret_cast<const float4*>(nodes + x) + 1);
            bl[0] = a.x; bl[1] = a.y; bl[2] = a.z; bh[0] = a.w; bh[1] = b.x; bh[2] = b.y;
            left = __float_as_uint(b.z); right = __float_as_uint(b.w);
            const uint32_t extra = (left >> kStageBits) & 3;  // a block: runs beyond the first
            ar = x >= n ? halfArea(bl, bh) : extra ? kSplitWeight * halfArea(bl, bh) * (float)(left >> (kStageBits + 2)) / (127.0f * extra) : -1.0f;
        };
        const uint2 lr0 = active ? childrenOf(nodes, bin) : make_uint2(0, 0);
        if (active && gl < 2) setKid(gl ? lr0.y : lr0.x);
        for (int it = 2; it < kWide; ++it) {
            float m = ar, ov = 0.0f;
            if (used + (kid >= n ? 1 : (left >> kStageBits) & 3) > kWide) m = -1.0f;
            if (ovW > 0.0f) {
                for (int j = 0; j < it; ++j) {
                    float ol[3], oh[3], x[3];
                    for (int a = 0; a < 3; ++a) { ol[a] = __shfl_sync(kFull, bl[a], j, kGroup); oh[a] = __shfl_sync(kFull, bh[a], j, kGroup); }
                    if (j == (int)gl || j >= (int)numKids) continue;
                    bool any = true;
                    for (int a = 0; a < 3; ++a) { x[a] = fminf(bh[a], oh[a]) - fmaxf(bl[a], ol[a]); any = any && x[a] >= 0.0f; }
                    if (any) ov += x[0] * x[1] + x[1] * x[2] + x[2] * x[0];
                }
                if (m >= 0.0f && kid >= n) m += ovW * ov;
            }
            uint32_t who = gl;
            for (int o = 8; o; o >>= 1) {
                const float om = __shfl_xor_sync(kFull, m, o, kGroup);
                const uint32_t ow = __shfl_xor_sync(kFull, who, o, kGroup);
                if (om > m || (om == m && ow < who)) { m = om; who = ow; }
            }
            const bool go = active && m >= 0.0f;
            if (!__any_sync(kFull, go)) break;
            const uint32_t r = gShfl(right, who);
            const uint32_t xr = gShfl(kid < n ? (left >> kStageBits) & 3 : 0u, who);  // > 0: split that block into its runs
            if (go && xr) {
                if (gl == who) { width = xr + 1; ar = -1.0f; }
                used += xr;
            } else if (go) {
                if (gl == who || gl == numKids) setKid(gl == who ? left : r);
                ++numKids; ++used;
            }
        }
        // ---- spread split blocks over consecutive slots: slot s = run `run` of the child held by lane `src`
        uint32_t run = 0, nRun = 1;
        if (__any_sync(kFull, used != numKids)) {
            uint32_t off = active && gl < numKids ? width : 0;
            const uint32_t w0 = off;
            for (int o = 1; o < kGroup; o <<= 1) { const uint32_t y = __shfl_up_sync(kFull, off, o, kGroup); if (gl >= (uint32_t)o) off += y; }
            off -= w0;
            for (uint32_t k = 0; k < w0; ++k) SW[off + k] = gl | k << 4;
            __syncwarp();
            const uint32_t mp = active && gl < used ? SW[gl] : gl, src = mp & 15;
            __syncwarp();
            run = mp >> 4;
            kid = gShfl(kid, src); left = gShfl(left, src); nRun = gShfl(width, src);
            for (int a = 0; a < 3; ++a) { bl[a] = __shfl_sync(kFull, bl[a], src, kGroup); bh[a] = __shfl_sync(kFull, bh[a], src, kGroup); }
            numKids = used;
        }
        // ---- hand the internal children on
        const bool mineKid = active && gl < numKids, isInt = mineKid && kid >= n, isLeaf = mineKid && kid < n, isBlk = isLeaf && run == 0;
        uint32_t end = 0;  // this leaf's end marker; 0: the end of the block
        if (isLeaf && nRun > 1) {
            const float4* s = reinterpret_cast<const float4*>(runs + (size_t)(left & ((1u << kStageBits) - 1)) * kMaxRuns + run);
            const float4 a = __ldg(s), b = __ldg(s + 1);
            bl[0] = a.x; bl[1] = a.y; bl[2] = a.z; bh[0] = a.w; bh[1] = b.x; bh[2] = b.y;
            if (run + 1 < nRun) end = __float_as_uint(b.z);
        }
        const uint32_t intMask = gBallot(isInt), leafMask = gBallot(isBlk), nInt = __popc(intMask), nLeaf = __popc(leafMask);
        uint32_t base = 0, extra = 0, first = 0;
        if (active && gl == 0) {
            base = atomicAdd(&counters[cAlloc], nInt + nLeaf);  // child group, then this complet's blocks
            if (nInt > 1) extra = atomicAdd(&counters[cSlots], nInt - 1);
            if (nLeaf) atomicAdd(&counters[cBlocks], nLeaf);
        }
        base = gShfl(base, 0);
        extra = gShfl(extra, 0);
        first = base + nInt;
        unsigned long long mine = kInvalid64;
        if (isInt) {
            const uint32_t j = __popc(intMask & ((1u << gl) - 1)), cw = base + j;
            info[cw] = c | gl << 28;
            const unsigned long long entry = (unsigned long long)kid << 32 | cw;
            if (j == 0) mine = entry;
            else { __threadfence(); atomicExch((unsigned long long*)&slots[extra + j - 1], entry); }
        }
        mine = gShfl64(mine, intMask ? __ffs(intMask) - 1 : 0);
        __threadfence();
        if (active && gl == 0 && nLeaf) atomicAdd(&counters[cPrimsDone], nLeaf);
        // ---- copy my block; write the complet
        const bool fitsOut = (uint64_t)first + nLeaf <= capUnits && c < capUnits;
        if (active && gl == 0 && !fitsOut) atomicExch(&counters[cOverflow], 1u);
        if (isBlk && fitsOut) {
            const uint4* s = reinterpret_cast<const uint4*>(stage + (size_t)(left & ((1u << kStageBits) - 1)) * 32);
            const uint32_t u = first + __popc(leafMask & ((1u << gl) - 1));
            info[u] = kBlockUnit;  // for refits
            uint4* o = reinterpret_cast<uint4*>(out + (size_t)u * 32);
            for (int h = 0; h < 8; h += 4) {
                const uint4 x0 = __ldg(s + h), x1 = __ldg(s + h + 1), x2 = __ldg(s + h + 2), x3 = __ldg(s + h + 3);
                o[h] = x0; o[h + 1] = x1; o[h + 2] = x2; o[h + 3] = x3;
            }
        }
        if (active) {
            const Node self = nodes[bin];
            uint8_t ex[3];
            float inv[3];
            for (int a = 0; a < 3; ++a) { ex[a] = chooseExponentD(self.lo[a], self.hi[a]); inv[a] = ex[a] ? ldexpf(1.0f, 135 - ex[a]) : 0.0f; }
            if (gl < kWide) {
                uint32_t r0 = 0, r1 = kEmptySlotZlo;
                if (mineKid) {
                    uint32_t q[6];
                    for (int a = 0; a < 3; ++a) {
                        if (!ex[a]) { q[2 * a] = 0; q[2 * a + 1] = 255; continue; }
                        const float ql = floorf(__fsub_rd(bl[a], self.lo[a]) * inv[a]);
                        const float qh = ceilf(__fsub_ru(bh[a], self.lo[a]) * inv[a]) - 1.0f;
                        const float l = fminf(fmaxf(ql, 0.0f), 255.0f);
                        q[2 * a] = (uint32_t)l;
                        q[2 * a + 1] = (uint32_t)fminf(fmaxf(qh, l), 255.0f);
                    }
                    r0 = q[0] | q[1] << 8 | q[2] << 16 | q[3] << 24;
                    r1 = q[4] | q[5] << 8 | (uint32_t)kChildUsed << 16 | (isLeaf ? (end ? end << 3 : 1u) : 0u) << 24;  // a leaf: up to its run's end, or to the end of the block
                }
                SW[8 + 2 * gl] = r0;
                SW[9 + 2 * gl] = r1;
            }
            if (gl == 0) {
                SW[0] = kCompletType | (uint32_t)ex[0] << 8 | (uint32_t)ex[1] << 16 | (uint32_t)ex[2] << 24;
                SW[1] = __float_as_uint(self.lo[0]); SW[2] = __float_as_uint(self.lo[1]); SW[3] = __float_as_uint(self.lo[2]);
                SW[4] = nLeaf ? (uint32_t)(((int64_t)first - c) * 128) : 0;
                SW[5] = (uint32_t)(par == kInvalid ? kRootSlot : slot) << 28;
                SW[6] = par == kInvalid ? 0 : (uint32_t)((int32_t)par - (int32_t)c);
                SW[7] = nInt ? (uint32_t)((int32_t)base - (int32_t)c) : (uint32_t)kNoChildGroup;
            }
        }
        __syncwarp();
        if (active && fitsOut) { uint32_t* dst = out + (size_t)c * 32; dst[gl] = SW[gl]; dst[gl + 16] = SW[gl + 16]; }
        if (active) item = mine;
        __syncwarp();
    }
}

}  // namespace ttu::qploc
